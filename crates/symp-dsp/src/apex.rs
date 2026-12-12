// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP — **SYMP Apex** Unified Flagship Hybrid Synthesizer (`apex.rs`).
//!
//! Combines Project SYMP's North Star 2027 DSP building blocks into one `#![no_std]` + `alloc`,
//! zero-external-dependency, zero-allocation-in-`process()` 8-voice flagship instrument:
//! - **Osc A**: Band-limited PolyBLEP Saw / DC-compensated PWM Pulse / PolyBLAMP Triangle + PolyBLEP Sub
//! - **Osc B**: 2-Operator FM / Ring Modulation / Windowed Hard Sync
//! - **Noise**: Deterministic white noise generator (`DetRng`)
//! - **Dual-Mode ZDF Filter**: 24 dB Nonlinear `TransistorLadder` or Cytomic TPT `CytomicSvf`
//!   (LP12, LP24, BP12, HP12, Notch)
//! - **Nonlinear Drive**: 2nd-Order Antiderivative Anti-Aliased `Adaa2Tanh`
//! - **Modulation**: Multi-Segment Envelope Generators (`MsegEnv`) for Amp & Filter +
//!   8-Macro × 32-Route smoothed `MacroBank`
//! - **Tuning & Expression**: Full Scala `.scl` `TuningTable` + per-note MPE
//!   (`PolyPressure`, `NotePitchOffset`, `NoteTimbre`)
//! - **Voice Efficiency & Space**: Automatic `VoiceSleepGate` + Dattorro `PlateReverb` + safety soft limiter.

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument, TuningTable};

use crate::analog::TransistorLadder;
use crate::primitives::{
    Adaa2Tanh, MacroBank, MsegEnv, MsegPoint, PlateReverb, PolyBlepOsc, SrDcBlocker,
};
use crate::rng::DetRng;
use crate::simd_core::{F32x4, SimdCytomicSvf4, VoiceSleepGate};
use crate::smoother::Smoother;
use crate::space::soft_limit;

pub const APEX_MAX_VOICES: usize = 8;
pub const APEX_PARAM_COUNT: usize = 30;
pub const APEX_PRESET_COUNT: usize = 16;

// Macro modulation target IDs inside `MacroBank`
pub const APEX_MACRO_TGT_CUTOFF: u16 = 0;
pub const APEX_MACRO_TGT_DRIVE: u16 = 1;
pub const APEX_MACRO_TGT_OSCB_DEPTH: u16 = 2;
pub const APEX_MACRO_TGT_RESO: u16 = 3;
pub const APEX_MACRO_TGT_REVERB: u16 = 4;
pub const APEX_MACRO_TGT_PAN: u16 = 5;
pub const APEX_MACRO_TGT_SUB: u16 = 6;
pub const APEX_MACRO_TGT_MIX: u16 = 7;

const VOICE_PAN_SPREAD: [f32; APEX_MAX_VOICES] = [
    -1.0, 1.0, -0.72, 0.72, -0.44, 0.44, -0.18, 0.18,
];
const VOICE_DETUNE_SPREAD: [f32; APEX_MAX_VOICES] = [
    -1.0, 0.85, -0.58, 0.92, -0.78, 0.46, -0.26, 0.64,
];

// ============================================================================
// Public Enums, Parameter Specs & 16 Flagship Presets
// ============================================================================

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApexOscAWave {
    Saw = 0,
    Pulse = 1,
    Tri = 2,
}

impl ApexOscAWave {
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
pub enum ApexOscBMode {
    Fm2Op = 0,
    Ring = 1,
    HardSync = 2,
}

impl ApexOscBMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Fm2Op,
            1 => Self::Ring,
            _ => Self::HardSync,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApexFilterModel {
    TransistorLadder = 0,
    SvfLp12 = 1,
    SvfLp24 = 2,
    SvfBp12 = 3,
    SvfHp12 = 4,
    SvfNotch = 5,
}

impl ApexFilterModel {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::TransistorLadder,
            1 => Self::SvfLp12,
            2 => Self::SvfLp24,
            3 => Self::SvfBp12,
            4 => Self::SvfHp12,
            _ => Self::SvfNotch,
        }
    }
}

pub const APEX_PARAM_SPECS: [ParamSpec; APEX_PARAM_COUNT] = [
    ParamSpec::new(0, "Osc A Wave", "Osc A", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(1, "Pulse Width", "Osc A", 0.08, 0.92, 0.50, "", false),
    ParamSpec::new(2, "Sub Level", "Osc A", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(3, "Osc B Mode", "Osc B", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(4, "Osc B Ratio", "Osc B", 0.25, 8.0, 2.0, "x", false),
    ParamSpec::new(5, "Osc B Depth", "Osc B", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(6, "Osc Mix", "Mixer", 0.0, 1.0, 0.40, "", false),
    ParamSpec::new(7, "Noise", "Mixer", 0.0, 1.0, 0.02, "", false),
    ParamSpec::new(8, "Detune", "Voice", 0.0, 40.0, 8.0, "ct", false),
    ParamSpec::new(9, "Pan Spread", "Voice", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(10, "Filter Model", "Filter", 0.0, 5.0, 0.0, "", true),
    ParamSpec::new(11, "Cutoff", "Filter", 25.0, 18_000.0, 1800.0, "Hz", false),
    ParamSpec::new(12, "Resonance", "Filter", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(13, "Filter Env Amt", "Filter", -1.0, 1.0, 0.45, "", false),
    ParamSpec::new(14, "ADAA2 Drive", "Filter", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(15, "Amp Attack", "Amp MSEG", 0.001, 4.0, 0.012, "s", false),
    ParamSpec::new(16, "Amp Decay", "Amp MSEG", 0.005, 5.0, 0.35, "s", false),
    ParamSpec::new(17, "Amp Sustain", "Amp MSEG", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(18, "Amp Release", "Amp MSEG", 0.005, 6.0, 0.38, "s", false),
    ParamSpec::new(19, "Filt Attack", "Filt MSEG", 0.001, 4.0, 0.015, "s", false),
    ParamSpec::new(20, "Filt Decay", "Filt MSEG", 0.005, 5.0, 0.45, "s", false),
    ParamSpec::new(21, "Filt Sustain", "Filt MSEG", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(22, "Filt Release", "Filt MSEG", 0.005, 6.0, 0.40, "s", false),
    ParamSpec::new(23, "Macro 1 (Tone)", "Macros", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(24, "Macro 2 (Edge)", "Macros", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(25, "Macro 3 (Space)", "Macros", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(26, "Macro 4 (Weight)", "Macros", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(27, "Reverb Mix", "FX", 0.0, 1.0, 0.24, "", false),
    ParamSpec::new(28, "Reverb Size", "FX", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(29, "Master", "Out", 0.0, 1.0, 0.80, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct ApexPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub osc_a_wave: ApexOscAWave,
    pub pw: f32,
    pub sub: f32,
    pub osc_b_mode: ApexOscBMode,
    pub osc_b_ratio: f32,
    pub osc_b_depth: f32,
    pub osc_mix: f32,
    pub noise: f32,
    pub detune_cents: f32,
    pub pan_spread: f32,
    pub filter_model: ApexFilterModel,
    pub cutoff_hz: f32,
    pub reso: f32,
    pub filt_env_amt: f32,
    pub drive: f32,
    pub amp_adsr: [f32; 4],
    pub filt_adsr: [f32; 4],
    pub reverb_mix: f32,
    pub reverb_size: f32,
    pub master: f32,
}

pub const APEX_FACTORY_PRESETS: [ApexPreset; APEX_PRESET_COUNT] = [
    // 0: Cinematic Pad
    ApexPreset {
        name: "Cinematic Pad",
        category: "Pad",
        osc_a_wave: ApexOscAWave::Saw,
        pw: 0.42,
        sub: 0.30,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 2.0,
        osc_b_depth: 0.22,
        osc_mix: 0.38,
        noise: 0.04,
        detune_cents: 16.0,
        pan_spread: 0.88,
        filter_model: ApexFilterModel::SvfLp24,
        cutoff_hz: 640.0,
        reso: 0.28,
        filt_env_amt: 0.48,
        drive: 0.16,
        amp_adsr: [0.35, 0.80, 0.84, 1.40],
        filt_adsr: [0.55, 1.20, 0.45, 1.30],
        reverb_mix: 0.46,
        reverb_size: 0.82,
        master: 0.78,
    },
    // 1: Sub Reese
    ApexPreset {
        name: "Sub Reese",
        category: "Bass",
        osc_a_wave: ApexOscAWave::Saw,
        pw: 0.50,
        sub: 0.65,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 0.5,
        osc_b_depth: 0.18,
        osc_mix: 0.32,
        noise: 0.01,
        detune_cents: 26.0,
        pan_spread: 0.22,
        filter_model: ApexFilterModel::TransistorLadder,
        cutoff_hz: 280.0,
        reso: 0.38,
        filt_env_amt: 0.42,
        drive: 0.55,
        amp_adsr: [0.008, 0.30, 0.88, 0.22],
        filt_adsr: [0.015, 0.40, 0.35, 0.25],
        reverb_mix: 0.06,
        reverb_size: 0.35,
        master: 0.82,
    },
    // 2: Acid 303
    ApexPreset {
        name: "Acid 303",
        category: "Bass",
        osc_a_wave: ApexOscAWave::Saw,
        pw: 0.35,
        sub: 0.15,
        osc_b_mode: ApexOscBMode::HardSync,
        osc_b_ratio: 1.0,
        osc_b_depth: 0.10,
        osc_mix: 0.12,
        noise: 0.0,
        detune_cents: 3.0,
        pan_spread: 0.10,
        filter_model: ApexFilterModel::TransistorLadder,
        cutoff_hz: 320.0,
        reso: 0.76,
        filt_env_amt: 0.85,
        drive: 0.62,
        amp_adsr: [0.002, 0.22, 0.25, 0.12],
        filt_adsr: [0.002, 0.18, 0.10, 0.14],
        reverb_mix: 0.10,
        reverb_size: 0.40,
        master: 0.82,
    },
    // 3: FM Bell
    ApexPreset {
        name: "FM Bell",
        category: "Bell",
        osc_a_wave: ApexOscAWave::Tri,
        pw: 0.50,
        sub: 0.0,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 3.5,
        osc_b_depth: 0.78,
        osc_mix: 0.85,
        noise: 0.02,
        detune_cents: 4.0,
        pan_spread: 0.62,
        filter_model: ApexFilterModel::SvfLp12,
        cutoff_hz: 4800.0,
        reso: 0.18,
        filt_env_amt: 0.32,
        drive: 0.12,
        amp_adsr: [0.002, 1.10, 0.12, 0.85],
        filt_adsr: [0.002, 0.75, 0.18, 0.65],
        reverb_mix: 0.42,
        reverb_size: 0.76,
        master: 0.80,
    },
    // 4: Pluck Arp
    ApexPreset {
        name: "Pluck Arp",
        category: "Pluck",
        osc_a_wave: ApexOscAWave::Pulse,
        pw: 0.28,
        sub: 0.25,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 2.0,
        osc_b_depth: 0.30,
        osc_mix: 0.35,
        noise: 0.03,
        detune_cents: 9.0,
        pan_spread: 0.58,
        filter_model: ApexFilterModel::TransistorLadder,
        cutoff_hz: 420.0,
        reso: 0.42,
        filt_env_amt: 0.76,
        drive: 0.28,
        amp_adsr: [0.002, 0.20, 0.15, 0.16],
        filt_adsr: [0.002, 0.14, 0.08, 0.15],
        reverb_mix: 0.28,
        reverb_size: 0.56,
        master: 0.82,
    },
    // 5: Glass Keys
    ApexPreset {
        name: "Glass Keys",
        category: "Keys",
        osc_a_wave: ApexOscAWave::Tri,
        pw: 0.50,
        sub: 0.10,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 4.0,
        osc_b_depth: 0.46,
        osc_mix: 0.62,
        noise: 0.01,
        detune_cents: 5.0,
        pan_spread: 0.55,
        filter_model: ApexFilterModel::SvfLp12,
        cutoff_hz: 2600.0,
        reso: 0.20,
        filt_env_amt: 0.35,
        drive: 0.10,
        amp_adsr: [0.004, 0.85, 0.32, 0.55],
        filt_adsr: [0.004, 0.50, 0.25, 0.45],
        reverb_mix: 0.34,
        reverb_size: 0.66,
        master: 0.80,
    },
    // 6: Brass Swell
    ApexPreset {
        name: "Brass Swell",
        category: "Brass",
        osc_a_wave: ApexOscAWave::Saw,
        pw: 0.50,
        sub: 0.20,
        osc_b_mode: ApexOscBMode::HardSync,
        osc_b_ratio: 1.0,
        osc_b_depth: 0.22,
        osc_mix: 0.40,
        noise: 0.02,
        detune_cents: 13.0,
        pan_spread: 0.72,
        filter_model: ApexFilterModel::TransistorLadder,
        cutoff_hz: 580.0,
        reso: 0.32,
        filt_env_amt: 0.65,
        drive: 0.30,
        amp_adsr: [0.12, 0.55, 0.85, 0.48],
        filt_adsr: [0.22, 0.75, 0.46, 0.52],
        reverb_mix: 0.28,
        reverb_size: 0.64,
        master: 0.80,
    },
    // 7: Dark Drone
    ApexPreset {
        name: "Dark Drone",
        category: "Drone",
        osc_a_wave: ApexOscAWave::Saw,
        pw: 0.20,
        sub: 0.70,
        osc_b_mode: ApexOscBMode::Ring,
        osc_b_ratio: 1.5,
        osc_b_depth: 0.58,
        osc_mix: 0.48,
        noise: 0.08,
        detune_cents: 22.0,
        pan_spread: 0.92,
        filter_model: ApexFilterModel::SvfLp24,
        cutoff_hz: 420.0,
        reso: 0.46,
        filt_env_amt: 0.30,
        drive: 0.44,
        amp_adsr: [0.45, 1.20, 0.90, 1.80],
        filt_adsr: [0.75, 1.50, 0.50, 1.60],
        reverb_mix: 0.52,
        reverb_size: 0.88,
        master: 0.76,
    },
    // 8: Ring Metallic
    ApexPreset {
        name: "Ring Metallic",
        category: "FX",
        osc_a_wave: ApexOscAWave::Pulse,
        pw: 0.32,
        sub: 0.0,
        osc_b_mode: ApexOscBMode::Ring,
        osc_b_ratio: 2.71,
        osc_b_depth: 0.82,
        osc_mix: 0.74,
        noise: 0.05,
        detune_cents: 6.0,
        pan_spread: 0.78,
        filter_model: ApexFilterModel::SvfBp12,
        cutoff_hz: 1650.0,
        reso: 0.42,
        filt_env_amt: 0.52,
        drive: 0.46,
        amp_adsr: [0.005, 0.75, 0.35, 0.60],
        filt_adsr: [0.008, 0.55, 0.25, 0.50],
        reverb_mix: 0.38,
        reverb_size: 0.74,
        master: 0.80,
    },
    // 9: Sync Lead
    ApexPreset {
        name: "Sync Lead",
        category: "Lead",
        osc_a_wave: ApexOscAWave::Saw,
        pw: 0.50,
        sub: 0.20,
        osc_b_mode: ApexOscBMode::HardSync,
        osc_b_ratio: 2.25,
        osc_b_depth: 0.70,
        osc_mix: 0.70,
        noise: 0.01,
        detune_cents: 7.0,
        pan_spread: 0.35,
        filter_model: ApexFilterModel::TransistorLadder,
        cutoff_hz: 1750.0,
        reso: 0.40,
        filt_env_amt: 0.58,
        drive: 0.48,
        amp_adsr: [0.005, 0.32, 0.85, 0.24],
        filt_adsr: [0.008, 0.38, 0.45, 0.28],
        reverb_mix: 0.22,
        reverb_size: 0.52,
        master: 0.82,
    },
    // 10: Warm Poly Saw
    ApexPreset {
        name: "Warm Poly Saw",
        category: "Synth",
        osc_a_wave: ApexOscAWave::Saw,
        pw: 0.50,
        sub: 0.25,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 1.0,
        osc_b_depth: 0.12,
        osc_mix: 0.30,
        noise: 0.01,
        detune_cents: 14.0,
        pan_spread: 0.76,
        filter_model: ApexFilterModel::TransistorLadder,
        cutoff_hz: 1900.0,
        reso: 0.24,
        filt_env_amt: 0.46,
        drive: 0.25,
        amp_adsr: [0.010, 0.42, 0.80, 0.36],
        filt_adsr: [0.015, 0.48, 0.42, 0.38],
        reverb_mix: 0.26,
        reverb_size: 0.60,
        master: 0.80,
    },
    // 11: Hollow Pulse
    ApexPreset {
        name: "Hollow Pulse",
        category: "Pad",
        osc_a_wave: ApexOscAWave::Pulse,
        pw: 0.22,
        sub: 0.35,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 1.5,
        osc_b_depth: 0.26,
        osc_mix: 0.36,
        noise: 0.03,
        detune_cents: 12.0,
        pan_spread: 0.82,
        filter_model: ApexFilterModel::SvfNotch,
        cutoff_hz: 1100.0,
        reso: 0.42,
        filt_env_amt: 0.44,
        drive: 0.18,
        amp_adsr: [0.22, 0.70, 0.82, 0.95],
        filt_adsr: [0.35, 0.90, 0.50, 0.85],
        reverb_mix: 0.40,
        reverb_size: 0.74,
        master: 0.78,
    },
    // 12: Velvet EP
    ApexPreset {
        name: "Velvet EP",
        category: "Keys",
        osc_a_wave: ApexOscAWave::Tri,
        pw: 0.50,
        sub: 0.15,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 1.0,
        osc_b_depth: 0.42,
        osc_mix: 0.58,
        noise: 0.01,
        detune_cents: 4.5,
        pan_spread: 0.48,
        filter_model: ApexFilterModel::SvfLp12,
        cutoff_hz: 1600.0,
        reso: 0.16,
        filt_env_amt: 0.38,
        drive: 0.18,
        amp_adsr: [0.005, 0.92, 0.38, 0.46],
        filt_adsr: [0.006, 0.55, 0.28, 0.42],
        reverb_mix: 0.28,
        reverb_size: 0.58,
        master: 0.80,
    },
    // 13: Hyper Sub
    ApexPreset {
        name: "Hyper Sub",
        category: "Bass",
        osc_a_wave: ApexOscAWave::Tri,
        pw: 0.50,
        sub: 0.85,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 1.0,
        osc_b_depth: 0.24,
        osc_mix: 0.24,
        noise: 0.0,
        detune_cents: 2.0,
        pan_spread: 0.05,
        filter_model: ApexFilterModel::TransistorLadder,
        cutoff_hz: 360.0,
        reso: 0.20,
        filt_env_amt: 0.32,
        drive: 0.48,
        amp_adsr: [0.003, 0.28, 0.88, 0.16],
        filt_adsr: [0.004, 0.24, 0.30, 0.18],
        reverb_mix: 0.04,
        reverb_size: 0.25,
        master: 0.84,
    },
    // 14: Crystal Shimmer
    ApexPreset {
        name: "Crystal Shimmer",
        category: "Lead",
        osc_a_wave: ApexOscAWave::Pulse,
        pw: 0.40,
        sub: 0.0,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 5.0,
        osc_b_depth: 0.55,
        osc_mix: 0.68,
        noise: 0.02,
        detune_cents: 10.0,
        pan_spread: 0.84,
        filter_model: ApexFilterModel::SvfHp12,
        cutoff_hz: 340.0,
        reso: 0.26,
        filt_env_amt: 0.22,
        drive: 0.14,
        amp_adsr: [0.018, 0.65, 0.72, 0.78],
        filt_adsr: [0.025, 0.55, 0.40, 0.65],
        reverb_mix: 0.44,
        reverb_size: 0.80,
        master: 0.78,
    },
    // 15: Noir Strings
    ApexPreset {
        name: "Noir Strings",
        category: "Strings",
        osc_a_wave: ApexOscAWave::Saw,
        pw: 0.46,
        sub: 0.20,
        osc_b_mode: ApexOscBMode::Fm2Op,
        osc_b_ratio: 2.0,
        osc_b_depth: 0.16,
        osc_mix: 0.34,
        noise: 0.03,
        detune_cents: 18.0,
        pan_spread: 0.90,
        filter_model: ApexFilterModel::SvfLp24,
        cutoff_hz: 1350.0,
        reso: 0.22,
        filt_env_amt: 0.28,
        drive: 0.16,
        amp_adsr: [0.28, 0.75, 0.86, 0.92],
        filt_adsr: [0.38, 0.95, 0.58, 0.88],
        reverb_mix: 0.42,
        reverb_size: 0.76,
        master: 0.78,
    },
];

// ============================================================================
// Internal Band-Limited Oscillators & Hybrid Voice
// ============================================================================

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
        -(1.0 / 6.0) * u * u * u * dt
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt + 1.0;
        (1.0 / 6.0) * u * u * u * dt
    } else {
        0.0
    }
}

#[inline]
fn render_osc_a(wave: ApexOscAWave, p: f32, dt: f32, pw: f32) -> f32 {
    match wave {
        ApexOscAWave::Saw => (2.0 * p - 1.0) - poly_blep(p, dt),
        ApexOscAWave::Pulse => {
            let w = pw.clamp(0.08, 0.92);
            let mut y = if p < w { 1.0 } else { -1.0 };
            y += poly_blep(p, dt);
            let mut p2 = p - w;
            if p2 < 0.0 {
                p2 += 1.0;
            }
            y -= poly_blep(p2, dt);
            y - (2.0 * w - 1.0)
        }
        ApexOscAWave::Tri => {
            let naive = if p < 0.5 { 4.0 * p - 1.0 } else { 3.0 - 4.0 * p };
            let mut p2 = p + 0.5;
            if p2 >= 1.0 {
                p2 -= 1.0;
            }
            naive + 8.0 * poly_blamp(p, dt) - 8.0 * poly_blamp(p2, dt)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ApexVoice {
    active: bool,
    gate: bool,
    note: u8,
    velocity: f32,
    age: u64,
    phase_a: f32,
    phase_b: f32,
    phase_mod: f32,
    sub_osc: PolyBlepOsc,
    pre_drive: Adaa2Tanh,
    ladder: TransistorLadder,
    drive: Adaa2Tanh,
    dc: SrDcBlocker,
    amp_env: MsegEnv,
    filt_env: MsegEnv,
    sleep_gate: VoiceSleepGate,
    mpe_pressure: f32,
    mpe_pitch_offset: f32,
    mpe_timbre: f32,
}

impl ApexVoice {
    fn new(sample_rate: f32) -> Self {
        let mut sleep_gate = VoiceSleepGate::from_hold_ms(20.0, sample_rate);
        sleep_gate.sleep_now();
        Self {
            active: false,
            gate: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            phase_a: 0.0,
            phase_b: 0.0,
            phase_mod: 0.0,
            sub_osc: PolyBlepOsc::new(),
            pre_drive: Adaa2Tanh::new(),
            ladder: TransistorLadder::new(),
            drive: Adaa2Tanh::new(),
            dc: SrDcBlocker::new(sample_rate, 15.0),
            amp_env: MsegEnv::new(sample_rate),
            filt_env: MsegEnv::new(sample_rate),
            sleep_gate,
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
        self.dc.set_sample_rate(sample_rate, 15.0);
        self.amp_env.set_sample_rate(sample_rate);
        self.filt_env.set_sample_rate(sample_rate);
    }

    fn configure_mseg(env: &mut MsegEnv, a: f32, d: f32, s: f32, r: f32) {
        // Snappy concave analog RC attack (-0.68) + punchy exponential decay (0.60)
        let pts = [
            MsegPoint::new(a.max(0.001), 1.0, -0.68),
            MsegPoint::new(d.max(0.005), s.clamp(0.0, 1.0), 0.60),
            MsegPoint::new(r.max(0.005), 0.0, 0.55),
        ];
        env.set_points(&pts);
        env.set_loop(None, None);
        env.set_release_segment(Some(2));
    }

    fn reset(&mut self) {
        self.active = false;
        self.gate = false;
        self.velocity = 0.0;
        self.phase_a = 0.0;
        self.phase_b = 0.0;
        self.phase_mod = 0.0;
        self.sub_osc.reset();
        self.pre_drive.clear();
        self.ladder.clear();
        self.drive.clear();
        self.dc.clear();
        self.amp_env.clear();
        self.filt_env.clear();
        self.sleep_gate.sleep_now();
        self.mpe_pressure = 0.0;
        self.mpe_pitch_offset = 0.0;
        self.mpe_timbre = 0.0;
    }
}

// ============================================================================
// SYMP Apex Flagship Engine (`SympApexEngine`)
// ============================================================================

/// 8-voice unified hybrid flagship synthesizer implementing `SympInstrument`.
pub struct SympApexEngine {
    sample_rate: f32,
    preset_index: usize,
    params: [f32; APEX_PARAM_COUNT],

    sm_cutoff: Smoother,
    sm_reso: Smoother,
    sm_drive: Smoother,
    sm_mix: Smoother,
    sm_master: Smoother,

    macros: MacroBank,
    tuning: TuningTable,

    voices: [ApexVoice; APEX_MAX_VOICES],
    /// Two lockstep 4-wide SIMD Cytomic ZDF-SVF banks (stage 1 + cascaded stage 2 for LP24).
    simd_svf_stage1: [SimdCytomicSvf4; 2],
    simd_svf_stage2: [SimdCytomicSvf4; 2],
    voice_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    rng: DetRng,
    rng_init: DetRng,

    plate: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    air_lp_l: f32,
    air_lp_r: f32,
}

impl SympApexEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let rng = DetRng::new(0x4150_4558_5359_4D50);
        let rng_init = rng.clone();
        let voices = core::array::from_fn(|_| ApexVoice::new(sr));
        let mut macros = MacroBank::new(sr);
        Self::install_default_macro_routes(&mut macros);

        let mut engine = Self {
            sample_rate: sr,
            preset_index: 0,
            params: [0.0; APEX_PARAM_COUNT],
            sm_cutoff: Smoother::new(1800.0, 8.0, sr),
            sm_reso: Smoother::new(0.28, 8.0, sr),
            sm_drive: Smoother::new(0.22, 8.0, sr),
            sm_mix: Smoother::new(0.40, 8.0, sr),
            sm_master: Smoother::new(0.80, 8.0, sr),
            macros,
            tuning: TuningTable::default(),
            voices,
            simd_svf_stage1: [SimdCytomicSvf4::new(); 2],
            simd_svf_stage2: [SimdCytomicSvf4::new(); 2],
            voice_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            rng,
            rng_init,
            plate: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            air_lp_l: 0.0,
            air_lp_r: 0.0,
        };
        engine.load_preset(0);
        engine
    }

    fn install_default_macro_routes(macros: &mut MacroBank) {
        macros.clear_routes();
        // Macro 1 (Tone): +2.5 oct cutoff, +0.35 ADAA2 drive
        macros.add_route(0, APEX_MACRO_TGT_CUTOFF, 2.5);
        macros.add_route(0, APEX_MACRO_TGT_DRIVE, 0.35);
        // Macro 2 (Edge): +0.55 Osc B depth, +0.35 resonance
        macros.add_route(1, APEX_MACRO_TGT_OSCB_DEPTH, 0.55);
        macros.add_route(1, APEX_MACRO_TGT_RESO, 0.35);
        // Macro 3 (Space): +0.45 reverb mix, +0.35 pan spread
        macros.add_route(2, APEX_MACRO_TGT_REVERB, 0.45);
        macros.add_route(2, APEX_MACRO_TGT_PAN, 0.35);
        // Macro 4 (Weight): +0.50 sub level, -0.25 osc mix (toward Osc A)
        macros.add_route(3, APEX_MACRO_TGT_SUB, 0.50);
        macros.add_route(3, APEX_MACRO_TGT_MIX, -0.25);
    }

    /// Install a Scala `.scl` or custom 128-note microtuning table (zero-alloc, RT-safe).
    pub fn set_tuning(&mut self, tuning: TuningTable) {
        self.tuning = tuning;
    }

    /// Read the active 128-note microtuning table.
    pub fn tuning(&self) -> &TuningTable {
        &self.tuning
    }

    /// Read-only access to the 8-Macro × 32-Route smoothed `MacroBank`.
    pub fn macros(&self) -> &MacroBank {
        &self.macros
    }

    /// Mutable access to customize macro values or routes (zero-alloc).
    pub fn macros_mut(&mut self) -> &mut MacroBank {
        &mut self.macros
    }

    /// Number of currently active (awake) polyphonic voices.
    pub fn active_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.active && !v.sleep_gate.is_asleep())
            .count()
    }

    fn apply_preset_struct(&mut self, p: &ApexPreset) {
        self.params[0] = p.osc_a_wave as u8 as f32;
        self.params[1] = p.pw;
        self.params[2] = p.sub;
        self.params[3] = p.osc_b_mode as u8 as f32;
        self.params[4] = p.osc_b_ratio;
        self.params[5] = p.osc_b_depth;
        self.params[6] = p.osc_mix;
        self.params[7] = p.noise;
        self.params[8] = p.detune_cents;
        self.params[9] = p.pan_spread;
        self.params[10] = p.filter_model as u8 as f32;
        self.params[11] = p.cutoff_hz;
        self.params[12] = p.reso;
        self.params[13] = p.filt_env_amt;
        self.params[14] = p.drive;
        self.params[15] = p.amp_adsr[0];
        self.params[16] = p.amp_adsr[1];
        self.params[17] = p.amp_adsr[2];
        self.params[18] = p.amp_adsr[3];
        self.params[19] = p.filt_adsr[0];
        self.params[20] = p.filt_adsr[1];
        self.params[21] = p.filt_adsr[2];
        self.params[22] = p.filt_adsr[3];
        self.params[23] = 0.0;
        self.params[24] = 0.0;
        self.params[25] = 0.0;
        self.params[26] = 0.0;
        self.params[27] = p.reverb_mix;
        self.params[28] = p.reverb_size;
        self.params[29] = p.master;

        for i in 0..APEX_PARAM_COUNT {
            self.params[i] = APEX_PARAM_SPECS[i].clamp(self.params[i]);
        }

        self.sm_mix.reset(self.params[6]);
        self.sm_cutoff.reset(self.params[11]);
        self.sm_reso.reset(self.params[12]);
        self.sm_drive.reset(self.params[14]);
        self.sm_master.reset(self.params[29]);
        for m in 0..4 {
            self.macros.set_macro_immediate(m, 0.0);
        }
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let vel = velocity.clamp(0.01, 1.0);
        let mut chosen = 0usize;
        let mut found_idle = false;
        for i in 0..APEX_MAX_VOICES {
            if !self.voices[i].active || self.voices[i].sleep_gate.is_asleep() {
                chosen = i;
                found_idle = true;
                break;
            }
        }
        if !found_idle {
            let mut best_released: Option<(usize, u64)> = None;
            let mut oldest_active: (usize, u64) = (0, u64::MAX);
            for i in 0..APEX_MAX_VOICES {
                let v = &self.voices[i];
                if !v.gate && best_released.map_or(true, |(_, age)| v.age < age) {
                    best_released = Some((i, v.age));
                }
                if v.age < oldest_active.1 {
                    oldest_active = (i, v.age);
                }
            }
            chosen = best_released.map(|(i, _)| i).unwrap_or(oldest_active.0);
        }

        self.voice_counter = self.voice_counter.wrapping_add(1);
        let amp_a = self.params[15];
        let amp_d = self.params[16];
        let amp_s = self.params[17];
        let amp_r = self.params[18];
        let filt_a = self.params[19];
        let filt_d = self.params[20];
        let filt_s = self.params[21];
        let filt_r = self.params[22];

        let v = &mut self.voices[chosen];
        v.active = true;
        v.gate = true;
        v.note = note;
        v.velocity = vel;
        v.age = self.voice_counter;
        // Slight per-voice phase offset prevents initial polyphonic phase cancellation
        let init_phase = (chosen as f32 * 0.137) % 1.0;
        v.phase_a = init_phase;
        v.phase_b = (init_phase * 1.618) % 1.0;
        v.phase_mod = 0.0;
        v.sub_osc.reset();
        v.pre_drive.clear();
        v.mpe_pressure = 0.0;
        v.mpe_pitch_offset = 0.0;
        v.mpe_timbre = 0.0;
        ApexVoice::configure_mseg(&mut v.amp_env, amp_a, amp_d, amp_s, amp_r);
        ApexVoice::configure_mseg(&mut v.filt_env, filt_a, filt_d, filt_s, filt_r);
        v.amp_env.trigger();
        v.filt_env.trigger();
        v.sleep_gate.wake();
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
                    71 => self.set_param(12, v),
                    74 => self.set_param(11, 80.0 * (16_000.0 / 80.0_f32).powf(v)),
                    91 => self.set_param(27, v),
                    120 | 123 => {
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
                if idx < APEX_PARAM_COUNT {
                    let spec = APEX_PARAM_SPECS[idx];
                    let val = spec.min + norm.clamp(0.0, 1.0) * (spec.max - spec.min);
                    self.set_param(spec.id, val);
                }
            }
        }
    }
}

impl SympInstrument for SympApexEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.apex"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Apex"
    }

    fn category(&self) -> &'static str {
        "Synth"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &APEX_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < APEX_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx >= APEX_PARAM_COUNT {
            return;
        }
        let v = APEX_PARAM_SPECS[idx].clamp(value);
        self.params[idx] = v;
        match idx {
            6 => self.sm_mix.set_target(v),
            11 => self.sm_cutoff.set_target(v),
            12 => self.sm_reso.set_target(v),
            14 => self.sm_drive.set_target(v),
            23..=26 => self.macros.set_macro(idx - 23, v),
            29 => self.sm_master.set_target(v),
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        APEX_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(APEX_PRESET_COUNT - 1);
        let p = &APEX_FACTORY_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(APEX_PRESET_COUNT - 1);
        self.preset_index = idx;
        let p = APEX_FACTORY_PRESETS[idx];
        self.apply_preset_struct(&p);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8_000.0);
        self.sample_rate = sr;
        self.sm_cutoff.set_time_ms(8.0, sr);
        self.sm_reso.set_time_ms(8.0, sr);
        self.sm_drive.set_time_ms(8.0, sr);
        self.sm_mix.set_time_ms(8.0, sr);
        self.sm_master.set_time_ms(8.0, sr);
        self.macros.set_sample_rate(sr, 10.0);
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
            self.simd_svf_stage1[b].clear();
            self.simd_svf_stage2[b].clear();
        }
        self.voice_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.rng = self.rng_init.clone();
        self.sm_mix.reset(self.params[6]);
        self.sm_cutoff.reset(self.params[11]);
        self.sm_reso.reset(self.params[12]);
        self.sm_drive.reset(self.params[14]);
        self.sm_master.reset(self.params[29]);
        for m in 0..4 {
            self.macros.set_macro_immediate(m, self.params[23 + m]);
        }
        self.plate.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.air_lp_l = 0.0;
        self.air_lp_r = 0.0;
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        if n == 0 {
            return;
        }
        let sr = self.sample_rate;
        let mut ev_idx = 0usize;

        for i in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            self.macros.tick();

            let osc_a_wave = ApexOscAWave::from_u32(self.params[0] as u32);
            let pw = self.params[1];
            let sub_lvl = (self.params[2] + self.macros.modulation_for(APEX_MACRO_TGT_SUB))
                .clamp(0.0, 1.0);
            let osc_b_mode = ApexOscBMode::from_u32(self.params[3] as u32);
            let osc_b_ratio = self.params[4];
            let osc_b_depth = (self.params[5]
                + self.macros.modulation_for(APEX_MACRO_TGT_OSCB_DEPTH)
                + self.mod_wheel * 0.25)
                .clamp(0.0, 1.0);
            let osc_mix = (self.sm_mix.next() + self.macros.modulation_for(APEX_MACRO_TGT_MIX))
                .clamp(0.0, 1.0);
            let noise_lvl = self.params[7];
            let detune_cents = self.params[8];
            let pan_spread = (self.params[9] + self.macros.modulation_for(APEX_MACRO_TGT_PAN))
                .clamp(0.0, 1.0);
            let filter_model = ApexFilterModel::from_u32(self.params[10] as u32);
            let base_cutoff = self.sm_cutoff.next();
            let reso = (self.sm_reso.next() + self.macros.modulation_for(APEX_MACRO_TGT_RESO))
                .clamp(0.0, 0.98);
            let filt_env_amt = self.params[13];
            let drive = (self.sm_drive.next() + self.macros.modulation_for(APEX_MACRO_TGT_DRIVE))
                .clamp(0.0, 1.0);
            let reverb_mix = (self.params[27] + self.macros.modulation_for(APEX_MACRO_TGT_REVERB))
                .clamp(0.0, 1.0);
            let reverb_size = self.params[28];
            let master = self.sm_master.next();
            let macro_cut_oct = self.macros.modulation_for(APEX_MACRO_TGT_CUTOFF);

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            let eff_pan_spread = pan_spread.max(0.28);
            let drive_gain = 1.0 + drive * 5.0;
            let inv_drive_sqrt = 1.0 / drive_gain.sqrt();
            let q1 = (0.707 + reso * 10.0).clamp(0.5, 18.0);
            let q2 = 0.7071 + 0.18 * (q1 - 0.7071).max(0.0);

            // Process 8 voices as 2 lockstep 4-wide SIMD banks (skipping completely asleep banks).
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
                let mut lane_raw = [0.0_f32; 4];
                let mut lane_cutoff = [1000.0_f32; 4];
                let mut any_lane_active = false;

                for lane in 0..4usize {
                    let v_idx = base_v + lane;
                    let v = &mut self.voices[v_idx];
                    if !v.active || v.sleep_gate.is_asleep() {
                        v.active = false;
                        continue;
                    }

                    let amp = v.amp_env.tick();
                    let fenv = v.filt_env.tick();
                    if !v.amp_env.is_active() {
                        v.active = false;
                        v.sleep_gate.sleep_now();
                        continue;
                    }

                    lane_active[lane] = true;
                    lane_amp[lane] = amp;
                    any_lane_active = true;

                    // Scala `.scl` microtuning + pitch bend + per-voice MPE pitch + subtle voice detune
                    let tuned_hz = self.tuning.note_to_hz(v.note);
                    let detune_semi = VOICE_DETUNE_SPREAD[v_idx] * detune_cents * 0.01;
                    let pitch_semi = self.pitch_bend_semi + v.mpe_pitch_offset + detune_semi;
                    let freq_a = (if pitch_semi.abs() > 1e-6 {
                        tuned_hz * 2.0_f32.powf(pitch_semi / 12.0)
                    } else {
                        tuned_hz
                    })
                    .clamp(12.0, sr * 0.44);
                    let dt_a = (freq_a / sr).clamp(1e-6, 0.44);

                    let sig_a = render_osc_a(osc_a_wave, v.phase_a, dt_a, pw);

                    // Osc B (2-op FM / Ring / Windowed Hard Sync)
                    let freq_b = (freq_a * osc_b_ratio).clamp(12.0, sr * 0.45);
                    let dt_b = (freq_b / sr).clamp(1e-6, 0.45);
                    let eff_b_depth = (osc_b_depth + v.mpe_timbre * 0.35).clamp(0.0, 1.0);

                    let sig_b = match osc_b_mode {
                        ApexOscBMode::Fm2Op => {
                            let mod_sig = (v.phase_mod * TAU).sin();
                            let fm_idx = eff_b_depth * 3.5;
                            ((v.phase_b * TAU) + mod_sig * fm_idx).sin()
                        }
                        ApexOscBMode::Ring => {
                            let car = (v.phase_b * TAU).sin();
                            car * (1.0 - eff_b_depth + eff_b_depth * sig_a)
                        }
                        ApexOscBMode::HardSync => {
                            let sync_saw = (2.0 * v.phase_b - 1.0) - poly_blep(v.phase_b, dt_b);
                            let win = 0.5 * (1.0 - (v.phase_a * TAU).cos());
                            sync_saw * win * (0.4 + 0.6 * eff_b_depth)
                        }
                    };

                    // Advance phases
                    v.phase_a += dt_a;
                    let wrapped_a = v.phase_a >= 1.0;
                    if wrapped_a {
                        v.phase_a -= 1.0;
                    }
                    if osc_b_mode == ApexOscBMode::HardSync && wrapped_a {
                        let frac = (v.phase_a / dt_a).clamp(0.0, 1.0);
                        v.phase_b = (frac * dt_b).clamp(0.0, 0.9999);
                    } else {
                        v.phase_b += dt_b;
                        if v.phase_b >= 1.0 {
                            v.phase_b -= 1.0;
                        }
                    }
                    let dt_mod = ((freq_b * 2.0).clamp(12.0, sr * 0.45) / sr).clamp(1e-6, 0.45);
                    v.phase_mod += dt_mod;
                    if v.phase_mod >= 1.0 {
                        v.phase_mod -= 1.0;
                    }

                    // Subtle sub-oscillator weight even when base sub is low
                    let eff_sub = if sub_lvl > 1e-4 {
                        (sub_lvl + 0.08).min(1.0)
                    } else {
                        0.06
                    };
                    let sub = v.sub_osc.next_sine(freq_a * 0.5, sr) * eff_sub;
                    let noise = if noise_lvl > 1e-4 {
                        self.rng.next_bipolar() * noise_lvl
                    } else {
                        0.0
                    };

                    // Pre-filter ADAA2 analog mixer warmth before ZDF filter
                    let pre_mix =
                        (sig_a * (1.0 - osc_mix) + sig_b * osc_mix + sub * 0.68 + noise) * 0.72;
                    lane_raw[lane] = v.pre_drive.process(pre_mix * 1.35) * 0.84;

                    let kbd_oct = ((v.note as f32 - 60.0) / 12.0) * 0.35;
                    let mpe_cut_oct = v.mpe_pressure * 1.5 + v.mpe_timbre * 1.0;
                    let cut_oct =
                        fenv * filt_env_amt * 5.0 + kbd_oct + macro_cut_oct + mpe_cut_oct;
                    lane_cutoff[lane] = (base_cutoff * 2.0_f32.powf(cut_oct)).clamp(25.0, sr * 0.42);
                }

                if !any_lane_active {
                    continue;
                }

                // Dual-Mode ZDF Filter: scalar TransistorLadder or 4-wide lockstep SimdCytomicSvf4
                let lane_filtered = match filter_model {
                    ApexFilterModel::TransistorLadder => {
                        let mut out = [0.0_f32; 4];
                        for lane in 0..4usize {
                            if lane_active[lane] {
                                out[lane] = self.voices[base_v + lane].ladder.process(
                                    lane_raw[lane],
                                    lane_cutoff[lane],
                                    reso,
                                    sr,
                                );
                            }
                        }
                        out
                    }
                    ApexFilterModel::SvfLp12 => {
                        self.simd_svf_stage1[bank].set_params(lane_cutoff, [q1; 4], sr);
                        self.simd_svf_stage1[bank]
                            .process_lp(F32x4::from_array(lane_raw))
                            .to_array()
                    }
                    ApexFilterModel::SvfLp24 => {
                        self.simd_svf_stage1[bank].set_params(lane_cutoff, [q1; 4], sr);
                        let lp1 = self.simd_svf_stage1[bank]
                            .process_lp(F32x4::from_array(lane_raw));
                        self.simd_svf_stage2[bank].set_params(lane_cutoff, [q2; 4], sr);
                        self.simd_svf_stage2[bank].process_lp(lp1).to_array()
                    }
                    ApexFilterModel::SvfBp12 => {
                        self.simd_svf_stage1[bank].set_params(lane_cutoff, [q1; 4], sr);
                        let makeup = F32x4::splat(2.6 + reso * 3.8);
                        (self.simd_svf_stage1[bank]
                            .process_bp(F32x4::from_array(lane_raw))
                            * makeup)
                            .to_array()
                    }
                    ApexFilterModel::SvfHp12 => {
                        self.simd_svf_stage1[bank].set_params(lane_cutoff, [q1; 4], sr);
                        (self.simd_svf_stage1[bank]
                            .process_hp(F32x4::from_array(lane_raw))
                            * F32x4::splat(1.35))
                            .to_array()
                    }
                    ApexFilterModel::SvfNotch => {
                        self.simd_svf_stage1[bank].set_params(lane_cutoff, [q1; 4], sr);
                        let (lp, _, hp) = self.simd_svf_stage1[bank]
                            .process_all(F32x4::from_array(lane_raw));
                        (lp + hp).to_array()
                    }
                };

                // Post-filter ADAA2 Drive, DC block, VoiceSleepGate & stereo pan
                for lane in 0..4usize {
                    if !lane_active[lane] {
                        continue;
                    }
                    let v_idx = base_v + lane;
                    let v = &mut self.voices[v_idx];
                    let driven =
                        v.dc.process(v.drive.process(lane_filtered[lane] * drive_gain) * inv_drive_sqrt);

                    let voice_sig = driven
                        * lane_amp[lane]
                        * (0.42 + 0.58 * v.velocity)
                        * (1.0 + v.mpe_pressure * 0.35)
                        * 0.68;

                    if v.gate {
                        v.sleep_gate.wake();
                    } else if !v.sleep_gate.update_sample(voice_sig) {
                        v.active = false;
                        continue;
                    }

                    let pan = (VOICE_PAN_SPREAD[v_idx] * eff_pan_spread).clamp(-1.0, 1.0);
                    let angle = (pan + 1.0) * 0.25 * PI;
                    sum_l += voice_sig * angle.cos();
                    sum_r += voice_sig * angle.sin();
                }
            }

            // Stereo Plate Reverb
            let (mix_l, mix_r) = if reverb_mix > 1e-4 {
                let (rl, rr) = self.plate.process(sum_l, sum_r, reverb_size, 0.36);
                (
                    sum_l * (1.0 - 0.35 * reverb_mix) + rl * (0.65 * reverb_mix),
                    sum_r * (1.0 - 0.35 * reverb_mix) + rr * (0.65 * reverb_mix),
                )
            } else {
                (sum_l, sum_r)
            };

            // Crisp top-end air shelf (~5.5 kHz, +1.8 dB presence) + calibrated master trim
            let air_c = 1.0 - (-TAU * 5500.0 / sr).exp();
            let dl_dc = self.dc_l.process(mix_l);
            let dr_dc = self.dc_r.process(mix_r);
            self.air_lp_l += air_c * (dl_dc - self.air_lp_l);
            self.air_lp_r += air_c * (dr_dc - self.air_lp_r);
            let dl = (dl_dc + (dl_dc - self.air_lp_l) * 0.22) * master * 1.42;
            let dr = (dr_dc + (dr_dc - self.air_lp_r) * 0.22) * master * 1.42;
            out_l[i] = soft_limit(dl);
            out_r[i] = soft_limit(dr);
        }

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
    fn apex_all_16_presets_audible_finite_bounded_and_zero_alloc() {
        let mut engine = Box::new(SympApexEngine::new(48_000.0));
        assert_eq!(engine.instrument_id(), "org.symp.apex");
        assert_eq!(engine.display_name(), "SYMP Apex");
        assert_eq!(engine.preset_count(), 16);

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
            crate::tests::assert_zero_allocs("apex_preset_process", || {
                for blk in 0..160 {
                    let evs: &[SympEvent] = if blk == 0 { &chord } else { &[] };
                    engine.process(evs, &mut out_l, &mut out_r);
                    for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                        assert!(
                            l.is_finite() && r.is_finite(),
                            "Non-finite on preset {idx} ({})",
                            meta.name
                        );
                        peak = peak.max(l.abs()).max(r.abs());
                        energy += l * l + r * r;
                    }
                }
            });
            assert!(
                peak <= 1.0,
                "Limiter violated on preset {idx} ({}): peak={peak}",
                meta.name
            );
            let rms = (energy / (160.0 * 128.0)).sqrt();
            assert!(rms > 0.005, "Preset {idx} ({}) too quiet: rms={rms}", meta.name);
        }
    }

    #[test]
    fn apex_scl_microtuning_and_mpe_isolation_zero_alloc() {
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
            let mut eng = Box::new(SympApexEngine::new(sr));
            eng.load_preset(10);
            eng.set_param(0, ApexOscAWave::Tri as u8 as f32);
            eng.set_param(2, 0.0); // Sub off
            eng.set_param(6, 0.0); // Osc A only
            eng.set_param(7, 0.0); // Noise off
            eng.set_param(8, 0.0); // Detune 0
            eng.set_param(9, 0.0); // Pan center
            eng.set_param(10, ApexFilterModel::SvfLp12 as u8 as f32);
            eng.set_param(11, 12_000.0);
            eng.set_param(12, 0.0);
            eng.set_param(13, 0.0);
            eng.set_param(14, 0.0);
            eng.set_param(15, 0.002);
            eng.set_param(17, 1.0);
            eng.set_param(27, 0.0); // Reverb off
            eng.reset();
            if let Some(t) = tuning {
                eng.set_tuning(t);
            }
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 61, velocity: 0.9 },
            }];
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            crate::tests::assert_zero_allocs("apex_scl", || {
                eng.process(&ev, &mut l, &mut r);
            });
            estimate_fundamental_hz(&l, sr)
        };

        let hz_12tet = render_note_hz(None);
        let hz_ji = render_note_hz(Some(ji_table));
        assert!(
            (hz_12tet - 277.18).abs() < 2.0,
            "expected ~277.18 Hz in 12-TET, got {hz_12tet:.2} Hz"
        );
        assert!(
            (hz_ji - 294.33).abs() < 2.0,
            "expected ~294.33 Hz in 5-limit JI (9/8), got {hz_ji:.2} Hz"
        );

        // MPE per-note isolation + zero-alloc
        let setup = |eng: &mut SympApexEngine| {
            eng.load_preset(10);
            eng.set_param(8, 0.0);
            eng.set_param(9, 0.0);
            eng.set_param(11, 800.0);
            eng.set_param(13, 0.0);
            eng.set_param(27, 0.0);
            eng.reset();
        };

        let mut eng = Box::new(SympApexEngine::new(sr));
        setup(&mut eng);
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 5.0 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NoteTimbre { note: 67, value: 0.75 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.6 } },
        ];
        let mut l = [0.0_f32; 512];
        let mut r = [0.0_f32; 512];
        crate::tests::assert_zero_allocs("apex_mpe", || {
            eng.process(&evs, &mut l, &mut r);
        });
        let v60 = eng.voices.iter().find(|v| v.active && v.note == 60).unwrap();
        let v67 = eng.voices.iter().find(|v| v.active && v.note == 67).unwrap();
        assert_eq!(v60.mpe_pitch_offset, 0.0);
        assert_eq!(v60.mpe_timbre, 0.0);
        assert_eq!(v60.mpe_pressure, 0.0);
        assert!((v67.mpe_pitch_offset - 5.0).abs() < 1e-6);
        assert!((v67.mpe_timbre - 0.75).abs() < 1e-6);
        assert!((v67.mpe_pressure - 0.6).abs() < 1e-6);

        let mut eng_base = Box::new(SympApexEngine::new(sr));
        let mut eng_other = Box::new(SympApexEngine::new(sr));
        let mut eng_target = Box::new(SympApexEngine::new(sr));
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
        assert!(max_diff > 0.05, "MPE targeting note 60 must audibly change output (max_diff={max_diff})");
    }

    #[test]
    fn apex_voice_sleep_gate_and_macro_bank_zero_alloc() {
        let mut eng = Box::new(SympApexEngine::new(48_000.0));
        eng.load_preset(4); // Pluck Arp
        eng.set_param(15, 0.002);
        eng.set_param(16, 0.02);
        eng.set_param(17, 0.0);
        eng.set_param(18, 0.015);
        eng.set_param(27, 0.0); // Reverb off
        eng.set_param(23, 0.85); // Macro 1 (Tone) active
        eng.reset();

        assert_eq!(eng.active_voice_count(), 0);
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 },
        }];
        let note_off = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOff { note: 60 },
        }];
        let mut l = [0.0_f32; 256];
        let mut r = [0.0_f32; 256];

        crate::tests::assert_zero_allocs("apex_sleep_wake", || {
            eng.process(&note_on, &mut l, &mut r);
            assert_eq!(eng.active_voice_count(), 1);
            assert!(l.iter().any(|&s| s.abs() > 1e-3), "Expected audible attack");

            eng.process(&note_off, &mut l, &mut r);
            for _ in 0..32 {
                eng.process(&[], &mut l, &mut r);
            }
            assert_eq!(eng.active_voice_count(), 0, "Voice should sleep after release");

            eng.process(&note_on, &mut l, &mut r);
            assert_eq!(eng.active_voice_count(), 1, "Voice should wake immediately on NoteOn");
        });
    }

    #[test]
    fn apex_presets_have_punchy_rms_and_stereo_width_zero_alloc() {
        let sr = 48_000.0;
        let mut eng = Box::new(SympApexEngine::new(sr));
        let mut l = vec![0.0_f32; 24_000];
        let mut r = vec![0.0_f32; 24_000];
        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 48, velocity: 0.9 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
        ];

        let mut rms_db_list = Vec::new();
        let mut wide_count = 0usize;
        for preset_idx in 0..APEX_PRESET_COUNT {
            eng.load_preset(preset_idx);
            eng.reset();
            l.fill(0.0);
            r.fill(0.0);
            crate::tests::assert_zero_allocs("apex_preset_punch", || {
                eng.process(&chord, &mut l, &mut r);
            });

            let mut sum_sq = 0.0_f64;
            let mut side_sq = 0.0_f64;
            let mut mid_sq = 0.0_f64;
            let mut peak = 0.0_f32;
            for (&sl, &sr_s) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr_s.is_finite());
                peak = peak.max(sl.abs()).max(sr_s.abs());
                sum_sq += 0.5 * ((sl as f64).powi(2) + (sr_s as f64).powi(2));
                let mid = 0.5 * (sl as f64 + sr_s as f64);
                let side = 0.5 * (sl as f64 - sr_s as f64);
                mid_sq += mid * mid;
                side_sq += side * side;
            }
            assert!(peak <= 1.0, "preset {preset_idx} clipped: peak={peak}");
            let rms = (sum_sq / l.len() as f64).sqrt();
            let rms_db = 20.0 * rms.max(1e-9).log10();
            assert!(
                rms_db > -22.0,
                "preset {preset_idx} ({}) too quiet: {rms_db:.2} dBFS",
                APEX_FACTORY_PRESETS[preset_idx].name
            );
            rms_db_list.push(rms_db);
            let width = (side_sq / (mid_sq + 1e-12)).sqrt();
            if width > 0.05 {
                wide_count += 1;
            }
        }
        assert!(
            wide_count >= 12,
            "expected >=12/16 Apex presets with genuine stereo width, got {wide_count}"
        );
    }

    #[test]
    fn apex_simd_svf4_matches_scalar_cytomic_svf_within_1e4() {
        use crate::primitives::{CytomicSvf, SvfMode};

        let sr = 48_000.0_f32;
        let cutoffs = [340.0_f32, 920.0, 2400.0, 6100.0];
        let q1 = 2.8_f32;
        let q2 = 0.7071 + 0.18 * (q1 - 0.7071);

        for mode in [
            SvfMode::Lp12,
            SvfMode::Lp24,
            SvfMode::Bp12,
            SvfMode::Hp12,
            SvfMode::Notch,
        ] {
            let mut scalar = [CytomicSvf::new(); 4];
            let mut simd1 = SimdCytomicSvf4::new();
            let mut simd2 = SimdCytomicSvf4::new();
            let mut max_err = 0.0_f32;

            crate::tests::assert_zero_allocs("apex_simd_svf4_parity", || {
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

                    simd1.set_params(cutoffs, [q1; 4], sr);
                    let v0 = F32x4::from_array(x);
                    let simd_out = match mode {
                        SvfMode::Lp12 => simd1.process_lp(v0).to_array(),
                        SvfMode::Lp24 => {
                            let lp1 = simd1.process_lp(v0);
                            simd2.set_params(cutoffs, [q2; 4], sr);
                            simd2.process_lp(lp1).to_array()
                        }
                        SvfMode::Bp12 => simd1.process_bp(v0).to_array(),
                        SvfMode::Hp12 => simd1.process_hp(v0).to_array(),
                        SvfMode::Notch => {
                            let (lp, _, hp) = simd1.process_all(v0);
                            (lp + hp).to_array()
                        }
                    };

                    for lane in 0..4 {
                        max_err = max_err.max((sc_out[lane] - simd_out[lane]).abs());
                    }
                }
            });

            assert!(
                max_err < 1e-4,
                "SimdCytomicSvf4 diverged from scalar CytomicSvf on {mode:?}: max_err={max_err}"
            );
        }
    }
}
