//! SYMP FM-4 — Cycle-Accurate Clean-Room 16-Bit Console 4-Operator FM Synthesizer (`chip_fm4.rs`).
//!
//! Architecture (clean-room implementation modeled strictly from published 4-op FM & PSG silicon specs):
//! - 14-bit hardware Log-Sin (256-entry quarter-wave) + Exponential Attenuator (256-entry) lookup
//!   tables initialized once via `OnceLock` (zero real-time allocations).
//! - All 8 authentic 4-operator FM algorithms (`0..=7`) plus Op 1 2-sample averaged self-feedback
//!   (`0..=7`, spanning `0` to `4*pi` phase modulation).
//! - Full 5-stage Envelope Generator (`AR`, `D1R`, `SL`, `D2R`, `RR`) with exact sample-rate-invariant
//!   timing plus all 8 hardware SSG-EG repeating/alternating/hold envelope modes (`0..=7`) per operator.
//! - Dual-layer `A + B` (`STACK`) stereo engine across 8 polyphonic voices with hardware LFO
//!   (8 classic rates `3.98..72.2 Hz`) driving Vibrato (`FMS 0..=7`) and Tremolo (`AMS 0..=3`).
//! - Authentic 9-bit Hardware DAC with zero-crossing "Ladder Effect" crossover distortion
//!   (`Model1Ladder`, `Model2Clean`, `Crisp12Bit`, `Clean16Bit`) and selectable Console Output Filter
//!   (`Bypass`, `ConsoleModel1` ~3.8 kHz, `ConsoleModel2` ~7.8 kHz).
//! - Integrated 4-channel PSG square/LFSR noise sub-layer, synthesized 8-bit console DAC drum kit
//!   (zero external samples), 16-step chiptune arpeggiator (`STEPS`), Stereo Chorus, Stereo Delay,
//!   and Dattorro Plate Reverb.
//! - Native 42-byte `.tfi` patch importer (`parse_tfi_patch_bytes` & `load_tfi_patch`).
//!
//! Hard real-time & numerical invariants:
//! - Zero external crate dependencies beyond `symp-model`.
//! - Zero heap allocations in `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, `reset()`.
//! - Bit-deterministic (`DetRng`), zero NaNs/Infs, bounded stereo output (`peak <= 1.0`).

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;
use crate::no_std_math::OnceCell;

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

pub const FM4_MAX_VOICES: usize = 8;
pub const FM4_PARAM_COUNT: usize = 32;
pub const FM4_PRESET_COUNT: usize = 24;

/// Native hardware EG clock rate (~53.267 kHz / 3 = 17,755.67 Hz) used for sample-rate-invariant
/// envelope stepping.
const OPN_EG_CLOCK_HZ: f32 = 53_267.0 / 3.0;

/// Authentic 8-rate hardware LFO table (Hz).
const LFO_RATES_HZ: [f32; 8] = [3.98, 5.56, 6.02, 6.37, 6.88, 9.63, 48.1, 72.2];

/// Authentic FMS vibrato peak depth in cents (`0..=7`).
const LFO_FMS_CENTS: [f32; 8] = [0.0, 3.4, 6.7, 10.0, 14.0, 20.0, 40.0, 80.0];

/// Authentic AMS tremolo peak attenuation in 10-bit EG units (`0..=3`: 0, 1.4, 5.9, 11.8 dB).
const LFO_AMS_ATTEN: [f32; 4] = [0.0, 15.0, 63.0, 126.0];

/// Per-operator detune table (`dt1: -3..=3` -> fine pitch cents spread).
const DT1_CENTS: [f32; 7] = [-4.2, -2.6, -1.1, 0.0, 1.1, 2.6, 4.2];

/// 16-step chiptune arpeggiator semitone offset tables for `STEPS` modes.
const ARP_STEPS_UP: [i8; 16] = [0, 4, 7, 12, 0, 4, 7, 12, 0, 7, 12, 16, 12, 7, 4, 0];
const ARP_STEPS_DOWN: [i8; 16] = [12, 7, 4, 0, 12, 7, 4, 0, 16, 12, 7, 4, 12, 7, 4, 0];
const ARP_STEPS_UPDOWN: [i8; 16] = [0, 4, 7, 12, 16, 12, 7, 4, 0, 7, 12, 19, 12, 7, 4, 0];
const ARP_STEPS_CHORD16: [i8; 16] = [0, 12, 7, 12, 4, 12, 7, 15, 0, 12, 7, 12, 5, 12, 7, 14];

const CHORUS_BUF_LEN: usize = 4096;
const CHORUS_BUF_MASK: usize = CHORUS_BUF_LEN - 1;
const DELAY_BUF_LEN: usize = 32768;
const DELAY_BUF_MASK: usize = DELAY_BUF_LEN - 1;

// ============================================================================
// 14-Bit Hardware Log-Sin + Exponential Attenuator Lookup Tables (`OnceLock`)
// ============================================================================

struct Fm4Tables {
    /// 256-entry quarter-wave log-sin table in 4.8 fixed-point attenuation units.
    log_sin: [u16; 256],
    /// 256-entry exponential mantissa table producing 14-bit signed amplitude (`0..=8190`).
    exp_table: [u16; 256],
}

static FM4_TABLES: OnceCell<Fm4Tables> = OnceCell::new();

#[inline]
fn fm4_tables() -> &'static Fm4Tables {
    FM4_TABLES.get_or_init(|| {
        let mut log_sin = [0u16; 256];
        let mut exp_table = [0u16; 256];
        let mut i = 0usize;
        while i < 256 {
            let x = ((2 * i + 1) as f64) * core::f64::consts::PI / 1024.0;
            let s = x.sin();
            let ls = (-s.log2() * 256.0).round();
            log_sin[i] = ls.clamp(0.0, 4095.0) as u16;

            // Fractional 2^(-i/256) mapped to 14-bit peak mantissa (4096..=8190)
            let e = (2.0_f64.powf(-(i as f64) / 256.0) * 8190.0).round();
            exp_table[i] = e.clamp(0.0, 8190.0) as u16;
            i += 1;
        }
        Fm4Tables { log_sin, exp_table }
    })
}

/// Evaluate one 4-op FM operator sample using exact 10-bit phase + 10-bit EG attenuation
/// through the 14-bit hardware Log-Sin + Exponential tables. Returns signed 14-bit `[-8190..=8190]`.
#[inline]
fn eval_op_14bit(tables: &Fm4Tables, phase_10bit: u32, atten_10bit: u16) -> i32 {
    if atten_10bit >= 1023 {
        return 0;
    }
    let sign = (phase_10bit & 0x200) != 0;
    let mirror = (phase_10bit & 0x100) != 0;
    let low = (phase_10bit & 0xFF) as usize;
    let idx = if mirror { 255 - low } else { low };

    // Total attenuation in 4.8 fixed-point (256 units = 1 octave / 6.02 dB).
    // 10-bit EG attenuation has 1/64 octave per LSB -> << 2 aligns to 1/256 octave.
    let total_atten = tables.log_sin[idx] as u32 + ((atten_10bit as u32) << 2);
    let shift = total_atten >> 8;
    if shift >= 14 {
        return 0;
    }
    let frac = (total_atten & 0xFF) as usize;
    let mag = (tables.exp_table[frac] as i32) >> shift;
    if sign { -mag } else { mag }
}

// ============================================================================
// Public Enums, Data Structures & Parameter Specifications
// ============================================================================

/// Hardware DAC quantization & crossover distortion mode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fm4DacMode {
    /// 9-bit signed quantization + authentic zero-crossing ladder crossover step.
    Model1Ladder = 0,
    /// 9-bit signed quantization without crossover step.
    Model2Clean = 1,
    /// Crisp 12-bit hardware quantization.
    Crisp12Bit = 2,
    /// Clean 16-bit transparent output.
    Clean16Bit = 3,
}

impl Fm4DacMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Model1Ladder,
            1 => Self::Model2Clean,
            2 => Self::Crisp12Bit,
            _ => Self::Clean16Bit,
        }
    }
}

/// Selectable console analog output lowpass filter model.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fm4ConsoleFilter {
    Bypass = 0,
    ConsoleModel1 = 1,
    ConsoleModel2 = 2,
}

impl Fm4ConsoleFilter {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Bypass,
            1 => Self::ConsoleModel1,
            _ => Self::ConsoleModel2,
        }
    }
}

/// Complete single-operator patch parameters (authentic 4-op FM register set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fm4OpPreset {
    /// Frequency multiplier (`0..=15`, where `0 = 0.5x`, `1..=15 = 1x..15x`).
    pub mul: u8,
    /// Fine detune (`-3..=3`).
    pub dt1: i8,
    /// Total Level attenuation (`0..=127`, `0` = loudest, `127` = silent).
    pub tl: u8,
    /// Rate Scaling (`0..=3`).
    pub rs: u8,
    /// Attack Rate (`0..=31`).
    pub ar: u8,
    /// Decay 1 Rate (`0..=31`).
    pub d1r: u8,
    /// Sustain Level (`0..=15`, 3 dB per step).
    pub sl: u8,
    /// Decay 2 Rate (`0..=31`).
    pub d2r: u8,
    /// Release Rate (`0..=15`).
    pub rr: u8,
    /// SSG-EG register (`0..=7` disabled; `8..=15` enabled with hardware modes `0..=7`).
    pub ssg_eg: u8,
    /// Hardware LFO Amplitude Modulation (Tremolo) enable.
    pub am_en: bool,
    /// Velocity sensitivity (`0..=7`).
    pub vel_sens: u8,
}

impl Fm4OpPreset {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        mul: u8,
        dt1: i8,
        tl: u8,
        rs: u8,
        ar: u8,
        d1r: u8,
        sl: u8,
        d2r: u8,
        rr: u8,
        ssg_eg: u8,
        am_en: bool,
        vel_sens: u8,
    ) -> Self {
        Self {
            mul,
            dt1,
            tl,
            rs,
            ar,
            d1r,
            sl,
            d2r,
            rr,
            ssg_eg,
            am_en,
            vel_sens,
        }
    }
}

/// Complete 4-operator FM layer patch (compatible with native 42-byte `.tfi` files).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fm4LayerPreset {
    /// 4-op FM Algorithm (`0..=7`).
    pub algorithm: u8,
    /// Op 1 2-sample averaged self-feedback (`0..=7`).
    pub feedback: u8,
    /// Four FM operators `[Op1, Op2, Op3, Op4]`.
    pub ops: [Fm4OpPreset; 4],
}

/// Complete dual-layer SYMP FM-4 factory preset.
#[derive(Debug, Clone, Copy)]
pub struct Fm4Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub layer_a: Fm4LayerPreset,
    pub layer_b: Fm4LayerPreset,
    pub stack_mix: f32,
    pub layer_b_detune_ct: f32,
    pub layer_b_semi: i8,
    pub lfo_rate: u8,
    pub lfo_fms: u8,
    pub lfo_ams: u8,
    pub dac_mode: Fm4DacMode,
    pub ladder_grit: f32,
    pub console_filter: Fm4ConsoleFilter,
    pub psg_mix: f32,
    pub psg_octave: i8,
    pub psg_noise_mix: f32,
    pub dac_drum_mode: bool,
    pub arp_mode: u8,
    pub chorus_mix: f32,
    pub delay_mix: f32,
    pub reverb_mix: f32,
    pub master_gain: f32,
}

/// Decode a standard 42-byte `.tfi` 4-operator FM patch buffer with zero heap allocations.
///
/// Layout: `[algo, feedback, op0(10 bytes), op1(10 bytes), op2(10 bytes), op3(10 bytes)]`
/// where each operator's 10 bytes are `[mul, dt, tl, rs, ar, d1r, d2r, rr, sl, ssg_eg]`.
pub fn parse_tfi_patch_bytes(bytes: &[u8]) -> Option<Fm4LayerPreset> {
    if bytes.len() != 42 {
        return None;
    }
    let algorithm = bytes[0];
    let feedback = bytes[1];
    if algorithm > 7 || feedback > 7 {
        return None;
    }

    let mut ops = [Fm4OpPreset::new(1, 0, 127, 0, 31, 0, 0, 0, 7, 0, false, 2); 4];
    let mut i = 0usize;
    while i < 4 {
        let b = 2 + i * 10;
        let mul = bytes[b];
        let dt_raw = bytes[b + 1];
        let tl = bytes[b + 2];
        let rs = bytes[b + 3];
        let ar = bytes[b + 4];
        let d1r = bytes[b + 5];
        let d2r = bytes[b + 6];
        let rr = bytes[b + 7];
        let sl = bytes[b + 8];
        let ssg_eg = bytes[b + 9];

        if mul > 15
            || dt_raw > 6
            || tl > 127
            || rs > 3
            || ar > 31
            || d1r > 31
            || d2r > 31
            || rr > 15
            || sl > 15
            || ssg_eg > 15
        {
            return None;
        }
        let dt1 = (dt_raw as i8) - 3;
        ops[i] = Fm4OpPreset::new(mul, dt1, tl, rs, ar, d1r, sl, d2r, rr, ssg_eg, false, 2);
        i += 1;
    }

    Some(Fm4LayerPreset {
        algorithm,
        feedback,
        ops,
    })
}

/// Complete 32-parameter VST/CLAP specification table for SYMP FM-4.
pub const FM4_PARAM_SPECS: [ParamSpec; FM4_PARAM_COUNT] = [
    ParamSpec::new(0, "Algorithm", "FM Core", 0.0, 7.0, 4.0, "", true),
    ParamSpec::new(1, "Feedback", "FM Core", 0.0, 7.0, 5.0, "", true),
    ParamSpec::new(2, "LFO Rate", "LFO", 0.0, 7.0, 2.0, "", true),
    ParamSpec::new(3, "LFO Vibrato", "LFO", 0.0, 7.0, 1.0, "", true),
    ParamSpec::new(4, "LFO Tremolo", "LFO", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(5, "Stack Mix", "Layer", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(6, "Layer B Detune", "Layer", -50.0, 50.0, 7.0, "ct", false),
    ParamSpec::new(7, "Op 1 Level", "Op 1", 0.0, 127.0, 24.0, "tl", true),
    ParamSpec::new(8, "Op 1 Mult", "Op 1", 0.0, 15.0, 1.0, "x", true),
    ParamSpec::new(9, "Op 1 Detune", "Op 1", -3.0, 3.0, 0.0, "", true),
    ParamSpec::new(10, "Op 2 Level", "Op 2", 0.0, 127.0, 0.0, "tl", true),
    ParamSpec::new(11, "Op 2 Mult", "Op 2", 0.0, 15.0, 1.0, "x", true),
    ParamSpec::new(12, "Op 2 Detune", "Op 2", -3.0, 3.0, 1.0, "", true),
    ParamSpec::new(13, "Op 3 Level", "Op 3", 0.0, 127.0, 28.0, "tl", true),
    ParamSpec::new(14, "Op 3 Mult", "Op 3", 0.0, 15.0, 2.0, "x", true),
    ParamSpec::new(15, "Op 4 Level", "Op 4", 0.0, 127.0, 0.0, "tl", true),
    ParamSpec::new(16, "Op 4 Mult", "Op 4", 0.0, 15.0, 1.0, "x", true),
    ParamSpec::new(17, "Attack Rate", "Envelope", 0.0, 31.0, 31.0, "", true),
    ParamSpec::new(18, "Decay 1 Rate", "Envelope", 0.0, 31.0, 12.0, "", true),
    ParamSpec::new(19, "Sustain Level", "Envelope", 0.0, 15.0, 3.0, "", true),
    ParamSpec::new(20, "Decay 2 Rate", "Envelope", 0.0, 31.0, 4.0, "", true),
    ParamSpec::new(21, "Release Rate", "Envelope", 0.0, 15.0, 7.0, "", true),
    ParamSpec::new(22, "SSG-EG Mode", "Envelope", 0.0, 15.0, 0.0, "", true),
    ParamSpec::new(23, "DAC Mode", "Hardware", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(24, "Ladder Grit", "Hardware", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(25, "Console Filter", "Hardware", 0.0, 2.0, 1.0, "", true),
    ParamSpec::new(26, "PSG Mix", "PSG", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(27, "Step Arp", "Arp", 0.0, 4.0, 0.0, "", true),
    ParamSpec::new(28, "Chorus Mix", "FX", 0.0, 1.0, 0.20, "", false),
    ParamSpec::new(29, "Delay Mix", "FX", 0.0, 1.0, 0.15, "", false),
    ParamSpec::new(30, "Reverb Mix", "FX", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(31, "Master Gain", "Out", 0.0, 1.0, 0.78, "", false),
];

// ============================================================================
// 24 Iconic Trademark-Free 16-Bit Console FM Factory Presets
// ============================================================================

const fn op(
    mul: u8,
    dt1: i8,
    tl: u8,
    rs: u8,
    ar: u8,
    d1r: u8,
    sl: u8,
    d2r: u8,
    rr: u8,
    ssg_eg: u8,
    am_en: bool,
    vel_sens: u8,
) -> Fm4OpPreset {
    Fm4OpPreset::new(mul, dt1, tl, rs, ar, d1r, sl, d2r, rr, ssg_eg, am_en, vel_sens)
}

const fn layer(algorithm: u8, feedback: u8, ops: [Fm4OpPreset; 4]) -> Fm4LayerPreset {
    Fm4LayerPreset {
        algorithm,
        feedback,
        ops,
    }
}

pub const FM4_FACTORY_PRESETS: [Fm4Preset; FM4_PRESET_COUNT] = [
    // 0: Bell Tree (SSG-EG) — iconic repeating hardware SSG-EG crystalline chime cascade
    Fm4Preset {
        name: "Bell Tree (SSG-EG)",
        category: "Bell",
        layer_a: layer(
            4,
            5,
            [
                op(7, 2, 20, 1, 31, 14, 4, 10, 6, 8, false, 3),
                op(2, -1, 4, 1, 31, 12, 3, 9, 6, 8, false, 2),
                op(11, -2, 24, 1, 31, 16, 5, 12, 6, 10, false, 3),
                op(1, 1, 6, 1, 31, 11, 2, 8, 5, 8, false, 2),
            ],
        ),
        layer_b: layer(
            4,
            3,
            [
                op(5, -2, 26, 1, 31, 15, 4, 11, 6, 10, false, 2),
                op(2, 2, 8, 1, 31, 12, 3, 9, 6, 8, false, 2),
                op(9, 1, 28, 1, 31, 16, 4, 12, 6, 10, false, 2),
                op(4, -1, 10, 1, 31, 13, 3, 9, 5, 8, false, 2),
            ],
        ),
        stack_mix: 0.45,
        layer_b_detune_ct: 9.0,
        layer_b_semi: 12,
        lfo_rate: 2,
        lfo_fms: 1,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.55,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.25,
        delay_mix: 0.28,
        reverb_mix: 0.34,
        master_gain: 0.80,
    },
    // 1: Slap Console Bass — punchy 16-bit dual-2op slap bass
    Fm4Preset {
        name: "Slap Console Bass",
        category: "Bass",
        layer_a: layer(
            4,
            6,
            [
                op(1, 0, 18, 1, 31, 18, 4, 6, 8, 0, false, 4),
                op(1, 0, 0, 0, 31, 11, 2, 4, 8, 0, false, 2),
                op(3, 1, 16, 2, 31, 22, 10, 8, 9, 0, false, 5),
                op(1, -1, 4, 0, 31, 12, 3, 5, 8, 0, false, 2),
            ],
        ),
        layer_b: layer(
            4,
            5,
            [
                op(2, 1, 22, 1, 31, 20, 6, 6, 8, 0, false, 4),
                op(1, -1, 4, 0, 31, 12, 2, 4, 8, 0, false, 2),
                op(4, 0, 26, 2, 31, 24, 12, 8, 9, 0, false, 4),
                op(1, 1, 6, 0, 31, 12, 3, 5, 8, 0, false, 2),
            ],
        ),
        stack_mix: 0.22,
        layer_b_detune_ct: 5.0,
        layer_b_semi: 0,
        lfo_rate: 1,
        lfo_fms: 0,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.72,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.08,
        psg_octave: -1,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.08,
        delay_mix: 0.0,
        reverb_mix: 0.08,
        master_gain: 0.84,
    },
    // 2: Electric Slap Funk — Alg 2 complex percussive slap funk bass
    Fm4Preset {
        name: "Electric Slap Funk",
        category: "Bass",
        layer_a: layer(
            2,
            5,
            [
                op(2, 0, 24, 1, 31, 19, 8, 5, 9, 0, false, 4),
                op(5, 2, 28, 2, 31, 24, 12, 10, 10, 0, false, 5),
                op(1, -1, 20, 1, 31, 15, 5, 4, 9, 0, false, 3),
                op(1, 0, 0, 0, 31, 10, 2, 4, 8, 0, false, 2),
            ],
        ),
        layer_b: layer(
            2,
            4,
            [
                op(2, 1, 28, 1, 31, 19, 8, 5, 9, 0, false, 4),
                op(4, -2, 30, 2, 31, 24, 12, 10, 10, 0, false, 5),
                op(1, 1, 22, 1, 31, 15, 5, 4, 9, 0, false, 3),
                op(1, 0, 4, 0, 31, 10, 2, 4, 8, 0, false, 2),
            ],
        ),
        stack_mix: 0.18,
        layer_b_detune_ct: -6.0,
        layer_b_semi: 0,
        lfo_rate: 2,
        lfo_fms: 0,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.65,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.12,
        delay_mix: 0.05,
        reverb_mix: 0.10,
        master_gain: 0.84,
    },
    // 3: 16-Bit Brass Stab — classic 16-bit console brass fanfare
    Fm4Preset {
        name: "16-Bit Brass Stab",
        category: "Brass",
        layer_a: layer(
            5,
            6,
            [
                op(1, 0, 22, 1, 22, 12, 3, 2, 7, 0, false, 4),
                op(1, -2, 4, 0, 26, 9, 1, 2, 7, 0, false, 2),
                op(1, 2, 4, 0, 25, 10, 1, 2, 7, 0, false, 2),
                op(2, 0, 12, 0, 24, 11, 2, 3, 7, 0, false, 3),
            ],
        ),
        layer_b: layer(
            5,
            6,
            [
                op(1, 1, 24, 1, 21, 12, 3, 2, 7, 0, false, 4),
                op(1, -3, 6, 0, 25, 9, 1, 2, 7, 0, false, 2),
                op(1, 3, 6, 0, 24, 10, 1, 2, 7, 0, false, 2),
                op(2, -1, 14, 0, 23, 11, 2, 3, 7, 0, false, 3),
            ],
        ),
        stack_mix: 0.50,
        layer_b_detune_ct: 11.0,
        layer_b_semi: 0,
        lfo_rate: 2,
        lfo_fms: 1,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.60,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.24,
        delay_mix: 0.12,
        reverb_mix: 0.22,
        master_gain: 0.80,
    },
    // 4: Crystal 4-Op E-Piano — glassy tine + warm body
    Fm4Preset {
        name: "Crystal 4-Op E-Piano",
        category: "Keys",
        layer_a: layer(
            4,
            2,
            [
                op(1, 0, 28, 1, 31, 12, 3, 4, 7, 0, false, 4),
                op(1, -1, 2, 1, 31, 8, 2, 4, 7, 0, true, 2),
                op(14, 1, 32, 2, 31, 18, 8, 8, 8, 0, false, 5),
                op(1, 1, 6, 1, 31, 9, 2, 5, 7, 0, true, 2),
            ],
        ),
        layer_b: layer(
            4,
            1,
            [
                op(2, 1, 34, 1, 31, 13, 4, 4, 7, 0, false, 4),
                op(1, 2, 8, 1, 31, 8, 2, 4, 7, 0, true, 2),
                op(7, -1, 36, 2, 31, 16, 6, 7, 8, 0, false, 4),
                op(1, -2, 8, 1, 31, 9, 2, 5, 7, 0, true, 2),
            ],
        ),
        stack_mix: 0.38,
        layer_b_detune_ct: 6.0,
        layer_b_semi: 0,
        lfo_rate: 1,
        lfo_fms: 0,
        lfo_ams: 1,
        dac_mode: Fm4DacMode::Crisp12Bit,
        ladder_grit: 0.25,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.35,
        delay_mix: 0.16,
        reverb_mix: 0.24,
        master_gain: 0.80,
    },
    // 5: Emerald Zone Lead — bright upbeat 16-bit melody synth lead
    Fm4Preset {
        name: "Emerald Zone Lead",
        category: "Lead",
        layer_a: layer(
            4,
            6,
            [
                op(2, 0, 20, 1, 31, 14, 3, 2, 7, 0, false, 3),
                op(1, -1, 0, 0, 31, 9, 1, 2, 7, 0, false, 2),
                op(3, 1, 26, 1, 31, 16, 5, 3, 7, 0, false, 3),
                op(1, 1, 4, 0, 31, 9, 1, 2, 7, 0, false, 2),
            ],
        ),
        layer_b: layer(
            4,
            5,
            [
                op(2, 2, 24, 1, 31, 14, 3, 2, 7, 0, false, 3),
                op(1, 2, 4, 0, 31, 9, 1, 2, 7, 0, false, 2),
                op(4, -1, 30, 1, 31, 16, 5, 3, 7, 0, false, 3),
                op(2, -1, 10, 0, 31, 9, 2, 2, 7, 0, false, 2),
            ],
        ),
        stack_mix: 0.42,
        layer_b_detune_ct: 8.0,
        layer_b_semi: 0,
        lfo_rate: 3,
        lfo_fms: 2,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.65,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.15,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.22,
        delay_mix: 0.18,
        reverb_mix: 0.18,
        master_gain: 0.80,
    },
    // 6: Chemical Synth Bass — deep metallic serial 4-op FM synth bass
    Fm4Preset {
        name: "Chemical Synth Bass",
        category: "Bass",
        layer_a: layer(
            0,
            6,
            [
                op(1, 0, 24, 1, 31, 16, 5, 4, 8, 0, false, 3),
                op(2, 1, 22, 1, 31, 18, 6, 4, 8, 0, false, 4),
                op(1, -1, 18, 1, 31, 14, 3, 3, 8, 0, false, 3),
                op(1, 0, 0, 0, 31, 10, 2, 3, 8, 0, false, 1),
            ],
        ),
        layer_b: layer(
            4,
            5,
            [
                op(1, 0, 26, 1, 31, 16, 5, 4, 8, 0, false, 3),
                op(0, 0, 6, 0, 31, 10, 2, 3, 8, 0, false, 1),
                op(2, 1, 24, 1, 31, 18, 6, 4, 8, 0, false, 3),
                op(1, -1, 4, 0, 31, 10, 2, 3, 8, 0, false, 1),
            ],
        ),
        stack_mix: 0.30,
        layer_b_detune_ct: 4.0,
        layer_b_semi: 0,
        lfo_rate: 2,
        lfo_fms: 0,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.78,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.12,
        psg_octave: -1,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.10,
        delay_mix: 0.0,
        reverb_mix: 0.08,
        master_gain: 0.84,
    },
    // 7: Metallic Boss Organ — 4-op additive/hybrid aggressive rock organ
    Fm4Preset {
        name: "Metallic Boss Organ",
        category: "Organ",
        layer_a: layer(
            6,
            7,
            [
                op(1, 0, 20, 0, 31, 8, 1, 0, 9, 0, false, 2),
                op(1, -1, 2, 0, 31, 6, 0, 0, 9, 0, false, 1),
                op(2, 1, 8, 0, 31, 6, 0, 0, 9, 0, false, 1),
                op(4, -2, 12, 0, 31, 6, 0, 0, 9, 0, false, 1),
            ],
        ),
        layer_b: layer(
            7,
            4,
            [
                op(1, 1, 6, 0, 31, 6, 0, 0, 9, 0, false, 1),
                op(3, -1, 10, 0, 31, 6, 0, 0, 9, 0, false, 1),
                op(6, 2, 14, 0, 31, 6, 0, 0, 9, 0, false, 1),
                op(8, -2, 18, 0, 31, 6, 0, 0, 9, 0, false, 1),
            ],
        ),
        stack_mix: 0.45,
        layer_b_detune_ct: 10.0,
        layer_b_semi: 0,
        lfo_rate: 4,
        lfo_fms: 2,
        lfo_ams: 1,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.70,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.30,
        delay_mix: 0.14,
        reverb_mix: 0.24,
        master_gain: 0.80,
    },
    // 8: Distorted FM Guitar — high-feedback Alg 0 crunchy 16-bit lead guitar
    Fm4Preset {
        name: "Distorted FM Guitar",
        category: "Guitar",
        layer_a: layer(
            0,
            7,
            [
                op(1, 0, 14, 1, 31, 14, 3, 3, 7, 0, false, 3),
                op(1, 1, 16, 1, 31, 12, 2, 3, 7, 0, false, 3),
                op(2, -1, 20, 1, 31, 15, 4, 3, 7, 0, false, 3),
                op(1, 0, 0, 0, 31, 9, 1, 2, 7, 0, false, 2),
            ],
        ),
        layer_b: layer(
            0,
            7,
            [
                op(1, -1, 16, 1, 31, 14, 3, 3, 7, 0, false, 3),
                op(2, 1, 18, 1, 31, 12, 2, 3, 7, 0, false, 3),
                op(1, 1, 20, 1, 31, 15, 4, 3, 7, 0, false, 3),
                op(1, 0, 2, 0, 31, 9, 1, 2, 7, 0, false, 2),
            ],
        ),
        stack_mix: 0.40,
        layer_b_detune_ct: 12.0,
        layer_b_semi: 0,
        lfo_rate: 3,
        lfo_fms: 2,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.85,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.25,
        delay_mix: 0.20,
        reverb_mix: 0.22,
        master_gain: 0.80,
    },
    // 9: Starlight Dual Stack — massive wide stereo A+B 16-bit synth pad
    Fm4Preset {
        name: "Starlight Dual Stack",
        category: "Pad",
        layer_a: layer(
            4,
            4,
            [
                op(2, -1, 26, 0, 16, 8, 2, 1, 5, 0, true, 2),
                op(1, -2, 2, 0, 15, 6, 1, 1, 5, 0, false, 1),
                op(4, 2, 30, 0, 17, 10, 3, 1, 5, 0, true, 2),
                op(1, 2, 4, 0, 14, 6, 1, 1, 5, 0, false, 1),
            ],
        ),
        layer_b: layer(
            5,
            3,
            [
                op(2, 1, 28, 0, 15, 8, 2, 1, 5, 0, true, 2),
                op(1, -3, 6, 0, 14, 6, 1, 1, 5, 0, false, 1),
                op(2, 3, 8, 0, 15, 6, 1, 1, 5, 0, false, 1),
                op(3, 0, 14, 0, 16, 7, 2, 1, 5, 0, false, 1),
            ],
        ),
        stack_mix: 0.85,
        layer_b_detune_ct: 14.0,
        layer_b_semi: 0,
        lfo_rate: 0,
        lfo_fms: 1,
        lfo_ams: 1,
        dac_mode: Fm4DacMode::Model2Clean,
        ladder_grit: 0.30,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.45,
        delay_mix: 0.25,
        reverb_mix: 0.38,
        master_gain: 0.78,
    },
    // 10: Cyber Pluck Arp — snappy 16-step chiptune arpeggiator synth
    Fm4Preset {
        name: "Cyber Pluck Arp",
        category: "Arp",
        layer_a: layer(
            4,
            5,
            [
                op(2, 0, 18, 1, 31, 19, 8, 6, 9, 0, false, 4),
                op(1, -1, 0, 0, 31, 14, 5, 5, 8, 0, false, 2),
                op(4, 1, 22, 1, 31, 21, 9, 6, 9, 0, false, 4),
                op(1, 1, 4, 0, 31, 14, 5, 5, 8, 0, false, 2),
            ],
        ),
        layer_b: layer(
            4,
            4,
            [
                op(3, 1, 24, 1, 31, 20, 8, 6, 9, 0, false, 3),
                op(2, -1, 6, 0, 31, 14, 5, 5, 8, 0, false, 2),
                op(5, -1, 28, 1, 31, 21, 9, 6, 9, 0, false, 3),
                op(2, 1, 8, 0, 31, 14, 5, 5, 8, 0, false, 2),
            ],
        ),
        stack_mix: 0.35,
        layer_b_detune_ct: 7.0,
        layer_b_semi: 0,
        lfo_rate: 2,
        lfo_fms: 0,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.55,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.18,
        psg_octave: 1,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 4, // 16-step Chord16 chiptune arp!
        chorus_mix: 0.20,
        delay_mix: 0.28,
        reverb_mix: 0.22,
        master_gain: 0.80,
    },
    // 11: Chime Choir Pad — ethereal metallic vocal-like 4-op pad
    Fm4Preset {
        name: "Chime Choir Pad",
        category: "Pad",
        layer_a: layer(
            5,
            3,
            [
                op(3, 0, 28, 0, 15, 8, 2, 1, 5, 0, true, 2),
                op(1, -2, 4, 0, 14, 6, 1, 1, 5, 0, false, 1),
                op(2, 2, 8, 0, 15, 7, 1, 1, 5, 0, false, 1),
                op(5, -1, 16, 0, 16, 9, 3, 2, 5, 0, true, 2),
            ],
        ),
        layer_b: layer(
            4,
            2,
            [
                op(4, 1, 32, 0, 16, 8, 2, 1, 5, 0, true, 2),
                op(1, 2, 6, 0, 15, 6, 1, 1, 5, 0, false, 1),
                op(7, -1, 34, 0, 17, 10, 3, 2, 5, 0, true, 2),
                op(2, -2, 10, 0, 15, 7, 2, 1, 5, 0, false, 1),
            ],
        ),
        stack_mix: 0.65,
        layer_b_detune_ct: 11.0,
        layer_b_semi: 0,
        lfo_rate: 1,
        lfo_fms: 1,
        lfo_ams: 1,
        dac_mode: Fm4DacMode::Crisp12Bit,
        ladder_grit: 0.20,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.42,
        delay_mix: 0.24,
        reverb_mix: 0.42,
        master_gain: 0.78,
    },
    // 12: Arcade Punch Brass — Alg 1 dual-modulator thick arcade brass
    Fm4Preset {
        name: "Arcade Punch Brass",
        category: "Brass",
        layer_a: layer(
            1,
            6,
            [
                op(1, -1, 24, 1, 25, 13, 3, 2, 7, 0, false, 4),
                op(2, 1, 26, 1, 27, 14, 4, 2, 7, 0, false, 4),
                op(1, 0, 18, 1, 28, 11, 2, 2, 7, 0, false, 3),
                op(1, 0, 0, 0, 30, 8, 1, 2, 7, 0, false, 2),
            ],
        ),
        layer_b: layer(
            1,
            5,
            [
                op(1, 2, 26, 1, 24, 13, 3, 2, 7, 0, false, 4),
                op(2, -2, 28, 1, 26, 14, 4, 2, 7, 0, false, 4),
                op(1, 1, 20, 1, 27, 11, 2, 2, 7, 0, false, 3),
                op(1, -1, 2, 0, 29, 8, 1, 2, 7, 0, false, 2),
            ],
        ),
        stack_mix: 0.48,
        layer_b_detune_ct: 9.0,
        layer_b_semi: 0,
        lfo_rate: 2,
        lfo_fms: 1,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.65,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.22,
        delay_mix: 0.12,
        reverb_mix: 0.18,
        master_gain: 0.82,
    },
    // 13: Deep Sub FM Bass — 0.5x sub-octave harmonic anchor
    Fm4Preset {
        name: "Deep Sub FM Bass",
        category: "Bass",
        layer_a: layer(
            4,
            3,
            [
                op(0, 0, 26, 0, 31, 14, 4, 3, 7, 0, false, 3),
                op(0, 0, 0, 0, 31, 8, 1, 2, 7, 0, false, 1),
                op(1, 1, 30, 1, 31, 16, 6, 4, 7, 0, false, 3),
                op(1, -1, 8, 0, 31, 10, 2, 3, 7, 0, false, 2),
            ],
        ),
        layer_b: layer(
            4,
            2,
            [
                op(1, 0, 32, 0, 31, 14, 4, 3, 7, 0, false, 2),
                op(0, 1, 4, 0, 31, 8, 1, 2, 7, 0, false, 1),
                op(2, -1, 34, 1, 31, 16, 6, 4, 7, 0, false, 2),
                op(1, 1, 10, 0, 31, 10, 2, 3, 7, 0, false, 2),
            ],
        ),
        stack_mix: 0.18,
        layer_b_detune_ct: 3.0,
        layer_b_semi: 0,
        lfo_rate: 0,
        lfo_fms: 0,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model2Clean,
        ladder_grit: 0.25,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.0,
        psg_octave: -1,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.05,
        delay_mix: 0.0,
        reverb_mix: 0.06,
        master_gain: 0.85,
    },
    // 14: Retro FM Strings — warm detuned bow-like 4-op strings
    Fm4Preset {
        name: "Retro FM Strings",
        category: "Strings",
        layer_a: layer(
            5,
            5,
            [
                op(1, 0, 24, 0, 15, 7, 1, 1, 5, 0, false, 2),
                op(1, -2, 4, 0, 16, 6, 1, 1, 5, 0, false, 1),
                op(1, 2, 4, 0, 15, 6, 1, 1, 5, 0, false, 1),
                op(2, -1, 12, 0, 17, 7, 2, 1, 5, 0, false, 2),
            ],
        ),
        layer_b: layer(
            5,
            5,
            [
                op(1, 1, 26, 0, 14, 7, 1, 1, 5, 0, false, 2),
                op(1, -3, 6, 0, 15, 6, 1, 1, 5, 0, false, 1),
                op(1, 3, 6, 0, 16, 6, 1, 1, 5, 0, false, 1),
                op(2, 1, 14, 0, 15, 7, 2, 1, 5, 0, false, 2),
            ],
        ),
        stack_mix: 0.65,
        layer_b_detune_ct: 12.0,
        layer_b_semi: 0,
        lfo_rate: 1,
        lfo_fms: 2,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.45,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.42,
        delay_mix: 0.14,
        reverb_mix: 0.34,
        master_gain: 0.78,
    },
    // 15: Neon Synth Clav — Alg 3 biting funky keyboard clav
    Fm4Preset {
        name: "Neon Synth Clav",
        category: "Keys",
        layer_a: layer(
            3,
            5,
            [
                op(3, 0, 22, 1, 31, 18, 7, 6, 9, 0, false, 4),
                op(1, 1, 20, 1, 31, 16, 5, 5, 9, 0, false, 3),
                op(4, -1, 24, 2, 31, 20, 9, 7, 9, 0, false, 4),
                op(1, 0, 0, 1, 31, 13, 4, 5, 9, 0, false, 2),
            ],
        ),
        layer_b: layer(
            3,
            4,
            [
                op(3, 1, 26, 1, 31, 18, 7, 6, 9, 0, false, 4),
                op(1, -1, 22, 1, 31, 16, 5, 5, 9, 0, false, 3),
                op(5, 1, 28, 2, 31, 20, 9, 7, 9, 0, false, 4),
                op(1, 1, 4, 1, 31, 13, 4, 5, 9, 0, false, 2),
            ],
        ),
        stack_mix: 0.25,
        layer_b_detune_ct: 6.0,
        layer_b_semi: 0,
        lfo_rate: 2,
        lfo_fms: 0,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.60,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.16,
        delay_mix: 0.10,
        reverb_mix: 0.14,
        master_gain: 0.82,
    },
    // 16: Steel Drum 16-Bit — bright island FM mallet percussion
    Fm4Preset {
        name: "Steel Drum 16-Bit",
        category: "Mallet",
        layer_a: layer(
            4,
            3,
            [
                op(3, 2, 22, 1, 31, 17, 7, 7, 8, 0, false, 4),
                op(1, 0, 0, 1, 31, 12, 5, 6, 7, 0, false, 2),
                op(6, -2, 26, 2, 31, 20, 9, 8, 8, 0, false, 4),
                op(2, 1, 8, 1, 31, 14, 6, 7, 7, 0, false, 2),
            ],
        ),
        layer_b: layer(
            4,
            2,
            [
                op(4, -2, 28, 1, 31, 18, 7, 7, 8, 0, false, 4),
                op(1, 2, 6, 1, 31, 12, 5, 6, 7, 0, false, 2),
                op(5, 2, 30, 2, 31, 20, 9, 8, 8, 0, false, 4),
                op(2, -1, 10, 1, 31, 14, 6, 7, 7, 0, false, 2),
            ],
        ),
        stack_mix: 0.30,
        layer_b_detune_ct: 8.0,
        layer_b_semi: 0,
        lfo_rate: 1,
        lfo_fms: 0,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.50,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.18,
        delay_mix: 0.16,
        reverb_mix: 0.24,
        master_gain: 0.82,
    },
    // 17: SSG-EG Rhythmic Pad — hardware alternating triangle SSG-EG pulsing pad
    Fm4Preset {
        name: "SSG-EG Rhythmic Pad",
        category: "Pad",
        layer_a: layer(
            6,
            5,
            [
                op(2, 0, 18, 0, 31, 11, 3, 9, 6, 10, false, 2),
                op(1, -1, 4, 0, 24, 9, 2, 8, 6, 10, false, 1),
                op(2, 2, 10, 0, 24, 10, 2, 9, 6, 14, false, 1),
                op(1, 1, 6, 0, 22, 8, 1, 7, 6, 10, false, 1),
            ],
        ),
        layer_b: layer(
            5,
            4,
            [
                op(3, -1, 24, 0, 31, 12, 3, 10, 6, 10, false, 2),
                op(1, 2, 8, 0, 24, 9, 2, 8, 6, 10, false, 1),
                op(2, -2, 10, 0, 24, 10, 2, 9, 6, 14, false, 1),
                op(4, 1, 16, 0, 24, 11, 3, 10, 6, 10, false, 1),
            ],
        ),
        stack_mix: 0.55,
        layer_b_detune_ct: 10.0,
        layer_b_semi: 0,
        lfo_rate: 2,
        lfo_fms: 1,
        lfo_ams: 1,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.55,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.35,
        delay_mix: 0.28,
        reverb_mix: 0.34,
        master_gain: 0.78,
    },
    // 18: Dark Dungeon Drone — sinister beating low-register 4-op drone
    Fm4Preset {
        name: "Dark Dungeon Drone",
        category: "FX",
        layer_a: layer(
            0,
            6,
            [
                op(0, -3, 22, 0, 14, 6, 1, 0, 4, 0, true, 2),
                op(1, 3, 20, 0, 16, 7, 2, 0, 4, 0, false, 2),
                op(2, -2, 24, 0, 15, 8, 2, 0, 4, 0, true, 2),
                op(0, 1, 2, 0, 14, 5, 1, 0, 4, 0, false, 1),
            ],
        ),
        layer_b: layer(
            1,
            5,
            [
                op(0, 3, 24, 0, 13, 6, 1, 0, 4, 0, true, 2),
                op(3, -3, 26, 0, 15, 7, 2, 0, 4, 0, true, 2),
                op(1, 2, 22, 0, 14, 7, 2, 0, 4, 0, false, 2),
                op(1, -2, 6, 0, 13, 5, 1, 0, 4, 0, false, 1),
            ],
        ),
        stack_mix: 0.70,
        layer_b_detune_ct: -16.0,
        layer_b_semi: -12,
        lfo_rate: 0,
        lfo_fms: 2,
        lfo_ams: 2,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.80,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.12,
        psg_octave: -2,
        psg_noise_mix: 0.10,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.38,
        delay_mix: 0.30,
        reverb_mix: 0.45,
        master_gain: 0.78,
    },
    // 19: Laser Zap FX — classic arcade sci-fi FM + PSG zap
    Fm4Preset {
        name: "Laser Zap FX",
        category: "FX",
        layer_a: layer(
            0,
            7,
            [
                op(7, 3, 10, 2, 31, 22, 9, 10, 10, 8, false, 3),
                op(5, -3, 14, 2, 31, 20, 8, 9, 10, 10, false, 3),
                op(3, 2, 16, 1, 31, 18, 7, 8, 9, 0, false, 3),
                op(1, 0, 0, 1, 31, 16, 6, 8, 9, 0, false, 1),
            ],
        ),
        layer_b: layer(
            4,
            6,
            [
                op(9, -2, 16, 2, 31, 22, 10, 10, 10, 8, false, 3),
                op(2, 2, 4, 1, 31, 17, 7, 8, 9, 0, false, 2),
                op(6, 1, 20, 2, 31, 21, 9, 9, 10, 10, false, 3),
                op(1, -2, 4, 1, 31, 16, 6, 8, 9, 0, false, 2),
            ],
        ),
        stack_mix: 0.40,
        layer_b_detune_ct: 22.0,
        layer_b_semi: 7,
        lfo_rate: 7,
        lfo_fms: 5,
        lfo_ams: 1,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.85,
        console_filter: Fm4ConsoleFilter::Bypass,
        psg_mix: 0.25,
        psg_octave: 1,
        psg_noise_mix: 0.25,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.15,
        delay_mix: 0.26,
        reverb_mix: 0.20,
        master_gain: 0.80,
    },
    // 20: Warm Analog 4-Op — lush polyphonic 16-bit polysynth
    Fm4Preset {
        name: "Warm Analog 4-Op",
        category: "Synth",
        layer_a: layer(
            4,
            5,
            [
                op(1, -1, 24, 0, 26, 11, 2, 2, 6, 0, false, 3),
                op(1, -2, 2, 0, 28, 9, 1, 1, 6, 0, false, 2),
                op(1, 2, 26, 0, 25, 12, 3, 2, 6, 0, false, 3),
                op(1, 1, 2, 0, 28, 9, 1, 1, 6, 0, false, 2),
            ],
        ),
        layer_b: layer(
            4,
            4,
            [
                op(1, 2, 26, 0, 25, 11, 2, 2, 6, 0, false, 3),
                op(1, 3, 4, 0, 27, 9, 1, 1, 6, 0, false, 2),
                op(2, -1, 30, 0, 24, 12, 3, 2, 6, 0, false, 3),
                op(1, -3, 4, 0, 27, 9, 1, 1, 6, 0, false, 2),
            ],
        ),
        stack_mix: 0.62,
        layer_b_detune_ct: 11.0,
        layer_b_semi: 0,
        lfo_rate: 1,
        lfo_fms: 1,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.50,
        console_filter: Fm4ConsoleFilter::ConsoleModel1,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.36,
        delay_mix: 0.16,
        reverb_mix: 0.24,
        master_gain: 0.80,
    },
    // 21: PSG + FM Hybrid Lead — bold square-wave PSG layered with bright FM
    Fm4Preset {
        name: "PSG + FM Hybrid Lead",
        category: "Lead",
        layer_a: layer(
            4,
            5,
            [
                op(2, 0, 22, 1, 31, 13, 3, 2, 8, 0, false, 3),
                op(1, -1, 2, 0, 31, 9, 1, 2, 8, 0, false, 2),
                op(4, 1, 28, 1, 31, 15, 4, 2, 8, 0, false, 3),
                op(1, 1, 4, 0, 31, 9, 1, 2, 8, 0, false, 2),
            ],
        ),
        layer_b: layer(
            4,
            4,
            [
                op(2, 1, 26, 1, 31, 13, 3, 2, 8, 0, false, 3),
                op(2, -1, 8, 0, 31, 9, 1, 2, 8, 0, false, 2),
                op(3, -1, 30, 1, 31, 15, 4, 2, 8, 0, false, 3),
                op(1, 2, 6, 0, 31, 9, 1, 2, 8, 0, false, 2),
            ],
        ),
        stack_mix: 0.30,
        layer_b_detune_ct: 7.0,
        layer_b_semi: 0,
        lfo_rate: 3,
        lfo_fms: 2,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.65,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.52,
        psg_octave: 0,
        psg_noise_mix: 0.04,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.20,
        delay_mix: 0.18,
        reverb_mix: 0.16,
        master_gain: 0.80,
    },
    // 22: 8-Bit DAC Hit Kit — synthesized 11/22 kHz crunchy 8-bit console drums
    Fm4Preset {
        name: "8-Bit DAC Hit Kit",
        category: "Drums",
        layer_a: layer(
            4,
            7,
            [
                op(3, 2, 16, 2, 31, 24, 12, 12, 11, 0, false, 4),
                op(1, 0, 12, 1, 31, 20, 10, 10, 10, 0, false, 2),
                op(7, -2, 20, 2, 31, 25, 13, 12, 11, 0, false, 4),
                op(2, 1, 14, 1, 31, 21, 10, 10, 10, 0, false, 2),
            ],
        ),
        layer_b: layer(
            4,
            6,
            [
                op(2, -1, 20, 2, 31, 24, 12, 12, 11, 0, false, 3),
                op(1, 1, 16, 1, 31, 20, 10, 10, 10, 0, false, 2),
                op(5, 2, 24, 2, 31, 25, 13, 12, 11, 0, false, 3),
                op(1, -1, 16, 1, 31, 21, 10, 10, 10, 0, false, 2),
            ],
        ),
        stack_mix: 0.15,
        layer_b_detune_ct: 0.0,
        layer_b_semi: 0,
        lfo_rate: 0,
        lfo_fms: 0,
        lfo_ams: 0,
        dac_mode: Fm4DacMode::Model1Ladder,
        ladder_grit: 0.80,
        console_filter: Fm4ConsoleFilter::ConsoleModel2,
        psg_mix: 0.12,
        psg_octave: 0,
        psg_noise_mix: 0.40,
        dac_drum_mode: true,
        arp_mode: 0,
        chorus_mix: 0.0,
        delay_mix: 0.08,
        reverb_mix: 0.14,
        master_gain: 0.85,
    },
    // 23: Velvet FM Bell — pure crystalline 4-op bell with lush tail
    Fm4Preset {
        name: "Velvet FM Bell",
        category: "Bell",
        layer_a: layer(
            3,
            2,
            [
                op(7, 1, 28, 1, 31, 15, 5, 5, 6, 0, false, 4),
                op(2, -1, 24, 1, 31, 13, 4, 4, 6, 0, false, 3),
                op(11, -2, 30, 2, 31, 17, 6, 6, 6, 0, false, 4),
                op(1, 0, 0, 1, 31, 9, 3, 4, 5, 0, true, 2),
            ],
        ),
        layer_b: layer(
            4,
            1,
            [
                op(5, -1, 32, 1, 31, 15, 5, 5, 6, 0, false, 3),
                op(2, 2, 8, 1, 31, 10, 3, 4, 5, 0, true, 2),
                op(9, 2, 34, 2, 31, 17, 6, 6, 6, 0, false, 3),
                op(1, -2, 8, 1, 31, 9, 3, 4, 5, 0, true, 2),
            ],
        ),
        stack_mix: 0.45,
        layer_b_detune_ct: 7.0,
        layer_b_semi: 12,
        lfo_rate: 1,
        lfo_fms: 1,
        lfo_ams: 1,
        dac_mode: Fm4DacMode::Clean16Bit,
        ladder_grit: 0.0,
        console_filter: Fm4ConsoleFilter::Bypass,
        psg_mix: 0.0,
        psg_octave: 0,
        psg_noise_mix: 0.0,
        dac_drum_mode: false,
        arp_mode: 0,
        chorus_mix: 0.28,
        delay_mix: 0.24,
        reverb_mix: 0.36,
        master_gain: 0.80,
    },
];

// ============================================================================
// Internal 4-Op Envelope Generator (with SSG-EG) & Operator State
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EgStage {
    Off,
    Attack,
    Decay1,
    Decay2,
    Release,
}

/// Compute hardware EG attenuation increment per native EG clock (`OPN_EG_CLOCK_HZ`).
#[inline]
fn eg_rate_step(rate: u8, ksr: u8) -> f32 {
    if rate == 0 {
        return 0.0;
    }
    let eff = ((rate as u32) * 2 + (ksr as u32)).min(63);
    let mantissa = (4 + (eff & 3)) as f32;
    let octave = eff >> 2;
    if octave < 12 {
        let denom = (1u32 << (13 - octave)) as f32;
        mantissa / denom
    } else {
        let mult = (1u32 << (octave - 12)) as f32;
        mantissa * mult * 0.5
    }
}

#[derive(Debug, Clone, Copy)]
struct Fm4OpState {
    phase: f32, // [0.0, 1024.0) representing 10-bit phase accumulator
    stage: EgStage,
    atten: f32, // [0.0, 1023.0] in 10-bit EG units (0 = 0 dB, 1023 = -96 dB)
    ssg_inverted: bool,
    ssg_held: bool,
    ksr: u8,
    vel_atten: f32,
}

impl Fm4OpState {
    const fn new() -> Self {
        Self {
            phase: 0.0,
            stage: EgStage::Off,
            atten: 1023.0,
            ssg_inverted: false,
            ssg_held: false,
            ksr: 0,
            vel_atten: 0.0,
        }
    }

    fn clear(&mut self) {
        self.phase = 0.0;
        self.stage = EgStage::Off;
        self.atten = 1023.0;
        self.ssg_inverted = false;
        self.ssg_held = false;
        self.ksr = 0;
        self.vel_atten = 0.0;
    }

    fn note_on(&mut self, cfg: &Fm4OpPreset, note: u8, velocity: f32) {
        self.phase = 0.0;
        let keycode = ((note.saturating_sub(12) as usize) / 3).min(31) as u8;
        self.ksr = keycode >> (3 - cfg.rs.min(3));
        let vel = velocity.clamp(0.05, 1.0);
        // Velocity attenuation scaled by `vel_sens` (0..=7)
        self.vel_atten = (1.0 - vel) * (cfg.vel_sens as f32) * 34.0;

        let ssg_en = (cfg.ssg_eg & 0x08) != 0;
        let ssg_att = (cfg.ssg_eg & 0x04) != 0;
        self.ssg_inverted = ssg_en && ssg_att;
        self.ssg_held = false;

        let eff_ar = ((cfg.ar as u32) * 2 + self.ksr as u32).min(63);
        if eff_ar >= 60 {
            self.atten = 0.0;
            self.stage = EgStage::Decay1;
        } else {
            self.atten = 512.0; // Punchy fast start from -48 dB
            self.stage = EgStage::Attack;
        }
    }

    fn note_off(&mut self) {
        if self.stage != EgStage::Off {
            if self.ssg_inverted {
                // On hardware release, fold inverted SSG level cleanly before decaying out
                self.atten = (512.0 - self.atten).clamp(0.0, 1023.0);
                self.ssg_inverted = false;
            }
            self.ssg_held = false;
            self.stage = EgStage::Release;
        }
    }

    #[inline]
    fn step_eg(&mut self, cfg: &Fm4OpPreset, eg_dt: f32) -> f32 {
        let ssg_en = (cfg.ssg_eg & 0x08) != 0;
        let ssg_alt = (cfg.ssg_eg & 0x02) != 0;
        let ssg_hold = (cfg.ssg_eg & 0x01) != 0;
        let ssg_speed = if ssg_en { 4.0 } else { 1.0 };

        match self.stage {
            EgStage::Off => {
                self.atten = 1023.0;
            }
            EgStage::Attack => {
                let step = eg_rate_step(cfg.ar, self.ksr) * eg_dt;
                if step <= 0.0 {
                    // Hold if AR == 0
                } else {
                    // Authentic convex exponential OPN2 attack curve (exact SR-invariant step)
                    let exp_factor = 1.0 - (-0.21875 * step).exp();
                    let delta = ((self.atten + 16.0) * exp_factor).max(step * 1.5);
                    self.atten -= delta;
                    if self.atten <= 0.0 {
                        self.atten = 0.0;
                        self.stage = EgStage::Decay1;
                    }
                }
            }
            EgStage::Decay1 => {
                let sl_atten = if cfg.sl >= 15 {
                    992.0
                } else {
                    (cfg.sl as f32) * 32.0
                };
                if !self.ssg_held {
                    let step = eg_rate_step(cfg.d1r, self.ksr) * eg_dt * ssg_speed;
                    self.atten += step;
                }
                if self.atten >= sl_atten {
                    self.atten = self.atten.min(1023.0);
                    self.stage = EgStage::Decay2;
                }
            }
            EgStage::Decay2 => {
                if !self.ssg_held {
                    let step = eg_rate_step(cfg.d2r, self.ksr) * eg_dt * ssg_speed;
                    self.atten += step;
                }
                if self.atten >= 1023.0 && !ssg_en {
                    self.atten = 1023.0;
                }
            }
            EgStage::Release => {
                let rr_rate = (cfg.rr.min(15) * 2) + 1;
                let step = eg_rate_step(rr_rate, self.ksr) * eg_dt;
                self.atten += step;
                if self.atten >= 1023.0 {
                    self.atten = 1023.0;
                    self.stage = EgStage::Off;
                }
            }
        }

        // SSG-EG cycle boundary at 0x200 (512.0) during active key-on phases
        if ssg_en
            && !self.ssg_held
            && matches!(self.stage, EgStage::Decay1 | EgStage::Decay2)
            && self.atten >= 512.0
        {
            if ssg_hold {
                if ssg_alt {
                    self.ssg_inverted = !self.ssg_inverted;
                }
                self.atten = 512.0;
                self.ssg_held = true;
            } else {
                if ssg_alt {
                    self.ssg_inverted = !self.ssg_inverted;
                }
                let overshoot = (self.atten - 512.0).clamp(0.0, 511.0);
                let eff_ar = ((cfg.ar as u32) * 2 + self.ksr as u32).min(63);
                if eff_ar >= 60 {
                    self.atten = overshoot;
                    self.stage = EgStage::Decay1;
                } else {
                    self.atten = 512.0;
                    self.stage = EgStage::Attack;
                }
            }
        }

        if self.stage == EgStage::Off {
            1023.0
        } else if ssg_en && self.ssg_inverted {
            (512.0 - self.atten).clamp(0.0, 1023.0)
        } else {
            self.atten.clamp(0.0, 1023.0)
        }
    }

    #[inline]
    fn process(
        &mut self,
        tables: &Fm4Tables,
        cfg: &Fm4OpPreset,
        base_freq_hz: f32,
        sample_rate: f32,
        eg_dt: f32,
        lfo_am_atten: f32,
        phase_mod_10bit: i32,
    ) -> i32 {
        let env_atten = self.step_eg(cfg, eg_dt);
        let mul_factor = if cfg.mul == 0 { 0.5 } else { cfg.mul as f32 };
        let dt_idx = (cfg.dt1.clamp(-3, 3) + 3) as usize;
        let dt_ratio = 2.0_f32.powf(DT1_CENTS[dt_idx] / 1200.0);
        let op_freq = (base_freq_hz * mul_factor * dt_ratio).clamp(4.0, sample_rate * 0.45);

        let phase_inc = (op_freq / sample_rate) * 1024.0;
        let ph_int = self.phase as i32;
        self.phase += phase_inc;
        if self.phase >= 1024.0 {
            self.phase -= 1024.0 * (self.phase / 1024.0).floor();
        }

        let tl_atten = (cfg.tl.min(127) as f32) * 8.0;
        let am = if cfg.am_en { lfo_am_atten } else { 0.0 };
        let total_atten = (env_atten + tl_atten + self.vel_atten + am).clamp(0.0, 1023.0) as u16;
        let p10 = (ph_int.wrapping_add(phase_mod_10bit) as u32) & 0x3FF;
        eval_op_14bit(tables, p10, total_atten)
    }
}

/// One 4-operator FM layer state (runs all 8 OPN2 algorithms + Op 1 2-sample feedback).
#[derive(Debug, Clone, Copy)]
struct Fm4LayerState {
    ops: [Fm4OpState; 4],
    op1_prev0: i32,
    op1_prev1: i32,
}

impl Fm4LayerState {
    const fn new() -> Self {
        Self {
            ops: [Fm4OpState::new(); 4],
            op1_prev0: 0,
            op1_prev1: 0,
        }
    }

    fn clear(&mut self) {
        for op in &mut self.ops {
            op.clear();
        }
        self.op1_prev0 = 0;
        self.op1_prev1 = 0;
    }

    fn note_on(&mut self, patch: &Fm4LayerPreset, note: u8, velocity: f32) {
        self.op1_prev0 = 0;
        self.op1_prev1 = 0;
        for i in 0..4 {
            self.ops[i].note_on(&patch.ops[i], note, velocity);
        }
    }

    fn note_off(&mut self) {
        for op in &mut self.ops {
            op.note_off();
        }
    }

    fn is_active(&self, algo: u8) -> bool {
        // Check whether any carrier operator for this algorithm is still sounding
        match algo & 7 {
            0..=3 => self.ops[3].stage != EgStage::Off,
            4 => self.ops[1].stage != EgStage::Off || self.ops[3].stage != EgStage::Off,
            5 | 6 => {
                self.ops[1].stage != EgStage::Off
                    || self.ops[2].stage != EgStage::Off
                    || self.ops[3].stage != EgStage::Off
            }
            _ => self.ops.iter().any(|o| o.stage != EgStage::Off),
        }
    }

    #[inline]
    fn process(
        &mut self,
        tables: &Fm4Tables,
        patch: &Fm4LayerPreset,
        freq_hz: f32,
        sample_rate: f32,
        eg_dt: f32,
        lfo_am_atten: f32,
    ) -> f32 {
        // Authentic OPN2 Op-1 2-sample averaged self-feedback:
        // `(fb_prev + fb_curr) * 0.5` scaled by exact hardware shift ratios (`fb=1..7 -> pi/16..4*pi`
        // in 10-bit phase units where 512 = pi and 14-bit op full-scale = 8192).
        let fb = patch.feedback.min(7);
        let fb_mod = if fb == 0 {
            0
        } else {
            let fb_avg = (self.op1_prev0 + self.op1_prev1) >> 1;
            fb_avg >> (9 - fb)
        };

        let o1 = self.ops[0].process(
            tables,
            &patch.ops[0],
            freq_hz,
            sample_rate,
            eg_dt,
            lfo_am_atten,
            fb_mod,
        );
        self.op1_prev1 = self.op1_prev0;
        self.op1_prev0 = o1;

        let m1 = o1 >> 1;
        let (out_sum, carrier_norm) = match patch.algorithm & 7 {
            // Alg 0: 1 -> 2 -> 3 -> 4
            0 => {
                let o2 = self.ops[1].process(tables, &patch.ops[1], freq_hz, sample_rate, eg_dt, lfo_am_atten, m1);
                let o3 = self.ops[2].process(tables, &patch.ops[2], freq_hz, sample_rate, eg_dt, lfo_am_atten, o2 >> 1);
                let o4 = self.ops[3].process(tables, &patch.ops[3], freq_hz, sample_rate, eg_dt, lfo_am_atten, o3 >> 1);
                (o4, 1.0)
            }
            // Alg 1: (1 + 2) -> 3 -> 4
            1 => {
                let o2 = self.ops[1].process(tables, &patch.ops[1], freq_hz, sample_rate, eg_dt, lfo_am_atten, 0);
                let o3 = self.ops[2].process(tables, &patch.ops[2], freq_hz, sample_rate, eg_dt, lfo_am_atten, (o1 + o2) >> 1);
                let o4 = self.ops[3].process(tables, &patch.ops[3], freq_hz, sample_rate, eg_dt, lfo_am_atten, o3 >> 1);
                (o4, 1.0)
            }
            // Alg 2: (1 + (2 -> 3)) -> 4
            2 => {
                let o2 = self.ops[1].process(tables, &patch.ops[1], freq_hz, sample_rate, eg_dt, lfo_am_atten, 0);
                let o3 = self.ops[2].process(tables, &patch.ops[2], freq_hz, sample_rate, eg_dt, lfo_am_atten, o2 >> 1);
                let o4 = self.ops[3].process(tables, &patch.ops[3], freq_hz, sample_rate, eg_dt, lfo_am_atten, (o1 + o3) >> 1);
                (o4, 1.0)
            }
            // Alg 3: ((1 -> 2) + 3) -> 4
            3 => {
                let o2 = self.ops[1].process(tables, &patch.ops[1], freq_hz, sample_rate, eg_dt, lfo_am_atten, m1);
                let o3 = self.ops[2].process(tables, &patch.ops[2], freq_hz, sample_rate, eg_dt, lfo_am_atten, 0);
                let o4 = self.ops[3].process(tables, &patch.ops[3], freq_hz, sample_rate, eg_dt, lfo_am_atten, (o2 + o3) >> 1);
                (o4, 1.0)
            }
            // Alg 4: (1 -> 2) + (3 -> 4)
            4 => {
                let o2 = self.ops[1].process(tables, &patch.ops[1], freq_hz, sample_rate, eg_dt, lfo_am_atten, m1);
                let o3 = self.ops[2].process(tables, &patch.ops[2], freq_hz, sample_rate, eg_dt, lfo_am_atten, 0);
                let o4 = self.ops[3].process(tables, &patch.ops[3], freq_hz, sample_rate, eg_dt, lfo_am_atten, o3 >> 1);
                (o2 + o4, 0.55)
            }
            // Alg 5: 1 -> (2 + 3 + 4)
            5 => {
                let o2 = self.ops[1].process(tables, &patch.ops[1], freq_hz, sample_rate, eg_dt, lfo_am_atten, m1);
                let o3 = self.ops[2].process(tables, &patch.ops[2], freq_hz, sample_rate, eg_dt, lfo_am_atten, m1);
                let o4 = self.ops[3].process(tables, &patch.ops[3], freq_hz, sample_rate, eg_dt, lfo_am_atten, m1);
                (o2 + o3 + o4, 0.40)
            }
            // Alg 6: (1 -> 2) + 3 + 4
            6 => {
                let o2 = self.ops[1].process(tables, &patch.ops[1], freq_hz, sample_rate, eg_dt, lfo_am_atten, m1);
                let o3 = self.ops[2].process(tables, &patch.ops[2], freq_hz, sample_rate, eg_dt, lfo_am_atten, 0);
                let o4 = self.ops[3].process(tables, &patch.ops[3], freq_hz, sample_rate, eg_dt, lfo_am_atten, 0);
                (o2 + o3 + o4, 0.40)
            }
            // Alg 7: 1 + 2 + 3 + 4
            _ => {
                let o2 = self.ops[1].process(tables, &patch.ops[1], freq_hz, sample_rate, eg_dt, lfo_am_atten, 0);
                let o3 = self.ops[2].process(tables, &patch.ops[2], freq_hz, sample_rate, eg_dt, lfo_am_atten, 0);
                let o4 = self.ops[3].process(tables, &patch.ops[3], freq_hz, sample_rate, eg_dt, lfo_am_atten, 0);
                (o1 + o2 + o3 + o4, 0.32)
            }
        };

        (out_sum as f32) * (1.0 / 8192.0) * carrier_norm
    }
}

// ============================================================================
// Dual-Layer Polyphonic Voice + Integrated PSG + 8-Bit DAC Drum Synth
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Fm4Voice {
    active: bool,
    released: bool,
    note: u8,
    velocity: f32,
    age: u64,
    layer_a: Fm4LayerState,
    layer_b: Fm4LayerState,
    psg_phase: f32,
    psg_env: f32,
}

impl Fm4Voice {
    const fn new() -> Self {
        Self {
            active: false,
            released: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            layer_a: Fm4LayerState::new(),
            layer_b: Fm4LayerState::new(),
            psg_phase: 0.0,
            psg_env: 0.0,
        }
    }

    fn clear(&mut self) {
        self.active = false;
        self.released = false;
        self.note = 60;
        self.velocity = 0.0;
        self.age = 0;
        self.layer_a.clear();
        self.layer_b.clear();
        self.psg_phase = 0.0;
        self.psg_env = 0.0;
    }
}

/// 4-channel SN76489-class PSG noise generator (15-bit LFSR).
#[derive(Debug, Clone, Copy)]
struct PsgNoiseState {
    lfsr: u16,
    phase: f32,
    env: f32,
}

impl PsgNoiseState {
    const fn new() -> Self {
        Self {
            lfsr: 0x4000,
            phase: 0.0,
            env: 0.0,
        }
    }

    fn clear(&mut self) {
        self.lfsr = 0x4000;
        self.phase = 0.0;
        self.env = 0.0;
    }

    fn trigger(&mut self, vel: f32) {
        self.env = vel.clamp(0.1, 1.0);
    }

    #[inline]
    fn process(&mut self, sample_rate: f32) -> f32 {
        if self.env < 1e-4 {
            return 0.0;
        }
        // Clock LFSR at ~11.1 kHz for crisp 16-bit console noise texture
        self.phase += 11_186.0 / sample_rate;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            let bit = (self.lfsr & 1) ^ ((self.lfsr >> 1) & 1);
            self.lfsr = (self.lfsr >> 1) | (bit << 14);
            if self.lfsr == 0 {
                self.lfsr = 0x4000;
            }
        }
        let decay = (-1.0 / (0.095 * sample_rate)).exp();
        self.env *= decay;
        let out = if (self.lfsr & 1) != 0 { 1.0 } else { -1.0 };
        out * self.env
    }
}

/// Synthesized 8-bit crunchy console DAC drum voice (11 kHz / 22 kHz sample-and-hold, 0 samples).
#[derive(Debug, Clone, Copy)]
struct DacDrumVoice {
    active: bool,
    kind: u8, // 0=Kick, 1=Snare, 2=Tom, 3=Clap/Hat
    t: f32,
    phase: f32,
    sh_accum: f32,
    sh_hold: f32,
    velocity: f32,
}

impl DacDrumVoice {
    const fn new() -> Self {
        Self {
            active: false,
            kind: 0,
            t: 0.0,
            phase: 0.0,
            sh_accum: 0.0,
            sh_hold: 0.0,
            velocity: 0.0,
        }
    }

    fn clear(&mut self) {
        self.active = false;
        self.t = 0.0;
        self.phase = 0.0;
        self.sh_accum = 0.0;
        self.sh_hold = 0.0;
    }

    fn trigger(&mut self, note: u8, velocity: f32) {
        self.active = true;
        // Map MIDI notes across 4 classic console DAC drum types (note 60 = punchy Kick)
        self.kind = match note % 12 {
            0 | 1 => 0,      // C / C# -> Console DAC Kick
            2 | 3 | 4 => 1,  // D / D# / E -> Console DAC Snare
            5 | 6 | 7 => 2,  // F / F# / G -> Console DAC Tom
            _ => 3,          // G#..B -> Console DAC Clap / Hat
        };
        self.t = 0.0;
        self.phase = 0.0;
        self.sh_accum = 1.0; // Force immediate first sample
        self.sh_hold = 0.0;
        self.velocity = velocity.clamp(0.1, 1.0);
    }

    #[inline]
    fn process(&mut self, sample_rate: f32, rng: &mut DetRng) -> f32 {
        if !self.active {
            return 0.0;
        }
        let dac_rate = if self.kind == 3 { 22_050.0 } else { 11_025.0 };
        self.t += 1.0 / sample_rate;
        self.sh_accum += dac_rate / sample_rate;
        if self.sh_accum >= 1.0 {
            self.sh_accum -= self.sh_accum.floor();
            let raw = match self.kind {
                // 0: Punchy 11 kHz 8-bit Console Kick
                0 => {
                    if self.t > 0.28 {
                        self.active = false;
                        0.0
                    } else {
                        let freq = 46.0 + 185.0 * (-self.t * 28.0).exp();
                        self.phase += freq / dac_rate;
                        if self.phase >= 1.0 {
                            self.phase -= 1.0;
                        }
                        let body = (self.phase * TAU).sin() * (-self.t * 10.5).exp();
                        let click = rng.next_bipolar() * (-self.t * 110.0).exp() * 0.45;
                        (body + click) * 1.15
                    }
                }
                // 1: Snappy 11 kHz 8-bit Console Snare
                1 => {
                    if self.t > 0.24 {
                        self.active = false;
                        0.0
                    } else {
                        let freq = 165.0 + 95.0 * (-self.t * 35.0).exp();
                        self.phase += freq / dac_rate;
                        if self.phase >= 1.0 {
                            self.phase -= 1.0;
                        }
                        let tone = (self.phase * TAU).sin() * (-self.t * 19.0).exp() * 0.65;
                        let snap = rng.next_bipolar() * (-self.t * 14.0).exp() * 0.85;
                        tone + snap
                    }
                }
                // 2: Crunchy 11 kHz 8-bit Console Tom
                2 => {
                    if self.t > 0.30 {
                        self.active = false;
                        0.0
                    } else {
                        let freq = 88.0 + 140.0 * (-self.t * 18.0).exp();
                        self.phase += freq / dac_rate;
                        if self.phase >= 1.0 {
                            self.phase -= 1.0;
                        }
                        (self.phase * TAU).sin() * (-self.t * 9.5).exp()
                    }
                }
                // 3: 22 kHz 8-bit Console Clap / Metallic Hat
                _ => {
                    if self.t > 0.20 {
                        self.active = false;
                        0.0
                    } else {
                        let burst = if self.t < 0.032 {
                            let pulse = ((self.t * 125.0) % 1.0) < 0.55;
                            if pulse { 1.0 } else { 0.25 }
                        } else {
                            (-((self.t - 0.032) * 18.0)).exp()
                        };
                        rng.next_bipolar() * burst * 0.90
                    }
                }
            };
            // Authentic 8-bit unsigned PCM quantization (256 steps)
            let q = ((raw.clamp(-1.0, 1.0) * 127.0).round()) * (1.0 / 127.0);
            self.sh_hold = q * self.velocity;
        }
        self.sh_hold
    }
}

// ============================================================================
// Stereo Chorus & Stereo Ping-Pong Delay (Zero Heap Allocation)
// ============================================================================

#[derive(Clone)]
struct Fm4Chorus {
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write_idx: usize,
    lfo_phase: f32,
}

impl Fm4Chorus {
    fn new() -> Self {
        Self {
            buf_l: vec![0.0_f32; CHORUS_BUF_LEN].into_boxed_slice(),
            buf_r: vec![0.0_f32; CHORUS_BUF_LEN].into_boxed_slice(),
            write_idx: 0,
            lfo_phase: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.lfo_phase = 0.0;
    }

    #[inline]
    fn read_linear(buf: &[f32], write_idx: usize, delay: f32) -> f32 {
        let d = delay.clamp(2.0, (CHORUS_BUF_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = write_idx.wrapping_sub(fl as usize) & CHORUS_BUF_MASK;
        let i1 = write_idx.wrapping_sub(fl as usize + 1) & CHORUS_BUF_MASK;
        let frac = d - fl;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, mix: f32, sample_rate: f32) -> (f32, f32) {
        self.buf_l[self.write_idx] = in_l;
        self.buf_r[self.write_idx] = in_r;

        self.lfo_phase += 0.62 / sample_rate;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let s_l = (self.lfo_phase * TAU).sin();
        let s_r = ((self.lfo_phase + 0.25) * TAU).sin();

        let base = 0.0085 * sample_rate;
        let depth = 0.0032 * sample_rate;
        let wet_l = Self::read_linear(&self.buf_l, self.write_idx, base + depth * s_l);
        let wet_r = Self::read_linear(&self.buf_r, self.write_idx, base + depth * s_r);

        self.write_idx = (self.write_idx + 1) & CHORUS_BUF_MASK;
        let m = mix.clamp(0.0, 1.0);
        (in_l * (1.0 - 0.35 * m) + wet_l * m, in_r * (1.0 - 0.35 * m) + wet_r * m)
    }
}

#[derive(Clone)]
struct Fm4StereoDelay {
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write_idx: usize,
    lp_l: f32,
    lp_r: f32,
}

impl Fm4StereoDelay {
    fn new() -> Self {
        Self {
            buf_l: vec![0.0_f32; DELAY_BUF_LEN].into_boxed_slice(),
            buf_r: vec![0.0_f32; DELAY_BUF_LEN].into_boxed_slice(),
            write_idx: 0,
            lp_l: 0.0,
            lp_r: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, mix: f32, sample_rate: f32) -> (f32, f32) {
        let d_l = ((0.220 * sample_rate) as usize).clamp(32, DELAY_BUF_LEN - 8);
        let d_r = ((0.310 * sample_rate) as usize).clamp(32, DELAY_BUF_LEN - 8);

        let r_l = self.write_idx.wrapping_sub(d_l) & DELAY_BUF_MASK;
        let r_r = self.write_idx.wrapping_sub(d_r) & DELAY_BUF_MASK;
        let tap_l = self.buf_l[r_l];
        let tap_r = self.buf_r[r_r];

        let damp_a = (-TAU * 4200.0 / sample_rate).exp().clamp(0.1, 0.96);
        self.lp_l = (1.0 - damp_a) * tap_l + damp_a * self.lp_l;
        self.lp_r = (1.0 - damp_a) * tap_r + damp_a * self.lp_r;

        self.buf_l[self.write_idx] = in_l + 0.36 * self.lp_r;
        self.buf_r[self.write_idx] = in_r + 0.36 * self.lp_l;
        self.write_idx = (self.write_idx + 1) & DELAY_BUF_MASK;

        let m = mix.clamp(0.0, 1.0);
        (in_l + tap_l * m * 0.65, in_r + tap_r * m * 0.65)
    }
}

// ============================================================================
// Hardware 9-Bit DAC + Zero-Crossing "Ladder Effect" Crossover Distortion
// ============================================================================

#[inline]
fn process_hardware_dac(x: f32, mode: Fm4DacMode, ladder_grit: f32) -> f32 {
    let xc = x.clamp(-1.0, 1.0);
    match mode {
        Fm4DacMode::Model1Ladder => {
            // 9-bit signed quantization (-256..=255 discrete R-2R ladder steps)
            let q = (xc * 256.0).trunc().clamp(-256.0, 255.0) * (1.0 / 256.0);
            // Authentic zero-crossing ladder crossover step: discrete polarity jump around 0
            // (polarity derived from `xc`, avoiding IEEE-754 `-0.0 >= 0.0` sign inversion).
            let sign = if xc > 0.0 {
                1.0
            } else if xc < 0.0 {
                -1.0
            } else {
                0.0
            };
            let step = (1.5 + 4.5 * ladder_grit.clamp(0.0, 1.0)) * (1.0 / 256.0) * sign;
            let gate = (xc.abs() * 512.0).min(1.0);
            (q + step * gate).clamp(-1.0, 1.0)
        }
        Fm4DacMode::Model2Clean => {
            (xc * 256.0).round() * (1.0 / 256.0)
        }
        Fm4DacMode::Crisp12Bit => {
            (xc * 2048.0).round() * (1.0 / 2048.0)
        }
        Fm4DacMode::Clean16Bit => xc,
    }
}

// ============================================================================
// Main SYMP FM-4 Instrument Engine (`SympInstrument`)
// ============================================================================

#[derive(Clone)]
pub struct SympFm4Engine {
    sample_rate: f32,
    params: [f32; FM4_PARAM_COUNT],
    preset_index: usize,
    layer_a: Fm4LayerPreset,
    layer_b: Fm4LayerPreset,
    layer_b_semi: i8,
    psg_octave: i8,
    psg_noise_mix: f32,
    dac_drum_mode: bool,

    voices: [Fm4Voice; FM4_MAX_VOICES],
    voice_counter: u64,
    pitch_bend_st: f32,
    mod_wheel: f32,

    // Hardware LFO
    lfo_phase: f32,

    // 16-step chiptune arpeggiator (`STEPS`)
    arp_phase: f32,
    arp_step: usize,

    // PSG noise + 8-bit DAC drum synthesizer
    psg_noise: PsgNoiseState,
    dac_drums: [DacDrumVoice; 4],
    dac_drum_rr: usize,

    // Smoothers
    stack_mix_sm: Smoother,
    psg_mix_sm: Smoother,
    chorus_mix_sm: Smoother,
    delay_mix_sm: Smoother,
    reverb_mix_sm: Smoother,
    master_gain_sm: Smoother,

    // Output filters, FX, DC blockers, deterministic RNG
    console_lp_l: CytomicSvf,
    console_lp_r: CytomicSvf,
    chorus: Fm4Chorus,
    delay: Fm4StereoDelay,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    rng: DetRng,
}

impl SympFm4Engine {
    pub fn new(sample_rate: f32) -> Self {
        // Ensure 14-bit hardware tables are initialized upfront (0 allocs in RT path!)
        let _ = fm4_tables();
        let sr = sample_rate.max(8000.0);
        let p0 = &FM4_FACTORY_PRESETS[0];

        let mut engine = Self {
            sample_rate: sr,
            params: [0.0; FM4_PARAM_COUNT],
            preset_index: 0,
            layer_a: p0.layer_a,
            layer_b: p0.layer_b,
            layer_b_semi: p0.layer_b_semi,
            psg_octave: p0.psg_octave,
            psg_noise_mix: p0.psg_noise_mix,
            dac_drum_mode: p0.dac_drum_mode,
            voices: [Fm4Voice::new(); FM4_MAX_VOICES],
            voice_counter: 0,
            pitch_bend_st: 0.0,
            mod_wheel: 0.0,
            lfo_phase: 0.0,
            arp_phase: 0.0,
            arp_step: 0,
            psg_noise: PsgNoiseState::new(),
            dac_drums: [DacDrumVoice::new(); 4],
            dac_drum_rr: 0,
            stack_mix_sm: Smoother::new(p0.stack_mix, 8.0, sr),
            psg_mix_sm: Smoother::new(p0.psg_mix, 8.0, sr),
            chorus_mix_sm: Smoother::new(p0.chorus_mix, 10.0, sr),
            delay_mix_sm: Smoother::new(p0.delay_mix, 10.0, sr),
            reverb_mix_sm: Smoother::new(p0.reverb_mix, 10.0, sr),
            master_gain_sm: Smoother::new(p0.master_gain, 6.0, sr),
            console_lp_l: CytomicSvf::new(),
            console_lp_r: CytomicSvf::new(),
            chorus: Fm4Chorus::new(),
            delay: Fm4StereoDelay::new(),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            rng: DetRng::new(0x594D_2612_464D_3401),
        };
        engine.load_preset(0);
        engine
    }

    /// Load a native 42-byte `.tfi` 4-operator FM patch into Layer A (and mirrored Layer B)
    /// with zero heap allocations. Returns `true` if valid.
    pub fn load_tfi_patch(&mut self, bytes: &[u8]) -> bool {
        if let Some(patch) = parse_tfi_patch_bytes(bytes) {
            self.layer_a = patch;
            self.layer_b = patch;
            self.sync_params_from_layer_a();
            true
        } else {
            false
        }
    }

    fn sync_params_from_layer_a(&mut self) {
        self.params[0] = self.layer_a.algorithm as f32;
        self.params[1] = self.layer_a.feedback as f32;
        self.params[7] = self.layer_a.ops[0].tl as f32;
        self.params[8] = self.layer_a.ops[0].mul as f32;
        self.params[9] = self.layer_a.ops[0].dt1 as f32;
        self.params[10] = self.layer_a.ops[1].tl as f32;
        self.params[11] = self.layer_a.ops[1].mul as f32;
        self.params[12] = self.layer_a.ops[1].dt1 as f32;
        self.params[13] = self.layer_a.ops[2].tl as f32;
        self.params[14] = self.layer_a.ops[2].mul as f32;
        self.params[15] = self.layer_a.ops[3].tl as f32;
        self.params[16] = self.layer_a.ops[3].mul as f32;
        // Carrier 4 envelope mirrors onto global envelope controls
        let c = &self.layer_a.ops[3];
        self.params[17] = c.ar as f32;
        self.params[18] = c.d1r as f32;
        self.params[19] = c.sl as f32;
        self.params[20] = c.d2r as f32;
        self.params[21] = c.rr as f32;
        self.params[22] = c.ssg_eg as f32;
    }

    fn alloc_voice(&mut self, note: u8) -> usize {
        // 1. Reuse same note if already playing
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                return i;
            }
        }
        // 2. First inactive voice
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        // 3. Steal oldest released voice
        let mut best_rel: Option<(usize, u64)> = None;
        for (i, v) in self.voices.iter().enumerate() {
            if v.released {
                match best_rel {
                    None => best_rel = Some((i, v.age)),
                    Some((_, age)) if v.age < age => best_rel = Some((i, v.age)),
                    _ => {}
                }
            }
        }
        if let Some((idx, _)) = best_rel {
            return idx;
        }
        // 4. Steal oldest active voice
        let mut oldest_idx = 0usize;
        let mut oldest_age = u64::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if v.age < oldest_age {
                oldest_age = v.age;
                oldest_idx = i;
            }
        }
        oldest_idx
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.001 {
                    self.handle_event(SympEventKind::NoteOff { note });
                    return;
                }
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let idx = self.alloc_voice(note);
                let v = &mut self.voices[idx];
                v.active = true;
                v.released = false;
                v.note = note;
                v.velocity = velocity.clamp(0.05, 1.0);
                v.age = self.voice_counter;
                v.layer_a.note_on(&self.layer_a, note, v.velocity);
                v.layer_b.note_on(&self.layer_b, note, v.velocity);
                v.psg_phase = 0.0;
                v.psg_env = v.velocity;

                if self.psg_noise_mix > 0.01 {
                    self.psg_noise.trigger(v.velocity);
                }
                if self.dac_drum_mode {
                    let slot = self.dac_drum_rr & 3;
                    self.dac_drum_rr = self.dac_drum_rr.wrapping_add(1);
                    self.dac_drums[slot].trigger(note, v.velocity);
                }
            }
            SympEventKind::NoteOff { note } => {
                for v in &mut self.voices {
                    if v.active && v.note == note && !v.released {
                        v.released = true;
                        v.layer_a.note_off();
                        v.layer_b.note_off();
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_st = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    7 => self.set_param(31, v),
                    91 => self.set_param(30, v),
                    93 => self.set_param(28, v),
                    120 | 123 => self.reset(),
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = pressure.clamp(0.0, 1.0);
            }
            SympEventKind::ParamSet { id, norm } => {
                let pid = id.index() as u32;
                if (pid as usize) < FM4_PARAM_COUNT {
                    let spec = FM4_PARAM_SPECS[pid as usize];
                    let val = spec.min + norm.clamp(0.0, 1.0) * (spec.max - spec.min);
                    self.set_param(pid, val);
                }
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympFm4Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.fm4"
    }

    fn display_name(&self) -> &'static str {
        "SYMP FM-4"
    }

    fn category(&self) -> &'static str {
        "Chip FM"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &FM4_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < FM4_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx >= FM4_PARAM_COUNT {
            return;
        }
        let v = FM4_PARAM_SPECS[idx].clamp(value);
        self.params[idx] = v;

        match idx {
            0 => {
                let alg = v as u8;
                self.layer_a.algorithm = alg;
                self.layer_b.algorithm = alg;
            }
            1 => {
                let fb = v as u8;
                self.layer_a.feedback = fb;
                self.layer_b.feedback = fb;
            }
            5 => self.stack_mix_sm.set_target(v),
            7 => self.layer_a.ops[0].tl = v as u8,
            8 => self.layer_a.ops[0].mul = v as u8,
            9 => self.layer_a.ops[0].dt1 = v as i8,
            10 => self.layer_a.ops[1].tl = v as u8,
            11 => self.layer_a.ops[1].mul = v as u8,
            12 => self.layer_a.ops[1].dt1 = v as i8,
            13 => self.layer_a.ops[2].tl = v as u8,
            14 => self.layer_a.ops[2].mul = v as u8,
            15 => self.layer_a.ops[3].tl = v as u8,
            16 => self.layer_a.ops[3].mul = v as u8,
            17 => {
                let ar = v as u8;
                for op in &mut self.layer_a.ops {
                    op.ar = ar;
                }
                for op in &mut self.layer_b.ops {
                    op.ar = ar;
                }
            }
            18 => {
                let d1r = v as u8;
                for op in &mut self.layer_a.ops {
                    op.d1r = d1r;
                }
                for op in &mut self.layer_b.ops {
                    op.d1r = d1r;
                }
            }
            19 => {
                let sl = v as u8;
                for op in &mut self.layer_a.ops {
                    op.sl = sl;
                }
                for op in &mut self.layer_b.ops {
                    op.sl = sl;
                }
            }
            20 => {
                let d2r = v as u8;
                for op in &mut self.layer_a.ops {
                    op.d2r = d2r;
                }
                for op in &mut self.layer_b.ops {
                    op.d2r = d2r;
                }
            }
            21 => {
                let rr = v as u8;
                for op in &mut self.layer_a.ops {
                    op.rr = rr;
                }
                for op in &mut self.layer_b.ops {
                    op.rr = rr;
                }
            }
            22 => {
                let ssg = v as u8;
                for op in &mut self.layer_a.ops {
                    op.ssg_eg = ssg;
                }
                for op in &mut self.layer_b.ops {
                    op.ssg_eg = ssg;
                }
            }
            26 => self.psg_mix_sm.set_target(v),
            28 => self.chorus_mix_sm.set_target(v),
            29 => self.delay_mix_sm.set_target(v),
            30 => self.reverb_mix_sm.set_target(v),
            31 => self.master_gain_sm.set_target(v),
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        FM4_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(FM4_PRESET_COUNT - 1);
        let p = &FM4_FACTORY_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP Factory",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(FM4_PRESET_COUNT - 1);
        self.preset_index = idx;
        let p = &FM4_FACTORY_PRESETS[idx];

        self.layer_a = p.layer_a;
        self.layer_b = p.layer_b;
        self.layer_b_semi = p.layer_b_semi;
        self.psg_octave = p.psg_octave;
        self.psg_noise_mix = p.psg_noise_mix;
        self.dac_drum_mode = p.dac_drum_mode;

        self.sync_params_from_layer_a();
        self.params[2] = p.lfo_rate as f32;
        self.params[3] = p.lfo_fms as f32;
        self.params[4] = p.lfo_ams as f32;
        self.params[5] = p.stack_mix;
        self.params[6] = p.layer_b_detune_ct;
        self.params[23] = p.dac_mode as u8 as f32;
        self.params[24] = p.ladder_grit;
        self.params[25] = p.console_filter as u8 as f32;
        self.params[26] = p.psg_mix;
        self.params[27] = p.arp_mode as f32;
        self.params[28] = p.chorus_mix;
        self.params[29] = p.delay_mix;
        self.params[30] = p.reverb_mix;
        self.params[31] = p.master_gain;

        self.stack_mix_sm.reset(p.stack_mix);
        self.psg_mix_sm.reset(p.psg_mix);
        self.chorus_mix_sm.reset(p.chorus_mix);
        self.delay_mix_sm.reset(p.delay_mix);
        self.reverb_mix_sm.reset(p.reverb_mix);
        self.master_gain_sm.reset(p.master_gain);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.max(8000.0);
        self.stack_mix_sm.set_time_ms(8.0, self.sample_rate);
        self.psg_mix_sm.set_time_ms(8.0, self.sample_rate);
        self.chorus_mix_sm.set_time_ms(10.0, self.sample_rate);
        self.delay_mix_sm.set_time_ms(10.0, self.sample_rate);
        self.reverb_mix_sm.set_time_ms(10.0, self.sample_rate);
        self.master_gain_sm.set_time_ms(6.0, self.sample_rate);
        self.reverb.set_sample_rate(self.sample_rate);
        self.dc_l.set_sample_rate(self.sample_rate, 15.0);
        self.dc_r.set_sample_rate(self.sample_rate, 15.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        for d in &mut self.dac_drums {
            d.clear();
        }
        self.psg_noise.clear();
        self.voice_counter = 0;
        self.pitch_bend_st = 0.0;
        self.mod_wheel = 0.0;
        self.lfo_phase = 0.0;
        self.arp_phase = 0.0;
        self.arp_step = 0;
        self.console_lp_l.clear();
        self.console_lp_r.clear();
        self.chorus.clear();
        self.delay.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.rng = DetRng::new(0x594D_2612_464D_3401);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let tables = fm4_tables();
        let n = out_l.len().min(out_r.len());
        let sr = self.sample_rate;
        let eg_dt = OPN_EG_CLOCK_HZ / sr;

        let lfo_rate_hz = LFO_RATES_HZ[(self.params[2] as usize).min(7)];
        let fms_idx = (self.params[3] as usize).min(7);
        let ams_idx = (self.params[4] as usize).min(3);
        let layer_b_detune_ct = self.params[6];
        let dac_mode = Fm4DacMode::from_u32(self.params[23] as u32);
        let ladder_grit = self.params[24];
        let console_filter = Fm4ConsoleFilter::from_u32(self.params[25] as u32);
        let arp_mode = (self.params[27] as u8).min(4);
        let psg_oct_mult = 2.0_f32.powi(self.psg_octave as i32);
        let layer_b_pitch_ratio =
            2.0_f32.powf((self.layer_b_semi as f32 * 100.0 + layer_b_detune_ct) / 1200.0);

        let mut ev_idx = 0usize;

        for i in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            // Advance hardware LFO
            self.lfo_phase += lfo_rate_hz / sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo_sin = (self.lfo_phase * TAU).sin();
            let lfo_tri = 1.0 - (2.0 * self.lfo_phase - 1.0).abs(); // [0, 1] for AM tremolo

            let vib_cents = LFO_FMS_CENTS[fms_idx] + self.mod_wheel * 32.0;
            let lfo_pitch_ratio = 2.0_f32.powf((lfo_sin * vib_cents) / 1200.0);
            let lfo_am_atten = LFO_AMS_ATTEN[ams_idx] * lfo_tri;

            // Advance 16-step chiptune arpeggiator (`STEPS`) at 12 steps/sec
            let arp_semi = if arp_mode > 0 {
                self.arp_phase += 12.0 / sr;
                if self.arp_phase >= 1.0 {
                    self.arp_phase -= 1.0;
                    self.arp_step = (self.arp_step + 1) & 15;
                }
                match arp_mode {
                    1 => ARP_STEPS_UP[self.arp_step] as f32,
                    2 => ARP_STEPS_DOWN[self.arp_step] as f32,
                    3 => ARP_STEPS_UPDOWN[self.arp_step] as f32,
                    _ => ARP_STEPS_CHORD16[self.arp_step] as f32,
                }
            } else {
                0.0
            };

            let stack_mix = self.stack_mix_sm.next();
            let psg_mix = self.psg_mix_sm.next();
            let chorus_mix = self.chorus_mix_sm.next();
            let delay_mix = self.delay_mix_sm.next();
            let reverb_mix = self.reverb_mix_sm.next();
            let master_gain = self.master_gain_sm.next();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            // Stereo spread gains for Dual-Layer A + B STACK mode
            let pan_spread = 0.35 * stack_mix;
            let a_l = 1.0 - 0.5 * pan_spread;
            let a_r = 1.0 - 1.0 * pan_spread;
            let b_l = 1.0 - 1.0 * pan_spread;
            let b_r = 1.0 - 0.5 * pan_spread;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let base_freq =
                    midi_note_to_hz(v.note as f32 + self.pitch_bend_st + arp_semi) * lfo_pitch_ratio;
                let sa = v.layer_a.process(
                    tables,
                    &self.layer_a,
                    base_freq,
                    sr,
                    eg_dt,
                    lfo_am_atten,
                );

                let sb = if stack_mix > 0.001 {
                    v.layer_b.process(
                        tables,
                        &self.layer_b,
                        base_freq * layer_b_pitch_ratio,
                        sr,
                        eg_dt,
                        lfo_am_atten,
                    ) * stack_mix
                } else {
                    0.0
                };

                // Optional PSG square sub-layer
                let psg_s = if psg_mix > 0.001 {
                    let psg_freq = (base_freq * psg_oct_mult).clamp(32.0, sr * 0.44);
                    v.psg_phase += psg_freq / sr;
                    if v.psg_phase >= 1.0 {
                        v.psg_phase -= 1.0;
                    }
                    let target_env = if v.released { 0.0 } else { v.velocity };
                    let coeff = if v.released {
                        (-1.0 / (0.045 * sr)).exp()
                    } else {
                        (-1.0 / (0.004 * sr)).exp()
                    };
                    v.psg_env = target_env + coeff * (v.psg_env - target_env);
                    let sq = if v.psg_phase < 0.5 { 0.35 } else { -0.35 };
                    sq * v.psg_env * psg_mix
                } else {
                    0.0
                };

                sum_l += sa * a_l + sb * b_l + psg_s;
                sum_r += sa * a_r + sb * b_r + psg_s;

                if v.released
                    && !v.layer_a.is_active(self.layer_a.algorithm)
                    && (stack_mix <= 0.001 || !v.layer_b.is_active(self.layer_b.algorithm))
                {
                    v.active = false;
                }
            }

            // Polyphonic headroom scaling
            let mut l = sum_l * 0.55;
            let mut r = sum_r * 0.55;

            // PSG 15-bit LFSR noise channel
            if self.psg_noise_mix > 0.001 {
                let n_s = self.psg_noise.process(sr) * self.psg_noise_mix * 0.32;
                l += n_s;
                r += n_s;
            }

            // Synthesized 8-bit console DAC drum layer
            if self.dac_drum_mode {
                let mut drum_sum = 0.0_f32;
                for d in &mut self.dac_drums {
                    drum_sum += d.process(sr, &mut self.rng);
                }
                l += drum_sum * 0.65;
                r += drum_sum * 0.65;
            }

            // Authentic 9-bit Hardware DAC + Zero-Crossing "Ladder Effect"
            l = process_hardware_dac(l, dac_mode, ladder_grit);
            r = process_hardware_dac(r, dac_mode, ladder_grit);

            // Selectable Hardware Console Output Lowpass Filter
            match console_filter {
                Fm4ConsoleFilter::Bypass => {}
                Fm4ConsoleFilter::ConsoleModel1 => {
                    l = self.console_lp_l.process(l, 3800.0, 0.707, SvfMode::Lp12, sr);
                    r = self.console_lp_r.process(r, 3800.0, 0.707, SvfMode::Lp12, sr);
                }
                Fm4ConsoleFilter::ConsoleModel2 => {
                    l = self.console_lp_l.process(l, 7800.0, 0.707, SvfMode::Lp12, sr);
                    r = self.console_lp_r.process(r, 7800.0, 0.707, SvfMode::Lp12, sr);
                }
            }

            // Stereo Chorus
            if chorus_mix > 0.001 {
                (l, r) = self.chorus.process(l, r, chorus_mix, sr);
            }

            // Stereo Delay
            if delay_mix > 0.001 {
                (l, r) = self.delay.process(l, r, delay_mix, sr);
            }

            // Dattorro Plate Reverb
            if reverb_mix > 0.001 {
                let (rl, rr) = self.reverb.process(l, r, 0.58, 0.38);
                l += rl * reverb_mix * 0.75;
                r += rr * reverb_mix * 0.75;
            }

            // DC block + master gain + safety soft-limiter (`peak <= 1.0`)
            l = soft_limit(self.dc_l.process(l) * master_gain);
            r = soft_limit(self.dc_r.process(r) * master_gain);
            out_l[i] = l;
            out_r[i] = r;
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
    fn fm4_metadata_and_counts() {
        let engine = Box::new(SympFm4Engine::new(48_000.0));
        assert_eq!(engine.instrument_id(), "org.symp.fm4");
        assert_eq!(engine.display_name(), "SYMP FM-4");
        assert_eq!(engine.category(), "Chip FM");
        assert_eq!(engine.param_specs().len(), 32);
        assert_eq!(engine.preset_count(), 24);
    }

    #[test]
    fn fm4_all_32_params_round_trip() {
        let mut engine = Box::new(SympFm4Engine::new(48_000.0));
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
            engine.set_param(spec.id, spec.max + 999.0);
            assert!((engine.get_param(spec.id) - spec.max).abs() < 1e-4);
            engine.set_param(spec.id, spec.min - 999.0);
            assert!((engine.get_param(spec.id) - spec.min).abs() < 1e-4);
        }
    }

    #[test]
    fn fm4_all_24_presets_audible_finite_bounded() {
        let mut engine = Box::new(SympFm4Engine::new(48_000.0));
        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.88 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 64, velocity: 0.82 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.82 } },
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
                    assert!(
                        l.is_finite() && r.is_finite(),
                        "Non-finite on preset {idx} ({})",
                        meta.name
                    );
                    peak = peak.max(l.abs()).max(r.abs());
                    energy += l * l + r * r;
                }
            }
            assert!(
                peak <= 1.0,
                "Limiter violated on preset {idx} ({}): peak={peak}",
                meta.name
            );
            let rms = (energy / (160.0 * 128.0)).sqrt();
            assert!(
                rms > 0.005,
                "Preset {idx} ({}) too quiet: rms={rms}",
                meta.name
            );
        }
    }

    #[test]
    fn fm4_dac_modes_and_ssg_eg_distinct_audible_bounded() {
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 },
        }];

        // 1. Model1Ladder vs Clean16Bit must produce distinct bounded audible outputs
        let mut e_ladder = Box::new(SympFm4Engine::new(48_000.0));
        let mut e_clean = Box::new(SympFm4Engine::new(48_000.0));
        e_ladder.load_preset(1);
        e_clean.load_preset(1);
        e_ladder.set_param(23, Fm4DacMode::Model1Ladder as u8 as f32);
        e_ladder.set_param(24, 1.0);
        e_clean.set_param(23, Fm4DacMode::Clean16Bit as u8 as f32);
        e_clean.set_param(24, 0.0);

        let mut ll = [0.0_f32; 512];
        let mut lr = [0.0_f32; 512];
        let mut cl = [0.0_f32; 512];
        let mut cr = [0.0_f32; 512];
        e_ladder.process(&note_on, &mut ll, &mut lr);
        e_clean.process(&note_on, &mut cl, &mut cr);

        let mut max_diff = 0.0_f32;
        let mut l_peak = 0.0_f32;
        let mut c_peak = 0.0_f32;
        for i in 0..512 {
            assert!(ll[i].is_finite() && cl[i].is_finite());
            max_diff = max_diff.max((ll[i] - cl[i]).abs());
            l_peak = l_peak.max(ll[i].abs());
            c_peak = c_peak.max(cl[i].abs());
        }
        assert!(l_peak > 0.02 && l_peak <= 1.0);
        assert!(c_peak > 0.02 && c_peak <= 1.0);
        assert!(max_diff > 0.005, "Model1Ladder vs Clean16Bit should differ audibly: diff={max_diff}");

        // 2. SSG-EG repeating envelope (preset 0: Bell Tree) vs SSG-EG off
        let mut e_ssg = Box::new(SympFm4Engine::new(48_000.0));
        let mut e_plain = Box::new(SympFm4Engine::new(48_000.0));
        e_ssg.load_preset(0);
        e_plain.load_preset(0);
        e_plain.set_param(22, 0.0); // Disable SSG-EG

        let mut sl = [0.0_f32; 256];
        let mut sr = [0.0_f32; 256];
        let mut pl = [0.0_f32; 256];
        let mut pr = [0.0_f32; 256];
        let mut ssg_diff = 0.0_f32;
        for blk in 0..64 {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            e_ssg.process(evs, &mut sl, &mut sr);
            e_plain.process(evs, &mut pl, &mut pr);
            for i in 0..256 {
                assert!(sl[i].is_finite() && sl[i].abs() <= 1.0);
                ssg_diff = ssg_diff.max((sl[i] - pl[i]).abs());
            }
        }
        assert!(ssg_diff > 0.02, "SSG-EG repeating mode should differ significantly: diff={ssg_diff}");
    }

    #[test]
    fn fm4_parse_tfi_patch_valid_and_malformed() {
        let mut raw = [0u8; 42];
        raw[0] = 4; // algorithm 4
        raw[1] = 5; // feedback 5
        // Op 0..3: [mul, dt(0..6), tl, rs, ar, d1r, d2r, rr, sl, ssg_eg]
        let ops_bytes: [[u8; 10]; 4] = [
            [2, 3, 20, 1, 31, 14, 4, 7, 3, 0],
            [1, 4, 0, 0, 31, 10, 2, 7, 2, 0],
            [4, 2, 28, 1, 31, 16, 5, 8, 4, 8],
            [1, 3, 2, 0, 31, 10, 2, 7, 2, 0],
        ];
        for (i, ob) in ops_bytes.iter().enumerate() {
            raw[2 + i * 10..2 + (i + 1) * 10].copy_from_slice(ob);
        }

        let parsed = parse_tfi_patch_bytes(&raw).expect("valid 42-byte TFI should parse");
        assert_eq!(parsed.algorithm, 4);
        assert_eq!(parsed.feedback, 5);
        assert_eq!(parsed.ops[0].mul, 2);
        assert_eq!(parsed.ops[0].dt1, 0);
        assert_eq!(parsed.ops[1].dt1, 1);
        assert_eq!(parsed.ops[2].dt1, -1);
        assert_eq!(parsed.ops[2].ssg_eg, 8);

        // Load directly into engine
        let mut engine = Box::new(SympFm4Engine::new(48_000.0));
        assert!(engine.load_tfi_patch(&raw));
        assert_eq!(engine.get_param(0), 4.0);
        assert_eq!(engine.get_param(1), 5.0);

        // Reject malformed buffers (wrong length, invalid algorithm, invalid TL, invalid DT)
        assert!(parse_tfi_patch_bytes(&raw[..41]).is_none());
        assert!(parse_tfi_patch_bytes(&[0u8; 43]).is_none());
        let mut bad_algo = raw;
        bad_algo[0] = 8;
        assert!(parse_tfi_patch_bytes(&bad_algo).is_none());
        let mut bad_tl = raw;
        bad_tl[2 + 2] = 128;
        assert!(parse_tfi_patch_bytes(&bad_tl).is_none());
        let mut bad_dt = raw;
        bad_dt[2 + 1] = 7;
        assert!(parse_tfi_patch_bytes(&bad_dt).is_none());
    }

    #[test]
    fn fm4_bit_deterministic_and_sample_rate_invariant() {
        let mut a = Box::new(SympFm4Engine::new(48_000.0));
        let mut b = Box::new(SympFm4Engine::new(48_000.0));
        a.load_preset(1);
        b.load_preset(1);
        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 55, velocity: 0.85 },
        }];
        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        let mut bl = [0.0_f32; 256];
        let mut br = [0.0_f32; 256];
        a.process(&evs, &mut al, &mut ar);
        b.process(&evs, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);

        // 48 kHz vs 96 kHz sample-rate invariance
        let mut e48 = Box::new(SympFm4Engine::new(48_000.0));
        let mut e96 = Box::new(SympFm4Engine::new(96_000.0));
        e48.load_preset(3);
        e96.load_preset(3);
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
        assert!(
            ratio < 1.35,
            "Sample rate RMS diverged: rms48={rms48}, rms96={rms96}"
        );
    }

    #[test]
    fn fm4_ladder_dac_polarity_and_envelope_sr_invariance() {
        // 1. Exact silence must produce 0.0; tiny negative values must stay negative (no -0.0 sign flip)
        assert_eq!(process_hardware_dac(0.0, Fm4DacMode::Model1Ladder, 1.0), 0.0);
        let pos_tiny = process_hardware_dac(0.001, Fm4DacMode::Model1Ladder, 0.8);
        let neg_tiny = process_hardware_dac(-0.001, Fm4DacMode::Model1Ladder, 0.8);
        assert!(pos_tiny > 0.0, "Positive tiny sample should be > 0, got {pos_tiny}");
        assert!(neg_tiny < 0.0, "Negative tiny sample should be < 0, got {neg_tiny}");
        assert!((pos_tiny + neg_tiny).abs() < 1e-6, "Zero-crossing crossover should be odd-symmetric");

        // 2. Envelope attack & LFO 48 kHz vs 96 kHz invariance on slow-attack pad (preset 9)
        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 },
        }];
        let mut e48 = Box::new(SympFm4Engine::new(48_000.0));
        let mut e96 = Box::new(SympFm4Engine::new(96_000.0));
        e48.load_preset(9);
        e96.load_preset(9);

        let mut l48 = [0.0_f32; 256];
        let mut r48 = [0.0_f32; 256];
        let mut l96 = [0.0_f32; 512];
        let mut r96 = [0.0_f32; 512];
        let mut en48 = 0.0_f32;
        let mut en96 = 0.0_f32;
        for blk in 0..40 {
            let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
            e48.process(e, &mut l48, &mut r48);
            e96.process(e, &mut l96, &mut r96);
            for &s in &l48 {
                en48 += s * s;
            }
            for &s in &l96 {
                en96 += s * s;
            }
        }
        let rms48 = (en48 / (40.0 * 256.0)).sqrt();
        let rms96 = (en96 / (40.0 * 512.0)).sqrt();
        let ratio = (rms48 / rms96).max(rms96 / rms48);
        assert!(
            ratio < 1.25,
            "Slow-attack pad 48k/96k RMS diverged: rms48={rms48}, rms96={rms96}, ratio={ratio}"
        );
    }
}
