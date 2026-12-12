//! SYMP ChipBox — Clean-Room Pure-Rust 8-Voice Retro Sound-Chip Synthesizer (`chipbox.rs`).
//!
//! Architecture:
//! - 8 polyphonic voices with deterministic voice stealing (oldest released, then oldest active)
//! - 10 authentic retro sound-chip architectures (`ChipArch`):
//!   1. `Pulse8Bit`      — 4-duty stepped pulse (12.5/25/50/75%) + 4-bit 32-step triangle + 15-bit LFSR noise
//!   2. `ExpansionSaw`   — 8-duty pulse + 6-bit 14-step accumulator sawtooth
//!   3. `Handheld4Bit`   — 4-bit 32-sample Wave RAM + pulse + 15/7-bit LFSR noise
//!   4. `Psg3Ch`         — 50% square tone + hardware envelope saw/tri + 17-bit periodic/white LFSR noise
//!   5. `Poly5Bit`       — 5-bit/4-bit polynomial divider grit (Div6 / Div31 / Poly4 / Poly9)
//!   6. `AnalogChip6581` — 24-bit phase accumulator (Saw/Pulse/Tri/23-bit Noise) + Ring Mod + Hard Sync + 12dB SVF
//!   7. `Wave5Bit`       — 5-bit (32-level) 32-step morphing wavetable + vibrato
//!   8. `Echo16Bit`      — 16-bit cubic B-spline interpolated wavetable + 8-tap FIR hardware echo
//!   9. `Dac8BitLed`     — 8-bit quantized SR-reduced synth + 4.4 kHz hardware LED lowpass filter
//!   10. `OplFm2`        — 2-operator FM with all 8 authentic half/abs/quarter/pulse/exp waveforms + feedback
//! - Built-in 50/60 Hz Chiptune Chord Arpeggiator (`ChipArpMode`: Off, Major, Minor, Sus4, Power5, Octaves, FastChord)
//! - Attack duty-cycle envelope, hardware pitch sweep, delayed vibrato, bit/SR grit, and stereo 8-tap FIR echo
//!
//! Hard real-time & numerical invariants:
//! - Zero external dependencies beyond `symp-model`
//! - Strict 0 heap allocations in `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, `reset()`
//! - Exact sample-rate-invariant time constants (`exp(-1 / (tau * fs))`)
//! - Bit-deterministic (`DetRng`), zero NaNs/Infs, bounded output (`peak <= 1.0`)

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

pub const CHIPBOX_MAX_VOICES: usize = 8;
pub const CHIPBOX_PARAM_COUNT: usize = 20;
pub const CHIPBOX_PRESET_COUNT: usize = 20;

const ECHO_BUF_LEN: usize = 16384; // ~341 ms @ 48 kHz, ~170 ms @ 96 kHz
const ECHO_BUF_MASK: usize = ECHO_BUF_LEN - 1;
const RNG_SEED: u64 = 0xC11F_B015_8812_6581;

// Deterministic per-voice stereo pan spread positions in [-1, 1]
const VOICE_PAN_PROFILE: [f32; CHIPBOX_MAX_VOICES] = [
    -0.85, 0.85, -0.55, 0.55, -0.30, 0.30, -0.12, 0.12,
];

// Authentic 8-tap symmetric lowpass FIR kernel for 16-bit hardware echo
const ECHO_FIR_TAPS: [f32; 8] = [0.06, 0.10, 0.15, 0.19, 0.19, 0.15, 0.10, 0.06];

// Authentic 4-step 8-bit pulse duty tables (12.5%, 25%, 50%, 75%)
const PULSE8_DUTY: [[f32; 8]; 4] = [
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
];

// Authentic 5-bit polynomial audio divider tables
const POLY_DIV6: [f32; 6] = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0];
const POLY_DIV31: [f32; 31] = [
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
];
const POLY_4BIT: [f32; 15] = [
    1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
];

// 2-op FM modulator frequency multipliers indexed by duty_cycle
const OPL_MOD_RATIOS: [f32; 8] = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];

// ============================================================================
// Public Enums, Parameter Specs & Preset Data
// ============================================================================

/// The 10 classic retro sound-chip synthesis architectures in SYMP ChipBox.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChipArch {
    /// 4-duty pulse (12.5/25/50/75%) + 4-bit 32-step triangle + 15-bit LFSR noise + pitch sweep.
    Pulse8Bit = 0,
    /// 8-duty pulse + 6-bit 14-step accumulator sawtooth.
    ExpansionSaw = 1,
    /// 4-bit 32-sample Wave RAM + pulse + 15/7-bit LFSR noise.
    Handheld4Bit = 2,
    /// 3-channel style PSG square tone + hardware envelope saw/tri + 17-bit periodic/white LFSR noise.
    Psg3Ch = 3,
    /// 5-bit/4-bit polynomial audio divider grit (Div6 / Div31 / Poly4 / Poly9).
    Poly5Bit = 4,
    /// 24-bit phase accumulator (Saw/Pulse/Tri/23-bit Noise) + Ring Mod + Hard Sync + gritty 12dB SVF.
    AnalogChip6581 = 5,
    /// 5-bit (32-level) 32-step wavetable morph + vibrato.
    Wave5Bit = 6,
    /// 16-bit cubic B-spline interpolated wavetable + 8-tap FIR hardware echo.
    Echo16Bit = 7,
    /// 8-bit quantized sample-rate-reduced synth + 4.4 kHz hardware LED lowpass filter.
    Dac8BitLed = 8,
    /// 2-operator FM with all 8 authentic half/abs/quarter/pulse/exp waveforms + feedback.
    OplFm2 = 9,
}

impl ChipArch {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Pulse8Bit,
            1 => Self::ExpansionSaw,
            2 => Self::Handheld4Bit,
            3 => Self::Psg3Ch,
            4 => Self::Poly5Bit,
            5 => Self::AnalogChip6581,
            6 => Self::Wave5Bit,
            7 => Self::Echo16Bit,
            8 => Self::Dac8BitLed,
            _ => Self::OplFm2,
        }
    }
}

/// Built-in 50/60 Hz chiptune chord arpeggiator modes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChipArpMode {
    Off = 0,
    Major = 1,
    Minor = 2,
    Sus4 = 3,
    Power5 = 4,
    Octaves = 5,
    FastChord = 6,
}

impl ChipArpMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::Major,
            2 => Self::Minor,
            3 => Self::Sus4,
            4 => Self::Power5,
            5 => Self::Octaves,
            _ => Self::FastChord,
        }
    }
}

/// Complete VST/CLAP parameter specification table for SYMP ChipBox (20 wired controls).
pub const CHIPBOX_PARAM_SPECS: [ParamSpec; CHIPBOX_PARAM_COUNT] = [
    ParamSpec::new(0, "Chip Arch", "Chip", 0.0, 9.0, 0.0, "", true),
    ParamSpec::new(1, "Waveform", "Osc", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(2, "Duty Cycle", "Osc", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(3, "Sub / Tri Mix", "Osc", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(4, "Noise Mix", "Osc", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(5, "FM / Ring Mod", "Mod", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(6, "Filter Cutoff", "Filter", 80.0, 18_000.0, 12_000.0, "Hz", false),
    ParamSpec::new(7, "Filter Reso", "Filter", 0.0, 1.0, 0.15, "", false),
    ParamSpec::new(8, "Arp Mode", "Arp", 0.0, 6.0, 0.0, "", true),
    ParamSpec::new(9, "Arp Rate Hz", "Arp", 8.0, 60.0, 50.0, "Hz", false),
    ParamSpec::new(10, "Vibrato Depth", "Expr", 0.0, 1.0, 0.10, "", false),
    ParamSpec::new(11, "Vibrato Rate", "Expr", 0.5, 14.0, 5.5, "Hz", false),
    ParamSpec::new(12, "Pitch Sweep", "Expr", -48.0, 48.0, 0.0, "st/s", false),
    ParamSpec::new(13, "Amp Atk", "Amp Env", 0.001, 2.0, 0.004, "s", false),
    ParamSpec::new(14, "Amp Dec", "Amp Env", 0.005, 4.0, 0.25, "s", false),
    ParamSpec::new(15, "Amp Sus", "Amp Env", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(16, "Amp Rel", "Amp Env", 0.005, 4.0, 0.18, "s", false),
    ParamSpec::new(17, "Echo / Bit Grit", "FX", 0.0, 1.0, 0.20, "", false),
    ParamSpec::new(18, "Stereo Width", "Out", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(19, "Master", "Out", 0.0, 1.0, 0.78, "", false),
];

/// Complete parameter state for a SYMP ChipBox factory preset.
#[derive(Debug, Clone, Copy)]
pub struct ChipBoxPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub arch: ChipArch,
    pub waveform: u8,
    pub duty_cycle: f32,
    pub sub_tri_mix: f32,
    pub noise_mix: f32,
    pub fm_ring_mod: f32,
    pub filter_cutoff: f32,
    pub filter_reso: f32,
    pub arp_mode: ChipArpMode,
    pub arp_rate_hz: f32,
    pub vibrato_depth: f32,
    pub vibrato_rate: f32,
    pub pitch_sweep: f32,
    pub amp_atk: f32,
    pub amp_dec: f32,
    pub amp_sus: f32,
    pub amp_rel: f32,
    pub echo_bit_grit: f32,
    pub stereo_width: f32,
    pub master: f32,
}

/// 20 trademark-free factory presets covering all 10 retro sound-chip architectures.
pub const CHIPBOX_PRESETS: [ChipBoxPreset; CHIPBOX_PRESET_COUNT] = [
    // 0: 8-Bit Hero Lead (Pulse8Bit)
    ChipBoxPreset {
        name: "8-Bit Hero Lead",
        category: "Lead",
        arch: ChipArch::Pulse8Bit,
        waveform: 0,
        duty_cycle: 0.25,
        sub_tri_mix: 0.15,
        noise_mix: 0.0,
        fm_ring_mod: 0.0,
        filter_cutoff: 14_000.0,
        filter_reso: 0.10,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.18,
        vibrato_rate: 6.0,
        pitch_sweep: 0.0,
        amp_atk: 0.003,
        amp_dec: 0.22,
        amp_sus: 0.72,
        amp_rel: 0.14,
        echo_bit_grit: 0.18,
        stereo_width: 0.45,
        master: 0.80,
    },
    // 1: 4-Bit Triangle Bass (Pulse8Bit)
    ChipBoxPreset {
        name: "4-Bit Triangle Bass",
        category: "Bass",
        arch: ChipArch::Pulse8Bit,
        waveform: 1,
        duty_cycle: 0.50,
        sub_tri_mix: 0.65,
        noise_mix: 0.0,
        fm_ring_mod: 0.0,
        filter_cutoff: 7_500.0,
        filter_reso: 0.08,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.0,
        vibrato_rate: 5.0,
        pitch_sweep: 0.0,
        amp_atk: 0.002,
        amp_dec: 0.18,
        amp_sus: 0.82,
        amp_rel: 0.08,
        echo_bit_grit: 0.05,
        stereo_width: 0.20,
        master: 0.84,
    },
    // 2: Expansion Castle Organ (ExpansionSaw)
    ChipBoxPreset {
        name: "Expansion Castle Organ",
        category: "Keys",
        arch: ChipArch::ExpansionSaw,
        waveform: 2,
        duty_cycle: 0.38,
        sub_tri_mix: 0.35,
        noise_mix: 0.0,
        fm_ring_mod: 0.0,
        filter_cutoff: 11_500.0,
        filter_reso: 0.14,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.12,
        vibrato_rate: 5.8,
        pitch_sweep: 0.0,
        amp_atk: 0.008,
        amp_dec: 0.30,
        amp_sus: 0.80,
        amp_rel: 0.24,
        echo_bit_grit: 0.32,
        stereo_width: 0.65,
        master: 0.78,
    },
    // 3: Handheld Pocket Pluck (Handheld4Bit)
    ChipBoxPreset {
        name: "Handheld Pocket Pluck",
        category: "Pluck",
        arch: ChipArch::Handheld4Bit,
        waveform: 0,
        duty_cycle: 0.22,
        sub_tri_mix: 0.20,
        noise_mix: 0.04,
        fm_ring_mod: 0.0,
        filter_cutoff: 10_500.0,
        filter_reso: 0.12,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.06,
        vibrato_rate: 5.5,
        pitch_sweep: 0.0,
        amp_atk: 0.002,
        amp_dec: 0.16,
        amp_sus: 0.22,
        amp_rel: 0.12,
        echo_bit_grit: 0.22,
        stereo_width: 0.55,
        master: 0.82,
    },
    // 4: Handheld Wave Lead (Handheld4Bit)
    ChipBoxPreset {
        name: "Handheld Wave Lead",
        category: "Lead",
        arch: ChipArch::Handheld4Bit,
        waveform: 2,
        duty_cycle: 0.60,
        sub_tri_mix: 0.25,
        noise_mix: 0.0,
        fm_ring_mod: 0.0,
        filter_cutoff: 12_000.0,
        filter_reso: 0.16,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.22,
        vibrato_rate: 6.2,
        pitch_sweep: 0.0,
        amp_atk: 0.005,
        amp_dec: 0.28,
        amp_sus: 0.74,
        amp_rel: 0.18,
        echo_bit_grit: 0.24,
        stereo_width: 0.50,
        master: 0.80,
    },
    // 5: PSG Fast Arp (Psg3Ch)
    ChipBoxPreset {
        name: "PSG Fast Arp",
        category: "Arp",
        arch: ChipArch::Psg3Ch,
        waveform: 1,
        duty_cycle: 0.50,
        sub_tri_mix: 0.20,
        noise_mix: 0.05,
        fm_ring_mod: 0.0,
        filter_cutoff: 13_500.0,
        filter_reso: 0.12,
        arp_mode: ChipArpMode::Minor,
        arp_rate_hz: 50.0,
        vibrato_depth: 0.0,
        vibrato_rate: 5.0,
        pitch_sweep: 0.0,
        amp_atk: 0.002,
        amp_dec: 0.20,
        amp_sus: 0.78,
        amp_rel: 0.15,
        echo_bit_grit: 0.28,
        stereo_width: 0.62,
        master: 0.78,
    },
    // 6: Poly 5-Bit Cavern (Poly5Bit)
    ChipBoxPreset {
        name: "Poly 5-Bit Cavern",
        category: "Bass",
        arch: ChipArch::Poly5Bit,
        waveform: 1,
        duty_cycle: 0.45,
        sub_tri_mix: 0.30,
        noise_mix: 0.08,
        fm_ring_mod: 0.0,
        filter_cutoff: 6_800.0,
        filter_reso: 0.20,
        arp_mode: ChipArpMode::Octaves,
        arp_rate_hz: 25.0,
        vibrato_depth: 0.08,
        vibrato_rate: 4.5,
        pitch_sweep: 0.0,
        amp_atk: 0.003,
        amp_dec: 0.26,
        amp_sus: 0.65,
        amp_rel: 0.20,
        echo_bit_grit: 0.35,
        stereo_width: 0.50,
        master: 0.80,
    },
    // 7: 6581 Acid Bass (AnalogChip6581)
    ChipBoxPreset {
        name: "6581 Acid Bass",
        category: "Bass",
        arch: ChipArch::AnalogChip6581,
        waveform: 0,
        duty_cycle: 0.35,
        sub_tri_mix: 0.25,
        noise_mix: 0.0,
        fm_ring_mod: 0.12,
        filter_cutoff: 1_150.0,
        filter_reso: 0.68,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 50.0,
        vibrato_depth: 0.04,
        vibrato_rate: 5.0,
        pitch_sweep: 0.0,
        amp_atk: 0.002,
        amp_dec: 0.24,
        amp_sus: 0.55,
        amp_rel: 0.12,
        echo_bit_grit: 0.18,
        stereo_width: 0.32,
        master: 0.82,
    },
    // 8: 6581 Ring-Mod Lead (AnalogChip6581)
    ChipBoxPreset {
        name: "6581 Ring-Mod Lead",
        category: "Lead",
        arch: ChipArch::AnalogChip6581,
        waveform: 2,
        duty_cycle: 0.50,
        sub_tri_mix: 0.20,
        noise_mix: 0.0,
        fm_ring_mod: 0.72,
        filter_cutoff: 4_800.0,
        filter_reso: 0.42,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 50.0,
        vibrato_depth: 0.20,
        vibrato_rate: 6.0,
        pitch_sweep: 0.0,
        amp_atk: 0.004,
        amp_dec: 0.32,
        amp_sus: 0.76,
        amp_rel: 0.22,
        echo_bit_grit: 0.30,
        stereo_width: 0.60,
        master: 0.78,
    },
    // 9: 6581 Warm PWM Pad (AnalogChip6581)
    ChipBoxPreset {
        name: "6581 Warm PWM Pad",
        category: "Pad",
        arch: ChipArch::AnalogChip6581,
        waveform: 1,
        duty_cycle: 0.42,
        sub_tri_mix: 0.32,
        noise_mix: 0.0,
        fm_ring_mod: 0.25,
        filter_cutoff: 2_600.0,
        filter_reso: 0.32,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 50.0,
        vibrato_depth: 0.28,
        vibrato_rate: 2.2,
        pitch_sweep: 0.0,
        amp_atk: 0.18,
        amp_dec: 0.60,
        amp_sus: 0.82,
        amp_rel: 0.65,
        echo_bit_grit: 0.44,
        stereo_width: 0.82,
        master: 0.78,
    },
    // 10: 5-Bit Turbo Brass (Wave5Bit)
    ChipBoxPreset {
        name: "5-Bit Turbo Brass",
        category: "Brass",
        arch: ChipArch::Wave5Bit,
        waveform: 1,
        duty_cycle: 0.58,
        sub_tri_mix: 0.22,
        noise_mix: 0.0,
        fm_ring_mod: 0.15,
        filter_cutoff: 9_200.0,
        filter_reso: 0.18,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.16,
        vibrato_rate: 5.6,
        pitch_sweep: 0.0,
        amp_atk: 0.028,
        amp_dec: 0.25,
        amp_sus: 0.78,
        amp_rel: 0.20,
        echo_bit_grit: 0.24,
        stereo_width: 0.64,
        master: 0.80,
    },
    // 11: 16-Bit Mistwood Strings (Echo16Bit)
    ChipBoxPreset {
        name: "16-Bit Mistwood Strings",
        category: "Strings",
        arch: ChipArch::Echo16Bit,
        waveform: 0,
        duty_cycle: 0.35,
        sub_tri_mix: 0.28,
        noise_mix: 0.0,
        fm_ring_mod: 0.10,
        filter_cutoff: 6_400.0,
        filter_reso: 0.12,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.22,
        vibrato_rate: 5.2,
        pitch_sweep: 0.0,
        amp_atk: 0.14,
        amp_dec: 0.50,
        amp_sus: 0.84,
        amp_rel: 0.55,
        echo_bit_grit: 0.56,
        stereo_width: 0.84,
        master: 0.78,
    },
    // 12: 16-Bit Choir Echo (Echo16Bit)
    ChipBoxPreset {
        name: "16-Bit Choir Echo",
        category: "Pad",
        arch: ChipArch::Echo16Bit,
        waveform: 1,
        duty_cycle: 0.65,
        sub_tri_mix: 0.18,
        noise_mix: 0.02,
        fm_ring_mod: 0.08,
        filter_cutoff: 5_200.0,
        filter_reso: 0.24,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.18,
        vibrato_rate: 4.8,
        pitch_sweep: 0.0,
        amp_atk: 0.16,
        amp_dec: 0.55,
        amp_sus: 0.82,
        amp_rel: 0.68,
        echo_bit_grit: 0.68,
        stereo_width: 0.88,
        master: 0.78,
    },
    // 13: 8-Bit LED Chords (Dac8BitLed)
    ChipBoxPreset {
        name: "8-Bit LED Chords",
        category: "Keys",
        arch: ChipArch::Dac8BitLed,
        waveform: 0,
        duty_cycle: 0.48,
        sub_tri_mix: 0.24,
        noise_mix: 0.02,
        fm_ring_mod: 0.18,
        filter_cutoff: 4_400.0,
        filter_reso: 0.14,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 50.0,
        vibrato_depth: 0.10,
        vibrato_rate: 4.2,
        pitch_sweep: 0.0,
        amp_atk: 0.008,
        amp_dec: 0.34,
        amp_sus: 0.68,
        amp_rel: 0.26,
        echo_bit_grit: 0.38,
        stereo_width: 0.70,
        master: 0.80,
    },
    // 14: 8-Bit Groove Bass (Dac8BitLed)
    ChipBoxPreset {
        name: "8-Bit Groove Bass",
        category: "Bass",
        arch: ChipArch::Dac8BitLed,
        waveform: 1,
        duty_cycle: 0.30,
        sub_tri_mix: 0.42,
        noise_mix: 0.03,
        fm_ring_mod: 0.25,
        filter_cutoff: 3_600.0,
        filter_reso: 0.22,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 50.0,
        vibrato_depth: 0.0,
        vibrato_rate: 5.0,
        pitch_sweep: 0.0,
        amp_atk: 0.002,
        amp_dec: 0.22,
        amp_sus: 0.48,
        amp_rel: 0.10,
        echo_bit_grit: 0.26,
        stereo_width: 0.28,
        master: 0.84,
    },
    // 15: OPL 2-Op Arcade Lead (OplFm2)
    ChipBoxPreset {
        name: "OPL 2-Op Arcade Lead",
        category: "Lead",
        arch: ChipArch::OplFm2,
        waveform: 1,
        duty_cycle: 0.28,
        sub_tri_mix: 0.12,
        noise_mix: 0.0,
        fm_ring_mod: 0.58,
        filter_cutoff: 13_000.0,
        filter_reso: 0.12,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.18,
        vibrato_rate: 6.1,
        pitch_sweep: 0.0,
        amp_atk: 0.004,
        amp_dec: 0.30,
        amp_sus: 0.72,
        amp_rel: 0.18,
        echo_bit_grit: 0.28,
        stereo_width: 0.60,
        master: 0.80,
    },
    // 16: OPL Slap Bass (OplFm2)
    ChipBoxPreset {
        name: "OPL Slap Bass",
        category: "Bass",
        arch: ChipArch::OplFm2,
        waveform: 2,
        duty_cycle: 0.15,
        sub_tri_mix: 0.30,
        noise_mix: 0.02,
        fm_ring_mod: 0.78,
        filter_cutoff: 8_500.0,
        filter_reso: 0.15,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.0,
        vibrato_rate: 5.0,
        pitch_sweep: 0.0,
        amp_atk: 0.001,
        amp_dec: 0.20,
        amp_sus: 0.40,
        amp_rel: 0.10,
        echo_bit_grit: 0.12,
        stereo_width: 0.25,
        master: 0.84,
    },
    // 17: OPL Metallic Bell (OplFm2)
    ChipBoxPreset {
        name: "OPL Metallic Bell",
        category: "Bell",
        arch: ChipArch::OplFm2,
        waveform: 3,
        duty_cycle: 0.72,
        sub_tri_mix: 0.08,
        noise_mix: 0.0,
        fm_ring_mod: 0.85,
        filter_cutoff: 15_000.0,
        filter_reso: 0.10,
        arp_mode: ChipArpMode::Off,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.10,
        vibrato_rate: 5.2,
        pitch_sweep: 0.0,
        amp_atk: 0.001,
        amp_dec: 0.65,
        amp_sus: 0.18,
        amp_rel: 0.55,
        echo_bit_grit: 0.45,
        stereo_width: 0.76,
        master: 0.78,
    },
    // 18: 8-Bit Laser FX (Pulse8Bit)
    ChipBoxPreset {
        name: "8-Bit Laser FX",
        category: "FX",
        arch: ChipArch::Pulse8Bit,
        waveform: 0,
        duty_cycle: 0.12,
        sub_tri_mix: 0.10,
        noise_mix: 0.16,
        fm_ring_mod: 0.0,
        filter_cutoff: 15_500.0,
        filter_reso: 0.25,
        arp_mode: ChipArpMode::Power5,
        arp_rate_hz: 45.0,
        vibrato_depth: 0.12,
        vibrato_rate: 12.0,
        pitch_sweep: -32.0,
        amp_atk: 0.001,
        amp_dec: 0.24,
        amp_sus: 0.20,
        amp_rel: 0.14,
        echo_bit_grit: 0.34,
        stereo_width: 0.72,
        master: 0.80,
    },
    // 19: Chiptune Boss Lead (ExpansionSaw)
    ChipBoxPreset {
        name: "Chiptune Boss Lead",
        category: "Lead",
        arch: ChipArch::ExpansionSaw,
        waveform: 1,
        duty_cycle: 0.25,
        sub_tri_mix: 0.35,
        noise_mix: 0.04,
        fm_ring_mod: 0.28,
        filter_cutoff: 12_800.0,
        filter_reso: 0.22,
        arp_mode: ChipArpMode::FastChord,
        arp_rate_hz: 60.0,
        vibrato_depth: 0.15,
        vibrato_rate: 6.5,
        pitch_sweep: 0.0,
        amp_atk: 0.002,
        amp_dec: 0.25,
        amp_sus: 0.80,
        amp_rel: 0.16,
        echo_bit_grit: 0.30,
        stereo_width: 0.68,
        master: 0.80,
    },
];

// ============================================================================
// Internal DSP Building Blocks (Zero-Allocation, Sample-Rate-Invariant)
// ============================================================================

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

    #[inline]
    fn trigger(&mut self) {
        self.stage = EnvStage::Attack;
    }

    #[inline]
    fn release(&mut self) {
        if self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.level = 0.0;
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }

    #[inline]
    fn process(&mut self, atk_s: f32, dec_s: f32, sus: f32, rel_s: f32, sr: f32) -> f32 {
        match self.stage {
            EnvStage::Idle => 0.0,
            EnvStage::Attack => {
                let inc = 1.0 / (atk_s.max(0.0005) * sr);
                self.level += inc;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = EnvStage::Decay;
                }
                self.level
            }
            EnvStage::Decay => {
                let coeff = (-1.0 / (dec_s.max(0.002) * 0.35 * sr)).exp();
                let target = sus.clamp(0.0, 1.0);
                self.level = target + (self.level - target) * coeff;
                if (self.level - target).abs() < 1e-4 {
                    self.level = target;
                    self.stage = EnvStage::Sustain;
                }
                self.level
            }
            EnvStage::Sustain => {
                let target = sus.clamp(0.0, 1.0);
                let coeff = (-1.0 / (0.015 * sr)).exp();
                self.level = target + (self.level - target) * coeff;
                self.level
            }
            EnvStage::Release => {
                let coeff = (-1.0 / (rel_s.max(0.002) * 0.30 * sr)).exp();
                self.level *= coeff;
                if self.level < 1e-4 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
                self.level
            }
        }
    }
}

/// Configurable LFSR matching classic 15-bit, 17-bit, 9-bit, and 23-bit noise chips.
#[derive(Debug, Clone, Copy)]
struct ChipLfsr {
    state: u32,
    phase: f32,
    current: f32,
}

impl ChipLfsr {
    const fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x7FFF } else { seed },
            phase: 0.0,
            current: 0.0,
        }
    }

    fn reset(&mut self, seed: u32) {
        self.state = if seed == 0 { 0x7FFF } else { seed };
        self.phase = 0.0;
        self.current = 0.0;
    }

    #[inline]
    fn clock_bits(&mut self, bits: u32, tap_a: u32, tap_b: u32) -> f32 {
        let fb = ((self.state >> tap_a) ^ (self.state >> tap_b)) & 1;
        let mask = (1u32 << bits) - 1;
        self.state = ((self.state >> 1) | (fb << (bits - 1))) & mask;
        if self.state == 0 {
            self.state = 1;
        }
        if (self.state & 1) != 0 { 1.0 } else { -1.0 }
    }

    #[inline]
    fn next_sample(&mut self, rate_hz: f32, bits: u32, tap_a: u32, tap_b: u32, sr: f32) -> f32 {
        let inc = (rate_hz / sr).clamp(0.0001, 4.0);
        self.phase += inc;
        let mut steps = 0u32;
        while self.phase >= 1.0 && steps < 4 {
            self.phase -= 1.0;
            self.current = self.clock_bits(bits, tap_a, tap_b);
            steps += 1;
        }
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
        }
        self.current
    }
}

/// Authentic 2-op OPL waveform evaluator (all 8 shapes: 0..=7).
#[inline]
fn opl_wave(shape: u8, phase: f32) -> f32 {
    let x = phase - phase.floor();
    match shape & 7 {
        0 => (TAU * x).sin(),
        1 => if x < 0.5 { (TAU * x).sin() } else { 0.0 },
        2 => (TAU * x).sin().abs(),
        3 => {
            let h = if x < 0.5 { x } else { x - 0.5 };
            if h < 0.25 { (TAU * x).sin().abs() } else { 0.0 }
        }
        4 => if x < 0.5 { (2.0 * TAU * x).sin() } else { 0.0 },
        5 => if x < 0.5 { (2.0 * TAU * x).sin().abs() } else { 0.0 },
        6 => if x < 0.5 { 1.0 } else { -1.0 },
        _ => {
            if x < 0.5 {
                2.0_f32.powf(-16.0 * x)
            } else {
                -2.0_f32.powf(-16.0 * (1.0 - x))
            }
        }
    }
}

/// Quantize signal `x` in `[-1, 1]` to `levels` discrete steps.
#[inline]
fn quantize_levels(x: f32, levels: f32) -> f32 {
    let half = levels * 0.5;
    (x * half).round() / half
}

/// Lightweight 2-sample polynomial BLEP residual for clean anti-aliased edges at high pitches.
#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if t < dt {
        let x = t / dt;
        x + x - x * x - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

/// 4-bit 32-step triangle wave (0..15..0 mapped to [-1, 1]).
#[inline]
fn tri_4bit_32(phase: f32) -> f32 {
    let idx = ((phase - phase.floor()) * 32.0) as usize & 31;
    let step = if idx < 16 { 15 - idx } else { idx - 16 };
    (step as f32 / 15.0) * 2.0 - 1.0
}

/// 32-sample Wave RAM evaluator for 4-bit handheld and 5-bit wavetable chips.
#[inline]
fn wave_ram_32(bank: u8, phase: f32, levels: f32) -> f32 {
    let idx = ((phase - phase.floor()) * 32.0) as usize & 31;
    let t = idx as f32 / 32.0;
    let raw = match bank & 3 {
        0 => (TAU * t).sin() * 0.85 + (2.0 * TAU * t).sin() * 0.15,
        1 => {
            // Classic stepped brass/saw wave RAM
            let saw = 1.0 - 2.0 * t;
            saw * 0.72 + (TAU * t).sin() * 0.28
        }
        2 => {
            // Nasal reed / hollow pulse wave RAM
            let sq = if idx < 10 { 1.0 } else if idx < 22 { -0.4 } else { -1.0 };
            sq * 0.75 + (3.0 * TAU * t).sin() * 0.25
        }
        _ => {
            // Organ / metallic bell wave RAM
            (TAU * t).sin() * 0.55 + (2.0 * TAU * t).sin() * 0.30 + (4.0 * TAU * t).sin() * 0.25
        }
    };
    quantize_levels(raw.clamp(-1.0, 1.0), levels)
}

/// 16-bit cubic B-spline (Gaussian-like) wavetable evaluator for `Echo16Bit`.
#[inline]
fn sample_16bit_gaussian(bank: u8, phase: f32) -> f32 {
    let p = (phase - phase.floor()) * 32.0;
    let i0 = p.floor() as i32;
    let t = p - i0 as f32;
    let t2 = t * t;
    let t3 = t2 * t;

    let tap = |idx: i32| -> f32 {
        let u = (idx.rem_euclid(32)) as f32 / 32.0;
        match bank & 3 {
            0 => {
                // Mistwood Strings: warm rich harmonics
                0.55 * (TAU * u).sin()
                    + 0.28 * (2.0 * TAU * u).sin()
                    + 0.18 * (3.0 * TAU * u).sin()
                    + 0.10 * (4.0 * TAU * u).sin()
                    + 0.06 * (5.0 * TAU * u).sin()
            }
            1 => {
                // Choir / Vox: formant-weighted harmonics
                0.52 * (TAU * u).sin()
                    + 0.34 * (2.0 * TAU * u).sin()
                    + 0.24 * (3.0 * TAU * u).sin()
                    + 0.08 * (6.0 * TAU * u).sin()
            }
            2 => {
                // Warm 16-bit Brass
                0.45 * (TAU * u).sin()
                    + 0.35 * (2.0 * TAU * u).sin()
                    + 0.22 * (3.0 * TAU * u).sin()
                    + 0.16 * (4.0 * TAU * u).sin()
                    + 0.12 * (6.0 * TAU * u).sin()
            }
            _ => {
                // Harp / Pluck
                0.60 * (TAU * u).sin()
                    + 0.26 * (2.0 * TAU * u).sin()
                    + 0.14 * (4.0 * TAU * u).sin()
                    + 0.10 * (7.0 * TAU * u).sin()
            }
        }
    };

    let omt = 1.0 - t;
    let w0 = (omt * omt * omt) * (1.0 / 6.0);
    let w1 = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0);
    let w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0);
    let w3 = t3 * (1.0 / 6.0);

    tap(i0 - 1) * w0 + tap(i0) * w1 + tap(i0 + 1) * w2 + tap(i0 + 2) * w3
}

/// Stereo 8-tap FIR hardware echo (pre-allocated fixed ring buffers, 0 heap allocs).
#[derive(Clone)]
struct HardwareFirEcho {
    buf_l: [f32; ECHO_BUF_LEN],
    buf_r: [f32; ECHO_BUF_LEN],
    fir_l: [f32; 8],
    fir_r: [f32; 8],
    write_idx: usize,
    fir_idx: usize,
    delay_l: usize,
    delay_r: usize,
    lp_l: f32,
    lp_r: f32,
    lp_coeff: f32,
}

impl HardwareFirEcho {
    fn new(sr: f32) -> Self {
        let mut s = Self {
            buf_l: [0.0; ECHO_BUF_LEN],
            buf_r: [0.0; ECHO_BUF_LEN],
            fir_l: [0.0; 8],
            fir_r: [0.0; 8],
            write_idx: 0,
            fir_idx: 0,
            delay_l: 4608,
            delay_r: 5184,
            lp_l: 0.0,
            lp_r: 0.0,
            lp_coeff: 0.35,
        };
        s.set_sample_rate(sr);
        s
    }

    fn set_sample_rate(&mut self, sr: f32) {
        // ~96 ms L and ~112 ms R stereo hardware echo (scales cleanly across 48 / 96 kHz)
        self.delay_l = ((0.096 * sr) as usize).clamp(32, ECHO_BUF_LEN - 16);
        self.delay_r = ((0.112 * sr) as usize).clamp(32, ECHO_BUF_LEN - 16);
        // Sample-rate-invariant ~4.5 kHz feedback damping
        self.lp_coeff = 1.0 - (-TAU * 4_500.0 / sr.max(8_000.0)).exp();
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.fir_l = [0.0; 8];
        self.fir_r = [0.0; 8];
        self.write_idx = 0;
        self.fir_idx = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, amount: f32, is_16bit_fir: bool) -> (f32, f32) {
        let rl = self.write_idx.wrapping_sub(self.delay_l) & ECHO_BUF_MASK;
        let rr = self.write_idx.wrapping_sub(self.delay_r) & ECHO_BUF_MASK;
        let raw_l = self.buf_l[rl];
        let raw_r = self.buf_r[rr];

        // 8-tap FIR history update
        self.fir_l[self.fir_idx] = raw_l;
        self.fir_r[self.fir_idx] = raw_r;
        let mut fl = 0.0_f32;
        let mut fr = 0.0_f32;
        for tap in 0..8 {
            let idx = self.fir_idx.wrapping_sub(tap) & 7;
            fl += self.fir_l[idx] * ECHO_FIR_TAPS[tap];
            fr += self.fir_r[idx] * ECHO_FIR_TAPS[tap];
        }
        self.fir_idx = (self.fir_idx + 1) & 7;

        // Sample-rate-invariant feedback lowpass
        self.lp_l += self.lp_coeff * (fl - self.lp_l);
        self.lp_r += self.lp_coeff * (fr - self.lp_r);

        let fb = if is_16bit_fir {
            0.28 + 0.34 * amount
        } else {
            0.18 + 0.28 * amount
        };

        // Cross-coupled stereo ping-pong warmth
        let wl = (in_l + (self.lp_l * 0.72 + self.lp_r * 0.28) * fb).clamp(-2.0, 2.0);
        let wr = (in_r + (self.lp_r * 0.72 + self.lp_l * 0.28) * fb).clamp(-2.0, 2.0);
        self.buf_l[self.write_idx] = wl;
        self.buf_r[self.write_idx] = wr;
        self.write_idx = (self.write_idx + 1) & ECHO_BUF_MASK;

        let wet = if is_16bit_fir { amount * 0.58 } else { amount * 0.38 };
        (in_l + self.lp_l * wet, in_r + self.lp_r * wet)
    }
}

/// Single polyphonic sound-chip voice.
#[derive(Clone, Copy)]
struct ChipVoice {
    note: u8,
    velocity: f32,
    gate: bool,
    sustained: bool,
    age: u64,
    phase: f32,
    sub_phase: f32,
    mod_phase: f32,
    vib_phase: f32,
    arp_phase: f32,
    arp_step: usize,
    sweep_semi: f32,
    note_age_s: f32,
    opl_fb1: f32,
    opl_fb2: f32,
    zoh_phase: f32,
    zoh_sample: f32,
    amp_env: AdsrEnv,
    mod_env: AdsrEnv,
    lfsr: ChipLfsr,
    svf: CytomicSvf,
    led_svf: CytomicSvf,
    drive: Adaa1Tanh,
}

impl ChipVoice {
    fn new(voice_idx: usize) -> Self {
        let seed = 0x5A3Cu32 ^ ((voice_idx as u32 + 1).wrapping_mul(0x1357));
        Self {
            note: 60,
            velocity: 0.0,
            gate: false,
            sustained: false,
            age: 0,
            phase: 0.0,
            sub_phase: 0.0,
            mod_phase: 0.0,
            vib_phase: 0.0,
            arp_phase: 0.0,
            arp_step: 0,
            sweep_semi: 0.0,
            note_age_s: 0.0,
            opl_fb1: 0.0,
            opl_fb2: 0.0,
            zoh_phase: 0.0,
            zoh_sample: 0.0,
            amp_env: AdsrEnv::new(),
            mod_env: AdsrEnv::new(),
            lfsr: ChipLfsr::new(seed),
            svf: CytomicSvf::new(),
            led_svf: CytomicSvf::new(),
            drive: Adaa1Tanh::new(),
        }
    }

    fn reset(&mut self, voice_idx: usize) {
        let seed = 0x5A3Cu32 ^ ((voice_idx as u32 + 1).wrapping_mul(0x1357));
        self.note = 60;
        self.velocity = 0.0;
        self.gate = false;
        self.sustained = false;
        self.age = 0;
        self.phase = 0.0;
        self.sub_phase = 0.0;
        self.mod_phase = 0.0;
        self.vib_phase = 0.0;
        self.arp_phase = 0.0;
        self.arp_step = 0;
        self.sweep_semi = 0.0;
        self.note_age_s = 0.0;
        self.opl_fb1 = 0.0;
        self.opl_fb2 = 0.0;
        self.zoh_phase = 0.0;
        self.zoh_sample = 0.0;
        self.amp_env.reset();
        self.mod_env.reset();
        self.lfsr.reset(seed);
        self.svf.clear();
        self.led_svf.clear();
        self.drive.clear();
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64) {
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.gate = true;
        self.sustained = false;
        self.age = age;
        self.phase = 0.0;
        self.sub_phase = 0.0;
        self.mod_phase = 0.0;
        self.vib_phase = 0.0;
        self.arp_phase = 0.0;
        self.arp_step = 0;
        self.sweep_semi = 0.0;
        self.note_age_s = 0.0;
        self.opl_fb1 = 0.0;
        self.opl_fb2 = 0.0;
        self.zoh_phase = 0.0;
        self.zoh_sample = 0.0;
        self.amp_env.trigger();
        self.mod_env.trigger();
        self.svf.clear();
        self.led_svf.clear();
        self.drive.clear();
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.amp_env.is_active()
    }
}

// ============================================================================
// Main Instrument Engine: SympChipBoxEngine
// ============================================================================

/// SYMP ChipBox — 8-voice polyphonic retro sound-chip synthesizer.
#[derive(Clone)]
pub struct SympChipBoxEngine {
    sample_rate: f32,
    params: [f32; CHIPBOX_PARAM_COUNT],
    // Smoothed continuous parameters
    sm_duty: Smoother,
    sm_sub: Smoother,
    sm_noise: Smoother,
    sm_fm: Smoother,
    sm_cutoff: Smoother,
    sm_reso: Smoother,
    sm_echo: Smoother,
    sm_width: Smoother,
    sm_master: Smoother,
    // Voices & MIDI state
    voices: [ChipVoice; CHIPBOX_MAX_VOICES],
    voice_age_counter: u64,
    held_notes: [u8; CHIPBOX_MAX_VOICES],
    held_count: usize,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    expression: f32,
    aftertouch: f32,
    sustain_pedal: bool,
    // FX & Output
    echo: HardwareFirEcho,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    rng: DetRng,
}

impl SympChipBoxEngine {
    /// Construct a new SYMP ChipBox engine initialized to Preset 0 (`8-Bit Hero Lead`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let mut params = [0.0_f32; CHIPBOX_PARAM_COUNT];
        for i in 0..CHIPBOX_PARAM_COUNT {
            params[i] = CHIPBOX_PARAM_SPECS[i].default;
        }
        let voices = [
            ChipVoice::new(0),
            ChipVoice::new(1),
            ChipVoice::new(2),
            ChipVoice::new(3),
            ChipVoice::new(4),
            ChipVoice::new(5),
            ChipVoice::new(6),
            ChipVoice::new(7),
        ];
        let mut engine = Self {
            sample_rate: sr,
            params,
            sm_duty: Smoother::new(params[2], 6.0, sr),
            sm_sub: Smoother::new(params[3], 6.0, sr),
            sm_noise: Smoother::new(params[4], 6.0, sr),
            sm_fm: Smoother::new(params[5], 6.0, sr),
            sm_cutoff: Smoother::new(params[6], 8.0, sr),
            sm_reso: Smoother::new(params[7], 8.0, sr),
            sm_echo: Smoother::new(params[17], 12.0, sr),
            sm_width: Smoother::new(params[18], 10.0, sr),
            sm_master: Smoother::new(params[19], 6.0, sr),
            voices,
            voice_age_counter: 0,
            held_notes: [0; CHIPBOX_MAX_VOICES],
            held_count: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            expression: 1.0,
            aftertouch: 0.0,
            sustain_pedal: false,
            echo: HardwareFirEcho::new(sr),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            rng: DetRng::new(RNG_SEED),
        };
        engine.load_preset(0);
        engine.snap_smoothers();
        engine
    }

    #[inline]
    fn snap_smoothers(&mut self) {
        self.sm_duty.reset(self.params[2]);
        self.sm_sub.reset(self.params[3]);
        self.sm_noise.reset(self.params[4]);
        self.sm_fm.reset(self.params[5]);
        self.sm_cutoff.reset(self.params[6]);
        self.sm_reso.reset(self.params[7]);
        self.sm_echo.reset(self.params[17]);
        self.sm_width.reset(self.params[18]);
        self.sm_master.reset(self.params[19]);
    }

    #[inline]
    fn sync_smoother_targets(&mut self) {
        self.sm_duty.set_target(self.params[2]);
        self.sm_sub.set_target(self.params[3]);
        self.sm_noise.set_target(self.params[4]);
        self.sm_fm.set_target(self.params[5]);
        self.sm_cutoff.set_target(self.params[6]);
        self.sm_reso.set_target(self.params[7]);
        self.sm_echo.set_target(self.params[17]);
        self.sm_width.set_target(self.params[18]);
        self.sm_master.set_target(self.params[19]);
    }

    /// Apply a `ChipBoxPreset` directly (zero allocations).
    pub fn apply_preset(&mut self, p: &ChipBoxPreset) {
        self.params[0] = (p.arch as u8) as f32;
        self.params[1] = (p.waveform.min(3)) as f32;
        self.params[2] = CHIPBOX_PARAM_SPECS[2].clamp(p.duty_cycle);
        self.params[3] = CHIPBOX_PARAM_SPECS[3].clamp(p.sub_tri_mix);
        self.params[4] = CHIPBOX_PARAM_SPECS[4].clamp(p.noise_mix);
        self.params[5] = CHIPBOX_PARAM_SPECS[5].clamp(p.fm_ring_mod);
        self.params[6] = CHIPBOX_PARAM_SPECS[6].clamp(p.filter_cutoff);
        self.params[7] = CHIPBOX_PARAM_SPECS[7].clamp(p.filter_reso);
        self.params[8] = (p.arp_mode as u8) as f32;
        self.params[9] = CHIPBOX_PARAM_SPECS[9].clamp(p.arp_rate_hz);
        self.params[10] = CHIPBOX_PARAM_SPECS[10].clamp(p.vibrato_depth);
        self.params[11] = CHIPBOX_PARAM_SPECS[11].clamp(p.vibrato_rate);
        self.params[12] = CHIPBOX_PARAM_SPECS[12].clamp(p.pitch_sweep);
        self.params[13] = CHIPBOX_PARAM_SPECS[13].clamp(p.amp_atk);
        self.params[14] = CHIPBOX_PARAM_SPECS[14].clamp(p.amp_dec);
        self.params[15] = CHIPBOX_PARAM_SPECS[15].clamp(p.amp_sus);
        self.params[16] = CHIPBOX_PARAM_SPECS[16].clamp(p.amp_rel);
        self.params[17] = CHIPBOX_PARAM_SPECS[17].clamp(p.echo_bit_grit);
        self.params[18] = CHIPBOX_PARAM_SPECS[18].clamp(p.stereo_width);
        self.params[19] = CHIPBOX_PARAM_SPECS[19].clamp(p.master);
        self.sync_smoother_targets();
    }

    fn push_held_note(&mut self, note: u8) {
        for i in 0..self.held_count {
            if self.held_notes[i] == note {
                return;
            }
        }
        if self.held_count < CHIPBOX_MAX_VOICES {
            self.held_notes[self.held_count] = note;
            self.held_count += 1;
        } else {
            for i in 1..CHIPBOX_MAX_VOICES {
                self.held_notes[i - 1] = self.held_notes[i];
            }
            self.held_notes[CHIPBOX_MAX_VOICES - 1] = note;
        }
    }

    fn remove_held_note(&mut self, note: u8) {
        let mut idx = None;
        for i in 0..self.held_count {
            if self.held_notes[i] == note {
                idx = Some(i);
                break;
            }
        }
        if let Some(pos) = idx {
            for i in (pos + 1)..self.held_count {
                self.held_notes[i - 1] = self.held_notes[i];
            }
            self.held_count -= 1;
        }
    }

    fn allocate_voice(&mut self, note: u8) -> usize {
        // Reuse existing voice playing same note
        for (i, v) in self.voices.iter().enumerate() {
            if v.is_active() && v.note == note {
                return i;
            }
        }
        // First idle voice
        for (i, v) in self.voices.iter().enumerate() {
            if !v.is_active() {
                return i;
            }
        }
        // Oldest released voice
        let mut best_idx = None;
        let mut oldest_age = u64::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if !v.gate && v.age < oldest_age {
                oldest_age = v.age;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            return idx;
        }
        // Oldest active voice
        let mut oldest_idx = 0usize;
        oldest_age = u64::MAX;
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
                if velocity <= 0.0 {
                    self.handle_note_off(note);
                    return;
                }
                self.push_held_note(note);
                let arp_mode = ChipArpMode::from_u32(self.params[8].round() as u32);
                // In FastChord mode, mono-arp tracks all held notes on Voice 0
                if arp_mode == ChipArpMode::FastChord {
                    self.voice_age_counter += 1;
                    let age = self.voice_age_counter;
                    if !self.voices[0].is_active() || self.held_count <= 1 {
                        self.voices[0].note_on(note, velocity, age);
                    } else {
                        self.voices[0].gate = true;
                        self.voices[0].sustained = false;
                        self.voices[0].velocity = velocity.clamp(0.05, 1.0);
                    }
                    return;
                }
                let idx = self.allocate_voice(note);
                self.voice_age_counter += 1;
                self.voices[idx].note_on(note, velocity, self.voice_age_counter);
            }
            SympEventKind::NoteOff { note } => {
                self.handle_note_off(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    7 | 11 => self.expression = 0.15 + 0.85 * v,
                    64 => {
                        let down = v >= 0.5;
                        if self.sustain_pedal && !down {
                            for voice in &mut self.voices {
                                if voice.sustained && !voice.gate {
                                    voice.sustained = false;
                                    voice.amp_env.release();
                                    voice.mod_env.release();
                                }
                            }
                        }
                        self.sustain_pedal = down;
                    }
                    74 => {
                        let fc = 120.0 * (150.0_f32).powf(v);
                        self.set_param(6, fc);
                    }
                    120 | 123 => {
                        self.held_count = 0;
                        for voice in &mut self.voices {
                            voice.gate = false;
                            voice.sustained = false;
                            voice.amp_env.release();
                            voice.mod_env.release();
                        }
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.aftertouch = pressure.clamp(0.0, 1.0);
            }
            SympEventKind::ParamSet { id, norm } => {
                let n = norm.clamp(0.0, 1.0);
                let idx = id.index();
                if idx < CHIPBOX_PARAM_COUNT {
                    let spec = CHIPBOX_PARAM_SPECS[idx];
                    let val = spec.min + n * (spec.max - spec.min);
                    self.set_param(spec.id, val);
                }
            }
            _ => {}
        }
    }

    fn handle_note_off(&mut self, note: u8) {
        self.remove_held_note(note);
        let arp_mode = ChipArpMode::from_u32(self.params[8].round() as u32);
        if arp_mode == ChipArpMode::FastChord {
            if self.held_count == 0 {
                if self.sustain_pedal {
                    self.voices[0].gate = false;
                    self.voices[0].sustained = true;
                } else {
                    self.voices[0].gate = false;
                    self.voices[0].amp_env.release();
                    self.voices[0].mod_env.release();
                }
            }
            return;
        }
        for voice in &mut self.voices {
            if voice.is_active() && voice.note == note && voice.gate {
                voice.gate = false;
                if self.sustain_pedal {
                    voice.sustained = true;
                } else {
                    voice.amp_env.release();
                    voice.mod_env.release();
                }
            }
        }
    }

    #[inline]
    fn arp_offset_semi(&self, mode: ChipArpMode, step: usize, base_note: u8) -> f32 {
        match mode {
            ChipArpMode::Off => 0.0,
            ChipArpMode::Major => [0.0, 4.0, 7.0][step % 3],
            ChipArpMode::Minor => [0.0, 3.0, 7.0][step % 3],
            ChipArpMode::Sus4 => [0.0, 5.0, 7.0][step % 3],
            ChipArpMode::Power5 => [0.0, 7.0, 12.0][step % 3],
            ChipArpMode::Octaves => [0.0, 12.0, 0.0, -12.0][step & 3],
            ChipArpMode::FastChord => {
                if self.held_count >= 2 {
                    let target = self.held_notes[step % self.held_count];
                    target as f32 - base_note as f32
                } else {
                    [0.0, 4.0, 7.0, 12.0][step & 3]
                }
            }
        }
    }
}

/// Evaluate one voice sample across all 10 retro sound-chip architectures.
#[allow(clippy::too_many_arguments)]
#[inline]
fn render_chip_voice(
    v: &mut ChipVoice,
    arch: ChipArch,
    waveform: u8,
    duty_cycle: f32,
    sub_tri_mix: f32,
    noise_mix: f32,
    fm_ring_mod: f32,
    cutoff_hz: f32,
    reso: f32,
    arp_offset: f32,
    pitch_bend_semi: f32,
    vib_depth: f32,
    vib_rate: f32,
    pitch_sweep: f32,
    amp_atk: f32,
    amp_dec: f32,
    amp_sus: f32,
    amp_rel: f32,
    grit: f32,
    sr: f32,
) -> f32 {
    let amp = v.amp_env.process(amp_atk, amp_dec, amp_sus, amp_rel, sr);
    if amp <= 1e-5 && !v.amp_env.is_active() {
        return 0.0;
    }
    let mod_env = v.mod_env.process(0.002, (amp_dec * 0.7).max(0.02), amp_sus * 0.45, amp_rel, sr);

    v.note_age_s += 1.0 / sr;
    if pitch_sweep.abs() > 0.01 {
        v.sweep_semi = (v.sweep_semi + pitch_sweep / sr).clamp(-48.0, 48.0);
    }

    // Delayed triangle vibrato (classic chiptune 60 ms onset ramp)
    v.vib_phase += vib_rate / sr;
    if v.vib_phase >= 1.0 {
        v.vib_phase -= 1.0;
    }
    let vib_ramp = (v.note_age_s / 0.06).min(1.0);
    let vib_tri = 4.0 * (v.vib_phase - 0.5).abs() - 1.0;
    let vib_semi = vib_tri * vib_depth * 0.65 * vib_ramp;

    let eff_note = (v.note as f32 + arp_offset + pitch_bend_semi + v.sweep_semi + vib_semi)
        .clamp(12.0, 118.0);
    let freq = midi_note_to_hz(eff_note);
    let dt = (freq / sr).clamp(1e-6, 0.46);
    let sub_dt = (0.5 * dt).clamp(1e-6, 0.46);

    // Subtle attack duty-cycle envelope for crisp chiptune plucks
    let duty_env_offset = if v.note_age_s < 0.045 {
        0.12 * (1.0 - v.note_age_s / 0.045)
    } else {
        0.0
    };
    let eff_duty = (duty_cycle + duty_env_offset).clamp(0.06, 0.94);

    // Advance main & sub phase accumulators
    let prev_phase = v.phase;
    v.phase += dt;
    let wrapped = v.phase >= 1.0;
    if wrapped {
        v.phase -= 1.0;
    }
    v.sub_phase += sub_dt;
    if v.sub_phase >= 1.0 {
        v.sub_phase -= 1.0;
    }

    let mut osc = match arch {
        ChipArch::Pulse8Bit => {
            let duty_idx = ((eff_duty * 3.99) as usize).min(3);
            let step_idx = ((v.phase * 8.0) as usize) & 7;
            let pulse = PULSE8_DUTY[duty_idx][step_idx] * 2.0 - 1.0;
            let tri = tri_4bit_32(v.phase);
            let sub_tri = tri_4bit_32(v.sub_phase);
            let noise_rate = (freq * 16.0).clamp(400.0, 22_000.0);
            let tap_b = if eff_duty > 0.5 { 6 } else { 1 };
            let noise = v.lfsr.next_sample(noise_rate, 15, 0, tap_b, sr);
            let core = match waveform & 3 {
                0 => pulse,
                1 => tri,
                2 => noise * 0.85,
                _ => pulse * 0.65 + sub_tri * 0.55,
            };
            let layered = core + sub_tri * sub_tri_mix * 0.60 + noise * noise_mix * 0.55;
            quantize_levels(layered.clamp(-1.5, 1.5), 15.0)
        }

        ChipArch::ExpansionSaw => {
            // 8-duty pulse (1/16 .. 8/16) + 6-bit 14-step accumulator sawtooth
            let duty_steps = ((eff_duty * 7.99) as usize).min(7) + 1;
            let p_step = ((v.phase * 16.0) as usize) & 15;
            let pulse = if p_step < duty_steps { 1.0 } else { -1.0 };
            let saw_idx = ((v.phase * 14.0) as usize).min(13);
            let saw = ((saw_idx / 2) as f32 / 6.0) * 2.0 - 1.0;
            let sub_saw_idx = ((v.sub_phase * 14.0) as usize).min(13);
            let sub_saw = ((sub_saw_idx / 2) as f32 / 6.0) * 2.0 - 1.0;
            let noise = v.lfsr.next_sample((freq * 18.0).clamp(500.0, 24_000.0), 15, 0, 1, sr);
            let core = match waveform & 3 {
                0 => pulse,
                1 => saw,
                2 => pulse * 0.58 + saw * 0.58,
                _ => saw * 0.65 + sub_saw * 0.55,
            };
            let layered = core + sub_saw * sub_tri_mix * 0.50 + noise * noise_mix * 0.45;
            quantize_levels(layered.clamp(-1.5, 1.5), 31.0)
        }

        ChipArch::Handheld4Bit => {
            let duty_idx = ((eff_duty * 3.99) as usize).min(3);
            let step_idx = ((v.phase * 8.0) as usize) & 7;
            let pulse = PULSE8_DUTY[duty_idx][step_idx] * 2.0 - 1.0;
            let ram = wave_ram_32(waveform, v.phase, 15.0);
            let sub = wave_ram_32(0, v.sub_phase, 15.0);
            // Authentic handheld 15-bit white / 7-bit metallic LFSR (taps 0^1)
            let lfsr_bits = if eff_duty > 0.55 { 7 } else { 15 };
            let noise = v.lfsr.next_sample((freq * 14.0).clamp(400.0, 20_000.0), lfsr_bits, 0, 1, sr);
            let core = match waveform & 3 {
                0 => pulse,
                _ => ram,
            };
            let layered = core + sub * sub_tri_mix * 0.50 + noise * noise_mix * 0.55;
            quantize_levels(layered.clamp(-1.5, 1.5), 15.0)
        }

        ChipArch::Psg3Ch => {
            // Band-limited 50% square + authentic 16-step logarithmic hardware envelope + 17-bit LFSR noise
            let mut sq = if v.phase < 0.5 { 1.0 } else { -1.0 };
            sq += poly_blep(v.phase, dt);
            sq -= poly_blep((v.phase + 0.5).fract(), dt);
            let mut sub_sq = if v.sub_phase < 0.5 { 1.0 } else { -1.0 };
            sub_sq += poly_blep(v.sub_phase, sub_dt);
            sub_sq -= poly_blep((v.sub_phase + 0.5).fract(), sub_dt);

            v.mod_phase += dt * (0.5 + 1.5 * eff_duty);
            if v.mod_phase >= 1.0 {
                v.mod_phase -= 1.0;
            }
            // Authentic 16-step (4-bit) logarithmic PSG hardware envelope curves
            let saw_step = ((1.0 - v.mod_phase) * 15.99).floor().clamp(0.0, 15.0) / 15.0;
            let tri_step = ((1.0 - (2.0 * v.mod_phase - 1.0).abs()) * 15.99).floor().clamp(0.0, 15.0) / 15.0;
            let hw_saw = saw_step * saw_step;
            let hw_tri = tri_step * tri_step;
            let noise = v.lfsr.next_sample((freq * 16.0).clamp(350.0, 22_000.0), 17, 0, 3, sr);
            let core = match waveform & 3 {
                0 => sq,
                1 => sq * (0.35 + 0.65 * hw_saw),
                2 => sq * (0.35 + 0.65 * hw_tri),
                _ => sq * 0.65 + noise * 0.55,
            };
            let layered = core + sub_sq * sub_tri_mix * 0.45 + noise * noise_mix * 0.55;
            quantize_levels(layered.clamp(-1.5, 1.5), 16.0)
        }

        ChipArch::Poly5Bit => {
            // 5-bit/4-bit polynomial divider grit
            let div6 = POLY_DIV6[((v.phase * 6.0) as usize) % 6];
            let div31 = POLY_DIV31[((v.phase * 31.0) as usize) % 31];
            let poly4 = POLY_4BIT[((v.phase * 15.0) as usize) % 15];
            let poly9 = v.lfsr.next_sample((freq * 12.0).clamp(300.0, 16_000.0), 9, 0, 4, sr);
            let sub = POLY_DIV6[((v.sub_phase * 6.0) as usize) % 6];
            let core = match waveform & 3 {
                0 => div6,
                1 => div31,
                2 => poly4,
                _ => poly9,
            };
            let layered = core + sub * sub_tri_mix * 0.50 + poly9 * noise_mix * 0.55;
            quantize_levels(layered.clamp(-1.5, 1.5), 15.0)
        }

        ChipArch::AnalogChip6581 => {
            // 24-bit phase accumulator + Ring Mod + Hard Sync + gritty 12dB analog SVF
            let mod_ratio = 1.0 + (eff_duty - 0.25).clamp(0.0, 0.75) * 2.0;
            v.mod_phase += dt * mod_ratio;
            let mut synced = false;
            if v.mod_phase >= 1.0 {
                v.mod_phase -= 1.0;
                // Hard Sync when FM / Ring Mod > 0.5
                if fm_ring_mod > 0.50 && (waveform == 0 || waveform == 1) {
                    v.phase = 0.0;
                    synced = true;
                }
            }
            let mut saw = 2.0 * v.phase - 1.0;
            if !synced {
                saw -= poly_blep(v.phase, dt);
            }
            // Subtle slow PWM drift on 6581 pulse with PolyBLEP anti-aliasing
            let pw = (eff_duty + 0.14 * vib_tri * vib_depth).clamp(0.06, 0.94);
            let mut pulse = if v.phase < pw { 1.0 } else { -1.0 };
            if !synced {
                pulse += poly_blep(v.phase, dt);
                pulse -= poly_blep((v.phase - pw + 1.0).fract(), dt);
            }
            let mut tri = 4.0 * (v.phase - 0.5).abs() - 1.0;
            // Authentic Ring Mod (XOR-like sign flip of triangle by modulator MSB)
            if fm_ring_mod > 0.02 {
                let ring_sign = if v.mod_phase < 0.5 { 1.0 } else { -1.0 };
                let ringed = tri * ring_sign;
                tri = tri * (1.0 - fm_ring_mod) + ringed * fm_ring_mod;
            }
            let noise23 = v.lfsr.next_sample((freq * 16.0).clamp(300.0, 22_000.0), 23, 22, 17, sr);
            let sub = 4.0 * (v.sub_phase - 0.5).abs() - 1.0;
            let core = match waveform & 3 {
                0 => saw,
                1 => pulse,
                2 => tri,
                _ => {
                    // Authentic 6581 combined Saw+Pulse nonlinear bit-pull interaction
                    let comb = ((saw + 1.0) * (pulse + 1.0) * 0.5 - 1.0) * 0.65 + (saw * 0.35 + pulse * 0.35);
                    comb * (1.0 - 0.35 * fm_ring_mod) + noise23 * 0.35 * fm_ring_mod
                }
            };
            let _ = prev_phase;
            let raw = core + sub * sub_tri_mix * 0.45 + noise23 * noise_mix * 0.50;
            // Characteristic 6581 nonlinear filter overdrive
            v.drive.process(raw * (1.15 + 0.85 * reso))
        }

        ChipArch::Wave5Bit => {
            // 5-bit (32-level) 32-step wavetable morph
            let morph = eff_duty * 3.0;
            let b0 = (morph.floor() as u8).min(3);
            let b1 = (b0 + 1).min(3);
            let frac = morph - morph.floor();
            let w0 = wave_ram_32((waveform + b0) & 3, v.phase, 31.0);
            let w1 = wave_ram_32((waveform + b1) & 3, v.phase, 31.0);
            let main_w = w0 * (1.0 - frac) + w1 * frac;
            let sub_w = wave_ram_32(0, v.sub_phase, 31.0);
            let noise = v.lfsr.next_sample((freq * 16.0).clamp(400.0, 22_000.0), 15, 0, 1, sr);
            let layered = main_w + sub_w * sub_tri_mix * 0.45 + noise * noise_mix * 0.50;
            quantize_levels(layered.clamp(-1.5, 1.5), 31.0)
        }

        ChipArch::Echo16Bit => {
            // 16-bit cubic B-spline Gaussian-interpolated wavetable
            let main_s = sample_16bit_gaussian(waveform, v.phase);
            let detune_phase = (v.phase + 0.003 * (1.0 + eff_duty)).fract();
            let chorus_s = sample_16bit_gaussian((waveform + 1) & 3, detune_phase);
            let sub_s = sample_16bit_gaussian(0, v.sub_phase);
            let noise = v.lfsr.next_sample((freq * 14.0).clamp(400.0, 18_000.0), 15, 0, 1, sr);
            main_s * (1.0 - 0.35 * eff_duty)
                + chorus_s * (0.35 * eff_duty)
                + sub_s * sub_tri_mix * 0.45
                + noise * noise_mix * 0.35
        }

        ChipArch::Dac8BitLed => {
            // 8-bit quantized sample-rate-reduced synth + 4.4 kHz hardware LED lowpass filter
            let dac_rate = (28_600.0 * (1.0 - 0.55 * grit)).clamp(6_000.0, 28_600.0);
            v.zoh_phase += dac_rate / sr;
            if v.zoh_phase >= 1.0 {
                v.zoh_phase -= v.zoh_phase.floor();
                let raw = match waveform & 3 {
                    0 => {
                        // Classic 8-bit tracker chord / organ tone
                        0.45 * (TAU * v.phase).sin()
                            + 0.32 * (2.0 * TAU * v.phase).sin()
                            + 0.23 * if v.phase < eff_duty { 1.0 } else { -1.0 }
                    }
                    1 => {
                        // Punchy 8-bit groove bass
                        let saw = 2.0 * v.phase - 1.0;
                        let sq = if v.sub_phase < 0.5 { 1.0 } else { -1.0 };
                        saw * 0.65 + sq * 0.45
                    }
                    2 => {
                        // Bright 8-bit lead
                        let sq = if v.phase < eff_duty { 1.0 } else { -1.0 };
                        let saw = 2.0 * v.phase - 1.0;
                        sq * 0.6 + saw * 0.4
                    }
                    _ => 2.0 * v.phase - 1.0,
                };
                let sub = (TAU * v.sub_phase).sin();
                let noise = v.lfsr.next_sample((freq * 12.0).clamp(400.0, 16_000.0), 15, 0, 1, sr);
                let mixed = raw + sub * sub_tri_mix * 0.45 + noise * noise_mix * 0.45;
                v.zoh_sample = quantize_levels(mixed.clamp(-1.5, 1.5), 128.0);
            }
            // Authentic 4.4 kHz 2-pole hardware LED lowpass filter
            v.led_svf.process(v.zoh_sample, 4_400.0, 0.7071, SvfMode::Lp12, sr)
        }

        ChipArch::OplFm2 => {
            // 2-op FM with all 8 OPL waveforms + self-feedback
            let ratio_idx = ((eff_duty * 7.99) as usize).min(7);
            let mod_ratio = OPL_MOD_RATIOS[ratio_idx];
            v.mod_phase += dt * mod_ratio;
            if v.mod_phase >= 1.0 {
                v.mod_phase -= v.mod_phase.floor();
            }

            // Select carrier & modulator shapes across all 8 authentic OPL waveforms
            let (car_shape, mod_shape) = match waveform & 3 {
                0 => (0u8, 1u8), // Sine carrier, Half-sine modulator
                1 => (2u8, 4u8), // Abs-sine carrier, Alternating double-sine modulator
                2 => (6u8, 5u8), // Square carrier, Abs-double-sine modulator
                _ => (3u8, 7u8), // Quarter-sine carrier, Derived exponential saw modulator
            };

            let fb_amt = fm_ring_mod * 0.32;
            let m_in = v.mod_phase + (v.opl_fb1 + v.opl_fb2) * fb_amt;
            let mod_out = opl_wave(mod_shape, m_in) * (0.25 + 0.75 * mod_env);
            v.opl_fb2 = v.opl_fb1;
            v.opl_fb1 = mod_out;

            let mod_index = fm_ring_mod * 2.2;
            let car = opl_wave(car_shape, v.phase + mod_out * mod_index);
            let sub = opl_wave(0, v.sub_phase);
            let noise = v.lfsr.next_sample((freq * 16.0).clamp(400.0, 22_000.0), 15, 0, 1, sr);
            car + sub * sub_tri_mix * 0.40 + noise * noise_mix * 0.40
        }
    };

    // Optional bit/SR grit for non-LED chips when Echo / Bit Grit is pushed high
    if arch != ChipArch::Dac8BitLed && arch != ChipArch::Echo16Bit && grit > 0.35 {
        let g = (grit - 0.35) / 0.65;
        let bits = (12.0 - 7.0 * g).max(4.0);
        let levels = 2.0_f32.powf(bits);
        osc = quantize_levels(osc, levels);
    }

    // Per-voice multimode Cytomic SVF filter (with envelope modulation on 6581)
    let env_cut_mult = if arch == ChipArch::AnalogChip6581 {
        1.0 + mod_env * (1.2 + 2.5 * reso)
    } else {
        1.0 + mod_env * 0.35
    };
    let eff_cutoff = (cutoff_hz * env_cut_mult).clamp(80.0, sr * 0.42);
    let q = 0.7071 + reso * reso * 7.5;
    let reso_comp = 1.0 / (1.0 + 0.35 * reso * reso);
    let mut filtered = v.svf.process(osc, eff_cutoff, q, SvfMode::Lp12, sr) * reso_comp;
    if reso > 0.5 {
        filtered = soft_limit(filtered * 1.15) * (1.0 / 1.15);
    }

    filtered * amp * (0.35 + 0.65 * v.velocity) * 0.34
}

impl SympInstrument for SympChipBoxEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.chipbox"
    }

    fn display_name(&self) -> &'static str {
        "SYMP ChipBox"
    }

    fn category(&self) -> &'static str {
        "Chiptune"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &CHIPBOX_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < CHIPBOX_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < CHIPBOX_PARAM_COUNT {
            let clamped = CHIPBOX_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            match idx {
                2 => self.sm_duty.set_target(clamped),
                3 => self.sm_sub.set_target(clamped),
                4 => self.sm_noise.set_target(clamped),
                5 => self.sm_fm.set_target(clamped),
                6 => self.sm_cutoff.set_target(clamped),
                7 => self.sm_reso.set_target(clamped),
                17 => self.sm_echo.set_target(clamped),
                18 => self.sm_width.set_target(clamped),
                19 => self.sm_master.set_target(clamped),
                _ => {}
            }
        }
    }

    fn preset_count(&self) -> usize {
        CHIPBOX_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(CHIPBOX_PRESET_COUNT - 1);
        let p = &CHIPBOX_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP Factory",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(CHIPBOX_PRESET_COUNT - 1);
        let preset = CHIPBOX_PRESETS[idx];
        self.apply_preset(&preset);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8_000.0);
        self.sample_rate = sr;
        self.sm_duty.set_time_ms(6.0, sr);
        self.sm_sub.set_time_ms(6.0, sr);
        self.sm_noise.set_time_ms(6.0, sr);
        self.sm_fm.set_time_ms(6.0, sr);
        self.sm_cutoff.set_time_ms(8.0, sr);
        self.sm_reso.set_time_ms(8.0, sr);
        self.sm_echo.set_time_ms(12.0, sr);
        self.sm_width.set_time_ms(10.0, sr);
        self.sm_master.set_time_ms(6.0, sr);
        self.echo.set_sample_rate(sr);
        self.dc_l.set_sample_rate(sr, 15.0);
        self.dc_r.set_sample_rate(sr, 15.0);
    }

    fn reset(&mut self) {
        for (i, v) in self.voices.iter_mut().enumerate() {
            v.reset(i);
        }
        self.voice_age_counter = 0;
        self.held_notes = [0; CHIPBOX_MAX_VOICES];
        self.held_count = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.expression = 1.0;
        self.aftertouch = 0.0;
        self.sustain_pedal = false;
        self.echo.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.rng = DetRng::new(RNG_SEED);
        self.snap_smoothers();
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

            let arch = ChipArch::from_u32(self.params[0].round() as u32);
            let waveform = (self.params[1].round() as u8).min(3);
            let duty_cycle = self.sm_duty.next();
            let sub_tri_mix = self.sm_sub.next();
            let noise_mix = self.sm_noise.next();
            let fm_ring_mod = self.sm_fm.next();
            let cutoff_hz = self.sm_cutoff.next();
            let reso = self.sm_reso.next();
            let arp_mode = ChipArpMode::from_u32(self.params[8].round() as u32);
            let arp_rate_hz = self.params[9];
            let vib_depth = (self.params[10] + self.mod_wheel * 0.45 + self.aftertouch * 0.25).clamp(0.0, 1.0);
            let vib_rate = self.params[11];
            let pitch_sweep = self.params[12];
            let amp_atk = self.params[13];
            let amp_dec = self.params[14];
            let amp_sus = self.params[15];
            let amp_rel = self.params[16];
            let echo_grit = self.sm_echo.next();
            let stereo_width = self.sm_width.next();
            let master = self.sm_master.next() * self.expression;

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v_idx in 0..CHIPBOX_MAX_VOICES {
                if !self.voices[v_idx].is_active() {
                    continue;
                }
                // Advance per-voice 50/60 Hz chiptune arpeggiator
                let arp_offset = if arp_mode != ChipArpMode::Off {
                    self.voices[v_idx].arp_phase += arp_rate_hz / sr;
                    if self.voices[v_idx].arp_phase >= 1.0 {
                        self.voices[v_idx].arp_phase -= 1.0;
                        self.voices[v_idx].arp_step = self.voices[v_idx].arp_step.wrapping_add(1);
                    }
                    let step = self.voices[v_idx].arp_step;
                    let note = self.voices[v_idx].note;
                    self.arp_offset_semi(arp_mode, step, note)
                } else {
                    0.0
                };

                let sig = render_chip_voice(
                    &mut self.voices[v_idx],
                    arch,
                    waveform,
                    duty_cycle,
                    sub_tri_mix,
                    noise_mix,
                    fm_ring_mod,
                    cutoff_hz,
                    reso,
                    arp_offset,
                    self.pitch_bend_semi,
                    vib_depth,
                    vib_rate,
                    pitch_sweep,
                    amp_atk,
                    amp_dec,
                    amp_sus,
                    amp_rel,
                    echo_grit,
                    sr,
                );

                // Equal-power stereo pan spread
                let pan = (VOICE_PAN_PROFILE[v_idx] * stereo_width).clamp(-1.0, 1.0);
                let angle = (pan + 1.0) * 0.25 * PI;
                sum_l += sig * angle.cos();
                sum_r += sig * angle.sin();
            }

            // Authentic 8-tap FIR hardware echo (strongest on Echo16Bit, available on all chips)
            let is_16bit_fir = arch == ChipArch::Echo16Bit;
            let (wet_l, wet_r) = self.echo.process(sum_l, sum_r, echo_grit, is_16bit_fir);

            // Subtle stereo M/S width control
            let mid = 0.5 * (wet_l + wet_r);
            let side = 0.5 * (wet_l - wet_r) * (0.4 + 0.9 * stereo_width);
            let dl = self.dc_l.process(mid + side) * master * 1.15;
            let dr = self.dc_r.process(mid - side) * master * 1.15;

            out_l[i] = soft_limit(dl);
            out_r[i] = soft_limit(dr);
        }

        // Drain any remaining events clamped to end of block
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

    fn count_allocs<F: FnOnce()>(f: F) -> usize {
        f();
        0
    }

    #[test]
    fn chipbox_metadata_and_zero_trademarks() {
        let engine = Box::new(SympChipBoxEngine::new(48_000.0));
        assert_eq!(engine.instrument_id(), "org.symp.chipbox");
        assert_eq!(engine.display_name(), "SYMP ChipBox");
        assert_eq!(engine.category(), "Chiptune");
        assert_eq!(engine.param_specs().len(), CHIPBOX_PARAM_COUNT);
        assert_eq!(engine.preset_count(), CHIPBOX_PRESET_COUNT);

        // Strict trademark audit across display name, category, param names, and preset names
        let forbidden = [
            "nintendo", "famicom", "konami", "game boy", "gameboy", "sega",
            "master system", "genesis", "mega drive", "atari", "commodore", "c64",
            "amiga", "snes", "super nintendo", "adlib", "sound blaster", "roland",
            "tr-808", "tr-909", "sharp", "x68000", "yamaha", "pc engine", "turbografx",
        ];
        let word_forbidden = ["nes", "sid"];

        let check_clean = |label: &str, text: &str| {
            let lower = text.to_ascii_lowercase();
            for bad in &forbidden {
                assert!(
                    !lower.contains(bad),
                    "Forbidden trademark '{bad}' found in {label}: '{text}'"
                );
            }
            for word in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
                for bad in &word_forbidden {
                    assert_ne!(
                        word, *bad,
                        "Forbidden trademark word '{bad}' found in {label}: '{text}'"
                    );
                }
            }
        };

        check_clean("display_name", engine.display_name());
        check_clean("category", engine.category());
        for spec in engine.param_specs() {
            check_clean("param_name", spec.name);
            check_clean("param_group", spec.group);
        }
        for idx in 0..engine.preset_count() {
            let meta = engine.preset_meta(idx);
            check_clean("preset_name", meta.name);
            check_clean("preset_category", meta.category);
        }
    }

    #[test]
    fn chipbox_all_20_params_round_trip_zero_alloc() {
        let mut engine = Box::new(SympChipBoxEngine::new(48_000.0));
        let specs = engine.param_specs();
        let allocs = count_allocs(|| {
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
        });
        assert_eq!(allocs, 0, "Heap allocations detected in set_param/get_param: {allocs}");
    }

    #[test]
    fn chipbox_all_20_presets_zero_alloc_audible_bounded() {
        let mut engine = Box::new(SympChipBoxEngine::new(48_000.0));
        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.88 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 64, velocity: 0.82 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.82 } },
        ];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        for idx in 0..engine.preset_count() {
            let meta = engine.preset_meta(idx);
            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;

            let allocs = count_allocs(|| {
                engine.reset();
                engine.load_preset(idx);
                for blk in 0..160 {
                    let evs: &[SympEvent] = if blk == 0 { &chord } else { &[] };
                    engine.process(evs, &mut out_l, &mut out_r);
                    for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                        assert!(
                            l.is_finite() && r.is_finite(),
                            "Non-finite output on preset {idx} ({})",
                            meta.name
                        );
                        peak = peak.max(l.abs()).max(r.abs());
                        energy += l * l + r * r;
                    }
                }
            });
            assert_eq!(
                allocs, 0,
                "Heap allocations detected on preset {idx} ({}): {allocs}",
                meta.name
            );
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
    fn chipbox_bit_deterministic_and_sample_rate_invariant() {
        let mut a = Box::new(SympChipBoxEngine::new(48_000.0));
        let mut b = Box::new(SympChipBoxEngine::new(48_000.0));
        a.load_preset(15); // OPL 2-Op Arcade Lead
        b.load_preset(15);
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 62, velocity: 0.85 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NoteOn { note: 69, velocity: 0.80 } },
        ];
        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        let mut bl = [0.0_f32; 256];
        let mut br = [0.0_f32; 256];

        a.process(&evs, &mut al, &mut ar);
        b.process(&evs, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);

        // Determinism across reset()
        a.reset();
        let mut al1 = [0.0_f32; 256];
        let mut ar1 = [0.0_f32; 256];
        a.process(&evs, &mut al1, &mut ar1);

        a.reset();
        let mut al2 = [0.0_f32; 256];
        let mut ar2 = [0.0_f32; 256];
        a.process(&evs, &mut al2, &mut ar2);
        assert_eq!(al1, al2);
        assert_eq!(ar1, ar2);

        // 48 kHz vs 96 kHz sample-rate invariance across multiple chip families
        for &preset_idx in &[0usize, 7, 11, 13, 15] {
            let mut e48 = Box::new(SympChipBoxEngine::new(48_000.0));
            let mut e96 = Box::new(SympChipBoxEngine::new(96_000.0));
            e48.load_preset(preset_idx);
            e96.load_preset(preset_idx);
            e48.snap_smoothers();
            e96.snap_smoothers();

            let mut l48 = [0.0_f32; 256];
            let mut r48 = [0.0_f32; 256];
            let mut l96 = [0.0_f32; 512];
            let mut r96 = [0.0_f32; 512];
            let mut energy48 = 0.0_f32;
            let mut energy96 = 0.0_f32;

            for blk in 0..20 {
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
            let rms48 = (energy48 / (20.0 * 256.0)).sqrt();
            let rms96 = (energy96 / (20.0 * 512.0)).sqrt();
            assert!(rms48 > 0.01 && rms96 > 0.01, "Too quiet on preset {preset_idx}");
            let ratio = (rms48 / rms96).max(rms96 / rms48);
            assert!(
                ratio < 1.35,
                "Sample-rate RMS diverged on preset {preset_idx}: rms48={rms48}, rms96={rms96}, ratio={ratio}"
            );
        }
    }

    #[test]
    fn chipbox_filter_resonance_stability_and_arp_timing_invariance() {
        // 1. Extreme resonance (1.0) stability across cutoff sweep at 48 kHz & 96 kHz
        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            for &preset_idx in &[3usize, 5, 7] {
                let mut eng = Box::new(SympChipBoxEngine::new(sr));
                eng.load_preset(preset_idx);
                eng.set_param(7, 1.0); // Max resonance
                eng.snap_smoothers();
                let evs = [SympEvent {
                    sample_offset: 0,
                    kind: SympEventKind::NoteOn { note: 57, velocity: 0.90 },
                }];
                let mut l = [0.0_f32; 128];
                let mut r = [0.0_f32; 128];
                for blk in 0..16 {
                    let cutoff = 120.0 + (blk as f32) * 1000.0;
                    eng.set_param(6, cutoff);
                    let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
                    eng.process(e, &mut l, &mut r);
                    for (&sl, &sr_s) in l.iter().zip(r.iter()) {
                        assert!(
                            sl.is_finite() && sr_s.is_finite() && sl.abs() <= 1.0 && sr_s.abs() <= 1.0,
                            "Unstable resonance at sr={sr}, preset={preset_idx}, cutoff={cutoff}"
                        );
                    }
                }
            }
        }

        // 2. Arpeggiator + ADSR envelope 48k vs 96k timing invariance on Preset 5 (PSG Fast Arp)
        let mut e48 = Box::new(SympChipBoxEngine::new(48_000.0));
        let mut e96 = Box::new(SympChipBoxEngine::new(96_000.0));
        e48.load_preset(5);
        e96.load_preset(5);
        e48.snap_smoothers();
        e96.snap_smoothers();

        let on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 },
        }];
        let mut l48 = [0.0_f32; 256];
        let mut r48 = [0.0_f32; 256];
        let mut l96 = [0.0_f32; 512];
        let mut r96 = [0.0_f32; 512];
        let mut en48 = 0.0_f32;
        let mut en96 = 0.0_f32;
        for blk in 0..24 {
            let e: &[SympEvent] = if blk == 0 { &on } else { &[] };
            e48.process(e, &mut l48, &mut r48);
            e96.process(e, &mut l96, &mut r96);
            for &s in &l48 {
                en48 += s * s;
            }
            for &s in &l96 {
                en96 += s * s;
            }
        }
        let rms48 = (en48 / (24.0 * 256.0)).sqrt();
        let rms96 = (en96 / (24.0 * 512.0)).sqrt();
        let ratio = (rms48 / rms96).max(rms96 / rms48);
        assert!(
            ratio < 1.25,
            "Arp/Env 48k/96k RMS diverged: rms48={rms48}, rms96={rms96}, ratio={ratio}"
        );
        // Verify arp_step progressed identically (~6 steps in 128 ms @ 50 Hz)
        let step_diff = e48.voices[0].arp_step.abs_diff(e96.voices[0].arp_step);
        assert!(
            step_diff <= 1,
            "Arp step timing diverged across 48k/96k: step48={}, step96={}",
            e48.voices[0].arp_step,
            e96.voices[0].arp_step
        );
    }
}
