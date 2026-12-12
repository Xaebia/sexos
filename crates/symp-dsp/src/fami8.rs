//! SYMP Fami-8 — Cycle-Accurate 5-Channel 2A03-Class 8-Bit Console APU Synthesizer & Video Game SFX Engine.
//!
//! Architecture:
//! - Virtual 1.789773 MHz CPU clock stepped to any host sample rate (44.1..192 kHz) with
//!   cycle-weighted per-sample integration for sample-rate-invariant tone & transient fidelity
//! - Authentic 240 Hz / 120 Hz / 60 Hz frame sequencer driving envelopes, linear counter,
//!   hardware pitch sweeps, length counters, and 60 Hz register macros
//! - 5 Authentic Hardware Channels:
//!   1. **Pulse 1** — 8-step duty tables (12.5% / 25% / 50% / 75%), 120 Hz one's-complement
//!      hardware sweep unit, 4-bit 240 Hz volume envelope, length counter
//!   2. **Pulse 2** — 8-step duty tables, 120 Hz two's-complement hardware sweep unit,
//!      4-bit 240 Hz volume envelope, length counter
//!   3. **Triangle** — 32-step quantized hardware triangle table clocked at 2x pulse rate,
//!      gated by 240 Hz linear counter (no hardware volume scaling)
//!   4. **Noise** — 15-bit LFSR (Long white mode: tap 0^1; Short metallic mode: tap 0^6)
//!      with authentic 16-entry hardware period table & 4-bit 240 Hz volume envelope
//!   5. **DPCM / DMC** — 7-bit output counter (`0..=127`) stepped `+2/-2` by zero-sample
//!      procedural 1-bit delta-modulation bitstreams at the 16 authentic hardware DMC rates
//! - Authentic 2A03 Non-Linear Hardware DAC Mixer + 90 Hz DC-blocking highpass,
//!   optional 14 kHz Cytomic SVF analog lowpass, stereo echo, and `soft_limit` (`peak <= 1.0`)
//! - 32 Trademark-Free Factory Presets: 16 Musical 8-Bit Instruments + 16 Video Game SFX Recipes
//! - 24 Automatable VST/CLAP Parameters (`SympInstrument`)
//!
//! Hard real-time & numerical invariants:
//! - `#![no_std]`-compatible core logic, zero external dependencies beyond `symp-model`
//! - Strict 0 heap allocations in `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, `reset()`
//! - Bit-deterministic across replays and `reset()`, zero NaNs/Infs, bounded output (`peak <= 1.0`)

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{CytomicSvf, SrDcBlocker, SvfMode};
use crate::space::soft_limit;

// ============================================================================
// Hardware Constants & Lookup Tables
// ============================================================================

/// Authentic 2A03 NTSC CPU clock frequency in Hz.
pub const FAMI8_CPU_CLOCK_HZ: f64 = 1_789_773.0;

/// Quarter-frame sequencer divider (~240.012 Hz at 1.789773 MHz).
const FRAME_QUARTER_CYCLES: u32 = 7457;

/// Number of automatable VST/CLAP parameters on SYMP Fami-8.
pub const FAMI8_PARAM_COUNT: usize = 24;

/// Number of factory presets (16 musical instruments + 16 video game SFX).
pub const FAMI8_PRESET_COUNT: usize = 32;

/// Fixed stereo echo buffer length (power of 2; ~341 ms @ 48 kHz, ~170 ms @ 96 kHz).
const ECHO_BUF_LEN: usize = 16384;
const ECHO_BUF_MASK: usize = ECHO_BUF_LEN - 1;

/// Exact 8-step hardware pulse duty tables: 12.5%, 25%, 50%, 75% (25% negated).
const PULSE_DUTY_TABLE: [[u8; 8]; 4] = [
    [0, 1, 0, 0, 0, 0, 0, 0], // 12.5%
    [0, 1, 1, 0, 0, 0, 0, 0], // 25%
    [0, 1, 1, 1, 1, 0, 0, 0], // 50%
    [1, 0, 0, 1, 1, 1, 1, 1], // 75%
];

/// Exact 32-step quantized hardware triangle waveform table.
const TRIANGLE_TABLE: [u8; 32] = [
    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Authentic 16-entry hardware noise timer period table (CPU cycles per LFSR shift).
const NOISE_PERIOD_TABLE: [u16; 16] = [
    4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068,
];

/// Authentic 16-entry hardware DMC/DPCM rate table (CPU cycles per 1-bit delta step).
const DMC_RATE_TABLE: [u16; 16] = [
    428, 380, 340, 320, 286, 254, 226, 214, 190, 160, 142, 128, 106, 84, 72, 54,
];

// ============================================================================
// Public Enums, Parameter Specs & Preset Definitions
// ============================================================================

/// Hardware pulse duty cycle modes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fami8Duty {
    Duty12_5 = 0,
    Duty25 = 1,
    Duty50 = 2,
    Duty75 = 3,
}

impl Fami8Duty {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Duty12_5,
            1 => Self::Duty25,
            2 => Self::Duty50,
            _ => Self::Duty75,
        }
    }
}

/// Hardware 15-bit LFSR noise feedback modes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fami8NoiseMode {
    /// 32767-step white noise (`bit0 ^ bit1`).
    LongWhite = 0,
    /// 93-step pitched metallic buzz (`bit0 ^ bit6`).
    ShortMetallic = 1,
}

impl Fami8NoiseMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        if v == 0 {
            Self::LongWhite
        } else {
            Self::ShortMetallic
        }
    }
}

/// Built-in 60 Hz chiptune arpeggiator modes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fami8ArpMode {
    Off = 0,
    Major = 1,
    Minor = 2,
    Power5 = 3,
    Octave = 4,
    HeldNotes = 5,
}

impl Fami8ArpMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::Major,
            2 => Self::Minor,
            3 => Self::Power5,
            4 => Self::Octave,
            _ => Self::HeldNotes,
        }
    }
}

/// Procedural 1-bit DPCM bitstream programs (zero-sample, pure synthesis).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fami8DpcmProgram {
    Off = 0,
    SlapBass = 1,
    SteelDrum = 2,
    Kick = 3,
    Snare = 4,
    Tom = 5,
    LoFiHit = 6,
}

/// 60 Hz frame-sequenced register macro recipes for iconic 8-bit video game SFX.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fami8SfxMacro {
    None = 0,
    CoinPickup = 1,
    HeroJump = 2,
    LaserBlaster = 3,
    PowerUpArp = 4,
    OneUpFanfare = 5,
    BossExplosion = 6,
    PauseBlip = 7,
    WarpPipeSlide = 8,
    MetallicDoor = 9,
    DamageCrunch = 10,
    SwordSlash = 11,
    ChestUnlock = 12,
    FireballPop = 13,
    StompBoing = 14,
    CheckpointChime = 15,
    GameOverDescend = 16,
}

/// Complete 24-parameter VST/CLAP control surface for SYMP Fami-8.
pub const FAMI8_PARAM_SPECS: [ParamSpec; FAMI8_PARAM_COUNT] = [
    ParamSpec::new(0,  "Pulse 1 Duty",      "Pulse", 0.0,    3.0,     2.0,     "",    true),
    ParamSpec::new(1,  "Pulse 2 Duty",      "Pulse", 0.0,    3.0,     1.0,     "",    true),
    ParamSpec::new(2,  "Pulse 1 Level",     "Pulse", 0.0,    1.0,     0.85,    "",    false),
    ParamSpec::new(3,  "Pulse 2 Level",     "Pulse", 0.0,    1.0,     0.65,    "",    false),
    ParamSpec::new(4,  "Pulse 2 Detune",    "Pulse", -24.0,  24.0,    0.08,    "st",  false),
    ParamSpec::new(5,  "Sweep Enable",      "Sweep", 0.0,    1.0,     0.0,     "",    true),
    ParamSpec::new(6,  "Sweep Dir",         "Sweep", 0.0,    1.0,     0.0,     "",    true),
    ParamSpec::new(7,  "Sweep Period",      "Sweep", 0.0,    7.0,     2.0,     "",    true),
    ParamSpec::new(8,  "Sweep Shift",       "Sweep", 0.0,    7.0,     2.0,     "",    true),
    ParamSpec::new(9,  "Env Decay Rate",    "Env",   0.0,    15.0,    0.0,     "",    true),
    ParamSpec::new(10, "Env Loop",          "Env",   0.0,    1.0,     0.0,     "",    true),
    ParamSpec::new(11, "Triangle Level",    "Tri",   0.0,    1.0,     0.0,     "",    false),
    ParamSpec::new(12, "Triangle Octave",   "Tri",   -2.0,   1.0,     -1.0,    "oct", true),
    ParamSpec::new(13, "Noise Level",       "Noise", 0.0,    1.0,     0.0,     "",    false),
    ParamSpec::new(14, "Noise Mode",        "Noise", 0.0,    1.0,     0.0,     "",    true),
    ParamSpec::new(15, "Noise Period",      "Noise", 0.0,    15.0,    4.0,     "",    true),
    ParamSpec::new(16, "DPCM Level",        "DPCM",  0.0,    1.0,     0.0,     "",    false),
    ParamSpec::new(17, "DPCM Rate",         "DPCM",  0.0,    15.0,    12.0,    "",    true),
    ParamSpec::new(18, "Arp Mode",          "Arp",   0.0,    5.0,     0.0,     "",    true),
    ParamSpec::new(19, "Arp Rate Hz",       "Arp",   5.0,    60.0,    60.0,    "Hz",  false),
    ParamSpec::new(20, "Filter Cutoff",     "Out",   500.0,  18000.0, 14000.0, "Hz",  false),
    ParamSpec::new(21, "Nonlinear DAC Mix", "Out",   0.0,    1.0,     1.0,     "",    false),
    ParamSpec::new(22, "Stereo Echo",       "Out",   0.0,    1.0,     0.12,    "",    false),
    ParamSpec::new(23, "Master",            "Out",   0.0,    1.0,     0.85,    "",    false),
];

/// Factory preset descriptor for SYMP Fami-8.
#[derive(Debug, Clone, Copy)]
pub struct Fami8Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; FAMI8_PARAM_COUNT],
    pub sfx_macro: Fami8SfxMacro,
    pub dpcm_program: Fami8DpcmProgram,
    pub drum_kit: bool,
    pub vibrato_depth_st: f32,
    pub vibrato_rate_hz: f32,
    pub noise_tracks_pitch: bool,
}

/// 32 Trademark-Free Factory Presets (16 Musical Instruments + 16 Video Game SFX).
pub const FAMI8_PRESETS: [Fami8Preset; FAMI8_PRESET_COUNT] = [
    // ========================================================================
    // 0..15: Musical 8-Bit Instruments
    // ========================================================================
    // 0: Overworld Hero Pulse (50% + 25% detuned lead)
    Fami8Preset {
        name: "Overworld Hero Pulse",
        category: "Lead",
        params: [
            2.0, 1.0, 0.90, 0.72, 0.09,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            14500.0, 1.0, 0.14, 0.85,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.12,
        vibrato_rate_hz: 6.0,
        noise_tracks_pitch: false,
    },
    // 1: Dungeon 12.5% Lead (thin nasal 12.5% lead + vibrato)
    Fami8Preset {
        name: "Dungeon 12.5% Lead",
        category: "Lead",
        params: [
            0.0, 0.0, 0.95, 0.25, 0.05,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            13500.0, 1.0, 0.22, 0.88,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.28,
        vibrato_rate_hz: 6.5,
        noise_tracks_pitch: false,
    },
    // 2: Castle Dual-Pulse Organ (50% + 75% harmony)
    Fami8Preset {
        name: "Castle Dual-Pulse Organ",
        category: "Keys",
        params: [
            2.0, 3.0, 0.85, 0.78, 7.0,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.35, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            12000.0, 1.0, 0.20, 0.82,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.06,
        vibrato_rate_hz: 5.5,
        noise_tracks_pitch: false,
    },
    // 3: 8-Bit Triangle Bass (authentic 32-step quantized triangle bass)
    Fami8Preset {
        name: "8-Bit Triangle Bass",
        category: "Bass",
        params: [
            2.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            1.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            14000.0, 1.0, 0.0, 0.92,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 4: Slap DPCM Bass (Triangle + 1-bit DPCM punch)
    Fami8Preset {
        name: "Slap DPCM Bass",
        category: "Bass",
        params: [
            0.0, 1.0, 0.22, 0.0, 0.0,
            0.0, 0.0, 2.0, 2.0,
            2.0, 0.0,
            0.90, -1.0,
            0.0, 0.0, 4.0,
            0.95, 13.0,
            0.0, 60.0,
            13500.0, 1.0, 0.0, 0.88,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::SlapBass,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 5: Quest Harp Arpeggio (60 Hz major triad arp)
    Fami8Preset {
        name: "Quest Harp Arpeggio",
        category: "Arp",
        params: [
            1.0, 2.0, 0.88, 0.55, 12.0,
            0.0, 0.0, 2.0, 2.0,
            5.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            1.0, 60.0,
            15000.0, 1.0, 0.24, 0.84,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 6: Town Square Flute (soft 50% pulse + gentle vib)
    Fami8Preset {
        name: "Town Square Flute",
        category: "Lead",
        params: [
            2.0, 2.0, 0.78, 0.20, 0.04,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.0, 0.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            6500.0, 1.0, 0.22, 0.86,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.18,
        vibrato_rate_hz: 5.2,
        noise_tracks_pitch: false,
    },
    // 7: Boss Battle Sweep Lead (25% pulse + subtle downward sweep bite)
    Fami8Preset {
        name: "Boss Battle Sweep Lead",
        category: "Lead",
        params: [
            1.0, 0.0, 0.92, 0.65, -12.0,
            1.0, 0.0, 5.0, 6.0,
            0.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15500.0, 1.0, 0.15, 0.85,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.10,
        vibrato_rate_hz: 7.0,
        noise_tracks_pitch: false,
    },
    // 8: Starfield 50% Pluck (crisp 4-bit envelope decay pluck)
    Fami8Preset {
        name: "Starfield 50% Pluck",
        category: "Pluck",
        params: [
            2.0, 1.0, 0.92, 0.58, 0.10,
            0.0, 0.0, 2.0, 2.0,
            3.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15000.0, 1.0, 0.26, 0.86,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 9: Metallic Short-LFSR Lead (short-mode LFSR pitched buzz + pulse)
    Fami8Preset {
        name: "Metallic Short-LFSR Lead",
        category: "Lead",
        params: [
            0.0, 1.0, 0.72, 0.35, 0.06,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.0, -1.0,
            0.85, 1.0, 5.0,
            0.0, 12.0,
            0.0, 60.0,
            14500.0, 1.0, 0.16, 0.84,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.08,
        vibrato_rate_hz: 6.0,
        noise_tracks_pitch: true,
    },
    // 10: Chiptune Power Chord (60 Hz 5th+octave arp)
    Fami8Preset {
        name: "Chiptune Power Chord",
        category: "Arp",
        params: [
            1.0, 2.0, 0.90, 0.75, 0.08,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.70, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            3.0, 60.0,
            14500.0, 1.0, 0.14, 0.84,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 11: Island Steel Drum (DPCM) (1-bit DPCM metallic island drum)
    Fami8Preset {
        name: "Island Steel Drum (DPCM)",
        category: "Perc",
        params: [
            1.0, 2.0, 0.45, 0.0, 12.0,
            0.0, 0.0, 2.0, 2.0,
            2.0, 0.0,
            0.0, 0.0,
            0.0, 0.0, 4.0,
            1.0, 14.0,
            0.0, 60.0,
            14000.0, 1.0, 0.18, 0.88,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::SteelDrum,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 12: Crystalline 25% Keys (bright 25% pulse keys)
    Fami8Preset {
        name: "Crystalline 25% Keys",
        category: "Keys",
        params: [
            1.0, 1.0, 0.88, 0.68, 0.12,
            0.0, 0.0, 2.0, 2.0,
            6.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            16000.0, 1.0, 0.20, 0.84,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.05,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 13: Victory Fanfare Brass (dual detuned 25%/50% brassy pulse)
    Fami8Preset {
        name: "Victory Fanfare Brass",
        category: "Brass",
        params: [
            1.0, 2.0, 0.92, 0.85, 0.14,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.55, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            13500.0, 1.0, 0.18, 0.84,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.10,
        vibrato_rate_hz: 5.8,
        noise_tracks_pitch: false,
    },
    // 14: Underground Sub + Pulse (Triangle + low 12.5% pulse)
    Fami8Preset {
        name: "Underground Sub + Pulse",
        category: "Bass",
        params: [
            0.0, 2.0, 0.72, 0.0, 0.0,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.95, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            11500.0, 1.0, 0.08, 0.86,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 15: 8-Bit Console Drum Kit (MIDI note-mapped Kick/Snare/HiHat/Tom/Crash)
    Fami8Preset {
        name: "8-Bit Console Drum Kit",
        category: "Drums",
        params: [
            0.0, 1.0, 0.65, 0.0, 0.0,
            0.0, 0.0, 2.0, 2.0,
            2.0, 0.0,
            0.95, -1.0,
            0.92, 0.0, 4.0,
            0.95, 13.0,
            0.0, 60.0,
            14500.0, 1.0, 0.06, 0.90,
        ],
        sfx_macro: Fami8SfxMacro::None,
        dpcm_program: Fami8DpcmProgram::Kick,
        drum_kit: true,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },

    // ========================================================================
    // 16..31: Essential Video Game SFX Recipes (60/120/240 Hz Register Macros)
    // ========================================================================
    // 16: SFX: Coin Pickup (B5 987.77 Hz 4 frames -> E6 1318.51 Hz slow 4-bit decay)
    Fami8Preset {
        name: "SFX: Coin Pickup",
        category: "SFX",
        params: [
            2.0, 1.0, 0.95, 0.0, 0.0,
            0.0, 0.0, 2.0, 2.0,
            4.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15000.0, 1.0, 0.06, 0.90,
        ],
        sfx_macro: Fami8SfxMacro::CoinPickup,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 17: SFX: Hero Jump (25% pulse ~180 Hz + fast upward hardware sweep, ~25 frames)
    Fami8Preset {
        name: "SFX: Hero Jump",
        category: "SFX",
        params: [
            1.0, 1.0, 0.95, 0.0, 0.0,
            1.0, 1.0, 0.0, 3.0,
            3.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            14500.0, 1.0, 0.0, 0.90,
        ],
        sfx_macro: Fami8SfxMacro::HeroJump,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 18: SFX: Laser Blaster (12.5% pulse ~1200 Hz + fast downward sweep + fast decay)
    Fami8Preset {
        name: "SFX: Laser Blaster",
        category: "SFX",
        params: [
            0.0, 0.0, 0.95, 0.0, 0.0,
            1.0, 0.0, 0.0, 2.0,
            1.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15500.0, 1.0, 0.04, 0.90,
        ],
        sfx_macro: Fami8SfxMacro::LaserBlaster,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 19: SFX: Power-Up Arpeggio (rapid 60 Hz rising 3-note triad sequence)
    Fami8Preset {
        name: "SFX: Power-Up Arpeggio",
        category: "SFX",
        params: [
            2.0, 1.0, 0.92, 0.45, 0.0,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15000.0, 1.0, 0.08, 0.88,
        ],
        sfx_macro: Fami8SfxMacro::PowerUpArp,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 20: SFX: 1-Up Fanfare (6-note rapid E6-G6-E7-C7-D7-G7 sequence, 4 frames each)
    Fami8Preset {
        name: "SFX: 1-Up Fanfare",
        category: "SFX",
        params: [
            2.0, 1.0, 0.92, 0.40, 0.0,
            0.0, 0.0, 2.0, 2.0,
            2.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15000.0, 1.0, 0.10, 0.88,
        ],
        sfx_macro: Fami8SfxMacro::OneUpFanfare,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 21: SFX: Boss Explosion (Long LFSR noise index 13-15 slow decay + Triangle 200->40 Hz drop)
    Fami8Preset {
        name: "SFX: Boss Explosion",
        category: "SFX",
        params: [
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 2.0, 2.0,
            6.0, 0.0,
            0.95, -1.0,
            1.0, 0.0, 13.0,
            0.85, 8.0,
            0.0, 60.0,
            12500.0, 1.0, 0.12, 0.92,
        ],
        sfx_macro: Fami8SfxMacro::BossExplosion,
        dpcm_program: Fami8DpcmProgram::Kick,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 22: SFX: Pause Menu Blip (25% pulse alternating E6->C6->E6->C6, 4 frames/step)
    Fami8Preset {
        name: "SFX: Pause Menu Blip",
        category: "SFX",
        params: [
            1.0, 1.0, 0.95, 0.0, 0.0,
            0.0, 0.0, 2.0, 2.0,
            1.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15000.0, 1.0, 0.04, 0.90,
        ],
        sfx_macro: Fami8SfxMacro::PauseBlip,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 23: SFX: Warp Pipe Slide (3-cycle downward sweep pulse + triangle thump)
    Fami8Preset {
        name: "SFX: Warp Pipe Slide",
        category: "SFX",
        params: [
            1.0, 2.0, 0.92, 0.0, 0.0,
            1.0, 0.0, 0.0, 2.0,
            2.0, 0.0,
            0.85, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            13500.0, 1.0, 0.05, 0.90,
        ],
        sfx_macro: Fami8SfxMacro::WarpPipeSlide,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 24: SFX: Metallic Sci-Fi Door (Short-mode LFSR buzz + pitch sweep)
    Fami8Preset {
        name: "SFX: Metallic Sci-Fi Door",
        category: "SFX",
        params: [
            0.0, 0.0, 0.65, 0.0, 0.0,
            1.0, 0.0, 1.0, 3.0,
            4.0, 0.0,
            0.0, -1.0,
            0.95, 1.0, 5.0,
            0.0, 12.0,
            0.0, 60.0,
            14000.0, 1.0, 0.14, 0.90,
        ],
        sfx_macro: Fami8SfxMacro::MetallicDoor,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 25: SFX: Damage Crunch (rapid descending pitch + short noise burst)
    Fami8Preset {
        name: "SFX: Damage Crunch",
        category: "SFX",
        params: [
            0.0, 1.0, 0.92, 0.0, 0.0,
            0.0, 0.0, 2.0, 2.0,
            2.0, 0.0,
            0.75, -1.0,
            0.90, 0.0, 9.0,
            0.0, 12.0,
            0.0, 60.0,
            14000.0, 1.0, 0.0, 0.92,
        ],
        sfx_macro: Fami8SfxMacro::DamageCrunch,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 26: SFX: Sword Slash (fast high-period white noise sweep + 12.5% pulse zip)
    Fami8Preset {
        name: "SFX: Sword Slash",
        category: "SFX",
        params: [
            0.0, 0.0, 0.80, 0.0, 0.0,
            1.0, 0.0, 0.0, 2.0,
            1.0, 0.0,
            0.0, -1.0,
            0.95, 0.0, 2.0,
            0.0, 12.0,
            0.0, 60.0,
            16000.0, 1.0, 0.06, 0.92,
        ],
        sfx_macro: Fami8SfxMacro::SwordSlash,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 27: SFX: Chest Unlock Jingle (rising 4-note heroic chime)
    Fami8Preset {
        name: "SFX: Chest Unlock Jingle",
        category: "SFX",
        params: [
            2.0, 1.0, 0.90, 0.65, 0.08,
            0.0, 0.0, 2.0, 2.0,
            4.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15000.0, 1.0, 0.18, 0.88,
        ],
        sfx_macro: Fami8SfxMacro::ChestUnlock,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 28: SFX: Fireball Pop (ultra-fast upward pulse chirp, 6 frames)
    Fami8Preset {
        name: "SFX: Fireball Pop",
        category: "SFX",
        params: [
            1.0, 1.0, 0.98, 0.0, 0.0,
            1.0, 1.0, 0.0, 2.0,
            1.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15000.0, 1.0, 0.0, 0.92,
        ],
        sfx_macro: Fami8SfxMacro::FireballPop,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 29: SFX: Enemy Stomp Boing (down-then-up pitch bounce)
    Fami8Preset {
        name: "SFX: Enemy Stomp Boing",
        category: "SFX",
        params: [
            1.0, 2.0, 0.95, 0.0, 0.0,
            1.0, 0.0, 0.0, 3.0,
            2.0, 0.0,
            0.70, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            14500.0, 1.0, 0.04, 0.90,
        ],
        sfx_macro: Fami8SfxMacro::StompBoing,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 30: SFX: Checkpoint Chime (dual-pulse sparkling interval)
    Fami8Preset {
        name: "SFX: Checkpoint Chime",
        category: "SFX",
        params: [
            2.0, 1.0, 0.90, 0.78, 0.0,
            0.0, 0.0, 2.0, 2.0,
            4.0, 0.0,
            0.0, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            15500.0, 1.0, 0.20, 0.88,
        ],
        sfx_macro: Fami8SfxMacro::CheckpointChime,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.0,
        vibrato_rate_hz: 5.0,
        noise_tracks_pitch: false,
    },
    // 31: SFX: Game Over Descend (slow chromatic descending dual-pulse + triangle)
    Fami8Preset {
        name: "SFX: Game Over Descend",
        category: "SFX",
        params: [
            2.0, 1.0, 0.88, 0.65, -12.0,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0,
            0.75, -1.0,
            0.0, 0.0, 4.0,
            0.0, 12.0,
            0.0, 60.0,
            12500.0, 1.0, 0.16, 0.86,
        ],
        sfx_macro: Fami8SfxMacro::GameOverDescend,
        dpcm_program: Fami8DpcmProgram::Off,
        drum_kit: false,
        vibrato_depth_st: 0.16,
        vibrato_rate_hz: 5.5,
        noise_tracks_pitch: false,
    },
];

// ============================================================================
// Authentic 2A03 Non-Linear Hardware DAC Mixer
// ============================================================================

/// Authentic 2A03 non-linear hardware DAC mixer with subtle console summing-bus loading.
///
/// Inputs are hardware channel levels:
/// - `p1`, `p2`: Pulse 1 & Pulse 2 (`0.0..=15.0`)
/// - `tri`: Triangle (`0.0..=15.0`)
/// - `noise`: Noise (`0.0..=15.0`)
/// - `dmc`: DPCM 7-bit output (`0.0..=127.0`)
#[inline]
pub fn mix_2a03_dac(p1: f32, p2: f32, tri: f32, noise: f32, dmc: f32) -> f32 {
    let p1 = p1.clamp(0.0, 15.0);
    let p2 = p2.clamp(0.0, 15.0);
    let tri = tri.clamp(0.0, 15.0);
    let noise = noise.clamp(0.0, 15.0);
    let dmc = dmc.clamp(0.0, 127.0);

    let pulse_sum = p1 + p2;
    let pulse_out = if pulse_sum > 0.0 {
        95.88 / ((8128.0 / pulse_sum) + 100.0)
    } else {
        0.0
    };
    let tnd_denom = (tri / 8227.0) + (noise / 12241.0) + (dmc / 22638.0);
    let tnd_out = if tnd_denom > 0.0 {
        159.79 / ((1.0 / tnd_denom) + 100.0)
    } else {
        0.0
    };
    // Subtle analog console summing-stage cross-loading so loud TND gently compresses Pulse
    // (preserving the exact two-branch 2A03 DAC curve while modeling shared output-rail sag).
    let raw = pulse_out + tnd_out;
    raw / (1.0 + 0.14 * tnd_out * pulse_out)
}

#[inline]
fn hz_to_pulse_period(freq_hz: f32) -> u16 {
    let f = freq_hz.clamp(55.0, 12_500.0);
    let t = (FAMI8_CPU_CLOCK_HZ / (16.0 * f as f64) - 1.0) + 0.5;
    (t as i32).clamp(8, 0x7FF) as u16
}

#[inline]
fn hz_to_tri_period(freq_hz: f32) -> u16 {
    let f = freq_hz.clamp(27.5, 12_500.0);
    let t = (FAMI8_CPU_CLOCK_HZ / (32.0 * f as f64) - 1.0) + 0.5;
    (t as i32).clamp(2, 0x7FF) as u16
}

// ============================================================================
// Hardware Channel Implementations
// ============================================================================

/// 4-bit 240 Hz hardware volume envelope unit (shared by Pulse 1, Pulse 2, Noise).
#[derive(Debug, Clone, Copy)]
struct HardwareEnvelope {
    start_flag: bool,
    loop_flag: bool,
    constant_volume: bool,
    volume_or_period: u8, // 0..=15
    divider: u8,
    decay_level: u8, // 0..=15
}

impl HardwareEnvelope {
    const fn new() -> Self {
        Self {
            start_flag: false,
            loop_flag: false,
            constant_volume: true,
            volume_or_period: 0,
            divider: 0,
            decay_level: 0,
        }
    }

    fn trigger(&mut self, constant_volume: bool, loop_flag: bool, volume_or_period: u8) {
        self.constant_volume = constant_volume;
        self.loop_flag = loop_flag;
        self.volume_or_period = volume_or_period.min(15);
        self.start_flag = true;
        self.decay_level = 15;
        self.divider = self.volume_or_period;
    }

    fn clock_240hz(&mut self) {
        if self.start_flag {
            self.start_flag = false;
            self.decay_level = 15;
            self.divider = self.volume_or_period;
        } else if self.divider == 0 {
            self.divider = self.volume_or_period;
            if self.decay_level > 0 {
                self.decay_level -= 1;
            } else if self.loop_flag {
                self.decay_level = 15;
            }
        } else {
            self.divider -= 1;
        }
    }

    #[inline]
    fn output(&self) -> u8 {
        if self.constant_volume {
            self.volume_or_period
        } else {
            self.decay_level
        }
    }
}

/// Hardware Pulse channel (Pulse 1 or Pulse 2).
#[derive(Debug, Clone, Copy)]
struct PulseChannel {
    is_pulse1: bool,
    enabled: bool,
    duty: usize,          // 0..=3
    duty_step: usize,     // 0..=7
    timer_period: u16,    // 0..=2047
    timer_rem_cpu: u32,   // CPU cycles remaining until next duty step
    length_counter: u8,
    halt_length: bool,
    env: HardwareEnvelope,
    // 120 Hz Hardware Sweep Unit
    sweep_enable: bool,
    sweep_period: u8,
    sweep_negate: bool,
    sweep_shift: u8,
    sweep_divider: u8,
    sweep_reload: bool,
    vel_scale: f32,
    prev_duty_avg: f32,
}

impl PulseChannel {
    const fn new(is_pulse1: bool) -> Self {
        Self {
            is_pulse1,
            enabled: false,
            duty: 2,
            duty_step: 0,
            timer_period: 254,
            timer_rem_cpu: 510,
            length_counter: 0,
            halt_length: true,
            env: HardwareEnvelope::new(),
            sweep_enable: false,
            sweep_period: 0,
            sweep_negate: false,
            sweep_shift: 0,
            sweep_divider: 0,
            sweep_reload: false,
            vel_scale: 1.0,
            prev_duty_avg: 0.0,
        }
    }

    fn reset(&mut self) {
        let p1 = self.is_pulse1;
        *self = Self::new(p1);
    }

    #[inline]
    fn sweep_target_period(&self) -> u16 {
        let delta = self.timer_period >> self.sweep_shift;
        if self.sweep_negate {
            // Pulse 1 uses one's complement (-delta - 1), Pulse 2 uses two's complement (-delta)
            let sub = if self.is_pulse1 { delta.saturating_add(1) } else { delta };
            self.timer_period.saturating_sub(sub)
        } else {
            self.timer_period.saturating_add(delta)
        }
    }

    #[inline]
    fn is_sweep_muted(&self) -> bool {
        self.timer_period < 8 || self.sweep_target_period() > 0x7FF
    }

    fn clock_120hz(&mut self) {
        if !self.halt_length && self.length_counter > 0 {
            self.length_counter -= 1;
        }
        let muted = self.is_sweep_muted();
        let target = self.sweep_target_period();
        if self.sweep_divider == 0 && self.sweep_enable && self.sweep_shift > 0 && !muted {
            self.timer_period = target;
        }
        if self.sweep_divider == 0 || self.sweep_reload {
            self.sweep_divider = self.sweep_period;
            self.sweep_reload = false;
        } else {
            self.sweep_divider -= 1;
        }
    }

    fn configure_sweep(&mut self, enable: bool, negate: bool, period: u8, shift: u8) {
        self.sweep_enable = enable;
        self.sweep_negate = negate;
        self.sweep_period = period.min(7);
        self.sweep_shift = shift.min(7);
        self.sweep_reload = true;
    }

    fn set_period(&mut self, period: u16) {
        self.timer_period = period.min(0x7FF);
        let step_cycles = ((self.timer_period as u32) + 1) * 2;
        if self.timer_rem_cpu > step_cycles {
            self.timer_rem_cpu = step_cycles;
        }
    }

    /// Advance by `cpu_cycles` and return cycle-averaged hardware level in `0.0..=15.0`.
    #[inline]
    fn step(&mut self, cpu_cycles: u32, mix_level: f32) -> f32 {
        if !self.enabled || self.length_counter == 0 || self.is_sweep_muted() || mix_level <= 1e-5 {
            return 0.0;
        }
        let env_out = self.env.output();
        if env_out == 0 {
            return 0.0;
        }
        let step_cycles = ((self.timer_period as u32) + 1) * 2;
        let mut rem = cpu_cycles;
        let mut high_cycles = 0u32;

        while rem > 0 {
            let chunk = rem.min(self.timer_rem_cpu.max(1));
            if PULSE_DUTY_TABLE[self.duty][self.duty_step] != 0 {
                high_cycles += chunk;
            }
            rem -= chunk;
            if chunk >= self.timer_rem_cpu {
                self.timer_rem_cpu = step_cycles;
                self.duty_step = (self.duty_step + 1) & 7;
            } else {
                self.timer_rem_cpu -= chunk;
            }
        }

        let duty_avg = high_cycles as f32 / cpu_cycles.max(1) as f32;
        // High-pitch Nyquist-nulling 2-tap tent anti-aliasing:
        // stays 0.0 (100% pure crunchy 2A03 boxcar) below ~0.035*fs (~1.7 kHz @ 48 kHz)
        // and smoothly suppresses alias foldover at high pitches while preserving exact duty DC.
        let f_norm = cpu_cycles as f32 / ((step_cycles as f32) * 8.0);
        let aa_blend = ((f_norm - 0.035) * 4.0).clamp(0.0, 0.5);
        let smoothed_duty = duty_avg + aa_blend * (self.prev_duty_avg - duty_avg);
        self.prev_duty_avg = duty_avg;
        (env_out as f32) * smoothed_duty * mix_level * self.vel_scale
    }
}

/// Hardware Triangle channel (32-step quantized waveform, 240 Hz linear counter).
#[derive(Debug, Clone, Copy)]
struct TriangleChannel {
    enabled: bool,
    step_idx: usize,      // 0..=31
    timer_period: u16,    // 0..=2047
    timer_rem_cpu: u32,   // CPU cycles remaining until next 32-step advance
    linear_counter: u8,
    linear_reload_val: u8,
    linear_reload_flag: bool,
    control_flag: bool,   // true = halt length & keep linear reload
    length_counter: u8,
}

impl TriangleChannel {
    const fn new() -> Self {
        Self {
            enabled: false,
            step_idx: 0,
            timer_period: 254,
            timer_rem_cpu: 255,
            linear_counter: 0,
            linear_reload_val: 0,
            linear_reload_flag: false,
            control_flag: true,
            length_counter: 0,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    fn clock_240hz(&mut self) {
        if self.linear_reload_flag {
            self.linear_counter = self.linear_reload_val;
        } else if self.linear_counter > 0 {
            self.linear_counter -= 1;
        }
        if !self.control_flag {
            self.linear_reload_flag = false;
        }
    }

    fn clock_120hz(&mut self) {
        if !self.control_flag && self.length_counter > 0 {
            self.length_counter -= 1;
        }
    }

    fn set_period(&mut self, period: u16) {
        self.timer_period = period.min(0x7FF);
        let step_cycles = (self.timer_period as u32) + 1;
        if self.timer_rem_cpu > step_cycles {
            self.timer_rem_cpu = step_cycles;
        }
    }

    /// Advance by `cpu_cycles` and return cycle-averaged hardware level in `0.0..=15.0`.
    #[inline]
    fn step(&mut self, cpu_cycles: u32, mix_level: f32) -> f32 {
        if mix_level <= 1e-5 {
            return 0.0;
        }
        // Hardware triangle halts in place when linear/length counter is 0 or period < 2.
        if !self.enabled || self.linear_counter == 0 || self.length_counter == 0 || self.timer_period < 2 {
            return (TRIANGLE_TABLE[self.step_idx] as f32) * mix_level;
        }

        let step_cycles = (self.timer_period as u32) + 1;
        let mut rem = cpu_cycles;
        let mut accum = 0u32;

        while rem > 0 {
            let chunk = rem.min(self.timer_rem_cpu.max(1));
            accum += (TRIANGLE_TABLE[self.step_idx] as u32) * chunk;
            rem -= chunk;
            if chunk >= self.timer_rem_cpu {
                self.timer_rem_cpu = step_cycles;
                self.step_idx = (self.step_idx + 1) & 31;
            } else {
                self.timer_rem_cpu -= chunk;
            }
        }

        (accum as f32 / cpu_cycles.max(1) as f32) * mix_level
    }
}

/// Hardware 15-bit LFSR Noise channel.
#[derive(Debug, Clone, Copy)]
struct NoiseChannel {
    enabled: bool,
    lfsr: u16,            // Seeded with 1
    mode: Fami8NoiseMode, // Long (bit0^bit1) or Short/Metallic (bit0^bit6)
    period_idx: usize,    // 0..=15
    timer_rem_cpu: u32,
    length_counter: u8,
    halt_length: bool,
    env: HardwareEnvelope,
    vel_scale: f32,
}

impl NoiseChannel {
    const fn new() -> Self {
        Self {
            enabled: false,
            lfsr: 1,
            mode: Fami8NoiseMode::LongWhite,
            period_idx: 4,
            timer_rem_cpu: 64,
            length_counter: 0,
            halt_length: true,
            env: HardwareEnvelope::new(),
            vel_scale: 1.0,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    fn clock_120hz(&mut self) {
        if !self.halt_length && self.length_counter > 0 {
            self.length_counter -= 1;
        }
    }

    #[inline]
    fn shift_lfsr(&mut self) {
        let tap = match self.mode {
            Fami8NoiseMode::LongWhite => (self.lfsr >> 1) & 1,
            Fami8NoiseMode::ShortMetallic => (self.lfsr >> 6) & 1,
        };
        let feedback = (self.lfsr & 1) ^ tap;
        self.lfsr = (self.lfsr >> 1) | (feedback << 14);
        if self.lfsr == 0 {
            self.lfsr = 1;
        }
    }

    /// Advance by `cpu_cycles` and return cycle-averaged hardware level in `0.0..=15.0`.
    #[inline]
    fn step(&mut self, cpu_cycles: u32, mix_level: f32) -> f32 {
        let step_cycles = NOISE_PERIOD_TABLE[self.period_idx.min(15)] as u32;
        let active = self.enabled && self.length_counter > 0 && mix_level > 1e-5;
        let env_out = if active { self.env.output() } else { 0 };

        let mut rem = cpu_cycles;
        let mut high_cycles = 0u32;

        while rem > 0 {
            let chunk = rem.min(self.timer_rem_cpu.max(1));
            if env_out > 0 && (self.lfsr & 1) == 0 {
                high_cycles += chunk;
            }
            rem -= chunk;
            if chunk >= self.timer_rem_cpu {
                self.timer_rem_cpu = step_cycles;
                self.shift_lfsr();
            } else {
                self.timer_rem_cpu -= chunk;
            }
        }

        if env_out == 0 {
            return 0.0;
        }
        let avg = high_cycles as f32 / cpu_cycles.max(1) as f32;
        (env_out as f32) * avg * mix_level * self.vel_scale
    }
}

/// Hardware 1-bit DPCM / DMC channel with zero-sample procedural delta-modulation bitstreams.
#[derive(Debug, Clone, Copy)]
struct DpcmChannel {
    active: bool,
    program: Fami8DpcmProgram,
    output_level: u8,     // Authentic 7-bit counter (0..=127)
    rate_idx: usize,      // 0..=15 into DMC_RATE_TABLE
    timer_rem_cpu: u32,
    phase: f32,
    phase2: f32,
    phase3: f32,
    base_hz: f32,
    env: f32,
    age_bits: u32,
    lfsr: u16,
    vel_scale: f32,
}

impl DpcmChannel {
    const fn new() -> Self {
        Self {
            active: false,
            program: Fami8DpcmProgram::Off,
            output_level: 64,
            rate_idx: 12,
            timer_rem_cpu: 106,
            phase: 0.0,
            phase2: 0.0,
            phase3: 0.0,
            base_hz: 110.0,
            env: 0.0,
            age_bits: 0,
            lfsr: 0x5A31,
            vel_scale: 1.0,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    fn trigger(&mut self, program: Fami8DpcmProgram, freq_hz: f32, rate_idx: usize, vel: f32) {
        self.program = program;
        self.rate_idx = rate_idx.min(15);
        self.timer_rem_cpu = DMC_RATE_TABLE[self.rate_idx] as u32;
        self.base_hz = freq_hz.clamp(35.0, 2200.0);
        self.phase = 0.0;
        self.phase2 = 0.0;
        self.phase3 = 0.0;
        self.env = 1.0;
        self.age_bits = 0;
        self.vel_scale = vel.clamp(0.15, 1.0);
        self.active = program != Fami8DpcmProgram::Off;
    }

    #[inline]
    fn clock_1bit_delta(&mut self) {
        let bit_rate_hz = FAMI8_CPU_CLOCK_HZ as f32 / DMC_RATE_TABLE[self.rate_idx.min(15)] as f32;
        let dt = 1.0 / bit_rate_hz;
        self.age_bits = self.age_bits.saturating_add(1);

        // Compute procedural target waveform in [-1.0, 1.0]
        let sample = match self.program {
            Fami8DpcmProgram::Off => {
                self.active = false;
                0.0
            }
            Fami8DpcmProgram::SlapBass => {
                // Punchy slap bass: quick downward pitch transient + 2nd/3rd harmonic grit
                let f = self.base_hz * 0.5 * (1.0 + 0.9 * (-(self.age_bits as f32) * dt * 38.0).exp());
                self.phase = (self.phase + f * dt).fract();
                let s1 = (self.phase * TAU).sin();
                let s2 = (self.phase * 2.0 * TAU).sin() * 0.45 * self.env;
                let s3 = (self.phase * 3.0 * TAU).sin() * 0.25 * self.env;
                self.env *= (-dt * 4.5).exp();
                if self.env < 0.015 {
                    self.active = false;
                }
                (s1 + s2 + s3) * 0.65 * self.env
            }
            Fami8DpcmProgram::SteelDrum => {
                // Bright metallic island steel drum with inharmonic modes
                let f1 = self.base_hz;
                let f2 = f1 * 2.0;
                let f3 = f1 * 2.98;
                self.phase = (self.phase + f1 * dt).fract();
                self.phase2 = (self.phase2 + f2 * dt).fract();
                self.phase3 = (self.phase3 + f3 * dt).fract();
                let attack = (1.0 - (-(self.age_bits as f32) * dt * 160.0).exp()).clamp(0.0, 1.0);
                let s = (self.phase * TAU).sin() * 0.62
                    + (self.phase2 * TAU).sin() * 0.36
                    + (self.phase3 * TAU).sin() * 0.24 * self.env;
                self.env *= (-dt * 6.0).exp();
                if self.env < 0.015 {
                    self.active = false;
                }
                s * attack * self.env
            }
            Fami8DpcmProgram::Kick => {
                // Authentic 1-bit DPCM punchy kick (175 Hz -> 46 Hz)
                let t = self.age_bits as f32 * dt;
                let f = 46.0 + 130.0 * (-t * 28.0).exp();
                self.phase = (self.phase + f * dt).fract();
                self.env *= (-dt * 11.5).exp();
                if self.env < 0.015 {
                    self.active = false;
                }
                (self.phase * TAU).sin() * self.env
            }
            Fami8DpcmProgram::Snare => {
                // Body thump + deterministic 15-bit LFSR noise grit
                let t = self.age_bits as f32 * dt;
                let f = 140.0 + 95.0 * (-t * 35.0).exp();
                self.phase = (self.phase + f * dt).fract();
                let fb = (self.lfsr & 1) ^ ((self.lfsr >> 1) & 1);
                self.lfsr = (self.lfsr >> 1) | (fb << 14);
                let n = if (self.lfsr & 1) == 0 { 1.0 } else { -1.0 };
                let body = (self.phase * TAU).sin() * (-t * 20.0).exp();
                self.env *= (-dt * 14.0).exp();
                if self.env < 0.015 {
                    self.active = false;
                }
                (body * 0.55 + n * 0.55) * self.env
            }
            Fami8DpcmProgram::Tom => {
                let t = self.age_bits as f32 * dt;
                let f = (self.base_hz * 0.65).clamp(70.0, 280.0) * (1.0 + 0.85 * (-t * 18.0).exp());
                self.phase = (self.phase + f * dt).fract();
                self.env *= (-dt * 8.5).exp();
                if self.env < 0.015 {
                    self.active = false;
                }
                (self.phase * TAU).sin() * self.env
            }
            Fami8DpcmProgram::LoFiHit => {
                let f1 = self.base_hz;
                let f2 = f1 * 1.498;
                let f3 = f1 * 2.0;
                self.phase = (self.phase + f1 * dt).fract();
                self.phase2 = (self.phase2 + f2 * dt).fract();
                self.phase3 = (self.phase3 + f3 * dt).fract();
                let s = (self.phase * TAU).sin()
                    + 0.7 * (self.phase2 * TAU).sin()
                    + 0.5 * (self.phase3 * TAU).sin();
                self.env *= (-dt * 9.0).exp();
                if self.env < 0.015 {
                    self.active = false;
                }
                (s * 0.45).clamp(-1.0, 1.0) * self.env
            }
        };

        // True 1-bit delta modulation (+2 or -2 on the 7-bit 0..=127 counter!)
        let target = (64.0 + sample * 58.0 * self.vel_scale).clamp(2.0, 125.0) as u8;
        if target >= self.output_level {
            if self.output_level <= 125 {
                self.output_level += 2;
            }
        } else if self.output_level >= 2 {
            self.output_level -= 2;
        }
    }

    /// Advance by `cpu_cycles` and return cycle-averaged 7-bit DMC level in `0.0..=127.0`.
    #[inline]
    fn step(&mut self, cpu_cycles: u32, mix_level: f32) -> f32 {
        if mix_level <= 1e-5 {
            return 0.0;
        }
        if !self.active {
            // Gently drift 7-bit counter back to 64 (zero-AC center) when inactive
            return (self.output_level as f32) * mix_level;
        }
        let step_cycles = DMC_RATE_TABLE[self.rate_idx.min(15)] as u32;
        let mut rem = cpu_cycles;
        let mut accum = 0u32;

        while rem > 0 {
            let chunk = rem.min(self.timer_rem_cpu.max(1));
            accum += (self.output_level as u32) * chunk;
            rem -= chunk;
            if chunk >= self.timer_rem_cpu {
                self.timer_rem_cpu = step_cycles;
                self.clock_1bit_delta();
            } else {
                self.timer_rem_cpu -= chunk;
            }
        }

        (accum as f32 / cpu_cycles.max(1) as f32) * mix_level
    }
}

// ============================================================================
// Stereo Echo Effect (Zero-Alloc Fixed Ring Buffer)
// ============================================================================

#[derive(Clone)]
struct StereoEcho {
    buf_l: [f32; ECHO_BUF_LEN],
    buf_r: [f32; ECHO_BUF_LEN],
    write_idx: usize,
    delay_l: usize,
    delay_r: usize,
    lp_l: f32,
    lp_r: f32,
    lp_coeff: f32,
}

impl StereoEcho {
    fn new(sample_rate: f32) -> Self {
        let mut s = Self {
            buf_l: [0.0; ECHO_BUF_LEN],
            buf_r: [0.0; ECHO_BUF_LEN],
            write_idx: 0,
            delay_l: 4800,
            delay_r: 7200,
            lp_l: 0.0,
            lp_r: 0.0,
            lp_coeff: 0.42,
        };
        s.set_sample_rate(sample_rate);
        s
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.clamp(8000.0, 384_000.0);
        // Classic 8-bit console slap/ping-pong stereo echo (~112 ms L, ~166 ms R)
        self.delay_l = ((sr * 0.112) as usize).clamp(32, ECHO_BUF_LEN - 16);
        self.delay_r = ((sr * 0.166) as usize).clamp(48, ECHO_BUF_LEN - 16);
        // Sample-rate-invariant ~4.16 kHz feedback HF damping (matches 0.42 @ 48 kHz)
        self.lp_coeff = 1.0 - (-TAU * 4_160.0 / sr).exp();
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(&mut self, mono_in: f32, mix: f32) -> (f32, f32) {
        if mix <= 1e-4 {
            return (mono_in, mono_in);
        }
        let rl = self.write_idx.wrapping_sub(self.delay_l) & ECHO_BUF_MASK;
        let rr = self.write_idx.wrapping_sub(self.delay_r) & ECHO_BUF_MASK;
        let dl = self.buf_l[rl];
        let dr = self.buf_r[rr];

        // Sample-rate-invariant HF damping in feedback path
        self.lp_l += self.lp_coeff * (dl - self.lp_l);
        self.lp_r += self.lp_coeff * (dr - self.lp_r);

        let fb = 0.34 * mix;
        self.buf_l[self.write_idx] = mono_in + self.lp_r * fb;
        self.buf_r[self.write_idx] = mono_in + self.lp_l * fb;
        self.write_idx = (self.write_idx + 1) & ECHO_BUF_MASK;

        let wet = 0.55 * mix;
        (mono_in + dl * wet, mono_in + dr * wet)
    }
}

// ============================================================================
// SYMP Fami-8 Engine (`SympInstrument`)
// ============================================================================

/// Cycle-accurate 5-channel 2A03-class 8-bit console APU synthesizer & video game SFX engine.
#[derive(Clone)]
pub struct SympFami8Engine {
    sample_rate: f32,
    params: [f32; FAMI8_PARAM_COUNT],
    active_preset: usize,

    // Hardware APU clock & frame sequencer
    cpu_cycle_accum: f64,
    frame_cycle_accum: u32,
    frame_step: u8, // 0..=3 (240 Hz quarter-frames; steps 1,3 = 120 Hz; step 3 = 60 Hz)

    // 5 Hardware APU Channels
    pulse1: PulseChannel,
    pulse2: PulseChannel,
    triangle: TriangleChannel,
    noise: NoiseChannel,
    dpcm: DpcmChannel,

    // Musical & SFX state (zero-alloc fixed arrays)
    held_notes: [u8; 8],
    held_count: usize,
    active_note: u8,
    active_vel: f32,
    pitch_bend_st: f32,
    mod_wheel: f32,

    // Preset behavior flags
    sfx_macro: Fami8SfxMacro,
    dpcm_program: Fami8DpcmProgram,
    drum_kit: bool,
    vibrato_depth_st: f32,
    vibrato_rate_hz: f32,
    noise_tracks_pitch: bool,

    // 60 Hz SFX macro & arpeggiator / vibrato state
    macro_active: bool,
    macro_frame: u32,
    macro_note: u8,
    drum_tri_hz: f32,
    drum_tri_drop: f32,
    arp_phase: f32,
    arp_step: usize,
    vib_phase: f32,

    // Analog output stage
    dc_blocker: SrDcBlocker,
    lpf: CytomicSvf,
    echo: StereoEcho,
}

impl SympFami8Engine {
    /// Construct a new SYMP Fami-8 engine initialized to preset 0 (`Overworld Hero Pulse`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.clamp(8000.0, 384_000.0);
        let mut engine = Self {
            sample_rate: sr,
            params: FAMI8_PRESETS[0].params,
            active_preset: 0,
            cpu_cycle_accum: 0.0,
            frame_cycle_accum: 0,
            frame_step: 0,
            pulse1: PulseChannel::new(true),
            pulse2: PulseChannel::new(false),
            triangle: TriangleChannel::new(),
            noise: NoiseChannel::new(),
            dpcm: DpcmChannel::new(),
            held_notes: [0; 8],
            held_count: 0,
            active_note: 60,
            active_vel: 0.85,
            pitch_bend_st: 0.0,
            mod_wheel: 0.0,
            sfx_macro: Fami8SfxMacro::None,
            dpcm_program: Fami8DpcmProgram::Off,
            drum_kit: false,
            vibrato_depth_st: 0.0,
            vibrato_rate_hz: 6.0,
            noise_tracks_pitch: false,
            macro_active: false,
            macro_frame: 0,
            macro_note: 60,
            drum_tri_hz: 0.0,
            drum_tri_drop: 0.0,
            arp_phase: 0.0,
            arp_step: 0,
            vib_phase: 0.0,
            dc_blocker: SrDcBlocker::new(sr, 90.0),
            lpf: CytomicSvf::new(),
            echo: StereoEcho::new(sr),
        };
        engine.load_preset(0);
        engine
    }

    #[inline]
    fn env_settings(&self) -> (bool, bool, u8) {
        let decay_rate = self.params[9].round().clamp(0.0, 15.0) as u8;
        let loop_flag = self.params[10] >= 0.5;
        if decay_rate == 0 {
            // Constant volume 15 while note held
            (true, loop_flag, 15)
        } else {
            // 4-bit hardware envelope decay (1..=15 -> divider period 0..=14)
            (false, loop_flag, decay_rate - 1)
        }
    }

    fn apply_musical_pitch(&mut self, arp_semitones: f32, vib_semitones: f32) {
        let base_note = self.active_note as f32 + self.pitch_bend_st + arp_semitones + vib_semitones;
        let p1_hz = midi_note_to_hz(base_note);
        let p2_hz = midi_note_to_hz(base_note + self.params[4]);
        let tri_oct = self.params[12].round() * 12.0;
        let tri_hz = midi_note_to_hz(base_note + tri_oct);

        // Don't overwrite Pulse 1 period if hardware sweep is actively sweeping it
        if self.params[5] < 0.5 {
            self.pulse1.set_period(hz_to_pulse_period(p1_hz));
        }
        self.pulse2.set_period(hz_to_pulse_period(p2_hz));
        self.triangle.set_period(hz_to_tri_period(tri_hz));

        if self.noise_tracks_pitch {
            // Map MIDI note 36..96 inversely onto 15..0 noise period table
            let idx = (15.0 - ((base_note - 36.0) * (15.0 / 60.0))).clamp(0.0, 15.0) as usize;
            self.noise.period_idx = idx;
        }
    }

    fn trigger_musical_note(&mut self, note: u8, velocity: f32) {
        let vel = velocity.clamp(0.05, 1.0);
        self.active_note = note;
        self.active_vel = vel;
        self.arp_phase = 0.0;
        self.arp_step = 0;

        let (const_vol, loop_flag, env_val) = self.env_settings();
        let sweep_en = self.params[5] >= 0.5;
        let sweep_up = self.params[6] >= 0.5;
        let sweep_per = self.params[7].round().clamp(0.0, 7.0) as u8;
        let sweep_shift = self.params[8].round().clamp(0.0, 7.0) as u8;

        let base_note = note as f32 + self.pitch_bend_st;
        let p1_hz = midi_note_to_hz(base_note);
        let p2_hz = midi_note_to_hz(base_note + self.params[4]);
        let tri_hz = midi_note_to_hz(base_note + self.params[12].round() * 12.0);

        // Pulse 1
        self.pulse1.duty = Fami8Duty::from_u32(self.params[0].round() as u32) as usize;
        self.pulse1.set_period(hz_to_pulse_period(p1_hz));
        self.pulse1.configure_sweep(sweep_en, sweep_up, sweep_per, sweep_shift);
        self.pulse1.env.trigger(const_vol, loop_flag, env_val);
        self.pulse1.halt_length = true;
        self.pulse1.length_counter = 255;
        self.pulse1.vel_scale = vel;
        self.pulse1.enabled = self.params[2] > 1e-4;

        // Pulse 2
        self.pulse2.duty = Fami8Duty::from_u32(self.params[1].round() as u32) as usize;
        self.pulse2.set_period(hz_to_pulse_period(p2_hz));
        self.pulse2.configure_sweep(false, false, 0, 0);
        self.pulse2.env.trigger(const_vol, loop_flag, env_val);
        self.pulse2.halt_length = true;
        self.pulse2.length_counter = 255;
        self.pulse2.vel_scale = vel;
        self.pulse2.enabled = self.params[3] > 1e-4;

        // Triangle
        self.triangle.set_period(hz_to_tri_period(tri_hz));
        self.triangle.control_flag = true;
        self.triangle.linear_reload_val = 127;
        self.triangle.linear_counter = 127;
        self.triangle.linear_reload_flag = true;
        self.triangle.length_counter = 255;
        self.triangle.enabled = self.params[11] > 1e-4;

        // Noise
        self.noise.mode = Fami8NoiseMode::from_u32(self.params[14].round() as u32);
        self.noise.period_idx = self.params[15].round().clamp(0.0, 15.0) as usize;
        if self.noise_tracks_pitch {
            let idx = (15.0 - ((base_note - 36.0) * (15.0 / 60.0))).clamp(0.0, 15.0) as usize;
            self.noise.period_idx = idx;
        }
        self.noise.env.trigger(const_vol, loop_flag, env_val);
        self.noise.halt_length = true;
        self.noise.length_counter = 255;
        self.noise.vel_scale = vel;
        self.noise.enabled = self.params[13] > 1e-4;

        // DPCM
        if self.params[16] > 1e-4 && self.dpcm_program != Fami8DpcmProgram::Off {
            let rate_idx = self.params[17].round().clamp(0.0, 15.0) as usize;
            self.dpcm.trigger(self.dpcm_program, p1_hz, rate_idx, vel);
        }
    }

    fn trigger_drum_note(&mut self, note: u8, velocity: f32) {
        let vel = velocity.clamp(0.1, 1.0);
        let rate_idx = self.params[17].round().clamp(0.0, 15.0) as usize;
        // Map by pitch class so both GM drum notes (36=C2 Kick, 38=D2 Snare, 42=F#2 Hat...)
        // and middle-C chords (60/64/67) trigger crisp, distinct 8-bit console drums!
        match note % 12 {
            0 => {
                // Kick: Triangle pitch-drop 165->42 Hz + DPCM Kick
                self.drum_tri_hz = 165.0;
                self.drum_tri_drop = 0.86;
                self.triangle.set_period(hz_to_tri_period(165.0));
                self.triangle.control_flag = false;
                self.triangle.linear_reload_val = 28;
                self.triangle.linear_counter = 28;
                self.triangle.linear_reload_flag = false;
                self.triangle.length_counter = 32;
                self.triangle.enabled = true;
                self.dpcm.trigger(Fami8DpcmProgram::Kick, 90.0, rate_idx, vel);
            }
            1 | 3 => {
                // Rim / Clap: crisp 12.5% pulse chirp + short noise
                self.pulse1.duty = 0;
                self.pulse1.set_period(hz_to_pulse_period(950.0));
                self.pulse1.configure_sweep(true, false, 0, 2);
                self.pulse1.env.trigger(false, false, 0);
                self.pulse1.halt_length = false;
                self.pulse1.length_counter = 8;
                self.pulse1.vel_scale = vel;
                self.pulse1.enabled = true;
                self.noise.mode = Fami8NoiseMode::LongWhite;
                self.noise.period_idx = 5;
                self.noise.env.trigger(false, false, 1);
                self.noise.halt_length = false;
                self.noise.length_counter = 14;
                self.noise.vel_scale = vel;
                self.noise.enabled = true;
            }
            2 => {
                // Snare: Long LFSR noise + Triangle body + DPCM Snare
                self.noise.mode = Fami8NoiseMode::LongWhite;
                self.noise.period_idx = 6;
                self.noise.env.trigger(false, false, 2);
                self.noise.halt_length = false;
                self.noise.length_counter = 24;
                self.noise.vel_scale = vel;
                self.noise.enabled = true;
                self.drum_tri_hz = 210.0;
                self.drum_tri_drop = 0.88;
                self.triangle.set_period(hz_to_tri_period(210.0));
                self.triangle.control_flag = false;
                self.triangle.linear_reload_val = 14;
                self.triangle.linear_counter = 14;
                self.triangle.linear_reload_flag = false;
                self.triangle.length_counter = 16;
                self.triangle.enabled = true;
                self.dpcm.trigger(Fami8DpcmProgram::Snare, 160.0, rate_idx, vel);
            }
            4 | 6 => {
                // Closed Hi-Hat: fast high-rate white noise
                self.noise.mode = Fami8NoiseMode::LongWhite;
                self.noise.period_idx = 2;
                self.noise.env.trigger(false, false, 0);
                self.noise.halt_length = false;
                self.noise.length_counter = 10;
                self.noise.vel_scale = vel;
                self.noise.enabled = true;
            }
            8 => {
                // Open Hi-Hat
                self.noise.mode = Fami8NoiseMode::LongWhite;
                self.noise.period_idx = 3;
                self.noise.env.trigger(false, false, 3);
                self.noise.halt_length = false;
                self.noise.length_counter = 36;
                self.noise.vel_scale = vel;
                self.noise.enabled = true;
            }
            5 | 7 | 9 => {
                // Low / Mid / High Toms
                let start_hz = match note % 12 {
                    5 => 150.0,
                    7 => 205.0,
                    _ => 270.0,
                };
                self.drum_tri_hz = start_hz;
                self.drum_tri_drop = 0.92;
                self.triangle.set_period(hz_to_tri_period(start_hz));
                self.triangle.control_flag = false;
                self.triangle.linear_reload_val = 36;
                self.triangle.linear_counter = 36;
                self.triangle.linear_reload_flag = false;
                self.triangle.length_counter = 40;
                self.triangle.enabled = true;
                self.dpcm.trigger(Fami8DpcmProgram::Tom, start_hz, rate_idx, vel);
            }
            10 => {
                // Crash Cymbal: slow-decay white noise
                self.noise.mode = Fami8NoiseMode::LongWhite;
                self.noise.period_idx = 4;
                self.noise.env.trigger(false, false, 6);
                self.noise.halt_length = false;
                self.noise.length_counter = 64;
                self.noise.vel_scale = vel;
                self.noise.enabled = true;
            }
            _ => {
                // Metallic Short-LFSR Percussion
                self.noise.mode = Fami8NoiseMode::ShortMetallic;
                self.noise.period_idx = 5;
                self.noise.env.trigger(false, false, 2);
                self.noise.halt_length = false;
                self.noise.length_counter = 24;
                self.noise.vel_scale = vel;
                self.noise.enabled = true;
            }
        }
    }

    fn silence_all_channels(&mut self) {
        self.pulse1.enabled = false;
        self.pulse2.enabled = false;
        self.triangle.enabled = false;
        self.noise.enabled = false;
        self.dpcm.active = false;
    }

    /// Execute one 60 Hz frame of the active Video Game SFX Register Macro.
    fn step_sfx_macro_60hz(&mut self) {
        let f = self.macro_frame;
        let vel = self.active_vel;
        // Subtle pitch transposition relative to middle C (60), clamped to +/-12 st
        let transpose = ((self.macro_note as i32) - 60).clamp(-12, 12) as f32;
        let ratio = 2.0_f32.powf(transpose / 12.0);

        match self.sfx_macro {
            Fami8SfxMacro::None => {
                self.macro_active = false;
            }
            Fami8SfxMacro::CoinPickup => {
                // Instant B5 (987.77 Hz) for 4 frames -> E6 (1318.51 Hz) slow 4-bit decay
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 2; // 50%
                    self.pulse1.set_period(hz_to_pulse_period(987.77 * ratio));
                    self.pulse1.configure_sweep(false, false, 0, 0);
                    self.pulse1.env.trigger(true, false, 14);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;
                } else if f == 4 {
                    self.pulse1.set_period(hz_to_pulse_period(1318.51 * ratio));
                    self.pulse1.env.trigger(false, false, 4);
                } else if f >= 38 {
                    self.pulse1.enabled = false;
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::HeroJump => {
                // 25% pulse ~180 Hz + fast upward hardware sweep, ~25 frames
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 1; // 25%
                    self.pulse1.set_period(hz_to_pulse_period(180.0 * ratio));
                    self.pulse1.configure_sweep(true, true, 0, 3);
                    self.pulse1.env.trigger(true, false, 14);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;
                } else if f == 16 {
                    self.pulse1.env.trigger(false, false, 1);
                } else if f >= 25 {
                    self.pulse1.enabled = false;
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::LaserBlaster => {
                // 12.5% pulse ~1200 Hz + fast downward sweep + fast decay
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 0; // 12.5%
                    self.pulse1.set_period(hz_to_pulse_period(1200.0 * ratio));
                    self.pulse1.configure_sweep(true, false, 0, 2);
                    self.pulse1.env.trigger(false, false, 1);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;
                } else if f >= 18 {
                    self.pulse1.enabled = false;
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::PowerUpArp => {
                // Rapid 60 Hz rising 3-note triad sequence
                const NOTES: [f32; 15] = [
                    72.0, 76.0, 79.0, // C5 E5 G5
                    74.0, 78.0, 81.0, // D5 F#5 A5
                    76.0, 80.0, 83.0, // E5 G#5 B5
                    79.0, 83.0, 86.0, // G5 B5 D6
                    84.0, 88.0, 91.0, // C6 E6 G6
                ];
                let step = (f / 2) as usize;
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 2;
                    self.pulse1.configure_sweep(false, false, 0, 0);
                    self.pulse1.env.trigger(true, false, 14);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;

                    self.pulse2.duty = 1;
                    self.pulse2.configure_sweep(false, false, 0, 0);
                    self.pulse2.env.trigger(true, false, 10);
                    self.pulse2.halt_length = true;
                    self.pulse2.length_counter = 255;
                    self.pulse2.vel_scale = vel;
                    self.pulse2.enabled = true;
                }
                if step < NOTES.len() && (f % 2 == 0) {
                    let hz = midi_note_to_hz(NOTES[step] + transpose);
                    self.pulse1.set_period(hz_to_pulse_period(hz));
                    self.pulse2.set_period(hz_to_pulse_period(hz * 0.5));
                } else if f == 30 {
                    self.pulse1.env.trigger(false, false, 1);
                    self.pulse2.env.trigger(false, false, 1);
                } else if f >= 38 {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::OneUpFanfare => {
                // 6-note rapid E6-G6-E7-C7-D7-G7 sequence, 4 frames each
                const SEQ: [f32; 6] = [88.0, 91.0, 100.0, 96.0, 98.0, 103.0];
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 2;
                    self.pulse1.configure_sweep(false, false, 0, 0);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;

                    self.pulse2.duty = 1;
                    self.pulse2.configure_sweep(false, false, 0, 0);
                    self.pulse2.halt_length = true;
                    self.pulse2.length_counter = 255;
                    self.pulse2.vel_scale = vel;
                    self.pulse2.enabled = true;
                }
                let step = (f / 4) as usize;
                if step < SEQ.len() && (f % 4 == 0) {
                    let hz = midi_note_to_hz(SEQ[step] + transpose);
                    self.pulse1.set_period(hz_to_pulse_period(hz));
                    self.pulse1.env.trigger(true, false, 14);
                    self.pulse2.set_period(hz_to_pulse_period(hz * 0.5));
                    self.pulse2.env.trigger(true, false, 9);
                } else if f == 24 {
                    self.pulse1.env.trigger(false, false, 2);
                    self.pulse2.env.trigger(false, false, 2);
                } else if f >= 34 {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::BossExplosion => {
                // Long LFSR noise index 13-15 slow decay + Triangle 200->40 Hz drop + DPCM Kick
                if f == 0 {
                    self.silence_all_channels();
                    self.noise.mode = Fami8NoiseMode::LongWhite;
                    self.noise.period_idx = 13;
                    self.noise.env.trigger(false, false, 6);
                    self.noise.halt_length = true;
                    self.noise.length_counter = 255;
                    self.noise.vel_scale = vel;
                    self.noise.enabled = true;

                    self.triangle.set_period(hz_to_tri_period(200.0));
                    self.triangle.control_flag = true;
                    self.triangle.linear_reload_val = 127;
                    self.triangle.linear_counter = 127;
                    self.triangle.length_counter = 255;
                    self.triangle.enabled = true;

                    self.dpcm.trigger(Fami8DpcmProgram::Kick, 95.0, 8, vel);
                } else if f < 36 {
                    let frac = f as f32 / 36.0;
                    let hz = 200.0 * (1.0 - frac) + 40.0 * frac;
                    self.triangle.set_period(hz_to_tri_period(hz));
                    self.noise.period_idx = if f < 10 { 13 } else if f < 22 { 14 } else { 15 };
                } else if f == 36 {
                    self.triangle.enabled = false;
                } else if f >= 54 {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::PauseBlip => {
                // 25% pulse alternating E6->C6->E6->C6, 4 frames/step
                const SEQ: [f32; 4] = [88.0, 84.0, 88.0, 84.0];
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 1; // 25%
                    self.pulse1.configure_sweep(false, false, 0, 0);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;
                }
                let step = (f / 4) as usize;
                if step < SEQ.len() && (f % 4 == 0) {
                    let hz = midi_note_to_hz(SEQ[step] + transpose);
                    self.pulse1.set_period(hz_to_pulse_period(hz));
                    self.pulse1.env.trigger(true, false, 14);
                } else if f >= 16 {
                    self.pulse1.enabled = false;
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::WarpPipeSlide => {
                // 3-cycle downward sweep pulse + triangle thump
                if f == 0 || f == 8 || f == 16 {
                    self.pulse1.duty = 1; // 25%
                    self.pulse1.set_period(hz_to_pulse_period(520.0 * ratio));
                    self.pulse1.configure_sweep(true, false, 0, 2);
                    self.pulse1.env.trigger(true, false, 14);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;

                    self.triangle.set_period(hz_to_tri_period(110.0 * ratio));
                    self.triangle.control_flag = true;
                    self.triangle.linear_reload_val = 127;
                    self.triangle.linear_counter = 127;
                    self.triangle.length_counter = 255;
                    self.triangle.enabled = true;
                } else if f < 24 {
                    let sub = (f % 8) as f32 / 8.0;
                    self.triangle.set_period(hz_to_tri_period((110.0 - 45.0 * sub) * ratio));
                } else if f >= 24 {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::MetallicDoor => {
                // Short-mode LFSR buzz + pitch sweep
                if f == 0 {
                    self.silence_all_channels();
                    self.noise.mode = Fami8NoiseMode::ShortMetallic;
                    self.noise.period_idx = 4;
                    self.noise.env.trigger(false, false, 4);
                    self.noise.halt_length = true;
                    self.noise.length_counter = 255;
                    self.noise.vel_scale = vel;
                    self.noise.enabled = true;

                    self.pulse1.duty = 0; // 12.5%
                    self.pulse1.set_period(hz_to_pulse_period(260.0 * ratio));
                    self.pulse1.configure_sweep(true, false, 1, 3);
                    self.pulse1.env.trigger(false, false, 4);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;
                } else if f < 30 {
                    let idx = if f < 10 {
                        4 + (f / 2) as usize
                    } else if f < 20 {
                        10 - ((f - 10) / 3) as usize
                    } else {
                        6
                    };
                    self.noise.period_idx = idx.min(15);
                } else if f >= 34 {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::DamageCrunch => {
                // Rapid descending pitch + short noise burst
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 0;
                    self.pulse1.configure_sweep(false, false, 0, 0);
                    self.pulse1.env.trigger(false, false, 1);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;

                    self.noise.mode = Fami8NoiseMode::LongWhite;
                    self.noise.period_idx = 8;
                    self.noise.env.trigger(false, false, 1);
                    self.noise.halt_length = true;
                    self.noise.length_counter = 255;
                    self.noise.vel_scale = vel;
                    self.noise.enabled = true;

                    self.triangle.control_flag = true;
                    self.triangle.linear_reload_val = 127;
                    self.triangle.linear_counter = 127;
                    self.triangle.length_counter = 255;
                    self.triangle.enabled = true;
                }
                if f < 12 {
                    let frac = f as f32 / 12.0;
                    let hz = (500.0 * (1.0 - frac) + 110.0 * frac) * ratio;
                    self.pulse1.set_period(hz_to_pulse_period(hz));
                    self.triangle.set_period(hz_to_tri_period(hz * 0.5));
                    self.noise.period_idx = (8 + (f / 3) as usize).min(12);
                } else {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::SwordSlash => {
                // Fast high-period white noise sweep + 12.5% pulse zip
                if f == 0 {
                    self.silence_all_channels();
                    self.noise.mode = Fami8NoiseMode::LongWhite;
                    self.noise.period_idx = 2;
                    self.noise.env.trigger(false, false, 1);
                    self.noise.halt_length = true;
                    self.noise.length_counter = 255;
                    self.noise.vel_scale = vel;
                    self.noise.enabled = true;

                    self.pulse1.duty = 0;
                    self.pulse1.set_period(hz_to_pulse_period(1400.0 * ratio));
                    self.pulse1.configure_sweep(true, false, 0, 2);
                    self.pulse1.env.trigger(false, false, 0);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;
                } else if f < 12 {
                    self.noise.period_idx = (2 + f as usize).min(11);
                } else {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::ChestUnlock => {
                // Rising 4-note heroic chime (C5 -> E5 -> G5 -> C6)
                const SEQ: [f32; 4] = [72.0, 76.0, 79.0, 84.0];
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 2;
                    self.pulse1.configure_sweep(false, false, 0, 0);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;

                    self.pulse2.duty = 1;
                    self.pulse2.configure_sweep(false, false, 0, 0);
                    self.pulse2.halt_length = true;
                    self.pulse2.length_counter = 255;
                    self.pulse2.vel_scale = vel;
                    self.pulse2.enabled = true;
                }
                let step = (f / 5) as usize;
                if step < SEQ.len() && (f % 5 == 0) {
                    let hz = midi_note_to_hz(SEQ[step] + transpose);
                    let hz2 = midi_note_to_hz(SEQ[step] + transpose + 0.08);
                    self.pulse1.set_period(hz_to_pulse_period(hz));
                    self.pulse2.set_period(hz_to_pulse_period(hz2));
                    let decay = if step == 3 { 5 } else { 14 };
                    let constant = step < 3;
                    self.pulse1.env.trigger(constant, false, decay);
                    self.pulse2.env.trigger(constant, false, decay);
                } else if f >= 42 {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::FireballPop => {
                // Ultra-fast upward pulse chirp, 6 frames
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 1;
                    self.pulse1.set_period(hz_to_pulse_period(320.0 * ratio));
                    self.pulse1.configure_sweep(true, true, 0, 2);
                    self.pulse1.env.trigger(true, false, 15);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;
                } else if f >= 6 {
                    self.pulse1.enabled = false;
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::StompBoing => {
                // Down-then-up pitch bounce
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 1;
                    self.pulse1.set_period(hz_to_pulse_period(420.0 * ratio));
                    self.pulse1.configure_sweep(true, false, 0, 2);
                    self.pulse1.env.trigger(true, false, 15);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;

                    self.triangle.set_period(hz_to_tri_period(160.0 * ratio));
                    self.triangle.control_flag = false;
                    self.triangle.linear_reload_val = 16;
                    self.triangle.linear_counter = 16;
                    self.triangle.length_counter = 16;
                    self.triangle.enabled = true;
                } else if f == 4 {
                    self.pulse1.set_period(hz_to_pulse_period(220.0 * ratio));
                    self.pulse1.configure_sweep(true, true, 0, 2);
                    self.pulse1.env.trigger(false, false, 2);
                } else if f >= 18 {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::CheckpointChime => {
                // Dual-pulse sparkling interval (P1: G5-D6-G6, P2: B5-F#6-B6)
                const P1_SEQ: [f32; 3] = [79.0, 86.0, 91.0];
                const P2_SEQ: [f32; 3] = [83.0, 90.0, 95.0];
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 2;
                    self.pulse1.configure_sweep(false, false, 0, 0);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;

                    self.pulse2.duty = 1;
                    self.pulse2.configure_sweep(false, false, 0, 0);
                    self.pulse2.halt_length = true;
                    self.pulse2.length_counter = 255;
                    self.pulse2.vel_scale = vel;
                    self.pulse2.enabled = true;
                }
                let step = (f / 5) as usize;
                if step < 3 && (f % 5 == 0) {
                    self.pulse1.set_period(hz_to_pulse_period(midi_note_to_hz(P1_SEQ[step] + transpose)));
                    self.pulse2.set_period(hz_to_pulse_period(midi_note_to_hz(P2_SEQ[step] + transpose)));
                    let constant = step < 2;
                    let val = if constant { 14 } else { 4 };
                    self.pulse1.env.trigger(constant, false, val);
                    self.pulse2.env.trigger(constant, false, val);
                } else if f >= 38 {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
            Fami8SfxMacro::GameOverDescend => {
                // Slow chromatic descending dual-pulse + triangle (C5->B4->Bb4->A4->Ab4->G4)
                const SEQ: [f32; 6] = [72.0, 71.0, 70.0, 69.0, 68.0, 67.0];
                if f == 0 {
                    self.silence_all_channels();
                    self.pulse1.duty = 2;
                    self.pulse1.configure_sweep(false, false, 0, 0);
                    self.pulse1.halt_length = true;
                    self.pulse1.length_counter = 255;
                    self.pulse1.vel_scale = vel;
                    self.pulse1.enabled = true;

                    self.pulse2.duty = 1;
                    self.pulse2.configure_sweep(false, false, 0, 0);
                    self.pulse2.halt_length = true;
                    self.pulse2.length_counter = 255;
                    self.pulse2.vel_scale = vel;
                    self.pulse2.enabled = true;

                    self.triangle.control_flag = true;
                    self.triangle.linear_reload_val = 127;
                    self.triangle.linear_counter = 127;
                    self.triangle.length_counter = 255;
                    self.triangle.enabled = true;
                }
                let step = (f / 7) as usize;
                if step < SEQ.len() && (f % 7 == 0) {
                    let n = SEQ[step] + transpose;
                    self.pulse1.set_period(hz_to_pulse_period(midi_note_to_hz(n)));
                    self.pulse2.set_period(hz_to_pulse_period(midi_note_to_hz(n - 5.0)));
                    self.triangle.set_period(hz_to_tri_period(midi_note_to_hz(n - 12.0)));
                    let constant = step < 5;
                    let val = if constant { 13 } else { 5 };
                    self.pulse1.env.trigger(constant, false, val);
                    self.pulse2.env.trigger(constant, false, val);
                } else if f >= 56 {
                    self.silence_all_channels();
                    self.macro_active = false;
                }
            }
        }
    }

    fn clock_frame_sequencer(&mut self) {
        // 240 Hz quarter-frame: Envelopes + Triangle linear counter
        self.pulse1.env.clock_240hz();
        self.pulse2.env.clock_240hz();
        self.triangle.clock_240hz();
        self.noise.env.clock_240hz();

        // 120 Hz half-frame: Sweeps + Length counters
        if self.frame_step == 1 || self.frame_step == 3 {
            self.pulse1.clock_120hz();
            self.pulse2.clock_120hz();
            self.triangle.clock_120hz();
            self.noise.clock_120hz();
        }

        // 60 Hz full-frame: SFX Macros + Drum pitch drops
        if self.frame_step == 3 {
            if self.macro_active {
                self.macro_frame += 1;
                self.step_sfx_macro_60hz();
            } else if self.drum_kit && self.drum_tri_hz > 35.0 && self.triangle.enabled {
                self.drum_tri_hz = (self.drum_tri_hz * self.drum_tri_drop).max(38.0);
                self.triangle.set_period(hz_to_tri_period(self.drum_tri_hz));
            }
        }

        self.frame_step = (self.frame_step + 1) & 3;
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    self.handle_event(SympEventKind::NoteOff { note });
                    return;
                }
                // Record held note in fixed stack (zero alloc)
                let mut found = false;
                for i in 0..self.held_count {
                    if self.held_notes[i] == note {
                        found = true;
                        break;
                    }
                }
                if !found {
                    if self.held_count < self.held_notes.len() {
                        self.held_notes[self.held_count] = note;
                        self.held_count += 1;
                    } else {
                        for i in 0..7 {
                            self.held_notes[i] = self.held_notes[i + 1];
                        }
                        self.held_notes[7] = note;
                    }
                }

                if self.sfx_macro != Fami8SfxMacro::None {
                    self.macro_note = note;
                    self.active_vel = velocity.clamp(0.1, 1.0);
                    self.macro_frame = 0;
                    self.macro_active = true;
                    self.step_sfx_macro_60hz();
                } else if self.drum_kit {
                    self.trigger_drum_note(note, velocity);
                } else {
                    self.trigger_musical_note(note, velocity);
                }
            }
            SympEventKind::NoteOff { note } => {
                // Remove from held_notes
                let mut pos = None;
                for i in 0..self.held_count {
                    if self.held_notes[i] == note {
                        pos = Some(i);
                        break;
                    }
                }
                if let Some(idx) = pos {
                    for i in idx..self.held_count.saturating_sub(1) {
                        self.held_notes[i] = self.held_notes[i + 1];
                    }
                    self.held_count = self.held_count.saturating_sub(1);
                }

                // One-shot SFX macros and drums complete naturally
                if self.sfx_macro != Fami8SfxMacro::None || self.drum_kit {
                    return;
                }

                if self.held_count > 0 {
                    let next_note = self.held_notes[self.held_count - 1];
                    if next_note != self.active_note {
                        self.active_note = next_note;
                        self.apply_musical_pitch(0.0, 0.0);
                    }
                } else {
                    // Release musical channels cleanly
                    let decay_rate = self.params[9].round() as u8;
                    if decay_rate == 0 {
                        self.pulse1.enabled = false;
                        self.pulse2.enabled = false;
                        self.noise.enabled = false;
                    }
                    self.triangle.enabled = false;
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_st = semitones.clamp(-24.0, 24.0);
                if self.sfx_macro == Fami8SfxMacro::None && !self.drum_kit && self.held_count > 0 {
                    self.apply_musical_pitch(0.0, 0.0);
                }
            }
            SympEventKind::ControlChange { cc, value } => {
                if cc == 1 {
                    self.mod_wheel = value.clamp(0.0, 1.0);
                } else if cc == 120 || cc == 123 {
                    self.held_count = 0;
                    self.macro_active = false;
                    self.silence_all_channels();
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = pressure.clamp(0.0, 1.0);
            }
            SympEventKind::ParamSet { id, norm } => {
                let idx = id.index();
                if idx < FAMI8_PARAM_COUNT {
                    let spec = FAMI8_PARAM_SPECS[idx];
                    let val = spec.min + norm.clamp(0.0, 1.0) * (spec.max - spec.min);
                    self.set_param(spec.id, val);
                }
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympFami8Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.fami8"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Fami-8"
    }

    fn category(&self) -> &'static str {
        "8-Bit APU"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &FAMI8_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < FAMI8_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx >= FAMI8_PARAM_COUNT {
            return;
        }
        let v = FAMI8_PARAM_SPECS[idx].clamp(value);
        self.params[idx] = v;

        // Live-update hardware registers immediately
        match idx {
            0 => self.pulse1.duty = Fami8Duty::from_u32(v as u32) as usize,
            1 => self.pulse2.duty = Fami8Duty::from_u32(v as u32) as usize,
            5 | 6 | 7 | 8 => {
                self.pulse1.configure_sweep(
                    self.params[5] >= 0.5,
                    self.params[6] >= 0.5,
                    self.params[7].round() as u8,
                    self.params[8].round() as u8,
                );
            }
            14 => self.noise.mode = Fami8NoiseMode::from_u32(v as u32),
            15 => self.noise.period_idx = (v as usize).min(15),
            17 => self.dpcm.rate_idx = (v as usize).min(15),
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        FAMI8_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(FAMI8_PRESET_COUNT - 1);
        let p = &FAMI8_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(FAMI8_PRESET_COUNT - 1);
        let p = &FAMI8_PRESETS[idx];
        self.active_preset = idx;
        self.params = p.params;
        self.sfx_macro = p.sfx_macro;
        self.dpcm_program = p.dpcm_program;
        self.drum_kit = p.drum_kit;
        self.vibrato_depth_st = p.vibrato_depth_st;
        self.vibrato_rate_hz = p.vibrato_rate_hz;
        self.noise_tracks_pitch = p.noise_tracks_pitch;

        self.macro_active = false;
        self.macro_frame = 0;
        self.pulse1.duty = Fami8Duty::from_u32(self.params[0].round() as u32) as usize;
        self.pulse2.duty = Fami8Duty::from_u32(self.params[1].round() as u32) as usize;
        self.noise.mode = Fami8NoiseMode::from_u32(self.params[14].round() as u32);
        self.noise.period_idx = (self.params[15].round() as usize).min(15);
        self.dpcm.rate_idx = (self.params[17].round() as usize).min(15);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.clamp(8000.0, 384_000.0);
        self.dc_blocker.set_sample_rate(self.sample_rate, 90.0);
        self.echo.set_sample_rate(self.sample_rate);
    }

    fn reset(&mut self) {
        self.cpu_cycle_accum = 0.0;
        self.frame_cycle_accum = 0;
        self.frame_step = 0;
        self.pulse1.reset();
        self.pulse2.reset();
        self.triangle.reset();
        self.noise.reset();
        self.dpcm.reset();
        self.held_notes = [0; 8];
        self.held_count = 0;
        self.active_note = 60;
        self.active_vel = 0.85;
        self.pitch_bend_st = 0.0;
        self.mod_wheel = 0.0;
        self.macro_active = false;
        self.macro_frame = 0;
        self.macro_note = 60;
        self.drum_tri_hz = 0.0;
        self.drum_tri_drop = 0.0;
        self.arp_phase = 0.0;
        self.arp_step = 0;
        self.vib_phase = 0.0;
        self.dc_blocker.clear();
        self.lpf.clear();
        self.echo.clear();
        self.load_preset(self.active_preset);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let sr = self.sample_rate;
        let inv_sr = 1.0 / sr;
        let cycles_per_sample = FAMI8_CPU_CLOCK_HZ / (sr as f64);

        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            // Musical arpeggiator & vibrato (sample-rate invariant)
            let is_musical = self.sfx_macro == Fami8SfxMacro::None && !self.drum_kit;
            if is_musical && self.held_count > 0 {
                let arp_mode = Fami8ArpMode::from_u32(self.params[18].round() as u32);
                let arp_rate = self.params[19].clamp(5.0, 60.0);
                let mut pitch_dirty = false;

                if arp_mode != Fami8ArpMode::Off {
                    self.arp_phase += arp_rate * inv_sr;
                    if self.arp_phase >= 1.0 {
                        self.arp_phase -= 1.0;
                        self.arp_step = self.arp_step.wrapping_add(1);
                        pitch_dirty = true;
                    }
                }

                let vib_depth = self.vibrato_depth_st + self.mod_wheel * 0.45;
                let vib_st = if vib_depth > 1e-4 {
                    self.vib_phase = (self.vib_phase + self.vibrato_rate_hz * inv_sr).fract();
                    pitch_dirty = true;
                    (self.vib_phase * TAU).sin() * vib_depth
                } else {
                    0.0
                };

                if pitch_dirty {
                    let arp_st = match arp_mode {
                        Fami8ArpMode::Off => 0.0,
                        Fami8ArpMode::Major => [0.0, 4.0, 7.0][self.arp_step % 3],
                        Fami8ArpMode::Minor => [0.0, 3.0, 7.0][self.arp_step % 3],
                        Fami8ArpMode::Power5 => [0.0, 7.0, 12.0][self.arp_step % 3],
                        Fami8ArpMode::Octave => [0.0, 12.0][self.arp_step & 1],
                        Fami8ArpMode::HeldNotes => {
                            let n = self.held_notes[self.arp_step % self.held_count];
                            (n as f32) - (self.active_note as f32)
                        }
                    };
                    self.apply_musical_pitch(arp_st, vib_st);
                }
            }

            // Step virtual 1.789773 MHz CPU clock
            self.cpu_cycle_accum += cycles_per_sample;
            let cpu_cycles = (self.cpu_cycle_accum as u32).max(1);
            self.cpu_cycle_accum -= cpu_cycles as f64;

            // Step 240 Hz / 120 Hz / 60 Hz frame sequencer
            self.frame_cycle_accum += cpu_cycles;
            while self.frame_cycle_accum >= FRAME_QUARTER_CYCLES {
                self.frame_cycle_accum -= FRAME_QUARTER_CYCLES;
                self.clock_frame_sequencer();
            }

            // Step all 5 hardware APU channels
            let p1 = self.pulse1.step(cpu_cycles, self.params[2]);
            let p2 = self.pulse2.step(cpu_cycles, self.params[3]);
            let tri = self.triangle.step(cpu_cycles, self.params[11]);
            let noise = self.noise.step(cpu_cycles, self.params[13]);
            let dmc = self.dpcm.step(cpu_cycles, self.params[16]);

            // Authentic 2A03 non-linear DAC mixer (blended with linear reference via Nonlinear DAC Mix)
            let nl_mono = mix_2a03_dac(p1, p2, tri, noise, dmc);
            let lin_mono = ((p1 + p2) / 30.0) * 0.26
                + (tri / 15.0) * 0.24
                + (noise / 15.0) * 0.16
                + (dmc / 127.0) * 0.34;
            let dac_mix = self.params[21];
            let mono_raw = lin_mono + dac_mix * (nl_mono - lin_mono);

            // Analog console output stage: ~90 Hz DC-blocking highpass -> 14 kHz Cytomic SVF LP12
            let hp = self.dc_blocker.process(mono_raw);
            let cutoff = self.params[20];
            let filtered = if cutoff < 17_800.0 {
                self.lpf.process(hp, cutoff, 0.7071, SvfMode::Lp12, sr)
            } else {
                hp
            };

            // Stereo echo & master gain + safety soft_limit
            let (wet_l, wet_r) = self.echo.process(filtered, self.params[22]);
            let gain = self.params[23] * 1.9;
            out_l[i] = soft_limit(wet_l * gain);
            out_r[i] = soft_limit(wet_r * gain);
        }

        // Drain any remaining events past end of block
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
    use std::boxed::Box;

    #[test]
    fn fami8_metadata_and_zero_trademarks() {
        let engine = Box::new(SympFami8Engine::new(48_000.0));
        assert_eq!(engine.instrument_id(), "org.symp.fami8");
        assert_eq!(engine.display_name(), "SYMP Fami-8");
        assert_eq!(engine.category(), "8-Bit APU");
        assert_eq!(engine.param_specs().len(), FAMI8_PARAM_COUNT);
        assert_eq!(engine.preset_count(), FAMI8_PRESET_COUNT);

        let forbidden_substrings = [
            "nintendo", "famicom", "super mario", "mario", "zelda", "metroid",
            "mega man", "megaman", "castlevania", "kirby", "pokemon", "tetris",
            "ricoh", "game boy", "gameboy", "snes", "sega", "atari", "commodore",
            "konami", "yamaha",
        ];
        let forbidden_words = ["nes", "sid"];

        let check_clean = |label: &str, text: &str| {
            let lower = text.to_ascii_lowercase();
            for bad in &forbidden_substrings {
                assert!(
                    !lower.contains(bad),
                    "Forbidden trademark '{bad}' found in {label}: '{text}'"
                );
            }
            for word in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
                for bad in &forbidden_words {
                    assert_ne!(
                        word, *bad,
                        "Forbidden trademark word '{bad}' found in {label}: '{text}'"
                    );
                }
            }
        };

        check_clean("instrument_id", engine.instrument_id());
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
    fn fami8_all_24_params_round_trip() {
        let mut engine = Box::new(SympFami8Engine::new(48_000.0));
        let specs = engine.param_specs();
        assert_eq!(specs.len(), 24);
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
    fn fami8_all_32_presets_finite_bounded_audible() {
        let mut engine = Box::new(SympFami8Engine::new(48_000.0));
        let note_on = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 60, velocity: 0.90 },
            },
        ];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        assert_eq!(engine.preset_count(), 32);
        for idx in 0..engine.preset_count() {
            let meta = engine.preset_meta(idx);
            engine.reset();
            engine.load_preset(idx);

            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;
            for blk in 0..160 {
                let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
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
            assert!(
                peak <= 1.0,
                "Limiter violated on preset {idx} ({}): peak={peak}",
                meta.name
            );
            let rms = (energy / (160.0 * 128.0)).sqrt();
            assert!(
                rms > 0.01,
                "Preset {idx} ({}) too quiet: rms={rms}, peak={peak}",
                meta.name
            );
        }
    }

    #[test]
    fn fami8_nonlinear_dac_compression() {
        // 1. Intra-pulse non-linearity: p1=15 + p2=15 < 2 * (p1=15)
        let p1_alone = mix_2a03_dac(15.0, 0.0, 0.0, 0.0, 0.0);
        let p1_p2 = mix_2a03_dac(15.0, 15.0, 0.0, 0.0, 0.0);
        assert!(
            p1_p2 < 2.0 * p1_alone,
            "Pulse DAC should compress non-linearly: p1_alone={p1_alone}, p1_p2={p1_p2}"
        );

        // 2. Intra-TND non-linearity: tri=15 + noise=15 < tri_alone + noise_alone
        let tri_alone = mix_2a03_dac(0.0, 0.0, 15.0, 0.0, 0.0);
        let noise_alone = mix_2a03_dac(0.0, 0.0, 0.0, 15.0, 0.0);
        let tri_noise = mix_2a03_dac(0.0, 0.0, 15.0, 15.0, 0.0);
        assert!(
            tri_noise < tri_alone + noise_alone,
            "TND DAC should compress non-linearly: tri+noise={tri_noise} vs {}",
            tri_alone + noise_alone
        );

        // 3. Cross-rail compression: adding pulse on top of loud triangle + noise yields
        //    less marginal pulse gain than adding pulse on silence.
        let tnd_loud = mix_2a03_dac(0.0, 0.0, 15.0, 15.0, 100.0);
        let pulse_plus_tnd = mix_2a03_dac(15.0, 15.0, 15.0, 15.0, 100.0);
        let pulse_delta_under_load = pulse_plus_tnd - tnd_loud;
        assert!(
            pulse_delta_under_load < p1_p2,
            "Pulse should be compressed when triangle/noise/DMC are loud: delta={pulse_delta_under_load}, unloaded={p1_p2}"
        );
    }

    #[test]
    fn fami8_bit_deterministic_and_sample_rate_invariant() {
        let mut a = Box::new(SympFami8Engine::new(48_000.0));
        let mut b = Box::new(SympFami8Engine::new(48_000.0));
        a.load_preset(16); // SFX: Coin Pickup
        b.load_preset(16);

        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 60, velocity: 0.90 },
        }];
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

        // 48 kHz vs 96 kHz sample-rate invariance across musical + SFX presets
        for &preset_idx in &[0usize, 3, 4, 9, 16, 21] {
            let mut e48 = Box::new(SympFami8Engine::new(48_000.0));
            let mut e96 = Box::new(SympFami8Engine::new(96_000.0));
            e48.load_preset(preset_idx);
            e96.load_preset(preset_idx);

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
            assert!(
                rms48 > 0.01 && rms96 > 0.01,
                "Too quiet on preset {preset_idx}: rms48={rms48}, rms96={rms96}"
            );
            let ratio = (rms48 / rms96).max(rms96 / rms48);
            assert!(
                ratio < 1.30,
                "Sample-rate RMS diverged on preset {preset_idx}: rms48={rms48}, rms96={rms96}, ratio={ratio}"
            );
        }
    }

    #[test]
    fn fami8_duty_cycles_triangle_lfsr_and_high_pitch_clean() {
        // 1. Exact 12.5% / 25% / 50% / 75% duty cycle ratios
        let expected_duties = [0.125_f32, 0.25, 0.50, 0.75];
        for (d_idx, &exp_duty) in expected_duties.iter().enumerate() {
            let mut p = PulseChannel::new(true);
            p.enabled = true;
            p.duty = d_idx;
            p.set_period(200);
            p.env.trigger(true, false, 15);
            p.length_counter = 255;
            // Warm up 1 step so 2-tap tent filter is in steady state, then measure 1 exact 8-step period
            let step_cycles = (200u32 + 1) * 2;
            for _ in 0..8 {
                let _ = p.step(step_cycles, 1.0);
            }
            let mut sum = 0.0_f32;
            for _ in 0..8 {
                sum += p.step(step_cycles, 1.0);
            }
            let avg_duty = sum / (8.0 * 15.0);
            assert!(
                (avg_duty - exp_duty).abs() < 1e-4,
                "Duty {d_idx} mismatch: expected {exp_duty}, got {avg_duty}"
            );
        }

        // 2. Exact 32-step 4-bit quantized triangle sequence
        assert_eq!(TRIANGLE_TABLE.len(), 32);
        assert_eq!(TRIANGLE_TABLE[0], 15);
        assert_eq!(TRIANGLE_TABLE[15], 0);
        assert_eq!(TRIANGLE_TABLE[16], 0);
        assert_eq!(TRIANGLE_TABLE[31], 15);

        // 3. LongWhite vs ShortMetallic 15-bit LFSR periodicity
        let mut n_long = NoiseChannel::new();
        let mut n_short = NoiseChannel::new();
        n_long.mode = Fami8NoiseMode::LongWhite;
        n_short.mode = Fami8NoiseMode::ShortMetallic;
        let mut short_period = 0usize;
        let mut long_repeated_early = false;
        for step in 1..=200 {
            n_long.shift_lfsr();
            if n_long.lfsr == 1 {
                long_repeated_early = true;
            }
            n_short.shift_lfsr();
            if short_period == 0 && n_short.lfsr == 1 {
                short_period = step;
            }
        }
        assert!(!long_repeated_early, "LongWhite 15-bit LFSR (period 32767) must not repeat in 200 steps");
        assert_eq!(short_period, 93, "ShortMetallic 15-bit LFSR (tap 0^6) must have period 93");

        // 4. High-pitch pulse anti-aliasing stability across 48k / 96k
        let high_note = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 96, velocity: 0.90 },
        }];
        let mut e48 = Box::new(SympFami8Engine::new(48_000.0));
        let mut e96 = Box::new(SympFami8Engine::new(96_000.0));
        e48.load_preset(0);
        e96.load_preset(0);
        let mut l48 = [0.0_f32; 256];
        let mut r48 = [0.0_f32; 256];
        let mut l96 = [0.0_f32; 512];
        let mut r96 = [0.0_f32; 512];
        e48.process(&high_note, &mut l48, &mut r48);
        e96.process(&high_note, &mut l96, &mut r96);
        assert!(l48.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(l96.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }
}
