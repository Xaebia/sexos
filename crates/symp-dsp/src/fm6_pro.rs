//! SYMP HexaFM 6 — Clean-Room 6-Operator Log-Domain FM Synthesizer (`fm6_pro.rs`).
//!
//! Architecture:
//! - Log-domain 14-bit quarter-wave Log-Sin (256-entry) + Exponential Attenuator (256-entry)
//!   lookup tables initialized once via `OnceLock` (zero real-time allocations).
//! - All 32 classic 6-operator FM algorithms (`0..=31`) via a compact routing table
//!   (per-operator modulator mask, carrier mask, and feedback source/destination).
//! - Authentic 4-stage Rate/Level envelopes (`R1..R4`, `L1..L4`) per operator plus global
//!   4-stage Pitch EG (`PR1..PR4`, `PL1..PL4`), Key Velocity Sensitivity (`0..=7`),
//!   Ratio (`Coarse 0..=31`, `Fine 0..=99`) & Fixed-Hz modes, Detune (`-7..=+7`),
//!   2-sample averaged Operator Feedback (`0..=7`), and 6-waveform LFO PMD/AMD
//!   (`Triangle`, `SawDown`, `SawUp`, `Square`, `Sine`, `SampleHold`).
//! - Selectable Output DAC Mode: `Vintage12Bit` (12-bit quantized DAC + ~14 kHz analog
//!   reconstruction lowpass filter) vs `Studio24Bit` (full-precision stereo + stereo chorus).
//! - Standard 4,104-byte 32-voice bulk `.syx` bank parser and 163-byte single-voice `.syx`
//!   parser (`parse_fm6_syx_bank`) with full bounds & checksum validation.
//! - 64 trademark-clean flagship presets across 8 classic 6-op FM categories.
//!
//! Hard real-time & numerical invariants:
//! - Zero external dependencies beyond `symp-model`.
//! - Zero heap allocations in `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, `reset()`.
//! - Bit-deterministic (`DetRng`), zero NaNs/Infs, bounded stereo output (`peak <= 1.0`),
//!   sample-rate invariant across 48 kHz and 96 kHz.

#[allow(unused_imports)]
use alloc::{boxed::Box, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;
use crate::no_std_math::OnceCell;

use symp_model::{ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument, TuningTable};

use crate::primitives::SrDcBlocker;
use crate::rng::DetRng;
use crate::simd_core::VoiceSleepGate;
use crate::smoother::Smoother;
use crate::space::soft_limit;

pub const FM6_PRO_MAX_VOICES: usize = 16;
pub const FM6_PRO_PARAM_COUNT: usize = 28;
pub const FM6_PRO_PRESET_COUNT: usize = 64;

const CHORUS_BUF_LEN: usize = 4096;
const CHORUS_BUF_MASK: usize = CHORUS_BUF_LEN - 1;

// ============================================================================
// Log-Domain Sine + Exponential Attenuator Lookup Tables (`OnceLock`)
// ============================================================================

struct Fm6LogTables {
    /// 256-entry quarter-wave log-sin table in 4.8 fixed-point attenuation units
    /// (`256` units = 1 octave / 6.02 dB).
    log_sin: [u16; 256],
    /// 256-entry fractional exponential mantissa (`2^(-i/256) * 8190`).
    exp_table: [u16; 256],
}

static FM6_LOG_TABLES: OnceCell<Fm6LogTables> = OnceCell::new();

#[inline]
fn fm6_tables() -> &'static Fm6LogTables {
    FM6_LOG_TABLES.get_or_init(|| {
        let mut log_sin = [0u16; 256];
        let mut exp_table = [0u16; 256];
        let mut i = 0usize;
        while i < 256 {
            let x = ((2 * i + 1) as f64) * core::f64::consts::PI / 1024.0;
            let s = x.sin();
            let ls = (-s.log2() * 256.0).round();
            log_sin[i] = ls.clamp(0.0, 4095.0) as u16;

            let e = (2.0_f64.powf(-(i as f64) / 256.0) * 8190.0).round();
            exp_table[i] = e.clamp(0.0, 8190.0) as u16;
            i += 1;
        }
        Fm6LogTables { log_sin, exp_table }
    })
}

/// Evaluate one log-domain FM operator from a 10-bit phase (`0..1024`) and
/// 4.8 fixed-point attenuation (`0` = 0 dB full scale, `256` = -6.02 dB, `>= 3584` = silence).
/// Returns signed 14-bit amplitude in `[-8190..=8190]`.
#[inline]
pub fn eval_fm6_log_op(phase_10bit: u32, atten_4_8: u32) -> i32 {
    if atten_4_8 >= 3584 {
        return 0;
    }
    let tables = fm6_tables();
    let sign = (phase_10bit & 0x200) != 0;
    let mirror = (phase_10bit & 0x100) != 0;
    let low = (phase_10bit & 0xFF) as usize;
    let idx = if mirror { 255 - low } else { low };

    let total_atten = tables.log_sin[idx] as u32 + atten_4_8;
    let shift = total_atten >> 8;
    if shift >= 14 {
        return 0;
    }
    let frac = (total_atten & 0xFF) as usize;
    let mag = (tables.exp_table[frac] as i32) >> shift;
    if sign { -mag } else { mag }
}

/// Convert classic 0..=99 operator level to 4.8 fixed-point attenuation (`0` = 0 dB, `3584` = mute).
/// Classic 6-op FM level curve: each step above ~20 is ~0.75 dB (~32 units in 4.8 octaves).
#[inline]
fn level_99_to_atten_4_8(level_99: f32) -> f32 {
    let lv = level_99.clamp(0.0, 99.0);
    if lv <= 0.05 {
        return 3584.0;
    }
    // At lv=99 -> 0 attenuation; at lv=0 -> ~3584 (~84 dB).
    // Piecewise curve matches classic 6-op logarithmic output level taper.
    if lv >= 20.0 {
        (99.0 - lv) * 32.0
    } else {
        // Steeper drop from 20 down to 0
        79.0 * 32.0 + (20.0 - lv) * 52.8
    }
}

// ============================================================================
// All 32 Classic 6-Operator FM Algorithms (`0..=31`)
// ============================================================================

/// Compact routing definition for one 6-operator FM algorithm.
///
/// Operators are indexed `0..6` (Op1 = `0`, Op2 = `1`, ..., Op6 = `5`).
/// Signal flows from higher-indexed operators to lower-indexed operators, so evaluating
/// in reverse order (`5, 4, 3, 2, 1, 0`) resolves all forward modulation in one pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fm6ProAlgoDef {
    /// For each operator `op` (`0..6`), bit `k` is set if operator `k` modulates `op`.
    pub mod_mask: [u8; 6],
    /// Bitmask of carrier operators summed to the voice output.
    pub carrier_mask: u8,
    /// Operator index (`0..6`) whose 2-sample averaged output feeds the feedback path.
    pub fb_src: u8,
    /// Operator index (`0..6`) that receives the feedback phase modulation.
    pub fb_dst: u8,
}

const OP1: u8 = 1 << 0;
const OP2: u8 = 1 << 1;
const OP3: u8 = 1 << 2;
const OP4: u8 = 1 << 3;
const OP5: u8 = 1 << 4;
const OP6: u8 = 1 << 5;

/// Complete table of all 32 classic 6-operator FM algorithms (`0..=31`).
pub const FM6_PRO_ALGORITHMS: [Fm6ProAlgoDef; 32] = [
    // Alg 1: 6(fb)->5->4->3, 2->1
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4, OP5, OP6, 0], carrier_mask: OP1 | OP3, fb_src: 5, fb_dst: 5 },
    // Alg 2: 6->5->4->3, 2(fb)->1
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4, OP5, OP6, 0], carrier_mask: OP1 | OP3, fb_src: 1, fb_dst: 1 },
    // Alg 3: 6(fb)->5->4, 3->2->1
    Fm6ProAlgoDef { mod_mask: [OP2, OP3, 0, OP5, OP6, 0], carrier_mask: OP1 | OP4, fb_src: 5, fb_dst: 5 },
    // Alg 4: 6->5->4 (fb 4->6), 3->2->1
    Fm6ProAlgoDef { mod_mask: [OP2, OP3, 0, OP5, OP6, 0], carrier_mask: OP1 | OP4, fb_src: 3, fb_dst: 5 },
    // Alg 5: 6(fb)->5, 4->3, 2->1
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4, 0, OP6, 0], carrier_mask: OP1 | OP3 | OP5, fb_src: 5, fb_dst: 5 },
    // Alg 6: 6->5 (fb 5->6), 4->3, 2->1
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4, 0, OP6, 0], carrier_mask: OP1 | OP3 | OP5, fb_src: 4, fb_dst: 5 },
    // Alg 7: (6(fb)->5 + 4)->3, 2->1
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4 | OP5, 0, OP6, 0], carrier_mask: OP1 | OP3, fb_src: 5, fb_dst: 5 },
    // Alg 8: (6->5 + 4(fb))->3, 2->1
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4 | OP5, 0, OP6, 0], carrier_mask: OP1 | OP3, fb_src: 3, fb_dst: 3 },
    // Alg 9: (6->5 + 4)->3, 2(fb)->1
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4 | OP5, 0, OP6, 0], carrier_mask: OP1 | OP3, fb_src: 1, fb_dst: 1 },
    // Alg 10: 3(fb)->2->1, (6+5)->4
    Fm6ProAlgoDef { mod_mask: [OP2, OP3, 0, OP5 | OP6, 0, 0], carrier_mask: OP1 | OP4, fb_src: 2, fb_dst: 2 },
    // Alg 11: 3->2->1, (6(fb)+5)->4
    Fm6ProAlgoDef { mod_mask: [OP2, OP3, 0, OP5 | OP6, 0, 0], carrier_mask: OP1 | OP4, fb_src: 5, fb_dst: 5 },
    // Alg 12: 2(fb)->1, (6+5+4)->3
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4 | OP5 | OP6, 0, 0, 0], carrier_mask: OP1 | OP3, fb_src: 1, fb_dst: 1 },
    // Alg 13: 2->1, (6(fb)+5+4)->3
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4 | OP5 | OP6, 0, 0, 0], carrier_mask: OP1 | OP3, fb_src: 5, fb_dst: 5 },
    // Alg 14: 2->1, (6(fb)+5)->4->3
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4, OP5 | OP6, 0, 0], carrier_mask: OP1 | OP3, fb_src: 5, fb_dst: 5 },
    // Alg 15: 2(fb)->1, (6+5)->4->3
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4, OP5 | OP6, 0, 0], carrier_mask: OP1 | OP3, fb_src: 1, fb_dst: 1 },
    // Alg 16: (6(fb)->5 + 4->3 + 2)->1
    Fm6ProAlgoDef { mod_mask: [OP2 | OP3 | OP5, 0, OP4, 0, OP6, 0], carrier_mask: OP1, fb_src: 5, fb_dst: 5 },
    // Alg 17: (6->5 + 4->3 + 2(fb))->1
    Fm6ProAlgoDef { mod_mask: [OP2 | OP3 | OP5, 0, OP4, 0, OP6, 0], carrier_mask: OP1, fb_src: 1, fb_dst: 1 },
    // Alg 18: (6->5->4 + 3(fb) + 2)->1
    Fm6ProAlgoDef { mod_mask: [OP2 | OP3 | OP4, 0, 0, OP5, OP6, 0], carrier_mask: OP1, fb_src: 2, fb_dst: 2 },
    // Alg 19: 6(fb)->{5,4}, 3->2->1
    Fm6ProAlgoDef { mod_mask: [OP2, OP3, 0, OP6, OP6, 0], carrier_mask: OP1 | OP4 | OP5, fb_src: 5, fb_dst: 5 },
    // Alg 20: 3(fb)->{2,1}, (6+5)->4
    Fm6ProAlgoDef { mod_mask: [OP3, OP3, 0, OP5 | OP6, 0, 0], carrier_mask: OP1 | OP2 | OP4, fb_src: 2, fb_dst: 2 },
    // Alg 21: 3(fb)->{2,1}, 6->{5,4}
    Fm6ProAlgoDef { mod_mask: [OP3, OP3, 0, OP6, OP6, 0], carrier_mask: OP1 | OP2 | OP4 | OP5, fb_src: 2, fb_dst: 2 },
    // Alg 22: 6(fb)->{5,4,3}, 2->1
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP6, OP6, OP6, 0], carrier_mask: OP1 | OP3 | OP4 | OP5, fb_src: 5, fb_dst: 5 },
    // Alg 23: 6(fb)->{5,4}, 3->2, 1
    Fm6ProAlgoDef { mod_mask: [0, OP3, 0, OP6, OP6, 0], carrier_mask: OP1 | OP2 | OP4 | OP5, fb_src: 5, fb_dst: 5 },
    // Alg 24: 6(fb)->{5,4,3}, 2, 1
    Fm6ProAlgoDef { mod_mask: [0, 0, OP6, OP6, OP6, 0], carrier_mask: OP1 | OP2 | OP3 | OP4 | OP5, fb_src: 5, fb_dst: 5 },
    // Alg 25: 6(fb)->{5,4}, 3, 2, 1
    Fm6ProAlgoDef { mod_mask: [0, 0, 0, OP6, OP6, 0], carrier_mask: OP1 | OP2 | OP3 | OP4 | OP5, fb_src: 5, fb_dst: 5 },
    // Alg 26: (6(fb)+5)->4, 3->2, 1
    Fm6ProAlgoDef { mod_mask: [0, OP3, 0, OP5 | OP6, 0, 0], carrier_mask: OP1 | OP2 | OP4, fb_src: 5, fb_dst: 5 },
    // Alg 27: (6+5)->4, 3(fb)->2, 1
    Fm6ProAlgoDef { mod_mask: [0, OP3, 0, OP5 | OP6, 0, 0], carrier_mask: OP1 | OP2 | OP4, fb_src: 2, fb_dst: 2 },
    // Alg 28: 6, 5(fb)->4->3, 2->1
    Fm6ProAlgoDef { mod_mask: [OP2, 0, OP4, OP5, 0, 0], carrier_mask: OP1 | OP3 | OP6, fb_src: 4, fb_dst: 4 },
    // Alg 29: 6(fb)->5, 4->3, 2, 1
    Fm6ProAlgoDef { mod_mask: [0, 0, OP4, 0, OP6, 0], carrier_mask: OP1 | OP2 | OP3 | OP5, fb_src: 5, fb_dst: 5 },
    // Alg 30: 6, 5(fb)->4->3, 2, 1
    Fm6ProAlgoDef { mod_mask: [0, 0, OP4, OP5, 0, 0], carrier_mask: OP1 | OP2 | OP3 | OP6, fb_src: 4, fb_dst: 4 },
    // Alg 31: 6(fb)->5, 4, 3, 2, 1
    Fm6ProAlgoDef { mod_mask: [0, 0, 0, 0, OP6, 0], carrier_mask: OP1 | OP2 | OP3 | OP4 | OP5, fb_src: 5, fb_dst: 5 },
    // Alg 32: 6(fb), 5, 4, 3, 2, 1 (all parallel carriers)
    Fm6ProAlgoDef { mod_mask: [0, 0, 0, 0, 0, 0], carrier_mask: OP1 | OP2 | OP3 | OP4 | OP5 | OP6, fb_src: 5, fb_dst: 5 },
];

// ============================================================================
// Public Enums & Patch Structures
// ============================================================================

/// Selectable Output DAC & reconstruction filter mode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fm6ProDacMode {
    /// Classic warm 12-bit quantized DAC + gentle ~14 kHz analog reconstruction LPF.
    Vintage12Bit = 0,
    /// Clean full-precision stereo output with optional stereo chorus.
    Studio24Bit = 1,
}

impl Fm6ProDacMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Vintage12Bit,
            _ => Self::Studio24Bit,
        }
    }
}

/// Classic 6-waveform LFO shape.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fm6ProLfoWave {
    Triangle = 0,
    SawDown = 1,
    SawUp = 2,
    Square = 3,
    Sine = 4,
    SampleHold = 5,
}

impl Fm6ProLfoWave {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Triangle,
            1 => Self::SawDown,
            2 => Self::SawUp,
            3 => Self::Square,
            4 => Self::Sine,
            _ => Self::SampleHold,
        }
    }
}

/// Complete parameters for a single 6-op FM operator (matches standard `.syx` operator layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fm6ProOpPatch {
    /// 4-stage EG rates (`0..=99`).
    pub rates: [u8; 4],
    /// 4-stage EG levels (`0..=99`).
    pub levels: [u8; 4],
    /// Keyboard level scaling break point (`0..=99`, `39` = C3).
    pub kbd_break_point: u8,
    /// Keyboard level scaling left depth (`0..=99`).
    pub kbd_left_depth: u8,
    /// Keyboard level scaling right depth (`0..=99`).
    pub kbd_right_depth: u8,
    /// Keyboard level scaling left curve (`0..=3`: -Lin, -Exp, +Exp, +Lin).
    pub kbd_left_curve: u8,
    /// Keyboard level scaling right curve (`0..=3`).
    pub kbd_right_curve: u8,
    /// Keyboard rate scaling (`0..=7`).
    pub kbd_rate_scaling: u8,
    /// Amplitude Modulation Sensitivity (`0..=3`).
    pub amp_mod_sens: u8,
    /// Key Velocity Sensitivity (`0..=7`).
    pub key_vel_sens: u8,
    /// Operator output level (`0..=99`).
    pub output_level: u8,
    /// Oscillator mode: `0` = Ratio, `1` = Fixed Hz.
    pub osc_mode: u8,
    /// Coarse frequency (`0..=31`; in Ratio mode `0` = 0.5x, `1..=31` = 1x..31x).
    pub freq_coarse: u8,
    /// Fine frequency (`0..=99`).
    pub freq_fine: u8,
    /// Operator detune (`-7..=+7`).
    pub detune: i8,
}

impl Fm6ProOpPatch {
    pub const fn new(
        rates: [u8; 4],
        levels: [u8; 4],
        output_level: u8,
        freq_coarse: u8,
        freq_fine: u8,
        detune: i8,
        key_vel_sens: u8,
        amp_mod_sens: u8,
    ) -> Self {
        Self {
            rates,
            levels,
            kbd_break_point: 39,
            kbd_left_depth: 0,
            kbd_right_depth: 0,
            kbd_left_curve: 0,
            kbd_right_curve: 0,
            kbd_rate_scaling: 2,
            amp_mod_sens,
            key_vel_sens,
            output_level,
            osc_mode: 0,
            freq_coarse,
            freq_fine,
            detune,
        }
    }

    pub const fn fixed(
        rates: [u8; 4],
        levels: [u8; 4],
        output_level: u8,
        freq_coarse: u8,
        freq_fine: u8,
        key_vel_sens: u8,
    ) -> Self {
        Self {
            rates,
            levels,
            kbd_break_point: 39,
            kbd_left_depth: 0,
            kbd_right_depth: 0,
            kbd_left_curve: 0,
            kbd_right_curve: 0,
            kbd_rate_scaling: 0,
            amp_mod_sens: 0,
            key_vel_sens,
            output_level,
            osc_mode: 1,
            freq_coarse,
            freq_fine,
            detune: 0,
        }
    }

    pub const fn silent() -> Self {
        Self::new([99, 99, 99, 99], [99, 99, 99, 0], 0, 1, 0, 0, 0, 0)
    }
}

/// Complete 6-operator FM voice patch (compatible with standard 128-byte packed / 155-byte unpacked `.syx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fm6ProPatch {
    /// 10-byte ASCII patch name (space-padded).
    pub name: [u8; 10],
    /// 6 operators indexed `0..6` (Op1 = `0`, ..., Op6 = `5`).
    pub ops: [Fm6ProOpPatch; 6],
    /// Global Pitch EG rates (`0..=99`).
    pub pitch_eg_rates: [u8; 4],
    /// Global Pitch EG levels (`0..=99`, `50` = neutral).
    pub pitch_eg_levels: [u8; 4],
    /// Algorithm index (`0..=31`).
    pub algorithm: u8,
    /// Feedback level (`0..=7`).
    pub feedback: u8,
    /// Oscillator phase key sync (`true` resets phase on NoteOn).
    pub osc_key_sync: bool,
    /// LFO speed (`0..=99`).
    pub lfo_speed: u8,
    /// LFO delay (`0..=99`).
    pub lfo_delay: u8,
    /// LFO Pitch Modulation Depth (`0..=99`).
    pub lfo_pmd: u8,
    /// LFO Amplitude Modulation Depth (`0..=99`).
    pub lfo_amd: u8,
    /// LFO key sync.
    pub lfo_sync: bool,
    /// LFO waveform (`0..=5`).
    pub lfo_wave: Fm6ProLfoWave,
    /// LFO Pitch Modulation Sensitivity (`0..=7`).
    pub lfo_pms: u8,
    /// Transpose in semitones (`-24..=+24`).
    pub transpose: i8,
}

impl Fm6ProPatch {
    /// Read the patch name as a trimmed UTF-8 string (ASCII printable characters).
    pub fn name_str(&self) -> String {
        let mut s = String::with_capacity(10);
        for &b in &self.name {
            if (0x20..=0x7E).contains(&b) {
                s.push(b as char);
            } else {
                s.push(' ');
            }
        }
        s.trim_end().to_string()
    }
}

/// Factory preset descriptor wrapping a full `Fm6ProPatch` plus DAC/FX defaults.
#[derive(Debug, Clone, Copy)]
pub struct Fm6ProPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub patch: Fm6ProPatch,
    pub dac_mode: Fm6ProDacMode,
    pub chorus_mix: f32,
    pub chorus_rate: f32,
    pub stereo_width: f32,
}

// ============================================================================
// Standard 4,104-Byte 32-Voice Bulk & 163-Byte Single-Voice `.syx` Parser
// ============================================================================

/// Parse a standard 4,104-byte 32-voice packed `.syx` bulk bank OR a 163-byte
/// single-voice unpacked `.syx` dump into `Vec<Fm6ProPatch>`.
///
/// Fully bounds-checked and checksum-verified; never panics on malformed input.
pub fn parse_fm6_syx_bank(bytes: &[u8]) -> Result<Vec<Fm6ProPatch>, &'static str> {
    if bytes.is_empty() {
        return Err("empty SysEx buffer");
    }

    if bytes.len() == 4104 {
        // 32-voice packed bulk dump: F0 43 0n 09 20 00 <4096 bytes> <checksum> F7
        if bytes[0] != 0xF0 || bytes[4103] != 0xF7 {
            return Err("invalid SysEx framing bytes (expected F0..F7)");
        }
        if bytes[1] != 0x43 || (bytes[2] & 0xF0) != 0x00 {
            return Err("invalid SysEx manufacturer/channel header");
        }
        if bytes[3] != 0x09 || bytes[4] != 0x20 || bytes[5] != 0x00 {
            return Err("invalid 32-voice bulk format/byte-count header");
        }
        let payload = &bytes[6..4102];
        let checksum = bytes[4102];
        let sum: u32 = payload.iter().map(|&b| b as u32).sum();
        let expected = ((0u32.wrapping_sub(sum)) & 0x7F) as u8;
        if checksum != expected {
            return Err("SysEx bulk bank checksum mismatch");
        }

        let mut patches = Vec::with_capacity(32);
        for v in 0..32 {
            let chunk = &payload[v * 128..(v + 1) * 128];
            patches.push(unpack_128_byte_voice(chunk));
        }
        return Ok(patches);
    }

    if bytes.len() == 163 {
        // Single-voice unpacked dump: F0 43 0n 00 01 1B <155 bytes> <checksum> F7
        if bytes[0] != 0xF0 || bytes[162] != 0xF7 {
            return Err("invalid SysEx framing bytes (expected F0..F7)");
        }
        if bytes[1] != 0x43 || (bytes[2] & 0xF0) != 0x00 {
            return Err("invalid SysEx manufacturer/channel header");
        }
        if bytes[3] != 0x00 || bytes[4] != 0x01 || bytes[5] != 0x1B {
            return Err("invalid single-voice format/byte-count header");
        }
        let payload = &bytes[6..161];
        let checksum = bytes[161];
        let sum: u32 = payload.iter().map(|&b| b as u32).sum();
        let expected = ((0u32.wrapping_sub(sum)) & 0x7F) as u8;
        if checksum != expected {
            return Err("SysEx single-voice checksum mismatch");
        }
        return Ok(vec![unpack_155_byte_voice(payload)]);
    }

    Err("unsupported SysEx length (expected 4104-byte bulk bank or 163-byte single voice)")
}

fn unpack_128_byte_voice(data: &[u8]) -> Fm6ProPatch {
    let mut ops = [Fm6ProOpPatch::silent(); 6];
    // Packed SysEx stores Op6 first (index 0) down to Op1 (index 5).
    for rev in 0..6 {
        let op_idx = 5 - rev;
        let base = rev * 17;
        let b11 = data[base + 11];
        let b12 = data[base + 12];
        let b13 = data[base + 13];
        let b15 = data[base + 15];
        let det_raw = ((b12 >> 3) & 0x0F).min(14) as i8;

        ops[op_idx] = Fm6ProOpPatch {
            rates: [
                (data[base] & 0x7F).min(99),
                (data[base + 1] & 0x7F).min(99),
                (data[base + 2] & 0x7F).min(99),
                (data[base + 3] & 0x7F).min(99),
            ],
            levels: [
                (data[base + 4] & 0x7F).min(99),
                (data[base + 5] & 0x7F).min(99),
                (data[base + 6] & 0x7F).min(99),
                (data[base + 7] & 0x7F).min(99),
            ],
            kbd_break_point: (data[base + 8] & 0x7F).min(99),
            kbd_left_depth: (data[base + 9] & 0x7F).min(99),
            kbd_right_depth: (data[base + 10] & 0x7F).min(99),
            kbd_left_curve: b11 & 0x03,
            kbd_right_curve: (b11 >> 2) & 0x03,
            kbd_rate_scaling: b12 & 0x07,
            detune: det_raw - 7,
            amp_mod_sens: b13 & 0x03,
            key_vel_sens: (b13 >> 2) & 0x07,
            output_level: (data[base + 14] & 0x7F).min(99),
            osc_mode: b15 & 0x01,
            freq_coarse: (b15 >> 1) & 0x1F,
            freq_fine: (data[base + 16] & 0x7F).min(99),
        };
    }

    let b111 = data[111];
    let b116 = data[116];
    let mut name = [b' '; 10];
    for i in 0..10 {
        let ch = data[118 + i] & 0x7F;
        name[i] = if (0x20..=0x7E).contains(&ch) { ch } else { b' ' };
    }
    let tr_raw = (data[117] & 0x7F).min(48) as i8;

    Fm6ProPatch {
        name,
        ops,
        pitch_eg_rates: [
            (data[102] & 0x7F).min(99),
            (data[103] & 0x7F).min(99),
            (data[104] & 0x7F).min(99),
            (data[105] & 0x7F).min(99),
        ],
        pitch_eg_levels: [
            (data[106] & 0x7F).min(99),
            (data[107] & 0x7F).min(99),
            (data[108] & 0x7F).min(99),
            (data[109] & 0x7F).min(99),
        ],
        algorithm: data[110] & 0x1F,
        feedback: b111 & 0x07,
        osc_key_sync: ((b111 >> 3) & 0x01) != 0,
        lfo_speed: (data[112] & 0x7F).min(99),
        lfo_delay: (data[113] & 0x7F).min(99),
        lfo_pmd: (data[114] & 0x7F).min(99),
        lfo_amd: (data[115] & 0x7F).min(99),
        lfo_sync: (b116 & 0x01) != 0,
        lfo_wave: Fm6ProLfoWave::from_u8(((b116 >> 1) & 0x07).min(5)),
        lfo_pms: (b116 >> 4) & 0x07,
        transpose: tr_raw - 24,
    }
}

fn unpack_155_byte_voice(data: &[u8]) -> Fm6ProPatch {
    let mut ops = [Fm6ProOpPatch::silent(); 6];
    for rev in 0..6 {
        let op_idx = 5 - rev;
        let base = rev * 21;
        let det_raw = (data[base + 20] & 0x0F).min(14) as i8;
        ops[op_idx] = Fm6ProOpPatch {
            rates: [
                (data[base] & 0x7F).min(99),
                (data[base + 1] & 0x7F).min(99),
                (data[base + 2] & 0x7F).min(99),
                (data[base + 3] & 0x7F).min(99),
            ],
            levels: [
                (data[base + 4] & 0x7F).min(99),
                (data[base + 5] & 0x7F).min(99),
                (data[base + 6] & 0x7F).min(99),
                (data[base + 7] & 0x7F).min(99),
            ],
            kbd_break_point: (data[base + 8] & 0x7F).min(99),
            kbd_left_depth: (data[base + 9] & 0x7F).min(99),
            kbd_right_depth: (data[base + 10] & 0x7F).min(99),
            kbd_left_curve: data[base + 11] & 0x03,
            kbd_right_curve: data[base + 12] & 0x03,
            kbd_rate_scaling: data[base + 13] & 0x07,
            amp_mod_sens: data[base + 14] & 0x03,
            key_vel_sens: data[base + 15] & 0x07,
            output_level: (data[base + 16] & 0x7F).min(99),
            osc_mode: data[base + 17] & 0x01,
            freq_coarse: data[base + 18] & 0x1F,
            freq_fine: (data[base + 19] & 0x7F).min(99),
            detune: det_raw - 7,
        };
    }

    let mut name = [b' '; 10];
    for i in 0..10 {
        let ch = data[145 + i] & 0x7F;
        name[i] = if (0x20..=0x7E).contains(&ch) { ch } else { b' ' };
    }
    let tr_raw = (data[144] & 0x7F).min(48) as i8;

    Fm6ProPatch {
        name,
        ops,
        pitch_eg_rates: [
            (data[126] & 0x7F).min(99),
            (data[127] & 0x7F).min(99),
            (data[128] & 0x7F).min(99),
            (data[129] & 0x7F).min(99),
        ],
        pitch_eg_levels: [
            (data[130] & 0x7F).min(99),
            (data[131] & 0x7F).min(99),
            (data[132] & 0x7F).min(99),
            (data[133] & 0x7F).min(99),
        ],
        algorithm: data[134] & 0x1F,
        feedback: data[135] & 0x07,
        osc_key_sync: (data[136] & 0x01) != 0,
        lfo_speed: (data[137] & 0x7F).min(99),
        lfo_delay: (data[138] & 0x7F).min(99),
        lfo_pmd: (data[139] & 0x7F).min(99),
        lfo_amd: (data[140] & 0x7F).min(99),
        lfo_sync: (data[141] & 0x01) != 0,
        lfo_wave: Fm6ProLfoWave::from_u8((data[142] & 0x07).min(5)),
        lfo_pms: data[143] & 0x07,
        transpose: tr_raw - 24,
    }
}

/// Encode 32 patches into a standard 4,104-byte packed `.syx` bulk bank.
pub fn encode_fm6_syx_bank(patches: &[Fm6ProPatch; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4104);
    out.extend_from_slice(&[0xF0, 0x43, 0x00, 0x09, 0x20, 0x00]);
    let mut sum: u32 = 0;
    for patch in patches {
        let mut buf = [0u8; 128];
        pack_128_byte_voice(patch, &mut buf);
        for &b in &buf {
            sum = sum.wrapping_add(b as u32);
        }
        out.extend_from_slice(&buf);
    }
    let checksum = ((0u32.wrapping_sub(sum)) & 0x7F) as u8;
    out.push(checksum);
    out.push(0xF7);
    out
}

/// Encode a single patch into a standard 163-byte unpacked `.syx` voice dump.
pub fn encode_fm6_syx_single(patch: &Fm6ProPatch) -> Vec<u8> {
    let mut out = Vec::with_capacity(163);
    out.extend_from_slice(&[0xF0, 0x43, 0x00, 0x00, 0x01, 0x1B]);
    let mut payload = [0u8; 155];
    for rev in 0..6 {
        let op = &patch.ops[5 - rev];
        let base = rev * 21;
        payload[base] = op.rates[0].min(99);
        payload[base + 1] = op.rates[1].min(99);
        payload[base + 2] = op.rates[2].min(99);
        payload[base + 3] = op.rates[3].min(99);
        payload[base + 4] = op.levels[0].min(99);
        payload[base + 5] = op.levels[1].min(99);
        payload[base + 6] = op.levels[2].min(99);
        payload[base + 7] = op.levels[3].min(99);
        payload[base + 8] = op.kbd_break_point.min(99);
        payload[base + 9] = op.kbd_left_depth.min(99);
        payload[base + 10] = op.kbd_right_depth.min(99);
        payload[base + 11] = op.kbd_left_curve & 0x03;
        payload[base + 12] = op.kbd_right_curve & 0x03;
        payload[base + 13] = op.kbd_rate_scaling & 0x07;
        payload[base + 14] = op.amp_mod_sens & 0x03;
        payload[base + 15] = op.key_vel_sens & 0x07;
        payload[base + 16] = op.output_level.min(99);
        payload[base + 17] = op.osc_mode & 0x01;
        payload[base + 18] = op.freq_coarse & 0x1F;
        payload[base + 19] = op.freq_fine.min(99);
        payload[base + 20] = (op.detune.clamp(-7, 7) + 7) as u8;
    }
    payload[126..130].copy_from_slice(&patch.pitch_eg_rates.map(|v| v.min(99)));
    payload[130..134].copy_from_slice(&patch.pitch_eg_levels.map(|v| v.min(99)));
    payload[134] = patch.algorithm & 0x1F;
    payload[135] = patch.feedback & 0x07;
    payload[136] = u8::from(patch.osc_key_sync);
    payload[137] = patch.lfo_speed.min(99);
    payload[138] = patch.lfo_delay.min(99);
    payload[139] = patch.lfo_pmd.min(99);
    payload[140] = patch.lfo_amd.min(99);
    payload[141] = u8::from(patch.lfo_sync);
    payload[142] = (patch.lfo_wave as u8).min(5);
    payload[143] = patch.lfo_pms & 0x07;
    payload[144] = (patch.transpose.clamp(-24, 24) + 24) as u8;
    for i in 0..10 {
        payload[145 + i] = patch.name[i] & 0x7F;
    }

    let sum: u32 = payload.iter().map(|&b| b as u32).sum();
    let checksum = ((0u32.wrapping_sub(sum)) & 0x7F) as u8;
    out.extend_from_slice(&payload);
    out.push(checksum);
    out.push(0xF7);
    out
}

fn pack_128_byte_voice(patch: &Fm6ProPatch, buf: &mut [u8; 128]) {
    for rev in 0..6 {
        let op = &patch.ops[5 - rev];
        let base = rev * 17;
        buf[base] = op.rates[0].min(99);
        buf[base + 1] = op.rates[1].min(99);
        buf[base + 2] = op.rates[2].min(99);
        buf[base + 3] = op.rates[3].min(99);
        buf[base + 4] = op.levels[0].min(99);
        buf[base + 5] = op.levels[1].min(99);
        buf[base + 6] = op.levels[2].min(99);
        buf[base + 7] = op.levels[3].min(99);
        buf[base + 8] = op.kbd_break_point.min(99);
        buf[base + 9] = op.kbd_left_depth.min(99);
        buf[base + 10] = op.kbd_right_depth.min(99);
        buf[base + 11] = (op.kbd_left_curve & 0x03) | ((op.kbd_right_curve & 0x03) << 2);
        let det = (op.detune.clamp(-7, 7) + 7) as u8;
        buf[base + 12] = (op.kbd_rate_scaling & 0x07) | ((det & 0x0F) << 3);
        buf[base + 13] = (op.amp_mod_sens & 0x03) | ((op.key_vel_sens & 0x07) << 2);
        buf[base + 14] = op.output_level.min(99);
        buf[base + 15] = (op.osc_mode & 0x01) | ((op.freq_coarse & 0x1F) << 1);
        buf[base + 16] = op.freq_fine.min(99);
    }
    buf[102..106].copy_from_slice(&patch.pitch_eg_rates.map(|v| v.min(99)));
    buf[106..110].copy_from_slice(&patch.pitch_eg_levels.map(|v| v.min(99)));
    buf[110] = patch.algorithm & 0x1F;
    buf[111] = (patch.feedback & 0x07) | (u8::from(patch.osc_key_sync) << 3);
    buf[112] = patch.lfo_speed.min(99);
    buf[113] = patch.lfo_delay.min(99);
    buf[114] = patch.lfo_pmd.min(99);
    buf[115] = patch.lfo_amd.min(99);
    buf[116] = u8::from(patch.lfo_sync)
        | (((patch.lfo_wave as u8).min(5)) << 1)
        | ((patch.lfo_pms & 0x07) << 4);
    buf[117] = (patch.transpose.clamp(-24, 24) + 24) as u8;
    for i in 0..10 {
        buf[118 + i] = patch.name[i] & 0x7F;
    }
}

// ============================================================================
// Automatable Parameter Specifications (28 Parameters)
// ============================================================================

pub const FM6_PRO_PARAM_SPECS: [ParamSpec; FM6_PRO_PARAM_COUNT] = [
    ParamSpec::new(0,  "Algorithm",      "Core",      0.0,    31.0,  4.0,   "",    true),
    ParamSpec::new(1,  "Feedback",       "Core",      0.0,    7.0,   6.0,   "",    true),
    ParamSpec::new(2,  "DAC Mode",       "Output",    0.0,    1.0,   0.0,   "",    true),
    ParamSpec::new(3,  "Master Gain",    "Output",    0.0,    1.0,   0.78,  "",    false),
    ParamSpec::new(4,  "Brightness",     "Macro",    -1.0,    1.0,   0.0,   "",    false),
    ParamSpec::new(5,  "Env Attack",     "Macro",    -1.0,    1.0,   0.0,   "",    false),
    ParamSpec::new(6,  "Env Decay",      "Macro",    -1.0,    1.0,   0.0,   "",    false),
    ParamSpec::new(7,  "Env Release",    "Macro",    -1.0,    1.0,   0.0,   "",    false),
    ParamSpec::new(8,  "Velocity Depth", "Expr",      0.0,    1.0,   1.0,   "",    false),
    ParamSpec::new(9,  "Transpose",      "Pitch",   -24.0,    24.0,  0.0,   "st",  true),
    ParamSpec::new(10, "Fine Tune",      "Pitch",  -100.0,   100.0,  0.0,   "ct",  false),
    ParamSpec::new(11, "Pitch EG Depth", "Pitch",     0.0,    1.0,   1.0,   "",    false),
    ParamSpec::new(12, "Portamento",     "Pitch",     0.0,   500.0,  0.0,   "ms",  false),
    ParamSpec::new(13, "LFO Wave",       "LFO",       0.0,    5.0,   0.0,   "",    true),
    ParamSpec::new(14, "LFO Speed",      "LFO",       0.0,    99.0,  35.0,  "",    true),
    ParamSpec::new(15, "LFO Delay",      "LFO",       0.0,    99.0,  0.0,   "",    true),
    ParamSpec::new(16, "LFO PMD",        "LFO",       0.0,    99.0,  0.0,   "",    true),
    ParamSpec::new(17, "LFO AMD",        "LFO",       0.0,    99.0,  0.0,   "",    true),
    ParamSpec::new(18, "LFO PMS",        "LFO",       0.0,    7.0,   3.0,   "",    true),
    ParamSpec::new(19, "Op 1 Level",     "Operators", 0.0,    99.0,  99.0,  "",    true),
    ParamSpec::new(20, "Op 2 Level",     "Operators", 0.0,    99.0,  78.0,  "",    true),
    ParamSpec::new(21, "Op 3 Level",     "Operators", 0.0,    99.0,  99.0,  "",    true),
    ParamSpec::new(22, "Op 4 Level",     "Operators", 0.0,    99.0,  72.0,  "",    true),
    ParamSpec::new(23, "Op 5 Level",     "Operators", 0.0,    99.0,  99.0,  "",    true),
    ParamSpec::new(24, "Op 6 Level",     "Operators", 0.0,    99.0,  76.0,  "",    true),
    ParamSpec::new(25, "Chorus Mix",     "FX",        0.0,    1.0,   0.22,  "",    false),
    ParamSpec::new(26, "Chorus Rate",    "FX",        0.1,    5.0,   0.65,  "Hz",  false),
    ParamSpec::new(27, "Stereo Width",   "Output",    0.0,    1.0,   0.45,  "",    false),
];

// ============================================================================
// 64 Trademark-Clean Flagship Presets (`FM6_PRO_PRESETS`)
// ============================================================================

const fn name10(s: &[u8]) -> [u8; 10] {
    let mut out = [b' '; 10];
    let mut i = 0usize;
    while i < 10 && i < s.len() {
        out[i] = s[i];
        i += 1;
    }
    out
}

#[allow(clippy::too_many_arguments)]
const fn make_preset(
    name: &'static str,
    short: &'static [u8],
    category: &'static str,
    algorithm: u8,
    feedback: u8,
    ops: [Fm6ProOpPatch; 6],
    pitch_eg_rates: [u8; 4],
    pitch_eg_levels: [u8; 4],
    lfo_wave: Fm6ProLfoWave,
    lfo_speed: u8,
    lfo_delay: u8,
    lfo_pmd: u8,
    lfo_amd: u8,
    lfo_pms: u8,
    transpose: i8,
    dac_mode: Fm6ProDacMode,
    chorus_mix: f32,
    chorus_rate: f32,
    stereo_width: f32,
) -> Fm6ProPreset {
    Fm6ProPreset {
        name,
        category,
        patch: Fm6ProPatch {
            name: name10(short),
            ops,
            pitch_eg_rates,
            pitch_eg_levels,
            algorithm,
            feedback,
            osc_key_sync: true,
            lfo_speed,
            lfo_delay,
            lfo_pmd,
            lfo_amd,
            lfo_sync: false,
            lfo_wave,
            lfo_pms,
            transpose,
        },
        dac_mode,
        chorus_mix,
        chorus_rate,
        stereo_width,
    }
}

const FLAT_PEG_R: [u8; 4] = [99, 99, 99, 99];
const FLAT_PEG_L: [u8; 4] = [50, 50, 50, 50];

pub const FM6_PRO_PRESETS: [Fm6ProPreset; FM6_PRO_PRESET_COUNT] = [
    // ========================================================================
    // 1. Tine Electric Pianos (8 presets: 0..8)
    // ========================================================================
    make_preset(
        "Crystal Tine EP", b"CRYSTAL EP", "Electric Piano", 4, 6,
        [
            Fm6ProOpPatch::new([96, 25, 25, 67], [99, 75, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([95, 50, 35, 78], [99, 75, 0, 0], 58, 14, 0, 0, 6, 0),
            Fm6ProOpPatch::new([95, 20, 20, 50], [99, 95, 0, 0], 99, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([95, 29, 20, 50], [99, 95, 0, 0], 89, 1, 0, -1, 5, 0),
            Fm6ProOpPatch::new([96, 24, 24, 60], [99, 80, 0, 0], 95, 1, 0, -2, 2, 0),
            Fm6ProOpPatch::new([95, 48, 32, 74], [99, 70, 0, 0], 68, 14, 0, 2, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 34, 0, 4, 0, 2, 0,
        Fm6ProDacMode::Vintage12Bit, 0.28, 0.65, 0.55,
    ),
    make_preset(
        "Ballad Bell Tine", b"BALLAD EP ", "Electric Piano", 4, 5,
        [
            Fm6ProOpPatch::new([95, 22, 18, 56], [99, 82, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([96, 55, 38, 75], [99, 65, 0, 0], 62, 12, 0, 1, 6, 0),
            Fm6ProOpPatch::new([95, 18, 16, 48], [99, 92, 0, 0], 96, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([92, 28, 22, 52], [99, 88, 0, 0], 84, 1, 0, -2, 5, 0),
            Fm6ProOpPatch::new([96, 20, 18, 52], [99, 85, 0, 0], 92, 2, 0, -1, 2, 0),
            Fm6ProOpPatch::new([95, 62, 42, 78], [99, 60, 0, 0], 64, 14, 0, 1, 7, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 30, 0, 5, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.36, 0.55, 0.65,
    ),
    make_preset(
        "Warm Studio Tine", b"WARM TINE ", "Electric Piano", 4, 4,
        [
            Fm6ProOpPatch::new([94, 24, 20, 58], [99, 84, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([92, 42, 30, 68], [99, 68, 0, 0], 54, 7, 0, 0, 5, 0),
            Fm6ProOpPatch::new([94, 20, 18, 52], [99, 90, 0, 0], 95, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([90, 32, 24, 54], [99, 82, 0, 0], 78, 1, 0, -1, 4, 0),
            Fm6ProOpPatch::new([94, 22, 18, 54], [99, 80, 0, 0], 90, 1, 0, -2, 2, 0),
            Fm6ProOpPatch::new([92, 46, 32, 70], [99, 64, 0, 0], 52, 3, 0, 1, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 38, 0, 0, 18, 1, 0,
        Fm6ProDacMode::Vintage12Bit, 0.18, 0.72, 0.45,
    ),
    make_preset(
        "Tremolo Stage Keys", b"TREM KEYS ", "Electric Piano", 4, 4,
        [
            Fm6ProOpPatch::new([95, 22, 19, 55], [99, 86, 0, 0], 99, 1, 0, 0, 2, 2),
            Fm6ProOpPatch::new([93, 44, 30, 66], [99, 70, 0, 0], 60, 7, 0, 1, 5, 0),
            Fm6ProOpPatch::new([95, 20, 18, 50], [99, 90, 0, 0], 94, 1, 0, 2, 2, 2),
            Fm6ProOpPatch::new([91, 30, 22, 52], [99, 84, 0, 0], 82, 1, 0, -2, 5, 0),
            Fm6ProOpPatch::new([94, 22, 18, 52], [99, 80, 0, 0], 88, 1, 0, -1, 2, 2),
            Fm6ProOpPatch::new([94, 52, 34, 72], [99, 66, 0, 0], 60, 14, 0, 2, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 46, 0, 0, 42, 1, 0,
        Fm6ProDacMode::Vintage12Bit, 0.22, 0.80, 0.50,
    ),
    make_preset(
        "Barking Funk Keys", b"FUNK KEYS ", "Electric Piano", 6, 6,
        [
            Fm6ProOpPatch::new([98, 28, 24, 62], [99, 80, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([98, 52, 38, 72], [99, 72, 0, 0], 78, 2, 0, 1, 6, 0),
            Fm6ProOpPatch::new([97, 26, 22, 58], [99, 84, 0, 0], 96, 1, 0, -1, 2, 0),
            Fm6ProOpPatch::new([96, 48, 34, 70], [99, 76, 0, 0], 72, 3, 0, 0, 6, 0),
            Fm6ProOpPatch::new([98, 56, 36, 74], [99, 68, 0, 0], 64, 11, 0, 1, 7, 0),
            Fm6ProOpPatch::new([98, 66, 44, 80], [99, 60, 0, 0], 62, 1, 0, -1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 32, 0, 2, 0, 1, 0,
        Fm6ProDacMode::Vintage12Bit, 0.14, 0.60, 0.40,
    ),
    make_preset(
        "Glassy Choir Tine", b"GLASS EP  ", "Electric Piano", 4, 5,
        [
            Fm6ProOpPatch::new([94, 18, 14, 45], [99, 88, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([96, 58, 38, 74], [99, 68, 0, 0], 66, 15, 0, 2, 6, 0),
            Fm6ProOpPatch::new([88, 16, 14, 42], [99, 92, 0, 0], 92, 2, 0, 3, 2, 0),
            Fm6ProOpPatch::new([86, 26, 20, 48], [99, 86, 0, 0], 74, 2, 0, -3, 4, 0),
            Fm6ProOpPatch::new([94, 20, 16, 46], [99, 84, 0, 0], 90, 1, 0, -2, 2, 0),
            Fm6ProOpPatch::new([95, 50, 34, 70], [99, 66, 0, 0], 62, 9, 0, 2, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 28, 12, 6, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.42, 0.50, 0.72,
    ),
    make_preset(
        "Reed Piano 84", b"REED EP84 ", "Electric Piano", 0, 6,
        [
            Fm6ProOpPatch::new([97, 30, 24, 64], [99, 82, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([96, 52, 34, 72], [99, 72, 0, 0], 74, 2, 0, 0, 6, 0),
            Fm6ProOpPatch::new([96, 26, 22, 60], [99, 86, 0, 0], 95, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([94, 44, 30, 68], [99, 78, 0, 0], 72, 1, 0, -1, 5, 0),
            Fm6ProOpPatch::new([96, 54, 38, 74], [99, 68, 0, 0], 62, 4, 0, 1, 6, 0),
            Fm6ProOpPatch::new([96, 62, 44, 78], [99, 60, 0, 0], 58, 7, 0, -1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 42, 0, 0, 24, 1, 0,
        Fm6ProDacMode::Vintage12Bit, 0.16, 0.70, 0.42,
    ),
    make_preset(
        "Dyno Tine Grand", b"DYNO TINE ", "Electric Piano", 4, 7,
        [
            Fm6ProOpPatch::new([98, 22, 18, 56], [99, 85, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([98, 58, 42, 78], [99, 66, 0, 0], 68, 14, 0, 1, 7, 0),
            Fm6ProOpPatch::new([96, 19, 16, 50], [99, 92, 0, 0], 97, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([94, 30, 22, 54], [99, 86, 0, 0], 86, 1, 0, -2, 5, 0),
            Fm6ProOpPatch::new([97, 24, 18, 56], [99, 82, 0, 0], 92, 1, 0, -1, 2, 0),
            Fm6ProOpPatch::new([98, 60, 40, 80], [99, 64, 0, 0], 72, 13, 0, 2, 7, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 32, 0, 4, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.30, 0.62, 0.60,
    ),

    // ========================================================================
    // 2. Solid & Slap FM Basses (10 presets: 8..18)
    // ========================================================================
    make_preset(
        "Solid House Bass", b"SOLID BASS", "FM Bass", 15, 7,
        [
            Fm6ProOpPatch::new([99, 50, 32, 72], [99, 82, 65, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([99, 68, 45, 76], [99, 55, 18, 0], 82, 1, 0, 0, 5, 0),
            Fm6ProOpPatch::new([99, 62, 40, 74], [99, 60, 24, 0], 76, 2, 0, 1, 4, 0),
            Fm6ProOpPatch::new([99, 72, 52, 80], [99, 48, 0, 0], 68, 2, 0, -1, 5, 0),
            Fm6ProOpPatch::new([99, 64, 42, 76], [99, 58, 20, 0], 74, 1, 0, 2, 4, 0),
            Fm6ProOpPatch::new([99, 75, 54, 82], [99, 44, 0, 0], 72, 4, 0, -2, 6, 0),
        ],
        [99, 85, 99, 99], [54, 50, 50, 50], Fm6ProLfoWave::Triangle, 30, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Vintage12Bit, 0.0, 0.50, 0.12,
    ),
    make_preset(
        "Lately Funk Bass", b"LATELY BS ", "FM Bass", 0, 7,
        [
            Fm6ProOpPatch::new([99, 46, 30, 72], [99, 86, 70, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([99, 66, 44, 78], [99, 62, 22, 0], 84, 1, 0, 0, 5, 0),
            Fm6ProOpPatch::new([99, 44, 28, 70], [99, 84, 66, 0], 94, 1, 0, 1, 1, 0),
            Fm6ProOpPatch::new([99, 60, 40, 76], [99, 64, 26, 0], 78, 2, 0, -1, 5, 0),
            Fm6ProOpPatch::new([99, 70, 50, 80], [99, 50, 10, 0], 74, 3, 0, 1, 6, 0),
            Fm6ProOpPatch::new([99, 74, 54, 82], [99, 46, 0, 0], 70, 1, 0, -1, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 30, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Vintage12Bit, 0.0, 0.50, 0.15,
    ),
    make_preset(
        "Thumb Slap Bass", b"SLAP BASS ", "FM Bass", 15, 7,
        [
            Fm6ProOpPatch::new([99, 48, 32, 74], [99, 80, 55, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 76, 54, 82], [99, 42, 0, 0], 86, 1, 0, 0, 6, 0),
            Fm6ProOpPatch::new([99, 68, 48, 78], [99, 50, 12, 0], 78, 3, 0, 1, 6, 0),
            Fm6ProOpPatch::new([99, 82, 60, 86], [99, 36, 0, 0], 76, 7, 0, -1, 7, 0),
            Fm6ProOpPatch::new([99, 70, 52, 80], [99, 48, 8, 0], 72, 2, 0, 2, 5, 0),
            Fm6ProOpPatch::new([99, 80, 58, 84], [99, 40, 0, 0], 74, 5, 0, -2, 7, 0),
        ],
        [99, 88, 99, 99], [56, 50, 50, 50], Fm6ProLfoWave::Triangle, 32, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Vintage12Bit, 0.0, 0.50, 0.15,
    ),
    make_preset(
        "Pop Wire Slap", b"WIRE SLAP ", "FM Bass", 16, 7,
        [
            Fm6ProOpPatch::new([99, 44, 30, 74], [99, 84, 52, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 74, 52, 82], [99, 46, 0, 0], 88, 2, 0, 0, 6, 0),
            Fm6ProOpPatch::new([99, 66, 44, 76], [99, 56, 16, 0], 74, 1, 0, 1, 5, 0),
            Fm6ProOpPatch::new([99, 80, 58, 84], [99, 38, 0, 0], 72, 9, 0, -1, 7, 0),
            Fm6ProOpPatch::new([99, 72, 50, 80], [99, 44, 6, 0], 70, 4, 0, 2, 6, 0),
            Fm6ProOpPatch::new([99, 78, 56, 84], [99, 38, 0, 0], 68, 6, 0, -2, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 32, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Vintage12Bit, 0.08, 0.60, 0.18,
    ),
    make_preset(
        "Sub Octave Growl", b"SUB GROWL ", "FM Bass", 2, 7,
        [
            Fm6ProOpPatch::new([99, 40, 24, 68], [99, 90, 80, 0], 99, 0, 0, 0, 1, 0),
            Fm6ProOpPatch::new([99, 56, 36, 74], [99, 74, 48, 0], 76, 1, 0, 0, 4, 0),
            Fm6ProOpPatch::new([99, 64, 42, 76], [99, 64, 30, 0], 70, 2, 0, 1, 5, 0),
            Fm6ProOpPatch::new([99, 42, 26, 68], [99, 86, 74, 0], 92, 1, 0, -1, 1, 0),
            Fm6ProOpPatch::new([99, 58, 38, 74], [99, 72, 42, 0], 78, 1, 0, 2, 5, 0),
            Fm6ProOpPatch::new([99, 68, 46, 78], [99, 58, 22, 0], 76, 3, 0, -2, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 26, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Studio24Bit, 0.0, 0.50, 0.10,
    ),
    make_preset(
        "Rubber Synth Bass", b"RUBBER BS ", "FM Bass", 6, 6,
        [
            Fm6ProOpPatch::new([98, 44, 30, 72], [99, 84, 68, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([98, 62, 42, 76], [99, 66, 26, 0], 82, 1, 0, 1, 5, 0),
            Fm6ProOpPatch::new([98, 42, 28, 70], [99, 86, 70, 0], 95, 1, 0, -1, 1, 0),
            Fm6ProOpPatch::new([98, 58, 38, 74], [99, 70, 32, 0], 76, 2, 0, 0, 5, 0),
            Fm6ProOpPatch::new([98, 66, 46, 78], [99, 56, 16, 0], 74, 1, 0, 2, 5, 0),
            Fm6ProOpPatch::new([98, 72, 50, 80], [99, 48, 0, 0], 70, 3, 0, -2, 6, 0),
        ],
        [99, 76, 99, 99], [55, 50, 50, 50], Fm6ProLfoWave::Triangle, 30, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Vintage12Bit, 0.0, 0.50, 0.15,
    ),
    make_preset(
        "Metallic Acid Bass", b"ACID FM BS", "FM Bass", 17, 7,
        [
            Fm6ProOpPatch::new([99, 46, 30, 74], [99, 84, 60, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([99, 68, 48, 78], [99, 56, 18, 0], 84, 1, 0, 1, 5, 0),
            Fm6ProOpPatch::new([99, 64, 44, 76], [99, 60, 22, 0], 82, 3, 0, -1, 6, 0),
            Fm6ProOpPatch::new([99, 72, 52, 80], [99, 50, 12, 0], 76, 2, 0, 2, 5, 0),
            Fm6ProOpPatch::new([99, 74, 54, 82], [99, 46, 8, 0], 72, 5, 0, -2, 6, 0),
            Fm6ProOpPatch::new([99, 78, 56, 84], [99, 40, 0, 0], 68, 7, 0, 0, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::SawDown, 38, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Vintage12Bit, 0.0, 0.50, 0.14,
    ),
    make_preset(
        "Fretless Singing Bass", b"FRETLESS  ", "FM Bass", 4, 5,
        [
            Fm6ProOpPatch::new([90, 32, 22, 62], [99, 88, 70, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([88, 50, 34, 70], [99, 72, 36, 0], 70, 1, 0, 1, 5, 0),
            Fm6ProOpPatch::new([88, 30, 20, 60], [99, 86, 68, 0], 92, 1, 0, -1, 2, 0),
            Fm6ProOpPatch::new([86, 48, 32, 68], [99, 68, 30, 0], 66, 2, 0, 2, 4, 0),
            Fm6ProOpPatch::new([90, 34, 24, 64], [99, 82, 60, 0], 86, 2, 0, -2, 2, 0),
            Fm6ProOpPatch::new([90, 56, 38, 72], [99, 60, 22, 0], 62, 3, 0, 1, 5, 0),
        ],
        [94, 72, 99, 99], [48, 50, 50, 50], Fm6ProLfoWave::Sine, 36, 28, 10, 0, 2, -12,
        Fm6ProDacMode::Studio24Bit, 0.16, 0.55, 0.30,
    ),
    make_preset(
        "Punchy Synth Pluck Bass", b"PLUCK BS  ", "FM Bass", 1, 6,
        [
            Fm6ProOpPatch::new([99, 54, 38, 76], [99, 74, 30, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 70, 50, 80], [99, 52, 8, 0], 86, 1, 0, 0, 6, 0),
            Fm6ProOpPatch::new([99, 52, 36, 74], [99, 76, 34, 0], 94, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([99, 66, 46, 78], [99, 58, 14, 0], 78, 2, 0, -1, 5, 0),
            Fm6ProOpPatch::new([99, 74, 54, 82], [99, 46, 0, 0], 70, 4, 0, 1, 6, 0),
            Fm6ProOpPatch::new([99, 78, 58, 84], [99, 40, 0, 0], 64, 2, 0, -1, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 30, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Vintage12Bit, 0.0, 0.50, 0.15,
    ),
    make_preset(
        "Deep Donk Bass", b"DONK BASS ", "FM Bass", 11, 7,
        [
            Fm6ProOpPatch::new([99, 52, 36, 74], [99, 76, 40, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 72, 52, 80], [99, 48, 0, 0], 88, 2, 0, 0, 6, 0),
            Fm6ProOpPatch::new([99, 50, 34, 72], [99, 80, 44, 0], 94, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([99, 70, 50, 80], [99, 52, 6, 0], 82, 3, 0, -1, 6, 0),
            Fm6ProOpPatch::new([99, 76, 56, 84], [99, 42, 0, 0], 76, 2, 0, 2, 6, 0),
            Fm6ProOpPatch::new([99, 80, 58, 84], [99, 38, 0, 0], 72, 1, 0, -2, 5, 0),
        ],
        [99, 84, 99, 99], [56, 50, 50, 50], Fm6ProLfoWave::Triangle, 30, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Vintage12Bit, 0.0, 0.50, 0.16,
    ),

    // ========================================================================
    // 3. Punchy FM Brass (8 presets: 18..26)
    // ========================================================================
    make_preset(
        "Heroic Synth Brass", b"HERO BRASS", "FM Brass", 21, 7,
        [
            Fm6ProOpPatch::new([74, 48, 30, 66], [99, 90, 86, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([68, 52, 34, 68], [99, 84, 74, 0], 84, 1, 0, 1, 5, 0),
            Fm6ProOpPatch::new([76, 46, 30, 64], [99, 92, 86, 0], 95, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([74, 46, 30, 64], [99, 92, 86, 0], 95, 1, 0, -2, 2, 0),
            Fm6ProOpPatch::new([72, 48, 30, 66], [99, 90, 84, 0], 92, 2, 0, 3, 2, 0),
            Fm6ProOpPatch::new([64, 54, 36, 70], [99, 82, 72, 0], 86, 1, 0, 0, 6, 0),
        ],
        [84, 68, 99, 99], [48, 50, 50, 50], Fm6ProLfoWave::Sine, 38, 22, 8, 0, 2, 0,
        Fm6ProDacMode::Vintage12Bit, 0.24, 0.65, 0.58,
    ),
    make_preset(
        "Stab Section Brass", b"STAB BRASS", "FM Brass", 1, 7,
        [
            Fm6ProOpPatch::new([90, 54, 36, 70], [99, 86, 76, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([84, 58, 38, 72], [99, 80, 66, 0], 88, 1, 0, 0, 6, 0),
            Fm6ProOpPatch::new([88, 52, 34, 68], [99, 88, 78, 0], 96, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([80, 56, 36, 70], [99, 82, 70, 0], 82, 1, 0, -2, 5, 0),
            Fm6ProOpPatch::new([78, 60, 40, 72], [99, 76, 62, 0], 74, 2, 0, 1, 5, 0),
            Fm6ProOpPatch::new([76, 64, 42, 74], [99, 70, 54, 0], 70, 1, 0, -1, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 36, 18, 6, 0, 2, 0,
        Fm6ProDacMode::Vintage12Bit, 0.20, 0.72, 0.52,
    ),
    make_preset(
        "Warm French Horns", b"FR HORN FM", "FM Brass", 18, 6,
        [
            Fm6ProOpPatch::new([62, 40, 26, 54], [99, 92, 88, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([58, 44, 28, 56], [99, 84, 76, 0], 78, 1, 0, 1, 5, 0),
            Fm6ProOpPatch::new([56, 48, 32, 60], [99, 78, 68, 0], 68, 2, 0, -1, 4, 0),
            Fm6ProOpPatch::new([60, 40, 26, 54], [99, 90, 86, 0], 94, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([60, 42, 28, 56], [99, 88, 84, 0], 92, 1, 0, -2, 2, 0),
            Fm6ProOpPatch::new([54, 46, 30, 58], [99, 80, 72, 0], 76, 1, 0, 0, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 32, 34, 7, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.30, 0.52, 0.62,
    ),
    make_preset(
        "Bright Trumpet Fanfare", b"TRUMPET FM", "FM Brass", 21, 7,
        [
            Fm6ProOpPatch::new([82, 50, 32, 68], [99, 90, 84, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([78, 54, 34, 70], [99, 84, 76, 0], 86, 1, 0, 0, 6, 0),
            Fm6ProOpPatch::new([80, 48, 30, 66], [99, 90, 84, 0], 92, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([80, 48, 30, 66], [99, 88, 82, 0], 90, 2, 0, -1, 2, 0),
            Fm6ProOpPatch::new([78, 50, 32, 68], [99, 86, 80, 0], 88, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([74, 56, 36, 72], [99, 82, 74, 0], 88, 1, 0, 0, 6, 0),
        ],
        [86, 70, 99, 99], [48, 50, 50, 50], Fm6ProLfoWave::Sine, 40, 24, 10, 0, 2, 0,
        Fm6ProDacMode::Vintage12Bit, 0.16, 0.68, 0.45,
    ),
    make_preset(
        "Analog Poly Brass", b"POLY BRASS", "FM Brass", 4, 7,
        [
            Fm6ProOpPatch::new([70, 44, 28, 60], [99, 90, 86, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([62, 48, 32, 64], [99, 82, 72, 0], 82, 1, 0, 1, 5, 0),
            Fm6ProOpPatch::new([68, 44, 28, 60], [99, 90, 86, 0], 96, 1, 0, 3, 2, 0),
            Fm6ProOpPatch::new([60, 48, 32, 64], [99, 82, 72, 0], 82, 1, 0, 2, 5, 0),
            Fm6ProOpPatch::new([68, 44, 28, 60], [99, 90, 86, 0], 96, 1, 0, -3, 2, 0),
            Fm6ProOpPatch::new([60, 48, 32, 64], [99, 84, 74, 0], 84, 1, 0, -2, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 34, 20, 6, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.32, 0.60, 0.65,
    ),
    make_preset(
        "Funk Horn Swell", b"FUNK HORN ", "FM Brass", 19, 7,
        [
            Fm6ProOpPatch::new([76, 48, 32, 68], [99, 88, 82, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([76, 48, 32, 68], [99, 88, 82, 0], 95, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([70, 54, 36, 72], [99, 84, 72, 0], 86, 1, 0, 0, 6, 0),
            Fm6ProOpPatch::new([74, 46, 30, 66], [99, 90, 84, 0], 94, 1, 0, -2, 2, 0),
            Fm6ProOpPatch::new([68, 52, 34, 70], [99, 80, 68, 0], 78, 2, 0, 1, 5, 0),
            Fm6ProOpPatch::new([72, 56, 38, 72], [99, 78, 66, 0], 76, 1, 0, -1, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 36, 18, 6, 0, 2, 0,
        Fm6ProDacMode::Vintage12Bit, 0.18, 0.70, 0.48,
    ),
    make_preset(
        "Mellow Flugel Brass", b"FLUGEL FM ", "FM Brass", 4, 5,
        [
            Fm6ProOpPatch::new([68, 42, 28, 58], [99, 90, 84, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([62, 46, 30, 62], [99, 78, 68, 0], 74, 1, 0, 1, 5, 0),
            Fm6ProOpPatch::new([66, 40, 26, 56], [99, 88, 82, 0], 94, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([60, 44, 28, 60], [99, 76, 66, 0], 72, 1, 0, -2, 4, 0),
            Fm6ProOpPatch::new([66, 42, 28, 58], [99, 86, 80, 0], 90, 1, 0, -1, 2, 0),
            Fm6ProOpPatch::new([62, 48, 32, 64], [99, 74, 62, 0], 70, 2, 0, 1, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 34, 30, 8, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.26, 0.50, 0.56,
    ),
    make_preset(
        "Power Fifth Brass", b"FIFTH BRS ", "FM Brass", 21, 7,
        [
            Fm6ProOpPatch::new([82, 48, 30, 66], [99, 90, 86, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([76, 52, 34, 68], [99, 84, 74, 0], 86, 1, 0, 0, 6, 0),
            Fm6ProOpPatch::new([80, 48, 30, 66], [99, 88, 84, 0], 94, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([80, 48, 30, 66], [99, 86, 82, 0], 90, 3, 0, -2, 2, 0),
            Fm6ProOpPatch::new([78, 50, 32, 68], [99, 88, 84, 0], 92, 2, 0, 1, 2, 0),
            Fm6ProOpPatch::new([74, 54, 36, 70], [99, 82, 72, 0], 84, 1, 0, 0, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 36, 20, 6, 0, 2, 0,
        Fm6ProDacMode::Vintage12Bit, 0.24, 0.65, 0.58,
    ),

    // ========================================================================
    // 4. Tubular Bells & Glass Chimes (8 presets: 26..34)
    // ========================================================================
    make_preset(
        "Cathedral Tubular Bell", b"TUBULAR BL", "Bells & Chimes", 4, 5,
        [
            Fm6ProOpPatch::new([99, 28, 18, 34], [99, 76, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 34, 24, 42], [99, 72, 0, 0], 86, 3, 50, 0, 5, 0),
            Fm6ProOpPatch::new([99, 26, 16, 32], [99, 78, 0, 0], 94, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([99, 36, 26, 44], [99, 68, 0, 0], 82, 2, 76, -2, 5, 0),
            Fm6ProOpPatch::new([99, 32, 20, 38], [99, 72, 0, 0], 88, 2, 0, -1, 2, 0),
            Fm6ProOpPatch::new([99, 44, 30, 48], [99, 64, 0, 0], 78, 5, 40, 1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 28, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Studio24Bit, 0.34, 0.45, 0.68,
    ),
    make_preset(
        "Glass Wind Chimes", b"GLASS CHM ", "Bells & Chimes", 4, 4,
        [
            Fm6ProOpPatch::new([99, 32, 20, 36], [99, 74, 0, 0], 99, 2, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 42, 28, 46], [99, 66, 0, 0], 76, 7, 14, 1, 5, 0),
            Fm6ProOpPatch::new([99, 30, 18, 34], [99, 76, 0, 0], 94, 3, 0, 2, 2, 0),
            Fm6ProOpPatch::new([99, 46, 32, 50], [99, 62, 0, 0], 72, 9, 42, -2, 5, 0),
            Fm6ProOpPatch::new([99, 34, 22, 38], [99, 70, 0, 0], 90, 4, 0, -2, 2, 0),
            Fm6ProOpPatch::new([99, 50, 36, 54], [99, 58, 0, 0], 68, 11, 25, 2, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 30, 0, 4, 0, 1, 0,
        Fm6ProDacMode::Studio24Bit, 0.40, 0.55, 0.75,
    ),
    make_preset(
        "Celesta Music Box", b"CELESTA FM", "Bells & Chimes", 4, 3,
        [
            Fm6ProOpPatch::new([99, 38, 24, 44], [99, 72, 0, 0], 99, 2, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 56, 38, 60], [99, 58, 0, 0], 68, 8, 0, 0, 5, 0),
            Fm6ProOpPatch::new([99, 34, 22, 40], [99, 74, 0, 0], 92, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([99, 50, 34, 56], [99, 62, 0, 0], 64, 4, 0, -1, 5, 0),
            Fm6ProOpPatch::new([99, 40, 26, 46], [99, 68, 0, 0], 86, 4, 0, -1, 2, 0),
            Fm6ProOpPatch::new([99, 60, 42, 64], [99, 54, 0, 0], 60, 14, 0, 1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 28, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Vintage12Bit, 0.24, 0.60, 0.55,
    ),
    make_preset(
        "Frozen Crystal Bell", b"FROZEN BL ", "Bells & Chimes", 6, 5,
        [
            Fm6ProOpPatch::new([99, 26, 16, 30], [99, 80, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 36, 24, 40], [99, 70, 0, 0], 80, 3, 41, 1, 5, 0),
            Fm6ProOpPatch::new([99, 24, 14, 28], [99, 82, 0, 0], 96, 2, 0, 2, 2, 0),
            Fm6ProOpPatch::new([99, 40, 28, 44], [99, 66, 0, 0], 76, 5, 65, -2, 5, 0),
            Fm6ProOpPatch::new([99, 44, 30, 48], [99, 62, 0, 0], 70, 7, 12, 1, 6, 0),
            Fm6ProOpPatch::new([99, 52, 36, 56], [99, 56, 0, 0], 66, 11, 0, -1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 24, 16, 6, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.44, 0.48, 0.78,
    ),
    make_preset(
        "Bronze Temple Gong", b"TEMPLE GNG", "Bells & Chimes", 15, 7,
        [
            Fm6ProOpPatch::new([96, 18, 12, 24], [99, 82, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([98, 24, 16, 30], [99, 76, 0, 0], 84, 1, 41, 1, 5, 0),
            Fm6ProOpPatch::new([98, 28, 18, 34], [99, 72, 0, 0], 80, 2, 73, -2, 5, 0),
            Fm6ProOpPatch::new([99, 34, 22, 38], [99, 68, 0, 0], 76, 3, 19, 2, 6, 0),
            Fm6ProOpPatch::new([98, 26, 18, 32], [99, 74, 0, 0], 78, 4, 62, -1, 5, 0),
            Fm6ProOpPatch::new([99, 38, 26, 42], [99, 64, 0, 0], 78, 5, 87, 2, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 20, 0, 0, 0, 0, -12,
        Fm6ProDacMode::Vintage12Bit, 0.30, 0.40, 0.66,
    ),
    make_preset(
        "Glockenspiel Spark", b"GLOCK FM  ", "Bells & Chimes", 4, 4,
        [
            Fm6ProOpPatch::new([99, 40, 28, 48], [99, 72, 0, 0], 99, 2, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 54, 38, 58], [99, 60, 0, 0], 76, 5, 42, 0, 6, 0),
            Fm6ProOpPatch::new([99, 38, 26, 46], [99, 74, 0, 0], 94, 4, 0, 1, 2, 0),
            Fm6ProOpPatch::new([99, 58, 40, 62], [99, 56, 0, 0], 72, 11, 30, -1, 6, 0),
            Fm6ProOpPatch::new([99, 44, 30, 52], [99, 68, 0, 0], 88, 2, 0, -1, 2, 0),
            Fm6ProOpPatch::new([99, 64, 46, 68], [99, 52, 0, 0], 68, 15, 0, 1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 28, 0, 0, 0, 0, 12,
        Fm6ProDacMode::Studio24Bit, 0.22, 0.55, 0.52,
    ),
    make_preset(
        "Silver Carillon", b"CARILLON  ", "Bells & Chimes", 4, 6,
        [
            Fm6ProOpPatch::new([99, 30, 18, 36], [99, 78, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 38, 26, 44], [99, 70, 0, 0], 82, 2, 41, 1, 5, 0),
            Fm6ProOpPatch::new([99, 28, 16, 34], [99, 80, 0, 0], 95, 2, 0, 2, 2, 0),
            Fm6ProOpPatch::new([99, 42, 28, 48], [99, 66, 0, 0], 78, 3, 50, -2, 5, 0),
            Fm6ProOpPatch::new([99, 32, 20, 38], [99, 74, 0, 0], 90, 3, 0, -1, 2, 0),
            Fm6ProOpPatch::new([99, 48, 34, 52], [99, 60, 0, 0], 74, 7, 20, 2, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 26, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Vintage12Bit, 0.30, 0.50, 0.64,
    ),
    make_preset(
        "Ice Drop Plink", b"ICE PLINK ", "Bells & Chimes", 21, 5,
        [
            Fm6ProOpPatch::new([99, 44, 30, 52], [99, 70, 0, 0], 99, 2, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 62, 44, 66], [99, 54, 0, 0], 74, 7, 0, 0, 6, 0),
            Fm6ProOpPatch::new([99, 42, 28, 50], [99, 72, 0, 0], 92, 4, 0, 2, 2, 0),
            Fm6ProOpPatch::new([99, 46, 32, 54], [99, 68, 0, 0], 88, 3, 0, -2, 2, 0),
            Fm6ProOpPatch::new([99, 48, 34, 56], [99, 66, 0, 0], 84, 6, 0, 1, 2, 0),
            Fm6ProOpPatch::new([99, 66, 48, 70], [99, 50, 0, 0], 70, 11, 15, 0, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 32, 0, 4, 0, 1, 0,
        Fm6ProDacMode::Studio24Bit, 0.36, 0.62, 0.70,
    ),

    // ========================================================================
    // 5. Marimba / Vibes / Koto / Harp Plucks (8 presets: 34..42)
    // ========================================================================
    make_preset(
        "Rosewood Marimba", b"MARIMBA FM", "Plucks & Mallets", 4, 3,
        [
            Fm6ProOpPatch::new([99, 46, 32, 56], [99, 68, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 68, 50, 74], [99, 48, 0, 0], 72, 4, 0, 0, 6, 0),
            Fm6ProOpPatch::new([99, 44, 30, 54], [99, 70, 0, 0], 94, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([99, 72, 54, 78], [99, 44, 0, 0], 68, 10, 0, -1, 6, 0),
            Fm6ProOpPatch::new([99, 52, 36, 62], [99, 62, 0, 0], 82, 4, 0, -1, 3, 0),
            Fm6ProOpPatch::new([99, 78, 60, 82], [99, 40, 0, 0], 62, 1, 0, 1, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 30, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Vintage12Bit, 0.14, 0.55, 0.42,
    ),
    make_preset(
        "Jazz Vibraphone", b"JAZZ VIBES", "Plucks & Mallets", 4, 4,
        [
            Fm6ProOpPatch::new([99, 32, 20, 44], [99, 78, 0, 0], 99, 1, 0, 0, 2, 2),
            Fm6ProOpPatch::new([99, 56, 38, 64], [99, 58, 0, 0], 68, 4, 0, 0, 5, 0),
            Fm6ProOpPatch::new([99, 30, 18, 42], [99, 80, 0, 0], 94, 1, 0, 1, 2, 2),
            Fm6ProOpPatch::new([99, 62, 44, 68], [99, 54, 0, 0], 64, 10, 0, -1, 6, 0),
            Fm6ProOpPatch::new([99, 34, 22, 46], [99, 74, 0, 0], 86, 1, 0, -1, 2, 2),
            Fm6ProOpPatch::new([99, 64, 46, 70], [99, 52, 0, 0], 60, 7, 0, 1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 44, 10, 0, 36, 1, 0,
        Fm6ProDacMode::Studio24Bit, 0.24, 0.50, 0.58,
    ),
    make_preset(
        "Silk Koto Pluck", b"SILK KOTO ", "Plucks & Mallets", 0, 6,
        [
            Fm6ProOpPatch::new([99, 44, 30, 54], [99, 72, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 58, 40, 64], [99, 60, 0, 0], 82, 2, 0, 0, 6, 0),
            Fm6ProOpPatch::new([99, 42, 28, 52], [99, 74, 0, 0], 94, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([99, 54, 36, 62], [99, 64, 0, 0], 78, 3, 0, -2, 5, 0),
            Fm6ProOpPatch::new([99, 62, 44, 68], [99, 56, 0, 0], 72, 1, 0, 1, 6, 0),
            Fm6ProOpPatch::new([99, 68, 48, 72], [99, 50, 0, 0], 70, 5, 0, -1, 6, 0),
        ],
        [99, 82, 99, 99], [52, 50, 50, 50], Fm6ProLfoWave::Sine, 32, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Vintage12Bit, 0.18, 0.58, 0.48,
    ),
    make_preset(
        "Concert Pedal Harp", b"CONCRT HRP", "Plucks & Mallets", 4, 4,
        [
            Fm6ProOpPatch::new([97, 34, 22, 42], [99, 76, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([98, 52, 36, 58], [99, 62, 0, 0], 74, 2, 0, 1, 5, 0),
            Fm6ProOpPatch::new([97, 32, 20, 40], [99, 78, 0, 0], 94, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([98, 56, 40, 62], [99, 58, 0, 0], 70, 3, 0, -2, 5, 0),
            Fm6ProOpPatch::new([97, 36, 24, 44], [99, 74, 0, 0], 88, 2, 0, -1, 2, 0),
            Fm6ProOpPatch::new([98, 60, 44, 66], [99, 54, 0, 0], 66, 5, 0, 1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 28, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Studio24Bit, 0.30, 0.52, 0.64,
    ),
    make_preset(
        "Thumb Kalimba", b"KALIMBA FM", "Plucks & Mallets", 4, 5,
        [
            Fm6ProOpPatch::new([99, 46, 32, 56], [99, 70, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 64, 46, 70], [99, 52, 0, 0], 76, 3, 20, 0, 6, 0),
            Fm6ProOpPatch::new([99, 44, 30, 54], [99, 72, 0, 0], 92, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([99, 70, 52, 76], [99, 46, 0, 0], 72, 6, 40, -1, 6, 0),
            Fm6ProOpPatch::new([99, 50, 36, 60], [99, 64, 0, 0], 84, 2, 0, -1, 2, 0),
            Fm6ProOpPatch::new([99, 76, 58, 80], [99, 40, 0, 0], 66, 11, 0, 1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 30, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Vintage12Bit, 0.16, 0.60, 0.46,
    ),
    make_preset(
        "Nylon Acoustic Pluck", b"NYLON PLK ", "Plucks & Mallets", 6, 5,
        [
            Fm6ProOpPatch::new([98, 40, 26, 50], [99, 74, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([98, 56, 38, 62], [99, 60, 0, 0], 76, 1, 0, 0, 5, 0),
            Fm6ProOpPatch::new([98, 38, 24, 48], [99, 76, 0, 0], 94, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([98, 60, 42, 66], [99, 56, 0, 0], 72, 2, 0, -1, 5, 0),
            Fm6ProOpPatch::new([98, 64, 46, 70], [99, 52, 0, 0], 68, 3, 0, 1, 6, 0),
            Fm6ProOpPatch::new([98, 70, 52, 74], [99, 46, 0, 0], 64, 5, 0, -1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 32, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Studio24Bit, 0.20, 0.54, 0.52,
    ),
    make_preset(
        "Island Steel Drum", b"STEEL DRUM", "Plucks & Mallets", 4, 6,
        [
            Fm6ProOpPatch::new([99, 42, 28, 52], [99, 72, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 58, 40, 64], [99, 60, 0, 0], 78, 2, 0, 1, 6, 0),
            Fm6ProOpPatch::new([99, 40, 26, 50], [99, 74, 0, 0], 94, 2, 0, 2, 2, 0),
            Fm6ProOpPatch::new([99, 62, 44, 68], [99, 56, 0, 0], 74, 3, 2, -2, 6, 0),
            Fm6ProOpPatch::new([99, 44, 30, 54], [99, 70, 0, 0], 88, 1, 0, -1, 2, 0),
            Fm6ProOpPatch::new([99, 66, 48, 72], [99, 52, 0, 0], 72, 4, 5, 1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 30, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Vintage12Bit, 0.22, 0.62, 0.50,
    ),
    make_preset(
        "Bright Harpsichord", b"HARPSICHRD", "Plucks & Mallets", 1, 7,
        [
            Fm6ProOpPatch::new([99, 44, 30, 64], [99, 74, 0, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([99, 52, 36, 68], [99, 68, 0, 0], 86, 1, 0, 0, 3, 0),
            Fm6ProOpPatch::new([99, 42, 28, 62], [99, 76, 0, 0], 94, 2, 0, 1, 1, 0),
            Fm6ProOpPatch::new([99, 50, 34, 66], [99, 70, 0, 0], 82, 3, 0, -1, 3, 0),
            Fm6ProOpPatch::new([99, 58, 40, 70], [99, 62, 0, 0], 76, 4, 0, 1, 4, 0),
            Fm6ProOpPatch::new([99, 64, 46, 74], [99, 56, 0, 0], 72, 7, 0, -1, 4, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 30, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Vintage12Bit, 0.12, 0.60, 0.40,
    ),

    // ========================================================================
    // 6. Orchestral Strings & Warm Pads (8 presets: 42..50)
    // ========================================================================
    make_preset(
        "Ensemble Warm Strings", b"FM STRINGS", "Strings & Pads", 4, 6,
        [
            Fm6ProOpPatch::new([48, 36, 26, 44], [99, 94, 92, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([46, 38, 28, 46], [99, 86, 82, 0], 78, 1, 0, 1, 4, 0),
            Fm6ProOpPatch::new([44, 36, 26, 42], [99, 94, 92, 0], 96, 1, 0, 3, 2, 0),
            Fm6ProOpPatch::new([42, 38, 28, 44], [99, 86, 82, 0], 76, 1, 0, 2, 4, 0),
            Fm6ProOpPatch::new([46, 36, 26, 42], [99, 94, 92, 0], 96, 1, 0, -3, 2, 0),
            Fm6ProOpPatch::new([44, 38, 28, 44], [99, 86, 82, 0], 80, 1, 0, -2, 4, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 34, 24, 9, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.44, 0.55, 0.76,
    ),
    make_preset(
        "Chamber Cello Section", b"CELLO SECT", "Strings & Pads", 0, 6,
        [
            Fm6ProOpPatch::new([54, 38, 26, 48], [99, 94, 90, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([50, 42, 30, 50], [99, 84, 78, 0], 76, 1, 0, 1, 4, 0),
            Fm6ProOpPatch::new([52, 38, 26, 46], [99, 92, 88, 0], 95, 1, 0, -2, 2, 0),
            Fm6ProOpPatch::new([48, 42, 30, 48], [99, 82, 76, 0], 74, 1, 0, 2, 4, 0),
            Fm6ProOpPatch::new([46, 44, 32, 50], [99, 76, 68, 0], 68, 2, 0, -1, 4, 0),
            Fm6ProOpPatch::new([48, 46, 34, 52], [99, 72, 64, 0], 66, 1, 0, 1, 4, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 32, 26, 8, 0, 2, -12,
        Fm6ProDacMode::Studio24Bit, 0.36, 0.48, 0.66,
    ),
    make_preset(
        "Velvet Analog Pad", b"VELVET PAD", "Strings & Pads", 4, 5,
        [
            Fm6ProOpPatch::new([36, 28, 20, 34], [99, 95, 92, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([34, 30, 22, 36], [99, 84, 78, 0], 72, 1, 0, 2, 3, 0),
            Fm6ProOpPatch::new([34, 28, 20, 32], [99, 95, 92, 0], 96, 1, 0, 4, 1, 0),
            Fm6ProOpPatch::new([32, 30, 22, 34], [99, 82, 76, 0], 70, 2, 0, -3, 3, 0),
            Fm6ProOpPatch::new([36, 28, 20, 32], [99, 95, 92, 0], 96, 1, 0, -4, 1, 0),
            Fm6ProOpPatch::new([34, 30, 22, 34], [99, 84, 78, 0], 74, 1, 0, -2, 3, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 26, 28, 10, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.48, 0.42, 0.82,
    ),
    make_preset(
        "Glass Cathedral Pad", b"GLASS PAD ", "Strings & Pads", 20, 5,
        [
            Fm6ProOpPatch::new([40, 30, 22, 36], [99, 94, 90, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([38, 30, 22, 36], [99, 92, 88, 0], 94, 2, 0, 3, 1, 0),
            Fm6ProOpPatch::new([36, 34, 24, 38], [99, 82, 74, 0], 72, 3, 0, -2, 3, 0),
            Fm6ProOpPatch::new([38, 30, 22, 34], [99, 92, 88, 0], 94, 1, 0, -3, 1, 0),
            Fm6ProOpPatch::new([40, 32, 24, 36], [99, 90, 86, 0], 90, 4, 0, 2, 1, 0),
            Fm6ProOpPatch::new([36, 36, 26, 40], [99, 80, 72, 0], 68, 7, 0, 0, 4, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 24, 20, 8, 12, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.50, 0.38, 0.85,
    ),
    make_preset(
        "Angelic Choir Pad", b"ANGEL PAD ", "Strings & Pads", 4, 4,
        [
            Fm6ProOpPatch::new([42, 32, 24, 38], [99, 94, 90, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([40, 34, 26, 40], [99, 84, 78, 0], 70, 3, 0, 1, 3, 0),
            Fm6ProOpPatch::new([40, 32, 24, 36], [99, 94, 90, 0], 96, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([38, 34, 26, 38], [99, 82, 76, 0], 68, 2, 0, -2, 3, 0),
            Fm6ProOpPatch::new([42, 32, 24, 38], [99, 92, 88, 0], 92, 2, 0, -2, 2, 0),
            Fm6ProOpPatch::new([40, 36, 28, 40], [99, 80, 74, 0], 66, 5, 0, 2, 3, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 30, 24, 10, 0, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.46, 0.45, 0.80,
    ),
    make_preset(
        "Tape Solina Sweep", b"TAPE SWEEP", "Strings & Pads", 22, 6,
        [
            Fm6ProOpPatch::new([46, 34, 24, 40], [99, 94, 92, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([44, 34, 24, 40], [99, 94, 92, 0], 96, 1, 0, 3, 1, 0),
            Fm6ProOpPatch::new([42, 38, 26, 42], [99, 86, 80, 0], 80, 1, 0, -3, 3, 0),
            Fm6ProOpPatch::new([44, 34, 24, 40], [99, 94, 92, 0], 96, 2, 0, -2, 1, 0),
            Fm6ProOpPatch::new([46, 34, 24, 40], [99, 92, 90, 0], 94, 1, 0, 2, 1, 0),
            Fm6ProOpPatch::new([42, 38, 28, 44], [99, 84, 78, 0], 78, 1, 0, 0, 4, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 36, 14, 12, 0, 2, 0,
        Fm6ProDacMode::Vintage12Bit, 0.52, 0.72, 0.80,
    ),
    make_preset(
        "Lush Shimmer Pad", b"SHIMMER PD", "Strings & Pads", 4, 5,
        [
            Fm6ProOpPatch::new([34, 26, 18, 30], [99, 96, 94, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([32, 28, 20, 32], [99, 84, 78, 0], 72, 2, 0, 2, 3, 0),
            Fm6ProOpPatch::new([32, 26, 18, 28], [99, 96, 94, 0], 96, 2, 0, 4, 1, 0),
            Fm6ProOpPatch::new([30, 28, 20, 30], [99, 82, 76, 0], 70, 4, 0, -4, 3, 0),
            Fm6ProOpPatch::new([34, 26, 18, 30], [99, 94, 92, 0], 92, 3, 0, -2, 1, 0),
            Fm6ProOpPatch::new([32, 30, 22, 34], [99, 80, 74, 0], 68, 7, 0, 2, 4, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 22, 18, 9, 14, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.50, 0.40, 0.86,
    ),
    make_preset(
        "Dark Horizon Drone", b"HORIZON PD", "Strings & Pads", 18, 7,
        [
            Fm6ProOpPatch::new([40, 24, 18, 28], [99, 96, 94, 0], 99, 0, 0, 0, 1, 0),
            Fm6ProOpPatch::new([38, 26, 20, 30], [99, 86, 80, 0], 76, 1, 0, 1, 3, 0),
            Fm6ProOpPatch::new([36, 28, 22, 32], [99, 80, 74, 0], 72, 2, 0, -1, 3, 0),
            Fm6ProOpPatch::new([40, 24, 18, 28], [99, 94, 92, 0], 94, 1, 0, 3, 1, 0),
            Fm6ProOpPatch::new([40, 24, 18, 28], [99, 94, 92, 0], 94, 1, 0, -3, 1, 0),
            Fm6ProOpPatch::new([38, 28, 20, 30], [99, 84, 78, 0], 78, 1, 0, 0, 4, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 18, 20, 10, 16, 2, -12,
        Fm6ProDacMode::Studio24Bit, 0.46, 0.32, 0.84,
    ),

    // ========================================================================
    // 7. Clav / Organ / Harmonica / Flute (8 presets: 50..58)
    // ========================================================================
    make_preset(
        "Funky Bite Clav", b"FUNK CLAV ", "Keys & Winds", 6, 7,
        [
            Fm6ProOpPatch::new([99, 50, 34, 76], [99, 76, 20, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 64, 46, 80], [99, 60, 10, 0], 84, 1, 0, 0, 6, 0),
            Fm6ProOpPatch::new([99, 48, 32, 74], [99, 78, 22, 0], 96, 1, 0, 1, 2, 0),
            Fm6ProOpPatch::new([99, 60, 42, 78], [99, 64, 14, 0], 80, 3, 0, -1, 6, 0),
            Fm6ProOpPatch::new([99, 66, 48, 82], [99, 56, 8, 0], 76, 2, 0, 1, 6, 0),
            Fm6ProOpPatch::new([99, 72, 52, 84], [99, 50, 0, 0], 74, 5, 0, -1, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 30, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Vintage12Bit, 0.10, 0.60, 0.35,
    ),
    make_preset(
        "Tonewheel Jazz Organ", b"JAZZ ORGAN", "Keys & Winds", 31, 5,
        [
            Fm6ProOpPatch::new([96, 80, 80, 78], [99, 99, 99, 0], 99, 1, 0, 0, 0, 1),
            Fm6ProOpPatch::new([96, 80, 80, 78], [99, 99, 99, 0], 92, 2, 0, 1, 0, 1),
            Fm6ProOpPatch::new([96, 80, 80, 78], [99, 99, 99, 0], 88, 3, 0, -1, 0, 1),
            Fm6ProOpPatch::new([96, 80, 80, 78], [99, 99, 99, 0], 84, 4, 0, 1, 0, 1),
            Fm6ProOpPatch::new([99, 74, 58, 82], [99, 24, 0, 0], 90, 6, 0, 0, 2, 0),
            Fm6ProOpPatch::new([96, 80, 80, 78], [99, 99, 99, 0], 82, 8, 0, -1, 0, 1),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 48, 0, 8, 18, 2, 0,
        Fm6ProDacMode::Vintage12Bit, 0.32, 1.40, 0.62,
    ),
    make_preset(
        "Cathedral Pipe Organ", b"PIPE ORGAN", "Keys & Winds", 31, 6,
        [
            Fm6ProOpPatch::new([74, 70, 70, 56], [99, 99, 99, 0], 99, 0, 0, 0, 0, 0),
            Fm6ProOpPatch::new([74, 70, 70, 56], [99, 99, 99, 0], 96, 1, 0, 1, 0, 0),
            Fm6ProOpPatch::new([72, 70, 70, 54], [99, 99, 99, 0], 92, 2, 0, -1, 0, 0),
            Fm6ProOpPatch::new([72, 70, 70, 54], [99, 99, 99, 0], 88, 3, 0, 2, 0, 0),
            Fm6ProOpPatch::new([70, 70, 70, 52], [99, 99, 99, 0], 86, 4, 0, -2, 0, 0),
            Fm6ProOpPatch::new([70, 70, 70, 52], [99, 99, 99, 0], 84, 6, 0, 1, 0, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 28, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Studio24Bit, 0.34, 0.45, 0.72,
    ),
    make_preset(
        "House Perc Organ", b"HOUSE ORG ", "Keys & Winds", 30, 6,
        [
            Fm6ProOpPatch::new([99, 54, 36, 74], [99, 80, 42, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([99, 52, 34, 74], [99, 82, 44, 0], 94, 2, 0, 0, 1, 0),
            Fm6ProOpPatch::new([99, 56, 38, 76], [99, 78, 38, 0], 90, 3, 0, 1, 1, 0),
            Fm6ProOpPatch::new([99, 58, 40, 76], [99, 76, 36, 0], 84, 4, 0, -1, 1, 0),
            Fm6ProOpPatch::new([99, 54, 36, 74], [99, 80, 40, 0], 92, 1, 0, 2, 1, 0),
            Fm6ProOpPatch::new([99, 72, 54, 82], [99, 52, 10, 0], 78, 6, 0, 0, 4, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 34, 0, 0, 0, 0, 0,
        Fm6ProDacMode::Vintage12Bit, 0.16, 0.65, 0.45,
    ),
    make_preset(
        "Blues Reed Harmonica", b"HARMONICA ", "Keys & Winds", 2, 7,
        [
            Fm6ProOpPatch::new([74, 44, 30, 66], [99, 92, 88, 0], 99, 1, 0, 0, 2, 1),
            Fm6ProOpPatch::new([70, 48, 32, 68], [99, 84, 78, 0], 82, 2, 0, 0, 5, 0),
            Fm6ProOpPatch::new([68, 52, 36, 70], [99, 78, 70, 0], 74, 3, 0, 1, 5, 0),
            Fm6ProOpPatch::new([74, 44, 30, 66], [99, 90, 86, 0], 94, 1, 0, 1, 2, 1),
            Fm6ProOpPatch::new([70, 48, 32, 68], [99, 82, 76, 0], 78, 1, 0, -1, 5, 0),
            Fm6ProOpPatch::new([68, 52, 36, 70], [99, 78, 70, 0], 76, 5, 0, 0, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 40, 18, 12, 16, 2, 0,
        Fm6ProDacMode::Vintage12Bit, 0.16, 0.60, 0.40,
    ),
    make_preset(
        "Silver Concert Flute", b"FLUTE FM  ", "Keys & Winds", 4, 5,
        [
            Fm6ProOpPatch::new([64, 42, 28, 62], [99, 92, 88, 0], 99, 1, 0, 0, 2, 1),
            Fm6ProOpPatch::new([68, 54, 36, 68], [99, 70, 58, 0], 62, 1, 0, 0, 4, 0),
            Fm6ProOpPatch::new([66, 44, 30, 62], [99, 90, 86, 0], 90, 1, 0, 1, 2, 1),
            Fm6ProOpPatch::new([72, 58, 40, 72], [99, 64, 50, 0], 58, 2, 0, -1, 4, 0),
            Fm6ProOpPatch::new([88, 66, 48, 76], [99, 34, 16, 0], 70, 3, 0, 0, 3, 0),
            Fm6ProOpPatch::new([92, 70, 52, 78], [99, 54, 30, 0], 74, 13, 0, 0, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 38, 24, 10, 14, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.24, 0.50, 0.52,
    ),
    make_preset(
        "Bamboo Pan Flute", b"PAN FLUTE ", "Keys & Winds", 6, 6,
        [
            Fm6ProOpPatch::new([68, 44, 30, 64], [99, 92, 86, 0], 99, 1, 0, 0, 2, 1),
            Fm6ProOpPatch::new([72, 56, 38, 70], [99, 68, 54, 0], 64, 1, 0, 0, 4, 0),
            Fm6ProOpPatch::new([70, 46, 32, 64], [99, 88, 82, 0], 88, 1, 0, 1, 2, 1),
            Fm6ProOpPatch::new([88, 68, 48, 76], [99, 44, 18, 0], 68, 3, 0, -1, 5, 0),
            Fm6ProOpPatch::new([92, 72, 54, 80], [99, 40, 14, 0], 70, 7, 0, 0, 5, 0),
            Fm6ProOpPatch::new([94, 74, 56, 82], [99, 46, 22, 0], 76, 15, 0, 0, 6, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 36, 26, 9, 12, 2, 0,
        Fm6ProDacMode::Studio24Bit, 0.28, 0.48, 0.56,
    ),
    make_preset(
        "Accordion Musette", b"MUSETTE FM", "Keys & Winds", 21, 6,
        [
            Fm6ProOpPatch::new([84, 56, 40, 74], [99, 94, 92, 0], 99, 1, 0, 0, 1, 0),
            Fm6ProOpPatch::new([84, 56, 40, 74], [99, 84, 80, 0], 80, 1, 0, 0, 3, 0),
            Fm6ProOpPatch::new([84, 56, 40, 74], [99, 94, 92, 0], 95, 1, 0, 4, 1, 0),
            Fm6ProOpPatch::new([84, 56, 40, 74], [99, 94, 92, 0], 95, 1, 0, -4, 1, 0),
            Fm6ProOpPatch::new([84, 56, 40, 74], [99, 90, 88, 0], 90, 2, 0, 2, 1, 0),
            Fm6ProOpPatch::new([84, 56, 40, 74], [99, 82, 78, 0], 82, 1, 0, 0, 4, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Sine, 34, 16, 6, 0, 1, 0,
        Fm6ProDacMode::Vintage12Bit, 0.18, 0.65, 0.48,
    ),

    // ========================================================================
    // 8. Metallic Leads & Sci-Fi FX (6 presets: 58..64)
    // ========================================================================
    make_preset(
        "Razor Sync Lead", b"RAZOR LEAD", "Leads & FX", 1, 7,
        [
            Fm6ProOpPatch::new([98, 52, 34, 72], [99, 90, 84, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([96, 58, 38, 74], [99, 84, 76, 0], 88, 2, 0, 1, 5, 0),
            Fm6ProOpPatch::new([98, 50, 32, 70], [99, 92, 86, 0], 96, 1, 0, 2, 2, 0),
            Fm6ProOpPatch::new([94, 56, 36, 72], [99, 84, 74, 0], 84, 3, 0, -2, 5, 0),
            Fm6ProOpPatch::new([94, 62, 42, 76], [99, 78, 66, 0], 78, 4, 0, 1, 6, 0),
            Fm6ProOpPatch::new([96, 66, 46, 78], [99, 74, 60, 0], 76, 1, 0, -1, 5, 0),
        ],
        FLAT_PEG_R, FLAT_PEG_L, Fm6ProLfoWave::Triangle, 42, 16, 12, 0, 3, 0,
        Fm6ProDacMode::Vintage12Bit, 0.22, 0.75, 0.50,
    ),
    make_preset(
        "Fusion Solo Lead", b"FUSION LD ", "Leads & FX", 0, 7,
        [
            Fm6ProOpPatch::new([92, 46, 30, 68], [99, 92, 88, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([90, 52, 34, 70], [99, 84, 76, 0], 84, 1, 0, 0, 5, 0),
            Fm6ProOpPatch::new([92, 46, 30, 68], [99, 90, 86, 0], 94, 2, 0, 1, 2, 0),
            Fm6ProOpPatch::new([88, 52, 34, 70], [99, 82, 74, 0], 80, 1, 0, -1, 5, 0),
            Fm6ProOpPatch::new([86, 56, 38, 72], [99, 76, 66, 0], 74, 3, 0, 1, 6, 0),
            Fm6ProOpPatch::new([88, 60, 42, 74], [99, 72, 62, 0], 72, 2, 0, -1, 5, 0),
        ],
        [94, 74, 99, 99], [48, 50, 50, 50], Fm6ProLfoWave::Sine, 40, 20, 14, 0, 3, 0,
        Fm6ProDacMode::Studio24Bit, 0.26, 0.62, 0.54,
    ),
    make_preset(
        "Laser Sweep Lead", b"LASER LEAD", "Leads & FX", 17, 7,
        [
            Fm6ProOpPatch::new([99, 48, 32, 72], [99, 90, 82, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 58, 38, 74], [99, 82, 68, 0], 86, 2, 0, 1, 5, 0),
            Fm6ProOpPatch::new([99, 62, 42, 76], [99, 78, 62, 0], 84, 3, 0, -1, 6, 0),
            Fm6ProOpPatch::new([99, 66, 46, 78], [99, 72, 54, 0], 78, 5, 0, 2, 6, 0),
            Fm6ProOpPatch::new([99, 70, 50, 80], [99, 68, 48, 0], 74, 7, 0, -2, 6, 0),
            Fm6ProOpPatch::new([99, 74, 54, 82], [99, 62, 40, 0], 72, 1, 0, 0, 5, 0),
        ],
        [96, 68, 80, 99], [68, 50, 50, 50], Fm6ProLfoWave::SawDown, 48, 0, 16, 0, 3, 0,
        Fm6ProDacMode::Vintage12Bit, 0.24, 0.85, 0.58,
    ),
    make_preset(
        "Orbital Sci-Fi Pulse", b"ORBITAL FX", "Leads & FX", 15, 7,
        [
            Fm6ProOpPatch::new([74, 36, 24, 42], [99, 90, 82, 0], 99, 1, 0, 0, 1, 2),
            Fm6ProOpPatch::fixed([82, 44, 30, 50], [99, 86, 76, 0], 84, 1, 45, 3),
            Fm6ProOpPatch::new([78, 42, 28, 48], [99, 84, 74, 0], 82, 3, 33, 2, 4, 1),
            Fm6ProOpPatch::fixed([84, 48, 34, 54], [99, 80, 70, 0], 78, 2, 18, 4),
            Fm6ProOpPatch::new([80, 46, 30, 52], [99, 82, 72, 0], 76, 5, 62, -2, 4, 1),
            Fm6ProOpPatch::new([86, 52, 36, 58], [99, 78, 66, 0], 80, 7, 14, 1, 5, 2),
        ],
        [60, 44, 38, 62], [64, 38, 56, 50], Fm6ProLfoWave::SampleHold, 56, 0, 28, 30, 4, 0,
        Fm6ProDacMode::Vintage12Bit, 0.36, 0.90, 0.78,
    ),
    make_preset(
        "Cyber Metallic Clank", b"CYBER CLNK", "Leads & FX", 3, 7,
        [
            Fm6ProOpPatch::new([99, 38, 24, 48], [99, 78, 0, 0], 99, 1, 0, 0, 2, 0),
            Fm6ProOpPatch::new([99, 44, 30, 52], [99, 74, 0, 0], 86, 2, 71, 1, 5, 0),
            Fm6ProOpPatch::new([99, 48, 34, 56], [99, 70, 0, 0], 82, 5, 19, -2, 6, 0),
            Fm6ProOpPatch::new([99, 36, 22, 46], [99, 80, 0, 0], 94, 1, 41, 2, 2, 0),
            Fm6ProOpPatch::new([99, 42, 28, 50], [99, 76, 0, 0], 84, 3, 83, -1, 5, 0),
            Fm6ProOpPatch::new([99, 46, 32, 54], [99, 72, 0, 0], 82, 7, 29, 2, 6, 0),
        ],
        [99, 72, 88, 99], [58, 46, 50, 50], Fm6ProLfoWave::Square, 52, 0, 12, 0, 3, 0,
        Fm6ProDacMode::Vintage12Bit, 0.28, 0.70, 0.66,
    ),
    make_preset(
        "Starship Warp Riser", b"WARP RISER", "Leads & FX", 27, 7,
        [
            Fm6ProOpPatch::new([40, 28, 20, 36], [99, 94, 90, 0], 99, 1, 0, 0, 1, 1),
            Fm6ProOpPatch::new([38, 30, 22, 38], [99, 88, 82, 0], 82, 2, 12, 2, 3, 1),
            Fm6ProOpPatch::new([42, 28, 20, 36], [99, 92, 88, 0], 94, 1, 0, -2, 1, 1),
            Fm6ProOpPatch::new([40, 32, 24, 40], [99, 86, 80, 0], 80, 3, 25, 1, 4, 1),
            Fm6ProOpPatch::new([44, 34, 26, 42], [99, 84, 78, 0], 84, 5, 40, -1, 4, 2),
            Fm6ProOpPatch::fixed([36, 26, 18, 34], [99, 92, 86, 0], 86, 2, 35, 1),
        ],
        [32, 26, 22, 40], [30, 50, 74, 50], Fm6ProLfoWave::Sine, 46, 0, 24, 22, 4, 0,
        Fm6ProDacMode::Studio24Bit, 0.44, 0.65, 0.84,
    ),
];

// ============================================================================
// Sample-Rate-Invariant 4-Stage Rate/Level Envelope Generator
// ============================================================================

/// Compute envelope slew rate in level-units (`0.0..=99.0`) per second from a classic
/// `0..=99` rate parameter. Fast rates (`99`) reach full level in ~1 ms; slow rates (`0`)
/// take ~25 seconds.
#[inline]
fn rate_99_to_units_per_sec(rate_99: f32) -> f32 {
    let r = rate_99.clamp(0.0, 99.0);
    // Exponential mapping: r=0 -> ~4 units/s (~25s full), r=50 -> ~125 units/s (~0.8s), r=99 -> ~99000 units/s (~1ms)
    4.0 * 2.0_f32.powf(r * 0.147_5)
}

#[derive(Debug, Clone, Copy)]
struct OpEgState {
    /// Current level in `0.0..=99.0`.
    level: f32,
    /// Stage: `0` = R1->L1, `1` = R2->L2, `2` = R3->L3, `3` = Sustain@L3, `4` = Release R4->L4, `5` = Done.
    stage: u8,
}

impl OpEgState {
    const fn new() -> Self {
        Self { level: 0.0, stage: 5 }
    }

    fn note_on(&mut self, l4: u8) {
        self.level = (l4 as f32).clamp(0.0, 99.0);
        self.stage = 0;
    }

    fn note_off(&mut self) {
        if self.stage < 4 {
            self.stage = 4;
        }
    }

    #[inline]
    fn step(
        &mut self,
        rates: [u8; 4],
        levels: [u8; 4],
        inv_sr: f32,
        rate_scale_bonus: f32,
        attack_mod: f32,
        decay_mod: f32,
        release_mod: f32,
    ) -> f32 {
        if self.stage == 3 || self.stage == 5 {
            return self.level;
        }
        let idx = if self.stage < 3 { self.stage as usize } else { 3 };
        let target = levels[idx] as f32;
        let macro_shift = match idx {
            0 => attack_mod * 24.0,
            1 | 2 => decay_mod * 24.0,
            _ => release_mod * 24.0,
        };
        // Positive attack_mod/decay_mod/release_mod slows down envelope (longer time -> lower rate)
        let eff_rate = (rates[idx] as f32 + rate_scale_bonus - macro_shift).clamp(0.0, 99.0);
        let step = rate_99_to_units_per_sec(eff_rate) * inv_sr;

        if self.level < target {
            // Classic log-domain EG skips the inaudible floor (<38) on attack so slow pads
            // swell smoothly instead of sitting silently below -45 dB.
            if self.level < 38.0 && target > 38.0 {
                self.level = 38.0;
            }
            let rise = step * 2.2;
            self.level = (self.level + rise).min(target);
            if self.level >= target - 1e-4 {
                self.level = target;
                self.advance_stage();
            }
        } else if self.level > target {
            self.level = (self.level - step).max(target);
            if self.level <= target + 1e-4 {
                self.level = target;
                self.advance_stage();
            }
        } else {
            self.advance_stage();
        }
        self.level
    }

    #[inline]
    fn advance_stage(&mut self) {
        match self.stage {
            0 => self.stage = 1,
            1 => self.stage = 2,
            2 => self.stage = 3, // Sustain at L3
            4 => self.stage = 5, // Release complete
            _ => {}
        }
    }
}

/// Global 4-stage Pitch EG (`0..=99`, `50` = 0 semitones).
#[derive(Debug, Clone, Copy)]
struct PitchEgState {
    level: f32,
    stage: u8,
}

impl PitchEgState {
    const fn new() -> Self {
        Self { level: 50.0, stage: 5 }
    }

    fn note_on(&mut self, l4: u8) {
        self.level = (l4 as f32).clamp(0.0, 99.0);
        self.stage = 0;
    }

    fn note_off(&mut self) {
        if self.stage < 4 {
            self.stage = 4;
        }
    }

    #[inline]
    fn step(&mut self, rates: [u8; 4], levels: [u8; 4], inv_sr: f32) -> f32 {
        if self.stage == 3 || self.stage == 5 {
            return self.level;
        }
        let idx = if self.stage < 3 { self.stage as usize } else { 3 };
        let target = levels[idx] as f32;
        let step = rate_99_to_units_per_sec(rates[idx] as f32) * inv_sr;
        if self.level < target {
            self.level = (self.level + step).min(target);
            if self.level >= target - 1e-4 {
                self.level = target;
                self.stage = if self.stage == 4 { 5 } else { self.stage + 1 };
            }
        } else if self.level > target {
            self.level = (self.level - step).max(target);
            if self.level <= target + 1e-4 {
                self.level = target;
                self.stage = if self.stage == 4 { 5 } else { self.stage + 1 };
            }
        } else {
            self.stage = if self.stage == 4 { 5 } else { self.stage + 1 };
        }
        self.level
    }
}

// ============================================================================
// Stereo Chorus (Pre-allocated, Zero Heap Allocations)
// ============================================================================

#[derive(Clone)]
struct StereoChorus {
    buf_l: [f32; CHORUS_BUF_LEN],
    buf_r: [f32; CHORUS_BUF_LEN],
    write_idx: usize,
    phase: f32,
    sample_rate: f32,
}

impl StereoChorus {
    fn new(sample_rate: f32) -> Self {
        Self {
            buf_l: [0.0; CHORUS_BUF_LEN],
            buf_r: [0.0; CHORUS_BUF_LEN],
            write_idx: 0,
            phase: 0.0,
            sample_rate: sample_rate.max(8_000.0),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8_000.0);
    }

    fn clear(&mut self) {
        self.buf_l = [0.0; CHORUS_BUF_LEN];
        self.buf_r = [0.0; CHORUS_BUF_LEN];
        self.write_idx = 0;
        self.phase = 0.0;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, rate_hz: f32, mix: f32) -> (f32, f32) {
        self.buf_l[self.write_idx] = in_l;
        self.buf_r[self.write_idx] = in_r;

        self.phase += rate_hz / self.sample_rate;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        if mix <= 1e-4 {
            self.write_idx = (self.write_idx + 1) & CHORUS_BUF_MASK;
            return (in_l, in_r);
        }

        let s1 = (self.phase * TAU).sin();
        let s2 = ((self.phase + 0.25) * TAU).sin();

        let base_ms = 7.5;
        let depth_ms = 2.6;
        let d_l = ((base_ms + depth_ms * s1) * 0.001 * self.sample_rate)
            .clamp(2.0, (CHORUS_BUF_LEN - 4) as f32);
        let d_r = ((base_ms + depth_ms * s2) * 0.001 * self.sample_rate)
            .clamp(2.0, (CHORUS_BUF_LEN - 4) as f32);

        let wet_l = Self::read_interp(&self.buf_l, self.write_idx, d_l);
        let wet_r = Self::read_interp(&self.buf_r, self.write_idx, d_r);
        self.write_idx = (self.write_idx + 1) & CHORUS_BUF_MASK;

        let dry = 1.0 - mix * 0.45;
        (in_l * dry + wet_l * mix, in_r * dry + wet_r * mix)
    }

    #[inline]
    fn read_interp(buf: &[f32; CHORUS_BUF_LEN], write_idx: usize, delay: f32) -> f32 {
        let d_int = delay as usize;
        let frac = delay - d_int as f32;
        let i0 = write_idx.wrapping_sub(d_int) & CHORUS_BUF_MASK;
        let i1 = i0.wrapping_sub(1) & CHORUS_BUF_MASK;
        buf[i0] + (buf[i1] - buf[i0]) * frac
    }
}

// ============================================================================
// Polyphonic 6-Operator FM Voice
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Fm6ProVoice {
    active: bool,
    sleep_gate: VoiceSleepGate,
    held: bool,
    sustained: bool,
    note: u8,
    velocity: f32,
    age: u64,
    current_note: f32,
    target_note: f32,
    /// Per-operator normalized phase in `[0.0, 1.0)`.
    phases: [f32; 6],
    /// Per-operator 4-stage EG state.
    egs: [OpEgState; 6],
    /// Global Pitch EG state.
    pitch_eg: PitchEgState,
    /// 2-sample feedback history (in signed 14-bit units `[-8190..=8190]`).
    fb_hist: [i32; 2],
    /// Per-voice LFO delay ramp (`0.0..=1.0`).
    lfo_delay_ramp: f32,
    /// Stereo pan (`-1.0..=1.0`).
    pan: f32,
    /// Per-voice MPE expression state.
    mpe_pressure: f32,
    mpe_pitch_offset: f32,
    mpe_timbre: f32,
}

impl Fm6ProVoice {
    fn new(sample_rate: f32) -> Self {
        let mut sleep_gate = VoiceSleepGate::from_hold_ms(20.0, sample_rate);
        sleep_gate.sleep_now();
        Self {
            active: false,
            sleep_gate,
            held: false,
            sustained: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            current_note: 60.0,
            target_note: 60.0,
            phases: [0.0; 6],
            egs: [OpEgState::new(); 6],
            pitch_eg: PitchEgState::new(),
            fb_hist: [0; 2],
            lfo_delay_ramp: 0.0,
            pan: 0.0,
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
        let mut gate = self.sleep_gate;
        gate.sleep_now();
        self.active = false;
        self.sleep_gate = gate;
        self.held = false;
        self.sustained = false;
        self.note = 60;
        self.velocity = 0.8;
        self.age = 0;
        self.current_note = 60.0;
        self.target_note = 60.0;
        self.phases = [0.0; 6];
        self.egs = [OpEgState::new(); 6];
        self.pitch_eg = PitchEgState::new();
        self.fb_hist = [0; 2];
        self.lfo_delay_ramp = 0.0;
        self.pan = 0.0;
        self.mpe_pressure = 0.0;
        self.mpe_pitch_offset = 0.0;
        self.mpe_timbre = 0.0;
    }
}

// ============================================================================
// SYMP HexaFM 6 Engine (`SympFm6ProEngine`)
// ============================================================================

/// SYMP HexaFM 6 — Clean-Room 6-Operator Log-Domain FM Synthesizer.
#[derive(Clone)]
pub struct SympFm6ProEngine {
    sample_rate: f32,
    inv_sr: f32,
    patch: Fm6ProPatch,
    preset_index: usize,
    dac_mode: Fm6ProDacMode,
    master_gain: f32,
    brightness: f32,
    env_attack: f32,
    env_decay: f32,
    env_release: f32,
    velocity_depth: f32,
    fine_tune_cents: f32,
    pitch_eg_depth: f32,
    portamento_ms: f32,
    chorus_mix: f32,
    chorus_rate: f32,
    stereo_width: f32,

    // Real-time MIDI/CC state
    pitch_bend_st: f32,
    mod_wheel: f32,
    sustain_pedal: bool,
    last_note: f32,
    voice_counter: u64,
    tuning: TuningTable,

    // Global LFO
    lfo_phase: f32,
    lfo_sh_val: f32,
    rng: DetRng,

    // Voices
    voices: [Fm6ProVoice; FM6_PRO_MAX_VOICES],

    // Output conditioning: smoothers, 12-bit DAC reconstruction LPF, chorus, DC blockers
    gain_smooth: Smoother,
    dac_lpf_l: f32,
    dac_lpf_r: f32,
    dac_lpf_coeff: f32,
    chorus: StereoChorus,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl SympFm6ProEngine {
    /// Create a new SYMP HexaFM 6 engine loaded with factory preset 0 (`Crystal Tine EP`).
    pub fn new(sample_rate: f32) -> Self {
        // Ensure static log-domain tables are initialized off the audio thread.
        let _ = fm6_tables();
        let sr = sample_rate.max(8_000.0);
        let p0 = FM6_PRO_PRESETS[0];
        let mut engine = Self {
            sample_rate: sr,
            inv_sr: 1.0 / sr,
            patch: p0.patch,
            preset_index: 0,
            dac_mode: p0.dac_mode,
            master_gain: 0.78,
            brightness: 0.0,
            env_attack: 0.0,
            env_decay: 0.0,
            env_release: 0.0,
            velocity_depth: 1.0,
            fine_tune_cents: 0.0,
            pitch_eg_depth: 1.0,
            portamento_ms: 0.0,
            chorus_mix: p0.chorus_mix,
            chorus_rate: p0.chorus_rate,
            stereo_width: p0.stereo_width,
            pitch_bend_st: 0.0,
            mod_wheel: 0.0,
            sustain_pedal: false,
            last_note: 60.0,
            voice_counter: 0,
            tuning: TuningTable::default(),
            lfo_phase: 0.0,
            lfo_sh_val: 0.0,
            rng: DetRng::new(0x5359_4D50_464D_3650),
            voices: core::array::from_fn(|_| Fm6ProVoice::new(sr)),
            gain_smooth: Smoother::new(0.78, 8.0, sr),
            dac_lpf_l: 0.0,
            dac_lpf_r: 0.0,
            dac_lpf_coeff: Self::calc_dac_lpf_coeff(sr),
            chorus: StereoChorus::new(sr),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
        };
        engine.reset();
        engine
    }

    /// Load an arbitrary `Fm6ProPatch` (e.g. parsed from a `.syx` bank via `parse_fm6_syx_bank`).
    /// Zero heap allocations.
    pub fn load_patch(&mut self, patch: &Fm6ProPatch) {
        self.patch = *patch;
        self.brightness = 0.0;
        self.env_attack = 0.0;
        self.env_decay = 0.0;
        self.env_release = 0.0;
    }

    /// Inspect the currently loaded `Fm6ProPatch`.
    pub fn current_patch(&self) -> &Fm6ProPatch {
        &self.patch
    }

    /// Install a Scala `.scl` or custom 128-note microtuning table (zero-alloc, RT-safe).
    pub fn set_tuning(&mut self, tuning: TuningTable) {
        self.tuning = tuning;
    }

    /// Read the active 128-note microtuning table.
    pub fn tuning(&self) -> &TuningTable {
        &self.tuning
    }

    /// Number of currently active (awake) polyphonic voices.
    pub fn active_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.active && !v.sleep_gate.is_asleep())
            .count()
    }

    #[inline]
    fn calc_dac_lpf_coeff(sr: f32) -> f32 {
        // Gentle ~14 kHz analog reconstruction lowpass filter (sample-rate invariant)
        let fc = 14_000.0_f32.min(sr * 0.45);
        1.0 - (-TAU * fc / sr).exp()
    }

    fn handle_event(&mut self, ev: SympEventKind) {
        match ev {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    self.note_off(note);
                } else {
                    self.note_on(note, velocity.clamp(0.01, 1.0));
                }
            }
            SympEventKind::NoteOff { note } => self.note_off(note),
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_st = semitones.clamp(-24.0, 24.0);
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
                    64 => {
                        let down = v >= 0.5;
                        if self.sustain_pedal && !down {
                            for voice in &mut self.voices {
                                if voice.active && voice.sustained && !voice.held {
                                    voice.sustained = false;
                                    for eg in &mut voice.egs {
                                        eg.note_off();
                                    }
                                    voice.pitch_eg.note_off();
                                }
                            }
                        }
                        self.sustain_pedal = down;
                    }
                    120 | 123 => {
                        for voice in &mut self.voices {
                            voice.reset();
                        }
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = self.mod_wheel.max(pressure.clamp(0.0, 1.0));
            }
            SympEventKind::ParamSet { .. } => {}
        }
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        // Find free voice, or reuse same note, or steal oldest voice.
        let mut slot = None;
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active || v.sleep_gate.is_asleep() {
                slot = Some(i);
                break;
            }
        }
        let idx = slot.unwrap_or_else(|| {
            let mut best = 0usize;
            let mut oldest_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if v.note == note {
                    return i;
                }
                if v.age < oldest_age {
                    oldest_age = v.age;
                    best = i;
                }
            }
            best
        });

        self.voice_counter = self.voice_counter.wrapping_add(1);
        let start_note = if self.portamento_ms > 0.5 {
            self.last_note
        } else {
            note as f32
        };
        self.last_note = note as f32;

        let v = &mut self.voices[idx];
        v.active = true;
        v.sleep_gate.wake();
        v.mpe_pressure = 0.0;
        v.mpe_pitch_offset = 0.0;
        v.mpe_timbre = 0.0;
        v.held = true;
        v.sustained = false;
        v.note = note;
        v.velocity = velocity;
        v.age = self.voice_counter;
        v.current_note = start_note;
        v.target_note = note as f32;
        if self.patch.osc_key_sync {
            v.phases = [0.0; 6];
        }
        v.fb_hist = [0; 2];
        v.lfo_delay_ramp = if self.patch.lfo_delay == 0 { 1.0 } else { 0.0 };
        // Gentle key-tracked pan spread
        v.pan = (((note as f32) - 60.0) / 36.0).clamp(-1.0, 1.0);

        for op in 0..6 {
            v.egs[op].note_on(self.patch.ops[op].levels[3]);
        }
        v.pitch_eg.note_on(self.patch.pitch_eg_levels[3]);

        if self.patch.lfo_sync {
            self.lfo_phase = 0.0;
        }
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.held && v.note == note {
                v.held = false;
                if self.sustain_pedal {
                    v.sustained = true;
                } else {
                    for eg in &mut v.egs {
                        eg.note_off();
                    }
                    v.pitch_eg.note_off();
                }
            }
        }
    }

    /// Advance global LFO one sample and return bipolar value in `[-1.0, 1.0]`.
    #[inline]
    fn step_lfo(&mut self) -> f32 {
        // Classic LFO speed 0..99 maps roughly from 0.06 Hz to ~45 Hz
        let speed_hz = 0.06 * 2.0_f32.powf((self.patch.lfo_speed as f32) * 0.096);
        let prev_phase = self.lfo_phase;
        self.lfo_phase += speed_hz * self.inv_sr;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
            self.lfo_sh_val = self.rng.next_bipolar();
        }
        let p = self.lfo_phase;
        match self.patch.lfo_wave {
            Fm6ProLfoWave::Triangle => {
                if p < 0.25 {
                    p * 4.0
                } else if p < 0.75 {
                    2.0 - p * 4.0
                } else {
                    p * 4.0 - 4.0
                }
            }
            Fm6ProLfoWave::SawDown => 1.0 - 2.0 * p,
            Fm6ProLfoWave::SawUp => 2.0 * p - 1.0,
            Fm6ProLfoWave::Square => if p < 0.5 { 1.0 } else { -1.0 },
            Fm6ProLfoWave::Sine => (p * TAU).sin(),
            Fm6ProLfoWave::SampleHold => {
                if prev_phase == 0.0 && self.lfo_sh_val == 0.0 {
                    self.lfo_sh_val = self.rng.next_bipolar();
                }
                self.lfo_sh_val
            }
        }
    }

    #[inline]
    fn op_freq_hz(base_hz: f32, op: &Fm6ProOpPatch) -> f32 {
        if op.osc_mode != 0 {
            // Fixed Hz mode: 10^((coarse & 3) + fine / 100.0)
            let exp = (op.freq_coarse & 0x03) as f32 + (op.freq_fine as f32) * 0.01;
            10.0_f32.powf(exp).clamp(1.0, 18_000.0)
        } else {
            // Ratio mode: coarse 0 -> 0.5x, 1..31 -> 1x..31x
            let coarse = if op.freq_coarse == 0 {
                0.5
            } else {
                op.freq_coarse as f32
            };
            let ratio = coarse * (1.0 + (op.freq_fine as f32) * 0.01);
            // Classic detune (-7..+7) adds subtle pitch offset (~0.35 Hz/step at mid register)
            let detune_hz = (op.detune as f32) * 0.35 * (base_hz / 440.0).sqrt().clamp(0.4, 2.5);
            (base_hz * ratio + detune_hz).clamp(0.5, 22_000.0)
        }
    }

    #[inline]
    fn kbd_level_scale_db(note: u8, op: &Fm6ProOpPatch) -> f32 {
        // Breakpoint 39 = MIDI note 60 (C3)
        let bp_note = op.kbd_break_point as i32 + 21;
        let diff = note as i32 - bp_note;
        if diff == 0 {
            return 0.0;
        }
        let (depth, curve, dist) = if diff < 0 {
            (op.kbd_left_depth as f32, op.kbd_left_curve, (-diff) as f32)
        } else {
            (op.kbd_right_depth as f32, op.kbd_right_curve, diff as f32)
        };
        if depth <= 0.5 {
            return 0.0;
        }
        let norm = (dist / 48.0).clamp(0.0, 1.5);
        let mag = match curve {
            0 => -(depth * 0.25) * norm,              // -Lin
            1 => -(depth * 0.25) * norm * norm,       // -Exp
            2 => (depth * 0.20) * norm * norm,        // +Exp
            _ => (depth * 0.20) * norm,               // +Lin
        };
        mag.clamp(-24.0, 12.0)
    }
}

impl SympInstrument for SympFm6ProEngine {
    fn instrument_id(&self) -> &'static str {
        "symp.fm6_pro"
    }

    fn display_name(&self) -> &'static str {
        "SYMP HexaFM 6"
    }

    fn category(&self) -> &'static str {
        "6-Op Log-FM"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &FM6_PRO_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.patch.algorithm as f32,
            1 => self.patch.feedback as f32,
            2 => self.dac_mode as u8 as f32,
            3 => self.master_gain,
            4 => self.brightness,
            5 => self.env_attack,
            6 => self.env_decay,
            7 => self.env_release,
            8 => self.velocity_depth,
            9 => self.patch.transpose as f32,
            10 => self.fine_tune_cents,
            11 => self.pitch_eg_depth,
            12 => self.portamento_ms,
            13 => self.patch.lfo_wave as u8 as f32,
            14 => self.patch.lfo_speed as f32,
            15 => self.patch.lfo_delay as f32,
            16 => self.patch.lfo_pmd as f32,
            17 => self.patch.lfo_amd as f32,
            18 => self.patch.lfo_pms as f32,
            19 => self.patch.ops[0].output_level as f32,
            20 => self.patch.ops[1].output_level as f32,
            21 => self.patch.ops[2].output_level as f32,
            22 => self.patch.ops[3].output_level as f32,
            23 => self.patch.ops[4].output_level as f32,
            24 => self.patch.ops[5].output_level as f32,
            25 => self.chorus_mix,
            26 => self.chorus_rate,
            27 => self.stereo_width,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (id as usize) >= FM6_PRO_PARAM_COUNT {
            return;
        }
        let v = FM6_PRO_PARAM_SPECS[id as usize].clamp(value);
        match id {
            0 => self.patch.algorithm = (v as u8).min(31),
            1 => self.patch.feedback = (v as u8).min(7),
            2 => self.dac_mode = Fm6ProDacMode::from_u32(v as u32),
            3 => {
                self.master_gain = v;
                self.gain_smooth.set_target(v);
            }
            4 => self.brightness = v,
            5 => self.env_attack = v,
            6 => self.env_decay = v,
            7 => self.env_release = v,
            8 => self.velocity_depth = v,
            9 => self.patch.transpose = (v as i8).clamp(-24, 24),
            10 => self.fine_tune_cents = v,
            11 => self.pitch_eg_depth = v,
            12 => self.portamento_ms = v,
            13 => self.patch.lfo_wave = Fm6ProLfoWave::from_u8((v as u8).min(5)),
            14 => self.patch.lfo_speed = (v as u8).min(99),
            15 => self.patch.lfo_delay = (v as u8).min(99),
            16 => self.patch.lfo_pmd = (v as u8).min(99),
            17 => self.patch.lfo_amd = (v as u8).min(99),
            18 => self.patch.lfo_pms = (v as u8).min(7),
            19 => self.patch.ops[0].output_level = (v as u8).min(99),
            20 => self.patch.ops[1].output_level = (v as u8).min(99),
            21 => self.patch.ops[2].output_level = (v as u8).min(99),
            22 => self.patch.ops[3].output_level = (v as u8).min(99),
            23 => self.patch.ops[4].output_level = (v as u8).min(99),
            24 => self.patch.ops[5].output_level = (v as u8).min(99),
            25 => self.chorus_mix = v,
            26 => self.chorus_rate = v,
            27 => self.stereo_width = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        FM6_PRO_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(FM6_PRO_PRESET_COUNT - 1);
        let p = &FM6_PRO_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP Sound Lab",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(FM6_PRO_PRESET_COUNT - 1);
        let p = FM6_PRO_PRESETS[idx];
        self.preset_index = idx;
        self.patch = p.patch;
        self.dac_mode = p.dac_mode;
        self.chorus_mix = p.chorus_mix;
        self.chorus_rate = p.chorus_rate;
        self.stereo_width = p.stereo_width;
        self.brightness = 0.0;
        self.env_attack = 0.0;
        self.env_decay = 0.0;
        self.env_release = 0.0;
        self.velocity_depth = 1.0;
        self.fine_tune_cents = 0.0;
        self.pitch_eg_depth = 1.0;
        self.portamento_ms = 0.0;
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8_000.0);
        self.sample_rate = sr;
        self.inv_sr = 1.0 / sr;
        self.gain_smooth.set_time_ms(8.0, sr);
        for v in &mut self.voices {
            v.set_sample_rate(sr);
        }
        self.dac_lpf_coeff = Self::calc_dac_lpf_coeff(sr);
        self.chorus.set_sample_rate(sr);
        self.dc_l.set_sample_rate(sr, 15.0);
        self.dc_r.set_sample_rate(sr, 15.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.pitch_bend_st = 0.0;
        self.mod_wheel = 0.0;
        self.sustain_pedal = false;
        self.last_note = 60.0;
        self.voice_counter = 0;
        self.lfo_phase = 0.0;
        self.lfo_sh_val = 0.0;
        self.rng = DetRng::new(0x5359_4D50_464D_3650);
        self.gain_smooth.reset(self.master_gain);
        self.dac_lpf_l = 0.0;
        self.dac_lpf_r = 0.0;
        self.chorus.clear();
        self.dc_l.clear();
        self.dc_r.clear();
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        if n == 0 {
            return;
        }

        let algo = FM6_PRO_ALGORITHMS[(self.patch.algorithm as usize).min(31)];
        let carrier_count = algo.carrier_mask.count_ones().max(1) as f32;
        let carrier_norm = 1.0 / (8190.0 * carrier_count.sqrt());

        // Feedback shift: classic 0..=7 feedback scales 2-sample average into phase modulation.
        // fb=0 -> off, fb=7 -> strong ~2*pi self-modulation.
        let fb_scale = if self.patch.feedback == 0 {
            0.0_f32
        } else {
            let shift = 9 - self.patch.feedback.min(7);
            1.0 / ((1u32 << shift) as f32)
        };

        // LFO PMS peak pitch deviation in semitones (`0..=7`).
        const PMS_SEMITONES: [f32; 8] = [0.0, 0.10, 0.22, 0.38, 0.65, 1.10, 2.00, 3.60];
        let pms_st = PMS_SEMITONES[(self.patch.lfo_pms as usize).min(7)];
        let lfo_delay_inc = if self.patch.lfo_delay == 0 {
            1.0
        } else {
            let delay_s = 0.04 * 2.0_f32.powf((self.patch.lfo_delay as f32) * 0.07);
            self.inv_sr / delay_s.max(0.01)
        };
        let porta_alpha = if self.portamento_ms > 0.5 {
            1.0 - (-1.0 / (self.portamento_ms * 0.001 * self.sample_rate)).exp()
        } else {
            1.0
        };

        // AMS attenuation scaling (`0..=3`: 0, 1.4, 5.9, 11.8 dB -> 4.8 octaves).
        const AMS_OCTAVE_4_8: [f32; 4] = [0.0, 60.0, 250.0, 502.0];

        let mut ev_idx = 0usize;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                let kind = events[ev_idx].kind;
                ev_idx += 1;
                self.handle_event(kind);
            }

            let lfo_val = self.step_lfo();
            let pmd_eff = ((self.patch.lfo_pmd as f32) / 99.0 + self.mod_wheel * 0.65).min(1.25);
            let amd_eff = ((self.patch.lfo_amd as f32) / 99.0).clamp(0.0, 1.0);

            let mut mix_l = 0.0_f32;
            let mut mix_r = 0.0_f32;

            for v_idx in 0..FM6_PRO_MAX_VOICES {
                if !self.voices[v_idx].active || self.voices[v_idx].sleep_gate.is_asleep() {
                    self.voices[v_idx].active = false;
                    continue;
                }

                let v = &mut self.voices[v_idx];
                // Portamento glide
                if porta_alpha < 0.9999 {
                    v.current_note += (v.target_note - v.current_note) * porta_alpha;
                } else {
                    v.current_note = v.target_note;
                }

                // LFO delay ramp
                if v.lfo_delay_ramp < 1.0 {
                    v.lfo_delay_ramp = (v.lfo_delay_ramp + lfo_delay_inc).min(1.0);
                }

                // Pitch EG + LFO PMD + Transpose + Pitch Bend + Fine Tune
                let peg_lv = v.pitch_eg.step(
                    self.patch.pitch_eg_rates,
                    self.patch.pitch_eg_levels,
                    self.inv_sr,
                );
                let peg_st = (peg_lv - 50.0) * (24.0 / 50.0) * self.pitch_eg_depth;
                let lfo_st = lfo_val * pmd_eff * pms_st * v.lfo_delay_ramp;
                let tuned_hz = self.tuning.note_to_hz_f32(v.current_note);
                let pitch_semi = self.patch.transpose as f32
                    + self.pitch_bend_st
                    + v.mpe_pitch_offset
                    + self.fine_tune_cents * 0.01
                    + peg_st
                    + lfo_st;
                let base_hz = if pitch_semi.abs() > 1e-6 {
                    tuned_hz * 2.0_f32.powf(pitch_semi / 12.0)
                } else {
                    tuned_hz
                };

                // Evaluate all 6 operators in reverse order (Op6 -> Op1)
                let mut op_out = [0i32; 6];
                let mut any_carrier_alive = false;
                let mut any_carrier_attacking = false;
                let mut all_carriers_releasing_or_silent = true;

                for rev in 0..6 {
                    let op = 5 - rev;
                    let op_patch = &self.patch.ops[op];
                    let is_carrier = (algo.carrier_mask & (1 << op)) != 0;

                    // Keyboard rate scaling
                    let krs_bonus = ((v.note as f32 - 36.0).max(0.0) / 60.0)
                        * (op_patch.kbd_rate_scaling as f32)
                        * 2.2;

                    let eg_lv = v.egs[op].step(
                        op_patch.rates,
                        op_patch.levels,
                        self.inv_sr,
                        krs_bonus,
                        self.env_attack,
                        self.env_decay,
                        self.env_release,
                    );

                    if is_carrier {
                        if v.egs[op].stage < 5 || eg_lv > 0.5 {
                            any_carrier_alive = true;
                        }
                        if v.egs[op].stage == 0 {
                            any_carrier_attacking = true;
                        }
                        if !(v.egs[op].stage >= 4 || (v.egs[op].stage >= 2 && eg_lv <= 1.0)) {
                            all_carriers_releasing_or_silent = false;
                        }
                    }

                    // Advance operator phase
                    let freq_hz = Self::op_freq_hz(base_hz, op_patch);
                    v.phases[op] += freq_hz * self.inv_sr;
                    if v.phases[op] >= 1.0 {
                        v.phases[op] -= v.phases[op].floor();
                    }

                    // Gather phase modulation from upstream operators
                    let mut mod_sum: i32 = 0;
                    let mask = algo.mod_mask[op];
                    if mask != 0 {
                        for m in (op + 1)..6 {
                            if (mask & (1 << m)) != 0 {
                                mod_sum = mod_sum.saturating_add(op_out[m]);
                            }
                        }
                    }

                    // 2-sample averaged feedback into fb_dst
                    let mut phase_mod_10bit: i32 = mod_sum >> 4; // +/-8190 -> +/-511 (~+/-pi rad)
                    if op as u8 == algo.fb_dst && fb_scale > 0.0 {
                        let fb_avg = (v.fb_hist[0] + v.fb_hist[1]) as f32 * 0.5;
                        phase_mod_10bit = phase_mod_10bit
                            .saturating_add((fb_avg * fb_scale * 16.0) as i32);
                    }

                    // Compute total log-domain attenuation (4.8 fixed point)
                    let mut eff_ol = op_patch.output_level as f32;
                    if !is_carrier {
                        // Brightness macro + per-voice MPE timbre/pressure modulate FM index
                        eff_ol = (eff_ol
                            + self.brightness * 18.0
                            + v.mpe_timbre * 14.0
                            + v.mpe_pressure * 10.0)
                            .clamp(0.0, 99.0);
                    }
                    let ol_atten = level_99_to_atten_4_8(eff_ol);
                    let eg_atten = level_99_to_atten_4_8(eg_lv);

                    // Key velocity sensitivity (`0..=7`)
                    let kvs = (op_patch.key_vel_sens as f32) * self.velocity_depth;
                    let vel_atten = (1.0 - v.velocity) * kvs * 115.0;

                    // Keyboard level scaling
                    let kls_db = Self::kbd_level_scale_db(v.note, op_patch);
                    let kls_atten = (-kls_db / 6.0206) * 256.0;

                    // LFO Amplitude Modulation (unipolar attenuation `0..1`)
                    let ams = AMS_OCTAVE_4_8[(op_patch.amp_mod_sens as usize).min(3)];
                    let lfo_unipolar = (0.5 - 0.5 * lfo_val) * amd_eff * v.lfo_delay_ramp;
                    let am_atten = ams * lfo_unipolar;

                    let total_atten = (ol_atten + eg_atten + vel_atten + kls_atten + am_atten)
                        .clamp(0.0, 4095.0) as u32;

                    let base_phase_10bit = (v.phases[op] * 1024.0) as i32;
                    let mod_phase = (base_phase_10bit.wrapping_add(phase_mod_10bit) & 0x3FF) as u32;

                    op_out[op] = eval_fm6_log_op(mod_phase, total_atten);
                }

                // Update 2-sample feedback history from fb_src
                let fb_new = op_out[algo.fb_src as usize];
                v.fb_hist[1] = v.fb_hist[0];
                v.fb_hist[0] = fb_new;

                if !any_carrier_alive {
                    v.active = false;
                    v.sleep_gate.sleep_now();
                    continue;
                }

                // Sum carrier outputs
                let mut voice_sum: i32 = 0;
                for op in 0..6 {
                    if (algo.carrier_mask & (1 << op)) != 0 {
                        voice_sum = voice_sum.saturating_add(op_out[op]);
                    }
                }

                let sample =
                    (voice_sum as f32) * carrier_norm * 0.52 * (1.0 + v.mpe_pressure * 0.35);
                if any_carrier_attacking {
                    v.sleep_gate.wake();
                } else if all_carriers_releasing_or_silent {
                    if !v.sleep_gate.update_sample(sample) {
                        v.active = false;
                        continue;
                    }
                } else if sample.abs() > v.sleep_gate.threshold() {
                    v.sleep_gate.wake();
                }
                let pan = v.pan * self.stereo_width;
                let gl = (0.7071 - pan * 0.28).clamp(0.25, 1.0);
                let gr = (0.7071 + pan * 0.28).clamp(0.25, 1.0);
                mix_l += sample * gl;
                mix_r += sample * gr;
            }

            // Apply selectable Output DAC Mode
            let (mut l, mut r) = match self.dac_mode {
                Fm6ProDacMode::Vintage12Bit => {
                    // Classic 12-bit signed quantization (2048 steps per half-wave)
                    let ql = (mix_l * 2048.0).round() * (1.0 / 2048.0);
                    let qr = (mix_r * 2048.0).round() * (1.0 / 2048.0);
                    // Gentle ~14 kHz analog reconstruction LPF
                    self.dac_lpf_l += self.dac_lpf_coeff * (ql - self.dac_lpf_l);
                    self.dac_lpf_r += self.dac_lpf_coeff * (qr - self.dac_lpf_r);
                    (self.dac_lpf_l, self.dac_lpf_r)
                }
                Fm6ProDacMode::Studio24Bit => (mix_l, mix_r),
            };

            // Optional stereo chorus
            let (cl, cr) = self.chorus.process(l, r, self.chorus_rate, self.chorus_mix);
            l = cl;
            r = cr;

            // Master gain + DC blocker + soft limiter (`peak <= 1.0`)
            let g = self.gain_smooth.next();
            l = soft_limit(self.dc_l.process(l * g));
            r = soft_limit(self.dc_r.process(r * g));

            out_l[s] = l;
            out_r[s] = r;
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn render_note(engine: &mut SympFm6ProEngine, note: u8, blocks: usize) -> (f32, f32) {
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note, velocity: 0.85 },
        }];
        let note_off = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOff { note },
        }];

        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..blocks {
            let evs: &[SympEvent] = if blk == 0 {
                &note_on
            } else if blk == blocks / 2 {
                &note_off
            } else {
                &[]
            };
            engine.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite sample detected!");
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
            }
        }
        let rms = (energy / (blocks as f32 * 128.0)).sqrt();
        (peak, rms)
    }

    #[test]
    fn all_32_algorithms_produce_finite_bounded_audible_audio() {
        let mut engine = SympFm6ProEngine::new(48_000.0);
        for alg in 0..32u32 {
            engine.reset();
            engine.load_preset(0);
            engine.set_param(0, alg as f32);
            // Ensure all operators are active so every algorithm carrier produces signal
            for op in 0..6u32 {
                engine.set_param(19 + op, 88.0);
            }
            let (peak, rms) = render_note(&mut engine, 60, 40);
            assert!(peak <= 1.0, "Algorithm {alg} exceeded peak 1.0: {peak}");
            assert!(rms > 0.005, "Algorithm {alg} too quiet: rms={rms}");
        }
    }

    #[test]
    fn all_64_presets_finite_bounded_audible_and_clean() {
        assert_eq!(FM6_PRO_PRESETS.len(), 64);
        let mut engine = SympFm6ProEngine::new(48_000.0);
        assert_eq!(engine.preset_count(), 64);

        for idx in 0..64 {
            engine.reset();
            engine.load_preset(idx);
            let meta = engine.preset_meta(idx);
            let (peak, rms) = render_note(&mut engine, 60, 160);
            assert!(
                peak <= 1.0,
                "Preset {idx} ('{}') exceeded peak 1.0: peak={peak}",
                meta.name
            );
            assert!(
                rms > 0.005,
                "Preset {idx} ('{}') too quiet: rms={rms}",
                meta.name
            );
        }
    }

    #[test]
    fn parameter_specs_round_trip_cleanly() {
        let mut engine = SympFm6ProEngine::new(48_000.0);
        let specs = engine.param_specs();
        assert!(specs.len() >= 24, "Expected at least 24 params, got {}", specs.len());
        for spec in specs {
            let val = if spec.is_stepped {
                spec.clamp((spec.min + spec.max) * 0.5)
            } else {
                spec.clamp(spec.min + (spec.max - spec.min) * 0.37)
            };
            engine.set_param(spec.id, val);
            let got = engine.get_param(spec.id);
            assert!(
                (got - val).abs() <= 1e-3,
                "Param {} ('{}') round-trip failed: set={val}, got={got}",
                spec.id,
                spec.name
            );
        }
    }

    #[test]
    fn syx_bulk_bank_4104_and_single_163_round_trip() {
        let mut bank_in = [FM6_PRO_PRESETS[0].patch; 32];
        for i in 0..32 {
            bank_in[i] = FM6_PRO_PRESETS[i].patch;
        }
        let encoded_bank = encode_fm6_syx_bank(&bank_in);
        assert_eq!(encoded_bank.len(), 4104);
        assert_eq!(encoded_bank[0], 0xF0);
        assert_eq!(encoded_bank[4103], 0xF7);

        let decoded_bank = parse_fm6_syx_bank(&encoded_bank).expect("valid 4104-byte bank");
        assert_eq!(decoded_bank.len(), 32);
        for i in 0..32 {
            assert_eq!(decoded_bank[i], bank_in[i], "Bank voice {i} mismatch after round-trip");
        }

        // Single-voice 163-byte round-trip
        let patch_in = FM6_PRO_PRESETS[42].patch;
        let encoded_single = encode_fm6_syx_single(&patch_in);
        assert_eq!(encoded_single.len(), 163);
        let decoded_single = parse_fm6_syx_bank(&encoded_single).expect("valid 163-byte single");
        assert_eq!(decoded_single.len(), 1);
        assert_eq!(decoded_single[0], patch_in);

        // Load parsed patch into engine and verify audio renders cleanly
        let mut engine = SympFm6ProEngine::new(48_000.0);
        engine.load_patch(&decoded_bank[8]);
        let (peak, rms) = render_note(&mut engine, 48, 32);
        assert!(peak <= 1.0 && rms > 0.005);
    }

    #[test]
    fn syx_parser_rejects_malformed_inputs_without_panicking() {
        assert!(parse_fm6_syx_bank(&[]).is_err());
        assert!(parse_fm6_syx_bank(&[0xF0, 0xF7]).is_err());
        assert!(parse_fm6_syx_bank(&vec![0u8; 4104]).is_err());
        assert!(parse_fm6_syx_bank(&vec![0xFFu8; 163]).is_err());

        // Corrupt checksum in valid 4104-byte bank
        let bank_in = [FM6_PRO_PRESETS[0].patch; 32];
        let mut corrupted = encode_fm6_syx_bank(&bank_in);
        corrupted[4102] ^= 0x01;
        assert!(parse_fm6_syx_bank(&corrupted).is_err());

        // Corrupt footer in valid 4104-byte bank
        let mut bad_footer = encode_fm6_syx_bank(&bank_in);
        bad_footer[4103] = 0x00;
        assert!(parse_fm6_syx_bank(&bad_footer).is_err());

        // Corrupt checksum in valid 163-byte single voice
        let mut bad_single = encode_fm6_syx_single(&FM6_PRO_PRESETS[0].patch);
        bad_single[161] ^= 0x04;
        assert!(parse_fm6_syx_bank(&bad_single).is_err());
    }

    #[test]
    fn zero_forbidden_trademarks_in_all_public_strings() {
        const FORBIDDEN: &[&str] = &[
            "yamaha", "dx7", "tx81z", "dx1", "dx5", "tx802", "sy77", "sy99",
            "roland", "moog", "prophet", "korg", "fender", "rhodes", "wurlitzer",
            "swam", "modo", "juno", "les paul", "p-bass", "j-bass", "miles",
            "marshall", "ampeg", "suitcase", "hammond", "b3", "clavinet", "hohner",
        ];

        let check = |label: &str, text: &str| {
            let lower = text.to_ascii_lowercase();
            for &bad in FORBIDDEN {
                assert!(
                    !lower.contains(bad),
                    "Forbidden trademark '{bad}' found in {label}: '{text}'"
                );
            }
        };

        let engine = SympFm6ProEngine::new(48_000.0);
        check("instrument_id", engine.instrument_id());
        check("display_name", engine.display_name());
        check("category", engine.category());

        for spec in engine.param_specs() {
            check("param.name", spec.name);
            check("param.group", spec.group);
        }

        for idx in 0..engine.preset_count() {
            let meta = engine.preset_meta(idx);
            check("preset.name", meta.name);
            check("preset.category", meta.category);
            check("preset.author", meta.author);
            let short = FM6_PRO_PRESETS[idx].patch.name_str();
            check("patch.name", &short);
        }
    }

    #[test]
    fn bit_deterministic_across_reset() {
        let mut a = SympFm6ProEngine::new(48_000.0);
        let mut b = SympFm6ProEngine::new(48_000.0);
        a.load_preset(61); // Orbital Sci-Fi Pulse (uses S&H LFO!)
        b.load_preset(61);

        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 },
        }];
        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        let mut bl = [0.0_f32; 256];
        let mut br = [0.0_f32; 256];

        a.process(&evs, &mut al, &mut ar);
        // Dirty state then reset
        a.reset();
        a.process(&evs, &mut al, &mut ar);
        b.process(&evs, &mut bl, &mut br);

        assert_eq!(al, bl, "Left channel not bit-deterministic after reset()");
        assert_eq!(ar, br, "Right channel not bit-deterministic after reset()");
    }

    #[test]
    fn sample_rate_invariance_48k_vs_96k() {
        let mut e48 = SympFm6ProEngine::new(48_000.0);
        let mut e96 = SympFm6ProEngine::new(96_000.0);
        e48.load_preset(0);
        e96.load_preset(0);
        // Disable chorus so we compare core FM synthesis + EG + DAC timing directly
        e48.set_param(25, 0.0);
        e96.set_param(25, 0.0);

        // Render identical wall-clock duration (~200 ms): 150 blocks @ 48k vs 300 blocks @ 96k
        let (p48, rms48) = render_note(&mut e48, 60, 150);
        let (p96, rms96) = render_note(&mut e96, 60, 300);

        assert!(p48 <= 1.0 && p96 <= 1.0);
        assert!(rms48 > 0.01 && rms96 > 0.01);
        let ratio = (rms48 / rms96).max(rms96 / rms48);
        assert!(
            ratio < 1.15,
            "48k vs 96k RMS diverged too much: rms48={rms48}, rms96={rms96}, ratio={ratio}"
        );
    }

    #[test]
    fn dac_modes_vintage_vs_studio_render_cleanly() {
        let mut vintage = SympFm6ProEngine::new(48_000.0);
        let mut studio = SympFm6ProEngine::new(48_000.0);
        vintage.load_preset(0);
        studio.load_preset(0);
        vintage.set_param(2, 0.0); // Vintage12Bit
        studio.set_param(2, 1.0);  // Studio24Bit

        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 72, velocity: 0.9 },
        }];
        let mut vl = [0.0_f32; 256];
        let mut vr = [0.0_f32; 256];
        let mut sl = [0.0_f32; 256];
        let mut sr = [0.0_f32; 256];

        vintage.process(&evs, &mut vl, &mut vr);
        studio.process(&evs, &mut sl, &mut sr);

        let mut diff = 0.0_f32;
        for i in 0..256 {
            assert!(vl[i].is_finite() && sl[i].is_finite());
            diff += (vl[i] - sl[i]).abs();
        }
        assert!(diff > 1e-4, "Vintage12Bit and Studio24Bit should produce distinct output");
    }

    #[test]
    fn voice_sleep_gate_sleeps_after_decay_and_wakes_on_note_on() {
        let mut engine = SympFm6ProEngine::new(48_000.0);
        let mut patch = *engine.current_patch();
        for op in &mut patch.ops {
            op.rates = [99, 90, 90, 90];
            op.levels = [99, 0, 0, 0];
        }
        engine.load_patch(&patch);
        engine.set_param(25, 0.0); // Chorus off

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

        // Render ~300 ms without NoteOff: zero-sustain FM pluck must decay and sleep automatically
        for _ in 0..56 {
            engine.process(&[], &mut l, &mut r);
        }
        assert_eq!(
            engine.active_voice_count(),
            0,
            "Zero-sustain FM6 voice should be gated asleep after decay"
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
    fn fm6_pro_scl_microtuning_shifts_pitch_accurately_zero_alloc() {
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
            let mut engine = SympFm6ProEngine::new(sr);
            let mut patch = *engine.current_patch();
            patch.algorithm = 31; // All 6 operators are carriers (pure sine)
            patch.feedback = 0;
            patch.transpose = 0;
            patch.lfo_pmd = 0;
            patch.lfo_amd = 0;
            patch.pitch_eg_levels = [50, 50, 50, 50];
            for (i, op) in patch.ops.iter_mut().enumerate() {
                op.osc_mode = 0;
                op.freq_coarse = 1;
                op.freq_fine = 0;
                op.detune = 0; // Neutral detune
                op.rates = [99, 99, 99, 50];
                op.levels = [99, 99, 99, 0];
                op.output_level = if i == 0 { 99 } else { 0 };
            }
            engine.load_patch(&patch);
            engine.set_param(25, 0.0); // Chorus off
            engine.set_param(27, 0.0); // Stereo width 0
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
            crate::tests::assert_zero_allocs("fm6_pro_scl", || {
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
    fn fm6_pro_mpe_per_note_expression_isolation_zero_alloc() {
        let sr = 48_000.0_f32;
        let setup = |engine: &mut SympFm6ProEngine| {
            engine.load_preset(0);
            engine.set_param(25, 0.0); // Chorus off
            engine.set_param(27, 0.0); // Stereo width 0
            engine.reset();
        };

        // 1. Voice-level isolation + zero-alloc check
        let mut engine = SympFm6ProEngine::new(sr);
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
        crate::tests::assert_zero_allocs("fm6_pro_mpe", || {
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

        // 2. Audio-level isolation
        let mut eng_base = SympFm6ProEngine::new(sr);
        let mut eng_other = SympFm6ProEngine::new(sr);
        let mut eng_target = SympFm6ProEngine::new(sr);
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
}
