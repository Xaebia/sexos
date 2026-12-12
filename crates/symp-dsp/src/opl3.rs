//! SYMP DualOp 8 — Clean-Room 8-Waveform 2-Op / 4-Op Log-Domain FM Synthesizer (`opl3.rs`).
//!
//! Architecture:
//! - Authentic log-domain integer FM operator core (zero hardware multiplications in operator
//!   evaluation):
//!   - 256-entry quarter-wave base-2 log-sine attenuation table (4.8 fixed-point)
//!   - 256-entry base-2 exponential lookup table
//!   - All 8 classic hardware waveforms (`OplWave`):
//!     `0: Sine`, `1: HalfSine`, `2: AbsSine`, `3: QuarterSine`,
//!     `4: AltSine`, `5: CamelSine`, `6: Square`, `7: DerivedSaw` (exponential log-sawtooth)
//! - 8 polyphonic voices supporting both 2-Op (`TwoOpFm`, `TwoOpAdd`) and all 4 classic 4-Op
//!   topologies (`FourOpFmFm`, `FourOpAmFm`, `FourOpFmAm`, `FourOpAmAm`)
//! - Operator-1 2-sample self-feedback (`0..=7`), hardware multipliers (`0.5x..15x`),
//!   Key Scale Level (`KSL`), Key Scale Rate (`KSR`), `Sustaining` vs `Percussive` EG mode,
//!   hardware Tremolo (`3.7 Hz`, `1.0 dB` / `4.8 dB`), hardware Vibrato (`6.1 Hz`, `7 c` / `14 c`),
//!   and hard/soft stereo panning + polyphonic voice spread
//! - Internal classic `49,716 Hz` clock resampled via 4-point cubic Hermite interpolation for
//!   strict sample-rate invariance across 48 kHz and 96 kHz
//! - 40 trademark-clean factory presets (`OPL3_PRESETS`)
//!
//! Hard real-time invariants:
//! - Zero external dependencies beyond `symp-model`
//! - Zero heap allocations inside `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, `reset()`
//! - Bit-deterministic across `reset()`, finite & bounded (`peak <= 1.0`)

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::SrDcBlocker;
use crate::space::soft_limit;

pub const OPL3_MAX_VOICES: usize = 8;
pub const OPL3_PARAM_COUNT: usize = 28;
pub const OPL3_PRESET_COUNT: usize = 40;

/// Classic 16-bit PC FM internal clock rate (14.31818 MHz / 288 ≈ 49,716 Hz).
pub const OPL3_NATIVE_RATE_HZ: f32 = 49_716.0;

// ============================================================================
// Bit-Exact Log-Domain Lookup Tables (Zero-Multiplier Operator Core)
// ============================================================================

/// 256-entry quarter-wave base-2 log-sine attenuation table in 4.8 fixed-point:
/// `round(-log2(sin((i + 0.5) * PI / 512)) * 256)`.
const LOG_SIN_TBL: [u16; 256] = [
    2137, 1731, 1543, 1419, 1326, 1252, 1190, 1137, 1091, 1050, 1013,  979,  949,  920,  894,  869,
     846,  825,  804,  785,  767,  749,  732,  717,  701,  687,  672,  659,  646,  633,  621,  609,
     598,  587,  576,  566,  556,  546,  536,  527,  518,  509,  501,  492,  484,  476,  468,  461,
     453,  446,  439,  432,  425,  418,  411,  405,  399,  392,  386,  380,  375,  369,  363,  358,
     352,  347,  341,  336,  331,  326,  321,  316,  311,  307,  302,  297,  293,  289,  284,  280,
     276,  271,  267,  263,  259,  255,  251,  248,  244,  240,  236,  233,  229,  226,  222,  219,
     215,  212,  209,  205,  202,  199,  196,  193,  190,  187,  184,  181,  178,  175,  172,  169,
     167,  164,  161,  159,  156,  153,  151,  148,  146,  143,  141,  138,  136,  134,  131,  129,
     127,  125,  122,  120,  118,  116,  114,  112,  110,  108,  106,  104,  102,  100,   98,   96,
      94,   92,   91,   89,   87,   85,   83,   82,   80,   78,   77,   75,   74,   72,   70,   69,
      67,   66,   64,   63,   62,   60,   59,   57,   56,   55,   53,   52,   51,   49,   48,   47,
      46,   45,   43,   42,   41,   40,   39,   38,   37,   36,   35,   34,   33,   32,   31,   30,
      29,   28,   27,   26,   25,   24,   23,   23,   22,   21,   20,   20,   19,   18,   17,   17,
      16,   15,   15,   14,   13,   13,   12,   12,   11,   10,   10,    9,    9,    8,    8,    7,
       7,    7,    6,    6,    5,    5,    5,    4,    4,    4,    3,    3,    3,    2,    2,    2,
       2,    1,    1,    1,    1,    1,    1,    1,    0,    0,    0,    0,    0,    0,    0,    0,
];

/// 256-entry base-2 exponential lookup table: `round(2^(-i / 256) * 4095)`.
const EXP_POW_TBL: [u16; 256] = [
    4095, 4084, 4073, 4062, 4051, 4040, 4029, 4018, 4007, 3996, 3986, 3975, 3964, 3953, 3943, 3932,
    3921, 3911, 3900, 3890, 3879, 3869, 3858, 3848, 3837, 3827, 3817, 3806, 3796, 3786, 3776, 3765,
    3755, 3745, 3735, 3725, 3715, 3705, 3695, 3685, 3675, 3665, 3655, 3645, 3635, 3625, 3615, 3606,
    3596, 3586, 3577, 3567, 3557, 3548, 3538, 3528, 3519, 3509, 3500, 3490, 3481, 3472, 3462, 3453,
    3443, 3434, 3425, 3416, 3406, 3397, 3388, 3379, 3370, 3361, 3351, 3342, 3333, 3324, 3315, 3306,
    3297, 3289, 3280, 3271, 3262, 3253, 3244, 3236, 3227, 3218, 3209, 3201, 3192, 3183, 3175, 3166,
    3158, 3149, 3141, 3132, 3124, 3115, 3107, 3098, 3090, 3082, 3073, 3065, 3057, 3048, 3040, 3032,
    3024, 3016, 3007, 2999, 2991, 2983, 2975, 2967, 2959, 2951, 2943, 2935, 2927, 2919, 2911, 2903,
    2896, 2888, 2880, 2872, 2864, 2857, 2849, 2841, 2834, 2826, 2818, 2811, 2803, 2795, 2788, 2780,
    2773, 2765, 2758, 2750, 2743, 2736, 2728, 2721, 2713, 2706, 2699, 2691, 2684, 2677, 2670, 2662,
    2655, 2648, 2641, 2634, 2627, 2620, 2612, 2605, 2598, 2591, 2584, 2577, 2570, 2563, 2557, 2550,
    2543, 2536, 2529, 2522, 2515, 2509, 2502, 2495, 2488, 2481, 2475, 2468, 2461, 2455, 2448, 2442,
    2435, 2428, 2422, 2415, 2409, 2402, 2396, 2389, 2383, 2376, 2370, 2363, 2357, 2351, 2344, 2338,
    2332, 2325, 2319, 2313, 2307, 2300, 2294, 2288, 2282, 2276, 2269, 2263, 2257, 2251, 2245, 2239,
    2233, 2227, 2221, 2215, 2209, 2203, 2197, 2191, 2185, 2179, 2173, 2167, 2161, 2156, 2150, 2144,
    2138, 2132, 2127, 2121, 2115, 2109, 2104, 2098, 2092, 2087, 2081, 2075, 2070, 2064, 2059, 2053,
];

/// Authentic hardware frequency multipliers doubled (so index 0 = 0.5x, 1 = 1x, ..., 15 = 15x).
const MULT_DOUBLED: [u32; 16] = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 20, 24, 24, 30, 30];

/// Hardware envelope increment fractional patterns (8-step cycle).
const EG_INC_PATTERN: [[u32; 8]; 8] = [
    [0, 1, 0, 1, 0, 1, 0, 1],
    [0, 1, 0, 1, 1, 1, 0, 1],
    [0, 1, 1, 1, 0, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 2, 1, 1, 1, 2],
    [1, 2, 1, 2, 1, 2, 1, 2],
    [1, 2, 2, 2, 1, 2, 2, 2],
];

/// Authentic KSL base attenuation table (16 F-num MSBs, scaled in 0.75 dB / 2 units).
const KSL_ROM: [u32; 16] = [
    0, 32, 40, 45, 48, 51, 53, 55, 56, 58, 59, 60, 61, 62, 63, 64,
];

/// Per-voice deterministic stereo spread positions.
const VOICE_PAN_SPREAD: [f32; OPL3_MAX_VOICES] = [-0.95, 0.95, -0.65, 0.65, -0.35, 0.35, -0.15, 0.15];

// ============================================================================
// Public Hardware Enums & Log-Domain Waveform Evaluator
// ============================================================================

/// All 8 authentic 16-bit PC FM log-domain waveforms.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OplWave {
    /// 0: Full 4-quadrant sine wave.
    Sine = 0,
    /// 1: Positive half-wave rectified sine (second half silent).
    HalfSine = 1,
    /// 2: Full-wave rectified sine (`|sin|`).
    AbsSine = 2,
    /// 3: First & third quarter-sine pulses (second & fourth quarters silent).
    QuarterSine = 3,
    /// 4: Double-frequency sine in first half, silent in second half.
    AltSine = 4,
    /// 5: Double-frequency rectified sine in first half, silent in second half.
    CamelSine = 5,
    /// 6: Classic silicon square wave (scaled cleanly through log-domain attenuation).
    Square = 6,
    /// 7: Authentic exponential derived-log-sawtooth (phase fed directly into exp table).
    DerivedSaw = 7,
}

impl OplWave {
    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        match v & 7 {
            0 => Self::Sine,
            1 => Self::HalfSine,
            2 => Self::AbsSine,
            3 => Self::QuarterSine,
            4 => Self::AltSine,
            5 => Self::CamelSine,
            6 => Self::Square,
            _ => Self::DerivedSaw,
        }
    }
}

/// Voice connection topology (2-Op & all 4 classic 4-Op connection modes).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opl3Topology {
    /// 2-Op FM: `Op1 -> Op2 -> Out`
    TwoOpFm = 0,
    /// 2-Op Additive: `Op1 + Op2 -> Out`
    TwoOpAdd = 1,
    /// 4-Op FM-FM (conn 0-0): `Op1 -> Op2 -> Op3 -> Op4 -> Out`
    FourOpFmFm = 2,
    /// 4-Op AM-FM (conn 1-0): `Op1 + (Op2 -> Op3 -> Op4) -> Out`
    FourOpAmFm = 3,
    /// 4-Op FM-AM (conn 0-1): `(Op1 -> Op2) + (Op3 -> Op4) -> Out`
    FourOpFmAm = 4,
    /// 4-Op AM-AM (conn 1-1): `Op1 + (Op2 -> Op3) + Op4 -> Out`
    FourOpAmAm = 5,
}

impl Opl3Topology {
    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::TwoOpFm,
            1 => Self::TwoOpAdd,
            2 => Self::FourOpFmFm,
            3 => Self::FourOpAmFm,
            4 => Self::FourOpFmAm,
            _ => Self::FourOpAmAm,
        }
    }

    #[inline]
    pub const fn is_four_op(self) -> bool {
        (self as u8) >= 2
    }

    /// Returns whether operator `op_idx` (`0..4`) is an audio carrier (outputs to mix).
    #[inline]
    pub const fn is_carrier(self, op_idx: usize) -> bool {
        match self {
            Self::TwoOpFm => op_idx == 1,
            Self::TwoOpAdd => op_idx == 0 || op_idx == 1,
            Self::FourOpFmFm => op_idx == 3,
            Self::FourOpAmFm => op_idx == 0 || op_idx == 3,
            Self::FourOpFmAm => op_idx == 1 || op_idx == 3,
            Self::FourOpAmAm => op_idx == 0 || op_idx == 2 || op_idx == 3,
        }
    }
}

/// Evaluate one log-domain operator sample for any of the 8 `OplWave` shapes with zero multiplies.
///
/// - `wave`: waveform `0..=7`
/// - `phase_10`: 10-bit phase index (`0..1023`)
/// - `att_10`: 10-bit total attenuation (`0..=1023`, 0 = full level, 1023 = silence)
/// Returns 14-bit signed output in `[-8190..=8190]`.
#[inline]
pub fn eval_opl3_wave(wave: OplWave, phase_10: u32, att_10: u32) -> i32 {
    let p = phase_10 & 0x3FF;
    let att_12 = att_10.min(1023) << 2;

    let (neg, log_val): (bool, u32) = match wave {
        OplWave::Sine => {
            let neg = (p & 0x200) != 0;
            let q = (p & 0xFF) as usize;
            let idx = if (p & 0x100) != 0 { 255 - q } else { q };
            (neg, LOG_SIN_TBL[idx] as u32)
        }
        OplWave::HalfSine => {
            if (p & 0x200) != 0 {
                return 0;
            }
            let q = (p & 0xFF) as usize;
            let idx = if (p & 0x100) != 0 { 255 - q } else { q };
            (false, LOG_SIN_TBL[idx] as u32)
        }
        OplWave::AbsSine => {
            let q = (p & 0xFF) as usize;
            let idx = if (p & 0x100) != 0 { 255 - q } else { q };
            (false, LOG_SIN_TBL[idx] as u32)
        }
        OplWave::QuarterSine => {
            if (p & 0x100) != 0 {
                return 0;
            }
            let idx = (p & 0xFF) as usize;
            (false, LOG_SIN_TBL[idx] as u32)
        }
        OplWave::AltSine => {
            if (p & 0x200) != 0 {
                return 0;
            }
            let p2 = (p & 0x1FF) << 1;
            let neg = (p2 & 0x200) != 0;
            let q = (p2 & 0xFF) as usize;
            let idx = if (p2 & 0x100) != 0 { 255 - q } else { q };
            (neg, LOG_SIN_TBL[idx] as u32)
        }
        OplWave::CamelSine => {
            if (p & 0x200) != 0 {
                return 0;
            }
            let p2 = (p & 0x1FF) << 1;
            let q = (p2 & 0xFF) as usize;
            let idx = if (p2 & 0x100) != 0 { 255 - q } else { q };
            (false, LOG_SIN_TBL[idx] as u32)
        }
        OplWave::Square => {
            let neg = (p & 0x200) != 0;
            (neg, 0)
        }
        OplWave::DerivedSaw => {
            if (p & 0x200) == 0 {
                // Positive half: exponential decay from +1.0 toward 0
                (false, (p & 0x1FF) << 3)
            } else {
                // Negative half: exponential fall from 0 toward -1.0
                (true, (511 - (p & 0x1FF)) << 3)
            }
        }
    };

    let total_att = log_val + att_12;
    let shift = total_att >> 8;
    if shift >= 13 {
        return 0;
    }
    let mag = ((EXP_POW_TBL[(total_att & 0xFF) as usize] >> shift) as i32) << 1;
    if neg { -mag } else { mag }
}

// ============================================================================
// Preset & Operator Definitions
// ============================================================================

/// Hardware register-level operator configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Opl3OpParams {
    /// Waveform `0..=7`.
    pub wave: OplWave,
    /// Frequency multiplier index `0..=15` (`0.5x..15x`).
    pub mult: u8,
    /// Total Level attenuation `0..=63` (`0` = max volume, `63` = -47.25 dB).
    pub tl: u8,
    /// Key Scale Level `0..=3` (`0`, `1.5`, `3.0`, `6.0` dB/oct).
    pub ksl: u8,
    /// Attack Rate `0..=15`.
    pub ar: u8,
    /// Decay Rate `0..=15`.
    pub dr: u8,
    /// Sustain Level `0..=15` (`0` = 0 dB, `15` = 93 dB silence).
    pub sl: u8,
    /// Release Rate `0..=15`.
    pub rr: u8,
    /// Sustaining (`true`) vs Percussive (`false`) envelope mode.
    pub sustaining: bool,
    /// Key Scale Rate enable.
    pub ksr: bool,
    /// Hardware Tremolo (AM) enable for this operator.
    pub am: bool,
    /// Hardware Vibrato (PM) enable for this operator.
    pub vib: bool,
}

impl Opl3OpParams {
    pub const fn new(
        wave: OplWave,
        mult: u8,
        tl: u8,
        ksl: u8,
        ar: u8,
        dr: u8,
        sl: u8,
        rr: u8,
        sustaining: bool,
        ksr: bool,
        am: bool,
        vib: bool,
    ) -> Self {
        Self {
            wave,
            mult,
            tl,
            ksl,
            ar,
            dr,
            sl,
            rr,
            sustaining,
            ksr,
            am,
            vib,
        }
    }

    pub const fn silent() -> Self {
        Self::new(OplWave::Sine, 1, 63, 0, 15, 0, 15, 15, false, false, false, false)
    }
}

/// Complete DualOp 8 factory patch definition.
#[derive(Debug, Clone, Copy)]
pub struct Opl3Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub topology: Opl3Topology,
    /// Operator-1 self-feedback `0..=7`.
    pub feedback: u8,
    pub ops: [Opl3OpParams; 4],
    /// Global tremolo depth: `false` = 1.0 dB, `true` = 4.8 dB.
    pub tremolo_deep: bool,
    /// Global vibrato depth: `false` = 7 cents, `true` = 14 cents.
    pub vibrato_deep: bool,
    /// Subtle 4-op pair detune in semitones (`-0.5..=0.5`).
    pub detune_4op: f32,
    /// Default stereo pan (`-1.0..=1.0`).
    pub pan: f32,
    /// Default polyphonic stereo spread (`0.0..=1.0`).
    pub spread: f32,
    /// Output makeup gain (`0.5..=1.4`).
    pub gain: f32,
}

// ============================================================================
// 40 Iconic Trademark-Clean Factory Presets
// ============================================================================

const W_SIN: OplWave = OplWave::Sine;
const W_HLF: OplWave = OplWave::HalfSine;
const W_ABS: OplWave = OplWave::AbsSine;
const W_QTR: OplWave = OplWave::QuarterSine;
const W_ALT: OplWave = OplWave::AltSine;
const W_CML: OplWave = OplWave::CamelSine;
const W_SQR: OplWave = OplWave::Square;
const W_SAW: OplWave = OplWave::DerivedSaw;

const T_2FM: Opl3Topology = Opl3Topology::TwoOpFm;
const T_2AD: Opl3Topology = Opl3Topology::TwoOpAdd;
const T_4FF: Opl3Topology = Opl3Topology::FourOpFmFm;
const T_4AF: Opl3Topology = Opl3Topology::FourOpAmFm;
const T_4FA: Opl3Topology = Opl3Topology::FourOpFmAm;
const T_4AA: Opl3Topology = Opl3Topology::FourOpAmAm;

pub const OPL3_PRESETS: [Opl3Preset; OPL3_PRESET_COUNT] = [
    // 0: 4-Op Metal Guitar
    Opl3Preset {
        name: "4-Op Metal Guitar",
        category: "Guitar",
        topology: T_4FA,
        feedback: 6,
        ops: [
            Opl3OpParams::new(W_SAW, 1, 14, 1, 15, 5, 3, 7, true, true, false, false),
            Opl3OpParams::new(W_HLF, 1, 4, 0, 15, 4, 2, 7, true, true, false, false),
            Opl3OpParams::new(W_ABS, 2, 18, 1, 15, 6, 4, 8, true, true, false, false),
            Opl3OpParams::new(W_SAW, 1, 2, 0, 15, 4, 3, 7, true, true, false, true),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.08,
        pan: 0.0,
        spread: 0.35,
        gain: 0.88,
    },
    // 1: Gritty Synth Bass
    Opl3Preset {
        name: "Gritty Synth Bass",
        category: "Bass",
        topology: T_2FM,
        feedback: 5,
        ops: [
            Opl3OpParams::new(W_SAW, 1, 12, 1, 15, 7, 4, 9, true, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 2, 0, 15, 5, 2, 8, true, false, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.10,
        gain: 0.95,
    },
    // 2: Dungeon Organ
    Opl3Preset {
        name: "Dungeon Organ",
        category: "Organ",
        topology: T_4AA,
        feedback: 3,
        ops: [
            Opl3OpParams::new(W_SIN, 1, 6, 0, 13, 2, 1, 7, true, false, true, false),
            Opl3OpParams::new(W_ABS, 2, 22, 1, 13, 3, 2, 7, true, false, false, false),
            Opl3OpParams::new(W_HLF, 2, 8, 1, 13, 2, 1, 7, true, false, false, true),
            Opl3OpParams::new(W_SIN, 4, 12, 2, 12, 2, 2, 7, true, false, true, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.04,
        pan: 0.0,
        spread: 0.40,
        gain: 0.85,
    },
    // 3: Fantasy Harp
    Opl3Preset {
        name: "Fantasy Harp",
        category: "Pluck",
        topology: T_2FM,
        feedback: 2,
        ops: [
            Opl3OpParams::new(W_HLF, 2, 18, 1, 15, 7, 6, 6, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 3, 0, 15, 5, 4, 5, false, true, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.55,
        gain: 0.95,
    },
    // 4: Retro Brass Fanfare
    Opl3Preset {
        name: "Retro Brass Fanfare",
        category: "Brass",
        topology: T_4FA,
        feedback: 5,
        ops: [
            Opl3OpParams::new(W_HLF, 1, 15, 1, 10, 5, 2, 7, true, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 4, 0, 11, 3, 1, 7, true, false, false, true),
            Opl3OpParams::new(W_SIN, 2, 20, 1, 9, 5, 3, 7, true, true, false, false),
            Opl3OpParams::new(W_HLF, 1, 6, 0, 10, 3, 2, 7, true, false, false, true),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.07,
        pan: 0.0,
        spread: 0.45,
        gain: 0.88,
    },
    // 5: Glass Bell
    Opl3Preset {
        name: "Glass Bell",
        category: "Bells",
        topology: T_4FA,
        feedback: 1,
        ops: [
            Opl3OpParams::new(W_SIN, 7, 16, 2, 15, 6, 5, 5, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 4, 0, 15, 4, 3, 4, false, true, false, false),
            Opl3OpParams::new(W_HLF, 3, 22, 1, 15, 7, 6, 5, false, true, false, false),
            Opl3OpParams::new(W_SIN, 2, 10, 1, 15, 5, 4, 4, false, true, true, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.03,
        pan: 0.0,
        spread: 0.65,
        gain: 0.90,
    },
    // 6: Cyber Pad
    Opl3Preset {
        name: "Cyber Pad",
        category: "Pad",
        topology: T_4FA,
        feedback: 4,
        ops: [
            Opl3OpParams::new(W_SAW, 1, 20, 1, 8, 3, 2, 5, true, false, true, true),
            Opl3OpParams::new(W_SIN, 1, 5, 0, 9, 2, 1, 5, true, false, true, true),
            Opl3OpParams::new(W_ALT, 2, 24, 1, 8, 4, 2, 5, true, false, false, true),
            Opl3OpParams::new(W_HLF, 1, 6, 0, 9, 2, 1, 5, true, false, true, true),
        ],
        tremolo_deep: false,
        vibrato_deep: true,
        detune_4op: 0.14,
        pan: 0.0,
        spread: 0.75,
        gain: 0.85,
    },
    // 7: Slap Bass 16
    Opl3Preset {
        name: "Slap Bass 16",
        category: "Bass",
        topology: T_4FF,
        feedback: 5,
        ops: [
            Opl3OpParams::new(W_ABS, 3, 18, 1, 15, 9, 8, 9, false, true, false, false),
            Opl3OpParams::new(W_SAW, 1, 16, 1, 15, 7, 5, 8, true, true, false, false),
            Opl3OpParams::new(W_SIN, 2, 22, 0, 15, 8, 6, 8, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 2, 0, 15, 5, 3, 8, true, false, false, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.15,
        gain: 0.95,
    },
    // 8: PC Grand Piano
    Opl3Preset {
        name: "PC Grand Piano",
        category: "Keys",
        topology: T_4FA,
        feedback: 3,
        ops: [
            Opl3OpParams::new(W_SIN, 2, 20, 2, 15, 7, 6, 6, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 4, 1, 15, 4, 4, 5, false, true, false, false),
            Opl3OpParams::new(W_HLF, 3, 24, 2, 15, 8, 7, 6, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 7, 1, 15, 5, 5, 5, false, true, false, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.02,
        pan: 0.0,
        spread: 0.35,
        gain: 0.92,
    },
    // 9: Woodland Flute
    Opl3Preset {
        name: "Woodland Flute",
        category: "Winds",
        topology: T_2FM,
        feedback: 2,
        ops: [
            Opl3OpParams::new(W_SIN, 2, 26, 1, 9, 4, 3, 7, true, false, false, true),
            Opl3OpParams::new(W_SIN, 1, 3, 0, 10, 2, 1, 7, true, false, true, true),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.25,
        gain: 0.95,
    },
    // 10: Baroque Violin
    Opl3Preset {
        name: "Baroque Violin",
        category: "Strings",
        topology: T_4FA,
        feedback: 4,
        ops: [
            Opl3OpParams::new(W_HLF, 1, 18, 1, 8, 3, 2, 6, true, false, false, true),
            Opl3OpParams::new(W_SAW, 1, 6, 0, 9, 2, 1, 6, true, false, true, true),
            Opl3OpParams::new(W_SIN, 2, 24, 1, 8, 4, 2, 6, true, false, false, true),
            Opl3OpParams::new(W_HLF, 1, 8, 0, 9, 2, 2, 6, true, false, false, true),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.05,
        pan: 0.0,
        spread: 0.40,
        gain: 0.88,
    },
    // 11: Chamber Oboe
    Opl3Preset {
        name: "Chamber Oboe",
        category: "Winds",
        topology: T_2FM,
        feedback: 3,
        ops: [
            Opl3OpParams::new(W_ALT, 2, 16, 1, 11, 4, 2, 7, true, true, false, true),
            Opl3OpParams::new(W_QTR, 1, 4, 0, 12, 3, 1, 7, true, false, false, true),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.25,
        gain: 0.95,
    },
    // 12: Island Steel Drum
    Opl3Preset {
        name: "Island Steel Drum",
        category: "Percussion",
        topology: T_4FA,
        feedback: 3,
        ops: [
            Opl3OpParams::new(W_CML, 3, 17, 1, 15, 8, 7, 6, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 3, 0, 15, 6, 5, 6, false, true, false, false),
            Opl3OpParams::new(W_HLF, 2, 20, 1, 15, 9, 8, 6, false, true, false, false),
            Opl3OpParams::new(W_SIN, 2, 11, 1, 15, 7, 6, 6, false, true, false, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.04,
        pan: 0.0,
        spread: 0.50,
        gain: 0.92,
    },
    // 13: Orchestral Timpani
    Opl3Preset {
        name: "Orchestral Timpani",
        category: "Percussion",
        topology: T_2FM,
        feedback: 5,
        ops: [
            Opl3OpParams::new(W_SIN, 0, 12, 0, 15, 7, 7, 6, false, false, false, false),
            Opl3OpParams::new(W_SIN, 1, 2, 0, 15, 5, 6, 5, false, false, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.30,
        gain: 0.98,
    },
    // 14: Sci-Fi Laser
    Opl3Preset {
        name: "Sci-Fi Laser",
        category: "FX",
        topology: T_4FF,
        feedback: 7,
        ops: [
            Opl3OpParams::new(W_SAW, 5, 10, 0, 15, 8, 6, 8, false, true, false, true),
            Opl3OpParams::new(W_QTR, 3, 12, 0, 15, 7, 5, 8, false, true, true, true),
            Opl3OpParams::new(W_CML, 2, 14, 0, 15, 7, 6, 7, false, true, false, true),
            Opl3OpParams::new(W_SAW, 1, 3, 0, 15, 6, 5, 7, false, false, false, true),
        ],
        tremolo_deep: true,
        vibrato_deep: true,
        detune_4op: 0.25,
        pan: 0.0,
        spread: 0.80,
        gain: 0.85,
    },
    // 15: Industrial Percussion
    Opl3Preset {
        name: "Industrial Percussion",
        category: "Percussion",
        topology: T_4FF,
        feedback: 7,
        ops: [
            Opl3OpParams::new(W_SQR, 7, 6, 0, 15, 9, 8, 9, false, false, false, false),
            Opl3OpParams::new(W_SAW, 5, 10, 0, 15, 8, 7, 9, false, false, false, false),
            Opl3OpParams::new(W_QTR, 11, 12, 0, 15, 9, 8, 9, false, false, false, false),
            Opl3OpParams::new(W_SAW, 1, 3, 0, 15, 7, 7, 8, false, false, false, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.18,
        pan: 0.0,
        spread: 0.45,
        gain: 0.88,
    },
    // 16: Power Chord Crunch
    Opl3Preset {
        name: "Power Chord Crunch",
        category: "Guitar",
        topology: T_4FF,
        feedback: 7,
        ops: [
            Opl3OpParams::new(W_SAW, 1, 14, 1, 15, 4, 2, 7, true, true, false, false),
            Opl3OpParams::new(W_SQR, 3, 20, 1, 15, 5, 3, 7, true, true, false, false),
            Opl3OpParams::new(W_HLF, 2, 18, 1, 15, 4, 2, 7, true, true, false, false),
            Opl3OpParams::new(W_SAW, 1, 3, 0, 15, 3, 2, 7, true, false, false, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.06,
        pan: 0.0,
        spread: 0.35,
        gain: 0.86,
    },
    // 17: Acid Saw Bass
    Opl3Preset {
        name: "Acid Saw Bass",
        category: "Bass",
        topology: T_2FM,
        feedback: 6,
        ops: [
            Opl3OpParams::new(W_ABS, 2, 10, 1, 15, 8, 5, 8, true, true, false, false),
            Opl3OpParams::new(W_SAW, 1, 2, 0, 15, 5, 3, 8, true, false, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.10,
        gain: 0.92,
    },
    // 18: Cathedral Pipe Organ
    Opl3Preset {
        name: "Cathedral Pipe Organ",
        category: "Organ",
        topology: T_4AA,
        feedback: 2,
        ops: [
            Opl3OpParams::new(W_SIN, 0, 8, 0, 11, 2, 1, 6, true, false, false, false),
            Opl3OpParams::new(W_SIN, 3, 20, 1, 11, 2, 1, 6, true, false, false, false),
            Opl3OpParams::new(W_SIN, 1, 5, 0, 11, 2, 1, 6, true, false, false, false),
            Opl3OpParams::new(W_HLF, 2, 10, 1, 11, 2, 1, 6, true, false, true, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.03,
        pan: 0.0,
        spread: 0.55,
        gain: 0.84,
    },
    // 19: Electric Tine Keys
    Opl3Preset {
        name: "Electric Tine Keys",
        category: "Keys",
        topology: T_4FA,
        feedback: 1,
        ops: [
            Opl3OpParams::new(W_SIN, 14, 24, 2, 15, 8, 8, 7, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 4, 0, 15, 4, 4, 6, false, true, true, false),
            Opl3OpParams::new(W_SIN, 1, 22, 1, 15, 5, 4, 6, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 8, 0, 15, 4, 3, 6, false, true, true, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.03,
        pan: 0.0,
        spread: 0.45,
        gain: 0.92,
    },
    // 20: Harpsichord Bright
    Opl3Preset {
        name: "Harpsichord Bright",
        category: "Keys",
        topology: T_2FM,
        feedback: 4,
        ops: [
            Opl3OpParams::new(W_QTR, 2, 14, 1, 15, 7, 5, 7, false, true, false, false),
            Opl3OpParams::new(W_HLF, 1, 3, 0, 15, 5, 4, 7, false, true, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.35,
        gain: 0.92,
    },
    // 21: Clavinet Funk
    Opl3Preset {
        name: "Clavinet Funk",
        category: "Keys",
        topology: T_2FM,
        feedback: 5,
        ops: [
            Opl3OpParams::new(W_CML, 2, 15, 1, 15, 8, 6, 8, false, true, false, false),
            Opl3OpParams::new(W_SAW, 1, 4, 0, 15, 6, 5, 8, false, true, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.30,
        gain: 0.90,
    },
    // 22: Synth Trumpet
    Opl3Preset {
        name: "Synth Trumpet",
        category: "Brass",
        topology: T_2FM,
        feedback: 5,
        ops: [
            Opl3OpParams::new(W_HLF, 1, 13, 1, 11, 5, 2, 7, true, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 3, 0, 12, 3, 1, 7, true, false, false, true),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.30,
        gain: 0.92,
    },
    // 23: French Horn Hero
    Opl3Preset {
        name: "French Horn Hero",
        category: "Brass",
        topology: T_4AF,
        feedback: 3,
        ops: [
            Opl3OpParams::new(W_SIN, 1, 8, 0, 9, 3, 2, 6, true, false, false, false),
            Opl3OpParams::new(W_HLF, 1, 18, 1, 8, 4, 3, 6, true, false, false, false),
            Opl3OpParams::new(W_SIN, 2, 22, 1, 9, 4, 3, 6, true, false, false, false),
            Opl3OpParams::new(W_SIN, 1, 5, 0, 9, 3, 1, 6, true, false, false, true),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.04,
        pan: 0.0,
        spread: 0.40,
        gain: 0.88,
    },
    // 24: Cello Ensemble
    Opl3Preset {
        name: "Cello Ensemble",
        category: "Strings",
        topology: T_4FA,
        feedback: 4,
        ops: [
            Opl3OpParams::new(W_SAW, 1, 18, 1, 8, 3, 2, 5, true, false, false, true),
            Opl3OpParams::new(W_HLF, 1, 5, 0, 9, 2, 1, 5, true, false, false, true),
            Opl3OpParams::new(W_SIN, 2, 22, 1, 8, 3, 2, 5, true, false, true, true),
            Opl3OpParams::new(W_SAW, 1, 7, 0, 9, 2, 1, 5, true, false, false, true),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.10,
        pan: 0.0,
        spread: 0.55,
        gain: 0.86,
    },
    // 25: Pizzicato Pluck
    Opl3Preset {
        name: "Pizzicato Pluck",
        category: "Strings",
        topology: T_2FM,
        feedback: 2,
        ops: [
            Opl3OpParams::new(W_SIN, 2, 19, 1, 15, 9, 8, 8, false, true, false, false),
            Opl3OpParams::new(W_HLF, 1, 3, 0, 15, 7, 7, 8, false, true, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.45,
        gain: 0.95,
    },
    // 26: Pan Pipes
    Opl3Preset {
        name: "Pan Pipes",
        category: "Winds",
        topology: T_2AD,
        feedback: 3,
        ops: [
            Opl3OpParams::new(W_SIN, 1, 4, 0, 10, 3, 1, 6, true, false, true, true),
            Opl3OpParams::new(W_HLF, 2, 16, 1, 12, 6, 4, 7, true, false, false, true),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.35,
        gain: 0.88,
    },
    // 27: Clarinet Warm
    Opl3Preset {
        name: "Clarinet Warm",
        category: "Winds",
        topology: T_2FM,
        feedback: 2,
        ops: [
            Opl3OpParams::new(W_SQR, 2, 22, 1, 11, 4, 2, 7, true, false, false, true),
            Opl3OpParams::new(W_SIN, 1, 3, 0, 11, 2, 1, 7, true, false, false, true),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.25,
        gain: 0.94,
    },
    // 28: Tubular Chimes
    Opl3Preset {
        name: "Tubular Chimes",
        category: "Bells",
        topology: T_4FA,
        feedback: 2,
        ops: [
            Opl3OpParams::new(W_SIN, 7, 15, 1, 15, 5, 5, 4, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 4, 0, 15, 4, 4, 4, false, true, false, false),
            Opl3OpParams::new(W_ABS, 5, 20, 1, 15, 6, 5, 4, false, true, false, false),
            Opl3OpParams::new(W_SIN, 3, 10, 1, 15, 4, 4, 4, false, true, false, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.02,
        pan: 0.0,
        spread: 0.60,
        gain: 0.90,
    },
    // 29: Music Box
    Opl3Preset {
        name: "Music Box",
        category: "Bells",
        topology: T_2FM,
        feedback: 1,
        ops: [
            Opl3OpParams::new(W_SIN, 6, 20, 2, 15, 7, 6, 5, false, true, false, false),
            Opl3OpParams::new(W_SIN, 2, 4, 1, 15, 5, 5, 5, false, true, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.55,
        gain: 0.95,
    },
    // 30: Starship Pad
    Opl3Preset {
        name: "Starship Pad",
        category: "Pad",
        topology: T_4AA,
        feedback: 3,
        ops: [
            Opl3OpParams::new(W_SIN, 1, 6, 0, 8, 2, 1, 4, true, false, true, true),
            Opl3OpParams::new(W_ALT, 2, 22, 1, 9, 3, 2, 4, true, false, false, true),
            Opl3OpParams::new(W_HLF, 1, 7, 0, 8, 2, 1, 4, true, false, true, true),
            Opl3OpParams::new(W_SIN, 2, 10, 1, 8, 2, 1, 4, true, false, true, false),
        ],
        tremolo_deep: true,
        vibrato_deep: false,
        detune_4op: 0.12,
        pan: 0.0,
        spread: 0.80,
        gain: 0.86,
    },
    // 31: Dark Cavern Drone
    Opl3Preset {
        name: "Dark Cavern Drone",
        category: "Pad",
        topology: T_4AF,
        feedback: 5,
        ops: [
            Opl3OpParams::new(W_SAW, 0, 6, 0, 8, 2, 1, 4, true, false, true, false),
            Opl3OpParams::new(W_ABS, 1, 16, 0, 9, 3, 2, 4, true, false, false, true),
            Opl3OpParams::new(W_CML, 2, 20, 1, 9, 3, 2, 4, true, false, true, true),
            Opl3OpParams::new(W_SIN, 1, 4, 0, 8, 2, 1, 4, true, false, true, true),
        ],
        tremolo_deep: true,
        vibrato_deep: false,
        detune_4op: 0.16,
        pan: 0.0,
        spread: 0.70,
        gain: 0.85,
    },
    // 32: Square Chiptune Lead
    Opl3Preset {
        name: "Square Chiptune Lead",
        category: "Lead",
        topology: T_2AD,
        feedback: 2,
        ops: [
            Opl3OpParams::new(W_SQR, 1, 6, 0, 15, 3, 1, 8, true, false, false, true),
            Opl3OpParams::new(W_ALT, 2, 12, 1, 15, 4, 2, 8, true, false, false, true),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.30,
        gain: 0.84,
    },
    // 33: Sync Saw Lead
    Opl3Preset {
        name: "Sync Saw Lead",
        category: "Lead",
        topology: T_4FF,
        feedback: 6,
        ops: [
            Opl3OpParams::new(W_SAW, 2, 14, 1, 15, 6, 3, 8, true, true, false, false),
            Opl3OpParams::new(W_CML, 1, 16, 1, 15, 5, 2, 8, true, true, false, false),
            Opl3OpParams::new(W_HLF, 3, 22, 1, 15, 6, 4, 8, true, true, false, false),
            Opl3OpParams::new(W_SAW, 1, 3, 0, 15, 3, 1, 8, true, false, false, true),
        ],
        tremolo_deep: false,
        vibrato_deep: true,
        detune_4op: 0.09,
        pan: 0.0,
        spread: 0.40,
        gain: 0.86,
    },
    // 34: Lute Troubadour
    Opl3Preset {
        name: "Lute Troubadour",
        category: "Pluck",
        topology: T_2FM,
        feedback: 3,
        ops: [
            Opl3OpParams::new(W_ABS, 2, 17, 1, 15, 8, 6, 6, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 3, 0, 15, 6, 5, 6, false, true, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.40,
        gain: 0.94,
    },
    // 35: Koto Twang
    Opl3Preset {
        name: "Koto Twang",
        category: "Pluck",
        topology: T_4FA,
        feedback: 4,
        ops: [
            Opl3OpParams::new(W_QTR, 3, 15, 1, 15, 8, 7, 6, false, true, false, false),
            Opl3OpParams::new(W_HLF, 1, 4, 0, 15, 6, 5, 6, false, true, false, false),
            Opl3OpParams::new(W_SIN, 4, 21, 1, 15, 9, 8, 7, false, true, false, false),
            Opl3OpParams::new(W_SIN, 1, 8, 0, 15, 6, 5, 6, false, true, false, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.03,
        pan: 0.0,
        spread: 0.50,
        gain: 0.92,
    },
    // 36: Fretless FM Bass
    Opl3Preset {
        name: "Fretless FM Bass",
        category: "Bass",
        topology: T_4AF,
        feedback: 2,
        ops: [
            Opl3OpParams::new(W_SIN, 1, 7, 0, 12, 4, 2, 7, true, false, false, true),
            Opl3OpParams::new(W_SIN, 2, 18, 1, 13, 6, 4, 7, true, true, false, false),
            Opl3OpParams::new(W_HLF, 1, 20, 1, 12, 5, 3, 7, true, false, false, false),
            Opl3OpParams::new(W_SIN, 1, 4, 0, 13, 4, 2, 7, true, false, false, true),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.03,
        pan: 0.0,
        spread: 0.15,
        gain: 0.92,
    },
    // 37: FM Snare Snap
    Opl3Preset {
        name: "FM Snare Snap",
        category: "Percussion",
        topology: T_4FF,
        feedback: 7,
        ops: [
            Opl3OpParams::new(W_QTR, 12, 6, 0, 15, 10, 9, 10, false, false, false, false),
            Opl3OpParams::new(W_SAW, 7, 10, 0, 15, 9, 8, 10, false, false, false, false),
            Opl3OpParams::new(W_SQR, 5, 14, 0, 15, 9, 8, 10, false, false, false, false),
            Opl3OpParams::new(W_SIN, 2, 3, 0, 15, 8, 8, 9, false, false, false, false),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.22,
        pan: 0.0,
        spread: 0.25,
        gain: 0.90,
    },
    // 38: FM Kick Punch
    Opl3Preset {
        name: "FM Kick Punch",
        category: "Percussion",
        topology: T_2FM,
        feedback: 5,
        ops: [
            Opl3OpParams::new(W_SIN, 0, 10, 0, 15, 9, 9, 9, false, false, false, false),
            Opl3OpParams::new(W_SIN, 0, 1, 0, 15, 7, 8, 8, false, false, false, false),
            Opl3OpParams::silent(),
            Opl3OpParams::silent(),
        ],
        tremolo_deep: false,
        vibrato_deep: false,
        detune_4op: 0.0,
        pan: 0.0,
        spread: 0.0,
        gain: 1.0,
    },
    // 39: Retro Teleport FX
    Opl3Preset {
        name: "Retro Teleport FX",
        category: "FX",
        topology: T_4FA,
        feedback: 6,
        ops: [
            Opl3OpParams::new(W_QTR, 6, 12, 0, 12, 5, 3, 6, true, true, true, true),
            Opl3OpParams::new(W_ALT, 2, 6, 0, 13, 4, 2, 6, true, false, true, true),
            Opl3OpParams::new(W_CML, 9, 14, 0, 11, 5, 3, 6, true, true, true, true),
            Opl3OpParams::new(W_SAW, 1, 6, 0, 12, 4, 2, 6, true, false, true, true),
        ],
        tremolo_deep: true,
        vibrato_deep: true,
        detune_4op: 0.30,
        pan: 0.0,
        spread: 0.85,
        gain: 0.85,
    },
];

// ============================================================================
// Parameter Specifications (28 Parameters)
// ============================================================================

pub const OPL3_PARAM_SPECS: [ParamSpec; OPL3_PARAM_COUNT] = [
    ParamSpec::new(0,  "Topology",       "Voice",  0.0,   5.0,  4.0,  "",   true),
    ParamSpec::new(1,  "Op1 Feedback",   "Voice",  0.0,   7.0,  6.0,  "",   true),
    ParamSpec::new(2,  "Op1 Wave",       "Op 1",   0.0,   7.0,  7.0,  "",   true),
    ParamSpec::new(3,  "Op2 Wave",       "Op 2",   0.0,   7.0,  1.0,  "",   true),
    ParamSpec::new(4,  "Op3 Wave",       "Op 3",   0.0,   7.0,  2.0,  "",   true),
    ParamSpec::new(5,  "Op4 Wave",       "Op 4",   0.0,   7.0,  7.0,  "",   true),
    ParamSpec::new(6,  "Op1 Mult",       "Op 1",   0.0,  15.0,  1.0,  "",   true),
    ParamSpec::new(7,  "Op2 Mult",       "Op 2",   0.0,  15.0,  1.0,  "",   true),
    ParamSpec::new(8,  "Op3 Mult",       "Op 3",   0.0,  15.0,  2.0,  "",   true),
    ParamSpec::new(9,  "Op4 Mult",       "Op 4",   0.0,  15.0,  1.0,  "",   true),
    ParamSpec::new(10, "Op1 Level (TL)", "Op 1",   0.0,  63.0, 14.0,  "st", true),
    ParamSpec::new(11, "Op2 Level (TL)", "Op 2",   0.0,  63.0,  4.0,  "st", true),
    ParamSpec::new(12, "Op3 Level (TL)", "Op 3",   0.0,  63.0, 18.0,  "st", true),
    ParamSpec::new(13, "Op4 Level (TL)", "Op 4",   0.0,  63.0,  2.0,  "st", true),
    ParamSpec::new(14, "Mod Depth",      "Macro",  0.0,   2.0,  1.0,  "x",  false),
    ParamSpec::new(15, "Attack Scale",   "Env",    0.25,  4.0,  1.0,  "x",  false),
    ParamSpec::new(16, "Decay Scale",    "Env",    0.25,  4.0,  1.0,  "x",  false),
    ParamSpec::new(17, "Release Scale",  "Env",    0.25,  4.0,  1.0,  "x",  false),
    ParamSpec::new(18, "EG Sustain",     "Env",    0.0,   1.0,  1.0,  "",   true),
    ParamSpec::new(19, "KSL Depth",      "Scale",  0.0,   3.0,  1.0,  "",   true),
    ParamSpec::new(20, "KSR Enable",     "Scale",  0.0,   1.0,  1.0,  "",   true),
    ParamSpec::new(21, "Tremolo Depth",  "LFO",    0.0,   1.0,  0.0,  "",   true),
    ParamSpec::new(22, "Vibrato Depth",  "LFO",    0.0,   1.0,  0.0,  "",   true),
    ParamSpec::new(23, "Stereo Pan",     "Out",   -1.0,   1.0,  0.0,  "",   false),
    ParamSpec::new(24, "Stereo Spread",  "Out",    0.0,   1.0,  0.35, "",   false),
    ParamSpec::new(25, "4-Op Detune",    "Voice", -0.5,   0.5,  0.08, "st", false),
    ParamSpec::new(26, "Velocity Sens",  "Expr",   0.0,   1.0,  0.65, "",   false),
    ParamSpec::new(27, "Master Gain",    "Out",    0.0,   1.5,  0.88, "",   false),
];

// ============================================================================
// Internal Operator & Voice DSP State
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EgStage {
    Off,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Debug, Clone, Copy)]
struct OpState {
    /// 20-bit phase accumulator (top 10 bits = 0..1023 waveform phase).
    phase: u32,
    /// Envelope stage.
    stage: EgStage,
    /// 9-bit hardware envelope attenuation (`0` = max volume, `511` = silence).
    env: u32,
    /// Cached KSL attenuation in 10-bit units.
    ksl_att: u32,
    /// Cached 4-bit keycode for KSR rate scaling (`0..15`).
    keycode: u32,
}

impl Default for OpState {
    fn default() -> Self {
        Self {
            phase: 0,
            stage: EgStage::Off,
            env: 511,
            ksl_att: 0,
            keycode: 0,
        }
    }
}

impl OpState {
    #[inline]
    fn key_on(&mut self, note: u8, ksl_mode: u8, ksl_override: u8) {
        self.phase = 0;
        self.stage = EgStage::Attack;
        self.env = 511;

        let effective_ksl = ksl_mode.max(ksl_override).min(3);
        let note_clamped = note.clamp(12, 108) as u32;
        let block = ((note_clamped - 12) / 12).min(7);
        let f_msb = (((note_clamped - 12) % 12) * 16 / 12).min(15) as usize;
        self.keycode = ((block << 1) | ((f_msb as u32) >> 3)).min(15);

        // Authentic KSL curve in 10-bit attenuation units
        let base = KSL_ROM[f_msb] as i32 - ((7 - block as i32) * 8);
        let raw = if base > 0 { base as u32 } else { 0 };
        self.ksl_att = match effective_ksl {
            0 => 0,
            1 => raw << 1,       // 1.5 dB/oct
            2 => raw << 2,       // 3.0 dB/oct
            _ => raw << 3,       // 6.0 dB/oct
        };
    }

    #[inline]
    fn key_off(&mut self) {
        if self.stage != EgStage::Off {
            self.stage = EgStage::Release;
        }
    }

    /// Advance the hardware envelope generator by one 49,716 Hz clock tick.
    #[inline]
    fn step_eg(
        &mut self,
        eg_clock: u32,
        op: &Opl3OpParams,
        sustaining: bool,
        ksr_global: bool,
        ar_scale: f32,
        dr_scale: f32,
        rr_scale: f32,
    ) {
        if self.stage == EgStage::Off {
            return;
        }

        let (base_rate, scale) = match self.stage {
            EgStage::Attack => (op.ar, ar_scale),
            EgStage::Decay => (op.dr, dr_scale),
            EgStage::Sustain => {
                if !sustaining {
                    self.stage = EgStage::Release;
                    (op.rr, rr_scale)
                } else {
                    return;
                }
            }
            EgStage::Release => (op.rr, rr_scale),
            EgStage::Off => return,
        };

        if base_rate == 0 {
            return;
        }

        // Apply macro rate scaling in hardware 0..63 rate units
        let rate_4x = (base_rate as u32) << 2;
        let ksr_offset = if op.ksr || ksr_global {
            self.keycode
        } else {
            self.keycode >> 2
        };
        let scaled_offset = if (scale - 1.0).abs() < 1e-3 {
            0i32
        } else {
            (scale.log2() * 4.0).round() as i32
        };
        let eff_rate = ((rate_4x + ksr_offset) as i32 + scaled_offset).clamp(4, 63) as u32;

        // Instant attack at max hardware rate (60..63)
        if self.stage == EgStage::Attack && eff_rate >= 60 {
            self.env = 0;
            self.stage = EgStage::Decay;
            return;
        }

        let shift = 13u32.saturating_sub(eff_rate >> 2);
        let mask = (1u32 << shift) - 1;
        if (eg_clock & mask) != 0 {
            return;
        }

        let cycle_pos = ((eg_clock >> shift) & 7) as usize;
        let pat_idx = if eff_rate < 48 {
            (eff_rate & 3) as usize
        } else {
            (4 + ((eff_rate - 48) >> 2)).min(7) as usize
        };
        let inc = EG_INC_PATTERN[pat_idx][cycle_pos];
        if inc == 0 {
            return;
        }

        match self.stage {
            EgStage::Attack => {
                let delta = ((self.env * inc) >> 3) + 1;
                if delta >= self.env {
                    self.env = 0;
                    self.stage = EgStage::Decay;
                } else {
                    self.env -= delta;
                }
            }
            EgStage::Decay => {
                let sl_target = if op.sl >= 15 { 511 } else { (op.sl as u32) << 4 };
                self.env = (self.env + inc).min(511);
                if self.env >= sl_target {
                    self.env = sl_target;
                    self.stage = if sustaining {
                        EgStage::Sustain
                    } else {
                        EgStage::Release
                    };
                }
            }
            EgStage::Release => {
                self.env = (self.env + inc).min(511);
                if self.env >= 511 {
                    self.stage = EgStage::Off;
                }
            }
            EgStage::Sustain | EgStage::Off => {}
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Voice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    ops: [OpState; 4],
    /// Operator-1 2-sample feedback history.
    fb_hist: [i32; 2],
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            active: false,
            held: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            ops: [OpState::default(); 4],
            fb_hist: [0, 0],
        }
    }
}

// ============================================================================
// Cubic Hermite 4-Point Resampler
// ============================================================================

#[inline]
fn hermite4(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

// ============================================================================
// SympOpl3Engine ("SYMP DualOp 8")
// ============================================================================

/// Clean-room 8-Waveform 2-Op / 4-Op Log-Domain FM Synthesizer (`SYMP DualOp 8`).
pub struct SympOpl3Engine {
    sample_rate: f32,
    voices: [Voice; OPL3_MAX_VOICES],
    age_counter: u64,

    // Active patch & live automatable parameters
    preset_index: usize,
    topology: Opl3Topology,
    feedback: u8,
    ops: [Opl3OpParams; 4],
    mod_depth: f32,
    attack_scale: f32,
    decay_scale: f32,
    release_scale: f32,
    eg_sustain_mode: bool,
    ksl_depth: u8,
    ksr_enable: bool,
    tremolo_deep: bool,
    vibrato_deep: bool,
    stereo_pan: f32,
    stereo_spread: f32,
    detune_4op: f32,
    velocity_sens: f32,
    master_gain: f32,

    // MIDI expression
    pitch_bend_semi: f32,
    mod_wheel: f32,

    // Hardware global clocks at 49,716 Hz
    eg_clock: u32,
    tremolo_phase: u32,
    vibrato_phase: u32,

    // Sample-rate-invariant Hermite resampler (49,716 Hz -> host SR)
    resample_phase: f64,
    hist_l: [f32; 4],
    hist_r: [f32; 4],
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl SympOpl3Engine {
    /// Create a new SYMP DualOp 8 engine at the given host sample rate.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let p = &OPL3_PRESETS[0];
        Self {
            sample_rate: sr,
            voices: [Voice::default(); OPL3_MAX_VOICES],
            age_counter: 0,
            preset_index: 0,
            topology: p.topology,
            feedback: p.feedback,
            ops: p.ops,
            mod_depth: 1.0,
            attack_scale: 1.0,
            decay_scale: 1.0,
            release_scale: 1.0,
            eg_sustain_mode: p.ops[1].sustaining,
            ksl_depth: p.ops[0].ksl,
            ksr_enable: p.ops[0].ksr,
            tremolo_deep: p.tremolo_deep,
            vibrato_deep: p.vibrato_deep,
            stereo_pan: p.pan,
            stereo_spread: p.spread,
            detune_4op: p.detune_4op,
            velocity_sens: 0.65,
            master_gain: p.gain,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            eg_clock: 0,
            tremolo_phase: 0,
            vibrato_phase: 0,
            resample_phase: 0.0,
            hist_l: [0.0; 4],
            hist_r: [0.0; 4],
            dc_l: SrDcBlocker::new(sr, 12.0),
            dc_r: SrDcBlocker::new(sr, 12.0),
        }
    }

    fn apply_preset(&mut self, index: usize) {
        let idx = index.min(OPL3_PRESET_COUNT - 1);
        self.preset_index = idx;
        let p = &OPL3_PRESETS[idx];
        self.topology = p.topology;
        self.feedback = p.feedback.min(7);
        self.ops = p.ops;
        self.mod_depth = 1.0;
        self.attack_scale = 1.0;
        self.decay_scale = 1.0;
        self.release_scale = 1.0;
        // Reflect carrier sustaining flag
        let carrier_idx = if p.topology.is_four_op() { 3 } else { 1 };
        self.eg_sustain_mode = p.ops[carrier_idx].sustaining;
        self.ksl_depth = p.ops[0].ksl.min(3);
        self.ksr_enable = p.ops[0].ksr;
        self.tremolo_deep = p.tremolo_deep;
        self.vibrato_deep = p.vibrato_deep;
        self.stereo_pan = p.pan.clamp(-1.0, 1.0);
        self.stereo_spread = p.spread.clamp(0.0, 1.0);
        self.detune_4op = p.detune_4op.clamp(-0.5, 0.5);
        self.master_gain = p.gain.clamp(0.0, 1.5);
    }

    fn handle_event(&mut self, ev: SympEvent) {
        match ev.kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    self.note_off(note);
                } else {
                    self.note_on(note, velocity);
                }
            }
            SympEventKind::NoteOff { note } => {
                self.note_off(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                if cc == 1 {
                    self.mod_wheel = value.clamp(0.0, 1.0);
                } else if cc == 120 || cc == 123 {
                    for v in &mut self.voices {
                        v.held = false;
                        for op in &mut v.ops {
                            op.key_off();
                        }
                    }
                }
            }
            SympEventKind::ChannelPressure { .. } | SympEventKind::ParamSet { .. } => {}
            _ => {}
        }
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        self.age_counter = self.age_counter.wrapping_add(1);

        // Prefer re-using same note, then inactive voice, then oldest released, then oldest active
        let mut chosen = 0usize;
        let mut found = false;

        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                chosen = i;
                found = true;
                break;
            }
        }
        if !found {
            let mut best_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if !v.held && v.age < best_age {
                    best_age = v.age;
                    chosen = i;
                    found = true;
                }
            }
        }
        if !found {
            let mut best_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if v.age < best_age {
                    best_age = v.age;
                    chosen = i;
                }
            }
        }

        let v = &mut self.voices[chosen];
        v.active = true;
        v.held = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        v.fb_hist = [0, 0];

        let active_ops = if self.topology.is_four_op() { 4 } else { 2 };
        for i in 0..4 {
            if i < active_ops {
                v.ops[i].key_on(note, self.ops[i].ksl, self.ksl_depth);
            } else {
                v.ops[i] = OpState::default();
            }
        }
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.held && v.note == note {
                v.held = false;
                for op in &mut v.ops {
                    op.key_off();
                }
            }
        }
    }

    /// Compute one stereo sample pair at the native 49,716 Hz clock rate.
    #[inline]
    fn tick_native(&mut self) -> (f32, f32) {
        self.eg_clock = self.eg_clock.wrapping_add(1);

        // Hardware 3.7 Hz Tremolo triangle LFO (period ≈ 13,436 ticks @ 49,716 Hz)
        const TREM_PERIOD: u32 = 13_436;
        self.tremolo_phase += 1;
        if self.tremolo_phase >= TREM_PERIOD {
            self.tremolo_phase = 0;
        }
        let trem_half = TREM_PERIOD / 2;
        let trem_tri = if self.tremolo_phase < trem_half {
            self.tremolo_phase
        } else {
            TREM_PERIOD - self.tremolo_phase
        };
        // Max AM attenuation in 10-bit units: 1.0 dB ≈ 11 steps, 4.8 dB ≈ 51 steps
        let trem_max: u32 = if self.tremolo_deep { 51 } else { 11 };
        let am_att = (trem_tri * trem_max) / trem_half;

        // Hardware 6.1 Hz Vibrato LFO (period ≈ 8,150 ticks @ 49,716 Hz)
        const VIB_PERIOD: u32 = 8_150;
        self.vibrato_phase += 1;
        if self.vibrato_phase >= VIB_PERIOD {
            self.vibrato_phase = 0;
        }
        let vib_angle = (self.vibrato_phase as f32) * (core::f32::consts::TAU / VIB_PERIOD as f32);
        let vib_cents = (if self.vibrato_deep { 14.0 } else { 7.0 }) + self.mod_wheel * 28.0;
        let vib_ratio = 2.0_f32.powf((vib_angle.sin() * vib_cents) / 1200.0);

        let topo = self.topology;
        let four_op = topo.is_four_op();
        let active_ops = if four_op { 4 } else { 2 };
        let detune_pair2 = 2.0_f32.powf(self.detune_4op / 12.0);

        // Mod depth macro offset in 10-bit attenuation units (1.0 = 0 dB, 2.0 = -6 dB less att, 0.0 = muted mod)
        let mod_att_delta: i32 = if self.mod_depth <= 0.001 {
            512
        } else {
            (-self.mod_depth.log2() * 64.0).round() as i32
        };

        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;

        for (v_idx, v) in self.voices.iter_mut().enumerate() {
            if !v.active {
                continue;
            }

            let base_freq = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi);
            let vel_att: u32 = (((1.0 - v.velocity) * self.velocity_sens) * 160.0).round() as u32;

            // Step envelopes and phases for active operators
            let mut op_att = [1023u32; 4];
            let mut any_carrier_alive = false;

            for i in 0..active_ops {
                let op_cfg = &self.ops[i];
                let op_st = &mut v.ops[i];
                let is_car = topo.is_carrier(i);
                let sust = if is_car {
                    self.eg_sustain_mode
                } else {
                    op_cfg.sustaining
                };

                op_st.step_eg(
                    self.eg_clock,
                    op_cfg,
                    sust,
                    self.ksr_enable,
                    self.attack_scale,
                    self.decay_scale,
                    self.release_scale,
                );

                if is_car && op_st.stage != EgStage::Off {
                    any_carrier_alive = true;
                }

                // Advance 20-bit phase accumulator
                let mut freq = base_freq;
                if four_op && i >= 2 {
                    freq *= detune_pair2;
                }
                if op_cfg.vib || self.mod_wheel > 0.01 {
                    freq *= vib_ratio;
                }
                let mult_f = (MULT_DOUBLED[(op_cfg.mult & 15) as usize] as f32) * 0.5;
                let phase_inc = (freq * mult_f * (1_048_576.0 / OPL3_NATIVE_RATE_HZ)) as u32;
                op_st.phase = op_st.phase.wrapping_add(phase_inc) & 0xF_FFFF;

                // Sum log-domain attenuations (10-bit units)
                let tl_att = (op_cfg.tl.min(63) as u32) << 3;
                let env_att = op_st.env << 1;
                let am_add = if op_cfg.am { am_att } else { 0 };
                let vel_add = if is_car { vel_att } else { vel_att >> 2 };
                let mut total = (tl_att + env_att + op_st.ksl_att + am_add + vel_add) as i32;
                if !is_car {
                    total += mod_att_delta;
                }
                op_att[i] = total.clamp(0, 1023) as u32;
            }

            if !any_carrier_alive {
                v.active = false;
                continue;
            }

            // Operator 1 with authentic 2-sample self-feedback
            let fb_mod: i32 = if self.feedback == 0 {
                0
            } else {
                (v.fb_hist[0] + v.fb_hist[1]) >> (9 - self.feedback)
            };
            let p0 = ((v.ops[0].phase >> 10) as i32).wrapping_add(fb_mod) as u32;
            let o0 = eval_opl3_wave(self.ops[0].wave, p0, op_att[0]);
            v.fb_hist[1] = v.fb_hist[0];
            v.fb_hist[0] = o0;

            // Route operators according to active 2-Op or 4-Op topology
            let voice_out_i32: i32 = match topo {
                Opl3Topology::TwoOpFm => {
                    let p1 = ((v.ops[1].phase >> 10) as i32).wrapping_add(o0 >> 2) as u32;
                    eval_opl3_wave(self.ops[1].wave, p1, op_att[1])
                }
                Opl3Topology::TwoOpAdd => {
                    let p1 = v.ops[1].phase >> 10;
                    let o1 = eval_opl3_wave(self.ops[1].wave, p1, op_att[1]);
                    (o0 + o1) >> 1
                }
                Opl3Topology::FourOpFmFm => {
                    let p1 = ((v.ops[1].phase >> 10) as i32).wrapping_add(o0 >> 2) as u32;
                    let o1 = eval_opl3_wave(self.ops[1].wave, p1, op_att[1]);
                    let p2 = ((v.ops[2].phase >> 10) as i32).wrapping_add(o1 >> 2) as u32;
                    let o2 = eval_opl3_wave(self.ops[2].wave, p2, op_att[2]);
                    let p3 = ((v.ops[3].phase >> 10) as i32).wrapping_add(o2 >> 2) as u32;
                    eval_opl3_wave(self.ops[3].wave, p3, op_att[3])
                }
                Opl3Topology::FourOpAmFm => {
                    let p1 = v.ops[1].phase >> 10;
                    let o1 = eval_opl3_wave(self.ops[1].wave, p1, op_att[1]);
                    let p2 = ((v.ops[2].phase >> 10) as i32).wrapping_add(o1 >> 2) as u32;
                    let o2 = eval_opl3_wave(self.ops[2].wave, p2, op_att[2]);
                    let p3 = ((v.ops[3].phase >> 10) as i32).wrapping_add(o2 >> 2) as u32;
                    let o3 = eval_opl3_wave(self.ops[3].wave, p3, op_att[3]);
                    (o0 + o3) >> 1
                }
                Opl3Topology::FourOpFmAm => {
                    let p1 = ((v.ops[1].phase >> 10) as i32).wrapping_add(o0 >> 2) as u32;
                    let o1 = eval_opl3_wave(self.ops[1].wave, p1, op_att[1]);
                    let p2 = v.ops[2].phase >> 10;
                    let o2 = eval_opl3_wave(self.ops[2].wave, p2, op_att[2]);
                    let p3 = ((v.ops[3].phase >> 10) as i32).wrapping_add(o2 >> 2) as u32;
                    let o3 = eval_opl3_wave(self.ops[3].wave, p3, op_att[3]);
                    (o1 + o3) >> 1
                }
                Opl3Topology::FourOpAmAm => {
                    let p1 = v.ops[1].phase >> 10;
                    let o1 = eval_opl3_wave(self.ops[1].wave, p1, op_att[1]);
                    let p2 = ((v.ops[2].phase >> 10) as i32).wrapping_add(o1 >> 2) as u32;
                    let o2 = eval_opl3_wave(self.ops[2].wave, p2, op_att[2]);
                    let p3 = v.ops[3].phase >> 10;
                    let o3 = eval_opl3_wave(self.ops[3].wave, p3, op_att[3]);
                    (o0 + o2 + o3) / 3
                }
            };

            let voice_f = (voice_out_i32 as f32) * (1.0 / 8192.0);
            let pan = (self.stereo_pan + VOICE_PAN_SPREAD[v_idx] * self.stereo_spread * 0.5)
                .clamp(-1.0, 1.0);
            // Constant-power-like hard/soft stereo pan
            let angle = (pan + 1.0) * (core::f32::consts::FRAC_PI_4);
            let gl = angle.cos();
            let gr = angle.sin();
            sum_l += voice_f * gl;
            sum_r += voice_f * gr;
        }

        // Normalize polyphonic headroom cleanly
        (sum_l * 0.45, sum_r * 0.45)
    }
}

impl SympInstrument for SympOpl3Engine {
    fn instrument_id(&self) -> &'static str {
        "symp.dualop8"
    }

    fn display_name(&self) -> &'static str {
        "SYMP DualOp 8"
    }

    fn category(&self) -> &'static str {
        "8-Wave Retro FM"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &OPL3_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => (self.topology as u8) as f32,
            1 => self.feedback as f32,
            2 => (self.ops[0].wave as u8) as f32,
            3 => (self.ops[1].wave as u8) as f32,
            4 => (self.ops[2].wave as u8) as f32,
            5 => (self.ops[3].wave as u8) as f32,
            6 => self.ops[0].mult as f32,
            7 => self.ops[1].mult as f32,
            8 => self.ops[2].mult as f32,
            9 => self.ops[3].mult as f32,
            10 => self.ops[0].tl as f32,
            11 => self.ops[1].tl as f32,
            12 => self.ops[2].tl as f32,
            13 => self.ops[3].tl as f32,
            14 => self.mod_depth,
            15 => self.attack_scale,
            16 => self.decay_scale,
            17 => self.release_scale,
            18 => if self.eg_sustain_mode { 1.0 } else { 0.0 },
            19 => self.ksl_depth as f32,
            20 => if self.ksr_enable { 1.0 } else { 0.0 },
            21 => if self.tremolo_deep { 1.0 } else { 0.0 },
            22 => if self.vibrato_deep { 1.0 } else { 0.0 },
            23 => self.stereo_pan,
            24 => self.stereo_spread,
            25 => self.detune_4op,
            26 => self.velocity_sens,
            27 => self.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (id as usize) >= OPL3_PARAM_COUNT {
            return;
        }
        let v = OPL3_PARAM_SPECS[id as usize].clamp(value);
        match id {
            0 => self.topology = Opl3Topology::from_u32(v as u32),
            1 => self.feedback = v as u8,
            2 => self.ops[0].wave = OplWave::from_u32(v as u32),
            3 => self.ops[1].wave = OplWave::from_u32(v as u32),
            4 => self.ops[2].wave = OplWave::from_u32(v as u32),
            5 => self.ops[3].wave = OplWave::from_u32(v as u32),
            6 => self.ops[0].mult = v as u8,
            7 => self.ops[1].mult = v as u8,
            8 => self.ops[2].mult = v as u8,
            9 => self.ops[3].mult = v as u8,
            10 => self.ops[0].tl = v as u8,
            11 => self.ops[1].tl = v as u8,
            12 => self.ops[2].tl = v as u8,
            13 => self.ops[3].tl = v as u8,
            14 => self.mod_depth = v,
            15 => self.attack_scale = v,
            16 => self.decay_scale = v,
            17 => self.release_scale = v,
            18 => self.eg_sustain_mode = v >= 0.5,
            19 => self.ksl_depth = v as u8,
            20 => self.ksr_enable = v >= 0.5,
            21 => self.tremolo_deep = v >= 0.5,
            22 => self.vibrato_deep = v >= 0.5,
            23 => self.stereo_pan = v,
            24 => self.stereo_spread = v,
            25 => self.detune_4op = v,
            26 => self.velocity_sens = v,
            27 => self.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        OPL3_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(OPL3_PRESET_COUNT - 1);
        let p = &OPL3_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP Sound Lab",
        }
    }

    fn load_preset(&mut self, index: usize) {
        self.apply_preset(index);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let clamped = sr.max(8_000.0);
        self.sample_rate = clamped;
        self.dc_l = SrDcBlocker::new(clamped, 12.0);
        self.dc_r = SrDcBlocker::new(clamped, 12.0);
    }

    fn reset(&mut self) {
        self.voices = [Voice::default(); OPL3_MAX_VOICES];
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.eg_clock = 0;
        self.tremolo_phase = 0;
        self.vibrato_phase = 0;
        self.resample_phase = 0.0;
        self.hist_l = [0.0; 4];
        self.hist_r = [0.0; 4];
        self.dc_l = SrDcBlocker::new(self.sample_rate, 12.0);
        self.dc_r = SrDcBlocker::new(self.sample_rate, 12.0);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let step_ratio = (OPL3_NATIVE_RATE_HZ as f64) / (self.sample_rate as f64);
        let gain = self.master_gain;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                self.handle_event(events[ev_idx]);
                ev_idx += 1;
            }

            self.resample_phase += step_ratio;
            while self.resample_phase >= 1.0 {
                self.resample_phase -= 1.0;
                let (nl, nr) = self.tick_native();
                self.hist_l[0] = self.hist_l[1];
                self.hist_l[1] = self.hist_l[2];
                self.hist_l[2] = self.hist_l[3];
                self.hist_l[3] = nl;

                self.hist_r[0] = self.hist_r[1];
                self.hist_r[1] = self.hist_r[2];
                self.hist_r[2] = self.hist_r[3];
                self.hist_r[3] = nr;
            }

            let t = self.resample_phase as f32;
            let raw_l = hermite4(self.hist_l[0], self.hist_l[1], self.hist_l[2], self.hist_l[3], t);
            let raw_r = hermite4(self.hist_r[0], self.hist_r[1], self.hist_r[2], self.hist_r[3], t);

            let dl = self.dc_l.process(raw_l) * gain;
            let dr = self.dc_r.process(raw_r) * gain;

            out_l[s] = soft_limit(dl);
            out_r[s] = soft_limit(dr);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx]);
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
    fn all_8_waveforms_are_distinct_finite_and_authentic() {
        let mut buffers = [[0i32; 1024]; 8];
        for w in 0..8u32 {
            let wave = OplWave::from_u32(w);
            let mut max_abs = 0i32;
            for p in 0..1024u32 {
                let s = eval_opl3_wave(wave, p, 0);
                assert!(s.abs() <= 8190, "Wave {w} out of 14-bit bounds: {s}");
                max_abs = max_abs.max(s.abs());
                buffers[w as usize][p as usize] = s;
            }
            assert!(max_abs > 7000, "Wave {w} amplitude too weak: {max_abs}");
        }

        // Every pair of waveforms must be distinct
        for a in 0..8 {
            for b in (a + 1)..8 {
                let diff_sum: i64 = buffers[a]
                    .iter()
                    .zip(buffers[b].iter())
                    .map(|(&x, &y)| (x as i64 - y as i64).abs())
                    .sum();
                assert!(
                    diff_sum > 100_000,
                    "Waveforms {a} and {b} are not sufficiently distinct (diff_sum={diff_sum})"
                );
            }
        }

        // Verify HalfSine, AltSine, CamelSine are silent in second half (512..1024)
        for &w in &[1usize, 4, 5] {
            assert!(
                buffers[w][512..1024].iter().all(|&s| s == 0),
                "Wave {w} must be silent in second half"
            );
        }
        // Verify AbsSine and QuarterSine are strictly non-negative
        for &w in &[2usize, 3] {
            assert!(
                buffers[w].iter().all(|&s| s >= 0),
                "Wave {w} must be non-negative"
            );
        }
        // Verify QuarterSine is silent in Q2 (256..512) and Q4 (768..1024)
        assert!(buffers[3][256..512].iter().all(|&s| s == 0));
        assert!(buffers[3][768..1024].iter().all(|&s| s == 0));
        // Verify Square has only +max and -max
        assert!(buffers[6][0..512].iter().all(|&s| s == 8190));
        assert!(buffers[6][512..1024].iter().all(|&s| s == -8190));
        // Verify DerivedSaw starts at +max, decays exponentially, and ends at -max
        assert_eq!(buffers[7][0], 8190);
        assert!(buffers[7][256] > 0 && buffers[7][256] < 1000);
        assert_eq!(buffers[7][1023], -8190);
    }

    #[test]
    fn all_2op_and_4op_topologies_produce_distinct_audible_output() {
        let mut renders = [[0.0_f32; 512]; 6];
        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 57,
                velocity: 0.9,
            },
        }];

        for topo in 0..6u32 {
            let mut engine = SympOpl3Engine::new(48_000.0);
            engine.load_preset(4); // Retro Brass Fanfare (all 4 operators active)
            engine.set_param(0, topo as f32);
            engine.set_param(15, 4.0); // Fast attack so 512 samples hits full amplitude
            engine.set_param(10, 6.0);
            engine.set_param(11, 4.0);
            engine.set_param(12, 6.0);
            engine.set_param(13, 2.0);
            let mut out_l = [0.0_f32; 512];
            let mut out_r = [0.0_f32; 512];
            engine.process(&evs, &mut out_l, &mut out_r);
            let mut energy = 0.0_f32;
            for &s in &out_l {
                assert!(s.is_finite(), "Topology {topo} produced non-finite sample");
                assert!(s.abs() <= 1.0, "Topology {topo} exceeded 1.0");
                energy += s * s;
            }
            let rms = (energy / 512.0).sqrt();
            assert!(rms > 0.02, "Topology {topo} too quiet: rms={rms}");
            renders[topo as usize] = out_l;
        }

        // All 4 4-op topologies (2..6) must differ from one another
        for a in 2..6 {
            for b in (a + 1)..6 {
                let diff: f32 = renders[a]
                    .iter()
                    .zip(renders[b].iter())
                    .map(|(x, y)| (x - y).abs())
                    .sum();
                assert!(
                    diff > 1.0,
                    "4-Op topologies {a} and {b} produced nearly identical output (diff={diff})"
                );
            }
        }
    }

    #[test]
    fn all_40_presets_finite_bounded_and_audible() {
        let mut engine = SympOpl3Engine::new(48_000.0);
        assert_eq!(engine.preset_count(), 40);

        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        for idx in 0..engine.preset_count() {
            engine.reset();
            engine.load_preset(idx);
            let meta = engine.preset_meta(idx);
            let note = if meta.category == "Bass" { 40 } else { 60 };
            let evs = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note,
                    velocity: 0.9,
                },
            }];

            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;
            for blk in 0..32 {
                let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
                engine.process(e, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(
                        l.is_finite() && r.is_finite(),
                        "Preset {} ('{}') non-finite output",
                        idx,
                        meta.name
                    );
                    peak = peak.max(l.abs()).max(r.abs());
                    energy += l * l + r * r;
                }
            }
            let rms = (energy / (32.0 * 128.0)).sqrt();
            assert!(
                rms > 0.01,
                "Preset {} ('{}') too quiet: RMS={rms}",
                idx,
                meta.name
            );
            assert!(
                peak <= 1.0,
                "Preset {} ('{}') exceeded peak 1.0: peak={peak}",
                idx,
                meta.name
            );
        }
    }

    #[test]
    fn zero_forbidden_trademarks_in_all_public_strings() {
        let engine = SympOpl3Engine::new(48_000.0);
        const FORBIDDEN: &[&str] = &[
            "yamaha",
            "opl3",
            "opl2",
            "opl",
            "ymf262",
            "ym3812",
            "adlib",
            "sound blaster",
            "soundblaster",
            "creative",
            "doom",
            "nuked",
            "roland",
            "moog",
            "korg",
            "dx7",
            "rhodes",
            "wurlitzer",
            "fender",
            "marshall",
            "gibson",
            "hammond",
            "steinway",
            "sega",
            "nintendo",
            "dosbox",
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

        assert_eq!(engine.instrument_id(), "symp.dualop8");
        assert_eq!(engine.display_name(), "SYMP DualOp 8");
        assert_eq!(engine.category(), "8-Wave Retro FM");

        check("instrument_id", engine.instrument_id());
        check("display_name", engine.display_name());
        check("category", engine.category());

        for spec in engine.param_specs() {
            check("param.name", spec.name);
            check("param.group", spec.group);
        }
        for i in 0..engine.preset_count() {
            let m = engine.preset_meta(i);
            check("preset.name", m.name);
            check("preset.category", m.category);
            check("preset.author", m.author);
        }
    }

    #[test]
    fn params_round_trip_and_reset_is_bit_deterministic() {
        let mut engine = SympOpl3Engine::new(48_000.0);
        assert!(engine.param_specs().len() >= 20);

        for spec in engine.param_specs() {
            let v = spec.clamp(spec.min + (spec.max - spec.min) * 0.43);
            engine.set_param(spec.id, v);
            let got = engine.get_param(spec.id);
            assert!(
                (got - v).abs() <= 1e-4,
                "Param {} ('{}') round-trip mismatch: set={v}, got={got}",
                spec.id,
                spec.name
            );
        }

        engine.load_preset(0);
        engine.reset();
        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 52,
                velocity: 0.85,
            },
        }];

        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        let mut bl = [0.0_f32; 256];
        let mut br = [0.0_f32; 256];

        engine.process(&evs, &mut al, &mut ar);
        engine.reset();
        engine.process(&evs, &mut bl, &mut br);

        assert_eq!(al, bl, "Left channel not bit-deterministic across reset()");
        assert_eq!(ar, br, "Right channel not bit-deterministic across reset()");
    }

    #[test]
    fn sample_rate_invariance_48k_vs_96k() {
        let render_rms = |sr: f32, preset_idx: usize| -> f32 {
            let mut engine = SympOpl3Engine::new(sr);
            engine.load_preset(preset_idx);
            let total_samples = (sr * 0.15) as usize;
            let mut out_l = vec![0.0_f32; total_samples];
            let mut out_r = vec![0.0_f32; total_samples];
            let evs = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 55,
                    velocity: 0.9,
                },
            }];
            engine.process(&evs, &mut out_l, &mut out_r);
            let energy: f32 = out_l.iter().map(|s| s * s).sum();
            (energy / (total_samples as f32)).sqrt()
        };

        for &preset_idx in &[0usize, 1, 5, 6] {
            let rms_48 = render_rms(48_000.0, preset_idx);
            let rms_96 = render_rms(96_000.0, preset_idx);
            let rel_diff = (rms_48 - rms_96).abs() / rms_48.max(1e-6);
            assert!(
                rel_diff < 0.05,
                "Preset {preset_idx}: 48k vs 96k RMS diverged: rms_48={rms_48}, rms_96={rms_96}, rel_diff={rel_diff}"
            );
        }
    }
}
