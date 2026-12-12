//! SYMP ConsoleFM 16 — Clean-Room 16-Bit 4-Operator Log-Domain FM + Companion PSG Synthesizer (`md_fm.rs`).
//!
//! Architecture:
//! - Bit-exact log-domain integer 4-operator FM core (no hardware multipliers in operator evaluation):
//!   - 256-entry quarter-wave `LOG_SIN_TABLE` (base-2 log2-sine attenuation in 4.8 fixed-point)
//!   - 256-entry `EXP_POW_TABLE` (`2^(-x)` lookup)
//!   - Envelope attenuation, Total Level (`TL`), Key-Scale Rate (`KSR`), and LFO AM summed as pure
//!     integers in the log domain before a single exponential table lookup and bit-shift
//! - 6 polyphonic FM voices with all 8 classic 4-operator algorithms (`0..=7`), authentic slot
//!   execution order (`S1, S3, S2, S4`), exact 2-sample Operator-1 self-feedback `(fb0 + fb1) >> 1`
//!   with `0..=7` shift levels, hardware Detune (`DT`), Multiple (`MUL`), and all 8 hardware SSG-EG
//!   loop/invert/hold envelope modes
//! - NTSC (~53,267.04 Hz) & PAL (~52,781.0 Hz) internal FM clock modes cleanly resampled via
//!   4-point cubic Hermite interpolation to any host sample rate (48 kHz / 96 kHz invariant)
//! - Authentic silicon output stage:
//!   - `DacRevision`: `NmosLadder` (9-bit truncation + crossover ladder discontinuity), `CmosClean`
//!     (clean 9-bit DAC), `HiFi14Bit` (full internal 14-bit studio output)
//!   - `BoardFilter`: `Model1Warm` (1st-order ~3.39 kHz RC LPF), `Model1Muffled` (~2.1 kHz muffled
//!     rev), `Gen3Bright` (2nd-order Butterworth ~7.8 kHz LPF), `BypassStudio` (flat)
//! - Companion 4-channel PSG (`SnPsg`): 3 square-wave tone channels + 1 16-bit LFSR noise channel
//!   (periodic & white modes, 3 fixed shift rates + Ch3-linked pitch)
//! - 80 trademark-clean factory presets across Bass, Brass, Keys, Bells, Strings/Pads, Guitar/Lead,
//!   Percussion/FX, and 16-Bit Game SFX / Retro Arcade
//!
//! Hard real-time & numerical invariants:
//! - Zero external dependencies beyond `symp-model`
//! - Zero heap allocations inside `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, `reset()`
//! - Bit-deterministic across `reset()`, finite & bounded (`peak <= 1.0`)

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::PI;

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::SrDcBlocker;
use crate::space::soft_limit;

pub const CONSOLE_FM_MAX_VOICES: usize = 6;
pub const CONSOLE_FM_PARAM_COUNT: usize = 32;
pub const CONSOLE_FM_PRESET_COUNT: usize = 80;

/// Internal FM clock rate in NTSC mode (7.670454 MHz / 144).
pub const CONSOLE_FM_NTSC_RATE_HZ: f32 = 53_267.04;
/// Internal FM clock rate in PAL mode (7.600489 MHz / 144).
pub const CONSOLE_FM_PAL_RATE_HZ: f32 = 52_781.0;

// ============================================================================
// Bit-Exact Log-Domain Lookup Tables (Zero-Multiplier FM Core)
// ============================================================================

/// 256-entry quarter-wave base-2 log-sine attenuation table in 4.8 fixed-point:
/// `round(-log2(sin((i + 0.5) * PI / 512)) * 256)`.
pub const LOG_SIN_TABLE: [u16; 256] = [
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
pub const EXP_POW_TABLE: [u16; 256] = [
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

/// Hardware detune table indexed by `[keycode 0..31][dt_mag 0..3]`.
const DETUNE_TABLE: [[u32; 4]; 32] = [
    [0, 0, 1, 2],   [0, 0, 1, 2],   [0, 0, 1, 2],   [0, 0, 1, 2],
    [0, 1, 2, 2],   [0, 1, 2, 3],   [0, 1, 2, 3],   [0, 1, 2, 3],
    [0, 1, 2, 4],   [0, 1, 3, 4],   [0, 1, 3, 4],   [0, 1, 3, 5],
    [0, 2, 4, 5],   [0, 2, 4, 6],   [0, 2, 4, 6],   [0, 2, 5, 7],
    [0, 2, 5, 8],   [0, 3, 6, 8],   [0, 3, 6, 9],   [0, 3, 7, 10],
    [0, 4, 8, 11],  [0, 4, 8, 12],  [0, 4, 9, 13],  [0, 5, 10, 14],
    [0, 5, 11, 16], [0, 6, 12, 17], [0, 6, 13, 19], [0, 7, 14, 20],
    [0, 8, 16, 22], [0, 8, 16, 22], [0, 8, 16, 22], [0, 8, 16, 22],
];

/// Hardware envelope increment fractional patterns (8-step cycle).
const EG_INC_PATTERN: [[u32; 8]; 8] = [
    [0, 1, 0, 1, 0, 1, 0, 1], // rate % 4 == 0 (below 48)
    [0, 1, 0, 1, 1, 1, 0, 1], // rate % 4 == 1
    [0, 1, 1, 1, 0, 1, 1, 1], // rate % 4 == 2
    [0, 1, 1, 1, 1, 1, 1, 1], // rate % 4 == 3
    [1, 1, 1, 1, 1, 1, 1, 1], // rate 48..51
    [1, 1, 1, 2, 1, 1, 1, 2], // rate 52..55
    [1, 2, 1, 2, 1, 2, 1, 2], // rate 56..59
    [1, 2, 2, 2, 1, 2, 2, 2], // rate 60..63
];

/// Hardware LFO period divider table (in FM sample ticks per LFO step of 128-step cycle).
const LFO_DIVIDERS: [u32; 8] = [108, 77, 71, 67, 62, 44, 8, 5];

/// Hardware LFO AM shift amounts for AMS 0..3 (0 dB, 1.4 dB, 5.9 dB, 11.8 dB).
const LFO_AM_SHIFTS: [u32; 4] = [8, 3, 1, 0];

/// Hardware LFO PM depth scaling (in cents peak) for PMS 0..7.
const LFO_PM_CENTS: [f32; 8] = [0.0, 3.4, 6.7, 10.0, 14.0, 20.0, 40.0, 80.0];

/// PSG 4-bit logarithmic volume table (2 dB per step, index 15 = silence).
const PSG_VOL_TABLE: [f32; 16] = [
    1.000_000, 0.794_328, 0.630_957, 0.501_187,
    0.398_107, 0.316_228, 0.251_189, 0.199_526,
    0.158_489, 0.125_893, 0.100_000, 0.079_433,
    0.063_096, 0.050_119, 0.039_811, 0.000_000,
];

/// Per-voice deterministic stereo pan offsets.
const VOICE_PAN_SPREAD: [f32; CONSOLE_FM_MAX_VOICES] = [-1.0, 1.0, -0.65, 0.65, -0.32, 0.32];

/// Evaluate one log-domain FM operator sample with zero multiplications.
///
/// - `phase_10`: 10-bit phase index (`0..1023`)
/// - `att_10`: 10-bit total attenuation (`0..=1023`, 0 = max, 1023 = silence)
/// Returns 14-bit signed output in `[-8190..=8190]`.
#[inline]
pub fn eval_log_fm_op(phase_10: u32, att_10: u32) -> i32 {
    let p = phase_10 & 0x3FF;
    let neg = (p & 0x200) != 0;
    let q = (p & 0xFF) as usize;
    let idx = if (p & 0x100) != 0 { 255 - q } else { q };

    let log_sin = LOG_SIN_TABLE[idx] as u32;
    let total_att = log_sin + (att_10.min(1023) << 2);
    let shift = total_att >> 8;
    let mag = if shift >= 13 {
        0
    } else {
        ((EXP_POW_TABLE[(total_att & 0xFF) as usize] >> shift) as i32) << 1
    };
    if neg { -mag } else { mag }
}

// ============================================================================
// Public Hardware & Configuration Enums
// ============================================================================

/// Silicon DAC output stage revision.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DacRevision {
    /// Classic discrete 9-bit NMOS DAC with zero-crossing crossover discontinuity ("ladder effect").
    NmosLadder = 0,
    /// Cleaner, brighter 9-bit CMOS DAC without crossover jump.
    CmosClean = 1,
    /// Full internal 14-bit studio output (no 9-bit truncation).
    HiFi14Bit = 2,
}

impl DacRevision {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::NmosLadder,
            1 => Self::CmosClean,
            _ => Self::HiFi14Bit,
        }
    }
}

/// Console motherboard analog low-pass filter revision.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoardFilter {
    /// Classic Rev1 warm 1st-order RC LPF at ~3.39 kHz.
    Model1Warm = 0,
    /// Heavily muffled late-rev LPF at ~2.1 kHz.
    Model1Muffled = 1,
    /// Brighter 2nd-order Butterworth LPF at ~7.8 kHz.
    Gen3Bright = 2,
    /// Flat direct studio output (LPF bypassed).
    BypassStudio = 3,
}

impl BoardFilter {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Model1Warm,
            1 => Self::Model1Muffled,
            2 => Self::Gen3Bright,
            _ => Self::BypassStudio,
        }
    }
}

/// Master clock region (NTSC vs PAL internal FM sample rate).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockRegion {
    Ntsc = 0,
    Pal = 1,
}

impl ClockRegion {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        if v == 0 { Self::Ntsc } else { Self::Pal }
    }

    #[inline]
    pub fn internal_rate_hz(self) -> f32 {
        match self {
            Self::Ntsc => CONSOLE_FM_NTSC_RATE_HZ,
            Self::Pal => CONSOLE_FM_PAL_RATE_HZ,
        }
    }
}

/// Companion PSG shift-register noise mode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsgNoiseMode {
    /// 1-tap periodic LFSR buzz (classic retro metallic bass/lead).
    Periodic = 0,
    /// 2-tap white LFSR noise (classic percussion/FX).
    White = 1,
}

impl PsgNoiseMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        if v == 0 { Self::Periodic } else { Self::White }
    }
}

/// Companion PSG noise clock source.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsgNoiseRate {
    FixedHigh = 0,
    FixedMid = 1,
    FixedLow = 2,
    /// Tracks PSG Tone Channel 3 period for pitched noise / metallic bass.
    Ch3Linked = 3,
}

impl PsgNoiseRate {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::FixedHigh,
            1 => Self::FixedMid,
            2 => Self::FixedLow,
            _ => Self::Ch3Linked,
        }
    }
}

// ============================================================================
// Parameter Specifications (32 Wired Parameters)
// ============================================================================

pub const CONSOLE_FM_PARAM_SPECS: [ParamSpec; CONSOLE_FM_PARAM_COUNT] = [
    ParamSpec::new(0,  "Algorithm",      "FM Core",  0.0,   7.0,   4.0, "",    true),
    ParamSpec::new(1,  "Op1 Feedback",   "FM Core",  0.0,   7.0,   5.0, "",    true),
    ParamSpec::new(2,  "FM Brightness",  "FM Core", -1.0,   1.0,   0.0, "",    false),
    ParamSpec::new(3,  "Op1 Multiple",   "FM Ops",   0.0,  15.0,   1.0, "",    true),
    ParamSpec::new(4,  "Op2 Multiple",   "FM Ops",   0.0,  15.0,   1.0, "",    true),
    ParamSpec::new(5,  "Op3 Multiple",   "FM Ops",   0.0,  15.0,   2.0, "",    true),
    ParamSpec::new(6,  "Op4 Multiple",   "FM Ops",   0.0,  15.0,   1.0, "",    true),
    ParamSpec::new(7,  "Op1 Detune",     "FM Ops",   0.0,   7.0,   3.0, "",    true),
    ParamSpec::new(8,  "Op2 Detune",     "FM Ops",   0.0,   7.0,   0.0, "",    true),
    ParamSpec::new(9,  "Op3 Detune",     "FM Ops",   0.0,   7.0,   7.0, "",    true),
    ParamSpec::new(10, "Op4 Detune",     "FM Ops",   0.0,   7.0,   0.0, "",    true),
    ParamSpec::new(11, "Op1 Total Lvl",  "FM Ops",   0.0, 127.0,  22.0, "",    true),
    ParamSpec::new(12, "Op2 Total Lvl",  "FM Ops",   0.0, 127.0,   8.0, "",    true),
    ParamSpec::new(13, "Op3 Total Lvl",  "FM Ops",   0.0, 127.0,  26.0, "",    true),
    ParamSpec::new(14, "Op4 Total Lvl",  "FM Ops",   0.0, 127.0,   6.0, "",    true),
    ParamSpec::new(15, "Attack Scale",   "FM Env",   0.25,  4.0,   1.0, "x",   false),
    ParamSpec::new(16, "Decay Scale",    "FM Env",   0.25,  4.0,   1.0, "x",   false),
    ParamSpec::new(17, "Release Scale",  "FM Env",   0.25,  4.0,   1.0, "x",   false),
    ParamSpec::new(18, "SSG-EG Mode",    "FM Env",   0.0,  15.0,   0.0, "",    true),
    ParamSpec::new(19, "LFO Rate",       "LFO",      0.0,   7.0,   2.0, "",    true),
    ParamSpec::new(20, "LFO PM Depth",   "LFO",      0.0,   7.0,   0.0, "",    true),
    ParamSpec::new(21, "LFO AM Depth",   "LFO",      0.0,   3.0,   0.0, "",    true),
    ParamSpec::new(22, "PSG Mix",        "PSG",      0.0,   1.0,   0.0, "",    false),
    ParamSpec::new(23, "PSG Octave",     "PSG",     -2.0,   2.0,   0.0, "oct", true),
    ParamSpec::new(24, "PSG Noise Mix",  "PSG",      0.0,   1.0,   0.0, "",    false),
    ParamSpec::new(25, "PSG Noise Mode", "PSG",      0.0,   1.0,   1.0, "",    true),
    ParamSpec::new(26, "PSG Noise Rate", "PSG",      0.0,   3.0,   0.0, "",    true),
    ParamSpec::new(27, "DAC Revision",   "Hardware", 0.0,   2.0,   0.0, "",    true),
    ParamSpec::new(28, "Board Filter",   "Hardware", 0.0,   3.0,   0.0, "",    true),
    ParamSpec::new(29, "Clock Region",   "Hardware", 0.0,   1.0,   0.0, "",    true),
    ParamSpec::new(30, "Stereo Spread",  "Output",   0.0,   1.0,   0.35, "",   false),
    ParamSpec::new(31, "Master Gain",    "Output",   0.0,   1.0,   0.82, "",   false),
];

// ============================================================================
// Operator & Patch Preset Data Structures
// ============================================================================

/// Complete hardware register specification for a single 4-op FM operator.
#[derive(Debug, Clone, Copy)]
pub struct ConsoleFmOp {
    /// Frequency multiple (`0` = 0.5x, `1..=15` = 1x..15x).
    pub mul: u8,
    /// Hardware detune (`0..=7`: 0, +1, +2, +3, 0, -1, -2, -3).
    pub dt: u8,
    /// Total Level attenuation (`0..=127`, 0 = loudest, 127 = silent).
    pub tl: u8,
    /// Key-Scale Rate (`0..=3`).
    pub ksr: u8,
    /// Attack Rate (`0..=31`).
    pub ar: u8,
    /// Decay 1 Rate (`0..=31`).
    pub d1r: u8,
    /// Decay 2 (Sustain) Rate (`0..=31`).
    pub d2r: u8,
    /// Sustain Level (`0..=15`, 0 = loudest, 15 = -93 dB).
    pub sl: u8,
    /// Release Rate (`0..=15`).
    pub rr: u8,
    /// LFO AM enable flag.
    pub am: bool,
    /// SSG-EG mode (`0..=7` off, `8..=15` enabled with modes 0..7).
    pub ssg_eg: u8,
}

impl ConsoleFmOp {
    pub const fn new(
        mul: u8,
        dt: u8,
        tl: u8,
        ksr: u8,
        ar: u8,
        d1r: u8,
        d2r: u8,
        sl: u8,
        rr: u8,
        am: bool,
        ssg_eg: u8,
    ) -> Self {
        Self { mul, dt, tl, ksr, ar, d1r, d2r, sl, rr, am, ssg_eg }
    }
}

/// Complete factory patch for `SympConsoleFmEngine`.
#[derive(Debug, Clone, Copy)]
pub struct ConsoleFmPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub algorithm: u8,
    pub feedback: u8,
    pub ops: [ConsoleFmOp; 4],
    pub lfo_rate: u8,
    pub pms: u8,
    pub ams: u8,
    pub psg_mix: f32,
    pub psg_octave: i8,
    pub psg_noise_mix: f32,
    pub psg_noise_mode: PsgNoiseMode,
    pub psg_noise_rate: PsgNoiseRate,
    pub dac: DacRevision,
    pub filter: BoardFilter,
    pub stereo_spread: f32,
}

// Helper for concise const preset definitions
const fn op(
    mul: u8,
    dt: u8,
    tl: u8,
    ksr: u8,
    ar: u8,
    d1r: u8,
    d2r: u8,
    sl: u8,
    rr: u8,
    am: bool,
    ssg_eg: u8,
) -> ConsoleFmOp {
    ConsoleFmOp::new(mul, dt, tl, ksr, ar, d1r, d2r, sl, rr, am, ssg_eg)
}

/// 80 Trademark-Clean Factory Presets across 8 iconic 16-bit categories (including 16 Game SFX).
pub const CONSOLE_FM_PRESETS: [ConsoleFmPreset; CONSOLE_FM_PRESET_COUNT] = [
    // ==================== BASS (0..12) ====================
    ConsoleFmPreset {
        name: "Slap Bass 16",
        category: "Bass",
        algorithm: 4,
        feedback: 6,
        ops: [
            op(1, 3, 18, 1, 31, 14, 4, 4, 8, false, 0),
            op(1, 0,  6, 1, 31,  8, 2, 2, 8, false, 0),
            op(2, 7, 16, 1, 31, 16, 6, 5, 9, false, 0),
            op(1, 0,  4, 1, 31,  9, 3, 2, 8, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: -1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.2,
    },
    ConsoleFmPreset {
        name: "Synth Slap Funk",
        category: "Bass",
        algorithm: 2,
        feedback: 7,
        ops: [
            op(1, 2, 20, 1, 31, 15, 5, 4, 8, false, 0),
            op(4, 0, 26, 2, 31, 18, 8, 6, 9, false, 0),
            op(1, 6, 14, 1, 31, 12, 4, 3, 8, false, 0),
            op(1, 0,  4, 1, 31,  8, 2, 2, 8, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: -1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.15,
    },
    ConsoleFmPreset {
        name: "Growl Sub 16",
        category: "Bass",
        algorithm: 0,
        feedback: 6,
        ops: [
            op(1, 3, 24, 0, 31, 10, 3, 3, 7, false, 0),
            op(1, 7, 18, 0, 31,  9, 2, 2, 7, false, 0),
            op(2, 1, 22, 1, 31, 12, 4, 4, 8, false, 0),
            op(0, 0,  3, 0, 31,  6, 1, 1, 7, false, 0),
        ],
        lfo_rate: 1, pms: 0, ams: 0,
        psg_mix: 0.18, psg_octave: -1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::Ch3Linked,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.1,
    },
    ConsoleFmPreset {
        name: "Metallic Funk Bass",
        category: "Bass",
        algorithm: 3,
        feedback: 5,
        ops: [
            op(3, 2, 22, 1, 31, 17, 6, 5, 9, false, 0),
            op(1, 0, 15, 1, 31, 13, 4, 3, 8, false, 0),
            op(5, 6, 28, 2, 31, 19, 8, 7, 9, false, 0),
            op(1, 0,  4, 1, 31,  8, 2, 2, 8, false, 0),
        ],
        lfo_rate: 3, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.2,
    },
    ConsoleFmPreset {
        name: "Arcade Saw Bass",
        category: "Bass",
        algorithm: 4,
        feedback: 7,
        ops: [
            op(1, 3, 14, 1, 31, 11, 3, 3, 8, false, 0),
            op(1, 0,  5, 1, 31,  7, 2, 2, 8, false, 0),
            op(1, 7, 16, 1, 31, 12, 3, 3, 8, false, 0),
            op(1, 0,  5, 1, 31,  7, 2, 2, 8, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.15, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.25,
    },
    ConsoleFmPreset {
        name: "Rubber Bounce Bass",
        category: "Bass",
        algorithm: 1,
        feedback: 4,
        ops: [
            op(1, 1, 16, 1, 31, 15, 5, 5, 8, false, 0),
            op(2, 5, 20, 1, 31, 17, 6, 6, 9, false, 0),
            op(1, 0, 14, 1, 31, 11, 3, 3, 8, false, 0),
            op(1, 0,  4, 1, 31,  8, 2, 2, 8, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: -1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.15,
    },
    ConsoleFmPreset {
        name: "Acid Zap Bass",
        category: "Bass",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(2, 3, 14, 1, 31, 16, 6, 5, 9, false, 0),
            op(3, 0, 18, 1, 31, 15, 5, 4, 9, false, 0),
            op(1, 6, 12, 1, 31, 12, 4, 3, 8, false, 0),
            op(1, 0,  4, 1, 31,  9, 3, 2, 8, false, 0),
        ],
        lfo_rate: 4, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.2,
    },
    ConsoleFmPreset {
        name: "Punchy Pick Bass",
        category: "Bass",
        algorithm: 4,
        feedback: 5,
        ops: [
            op(2, 1, 20, 1, 31, 18, 7, 6, 9, false, 0),
            op(1, 0,  5, 1, 31,  9, 3, 2, 8, false, 0),
            op(3, 5, 24, 2, 31, 20, 8, 7, 9, false, 0),
            op(1, 0,  6, 1, 31, 10, 3, 2, 8, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.18,
    },
    ConsoleFmPreset {
        name: "Deep Sub Organ",
        category: "Bass",
        algorithm: 6,
        feedback: 3,
        ops: [
            op(1, 0, 26, 0, 31, 10, 2, 2, 7, false, 0),
            op(0, 0,  6, 0, 31,  6, 1, 1, 7, false, 0),
            op(1, 2, 10, 0, 31,  7, 1, 1, 7, false, 0),
            op(2, 6, 18, 1, 31, 11, 3, 3, 7, false, 0),
        ],
        lfo_rate: 1, pms: 0, ams: 0,
        psg_mix: 0.12, psg_octave: -1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::Ch3Linked,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Muffled, stereo_spread: 0.15,
    },
    ConsoleFmPreset {
        name: "Grit Fretless",
        category: "Bass",
        algorithm: 4,
        feedback: 4,
        ops: [
            op(1, 2, 24, 1, 24, 12, 3, 3, 7, false, 0),
            op(1, 0,  6, 1, 26,  8, 2, 2, 7, false, 0),
            op(2, 6, 28, 1, 22, 14, 4, 4, 7, false, 0),
            op(1, 1,  7, 1, 26,  8, 2, 2, 7, false, 0),
        ],
        lfo_rate: 2, pms: 1, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.25,
    },
    ConsoleFmPreset {
        name: "Octa PSG Bass",
        category: "Bass",
        algorithm: 4,
        feedback: 6,
        ops: [
            op(1, 2, 20, 1, 31, 14, 4, 4, 8, false, 0),
            op(1, 0,  8, 1, 31,  8, 2, 2, 8, false, 0),
            op(2, 6, 22, 1, 31, 15, 5, 4, 8, false, 0),
            op(0, 0,  6, 1, 31,  8, 2, 2, 8, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.55, psg_octave: -1, psg_noise_mix: 0.22,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::Ch3Linked,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.2,
    },
    ConsoleFmPreset {
        name: "Techno Knock Bass",
        category: "Bass",
        algorithm: 5,
        feedback: 7,
        ops: [
            op(1, 0, 16, 1, 31, 18, 7, 6, 9, false, 0),
            op(1, 2,  8, 1, 31, 11, 3, 2, 8, false, 0),
            op(2, 6, 12, 1, 31, 13, 4, 3, 8, false, 0),
            op(0, 0,  6, 1, 31,  9, 2, 2, 8, false, 0),
        ],
        lfo_rate: 3, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.25,
    },

    // ==================== BRASS (12..20) ====================
    ConsoleFmPreset {
        name: "Hero Brass 16",
        category: "Brass",
        algorithm: 4,
        feedback: 6,
        ops: [
            op(1, 3, 18, 1, 22, 10, 2, 2, 7, false, 0),
            op(1, 0,  6, 1, 25,  6, 1, 1, 7, false, 0),
            op(1, 7, 17, 1, 21, 10, 2, 2, 7, false, 0),
            op(1, 0,  6, 1, 24,  6, 1, 1, 7, false, 0),
        ],
        lfo_rate: 3, pms: 1, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.45,
    },
    ConsoleFmPreset {
        name: "Warm Horn Swell",
        category: "Brass",
        algorithm: 2,
        feedback: 5,
        ops: [
            op(1, 2, 22, 1, 17,  8, 2, 2, 6, false, 0),
            op(2, 6, 28, 1, 18, 10, 2, 3, 6, false, 0),
            op(1, 1, 20, 1, 19,  8, 2, 2, 6, false, 0),
            op(1, 0,  4, 1, 20,  5, 1, 1, 6, false, 0),
        ],
        lfo_rate: 2, pms: 1, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.5,
    },
    ConsoleFmPreset {
        name: "Arcade Fanfare",
        category: "Brass",
        algorithm: 5,
        feedback: 7,
        ops: [
            op(1, 0, 16, 1, 27, 11, 2, 2, 8, false, 0),
            op(1, 3,  8, 1, 29,  6, 1, 1, 7, false, 0),
            op(1, 7,  8, 1, 29,  6, 1, 1, 7, false, 0),
            op(2, 1, 16, 1, 26,  9, 2, 2, 7, false, 0),
        ],
        lfo_rate: 3, pms: 1, ams: 0,
        psg_mix: 0.14, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.55,
    },
    ConsoleFmPreset {
        name: "Sharp Stab Brass",
        category: "Brass",
        algorithm: 4,
        feedback: 7,
        ops: [
            op(1, 3, 14, 1, 31, 13, 4, 4, 8, false, 0),
            op(1, 0,  6, 1, 31,  9, 3, 3, 8, false, 0),
            op(2, 7, 18, 1, 31, 15, 5, 4, 8, false, 0),
            op(1, 0,  6, 1, 31,  9, 3, 3, 8, false, 0),
        ],
        lfo_rate: 3, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.4,
    },
    ConsoleFmPreset {
        name: "Synth Brass Lead",
        category: "Brass",
        algorithm: 3,
        feedback: 6,
        ops: [
            op(1, 3, 18, 1, 26, 10, 2, 2, 7, false, 0),
            op(1, 0, 16, 1, 26,  9, 2, 2, 7, false, 0),
            op(1, 7, 20, 1, 24, 11, 3, 3, 7, false, 0),
            op(1, 0,  4, 1, 28,  5, 1, 1, 7, false, 0),
        ],
        lfo_rate: 3, pms: 2, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.4,
    },
    ConsoleFmPreset {
        name: "Muted Trumpet FM",
        category: "Brass",
        algorithm: 0,
        feedback: 5,
        ops: [
            op(2, 1, 24, 1, 25, 12, 3, 3, 7, false, 0),
            op(3, 5, 28, 1, 24, 14, 4, 4, 7, false, 0),
            op(1, 0, 18, 1, 26, 10, 2, 2, 7, false, 0),
            op(1, 0,  5, 1, 27,  6, 1, 1, 7, false, 0),
        ],
        lfo_rate: 3, pms: 1, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.3,
    },
    ConsoleFmPreset {
        name: "Stadium Horns",
        category: "Brass",
        algorithm: 6,
        feedback: 6,
        ops: [
            op(1, 3, 16, 1, 23, 10, 2, 2, 7, false, 0),
            op(1, 0,  8, 1, 25,  6, 1, 1, 7, false, 0),
            op(1, 7, 10, 1, 24,  7, 1, 1, 7, false, 0),
            op(2, 2, 16, 1, 22,  9, 2, 2, 7, false, 0),
        ],
        lfo_rate: 2, pms: 1, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.6,
    },
    ConsoleFmPreset {
        name: "Poly Brass Pad",
        category: "Brass",
        algorithm: 4,
        feedback: 5,
        ops: [
            op(1, 2, 22, 1, 15,  7, 2, 2, 5, true,  0),
            op(1, 0,  7, 1, 17,  4, 1, 1, 5, false, 0),
            op(1, 6, 22, 1, 15,  7, 2, 2, 5, true,  0),
            op(1, 0,  7, 1, 17,  4, 1, 1, 5, false, 0),
        ],
        lfo_rate: 1, pms: 1, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.65,
    },

    // ==================== KEYS (20..30) ====================
    ConsoleFmPreset {
        name: "Electric Tine EP",
        category: "Keys",
        algorithm: 4,
        feedback: 3,
        ops: [
            op(14, 1, 34, 2, 31, 16, 6, 6, 7, false, 0),
            op(1,  0,  6, 1, 31,  7, 3, 2, 7, false, 0),
            op(1,  5, 24, 1, 31, 11, 4, 3, 7, false, 0),
            op(1,  0,  6, 1, 31,  7, 3, 2, 7, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.4,
    },
    ConsoleFmPreset {
        name: "Bright FM Piano",
        category: "Keys",
        algorithm: 4,
        feedback: 5,
        ops: [
            op(3, 1, 26, 2, 31, 15, 5, 5, 8, false, 0),
            op(1, 0,  6, 1, 31,  9, 4, 3, 7, false, 0),
            op(1, 6, 20, 1, 31, 12, 4, 4, 7, false, 0),
            op(1, 0,  5, 1, 31,  8, 3, 2, 7, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.35,
    },
    ConsoleFmPreset {
        name: "Reed Grit Keys",
        category: "Keys",
        algorithm: 2,
        feedback: 6,
        ops: [
            op(1, 2, 24, 1, 31, 13, 4, 4, 7, false, 0),
            op(4, 0, 30, 2, 31, 16, 6, 5, 8, false, 0),
            op(1, 6, 20, 1, 31, 11, 3, 3, 7, false, 0),
            op(1, 0,  4, 1, 31,  8, 3, 2, 7, true,  0),
        ],
        lfo_rate: 3, pms: 0, ams: 2,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.3,
    },
    ConsoleFmPreset {
        name: "Glass Clavinet",
        category: "Keys",
        algorithm: 4,
        feedback: 6,
        ops: [
            op(3, 1, 18, 2, 31, 17, 6, 6, 9, false, 0),
            op(1, 0,  6, 1, 31, 12, 5, 4, 9, false, 0),
            op(2, 6, 16, 2, 31, 16, 6, 5, 9, false, 0),
            op(1, 0,  6, 1, 31, 11, 4, 4, 9, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.3,
    },
    ConsoleFmPreset {
        name: "Harpsi Pluck 16",
        category: "Keys",
        algorithm: 5,
        feedback: 6,
        ops: [
            op(2, 0, 18, 2, 31, 15, 5, 5, 9, false, 0),
            op(1, 1,  8, 1, 31, 11, 4, 4, 9, false, 0),
            op(2, 5, 12, 1, 31, 12, 5, 4, 9, false, 0),
            op(4, 2, 18, 2, 31, 14, 6, 5, 9, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.35,
    },
    ConsoleFmPreset {
        name: "Jazz Organ 4-Op",
        category: "Keys",
        algorithm: 7,
        feedback: 4,
        ops: [
            op(1, 0,  8, 0, 31,  0, 0, 0, 9, false, 0),
            op(2, 2, 12, 0, 31,  0, 0, 0, 9, false, 0),
            op(3, 6, 16, 0, 31,  0, 0, 0, 9, false, 0),
            op(4, 1, 20, 1, 31, 14, 8, 8, 9, false, 0),
        ],
        lfo_rate: 4, pms: 1, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.45,
    },
    ConsoleFmPreset {
        name: "Gospel Drawbar",
        category: "Keys",
        algorithm: 6,
        feedback: 5,
        ops: [
            op(3, 0, 22, 0, 31,  0, 0, 0, 8, false, 0),
            op(1, 0,  8, 0, 31,  0, 0, 0, 8, false, 0),
            op(2, 3, 10, 0, 31,  0, 0, 0, 8, true,  0),
            op(4, 7, 14, 0, 31,  0, 0, 0, 8, true,  0),
        ],
        lfo_rate: 4, pms: 1, ams: 2,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.5,
    },
    ConsoleFmPreset {
        name: "Toy Celeste",
        category: "Keys",
        algorithm: 4,
        feedback: 2,
        ops: [
            op(7, 1, 30, 2, 31, 15, 6, 5, 6, false, 0),
            op(2, 0,  8, 1, 31,  8, 3, 2, 6, false, 0),
            op(3, 5, 32, 2, 31, 14, 5, 4, 6, false, 0),
            op(1, 0,  6, 1, 31,  8, 3, 2, 6, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::HiFi14Bit, filter: BoardFilter::BypassStudio, stereo_spread: 0.45,
    },
    ConsoleFmPreset {
        name: "Lullaby Music Box",
        category: "Keys",
        algorithm: 4,
        feedback: 1,
        ops: [
            op(6, 2, 32, 2, 31, 16, 6, 6, 5, false, 0),
            op(2, 0,  6, 1, 31,  9, 4, 3, 5, false, 0),
            op(9, 6, 36, 2, 31, 18, 7, 7, 5, false, 0),
            op(2, 1,  8, 1, 31,  9, 4, 3, 5, false, 0),
        ],
        lfo_rate: 1, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.4,
    },
    ConsoleFmPreset {
        name: "Lo-Fi Console EP",
        category: "Keys",
        algorithm: 4,
        feedback: 4,
        ops: [
            op(12, 2, 32, 2, 31, 15, 5, 5, 6, false, 0),
            op(1,  0,  7, 1, 31,  7, 3, 2, 6, false, 0),
            op(1,  6, 22, 1, 31, 10, 3, 3, 6, false, 0),
            op(1,  0,  7, 1, 31,  7, 3, 2, 6, false, 0),
        ],
        lfo_rate: 2, pms: 1, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Muffled, stereo_spread: 0.35,
    },

    // ==================== BELLS & MALLET (30..38) ====================
    ConsoleFmPreset {
        name: "Tubular Chime",
        category: "Bells",
        algorithm: 4,
        feedback: 4,
        ops: [
            op(7, 2, 22, 1, 31,  9, 4, 3, 4, false, 0),
            op(2, 0,  6, 1, 31,  6, 3, 2, 4, false, 0),
            op(5, 6, 26, 1, 31, 11, 4, 4, 4, false, 0),
            op(1, 0,  6, 1, 31,  6, 3, 2, 4, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.5,
    },
    ConsoleFmPreset {
        name: "Crystal Bell 16",
        category: "Bells",
        algorithm: 5,
        feedback: 3,
        ops: [
            op(7, 1, 24, 1, 31, 12, 4, 4, 5, false, 0),
            op(1, 0,  7, 1, 31,  7, 3, 2, 5, false, 0),
            op(2, 3, 10, 1, 31,  8, 3, 3, 5, false, 0),
            op(4, 7, 16, 1, 31, 10, 4, 4, 5, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.55,
    },
    ConsoleFmPreset {
        name: "Steel Marimba",
        category: "Bells",
        algorithm: 4,
        feedback: 4,
        ops: [
            op(4, 0, 22, 2, 31, 18, 7, 6, 8, false, 0),
            op(1, 0,  5, 1, 31, 12, 5, 4, 8, false, 0),
            op(10, 2, 30, 2, 31, 22, 9, 8, 9, false, 0),
            op(1, 1,  8, 1, 31, 12, 5, 4, 8, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.35,
    },
    ConsoleFmPreset {
        name: "Ice Glockenspiel",
        category: "Bells",
        algorithm: 4,
        feedback: 2,
        ops: [
            op(11, 1, 26, 2, 31, 14, 5, 5, 5, false, 0),
            op(2,  0,  6, 1, 31,  8, 4, 3, 5, false, 0),
            op(7,  5, 30, 2, 31, 15, 6, 5, 5, false, 0),
            op(4,  0, 12, 1, 31,  9, 4, 3, 5, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::HiFi14Bit, filter: BoardFilter::BypassStudio, stereo_spread: 0.5,
    },
    ConsoleFmPreset {
        name: "Temple Gong",
        category: "Bells",
        algorithm: 2,
        feedback: 7,
        ops: [
            op(5, 3, 18, 1, 31,  7, 3, 2, 3, false, 0),
            op(7, 7, 20, 1, 31,  8, 3, 3, 3, false, 0),
            op(3, 2, 18, 1, 31,  7, 3, 2, 3, false, 0),
            op(1, 0,  4, 1, 31,  5, 2, 2, 3, false, 0),
        ],
        lfo_rate: 1, pms: 0, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.65,
    },
    ConsoleFmPreset {
        name: "Metallic Vibraphone",
        category: "Bells",
        algorithm: 4,
        feedback: 2,
        ops: [
            op(4, 1, 30, 1, 31, 14, 4, 4, 5, false, 0),
            op(1, 0,  6, 1, 31,  7, 3, 2, 5, true,  0),
            op(3, 5, 34, 1, 31, 13, 4, 4, 5, false, 0),
            op(1, 0,  6, 1, 31,  7, 3, 2, 5, true,  0),
        ],
        lfo_rate: 3, pms: 0, ams: 2,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.45,
    },
    ConsoleFmPreset {
        name: "Cosmic Kalimba",
        category: "Bells",
        algorithm: 4,
        feedback: 3,
        ops: [
            op(6, 2, 24, 2, 31, 17, 6, 6, 7, false, 0),
            op(1, 0,  6, 1, 31, 10, 4, 3, 7, false, 0),
            op(9, 6, 28, 2, 31, 19, 7, 7, 7, false, 0),
            op(2, 0, 10, 1, 31, 11, 4, 3, 7, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.4,
    },
    ConsoleFmPreset {
        name: "Shimmering Tines",
        category: "Bells",
        algorithm: 4,
        feedback: 2,
        ops: [
            op(14, 3, 26, 2, 31, 12, 4, 4, 4, false, 0),
            op(2,  0,  7, 1, 31,  7, 3, 2, 4, false, 0),
            op(11, 7, 28, 2, 31, 13, 4, 4, 4, false, 0),
            op(1,  0,  6, 1, 31,  7, 3, 2, 4, false, 0),
        ],
        lfo_rate: 2, pms: 1, ams: 0,
        psg_mix: 0.0, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.6,
    },

    // ==================== STRINGS & PADS (38..46) ====================
    ConsoleFmPreset {
        name: "Orchestral Strings",
        category: "Strings",
        algorithm: 4,
        feedback: 6,
        ops: [
            op(1, 3, 20, 1, 14,  6, 1, 1, 5, false, 0),
            op(1, 0,  6, 1, 15,  4, 1, 1, 5, false, 0),
            op(1, 7, 20, 1, 14,  6, 1, 1, 5, false, 0),
            op(2, 1, 14, 1, 14,  5, 1, 1, 5, false, 0),
        ],
        lfo_rate: 2, pms: 1, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.65,
    },
    ConsoleFmPreset {
        name: "Warm Cello Ensemble",
        category: "Strings",
        algorithm: 2,
        feedback: 5,
        ops: [
            op(1, 2, 22, 1, 15,  7, 1, 1, 5, false, 0),
            op(2, 6, 26, 1, 14,  8, 2, 2, 5, false, 0),
            op(1, 1, 18, 1, 16,  6, 1, 1, 5, false, 0),
            op(1, 0,  4, 1, 16,  4, 1, 1, 5, false, 0),
        ],
        lfo_rate: 2, pms: 1, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Muffled, stereo_spread: 0.55,
    },
    ConsoleFmPreset {
        name: "Velvet FM Pad",
        category: "Strings",
        algorithm: 4,
        feedback: 4,
        ops: [
            op(1, 3, 26, 1, 12,  5, 1, 1, 4, true,  0),
            op(1, 0,  7, 1, 13,  3, 1, 1, 4, false, 0),
            op(2, 7, 28, 1, 12,  5, 1, 1, 4, true,  0),
            op(1, 1,  7, 1, 13,  3, 1, 1, 4, false, 0),
        ],
        lfo_rate: 1, pms: 1, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.75,
    },
    ConsoleFmPreset {
        name: "Space Choir Pad",
        category: "Strings",
        algorithm: 5,
        feedback: 4,
        ops: [
            op(1, 0, 22, 1, 13,  6, 1, 1, 4, false, 0),
            op(1, 3,  8, 1, 14,  4, 1, 1, 4, true,  0),
            op(2, 7, 12, 1, 13,  5, 1, 1, 4, true,  0),
            op(3, 2, 18, 1, 12,  6, 1, 1, 4, false, 0),
        ],
        lfo_rate: 2, pms: 1, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.8,
    },
    ConsoleFmPreset {
        name: "Dark Abyss Drone",
        category: "Strings",
        algorithm: 0,
        feedback: 6,
        ops: [
            op(1, 3, 20, 0, 14,  4, 1, 1, 3, true,  0),
            op(2, 7, 24, 0, 15,  5, 1, 1, 3, false, 0),
            op(0, 2, 22, 0, 15,  4, 1, 1, 3, true,  0),
            op(0, 0,  4, 0, 16,  3, 1, 1, 3, false, 0),
        ],
        lfo_rate: 0, pms: 1, ams: 2,
        psg_mix: 0.0, psg_octave: -1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::FixedLow,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Muffled, stereo_spread: 0.7,
    },
    ConsoleFmPreset {
        name: "Starlight Shimmer",
        category: "Strings",
        algorithm: 4,
        feedback: 3,
        ops: [
            op(6, 3, 28, 1, 14,  6, 1, 1, 4, true,  0),
            op(2, 0,  8, 1, 15,  4, 1, 1, 4, false, 0),
            op(4, 7, 28, 1, 14,  6, 1, 1, 4, true,  0),
            op(1, 0,  6, 1, 15,  4, 1, 1, 4, false, 0),
        ],
        lfo_rate: 2, pms: 1, ams: 2,
        psg_mix: 0.0, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.85,
    },
    ConsoleFmPreset {
        name: "Sweep String Machine",
        category: "Strings",
        algorithm: 6,
        feedback: 6,
        ops: [
            op(1, 3, 18, 1, 16,  7, 1, 1, 5, false, 0),
            op(1, 0,  8, 1, 17,  4, 1, 1, 5, false, 0),
            op(1, 7, 10, 1, 16,  4, 1, 1, 5, false, 0),
            op(2, 2, 16, 1, 15,  5, 1, 1, 5, false, 0),
        ],
        lfo_rate: 2, pms: 2, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.7,
    },
    ConsoleFmPreset {
        name: "Cathedral Mist",
        category: "Strings",
        algorithm: 4,
        feedback: 3,
        ops: [
            op(3, 2, 28, 1, 12,  5, 1, 1, 3, false, 0),
            op(1, 0,  7, 1, 13,  4, 1, 1, 3, false, 0),
            op(2, 6, 26, 1, 12,  5, 1, 1, 3, false, 0),
            op(1, 1,  7, 1, 13,  4, 1, 1, 3, false, 0),
        ],
        lfo_rate: 1, pms: 1, ams: 1,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.8,
    },

    // ==================== GUITAR & LEAD (46..56) ====================
    ConsoleFmPreset {
        name: "Distorted Rock Guitar",
        category: "Guitar",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(1, 2, 12, 1, 31, 10, 3, 2, 8, false, 0),
            op(1, 6, 14, 1, 31,  9, 3, 2, 8, false, 0),
            op(2, 1, 18, 1, 31, 11, 3, 3, 8, false, 0),
            op(1, 0,  4, 1, 31,  7, 2, 2, 8, false, 0),
        ],
        lfo_rate: 3, pms: 1, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.3,
    },
    ConsoleFmPreset {
        name: "Overdrive Power Chord",
        category: "Guitar",
        algorithm: 4,
        feedback: 7,
        ops: [
            op(1, 3, 12, 1, 31,  9, 2, 2, 8, false, 0),
            op(1, 0,  6, 1, 31,  7, 2, 2, 8, false, 0),
            op(3, 7, 16, 1, 31, 10, 3, 2, 8, false, 0),
            op(2, 0,  8, 1, 31,  7, 2, 2, 8, false, 0),
        ],
        lfo_rate: 3, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.35,
    },
    ConsoleFmPreset {
        name: "Palm Mute Crunch",
        category: "Guitar",
        algorithm: 1,
        feedback: 7,
        ops: [
            op(1, 2, 14, 1, 31, 16, 6, 5, 10, false, 0),
            op(2, 6, 18, 1, 31, 18, 7, 6, 10, false, 0),
            op(1, 0, 14, 1, 31, 14, 5, 4, 10, false, 0),
            op(1, 0,  4, 1, 31, 11, 4, 3, 10, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.2,
    },
    ConsoleFmPreset {
        name: "FM+PSG Hero Lead",
        category: "Lead",
        algorithm: 4,
        feedback: 6,
        ops: [
            op(1, 3, 16, 1, 31,  9, 2, 2, 8, false, 0),
            op(1, 0,  6, 1, 31,  6, 1, 1, 8, false, 0),
            op(2, 7, 20, 1, 31, 11, 2, 2, 8, false, 0),
            op(1, 0,  6, 1, 31,  6, 1, 1, 8, false, 0),
        ],
        lfo_rate: 3, pms: 2, ams: 0,
        psg_mix: 0.42, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.4,
    },
    ConsoleFmPreset {
        name: "Square Sync Lead",
        category: "Lead",
        algorithm: 3,
        feedback: 6,
        ops: [
            op(2, 1, 16, 1, 31, 10, 2, 2, 8, false, 0),
            op(1, 0, 14, 1, 31,  9, 2, 2, 8, false, 0),
            op(3, 5, 22, 1, 31, 12, 3, 3, 8, false, 0),
            op(1, 0,  4, 1, 31,  6, 1, 1, 8, false, 0),
        ],
        lfo_rate: 3, pms: 2, ams: 0,
        psg_mix: 0.35, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.35,
    },
    ConsoleFmPreset {
        name: "Chiptune Duel Lead",
        category: "Lead",
        algorithm: 5,
        feedback: 5,
        ops: [
            op(2, 0, 18, 1, 31, 11, 2, 2, 8, false, 0),
            op(1, 2,  8, 1, 31,  6, 1, 1, 8, false, 0),
            op(1, 6,  8, 1, 31,  6, 1, 1, 8, false, 0),
            op(2, 0, 14, 1, 31,  8, 2, 2, 8, false, 0),
        ],
        lfo_rate: 4, pms: 2, ams: 0,
        psg_mix: 0.65, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.45,
    },
    ConsoleFmPreset {
        name: "Screaming Feedback Lead",
        category: "Lead",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(1, 3, 10, 1, 28,  8, 2, 2, 7, false, 0),
            op(2, 0, 14, 1, 28,  9, 2, 2, 7, false, 0),
            op(1, 7, 16, 1, 28,  8, 2, 2, 7, false, 0),
            op(1, 0,  4, 1, 30,  5, 1, 1, 7, false, 0),
        ],
        lfo_rate: 4, pms: 3, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.35,
    },
    ConsoleFmPreset {
        name: "Fusion Synth Lead",
        category: "Lead",
        algorithm: 4,
        feedback: 5,
        ops: [
            op(1, 2, 20, 1, 28, 10, 2, 2, 7, false, 0),
            op(1, 0,  6, 1, 30,  6, 1, 1, 7, false, 0),
            op(3, 6, 26, 1, 27, 12, 3, 3, 7, false, 0),
            op(1, 0,  6, 1, 30,  6, 1, 1, 7, false, 0),
        ],
        lfo_rate: 3, pms: 2, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::HiFi14Bit, filter: BoardFilter::Gen3Bright, stereo_spread: 0.4,
    },
    ConsoleFmPreset {
        name: "Neon Arcade Lead",
        category: "Lead",
        algorithm: 4,
        feedback: 6,
        ops: [
            op(2, 3, 18, 1, 31, 12, 3, 3, 8, false, 0),
            op(1, 0,  6, 1, 31,  7, 2, 2, 8, false, 0),
            op(1, 7, 16, 1, 31, 10, 2, 2, 8, false, 0),
            op(2, 0, 10, 1, 31,  7, 2, 2, 8, false, 0),
        ],
        lfo_rate: 3, pms: 1, ams: 0,
        psg_mix: 0.28, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.5,
    },
    ConsoleFmPreset {
        name: "PSG Periodic Buzz Lead",
        category: "Lead",
        algorithm: 4,
        feedback: 5,
        ops: [
            op(1, 2, 22, 1, 31, 10, 2, 2, 8, false, 0),
            op(1, 0, 10, 1, 31,  6, 1, 1, 8, false, 0),
            op(2, 6, 24, 1, 31, 12, 3, 3, 8, false, 0),
            op(1, 0, 10, 1, 31,  6, 1, 1, 8, false, 0),
        ],
        lfo_rate: 3, pms: 2, ams: 0,
        psg_mix: 0.55, psg_octave: 0, psg_noise_mix: 0.50,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::Ch3Linked,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.35,
    },

    // ==================== PERCUSSION & FX (56..64) ====================
    ConsoleFmPreset {
        name: "Punchy FM Kick",
        category: "Percussion",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(1, 0, 10, 0, 31, 22, 12, 10, 11, false, 0),
            op(2, 0, 14, 0, 31, 20, 10,  9, 11, false, 0),
            op(0, 0, 16, 0, 31, 18,  9,  8, 10, false, 0),
            op(0, 0,  2, 0, 31, 14,  8,  7, 10, false, 0),
        ],
        lfo_rate: 6, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: -2, psg_noise_mix: 0.18,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedLow,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.0,
    },
    ConsoleFmPreset {
        name: "Snappy Noise Snare",
        category: "Percussion",
        algorithm: 4,
        feedback: 7,
        ops: [
            op(5, 3, 10, 0, 31, 20, 10, 9, 11, false, 0),
            op(1, 0,  6, 0, 31, 16,  9, 8, 11, false, 0),
            op(7, 7, 12, 0, 31, 21, 11, 9, 11, false, 0),
            op(2, 0,  8, 0, 31, 17,  9, 8, 11, false, 0),
        ],
        lfo_rate: 7, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.85,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.15,
    },
    ConsoleFmPreset {
        name: "Metallic Tom 16",
        category: "Percussion",
        algorithm: 4,
        feedback: 6,
        ops: [
            op(3, 2, 16, 1, 31, 18, 8, 7, 9, false, 0),
            op(1, 0,  5, 1, 31, 13, 6, 5, 9, false, 0),
            op(5, 6, 22, 1, 31, 19, 9, 8, 9, false, 0),
            op(1, 0,  6, 1, 31, 13, 6, 5, 9, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: -1, psg_noise_mix: 0.12,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedMid,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.25,
    },
    ConsoleFmPreset {
        name: "Crisp Hi-Hat 16",
        category: "Percussion",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(13, 3,  8, 0, 31, 22, 12, 10, 12, false, 0),
            op(11, 7, 10, 0, 31, 21, 11, 10, 12, false, 0),
            op(15, 2, 12, 0, 31, 20, 11,  9, 12, false, 0),
            op(9,  0,  4, 0, 31, 19, 10,  9, 12, false, 0),
        ],
        lfo_rate: 7, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 1, psg_noise_mix: 0.90,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.2,
    },
    ConsoleFmPreset {
        name: "Laser Zap FX",
        category: "FX",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(7, 3, 12, 1, 31, 15, 6, 5, 9, false, 0x0A),
            op(3, 0, 14, 1, 31, 14, 5, 4, 9, false, 0x08),
            op(2, 7, 16, 1, 31, 13, 5, 4, 9, false, 0),
            op(1, 0,  4, 1, 31, 11, 4, 3, 9, false, 0x08),
        ],
        lfo_rate: 6, pms: 5, ams: 0,
        psg_mix: 0.35, psg_octave: 1, psg_noise_mix: 0.15,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::Ch3Linked,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.5,
    },
    ConsoleFmPreset {
        name: "Coin Chime FX",
        category: "FX",
        algorithm: 4,
        feedback: 2,
        ops: [
            op(8, 0, 22, 1, 31, 14, 5, 5, 7, false, 0x0C),
            op(2, 0,  6, 1, 31, 10, 4, 3, 7, false, 0),
            op(12, 2, 24, 1, 31, 15, 6, 5, 7, false, 0),
            op(4, 0,  8, 1, 31, 10, 4, 3, 7, false, 0),
        ],
        lfo_rate: 5, pms: 0, ams: 0,
        psg_mix: 0.45, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.4,
    },
    ConsoleFmPreset {
        name: "Explosion Rumble",
        category: "FX",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(1, 3,  6, 0, 31, 11, 5, 4, 5, false, 0x0A),
            op(3, 7,  8, 0, 31, 10, 4, 4, 5, false, 0),
            op(5, 2, 10, 0, 31,  9, 4, 3, 5, false, 0),
            op(0, 0,  3, 0, 31,  8, 3, 3, 5, false, 0),
        ],
        lfo_rate: 7, pms: 6, ams: 2,
        psg_mix: 0.0, psg_octave: -2, psg_noise_mix: 0.95,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedLow,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Muffled, stereo_spread: 0.5,
    },
    ConsoleFmPreset {
        name: "Power-Up Sweep",
        category: "FX",
        algorithm: 4,
        feedback: 5,
        ops: [
            op(2, 1, 18, 1, 26, 12, 4, 3, 7, false, 0x0E),
            op(1, 0,  6, 1, 28,  9, 3, 2, 7, false, 0x0E),
            op(4, 5, 20, 1, 26, 12, 4, 3, 7, false, 0x0A),
            op(2, 0,  8, 1, 28,  9, 3, 2, 7, false, 0x0A),
        ],
        lfo_rate: 6, pms: 4, ams: 1,
        psg_mix: 0.40, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.6,
    },

    // ==================== GAME SFX & RETRO ARCADE (64..80) ====================
    ConsoleFmPreset {
        name: "Ring Sparkle Chime",
        category: "Game SFX",
        algorithm: 4,
        feedback: 2,
        ops: [
            op(6,  1, 20, 2, 31, 14, 5, 5, 7, false, 0x0C),
            op(2,  0,  4, 1, 31,  9, 3, 2, 7, false, 0),
            op(10, 5, 22, 2, 31, 15, 6, 5, 7, false, 0),
            op(4,  0,  6, 1, 31, 10, 4, 3, 7, false, 0),
        ],
        lfo_rate: 5, pms: 0, ams: 1,
        psg_mix: 0.50, psg_octave: 2, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.55,
    },
    ConsoleFmPreset {
        name: "Spring Boing Bounce",
        category: "Game SFX",
        algorithm: 1,
        feedback: 6,
        ops: [
            op(1, 3, 14, 1, 31, 16, 6, 5, 8, false, 0x0E),
            op(3, 7, 18, 1, 31, 14, 5, 4, 8, false, 0x0A),
            op(2, 1, 16, 1, 31, 12, 4, 3, 8, false, 0),
            op(1, 0,  4, 1, 31,  9, 3, 2, 8, false, 0),
        ],
        lfo_rate: 7, pms: 7, ams: 1,
        psg_mix: 0.25, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::Ch3Linked,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.35,
    },
    ConsoleFmPreset {
        name: "Hyper Laser Zap",
        category: "Game SFX",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(9, 3, 10, 1, 31, 17, 7, 6, 10, false, 0x08),
            op(4, 7, 12, 1, 31, 16, 6, 5, 10, false, 0x0A),
            op(2, 1, 14, 1, 31, 14, 5, 4, 10, false, 0),
            op(1, 0,  4, 1, 31, 12, 4, 3, 10, false, 0x08),
        ],
        lfo_rate: 7, pms: 6, ams: 0,
        psg_mix: 0.40, psg_octave: 1, psg_noise_mix: 0.20,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::Ch3Linked,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.45,
    },
    ConsoleFmPreset {
        name: "Pixel Explosion Boom",
        category: "Game SFX",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(1, 3,  4, 0, 31, 10, 4, 4, 5, false, 0x0A),
            op(2, 7,  6, 0, 31,  9, 4, 3, 5, false, 0),
            op(5, 2,  8, 0, 31,  8, 3, 3, 5, false, 0),
            op(0, 0,  2, 0, 31,  7, 3, 2, 5, false, 0),
        ],
        lfo_rate: 7, pms: 7, ams: 3,
        psg_mix: 0.0, psg_octave: -2, psg_noise_mix: 1.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedLow,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Muffled, stereo_spread: 0.5,
    },
    ConsoleFmPreset {
        name: "Extra Life Power-Up",
        category: "Game SFX",
        algorithm: 4,
        feedback: 4,
        ops: [
            op(2, 2, 18, 1, 29, 12, 4, 3, 7, false, 0x0E),
            op(1, 0,  5, 1, 31,  8, 2, 2, 7, false, 0x0C),
            op(4, 6, 20, 1, 29, 12, 4, 3, 7, false, 0x0E),
            op(2, 0,  6, 1, 31,  8, 2, 2, 7, false, 0),
        ],
        lfo_rate: 6, pms: 3, ams: 1,
        psg_mix: 0.55, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.6,
    },
    ConsoleFmPreset {
        name: "Boss Hit Crunch",
        category: "Game SFX",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(7,  3,  6, 1, 31, 19, 8, 7, 10, false, 0),
            op(11, 7,  8, 1, 31, 18, 8, 7, 10, false, 0),
            op(3,  2, 10, 1, 31, 16, 7, 6, 10, false, 0),
            op(1,  0,  3, 1, 31, 14, 6, 5, 10, false, 0),
        ],
        lfo_rate: 7, pms: 4, ams: 2,
        psg_mix: 0.20, psg_octave: -1, psg_noise_mix: 0.85,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedMid,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.3,
    },
    ConsoleFmPreset {
        name: "Arcade Menu Blip",
        category: "Game SFX",
        algorithm: 4,
        feedback: 2,
        ops: [
            op(4, 0, 26, 1, 31, 20, 9, 8, 11, false, 0),
            op(2, 0,  5, 1, 31, 15, 7, 6, 11, false, 0),
            op(2, 1, 28, 1, 31, 20, 9, 8, 11, false, 0),
            op(1, 0,  6, 1, 31, 15, 7, 6, 11, false, 0),
        ],
        lfo_rate: 3, pms: 0, ams: 0,
        psg_mix: 0.70, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.2,
    },
    ConsoleFmPreset {
        name: "Teleport Shimmer",
        category: "Game SFX",
        algorithm: 5,
        feedback: 5,
        ops: [
            op(3, 3, 16, 1, 24, 11, 3, 3, 6, true, 0x0A),
            op(1, 1,  8, 1, 26,  8, 2, 2, 6, true, 0x0E),
            op(2, 5, 10, 1, 25,  9, 2, 2, 6, true, 0x0A),
            op(4, 7, 14, 1, 23, 10, 3, 3, 6, true, 0x0E),
        ],
        lfo_rate: 7, pms: 5, ams: 3,
        psg_mix: 0.30, psg_octave: 1, psg_noise_mix: 0.10,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::Ch3Linked,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.75,
    },
    ConsoleFmPreset {
        name: "Energy Shield Hum",
        category: "Game SFX",
        algorithm: 4,
        feedback: 6,
        ops: [
            op(1, 3, 16, 0, 20,  8, 2, 2, 5, true,  0),
            op(1, 0,  6, 0, 22,  5, 1, 1, 5, true,  0),
            op(2, 7, 20, 0, 20,  9, 2, 2, 5, true,  0),
            op(1, 1,  7, 0, 22,  5, 1, 1, 5, false, 0),
        ],
        lfo_rate: 6, pms: 2, ams: 3,
        psg_mix: 0.35, psg_octave: -1, psg_noise_mix: 0.25,
        psg_noise_mode: PsgNoiseMode::Periodic, psg_noise_rate: PsgNoiseRate::Ch3Linked,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.65,
    },
    ConsoleFmPreset {
        name: "Warp Zone Siren",
        category: "Game SFX",
        algorithm: 4,
        feedback: 5,
        ops: [
            op(2, 3, 18, 1, 28,  9, 2, 2, 7, false, 0),
            op(1, 0,  5, 1, 30,  6, 1, 1, 7, false, 0),
            op(3, 7, 20, 1, 28,  9, 2, 2, 7, false, 0),
            op(2, 1,  7, 1, 30,  6, 1, 1, 7, false, 0),
        ],
        lfo_rate: 6, pms: 7, ams: 1,
        psg_mix: 0.40, psg_octave: 1, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.55,
    },
    ConsoleFmPreset {
        name: "Arcade FM Kick",
        category: "Game SFX",
        algorithm: 0,
        feedback: 6,
        ops: [
            op(2, 0, 12, 0, 31, 24, 12, 10, 12, false, 0),
            op(1, 0, 14, 0, 31, 22, 10,  9, 11, false, 0),
            op(0, 0, 10, 0, 31, 18,  8,  7, 10, false, 0),
            op(0, 0,  2, 0, 31, 15,  7,  6, 10, false, 0),
        ],
        lfo_rate: 1, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: -2, psg_noise_mix: 0.14,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedLow,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.1,
    },
    ConsoleFmPreset {
        name: "Arcade FM Snare",
        category: "Game SFX",
        algorithm: 4,
        feedback: 7,
        ops: [
            op(5,  3, 10, 0, 31, 21, 10, 9, 11, false, 0),
            op(1,  0,  5, 0, 31, 16,  8, 7, 11, false, 0),
            op(11, 7, 12, 0, 31, 22, 11, 9, 11, false, 0),
            op(3,  2,  6, 0, 31, 17,  8, 7, 11, false, 0),
        ],
        lfo_rate: 7, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 0, psg_noise_mix: 0.88,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Gen3Bright, stereo_spread: 0.2,
    },
    ConsoleFmPreset {
        name: "Arcade FM Hi-Hat",
        category: "Game SFX",
        algorithm: 0,
        feedback: 7,
        ops: [
            op(15, 3,  8, 0, 31, 24, 13, 11, 13, false, 0),
            op(13, 7, 10, 0, 31, 23, 12, 10, 13, false, 0),
            op(11, 2, 12, 0, 31, 22, 12, 10, 13, false, 0),
            op(9,  0,  4, 0, 31, 21, 11,  9, 13, false, 0),
        ],
        lfo_rate: 7, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: 1, psg_noise_mix: 0.95,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.2,
    },
    ConsoleFmPreset {
        name: "Arcade FM Tom",
        category: "Game SFX",
        algorithm: 4,
        feedback: 5,
        ops: [
            op(2, 2, 14, 1, 31, 19, 8, 7, 10, false, 0),
            op(1, 0,  4, 1, 31, 14, 6, 5, 10, false, 0),
            op(4, 6, 20, 1, 31, 20, 9, 8, 10, false, 0),
            op(1, 0,  5, 1, 31, 14, 6, 5, 10, false, 0),
        ],
        lfo_rate: 2, pms: 0, ams: 0,
        psg_mix: 0.0, psg_octave: -1, psg_noise_mix: 0.16,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedMid,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.3,
    },
    ConsoleFmPreset {
        name: "Chiptune PSG Arp",
        category: "Game SFX",
        algorithm: 4,
        feedback: 3,
        ops: [
            op(2, 0, 26, 1, 31, 14, 4, 3, 9, false, 0),
            op(1, 0, 10, 1, 31, 10, 3, 2, 9, false, 0),
            op(4, 1, 30, 1, 31, 15, 5, 4, 9, false, 0),
            op(2, 0, 12, 1, 31, 10, 3, 2, 9, false, 0),
        ],
        lfo_rate: 4, pms: 1, ams: 0,
        psg_mix: 0.95, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::CmosClean, filter: BoardFilter::Gen3Bright, stereo_spread: 0.35,
    },
    ConsoleFmPreset {
        name: "Boss Fanfare Brass",
        category: "Game SFX",
        algorithm: 5,
        feedback: 7,
        ops: [
            op(1, 0, 14, 1, 29, 10, 2, 2, 7, false, 0),
            op(1, 3,  6, 1, 30,  6, 1, 1, 7, false, 0),
            op(1, 7,  6, 1, 30,  6, 1, 1, 7, false, 0),
            op(2, 1, 12, 1, 28,  8, 2, 2, 7, false, 0),
        ],
        lfo_rate: 3, pms: 1, ams: 0,
        psg_mix: 0.28, psg_octave: 0, psg_noise_mix: 0.0,
        psg_noise_mode: PsgNoiseMode::White, psg_noise_rate: PsgNoiseRate::FixedHigh,
        dac: DacRevision::NmosLadder, filter: BoardFilter::Model1Warm, stereo_spread: 0.65,
    },
];

// ============================================================================
// Internal FM Operator & Voice State
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EgPhase {
    Attack,
    Decay1,
    Decay2,
    Release,
    Off,
}

#[derive(Debug, Clone, Copy)]
struct FmOpState {
    phase: u32,       // 20-bit phase accumulator
    eg_phase: EgPhase,
    eg_att: u32,      // 10-bit attenuation (0 = max, 1023 = silence)
    ssg_inv: bool,
    ssg_hold: bool,
}

impl FmOpState {
    const fn new() -> Self {
        Self {
            phase: 0,
            eg_phase: EgPhase::Off,
            eg_att: 1023,
            ssg_inv: false,
            ssg_hold: false,
        }
    }

    fn reset(&mut self) {
        self.phase = 0;
        self.eg_phase = EgPhase::Off;
        self.eg_att = 1023;
        self.ssg_inv = false;
        self.ssg_hold = false;
    }

    fn key_on(&mut self, op: &ConsoleFmOp, ssg_override: u8) {
        self.phase = 0;
        self.eg_att = 1023;
        let ssg = if ssg_override >= 8 { ssg_override } else { op.ssg_eg };
        self.ssg_inv = (ssg & 0x04) != 0;
        self.ssg_hold = false;
        if op.ar >= 31 {
            self.eg_att = 0;
            self.eg_phase = EgPhase::Decay1;
        } else {
            self.eg_phase = EgPhase::Attack;
        }
    }

    fn key_off(&mut self, op: &ConsoleFmOp, ssg_override: u8) {
        if self.eg_phase != EgPhase::Off && self.eg_phase != EgPhase::Release {
            let ssg = if ssg_override >= 8 { ssg_override } else { op.ssg_eg };
            if (ssg & 0x08) != 0 && self.ssg_inv {
                self.eg_att = (0x200_i32 - self.eg_att as i32).clamp(0, 1023) as u32;
                self.ssg_inv = false;
            }
            self.eg_phase = EgPhase::Release;
        }
    }

    #[inline]
    fn eg_increment(rate: u32, eg_counter: u32) -> u32 {
        if rate < 2 {
            return 0;
        }
        let r = rate.min(63);
        if r < 48 {
            let shift = 11 - (r >> 2);
            if (eg_counter & ((1 << shift) - 1)) == 0 {
                let step = ((eg_counter >> shift) & 7) as usize;
                EG_INC_PATTERN[(r & 3) as usize][step]
            } else {
                0
            }
        } else {
            let step = (eg_counter & 7) as usize;
            EG_INC_PATTERN[((r - 48) >> 2).min(3) as usize + 4][step]
        }
    }

    #[inline]
    fn tick_eg(
        &mut self,
        op: &ConsoleFmOp,
        keycode: u32,
        eg_counter: u32,
        attack_scale: f32,
        decay_scale: f32,
        release_scale: f32,
        ssg_override: u8,
    ) {
        let ssg = if ssg_override >= 8 { ssg_override } else { op.ssg_eg };
        let ssg_enabled = (ssg & 0x08) != 0;
        let rks = keycode >> (3 - (op.ksr & 3));

        match self.eg_phase {
            EgPhase::Off => {
                self.eg_att = 1023;
            }
            EgPhase::Attack => {
                let scaled_ar = ((op.ar as f32) * attack_scale).round().clamp(0.0, 31.0) as u32;
                if scaled_ar == 0 {
                    return;
                }
                let eff_rate = (scaled_ar * 2 + rks).min(63);
                if eff_rate >= 62 {
                    self.eg_att = 0;
                    self.eg_phase = EgPhase::Decay1;
                } else {
                    let inc = Self::eg_increment(eff_rate, eg_counter);
                    if inc > 0 {
                        let delta = ((!(self.eg_att as i32)) * (inc as i32)) >> 4;
                        self.eg_att = ((self.eg_att as i32) + delta).max(0) as u32;
                        if self.eg_att == 0 {
                            self.eg_phase = EgPhase::Decay1;
                        }
                    }
                }
            }
            EgPhase::Decay1 | EgPhase::Decay2 => {
                let base_r = if self.eg_phase == EgPhase::Decay1 { op.d1r } else { op.d2r };
                let scaled_r = if base_r == 0 {
                    0
                } else {
                    ((base_r as f32) * decay_scale).round().clamp(1.0, 31.0) as u32
                };
                if scaled_r > 0 && !self.ssg_hold {
                    let eff_rate = (scaled_r * 2 + rks).min(63);
                    let inc = Self::eg_increment(eff_rate, eg_counter);
                    let step = if ssg_enabled { inc << 2 } else { inc };
                    self.eg_att = (self.eg_att + step).min(1023);
                }
                if self.eg_phase == EgPhase::Decay1 {
                    let sl_thresh = if op.sl >= 15 { 0x3E0 } else { (op.sl as u32) << 5 };
                    if self.eg_att >= sl_thresh {
                        self.eg_phase = EgPhase::Decay2;
                    }
                }
                if ssg_enabled && self.eg_att >= 0x200 {
                    if (ssg & 0x01) != 0 {
                        // HOLD
                        if !self.ssg_hold {
                            if (ssg & 0x02) != 0 {
                                self.ssg_inv = !self.ssg_inv;
                            }
                            self.ssg_hold = true;
                        }
                        self.eg_att = 0x200;
                    } else {
                        // LOOP
                        if (ssg & 0x02) != 0 {
                            self.ssg_inv = !self.ssg_inv;
                        } else if (ssg & 0x04) == 0 {
                            self.phase = 0;
                        }
                        self.eg_att = 0;
                        self.eg_phase = if op.ar > 0 && op.ar < 31 {
                            EgPhase::Attack
                        } else {
                            EgPhase::Decay1
                        };
                    }
                }
            }
            EgPhase::Release => {
                let scaled_rr = ((op.rr as f32) * release_scale).round().clamp(1.0, 15.0) as u32;
                let eff_rate = (scaled_rr * 4 + 2 + rks).min(63);
                let inc = Self::eg_increment(eff_rate, eg_counter);
                self.eg_att = (self.eg_att + inc).min(1023);
                if self.eg_att >= 1023 {
                    self.eg_att = 1023;
                    self.eg_phase = EgPhase::Off;
                }
            }
        }
    }

    #[inline]
    fn current_eg_att(&self, op: &ConsoleFmOp, ssg_override: u8) -> u32 {
        let ssg = if ssg_override >= 8 { ssg_override } else { op.ssg_eg };
        if (ssg & 0x08) != 0 && self.ssg_inv {
            (0x200_i32 - self.eg_att as i32).clamp(0, 1023) as u32
        } else {
            self.eg_att.min(1023)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FmVoice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    ops: [FmOpState; 4],
    op1_fb0: i32,
    op1_fb1: i32,
    /// Cached 14-bit carrier output for DAC stage.
    last_out_14: i32,
}

impl FmVoice {
    const fn new() -> Self {
        Self {
            active: false,
            held: false,
            note: 60,
            velocity: 0.85,
            age: 0,
            ops: [FmOpState::new(); 4],
            op1_fb0: 0,
            op1_fb1: 0,
            last_out_14: 0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.held = false;
        self.age = 0;
        self.op1_fb0 = 0;
        self.op1_fb1 = 0;
        self.last_out_14 = 0;
        for op in &mut self.ops {
            op.reset();
        }
    }

    fn is_carrier(algorithm: u8, op_idx: usize) -> bool {
        match algorithm & 7 {
            0..=3 => op_idx == 3,
            4 => op_idx == 1 || op_idx == 3,
            5 | 6 => op_idx >= 1,
            _ => true,
        }
    }

    fn key_on(
        &mut self,
        note: u8,
        velocity: f32,
        age: u64,
        op_params: &[ConsoleFmOp; 4],
        algorithm: u8,
        ssg_override: u8,
    ) {
        self.active = true;
        self.held = true;
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.op1_fb0 = 0;
        self.op1_fb1 = 0;
        for i in 0..4 {
            let ssg = if Self::is_carrier(algorithm, i) { ssg_override } else { 0 };
            self.ops[i].key_on(&op_params[i], ssg);
        }
    }

    fn key_off(&mut self, op_params: &[ConsoleFmOp; 4], algorithm: u8, ssg_override: u8) {
        self.held = false;
        for i in 0..4 {
            let ssg = if Self::is_carrier(algorithm, i) { ssg_override } else { 0 };
            self.ops[i].key_off(&op_params[i], ssg);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn tick(
        &mut self,
        op_params: &[ConsoleFmOp; 4],
        algorithm: u8,
        feedback: u8,
        brightness: f32,
        pitch_bend_semi: f32,
        lfo_pm_cents: f32,
        lfo_am_att: u32,
        internal_rate: f32,
        eg_tick: bool,
        eg_counter: u32,
        attack_scale: f32,
        decay_scale: f32,
        release_scale: f32,
        ssg_override: u8,
    ) -> i32 {
        if !self.active {
            self.last_out_14 = 0;
            return 0;
        }

        let note_f = (self.note as f32) + pitch_bend_semi + (lfo_pm_cents / 100.0);
        let freq_hz = midi_note_to_hz(note_f).clamp(8.0, internal_rate * 0.45);
        // 20-bit base phase increment per internal FM tick
        let base_inc = ((freq_hz / internal_rate) * 1_048_576.0).clamp(1.0, 524_287.0) as u32;
        let keycode = ((self.note as i32 - 12).clamp(0, 93) / 3) as u32;

        // Tick Envelope Generators at FM_RATE / 3
        if eg_tick {
            let mut any_carrier_alive = false;
            for i in 0..4 {
                let is_car = Self::is_carrier(algorithm, i);
                let ssg = if is_car { ssg_override } else { 0 };
                self.ops[i].tick_eg(
                    &op_params[i],
                    keycode,
                    eg_counter,
                    attack_scale,
                    decay_scale,
                    release_scale,
                    ssg,
                );
                if is_car && self.ops[i].eg_phase != EgPhase::Off {
                    any_carrier_alive = true;
                }
            }
            if !any_carrier_alive {
                self.active = false;
                self.last_out_14 = 0;
                return 0;
            }
        }

        // Advance 20-bit phase accumulators with hardware DT & MUL
        for i in 0..4 {
            let p = &op_params[i];
            let dt_mag = (p.dt & 3) as usize;
            let dt_val = DETUNE_TABLE[keycode.min(31) as usize][dt_mag];
            let detuned = if (p.dt & 4) != 0 {
                base_inc.saturating_sub(dt_val)
            } else {
                base_inc.saturating_add(dt_val)
            };
            let mul = p.mul & 15;
            let inc = if mul == 0 {
                detuned >> 1
            } else {
                detuned.wrapping_mul(mul as u32)
            };
            self.ops[i].phase = self.ops[i].phase.wrapping_add(inc) & 0xFFFFF;
        }

        // Compute per-operator 10-bit total attenuation in the log domain
        // Velocity scales carriers naturally (~0..28 dB) and modulators subtly (~0..8 dB)
        let vel_car_att = ((1.0 - self.velocity) * 240.0) as u32;
        let vel_mod_att = ((1.0 - self.velocity) * 72.0) as u32;
        // Brightness knob (-1..+1) adjusts modulator attenuation by ±24 TL steps
        let bright_mod_delta = (-brightness * 192.0) as i32;

        let mut att = [0u32; 4];
        for i in 0..4 {
            let is_car = Self::is_carrier(algorithm, i);
            let ssg = if is_car { ssg_override } else { 0 };
            let eg_att = self.ops[i].current_eg_att(&op_params[i], ssg);
            let tl_att = ((op_params[i].tl.min(127)) as u32) << 3;
            let am_att = if op_params[i].am { lfo_am_att } else { 0 };
            let base = (eg_att + tl_att + am_att) as i32;
            let total = if is_car {
                base + (vel_car_att as i32)
            } else {
                base + (vel_mod_att as i32) + bright_mod_delta
            };
            att[i] = total.clamp(0, 1023) as u32;
        }

        // Exact 2-sample Operator-1 self-feedback: (fb0 + fb1) >> 1
        let fb_mod = if feedback == 0 {
            0
        } else {
            let fb_avg = (self.op1_fb0 + self.op1_fb1) >> 1;
            fb_avg >> (9 - feedback.min(7))
        };

        // Authentic slot execution: Op1 -> Op3 -> Op2 -> Op4 (with exact algorithm routing)
        let op1_phase = ((self.ops[0].phase >> 10) as i32 + fb_mod) as u32;
        let op1 = eval_log_fm_op(op1_phase, att[0]);
        self.op1_fb1 = self.op1_fb0;
        self.op1_fb0 = op1;

        let p2_base = (self.ops[1].phase >> 10) as i32;
        let p3_base = (self.ops[2].phase >> 10) as i32;
        let p4_base = (self.ops[3].phase >> 10) as i32;

        let out_14 = match algorithm & 7 {
            0 => {
                // Op1 -> Op2 -> Op3 -> Op4 -> Out
                let op2 = eval_log_fm_op((p2_base + (op1 >> 2)) as u32, att[1]);
                let op3 = eval_log_fm_op((p3_base + (op2 >> 2)) as u32, att[2]);
                eval_log_fm_op((p4_base + (op3 >> 2)) as u32, att[3])
            }
            1 => {
                // (Op1 + Op2) -> Op3 -> Op4 -> Out
                let op2 = eval_log_fm_op(p2_base as u32, att[1]);
                let op3 = eval_log_fm_op((p3_base + ((op1 + op2) >> 2)) as u32, att[2]);
                eval_log_fm_op((p4_base + (op3 >> 2)) as u32, att[3])
            }
            2 => {
                // (Op1 + (Op2 -> Op3)) -> Op4 -> Out
                let op2 = eval_log_fm_op(p2_base as u32, att[1]);
                let op3 = eval_log_fm_op((p3_base + (op2 >> 2)) as u32, att[2]);
                eval_log_fm_op((p4_base + ((op1 + op3) >> 2)) as u32, att[3])
            }
            3 => {
                // ((Op1 -> Op2) + Op3) -> Op4 -> Out
                let op3 = eval_log_fm_op(p3_base as u32, att[2]);
                let op2 = eval_log_fm_op((p2_base + (op1 >> 2)) as u32, att[1]);
                eval_log_fm_op((p4_base + ((op2 + op3) >> 2)) as u32, att[3])
            }
            4 => {
                // (Op1 -> Op2) + (Op3 -> Op4) -> Out
                let op3 = eval_log_fm_op(p3_base as u32, att[2]);
                let op2 = eval_log_fm_op((p2_base + (op1 >> 2)) as u32, att[1]);
                let op4 = eval_log_fm_op((p4_base + (op3 >> 2)) as u32, att[3]);
                (op2 + op4).clamp(-8192, 8191)
            }
            5 => {
                // Op1 -> (Op2 + Op3 + Op4) -> Out
                let m = op1 >> 2;
                let op3 = eval_log_fm_op((p3_base + m) as u32, att[2]);
                let op2 = eval_log_fm_op((p2_base + m) as u32, att[1]);
                let op4 = eval_log_fm_op((p4_base + m) as u32, att[3]);
                (op2 + op3 + op4).clamp(-8192, 8191)
            }
            6 => {
                // (Op1 -> Op2) + Op3 + Op4 -> Out
                let op3 = eval_log_fm_op(p3_base as u32, att[2]);
                let op2 = eval_log_fm_op((p2_base + (op1 >> 2)) as u32, att[1]);
                let op4 = eval_log_fm_op(p4_base as u32, att[3]);
                (op2 + op3 + op4).clamp(-8192, 8191)
            }
            _ => {
                // Op1 + Op2 + Op3 + Op4 -> Out
                let op3 = eval_log_fm_op(p3_base as u32, att[2]);
                let op2 = eval_log_fm_op(p2_base as u32, att[1]);
                let op4 = eval_log_fm_op(p4_base as u32, att[3]);
                (op1 + op2 + op3 + op4).clamp(-8192, 8191)
            }
        };

        self.last_out_14 = out_14;
        out_14
    }
}

/// Apply authentic silicon DAC quantization to a single 14-bit signed FM voice sample.
#[inline]
pub fn apply_dac_revision(sample_14: i32, voice_active: bool, dac: DacRevision) -> f32 {
    match dac {
        DacRevision::NmosLadder => {
            // 14-bit -> 9-bit truncation with discrete NMOS crossover discontinuity.
            // Calibrated to black-box hardware measurement (~2.85 LSB crossover step,
            // H3 rising from -49 dB at mid-level to -28.4 dB at -35 dBFS quiet tails).
            let q = sample_14 >> 5; // [-256..255]
            let ladder = if q > 0 {
                q + 3
            } else if q < 0 {
                q - 3
            } else if voice_active {
                3
            } else {
                0
            };
            (ladder as f32) / 259.0
        }
        DacRevision::CmosClean => {
            let q = sample_14 >> 5;
            (q as f32) / 256.0
        }
        DacRevision::HiFi14Bit => (sample_14 as f32) / 8192.0,
    }
}

// ============================================================================
// Companion 4-Channel Programmable Sound Generator (SnPsg)
// ============================================================================

/// Companion 4-channel square + LFSR noise PSG (3 tone channels + 1 shift-register noise channel).
#[derive(Debug, Clone, Copy)]
pub struct SnPsg {
    tone_phase: [f32; 3],
    tone_freq: [f32; 3],
    tone_out: [bool; 3],
    tone_env: [f32; 3],
    tone_held: [bool; 3],
    tone_note: [u8; 3],
    noise_phase: f32,
    noise_lfsr: u16,
    noise_out: bool,
    noise_env: f32,
    noise_held: bool,
}

impl SnPsg {
    pub const fn new() -> Self {
        Self {
            tone_phase: [0.0; 3],
            tone_freq: [220.0, 220.0, 220.0],
            tone_out: [false; 3],
            tone_env: [0.0; 3],
            tone_held: [false; 3],
            tone_note: [60; 3],
            noise_phase: 0.0,
            noise_lfsr: 0x8000,
            noise_out: false,
            noise_env: 0.0,
            noise_held: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn note_on(&mut self, note: u8, velocity: f32, octave_shift: i8, next_slot: usize) {
        let ch = next_slot % 3;
        let shifted_note = (note as i32 + (octave_shift as i32) * 12).clamp(12, 115) as f32;
        // Subtle detune on Ch1/Ch2 for rich console unison when playing chords
        let detune = match ch {
            0 => 0.0,
            1 => 0.04,
            _ => -0.04,
        };
        self.tone_note[ch] = note;
        self.tone_freq[ch] = midi_note_to_hz(shifted_note + detune);
        self.tone_env[ch] = velocity.clamp(0.1, 1.0);
        self.tone_held[ch] = true;

        // Also update Ch2 frequency for Ch3-linked noise pitch tracking
        if ch != 2 && !self.tone_held[2] {
            self.tone_freq[2] = midi_note_to_hz(shifted_note);
        }

        // Trigger noise channel
        self.noise_lfsr = 0x8000;
        self.noise_env = velocity.clamp(0.1, 1.0);
        self.noise_held = true;
    }

    pub fn note_off(&mut self, note: u8) {
        let mut any_held = false;
        for ch in 0..3 {
            if self.tone_note[ch] == note {
                self.tone_held[ch] = false;
            }
            if self.tone_held[ch] {
                any_held = true;
            }
        }
        if !any_held {
            self.noise_held = false;
        }
    }

    #[inline]
    pub fn tick(
        &mut self,
        internal_rate: f32,
        pitch_bend_semi: f32,
        psg_mix: f32,
        noise_mix: f32,
        noise_mode: PsgNoiseMode,
        noise_rate: PsgNoiseRate,
    ) -> f32 {
        if psg_mix <= 1e-4 && noise_mix <= 1e-4 {
            return 0.0;
        }

        let bend_ratio = 2.0_f32.powf(pitch_bend_semi / 12.0);
        let rel_decay = (-1.0 / (0.08 * internal_rate)).exp();
        let noise_decay = match noise_mode {
            PsgNoiseMode::Periodic => (-1.0 / (0.25 * internal_rate)).exp(),
            PsgNoiseMode::White => (-1.0 / (0.09 * internal_rate)).exp(),
        };

        let mut tone_sum = 0.0_f32;
        for ch in 0..3 {
            if !self.tone_held[ch] {
                self.tone_env[ch] *= rel_decay;
                if self.tone_env[ch] < 1e-4 {
                    self.tone_env[ch] = 0.0;
                }
            }
            if self.tone_env[ch] > 0.0 {
                let f = (self.tone_freq[ch] * bend_ratio).clamp(20.0, internal_rate * 0.45);
                self.tone_phase[ch] += (2.0 * f) / internal_rate;
                if self.tone_phase[ch] >= 1.0 {
                    self.tone_phase[ch] -= 1.0;
                    self.tone_out[ch] = !self.tone_out[ch];
                }
                // Quantize envelope to authentic 4-bit PSG attenuation table (0..15)
                let att_idx = ((1.0 - self.tone_env[ch]) * 14.0).round().clamp(0.0, 15.0) as usize;
                let amp = PSG_VOL_TABLE[att_idx];
                tone_sum += if self.tone_out[ch] { amp } else { -amp };
            }
        }

        // Shift-register noise channel
        let mut noise_sample = 0.0_f32;
        if noise_mix > 1e-4 {
            if !self.noise_held || noise_mode == PsgNoiseMode::White {
                self.noise_env *= noise_decay;
                if self.noise_env < 1e-4 {
                    self.noise_env = 0.0;
                }
            }
            if self.noise_env > 0.0 {
                let shift_hz = match noise_rate {
                    PsgNoiseRate::FixedHigh => 6991.0,
                    PsgNoiseRate::FixedMid => 3495.5,
                    PsgNoiseRate::FixedLow => 1747.7,
                    PsgNoiseRate::Ch3Linked => {
                        // In periodic mode (16-step shift), multiply by 16 so fundamental matches note pitch!
                        let mult = if noise_mode == PsgNoiseMode::Periodic { 16.0 } else { 2.0 };
                        (self.tone_freq[2] * bend_ratio * mult).clamp(40.0, internal_rate * 0.95)
                    }
                };
                self.noise_phase += shift_hz / internal_rate;
                while self.noise_phase >= 1.0 {
                    self.noise_phase -= 1.0;
                    let fb = match noise_mode {
                        PsgNoiseMode::White => (self.noise_lfsr & 1) ^ ((self.noise_lfsr >> 3) & 1),
                        PsgNoiseMode::Periodic => self.noise_lfsr & 1,
                    };
                    self.noise_lfsr = (self.noise_lfsr >> 1) | (fb << 15);
                    if self.noise_lfsr == 0 {
                        self.noise_lfsr = 0x8000;
                    }
                    self.noise_out = (self.noise_lfsr & 1) != 0;
                }
                let att_idx = ((1.0 - self.noise_env) * 14.0).round().clamp(0.0, 15.0) as usize;
                let amp = PSG_VOL_TABLE[att_idx];
                noise_sample = if self.noise_out { amp } else { -amp };
            }
        }

        // Authentic console board mixing ratio: PSG sits ~9 dB below full-scale FM voice
        (tone_sum * 0.19 * psg_mix) + (noise_sample * 0.26 * noise_mix)
    }
}

// ============================================================================
// Sample-Rate-Invariant Board Analog Low-Pass Filter
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct BoardAnalogFilter {
    // 1-pole state (Model1Warm / Model1Muffled)
    lp1_a: f32,
    lp1_b: f32,
    // 2-pole Cytomic TPT SVF state (Gen3Bright Butterworth 7.8 kHz)
    ic1eq: f32,
    ic2eq: f32,
    // Precomputed coefficients
    a1_warm: f32,
    a1_warm_buf: f32,
    a1_muf_a: f32,
    a1_muf_b: f32,
    svf_a1: f32,
    svf_a2: f32,
    svf_a3: f32,
}

impl BoardAnalogFilter {
    fn new(sr: f32) -> Self {
        let mut f = Self {
            lp1_a: 0.0,
            lp1_b: 0.0,
            ic1eq: 0.0,
            ic2eq: 0.0,
            a1_warm: 0.3,
            a1_warm_buf: 0.6,
            a1_muf_a: 0.2,
            a1_muf_b: 0.35,
            svf_a1: 0.0,
            svf_a2: 0.0,
            svf_a3: 0.0,
        };
        f.set_sample_rate(sr);
        f
    }

    fn clear(&mut self) {
        self.lp1_a = 0.0;
        self.lp1_b = 0.0;
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let fs = sr.max(8_000.0);
        // Bilinear/TPT 1-pole coefficients: g / (1 + g)
        // Model1Warm: primary 3.39 kHz RC LPF + gentle 11.5 kHz output buffer op-amp pole
        // (calibrated to measured -18.9 dB @ 8.1 kHz / -21.6 dB @ 14.9 kHz ladder rolloff).
        let g_warm = (PI * 3390.0_f32.min(fs * 0.45) / fs).tan();
        self.a1_warm = g_warm / (1.0 + g_warm);

        let g_warm_buf = (PI * 11_500.0_f32.min(fs * 0.45) / fs).tan();
        self.a1_warm_buf = g_warm_buf / (1.0 + g_warm_buf);

        let g_muf_a = (PI * 2100.0_f32.min(fs * 0.45) / fs).tan();
        self.a1_muf_a = g_muf_a / (1.0 + g_muf_a);

        let g_muf_b = (PI * 4200.0_f32.min(fs * 0.45) / fs).tan();
        self.a1_muf_b = g_muf_b / (1.0 + g_muf_b);

        // 2nd-order Butterworth (Q = 1/sqrt(2), k = sqrt(2)) at 7.8 kHz
        let g_bw = (PI * 7800.0_f32.min(fs * 0.45) / fs).tan();
        let k = core::f32::consts::SQRT_2;
        self.svf_a1 = 1.0 / (1.0 + g_bw * (g_bw + k));
        self.svf_a2 = g_bw * self.svf_a1;
        self.svf_a3 = g_bw * self.svf_a2;
    }

    #[inline]
    fn process(&mut self, x: f32, mode: BoardFilter) -> f32 {
        match mode {
            BoardFilter::Model1Warm => {
                // TPT 1-pole low-pass at 3.39 kHz + gentle 11.5 kHz output buffer pole
                let v1 = (x - self.lp1_a) * self.a1_warm;
                let y1 = v1 + self.lp1_a;
                self.lp1_a = y1 + v1;

                let v2 = (y1 - self.lp1_b) * self.a1_warm_buf;
                let y2 = v2 + self.lp1_b;
                self.lp1_b = y2 + v2;
                y2
            }
            BoardFilter::Model1Muffled => {
                // Cascaded TPT 1-pole at 2.1 kHz + 4.2 kHz
                let v1 = (x - self.lp1_a) * self.a1_muf_a;
                let y1 = v1 + self.lp1_a;
                self.lp1_a = y1 + v1;

                let v2 = (y1 - self.lp1_b) * self.a1_muf_b;
                let y2 = v2 + self.lp1_b;
                self.lp1_b = y2 + v2;
                y2
            }
            BoardFilter::Gen3Bright => {
                // Cytomic TPT SVF 2nd-order Butterworth LP at 7.8 kHz
                let v3 = x - self.ic2eq;
                let v1 = self.svf_a1 * self.ic1eq + self.svf_a2 * v3;
                let v2 = self.ic2eq + self.svf_a2 * self.ic1eq + self.svf_a3 * v3;
                self.ic1eq = 2.0 * v1 - self.ic1eq;
                self.ic2eq = 2.0 * v2 - self.ic2eq;
                v2
            }
            BoardFilter::BypassStudio => x,
        }
    }
}

/// 4-point cubic Hermite interpolation at `t in [0, 1]`.
#[inline]
fn hermite4(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

// ============================================================================
// Main Instrument: SympConsoleFmEngine
// ============================================================================

/// Flagship 16-Bit 4-Operator Log-Domain FM + Companion PSG Console Synthesizer.
#[derive(Clone)]
pub struct SympConsoleFmEngine {
    sample_rate: f32,
    current_preset: usize,

    // Active patch parameters
    algorithm: u8,
    feedback: u8,
    brightness: f32,
    ops: [ConsoleFmOp; 4],
    attack_scale: f32,
    decay_scale: f32,
    release_scale: f32,
    ssg_override: u8,
    lfo_rate: u8,
    pms: u8,
    ams: u8,

    // Companion PSG parameters
    psg_mix: f32,
    psg_octave: i8,
    psg_noise_mix: f32,
    psg_noise_mode: PsgNoiseMode,
    psg_noise_rate: PsgNoiseRate,

    // Hardware & output parameters
    dac: DacRevision,
    board_filter: BoardFilter,
    clock_region: ClockRegion,
    stereo_spread: f32,
    master_gain: f32,

    // Runtime synth state
    voices: [FmVoice; CONSOLE_FM_MAX_VOICES],
    voice_age_counter: u64,
    psg: SnPsg,
    psg_note_slot: usize,
    pitch_bend_semi: f32,
    mod_wheel: f32,

    // Hardware clock & LFO state
    eg_prescaler: u8,
    eg_counter: u32,
    lfo_divider_cnt: u32,
    lfo_step: u8,

    // Fractional resampler (internal FM rate -> host sample rate)
    resample_phase: f64,
    hist_l: [f32; 4],
    hist_r: [f32; 4],

    // Output stage (Board LPF + DC blocker)
    filter_l: BoardAnalogFilter,
    filter_r: BoardAnalogFilter,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl SympConsoleFmEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let mut engine = Self {
            sample_rate: sr,
            current_preset: 0,
            algorithm: 4,
            feedback: 6,
            brightness: 0.0,
            ops: CONSOLE_FM_PRESETS[0].ops,
            attack_scale: 1.0,
            decay_scale: 1.0,
            release_scale: 1.0,
            ssg_override: 0,
            lfo_rate: 2,
            pms: 0,
            ams: 0,
            psg_mix: 0.0,
            psg_octave: -1,
            psg_noise_mix: 0.0,
            psg_noise_mode: PsgNoiseMode::White,
            psg_noise_rate: PsgNoiseRate::FixedHigh,
            dac: DacRevision::NmosLadder,
            board_filter: BoardFilter::Model1Warm,
            clock_region: ClockRegion::Ntsc,
            stereo_spread: 0.2,
            master_gain: 0.82,
            voices: [FmVoice::new(); CONSOLE_FM_MAX_VOICES],
            voice_age_counter: 0,
            psg: SnPsg::new(),
            psg_note_slot: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            eg_prescaler: 0,
            eg_counter: 0,
            lfo_divider_cnt: 0,
            lfo_step: 0,
            resample_phase: 0.0,
            hist_l: [0.0; 4],
            hist_r: [0.0; 4],
            filter_l: BoardAnalogFilter::new(sr),
            filter_r: BoardAnalogFilter::new(sr),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
        };
        engine.apply_preset(&CONSOLE_FM_PRESETS[0]);
        engine
    }

    pub fn apply_preset(&mut self, preset: &ConsoleFmPreset) {
        self.algorithm = preset.algorithm & 7;
        self.feedback = preset.feedback & 7;
        self.brightness = 0.0;
        self.ops = preset.ops;
        self.attack_scale = 1.0;
        self.decay_scale = 1.0;
        self.release_scale = 1.0;
        self.ssg_override = 0;
        self.lfo_rate = preset.lfo_rate & 7;
        self.pms = preset.pms & 7;
        self.ams = preset.ams & 3;
        self.psg_mix = preset.psg_mix.clamp(0.0, 1.0);
        self.psg_octave = preset.psg_octave.clamp(-2, 2);
        self.psg_noise_mix = preset.psg_noise_mix.clamp(0.0, 1.0);
        self.psg_noise_mode = preset.psg_noise_mode;
        self.psg_noise_rate = preset.psg_noise_rate;
        self.dac = preset.dac;
        self.board_filter = preset.filter;
        self.stereo_spread = preset.stereo_spread.clamp(0.0, 1.0);
    }

    fn allocate_voice(&mut self, note: u8) -> usize {
        // 1. Reuse voice already playing the same note
        for i in 0..CONSOLE_FM_MAX_VOICES {
            if self.voices[i].active && self.voices[i].note == note {
                return i;
            }
        }
        // 2. Find an inactive voice
        for i in 0..CONSOLE_FM_MAX_VOICES {
            if !self.voices[i].active {
                return i;
            }
        }
        // 3. Steal oldest released voice
        let mut best_rel = None;
        let mut oldest_rel_age = u64::MAX;
        for i in 0..CONSOLE_FM_MAX_VOICES {
            if !self.voices[i].held && self.voices[i].age < oldest_rel_age {
                oldest_rel_age = self.voices[i].age;
                best_rel = Some(i);
            }
        }
        if let Some(idx) = best_rel {
            return idx;
        }
        // 4. Steal oldest active voice
        let mut best = 0;
        let mut oldest = u64::MAX;
        for i in 0..CONSOLE_FM_MAX_VOICES {
            if self.voices[i].age < oldest {
                oldest = self.voices[i].age;
                best = i;
            }
        }
        best
    }

    fn handle_event(&mut self, ev: SympEvent) {
        match ev.kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    self.handle_note_off(note);
                } else {
                    self.voice_age_counter = self.voice_age_counter.wrapping_add(1);
                    let idx = self.allocate_voice(note);
                    self.voices[idx].key_on(
                        note,
                        velocity,
                        self.voice_age_counter,
                        &self.ops,
                        self.algorithm,
                        self.ssg_override,
                    );
                    self.psg.note_on(note, velocity, self.psg_octave, self.psg_note_slot);
                    self.psg_note_slot = (self.psg_note_slot + 1) % 3;
                }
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
                    7 => self.master_gain = v,
                    74 => self.brightness = (v * 2.0 - 1.0).clamp(-1.0, 1.0),
                    120 | 123 => {
                        for voice in &mut self.voices {
                            voice.key_off(&self.ops, self.algorithm, self.ssg_override);
                        }
                        self.psg.reset();
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = pressure.clamp(0.0, 1.0);
            }
            SympEventKind::ParamSet { .. } => {}
            _ => {}
        }
    }

    fn handle_note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.held && v.note == note {
                v.key_off(&self.ops, self.algorithm, self.ssg_override);
            }
        }
        self.psg.note_off(note);
    }

    /// Advance the internal FM + PSG silicon clock by one tick (~53,267 Hz NTSC / ~52,781 Hz PAL).
    #[inline]
    fn tick_internal(&mut self) -> (f32, f32) {
        let internal_rate = self.clock_region.internal_rate_hz();

        // Hardware EG prescaler: ticks once every 3 FM samples
        self.eg_prescaler += 1;
        let eg_tick = if self.eg_prescaler >= 3 {
            self.eg_prescaler = 0;
            self.eg_counter = self.eg_counter.wrapping_add(1);
            true
        } else {
            false
        };

        // Hardware LFO (128-step triangle AM + sine-like PM)
        let div = LFO_DIVIDERS[(self.lfo_rate & 7) as usize];
        self.lfo_divider_cnt += 1;
        if self.lfo_divider_cnt >= div {
            self.lfo_divider_cnt = 0;
            self.lfo_step = (self.lfo_step + 1) & 127;
        }
        let lfo_tri = if self.lfo_step < 64 {
            (self.lfo_step as u32) << 1
        } else {
            ((127 - self.lfo_step) as u32) << 1
        }; // 0..126
        let lfo_am_att = lfo_tri >> LFO_AM_SHIFTS[(self.ams & 3) as usize];
        let lfo_phase_rad = (self.lfo_step as f32) * (core::f32::consts::TAU / 128.0);
        let pms_cents = LFO_PM_CENTS[(self.pms & 7) as usize] + self.mod_wheel * 35.0;
        let lfo_pm_cents = lfo_phase_rad.sin() * pms_cents;

        // Tick all 6 FM voices + apply per-voice silicon DAC
        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;
        let spread = self.stereo_spread;

        for i in 0..CONSOLE_FM_MAX_VOICES {
            let s14 = self.voices[i].tick(
                &self.ops,
                self.algorithm,
                self.feedback,
                self.brightness,
                self.pitch_bend_semi,
                lfo_pm_cents,
                lfo_am_att,
                internal_rate,
                eg_tick,
                self.eg_counter,
                self.attack_scale,
                self.decay_scale,
                self.release_scale,
                self.ssg_override,
            );
            let dac_sample = apply_dac_revision(s14, self.voices[i].active, self.dac);
            let pan = (VOICE_PAN_SPREAD[i] * spread).clamp(-1.0, 1.0);
            let gl = 0.5 * (1.0 - pan * 0.65);
            let gr = 0.5 * (1.0 + pan * 0.65);
            sum_l += dac_sample * gl;
            sum_r += dac_sample * gr;
        }

        // Scale 6-voice FM bus cleanly with headroom
        let fm_gain = 0.52;
        let psg_out = self.psg.tick(
            internal_rate,
            self.pitch_bend_semi,
            self.psg_mix,
            self.psg_noise_mix,
            self.psg_noise_mode,
            self.psg_noise_rate,
        );

        (sum_l * fm_gain + psg_out, sum_r * fm_gain + psg_out)
    }
}

impl SympInstrument for SympConsoleFmEngine {
    fn instrument_id(&self) -> &'static str {
        "symp.console_fm"
    }

    fn display_name(&self) -> &'static str {
        "SYMP ConsoleFM 16"
    }

    fn category(&self) -> &'static str {
        "Synth"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &CONSOLE_FM_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.algorithm as f32,
            1 => self.feedback as f32,
            2 => self.brightness,
            3 => self.ops[0].mul as f32,
            4 => self.ops[1].mul as f32,
            5 => self.ops[2].mul as f32,
            6 => self.ops[3].mul as f32,
            7 => self.ops[0].dt as f32,
            8 => self.ops[1].dt as f32,
            9 => self.ops[2].dt as f32,
            10 => self.ops[3].dt as f32,
            11 => self.ops[0].tl as f32,
            12 => self.ops[1].tl as f32,
            13 => self.ops[2].tl as f32,
            14 => self.ops[3].tl as f32,
            15 => self.attack_scale,
            16 => self.decay_scale,
            17 => self.release_scale,
            18 => self.ssg_override as f32,
            19 => self.lfo_rate as f32,
            20 => self.pms as f32,
            21 => self.ams as f32,
            22 => self.psg_mix,
            23 => self.psg_octave as f32,
            24 => self.psg_noise_mix,
            25 => self.psg_noise_mode as u8 as f32,
            26 => self.psg_noise_rate as u8 as f32,
            27 => self.dac as u8 as f32,
            28 => self.board_filter as u8 as f32,
            29 => self.clock_region as u8 as f32,
            30 => self.stereo_spread,
            31 => self.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = CONSOLE_FM_PARAM_SPECS.get(id as usize) else {
            return;
        };
        let v = spec.clamp(value);
        match id {
            0 => self.algorithm = (v as u8) & 7,
            1 => self.feedback = (v as u8) & 7,
            2 => self.brightness = v,
            3 => self.ops[0].mul = (v as u8) & 15,
            4 => self.ops[1].mul = (v as u8) & 15,
            5 => self.ops[2].mul = (v as u8) & 15,
            6 => self.ops[3].mul = (v as u8) & 15,
            7 => self.ops[0].dt = (v as u8) & 7,
            8 => self.ops[1].dt = (v as u8) & 7,
            9 => self.ops[2].dt = (v as u8) & 7,
            10 => self.ops[3].dt = (v as u8) & 7,
            11 => self.ops[0].tl = (v as u8).min(127),
            12 => self.ops[1].tl = (v as u8).min(127),
            13 => self.ops[2].tl = (v as u8).min(127),
            14 => self.ops[3].tl = (v as u8).min(127),
            15 => self.attack_scale = v,
            16 => self.decay_scale = v,
            17 => self.release_scale = v,
            18 => self.ssg_override = (v as u8).min(15),
            19 => self.lfo_rate = (v as u8) & 7,
            20 => self.pms = (v as u8) & 7,
            21 => self.ams = (v as u8) & 3,
            22 => self.psg_mix = v,
            23 => self.psg_octave = (v as i8).clamp(-2, 2),
            24 => self.psg_noise_mix = v,
            25 => self.psg_noise_mode = PsgNoiseMode::from_u32(v as u32),
            26 => self.psg_noise_rate = PsgNoiseRate::from_u32(v as u32),
            27 => self.dac = DacRevision::from_u32(v as u32),
            28 => self.board_filter = BoardFilter::from_u32(v as u32),
            29 => self.clock_region = ClockRegion::from_u32(v as u32),
            30 => self.stereo_spread = v,
            31 => self.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        CONSOLE_FM_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(CONSOLE_FM_PRESET_COUNT - 1);
        let p = &CONSOLE_FM_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP Sound Lab",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(CONSOLE_FM_PRESET_COUNT - 1);
        self.current_preset = idx;
        let preset = CONSOLE_FM_PRESETS[idx];
        self.apply_preset(&preset);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let fs = sr.max(8_000.0);
        self.sample_rate = fs;
        self.filter_l.set_sample_rate(fs);
        self.filter_r.set_sample_rate(fs);
        self.dc_l.set_sample_rate(fs, 15.0);
        self.dc_r.set_sample_rate(fs, 15.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.voice_age_counter = 0;
        self.psg.reset();
        self.psg_note_slot = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.eg_prescaler = 0;
        self.eg_counter = 0;
        self.lfo_divider_cnt = 0;
        self.lfo_step = 0;
        self.resample_phase = 0.0;
        self.hist_l = [0.0; 4];
        self.hist_r = [0.0; 4];
        self.filter_l.clear();
        self.filter_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let step = (self.clock_region.internal_rate_hz() as f64) / (self.sample_rate as f64);
        let gain = self.master_gain;
        let bfilt = self.board_filter;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                self.handle_event(events[ev_idx]);
                ev_idx += 1;
            }

            self.resample_phase += step;
            while self.resample_phase >= 1.0 {
                self.resample_phase -= 1.0;
                let (nl, nr) = self.tick_internal();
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

            let fl = self.filter_l.process(raw_l, bfilt);
            let fr = self.filter_r.process(raw_r, bfilt);

            let dl = self.dc_l.process(fl) * gain;
            let dr = self.dc_r.process(fr) * gain;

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
    fn log_sin_and_exp_pow_tables_match_reference_sine() {
        let mut max_err = 0.0_f64;
        for phase in 0..1024u32 {
            let got = (eval_log_fm_op(phase, 0) as f64) / 8190.0;
            let angle = ((phase as f64) + 0.5) * core::f64::consts::TAU / 1024.0;
            let expected = angle.sin();
            let err = (got - expected).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 0.004,
            "Log-domain sine approximation error too large: {max_err}"
        );

        // Verify 6 dB attenuation step (64 in 10-bit att = 1 octave = 0.5x amplitude)
        let peak_0 = eval_log_fm_op(255, 0) as f64;
        let peak_6db = eval_log_fm_op(255, 64) as f64;
        let ratio = peak_6db / peak_0;
        assert!(
            (ratio - 0.5).abs() < 0.01,
            "Expected 0.5x at 64 att steps (-6 dB), got {ratio}"
        );
    }

    #[test]
    fn nmos_ladder_differs_from_cmos_on_quiet_tails() {
        // Test quiet signal crossing zero (14-bit values around -64..+64)
        let mut diff_energy = 0.0_f32;
        for s in -64..=64 {
            let nmos = apply_dac_revision(s, true, DacRevision::NmosLadder);
            let cmos = apply_dac_revision(s, true, DacRevision::CmosClean);
            let d = nmos - cmos;
            diff_energy += d * d;
        }
        assert!(
            diff_energy > 0.01,
            "Expected measurable NMOS ladder crossover difference vs CMOS, got {diff_energy}"
        );

        // Verify HiFi14Bit resolves sub-9-bit steps that 9-bit CMOS truncates
        let hifi_a = apply_dac_revision(10, true, DacRevision::HiFi14Bit);
        let hifi_b = apply_dac_revision(20, true, DacRevision::HiFi14Bit);
        let cmos_a = apply_dac_revision(10, true, DacRevision::CmosClean);
        let cmos_b = apply_dac_revision(20, true, DacRevision::CmosClean);
        assert!(hifi_b > hifi_a, "HiFi 14-bit must distinguish 10 vs 20");
        assert_eq!(cmos_a, cmos_b, "9-bit CMOS must truncate 10 and 20 identically");
    }

    #[test]
    fn board_filters_show_authentic_high_frequency_attenuation() {
        let sr = 48_000.0_f32;
        let measure_hf_gain = |mode: BoardFilter, freq_hz: f32| -> f32 {
            let mut f = BoardAnalogFilter::new(sr);
            let mut energy = 0.0_f32;
            let n = 4096;
            for i in 0..n {
                let x = (core::f32::consts::TAU * freq_hz * (i as f32) / sr).sin();
                let y = f.process(x, mode);
                if i >= 1024 {
                    energy += y * y;
                }
            }
            (energy / ((n - 1024) as f32) * 2.0).sqrt()
        };

        let g_bypass = measure_hf_gain(BoardFilter::BypassStudio, 8000.0);
        let g_gen3 = measure_hf_gain(BoardFilter::Gen3Bright, 8000.0);
        let g_warm = measure_hf_gain(BoardFilter::Model1Warm, 8000.0);
        let g_muffled = measure_hf_gain(BoardFilter::Model1Muffled, 8000.0);

        assert!(g_bypass > 0.99, "Bypass should be flat: {g_bypass}");
        assert!(
            g_gen3 < g_bypass && g_gen3 > 0.55,
            "Gen3Bright (7.8k Butterworth) at 8k should be near -3 dB (~0.68): {g_gen3}"
        );
        assert!(
            g_warm < g_gen3 && g_warm > 0.25,
            "Model1Warm (3.39k 1-pole) should attenuate 8k more than Gen3Bright: {g_warm}"
        );
        assert!(
            g_muffled < g_warm,
            "Model1Muffled (2.1k) should attenuate 8k more than Model1Warm: {g_muffled} vs {g_warm}"
        );
    }

    #[test]
    fn all_80_presets_render_finite_bounded_audible_audio() {
        let mut engine = SympConsoleFmEngine::new(48_000.0);
        assert!(engine.preset_count() >= 80, "Expected 80+ presets");
        assert_eq!(engine.preset_count(), 80);

        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        for idx in 0..engine.preset_count() {
            engine.reset();
            engine.load_preset(idx);
            let meta = engine.preset_meta(idx);
            let note = if meta.category == "Bass" { 40 } else { 60 };
            let evs = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note, velocity: 0.9 },
            }];

            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;
            for blk in 0..32 {
                let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
                engine.process(e, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(l.is_finite() && r.is_finite(), "Preset '{}' non-finite", meta.name);
                    peak = peak.max(l.abs()).max(r.abs());
                    energy += l * l + r * r;
                }
            }
            let rms = (energy / (32.0 * 128.0)).sqrt();
            assert!(
                rms > 0.005,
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
        let engine = SympConsoleFmEngine::new(48_000.0);
        const FORBIDDEN: &[&str] = &[
            "sega",
            "genesis",
            "mega drive",
            "megadrive",
            "yamaha",
            "ym2612",
            "ym3438",
            "ym2608",
            "ym2151",
            "opn2",
            "opm",
            "plogue",
            "chipsynth",
            "sn76489",
            "texas instruments",
            "roland",
            "moog",
            "korg",
            "dx7",
            "dx100",
            "tx81z",
            "fb01",
            "rhodes",
            "wurlitzer",
            "fender",
            "marshall",
            "sonic",
            "streets of rage",
            "shinobi",
            "nintendo",
            "famicom",
            "gameboy",
            "atari",
            "commodore",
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
        let mut engine = SympConsoleFmEngine::new(48_000.0);
        assert!(engine.param_specs().len() >= 24);

        for spec in engine.param_specs() {
            let v = spec.clamp(spec.min + (spec.max - spec.min) * 0.42);
            engine.set_param(spec.id, v);
            let got = engine.get_param(spec.id);
            assert!(
                (got - v).abs() <= 1e-4,
                "Param {} ('{}') round-trip mismatch: set={v}, got={got}",
                spec.id,
                spec.name
            );
        }

        // Bit-determinism across reset()
        engine.load_preset(0);
        engine.reset();
        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 48, velocity: 0.85 },
        }];
        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        let mut bl = [0.0_f32; 256];
        let mut br = [0.0_f32; 256];

        engine.process(&evs, &mut al, &mut ar);
        engine.reset();
        engine.process(&evs, &mut bl, &mut br);

        assert_eq!(al, bl, "Left channel not bit-deterministic after reset()");
        assert_eq!(ar, br, "Right channel not bit-deterministic after reset()");
    }

    #[test]
    fn sample_rate_invariance_48k_vs_96k() {
        let render_rms = |sr: f32| -> f32 {
            let mut engine = SympConsoleFmEngine::new(sr);
            engine.load_preset(0); // Slap Bass 16
            let total_samples = (sr * 0.15) as usize;
            let mut out_l = vec![0.0_f32; total_samples];
            let mut out_r = vec![0.0_f32; total_samples];
            let evs = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 45, velocity: 0.9 },
            }];
            engine.process(&evs, &mut out_l, &mut out_r);
            let energy: f32 = out_l.iter().map(|s| s * s).sum();
            (energy / (total_samples as f32)).sqrt()
        };

        let rms_48 = render_rms(48_000.0);
        let rms_96 = render_rms(96_000.0);
        let rel_diff = ((rms_48 - rms_96).abs()) / rms_48.max(1e-6);
        assert!(
            rel_diff < 0.05,
            "48k vs 96k RMS diverged: rms_48={rms_48}, rms_96={rms_96}, rel_diff={rel_diff}"
        );
    }

    #[test]
    fn psg_periodic_and_white_noise_and_ssg_eg_all_modes_work() {
        let mut engine = SympConsoleFmEngine::new(48_000.0);
        // Test all 8 hardware SSG-EG modes (param 18 = 8..=15)
        for ssg in 8..=15 {
            engine.reset();
            engine.load_preset(56); // Punchy FM Kick has fast D1R/D2R so all 8 SSG-EG curves sweep cleanly
            engine.set_param(16, 2.5); // Fast decay scale so saw-up SSG modes complete full cycles within 200ms
            engine.set_param(18, ssg as f32);
            let mut l = [0.0_f32; 256];
            let mut r = [0.0_f32; 256];
            let evs = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 },
            }];
            let mut peak = 0.0_f32;
            for blk in 0..40 {
                let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
                engine.process(e, &mut l, &mut r);
                assert!(l.iter().all(|s| s.is_finite()));
                peak = l.iter().fold(peak, |m, &s| m.max(s.abs()));
            }
            assert!(peak > 0.05, "SSG-EG mode {ssg} produced weak output (peak={peak})");
        }

        // Test companion PSG with Ch3-linked periodic noise and white noise
        for mode in [0.0_f32, 1.0_f32] {
            for rate in [0.0_f32, 1.0, 2.0, 3.0] {
                engine.reset();
                engine.set_param(22, 0.7); // PSG Mix
                engine.set_param(24, 0.7); // PSG Noise Mix
                engine.set_param(25, mode);
                engine.set_param(26, rate);
                let mut l = [0.0_f32; 256];
                let mut r = [0.0_f32; 256];
                let evs = [SympEvent {
                    sample_offset: 0,
                    kind: SympEventKind::NoteOn { note: 57, velocity: 0.9 },
                }];
                engine.process(&evs, &mut l, &mut r);
                assert!(l.iter().all(|s| s.is_finite()));
                let peak = l.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
                assert!(peak > 0.02, "PSG mode={mode} rate={rate} silent");
            }
        }
    }
}
