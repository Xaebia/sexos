//! **SYMP GateVerb** — Studio-grade 80s New Wave Gated Reverb, Reverse Lookahead
//! Reverb, and Psychedelic Modulated Space.
//!
//! Zero external dependencies, strict 0-allocation real-time audio processing,
//! sample-rate-invariant time constants across 44.1 / 48 / 96 / 192 kHz, and
//! deterministic state reset.

use alloc::{boxed::Box, vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{FRAC_PI_2, TAU};

use symp_model::{ParamSpec, PresetMeta, SympEffect};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::space::soft_limit;

/// Total automatable parameters exposed by `SympGateVerb`.
pub const GATEVERB_PARAM_COUNT: usize = 16;

/// Total built-in factory presets in `GATEVERB_PRESETS`.
pub const GATEVERB_PRESET_COUNT: usize = 10;

/// Maximum circular lookahead buffer length (samples per channel) for reverse swell.
/// Holds up to 500 ms reverse grains at 96 kHz (2x grain span = 96,000 samples).
pub const MAX_REV_WIN: usize = 96_000;

const PRE_DELAY_BUF: usize = 32_768;

const ER_TAPS: usize = 12;
const ER_BUF: usize = 16_384;

const FDN_CHANNELS: usize = 8;
const FDN_BUF: usize = 16_384;

const SHIMMER_BUF: usize = 8_192;

/// Mutually prime early-reflection tap times (in milliseconds at unity room size).
const ER_TAP_MS: [f32; ER_TAPS] = [
    4.7, 7.3, 10.9, 14.3, 18.7, 23.1, 28.3, 33.7, 39.1, 45.7, 52.3, 60.1,
];

/// Early-reflection tap gains (alternating polarity for dense, metallic-free bloom).
const ER_TAP_GAINS: [f32; ER_TAPS] = [
    0.88, -0.82, 0.77, -0.72, 0.67, -0.63, 0.58, -0.54, 0.49, -0.45, 0.41, -0.37,
];

/// Mutually prime 8-channel FDN base delay times (in milliseconds at unity size).
const FDN_BASE_MS: [f32; FDN_CHANNELS] = [19.3, 23.9, 29.3, 35.1, 41.7, 48.9, 56.3, 64.7];

/// Quadrature phase offsets for the 8 modulated FDN channels.
const FDN_LFO_PHASES: [f32; FDN_CHANNELS] = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875];

/// Normalization factor for 8x8 Walsh-Hadamard orthogonal transform (`1 / sqrt(8)`).
const HADAMARD_NORM: f32 = 0.353_553_4;

/// Operating topology for `SympGateVerb`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateVerbMode {
    /// Dense 12-tap early reflections + 8-channel modulated Hadamard FDN slammed
    /// into a dry-transient sidechain noise gate with steep release.
    Gated80s = 0,
    /// Dual overlapping Hann-windowed reverse lookahead readers feeding the
    /// dense FDN diffuser for backwards pre-transient blooms.
    ReverseSwell = 1,
    /// Lush modulated 80s diffuser hall with stereo chorus-modulated FDN lines,
    /// octave shimmer feedback, and wide stereo decorrelation.
    PsychedelicSpace = 2,
}

impl GateVerbMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Gated80s,
            1 => Self::ReverseSwell,
            _ => Self::PsychedelicSpace,
        }
    }

    #[inline]
    pub fn from_f32(v: f32) -> Self {
        Self::from_u32(v.round().clamp(0.0, 2.0) as u32)
    }
}

/// Parameter IDs for `SympGateVerb`.
pub mod param {
    pub const MODE: u32 = 0;
    pub const ROOM_SIZE: u32 = 1;
    pub const DECAY: u32 = 2;
    pub const PRE_DELAY_MS: u32 = 3;
    pub const HF_DAMPING: u32 = 4;
    pub const LOW_CUT_HZ: u32 = 5;
    pub const GATE_THRESHOLD_DB: u32 = 6;
    pub const GATE_HOLD_MS: u32 = 7;
    pub const GATE_RELEASE_MS: u32 = 8;
    pub const REVERSE_WINDOW_MS: u32 = 9;
    pub const MOD_DEPTH: u32 = 10;
    pub const MOD_RATE_HZ: u32 = 11;
    pub const STEREO_WIDTH: u32 = 12;
    pub const CONSOLE_GRIT: u32 = 13;
    pub const WET_DRY_MIX: u32 = 14;
    pub const OUTPUT_GAIN: u32 = 15;
}

/// Complete 16-parameter control surface specification for `SympGateVerb`.
pub const GATEVERB_PARAM_SPECS: [ParamSpec; GATEVERB_PARAM_COUNT] = [
    ParamSpec::new(param::MODE, "Mode", "Mode", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(param::ROOM_SIZE, "Room Size", "Space", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(param::DECAY, "Decay", "Space", 0.0, 1.0, 0.68, "", false),
    ParamSpec::new(param::PRE_DELAY_MS, "Pre-Delay", "Space", 0.0, 160.0, 18.0, "ms", false),
    ParamSpec::new(param::HF_DAMPING, "HF Damping", "Tone", 0.0, 1.0, 0.58, "", false),
    ParamSpec::new(param::LOW_CUT_HZ, "Low Cut", "Tone", 20.0, 800.0, 110.0, "Hz", false),
    ParamSpec::new(
        param::GATE_THRESHOLD_DB,
        "Gate Threshold",
        "Gate",
        -60.0,
        0.0,
        -32.0,
        "dB",
        false,
    ),
    ParamSpec::new(
        param::GATE_HOLD_MS,
        "Gate Hold",
        "Gate",
        40.0,
        450.0,
        180.0,
        "ms",
        false,
    ),
    ParamSpec::new(
        param::GATE_RELEASE_MS,
        "Gate Release",
        "Gate",
        8.0,
        120.0,
        24.0,
        "ms",
        false,
    ),
    ParamSpec::new(
        param::REVERSE_WINDOW_MS,
        "Reverse Window",
        "Reverse",
        120.0,
        500.0,
        260.0,
        "ms",
        false,
    ),
    ParamSpec::new(param::MOD_DEPTH, "Mod Depth", "Mod", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(param::MOD_RATE_HZ, "Mod Rate", "Mod", 0.05, 5.0, 0.65, "Hz", false),
    ParamSpec::new(
        param::STEREO_WIDTH,
        "Stereo Width",
        "Output",
        0.0,
        1.5,
        1.10,
        "",
        false,
    ),
    ParamSpec::new(
        param::CONSOLE_GRIT,
        "Console Grit",
        "Tone",
        0.0,
        1.0,
        0.30,
        "",
        false,
    ),
    ParamSpec::new(
        param::WET_DRY_MIX,
        "Wet/Dry Mix",
        "Output",
        0.0,
        1.0,
        0.48,
        "",
        false,
    ),
    ParamSpec::new(
        param::OUTPUT_GAIN,
        "Output Gain",
        "Output",
        0.0,
        2.0,
        1.0,
        "",
        false,
    ),
];

/// Factory preset descriptor for `SympGateVerb`.
#[derive(Debug, Clone, Copy)]
pub struct GateVerbPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub mode: GateVerbMode,
    pub room_size: f32,
    pub decay: f32,
    pub pre_delay_ms: f32,
    pub hf_damping: f32,
    pub low_cut_hz: f32,
    pub gate_threshold_db: f32,
    pub gate_hold_ms: f32,
    pub gate_release_ms: f32,
    pub reverse_window_ms: f32,
    pub mod_depth: f32,
    pub mod_rate_hz: f32,
    pub stereo_width: f32,
    pub console_grit: f32,
    pub wet_dry_mix: f32,
    pub output_gain: f32,
    /// Internal voicing detail: gate attack time in ms (`0.5..10.0`).
    pub gate_attack_ms: f32,
    /// Internal voicing detail: gate floor gain (`0.0..0.25`).
    pub gate_floor: f32,
    /// Internal voicing detail: octave shimmer feedback amount in Space mode (`0.0..0.65`).
    pub shimmer_amount: f32,
}

/// 10 trademark-free factory presets spanning 80s gated drums, reverse swells,
/// and psychedelic modulated spaces.
pub const GATEVERB_PRESETS: [GateVerbPreset; GATEVERB_PRESET_COUNT] = [
    // 0: 80s Arena Snare Gate
    GateVerbPreset {
        name: "80s Arena Snare Gate",
        category: "Gated",
        mode: GateVerbMode::Gated80s,
        room_size: 0.72,
        decay: 0.78,
        pre_delay_ms: 16.0,
        hf_damping: 0.56,
        low_cut_hz: 130.0,
        gate_threshold_db: -34.0,
        gate_hold_ms: 190.0,
        gate_release_ms: 22.0,
        reverse_window_ms: 240.0,
        mod_depth: 0.22,
        mod_rate_hz: 0.55,
        stereo_width: 1.18,
        console_grit: 0.42,
        wet_dry_mix: 0.54,
        output_gain: 1.02,
        gate_attack_ms: 1.2,
        gate_floor: 0.0,
        shimmer_amount: 0.0,
    },
    // 1: New Wave Tom Smash
    GateVerbPreset {
        name: "New Wave Tom Smash",
        category: "Gated",
        mode: GateVerbMode::Gated80s,
        room_size: 0.80,
        decay: 0.82,
        pre_delay_ms: 22.0,
        hf_damping: 0.64,
        low_cut_hz: 95.0,
        gate_threshold_db: -32.0,
        gate_hold_ms: 250.0,
        gate_release_ms: 34.0,
        reverse_window_ms: 260.0,
        mod_depth: 0.28,
        mod_rate_hz: 0.48,
        stereo_width: 1.25,
        console_grit: 0.55,
        wet_dry_mix: 0.58,
        output_gain: 1.0,
        gate_attack_ms: 1.5,
        gate_floor: 0.0,
        shimmer_amount: 0.0,
    },
    // 2: Tight Studio Room Gate
    GateVerbPreset {
        name: "Tight Studio Room Gate",
        category: "Gated",
        mode: GateVerbMode::Gated80s,
        room_size: 0.36,
        decay: 0.52,
        pre_delay_ms: 6.0,
        hf_damping: 0.45,
        low_cut_hz: 160.0,
        gate_threshold_db: -28.0,
        gate_hold_ms: 95.0,
        gate_release_ms: 16.0,
        reverse_window_ms: 180.0,
        mod_depth: 0.12,
        mod_rate_hz: 0.70,
        stereo_width: 0.95,
        console_grit: 0.24,
        wet_dry_mix: 0.44,
        output_gain: 1.0,
        gate_attack_ms: 0.8,
        gate_floor: 0.0,
        shimmer_amount: 0.0,
    },
    // 3: Reverse Swell Dream
    GateVerbPreset {
        name: "Reverse Swell Dream",
        category: "Reverse",
        mode: GateVerbMode::ReverseSwell,
        room_size: 0.76,
        decay: 0.72,
        pre_delay_ms: 12.0,
        hf_damping: 0.42,
        low_cut_hz: 140.0,
        gate_threshold_db: -42.0,
        gate_hold_ms: 200.0,
        gate_release_ms: 40.0,
        reverse_window_ms: 340.0,
        mod_depth: 0.42,
        mod_rate_hz: 0.62,
        stereo_width: 1.30,
        console_grit: 0.22,
        wet_dry_mix: 0.62,
        output_gain: 1.0,
        gate_attack_ms: 2.0,
        gate_floor: 0.0,
        shimmer_amount: 0.0,
    },
    // 4: Backwards Vocal Halo
    GateVerbPreset {
        name: "Backwards Vocal Halo",
        category: "Reverse",
        mode: GateVerbMode::ReverseSwell,
        room_size: 0.64,
        decay: 0.64,
        pre_delay_ms: 24.0,
        hf_damping: 0.34,
        low_cut_hz: 240.0,
        gate_threshold_db: -40.0,
        gate_hold_ms: 180.0,
        gate_release_ms: 45.0,
        reverse_window_ms: 240.0,
        mod_depth: 0.36,
        mod_rate_hz: 0.85,
        stereo_width: 1.22,
        console_grit: 0.14,
        wet_dry_mix: 0.52,
        output_gain: 1.0,
        gate_attack_ms: 2.0,
        gate_floor: 0.0,
        shimmer_amount: 0.0,
    },
    // 5: Psychedelic Mod Hall
    GateVerbPreset {
        name: "Psychedelic Mod Hall",
        category: "Space",
        mode: GateVerbMode::PsychedelicSpace,
        room_size: 0.88,
        decay: 0.86,
        pre_delay_ms: 32.0,
        hf_damping: 0.38,
        low_cut_hz: 120.0,
        gate_threshold_db: -48.0,
        gate_hold_ms: 220.0,
        gate_release_ms: 60.0,
        reverse_window_ms: 300.0,
        mod_depth: 0.78,
        mod_rate_hz: 1.15,
        stereo_width: 1.40,
        console_grit: 0.26,
        wet_dry_mix: 0.56,
        output_gain: 1.0,
        gate_attack_ms: 2.0,
        gate_floor: 0.0,
        shimmer_amount: 0.16,
    },
    // 6: Massive Nonlinear Plate
    GateVerbPreset {
        name: "Massive Nonlinear Plate",
        category: "Gated",
        mode: GateVerbMode::Gated80s,
        room_size: 0.92,
        decay: 0.90,
        pre_delay_ms: 28.0,
        hf_damping: 0.48,
        low_cut_hz: 115.0,
        gate_threshold_db: -36.0,
        gate_hold_ms: 340.0,
        gate_release_ms: 28.0,
        reverse_window_ms: 320.0,
        mod_depth: 0.34,
        mod_rate_hz: 0.42,
        stereo_width: 1.32,
        console_grit: 0.48,
        wet_dry_mix: 0.60,
        output_gain: 1.0,
        gate_attack_ms: 1.0,
        gate_floor: 0.0,
        shimmer_amount: 0.0,
    },
    // 7: Dark Industrial Gate
    GateVerbPreset {
        name: "Dark Industrial Gate",
        category: "Gated",
        mode: GateVerbMode::Gated80s,
        room_size: 0.68,
        decay: 0.84,
        pre_delay_ms: 14.0,
        hf_damping: 0.86,
        low_cut_hz: 85.0,
        gate_threshold_db: -30.0,
        gate_hold_ms: 150.0,
        gate_release_ms: 12.0,
        reverse_window_ms: 220.0,
        mod_depth: 0.18,
        mod_rate_hz: 0.35,
        stereo_width: 1.05,
        console_grit: 0.85,
        wet_dry_mix: 0.55,
        output_gain: 1.02,
        gate_attack_ms: 0.6,
        gate_floor: 0.0,
        shimmer_amount: 0.0,
    },
    // 8: Shimmering Space Tail
    GateVerbPreset {
        name: "Shimmering Space Tail",
        category: "Space",
        mode: GateVerbMode::PsychedelicSpace,
        room_size: 0.94,
        decay: 0.92,
        pre_delay_ms: 42.0,
        hf_damping: 0.24,
        low_cut_hz: 180.0,
        gate_threshold_db: -50.0,
        gate_hold_ms: 240.0,
        gate_release_ms: 80.0,
        reverse_window_ms: 360.0,
        mod_depth: 0.62,
        mod_rate_hz: 0.72,
        stereo_width: 1.45,
        console_grit: 0.18,
        wet_dry_mix: 0.60,
        output_gain: 0.98,
        gate_attack_ms: 2.0,
        gate_floor: 0.0,
        shimmer_amount: 0.45,
    },
    // 9: Subtle Drum Ambience
    GateVerbPreset {
        name: "Subtle Drum Ambience",
        category: "Gated",
        mode: GateVerbMode::Gated80s,
        room_size: 0.42,
        decay: 0.46,
        pre_delay_ms: 8.0,
        hf_damping: 0.52,
        low_cut_hz: 145.0,
        gate_threshold_db: -38.0,
        gate_hold_ms: 130.0,
        gate_release_ms: 55.0,
        reverse_window_ms: 200.0,
        mod_depth: 0.15,
        mod_rate_hz: 0.60,
        stereo_width: 1.02,
        console_grit: 0.16,
        wet_dry_mix: 0.30,
        output_gain: 1.0,
        gate_attack_ms: 2.5,
        gate_floor: 0.04,
        shimmer_amount: 0.0,
    },
];

/// Internal gate envelope state machine for `Gated80s`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateState {
    Closed,
    Open,
    Hold,
    Release,
}

/// Pre-allocated power-of-two ring buffer (zero RT allocations, heap-backed to avoid stack bloat).
#[derive(Clone)]
struct RingLine {
    buf: Box<[f32]>,
    mask: usize,
    write_idx: usize,
}

impl RingLine {
    fn new(power_of_two_len: usize) -> Self {
        debug_assert!(power_of_two_len.is_power_of_two());
        Self {
            buf: vec![0.0_f32; power_of_two_len].into_boxed_slice(),
            mask: power_of_two_len - 1,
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
        self.write_idx = (self.write_idx + 1) & self.mask;
    }

    #[inline]
    fn read_linear(&self, delay_samples: f32) -> f32 {
        let max_d = (self.buf.len() - 4) as f32;
        let d = delay_samples.clamp(1.0, max_d);
        let fl = d.floor();
        let i0 = self.write_idx.wrapping_sub(fl as usize) & self.mask;
        let i1 = self.write_idx.wrapping_sub(fl as usize + 1) & self.mask;
        let frac = d - fl;
        self.buf[i0] + frac * (self.buf[i1] - self.buf[i0])
    }
}

/// Pre-allocated circular lookahead buffer (`MAX_REV_WIN` samples per channel)
/// with dual overlapping Hann-windowed reverse readers.
#[derive(Clone)]
struct ReverseLookahead {
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write_idx: usize,
    phase: f32,
}

impl ReverseLookahead {
    fn new() -> Self {
        Self {
            buf_l: vec![0.0_f32; MAX_REV_WIN].into_boxed_slice(),
            buf_r: vec![0.0_f32; MAX_REV_WIN].into_boxed_slice(),
            write_idx: 0,
            phase: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.phase = 0.0;
    }

    #[inline]
    fn read_wrapped(buf: &[f32], write_idx: usize, delay: f32) -> f32 {
        let len = buf.len();
        let d = delay.clamp(1.0, (len - 3) as f32);
        let fl = d.floor();
        let di = fl as usize;
        let i0 = if write_idx >= di {
            write_idx - di
        } else {
            write_idx + len - di
        };
        let i1 = if i0 == 0 { len - 1 } else { i0 - 1 };
        let frac = d - fl;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, win_ms: f32, sample_rate: f32) -> (f32, f32) {
        self.buf_l[self.write_idx] = in_l;
        self.buf_r[self.write_idx] = in_r;

        // Each grain sweeps delay from `2` to `2 + 2 * grain_len` over `grain_len` samples,
        // yielding an exact `-1.0x` reverse playback speed with zero pitch shift.
        let max_grain = (MAX_REV_WIN / 2 - 4) as f32;
        let grain_len = (win_ms * 0.001 * sample_rate).clamp(64.0, max_grain);

        let phase_a = self.phase;
        let phase_b = if phase_a >= 0.5 {
            phase_a - 0.5
        } else {
            phase_a + 0.5
        };

        // Constant-overlap-add Hann windows: hann(p) + hann(p + 0.5) == 1.0 identically.
        let win_a = 0.5 - 0.5 * (phase_a * TAU).cos();
        let win_b = 0.5 - 0.5 * (phase_b * TAU).cos();

        let delay_a = 2.0 + 2.0 * phase_a * grain_len;
        let delay_b = 2.0 + 2.0 * phase_b * grain_len;

        let out_l = win_a * Self::read_wrapped(&self.buf_l, self.write_idx, delay_a)
            + win_b * Self::read_wrapped(&self.buf_l, self.write_idx, delay_b);
        let out_r = win_a * Self::read_wrapped(&self.buf_r, self.write_idx, delay_a)
            + win_b * Self::read_wrapped(&self.buf_r, self.write_idx, delay_b);

        self.write_idx += 1;
        if self.write_idx >= MAX_REV_WIN {
            self.write_idx = 0;
        }
        self.phase += 1.0 / grain_len;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        (out_l, out_r)
    }
}

/// Dual-window +12 semitone (2x read-rate) octave pitch shifter for `PsychedelicSpace` shimmer.
#[derive(Clone)]
struct OctaveShimmer {
    buf_l: RingLine,
    buf_r: RingLine,
    phase: f32,
    lp_l: f32,
    lp_r: f32,
}

impl OctaveShimmer {
    fn new() -> Self {
        Self {
            buf_l: RingLine::new(SHIMMER_BUF),
            buf_r: RingLine::new(SHIMMER_BUF),
            phase: 0.0,
            lp_l: 0.0,
            lp_r: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf_l.clear();
        self.buf_r.clear();
        self.phase = 0.0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, sample_rate: f32) -> (f32, f32) {
        self.buf_l.push(in_l);
        self.buf_r.push(in_r);

        // ~38 ms grain window scaled to sample rate; read delay shrinks by 1 sample/sample
        // so read pointer advances at +2.0x speed (+1 octave).
        let grain_len = (0.038 * sample_rate).clamp(256.0, (SHIMMER_BUF - 32) as f32);

        let phase_a = self.phase;
        let phase_b = if phase_a >= 0.5 {
            phase_a - 0.5
        } else {
            phase_a + 0.5
        };

        let win_a = 0.5 - 0.5 * (phase_a * TAU).cos();
        let win_b = 0.5 - 0.5 * (phase_b * TAU).cos();

        let delay_a = 4.0 + (1.0 - phase_a) * grain_len;
        let delay_b = 4.0 + (1.0 - phase_b) * grain_len;

        let raw_l =
            win_a * self.buf_l.read_linear(delay_a) + win_b * self.buf_l.read_linear(delay_b);
        let raw_r =
            win_a * self.buf_r.read_linear(delay_a) + win_b * self.buf_r.read_linear(delay_b);

        // Gentle 6.2 kHz LPF to keep shimmer silky rather than brittle
        let lp_a = (-TAU * 6200.0 / sample_rate).exp().clamp(0.05, 0.99);
        self.lp_l = (1.0 - lp_a) * raw_l + lp_a * self.lp_l;
        self.lp_r = (1.0 - lp_a) * raw_r + lp_a * self.lp_r;

        self.phase += 1.0 / grain_len;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        (self.lp_l, self.lp_r)
    }
}

/// **SYMP GateVerb** — 80s Gated Reverb, Reverse Lookahead Reverb, and Psychedelic
/// Modulated Space implementing `symp_model::SympEffect`.
#[derive(Clone)]
pub struct SympGateVerb {
    sample_rate: f32,
    params: [f32; GATEVERB_PARAM_COUNT],

    // Preset-voicing internal parameters (RT-safe, zero allocations)
    gate_attack_ms: f32,
    gate_floor: f32,
    shimmer_amount: f32,

    // Pre-delay stereo lines
    pre_l: RingLine,
    pre_r: RingLine,
    pre_delay_smooth: f32,

    // Reverse lookahead processor
    reverse: ReverseLookahead,

    // Input tone conditioning & 80s console grit
    hp_l: CytomicSvf,
    hp_r: CytomicSvf,
    pre_emph_l: f32,
    pre_emph_r: f32,
    de_emph_l: f32,
    de_emph_r: f32,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,

    // 12-tap early reflection lines
    er_l: RingLine,
    er_r: RingLine,

    // 8-channel modulated Hadamard FDN
    fdn: [RingLine; FDN_CHANNELS],
    fdn_lp: [f32; FDN_CHANNELS],
    lfo_phase: f32,

    // Octave shimmer feedback for PsychedelicSpace
    shimmer: OctaveShimmer,
    shimmer_fb_l: f32,
    shimmer_fb_r: f32,

    // Dry-transient sidechain noise gate state
    sc_env: f32,
    gate_state: GateState,
    gate_hold_counter: u32,
    gate_gain: f32,

    // Output DC blockers & denormal guard
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    denormal_flip: f32,
}

impl SympGateVerb {
    /// Create a new `SympGateVerb` instance pre-allocated for hard real-time operation
    /// up to 192 kHz. Loaded with preset 0 (`80s Arena Snare Gate`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let mut params = [0.0_f32; GATEVERB_PARAM_COUNT];
        for (i, spec) in GATEVERB_PARAM_SPECS.iter().enumerate() {
            params[i] = spec.default;
        }

        let mut fx = Self {
            sample_rate: sr,
            params,
            gate_attack_ms: 1.2,
            gate_floor: 0.0,
            shimmer_amount: 0.0,
            pre_l: RingLine::new(PRE_DELAY_BUF),
            pre_r: RingLine::new(PRE_DELAY_BUF),
            pre_delay_smooth: 18.0 * 0.001 * sr,
            reverse: ReverseLookahead::new(),
            hp_l: CytomicSvf::new(),
            hp_r: CytomicSvf::new(),
            pre_emph_l: 0.0,
            pre_emph_r: 0.0,
            de_emph_l: 0.0,
            de_emph_r: 0.0,
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            er_l: RingLine::new(ER_BUF),
            er_r: RingLine::new(ER_BUF),
            fdn: [
                RingLine::new(FDN_BUF),
                RingLine::new(FDN_BUF),
                RingLine::new(FDN_BUF),
                RingLine::new(FDN_BUF),
                RingLine::new(FDN_BUF),
                RingLine::new(FDN_BUF),
                RingLine::new(FDN_BUF),
                RingLine::new(FDN_BUF),
            ],
            fdn_lp: [0.0; FDN_CHANNELS],
            lfo_phase: 0.0,
            shimmer: OctaveShimmer::new(),
            shimmer_fb_l: 0.0,
            shimmer_fb_r: 0.0,
            sc_env: 0.0,
            gate_state: GateState::Closed,
            gate_hold_counter: 0,
            gate_gain: 0.0,
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            denormal_flip: 1e-20,
        };
        fx.load_preset(0);
        fx
    }

    /// Current operating mode.
    #[inline]
    pub fn mode(&self) -> GateVerbMode {
        GateVerbMode::from_f32(self.params[param::MODE as usize])
    }

    /// Current instantaneous gate gain (`0.0..=1.0`) for UI metering/telemetry.
    #[inline]
    pub fn gate_gain(&self) -> f32 {
        self.gate_gain
    }

    /// In-place 8-point orthonormal Walsh-Hadamard transform (`H8 / sqrt(8)`).
    #[inline]
    fn hadamard8(v: &mut [f32; FDN_CHANNELS]) {
        // Stage 1 (stride 1)
        let (a0, a1) = (v[0] + v[1], v[0] - v[1]);
        let (a2, a3) = (v[2] + v[3], v[2] - v[3]);
        let (a4, a5) = (v[4] + v[5], v[4] - v[5]);
        let (a6, a7) = (v[6] + v[7], v[6] - v[7]);

        // Stage 2 (stride 2)
        let (b0, b2) = (a0 + a2, a0 - a2);
        let (b1, b3) = (a1 + a3, a1 - a3);
        let (b4, b6) = (a4 + a6, a4 - a6);
        let (b5, b7) = (a5 + a7, a5 - a7);

        // Stage 3 (stride 4) + unitary normalization
        v[0] = (b0 + b4) * HADAMARD_NORM;
        v[1] = (b1 + b5) * HADAMARD_NORM;
        v[2] = (b2 + b6) * HADAMARD_NORM;
        v[3] = (b3 + b7) * HADAMARD_NORM;
        v[4] = (b0 - b4) * HADAMARD_NORM;
        v[5] = (b1 - b5) * HADAMARD_NORM;
        v[6] = (b2 - b6) * HADAMARD_NORM;
        v[7] = (b3 - b7) * HADAMARD_NORM;
    }

    /// 80s console pre-emphasis + ADAA1 soft saturation + de-emphasis.
    #[inline]
    fn process_console_grit(
        x: f32,
        grit: f32,
        emph_a: f32,
        pre_state: &mut f32,
        de_state: &mut f32,
        sat: &mut Adaa1Tanh,
    ) -> f32 {
        if grit <= 1e-4 {
            // Keep ADAA1 state aligned with signal when bypassed
            let _ = sat.process(x);
            return x;
        }
        // Subtle 2.8 kHz pre-emphasis shelf for 80s console bite
        *pre_state = (1.0 - emph_a) * x + emph_a * *pre_state;
        let hp = x - *pre_state;
        let emphasized = x + hp * (0.65 * grit);

        let drive = 1.0 + grit * 4.2;
        let driven = sat.process(emphasized * drive) / drive.powf(0.68);

        // Gentle de-emphasis to keep top-end cohesive
        *de_state = (1.0 - emph_a) * driven + emph_a * *de_state;
        let de_hp = driven - *de_state;
        let shaped = driven - de_hp * (0.28 * grit);

        x + grit * (shaped - x)
    }

    /// Advance the dry-transient sidechain noise gate by one sample.
    #[inline]
    fn step_sidechain_gate(
        &mut self,
        dry_l: f32,
        dry_r: f32,
        thresh_lin: f32,
        hyst_lin: f32,
        hold_samples: u32,
        atk_a: f32,
        rel_a: f32,
        sc_atk_a: f32,
        sc_rel_a: f32,
    ) -> f32 {
        let peak = dry_l.abs().max(dry_r.abs());
        if peak > self.sc_env {
            self.sc_env = peak + sc_atk_a * (self.sc_env - peak);
        } else {
            self.sc_env = peak + sc_rel_a * (self.sc_env - peak);
        }

        match self.gate_state {
            GateState::Closed | GateState::Release => {
                if self.sc_env >= thresh_lin {
                    self.gate_state = GateState::Open;
                    self.gate_hold_counter = hold_samples;
                }
            }
            GateState::Open => {
                if self.sc_env < hyst_lin {
                    self.gate_state = GateState::Hold;
                    self.gate_hold_counter = hold_samples;
                } else {
                    self.gate_hold_counter = hold_samples;
                }
            }
            GateState::Hold => {
                if self.sc_env >= thresh_lin {
                    self.gate_state = GateState::Open;
                    self.gate_hold_counter = hold_samples;
                } else if self.gate_hold_counter > 0 {
                    self.gate_hold_counter -= 1;
                } else {
                    self.gate_state = GateState::Release;
                }
            }
        }

        let target = match self.gate_state {
            GateState::Open | GateState::Hold => 1.0,
            GateState::Release | GateState::Closed => self.gate_floor,
        };

        if target > self.gate_gain {
            self.gate_gain = target + atk_a * (self.gate_gain - target);
        } else {
            self.gate_gain = target + rel_a * (self.gate_gain - target);
            if self.gate_state == GateState::Release && self.gate_gain <= self.gate_floor + 1e-4 {
                self.gate_gain = self.gate_floor;
                self.gate_state = GateState::Closed;
            }
        }

        self.gate_gain
    }
}

impl Default for SympGateVerb {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SympEffect for SympGateVerb {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.gateverb"
    }

    fn display_name(&self) -> &'static str {
        "SYMP GateVerb"
    }

    fn category(&self) -> &'static str {
        "Reverb"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &GATEVERB_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < GATEVERB_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < GATEVERB_PARAM_COUNT {
            let clamped = GATEVERB_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
        }
    }

    fn preset_count(&self) -> usize {
        GATEVERB_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(GATEVERB_PRESET_COUNT - 1);
        let p = &GATEVERB_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP Factory",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(GATEVERB_PRESET_COUNT - 1);
        let p = &GATEVERB_PRESETS[idx];
        self.params[param::MODE as usize] = (p.mode as u32) as f32;
        self.params[param::ROOM_SIZE as usize] = p.room_size;
        self.params[param::DECAY as usize] = p.decay;
        self.params[param::PRE_DELAY_MS as usize] = p.pre_delay_ms;
        self.params[param::HF_DAMPING as usize] = p.hf_damping;
        self.params[param::LOW_CUT_HZ as usize] = p.low_cut_hz;
        self.params[param::GATE_THRESHOLD_DB as usize] = p.gate_threshold_db;
        self.params[param::GATE_HOLD_MS as usize] = p.gate_hold_ms;
        self.params[param::GATE_RELEASE_MS as usize] = p.gate_release_ms;
        self.params[param::REVERSE_WINDOW_MS as usize] = p.reverse_window_ms;
        self.params[param::MOD_DEPTH as usize] = p.mod_depth;
        self.params[param::MOD_RATE_HZ as usize] = p.mod_rate_hz;
        self.params[param::STEREO_WIDTH as usize] = p.stereo_width;
        self.params[param::CONSOLE_GRIT as usize] = p.console_grit;
        self.params[param::WET_DRY_MIX as usize] = p.wet_dry_mix;
        self.params[param::OUTPUT_GAIN as usize] = p.output_gain;

        self.gate_attack_ms = p.gate_attack_ms.clamp(0.5, 10.0);
        self.gate_floor = p.gate_floor.clamp(0.0, 0.25);
        self.shimmer_amount = p.shimmer_amount.clamp(0.0, 0.65);

        // Snap pre-delay smoother on preset load to avoid pitch swoop on first block
        self.pre_delay_smooth =
            (p.pre_delay_ms * 0.001 * self.sample_rate).clamp(1.0, (PRE_DELAY_BUF - 8) as f32);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.max(8_000.0);
        self.dc_l.set_sample_rate(self.sample_rate, 15.0);
        self.dc_r.set_sample_rate(self.sample_rate, 15.0);
        self.pre_delay_smooth = (self.params[param::PRE_DELAY_MS as usize] * 0.001 * self.sample_rate)
            .clamp(1.0, (PRE_DELAY_BUF - 8) as f32);
    }

    fn reset(&mut self) {
        self.pre_l.clear();
        self.pre_r.clear();
        self.pre_delay_smooth = (self.params[param::PRE_DELAY_MS as usize] * 0.001 * self.sample_rate)
            .clamp(1.0, (PRE_DELAY_BUF - 8) as f32);
        self.reverse.clear();
        self.hp_l.clear();
        self.hp_r.clear();
        self.pre_emph_l = 0.0;
        self.pre_emph_r = 0.0;
        self.de_emph_l = 0.0;
        self.de_emph_r = 0.0;
        self.sat_l.clear();
        self.sat_r.clear();
        self.er_l.clear();
        self.er_r.clear();
        for ch in &mut self.fdn {
            ch.clear();
        }
        self.fdn_lp.fill(0.0);
        self.lfo_phase = 0.0;
        self.shimmer.clear();
        self.shimmer_fb_l = 0.0;
        self.shimmer_fb_r = 0.0;
        self.sc_env = 0.0;
        self.gate_state = GateState::Closed;
        self.gate_hold_counter = 0;
        self.gate_gain = self.gate_floor;
        self.dc_l.clear();
        self.dc_r.clear();
        self.denormal_flip = 1e-20;
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let len = l.len().min(r.len());
        if len == 0 {
            return;
        }

        let sr = self.sample_rate;
        let mode = self.mode();
        let room_size = self.params[param::ROOM_SIZE as usize].clamp(0.0, 1.0);
        let decay = self.params[param::DECAY as usize].clamp(0.0, 1.0);
        let pre_delay_ms = self.params[param::PRE_DELAY_MS as usize].clamp(0.0, 160.0);
        let hf_damping = self.params[param::HF_DAMPING as usize].clamp(0.0, 1.0);
        let low_cut_hz = self.params[param::LOW_CUT_HZ as usize].clamp(20.0, 800.0);
        let gate_thresh_db = self.params[param::GATE_THRESHOLD_DB as usize].clamp(-60.0, 0.0);
        let gate_hold_ms = self.params[param::GATE_HOLD_MS as usize].clamp(40.0, 450.0);
        let gate_release_ms = self.params[param::GATE_RELEASE_MS as usize].clamp(8.0, 120.0);
        let reverse_win_ms = self.params[param::REVERSE_WINDOW_MS as usize].clamp(120.0, 500.0);
        let mod_depth = self.params[param::MOD_DEPTH as usize].clamp(0.0, 1.0);
        let mod_rate_hz = self.params[param::MOD_RATE_HZ as usize].clamp(0.05, 5.0);
        let stereo_width = self.params[param::STEREO_WIDTH as usize].clamp(0.0, 1.5);
        let console_grit = self.params[param::CONSOLE_GRIT as usize].clamp(0.0, 1.0);
        let wet_dry = self.params[param::WET_DRY_MIX as usize].clamp(0.0, 1.0);
        let output_gain = self.params[param::OUTPUT_GAIN as usize].clamp(0.0, 2.0);

        // Precompute block-rate sample-rate-invariant coefficients
        let pre_delay_target = (pre_delay_ms * 0.001 * sr).clamp(1.0, (PRE_DELAY_BUF - 8) as f32);
        let pre_smooth_a = (-1.0 / (0.015 * sr)).exp();

        // Console pre-emphasis 1-pole at 2.8 kHz
        let emph_a = (-TAU * 2_800.0 / sr).exp().clamp(0.05, 0.99);

        // Early reflection tap delays scaled by room size and sample rate
        let er_scale = (0.55 + 0.65 * room_size) * 0.001 * sr;
        let mut er_delays = [1.0_f32; ER_TAPS];
        for i in 0..ER_TAPS {
            er_delays[i] = (ER_TAP_MS[i] * er_scale).clamp(2.0, (ER_BUF - 8) as f32);
        }

        // FDN base delays and RT60-calibrated per-channel feedback gains
        let rt60_sec = match mode {
            GateVerbMode::Gated80s => 0.35 + decay * decay * 5.2,
            GateVerbMode::ReverseSwell => 0.25 + decay * decay * 3.0,
            GateVerbMode::PsychedelicSpace => 0.50 + decay * decay * 11.5,
        };
        let fdn_size_scale = 0.45 + 0.85 * room_size;
        let mod_max_ms = match mode {
            GateVerbMode::Gated80s => 0.75 * mod_depth,
            GateVerbMode::ReverseSwell => 0.95 * mod_depth,
            GateVerbMode::PsychedelicSpace => 2.40 * mod_depth,
        };
        let mod_amp_samps = mod_max_ms * 0.001 * sr;
        let lfo_inc = mod_rate_hz / sr;

        let mut fdn_delays = [64.0_f32; FDN_CHANNELS];
        let mut fdn_fb = [0.5_f32; FDN_CHANNELS];
        let fdn_max_delay = (FDN_BUF - 32) as f32 - mod_amp_samps;
        for ch in 0..FDN_CHANNELS {
            let d_ms = FDN_BASE_MS[ch] * fdn_size_scale;
            let d_samps = (d_ms * 0.001 * sr).clamp(32.0, fdn_max_delay.max(64.0));
            fdn_delays[ch] = d_samps;
            let d_sec = d_samps / sr;
            // Exact RT60 decay law: g = 10^(-3 * delay / RT60)
            fdn_fb[ch] = 10.0_f32.powf(-3.0 * d_sec / rt60_sec).clamp(0.0, 0.965);
        }

        // Sample-rate-invariant HF damping cutoff (14 kHz -> 900 Hz)
        let damp_fc = 14_000.0 * (900.0 / 14_000.0_f32).powf(hf_damping);
        let damp_a = (-TAU * damp_fc / sr).exp().clamp(0.02, 0.99);

        // Sidechain gate time constants (Gated80s)
        let thresh_lin = 10.0_f32.powf(gate_thresh_db * 0.05);
        let hyst_lin = thresh_lin * 0.75; // -2.5 dB hysteresis
        let hold_samples = (gate_hold_ms * 0.001 * sr).round() as u32;
        let atk_a = (-1.0 / (self.gate_attack_ms * 0.001 * sr).max(1.0)).exp();
        // Steep release: reaches -40 dB within `gate_release_ms`
        let rel_a = (-4.605 / (gate_release_ms * 0.001 * sr).max(1.0)).exp();
        let sc_atk_a = (-1.0 / (0.0003 * sr).max(1.0)).exp();
        let sc_rel_a = (-1.0 / (0.012 * sr).max(1.0)).exp();

        // Equal-power wet/dry gains
        let mix_angle = wet_dry * FRAC_PI_2;
        let dry_gain = mix_angle.cos();
        let wet_gain = mix_angle.sin();

        // Shimmer feedback depth (active in PsychedelicSpace; scales with preset shimmer or high mod)
        let shimmer_mix = if mode == GateVerbMode::PsychedelicSpace {
            self.shimmer_amount.max(0.08 * mod_depth * decay).clamp(0.0, 0.55)
        } else {
            0.0
        };

        for i in 0..len {
            self.denormal_flip = -self.denormal_flip;
            let dry_l = if l[i].is_finite() { l[i] } else { 0.0 };
            let dry_r = if r[i].is_finite() { r[i] } else { 0.0 };

            // 1. Pre-delay (smoothed)
            self.pre_delay_smooth =
                pre_delay_target + pre_smooth_a * (self.pre_delay_smooth - pre_delay_target);
            self.pre_l.push(dry_l + self.denormal_flip);
            self.pre_r.push(dry_r - self.denormal_flip);
            let pre_out_l = if pre_delay_ms < 0.05 {
                dry_l
            } else {
                self.pre_l.read_linear(self.pre_delay_smooth)
            };
            let pre_out_r = if pre_delay_ms < 0.05 {
                dry_r
            } else {
                self.pre_r.read_linear(self.pre_delay_smooth)
            };

            // 2. Mode-specific front-end (ReverseSwell lookahead vs direct)
            let (front_l, front_r) = match mode {
                GateVerbMode::ReverseSwell => {
                    self.reverse.process(pre_out_l, pre_out_r, reverse_win_ms, sr)
                }
                GateVerbMode::Gated80s | GateVerbMode::PsychedelicSpace => (pre_out_l, pre_out_r),
            };

            // 3. Input Low-Cut (Cytomic SVF HP12) + 80s Console Grit
            let cut_l = self.hp_l.process(front_l, low_cut_hz, 0.7071, SvfMode::Hp12, sr);
            let cut_r = self.hp_r.process(front_r, low_cut_hz, 0.7071, SvfMode::Hp12, sr);
            let cond_l = Self::process_console_grit(
                cut_l,
                console_grit,
                emph_a,
                &mut self.pre_emph_l,
                &mut self.de_emph_l,
                &mut self.sat_l,
            );
            let cond_r = Self::process_console_grit(
                cut_r,
                console_grit,
                emph_a,
                &mut self.pre_emph_r,
                &mut self.de_emph_r,
                &mut self.sat_r,
            );

            // 4. Dense 12-tap Early Reflection Bank
            self.er_l.push(cond_l);
            self.er_r.push(cond_r);
            let mut er_sum_l = 0.0_f32;
            let mut er_sum_r = 0.0_f32;
            for t in 0..ER_TAPS {
                let d = er_delays[t];
                let g = ER_TAP_GAINS[t];
                if (t & 1) == 0 {
                    er_sum_l += self.er_l.read_linear(d) * g;
                    er_sum_r += self.er_r.read_linear(d * 1.031) * (g * 0.72);
                } else {
                    er_sum_r += self.er_r.read_linear(d) * g;
                    er_sum_l += self.er_l.read_linear(d * 1.029) * (g * 0.72);
                }
            }
            er_sum_l *= 0.22;
            er_sum_r *= 0.22;

            // 5. 8-Channel Modulated Hadamard FDN
            self.lfo_phase += lfo_inc;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }

            let mut fdn_rd = [0.0_f32; FDN_CHANNELS];
            for ch in 0..FDN_CHANNELS {
                let ph = self.lfo_phase + FDN_LFO_PHASES[ch];
                let mod_offset = mod_amp_samps * (ph * TAU).sin();
                let raw = self.fdn[ch].read_linear(fdn_delays[ch] + mod_offset);
                // 1-pole HF damping inside the tank
                let lp = (1.0 - damp_a) * raw + damp_a * self.fdn_lp[ch];
                self.fdn_lp[ch] = lp;
                fdn_rd[ch] = lp;
            }

            // Orthogonal Walsh-Hadamard mixing
            let mut mixed = fdn_rd;
            Self::hadamard8(&mut mixed);

            // Inject conditioned input + ER + optional shimmer feedback into FDN channels
            let inj_l = (cond_l * 0.55 + er_sum_l * 0.45 + self.shimmer_fb_l * shimmer_mix) * 0.42;
            let inj_r = (cond_r * 0.55 + er_sum_r * 0.45 + self.shimmer_fb_r * shimmer_mix) * 0.42;
            for ch in 0..FDN_CHANNELS {
                let src = if (ch & 1) == 0 { inj_l } else { inj_r };
                let sign = if (ch & 2) == 0 { 1.0 } else { -1.0 };
                let fb_val = mixed[ch] * fdn_fb[ch] + src * sign;
                self.fdn[ch].push(fb_val);
            }

            // Stereo decorrelated tap readout from the 8 FDN channels
            let fdn_out_l = (fdn_rd[0] - fdn_rd[2] + fdn_rd[4] - fdn_rd[6]) * 0.42
                + (fdn_rd[1] + fdn_rd[5]) * 0.14;
            let fdn_out_r = (fdn_rd[1] - fdn_rd[3] + fdn_rd[5] - fdn_rd[7]) * 0.42
                + (fdn_rd[2] + fdn_rd[6]) * 0.14;

            // Update octave shimmer feedback (only in PsychedelicSpace)
            if shimmer_mix > 1e-4 {
                let (sh_l, sh_r) = self.shimmer.process(fdn_out_l, fdn_out_r, sr);
                self.shimmer_fb_l = sh_l;
                self.shimmer_fb_r = sh_r;
            } else {
                self.shimmer_fb_l = 0.0;
                self.shimmer_fb_r = 0.0;
            }

            // Combine ER bloom + FDN tail according to mode
            let (mut wet_l, mut wet_r) = match mode {
                GateVerbMode::Gated80s => {
                    let g = self.step_sidechain_gate(
                        dry_l,
                        dry_r,
                        thresh_lin,
                        hyst_lin,
                        hold_samples,
                        atk_a,
                        rel_a,
                        sc_atk_a,
                        sc_rel_a,
                    );
                    ((er_sum_l * 0.58 + fdn_out_l * 0.92) * g, (er_sum_r * 0.58 + fdn_out_r * 0.92) * g)
                }
                GateVerbMode::ReverseSwell => {
                    self.gate_gain = 1.0;
                    (
                        front_l * 0.32 + er_sum_l * 0.42 + fdn_out_l * 0.80,
                        front_r * 0.32 + er_sum_r * 0.42 + fdn_out_r * 0.80,
                    )
                }
                GateVerbMode::PsychedelicSpace => {
                    self.gate_gain = 1.0;
                    (
                        er_sum_l * 0.28 + fdn_out_l * 0.95 + self.shimmer_fb_l * shimmer_mix * 0.35,
                        er_sum_r * 0.28 + fdn_out_r * 0.95 + self.shimmer_fb_r * shimmer_mix * 0.35,
                    )
                }
            };

            // 6. Mid/Side Stereo Width
            let mid = 0.5 * (wet_l + wet_r);
            let side = 0.5 * (wet_l - wet_r) * stereo_width;
            wet_l = self.dc_l.process(mid + side);
            wet_r = self.dc_r.process(mid - side);

            // 7. Equal-power Wet/Dry mix, Output Gain, and Soft Limiter (<= 1.0)
            let out_l = (dry_l * dry_gain + wet_l * wet_gain) * output_gain;
            let out_r = (dry_r * dry_gain + wet_r * wet_gain) * output_gain;
            l[i] = soft_limit(out_l);
            r[i] = soft_limit(out_r);
        }
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{string::String, vec::Vec, vec};
    use super::*;

    /// Generate a punchy snare-like burst (short noise + 190 Hz body transient).
    fn synth_snare_burst(len: usize, sr: f32) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0_f32; len];
        let mut r = vec![0.0_f32; len];
        let burst_len = (0.035 * sr) as usize;
        let mut rng: u32 = 0x1234_5678;
        for i in 0..burst_len.min(len) {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = ((rng >> 8) as f32 / 8_388_608.0) - 1.0;
            let t = i as f32 / sr;
            let env = (-t / 0.009).exp();
            let body = (TAU * 190.0 * t).sin();
            let s = (0.55 * body + 0.45 * noise) * env * 0.9;
            l[i] = s;
            r[i] = s * 0.97;
        }
        (l, r)
    }

    /// Generate a stereo synth chord (A3 + C#4 + E4).
    fn synth_chord(len: usize, sr: f32) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0_f32; len];
        let mut r = vec![0.0_f32; len];
        let note_len = (0.45 * sr) as usize;
        for i in 0..note_len.min(len) {
            let t = i as f32 / sr;
            let env = (t / 0.015).min(1.0) * (-t / 0.35).exp();
            let s1 = (TAU * 220.0 * t).sin();
            let s2 = (TAU * 277.18 * t).sin();
            let s3 = (TAU * 329.63 * t).sin();
            l[i] = (s1 * 0.4 + s2 * 0.35 + s3 * 0.25) * env * 0.65;
            r[i] = (s1 * 0.35 + s2 * 0.25 + s3 * 0.4) * env * 0.65;
        }
        (l, r)
    }

    fn rms(slice: &[f32]) -> f32 {
        if slice.is_empty() {
            return 0.0;
        }
        let sum: f32 = slice.iter().map(|&x| x * x).sum();
        (sum / slice.len() as f32).sqrt()
    }

    #[test]
    fn param_round_trip_all_16() {
        let mut fx = SympGateVerb::new(48_000.0);
        assert_eq!(fx.effect_id(), "org.symp.fx.gateverb");
        assert_eq!(fx.display_name(), "SYMP GateVerb");
        assert_eq!(fx.category(), "Reverb");
        assert_eq!(fx.param_specs().len(), 16);

        for spec in fx.param_specs() {
            let mid = if spec.is_stepped {
                ((spec.min + spec.max) * 0.5).round()
            } else {
                spec.min + 0.37 * (spec.max - spec.min)
            };
            fx.set_param(spec.id, mid);
            let got = fx.get_param(spec.id);
            assert!(
                (got - mid).abs() < 1e-5,
                "param {} ({}) round-trip mismatch: expected {}, got {}",
                spec.id,
                spec.name,
                mid,
                got
            );

            // Clamping bounds check
            fx.set_param(spec.id, spec.min - 100.0);
            assert_eq!(fx.get_param(spec.id), spec.min);
            fx.set_param(spec.id, spec.max + 100.0);
            assert_eq!(fx.get_param(spec.id), spec.max);
        }
    }

    #[test]
    fn all_10_presets_finite_bounded_non_silent() {
        let sr = 48_000.0;
        let mut fx = SympGateVerb::new(sr);
        assert_eq!(fx.preset_count(), 10);

        for idx in 0..fx.preset_count() {
            let meta = fx.preset_meta(idx);
            assert_eq!(meta.index, idx);
            assert!(!meta.name.is_empty());

            // Test with snare burst
            fx.load_preset(idx);
            fx.reset();
            let (mut l, mut r) = synth_snare_burst(48_000, sr);
            fx.process_stereo(&mut l, &mut r);

            let mut peak = 0.0_f32;
            for (&sl, &sr_s) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr_s.is_finite(), "NaN/Inf in preset {}", meta.name);
                peak = peak.max(sl.abs()).max(sr_s.abs());
            }
            assert!(peak <= 1.0, "preset {} exceeded 1.0 peak: {}", meta.name, peak);
            assert!(peak > 0.02, "preset {} was silent on snare: {}", meta.name, peak);

            // Test with synth chord
            fx.reset();
            let (mut cl, mut cr) = synth_chord(48_000, sr);
            fx.process_stereo(&mut cl, &mut cr);
            let mut cpeak = 0.0_f32;
            for (&sl, &sr_s) in cl.iter().zip(cr.iter()) {
                assert!(
                    sl.is_finite() && sr_s.is_finite(),
                    "NaN/Inf on chord in preset {}",
                    meta.name
                );
                cpeak = cpeak.max(sl.abs()).max(sr_s.abs());
            }
            assert!(cpeak <= 1.0, "preset {} chord peak > 1.0: {}", meta.name, cpeak);
            assert!(cpeak > 0.02, "preset {} chord silent: {}", meta.name, cpeak);
        }
    }

    #[test]
    fn gated80s_blooms_during_hold_and_slams_shut_after_release() {
        let sr = 48_000.0;
        let mut fx = SympGateVerb::new(sr);
        fx.load_preset(0); // 80s Arena Snare Gate
        fx.set_param(param::WET_DRY_MIX, 1.0); // 100% wet to inspect pure gated reverb tail
        fx.set_param(param::PRE_DELAY_MS, 5.0);
        fx.set_param(param::GATE_THRESHOLD_DB, -34.0);
        fx.set_param(param::GATE_HOLD_MS, 180.0);
        fx.set_param(param::GATE_RELEASE_MS, 20.0);
        fx.reset();

        // 0.8 seconds total: snare burst in first 35 ms, then silence
        let total = (0.80 * sr) as usize;
        let (mut l, mut r) = synth_snare_burst(total, sr);
        fx.process_stereo(&mut l, &mut r);

        // Region A: during Hold (60 ms .. 170 ms) — reverb must bloom loudly
        let hold_start = (0.060 * sr) as usize;
        let hold_end = (0.170 * sr) as usize;
        let hold_rms = rms(&l[hold_start..hold_end]).max(rms(&r[hold_start..hold_end]));

        // Region B: well after Hold + Release (320 ms .. 520 ms) — gate must slam shut
        let shut_start = (0.320 * sr) as usize;
        let shut_end = (0.520 * sr) as usize;
        let shut_rms = rms(&l[shut_start..shut_end]).max(rms(&r[shut_start..shut_end]));

        assert!(
            hold_rms > 0.03,
            "Gated80s did not bloom during Hold: hold_rms = {}",
            hold_rms
        );
        assert!(
            shut_rms < hold_rms * 0.05,
            "Gated80s failed to slam shut after Hold+Release: hold_rms = {}, shut_rms = {}",
            hold_rms,
            shut_rms
        );
    }

    #[test]
    fn reverse_swell_smooth_finite_bounded() {
        let sr = 48_000.0;
        let mut fx = SympGateVerb::new(sr);
        fx.load_preset(3); // Reverse Swell Dream
        fx.set_param(param::WET_DRY_MIX, 1.0);
        fx.reset();

        let (mut l, mut r) = synth_chord(64_000, sr);
        fx.process_stereo(&mut l, &mut r);

        let mut peak = 0.0_f32;
        let mut max_step = 0.0_f32;
        for i in 1..l.len() {
            assert!(l[i].is_finite() && r[i].is_finite());
            peak = peak.max(l[i].abs()).max(r[i].abs());
            max_step = max_step.max((l[i] - l[i - 1]).abs()).max((r[i] - r[i - 1]).abs());
        }
        assert!(peak <= 1.0, "ReverseSwell peak > 1.0: {}", peak);
        assert!(peak > 0.02, "ReverseSwell output silent: {}", peak);
        assert!(
            max_step < 0.35,
            "ReverseSwell discontinuity/click detected: max_step = {}",
            max_step
        );
    }

    #[test]
    fn bit_determinism_and_reset_invariance() {
        let sr = 48_000.0;
        let (in_l, in_r) = synth_snare_burst(24_000, sr);

        for preset_idx in [0usize, 3, 5, 8] {
            let mut fx_a = SympGateVerb::new(sr);
            fx_a.load_preset(preset_idx);
            let mut l1 = in_l.clone();
            let mut r1 = in_r.clone();
            fx_a.process_stereo(&mut l1, &mut r1);

            // Reset and replay on same instance
            fx_a.reset();
            let mut l2 = in_l.clone();
            let mut r2 = in_r.clone();
            fx_a.process_stereo(&mut l2, &mut r2);

            // Fresh instance replay
            let mut fx_b = SympGateVerb::new(sr);
            fx_b.load_preset(preset_idx);
            let mut l3 = in_l.clone();
            let mut r3 = in_r.clone();
            fx_b.process_stereo(&mut l3, &mut r3);

            for i in 0..in_l.len() {
                assert_eq!(
                    l1[i].to_bits(),
                    l2[i].to_bits(),
                    "reset() not bit-deterministic on preset {} sample {}",
                    preset_idx,
                    i
                );
                assert_eq!(
                    r1[i].to_bits(),
                    r2[i].to_bits(),
                    "reset() R not bit-deterministic on preset {} sample {}",
                    preset_idx,
                    i
                );
                assert_eq!(
                    l1[i].to_bits(),
                    l3[i].to_bits(),
                    "fresh instance not bit-deterministic on preset {} sample {}",
                    preset_idx,
                    i
                );
            }
        }
    }

    #[test]
    fn sample_rate_invariance_48k_vs_96k() {
        for preset_idx in [0usize, 3, 5] {
            let mut fx48 = SympGateVerb::new(48_000.0);
            fx48.load_preset(preset_idx);
            fx48.set_param(param::WET_DRY_MIX, 1.0);
            let (mut l48, mut r48) = synth_snare_burst(24_000, 48_000.0);
            fx48.process_stereo(&mut l48, &mut r48);

            let mut fx96 = SympGateVerb::new(96_000.0);
            fx96.load_preset(preset_idx);
            fx96.set_param(param::WET_DRY_MIX, 1.0);
            let (mut l96, mut r96) = synth_snare_burst(48_000, 96_000.0);
            fx96.process_stereo(&mut l96, &mut r96);

            // Compare RMS over matching wall-clock window [50 ms .. 450 ms]
            // (wide enough to capture 340 ms ReverseSwell grain as well as Gated80s and Space).
            let rms48 = rms(&l48[2_400..21_600]);
            let rms96 = rms(&l96[4_800..43_200]);
            assert!(
                rms48 > 0.005 && rms96 > 0.005,
                "preset {} too quiet: rms48={}, rms96={}",
                preset_idx,
                rms48,
                rms96
            );
            let ratio = rms96 / rms48;
            assert!(
                ratio > 0.55 && ratio < 1.80,
                "48k vs 96k RMS mismatch on preset {}: rms48={}, rms96={}, ratio={}",
                preset_idx,
                rms48,
                rms96,
                ratio
            );
        }
    }

    #[test]
    fn zero_forbidden_trademarks() {
        let forbidden: [&str; 8] = [
            concat!("phil ", "collins"),
            concat!("gene", "sis"),
            concat!("a", "ms"),
            concat!("rmx", "16"),
            concat!("s", "sl"),
            concat!("cloud", "seed"),
            concat!("lexi", "con"),
            concat!("val", "halla"),
        ];

        let fx = SympGateVerb::new(48_000.0);
        let mut strings: Vec<String> = vec![
            fx.effect_id().to_lowercase(),
            fx.display_name().to_lowercase(),
            fx.category().to_lowercase(),
        ];
        for spec in fx.param_specs() {
            strings.push(spec.name.to_lowercase());
            strings.push(spec.group.to_lowercase());
        }
        for i in 0..fx.preset_count() {
            let m = fx.preset_meta(i);
            strings.push(m.name.to_lowercase());
            strings.push(m.category.to_lowercase());
            strings.push(m.author.to_lowercase());
        }

        for s in &strings {
            for &term in &forbidden {
                assert!(
                    !s.contains(term),
                    "forbidden trademark '{}' found in '{}'",
                    term,
                    s
                );
            }
        }
    }
}
