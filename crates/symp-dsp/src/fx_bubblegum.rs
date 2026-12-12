//! SYMP Bubblegum — Vintage Bucket-Brigade Device (BBD) Parallel Chorus + Flange
//! Hybrid Modulation & Liquid Steel-Drum Resonance Effect.
//!
//! Zero-external-dependency, zero-allocation, zero-trademark pure-Rust stereo effect
//! implementing [`symp_model::SympEffect`].
//!
//! ### Core DSP Architecture
//! - **Authentic BBD Emulation**: 4-point Hermite cubic fractional delay lines (zero
//!   zipper noise during rapid manual pitch swoops), with a per-loop 1-pole BBD clock
//!   low-pass filter (`4000..12000 Hz`), [`SrDcBlocker`], overflow-safe [`Adaa1Tanh`]
//!   analog companding/soft-saturation, and deterministic BBD clock-noise hiss floor.
//! - **Five Operating Modes** ([`BubblegumMode`]):
//!   - `FilterMatrix`: Disengages LFO so `Tune / Manual` locks static metallic comb resonances.
//!   - `Flange`: Short sweeping BBD flanger (`0.5..8.0 ms`).
//!   - `Chorus`: Thick sweeping BBD chorus (`15.0..45.0 ms`).
//!   - `Slapback`: Vintage warm BBD slapback echo (`35.0..95.0 ms`).
//!   - `LiquidHybrid`: Parallel "In-Between" hybrid routing input through BOTH the short
//!     flanger BBD (`0.5..8.0 ms`) and thicker chorus BBD (`15.0..45.0 ms`) simultaneously
//!     with cross-coupled comb-filtering interaction.
//! - **Edge-of-Self-Oscillation Feedback (`-1.05..=+1.05`)**: Bidirectional feedback bounded
//!   by [`Adaa1Tanh`] saturation and a gentle RMS auto-leveler so `85%..105%` yields hollow
//!   "bathtub reverb" / liquid steel-drum sustain without diverging or clipping (`peak <= 1.0`).
//! - **3.5 ms Manual/Tune Smoother**: Crisp live pitch swoops with zero stepping artifacts.
//! - **Stereo Swirling Stage**: `Stereo Spread` (`0..1`) maps `0°..180°` L/R LFO phase
//!   offset, subtle L/R delay asymmetry, and wet stereo width.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;

use symp_model::{ParamSpec, PresetMeta, SympEffect};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

// ============================================================================
// Constants & Parameter Schema
// ============================================================================

/// Total automatable parameters exposed by [`SympBubblegum`].
pub const BUBBLEGUM_PARAM_COUNT: usize = 14;

/// Total built-in factory presets in [`BUBBLEGUM_PRESETS`].
pub const BUBBLEGUM_PRESET_COUNT: usize = 10;

/// Fixed power-of-two buffer for short BBD flanger / comb matrix lines (>21 ms at 192 kHz).
const SHORT_BUF_LEN: usize = 4096;
const SHORT_BUF_MASK: usize = SHORT_BUF_LEN - 1;

/// Fixed power-of-two buffer for long BBD chorus / slapback lines (>170 ms at 192 kHz).
const LONG_BUF_LEN: usize = 32768;
const LONG_BUF_MASK: usize = LONG_BUF_LEN - 1;

/// Fixed deterministic PRNG seed for bit-identical BBD clock noise across runs & resets.
const BBD_RNG_SEED: u64 = 0xB0BB_1E60_5712_A5E1;

/// Crisp smoothing time constant (ms) for high-priority `Tune / Manual` pitch swoops.
const TUNE_SMOOTH_MS: f32 = 3.5;

/// Parameter IDs for [`SympBubblegum`].
pub const PARAM_MODE: u32 = 0;
pub const PARAM_TUNE: u32 = 1;
pub const PARAM_RATE_HZ: u32 = 2;
pub const PARAM_WIDTH: u32 = 3;
pub const PARAM_LFO_SHAPE: u32 = 4;
pub const PARAM_FEEDBACK: u32 = 5;
pub const PARAM_HYBRID_BALANCE: u32 = 6;
pub const PARAM_STEREO_SPREAD: u32 = 7;
pub const PARAM_BBD_TONE_HZ: u32 = 8;
pub const PARAM_BBD_DRIVE: u32 = 9;
pub const PARAM_BBD_NOISE: u32 = 10;
pub const PARAM_HIGH_PASS_HZ: u32 = 11;
pub const PARAM_DRY_WET: u32 = 12;
pub const PARAM_OUTPUT_GAIN_DB: u32 = 13;

/// Complete 14-parameter control surface for [`SympBubblegum`].
pub const BUBBLEGUM_PARAM_SPECS: [ParamSpec; BUBBLEGUM_PARAM_COUNT] = [
    ParamSpec::new(PARAM_MODE, "Mode", "Engine", 0.0, 4.0, 4.0, "", true),
    ParamSpec::new(PARAM_TUNE, "Tune / Manual", "Delay", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(PARAM_RATE_HZ, "Rate", "LFO", 0.05, 15.0, 2.6, "Hz", false),
    ParamSpec::new(PARAM_WIDTH, "Width", "LFO", 0.0, 1.0, 0.68, "", false),
    ParamSpec::new(PARAM_LFO_SHAPE, "LFO Shape", "LFO", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(PARAM_FEEDBACK, "Feedback", "Resonance", -1.05, 1.05, 0.85, "", false),
    ParamSpec::new(PARAM_HYBRID_BALANCE, "Hybrid Balance", "Engine", 0.0, 1.0, 0.50, "", false),
    ParamSpec::new(PARAM_STEREO_SPREAD, "Stereo Spread", "Stereo", 0.0, 1.0, 0.88, "", false),
    ParamSpec::new(PARAM_BBD_TONE_HZ, "BBD Tone", "BBD", 4000.0, 12000.0, 7500.0, "Hz", false),
    ParamSpec::new(PARAM_BBD_DRIVE, "BBD Drive", "BBD", 0.5, 4.0, 1.6, "", false),
    ParamSpec::new(PARAM_BBD_NOISE, "BBD Noise", "BBD", 0.0, 0.02, 0.0025, "", false),
    ParamSpec::new(PARAM_HIGH_PASS_HZ, "Low Cut", "Tone", 20.0, 800.0, 45.0, "Hz", false),
    ParamSpec::new(PARAM_DRY_WET, "Dry/Wet", "Output", 0.0, 1.0, 0.68, "", false),
    ParamSpec::new(PARAM_OUTPUT_GAIN_DB, "Output Gain", "Output", -18.0, 12.0, 0.0, "dB", false),
];

// ============================================================================
// Operating Modes, LFO Shapes & Factory Presets
// ============================================================================

/// Operating topology for [`SympBubblegum`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BubblegumMode {
    /// Disengages LFO so `Tune / Manual` locks static metallic comb-filter resonances.
    FilterMatrix = 0,
    /// Short sweeping BBD flanger (`0.5..8.0 ms`).
    Flange = 1,
    /// Thick sweeping BBD chorus (`15.0..45.0 ms`).
    Chorus = 2,
    /// Vintage warm BBD slapback echo (`35.0..95.0 ms`).
    Slapback = 3,
    /// Parallel "In-Between" hybrid: simultaneous Flange (`0.5..8.0 ms`) + Chorus (`15.0..45.0 ms`)
    /// with cross-coupled comb-filtering interaction.
    LiquidHybrid = 4,
}

impl BubblegumMode {
    /// Decode a mode from a stepped parameter index.
    #[inline]
    pub const fn from_index(index: usize) -> Self {
        match index {
            0 => Self::FilterMatrix,
            1 => Self::Flange,
            2 => Self::Chorus,
            3 => Self::Slapback,
            _ => Self::LiquidHybrid,
        }
    }

    /// Encode this mode as its stepped parameter value.
    #[inline]
    pub const fn as_f32(self) -> f32 {
        (self as u8) as f32
    }

    /// Human-readable mode label.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FilterMatrix => "Filter Matrix",
            Self::Flange => "Flange",
            Self::Chorus => "Chorus",
            Self::Slapback => "Slapback",
            Self::LiquidHybrid => "Liquid Hybrid (Chorus+Flange)",
        }
    }
}

/// LFO waveform selection for [`SympBubblegum`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LfoShape {
    /// Classic vintage linear triangle sweep.
    Triangle = 0,
    /// Smooth sinusoidal modulation sweep.
    Sine = 1,
}

impl LfoShape {
    #[inline]
    pub const fn from_index(index: usize) -> Self {
        match index {
            0 => Self::Triangle,
            _ => Self::Sine,
        }
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        (self as u8) as f32
    }
}

/// Complete factory preset definition for [`SympBubblegum`].
#[derive(Debug, Clone, Copy)]
pub struct BubblegumPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
    pub mode: BubblegumMode,
    pub tune: f32,
    pub rate_hz: f32,
    pub width: f32,
    pub lfo_shape: LfoShape,
    pub feedback: f32,
    pub hybrid_balance: f32,
    pub stereo_spread: f32,
    pub bbd_tone_hz: f32,
    pub bbd_drive: f32,
    pub bbd_noise: f32,
    pub high_pass_hz: f32,
    pub dry_wet: f32,
    pub output_gain_db: f32,
}

/// 10 trademark-free factory presets showcasing all five SYMP Bubblegum modes.
pub const BUBBLEGUM_PRESETS: [BubblegumPreset; BUBBLEGUM_PRESET_COUNT] = [
    // 0: Default — Bubblegum Swirl
    BubblegumPreset {
        name: "Bubblegum Swirl",
        category: "Hybrid",
        author: "SYMP",
        mode: BubblegumMode::LiquidHybrid,
        tune: 0.42,
        rate_hz: 2.6,
        width: 0.68,
        lfo_shape: LfoShape::Triangle,
        feedback: 0.85,
        hybrid_balance: 0.50,
        stereo_spread: 0.88,
        bbd_tone_hz: 7200.0,
        bbd_drive: 1.6,
        bbd_noise: 0.0025,
        high_pass_hz: 45.0,
        dry_wet: 0.68,
        output_gain_db: 0.0,
    },
    // 1: Steel Drum Bathtub
    BubblegumPreset {
        name: "Steel Drum Bathtub",
        category: "Resonance",
        author: "SYMP",
        mode: BubblegumMode::LiquidHybrid,
        tune: 0.34,
        rate_hz: 1.15,
        width: 0.52,
        lfo_shape: LfoShape::Triangle,
        feedback: 0.96,
        hybrid_balance: 0.44,
        stereo_spread: 0.92,
        bbd_tone_hz: 8600.0,
        bbd_drive: 2.0,
        bbd_noise: 0.0030,
        high_pass_hz: 75.0,
        dry_wet: 0.74,
        output_gain_db: -0.5,
    },
    // 2: Static Comb Matrix
    BubblegumPreset {
        name: "Static Comb Matrix",
        category: "Filter",
        author: "SYMP",
        mode: BubblegumMode::FilterMatrix,
        tune: 0.48,
        rate_hz: 0.50,
        width: 0.0,
        lfo_shape: LfoShape::Triangle,
        feedback: 0.88,
        hybrid_balance: 0.50,
        stereo_spread: 0.65,
        bbd_tone_hz: 9200.0,
        bbd_drive: 1.5,
        bbd_noise: 0.0020,
        high_pass_hz: 55.0,
        dry_wet: 0.72,
        output_gain_db: 0.0,
    },
    // 3: Negative Hollow Flange
    BubblegumPreset {
        name: "Negative Hollow Flange",
        category: "Flange",
        author: "SYMP",
        mode: BubblegumMode::Flange,
        tune: 0.36,
        rate_hz: 0.65,
        width: 0.82,
        lfo_shape: LfoShape::Triangle,
        feedback: -0.88,
        hybrid_balance: 0.0,
        stereo_spread: 0.78,
        bbd_tone_hz: 7800.0,
        bbd_drive: 1.7,
        bbd_noise: 0.0025,
        high_pass_hz: 40.0,
        dry_wet: 0.62,
        output_gain_db: 0.0,
    },
    // 4: Liquid Tape Chorus
    BubblegumPreset {
        name: "Liquid Tape Chorus",
        category: "Chorus",
        author: "SYMP",
        mode: BubblegumMode::Chorus,
        tune: 0.46,
        rate_hz: 0.85,
        width: 0.72,
        lfo_shape: LfoShape::Sine,
        feedback: 0.32,
        hybrid_balance: 1.0,
        stereo_spread: 0.90,
        bbd_tone_hz: 6400.0,
        bbd_drive: 1.4,
        bbd_noise: 0.0030,
        high_pass_hz: 35.0,
        dry_wet: 0.55,
        output_gain_db: 0.0,
    },
    // 5: Vintage BBD Slapback
    BubblegumPreset {
        name: "Vintage BBD Slapback",
        category: "Echo",
        author: "SYMP",
        mode: BubblegumMode::Slapback,
        tune: 0.52,
        rate_hz: 0.45,
        width: 0.22,
        lfo_shape: LfoShape::Sine,
        feedback: 0.42,
        hybrid_balance: 1.0,
        stereo_spread: 0.45,
        bbd_tone_hz: 5400.0,
        bbd_drive: 1.85,
        bbd_noise: 0.0045,
        high_pass_hz: 65.0,
        dry_wet: 0.48,
        output_gain_db: 0.0,
    },
    // 6: Self-Oscillating Bell
    BubblegumPreset {
        name: "Self-Oscillating Bell",
        category: "Resonance",
        author: "SYMP",
        mode: BubblegumMode::LiquidHybrid,
        tune: 0.28,
        rate_hz: 0.35,
        width: 0.30,
        lfo_shape: LfoShape::Sine,
        feedback: 1.03,
        hybrid_balance: 0.38,
        stereo_spread: 0.85,
        bbd_tone_hz: 8800.0,
        bbd_drive: 2.2,
        bbd_noise: 0.0035,
        high_pass_hz: 90.0,
        dry_wet: 0.78,
        output_gain_db: -1.5,
    },
    // 7: Slow Psych Warble
    BubblegumPreset {
        name: "Slow Psych Warble",
        category: "Hybrid",
        author: "SYMP",
        mode: BubblegumMode::LiquidHybrid,
        tune: 0.58,
        rate_hz: 0.24,
        width: 0.90,
        lfo_shape: LfoShape::Sine,
        feedback: 0.72,
        hybrid_balance: 0.62,
        stereo_spread: 1.0,
        bbd_tone_hz: 6200.0,
        bbd_drive: 1.65,
        bbd_noise: 0.0030,
        high_pass_hz: 35.0,
        dry_wet: 0.66,
        output_gain_db: 0.0,
    },
    // 8: Vocal Pitch Swoop
    BubblegumPreset {
        name: "Vocal Pitch Swoop",
        category: "Flange",
        author: "SYMP",
        mode: BubblegumMode::Flange,
        tune: 0.55,
        rate_hz: 4.2,
        width: 0.86,
        lfo_shape: LfoShape::Triangle,
        feedback: 0.82,
        hybrid_balance: 0.0,
        stereo_spread: 0.72,
        bbd_tone_hz: 8200.0,
        bbd_drive: 1.75,
        bbd_noise: 0.0025,
        high_pass_hz: 50.0,
        dry_wet: 0.65,
        output_gain_db: 0.0,
    },
    // 9: Wide Stereo Shimmer
    BubblegumPreset {
        name: "Wide Stereo Shimmer",
        category: "Chorus",
        author: "SYMP",
        mode: BubblegumMode::Chorus,
        tune: 0.38,
        rate_hz: 1.85,
        width: 0.78,
        lfo_shape: LfoShape::Sine,
        feedback: 0.68,
        hybrid_balance: 1.0,
        stereo_spread: 1.0,
        bbd_tone_hz: 10400.0,
        bbd_drive: 1.25,
        bbd_noise: 0.0018,
        high_pass_hz: 40.0,
        dry_wet: 0.60,
        output_gain_db: 0.0,
    },
];

// ============================================================================
// Internal BBD Delay Line with 4-Point Hermite Interpolation & Feedback Loop
// ============================================================================

#[derive(Clone)]
struct BbdLine<const N: usize> {
    buf: [f32; N],
    write_idx: usize,
    lp_state: f32,
    dc_block: SrDcBlocker,
    sat: Adaa1Tanh,
    rms_sq: f32,
    last_out: f32,
}

impl<const N: usize> BbdLine<N> {
    fn new(sample_rate: f32) -> Self {
        Self {
            buf: [0.0; N],
            write_idx: 0,
            lp_state: 0.0,
            dc_block: SrDcBlocker::new(sample_rate, 15.0),
            sat: Adaa1Tanh::new(),
            rms_sq: 0.0,
            last_out: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.dc_block.set_sample_rate(sample_rate, 15.0);
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
        self.lp_state = 0.0;
        self.dc_block.clear();
        self.sat.clear();
        self.rms_sq = 0.0;
        self.last_out = 0.0;
    }

    /// 4-point Hermite cubic fractional delay read (zero zipper noise under rapid sweep).
    #[inline]
    fn read_hermite(&self, delay_samples: f32, mask: usize) -> f32 {
        let max_d = (N - 4) as f32;
        let d = delay_samples.clamp(2.0, max_d);
        let d_int = d.floor() as usize;
        let t = d - (d_int as f32);

        let im1 = self.write_idx.wrapping_sub(d_int.wrapping_sub(1)) & mask;
        let i0 = self.write_idx.wrapping_sub(d_int) & mask;
        let i1 = self.write_idx.wrapping_sub(d_int + 1) & mask;
        let i2 = self.write_idx.wrapping_sub(d_int + 2) & mask;

        let ym1 = self.buf[im1];
        let y0 = self.buf[i0];
        let y1 = self.buf[i1];
        let y2 = self.buf[i2];

        let c0 = y0;
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        ((c3 * t + c2) * t + c1) * t + c0
    }

    /// Read delayed signal, apply BBD reconstruction LP + DC blocker + RMS auto-leveler,
    /// then write input + feedback + cross-couple + BBD clock noise through `Adaa1Tanh`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn tick(
        &mut self,
        input: f32,
        cross_in: f32,
        delay_samples: f32,
        feedback: f32,
        lp_coeff: f32,
        rms_coeff: f32,
        drive: f32,
        drive_norm: f32,
        clock_noise: f32,
        mask: usize,
    ) -> f32 {
        // 1. Read 4-point Hermite interpolated BBD tap
        let raw = self.read_hermite(delay_samples, mask);

        // 2. 1-pole BBD low-pass filter inside the feedback path
        self.lp_state += lp_coeff * (raw - self.lp_state);
        let filtered = self.lp_state;

        // 3. Remove any DC bias inside the feedback loop
        let clean = self.dc_block.process(filtered);

        // 4. Gentle RMS feedback auto-leveler for controlled edge-of-self-oscillation
        self.rms_sq += rms_coeff * (clean * clean - self.rms_sq);
        let rms = self.rms_sq.max(0.0).sqrt();
        let excess = (rms - 0.30).max(0.0);
        let auto_gain = 1.0 / (1.0 + excess * 2.1);

        // 5. Sum dry excitation, bidirectional feedback, cross-coupling, and BBD clock hiss
        let fb_sig = clean * feedback * auto_gain;
        let pre_sat = input + fb_sig + cross_in + clock_noise;

        // 6. Analog companding / overflow-safe ADAA1 soft saturation
        let saturated = self.sat.process(pre_sat * drive) * drive_norm;
        let write_val = if saturated.is_finite() {
            saturated
        } else {
            0.0
        };

        self.buf[self.write_idx] = write_val;
        self.write_idx = (self.write_idx + 1) & mask;
        self.last_out = clean;
        clean
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

#[inline]
fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

/// Evaluate triangle or sine LFO in `[-1.0, 1.0]` for `phase in [0.0, 1.0)`.
#[inline]
fn eval_lfo(phase: f32, shape: LfoShape) -> f32 {
    let p = phase - phase.floor();
    match shape {
        LfoShape::Triangle => {
            if p < 0.25 {
                4.0 * p
            } else if p < 0.75 {
                2.0 - 4.0 * p
            } else {
                4.0 * p - 4.0
            }
        }
        LfoShape::Sine => (p * TAU).sin(),
    }
}

/// Map `tune in [0, 1]` logarithmically onto `[min_ms, max_ms]` for musical pitch swoops.
#[inline]
fn map_delay_log(tune: f32, min_ms: f32, max_ms: f32) -> f32 {
    let t = tune.clamp(0.0, 1.0);
    min_ms * (max_ms / min_ms).powf(t)
}

// ============================================================================
// SYMP Bubblegum Stereo Effect Engine
// ============================================================================

/// **SYMP Bubblegum** — Vintage BBD Parallel Chorus + Flange Hybrid Modulation
/// & Liquid Steel-Drum Resonance stereo effect.
#[derive(Clone)]
pub struct SympBubblegum {
    sample_rate: f32,
    params: [f32; BUBBLEGUM_PARAM_COUNT],

    // Parameter smoothers (3.5 ms for crisp live Tune/Manual pitch swoops)
    sm_tune: Smoother,
    sm_width: Smoother,
    sm_feedback: Smoother,
    sm_hybrid: Smoother,
    sm_spread: Smoother,
    sm_bbd_tone: Smoother,
    sm_bbd_drive: Smoother,
    sm_bbd_noise: Smoother,
    sm_dry_wet: Smoother,
    sm_out_gain: Smoother,

    // LFO state
    lfo_phase: f32,

    // Parallel BBD delay lines: Short (Flange / FilterMatrix) & Long (Chorus / Slapback)
    short_l: BbdLine<SHORT_BUF_LEN>,
    short_r: BbdLine<SHORT_BUF_LEN>,
    long_l: BbdLine<LONG_BUF_LEN>,
    long_r: BbdLine<LONG_BUF_LEN>,

    // Wet bus high-pass filter (keeps low-end clean under deep comb resonance)
    hp_l: CytomicSvf,
    hp_r: CytomicSvf,

    // Deterministic BBD clock-noise generator & gentle high-shelf/tone state
    rng: DetRng,
    noise_hp_l: f32,
    noise_hp_r: f32,

    // Denormal guard
    denormal_flip: f32,

    // Lightweight read-only telemetry for inspection & tests
    last_short_ms_l: f32,
    last_short_ms_r: f32,
    last_long_ms_l: f32,
    last_long_ms_r: f32,
}

impl SympBubblegum {
    /// Construct a new [`SympBubblegum`] at `sample_rate` Hz, initialized to the
    /// default preset `"Bubblegum Swirl"` (`LiquidHybrid`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.clamp(8000.0, 192_000.0);
        let mut fx = Self {
            sample_rate: sr,
            params: [0.0; BUBBLEGUM_PARAM_COUNT],
            sm_tune: Smoother::new(0.42, TUNE_SMOOTH_MS, sr),
            sm_width: Smoother::new(0.68, 8.0, sr),
            sm_feedback: Smoother::new(0.85, 6.0, sr),
            sm_hybrid: Smoother::new(0.50, 8.0, sr),
            sm_spread: Smoother::new(0.88, 10.0, sr),
            sm_bbd_tone: Smoother::new(7200.0, 10.0, sr),
            sm_bbd_drive: Smoother::new(1.6, 8.0, sr),
            sm_bbd_noise: Smoother::new(0.0025, 10.0, sr),
            sm_dry_wet: Smoother::new(0.68, 8.0, sr),
            sm_out_gain: Smoother::new(1.0, 8.0, sr),
            lfo_phase: 0.0,
            short_l: BbdLine::new(sr),
            short_r: BbdLine::new(sr),
            long_l: BbdLine::new(sr),
            long_r: BbdLine::new(sr),
            hp_l: CytomicSvf::new(),
            hp_r: CytomicSvf::new(),
            rng: DetRng::new(BBD_RNG_SEED),
            noise_hp_l: 0.0,
            noise_hp_r: 0.0,
            denormal_flip: 1e-20,
            last_short_ms_l: 2.0,
            last_short_ms_r: 2.0,
            last_long_ms_l: 25.0,
            last_long_ms_r: 25.0,
        };
        fx.load_preset(0);
        fx
    }

    /// Current operating mode.
    #[inline]
    pub fn mode(&self) -> BubblegumMode {
        BubblegumMode::from_index(self.params[PARAM_MODE as usize].round() as usize)
    }

    /// Current LFO waveform shape.
    #[inline]
    pub fn lfo_shape(&self) -> LfoShape {
        LfoShape::from_index(self.params[PARAM_LFO_SHAPE as usize].round() as usize)
    }

    /// Most recently computed short BBD delay times `(left_ms, right_ms)`.
    #[inline]
    pub fn telemetry_short_delay_ms(&self) -> (f32, f32) {
        (self.last_short_ms_l, self.last_short_ms_r)
    }

    /// Most recently computed long BBD delay times `(left_ms, right_ms)`.
    #[inline]
    pub fn telemetry_long_delay_ms(&self) -> (f32, f32) {
        (self.last_long_ms_l, self.last_long_ms_r)
    }

    fn sync_smoothers_to_params(&mut self) {
        self.sm_tune.reset(self.params[PARAM_TUNE as usize]);
        self.sm_width.reset(self.params[PARAM_WIDTH as usize]);
        self.sm_feedback.reset(self.params[PARAM_FEEDBACK as usize]);
        self.sm_hybrid
            .reset(self.params[PARAM_HYBRID_BALANCE as usize]);
        self.sm_spread
            .reset(self.params[PARAM_STEREO_SPREAD as usize]);
        self.sm_bbd_tone
            .reset(self.params[PARAM_BBD_TONE_HZ as usize]);
        self.sm_bbd_drive
            .reset(self.params[PARAM_BBD_DRIVE as usize]);
        self.sm_bbd_noise
            .reset(self.params[PARAM_BBD_NOISE as usize]);
        self.sm_dry_wet.reset(self.params[PARAM_DRY_WET as usize]);
        self.sm_out_gain
            .reset(db_to_lin(self.params[PARAM_OUTPUT_GAIN_DB as usize]));
    }
}

impl SympEffect for SympBubblegum {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.bubblegum"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Bubblegum"
    }

    fn category(&self) -> &'static str {
        "Modulation"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &BUBBLEGUM_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < BUBBLEGUM_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx >= BUBBLEGUM_PARAM_COUNT {
            return;
        }
        let clamped = BUBBLEGUM_PARAM_SPECS[idx].clamp(value);
        self.params[idx] = clamped;
        match id {
            PARAM_TUNE => self.sm_tune.set_target(clamped),
            PARAM_WIDTH => self.sm_width.set_target(clamped),
            PARAM_FEEDBACK => self.sm_feedback.set_target(clamped),
            PARAM_HYBRID_BALANCE => self.sm_hybrid.set_target(clamped),
            PARAM_STEREO_SPREAD => self.sm_spread.set_target(clamped),
            PARAM_BBD_TONE_HZ => self.sm_bbd_tone.set_target(clamped),
            PARAM_BBD_DRIVE => self.sm_bbd_drive.set_target(clamped),
            PARAM_BBD_NOISE => self.sm_bbd_noise.set_target(clamped),
            PARAM_DRY_WET => self.sm_dry_wet.set_target(clamped),
            PARAM_OUTPUT_GAIN_DB => self.sm_out_gain.set_target(db_to_lin(clamped)),
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        BUBBLEGUM_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(BUBBLEGUM_PRESET_COUNT - 1);
        let p = &BUBBLEGUM_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: p.author,
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(BUBBLEGUM_PRESET_COUNT - 1);
        let p = &BUBBLEGUM_PRESETS[idx];
        self.params[PARAM_MODE as usize] = p.mode.as_f32();
        self.params[PARAM_TUNE as usize] = BUBBLEGUM_PARAM_SPECS[PARAM_TUNE as usize].clamp(p.tune);
        self.params[PARAM_RATE_HZ as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_RATE_HZ as usize].clamp(p.rate_hz);
        self.params[PARAM_WIDTH as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_WIDTH as usize].clamp(p.width);
        self.params[PARAM_LFO_SHAPE as usize] = p.lfo_shape.as_f32();
        self.params[PARAM_FEEDBACK as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_FEEDBACK as usize].clamp(p.feedback);
        self.params[PARAM_HYBRID_BALANCE as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_HYBRID_BALANCE as usize].clamp(p.hybrid_balance);
        self.params[PARAM_STEREO_SPREAD as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_STEREO_SPREAD as usize].clamp(p.stereo_spread);
        self.params[PARAM_BBD_TONE_HZ as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_BBD_TONE_HZ as usize].clamp(p.bbd_tone_hz);
        self.params[PARAM_BBD_DRIVE as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_BBD_DRIVE as usize].clamp(p.bbd_drive);
        self.params[PARAM_BBD_NOISE as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_BBD_NOISE as usize].clamp(p.bbd_noise);
        self.params[PARAM_HIGH_PASS_HZ as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_HIGH_PASS_HZ as usize].clamp(p.high_pass_hz);
        self.params[PARAM_DRY_WET as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_DRY_WET as usize].clamp(p.dry_wet);
        self.params[PARAM_OUTPUT_GAIN_DB as usize] =
            BUBBLEGUM_PARAM_SPECS[PARAM_OUTPUT_GAIN_DB as usize].clamp(p.output_gain_db);
        self.sync_smoothers_to_params();
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let clamped_sr = sr.clamp(8000.0, 192_000.0);
        self.sample_rate = clamped_sr;
        self.sm_tune.set_time_ms(TUNE_SMOOTH_MS, clamped_sr);
        self.sm_width.set_time_ms(8.0, clamped_sr);
        self.sm_feedback.set_time_ms(6.0, clamped_sr);
        self.sm_hybrid.set_time_ms(8.0, clamped_sr);
        self.sm_spread.set_time_ms(10.0, clamped_sr);
        self.sm_bbd_tone.set_time_ms(10.0, clamped_sr);
        self.sm_bbd_drive.set_time_ms(8.0, clamped_sr);
        self.sm_bbd_noise.set_time_ms(10.0, clamped_sr);
        self.sm_dry_wet.set_time_ms(8.0, clamped_sr);
        self.sm_out_gain.set_time_ms(8.0, clamped_sr);
        self.short_l.set_sample_rate(clamped_sr);
        self.short_r.set_sample_rate(clamped_sr);
        self.long_l.set_sample_rate(clamped_sr);
        self.long_r.set_sample_rate(clamped_sr);
    }

    fn reset(&mut self) {
        self.lfo_phase = 0.0;
        self.short_l.clear();
        self.short_r.clear();
        self.long_l.clear();
        self.long_r.clear();
        self.hp_l.clear();
        self.hp_r.clear();
        self.rng = DetRng::new(BBD_RNG_SEED);
        self.noise_hp_l = 0.0;
        self.noise_hp_r = 0.0;
        self.denormal_flip = 1e-20;
        self.sync_smoothers_to_params();
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = l.len().min(r.len());
        if n == 0 {
            return;
        }

        let sr = self.sample_rate;
        let ms_to_samples = sr * 0.001;
        let mode = self.mode();
        let lfo_shape = self.lfo_shape();
        let rate_hz = self.params[PARAM_RATE_HZ as usize];
        let phase_inc = rate_hz / sr;
        let hp_hz = self.params[PARAM_HIGH_PASS_HZ as usize];

        // Sample-rate-invariant RMS auto-leveler time constant (~18 ms)
        let rms_coeff = 1.0 - (-1.0 / (0.018 * sr)).exp();

        for i in 0..n {
            self.denormal_flip = -self.denormal_flip;
            let dn = self.denormal_flip;

            let in_l = if l[i].is_finite() { l[i] } else { 0.0 };
            let in_r = if r[i].is_finite() { r[i] } else { 0.0 };

            // Per-sample smoothed parameters
            let tune = self.sm_tune.next();
            let width = self.sm_width.next();
            let feedback = self.sm_feedback.next();
            let hybrid_bal = self.sm_hybrid.next();
            let spread = self.sm_spread.next();
            let bbd_tone_hz = self.sm_bbd_tone.next();
            let bbd_drive = self.sm_bbd_drive.next();
            let bbd_noise = self.sm_bbd_noise.next();
            let dry_wet = self.sm_dry_wet.next();
            let out_gain = self.sm_out_gain.next();

            // 1-pole BBD clock reconstruction LP coefficient
            let lp_coeff = (1.0 - (-TAU * bbd_tone_hz / sr).exp()).clamp(0.05, 0.99);

            // Analog companding gain compensation (keeps unity-like level across drive range)
            let drive_norm = 1.0 / (0.58 + 0.42 * bbd_drive);

            // Subtle deterministic BBD clock-noise hiss (gently high-passed for authentic BBD air)
            let raw_nl = self.rng.next_bipolar();
            let raw_nr = self.rng.next_bipolar();
            let nh_l = raw_nl - 0.65 * self.noise_hp_l;
            self.noise_hp_l = raw_nl;
            let nh_r = raw_nr - 0.65 * self.noise_hp_r;
            self.noise_hp_r = raw_nr;
            let clk_noise_l = nh_l * bbd_noise * 0.35 + dn;
            let clk_noise_r = nh_r * bbd_noise * 0.35 - dn;

            // LFO evaluation: FilterMatrix completely disengages LFO modulation
            let phase_offset = spread * 0.5; // 0°..180° L/R phase offset
            let (lfo_l, lfo_r, lfo_long_l, lfo_long_r) = if mode == BubblegumMode::FilterMatrix {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let p_l = self.lfo_phase;
                let p_r = self.lfo_phase + phase_offset;
                let ll = eval_lfo(p_l, lfo_shape);
                let lr = eval_lfo(p_r, lfo_shape);
                // Quadrature offset for the parallel long BBD in LiquidHybrid
                let lll = eval_lfo(p_l + 0.25, lfo_shape);
                let llr = eval_lfo(p_r + 0.25, lfo_shape);
                self.lfo_phase += phase_inc;
                if self.lfo_phase >= 1.0 {
                    self.lfo_phase -= 1.0;
                }
                (ll, lr, lll, llr)
            };

            // Subtle L/R delay asymmetry scaled by Stereo Spread (0..+5.5%)
            let asym_r = 1.0 + spread * 0.055;

            let (wet_l, wet_r) = match mode {
                BubblegumMode::FilterMatrix => {
                    // Static comb filter locked by Tune / Manual (0.6..12.0 ms)
                    let base_ms = map_delay_log(tune, 0.6, 12.0);
                    let d_l = base_ms;
                    let d_r = (base_ms * asym_r).clamp(0.5, 13.5);
                    self.last_short_ms_l = d_l;
                    self.last_short_ms_r = d_r;

                    let wl = self.short_l.tick(
                        in_l,
                        0.0,
                        d_l * ms_to_samples,
                        feedback,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_l,
                        SHORT_BUF_MASK,
                    );
                    let wr = self.short_r.tick(
                        in_r,
                        0.0,
                        d_r * ms_to_samples,
                        feedback,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_r,
                        SHORT_BUF_MASK,
                    );
                    (wl, wr)
                }
                BubblegumMode::Flange => {
                    // Short sweeping BBD flanger (0.5..8.0 ms)
                    let center_ms = map_delay_log(tune, 0.8, 6.2);
                    let sweep_span = width * 3.6;
                    let d_l = (center_ms + lfo_l * sweep_span).clamp(0.5, 8.0);
                    let d_r = ((center_ms + lfo_r * sweep_span) * asym_r).clamp(0.5, 8.0);
                    self.last_short_ms_l = d_l;
                    self.last_short_ms_r = d_r;

                    let wl = self.short_l.tick(
                        in_l,
                        0.0,
                        d_l * ms_to_samples,
                        feedback,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_l,
                        SHORT_BUF_MASK,
                    );
                    let wr = self.short_r.tick(
                        in_r,
                        0.0,
                        d_r * ms_to_samples,
                        feedback,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_r,
                        SHORT_BUF_MASK,
                    );
                    (wl, wr)
                }
                BubblegumMode::Chorus => {
                    // Thick sweeping BBD chorus (15.0..45.0 ms)
                    let center_ms = 18.0 + tune * 22.0; // 18..40 ms
                    let sweep_span = width * 11.5;
                    let d_l = (center_ms + lfo_l * sweep_span).clamp(15.0, 45.0);
                    let d_r = ((center_ms + lfo_r * sweep_span) * asym_r).clamp(15.0, 45.0);
                    self.last_long_ms_l = d_l;
                    self.last_long_ms_r = d_r;

                    let wl = self.long_l.tick(
                        in_l,
                        0.0,
                        d_l * ms_to_samples,
                        feedback,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_l,
                        LONG_BUF_MASK,
                    );
                    let wr = self.long_r.tick(
                        in_r,
                        0.0,
                        d_r * ms_to_samples,
                        feedback,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_r,
                        LONG_BUF_MASK,
                    );
                    (wl, wr)
                }
                BubblegumMode::Slapback => {
                    // Vintage warm BBD slapback echo (35.0..95.0 ms)
                    let base_ms = 35.0 + tune * 56.0; // 35..91 ms
                    let warble_span = width * 4.0;
                    let d_l = (base_ms + lfo_l * warble_span).clamp(35.0, 95.0);
                    let d_r = ((base_ms + lfo_r * warble_span) * asym_r).clamp(35.0, 95.0);
                    self.last_long_ms_l = d_l;
                    self.last_long_ms_r = d_r;

                    let wl = self.long_l.tick(
                        in_l,
                        0.0,
                        d_l * ms_to_samples,
                        feedback,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_l,
                        LONG_BUF_MASK,
                    );
                    let wr = self.long_r.tick(
                        in_r,
                        0.0,
                        d_r * ms_to_samples,
                        feedback,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_r,
                        LONG_BUF_MASK,
                    );
                    (wl, wr)
                }
                BubblegumMode::LiquidHybrid => {
                    // Parallel "In-Between" Hybrid Topology:
                    // Simultaneous Short Flange BBD (0.5..8.0 ms) + Long Chorus BBD (15.0..45.0 ms)
                    // with cross-coupled comb-filtering interaction governed by `hybrid_balance`.
                    let short_center = map_delay_log(tune, 0.85, 6.0);
                    let short_span = width * 3.4;
                    let ds_l = (short_center + lfo_l * short_span).clamp(0.5, 8.0);
                    let ds_r = ((short_center + lfo_r * short_span) * asym_r).clamp(0.5, 8.0);

                    let long_center = 18.0 + tune * 21.0;
                    let long_span = width * 10.5;
                    let dl_l = (long_center + lfo_long_l * long_span).clamp(15.0, 45.0);
                    let dl_r = ((long_center + lfo_long_r * long_span) * asym_r).clamp(15.0, 45.0);

                    self.last_short_ms_l = ds_l;
                    self.last_short_ms_r = ds_r;
                    self.last_long_ms_l = dl_l;
                    self.last_long_ms_r = dl_r;

                    // Cross-coupling peaks at hybrid_balance = 0.5, smoothly fades to 0 at 0.0 / 1.0
                    let xcouple = 4.0 * hybrid_bal * (1.0 - hybrid_bal) * 0.16 * feedback;

                    // Slight feedback damping on the long line so both lines stay balanced
                    // even when pushed to ±1.05 self-oscillation
                    let fb_short = feedback;
                    let fb_long = feedback * 0.90;

                    let prev_long_l = self.long_l.last_out;
                    let prev_long_r = self.long_r.last_out;

                    let s_l = self.short_l.tick(
                        in_l,
                        prev_long_l * xcouple,
                        ds_l * ms_to_samples,
                        fb_short,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_l,
                        SHORT_BUF_MASK,
                    );
                    let s_r = self.short_r.tick(
                        in_r,
                        prev_long_r * xcouple,
                        ds_r * ms_to_samples,
                        fb_short,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_r,
                        SHORT_BUF_MASK,
                    );

                    let c_l = self.long_l.tick(
                        in_l,
                        s_l * xcouple,
                        dl_l * ms_to_samples,
                        fb_long,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_l * 0.85,
                        LONG_BUF_MASK,
                    );
                    let c_r = self.long_r.tick(
                        in_r,
                        s_r * xcouple,
                        dl_r * ms_to_samples,
                        fb_long,
                        lp_coeff,
                        rms_coeff,
                        bbd_drive,
                        drive_norm,
                        clk_noise_r * 0.85,
                        LONG_BUF_MASK,
                    );

                    // Equal-power parallel blend between Flange (0.0) and Chorus (1.0)
                    let w_flange = (1.0 - hybrid_bal).sqrt();
                    let w_chorus = hybrid_bal.sqrt();
                    let norm = 1.0 / (w_flange + w_chorus).max(1.0);
                    let wl = (s_l * w_flange + c_l * w_chorus) * norm * 1.15;
                    let wr = (s_r * w_flange + c_r * w_chorus) * norm * 1.15;
                    (wl, wr)
                }
            };

            // Optional wet low-cut filter (CytomicSvf HP12) to keep bass tight during comb resonance
            let (hp_wl, hp_wr) = if hp_hz > 22.0 {
                (
                    self.hp_l.process(wet_l, hp_hz, 0.7071, SvfMode::Hp12, sr),
                    self.hp_r.process(wet_r, hp_hz, 0.7071, SvfMode::Hp12, sr),
                )
            } else {
                (wet_l, wet_r)
            };

            // Stereo width stage controlled by Stereo Spread (0.0 = mono wet, 1.0 = wide swirl)
            let mid = 0.5 * (hp_wl + hp_wr);
            let side = 0.5 * (hp_wl - hp_wr) * (0.15 + 1.15 * spread);
            let wide_l = mid + side;
            let wide_r = mid - side;

            // Dry / Wet mix + Output Gain + Safety Soft Limiter (guarantees peak <= 1.0)
            let dry_g = 1.0 - dry_wet;
            let mix_l = (in_l * dry_g + wide_l * dry_wet) * out_gain;
            let mix_r = (in_r * dry_g + wide_r * dry_wet) * out_gain;

            l[i] = soft_limit(mix_l);
            r[i] = soft_limit(mix_r);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{vec::Vec, vec};
    use super::*;

    fn generate_test_signal(len: usize, sr: f32) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0_f32; len];
        let mut r = vec![0.0_f32; len];
        for i in 0..len {
            let t = i as f32 / sr;
            // Plucked harmonic guitar/synth-like burst
            let env = (-t * 2.5).exp();
            let sig = 0.45
                * env
                * ((TAU * 220.0 * t).sin()
                    + 0.45 * (TAU * 440.0 * t).sin()
                    + 0.25 * (TAU * 660.0 * t).sin());
            l[i] = sig;
            r[i] = sig * 0.92;
        }
        (l, r)
    }

    #[test]
    fn default_preset_is_bubblegum_swirl() {
        let fx = SympBubblegum::new(48_000.0);
        assert_eq!(fx.effect_id(), "org.symp.fx.bubblegum");
        assert_eq!(fx.display_name(), "SYMP Bubblegum");
        assert_eq!(fx.category(), "Modulation");
        assert_eq!(fx.preset_count(), 10);
        assert_eq!(fx.param_specs().len(), 14);

        let meta = fx.preset_meta(0);
        assert_eq!(meta.name, "Bubblegum Swirl");
        assert_eq!(fx.mode(), BubblegumMode::LiquidHybrid);
        assert_eq!(fx.mode().label(), "Liquid Hybrid (Chorus+Flange)");
        assert!((fx.get_param(PARAM_FEEDBACK) - 0.85).abs() < 1e-5);
        assert!((fx.get_param(PARAM_TUNE) - 0.42).abs() < 1e-5);
        assert!((fx.get_param(PARAM_RATE_HZ) - 2.6).abs() < 1e-5);
        assert!((fx.get_param(PARAM_WIDTH) - 0.68).abs() < 1e-5);
        assert!((fx.get_param(PARAM_STEREO_SPREAD) - 0.88).abs() < 1e-5);
        assert!((fx.get_param(PARAM_BBD_TONE_HZ) - 7200.0).abs() < 1e-3);
        assert!((fx.get_param(PARAM_BBD_DRIVE) - 1.6).abs() < 1e-5);
        assert!((fx.get_param(PARAM_DRY_WET) - 0.68).abs() < 1e-5);
    }

    #[test]
    fn all_14_params_round_trip_cleanly() {
        let mut fx = SympBubblegum::new(48_000.0);
        let specs = fx.param_specs();
        assert_eq!(specs.len(), 14);

        for (i, spec) in specs.iter().enumerate() {
            assert_eq!(spec.id, i as u32);
            // Midpoint value
            let mid = spec.clamp(0.5 * (spec.min + spec.max));
            fx.set_param(spec.id, mid);
            assert!(
                (fx.get_param(spec.id) - mid).abs() < 1e-5,
                "param {} failed midpoint round-trip",
                spec.name
            );

            // Clamping below min and above max
            fx.set_param(spec.id, spec.min - 100.0);
            assert!(
                (fx.get_param(spec.id) - spec.min).abs() < 1e-5,
                "param {} failed min clamp",
                spec.name
            );
            fx.set_param(spec.id, spec.max + 100.0);
            assert!(
                (fx.get_param(spec.id) - spec.max).abs() < 1e-5,
                "param {} failed max clamp",
                spec.name
            );
        }
    }

    #[test]
    fn all_10_presets_render_finite_bounded_audible_at_48k_and_96k() {
        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            let block_len = (sr * 0.25) as usize;
            let mut fx = SympBubblegum::new(sr);

            for idx in 0..fx.preset_count() {
                fx.load_preset(idx);
                fx.reset();

                let (mut l, mut r) = generate_test_signal(block_len, sr);
                fx.process_stereo(&mut l, &mut r);

                let mut peak = 0.0_f32;
                let mut energy = 0.0_f32;
                for (&sl, &sr_s) in l.iter().zip(r.iter()) {
                    assert!(
                        sl.is_finite() && sr_s.is_finite(),
                        "Non-finite output in preset {} at {} Hz",
                        idx,
                        sr
                    );
                    peak = peak.max(sl.abs()).max(sr_s.abs());
                    energy += sl * sl + sr_s * sr_s;
                }
                let rms = (energy / (2.0 * block_len as f32)).sqrt();
                assert!(
                    peak <= 1.0,
                    "Preset {} exceeded peak 1.0 ({}) at {} Hz",
                    idx,
                    peak,
                    sr
                );
                assert!(
                    rms > 1e-3,
                    "Preset {} produced silent output (rms={}) at {} Hz",
                    idx,
                    rms,
                    sr
                );
            }
        }
    }

    #[test]
    fn self_oscillation_stability_pos_and_neg_105() {
        let sr = 48_000.0_f32;
        let total_samples = (sr * 2.0) as usize; // 2 full seconds
        let chunk = 512;

        for &fb in &[1.05_f32, -1.05_f32] {
            let mut fx = SympBubblegum::new(sr);
            fx.load_preset(0); // LiquidHybrid
            fx.set_param(PARAM_FEEDBACK, fb);
            fx.set_param(PARAM_BBD_DRIVE, 3.0);
            fx.set_param(PARAM_DRY_WET, 1.0);
            fx.reset();

            let mut peak = 0.0_f32;
            let mut tail_energy = 0.0_f32;
            let mut processed = 0;

            while processed < total_samples {
                let n = chunk.min(total_samples - processed);
                let mut l = vec![0.0_f32; n];
                let mut r = vec![0.0_f32; n];
                // Short impulse excitation in first 256 samples
                if processed == 0 {
                    for i in 0..n.min(256) {
                        let t = i as f32 / sr;
                        let s = 0.6 * (TAU * 330.0 * t).sin();
                        l[i] = s;
                        r[i] = s;
                    }
                }
                fx.process_stereo(&mut l, &mut r);

                for (&sl, &sr_s) in l.iter().zip(r.iter()) {
                    assert!(
                        sl.is_finite() && sr_s.is_finite(),
                        "Diverged to NaN/Inf at feedback={}",
                        fb
                    );
                    peak = peak.max(sl.abs()).max(sr_s.abs());
                    if processed >= total_samples / 2 {
                        tail_energy += sl * sl + sr_s * sr_s;
                    }
                }
                processed += n;
            }

            assert!(
                peak <= 1.0,
                "Self-oscillation peak {} exceeded 1.0 at feedback={}",
                peak,
                fb
            );
            assert!(
                tail_energy > 1e-2,
                "Self-oscillation died out unexpectedly at feedback={}",
                fb
            );
        }
    }

    #[test]
    fn filter_matrix_disengages_lfo_modulation() {
        let sr = 48_000.0_f32;
        let mut fx = SympBubblegum::new(sr);
        fx.set_param(PARAM_MODE, BubblegumMode::FilterMatrix.as_f32());
        fx.set_param(PARAM_TUNE, 0.50);
        fx.set_param(PARAM_RATE_HZ, 10.0);
        fx.set_param(PARAM_WIDTH, 1.0);
        fx.set_param(PARAM_STEREO_SPREAD, 0.5);
        fx.reset();

        // Process first block and snapshot static delay times
        let mut l = vec![0.1_f32; 256];
        let mut r = vec![0.1_f32; 256];
        fx.process_stereo(&mut l, &mut r);
        let (d0_l, d0_r) = fx.telemetry_short_delay_ms();

        // Process several more blocks across multiple LFO cycles (at 10 Hz)
        for _ in 0..20 {
            let mut bl = vec![0.05_f32; 512];
            let mut br = vec![0.05_f32; 512];
            fx.process_stereo(&mut bl, &mut br);
            let (dl, dr) = fx.telemetry_short_delay_ms();
            assert!(
                (dl - d0_l).abs() < 1e-6 && (dr - d0_r).abs() < 1e-6,
                "FilterMatrix delay drifted: ({}, {}) vs ({}, {})",
                dl,
                dr,
                d0_l,
                d0_r
            );
        }
    }

    #[test]
    fn bit_determinism_across_replays_and_reset() {
        let sr = 48_000.0_f32;
        let (src_l, src_r) = generate_test_signal(4096, sr);

        let mut fx1 = SympBubblegum::new(sr);
        let mut l1 = src_l.clone();
        let mut r1 = src_r.clone();
        fx1.process_stereo(&mut l1, &mut r1);

        // Second fresh instance must be bit-identical
        let mut fx2 = SympBubblegum::new(sr);
        let mut l2 = src_l.clone();
        let mut r2 = src_r.clone();
        fx2.process_stereo(&mut l2, &mut r2);
        assert_eq!(l1, l2, "Two fresh instances differed");
        assert_eq!(r1, r2, "Two fresh instances differed");

        // After reset(), fx1 must replay bit-identically
        fx1.reset();
        let mut l3 = src_l;
        let mut r3 = src_r;
        fx1.process_stereo(&mut l3, &mut r3);
        assert_eq!(l1, l3, "Replay after reset() was not bit-identical (L)");
        assert_eq!(r1, r3, "Replay after reset() was not bit-identical (R)");
    }

    #[test]
    fn zero_forbidden_trademarks_in_public_strings() {
        let forbidden = [
            "electro-harmonix",
            "ehx",
            "echoflanger",
            "polychorus",
            "adrian belew",
            "belew",
            "tom tom club",
            "talking heads",
            "genius of love",
        ];

        let fx = SympBubblegum::new(48_000.0);
        let mut strings: Vec<&str> = vec![fx.effect_id(), fx.display_name(), fx.category()];
        for spec in fx.param_specs() {
            strings.push(spec.name);
            strings.push(spec.group);
            strings.push(spec.unit);
        }
        for i in 0..fx.preset_count() {
            let meta = fx.preset_meta(i);
            strings.push(meta.name);
            strings.push(meta.category);
            strings.push(meta.author);
        }
        for mode_idx in 0..5 {
            strings.push(BubblegumMode::from_index(mode_idx).label());
        }

        for s in strings {
            let lower = s.to_ascii_lowercase();
            for term in &forbidden {
                assert!(
                    !lower.contains(term),
                    "Forbidden trademark '{}' found in '{}'",
                    term,
                    s
                );
            }
        }
    }
}
