//! SYMP Swirl — Studio-Grade Modulation Engine.
//!
//! Zero-external-dependency, zero-allocation pure-Rust stereo modulation suite
//! implementing [`symp_model::SympEffect`] with four distinct analog/tape topologies:
//! - **Through-Zero Tape Flanger** (`SwirlMode::ThroughZeroTape`): Dual Hermite
//!   cubic-interpolated fractional delay lines per channel with a fixed 2.0 ms dry
//!   reference line and a wet line sweeping 0.0..4.0 ms straight through zero for deep
//!   comb cancellation, plus a 2nd-order damped mass-spring Servo Bounce filter on the
//!   modulation signal for organic tape-reel reversal overshoot.
//! - **BBD Flanger** (`SwirlMode::BbdFlanger`): Bucket-Brigade Device emulation with
//!   overflow-safe `Adaa1Tanh` feedback saturation, per-repeat 1-pole BBD clock lowpass
//!   rolloff, selectable negative feedback (hollow vocal comb notches), and reverse
//!   envelope sweep.
//! - **Liquid Phaser** (`SwirlMode::LiquidPhaser`): Cascaded 2-to-24 stage TPT
//!   1st-order allpass phaser with resonant feedback, quadrature L/R LFO offset
//!   (0°..180°), envelope-follower sweep, and dual-bank Hann-crossfaded Barberpole
//!   infinite-rise/fall mode.
//! - **BBD Chorus & Ensemble** (`SwirlMode::BbdChorusEnsemble`): Classic dual-BBD
//!   stereo chorus (stages <= 4) and 6-tap 3-phase lush ensemble (stages >= 6) with
//!   optional Mid/Side bass anchor.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{ParamSpec, PresetMeta, SympEffect};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::space::soft_limit;

// ============================================================================
// Constants & Parameter Schema
// ============================================================================

/// Total automatable parameters exposed by [`SympSwirl`].
pub const SWIRL_PARAM_COUNT: usize = 18;

/// Total built-in factory presets in [`SWIRL_PRESETS`].
pub const SWIRL_PRESET_COUNT: usize = 12;

/// Maximum cascaded 1st-order allpass stages per phaser bank.
pub const SWIRL_MAX_PHASER_STAGES: usize = 24;

/// Fixed power-of-two main delay buffer length (supports >42 ms even at 192 kHz).
const DELAY_BUF_LEN: usize = 8192;
const DELAY_BUF_MASK: usize = DELAY_BUF_LEN - 1;

/// Fixed power-of-two reference delay buffer for Through-Zero Tape mode (>5 ms at 192 kHz).
const TZ_REF_BUF_LEN: usize = 1024;
const TZ_REF_BUF_MASK: usize = TZ_REF_BUF_LEN - 1;

/// Fixed sample latency offset shared by dry reference and wet lines in Through-Zero mode
/// so Hermite 4-point cubic interpolation always has valid history down to `0.0 ms` wet delay.
const TZ_OFFSET_SAMPLES: f32 = 4.0;

/// Fixed dry reference delay in Through-Zero Tape mode (ms).
const TZ_REF_DELAY_MS: f32 = 2.0;

/// Parameter IDs for [`SympSwirl`].
pub const PARAM_MODE: u32 = 0;
pub const PARAM_RATE_HZ: u32 = 1;
pub const PARAM_DEPTH: u32 = 2;
pub const PARAM_MANUAL_DELAY_MS: u32 = 3;
pub const PARAM_FEEDBACK: u32 = 4;
pub const PARAM_NEGATIVE_FB: u32 = 5;
pub const PARAM_SERVO_BOUNCE: u32 = 6;
pub const PARAM_ENV_FOLLOW: u32 = 7;
pub const PARAM_REVERSE_SWEEP: u32 = 8;
pub const PARAM_PHASER_STAGES: u32 = 9;
pub const PARAM_BARBERPOLE: u32 = 10;
pub const PARAM_STEREO_PHASE_DEG: u32 = 11;
pub const PARAM_BBD_WARMTH: u32 = 12;
pub const PARAM_MID_SIDE: u32 = 13;
pub const PARAM_HIGH_PASS_HZ: u32 = 14;
pub const PARAM_WET_DRY: u32 = 15;
pub const PARAM_DRIVE: u32 = 16;
pub const PARAM_OUTPUT_GAIN_DB: u32 = 17;

/// Complete 18-parameter control surface for [`SympSwirl`].
pub const SWIRL_PARAM_SPECS: [ParamSpec; SWIRL_PARAM_COUNT] = [
    ParamSpec::new(PARAM_MODE, "Mode", "Engine", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(PARAM_RATE_HZ, "Rate Hz", "LFO", 0.02, 12.0, 0.45, "Hz", false),
    ParamSpec::new(PARAM_DEPTH, "Depth", "LFO", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(PARAM_MANUAL_DELAY_MS, "Manual Delay ms", "Delay", 0.1, 20.0, 2.0, "ms", false),
    ParamSpec::new(PARAM_FEEDBACK, "Feedback", "Tone", -0.95, 0.95, 0.45, "", false),
    ParamSpec::new(PARAM_NEGATIVE_FB, "Negative FB / Invert", "Tone", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(PARAM_SERVO_BOUNCE, "Servo Bounce", "Mod", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(PARAM_ENV_FOLLOW, "Env Follow Amt", "Mod", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(PARAM_REVERSE_SWEEP, "Reverse Sweep", "Mod", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(PARAM_PHASER_STAGES, "Phaser Stages", "Phaser", 2.0, 24.0, 8.0, "", true),
    ParamSpec::new(PARAM_BARBERPOLE, "Barberpole", "Phaser", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(PARAM_STEREO_PHASE_DEG, "Stereo Phase", "Stereo", 0.0, 180.0, 90.0, "deg", false),
    ParamSpec::new(PARAM_BBD_WARMTH, "BBD Warmth", "Tone", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(PARAM_MID_SIDE, "Mid/Side Mode", "Stereo", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(PARAM_HIGH_PASS_HZ, "High-Pass Hz", "Tone", 20.0, 2000.0, 20.0, "Hz", false),
    ParamSpec::new(PARAM_WET_DRY, "Wet/Dry Mix", "Output", 0.0, 1.0, 0.50, "", false),
    ParamSpec::new(PARAM_DRIVE, "Drive", "Tone", 0.0, 1.0, 0.15, "", false),
    ParamSpec::new(PARAM_OUTPUT_GAIN_DB, "Output Gain", "Output", -18.0, 12.0, 0.0, "dB", false),
];

// ============================================================================
// Operating Modes & Factory Presets
// ============================================================================

/// Modulation topology for [`SympSwirl`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwirlMode {
    /// Dual-line Through-Zero tape flanger with 2.0 ms dry reference and Servo Bounce.
    ThroughZeroTape = 0,
    /// Bucket-Brigade Device flanger with warm feedback saturation and BBD clock rolloff.
    BbdFlanger = 1,
    /// Cascaded 2-to-24 stage TPT allpass phaser with Barberpole infinite-sweep mode.
    LiquidPhaser = 2,
    /// Classic dual-BBD stereo chorus (stages <= 4) and 6-tap lush ensemble (stages >= 6).
    BbdChorusEnsemble = 3,
}

impl SwirlMode {
    #[inline]
    pub const fn from_index(index: usize) -> Self {
        match index {
            0 => Self::ThroughZeroTape,
            1 => Self::BbdFlanger,
            2 => Self::LiquidPhaser,
            _ => Self::BbdChorusEnsemble,
        }
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        (self as u8) as f32
    }
}

/// Complete factory preset definition for [`SympSwirl`].
#[derive(Debug, Clone, Copy)]
pub struct SwirlPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
    pub mode: SwirlMode,
    pub rate_hz: f32,
    pub depth: f32,
    pub manual_delay_ms: f32,
    pub feedback: f32,
    pub negative_fb: bool,
    pub servo_bounce: f32,
    pub env_follow: f32,
    pub reverse_sweep: bool,
    pub phaser_stages: u8,
    pub barberpole: bool,
    pub stereo_phase_deg: f32,
    pub bbd_warmth: f32,
    pub mid_side: bool,
    pub high_pass_hz: f32,
    pub wet_dry: f32,
    pub drive: f32,
    pub output_gain_db: f32,
}

/// 12 trademark-free factory presets showcasing all four SYMP Swirl topologies.
pub const SWIRL_PRESETS: [SwirlPreset; SWIRL_PRESET_COUNT] = [
    // 0: Psychedelic Liquid Swirl
    SwirlPreset {
        name: "Psychedelic Liquid Swirl",
        category: "Phaser",
        author: "SYMP",
        mode: SwirlMode::LiquidPhaser,
        rate_hz: 0.38,
        depth: 0.78,
        manual_delay_ms: 2.5,
        feedback: 0.62,
        negative_fb: false,
        servo_bounce: 0.25,
        env_follow: 0.18,
        reverse_sweep: false,
        phaser_stages: 8,
        barberpole: false,
        stereo_phase_deg: 90.0,
        bbd_warmth: 0.42,
        mid_side: false,
        high_pass_hz: 45.0,
        wet_dry: 0.55,
        drive: 0.18,
        output_gain_db: 0.0,
    },
    // 1: Through-Zero Tape Jet
    SwirlPreset {
        name: "Through-Zero Tape Jet",
        category: "Flanger",
        author: "SYMP",
        mode: SwirlMode::ThroughZeroTape,
        rate_hz: 0.22,
        depth: 0.92,
        manual_delay_ms: 2.0,
        feedback: 0.58,
        negative_fb: true,
        servo_bounce: 0.20,
        env_follow: 0.0,
        reverse_sweep: false,
        phaser_stages: 8,
        barberpole: false,
        stereo_phase_deg: 35.0,
        bbd_warmth: 0.28,
        mid_side: false,
        high_pass_hz: 20.0,
        wet_dry: 0.50,
        drive: 0.20,
        output_gain_db: 0.5,
    },
    // 2: Tape Servo Bounce Wobble
    SwirlPreset {
        name: "Tape Servo Bounce Wobble",
        category: "Flanger",
        author: "SYMP",
        mode: SwirlMode::ThroughZeroTape,
        rate_hz: 0.85,
        depth: 0.82,
        manual_delay_ms: 2.0,
        feedback: 0.48,
        negative_fb: true,
        servo_bounce: 0.88,
        env_follow: 0.25,
        reverse_sweep: false,
        phaser_stages: 8,
        barberpole: false,
        stereo_phase_deg: 60.0,
        bbd_warmth: 0.45,
        mid_side: false,
        high_pass_hz: 30.0,
        wet_dry: 0.52,
        drive: 0.28,
        output_gain_db: 0.0,
    },
    // 3: Hollow Negative Flanger
    SwirlPreset {
        name: "Hollow Negative Flanger",
        category: "Flanger",
        author: "SYMP",
        mode: SwirlMode::BbdFlanger,
        rate_hz: 0.30,
        depth: 0.72,
        manual_delay_ms: 3.2,
        feedback: 0.74,
        negative_fb: true,
        servo_bounce: 0.15,
        env_follow: 0.0,
        reverse_sweep: false,
        phaser_stages: 8,
        barberpole: false,
        stereo_phase_deg: 90.0,
        bbd_warmth: 0.52,
        mid_side: false,
        high_pass_hz: 60.0,
        wet_dry: 0.52,
        drive: 0.22,
        output_gain_db: 0.5,
    },
    // 4: Reverse Envelope Funk
    SwirlPreset {
        name: "Reverse Envelope Funk",
        category: "Flanger",
        author: "SYMP",
        mode: SwirlMode::BbdFlanger,
        rate_hz: 0.12,
        depth: 0.18,
        manual_delay_ms: 6.5,
        feedback: 0.68,
        negative_fb: true,
        servo_bounce: 0.35,
        env_follow: 0.90,
        reverse_sweep: true,
        phaser_stages: 8,
        barberpole: false,
        stereo_phase_deg: 45.0,
        bbd_warmth: 0.40,
        mid_side: false,
        high_pass_hz: 80.0,
        wet_dry: 0.55,
        drive: 0.30,
        output_gain_db: 0.5,
    },
    // 5: 24-Stage Deep Phaser
    SwirlPreset {
        name: "24-Stage Deep Phaser",
        category: "Phaser",
        author: "SYMP",
        mode: SwirlMode::LiquidPhaser,
        rate_hz: 0.28,
        depth: 0.88,
        manual_delay_ms: 2.0,
        feedback: 0.68,
        negative_fb: false,
        servo_bounce: 0.18,
        env_follow: 0.12,
        reverse_sweep: false,
        phaser_stages: 24,
        barberpole: false,
        stereo_phase_deg: 120.0,
        bbd_warmth: 0.35,
        mid_side: false,
        high_pass_hz: 35.0,
        wet_dry: 0.58,
        drive: 0.20,
        output_gain_db: 0.0,
    },
    // 6: Barberpole Infinite Rise
    SwirlPreset {
        name: "Barberpole Infinite Rise",
        category: "Phaser",
        author: "SYMP",
        mode: SwirlMode::LiquidPhaser,
        rate_hz: 0.42,
        depth: 0.90,
        manual_delay_ms: 2.0,
        feedback: 0.64,
        negative_fb: false,
        servo_bounce: 0.0,
        env_follow: 0.0,
        reverse_sweep: false,
        phaser_stages: 12,
        barberpole: true,
        stereo_phase_deg: 90.0,
        bbd_warmth: 0.30,
        mid_side: false,
        high_pass_hz: 40.0,
        wet_dry: 0.60,
        drive: 0.15,
        output_gain_db: 0.5,
    },
    // 7: 80s Dual BBD Chorus
    SwirlPreset {
        name: "80s Dual BBD Chorus",
        category: "Chorus",
        author: "SYMP",
        mode: SwirlMode::BbdChorusEnsemble,
        rate_hz: 0.55,
        depth: 0.52,
        manual_delay_ms: 8.5,
        feedback: 0.12,
        negative_fb: false,
        servo_bounce: 0.08,
        env_follow: 0.0,
        reverse_sweep: false,
        phaser_stages: 2,
        barberpole: false,
        stereo_phase_deg: 180.0,
        bbd_warmth: 0.58,
        mid_side: false,
        high_pass_hz: 70.0,
        wet_dry: 0.48,
        drive: 0.16,
        output_gain_db: 0.0,
    },
    // 8: 6-Tap Lush Ensemble
    SwirlPreset {
        name: "6-Tap Lush Ensemble",
        category: "Chorus",
        author: "SYMP",
        mode: SwirlMode::BbdChorusEnsemble,
        rate_hz: 0.62,
        depth: 0.68,
        manual_delay_ms: 11.0,
        feedback: 0.18,
        negative_fb: false,
        servo_bounce: 0.12,
        env_follow: 0.0,
        reverse_sweep: false,
        phaser_stages: 6,
        barberpole: false,
        stereo_phase_deg: 120.0,
        bbd_warmth: 0.50,
        mid_side: true,
        high_pass_hz: 140.0,
        wet_dry: 0.56,
        drive: 0.14,
        output_gain_db: 0.5,
    },
    // 9: Mid/Side High Swirl
    SwirlPreset {
        name: "Mid/Side High Swirl",
        category: "Spatial",
        author: "SYMP",
        mode: SwirlMode::LiquidPhaser,
        rate_hz: 0.52,
        depth: 0.76,
        manual_delay_ms: 3.0,
        feedback: 0.54,
        negative_fb: false,
        servo_bounce: 0.20,
        env_follow: 0.15,
        reverse_sweep: false,
        phaser_stages: 10,
        barberpole: false,
        stereo_phase_deg: 135.0,
        bbd_warmth: 0.25,
        mid_side: true,
        high_pass_hz: 280.0,
        wet_dry: 0.62,
        drive: 0.12,
        output_gain_db: 0.0,
    },
    // 10: Vocal Comb Whisper
    SwirlPreset {
        name: "Vocal Comb Whisper",
        category: "Flanger",
        author: "SYMP",
        mode: SwirlMode::BbdFlanger,
        rate_hz: 0.18,
        depth: 0.35,
        manual_delay_ms: 1.2,
        feedback: 0.64,
        negative_fb: true,
        servo_bounce: 0.10,
        env_follow: 0.22,
        reverse_sweep: false,
        phaser_stages: 8,
        barberpole: false,
        stereo_phase_deg: 75.0,
        bbd_warmth: 0.62,
        mid_side: false,
        high_pass_hz: 180.0,
        wet_dry: 0.44,
        drive: 0.14,
        output_gain_db: 0.5,
    },
    // 11: Extreme Resonant Sweep
    SwirlPreset {
        name: "Extreme Resonant Sweep",
        category: "Flanger",
        author: "SYMP",
        mode: SwirlMode::BbdFlanger,
        rate_hz: 1.35,
        depth: 0.95,
        manual_delay_ms: 4.5,
        feedback: 0.88,
        negative_fb: false,
        servo_bounce: 0.55,
        env_follow: 0.30,
        reverse_sweep: false,
        phaser_stages: 8,
        barberpole: false,
        stereo_phase_deg: 110.0,
        bbd_warmth: 0.48,
        mid_side: false,
        high_pass_hz: 50.0,
        wet_dry: 0.62,
        drive: 0.55,
        output_gain_db: -1.5,
    },
];

// ============================================================================
// Internal Zero-Allocation DSP Building Blocks
// ============================================================================

/// Fixed-size Hermite cubic-interpolated fractional delay line (`DELAY_BUF_LEN` samples).
#[derive(Clone)]
struct HermiteDelay {
    buf: [f32; DELAY_BUF_LEN],
    write_idx: usize,
}

impl HermiteDelay {
    fn new() -> Self {
        Self {
            buf: [0.0; DELAY_BUF_LEN],
            write_idx: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.write_idx] = if x.is_finite() { x } else { 0.0 };
        self.write_idx = (self.write_idx + 1) & DELAY_BUF_MASK;
    }

    /// Read at fractional delay `delay_samples` using 4-point Catmull-Rom Hermite interpolation.
    /// `delay_samples` is clamped to `[1.0, DELAY_BUF_LEN - 4]`.
    #[inline]
    fn read_hermite(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.0, (DELAY_BUF_LEN - 4) as f32);
        let di = d.floor() as usize;
        let frac = d - di as f32;

        let ym1 = self.buf[self.write_idx.wrapping_sub(di) & DELAY_BUF_MASK];
        let y0 = self.buf[self.write_idx.wrapping_sub(1 + di) & DELAY_BUF_MASK];
        let y1 = self.buf[self.write_idx.wrapping_sub(2 + di) & DELAY_BUF_MASK];
        let y2 = self.buf[self.write_idx.wrapping_sub(3 + di) & DELAY_BUF_MASK];

        let c0 = y0;
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        ((c3 * frac + c2) * frac + c1) * frac + c0
    }
}

/// Compact fixed-size Hermite delay line for the Through-Zero 2.0 ms dry reference tap.
#[derive(Clone)]
struct ShortRefDelay {
    buf: [f32; TZ_REF_BUF_LEN],
    write_idx: usize,
}

impl ShortRefDelay {
    fn new() -> Self {
        Self {
            buf: [0.0; TZ_REF_BUF_LEN],
            write_idx: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.write_idx] = if x.is_finite() { x } else { 0.0 };
        self.write_idx = (self.write_idx + 1) & TZ_REF_BUF_MASK;
    }

    #[inline]
    fn read_hermite(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.0, (TZ_REF_BUF_LEN - 4) as f32);
        let di = d.floor() as usize;
        let frac = d - di as f32;

        let ym1 = self.buf[self.write_idx.wrapping_sub(di) & TZ_REF_BUF_MASK];
        let y0 = self.buf[self.write_idx.wrapping_sub(1 + di) & TZ_REF_BUF_MASK];
        let y1 = self.buf[self.write_idx.wrapping_sub(2 + di) & TZ_REF_BUF_MASK];
        let y2 = self.buf[self.write_idx.wrapping_sub(3 + di) & TZ_REF_BUF_MASK];

        let c0 = y0;
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        ((c3 * frac + c2) * frac + c1) * frac + c0
    }
}

/// 2nd-order damped mass-spring "Servo Bounce" filter for organic tape-reel
/// modulation reversal overshoot and wobble.
#[derive(Debug, Clone, Copy)]
struct ServoSpring {
    pos: f32,
    vel: f32,
}

impl ServoSpring {
    const fn new() -> Self {
        Self { pos: 0.0, vel: 0.0 }
    }

    fn clear(&mut self) {
        self.pos = 0.0;
        self.vel = 0.0;
    }

    /// Process target modulation `target` (`-1..=1`) with `bounce` amount (`0..=1`).
    /// Uses symplectic Euler integration, unconditionally stable for `omega_n << sr`.
    #[inline]
    fn process(&mut self, target: f32, bounce: f32, sample_rate: f32) -> f32 {
        if bounce <= 1e-4 {
            self.pos = target;
            self.vel = 0.0;
            return target;
        }
        let b = bounce.clamp(0.0, 1.0);
        // Natural frequency 4.5..12.5 Hz; damping ratio 0.92 (tight) -> 0.18 (bouncy reel overshoot)
        let omega_n = TAU * (4.5 + 8.0 * b);
        let zeta = 0.92 - 0.74 * b;
        let dt = 1.0 / sample_rate.max(8000.0);

        let acc = omega_n * omega_n * (target - self.pos) - 2.0 * zeta * omega_n * self.vel;
        self.vel = (self.vel + acc * dt).clamp(-32.0, 32.0);
        self.pos = (self.pos + self.vel * dt).clamp(-1.6, 1.6);

        // Smooth blend so bounce=0 -> 1 transitions continuously
        target + b * (self.pos - target)
    }
}

/// Unconditionally stable TPT 1st-order allpass bank (up to 24 cascaded stages).
#[derive(Debug, Clone, Copy)]
struct AllpassBank {
    z: [f32; SWIRL_MAX_PHASER_STAGES],
}

impl AllpassBank {
    const fn new() -> Self {
        Self {
            z: [0.0; SWIRL_MAX_PHASER_STAGES],
        }
    }

    fn clear(&mut self) {
        self.z = [0.0; SWIRL_MAX_PHASER_STAGES];
    }

    /// Process `x` through `stages` (2..=24) cascaded TPT 1st-order allpass filters at `fc_hz`.
    #[inline]
    fn process(&mut self, x: f32, fc_hz: f32, stages: usize, sample_rate: f32) -> f32 {
        let fc = fc_hz.clamp(30.0, sample_rate * 0.42);
        let g = (PI * fc / sample_rate).tan();
        let coeff = g / (1.0 + g);
        let n = stages.clamp(2, SWIRL_MAX_PHASER_STAGES);

        let mut sig = x;
        for i in 0..n {
            let v = (sig - self.z[i]) * coeff;
            let lp = v + self.z[i];
            self.z[i] = lp + v;
            // Allpass = lp - hp = 2*lp - sig
            sig = 2.0 * lp - sig;
        }
        sig
    }
}

/// Sample-rate-invariant attack/release envelope follower for dynamic sweep modulation.
#[derive(Debug, Clone, Copy)]
struct EnvelopeFollower {
    env: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl EnvelopeFollower {
    fn new(sample_rate: f32) -> Self {
        let mut s = Self {
            env: 0.0,
            attack_coeff: 0.0,
            release_coeff: 0.0,
        };
        s.set_sample_rate(sample_rate);
        s
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        // 8 ms attack, 140 ms release
        self.attack_coeff = (-1.0 / (0.008 * sr)).exp();
        self.release_coeff = (-1.0 / (0.140 * sr)).exp();
    }

    fn clear(&mut self) {
        self.env = 0.0;
    }

    #[inline]
    fn process(&mut self, x_abs: f32) -> f32 {
        let c = if x_abs > self.env {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.env = x_abs + c * (self.env - x_abs);
        self.env.clamp(0.0, 2.0)
    }
}

/// Sample-rate-invariant 1-pole parameter smoother.
#[derive(Debug, Clone, Copy)]
struct OnePoleSmooth {
    current: f32,
    coeff: f32,
}

impl OnePoleSmooth {
    fn new(initial: f32, tau_ms: f32, sample_rate: f32) -> Self {
        let coeff = (-1.0 / ((tau_ms * 0.001) * sample_rate.max(8000.0))).exp();
        Self {
            current: initial,
            coeff,
        }
    }

    fn set_sample_rate(&mut self, tau_ms: f32, sample_rate: f32) {
        self.coeff = (-1.0 / ((tau_ms * 0.001) * sample_rate.max(8000.0))).exp();
    }

    #[inline]
    fn snap(&mut self, v: f32) {
        self.current = v;
    }

    #[inline]
    fn next(&mut self, target: f32) -> f32 {
        self.current = target + self.coeff * (self.current - target);
        self.current
    }
}

/// Smooth triangle wave in `[-1.0, 1.0]` from phase in `[0.0, 1.0)`.
/// Used in Through-Zero and BBD Flanger modes so sweep reversals have crisp
/// inflection points that excite the Servo Bounce spring organically.
#[inline]
fn triangle_lfo(phase: f32) -> f32 {
    let p = phase - phase.floor();
    if p < 0.25 {
        4.0 * p
    } else if p < 0.75 {
        2.0 - 4.0 * p
    } else {
        4.0 * p - 4.0
    }
}

/// Smooth sine wave in `[-1.0, 1.0]` from phase in `[0.0, 1.0)`.
#[inline]
fn sine_lfo(phase: f32) -> f32 {
    ((phase - phase.floor()) * TAU).sin()
}

/// Convert dB to linear gain.
#[inline]
fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

// ============================================================================
// SympSwirl Main Engine
// ============================================================================

/// **SYMP Swirl** — Through-Zero Tape Flanger, BBD Flanger, 2-to-24 Stage Liquid Phaser,
/// and Dual-BBD / 6-Tap Ensemble Chorus.
#[derive(Clone)]
pub struct SympSwirl {
    sample_rate: f32,
    params: [f32; SWIRL_PARAM_COUNT],

    // Parameter smoothers (click-free RT automation)
    sm_delay_ms: OnePoleSmooth,
    sm_depth: OnePoleSmooth,
    sm_feedback: OnePoleSmooth,
    sm_wet_dry: OnePoleSmooth,
    sm_out_gain: OnePoleSmooth,

    // LFO phases
    lfo_phase: f32,
    ensemble_fast_phase: f32,

    // Servo Bounce 2nd-order mass-spring filters (L/R)
    servo_l: ServoSpring,
    servo_r: ServoSpring,

    // Envelope follower
    env_follower: EnvelopeFollower,

    // Delay lines
    delay_l: HermiteDelay,
    delay_r: HermiteDelay,
    tz_ref_l: ShortRefDelay,
    tz_ref_r: ShortRefDelay,

    // Feedback & BBD tone state
    fb_state_l: f32,
    fb_state_r: f32,
    bbd_lp_l: f32,
    bbd_lp_r: f32,
    fb_sat_l: Adaa1Tanh,
    fb_sat_r: Adaa1Tanh,
    fb_dc_l: SrDcBlocker,
    fb_dc_r: SrDcBlocker,

    // Input drive saturators
    drive_sat_l: Adaa1Tanh,
    drive_sat_r: Adaa1Tanh,

    // Liquid Phaser dual banks (bank A + bank B for click-free Barberpole crossfading)
    phaser_a_l: AllpassBank,
    phaser_a_r: AllpassBank,
    phaser_b_l: AllpassBank,
    phaser_b_r: AllpassBank,
    phaser_fb_l: f32,
    phaser_fb_r: f32,

    // Wet High-Pass filters & Mid/Side bass anchor crossover
    hp_l: CytomicSvf,
    hp_r: CytomicSvf,
    ms_lp_mid: CytomicSvf,

    // Denormal guard
    denormal_flip: f32,

    // Lightweight read-only telemetry for UI / verification
    last_delay_ms_l: f32,
    last_delay_ms_r: f32,
    last_env: f32,
}

impl SympSwirl {
    /// Construct a new [`SympSwirl`] engine at `sample_rate` Hz with default parameters.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut params = [0.0_f32; SWIRL_PARAM_COUNT];
        for i in 0..SWIRL_PARAM_COUNT {
            params[i] = SWIRL_PARAM_SPECS[i].default;
        }
        Self {
            sample_rate: sr,
            params,
            sm_delay_ms: OnePoleSmooth::new(params[PARAM_MANUAL_DELAY_MS as usize], 12.0, sr),
            sm_depth: OnePoleSmooth::new(params[PARAM_DEPTH as usize], 8.0, sr),
            sm_feedback: OnePoleSmooth::new(params[PARAM_FEEDBACK as usize], 8.0, sr),
            sm_wet_dry: OnePoleSmooth::new(params[PARAM_WET_DRY as usize], 8.0, sr),
            sm_out_gain: OnePoleSmooth::new(db_to_lin(params[PARAM_OUTPUT_GAIN_DB as usize]), 8.0, sr),
            lfo_phase: 0.0,
            ensemble_fast_phase: 0.0,
            servo_l: ServoSpring::new(),
            servo_r: ServoSpring::new(),
            env_follower: EnvelopeFollower::new(sr),
            delay_l: HermiteDelay::new(),
            delay_r: HermiteDelay::new(),
            tz_ref_l: ShortRefDelay::new(),
            tz_ref_r: ShortRefDelay::new(),
            fb_state_l: 0.0,
            fb_state_r: 0.0,
            bbd_lp_l: 0.0,
            bbd_lp_r: 0.0,
            fb_sat_l: Adaa1Tanh::new(),
            fb_sat_r: Adaa1Tanh::new(),
            fb_dc_l: SrDcBlocker::new(sr, 15.0),
            fb_dc_r: SrDcBlocker::new(sr, 15.0),
            drive_sat_l: Adaa1Tanh::new(),
            drive_sat_r: Adaa1Tanh::new(),
            phaser_a_l: AllpassBank::new(),
            phaser_a_r: AllpassBank::new(),
            phaser_b_l: AllpassBank::new(),
            phaser_b_r: AllpassBank::new(),
            phaser_fb_l: 0.0,
            phaser_fb_r: 0.0,
            hp_l: CytomicSvf::new(),
            hp_r: CytomicSvf::new(),
            ms_lp_mid: CytomicSvf::new(),
            denormal_flip: 1e-20,
            last_delay_ms_l: TZ_REF_DELAY_MS,
            last_delay_ms_r: TZ_REF_DELAY_MS,
            last_env: 0.0,
        }
    }

    /// Current operating mode.
    #[inline]
    pub fn mode(&self) -> SwirlMode {
        SwirlMode::from_index(self.params[PARAM_MODE as usize].round() as usize)
    }

    /// Read the most recently computed effective modulation delay times `(left_ms, right_ms)`.
    #[inline]
    pub fn telemetry_delay_ms(&self) -> (f32, f32) {
        (self.last_delay_ms_l, self.last_delay_ms_r)
    }

    /// Read the most recently computed envelope follower level (`0.0..=2.0`).
    #[inline]
    pub fn telemetry_envelope(&self) -> f32 {
        self.last_env
    }

    #[inline]
    fn apply_bbd_lp(sample: f32, state: &mut f32, warmth: f32, delay_ms: f32, sr: f32) -> f32 {
        if warmth <= 1e-4 {
            *state = sample;
            return sample;
        }
        // Clock-tracked BBD anti-imaging lowpass: 16 kHz (clean) down to ~2.2 kHz (warm/long delay)
        let delay_factor = (delay_ms / 16.0).clamp(0.0, 1.0);
        let eff_warmth = (warmth * (0.85 + 0.25 * delay_factor)).clamp(0.0, 1.0);
        let fc = 16_000.0 * (2_200.0 / 16_000.0_f32).powf(eff_warmth);
        let a = (-TAU * fc / sr).exp().clamp(0.02, 0.99);
        let y = (1.0 - a) * sample + a * *state;
        *state = y;
        y
    }

    #[inline]
    fn process_sample_pair(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr = self.sample_rate;
        self.denormal_flip = -self.denormal_flip;

        let x_l = if in_l.is_finite() { in_l } else { 0.0 } + self.denormal_flip;
        let x_r = if in_r.is_finite() { in_r } else { 0.0 } + self.denormal_flip;

        // Read parameters
        let mode = self.mode();
        let rate_hz = self.params[PARAM_RATE_HZ as usize];
        let depth = self.sm_depth.next(self.params[PARAM_DEPTH as usize]);
        let manual_ms = self.sm_delay_ms.next(self.params[PARAM_MANUAL_DELAY_MS as usize]);
        let raw_fb = self.sm_feedback.next(self.params[PARAM_FEEDBACK as usize]);
        let neg_fb = self.params[PARAM_NEGATIVE_FB as usize] >= 0.5;
        let servo_bounce = self.params[PARAM_SERVO_BOUNCE as usize];
        let env_amt = self.params[PARAM_ENV_FOLLOW as usize];
        let reverse_sweep = self.params[PARAM_REVERSE_SWEEP as usize] >= 0.5;
        let phaser_stages = (self.params[PARAM_PHASER_STAGES as usize].round() as usize)
            .clamp(2, SWIRL_MAX_PHASER_STAGES);
        let barberpole = self.params[PARAM_BARBERPOLE as usize] >= 0.5;
        let stereo_phase_cycles = self.params[PARAM_STEREO_PHASE_DEG as usize] / 360.0;
        let bbd_warmth = self.params[PARAM_BBD_WARMTH as usize];
        let mid_side = self.params[PARAM_MID_SIDE as usize] >= 0.5;
        let hp_hz = self.params[PARAM_HIGH_PASS_HZ as usize];
        let wet_dry = self.sm_wet_dry.next(self.params[PARAM_WET_DRY as usize]);
        let drive = self.params[PARAM_DRIVE as usize];
        let out_gain = self.sm_out_gain.next(db_to_lin(self.params[PARAM_OUTPUT_GAIN_DB as usize]));

        // Envelope follower on dry input magnitude
        let peak_in = x_l.abs().max(x_r.abs());
        let env = self.env_follower.process(peak_in);
        self.last_env = env;
        let env_dir = if reverse_sweep { -1.0 } else { 1.0 };
        let env_mod = env * env_amt * env_dir;

        // Advance LFO phase
        let phase_l = self.lfo_phase;
        let phase_r = {
            let p = self.lfo_phase + stereo_phase_cycles;
            p - p.floor()
        };
        self.lfo_phase += rate_hz / sr;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= self.lfo_phase.floor();
        }

        // Secondary faster vibrato LFO for 6-Tap Lush Ensemble
        let ens_fast = self.ensemble_fast_phase;
        self.ensemble_fast_phase += (rate_hz * 5.7).clamp(1.5, 9.0) / sr;
        if self.ensemble_fast_phase >= 1.0 {
            self.ensemble_fast_phase -= self.ensemble_fast_phase.floor();
        }

        // Pre-drive saturation (bypassed cleanly at drive == 0.0 for exact TZ nulling)
        let (drv_l, drv_r) = if drive > 1e-4 {
            let pre = 1.0 + 3.0 * drive;
            let comp = 1.0 / (1.0 + 0.65 * drive);
            (
                self.drive_sat_l.process(x_l * pre) * comp,
                self.drive_sat_r.process(x_r * pre) * comp,
            )
        } else {
            (x_l, x_r)
        };

        // Optional Mid/Side Bass Anchor encoding:
        // Low Mid (< anchor_hz) stays anchored mono in the center; High Mid + Side enter the modulator.
        let mut anchored_mid_low = 0.0_f32;
        let (proc_l, proc_r) = if mid_side {
            let mid = 0.5 * (drv_l + drv_r);
            let side = 0.5 * (drv_l - drv_r);
            let anchor_fc = hp_hz.max(120.0);
            anchored_mid_low = self.ms_lp_mid.process(mid, anchor_fc, 0.7071, SvfMode::Lp12, sr);
            let mid_high = mid - anchored_mid_low;
            // Re-encode high band to stereo so even mono inputs swirl richly in stereo!
            (mid_high + side, mid_high - side)
        } else {
            (drv_l, drv_r)
        };

        // Effective feedback with sign flip when Negative FB / Invert is engaged
        let fb_sign = if neg_fb { -1.0 } else { 1.0 };
        let fb = (raw_fb * fb_sign).clamp(-0.95, 0.95);

        let (dry_l, dry_r, wet_l, wet_r) = match mode {
            SwirlMode::ThroughZeroTape => {
                // Triangle LFO excites Servo Bounce spring cleanly at reversal peaks
                let raw_mod_l = triangle_lfo(phase_l);
                let raw_mod_r = triangle_lfo(phase_r);
                let mod_l = self.servo_l.process(raw_mod_l, servo_bounce, sr);
                let mod_r = self.servo_r.process(raw_mod_r, servo_bounce, sr);

                // Dry reference fixed at 2.0 ms + shared offset
                self.tz_ref_l.push(proc_l);
                self.tz_ref_r.push(proc_r);
                let ref_delay_samps = TZ_OFFSET_SAMPLES + TZ_REF_DELAY_MS * 0.001 * sr;
                let ref_l = self.tz_ref_l.read_hermite(ref_delay_samps);
                let ref_r = self.tz_ref_r.read_hermite(ref_delay_samps);

                // Wet delay sweeps 0.0..4.0 ms right through 2.0 ms!
                let center_ms = manual_ms.clamp(0.1, 4.0);
                let d_ms_l = (center_ms + (mod_l * depth + env_mod) * 2.0).clamp(0.0, 4.0);
                let d_ms_r = (center_ms + (mod_r * depth + env_mod) * 2.0).clamp(0.0, 4.0);
                self.last_delay_ms_l = d_ms_l;
                self.last_delay_ms_r = d_ms_r;

                // Tape feedback path
                let fb_in_l = if raw_fb.abs() > 1e-4 {
                    let sat = self.fb_sat_l.process(self.fb_state_l * (1.0 + 0.8 * bbd_warmth));
                    self.fb_dc_l.process(sat) * fb
                } else {
                    0.0
                };
                let fb_in_r = if raw_fb.abs() > 1e-4 {
                    let sat = self.fb_sat_r.process(self.fb_state_r * (1.0 + 0.8 * bbd_warmth));
                    self.fb_dc_r.process(sat) * fb
                } else {
                    0.0
                };

                self.delay_l.push(proc_l + fb_in_l);
                self.delay_r.push(proc_r + fb_in_r);

                let tap_l = self.delay_l.read_hermite(TZ_OFFSET_SAMPLES + d_ms_l * 0.001 * sr);
                let tap_r = self.delay_r.read_hermite(TZ_OFFSET_SAMPLES + d_ms_r * 0.001 * sr);

                let toned_l = Self::apply_bbd_lp(tap_l, &mut self.bbd_lp_l, bbd_warmth, d_ms_l, sr);
                let toned_r = Self::apply_bbd_lp(tap_r, &mut self.bbd_lp_r, bbd_warmth, d_ms_r, sr);
                self.fb_state_l = toned_l;
                self.fb_state_r = toned_r;

                // Phase-invert wet tap when Negative FB / Invert is engaged for total 0 ms null
                let wet_pol = if neg_fb { -1.0 } else { 1.0 };
                (ref_l, ref_r, toned_l * wet_pol, toned_r * wet_pol)
            }

            SwirlMode::BbdFlanger => {
                let raw_mod_l = triangle_lfo(phase_l);
                let raw_mod_r = triangle_lfo(phase_r);
                let mod_l = self.servo_l.process(raw_mod_l, servo_bounce, sr);
                let mod_r = self.servo_r.process(raw_mod_r, servo_bounce, sr);

                // Sweep around manual delay with reverse-capable envelope follower
                let sweep_span_ms = (manual_ms * 0.85).clamp(0.4, 12.0);
                let env_span_ms = (manual_ms * 0.75).clamp(0.5, 10.0);
                let d_ms_l = (manual_ms + mod_l * depth * sweep_span_ms + env_mod * env_span_ms)
                    .clamp(0.15, 20.0);
                let d_ms_r = (manual_ms + mod_r * depth * sweep_span_ms + env_mod * env_span_ms)
                    .clamp(0.15, 20.0);
                self.last_delay_ms_l = d_ms_l;
                self.last_delay_ms_r = d_ms_r;

                // Warm BBD ADAA1 tanh feedback saturation + DC block
                let sat_drive = 1.0 + 1.4 * bbd_warmth + 0.8 * drive;
                let fb_in_l = self.fb_dc_l.process(self.fb_sat_l.process(self.fb_state_l * sat_drive))
                    * (fb / (1.0 + 0.35 * bbd_warmth));
                let fb_in_r = self.fb_dc_r.process(self.fb_sat_r.process(self.fb_state_r * sat_drive))
                    * (fb / (1.0 + 0.35 * bbd_warmth));

                self.delay_l.push(proc_l + fb_in_l);
                self.delay_r.push(proc_r + fb_in_r);

                let tap_l = self.delay_l.read_hermite(1.0 + d_ms_l * 0.001 * sr);
                let tap_r = self.delay_r.read_hermite(1.0 + d_ms_r * 0.001 * sr);

                let toned_l = Self::apply_bbd_lp(tap_l, &mut self.bbd_lp_l, bbd_warmth, d_ms_l, sr);
                let toned_r = Self::apply_bbd_lp(tap_r, &mut self.bbd_lp_r, bbd_warmth, d_ms_r, sr);
                self.fb_state_l = toned_l;
                self.fb_state_r = toned_r;

                (proc_l, proc_r, toned_l, toned_r)
            }

            SwirlMode::LiquidPhaser => {
                // Map manual_delay_ms (0.1..20 ms) to base center frequency (180..3200 Hz)
                let norm_manual = ((manual_ms - 0.1) / 19.9).clamp(0.0, 1.0);
                let base_fc = 200.0 * (3000.0 / 200.0_f32).powf(norm_manual);

                // Resonant feedback (soft-limited via Adaa1Tanh + DC block)
                let ph_fb_gain = (fb * 0.85).clamp(-0.88, 0.88);
                let fb_in_l = self.fb_dc_l.process(self.fb_sat_l.process(self.phaser_fb_l)) * ph_fb_gain;
                let fb_in_r = self.fb_dc_r.process(self.fb_sat_r.process(self.phaser_fb_r)) * ph_fb_gain;

                let (wet_ph_l, wet_ph_r) = if barberpole {
                    // Dual-bank Hann-crossfaded sawtooth infinite rise (or fall if Reverse Sweep)
                    let p_a_l = if reverse_sweep { 1.0 - phase_l } else { phase_l };
                    let p_a_r = if reverse_sweep { 1.0 - phase_r } else { phase_r };
                    let p_b_l = (p_a_l + 0.5) - (p_a_l + 0.5).floor();
                    let p_b_r = (p_a_r + 0.5) - (p_a_r + 0.5).floor();

                    let oct_span = 1.5 + 3.5 * depth;
                    let f_min = (base_fc * 0.25).clamp(60.0, 1200.0);

                    let fc_a_l = (f_min * 2.0_f32.powf((p_a_l + env_mod * 0.5).clamp(0.0, 1.5) * oct_span))
                        .clamp(60.0, sr * 0.40);
                    let fc_b_l = (f_min * 2.0_f32.powf((p_b_l + env_mod * 0.5).clamp(0.0, 1.5) * oct_span))
                        .clamp(60.0, sr * 0.40);
                    let fc_a_r = (f_min * 2.0_f32.powf((p_a_r + env_mod * 0.5).clamp(0.0, 1.5) * oct_span))
                        .clamp(60.0, sr * 0.40);
                    let fc_b_r = (f_min * 2.0_f32.powf((p_b_r + env_mod * 0.5).clamp(0.0, 1.5) * oct_span))
                        .clamp(60.0, sr * 0.40);

                    // sin^2(pi*p) + sin^2(pi*(p+0.5)) == 1.0 (constant power / click-free wrap)
                    let wa_l = (PI * p_a_l).sin();
                    let wa_l = wa_l * wa_l;
                    let wb_l = 1.0 - wa_l;

                    let wa_r = (PI * p_a_r).sin();
                    let wa_r = wa_r * wa_r;
                    let wb_r = 1.0 - wa_r;

                    let out_a_l = self.phaser_a_l.process(proc_l + fb_in_l, fc_a_l, phaser_stages, sr);
                    let out_b_l = self.phaser_b_l.process(proc_l + fb_in_l, fc_b_l, phaser_stages, sr);
                    let out_a_r = self.phaser_a_r.process(proc_r + fb_in_r, fc_a_r, phaser_stages, sr);
                    let out_b_r = self.phaser_b_r.process(proc_r + fb_in_r, fc_b_r, phaser_stages, sr);

                    self.last_delay_ms_l = 1000.0 / fc_a_l;
                    self.last_delay_ms_r = 1000.0 / fc_a_r;

                    (wa_l * out_a_l + wb_l * out_b_l, wa_r * out_a_r + wb_r * out_b_r)
                } else {
                    let raw_mod_l = sine_lfo(phase_l);
                    let raw_mod_r = sine_lfo(phase_r);
                    let mod_l = self.servo_l.process(raw_mod_l, servo_bounce, sr);
                    let mod_r = self.servo_r.process(raw_mod_r, servo_bounce, sr);

                    let oct_l = (mod_l * depth * 2.4 + env_mod * 2.0).clamp(-3.2, 3.2);
                    let oct_r = (mod_r * depth * 2.4 + env_mod * 2.0).clamp(-3.2, 3.2);
                    let fc_l = (base_fc * 2.0_f32.powf(oct_l)).clamp(50.0, sr * 0.40);
                    let fc_r = (base_fc * 2.0_f32.powf(oct_r)).clamp(50.0, sr * 0.40);

                    self.last_delay_ms_l = 1000.0 / fc_l;
                    self.last_delay_ms_r = 1000.0 / fc_r;

                    let out_l = self.phaser_a_l.process(proc_l + fb_in_l, fc_l, phaser_stages, sr);
                    let out_r = self.phaser_a_r.process(proc_r + fb_in_r, fc_r, phaser_stages, sr);
                    (out_l, out_r)
                };

                let toned_l = Self::apply_bbd_lp(wet_ph_l, &mut self.bbd_lp_l, bbd_warmth * 0.7, 2.0, sr);
                let toned_r = Self::apply_bbd_lp(wet_ph_r, &mut self.bbd_lp_r, bbd_warmth * 0.7, 2.0, sr);
                self.phaser_fb_l = toned_l;
                self.phaser_fb_r = toned_r;

                (proc_l, proc_r, toned_l, toned_r)
            }

            SwirlMode::BbdChorusEnsemble => {
                // Gentle cross-feedback for chorus shimmer
                let ch_fb = (fb * 0.45).clamp(-0.55, 0.55);
                let fb_in_l = self.fb_dc_l.process(self.fb_sat_l.process(self.fb_state_r)) * ch_fb;
                let fb_in_r = self.fb_dc_r.process(self.fb_sat_r.process(self.fb_state_l)) * ch_fb;

                self.delay_l.push(proc_l + fb_in_l);
                self.delay_r.push(proc_r + fb_in_r);

                let base_ms = manual_ms.clamp(3.0, 20.0);
                let env_shift = env_mod * 2.5;

                let (raw_wet_l, raw_wet_r) = if phaser_stages >= 6 {
                    // 6-Tap Lush Ensemble: 3 taps per channel with 120°-spaced dual-rate LFOs
                    let slow_depth = depth * 3.2;
                    let fast_depth = depth * 0.48;
                    let mut sum_l = 0.0_f32;
                    let mut sum_r = 0.0_f32;

                    const TAP_OFFSETS_L: [f32; 3] = [0.0, 2.7, 5.9];
                    const TAP_OFFSETS_R: [f32; 3] = [1.3, 4.1, 7.2];

                    for k in 0..3 {
                        let ph_off = k as f32 / 3.0;
                        let ml = sine_lfo(phase_l + ph_off) * slow_depth
                            + sine_lfo(ens_fast + ph_off) * fast_depth;
                        let mr = sine_lfo(phase_r + ph_off) * slow_depth
                            + sine_lfo(ens_fast + ph_off + 0.17) * fast_depth;

                        let dl = (base_ms + TAP_OFFSETS_L[k] + ml + env_shift).clamp(1.0, 36.0);
                        let dr = (base_ms + TAP_OFFSETS_R[k] + mr + env_shift).clamp(1.0, 36.0);
                        if k == 0 {
                            self.last_delay_ms_l = dl;
                            self.last_delay_ms_r = dr;
                        }
                        sum_l += self.delay_l.read_hermite(1.0 + dl * 0.001 * sr);
                        sum_r += self.delay_r.read_hermite(1.0 + dr * 0.001 * sr);
                    }
                    (sum_l * (1.0 / 3.0), sum_r * (1.0 / 3.0))
                } else {
                    // Classic 80s Dual-BBD Stereo Chorus (2 taps)
                    let raw_mod_l = triangle_lfo(phase_l);
                    let raw_mod_r = triangle_lfo(phase_r);
                    let mod_l = self.servo_l.process(raw_mod_l, servo_bounce, sr);
                    let mod_r = self.servo_r.process(raw_mod_r, servo_bounce, sr);

                    let d_ms_l = (base_ms + mod_l * depth * 3.8 + env_shift).clamp(1.0, 30.0);
                    let d_ms_r = (base_ms + mod_r * depth * 3.8 + env_shift).clamp(1.0, 30.0);
                    self.last_delay_ms_l = d_ms_l;
                    self.last_delay_ms_r = d_ms_r;

                    let tl = self.delay_l.read_hermite(1.0 + d_ms_l * 0.001 * sr);
                    let tr = self.delay_r.read_hermite(1.0 + d_ms_r * 0.001 * sr);
                    (tl, tr)
                };

                let toned_l = Self::apply_bbd_lp(raw_wet_l, &mut self.bbd_lp_l, bbd_warmth, base_ms, sr);
                let toned_r = Self::apply_bbd_lp(raw_wet_r, &mut self.bbd_lp_r, bbd_warmth, base_ms, sr);
                self.fb_state_l = toned_l;
                self.fb_state_r = toned_r;

                (proc_l, proc_r, toned_l, toned_r)
            }
        };

        // Optional High-Pass on wet path (bypassed cleanly at <= 20.5 Hz for pure TZ phase alignment)
        let (hp_wet_l, hp_wet_r) = if hp_hz > 20.5 {
            (
                self.hp_l.process(wet_l, hp_hz, 0.7071, SvfMode::Hp12, sr),
                self.hp_r.process(wet_r, hp_hz, 0.7071, SvfMode::Hp12, sr),
            )
        } else {
            (wet_l, wet_r)
        };

        // Wet/Dry blend + re-inject anchored low-mid when Mid/Side Mode is active
        let dry_g = 1.0 - wet_dry;
        let wet_g = wet_dry;
        let mix_l = dry_g * dry_l + wet_g * hp_wet_l + anchored_mid_low;
        let mix_r = dry_g * dry_r + wet_g * hp_wet_r + anchored_mid_low;

        // Output gain + soft safety limiter (guarantees |out| <= 1.0 and finite)
        (soft_limit(mix_l * out_gain), soft_limit(mix_r * out_gain))
    }
}

impl SympEffect for SympSwirl {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.swirl"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Swirl"
    }

    fn category(&self) -> &'static str {
        "Modulation"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &SWIRL_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < SWIRL_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < SWIRL_PARAM_COUNT {
            let v = if value.is_finite() {
                SWIRL_PARAM_SPECS[idx].clamp(value)
            } else {
                SWIRL_PARAM_SPECS[idx].default
            };
            self.params[idx] = v;
        }
    }

    fn preset_count(&self) -> usize {
        SWIRL_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(SWIRL_PRESET_COUNT - 1);
        let p = &SWIRL_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: p.author,
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(SWIRL_PRESET_COUNT - 1);
        let p = &SWIRL_PRESETS[idx];
        self.set_param(PARAM_MODE, p.mode.as_f32());
        self.set_param(PARAM_RATE_HZ, p.rate_hz);
        self.set_param(PARAM_DEPTH, p.depth);
        self.set_param(PARAM_MANUAL_DELAY_MS, p.manual_delay_ms);
        self.set_param(PARAM_FEEDBACK, p.feedback);
        self.set_param(PARAM_NEGATIVE_FB, if p.negative_fb { 1.0 } else { 0.0 });
        self.set_param(PARAM_SERVO_BOUNCE, p.servo_bounce);
        self.set_param(PARAM_ENV_FOLLOW, p.env_follow);
        self.set_param(PARAM_REVERSE_SWEEP, if p.reverse_sweep { 1.0 } else { 0.0 });
        self.set_param(PARAM_PHASER_STAGES, p.phaser_stages as f32);
        self.set_param(PARAM_BARBERPOLE, if p.barberpole { 1.0 } else { 0.0 });
        self.set_param(PARAM_STEREO_PHASE_DEG, p.stereo_phase_deg);
        self.set_param(PARAM_BBD_WARMTH, p.bbd_warmth);
        self.set_param(PARAM_MID_SIDE, if p.mid_side { 1.0 } else { 0.0 });
        self.set_param(PARAM_HIGH_PASS_HZ, p.high_pass_hz);
        self.set_param(PARAM_WET_DRY, p.wet_dry);
        self.set_param(PARAM_DRIVE, p.drive);
        self.set_param(PARAM_OUTPUT_GAIN_DB, p.output_gain_db);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8000.0);
        self.sample_rate = sr;
        self.sm_delay_ms.set_sample_rate(12.0, sr);
        self.sm_depth.set_sample_rate(8.0, sr);
        self.sm_feedback.set_sample_rate(8.0, sr);
        self.sm_wet_dry.set_sample_rate(8.0, sr);
        self.sm_out_gain.set_sample_rate(8.0, sr);
        self.env_follower.set_sample_rate(sr);
        self.fb_dc_l.set_sample_rate(sr, 15.0);
        self.fb_dc_r.set_sample_rate(sr, 15.0);
    }

    fn reset(&mut self) {
        self.lfo_phase = 0.0;
        self.ensemble_fast_phase = 0.0;
        self.servo_l.clear();
        self.servo_r.clear();
        self.env_follower.clear();
        self.delay_l.clear();
        self.delay_r.clear();
        self.tz_ref_l.clear();
        self.tz_ref_r.clear();
        self.fb_state_l = 0.0;
        self.fb_state_r = 0.0;
        self.bbd_lp_l = 0.0;
        self.bbd_lp_r = 0.0;
        self.fb_sat_l.clear();
        self.fb_sat_r.clear();
        self.fb_dc_l.clear();
        self.fb_dc_r.clear();
        self.drive_sat_l.clear();
        self.drive_sat_r.clear();
        self.phaser_a_l.clear();
        self.phaser_a_r.clear();
        self.phaser_b_l.clear();
        self.phaser_b_r.clear();
        self.phaser_fb_l = 0.0;
        self.phaser_fb_r = 0.0;
        self.hp_l.clear();
        self.hp_r.clear();
        self.ms_lp_mid.clear();
        self.denormal_flip = 1e-20;
        self.last_delay_ms_l = TZ_REF_DELAY_MS;
        self.last_delay_ms_r = TZ_REF_DELAY_MS;
        self.last_env = 0.0;

        // Snap smoothers to current parameter targets for deterministic replay
        self.sm_delay_ms.snap(self.params[PARAM_MANUAL_DELAY_MS as usize]);
        self.sm_depth.snap(self.params[PARAM_DEPTH as usize]);
        self.sm_feedback.snap(self.params[PARAM_FEEDBACK as usize]);
        self.sm_wet_dry.snap(self.params[PARAM_WET_DRY as usize]);
        self.sm_out_gain.snap(db_to_lin(self.params[PARAM_OUTPUT_GAIN_DB as usize]));
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let len = l.len().min(r.len());
        for i in 0..len {
            let (out_l, out_r) = self.process_sample_pair(l[i], r[i]);
            l[i] = out_l;
            r[i] = out_r;
        }
    }
}

// ============================================================================
// Verification Test Suite
// ============================================================================

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{string::String, vec::Vec, vec};
    use super::*;

    fn generate_test_signal(len: usize, sr: f32) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0_f32; len];
        let mut r = vec![0.0_f32; len];
        for i in 0..len {
            let t = i as f32 / sr;
            // Rich harmonic chord signal (220 Hz + 330 Hz + 550 Hz + 880 Hz)
            let s_l = 0.28 * (TAU * 220.0 * t).sin()
                + 0.20 * (TAU * 330.0 * t).sin()
                + 0.16 * (TAU * 550.0 * t).sin()
                + 0.12 * (TAU * 880.0 * t).sin();
            let s_r = 0.28 * (TAU * 220.0 * t + 0.15).sin()
                + 0.20 * (TAU * 331.0 * t).sin()
                + 0.16 * (TAU * 550.0 * t + 0.30).sin()
                + 0.12 * (TAU * 880.0 * t).sin();
            l[i] = s_l;
            r[i] = s_r;
        }
        (l, r)
    }

    #[test]
    fn param_round_trip_all_18() {
        let mut fx = SympSwirl::new(48_000.0);
        assert_eq!(fx.effect_id(), "org.symp.fx.swirl");
        assert_eq!(fx.display_name(), "SYMP Swirl");
        assert_eq!(fx.category(), "Modulation");
        assert_eq!(fx.param_specs().len(), 18);
        assert_eq!(fx.preset_count(), 12);

        for spec in fx.param_specs() {
            // Test min, max, mid, and out-of-range clamping
            fx.set_param(spec.id, spec.min - 100.0);
            assert!((fx.get_param(spec.id) - spec.min).abs() < 1e-5, "min failed for {}", spec.name);

            fx.set_param(spec.id, spec.max + 100.0);
            assert!((fx.get_param(spec.id) - spec.max).abs() < 1e-5, "max failed for {}", spec.name);

            let mid = spec.clamp(0.5 * (spec.min + spec.max));
            fx.set_param(spec.id, mid);
            assert!((fx.get_param(spec.id) - mid).abs() < 1e-5, "mid failed for {}", spec.name);
        }
    }

    #[test]
    fn all_12_presets_finite_bounded_audible_48k_and_96k() {
        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            let block_len = (sr * 0.25) as usize; // 250 ms
            let mut fx = SympSwirl::new(sr);

            for idx in 0..fx.preset_count() {
                let meta = fx.preset_meta(idx);
                fx.load_preset(idx);
                fx.reset();

                let (mut l, mut r) = generate_test_signal(block_len, sr);
                fx.process_stereo(&mut l, &mut r);

                let mut peak = 0.0_f32;
                let mut energy_l = 0.0_f32;
                let mut energy_r = 0.0_f32;
                for i in 0..block_len {
                    assert!(
                        l[i].is_finite() && r[i].is_finite(),
                        "Non-finite output in preset '{}' @ {} Hz",
                        meta.name,
                        sr
                    );
                    peak = peak.max(l[i].abs()).max(r[i].abs());
                    energy_l += l[i] * l[i];
                    energy_r += r[i] * r[i];
                }
                let rms_l = (energy_l / block_len as f32).sqrt();
                let rms_r = (energy_r / block_len as f32).sqrt();

                assert!(
                    peak <= 1.0 + 1e-6,
                    "Peak {} > 1.0 in preset '{}' @ {} Hz",
                    peak,
                    meta.name,
                    sr
                );
                assert!(
                    rms_l > 0.02 && rms_r > 0.02,
                    "Inaudible output (rms_l={}, rms_r={}) in preset '{}' @ {} Hz",
                    rms_l,
                    rms_r,
                    meta.name,
                    sr
                );
            }
        }
    }

    #[test]
    fn through_zero_comb_cancellation_at_2ms() {
        let sr = 48_000.0_f32;
        let len = 4096;

        let configure = |fx: &mut SympSwirl, manual_ms: f32| {
            fx.set_param(PARAM_MODE, SwirlMode::ThroughZeroTape.as_f32());
            fx.set_param(PARAM_RATE_HZ, 0.02);
            fx.set_param(PARAM_DEPTH, 0.0);
            fx.set_param(PARAM_MANUAL_DELAY_MS, manual_ms);
            fx.set_param(PARAM_FEEDBACK, 0.0);
            fx.set_param(PARAM_NEGATIVE_FB, 1.0);
            fx.set_param(PARAM_SERVO_BOUNCE, 0.0);
            fx.set_param(PARAM_ENV_FOLLOW, 0.0);
            fx.set_param(PARAM_BBD_WARMTH, 0.0);
            fx.set_param(PARAM_MID_SIDE, 0.0);
            fx.set_param(PARAM_HIGH_PASS_HZ, 20.0);
            fx.set_param(PARAM_WET_DRY, 0.5);
            fx.set_param(PARAM_DRIVE, 0.0);
            fx.set_param(PARAM_OUTPUT_GAIN_DB, 0.0);
            fx.reset();
        };

        let mut fx_null = SympSwirl::new(sr);
        configure(&mut fx_null, 2.0);
        let (mut l_null, mut r_null) = generate_test_signal(len, sr);
        fx_null.process_stereo(&mut l_null, &mut r_null);

        let mut fx_offset = SympSwirl::new(sr);
        configure(&mut fx_offset, 2.6);
        let (mut l_off, mut r_off) = generate_test_signal(len, sr);
        fx_offset.process_stereo(&mut l_off, &mut r_off);

        // Measure steady-state RMS after initial 2 ms delay fill (skip first 512 samples)
        let rms = |buf: &[f32]| -> f32 {
            let slice = &buf[512..];
            (slice.iter().map(|&v| v * v).sum::<f32>() / slice.len() as f32).sqrt()
        };
        let rms_at_zero = rms(&l_null);
        let rms_away = rms(&l_off);

        assert!(
            rms_away > 0.15,
            "Expected strong signal away from zero crossing, got {}",
            rms_away
        );
        assert!(
            rms_at_zero < rms_away * 0.02,
            "Expected deep Through-Zero comb cancellation at delay == 2.0 ms: rms_at_zero={}, rms_away={}",
            rms_at_zero,
            rms_away
        );
    }

    #[test]
    fn reverse_sweep_flips_envelope_direction() {
        let sr = 48_000.0_f32;
        let len = 2048;

        let run_case = |reverse: bool| -> (f32, Vec<f32>) {
            let mut fx = SympSwirl::new(sr);
            fx.set_param(PARAM_MODE, SwirlMode::BbdFlanger.as_f32());
            fx.set_param(PARAM_RATE_HZ, 0.02);
            fx.set_param(PARAM_DEPTH, 0.0);
            fx.set_param(PARAM_MANUAL_DELAY_MS, 6.0);
            fx.set_param(PARAM_FEEDBACK, 0.5);
            fx.set_param(PARAM_SERVO_BOUNCE, 0.0);
            fx.set_param(PARAM_ENV_FOLLOW, 1.0);
            fx.set_param(PARAM_REVERSE_SWEEP, if reverse { 1.0 } else { 0.0 });
            fx.set_param(PARAM_WET_DRY, 0.5);
            fx.reset();

            let (mut l, mut r) = generate_test_signal(len, sr);
            fx.process_stereo(&mut l, &mut r);
            (fx.telemetry_delay_ms().0, l)
        };

        let (delay_fwd, out_fwd) = run_case(false);
        let (delay_rev, out_rev) = run_case(true);

        assert!(
            delay_fwd > 6.5,
            "Forward envelope sweep should push delay above 6.0 ms, got {}",
            delay_fwd
        );
        assert!(
            delay_rev < 5.5,
            "Reverse envelope sweep should pull delay below 6.0 ms, got {}",
            delay_rev
        );

        let diff: f32 = out_fwd
            .iter()
            .zip(out_rev.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1.0, "Reverse sweep should audibly alter output, diff={}", diff);
    }

    #[test]
    fn bit_determinism_across_replays_and_reset() {
        let sr = 48_000.0_f32;
        let len = 2048;

        for preset_idx in [0usize, 1, 2, 6, 8] {
            let mut fx1 = SympSwirl::new(sr);
            fx1.load_preset(preset_idx);
            fx1.reset();

            let (mut l1, mut r1) = generate_test_signal(len, sr);
            fx1.process_stereo(&mut l1, &mut r1);

            // Reset the same instance and replay
            fx1.reset();
            let (mut l2, mut r2) = generate_test_signal(len, sr);
            fx1.process_stereo(&mut l2, &mut r2);

            // Fresh instance replay
            let mut fx2 = SympSwirl::new(sr);
            fx2.load_preset(preset_idx);
            fx2.reset();
            let (mut l3, mut r3) = generate_test_signal(len, sr);
            fx2.process_stereo(&mut l3, &mut r3);

            for i in 0..len {
                assert_eq!(
                    l1[i].to_bits(),
                    l2[i].to_bits(),
                    "Reset mismatch L at sample {} preset {}",
                    i,
                    preset_idx
                );
                assert_eq!(
                    r1[i].to_bits(),
                    r2[i].to_bits(),
                    "Reset mismatch R at sample {} preset {}",
                    i,
                    preset_idx
                );
                assert_eq!(
                    l1[i].to_bits(),
                    l3[i].to_bits(),
                    "Fresh instance mismatch L at sample {} preset {}",
                    i,
                    preset_idx
                );
                assert_eq!(
                    r1[i].to_bits(),
                    r3[i].to_bits(),
                    "Fresh instance mismatch R at sample {} preset {}",
                    i,
                    preset_idx
                );
            }
        }
    }

    #[test]
    fn zero_forbidden_trademarks() {
        let forbidden = [
            "arturia",
            "bl-20",
            "eventide",
            "a/da",
            "soundtoys",
            "phasemistress",
            "valhalla",
            "roland",
            "juno",
            "talking heads",
            "waves",
            "softube",
            "blue cat",
        ];

        let fx = SympSwirl::new(48_000.0);
        let mut texts: Vec<String> = vec![
            fx.effect_id().to_lowercase(),
            fx.display_name().to_lowercase(),
            fx.category().to_lowercase(),
        ];
        for s in fx.param_specs() {
            texts.push(s.name.to_lowercase());
            texts.push(s.group.to_lowercase());
        }
        for i in 0..fx.preset_count() {
            let m = fx.preset_meta(i);
            texts.push(m.name.to_lowercase());
            texts.push(m.category.to_lowercase());
            texts.push(m.author.to_lowercase());
        }

        for text in &texts {
            for term in &forbidden {
                assert!(
                    !text.contains(term),
                    "Forbidden trademark '{}' found in '{}'",
                    term,
                    text
                );
            }
        }
    }
}
