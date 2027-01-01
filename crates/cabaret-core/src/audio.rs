//! Surround broadcast audio mixer, 12 built-in DSP filters, cross-channel sidechain ducking,
//! 4x oversampled True-Peak, and EBU R128 LUFS loudness metering.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI as PI64;

use crate::math::{absf, cos, cosf, db_to_linear, exp, linear_to_db, log10, powf, sin, sinf, sqrt};

/// Maximum number of built-in audio filters per mixer strip.
pub const MAX_AUDIO_FILTERS_PER_STRIP: usize = 16;

/// Minimum allowed audio sync offset in milliseconds.
pub const MIN_SYNC_OFFSET_MS: f32 = -1000.0;

/// Maximum allowed audio sync offset in milliseconds.
pub const MAX_SYNC_OFFSET_MS: f32 = 2000.0;

/// Unique identifier for an audio mixer strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StripId(pub u64);

/// Errors emitted by audio strip and mixer operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioError {
    TooManyFilters,
    IndexOutOfBounds,
    StripNotFound(StripId),
    InvalidSampleRate,
    ChannelCountMismatch { expected: usize, actual: usize },
}

/// Supported surround and stereo channel layouts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ChannelLayout {
    Mono,
    #[default]
    Stereo,
    Surround5_1,
    Surround7_1,
}

/// Flushes IEEE-754 `f32` subnormals (denormals), `NaN`, and `±Inf` to `0.0` in 2 integer ops,
/// leaving all finite normal values bit-for-bit untouched.
#[inline]
fn sanitize_sample(x: f32) -> f32 {
    let exp = x.to_bits() & 0x7F80_0000;
    if exp == 0 || exp == 0x7F80_0000 {
        0.0
    } else {
        x
    }
}

/// Flushes IEEE-754 `f64` subnormals (denormals), `NaN`, and `±Inf` to `0.0`.
#[inline]
fn sanitize_f64(x: f64) -> f64 {
    let exp = x.to_bits() & 0x7FF0_0000_0000_0000;
    if exp == 0 || exp == 0x7FF0_0000_0000_0000 {
        0.0
    } else {
        x
    }
}

#[inline]
fn safe_db_to_linear(db: f32) -> f32 {
    if db.is_nan() {
        1.0
    } else {
        db_to_linear(db.clamp(-240.0, 120.0))
    }
}

#[inline]
fn safe_clamp_f32(v: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if v.is_nan() {
        default
    } else {
        v.clamp(lo, hi)
    }
}

/// Fast pure-Rust `log2(x)` for positive finite normal `f32` (`< 2e-7` absolute error).
#[inline]
fn fast_log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut exp = ((bits >> 23) as i32) - 127;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m > core::f32::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    const TWO_LOG2_E: f32 = 2.0 * core::f32::consts::LOG2_E;
    let poly = 1.0 + u2 * (0.333_333_34 + u2 * (0.2 + u2 * 0.142_857_15));
    (exp as f32) + (TWO_LOG2_E * u) * poly
}

/// Fast pure-Rust `2^x` for `x` in `[-125, 125]` (`< 2e-7` relative error).
#[inline]
fn fast_exp2_f32(x: f32) -> f32 {
    let x = x.clamp(-125.0, 125.0);
    let k = ((x + 126.5) as i32) - 126;
    let f = x - k as f32;
    const C1: f32 = 0.693_147_2;
    const C2: f32 = 0.240_226_5;
    const C3: f32 = 0.055_504_11;
    const C4: f32 = 0.009_618_129;
    const C5: f32 = 0.001_333_355_8;
    const C6: f32 = 0.000_154_035_3;
    let p = 1.0 + f * (C1 + f * (C2 + f * (C3 + f * (C4 + f * (C5 + f * C6)))));
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    scale * p
}

/// Fast `base^exp` for positive finite normal `base` and finite `exp` (`< 1e-6` relative error).
#[inline]
fn fast_powf_pos(base: f32, exp: f32) -> f32 {
    fast_exp2_f32(exp * fast_log2_f32(base))
}

impl ChannelLayout {
    pub const fn channels(self) -> usize {
        match self {
            Self::Mono => 1,
            Self::Stereo => 2,
            Self::Surround5_1 => 6,
            Self::Surround7_1 => 8,
        }
    }

    /// ITU-R BS.775 downmix matrix from this layout to Stereo `[L, R]`.
    pub fn downmix_to_stereo(self, frame: &[f32], lfe_gain: f32) -> [f32; 2] {
        const INV_SQRT2: f32 = core::f32::consts::FRAC_1_SQRT_2;
        let lfe_g = if lfe_gain.is_finite() { lfe_gain } else { 0.0 };
        match self {
            Self::Mono => {
                let m = sanitize_sample(frame.first().copied().unwrap_or(0.0)) * INV_SQRT2;
                [m, m]
            }
            Self::Stereo => [
                sanitize_sample(frame.first().copied().unwrap_or(0.0)),
                sanitize_sample(frame.get(1).copied().unwrap_or(0.0)),
            ],
            Self::Surround5_1 => {
                // Layout: [L, R, C, LFE, Ls, Rs]
                let l = sanitize_sample(frame.first().copied().unwrap_or(0.0));
                let r = sanitize_sample(frame.get(1).copied().unwrap_or(0.0));
                let c = sanitize_sample(frame.get(2).copied().unwrap_or(0.0)) * INV_SQRT2;
                let lfe = sanitize_sample(frame.get(3).copied().unwrap_or(0.0)) * lfe_g;
                let ls = sanitize_sample(frame.get(4).copied().unwrap_or(0.0)) * INV_SQRT2;
                let rs = sanitize_sample(frame.get(5).copied().unwrap_or(0.0)) * INV_SQRT2;
                [l + c + ls + lfe, r + c + rs + lfe]
            }
            Self::Surround7_1 => {
                // Layout: [L, R, C, LFE, Ls, Rs, Lrs, Rrs]
                let l = sanitize_sample(frame.first().copied().unwrap_or(0.0));
                let r = sanitize_sample(frame.get(1).copied().unwrap_or(0.0));
                let c = sanitize_sample(frame.get(2).copied().unwrap_or(0.0)) * INV_SQRT2;
                let lfe = sanitize_sample(frame.get(3).copied().unwrap_or(0.0)) * lfe_g;
                let ls = sanitize_sample(frame.get(4).copied().unwrap_or(0.0)) * INV_SQRT2;
                let rs = sanitize_sample(frame.get(5).copied().unwrap_or(0.0)) * INV_SQRT2;
                let lrs = sanitize_sample(frame.get(6).copied().unwrap_or(0.0)) * 0.5;
                let rrs = sanitize_sample(frame.get(7).copied().unwrap_or(0.0)) * 0.5;
                [l + c + ls + lrs + lfe, r + c + rs + rrs + lfe]
            }
        }
    }
}

/// Monitor bus routing mode for an audio strip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MonitorMode {
    #[default]
    MonitorOff,
    MonitorOnly,
    MonitorAndOutput,
}

/// Expander dynamics preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExpanderPreset {
    #[default]
    Expander,
    Gate,
}

/// External out-of-domain plugin format hosted via `moanplug`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MoanPlugFormat {
    #[default]
    Clap,
    Vst3,
    Lv2,
}

/// Reference to an external CLAP / VST3 / LV2 plugin running out-of-domain in `moanplug`.
#[derive(Clone, Debug, PartialEq)]
pub struct MoanPlugSlot {
    pub slot_id: u64,
    pub plugin_id: String,
    pub format: MoanPlugFormat,
    pub bypass: bool,
    pub params: Vec<(String, f32)>,
}

/// All 12 built-in broadcast DSP audio filters.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioFilter {
    /// (1) Linear gain trim in dB.
    Gain { gain_db: f32 },
    /// (2) Hysteresis open/close noise gate.
    NoiseGate {
        open_threshold_db: f32,
        close_threshold_db: f32,
        attack_ms: f32,
        hold_ms: f32,
        release_ms: f32,
    },
    /// (3) Multi-band adaptive voice noise suppressor.
    VoiceDenoise { strength: f32, floor_db: f32 },
    /// (4) FFT-based spectral noise magnitude suppressor.
    SpectralSuppress {
        threshold_db: f32,
        reduction_db: f32,
    },
    /// (5) Dynamics compressor with optional cross-channel sidechain ducking key bus.
    Compressor {
        ratio: f32,
        threshold_db: f32,
        attack_ms: f32,
        release_ms: f32,
        output_gain_db: f32,
        sidechain_source: Option<StripId>,
    },
    /// (6) Peak brickwall limiter.
    Limiter { threshold_db: f32, release_ms: f32 },
    /// (7) Downward expander.
    Expander {
        ratio: f32,
        threshold_db: f32,
        attack_ms: f32,
        release_ms: f32,
        output_gain_db: f32,
        preset: ExpanderPreset,
    },
    /// (8) Upward compressor boosting quiet signals toward threshold.
    UpwardCompressor {
        ratio: f32,
        threshold_db: f32,
        max_boost_db: f32,
        attack_ms: f32,
        release_ms: f32,
    },
    /// (9) Phase/polarity invert.
    PolarityInvert { invert: bool },
    /// (10) 3-band RBJ biquad equalizer (low-shelf, peaking mid, high-shelf).
    Eq3Band {
        low_db: f32,
        low_hz: f32,
        mid_db: f32,
        mid_hz: f32,
        mid_q: f32,
        high_db: f32,
        high_hz: f32,
    },
    /// (11) Bandpass-sidechained sibilance De-Esser.
    DeEsser {
        freq_hz: f32,
        bandwidth_q: f32,
        threshold_db: f32,
        ratio: f32,
    },
    /// (12) Stereo delay line effect.
    AudioDelay {
        delay_ms: f32,
        feedback: f32,
        wet_mix: f32,
    },
}

/// Entry inside a strip's audio filter chain.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioFilterEntry {
    pub id: u64,
    pub name: String,
    pub enabled: bool,
    pub filter: AudioFilter,
}

/// Direct Form II Transposed biquad filter state (in `f64` for stability).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Biquad {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    pub const fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let x = sanitize_f64(x);
        let y = self.b0 * x + self.z1;
        self.z1 = sanitize_f64(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = sanitize_f64(self.b2 * x - self.a2 * y);
        sanitize_f64(y)
    }

    /// Branch-free inner-loop step for pre-sanitized finite blocks; call `flush_state` at block end.
    #[inline]
    fn process_fast(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    #[inline]
    fn flush_state(&mut self) {
        self.z1 = sanitize_f64(self.z1);
        self.z2 = sanitize_f64(self.z2);
    }

    #[inline]
    fn copy_coeffs_from(&mut self, target: Biquad) {
        self.b0 = target.b0;
        self.b1 = target.b1;
        self.b2 = target.b2;
        self.a1 = target.a1;
        self.a2 = target.a2;
    }

    #[inline]
    fn clamp_w0(sample_rate: f64, freq_hz: f64) -> Option<f64> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return None;
        }
        let max_f = sample_rate * 0.45;
        let min_f = 10.0_f64.min(max_f * 0.5);
        let f = if freq_hz.is_nan() {
            min_f
        } else {
            freq_hz.clamp(min_f, max_f)
        };
        Some(2.0 * PI64 * f / sample_rate)
    }

    pub fn low_shelf(sample_rate: f64, freq_hz: f64, gain_db: f64, slope: f64) -> Self {
        let Some(w0) = Self::clamp_w0(sample_rate, freq_hz) else {
            return Self::bypass();
        };
        let gdb = if gain_db.is_nan() {
            0.0
        } else {
            gain_db.clamp(-120.0, 120.0)
        };
        let sl = if slope.is_nan() {
            1.0
        } else {
            slope.clamp(0.1, 10.0)
        };
        let a = crate::math::pow(10.0, gdb / 40.0);
        let cos_w0 = cos(w0);
        let sin_w0 = sin(w0);
        let alpha = (sin_w0 * 0.5) * sqrt(((a + 1.0 / a) * (1.0 / sl - 1.0) + 2.0).max(0.0));
        let two_sqrt_a_alpha = 2.0 * sqrt(a) * alpha;

        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        if !a0.is_finite() || a0.abs() < 1e-18 {
            return Self::bypass();
        }
        let inv_a0 = 1.0 / a0;

        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn high_shelf(sample_rate: f64, freq_hz: f64, gain_db: f64, slope: f64) -> Self {
        let Some(w0) = Self::clamp_w0(sample_rate, freq_hz) else {
            return Self::bypass();
        };
        let gdb = if gain_db.is_nan() {
            0.0
        } else {
            gain_db.clamp(-120.0, 120.0)
        };
        let sl = if slope.is_nan() {
            1.0
        } else {
            slope.clamp(0.1, 10.0)
        };
        let a = crate::math::pow(10.0, gdb / 40.0);
        let cos_w0 = cos(w0);
        let sin_w0 = sin(w0);
        let alpha = (sin_w0 * 0.5) * sqrt(((a + 1.0 / a) * (1.0 / sl - 1.0) + 2.0).max(0.0));
        let two_sqrt_a_alpha = 2.0 * sqrt(a) * alpha;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        if !a0.is_finite() || a0.abs() < 1e-18 {
            return Self::bypass();
        }
        let inv_a0 = 1.0 / a0;

        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn peaking(sample_rate: f64, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        let Some(w0) = Self::clamp_w0(sample_rate, freq_hz) else {
            return Self::bypass();
        };
        let gdb = if gain_db.is_nan() {
            0.0
        } else {
            gain_db.clamp(-120.0, 120.0)
        };
        let q_val = if q.is_nan() {
            0.707_106_78
        } else {
            q.clamp(0.05, 100.0)
        };
        let a = crate::math::pow(10.0, gdb / 40.0);
        let cos_w0 = cos(w0);
        let alpha = sin(w0) / (2.0 * q_val);

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        if !a0.is_finite() || a0.abs() < 1e-18 {
            return Self::bypass();
        }
        let inv_a0 = 1.0 / a0;

        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn bandpass(sample_rate: f64, freq_hz: f64, q: f64) -> Self {
        let Some(w0) = Self::clamp_w0(sample_rate, freq_hz) else {
            return Self::bypass();
        };
        let q_val = if q.is_nan() {
            0.707_106_78
        } else {
            q.clamp(0.05, 100.0)
        };
        let cos_w0 = cos(w0);
        let alpha = sin(w0) / (2.0 * q_val);

        let b0 = alpha;
        let b1 = 0.0;
        let b2 = -alpha;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        if !a0.is_finite() || a0.abs() < 1e-18 {
            return Self::bypass();
        }
        let inv_a0 = 1.0 / a0;

        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn lowpass(sample_rate: f64, freq_hz: f64, q: f64) -> Self {
        let Some(w0) = Self::clamp_w0(sample_rate, freq_hz) else {
            return Self::bypass();
        };
        let q_val = if q.is_nan() {
            0.707_106_78
        } else {
            q.clamp(0.05, 100.0)
        };
        let cos_w0 = cos(w0);
        let alpha = sin(w0) / (2.0 * q_val);
        let b0 = (1.0 - cos_w0) * 0.5;
        let b1 = 1.0 - cos_w0;
        let b2 = b0;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        if !a0.is_finite() || a0.abs() < 1e-18 {
            return Self::bypass();
        }
        let inv_a0 = 1.0 / a0;

        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }
}

/// Stereo audio sync delay ring buffer (`0..=3000ms`).
#[derive(Clone, Debug)]
pub struct SyncDelayLine {
    ring_l: Vec<f32>,
    ring_r: Vec<f32>,
    write_idx: usize,
    delay_samples: usize,
}

impl SyncDelayLine {
    pub fn new(max_delay_samples: usize) -> Self {
        let cap = max_delay_samples.max(1);
        Self {
            ring_l: vec![0.0; cap],
            ring_r: vec![0.0; cap],
            write_idx: 0,
            delay_samples: 0,
        }
    }

    pub fn set_delay_samples(&mut self, samples: usize) {
        let cap = self.ring_l.len();
        if samples >= cap {
            let new_cap = samples + 1;
            if self.write_idx > 0 && self.write_idx < cap {
                self.ring_l.rotate_left(self.write_idx);
                self.ring_r.rotate_left(self.write_idx);
            }
            self.ring_l.resize(new_cap, 0.0);
            self.ring_r.resize(new_cap, 0.0);
            self.write_idx = cap;
        }
        self.delay_samples = samples;
    }

    /// Ensures the delay ring has at least `min_cap` slots (unwrapping chronologically if grown)
    /// without changing `delay_samples`. Used for lazy first-use allocation with full history retention.
    fn ensure_capacity(&mut self, min_cap: usize) {
        let cap = self.ring_l.len();
        if min_cap > cap {
            if self.delay_samples == 0 && cap <= 1 {
                self.ring_l.resize(min_cap, 0.0);
                self.ring_r.resize(min_cap, 0.0);
                self.write_idx = 0;
            } else {
                if self.write_idx > 0 && self.write_idx < cap {
                    self.ring_l.rotate_left(self.write_idx);
                    self.ring_r.rotate_left(self.write_idx);
                }
                self.ring_l.resize(min_cap, 0.0);
                self.ring_r.resize(min_cap, 0.0);
                self.write_idx = cap;
            }
        }
    }

    #[inline]
    pub fn process_sample(&mut self, l: f32, r: f32) -> [f32; 2] {
        self.process_with_feedback(l, r, 0.0)
    }

    #[inline]
    pub fn process_with_feedback(&mut self, l: f32, r: f32, feedback: f32) -> [f32; 2] {
        let l = sanitize_sample(l);
        let r = sanitize_sample(r);
        if self.delay_samples == 0 {
            return [l, r];
        }
        let fb = if feedback.is_finite() { feedback } else { 0.0 };
        let cap = self.ring_l.len();
        let w = self.write_idx;
        let read_idx = if w >= self.delay_samples {
            w - self.delay_samples
        } else {
            w + cap - self.delay_samples
        };
        let out = [self.ring_l[read_idx], self.ring_r[read_idx]];
        self.ring_l[w] = sanitize_sample(l + out[0] * fb);
        self.ring_r[w] = sanitize_sample(r + out[1] * fb);
        let next_w = w + 1;
        self.write_idx = if next_w >= cap { 0 } else { next_w };
        out
    }

    /// Division-free block delay (zero feedback) for pre-sanitized stereo buffers.
    fn process_block_in_place(&mut self, buf: &mut [[f32; 2]]) {
        let delay = self.delay_samples;
        if delay == 0 || buf.is_empty() {
            return;
        }
        let cap = self.ring_l.len();
        let mut w = self.write_idx;
        let mut r = if w >= delay { w - delay } else { w + cap - delay };
        let rl = &mut self.ring_l[..cap];
        let rr = &mut self.ring_r[..cap];
        for s in buf {
            let out_l = rl[r];
            let out_r = rr[r];
            rl[w] = s[0];
            rr[w] = s[1];
            s[0] = out_l;
            s[1] = out_r;
            w += 1;
            if w == cap {
                w = 0;
            }
            r += 1;
            if r == cap {
                r = 0;
            }
        }
        self.write_idx = w;
    }

    /// Division-free block delay with recursive feedback and dry/wet mix.
    fn process_block_with_feedback(&mut self, buf: &mut [[f32; 2]], fb: f32, wet: f32) {
        let delay = self.delay_samples;
        if delay == 0 || buf.is_empty() {
            return;
        }
        let dry = 1.0 - wet;
        let cap = self.ring_l.len();
        let mut w = self.write_idx;
        let mut r = if w >= delay { w - delay } else { w + cap - delay };
        let rl = &mut self.ring_l[..cap];
        let rr = &mut self.ring_r[..cap];
        for s in buf {
            let in_l = s[0];
            let in_r = s[1];
            let out_l = rl[r];
            let out_r = rr[r];
            rl[w] = sanitize_sample(in_l + out_l * fb);
            rr[w] = sanitize_sample(in_r + out_r * fb);
            s[0] = in_l * dry + out_l * wet;
            s[1] = in_r * dry + out_r * wet;
            w += 1;
            if w == cap {
                w = 0;
            }
            r += 1;
            if r == cap {
                r = 0;
            }
        }
        self.write_idx = w;
    }
}

/// Push-to-Talk and Push-to-Mute state machine with release delay hold-off.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PttPtmState {
    pub ptt_enabled: bool,
    pub ptt_delay_ms: u32,
    pub ptt_pressed: bool,
    pub ptt_hold_remaining_ms: f32,
    pub ptm_enabled: bool,
    pub ptm_delay_ms: u32,
    pub ptm_pressed: bool,
    pub ptm_hold_remaining_ms: f32,
}

impl PttPtmState {
    /// Updates hold timers by `dt_ms` and returns `true` if audio should pass (unmuted).
    pub fn advance(&mut self, dt_ms: f32) -> bool {
        let dt = if dt_ms.is_finite() && dt_ms > 0.0 {
            dt_ms
        } else {
            0.0
        };
        if !self.ptt_hold_remaining_ms.is_finite() {
            self.ptt_hold_remaining_ms = 0.0;
        }
        if !self.ptm_hold_remaining_ms.is_finite() {
            self.ptm_hold_remaining_ms = 0.0;
        }
        if self.ptt_pressed {
            self.ptt_hold_remaining_ms = self.ptt_delay_ms as f32;
        } else {
            self.ptt_hold_remaining_ms = (self.ptt_hold_remaining_ms - dt).max(0.0);
        }

        if self.ptm_pressed {
            self.ptm_hold_remaining_ms = self.ptm_delay_ms as f32;
        } else {
            self.ptm_hold_remaining_ms = (self.ptm_hold_remaining_ms - dt).max(0.0);
        }

        let ptt_allows = !self.ptt_enabled || self.ptt_pressed || self.ptt_hold_remaining_ms > 0.0;
        let ptm_mutes = self.ptm_enabled && (self.ptm_pressed || self.ptm_hold_remaining_ms > 0.0);
        ptt_allows && !ptm_mutes
    }
}

/// Precomputed normalized Lanczos-6 4x polyphase FIR coefficients for ITU-R BS.1770-4 True-Peak.
/// Phase 0 is exact unit impulse (returns exact input sample); phases 1, 2, 3 reconstruct
/// fractional delays +0.25, +0.50, +0.75 samples without per-sample `sinf` evaluation.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn true_peak_polyphase_eval(history: &[f32; 12], phase: usize) -> f32 {
    if phase == 0 {
        return history[6];
    }
    let coeffs = &TRUE_PEAK_LANCZOS6_4X[phase];
    let mut sum = 0.0_f32;
    let mut k = 0;
    while k < 12 {
        sum += history[k] * coeffs[k];
        k += 1;
    }
    sum
}

/// Fused 3-phase Lanczos-6 polyphase True-Peak evaluation over a 12-tap history window.
/// Loads each history tap once to compute phases 1, 2, 3 in parallel and returns `max(|p1|, |p2|, |p3|)`.
#[inline]
fn true_peak_max_phases_123(h: &[f32; 12]) -> f32 {
    let c1 = &TRUE_PEAK_LANCZOS6_4X[1];
    let c2 = &TRUE_PEAK_LANCZOS6_4X[2];
    let c3 = &TRUE_PEAK_LANCZOS6_4X[3];
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut k = 0;
    while k < 12 {
        let v = h[k];
        s1 += v * c1[k];
        s2 += v * c2[k];
        s3 += v * c3[k];
        k += 1;
    }
    absf(s1).max(absf(s2)).max(absf(s3))
}

/// Real-time audio metering snapshot: Sample Peak, 4x True-Peak, and EBU R128 LUFS.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioMeters {
    pub sample_peak_db: f32,
    pub true_peak_dbtp: f32,
    pub momentary_lufs: f32,
    pub short_term_lufs: f32,
    pub integrated_lufs: f32,
}

impl Default for AudioMeters {
    fn default() -> Self {
        Self {
            sample_peak_db: -120.0,
            true_peak_dbtp: -120.0,
            momentary_lufs: -120.0,
            short_term_lufs: -120.0,
            integrated_lufs: -120.0,
        }
    }
}

/// Stateful EBU R128 loudness + 4x oversampled True-Peak stereo meter.
#[derive(Clone, Debug)]
pub struct R128Meter {
    pub sample_rate_hz: u32,
    k_shelf_l: Biquad,
    k_shelf_r: Biquad,
    k_rlb_l: Biquad,
    k_rlb_r: Biquad,
    tp_hist_l: [f32; 12],
    tp_hist_r: [f32; 12],
    block_100ms_samples: usize,
    cur_block_samples: usize,
    cur_block_energy: f64,
    sub_blocks_100ms: VecDeque<f64>,
    gated_blocks_400ms: VecDeque<f64>,
    cached_integrated_lufs: Option<f32>,
    pub last_meters: AudioMeters,
}

impl R128Meter {
    pub fn new(sample_rate_hz: u32) -> Self {
        let sr = sample_rate_hz.max(8000) as f64;
        // ITU-R BS.1770-4 exact K-weighting stages:
        // Stage 1: +4 dB high-shelf at ~1681.97 Hz, Q ~ 0.70717
        let k_shelf_l = Biquad::high_shelf(sr, 1681.974_450_955_5, 3.999_843_853_973_3, 0.707_175_236_955);
        let k_shelf_r = k_shelf_l;
        // Stage 2: RLB 2nd-order high-pass at ~38.135 Hz, Q ~ 0.5003
        let k_rlb_l = rlb_highpass(sr);
        let k_rlb_r = k_rlb_l;
        let block_100ms_samples = ((sample_rate_hz.max(8000) as usize) / 10).max(1);

        Self {
            sample_rate_hz: sample_rate_hz.max(8000),
            k_shelf_l,
            k_shelf_r,
            k_rlb_l,
            k_rlb_r,
            tp_hist_l: [0.0; 12],
            tp_hist_r: [0.0; 12],
            block_100ms_samples,
            cur_block_samples: 0,
            cur_block_energy: 0.0,
            sub_blocks_100ms: VecDeque::with_capacity(32),
            gated_blocks_400ms: VecDeque::new(),
            cached_integrated_lufs: None,
            last_meters: AudioMeters::default(),
        }
    }

    /// Processes a block of stereo frames `[L, R]` and updates peak + EBU R128 LUFS readings.
    pub fn process_stereo_block(&mut self, stereo: &[[f32; 2]]) -> AudioMeters {
        let mut max_sample = 0.0_f32;
        let mut max_true_peak = 0.0_f32;

        // Hoist hot FIR history & K-weighting biquad state into local registers.
        let mut hl = self.tp_hist_l;
        let mut hr = self.tp_hist_r;
        let mut k_shelf_l = self.k_shelf_l;
        let mut k_shelf_r = self.k_shelf_r;
        let mut k_rlb_l = self.k_rlb_l;
        let mut k_rlb_r = self.k_rlb_r;
        let mut cur_samples = self.cur_block_samples;
        let mut cur_energy = self.cur_block_energy;
        let block_cap = self.block_100ms_samples;
        let mut gated_dirty = false;

        // Exact Hölder bound: sum_k |c_{p,k}| < 2.0 for all phases p in 1..=3.
        // If all 12 taps in a channel window satisfy 2.0 * |tap| <= max_true_peak,
        // phases 1..3 cannot mathematically exceed `max_true_peak`.
        let mut quiet_l = if hl.iter().all(|&v| v == 0.0) { 12_u32 } else { 0_u32 };
        let mut quiet_r = if hr.iter().all(|&v| v == 0.0) { 12_u32 } else { 0_u32 };

        for &[raw_l, raw_r] in stereo {
            let l = sanitize_sample(raw_l);
            let r = sanitize_sample(raw_r);
            let al = absf(l);
            let ar = absf(r);
            max_sample = max_sample.max(al).max(ar);

            // Shift 12-tap FIR history in registers.
            hl[0] = hl[1];
            hl[1] = hl[2];
            hl[2] = hl[3];
            hl[3] = hl[4];
            hl[4] = hl[5];
            hl[5] = hl[6];
            hl[6] = hl[7];
            hl[7] = hl[8];
            hl[8] = hl[9];
            hl[9] = hl[10];
            hl[10] = hl[11];
            hl[11] = l;

            hr[0] = hr[1];
            hr[1] = hr[2];
            hr[2] = hr[3];
            hr[3] = hr[4];
            hr[4] = hr[5];
            hr[5] = hr[6];
            hr[6] = hr[7];
            hr[7] = hr[8];
            hr[8] = hr[9];
            hr[9] = hr[10];
            hr[10] = hr[11];
            hr[11] = r;

            // Phase 0 (unit impulse at tap 6).
            max_true_peak = max_true_peak.max(absf(hl[6])).max(absf(hr[6]));

            // Exact Hölder skip for phases 1..=3.
            let thresh = max_true_peak * 0.5;
            if al <= thresh {
                quiet_l = quiet_l.saturating_add(1);
            } else {
                quiet_l = 0;
            }
            if quiet_l < 12 {
                let tp_l = true_peak_max_phases_123(&hl);
                if tp_l > max_true_peak {
                    max_true_peak = tp_l;
                }
            }

            let thresh_r = max_true_peak * 0.5;
            if ar <= thresh_r {
                quiet_r = quiet_r.saturating_add(1);
            } else {
                quiet_r = 0;
            }
            if quiet_r < 12 {
                let tp_r = true_peak_max_phases_123(&hr);
                if tp_r > max_true_peak {
                    max_true_peak = tp_r;
                }
            }

            // K-weighting stage 1 & 2 (branch-free on sanitized finite input).
            let kl = k_rlb_l.process_fast(k_shelf_l.process_fast(l as f64));
            let kr = k_rlb_r.process_fast(k_shelf_r.process_fast(r as f64));
            cur_energy += kl * kl + kr * kr;
            cur_samples += 1;

            if cur_samples >= block_cap {
                let mean_e = cur_energy / cur_samples as f64;
                self.sub_blocks_100ms.push_back(mean_e);
                while self.sub_blocks_100ms.len() > 30 {
                    self.sub_blocks_100ms.pop_front();
                }

                // Whenever >= 4 sub-blocks (400ms) exist, record 400ms overlapping block for integrated gating.
                if self.sub_blocks_100ms.len() >= 4 {
                    let n = self.sub_blocks_100ms.len();
                    let sum_400: f64 = self.sub_blocks_100ms.iter().skip(n - 4).sum();
                    let block_400 = sum_400 * 0.25;
                    self.gated_blocks_400ms.push_back(block_400);
                    if self.gated_blocks_400ms.len() > 36_000 {
                        self.gated_blocks_400ms.pop_front();
                    }
                    gated_dirty = true;
                }
                cur_samples = 0;
                cur_energy = 0.0;
            }
        }

        k_shelf_l.flush_state();
        k_shelf_r.flush_state();
        k_rlb_l.flush_state();
        k_rlb_r.flush_state();
        self.tp_hist_l = hl;
        self.tp_hist_r = hr;
        self.k_shelf_l = k_shelf_l;
        self.k_shelf_r = k_shelf_r;
        self.k_rlb_l = k_rlb_l;
        self.k_rlb_r = k_rlb_r;
        self.cur_block_samples = cur_samples;
        self.cur_block_energy = cur_energy;

        let momentary_lufs = if self.sub_blocks_100ms.len() >= 4 {
            let n = self.sub_blocks_100ms.len();
            let e: f64 = self.sub_blocks_100ms.iter().skip(n - 4).sum::<f64>() * 0.25;
            energy_to_lufs(e)
        } else if self.cur_block_samples > 0 {
            energy_to_lufs(self.cur_block_energy / self.cur_block_samples as f64)
        } else {
            -120.0
        };

        let short_term_lufs = if !self.sub_blocks_100ms.is_empty() {
            let e = self.sub_blocks_100ms.iter().sum::<f64>()
                / self.sub_blocks_100ms.len() as f64;
            energy_to_lufs(e)
        } else {
            momentary_lufs
        };

        let integrated_lufs = if self.gated_blocks_400ms.is_empty() {
            momentary_lufs
        } else if !gated_dirty {
            if let Some(cached) = self.cached_integrated_lufs {
                cached
            } else {
                let v = self.compute_gated_integrated_lufs(momentary_lufs);
                self.cached_integrated_lufs = Some(v);
                v
            }
        } else {
            let v = self.compute_gated_integrated_lufs(momentary_lufs);
            self.cached_integrated_lufs = Some(v);
            v
        };

        self.last_meters = AudioMeters {
            sample_peak_db: if max_sample > 1e-6 {
                linear_to_db(max_sample)
            } else {
                -120.0
            },
            true_peak_dbtp: if max_true_peak > 1e-6 {
                linear_to_db(max_true_peak)
            } else {
                -120.0
            },
            momentary_lufs,
            short_term_lufs,
            integrated_lufs,
        };
        self.last_meters
    }

    fn compute_gated_integrated_lufs(&self, fallback: f32) -> f32 {
        if self.gated_blocks_400ms.is_empty() {
            return fallback;
        }
        // Absolute gate: -70 LUFS.
        let abs_thresh = lufs_to_energy(-70.0);
        let mut sum_abs = 0.0_f64;
        let mut cnt_abs = 0_usize;
        for &e in &self.gated_blocks_400ms {
            if e > abs_thresh {
                sum_abs += e;
                cnt_abs += 1;
            }
        }
        if cnt_abs == 0 {
            return -120.0;
        }
        let gamma_a = energy_to_lufs(sum_abs / cnt_abs as f64);
        // Relative gate: gamma_a - 10 LU.
        let rel_thresh = lufs_to_energy((gamma_a - 10.0) as f64);
        let mut sum_rel = 0.0_f64;
        let mut cnt_rel = 0_usize;
        for &e in &self.gated_blocks_400ms {
            if e > abs_thresh && e > rel_thresh {
                sum_rel += e;
                cnt_rel += 1;
            }
        }
        if cnt_rel == 0 {
            gamma_a
        } else {
            energy_to_lufs(sum_rel / cnt_rel as f64)
        }
    }
}

#[inline]
fn energy_to_lufs(energy: f64) -> f32 {
    if energy <= 1e-12 {
        -120.0
    } else {
        (-0.691 + 10.0 * log10(energy)) as f32
    }
}

#[inline]
fn lufs_to_energy(lufs: f64) -> f64 {
    crate::math::pow(10.0, (lufs + 0.691) / 10.0)
}

fn rlb_highpass(sample_rate: f64) -> Biquad {
    let f0 = 38.135_470_876_024_44;
    let q = 0.500_327_037_323_877_3;
    let w0 = 2.0 * PI64 * f0 / sample_rate;
    let cos_w0 = cos(w0);
    let alpha = sin(w0) / (2.0 * q);
    let b0 = (1.0 + cos_w0) * 0.5;
    let b1 = -(1.0 + cos_w0);
    let b2 = b0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_w0;
    let a2 = 1.0 - alpha;
    Biquad {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
        z1: 0.0,
        z2: 0.0,
    }
}

/// Runtime state per DSP filter slot inside an [`AudioStrip`].
#[derive(Clone, Debug)]
struct AudioFilterRuntime {
    env: f32,
    gate_open: bool,
    hold_samples: usize,
    biquads_l: [Biquad; 4],
    biquads_r: [Biquad; 4],
    delay_line: SyncDelayLine,
    fft_hist_l: Vec<f32>,
    fft_hist_r: Vec<f32>,
    /// Parameter-hash cache for RBJ biquad coefficients (`Eq3Band`, `DeEsser`, `VoiceDenoise`).
    coeff_tag: u8,
    coeff_sr_bits: u64,
    coeff_params: [u32; 7],
}

impl Default for AudioFilterRuntime {
    fn default() -> Self {
        Self {
            env: 0.0,
            gate_open: false,
            hold_samples: 0,
            biquads_l: [Biquad::bypass(); 4],
            biquads_r: [Biquad::bypass(); 4],
            delay_line: SyncDelayLine::new(1),
            fft_hist_l: Vec::new(),
            fft_hist_r: Vec::new(),
            coeff_tag: 0,
            coeff_sr_bits: 0,
            coeff_params: [0; 7],
        }
    }
}

/// Complete broadcast mixer channel strip.
#[derive(Clone, Debug)]
pub struct AudioStrip {
    pub id: StripId,
    pub name: String,
    pub layout: ChannelLayout,
    pub sample_rate_hz: u32,
    pub fader_db: f32,
    pub muted: bool,
    pub solo: bool,
    pub pan: f32,
    pub mono_downmix: bool,
    pub sync_offset_ms: f32,
    pub monitor_mode: MonitorMode,
    /// Optional device ID when capturing system/desktop output audio (used for feedback guard).
    pub captures_monitor_device_id: Option<String>,
    /// 6-bit track routing bitmask (bits 0..=5 -> audio tracks 1..=6).
    pub track_mask: u8,
    pub ptt_ptm: PttPtmState,
    pub filters: Vec<AudioFilterEntry>,
    pub moan_plugins: Vec<MoanPlugSlot>,
    runtimes: Vec<AudioFilterRuntime>,
    sync_delay: SyncDelayLine,
    pub meter: R128Meter,
    pub last_block_stereo: Vec<[f32; 2]>,
    pub monitor_feedback_suppressed: bool,
}

impl AudioStrip {
    pub fn new(id: StripId, name: impl Into<String>, layout: ChannelLayout, sample_rate_hz: u32) -> Self {
        let sr = sample_rate_hz.max(8000);
        Self {
            id,
            name: name.into(),
            layout,
            sample_rate_hz: sr,
            fader_db: 0.0,
            muted: false,
            solo: false,
            pan: 0.0,
            mono_downmix: false,
            sync_offset_ms: 0.0,
            monitor_mode: MonitorMode::MonitorOff,
            captures_monitor_device_id: None,
            track_mask: 0b00_0001,
            ptt_ptm: PttPtmState::default(),
            filters: Vec::new(),
            moan_plugins: Vec::new(),
            runtimes: Vec::new(),
            sync_delay: SyncDelayLine::new(1),
            meter: R128Meter::new(sr),
            last_block_stereo: Vec::new(),
            monitor_feedback_suppressed: false,
        }
    }

    pub fn set_sync_offset_ms(&mut self, offset_ms: f32) {
        self.sync_offset_ms = safe_clamp_f32(offset_ms, MIN_SYNC_OFFSET_MS, MAX_SYNC_OFFSET_MS, 0.0);
    }

    pub fn add_filter(&mut self, entry: AudioFilterEntry) -> Result<(), AudioError> {
        if self.filters.len() >= MAX_AUDIO_FILTERS_PER_STRIP {
            return Err(AudioError::TooManyFilters);
        }
        self.filters.push(entry);
        self.runtimes.push(AudioFilterRuntime::default());
        Ok(())
    }

    pub fn remove_filter(&mut self, index: usize) -> Result<AudioFilterEntry, AudioError> {
        if index >= self.filters.len() {
            return Err(AudioError::IndexOutOfBounds);
        }
        self.runtimes.remove(index);
        Ok(self.filters.remove(index))
    }

    pub fn add_moan_plugin(&mut self, slot: MoanPlugSlot) {
        self.moan_plugins.push(slot);
    }
}

/// Output busses produced by [`AudioMixer::mix_block`].
#[derive(Clone, Debug, PartialEq)]
pub struct MixedAudioOutput {
    /// 6 independent stereo audio tracks for recording/streaming.
    pub tracks: [Vec<[f32; 2]>; 6],
    /// Feedback-safe monitor bus stereo frames.
    pub monitor_bus: Vec<[f32; 2]>,
    /// Per-strip live meters after processing.
    pub strip_meters: BTreeMap<StripId, AudioMeters>,
    /// Strips whose monitor feed was muted to prevent audio feedback loops.
    pub feedback_suppressed_strips: Vec<StripId>,
}

/// Broadcast multi-channel audio mixer handling surround downmix, 12 DSP filters,
/// cross-channel sidechain ducking, negative/positive sync offsets, PTT/PTM, and R128 metering.
#[derive(Clone, Debug)]
pub struct AudioMixer {
    pub sample_rate_hz: u32,
    pub monitor_device_id: String,
    pub strips: Vec<AudioStrip>,
    pub lfe_downmix_gain: f32,
}

impl AudioMixer {
    pub fn new(sample_rate_hz: u32, monitor_device_id: impl Into<String>) -> Self {
        Self {
            sample_rate_hz: sample_rate_hz.max(8000),
            monitor_device_id: monitor_device_id.into(),
            strips: Vec::new(),
            lfe_downmix_gain: 0.0,
        }
    }

    pub fn add_strip(&mut self, strip: AudioStrip) {
        self.strips.push(strip);
    }

    pub fn strip_mut(&mut self, id: StripId) -> Option<&mut AudioStrip> {
        self.strips.iter_mut().find(|s| s.id == id)
    }

    pub fn strip(&self, id: StripId) -> Option<&AudioStrip> {
        self.strips.iter().find(|s| s.id == id)
    }

    /// Processes one block of interleaved input buffers mapped by `StripId`, returning
    /// 6 isolated stereo tracks, feedback-safe monitor output, and per-strip R128 meters.
    pub fn mix_block(
        &mut self,
        inputs: &BTreeMap<StripId, &[f32]>,
        frame_count: usize,
    ) -> Result<MixedAudioOutput, AudioError> {
        let sr_hz = self.sample_rate_hz.max(8000);
        let sr = sr_hz as f32;
        let dt_ms = (frame_count as f32 / sr) * 1000.0;
        let any_solo = self.strips.iter().any(|s| s.solo);
        let lfe_gain = if self.lfe_downmix_gain.is_finite() {
            self.lfe_downmix_gain
        } else {
            0.0
        };

        // Compute global negative-sync alignment offset so strips with negative sync offset
        // advance relative to other strips cleanly via causal delay lines.
        let max_advance_ms = self
            .strips
            .iter()
            .map(|s| {
                let off =
                    safe_clamp_f32(s.sync_offset_ms, MIN_SYNC_OFFSET_MS, MAX_SYNC_OFFSET_MS, 0.0);
                (-off).max(0.0)
            })
            .fold(0.0_f32, f32::max);

        let mut tracks: [Vec<[f32; 2]>; 6] = core::array::from_fn(|_| vec![[0.0, 0.0]; frame_count]);
        let mut monitor_bus = vec![[0.0_f32, 0.0_f32]; frame_count];
        let mut strip_meters = BTreeMap::new();
        let mut feedback_suppressed_strips = Vec::new();
        // Single reusable stereo scratch buffer across all strips (zero per-strip allocation).
        let mut buf = vec![[0.0_f32, 0.0_f32]; frame_count];
        let monitor_dev = self.monitor_device_id.as_str();
        let has_monitor_dev = !monitor_dev.is_empty();

        for idx in 0..self.strips.len() {
            let (before, rest) = self.strips.split_at_mut(idx);
            let (strip, after) = rest.split_first_mut().unwrap();
            let raw = inputs.get(&strip.id).copied().unwrap_or(&[]);

            // 1. Layout-specialized bounds-check-free surround downmix + NaN/Inf/denormal sanitization.
            downmix_block_into(strip.layout, raw, &mut buf, lfe_gain, strip.mono_downmix);

            // 2. Causal sync delay line (skip completely when effective delay is 0).
            let clamped_off = safe_clamp_f32(
                strip.sync_offset_ms,
                MIN_SYNC_OFFSET_MS,
                MAX_SYNC_OFFSET_MS,
                0.0,
            );
            let eff_delay_ms = (max_advance_ms + clamped_off).max(0.0);
            let delay_samples = ((eff_delay_ms * sr / 1000.0) + 0.5) as usize;
            if delay_samples > 0 {
                // Lazy first-use 3-second ring preserves full history across dynamic sync changes.
                let min_cap = ((sr_hz as usize) * 3).max(delay_samples + 1);
                strip.sync_delay.ensure_capacity(min_cap);
            }
            strip.sync_delay.set_delay_samples(delay_samples);
            if delay_samples > 0 {
                strip.sync_delay.process_block_in_place(&mut buf);
            }

            // Ensure runtime vector matches filter count.
            if strip.runtimes.len() < strip.filters.len() {
                strip
                    .runtimes
                    .resize_with(strip.filters.len(), AudioFilterRuntime::default);
            }

            // 3. Run up to 16 DSP filters with zero-copy sidechain key lookup.
            let strip_sr = strip.sample_rate_hz.max(8000) as f64;
            let strip_id = strip.id;
            let prev_self = strip.last_block_stereo.as_slice();
            for (f_idx, entry) in strip.filters.iter().enumerate() {
                if !entry.enabled {
                    continue;
                }
                let rt = &mut strip.runtimes[f_idx];
                apply_audio_filter_block(
                    &entry.filter,
                    &mut buf,
                    rt,
                    strip_sr,
                    before,
                    prev_self,
                    strip_id,
                    after,
                );
            }

            // 4. Apply strip fader, pan, mute, solo, and PTT/PTM gate.
            let ptt_open = strip.ptt_ptm.advance(dt_ms);
            let active = !strip.muted && ptt_open && (!any_solo || strip.solo);
            if active {
                let gain = safe_db_to_linear(strip.fader_db);
                let pan = safe_clamp_f32(strip.pan, -1.0, 1.0, 0.0);
                let pan_rad = ((pan + 1.0) * 0.25) * core::f32::consts::PI;
                let gl = gain * cosf(pan_rad) * core::f32::consts::SQRT_2;
                let gr = gain * sinf(pan_rad) * core::f32::consts::SQRT_2;
                for s in &mut buf {
                    s[0] = sanitize_sample(s[0] * gl);
                    s[1] = sanitize_sample(s[1] * gr);
                }
            } else {
                buf.fill([0.0, 0.0]);
            }

            // Reuse `last_block_stereo` capacity in-place (zero steady-state reallocation).
            strip.last_block_stereo.clear();
            strip.last_block_stereo.extend_from_slice(&buf);

            let meters = strip.meter.process_stereo_block(&buf);
            strip_meters.insert(strip.id, meters);

            // 5. Feedback-safe monitor routing check.
            let is_loopback_hazard = has_monitor_dev
                && strip.captures_monitor_device_id.as_deref() == Some(monitor_dev);
            strip.monitor_feedback_suppressed =
                is_loopback_hazard && strip.monitor_mode != MonitorMode::MonitorOff;
            if strip.monitor_feedback_suppressed {
                feedback_suppressed_strips.push(strip.id);
            }

            if !active || frame_count == 0 {
                continue;
            }

            let route_to_output = strip.monitor_mode != MonitorMode::MonitorOnly;
            let route_to_monitor =
                strip.monitor_mode != MonitorMode::MonitorOff && !strip.monitor_feedback_suppressed;

            if route_to_output {
                let mask = strip.track_mask;
                for t in 0..6 {
                    if (mask & (1 << t)) != 0 {
                        for (dst, &src) in tracks[t].iter_mut().zip(buf.iter()) {
                            dst[0] += src[0];
                            dst[1] += src[1];
                        }
                    }
                }
            }
            if route_to_monitor {
                for (dst, &src) in monitor_bus.iter_mut().zip(buf.iter()) {
                    dst[0] += src[0];
                    dst[1] += src[1];
                }
            }
        }

        Ok(MixedAudioOutput {
            tracks,
            monitor_bus,
            strip_meters,
            feedback_suppressed_strips,
        })
    }
}

/// Layout-specialized block downmixer with zero per-sample layout branches or bounds checks.
fn downmix_block_into(
    layout: ChannelLayout,
    raw: &[f32],
    out: &mut [[f32; 2]],
    lfe_gain: f32,
    mono_downmix: bool,
) {
    const INV_SQRT2: f32 = core::f32::consts::FRAC_1_SQRT_2;
    let ch = layout.channels();
    let valid = (raw.len() / ch).min(out.len());
    let (head, tail) = out.split_at_mut(valid);

    match layout {
        ChannelLayout::Mono => {
            for (dst, &s) in head.iter_mut().zip(raw[..valid].iter()) {
                let m = sanitize_sample(s) * INV_SQRT2;
                *dst = [m, m];
            }
        }
        ChannelLayout::Stereo => {
            for (dst, frame) in head.iter_mut().zip(raw[..valid * 2].chunks_exact(2)) {
                *dst = [sanitize_sample(frame[0]), sanitize_sample(frame[1])];
            }
        }
        ChannelLayout::Surround5_1 => {
            for (dst, frame) in head.iter_mut().zip(raw[..valid * 6].chunks_exact(6)) {
                let l = sanitize_sample(frame[0]);
                let r = sanitize_sample(frame[1]);
                let c = sanitize_sample(frame[2]) * INV_SQRT2;
                let lfe = sanitize_sample(frame[3]) * lfe_gain;
                let ls = sanitize_sample(frame[4]) * INV_SQRT2;
                let rs = sanitize_sample(frame[5]) * INV_SQRT2;
                *dst = [l + c + ls + lfe, r + c + rs + lfe];
            }
        }
        ChannelLayout::Surround7_1 => {
            for (dst, frame) in head.iter_mut().zip(raw[..valid * 8].chunks_exact(8)) {
                let l = sanitize_sample(frame[0]);
                let r = sanitize_sample(frame[1]);
                let c = sanitize_sample(frame[2]) * INV_SQRT2;
                let lfe = sanitize_sample(frame[3]) * lfe_gain;
                let ls = sanitize_sample(frame[4]) * INV_SQRT2;
                let rs = sanitize_sample(frame[5]) * INV_SQRT2;
                let lrs = sanitize_sample(frame[6]) * 0.5;
                let rrs = sanitize_sample(frame[7]) * 0.5;
                *dst = [l + c + ls + lrs + lfe, r + c + rs + rrs + lfe];
            }
        }
    }

    if mono_downmix && !matches!(layout, ChannelLayout::Mono) {
        for s in head.iter_mut() {
            let m = 0.5 * (s[0] + s[1]);
            s[0] = m;
            s[1] = m;
        }
    }

    if !tail.is_empty() {
        tail.fill([0.0, 0.0]);
    }
}

/// Resolves a zero-copy sidechain key bus slice matching exact cross-strip precedence:
/// earlier strips supply their current block; later strips and self supply their previous block.
#[inline]
fn resolve_sidechain_key<'a>(
    before: &'a [AudioStrip],
    current_prev: &'a [[f32; 2]],
    current_id: StripId,
    after: &'a [AudioStrip],
    target: StripId,
) -> Option<&'a [[f32; 2]]> {
    for s in before.iter().rev() {
        if s.id == target {
            return Some(s.last_block_stereo.as_slice());
        }
    }
    for s in after.iter().rev() {
        if s.id == target && !s.last_block_stereo.is_empty() {
            return Some(s.last_block_stereo.as_slice());
        }
    }
    if current_id == target && !current_prev.is_empty() {
        return Some(current_prev);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn apply_audio_filter_block(
    filter: &AudioFilter,
    buf: &mut [[f32; 2]],
    rt: &mut AudioFilterRuntime,
    sr: f64,
    before: &[AudioStrip],
    current_prev: &[[f32; 2]],
    current_id: StripId,
    after: &[AudioStrip],
) {
    if buf.is_empty() {
        return;
    }
    match filter {
        AudioFilter::Gain { gain_db } => {
            let g = safe_db_to_linear(*gain_db);
            if g != 1.0 {
                for s in buf {
                    s[0] *= g;
                    s[1] *= g;
                }
            }
        }
        AudioFilter::PolarityInvert { invert } => {
            if *invert {
                for s in buf {
                    s[0] = -s[0];
                    s[1] = -s[1];
                }
            }
        }
        AudioFilter::NoiseGate {
            open_threshold_db,
            close_threshold_db,
            attack_ms,
            hold_ms,
            release_ms,
        } => {
            let atk_ms = if attack_ms.is_finite() { attack_ms.max(0.1) } else { 1.0 };
            let rel_ms = if release_ms.is_finite() { release_ms.max(1.0) } else { 50.0 };
            let h_ms = safe_clamp_f32(*hold_ms, 0.0, 60_000.0, 0.0);
            let atk = exp(-1.0 / ((atk_ms as f64 / 1000.0) * sr)) as f32;
            let rel = exp(-1.0 / ((rel_ms as f64 / 1000.0) * sr)) as f32;
            let one_m_atk = 1.0 - atk;
            let hold_cap = ((h_ms as f64 / 1000.0) * sr) as usize;
            let open_db = safe_clamp_f32(*open_threshold_db, -240.0, 120.0, -40.0);
            let close_db = safe_clamp_f32(*close_threshold_db, -240.0, 120.0, open_db).min(open_db);
            let open_th = db_to_linear(open_db);
            let close_th = db_to_linear(close_db);

            let mut env = sanitize_sample(rt.env);
            let mut gate_open = rt.gate_open;
            let mut hold_samples = rt.hold_samples;

            for s in buf {
                let peak = absf(s[0]).max(absf(s[1]));
                if peak >= open_th {
                    gate_open = true;
                    hold_samples = hold_cap;
                } else if hold_samples > 0 {
                    hold_samples -= 1;
                } else if peak < close_th {
                    gate_open = false;
                }
                if gate_open {
                    env = atk * env + one_m_atk;
                } else {
                    env *= rel;
                }
                s[0] *= env;
                s[1] *= env;
            }

            rt.env = sanitize_sample(env);
            rt.gate_open = gate_open;
            rt.hold_samples = hold_samples;
        }
        AudioFilter::VoiceDenoise { strength, floor_db } => {
            // 2-band adaptive noise floor tracker + Wiener suppressor.
            let str_k = safe_clamp_f32(*strength, 0.0, 1.0, 0.0);
            let floor_lin = safe_db_to_linear(*floor_db);
            let inv_floor = 1.0 / floor_lin.max(1e-5);
            let denom_bias = 1.0 + str_k * 2.0;

            let sr_bits = sr.to_bits();
            if rt.coeff_tag != 1 || rt.coeff_sr_bits != sr_bits {
                let lp = Biquad::lowpass(sr, 300.0, 0.707);
                rt.biquads_l[0].copy_coeffs_from(lp);
                rt.biquads_r[0].copy_coeffs_from(lp);
                rt.coeff_tag = 1;
                rt.coeff_sr_bits = sr_bits;
            }

            let mut bq_l = rt.biquads_l[0];
            let mut bq_r = rt.biquads_r[0];
            let mut env = sanitize_sample(rt.env);

            for s in buf {
                let in_l = s[0];
                let in_r = s[1];
                let low_l = bq_l.process_fast(in_l as f64) as f32;
                let low_r = bq_r.process_fast(in_r as f64) as f32;
                let hi_l = in_l - low_l;
                let hi_r = in_r - low_r;
                let energy = absf(in_l).max(absf(in_r));
                env = 0.995 * env + 0.005 * energy;
                let snr = energy * inv_floor;
                let snr2 = snr * snr;
                let wiener = snr2 / (snr2 + denom_bias);
                let gain = 1.0 - str_k * (1.0 - wiener);
                let hi_gain = 0.5 + 0.5 * gain;
                s[0] = low_l * gain + hi_l * hi_gain;
                s[1] = low_r * gain + hi_r * hi_gain;
            }

            bq_l.flush_state();
            bq_r.flush_state();
            rt.biquads_l[0] = bq_l;
            rt.biquads_r[0] = bq_r;
            rt.env = sanitize_sample(env);
        }
        AudioFilter::SpectralSuppress {
            threshold_db,
            reduction_db,
        } => {
            apply_spectral_suppress(buf, rt, *threshold_db, *reduction_db);
        }
        AudioFilter::Compressor {
            ratio,
            threshold_db,
            attack_ms,
            release_ms,
            output_gain_db,
            sidechain_source,
        } => {
            let atk_ms = if attack_ms.is_finite() { attack_ms.max(0.1) } else { 1.0 };
            let rel_ms = if release_ms.is_finite() { release_ms.max(1.0) } else { 50.0 };
            let atk = exp(-1.0 / ((atk_ms as f64 / 1000.0) * sr)) as f32;
            let rel = exp(-1.0 / ((rel_ms as f64 / 1000.0) * sr)) as f32;
            let one_m_atk = 1.0 - atk;
            let one_m_rel = 1.0 - rel;
            let makeup = safe_db_to_linear(*output_gain_db);
            let r_val = if ratio.is_finite() { ratio.max(1.0) } else { 1.0 };
            let thresh_db = safe_clamp_f32(*threshold_db, -240.0, 120.0, 0.0);
            let thresh_lin = db_to_linear(thresh_db).max(1e-12);
            let inv_thresh = 1.0 / thresh_lin;
            let slope = (1.0 / r_val) - 1.0; // <= 0.0
            let key_buf = sidechain_source
                .and_then(|id| resolve_sidechain_key(before, current_prev, current_id, after, id));

            let mut env = sanitize_sample(rt.env);

            if let Some(kb) = key_buf {
                let common = buf.len().min(kb.len());
                for (s, ks) in buf[..common].iter_mut().zip(kb[..common].iter()) {
                    let det = absf(ks[0]).max(absf(ks[1]));
                    if det > env {
                        env = atk * env + one_m_atk * det;
                    } else {
                        env = rel * env + one_m_rel * det;
                    }
                    let g = if env > thresh_lin && slope < 0.0 {
                        fast_powf_pos(env * inv_thresh, slope) * makeup
                    } else {
                        makeup
                    };
                    s[0] *= g;
                    s[1] *= g;
                }
                // Tail beyond key_buf length has det = 0.0.
                for s in &mut buf[common..] {
                    env *= rel;
                    let g = if env > thresh_lin && slope < 0.0 {
                        fast_powf_pos(env * inv_thresh, slope) * makeup
                    } else {
                        makeup
                    };
                    s[0] *= g;
                    s[1] *= g;
                }
            } else {
                for s in buf.iter_mut() {
                    let det = absf(s[0]).max(absf(s[1]));
                    if det > env {
                        env = atk * env + one_m_atk * det;
                    } else {
                        env = rel * env + one_m_rel * det;
                    }
                    let g = if env > thresh_lin && slope < 0.0 {
                        fast_powf_pos(env * inv_thresh, slope) * makeup
                    } else {
                        makeup
                    };
                    s[0] *= g;
                    s[1] *= g;
                }
            }

            rt.env = sanitize_sample(env);
        }
        AudioFilter::Limiter {
            threshold_db,
            release_ms,
        } => {
            let rel_ms = if release_ms.is_finite() { release_ms.max(1.0) } else { 50.0 };
            let rel = exp(-1.0 / ((rel_ms as f64 / 1000.0) * sr)) as f32;
            let one_m_rel = 1.0 - rel;
            let ceil = safe_db_to_linear(*threshold_db).max(0.0);
            let mut env = if !rt.env.is_finite() || rt.env <= 0.0 {
                1.0
            } else {
                rt.env
            };

            for s in buf {
                let peak = absf(s[0]).max(absf(s[1]));
                let desired_gain = if peak > ceil && peak > 1e-9 {
                    ceil / peak
                } else {
                    1.0
                };
                if desired_gain < env {
                    env = desired_gain;
                } else {
                    env = rel * env + one_m_rel * desired_gain;
                }
                s[0] = (s[0] * env).clamp(-ceil, ceil);
                s[1] = (s[1] * env).clamp(-ceil, ceil);
            }
            rt.env = if env.is_finite() { env } else { 1.0 };
        }
        AudioFilter::Expander {
            ratio,
            threshold_db,
            attack_ms,
            release_ms,
            output_gain_db,
            preset,
        } => {
            let atk_ms = if attack_ms.is_finite() { attack_ms.max(0.1) } else { 1.0 };
            let rel_ms = if release_ms.is_finite() { release_ms.max(1.0) } else { 50.0 };
            let atk = exp(-1.0 / ((atk_ms as f64 / 1000.0) * sr)) as f32;
            let rel = exp(-1.0 / ((rel_ms as f64 / 1000.0) * sr)) as f32;
            let one_m_atk = 1.0 - atk;
            let one_m_rel = 1.0 - rel;
            let makeup = safe_db_to_linear(*output_gain_db);
            let base_ratio = if ratio.is_finite() { *ratio } else { 1.0 };
            let r_val = match preset {
                ExpanderPreset::Expander => base_ratio.max(1.0),
                ExpanderPreset::Gate => base_ratio.max(10.0),
            };
            let thresh_db = safe_clamp_f32(*threshold_db, -240.0, 120.0, -40.0);
            let thresh_lin = db_to_linear(thresh_db).max(1e-12);
            let inv_thresh = 1.0 / thresh_lin;
            let slope = (r_val - 1.0).min(100.0); // >= 0.0
            let min_gain = db_to_linear(-96.0) * makeup;
            let floor_gain = db_to_linear(((-240.0 - thresh_db) * slope).max(-96.0)) * makeup;

            let mut env = sanitize_sample(rt.env);
            for s in buf {
                let det = absf(s[0]).max(absf(s[1]));
                if det > env {
                    env = atk * env + one_m_atk * det;
                } else {
                    env = rel * env + one_m_rel * det;
                }
                let g = if env >= thresh_lin || slope <= 0.0 {
                    makeup
                } else if env <= 1e-12 {
                    floor_gain
                } else {
                    (fast_powf_pos(env * inv_thresh, slope) * makeup).max(min_gain)
                };
                s[0] *= g;
                s[1] *= g;
            }
            rt.env = sanitize_sample(env);
        }
        AudioFilter::UpwardCompressor {
            ratio,
            threshold_db,
            max_boost_db,
            attack_ms,
            release_ms,
        } => {
            let atk_ms = if attack_ms.is_finite() { attack_ms.max(0.1) } else { 1.0 };
            let rel_ms = if release_ms.is_finite() { release_ms.max(1.0) } else { 50.0 };
            let atk = exp(-1.0 / ((atk_ms as f64 / 1000.0) * sr)) as f32;
            let rel = exp(-1.0 / ((rel_ms as f64 / 1000.0) * sr)) as f32;
            let one_m_atk = 1.0 - atk;
            let one_m_rel = 1.0 - rel;
            let r_val = if ratio.is_finite() { ratio.max(1.0) } else { 1.0 };
            let thresh_db = safe_clamp_f32(*threshold_db, -240.0, 120.0, -30.0);
            let thresh_lin = db_to_linear(thresh_db).max(1e-12);
            let floor_lin = db_to_linear(-80.0); // 1e-4
            let inv_thresh = 1.0 / thresh_lin;
            let slope = (1.0 / r_val) - 1.0; // <= 0.0; (env/thresh)^slope >= 1.0 when env < thresh
            let max_boost = safe_clamp_f32(*max_boost_db, 0.0, 120.0, 0.0);
            let max_boost_lin = db_to_linear(max_boost);

            let mut env = sanitize_sample(rt.env);
            for s in buf {
                let det = absf(s[0]).max(absf(s[1]));
                if det > env {
                    env = atk * env + one_m_atk * det;
                } else {
                    env = rel * env + one_m_rel * det;
                }
                if env < thresh_lin && env > floor_lin && slope < 0.0 && max_boost > 0.0 {
                    let g = fast_powf_pos(env * inv_thresh, slope).min(max_boost_lin);
                    s[0] *= g;
                    s[1] *= g;
                }
            }
            rt.env = sanitize_sample(env);
        }
        AudioFilter::Eq3Band {
            low_db,
            low_hz,
            mid_db,
            mid_hz,
            mid_q,
            high_db,
            high_hz,
        } => {
            // Cache RBJ biquad coefficients across steady-state blocks (compute once, copy to L & R).
            let sr_bits = sr.to_bits();
            let params = [
                low_db.to_bits(),
                low_hz.to_bits(),
                mid_db.to_bits(),
                mid_hz.to_bits(),
                mid_q.to_bits(),
                high_db.to_bits(),
                high_hz.to_bits(),
            ];
            if rt.coeff_tag != 2 || rt.coeff_sr_bits != sr_bits || rt.coeff_params != params {
                let b0 = Biquad::low_shelf(sr, *low_hz as f64, *low_db as f64, 1.0);
                let b1 = Biquad::peaking(sr, *mid_hz as f64, *mid_q as f64, *mid_db as f64);
                let b2 = Biquad::high_shelf(sr, *high_hz as f64, *high_db as f64, 1.0);
                rt.biquads_l[0].copy_coeffs_from(b0);
                rt.biquads_l[1].copy_coeffs_from(b1);
                rt.biquads_l[2].copy_coeffs_from(b2);
                rt.biquads_r[0].copy_coeffs_from(b0);
                rt.biquads_r[1].copy_coeffs_from(b1);
                rt.biquads_r[2].copy_coeffs_from(b2);
                rt.coeff_tag = 2;
                rt.coeff_sr_bits = sr_bits;
                rt.coeff_params = params;
            }

            let mut l0 = rt.biquads_l[0];
            let mut l1 = rt.biquads_l[1];
            let mut l2 = rt.biquads_l[2];
            let mut r0 = rt.biquads_r[0];
            let mut r1 = rt.biquads_r[1];
            let mut r2 = rt.biquads_r[2];

            for s in buf {
                let l = l2.process_fast(l1.process_fast(l0.process_fast(s[0] as f64)));
                let r = r2.process_fast(r1.process_fast(r0.process_fast(s[1] as f64)));
                s[0] = l as f32;
                s[1] = r as f32;
            }

            l0.flush_state();
            l1.flush_state();
            l2.flush_state();
            r0.flush_state();
            r1.flush_state();
            r2.flush_state();
            rt.biquads_l[0] = l0;
            rt.biquads_l[1] = l1;
            rt.biquads_l[2] = l2;
            rt.biquads_r[0] = r0;
            rt.biquads_r[1] = r1;
            rt.biquads_r[2] = r2;
        }
        AudioFilter::DeEsser {
            freq_hz,
            bandwidth_q,
            threshold_db,
            ratio,
        } => {
            let sr_bits = sr.to_bits();
            let params = [freq_hz.to_bits(), bandwidth_q.to_bits(), 0, 0, 0, 0, 0];
            if rt.coeff_tag != 3 || rt.coeff_sr_bits != sr_bits || rt.coeff_params != params {
                let bp = Biquad::bandpass(sr, *freq_hz as f64, *bandwidth_q as f64);
                rt.biquads_l[0].copy_coeffs_from(bp);
                rt.biquads_r[0].copy_coeffs_from(bp);
                rt.coeff_tag = 3;
                rt.coeff_sr_bits = sr_bits;
                rt.coeff_params = params;
            }

            let r_val = if ratio.is_finite() { ratio.max(1.0) } else { 1.0 };
            let thresh_db = safe_clamp_f32(*threshold_db, -240.0, 120.0, 0.0);
            let thresh_lin = db_to_linear(thresh_db).max(1e-12);
            let inv_thresh = 1.0 / thresh_lin;
            let slope = (1.0 / r_val) - 1.0;

            let mut bp_l = rt.biquads_l[0];
            let mut bp_r = rt.biquads_r[0];
            let mut env = sanitize_sample(rt.env);

            for s in buf {
                let sib_l = bp_l.process_fast(s[0] as f64) as f32;
                let sib_r = bp_r.process_fast(s[1] as f64) as f32;
                let det = absf(sib_l).max(absf(sib_r));
                env = 0.9 * env + 0.1 * det;
                if env > thresh_lin && slope < 0.0 {
                    let g = fast_powf_pos(env * inv_thresh, slope);
                    let att = g - 1.0;
                    // Attenuate sibilant band cleanly while leaving low/mid body intact.
                    s[0] += sib_l * att;
                    s[1] += sib_r * att;
                }
            }

            bp_l.flush_state();
            bp_r.flush_state();
            rt.biquads_l[0] = bp_l;
            rt.biquads_r[0] = bp_r;
            rt.env = sanitize_sample(env);
        }
        AudioFilter::AudioDelay {
            delay_ms,
            feedback,
            wet_mix,
        } => {
            let d_ms = safe_clamp_f32(*delay_ms, 1.0, 2000.0, 1.0);
            let delay_samples = ((d_ms as f64 / 1000.0) * sr) as usize;
            rt.delay_line.ensure_capacity(4800_usize.max(delay_samples + 1));
            rt.delay_line.set_delay_samples(delay_samples);
            let fb = safe_clamp_f32(*feedback, 0.0, 0.95, 0.0);
            let wet = safe_clamp_f32(*wet_mix, 0.0, 1.0, 0.0);
            rt.delay_line.process_block_with_feedback(buf, fb, wet);
        }
    }
}

/// Pure-Rust in-place radix-2 Cooley-Tukey FFT (`no_std`) using precomputed twiddle LUTs
/// for power-of-2 sizes up to 1024 and specialized multiplication-free length-2/4 stages.
#[cfg_attr(not(test), allow(dead_code))]
fn fft_radix2(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    if n <= 1 || !n.is_power_of_two() || im.len() != n {
        return;
    }

    // Bit-reversal permutation (precomputed swap list for N = 64).
    if n == 64 {
        for &(i, j) in &BITREV_64_PAIRS {
            re.swap(i as usize, j as usize);
            im.swap(i as usize, j as usize);
        }
    } else {
        let mut j = 0_usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
    }

    // Stage len = 2 (twiddle = (1, 0), zero multiplies).
    for start in (0..n).step_by(2) {
        let i0 = start;
        let i1 = start + 1;
        let tr = re[i1];
        let ti = im[i1];
        re[i1] = re[i0] - tr;
        im[i1] = im[i0] - ti;
        re[i0] += tr;
        im[i0] += ti;
    }

    // Stage len = 4 (twiddles = (1, 0) and (0, +-1), zero multiplies).
    if n >= 4 {
        if inverse {
            for start in (0..n).step_by(4) {
                let r0 = re[start];
                let i0 = im[start];
                let r2 = re[start + 2];
                let i2 = im[start + 2];
                re[start] = r0 + r2;
                im[start] = i0 + i2;
                re[start + 2] = r0 - r2;
                im[start + 2] = i0 - i2;

                // w = (0, +1): (r3 + i*i3) * i = (-i3) + i*(r3)
                let r1 = re[start + 1];
                let i1 = im[start + 1];
                let tr = -im[start + 3];
                let ti = re[start + 3];
                re[start + 1] = r1 + tr;
                im[start + 1] = i1 + ti;
                re[start + 3] = r1 - tr;
                im[start + 3] = i1 - ti;
            }
        } else {
            for start in (0..n).step_by(4) {
                let r0 = re[start];
                let i0 = im[start];
                let r2 = re[start + 2];
                let i2 = im[start + 2];
                re[start] = r0 + r2;
                im[start] = i0 + i2;
                re[start + 2] = r0 - r2;
                im[start + 2] = i0 - i2;

                // w = (0, -1): (r3 + i*i3) * (-i) = i3 + i*(-r3)
                let r1 = re[start + 1];
                let i1 = im[start + 1];
                let tr = im[start + 3];
                let ti = -re[start + 3];
                re[start + 1] = r1 + tr;
                im[start + 1] = i1 + ti;
                re[start + 3] = r1 - tr;
                im[start + 3] = i1 - ti;
            }
        }
    }

    // Stages len = 8..=n: LUT twiddles for len <= 1024, cosf/sinf fallback for larger sizes.
    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut len = 8_usize;
    while len <= n {
        let half = len >> 1;
        if len <= FFT_LUT_MAX_N {
            let step = FFT_LUT_MAX_N / len;
            for start in (0..n).step_by(len) {
                let mut idx = 0_usize;
                for k in 0..half {
                    let wr = FFT_TWIDDLE_COS[idx];
                    let wi = sign * FFT_TWIDDLE_SIN[idx];
                    let i0 = start + k;
                    let i1 = i0 + half;
                    let tr = re[i1] * wr - im[i1] * wi;
                    let ti = re[i1] * wi + im[i1] * wr;
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                    idx += step;
                }
            }
        } else {
            let ang = sign * 2.0 * core::f32::consts::PI / len as f32;
            let wlen_r = cosf(ang);
            let wlen_i = sinf(ang);
            for start in (0..n).step_by(len) {
                let mut wr = 1.0_f32;
                let mut wi = 0.0_f32;
                for k in 0..half {
                    let i0 = start + k;
                    let i1 = i0 + half;
                    let tr = re[i1] * wr - im[i1] * wi;
                    let ti = re[i1] * wi + im[i1] * wr;
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;

                    let next_wr = wr * wlen_r - wi * wlen_i;
                    wi = wr * wlen_i + wi * wlen_r;
                    wr = next_wr;
                }
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / n as f32;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Bounds-check-free specialized 64-point radix-2 FFT for `apply_spectral_suppress`.
fn fft64_radix2(re: &mut [f32; 64], im: &mut [f32; 64], inverse: bool) {
    for &(i, j) in &BITREV_64_PAIRS {
        re.swap(i as usize, j as usize);
        im.swap(i as usize, j as usize);
    }

    // Stage len = 2
    for start in (0..64).step_by(2) {
        let tr = re[start + 1];
        let ti = im[start + 1];
        re[start + 1] = re[start] - tr;
        im[start + 1] = im[start] - ti;
        re[start] += tr;
        im[start] += ti;
    }

    // Stage len = 4
    if inverse {
        for start in (0..64).step_by(4) {
            let r0 = re[start];
            let i0 = im[start];
            let r2 = re[start + 2];
            let i2 = im[start + 2];
            re[start] = r0 + r2;
            im[start] = i0 + i2;
            re[start + 2] = r0 - r2;
            im[start + 2] = i0 - i2;

            let r1 = re[start + 1];
            let i1 = im[start + 1];
            let tr = -im[start + 3];
            let ti = re[start + 3];
            re[start + 1] = r1 + tr;
            im[start + 1] = i1 + ti;
            re[start + 3] = r1 - tr;
            im[start + 3] = i1 - ti;
        }
    } else {
        for start in (0..64).step_by(4) {
            let r0 = re[start];
            let i0 = im[start];
            let r2 = re[start + 2];
            let i2 = im[start + 2];
            re[start] = r0 + r2;
            im[start] = i0 + i2;
            re[start + 2] = r0 - r2;
            im[start + 2] = i0 - i2;

            let r1 = re[start + 1];
            let i1 = im[start + 1];
            let tr = im[start + 3];
            let ti = -re[start + 3];
            re[start + 1] = r1 + tr;
            im[start + 1] = i1 + ti;
            re[start + 3] = r1 - tr;
            im[start + 3] = i1 - ti;
        }
    }

    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };

    // Constant-stride stages len = 8, 16, 32, 64.
    macro_rules! fft64_stage {
        ($len:expr, $half:expr, $step:expr) => {
            for start in (0..64).step_by($len) {
                for k in 0..$half {
                    let idx = k * $step;
                    let wr = FFT_TWIDDLE_COS[idx];
                    let wi = sign * FFT_TWIDDLE_SIN[idx];
                    let i0 = start + k;
                    let i1 = i0 + $half;
                    let tr = re[i1] * wr - im[i1] * wi;
                    let ti = re[i1] * wi + im[i1] * wr;
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                }
            }
        };
    }
    fft64_stage!(8, 4, 128);
    fft64_stage!(16, 8, 64);
    fft64_stage!(32, 16, 32);
    fft64_stage!(64, 32, 16);

    if inverse {
        const INV_64: f32 = 1.0 / 64.0;
        for i in 0..64 {
            re[i] *= INV_64;
            im[i] *= INV_64;
        }
    }
}

fn apply_spectral_suppress(
    buf: &mut [[f32; 2]],
    rt: &mut AudioFilterRuntime,
    threshold_db: f32,
    reduction_db: f32,
) {
    const N: usize = 64;
    const HALF: usize = N / 2;
    if buf.is_empty() {
        return;
    }
    let thresh_mag = safe_db_to_linear(threshold_db) * (N as f32 * 0.5);
    let thresh_mag2 = thresh_mag * thresh_mag;
    let red_db = if reduction_db.is_finite() {
        absf(reduction_db).min(240.0)
    } else {
        0.0
    };
    let floor_gain = db_to_linear(-red_db);

    // Pack stereo real signals L + i*R into a single complex 64-pt FFT (2x fewer FFTs),
    // unpack Hermitian pairs, and compare squared magnitudes (zero `sqrtf` calls).
    for chunk in buf.chunks_mut(N) {
        let len = chunk.len();
        let mut re = [0.0_f32; N];
        let mut im = [0.0_f32; N];
        for (i, s) in chunk.iter().enumerate() {
            re[i] = sanitize_sample(s[0]);
            im[i] = sanitize_sample(s[1]);
        }
        fft64_radix2(&mut re, &mut im, false);

        // DC (k = 0) and Nyquist (k = N/2) bins are purely real for both L and R.
        if re[0] * re[0] < thresh_mag2 {
            re[0] *= floor_gain;
        }
        if im[0] * im[0] < thresh_mag2 {
            im[0] *= floor_gain;
        }
        if re[HALF] * re[HALF] < thresh_mag2 {
            re[HALF] *= floor_gain;
        }
        if im[HALF] * im[HALF] < thresh_mag2 {
            im[HALF] *= floor_gain;
        }

        // Conjugate-symmetric interior bins k = 1..N/2 paired with m = N - k.
        for k in 1..HALF {
            let m = N - k;
            let zr_k = re[k];
            let zi_k = im[k];
            let zr_m = re[m];
            let zi_m = im[m];

            let xl_r = 0.5 * (zr_k + zr_m);
            let xl_i = 0.5 * (zi_k - zi_m);
            let xr_r = 0.5 * (zi_k + zi_m);
            let xr_i = 0.5 * (zr_m - zr_k);

            let gl = if xl_r * xl_r + xl_i * xl_i < thresh_mag2 {
                floor_gain
            } else {
                1.0
            };
            let gr = if xr_r * xr_r + xr_i * xr_i < thresh_mag2 {
                floor_gain
            } else {
                1.0
            };

            let yl_r = xl_r * gl;
            let yl_i = xl_i * gl;
            let yr_r = xr_r * gr;
            let yr_i = xr_i * gr;

            re[k] = yl_r - yr_i;
            im[k] = yl_i + yr_r;
            re[m] = yl_r + yr_i;
            im[m] = yr_r - yl_i;
        }

        fft64_radix2(&mut re, &mut im, true);

        for i in 0..len {
            chunk[i][0] = re[i];
            chunk[i][1] = im[i];
        }
    }
    let _ = (&rt.fft_hist_l, &rt.fft_hist_r);
}

/// Computes static powf helper cleanly without unused warning.
#[allow(dead_code)]
fn _keep_powf(a: f32, b: f32) -> f32 {
    powf(a, b)
}

// ---------------------------------------------------------------------------
// Precomputed Radix-2 FFT Twiddles & 4x True-Peak Lanczos-6 Tables (no_std)
// ---------------------------------------------------------------------------

const BITREV_64_PAIRS: [(u8, u8); 28] = [
    (1, 32), (2, 16), (3, 48), (4, 8), (5, 40), (6, 24), (7, 56), (9, 36),
    (10, 20), (11, 52), (13, 44), (14, 28), (15, 60), (17, 34), (19, 50), (21, 42),
    (22, 26), (23, 58), (25, 38), (27, 54), (29, 46), (31, 62), (35, 49), (37, 41),
    (39, 57), (43, 53), (47, 61), (55, 59),
];

const FFT_LUT_MAX_N: usize = 1024;
const FFT_TWIDDLE_COS: [f32; 512] = [
    1.0_f32, 0.99998116_f32, 0.9999247_f32, 0.9998306_f32, 0.9996988_f32, 0.9995294_f32, 0.99932235_f32, 0.99907774_f32,
    0.99879545_f32, 0.99847555_f32, 0.9981181_f32, 0.99772304_f32, 0.99729043_f32, 0.9968203_f32, 0.9963126_f32, 0.9957674_f32,
    0.9951847_f32, 0.9945646_f32, 0.993907_f32, 0.9932119_f32, 0.99247956_f32, 0.99170977_f32, 0.99090266_f32, 0.9900582_f32,
    0.9891765_f32, 0.9882576_f32, 0.9873014_f32, 0.9863081_f32, 0.98527765_f32, 0.9842101_f32, 0.9831055_f32, 0.9819639_f32,
    0.98078525_f32, 0.9795698_f32, 0.9783174_f32, 0.97702813_f32, 0.9757021_f32, 0.97433937_f32, 0.97293997_f32, 0.9715039_f32,
    0.97003126_f32, 0.9685221_f32, 0.96697646_f32, 0.96539444_f32, 0.96377605_f32, 0.9621214_f32, 0.9604305_f32, 0.95870346_f32,
    0.95694035_f32, 0.9551412_f32, 0.953306_f32, 0.951435_f32, 0.94952816_f32, 0.9475856_f32, 0.9456073_f32, 0.94359344_f32,
    0.94154406_f32, 0.9394592_f32, 0.937339_f32, 0.9351835_f32, 0.9329928_f32, 0.93076694_f32, 0.9285061_f32, 0.9262102_f32,
    0.9238795_f32, 0.92151403_f32, 0.9191139_f32, 0.9166791_f32, 0.9142098_f32, 0.91170603_f32, 0.909168_f32, 0.9065957_f32,
    0.9039893_f32, 0.9013488_f32, 0.8986745_f32, 0.89596623_f32, 0.8932243_f32, 0.89044875_f32, 0.88763964_f32, 0.8847971_f32,
    0.8819213_f32, 0.8790122_f32, 0.8760701_f32, 0.873095_f32, 0.87008697_f32, 0.86704624_f32, 0.86397284_f32, 0.86086696_f32,
    0.8577286_f32, 0.854558_f32, 0.8513552_f32, 0.84812033_f32, 0.8448536_f32, 0.841555_f32, 0.8382247_f32, 0.8348629_f32,
    0.8314696_f32, 0.82804507_f32, 0.8245893_f32, 0.8211025_f32, 0.8175848_f32, 0.8140363_f32, 0.81045717_f32, 0.8068476_f32,
    0.8032075_f32, 0.79953724_f32, 0.7958369_f32, 0.79210657_f32, 0.7883464_f32, 0.78455657_f32, 0.7807372_f32, 0.7768885_f32,
    0.77301043_f32, 0.76910335_f32, 0.76516724_f32, 0.7612024_f32, 0.7572088_f32, 0.7531868_f32, 0.7491364_f32, 0.74505776_f32,
    0.7409511_f32, 0.7368166_f32, 0.7326543_f32, 0.72846437_f32, 0.7242471_f32, 0.72000253_f32, 0.71573085_f32, 0.7114322_f32,
    0.70710677_f32, 0.70275474_f32, 0.69837624_f32, 0.69397146_f32, 0.68954057_f32, 0.6850837_f32, 0.680601_f32, 0.6760927_f32,
    0.671559_f32, 0.66699994_f32, 0.6624158_f32, 0.6578067_f32, 0.65317285_f32, 0.6485144_f32, 0.64383155_f32, 0.63912445_f32,
    0.6343933_f32, 0.62963825_f32, 0.6248595_f32, 0.6200572_f32, 0.6152316_f32, 0.6103828_f32, 0.60551107_f32, 0.60061646_f32,
    0.5956993_f32, 0.5907597_f32, 0.58579785_f32, 0.58081394_f32, 0.57580817_f32, 0.57078075_f32, 0.5657318_f32, 0.56066155_f32,
    0.55557024_f32, 0.55045795_f32, 0.545325_f32, 0.54017144_f32, 0.53499764_f32, 0.52980363_f32, 0.52458966_f32, 0.519356_f32,
    0.51410276_f32, 0.50883013_f32, 0.50353837_f32, 0.49822766_f32, 0.4928982_f32, 0.48755017_f32, 0.48218378_f32, 0.47679922_f32,
    0.47139674_f32, 0.4659765_f32, 0.46053872_f32, 0.45508358_f32, 0.44961134_f32, 0.44412214_f32, 0.43861625_f32, 0.43309382_f32,
    0.42755508_f32, 0.42200026_f32, 0.41642955_f32, 0.41084316_f32, 0.4052413_f32, 0.3996242_f32, 0.39399204_f32, 0.38834503_f32,
    0.38268343_f32, 0.37700742_f32, 0.3713172_f32, 0.36561298_f32, 0.35989505_f32, 0.35416353_f32, 0.34841868_f32, 0.34266073_f32,
    0.33688986_f32, 0.3311063_f32, 0.3253103_f32, 0.31950203_f32, 0.31368175_f32, 0.30784965_f32, 0.30200595_f32, 0.2961509_f32,
    0.29028466_f32, 0.28440753_f32, 0.2785197_f32, 0.27262136_f32, 0.26671275_f32, 0.2607941_f32, 0.25486565_f32, 0.24892761_f32,
    0.24298018_f32, 0.2370236_f32, 0.2310581_f32, 0.22508392_f32, 0.21910124_f32, 0.21311031_f32, 0.20711137_f32, 0.20110464_f32,
    0.19509032_f32, 0.18906866_f32, 0.18303989_f32, 0.17700422_f32, 0.17096189_f32, 0.16491312_f32, 0.15885815_f32, 0.15279719_f32,
    0.14673047_f32, 0.14065824_f32, 0.1345807_f32, 0.1284981_f32, 0.12241068_f32, 0.11631863_f32, 0.110222206_f32, 0.10412163_f32,
    0.09801714_f32, 0.091908954_f32, 0.08579731_f32, 0.07968244_f32, 0.07356457_f32, 0.06744392_f32, 0.061320737_f32, 0.055195246_f32,
    0.049067676_f32, 0.04293826_f32, 0.036807224_f32, 0.030674804_f32, 0.024541229_f32, 0.01840673_f32, 0.012271538_f32, 0.0061358847_f32,
    6.123234e-17_f32, -0.0061358847_f32, -0.012271538_f32, -0.01840673_f32, -0.024541229_f32, -0.030674804_f32, -0.036807224_f32, -0.04293826_f32,
    -0.049067676_f32, -0.055195246_f32, -0.061320737_f32, -0.06744392_f32, -0.07356457_f32, -0.07968244_f32, -0.08579731_f32, -0.091908954_f32,
    -0.09801714_f32, -0.10412163_f32, -0.110222206_f32, -0.11631863_f32, -0.12241068_f32, -0.1284981_f32, -0.1345807_f32, -0.14065824_f32,
    -0.14673047_f32, -0.15279719_f32, -0.15885815_f32, -0.16491312_f32, -0.17096189_f32, -0.17700422_f32, -0.18303989_f32, -0.18906866_f32,
    -0.19509032_f32, -0.20110464_f32, -0.20711137_f32, -0.21311031_f32, -0.21910124_f32, -0.22508392_f32, -0.2310581_f32, -0.2370236_f32,
    -0.24298018_f32, -0.24892761_f32, -0.25486565_f32, -0.2607941_f32, -0.26671275_f32, -0.27262136_f32, -0.2785197_f32, -0.28440753_f32,
    -0.29028466_f32, -0.2961509_f32, -0.30200595_f32, -0.30784965_f32, -0.31368175_f32, -0.31950203_f32, -0.3253103_f32, -0.3311063_f32,
    -0.33688986_f32, -0.34266073_f32, -0.34841868_f32, -0.35416353_f32, -0.35989505_f32, -0.36561298_f32, -0.3713172_f32, -0.37700742_f32,
    -0.38268343_f32, -0.38834503_f32, -0.39399204_f32, -0.3996242_f32, -0.4052413_f32, -0.41084316_f32, -0.41642955_f32, -0.42200026_f32,
    -0.42755508_f32, -0.43309382_f32, -0.43861625_f32, -0.44412214_f32, -0.44961134_f32, -0.45508358_f32, -0.46053872_f32, -0.4659765_f32,
    -0.47139674_f32, -0.47679922_f32, -0.48218378_f32, -0.48755017_f32, -0.4928982_f32, -0.49822766_f32, -0.50353837_f32, -0.50883013_f32,
    -0.51410276_f32, -0.519356_f32, -0.52458966_f32, -0.52980363_f32, -0.53499764_f32, -0.54017144_f32, -0.545325_f32, -0.55045795_f32,
    -0.55557024_f32, -0.56066155_f32, -0.5657318_f32, -0.57078075_f32, -0.57580817_f32, -0.58081394_f32, -0.58579785_f32, -0.5907597_f32,
    -0.5956993_f32, -0.60061646_f32, -0.60551107_f32, -0.6103828_f32, -0.6152316_f32, -0.6200572_f32, -0.6248595_f32, -0.62963825_f32,
    -0.6343933_f32, -0.63912445_f32, -0.64383155_f32, -0.6485144_f32, -0.65317285_f32, -0.6578067_f32, -0.6624158_f32, -0.66699994_f32,
    -0.671559_f32, -0.6760927_f32, -0.680601_f32, -0.6850837_f32, -0.68954057_f32, -0.69397146_f32, -0.69837624_f32, -0.70275474_f32,
    -0.70710677_f32, -0.7114322_f32, -0.71573085_f32, -0.72000253_f32, -0.7242471_f32, -0.72846437_f32, -0.7326543_f32, -0.7368166_f32,
    -0.7409511_f32, -0.74505776_f32, -0.7491364_f32, -0.7531868_f32, -0.7572088_f32, -0.7612024_f32, -0.76516724_f32, -0.76910335_f32,
    -0.77301043_f32, -0.7768885_f32, -0.7807372_f32, -0.78455657_f32, -0.7883464_f32, -0.79210657_f32, -0.7958369_f32, -0.79953724_f32,
    -0.8032075_f32, -0.8068476_f32, -0.81045717_f32, -0.8140363_f32, -0.8175848_f32, -0.8211025_f32, -0.8245893_f32, -0.82804507_f32,
    -0.8314696_f32, -0.8348629_f32, -0.8382247_f32, -0.841555_f32, -0.8448536_f32, -0.84812033_f32, -0.8513552_f32, -0.854558_f32,
    -0.8577286_f32, -0.86086696_f32, -0.86397284_f32, -0.86704624_f32, -0.87008697_f32, -0.873095_f32, -0.8760701_f32, -0.8790122_f32,
    -0.8819213_f32, -0.8847971_f32, -0.88763964_f32, -0.89044875_f32, -0.8932243_f32, -0.89596623_f32, -0.8986745_f32, -0.9013488_f32,
    -0.9039893_f32, -0.9065957_f32, -0.909168_f32, -0.91170603_f32, -0.9142098_f32, -0.9166791_f32, -0.9191139_f32, -0.92151403_f32,
    -0.9238795_f32, -0.9262102_f32, -0.9285061_f32, -0.93076694_f32, -0.9329928_f32, -0.9351835_f32, -0.937339_f32, -0.9394592_f32,
    -0.94154406_f32, -0.94359344_f32, -0.9456073_f32, -0.9475856_f32, -0.94952816_f32, -0.951435_f32, -0.953306_f32, -0.9551412_f32,
    -0.95694035_f32, -0.95870346_f32, -0.9604305_f32, -0.9621214_f32, -0.96377605_f32, -0.96539444_f32, -0.96697646_f32, -0.9685221_f32,
    -0.97003126_f32, -0.9715039_f32, -0.97293997_f32, -0.97433937_f32, -0.9757021_f32, -0.97702813_f32, -0.9783174_f32, -0.9795698_f32,
    -0.98078525_f32, -0.9819639_f32, -0.9831055_f32, -0.9842101_f32, -0.98527765_f32, -0.9863081_f32, -0.9873014_f32, -0.9882576_f32,
    -0.9891765_f32, -0.9900582_f32, -0.99090266_f32, -0.99170977_f32, -0.99247956_f32, -0.9932119_f32, -0.993907_f32, -0.9945646_f32,
    -0.9951847_f32, -0.9957674_f32, -0.9963126_f32, -0.9968203_f32, -0.99729043_f32, -0.99772304_f32, -0.9981181_f32, -0.99847555_f32,
    -0.99879545_f32, -0.99907774_f32, -0.99932235_f32, -0.9995294_f32, -0.9996988_f32, -0.9998306_f32, -0.9999247_f32, -0.99998116_f32,
];

const FFT_TWIDDLE_SIN: [f32; 512] = [
    0.0_f32, 0.0061358847_f32, 0.012271538_f32, 0.01840673_f32, 0.024541229_f32, 0.030674804_f32, 0.036807224_f32, 0.04293826_f32,
    0.049067676_f32, 0.055195246_f32, 0.061320737_f32, 0.06744392_f32, 0.07356457_f32, 0.07968244_f32, 0.08579731_f32, 0.091908954_f32,
    0.09801714_f32, 0.10412163_f32, 0.110222206_f32, 0.11631863_f32, 0.12241068_f32, 0.1284981_f32, 0.1345807_f32, 0.14065824_f32,
    0.14673047_f32, 0.15279719_f32, 0.15885815_f32, 0.16491312_f32, 0.17096189_f32, 0.17700422_f32, 0.18303989_f32, 0.18906866_f32,
    0.19509032_f32, 0.20110464_f32, 0.20711137_f32, 0.21311031_f32, 0.21910124_f32, 0.22508392_f32, 0.2310581_f32, 0.2370236_f32,
    0.24298018_f32, 0.24892761_f32, 0.25486565_f32, 0.2607941_f32, 0.26671275_f32, 0.27262136_f32, 0.2785197_f32, 0.28440753_f32,
    0.29028466_f32, 0.2961509_f32, 0.30200595_f32, 0.30784965_f32, 0.31368175_f32, 0.31950203_f32, 0.3253103_f32, 0.3311063_f32,
    0.33688986_f32, 0.34266073_f32, 0.34841868_f32, 0.35416353_f32, 0.35989505_f32, 0.36561298_f32, 0.3713172_f32, 0.37700742_f32,
    0.38268343_f32, 0.38834503_f32, 0.39399204_f32, 0.3996242_f32, 0.4052413_f32, 0.41084316_f32, 0.41642955_f32, 0.42200026_f32,
    0.42755508_f32, 0.43309382_f32, 0.43861625_f32, 0.44412214_f32, 0.44961134_f32, 0.45508358_f32, 0.46053872_f32, 0.4659765_f32,
    0.47139674_f32, 0.47679922_f32, 0.48218378_f32, 0.48755017_f32, 0.4928982_f32, 0.49822766_f32, 0.50353837_f32, 0.50883013_f32,
    0.51410276_f32, 0.519356_f32, 0.52458966_f32, 0.52980363_f32, 0.53499764_f32, 0.54017144_f32, 0.545325_f32, 0.55045795_f32,
    0.55557024_f32, 0.56066155_f32, 0.5657318_f32, 0.57078075_f32, 0.57580817_f32, 0.58081394_f32, 0.58579785_f32, 0.5907597_f32,
    0.5956993_f32, 0.60061646_f32, 0.60551107_f32, 0.6103828_f32, 0.6152316_f32, 0.6200572_f32, 0.6248595_f32, 0.62963825_f32,
    0.6343933_f32, 0.63912445_f32, 0.64383155_f32, 0.6485144_f32, 0.65317285_f32, 0.6578067_f32, 0.6624158_f32, 0.66699994_f32,
    0.671559_f32, 0.6760927_f32, 0.680601_f32, 0.6850837_f32, 0.68954057_f32, 0.69397146_f32, 0.69837624_f32, 0.70275474_f32,
    0.70710677_f32, 0.7114322_f32, 0.71573085_f32, 0.72000253_f32, 0.7242471_f32, 0.72846437_f32, 0.7326543_f32, 0.7368166_f32,
    0.7409511_f32, 0.74505776_f32, 0.7491364_f32, 0.7531868_f32, 0.7572088_f32, 0.7612024_f32, 0.76516724_f32, 0.76910335_f32,
    0.77301043_f32, 0.7768885_f32, 0.7807372_f32, 0.78455657_f32, 0.7883464_f32, 0.79210657_f32, 0.7958369_f32, 0.79953724_f32,
    0.8032075_f32, 0.8068476_f32, 0.81045717_f32, 0.8140363_f32, 0.8175848_f32, 0.8211025_f32, 0.8245893_f32, 0.82804507_f32,
    0.8314696_f32, 0.8348629_f32, 0.8382247_f32, 0.841555_f32, 0.8448536_f32, 0.84812033_f32, 0.8513552_f32, 0.854558_f32,
    0.8577286_f32, 0.86086696_f32, 0.86397284_f32, 0.86704624_f32, 0.87008697_f32, 0.873095_f32, 0.8760701_f32, 0.8790122_f32,
    0.8819213_f32, 0.8847971_f32, 0.88763964_f32, 0.89044875_f32, 0.8932243_f32, 0.89596623_f32, 0.8986745_f32, 0.9013488_f32,
    0.9039893_f32, 0.9065957_f32, 0.909168_f32, 0.91170603_f32, 0.9142098_f32, 0.9166791_f32, 0.9191139_f32, 0.92151403_f32,
    0.9238795_f32, 0.9262102_f32, 0.9285061_f32, 0.93076694_f32, 0.9329928_f32, 0.9351835_f32, 0.937339_f32, 0.9394592_f32,
    0.94154406_f32, 0.94359344_f32, 0.9456073_f32, 0.9475856_f32, 0.94952816_f32, 0.951435_f32, 0.953306_f32, 0.9551412_f32,
    0.95694035_f32, 0.95870346_f32, 0.9604305_f32, 0.9621214_f32, 0.96377605_f32, 0.96539444_f32, 0.96697646_f32, 0.9685221_f32,
    0.97003126_f32, 0.9715039_f32, 0.97293997_f32, 0.97433937_f32, 0.9757021_f32, 0.97702813_f32, 0.9783174_f32, 0.9795698_f32,
    0.98078525_f32, 0.9819639_f32, 0.9831055_f32, 0.9842101_f32, 0.98527765_f32, 0.9863081_f32, 0.9873014_f32, 0.9882576_f32,
    0.9891765_f32, 0.9900582_f32, 0.99090266_f32, 0.99170977_f32, 0.99247956_f32, 0.9932119_f32, 0.993907_f32, 0.9945646_f32,
    0.9951847_f32, 0.9957674_f32, 0.9963126_f32, 0.9968203_f32, 0.99729043_f32, 0.99772304_f32, 0.9981181_f32, 0.99847555_f32,
    0.99879545_f32, 0.99907774_f32, 0.99932235_f32, 0.9995294_f32, 0.9996988_f32, 0.9998306_f32, 0.9999247_f32, 0.99998116_f32,
    1.0_f32, 0.99998116_f32, 0.9999247_f32, 0.9998306_f32, 0.9996988_f32, 0.9995294_f32, 0.99932235_f32, 0.99907774_f32,
    0.99879545_f32, 0.99847555_f32, 0.9981181_f32, 0.99772304_f32, 0.99729043_f32, 0.9968203_f32, 0.9963126_f32, 0.9957674_f32,
    0.9951847_f32, 0.9945646_f32, 0.993907_f32, 0.9932119_f32, 0.99247956_f32, 0.99170977_f32, 0.99090266_f32, 0.9900582_f32,
    0.9891765_f32, 0.9882576_f32, 0.9873014_f32, 0.9863081_f32, 0.98527765_f32, 0.9842101_f32, 0.9831055_f32, 0.9819639_f32,
    0.98078525_f32, 0.9795698_f32, 0.9783174_f32, 0.97702813_f32, 0.9757021_f32, 0.97433937_f32, 0.97293997_f32, 0.9715039_f32,
    0.97003126_f32, 0.9685221_f32, 0.96697646_f32, 0.96539444_f32, 0.96377605_f32, 0.9621214_f32, 0.9604305_f32, 0.95870346_f32,
    0.95694035_f32, 0.9551412_f32, 0.953306_f32, 0.951435_f32, 0.94952816_f32, 0.9475856_f32, 0.9456073_f32, 0.94359344_f32,
    0.94154406_f32, 0.9394592_f32, 0.937339_f32, 0.9351835_f32, 0.9329928_f32, 0.93076694_f32, 0.9285061_f32, 0.9262102_f32,
    0.9238795_f32, 0.92151403_f32, 0.9191139_f32, 0.9166791_f32, 0.9142098_f32, 0.91170603_f32, 0.909168_f32, 0.9065957_f32,
    0.9039893_f32, 0.9013488_f32, 0.8986745_f32, 0.89596623_f32, 0.8932243_f32, 0.89044875_f32, 0.88763964_f32, 0.8847971_f32,
    0.8819213_f32, 0.8790122_f32, 0.8760701_f32, 0.873095_f32, 0.87008697_f32, 0.86704624_f32, 0.86397284_f32, 0.86086696_f32,
    0.8577286_f32, 0.854558_f32, 0.8513552_f32, 0.84812033_f32, 0.8448536_f32, 0.841555_f32, 0.8382247_f32, 0.8348629_f32,
    0.8314696_f32, 0.82804507_f32, 0.8245893_f32, 0.8211025_f32, 0.8175848_f32, 0.8140363_f32, 0.81045717_f32, 0.8068476_f32,
    0.8032075_f32, 0.79953724_f32, 0.7958369_f32, 0.79210657_f32, 0.7883464_f32, 0.78455657_f32, 0.7807372_f32, 0.7768885_f32,
    0.77301043_f32, 0.76910335_f32, 0.76516724_f32, 0.7612024_f32, 0.7572088_f32, 0.7531868_f32, 0.7491364_f32, 0.74505776_f32,
    0.7409511_f32, 0.7368166_f32, 0.7326543_f32, 0.72846437_f32, 0.7242471_f32, 0.72000253_f32, 0.71573085_f32, 0.7114322_f32,
    0.70710677_f32, 0.70275474_f32, 0.69837624_f32, 0.69397146_f32, 0.68954057_f32, 0.6850837_f32, 0.680601_f32, 0.6760927_f32,
    0.671559_f32, 0.66699994_f32, 0.6624158_f32, 0.6578067_f32, 0.65317285_f32, 0.6485144_f32, 0.64383155_f32, 0.63912445_f32,
    0.6343933_f32, 0.62963825_f32, 0.6248595_f32, 0.6200572_f32, 0.6152316_f32, 0.6103828_f32, 0.60551107_f32, 0.60061646_f32,
    0.5956993_f32, 0.5907597_f32, 0.58579785_f32, 0.58081394_f32, 0.57580817_f32, 0.57078075_f32, 0.5657318_f32, 0.56066155_f32,
    0.55557024_f32, 0.55045795_f32, 0.545325_f32, 0.54017144_f32, 0.53499764_f32, 0.52980363_f32, 0.52458966_f32, 0.519356_f32,
    0.51410276_f32, 0.50883013_f32, 0.50353837_f32, 0.49822766_f32, 0.4928982_f32, 0.48755017_f32, 0.48218378_f32, 0.47679922_f32,
    0.47139674_f32, 0.4659765_f32, 0.46053872_f32, 0.45508358_f32, 0.44961134_f32, 0.44412214_f32, 0.43861625_f32, 0.43309382_f32,
    0.42755508_f32, 0.42200026_f32, 0.41642955_f32, 0.41084316_f32, 0.4052413_f32, 0.3996242_f32, 0.39399204_f32, 0.38834503_f32,
    0.38268343_f32, 0.37700742_f32, 0.3713172_f32, 0.36561298_f32, 0.35989505_f32, 0.35416353_f32, 0.34841868_f32, 0.34266073_f32,
    0.33688986_f32, 0.3311063_f32, 0.3253103_f32, 0.31950203_f32, 0.31368175_f32, 0.30784965_f32, 0.30200595_f32, 0.2961509_f32,
    0.29028466_f32, 0.28440753_f32, 0.2785197_f32, 0.27262136_f32, 0.26671275_f32, 0.2607941_f32, 0.25486565_f32, 0.24892761_f32,
    0.24298018_f32, 0.2370236_f32, 0.2310581_f32, 0.22508392_f32, 0.21910124_f32, 0.21311031_f32, 0.20711137_f32, 0.20110464_f32,
    0.19509032_f32, 0.18906866_f32, 0.18303989_f32, 0.17700422_f32, 0.17096189_f32, 0.16491312_f32, 0.15885815_f32, 0.15279719_f32,
    0.14673047_f32, 0.14065824_f32, 0.1345807_f32, 0.1284981_f32, 0.12241068_f32, 0.11631863_f32, 0.110222206_f32, 0.10412163_f32,
    0.09801714_f32, 0.091908954_f32, 0.08579731_f32, 0.07968244_f32, 0.07356457_f32, 0.06744392_f32, 0.061320737_f32, 0.055195246_f32,
    0.049067676_f32, 0.04293826_f32, 0.036807224_f32, 0.030674804_f32, 0.024541229_f32, 0.01840673_f32, 0.012271538_f32, 0.0061358847_f32,
];

const TRUE_PEAK_LANCZOS6_4X: [[f32; 12]; 4] = [
    [0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32],
    [-0.0014354679_f32, -0.005964536_f32, 0.01886881_f32, -0.040323425_f32, 0.07839814_f32, -0.16737191_f32, 0.89716655_f32, 0.29226214_f32, -0.11128735_f32, 0.056319434_f32, -0.02822333_f32, 0.011590847_f32],
    [-0.0037159007_f32, -0.0051899734_f32, 0.021181393_f32, -0.047830198_f32, 0.093747206_f32, -0.19063254_f32, 0.6279871_f32, 0.6279871_f32, -0.19063254_f32, 0.093747206_f32, -0.047830198_f32, 0.021181393_f32],
    [-0.0036006267_f32, -0.0016924222_f32, 0.011566606_f32, -0.028164305_f32, 0.056201648_f32, -0.1110546_f32, 0.2916509_f32, 0.8952902_f32, -0.16702187_f32, 0.07823417_f32, -0.040239092_f32, 0.018829346_f32],
];

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_fft_radix2(re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = re.len();
        if n <= 1 || !n.is_power_of_two() {
            return;
        }
        let mut j = 0_usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
        let mut len = 2_usize;
        while len <= n {
            let ang = sign * 2.0 * core::f32::consts::PI / len as f32;
            let wlen_r = cosf(ang);
            let wlen_i = sinf(ang);
            let half = len >> 1;
            for start in (0..n).step_by(len) {
                let mut wr = 1.0_f32;
                let mut wi = 0.0_f32;
                for k in 0..half {
                    let i0 = start + k;
                    let i1 = i0 + half;
                    let tr = re[i1] * wr - im[i1] * wi;
                    let ti = re[i1] * wi + im[i1] * wr;
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                    let next_wr = wr * wlen_r - wi * wlen_i;
                    wi = wr * wlen_i + wi * wlen_r;
                    wr = next_wr;
                }
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / n as f32;
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    fn ref_spectral_suppress(buf: &mut [[f32; 2]], threshold_db: f32, reduction_db: f32) {
        const N: usize = 64;
        let thresh_mag = db_to_linear(threshold_db) * (N as f32 * 0.5);
        let floor_gain = db_to_linear(-absf(reduction_db));
        for chunk in buf.chunks_mut(N) {
            let len = chunk.len();
            let mut re_l = [0.0_f32; N];
            let mut im_l = [0.0_f32; N];
            let mut re_r = [0.0_f32; N];
            let mut im_r = [0.0_f32; N];
            for (i, s) in chunk.iter().enumerate() {
                re_l[i] = s[0];
                re_r[i] = s[1];
            }
            ref_fft_radix2(&mut re_l, &mut im_l, false);
            ref_fft_radix2(&mut re_r, &mut im_r, false);
            for k in 0..N {
                let mag_l = crate::math::sqrtf(re_l[k] * re_l[k] + im_l[k] * im_l[k]);
                let gain_l = if mag_l < thresh_mag { floor_gain } else { 1.0 };
                re_l[k] *= gain_l;
                im_l[k] *= gain_l;
                let mag_r = crate::math::sqrtf(re_r[k] * re_r[k] + im_r[k] * im_r[k]);
                let gain_r = if mag_r < thresh_mag { floor_gain } else { 1.0 };
                re_r[k] *= gain_r;
                im_r[k] *= gain_r;
            }
            ref_fft_radix2(&mut re_l, &mut im_l, true);
            ref_fft_radix2(&mut re_r, &mut im_r, true);
            for i in 0..len {
                chunk[i][0] = re_l[i];
                chunk[i][1] = re_r[i];
            }
        }
    }

    #[test]
    fn fft_radix2_parity_all_powers_of_two() {
        for &n in &[2_usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            let mut re_fast = vec![0.0_f32; n];
            let mut im_fast = vec![0.0_f32; n];
            for i in 0..n {
                re_fast[i] = sinf(i as f32 * 0.37) + 0.25 * cosf(i as f32 * 1.13);
                im_fast[i] = cosf(i as f32 * 0.23) - 0.15 * sinf(i as f32 * 0.71);
            }
            let orig_re = re_fast.clone();
            let orig_im = im_fast.clone();
            let mut re_ref = re_fast.clone();
            let mut im_ref = im_fast.clone();

            fft_radix2(&mut re_fast, &mut im_fast, false);
            ref_fft_radix2(&mut re_ref, &mut im_ref, false);

            let max_fwd = re_fast
                .iter()
                .zip(&re_ref)
                .chain(im_fast.iter().zip(&im_ref))
                .map(|(a, b)| absf(a - b))
                .fold(0.0_f32, f32::max);
            let tol = (n as f32) * 1e-5;
            assert!(max_fwd <= tol, "n={n} forward max_err={max_fwd} tol={tol}");

            fft_radix2(&mut re_fast, &mut im_fast, true);
            let max_rt = re_fast
                .iter()
                .zip(&orig_re)
                .chain(im_fast.iter().zip(&orig_im))
                .map(|(a, b)| absf(a - b))
                .fold(0.0_f32, f32::max);
            assert!(max_rt <= 1e-5, "n={n} roundtrip max_err={max_rt}");
        }
    }

    #[test]
    fn spectral_suppress_packed_fft_parity() {
        for &len in &[0_usize, 1, 17, 64, 150, 512] {
            let mut fast = vec![[0.0_f32; 2]; len];
            for (i, slot) in fast.iter_mut().enumerate() {
                let t = i as f32 / 48_000.0;
                let l = 0.35 * sinf(2.0 * core::f32::consts::PI * 750.0 * t)
                    + 0.004 * cosf(i as f32 * 1.9);
                let r = 0.25 * cosf(2.0 * core::f32::consts::PI * 1500.0 * t)
                    + 0.003 * sinf(i as f32 * 2.3);
                *slot = [l, r];
            }
            let mut reference = fast.clone();
            let mut rt = AudioFilterRuntime::default();
            apply_spectral_suppress(&mut fast, &mut rt, -35.0, 18.0);
            ref_spectral_suppress(&mut reference, -35.0, 18.0);

            let max_err = fast
                .iter()
                .zip(&reference)
                .map(|(a, b)| absf(a[0] - b[0]).max(absf(a[1] - b[1])))
                .fold(0.0_f32, f32::max);
            assert!(max_err <= 1e-5, "len={len} spectral suppress max_err={max_err}");
        }
    }

    #[test]
    fn true_peak_polyphase_lut_parity() {
        let hist = [
            0.12_f32, -0.45, 0.78, -0.22, 0.51, -0.89, 0.67, 0.31, -0.64, 0.18, -0.09, 0.42,
        ];
        for phase in 0..4_usize {
            let got = true_peak_polyphase_eval(&hist, phase);
            let want = if phase == 0 {
                hist[6]
            } else {
                let frac = phase as f32 * 0.25;
                let mut sum = 0.0_f32;
                let mut wsum = 0.0_f32;
                for (k, &s) in hist.iter().enumerate() {
                    let t = (6.0 - k as f32) + frac;
                    let w = if absf(t) < 1e-6 {
                        1.0
                    } else {
                        let pt = core::f32::consts::PI * t;
                        (sinf(pt) / pt) * (sinf(pt / 6.0) / (pt / 6.0))
                    };
                    sum += s * w;
                    wsum += w;
                }
                sum / wsum
            };
            assert!(absf(got - want) <= 1e-6, "phase={phase} got={got} want={want}");
        }
    }
}
