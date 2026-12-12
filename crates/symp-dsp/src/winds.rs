//! Project SYMP — SYMP-Class Expressive Solo Brass & Woodwind Suite.
//!
//! Built on the 48-Harmonic Phase-Synchronous (Chebyshev recurrence) + Stationary
//! 64-Bin Acoustic Formant Envelope + 16-Band ZDF-SVF Shaped Breath Noise +
//! Physical Articulation architecture:
//!
//! 1. `SympTromboneEngine` — Tenor Bass Trombone with continuous slide glissando,
//!    startup lip-lock scoop, tongued attack chiff, 26 Hz flutter tongue, 34 Hz
//!    throat growl, cuivré flare, and `NoMute / Straight / Cup / Harmon` mutes.
//! 2. `SympTrumpetEngine` — Solo Bb Trumpet with crisp valve transition gesture,
//!    golden cuivré harmonic bloom, stem-out jazz mute (~1.9 kHz nasal peak +
//!    metallic bite), flutter tongue, growl, and breath noise.
//! 3. `SympSaxEngine` — Full SYMP expressive Tenor Saxophone built directly on
//!    the CC0 VCSL `TENOR_SAX_MODEL` with flutter, growl, formant shift, breath
//!    noise, padded key-click noise, even/odd harmonic structure, octave overblow,
//!    and Listening Room FDN.
//!
//! Strict real-time invariants:
//! - Zero heap allocations inside `process()` (and zero in `new()`).
//! - Sample-rate invariant (`set_sample_rate` & `reset`), peak <= 1.0, 0 NaNs/Infs.
//! - Bit-deterministic across identical replays.

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, ParamId, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument,
};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::sms::{SmsModelData, ENV_BINS, ENV_FMAX, ENV_FMIN, NOISE_BANDS, TENOR_SAX_MODEL};
use crate::space::{soft_limit, FdnSpace};

const MAX_HARMONICS: usize = 48;

// ============================================================================
// Sample-Rate-Invariant Helpers
// ============================================================================

/// Exact sample-rate-invariant exponential decay per sample: `exp(-1 / (tau_s * fs))`.
#[inline]
fn sr_decay(tau_s: f32, fs: f32) -> f32 {
    (-1.0 / (tau_s.max(1e-5) * fs.max(8000.0))).exp()
}

/// Sample-rate-invariant 1-pole low-pass pole coefficient `exp(-2 * pi * fc / fs)`.
#[inline]
fn lp_pole(fc_hz: f32, fs: f32) -> f32 {
    let f = fc_hz.clamp(2.0, fs * 0.45);
    (-TAU * f / fs.max(8000.0)).exp().clamp(0.0, 0.99995)
}

// ============================================================================
// Stationary 64-Bin Acoustic Formant & 16-Band Breath Noise Models
// ============================================================================

/// Tenor Bass Trombone stationary 64-bin log-frequency formant envelope (80 Hz .. 12 kHz):
/// - `pp`: round, dark, warm fundamental & low-mid emphasis (100-350 Hz)
/// - `mf`: warm orchestral brass body with developing 1.1 kHz presence
/// - `ff`: heroic cuivré bloom around 450 Hz (bin ~22), 1.1 kHz (bin ~33), and 2.2 kHz (bin ~42)
const TROMBONE_MODEL: SmsModelData = SmsModelData {
    env_pp: [
        0.520, 0.560, 0.605, 0.650, 0.695, 0.740, 0.785, 0.825,
        0.860, 0.890, 0.915, 0.930, 0.935, 0.925, 0.900, 0.860,
        0.805, 0.740, 0.665, 0.590, 0.520, 0.460, 0.405, 0.350,
        0.295, 0.245, 0.200, 0.162, 0.130, 0.104, 0.084, 0.068,
        0.056, 0.047, 0.040, 0.033, 0.027, 0.022, 0.018, 0.014,
        0.011, 0.009, 0.007, 0.006, 0.005, 0.004, 0.003, 0.0025,
        0.0020, 0.0016, 0.0013, 0.0010, 0.0008, 0.0006, 0.0005, 0.0004,
        0.0003, 0.0003, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002,
    ],
    env_mf: [
        0.440, 0.475, 0.515, 0.560, 0.605, 0.655, 0.705, 0.755,
        0.805, 0.850, 0.890, 0.925, 0.950, 0.965, 0.970, 0.960,
        0.940, 0.915, 0.885, 0.860, 0.840, 0.825, 0.800, 0.755,
        0.695, 0.630, 0.565, 0.505, 0.455, 0.415, 0.388, 0.372,
        0.368, 0.365, 0.345, 0.310, 0.270, 0.232, 0.198, 0.172,
        0.155, 0.145, 0.134, 0.115, 0.094, 0.074, 0.058, 0.045,
        0.034, 0.026, 0.019, 0.014, 0.010, 0.0075, 0.0055, 0.0040,
        0.0030, 0.0022, 0.0016, 0.0012, 0.0009, 0.0007, 0.0005, 0.0004,
    ],
    env_ff: [
        0.340, 0.370, 0.405, 0.445, 0.490, 0.535, 0.585, 0.635,
        0.685, 0.735, 0.785, 0.830, 0.870, 0.905, 0.935, 0.955,
        0.965, 0.970, 0.975, 0.985, 1.000, 1.015, 1.010, 0.965,
        0.895, 0.815, 0.740, 0.675, 0.630, 0.610, 0.625, 0.665,
        0.720, 0.755, 0.735, 0.675, 0.595, 0.515, 0.455, 0.425,
        0.430, 0.455, 0.450, 0.400, 0.335, 0.270, 0.212, 0.165,
        0.125, 0.092, 0.068, 0.049, 0.035, 0.025, 0.018, 0.013,
        0.0095, 0.0070, 0.0050, 0.0038, 0.0028, 0.0021, 0.0016, 0.0012,
    ],
    noise_pp: [
        0.460, 0.620, 0.540, 0.380, 0.250, 0.180, 0.145, 0.120,
        0.095, 0.075, 0.058, 0.044, 0.032, 0.022, 0.015, 0.010,
    ],
    noise_mf: [
        0.420, 0.580, 0.520, 0.400, 0.290, 0.220, 0.185, 0.160,
        0.135, 0.110, 0.088, 0.068, 0.050, 0.035, 0.024, 0.016,
    ],
    noise_ff: [
        0.380, 0.520, 0.490, 0.430, 0.350, 0.290, 0.255, 0.230,
        0.205, 0.175, 0.145, 0.115, 0.088, 0.062, 0.042, 0.028,
    ],
    noise_ratio_pp: 0.018,
    noise_ratio_mf: 0.012,
    noise_ratio_ff: 0.016,
};

/// Solo Bb Trumpet stationary 64-bin log-frequency formant envelope (80 Hz .. 12 kHz):
/// - `pp`: velvety, warm fluegel-like core (250-900 Hz, smooth rolloff)
/// - `mf`: focused golden concert trumpet (600-1800 Hz presence)
/// - `ff`: brilliant brass flare around 1.2 kHz (bin ~34), 2.6 kHz (bin ~44), and 4.2 kHz (bin ~50)
const TRUMPET_MODEL: SmsModelData = SmsModelData {
    env_pp: [
        0.120, 0.140, 0.165, 0.195, 0.230, 0.270, 0.315, 0.365,
        0.420, 0.480, 0.545, 0.610, 0.675, 0.735, 0.790, 0.835,
        0.870, 0.895, 0.905, 0.900, 0.880, 0.845, 0.800, 0.745,
        0.680, 0.610, 0.535, 0.460, 0.390, 0.325, 0.270, 0.222,
        0.182, 0.150, 0.124, 0.102, 0.084, 0.068, 0.055, 0.044,
        0.035, 0.028, 0.022, 0.018, 0.014, 0.011, 0.0085, 0.0065,
        0.0050, 0.0038, 0.0028, 0.0021, 0.0016, 0.0012, 0.0009, 0.0007,
        0.0005, 0.0004, 0.0003, 0.0003, 0.0002, 0.0002, 0.0002, 0.0002,
    ],
    env_mf: [
        0.095, 0.112, 0.132, 0.156, 0.185, 0.220, 0.260, 0.305,
        0.355, 0.410, 0.470, 0.535, 0.600, 0.665, 0.725, 0.780,
        0.830, 0.870, 0.900, 0.920, 0.930, 0.930, 0.920, 0.900,
        0.870, 0.835, 0.795, 0.755, 0.715, 0.680, 0.655, 0.640,
        0.635, 0.635, 0.625, 0.595, 0.545, 0.485, 0.425, 0.370,
        0.328, 0.300, 0.285, 0.275, 0.258, 0.228, 0.192, 0.158,
        0.132, 0.114, 0.098, 0.078, 0.058, 0.042, 0.030, 0.021,
        0.015, 0.010, 0.0072, 0.0050, 0.0035, 0.0025, 0.0018, 0.0013,
    ],
    env_ff: [
        0.075, 0.088, 0.105, 0.125, 0.150, 0.178, 0.212, 0.250,
        0.295, 0.345, 0.400, 0.460, 0.525, 0.590, 0.655, 0.715,
        0.770, 0.815, 0.850, 0.875, 0.890, 0.895, 0.895, 0.890,
        0.880, 0.870, 0.865, 0.870, 0.885, 0.910, 0.945, 0.985,
        1.020, 1.045, 1.050, 1.015, 0.945, 0.855, 0.770, 0.705,
        0.675, 0.685, 0.725, 0.765, 0.770, 0.715, 0.625, 0.545,
        0.505, 0.515, 0.505, 0.440, 0.345, 0.255, 0.180, 0.125,
        0.085, 0.058, 0.039, 0.026, 0.018, 0.012, 0.0085, 0.0060,
    ],
    noise_pp: [
        0.180, 0.280, 0.360, 0.340, 0.280, 0.230, 0.195, 0.170,
        0.150, 0.130, 0.110, 0.088, 0.068, 0.050, 0.034, 0.022,
    ],
    noise_mf: [
        0.150, 0.240, 0.320, 0.330, 0.290, 0.260, 0.240, 0.220,
        0.200, 0.180, 0.155, 0.128, 0.100, 0.074, 0.052, 0.034,
    ],
    noise_ff: [
        0.130, 0.210, 0.280, 0.310, 0.300, 0.290, 0.285, 0.280,
        0.270, 0.250, 0.225, 0.192, 0.155, 0.118, 0.085, 0.058,
    ],
    noise_ratio_pp: 0.015,
    noise_ratio_mf: 0.011,
    noise_ratio_ff: 0.017,
};

// ============================================================================
// 16-Band Sample-Rate-Invariant ZDF-SVF Shaped Breath Noise Bank
// ============================================================================

#[derive(Clone)]
struct SympNoiseBank {
    a1: [f32; NOISE_BANDS],
    a2: [f32; NOISE_BANDS],
    a3: [f32; NOISE_BANDS],
    k: [f32; NOISE_BANDS],
    ic1: [f32; NOISE_BANDS],
    ic2: [f32; NOISE_BANDS],
}

impl SympNoiseBank {
    fn new(sample_rate: f32) -> Self {
        let mut bank = Self {
            a1: [0.0; NOISE_BANDS],
            a2: [0.0; NOISE_BANDS],
            a3: [0.0; NOISE_BANDS],
            k: [0.0; NOISE_BANDS],
            ic1: [0.0; NOISE_BANDS],
            ic2: [0.0; NOISE_BANDS],
        };
        bank.set_sample_rate(sample_rate);
        bank
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        let fmin = 120.0_f32;
        let fmax = 10_000.0_f32.min(fs * 0.42);
        let log_min = fmin.ln();
        let log_max = fmax.ln();
        for b in 0..NOISE_BANDS {
            let frac = b as f32 / (NOISE_BANDS - 1) as f32;
            let fc = (log_min + frac * (log_max - log_min)).exp();
            let q = 3.2_f32;
            let g = (PI * fc / fs).tan();
            let k = 1.0 / q;
            let a1 = 1.0 / (1.0 + g * (g + k));
            self.a1[b] = a1;
            self.a2[b] = g * a1;
            self.a3[b] = g * g * a1;
            self.k[b] = k;
        }
    }

    fn clear(&mut self) {
        self.ic1.fill(0.0);
        self.ic2.fill(0.0);
    }

    #[inline]
    fn process(&mut self, white: f32, weights: &[f32; NOISE_BANDS]) -> f32 {
        let mut sum = 0.0_f32;
        for b in 0..NOISE_BANDS {
            let v3 = white - self.ic2[b];
            let v1 = self.a1[b] * self.ic1[b] + self.a2[b] * v3;
            let v2 = self.ic2[b] + self.a2[b] * self.ic1[b] + self.a3[b] * v3;
            self.ic1[b] = 2.0 * v1 - self.ic1[b];
            self.ic2[b] = 2.0 * v2 - self.ic2[b];
            sum += (v1 * self.k[b]) * weights[b];
        }
        sum
    }
}

/// Evaluate a stationary 64-bin log-frequency formant envelope at `f_hz` and `dyn_level` in `[0, 1]`.
#[inline]
fn eval_formant_envelope(
    model: &SmsModelData,
    f_hz: f32,
    dyn_level: f32,
    log_fmin: f32,
    inv_log_span: f32,
) -> f32 {
    let pos = ((f_hz.max(ENV_FMIN).ln() - log_fmin) * inv_log_span)
        .clamp(0.0, (ENV_BINS - 2) as f32);
    let idx = pos as usize;
    let frac = pos - idx as f32;

    let (e0, e1) = if dyn_level <= 0.5 {
        let t = dyn_level * 2.0;
        let a0 = model.env_pp[idx] + t * (model.env_mf[idx] - model.env_pp[idx]);
        let a1 = model.env_pp[idx + 1] + t * (model.env_mf[idx + 1] - model.env_pp[idx + 1]);
        (a0, a1)
    } else {
        let t = (dyn_level - 0.5) * 2.0;
        let a0 = model.env_mf[idx] + t * (model.env_ff[idx] - model.env_mf[idx]);
        let a1 = model.env_mf[idx + 1] + t * (model.env_ff[idx + 1] - model.env_mf[idx + 1]);
        (a0, a1)
    };
    e0 + frac * (e1 - e0)
}

/// Interpolate 16-band noise weights and base noise ratio for `dyn_level` in `[0, 1]`.
#[inline]
fn update_noise_weights(
    model: &SmsModelData,
    dyn_level: f32,
    out_w: &mut [f32; NOISE_BANDS],
) -> f32 {
    if dyn_level <= 0.5 {
        let t = dyn_level * 2.0;
        for b in 0..NOISE_BANDS {
            out_w[b] = model.noise_pp[b] + t * (model.noise_mf[b] - model.noise_pp[b]);
        }
        model.noise_ratio_pp + t * (model.noise_ratio_mf - model.noise_ratio_pp)
    } else {
        let t = (dyn_level - 0.5) * 2.0;
        for b in 0..NOISE_BANDS {
            out_w[b] = model.noise_mf[b] + t * (model.noise_ff[b] - model.noise_mf[b]);
        }
        model.noise_ratio_mf + t * (model.noise_ratio_ff - model.noise_ratio_mf)
    }
}

// ============================================================================
// Shared Brass Types, Mute Filter Stage & Core Brass Voice
// ============================================================================

/// Physical acoustic brass mute selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrassMuteMode {
    NoMute,
    Straight,
    Cup,
    Harmon,
}

/// Unified SYMP physical-modeling expressive brass control panel shared by Trombone & Trumpet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SympBrassParams {
    /// Dynamic breath expression (CC11, `0.0..=1.0`).
    pub expression: f32,
    /// Vibrato depth (CC1, `0.0..=1.0`).
    pub vibrato_depth: f32,
    /// Vibrato LFO rate in Hz (`2.0..=9.0`, default `5.0`).
    pub vibrato_rate: f32,
    /// 26 Hz flutter-tongue trill intensity (`0.0..=1.0`).
    pub flutter_tongue: f32,
    /// 34 Hz throat growl intensity (`0.0..=1.0`).
    pub growl: f32,
    /// Air / embouchure breath noise level (`0.0..=1.0`).
    pub breath_noise: f32,
    /// Acoustic mute type (`NoMute`, `Straight`, `Cup`, `Harmon`).
    pub mute_mode: BrassMuteMode,
    /// Continuous mute morph / Harmon wah-stem opening (`0.0..=1.0`).
    pub mute_control: f32,
    /// Continuous trombone slide glissando / valve transition time in ms (`8.0..=400.0`).
    pub slide_time_ms: f32,
    /// Concert room / plate ambience wet mix (`0.0..=1.0`).
    pub room_mix: f32,
}

impl Default for SympBrassParams {
    fn default() -> Self {
        Self {
            expression: 0.74,
            vibrato_depth: 0.22,
            vibrato_rate: 5.0,
            flutter_tongue: 0.0,
            growl: 0.0,
            breath_noise: 0.24,
            mute_mode: BrassMuteMode::NoMute,
            mute_control: 0.5,
            slide_time_ms: 48.0,
            room_mix: 0.26,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrassInstrumentKind {
    Trombone,
    Trumpet,
}

/// Multi-mode acoustic brass mute formant filter stage (`CytomicSvf` + `Adaa1Tanh`).
#[derive(Clone)]
struct BrassMuteStage {
    hp: CytomicSvf,
    lp: CytomicSvf,
    notch: CytomicSvf,
    formant_a: CytomicSvf,
    formant_b: CytomicSvf,
    bite_sat: Adaa1Tanh,
}

impl BrassMuteStage {
    fn new() -> Self {
        Self {
            hp: CytomicSvf::new(),
            lp: CytomicSvf::new(),
            notch: CytomicSvf::new(),
            formant_a: CytomicSvf::new(),
            formant_b: CytomicSvf::new(),
            bite_sat: Adaa1Tanh::new(),
        }
    }

    fn clear(&mut self) {
        self.hp.clear();
        self.lp.clear();
        self.notch.clear();
        self.formant_a.clear();
        self.formant_b.clear();
        self.bite_sat.clear();
    }

    #[inline]
    fn process(
        &mut self,
        x: f32,
        mode: BrassMuteMode,
        ctrl: f32,
        kind: BrassInstrumentKind,
        sample_rate: f32,
    ) -> f32 {
        let c = ctrl.clamp(0.0, 1.0);
        match mode {
            BrassMuteMode::NoMute => x,
            BrassMuteMode::Straight => {
                // Bright metallic aluminum straight mute:
                // Preserves low trombone fundamentals while adding signature mid-band notch + bright upper peaks.
                let (hp_fc, notch_fc, peak_a, peak_b, lp_fc) = match kind {
                    BrassInstrumentKind::Trombone => (
                        165.0 + 75.0 * c,
                        860.0 + 180.0 * c,
                        2050.0 + 550.0 * c,
                        3400.0 + 600.0 * c,
                        6800.0 + 2200.0 * c,
                    ),
                    BrassInstrumentKind::Trumpet => (
                        310.0 + 130.0 * c,
                        1150.0 + 220.0 * c,
                        2750.0 + 650.0 * c,
                        4600.0 + 750.0 * c,
                        8400.0 + 2400.0 * c,
                    ),
                };
                let thin = self.hp.process(x, hp_fc, 0.72, SvfMode::Hp12, sample_rate);
                let hollowed =
                    0.58 * self.notch.process(thin, notch_fc, 2.3, SvfMode::Notch, sample_rate)
                        + 0.42 * thin;
                let p1 = self.formant_a.process(hollowed, peak_a, 2.3, SvfMode::Bp12, sample_rate);
                let p2 = self.formant_b.process(hollowed, peak_b, 2.8, SvfMode::Bp12, sample_rate);
                let metal =
                    self.bite_sat.process((hollowed * 0.56 + p1 * 1.12 + p2 * 0.78) * 1.22);
                self.lp.process(metal, lp_fc, 0.75, SvfMode::Lp12, sample_rate) * 0.88
            }
            BrassMuteMode::Cup => {
                // Dark velvety jazz cup mute: gentle HP, warm low-mid body, upper-mid dip, smooth LP rolloff.
                let (hp_fc, body_fc, dip_fc, lp_fc) = match kind {
                    BrassInstrumentKind::Trombone => (
                        95.0 + 40.0 * c,
                        620.0 + 240.0 * c,
                        1480.0 + 320.0 * c,
                        1150.0 + 1050.0 * c,
                    ),
                    BrassInstrumentKind::Trumpet => (
                        180.0 + 60.0 * c,
                        920.0 + 320.0 * c,
                        2100.0 + 400.0 * c,
                        1450.0 + 1350.0 * c,
                    ),
                };
                let clean = self.hp.process(x, hp_fc, 0.70, SvfMode::Hp12, sample_rate);
                let scooped =
                    0.45 * self.notch.process(clean, dip_fc, 2.0, SvfMode::Notch, sample_rate)
                        + 0.55 * clean;
                let dark = self.lp.process(scooped, lp_fc, 0.76, SvfMode::Lp24, sample_rate);
                let warmth = self.formant_a.process(dark, body_fc, 1.5, SvfMode::Bp12, sample_rate);
                (dark * 0.78 + warmth * 0.52) * 0.96
            }
            BrassMuteMode::Harmon => {
                // Classic jazz Harmon / wah-stem mute:
                // Exponential wah sweep from closed dark peak through stem-out ~1.9 kHz sweet spot to bright open wah.
                let (hp_fc, nasal_fc, bite_fc, lp_fc) = match kind {
                    BrassInstrumentKind::Trombone => (
                        220.0 + 110.0 * c,
                        680.0 * 2.85_f32.powf(c),
                        1650.0 * 1.90_f32.powf(c),
                        1600.0 * 4.20_f32.powf(c),
                    ),
                    BrassInstrumentKind::Trumpet => (
                        360.0 + 160.0 * c,
                        1050.0 * 2.45_f32.powf(c),
                        2400.0 * 1.85_f32.powf(c),
                        2200.0 * 3.80_f32.powf(c),
                    ),
                };
                let thin = self.hp.process(x, hp_fc, 0.82, SvfMode::Hp12, sample_rate);
                let nasal = self.formant_a.process(thin, nasal_fc, 3.8, SvfMode::Bp12, sample_rate);
                let zing = self.formant_b.process(thin, bite_fc, 3.0, SvfMode::Bp12, sample_rate);
                let driven =
                    self.bite_sat.process((thin * 0.24 + nasal * 1.58 + zing * 0.90) * 1.38);
                let gain = 0.84 + 0.14 * c;
                self.lp.process(driven, lp_fc, 0.76, SvfMode::Lp12, sample_rate) * gain
            }
        }
    }
}

/// Core 48-harmonic SYMP Brass Voice powering both `SympTromboneEngine` and `SympTrumpetEngine`.
#[derive(Clone)]
struct SympBrassVoice {
    sample_rate: f32,
    kind: BrassInstrumentKind,
    model: SmsModelData,
    seed: u64,
    rng: DetRng,
    noise_bank: SympNoiseBank,
    mute_stage: BrassMuteStage,
    tone_svf: CytomicSvf,
    cuivre_sat: Adaa1Tanh,
    valve_click_svf: CytomicSvf,
    dc_blocker: SrDcBlocker,

    log_fmin: f32,
    inv_log_span: f32,

    // Smoothers for continuous controls
    expr_sm: Smoother,
    vib_depth_sm: Smoother,
    vib_rate_sm: Smoother,
    flutter_sm: Smoother,
    growl_sm: Smoother,
    breath_sm: Smoother,
    mute_ctrl_sm: Smoother,
    room_sm: Smoother,

    // Pitch, phase & physical articulation state
    phase: f32,
    active_note: Option<u8>,
    target_midi: f32,
    pitch_sm: Smoother,
    pitch_bend_semi: f32,
    note_velocity: f32,
    breath_env: Smoother,
    scoop_env: f32,
    chiff_env: f32,
    valve_dip_env: f32,
    valve_click_env: f32,
    vibrato_phase: f32,
    vibrato_onset: f32,
    flutter_phase: f32,
    growl_phase: f32,
    human_drift_lp: f32,
    cached_noise_w: [f32; NOISE_BANDS],
}

impl SympBrassVoice {
    fn new(
        sample_rate: f32,
        kind: BrassInstrumentKind,
        model: SmsModelData,
        params: SympBrassParams,
        seed: u64,
    ) -> Self {
        let fs = sample_rate.max(8000.0);
        let default_midi = match kind {
            BrassInstrumentKind::Trombone => 53.0, // F3
            BrassInstrumentKind::Trumpet => 65.0,  // F4
        };
        let log_fmin = ENV_FMIN.ln();
        let inv_log_span = (ENV_BINS - 1) as f32 / (ENV_FMAX.ln() - log_fmin);
        Self {
            sample_rate: fs,
            kind,
            model,
            seed,
            rng: DetRng::new(seed),
            noise_bank: SympNoiseBank::new(fs),
            mute_stage: BrassMuteStage::new(),
            tone_svf: CytomicSvf::new(),
            cuivre_sat: Adaa1Tanh::new(),
            valve_click_svf: CytomicSvf::new(),
            dc_blocker: SrDcBlocker::new(
                fs,
                match kind {
                    BrassInstrumentKind::Trombone => 14.0,
                    BrassInstrumentKind::Trumpet => 18.0,
                },
            ),
            log_fmin,
            inv_log_span,
            expr_sm: Smoother::new(params.expression.clamp(0.0, 1.0), 5.0, fs),
            vib_depth_sm: Smoother::new(params.vibrato_depth.clamp(0.0, 1.0), 8.0, fs),
            vib_rate_sm: Smoother::new(params.vibrato_rate.clamp(2.0, 9.0), 15.0, fs),
            flutter_sm: Smoother::new(params.flutter_tongue.clamp(0.0, 1.0), 10.0, fs),
            growl_sm: Smoother::new(params.growl.clamp(0.0, 1.0), 10.0, fs),
            breath_sm: Smoother::new(params.breath_noise.clamp(0.0, 1.0), 10.0, fs),
            mute_ctrl_sm: Smoother::new(params.mute_control.clamp(0.0, 1.0), 12.0, fs),
            room_sm: Smoother::new(params.room_mix.clamp(0.0, 1.0), 15.0, fs),
            phase: 0.0,
            active_note: None,
            target_midi: default_midi,
            pitch_sm: Smoother::new(default_midi, params.slide_time_ms.clamp(8.0, 400.0), fs),
            pitch_bend_semi: 0.0,
            note_velocity: 0.8,
            breath_env: Smoother::new(0.0, 26.0, fs),
            scoop_env: 0.0,
            chiff_env: 0.0,
            valve_dip_env: 0.0,
            valve_click_env: 0.0,
            vibrato_phase: 0.0,
            vibrato_onset: 0.0,
            flutter_phase: 0.0,
            growl_phase: 0.0,
            human_drift_lp: 0.0,
            cached_noise_w: model.noise_mf,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32, params: &SympBrassParams) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        self.noise_bank.set_sample_rate(fs);
        self.dc_blocker.set_sample_rate(
            fs,
            match self.kind {
                BrassInstrumentKind::Trombone => 14.0,
                BrassInstrumentKind::Trumpet => 18.0,
            },
        );
        self.expr_sm.set_time_ms(5.0, fs);
        self.vib_depth_sm.set_time_ms(8.0, fs);
        self.vib_rate_sm.set_time_ms(15.0, fs);
        self.flutter_sm.set_time_ms(10.0, fs);
        self.growl_sm.set_time_ms(10.0, fs);
        self.breath_sm.set_time_ms(10.0, fs);
        self.mute_ctrl_sm.set_time_ms(12.0, fs);
        self.room_sm.set_time_ms(15.0, fs);
        self.pitch_sm.set_time_ms(params.slide_time_ms.clamp(8.0, 400.0), fs);
        self.breath_env.set_time_ms(26.0, fs);
    }

    fn reset(&mut self, params: &SympBrassParams) {
        self.rng = DetRng::new(self.seed);
        self.noise_bank.clear();
        self.mute_stage.clear();
        self.tone_svf.clear();
        self.cuivre_sat.clear();
        self.valve_click_svf.clear();
        self.dc_blocker.clear();
        self.phase = 0.0;
        self.active_note = None;
        self.pitch_bend_semi = 0.0;
        self.breath_env.reset(0.0);
        self.scoop_env = 0.0;
        self.chiff_env = 0.0;
        self.valve_dip_env = 0.0;
        self.valve_click_env = 0.0;
        self.vibrato_phase = 0.0;
        self.vibrato_onset = 0.0;
        self.flutter_phase = 0.0;
        self.growl_phase = 0.0;
        self.human_drift_lp = 0.0;
        self.expr_sm.reset(params.expression.clamp(0.0, 1.0));
        self.vib_depth_sm.reset(params.vibrato_depth.clamp(0.0, 1.0));
        self.vib_rate_sm.reset(params.vibrato_rate.clamp(2.0, 9.0));
        self.flutter_sm.reset(params.flutter_tongue.clamp(0.0, 1.0));
        self.growl_sm.reset(params.growl.clamp(0.0, 1.0));
        self.breath_sm.reset(params.breath_noise.clamp(0.0, 1.0));
        self.mute_ctrl_sm.reset(params.mute_control.clamp(0.0, 1.0));
        self.room_sm.reset(params.room_mix.clamp(0.0, 1.0));
    }

    fn apply_targets(&mut self, params: &SympBrassParams) {
        self.expr_sm.set_target(params.expression.clamp(0.0, 1.0));
        self.vib_depth_sm.set_target(params.vibrato_depth.clamp(0.0, 1.0));
        self.vib_rate_sm.set_target(params.vibrato_rate.clamp(2.0, 9.0));
        self.flutter_sm.set_target(params.flutter_tongue.clamp(0.0, 1.0));
        self.growl_sm.set_target(params.growl.clamp(0.0, 1.0));
        self.breath_sm.set_target(params.breath_noise.clamp(0.0, 1.0));
        self.mute_ctrl_sm.set_target(params.mute_control.clamp(0.0, 1.0));
        self.room_sm.set_target(params.room_mix.clamp(0.0, 1.0));
    }

    fn note_on(&mut self, note: u8, velocity: f32, slide_time_ms: f32) {
        let was_active = self.active_note.is_some();
        self.active_note = Some(note);
        self.target_midi = note as f32;
        self.note_velocity = velocity.clamp(0.05, 1.0);

        if was_active {
            match self.kind {
                BrassInstrumentKind::Trombone => {
                    // Continuous trombone slide glissando: smooth long portamento with gentle air dip
                    let slide_ms = slide_time_ms.clamp(12.0, 400.0);
                    self.pitch_sm.set_time_ms(slide_ms, self.sample_rate);
                    self.pitch_sm.set_target(self.target_midi);
                    self.valve_dip_env = 0.42;
                    self.chiff_env = 0.18;
                    self.vibrato_onset *= 0.50;
                }
                BrassInstrumentKind::Trumpet => {
                    // Crisp Bb trumpet valve transition: fast pitch lock + half-valve dip + click
                    let valve_ms = (slide_time_ms * 0.35).clamp(6.0, 55.0);
                    self.pitch_sm.set_time_ms(valve_ms, self.sample_rate);
                    self.pitch_sm.set_target(self.target_midi);
                    self.valve_dip_env = 0.85;
                    self.valve_click_env = 1.0;
                    self.chiff_env = 0.32;
                    self.vibrato_onset *= 0.40;
                }
            }
        } else {
            self.pitch_sm.reset(self.target_midi);
            self.scoop_env = 1.0;
            self.chiff_env = 1.0;
            self.valve_dip_env = 0.0;
            self.valve_click_env = match self.kind {
                BrassInstrumentKind::Trombone => 0.15,
                BrassInstrumentKind::Trumpet => 0.55,
            };
            self.vibrato_onset = 0.0;
            let attack_ms = match self.kind {
                BrassInstrumentKind::Trombone => (46.0 - 28.0 * self.note_velocity).max(12.0),
                BrassInstrumentKind::Trumpet => (28.0 - 18.0 * self.note_velocity).max(6.0),
            };
            self.breath_env.set_time_ms(attack_ms, self.sample_rate);
        }
        self.breath_env.set_target(1.0);
    }

    fn note_off(&mut self, note: u8) {
        if self.active_note == Some(note) {
            self.active_note = None;
            let rel_ms = match self.kind {
                BrassInstrumentKind::Trombone => 62.0,
                BrassInstrumentKind::Trumpet => 44.0,
            };
            self.breath_env.set_time_ms(rel_ms, self.sample_rate);
            self.breath_env.set_target(0.0);
        }
    }

    #[inline]
    fn process_sample(&mut self, mute_mode: BrassMuteMode) -> (f32, f32) {
        let fs = self.sample_rate;
        let expr = self.expr_sm.next();
        let vib_depth = self.vib_depth_sm.next();
        let vib_rate = self.vib_rate_sm.next();
        let flutter = self.flutter_sm.next();
        let growl = self.growl_sm.next();
        let breath_amt = self.breath_sm.next();
        let mute_ctrl = self.mute_ctrl_sm.next();
        let room_mix = self.room_sm.next();

        let white = self.rng.next_bipolar();
        let drift_pole = lp_pole(1.5, fs);
        self.human_drift_lp = drift_pole * self.human_drift_lp + (1.0 - drift_pole) * white;
        let human_drift = (self.human_drift_lp * 14.0).clamp(-1.0, 1.0);

        // Sample-rate-invariant articulation envelopes
        let scoop_tau = match self.kind {
            BrassInstrumentKind::Trombone => 0.042,
            BrassInstrumentKind::Trumpet => 0.024,
        };
        self.scoop_env *= sr_decay(scoop_tau, fs);
        self.chiff_env *= sr_decay(0.020, fs);
        self.valve_dip_env *= sr_decay(0.022, fs);
        self.valve_click_env *= sr_decay(0.0035, fs);

        // Delayed lip/slide vibrato onset
        if self.active_note.is_some() {
            self.vibrato_onset = (self.vibrato_onset + 1.0 / (0.34 * fs)).min(1.0);
        } else {
            self.vibrato_onset = (self.vibrato_onset - 1.0 / (0.09 * fs)).max(0.0);
        }
        self.vibrato_phase += (vib_rate + 0.18 * human_drift) / fs;
        if self.vibrato_phase >= 1.0 {
            self.vibrato_phase -= 1.0;
        }
        let vib_wave = (self.vibrato_phase * TAU).sin();
        let vib_env = self.vibrato_onset * self.vibrato_onset;
        let vib_semi = vib_wave * vib_depth * 0.24 * vib_env;

        // Zero-mean Flutter Tongue (crisp rolled-tongue chop without loudness/pitch droop)
        let fl_base_hz = match self.kind {
            BrassInstrumentKind::Trombone => 24.2,
            BrassInstrumentKind::Trumpet => 30.5,
        };
        self.flutter_phase += (fl_base_hz + 1.5 * human_drift) / fs;
        if self.flutter_phase >= 1.0 {
            self.flutter_phase -= 1.0;
        }
        let fl_cos = (self.flutter_phase * TAU).cos();
        let fl_pulse = (0.5 - 0.5 * fl_cos).powf(1.4);
        let fl_centered = fl_pulse - 0.435;
        let flutter_am = (1.0 - flutter * 0.62 * fl_centered).clamp(0.32, 1.35);

        // Zero-mean two-harmonic Throat Growl (vocal-cord roughness without pitch droop)
        let gr_base_hz = match self.kind {
            BrassInstrumentKind::Trombone => 43.9,
            BrassInstrumentKind::Trumpet => 68.0,
        };
        self.growl_phase += (gr_base_hz + 2.8 * human_drift) / fs;
        if self.growl_phase >= 1.0 {
            self.growl_phase -= 1.0;
        }
        let gr_phi = self.growl_phase * TAU;
        let gr_sig = 0.65 * gr_phi.sin() + 0.35 * (2.0 * gr_phi).sin();
        let growl_am = (1.0 + growl * 0.24 * gr_sig).clamp(0.55, 1.45);

        // Startup lip-lock scoop
        let scoop_depth = match self.kind {
            BrassInstrumentKind::Trombone => -0.34,
            BrassInstrumentKind::Trumpet => -0.18,
        };
        let midi_pitch = self.pitch_sm.next()
            + self.pitch_bend_semi
            + vib_semi
            + scoop_depth * self.scoop_env;

        let (f_lo, f_hi) = match self.kind {
            BrassInstrumentKind::Trombone => (41.0, 980.0),
            BrassInstrumentKind::Trumpet => (145.0, 2100.0),
        };
        let freq_hz = midi_note_to_hz(midi_pitch).clamp(f_lo, f_hi);

        self.phase += freq_hz / fs;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let phi = self.phase * TAU;

        let gate = self.breath_env.next();
        let valve_click_raw = self.valve_click_svf.process(
            white * self.valve_click_env,
            1950.0,
            2.4,
            SvfMode::Bp12,
            fs,
        );
        let valve_click = valve_click_raw * 0.035;

        let pre_mute = if gate < 1e-6 {
            // Keep draining mute_stage and dc_blocker so resonant mute tails decay naturally!
            valve_click
        } else {
            let valve_dip_scale = 1.0 - 0.24 * self.valve_dip_env;
            let breath_am = 1.0 + 0.028 * human_drift + 0.06 * vib_wave * vib_depth * vib_env;
            // Tongued attack momentarily pushes dynamics slightly brighter for authentic brass "ta"
            let dyn_level = (expr * (0.42 + 0.58 * self.note_velocity) * valve_dip_scale
                + 0.14 * self.chiff_env * self.note_velocity)
                .clamp(0.0, 1.0);
            let amp_env = gate * (0.16 + 0.84 * dyn_level) * breath_am * flutter_am * growl_am;

            // ====================================================================
            // 48-Harmonic Phase-Synchronous Bank (1 sin/cos + Chebyshev recurrence)
            // ====================================================================
            let c1 = phi.cos();
            let s1 = phi.sin();
            let two_c1 = 2.0 * c1;
            let nyquist_limit = fs * 0.45;

            let mut s_prev2 = 0.0_f32;
            let mut s_prev1 = s1;
            let mut harm_sum = 0.0_f32;

            let a1 = eval_formant_envelope(
                &self.model,
                freq_hz,
                dyn_level,
                self.log_fmin,
                self.inv_log_span,
            );
            harm_sum += a1 * s1;

            for k in 2..=MAX_HARMONICS {
                let fk = freq_hz * k as f32;
                if fk >= nyquist_limit {
                    break;
                }
                let s_k = two_c1 * s_prev1 - s_prev2;
                s_prev2 = s_prev1;
                s_prev1 = s_k;

                let a_k = eval_formant_envelope(
                    &self.model,
                    fk,
                    dyn_level,
                    self.log_fmin,
                    self.inv_log_span,
                );
                let nyq_taper = ((nyquist_limit - fk) / 1500.0).clamp(0.0, 1.0);
                harm_sum += a_k * nyq_taper * s_k;
            }

            // Nonlinear cuivré / shockwave brass flare & throat growl grit via ADAA1 tanh
            let cuivre_drive =
                1.0 + (dyn_level * dyn_level) * 1.18 + growl * 0.85 * gr_sig.abs();
            let brass_sat = self.cuivre_sat.process(harm_sum * 0.34 * cuivre_drive)
                / (0.72 + 0.28 * cuivre_drive);

            // Dynamic bell brightness filter scaling smoothly with expression (no frozen tone LP)
            let tone_fc = match self.kind {
                BrassInstrumentKind::Trombone => 1150.0 + 6800.0 * dyn_level.powf(1.35),
                BrassInstrumentKind::Trumpet => 1650.0 + 9800.0 * dyn_level.powf(1.25),
            };
            let brass_tone =
                self.tone_svf.process(brass_sat, tone_fc, 0.72, SvfMode::Lp12, fs);

            // ====================================================================
            // 16-Band Shaped Breath Noise + Velocity-Scaled Tongued Chiff
            // ====================================================================
            let base_nr = update_noise_weights(&self.model, dyn_level, &mut self.cached_noise_w);
            let shaped_noise = self.noise_bank.process(white, &self.cached_noise_w);
            let flutter_air = 1.0 + 0.65 * flutter * fl_pulse;
            let chiff_vel = self.chiff_env * (0.35 + 0.65 * self.note_velocity);
            let noise_gain =
                base_nr * (0.8 + 2.6 * breath_amt) * flutter_air + 0.095 * chiff_vel;

            (brass_tone + shaped_noise * noise_gain * 1.75) * amp_env + valve_click
        };

        let muted = self
            .mute_stage
            .process(pre_mute, mute_mode, mute_ctrl, self.kind, fs);
        let clean = self.dc_blocker.process(muted);

        if clean.is_finite() {
            (clean, room_mix)
        } else {
            self.cuivre_sat.clear();
            self.tone_svf.clear();
            self.mute_stage.clear();
            self.dc_blocker.clear();
            (0.0, room_mix)
        }
    }
}

// ============================================================================
// 1. SympTromboneEngine (Tenor Bass Trombone)
// ============================================================================

/// Factory presets for `SympTromboneEngine`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrombonePreset {
    pub name: &'static str,
    pub params: SympBrassParams,
}

impl TrombonePreset {
    /// Warm, heroic orchestral Tenor Bass Trombone with smooth slide & natural hall tail.
    pub fn orchestral_tenor() -> Self {
        Self {
            name: "Orchestral Tenor Trombone",
            params: SympBrassParams {
                expression: 0.78,
                vibrato_depth: 0.16,
                vibrato_rate: 4.8,
                flutter_tongue: 0.0,
                growl: 0.0,
                breath_noise: 0.22,
                mute_mode: BrassMuteMode::NoMute,
                mute_control: 0.5,
                slide_time_ms: 68.0,
                room_mix: 0.28,
            },
        }
    }

    /// Intimate jazz Harmon-muted trombone with expressive wah-stem color & subtle growl.
    pub fn harmon_jazz() -> Self {
        Self {
            name: "Harmon Jazz Trombone",
            params: SympBrassParams {
                expression: 0.72,
                vibrato_depth: 0.28,
                vibrato_rate: 5.3,
                flutter_tongue: 0.0,
                growl: 0.14,
                breath_noise: 0.30,
                mute_mode: BrassMuteMode::Harmon,
                mute_control: 0.58,
                slide_time_ms: 82.0,
                room_mix: 0.22,
            },
        }
    }
}

/// SYMP-Class Solo Tenor Bass Trombone Engine (48-Harmonic SMS + Slide + Mutes + Plate Room).
#[derive(Clone)]
pub struct SympTromboneEngine {
    params: SympBrassParams,
    voice: SympBrassVoice,
    room: Box<PlateReverb>,
}

impl SympTromboneEngine {
    pub fn new(sample_rate: f32, preset: TrombonePreset) -> Self {
        let fs = sample_rate.max(8000.0);
        Self {
            params: preset.params,
            voice: SympBrassVoice::new(
                fs,
                BrassInstrumentKind::Trombone,
                TROMBONE_MODEL,
                preset.params,
                0x5357_414D_5442_0001,
            ),
            room: Box::new(PlateReverb::new(fs)),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.voice.set_sample_rate(fs, &self.params);
        self.room.set_sample_rate(fs);
    }

    pub fn reset(&mut self) {
        self.voice.reset(&self.params);
        self.room.clear();
    }

    pub fn set_preset(&mut self, preset: TrombonePreset) {
        self.set_params(preset.params);
    }

    pub fn set_params(&mut self, params: SympBrassParams) {
        self.params = params;
        self.voice.apply_targets(&self.params);
    }

    pub fn params(&self) -> SympBrassParams {
        self.params
    }

    #[inline]
    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice.note_on(note, velocity, self.params.slide_time_ms);
            }
            SympEventKind::NoteOff { note } => self.voice.note_off(note),
            SympEventKind::PitchBend { semitones } => {
                self.voice.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.params.vibrato_depth = v,
                    2 | 11 => self.params.expression = v,
                    5 => self.params.slide_time_ms = 12.0 + 340.0 * v,
                    16 | 74 => self.params.mute_control = v,
                    17 | 71 => self.params.growl = v,
                    18 | 73 => self.params.flutter_tongue = v,
                    19 => self.params.breath_noise = v,
                    20 => {
                        self.params.mute_mode = if v < 0.25 {
                            BrassMuteMode::NoMute
                        } else if v < 0.50 {
                            BrassMuteMode::Straight
                        } else if v < 0.75 {
                            BrassMuteMode::Cup
                        } else {
                            BrassMuteMode::Harmon
                        };
                    }
                    91 => self.params.room_mix = v,
                    _ => {}
                }
                self.voice.apply_targets(&self.params);
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.params.growl = pressure.clamp(0.0, 1.0);
                self.voice.apply_targets(&self.params);
            }
            SympEventKind::ParamSet { id, norm } => {
                let v = norm.clamp(0.0, 1.0);
                match id {
                    ParamId::Expression => self.params.expression = v,
                    ParamId::VibratoDepth => self.params.vibrato_depth = v,
                    ParamId::VibratoRate => self.params.vibrato_rate = 3.2 + 4.4 * v,
                    ParamId::RosinNoise => self.params.breath_noise = v,
                    ParamId::Dispersion => self.params.growl = v,
                    ParamId::PortamentoMs => self.params.slide_time_ms = 12.0 + 340.0 * v,
                    ParamId::BodySize => self.params.mute_control = v,
                    ParamId::RoomMix => self.params.room_mix = v,
                    _ => {}
                }
                self.voice.apply_targets(&self.params);
            }
            _ => {}
        }
    }

    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let (mono, room_mix) = self.voice.process_sample(self.params.mute_mode);
            let (wet_l, wet_r) = self.room.process(mono, mono, 0.58, 0.42);
            let dry = 1.0 - room_mix * 0.34;
            out_l[i] = soft_limit(mono * dry + wet_l * room_mix * 0.72);
            out_r[i] = soft_limit(mono * dry + wet_r * room_mix * 0.72);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// 2. SympTrumpetEngine (Solo Bb Trumpet)
// ============================================================================

/// Factory presets for `SympTrumpetEngine`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrumpetPreset {
    pub name: &'static str,
    pub params: SympBrassParams,
}

impl TrumpetPreset {
    /// Golden orchestral / concert Bb Trumpet with crisp valves and brilliant ff flare.
    pub fn concert_bb() -> Self {
        Self {
            name: "Concert Bb Trumpet",
            params: SympBrassParams {
                expression: 0.78,
                vibrato_depth: 0.22,
                vibrato_rate: 5.4,
                flutter_tongue: 0.0,
                growl: 0.0,
                breath_noise: 0.20,
                mute_mode: BrassMuteMode::NoMute,
                mute_control: 0.5,
                slide_time_ms: 36.0,
                room_mix: 0.26,
            },
        }
    }

    /// Stem-out jazz mute Bb Trumpet: intimate ~1.9 kHz nasal peak + metallic bite.
    pub fn stem_out_jazz() -> Self {
        Self {
            name: "Stem-Out Jazz Trumpet",
            params: SympBrassParams {
                expression: 0.68,
                vibrato_depth: 0.14,
                vibrato_rate: 5.0,
                flutter_tongue: 0.0,
                growl: 0.04,
                breath_noise: 0.34,
                mute_mode: BrassMuteMode::Harmon,
                mute_control: 0.50,
                slide_time_ms: 32.0,
                room_mix: 0.24,
            },
        }
    }
}

/// SYMP-Class Solo Bb Trumpet Engine (48-Harmonic SMS + Valve Gesture + Mutes + Plate Room).
#[derive(Clone)]
pub struct SympTrumpetEngine {
    params: SympBrassParams,
    voice: SympBrassVoice,
    room: Box<PlateReverb>,
}

impl SympTrumpetEngine {
    pub fn new(sample_rate: f32, preset: TrumpetPreset) -> Self {
        let fs = sample_rate.max(8000.0);
        Self {
            params: preset.params,
            voice: SympBrassVoice::new(
                fs,
                BrassInstrumentKind::Trumpet,
                TRUMPET_MODEL,
                preset.params,
                0x5357_414D_5450_0002,
            ),
            room: Box::new(PlateReverb::new(fs)),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.voice.set_sample_rate(fs, &self.params);
        self.room.set_sample_rate(fs);
    }

    pub fn reset(&mut self) {
        self.voice.reset(&self.params);
        self.room.clear();
    }

    pub fn set_preset(&mut self, preset: TrumpetPreset) {
        self.set_params(preset.params);
    }

    pub fn set_params(&mut self, params: SympBrassParams) {
        self.params = params;
        self.voice.apply_targets(&self.params);
    }

    pub fn params(&self) -> SympBrassParams {
        self.params
    }

    #[inline]
    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice.note_on(note, velocity, self.params.slide_time_ms);
            }
            SympEventKind::NoteOff { note } => self.voice.note_off(note),
            SympEventKind::PitchBend { semitones } => {
                self.voice.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.params.vibrato_depth = v,
                    2 | 11 => self.params.expression = v,
                    5 => self.params.slide_time_ms = 12.0 + 180.0 * v,
                    16 | 74 => self.params.mute_control = v,
                    17 | 71 => self.params.growl = v,
                    18 | 73 => self.params.flutter_tongue = v,
                    19 => self.params.breath_noise = v,
                    20 => {
                        self.params.mute_mode = if v < 0.25 {
                            BrassMuteMode::NoMute
                        } else if v < 0.50 {
                            BrassMuteMode::Straight
                        } else if v < 0.75 {
                            BrassMuteMode::Cup
                        } else {
                            BrassMuteMode::Harmon
                        };
                    }
                    91 => self.params.room_mix = v,
                    _ => {}
                }
                self.voice.apply_targets(&self.params);
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.params.growl = pressure.clamp(0.0, 1.0);
                self.voice.apply_targets(&self.params);
            }
            SympEventKind::ParamSet { id, norm } => {
                let v = norm.clamp(0.0, 1.0);
                match id {
                    ParamId::Expression => self.params.expression = v,
                    ParamId::VibratoDepth => self.params.vibrato_depth = v,
                    ParamId::VibratoRate => self.params.vibrato_rate = 3.4 + 4.4 * v,
                    ParamId::RosinNoise => self.params.breath_noise = v,
                    ParamId::Dispersion => self.params.growl = v,
                    ParamId::PortamentoMs => self.params.slide_time_ms = 12.0 + 180.0 * v,
                    ParamId::BodySize => self.params.mute_control = v,
                    ParamId::RoomMix => self.params.room_mix = v,
                    _ => {}
                }
                self.voice.apply_targets(&self.params);
            }
            _ => {}
        }
    }

    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let (mono, room_mix) = self.voice.process_sample(self.params.mute_mode);
            let (wet_l, wet_r) = self.room.process(mono, mono, 0.52, 0.36);
            let dry = 1.0 - room_mix * 0.34;
            out_l[i] = soft_limit(mono * dry + wet_l * room_mix * 0.70);
            out_r[i] = soft_limit(mono * dry + wet_r * room_mix * 0.70);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// 3. SympSaxEngine (Full SYMP-Parity Tenor Saxophone on VCSL TENOR_SAX_MODEL)
// ============================================================================

/// Full SYMP expressive control panel for `SympSaxEngine`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SympSaxParams {
    /// Breath expression (CC11, `0.0..=1.0`).
    pub expression: f32,
    /// Jaw vibrato depth (CC1, `0.0..=1.0`).
    pub vibrato_depth: f32,
    /// Vibrato rate in Hz (`2.5..=8.5`, default `5.0`).
    pub vibrato_rate: f32,
    /// 26 Hz flutter-tongue modulation (`0.0..=1.0`).
    pub flutter: f32,
    /// 30 Hz jazz throat growl (`0.0..=1.0`).
    pub growl: f32,
    /// Stationary body formant shift (`-1.0..=1.0`; `0.0` = Tenor, `+` = brighter/smaller).
    pub formant_shift: f32,
    /// Sub-tone & reed breath noise (`0.0..=1.0`).
    pub breath_noise: f32,
    /// Padded mechanical key-click noise (`0.0..=1.0`).
    pub key_noise: f32,
    /// Even/odd harmonic balance (`-1.0..=1.0`; `-` = hollow odd, `0` = balanced, `+` = even brassy).
    pub harmonic_structure: f32,
    /// Octave register overblow control (`0.0..=1.0`; `>= 0.5` engages octave overblow).
    pub overblow: f32,
    /// Legato portamento glide time in ms (`8.0..=280.0`).
    pub portamento_ms: f32,
    /// Listening Room FDN wet mix (`0.0..=1.0`).
    pub room_mix: f32,
}

impl Default for SympSaxParams {
    fn default() -> Self {
        Self {
            expression: 0.74,
            vibrato_depth: 0.26,
            vibrato_rate: 5.0,
            flutter: 0.0,
            growl: 0.08,
            formant_shift: 0.0,
            breath_noise: 0.30,
            key_noise: 0.42,
            harmonic_structure: 0.0,
            overblow: 0.0,
            portamento_ms: 28.0,
            room_mix: 0.24,
        }
    }
}

/// Factory presets for `SympSaxEngine`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaxPreset {
    pub name: &'static str,
    pub params: SympSaxParams,
}

impl SaxPreset {
    /// Expressive smoky jazz Tenor Saxophone with warm throat growl & padded keys.
    pub fn tenor_jazz() -> Self {
        Self {
            name: "Tenor Jazz Sax",
            params: SympSaxParams {
                expression: 0.76,
                vibrato_depth: 0.28,
                vibrato_rate: 5.1,
                flutter: 0.0,
                growl: 0.12,
                formant_shift: 0.0,
                breath_noise: 0.32,
                key_noise: 0.45,
                harmonic_structure: 0.08,
                overblow: 0.0,
                portamento_ms: 32.0,
                room_mix: 0.26,
            },
        }
    }

    /// Intimate Ben Webster / Stan Getz subtone Tenor Saxophone with lush air & dark formants.
    pub fn tenor_subtone() -> Self {
        Self {
            name: "Tenor Subtone Sax",
            params: SympSaxParams {
                expression: 0.48,
                vibrato_depth: 0.34,
                vibrato_rate: 4.5,
                flutter: 0.0,
                growl: 0.02,
                formant_shift: -0.18,
                breath_noise: 0.78,
                key_noise: 0.55,
                harmonic_structure: -0.22,
                overblow: 0.0,
                portamento_ms: 42.0,
                room_mix: 0.30,
            },
        }
    }
}

/// SYMP-Class Tenor Saxophone Engine built on real CC0 VCSL `TENOR_SAX_MODEL` + Listening Room FDN.
#[derive(Clone)]
pub struct SympSaxEngine {
    sample_rate: f32,
    params: SympSaxParams,
    seed: u64,
    rng: DetRng,
    noise_bank: SympNoiseBank,
    tone_svf: CytomicSvf,
    reed_sat: Adaa1Tanh,
    key_thud_svf: CytomicSvf,
    key_clack_svf: CytomicSvf,
    dc_blocker: SrDcBlocker,
    space: Box<FdnSpace>,

    log_fmin: f32,
    inv_log_span: f32,

    // Smoothed panel controls
    expr_sm: Smoother,
    vib_depth_sm: Smoother,
    vib_rate_sm: Smoother,
    flutter_sm: Smoother,
    growl_sm: Smoother,
    formant_sm: Smoother,
    breath_sm: Smoother,
    key_noise_sm: Smoother,
    harm_struct_sm: Smoother,
    overblow_sm: Smoother,
    room_sm: Smoother,

    // Continuous phase & physical articulation state
    phase: f32,
    active_note: Option<u8>,
    target_midi: f32,
    pitch_sm: Smoother,
    pitch_bend_semi: f32,
    note_velocity: f32,
    breath_env: Smoother,
    scoop_env: f32,
    chiff_env: f32,
    legato_dip_env: f32,
    key_click_env: f32,
    vibrato_phase: f32,
    vibrato_onset: f32,
    flutter_phase: f32,
    growl_phase: f32,
    human_drift_lp: f32,
    cached_noise_w: [f32; NOISE_BANDS],
}

impl SympSaxEngine {
    pub fn new(sample_rate: f32, preset: SaxPreset) -> Self {
        let fs = sample_rate.max(8000.0);
        let p = preset.params;
        let log_fmin = ENV_FMIN.ln();
        let inv_log_span = (ENV_BINS - 1) as f32 / (ENV_FMAX.ln() - log_fmin);
        let seed = 0x5357_414D_5358_0003;
        Self {
            sample_rate: fs,
            params: p,
            seed,
            rng: DetRng::new(seed),
            noise_bank: SympNoiseBank::new(fs),
            tone_svf: CytomicSvf::new(),
            reed_sat: Adaa1Tanh::new(),
            key_thud_svf: CytomicSvf::new(),
            key_clack_svf: CytomicSvf::new(),
            dc_blocker: SrDcBlocker::new(fs, 15.0),
            space: Box::new(FdnSpace::new(fs)),
            log_fmin,
            inv_log_span,
            expr_sm: Smoother::new(p.expression.clamp(0.0, 1.0), 5.0, fs),
            vib_depth_sm: Smoother::new(p.vibrato_depth.clamp(0.0, 1.0), 8.0, fs),
            vib_rate_sm: Smoother::new(p.vibrato_rate.clamp(2.5, 8.5), 15.0, fs),
            flutter_sm: Smoother::new(p.flutter.clamp(0.0, 1.0), 10.0, fs),
            growl_sm: Smoother::new(p.growl.clamp(0.0, 1.0), 10.0, fs),
            formant_sm: Smoother::new(p.formant_shift.clamp(-1.0, 1.0), 15.0, fs),
            breath_sm: Smoother::new(p.breath_noise.clamp(0.0, 1.0), 10.0, fs),
            key_noise_sm: Smoother::new(p.key_noise.clamp(0.0, 1.0), 10.0, fs),
            harm_struct_sm: Smoother::new(p.harmonic_structure.clamp(-1.0, 1.0), 14.0, fs),
            overblow_sm: Smoother::new(p.overblow.clamp(0.0, 1.0), 18.0, fs),
            room_sm: Smoother::new(p.room_mix.clamp(0.0, 1.0), 15.0, fs),
            phase: 0.0,
            active_note: None,
            target_midi: 62.0,
            pitch_sm: Smoother::new(62.0, p.portamento_ms.clamp(8.0, 280.0), fs),
            pitch_bend_semi: 0.0,
            note_velocity: 0.8,
            breath_env: Smoother::new(0.0, 28.0, fs),
            scoop_env: 0.0,
            chiff_env: 0.0,
            legato_dip_env: 0.0,
            key_click_env: 0.0,
            vibrato_phase: 0.0,
            vibrato_onset: 0.0,
            flutter_phase: 0.0,
            growl_phase: 0.0,
            human_drift_lp: 0.0,
            cached_noise_w: TENOR_SAX_MODEL.noise_mf,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        self.noise_bank.set_sample_rate(fs);
        self.dc_blocker.set_sample_rate(fs, 15.0);
        *self.space = FdnSpace::new(fs);
        self.expr_sm.set_time_ms(5.0, fs);
        self.vib_depth_sm.set_time_ms(8.0, fs);
        self.vib_rate_sm.set_time_ms(15.0, fs);
        self.flutter_sm.set_time_ms(10.0, fs);
        self.growl_sm.set_time_ms(10.0, fs);
        self.formant_sm.set_time_ms(15.0, fs);
        self.breath_sm.set_time_ms(10.0, fs);
        self.key_noise_sm.set_time_ms(10.0, fs);
        self.harm_struct_sm.set_time_ms(14.0, fs);
        self.overblow_sm.set_time_ms(18.0, fs);
        self.room_sm.set_time_ms(15.0, fs);
        self.pitch_sm.set_time_ms(self.params.portamento_ms.clamp(8.0, 280.0), fs);
        self.breath_env.set_time_ms(28.0, fs);
    }

    pub fn reset(&mut self) {
        self.rng = DetRng::new(self.seed);
        self.noise_bank.clear();
        self.tone_svf.clear();
        self.reed_sat.clear();
        self.key_thud_svf.clear();
        self.key_clack_svf.clear();
        self.dc_blocker.clear();
        self.space.clear();
        self.phase = 0.0;
        self.active_note = None;
        self.pitch_bend_semi = 0.0;
        self.breath_env.reset(0.0);
        self.scoop_env = 0.0;
        self.chiff_env = 0.0;
        self.legato_dip_env = 0.0;
        self.key_click_env = 0.0;
        self.vibrato_phase = 0.0;
        self.vibrato_onset = 0.0;
        self.flutter_phase = 0.0;
        self.growl_phase = 0.0;
        self.human_drift_lp = 0.0;
        let p = self.params;
        self.expr_sm.reset(p.expression.clamp(0.0, 1.0));
        self.vib_depth_sm.reset(p.vibrato_depth.clamp(0.0, 1.0));
        self.vib_rate_sm.reset(p.vibrato_rate.clamp(2.5, 8.5));
        self.flutter_sm.reset(p.flutter.clamp(0.0, 1.0));
        self.growl_sm.reset(p.growl.clamp(0.0, 1.0));
        self.formant_sm.reset(p.formant_shift.clamp(-1.0, 1.0));
        self.breath_sm.reset(p.breath_noise.clamp(0.0, 1.0));
        self.key_noise_sm.reset(p.key_noise.clamp(0.0, 1.0));
        self.harm_struct_sm.reset(p.harmonic_structure.clamp(-1.0, 1.0));
        self.overblow_sm.reset(p.overblow.clamp(0.0, 1.0));
        self.room_sm.reset(p.room_mix.clamp(0.0, 1.0));
    }

    pub fn set_preset(&mut self, preset: SaxPreset) {
        self.set_params(preset.params);
    }

    pub fn set_params(&mut self, params: SympSaxParams) {
        self.params = params;
        self.apply_targets();
    }

    pub fn params(&self) -> SympSaxParams {
        self.params
    }

    fn apply_targets(&mut self) {
        let p = self.params;
        self.expr_sm.set_target(p.expression.clamp(0.0, 1.0));
        self.vib_depth_sm.set_target(p.vibrato_depth.clamp(0.0, 1.0));
        self.vib_rate_sm.set_target(p.vibrato_rate.clamp(2.5, 8.5));
        self.flutter_sm.set_target(p.flutter.clamp(0.0, 1.0));
        self.growl_sm.set_target(p.growl.clamp(0.0, 1.0));
        self.formant_sm.set_target(p.formant_shift.clamp(-1.0, 1.0));
        self.breath_sm.set_target(p.breath_noise.clamp(0.0, 1.0));
        self.key_noise_sm.set_target(p.key_noise.clamp(0.0, 1.0));
        self.harm_struct_sm.set_target(p.harmonic_structure.clamp(-1.0, 1.0));
        self.overblow_sm.set_target(p.overblow.clamp(0.0, 1.0));
        self.room_sm.set_target(p.room_mix.clamp(0.0, 1.0));
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let was_active = self.active_note.is_some();
        self.active_note = Some(note);
        self.target_midi = note as f32;
        self.note_velocity = velocity.clamp(0.05, 1.0);
        self.key_click_env = 1.0;

        if was_active {
            let port_ms = self.params.portamento_ms.clamp(12.0, 280.0);
            self.pitch_sm.set_time_ms(port_ms, self.sample_rate);
            self.pitch_sm.set_target(self.target_midi);
            self.legato_dip_env = 1.0;
            self.chiff_env = 0.25;
            self.vibrato_onset *= 0.45;
        } else {
            self.pitch_sm.reset(self.target_midi);
            self.scoop_env = 1.0;
            self.chiff_env = 1.0;
            self.legato_dip_env = 0.0;
            self.vibrato_onset = 0.0;
            let attack_ms = (46.0 - 30.0 * self.note_velocity).max(10.0);
            self.breath_env.set_time_ms(attack_ms, self.sample_rate);
        }
        self.breath_env.set_target(1.0);
    }

    fn note_off(&mut self, note: u8) {
        if self.active_note == Some(note) {
            self.active_note = None;
            self.key_click_env = 0.45; // Subtle pad release noise
            self.breath_env.set_time_ms(48.0, self.sample_rate);
            self.breath_env.set_target(0.0);
        }
    }

    #[inline]
    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
            SympEventKind::NoteOff { note } => self.note_off(note),
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.params.vibrato_depth = v,
                    2 | 11 => self.params.expression = v,
                    5 => self.params.portamento_ms = 12.0 + 240.0 * v,
                    16 | 74 => self.params.formant_shift = v * 2.0 - 1.0,
                    17 | 71 => self.params.growl = v,
                    18 | 73 => self.params.flutter = v,
                    19 => self.params.breath_noise = v,
                    20 => self.params.overblow = v,
                    21 => self.params.harmonic_structure = v * 2.0 - 1.0,
                    22 => self.params.key_noise = v,
                    91 => self.params.room_mix = v,
                    _ => {}
                }
                self.apply_targets();
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.params.growl = pressure.clamp(0.0, 1.0);
                self.apply_targets();
            }
            SympEventKind::ParamSet { id, norm } => {
                let v = norm.clamp(0.0, 1.0);
                match id {
                    ParamId::Expression => self.params.expression = v,
                    ParamId::VibratoDepth => self.params.vibrato_depth = v,
                    ParamId::VibratoRate => self.params.vibrato_rate = 3.2 + 4.4 * v,
                    ParamId::RosinNoise => self.params.breath_noise = v,
                    ParamId::Dispersion => self.params.growl = v,
                    ParamId::BodySize => self.params.formant_shift = (0.5 - v) * 2.0,
                    ParamId::PortamentoMs => self.params.portamento_ms = 12.0 + 240.0 * v,
                    ParamId::RoomMix => self.params.room_mix = v,
                    _ => {}
                }
                self.apply_targets();
            }
            _ => {}
        }
    }

    #[inline]
    fn process_voice_sample(&mut self) -> (f32, f32) {
        let fs = self.sample_rate;
        let expr = self.expr_sm.next();
        let vib_depth = self.vib_depth_sm.next();
        let vib_rate = self.vib_rate_sm.next();
        let flutter = self.flutter_sm.next();
        let growl = self.growl_sm.next();
        let formant_shift = self.formant_sm.next();
        let breath_boost = self.breath_sm.next();
        let key_noise_amt = self.key_noise_sm.next();
        let harm_struct = self.harm_struct_sm.next();
        let overblow = self.overblow_sm.next();
        let room_mix = self.room_sm.next();

        let white = self.rng.next_bipolar();
        let drift_pole = lp_pole(1.5, fs);
        self.human_drift_lp = drift_pole * self.human_drift_lp + (1.0 - drift_pole) * white;
        let human_drift = (self.human_drift_lp * 15.0).clamp(-1.0, 1.0);

        // Sample-rate-invariant articulation envelopes
        self.scoop_env *= sr_decay(0.042, fs);
        self.chiff_env *= sr_decay(0.025, fs);
        self.legato_dip_env *= sr_decay(0.032, fs);
        self.key_click_env *= sr_decay(0.0045, fs);

        // Padded mechanical key-click (audible even during note-off release!)
        let key_src = white * self.key_click_env;
        let key_thud = self.key_thud_svf.process(key_src, 185.0, 1.6, SvfMode::Bp12, fs);
        let key_clack = self.key_clack_svf.process(key_src, 2450.0, 2.8, SvfMode::Bp12, fs);
        let key_click = (key_thud * 0.040 + key_clack * 0.022) * key_noise_amt;

        // Asymmetric Jaw Vibrato (delayed onset ~360 ms)
        if self.active_note.is_some() {
            self.vibrato_onset = (self.vibrato_onset + 1.0 / (0.36 * fs)).min(1.0);
        } else {
            self.vibrato_onset = (self.vibrato_onset - 1.0 / (0.09 * fs)).max(0.0);
        }
        self.vibrato_phase += (vib_rate + 0.20 * human_drift) / fs;
        if self.vibrato_phase >= 1.0 {
            self.vibrato_phase -= 1.0;
        }
        let vib_wave = (self.vibrato_phase * TAU).sin();
        let vib_env = self.vibrato_onset * self.vibrato_onset;
        let vib_semi = (vib_wave - 0.06) * vib_depth * 0.24 * vib_env;

        // Zero-mean Flutter Tongue (~29.3 Hz calibrated conical reed rate, no pitch/level droop)
        self.flutter_phase += (29.3 + 1.6 * human_drift) / fs;
        if self.flutter_phase >= 1.0 {
            self.flutter_phase -= 1.0;
        }
        let fl_cos = (self.flutter_phase * TAU).cos();
        let fl_pulse = (0.5 - 0.5 * fl_cos).powf(1.3);
        let fl_centered = fl_pulse - 0.453;
        let flutter_am = (1.0 - flutter * 0.56 * fl_centered).clamp(0.35, 1.35);

        // Zero-mean two-harmonic Jazz Throat Growl (~34 Hz, no pitch droop)
        self.growl_phase += (34.0 + 2.8 * human_drift) / fs;
        if self.growl_phase >= 1.0 {
            self.growl_phase -= 1.0;
        }
        let gr_phi = self.growl_phase * TAU;
        let gr_sig = 0.65 * gr_phi.sin() + 0.35 * (2.0 * gr_phi).sin();
        let growl_am = (1.0 + growl * 0.24 * gr_sig).clamp(0.55, 1.45);

        // Octave overblow register switch (smooth S-curve transition across 0.4..0.6 -> +12 semi)
        let ob_t = ((overblow - 0.35) / 0.30).clamp(0.0, 1.0);
        let ob_smooth = ob_t * ob_t * (3.0 - 2.0 * ob_t);
        let overblow_semi = 12.0 * ob_smooth;

        let scoop_semi = -0.24 * self.scoop_env;
        let midi_pitch = self.pitch_sm.next()
            + self.pitch_bend_semi
            + vib_semi
            + scoop_semi
            + overblow_semi;
        let freq_hz = midi_note_to_hz(midi_pitch).clamp(55.0, 2600.0);

        self.phase += freq_hz / fs;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let phi = self.phase * TAU;

        let gate = self.breath_env.next();
        let formant_scale = 2.0_f32.powf(0.46 * formant_shift);

        let voice_sig = if gate < 1e-6 {
            // Drain dynamic tone filter tail smoothly on release (no hard gate cutoff!)
            let tail = self.tone_svf.process(0.0, 2200.0, 0.72, SvfMode::Lp12, fs);
            tail + key_click
        } else {
            let legato_scale = 1.0 - 0.16 * self.legato_dip_env;
            let breath_am = 1.0 + 0.03 * human_drift + 0.05 * vib_wave * vib_depth * vib_env;
            // Overblow pushes reed dynamics brighter
            let dyn_level = (expr * (0.45 + 0.55 * self.note_velocity) * legato_scale
                + 0.14 * ob_smooth)
                .clamp(0.0, 1.0);
            let amp_env = gate * (0.18 + 0.82 * dyn_level) * breath_am * flutter_am * growl_am;

            // Even/odd harmonic structure weighting
            let even_gain = (1.0 + 0.58 * harm_struct).clamp(0.22, 1.65);
            let odd_gain = (1.0 - 0.36 * harm_struct).clamp(0.35, 1.45);

            // ====================================================================
            // 48-Harmonic Phase-Synchronous Bank on Real CC0 VCSL TENOR_SAX_MODEL
            // ====================================================================
            let c1 = phi.cos();
            let s1 = phi.sin();
            let two_c1 = 2.0 * c1;
            let nyquist_limit = fs * 0.45;

            let mut s_prev2 = 0.0_f32;
            let mut s_prev1 = s1;
            let mut harm_sum = 0.0_f32;

            // Fundamental (slightly attenuated during partial overblow onset before full octave lock)
            let f1_ob_att = 1.0 - 0.35 * (overblow * (1.0 - ob_smooth));
            let a1 = eval_formant_envelope(
                &TENOR_SAX_MODEL,
                freq_hz * formant_scale,
                dyn_level,
                self.log_fmin,
                self.inv_log_span,
            );
            harm_sum += a1 * f1_ob_att * s1;

            for k in 2..=MAX_HARMONICS {
                let fk = freq_hz * k as f32;
                if fk >= nyquist_limit {
                    break;
                }
                let s_k = two_c1 * s_prev1 - s_prev2;
                s_prev2 = s_prev1;
                s_prev1 = s_k;

                let a_k = eval_formant_envelope(
                    &TENOR_SAX_MODEL,
                    fk * formant_scale,
                    dyn_level,
                    self.log_fmin,
                    self.inv_log_span,
                );
                let parity_w = if (k & 1) == 0 { even_gain } else { odd_gain };
                let nyq_taper = ((nyquist_limit - fk) / 1500.0).clamp(0.0, 1.0);
                harm_sum += a_k * parity_w * nyq_taper * s_k;
            }

            // Subtle cane-reed & growl saturation
            let reed_drive = 1.0 + 0.42 * dyn_level + 0.72 * growl * gr_sig.abs();
            let sax_sat = self.reed_sat.process(harm_sum * 0.40 * reed_drive)
                / (0.78 + 0.22 * reed_drive);

            // Dynamic expression-driven bell brightness filter (warm subtone at pp, bright brassy at ff)
            let tone_fc = ((1200.0 + 7400.0 * dyn_level.powf(1.30))
                * formant_scale.clamp(0.65, 1.45))
                .clamp(800.0, fs * 0.42);
            let sax_tone = self.tone_svf.process(sax_sat, tone_fc, 0.72, SvfMode::Lp12, fs);

            // ====================================================================
            // 16-Band Shaped VCSL Residual Breath Noise + Velocity-Scaled Chiff
            // ====================================================================
            let base_nr = update_noise_weights(&TENOR_SAX_MODEL, dyn_level, &mut self.cached_noise_w);
            let shaped_noise = self.noise_bank.process(white, &self.cached_noise_w);
            let flutter_air = 1.0 + 0.55 * flutter * fl_pulse;
            let chiff_vel = self.chiff_env * (0.35 + 0.65 * self.note_velocity);
            let noise_gain = base_nr
                * (1.0 + 2.8 * breath_boost)
                * (1.42 - 0.52 * dyn_level)
                * flutter_air
                + 0.08 * chiff_vel
                + 0.025 * ob_smooth;

            (sax_tone + shaped_noise * noise_gain * 1.85) * amp_env + key_click
        };

        let out = self.dc_blocker.process(voice_sig);

        if out.is_finite() {
            (out, room_mix)
        } else {
            self.reed_sat.clear();
            self.tone_svf.clear();
            self.dc_blocker.clear();
            (0.0, room_mix)
        }
    }

    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let (mono, room_mix) = self.process_voice_sample();
            let (wet_l, wet_r) = self.space.process(mono);
            let dry = 1.0 - room_mix * 0.36;
            out_l[i] = soft_limit(mono * dry + wet_l * room_mix);
            out_r[i] = soft_limit(mono * dry + wet_r * room_mix);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// Rich Factory Preset Banks & SympInstrument Control Surfaces
// ============================================================================

impl TrombonePreset {
    pub fn big_band_lead() -> Self {
        Self { name: "Big Band Lead", params: SympBrassParams { expression: 0.88, vibrato_depth: 0.30, vibrato_rate: 5.4, growl: 0.14, breath_noise: 0.22, slide_time_ms: 34.0, room_mix: 0.24, ..SympBrassParams::default() } }
    }
    pub fn cup_mute_ballad() -> Self {
        Self { name: "Cup Mute Ballad", params: SympBrassParams { expression: 0.65, vibrato_depth: 0.34, vibrato_rate: 4.8, mute_mode: BrassMuteMode::Cup, mute_control: 0.65, slide_time_ms: 68.0, room_mix: 0.34, ..SympBrassParams::default() } }
    }
    pub fn straight_mute_bite() -> Self {
        Self { name: "Straight Mute Bite", params: SympBrassParams { expression: 0.82, vibrato_depth: 0.18, mute_mode: BrassMuteMode::Straight, mute_control: 0.72, slide_time_ms: 38.0, room_mix: 0.22, ..SympBrassParams::default() } }
    }
    pub fn bass_trombone_dark() -> Self {
        Self { name: "Bass Trombone Dark", params: SympBrassParams { expression: 0.84, vibrato_depth: 0.14, vibrato_rate: 4.2, breath_noise: 0.28, slide_time_ms: 56.0, room_mix: 0.32, ..SympBrassParams::default() } }
    }
    pub fn flutter_fx() -> Self {
        Self { name: "Flutter Tongue", params: SympBrassParams { expression: 0.86, flutter_tongue: 0.78, breath_noise: 0.34, slide_time_ms: 85.0, room_mix: 0.30, ..SympBrassParams::default() } }
    }
    pub fn growl_funk() -> Self {
        Self { name: "Growl Funk", params: SympBrassParams { expression: 0.90, growl: 0.72, vibrato_depth: 0.20, slide_time_ms: 26.0, room_mix: 0.18, ..SympBrassParams::default() } }
    }
}

impl TrumpetPreset {
    pub fn heroic_fanfare() -> Self {
        Self { name: "Heroic Fanfare", params: SympBrassParams { expression: 0.92, vibrato_depth: 0.22, vibrato_rate: 5.5, breath_noise: 0.18, slide_time_ms: 18.0, room_mix: 0.36, ..SympBrassParams::default() } }
    }
    pub fn cup_mute_velvet() -> Self {
        Self { name: "Cup Mute Velvet", params: SympBrassParams { expression: 0.64, vibrato_depth: 0.32, vibrato_rate: 4.9, mute_mode: BrassMuteMode::Cup, mute_control: 0.58, slide_time_ms: 32.0, room_mix: 0.30, ..SympBrassParams::default() } }
    }
    pub fn straight_mute_orchestral() -> Self {
        Self { name: "Straight Mute Orch", params: SympBrassParams { expression: 0.80, vibrato_depth: 0.16, mute_mode: BrassMuteMode::Straight, mute_control: 0.75, slide_time_ms: 20.0, room_mix: 0.32, ..SympBrassParams::default() } }
    }
    pub fn jazz_ballad_warm() -> Self {
        Self { name: "Jazz Ballad Warm", params: SympBrassParams { expression: 0.62, vibrato_depth: 0.38, vibrato_rate: 5.2, breath_noise: 0.32, slide_time_ms: 42.0, room_mix: 0.34, ..SympBrassParams::default() } }
    }
    pub fn salsa_lead() -> Self {
        Self { name: "Salsa Lead", params: SympBrassParams { expression: 0.94, vibrato_depth: 0.28, vibrato_rate: 6.2, growl: 0.18, slide_time_ms: 16.0, room_mix: 0.20, ..SympBrassParams::default() } }
    }
    pub fn wah_stem_funk() -> Self {
        Self { name: "Wah Stem Funk", params: SympBrassParams { expression: 0.84, mute_mode: BrassMuteMode::Harmon, mute_control: 0.82, growl: 0.25, slide_time_ms: 24.0, room_mix: 0.22, ..SympBrassParams::default() } }
    }
}

impl SaxPreset {
    pub fn alto_bright() -> Self {
        Self { name: "Alto Bright", params: SympSaxParams { expression: 0.80, formant_shift: 0.52, vibrato_depth: 0.30, vibrato_rate: 5.4, breath_noise: 0.24, key_noise: 0.36, harmonic_structure: 0.22, room_mix: 0.26, ..SympSaxParams::default() } }
    }
    pub fn baritone_low() -> Self {
        Self { name: "Baritone Deep", params: SympSaxParams { expression: 0.84, formant_shift: -0.62, vibrato_depth: 0.18, vibrato_rate: 4.4, growl: 0.22, breath_noise: 0.32, harmonic_structure: -0.25, room_mix: 0.28, ..SympSaxParams::default() } }
    }
    pub fn soprano_singing() -> Self {
        Self { name: "Soprano Singing", params: SympSaxParams { expression: 0.76, formant_shift: 0.85, vibrato_depth: 0.34, vibrato_rate: 5.8, breath_noise: 0.20, harmonic_structure: 0.30, room_mix: 0.34, ..SympSaxParams::default() } }
    }
    pub fn rock_growl_solo() -> Self {
        Self { name: "Rock Growl Solo", params: SympSaxParams { expression: 0.92, growl: 0.82, vibrato_depth: 0.28, harmonic_structure: 0.45, breath_noise: 0.22, room_mix: 0.24, ..SympSaxParams::default() } }
    }
    pub fn classical_concert() -> Self {
        Self { name: "Classical Concert", params: SympSaxParams { expression: 0.72, growl: 0.0, flutter: 0.0, vibrato_depth: 0.24, vibrato_rate: 5.0, breath_noise: 0.16, key_noise: 0.28, room_mix: 0.38, ..SympSaxParams::default() } }
    }
    pub fn altissimo_overblow() -> Self {
        Self { name: "Altissimo Overblow", params: SympSaxParams { expression: 0.88, overblow: 0.85, formant_shift: 0.30, vibrato_depth: 0.26, harmonic_structure: 0.35, room_mix: 0.28, ..SympSaxParams::default() } }
    }
}

const BRASS_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Expression", "Expr", 0.0, 1.0, 0.74, "", false),
    ParamSpec::new(1, "Vibrato Depth", "Expr", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(2, "Vibrato Rate", "Expr", 2.0, 9.0, 5.0, "Hz", false),
    ParamSpec::new(3, "Flutter Tongue", "Artic", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(4, "Growl", "Artic", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(5, "Breath Noise", "Tone", 0.0, 1.0, 0.24, "", false),
    ParamSpec::new(6, "Mute Mode", "Mute", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(7, "Mute Control", "Mute", 0.0, 1.0, 0.5, "", false),
    ParamSpec::new(8, "Slide / Valve ms", "Expr", 8.0, 400.0, 48.0, "ms", false),
    ParamSpec::new(9, "Room Mix", "Space", 0.0, 1.0, 0.26, "", false),
];

fn get_brass_param(p: &SympBrassParams, id: u32) -> f32 {
    match id {
        0 => p.expression,
        1 => p.vibrato_depth,
        2 => p.vibrato_rate,
        3 => p.flutter_tongue,
        4 => p.growl,
        5 => p.breath_noise,
        6 => match p.mute_mode {
            BrassMuteMode::NoMute => 0.0,
            BrassMuteMode::Straight => 1.0,
            BrassMuteMode::Cup => 2.0,
            BrassMuteMode::Harmon => 3.0,
        },
        7 => p.mute_control,
        8 => p.slide_time_ms,
        9 => p.room_mix,
        _ => 0.0,
    }
}

fn set_brass_param(p: &mut SympBrassParams, id: u32, value: f32) {
    let Some(spec) = BRASS_PARAM_SPECS.get(id as usize) else { return; };
    let v = spec.clamp(value);
    match id {
        0 => p.expression = v,
        1 => p.vibrato_depth = v,
        2 => p.vibrato_rate = v,
        3 => p.flutter_tongue = v,
        4 => p.growl = v,
        5 => p.breath_noise = v,
        6 => p.mute_mode = match v as u32 {
            0 => BrassMuteMode::NoMute,
            1 => BrassMuteMode::Straight,
            2 => BrassMuteMode::Cup,
            _ => BrassMuteMode::Harmon,
        },
        7 => p.mute_control = v,
        8 => p.slide_time_ms = v,
        9 => p.room_mix = v,
        _ => {}
    }
}

const TROMBONE_PRESETS: &[(&str, &str)] = &[
    ("Orchestral Tenor", "Orchestral Brass"),
    ("Jazz Stem Mute", "Jazz Brass"),
    ("Big Band Lead", "Jazz Brass"),
    ("Cup Mute Ballad", "Jazz Brass"),
    ("Straight Mute Bite", "Orchestral Brass"),
    ("Bass Trombone Dark", "Orchestral Brass"),
    ("Flutter Tongue", "Effects"),
    ("Growl Funk", "Funk Brass"),
];

impl SympInstrument for SympTromboneEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.trombone" }
    fn display_name(&self) -> &'static str { "SYMP Trombone" }
    fn category(&self) -> &'static str { "Brass" }
    fn param_specs(&self) -> &'static [ParamSpec] { BRASS_PARAM_SPECS }
    fn get_param(&self, id: u32) -> f32 { get_brass_param(&self.params, id) }
    fn set_param(&mut self, id: u32, value: f32) {
        let mut p = self.params;
        set_brass_param(&mut p, id, value);
        self.set_params(p);
    }
    fn preset_count(&self) -> usize { TROMBONE_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(TROMBONE_PRESETS.len() - 1);
        let (name, category) = TROMBONE_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(TROMBONE_PRESETS.len() - 1) {
            0 => TrombonePreset::orchestral_tenor(),
            1 => TrombonePreset::harmon_jazz(),
            2 => TrombonePreset::big_band_lead(),
            3 => TrombonePreset::cup_mute_ballad(),
            4 => TrombonePreset::straight_mute_bite(),
            5 => TrombonePreset::bass_trombone_dark(),
            6 => TrombonePreset::flutter_fx(),
            _ => TrombonePreset::growl_funk(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympTromboneEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympTromboneEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympTromboneEngine::process(self, events, out_l, out_r);
    }
}

const TRUMPET_PRESETS: &[(&str, &str)] = &[
    ("Concert Bb", "Orchestral Brass"),
    ("Stem-Out Jazz", "Jazz Brass"),
    ("Heroic Fanfare", "Orchestral Brass"),
    ("Cup Mute Velvet", "Jazz Brass"),
    ("Straight Mute Orch", "Orchestral Brass"),
    ("Jazz Ballad Warm", "Jazz Brass"),
    ("Salsa Lead", "Latin Brass"),
    ("Wah Stem Funk", "Funk Brass"),
];

impl SympInstrument for SympTrumpetEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.trumpet" }
    fn display_name(&self) -> &'static str { "SYMP Trumpet" }
    fn category(&self) -> &'static str { "Brass" }
    fn param_specs(&self) -> &'static [ParamSpec] { BRASS_PARAM_SPECS }
    fn get_param(&self, id: u32) -> f32 { get_brass_param(&self.params, id) }
    fn set_param(&mut self, id: u32, value: f32) {
        let mut p = self.params;
        set_brass_param(&mut p, id, value);
        self.set_params(p);
    }
    fn preset_count(&self) -> usize { TRUMPET_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(TRUMPET_PRESETS.len() - 1);
        let (name, category) = TRUMPET_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(TRUMPET_PRESETS.len() - 1) {
            0 => TrumpetPreset::concert_bb(),
            1 => TrumpetPreset::stem_out_jazz(),
            2 => TrumpetPreset::heroic_fanfare(),
            3 => TrumpetPreset::cup_mute_velvet(),
            4 => TrumpetPreset::straight_mute_orchestral(),
            5 => TrumpetPreset::jazz_ballad_warm(),
            6 => TrumpetPreset::salsa_lead(),
            _ => TrumpetPreset::wah_stem_funk(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympTrumpetEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympTrumpetEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympTrumpetEngine::process(self, events, out_l, out_r);
    }
}

const SAX_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Expression", "Expr", 0.0, 1.0, 0.74, "", false),
    ParamSpec::new(1, "Vibrato Depth", "Expr", 0.0, 1.0, 0.26, "", false),
    ParamSpec::new(2, "Vibrato Rate", "Expr", 2.5, 8.5, 5.0, "Hz", false),
    ParamSpec::new(3, "Flutter", "Artic", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(4, "Growl", "Artic", 0.0, 1.0, 0.08, "", false),
    ParamSpec::new(5, "Formant Shift", "Body", -1.0, 1.0, 0.0, "", false),
    ParamSpec::new(6, "Breath Noise", "Tone", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(7, "Key Noise", "Mech", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(8, "Harmonic Structure", "Tone", -1.0, 1.0, 0.0, "", false),
    ParamSpec::new(9, "Overblow", "Artic", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(10, "Portamento", "Expr", 8.0, 280.0, 28.0, "ms", false),
    ParamSpec::new(11, "Room Mix", "Space", 0.0, 1.0, 0.24, "", false),
];

const SAX_PRESETS: &[(&str, &str)] = &[
    ("Tenor Jazz", "Jazz Sax"),
    ("Tenor Subtone", "Jazz Sax"),
    ("Alto Bright", "Alto Sax"),
    ("Baritone Deep", "Baritone Sax"),
    ("Soprano Singing", "Soprano Sax"),
    ("Rock Growl Solo", "Rock Sax"),
    ("Classical Concert", "Classical Sax"),
    ("Altissimo Overblow", "Lead Sax"),
];

impl SympInstrument for SympSaxEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.sax" }
    fn display_name(&self) -> &'static str { "SYMP Sax" }
    fn category(&self) -> &'static str { "Winds" }
    fn param_specs(&self) -> &'static [ParamSpec] { SAX_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.params.expression,
            1 => self.params.vibrato_depth,
            2 => self.params.vibrato_rate,
            3 => self.params.flutter,
            4 => self.params.growl,
            5 => self.params.formant_shift,
            6 => self.params.breath_noise,
            7 => self.params.key_noise,
            8 => self.params.harmonic_structure,
            9 => self.params.overblow,
            10 => self.params.portamento_ms,
            11 => self.params.room_mix,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = SAX_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        let mut p = self.params;
        match id {
            0 => p.expression = v,
            1 => p.vibrato_depth = v,
            2 => p.vibrato_rate = v,
            3 => p.flutter = v,
            4 => p.growl = v,
            5 => p.formant_shift = v,
            6 => p.breath_noise = v,
            7 => p.key_noise = v,
            8 => p.harmonic_structure = v,
            9 => p.overblow = v,
            10 => p.portamento_ms = v,
            11 => p.room_mix = v,
            _ => {}
        }
        self.set_params(p);
    }

    fn preset_count(&self) -> usize { SAX_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(SAX_PRESETS.len() - 1);
        let (name, category) = SAX_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(SAX_PRESETS.len() - 1) {
            0 => SaxPreset::tenor_jazz(),
            1 => SaxPreset::tenor_subtone(),
            2 => SaxPreset::alto_bright(),
            3 => SaxPreset::baritone_low(),
            4 => SaxPreset::soprano_singing(),
            5 => SaxPreset::rock_growl_solo(),
            6 => SaxPreset::classical_concert(),
            _ => SaxPreset::altissimo_overblow(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympSaxEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympSaxEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympSaxEngine::process(self, events, out_l, out_r);
    }
}

// ============================================================================
// Unit Tests (Audibility, Peak <= 1.0, Determinism, 48/96 kHz, Mutes, Overblow)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn measure_render<F>(mut render: F, blocks: usize) -> (f32, f32)
    where
        F: FnMut(usize, &mut [f32], &mut [f32]),
    {
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..blocks {
            render(blk, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite sample detected!");
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
            }
        }
        let rms = (energy / (blocks as f32 * 128.0)).sqrt();
        (rms, peak)
    }

    #[test]
    fn trombone_presets_and_all_mute_modes_render_cleanly() {
        let modes = [
            BrassMuteMode::NoMute,
            BrassMuteMode::Straight,
            BrassMuteMode::Cup,
            BrassMuteMode::Harmon,
        ];
        let presets = [
            TrombonePreset::orchestral_tenor(),
            TrombonePreset::harmon_jazz(),
        ];

        for preset in presets {
            for &mode in &modes {
                let mut p = preset;
                p.params.mute_mode = mode;
                p.params.flutter_tongue = 0.25;
                p.params.growl = 0.20;
                let mut eng = SympTromboneEngine::new(48_000.0, p);
                let note_on = [SympEvent {
                    sample_offset: 0,
                    kind: SympEventKind::NoteOn {
                        note: 53, // F3
                        velocity: 0.86,
                    },
                }];
                let slide_note = [SympEvent {
                    sample_offset: 0,
                    kind: SympEventKind::NoteOn {
                        note: 58, // Bb3 continuous slide
                        velocity: 0.88,
                    },
                }];
                let (rms, peak) = measure_render(
                    |blk, l, r| {
                        let evs: &[SympEvent] = match blk {
                            0 => &note_on,
                            180 => &slide_note,
                            _ => &[],
                        };
                        eng.process(evs, l, r);
                    },
                    360,
                );
                assert!(rms > 0.015, "Trombone {:?} too quiet: rms={rms}", mode);
                assert!(peak <= 1.0, "Trombone {:?} exceeded 1.0: peak={peak}", mode);
            }
        }
    }

    #[test]
    fn trumpet_presets_and_stem_out_jazz_render_cleanly() {
        let presets = [
            TrumpetPreset::concert_bb(),
            TrumpetPreset::stem_out_jazz(),
        ];
        for preset in presets {
            let mut eng = SympTrumpetEngine::new(48_000.0, preset);
            let n1 = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 67, // G4
                    velocity: 0.84,
                },
            }];
            let n2 = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 72, // C5 valve transition
                    velocity: 0.88,
                },
            }];
            let (rms, peak) = measure_render(
                |blk, l, r| {
                    let evs: &[SympEvent] = match blk {
                        0 => &n1,
                        150 => &n2,
                        _ => &[],
                    };
                    eng.process(evs, l, r);
                },
                320,
            );
            assert!(rms > 0.015, "Trumpet {} too quiet: rms={rms}", preset.name);
            assert!(peak <= 1.0, "Trumpet {} exceeded 1.0: peak={peak}", preset.name);
        }
    }

    #[test]
    fn tenor_sax_presets_overblow_and_controls_render_cleanly() {
        let presets = [
            SaxPreset::tenor_jazz(),
            SaxPreset::tenor_subtone(),
        ];
        for mut preset in presets {
            preset.params.flutter = 0.20;
            preset.params.harmonic_structure = 0.35;
            let mut eng = SympSaxEngine::new(48_000.0, preset);
            let n1 = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 58, // Bb3
                    velocity: 0.85,
                },
            }];
            let ob = [SympEvent {
                sample_offset: 16,
                kind: SympEventKind::ControlChange {
                    cc: 20, // Engage octave overblow
                    value: 0.9,
                },
            }];
            let (rms, peak) = measure_render(
                |blk, l, r| {
                    let evs: &[SympEvent] = match blk {
                        0 => &n1,
                        160 => &ob,
                        _ => &[],
                    };
                    eng.process(evs, l, r);
                },
                320,
            );
            assert!(rms > 0.015, "Sax {} too quiet: rms={rms}", preset.name);
            assert!(peak <= 1.0, "Sax {} exceeded 1.0: peak={peak}", preset.name);
        }
    }

    #[test]
    fn bit_deterministic_across_replays_and_reset() {
        let events = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 60,
                    velocity: 0.82,
                },
            },
            SympEvent {
                sample_offset: 48,
                kind: SympEventKind::ControlChange {
                    cc: 11,
                    value: 0.92,
                },
            },
        ];

        // Trombone determinism + reset
        let mut tb_a = SympTromboneEngine::new(48_000.0, TrombonePreset::orchestral_tenor());
        let mut tb_b = SympTromboneEngine::new(48_000.0, TrombonePreset::orchestral_tenor());
        let (mut al, mut ar, mut bl, mut br) = ([0.0; 256], [0.0; 256], [0.0; 256], [0.0; 256]);
        tb_a.process(&events, &mut al, &mut ar);
        tb_b.process(&events, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);
        tb_a.reset();
        tb_b.reset();
        let (mut rl_a, mut rr_a, mut rl_b, mut rr_b) = ([0.0; 256], [0.0; 256], [0.0; 256], [0.0; 256]);
        tb_a.process(&events, &mut rl_a, &mut rr_a);
        tb_b.process(&events, &mut rl_b, &mut rr_b);
        assert_eq!(rl_a, rl_b);
        assert_eq!(rr_a, rr_b);

        // Trumpet determinism
        let mut tp_a = SympTrumpetEngine::new(48_000.0, TrumpetPreset::stem_out_jazz());
        let mut tp_b = SympTrumpetEngine::new(48_000.0, TrumpetPreset::stem_out_jazz());
        tp_a.process(&events, &mut al, &mut ar);
        tp_b.process(&events, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);

        // Sax determinism
        let mut sx_a = SympSaxEngine::new(48_000.0, SaxPreset::tenor_jazz());
        let mut sx_b = SympSaxEngine::new(48_000.0, SaxPreset::tenor_jazz());
        sx_a.process(&events, &mut al, &mut ar);
        sx_b.process(&events, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);
    }

    #[test]
    fn sample_rate_invariance_48k_and_96k() {
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 62,
                velocity: 0.85,
            },
        }];

        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            let mut tb = SympTromboneEngine::new(48_000.0, TrombonePreset::orchestral_tenor());
            tb.set_sample_rate(sr);
            tb.reset();
            let (rms_tb, peak_tb) = measure_render(
                |blk, l, r| tb.process(if blk == 0 { &note_on } else { &[] }, l, r),
                240,
            );
            assert!(rms_tb > 0.015 && peak_tb <= 1.0);

            let mut tp = SympTrumpetEngine::new(48_000.0, TrumpetPreset::concert_bb());
            tp.set_sample_rate(sr);
            tp.reset();
            let (rms_tp, peak_tp) = measure_render(
                |blk, l, r| tp.process(if blk == 0 { &note_on } else { &[] }, l, r),
                240,
            );
            assert!(rms_tp > 0.015 && peak_tp <= 1.0);

            let mut sx = SympSaxEngine::new(48_000.0, SaxPreset::tenor_jazz());
            sx.set_sample_rate(sr);
            sx.reset();
            let (rms_sx, peak_sx) = measure_render(
                |blk, l, r| sx.process(if blk == 0 { &note_on } else { &[] }, l, r),
                240,
            );
            assert!(rms_sx > 0.015 && peak_sx <= 1.0);
        }
    }
}
