//! SYMP Studio Analog FX & Amp Suite (`fx_studio_analog.rs`).
//!
//! Clean-room, zero-external-dependency, zero-allocation analog-circuit modeling suite
//! implementing `symp_model::SympEffect`:
//!
//! 1. `Oversampler4x`: Zero-allocation 4x polyphase all-pass half-band upsampler/downsampler
//!    cascade with exact unity DC gain and steep stopband rejection for alias-free nonlinearities.
//! 2. `SympToneRig`: Wave Digital Filter (WDF) diode-clipper pedal (Newton-Raphson solver for
//!    Symmetric Silicon, Asymmetric Overdrive, and Hard-Clip Fuzz), multi-stage tube triode preamp
//!    with dynamic B+ power-supply sag, passive 3-band tone stack + presence, and 4 modal speaker
//!    cabinet voicings (+ Direct/Bypass).
//! 3. `SympBbdFlanger`: Dual independent 512-stage variable-clock bucket-brigade delay (BBD)
//!    stereo flanger with clock-tracking 4th-order Sallen-Key anti-aliasing & reconstruction
//!    filters, RMS pre/post compander, opposing stereo LFO / envelope sweep, through-zero tape
//!    flange mode, and cross-channel regeneration.
//! 4. `SympAnalogComp`: Circuit-topology feedback FET & dual-stage optical studio compressor
//!    featuring a nonlinear JFET voltage-divider gain cell, All-Buttons-In (Slam) bias mode,
//!    dual-time-constant photoresistor memory (fast ~60 ms + slow 1.5..4.0 s tail), and
//!    4x-oversampled class-A transformer hysteresis.
//!
//! Hard real-time & numerical invariants:
//! - Zero external crates, zero audio-thread heap allocations.
//! - Sample-rate invariant across 44.1..192 kHz (48k/96k verified).
//! - Bit-deterministic, finite, and bounded (`|out| <= 1.0`).
//! - Strictly zero third-party trademarks in all public strings.

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;
use symp_model::{ParamSpec, PresetMeta, SympEffect};

use crate::primitives::{CytomicSvf, SrDcBlocker, SvfMode};

// ============================================================================
// Shared Math & Utility Helpers
// ============================================================================

#[inline]
fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

#[inline]
fn lin_to_db(lin: f32) -> f32 {
    20.0 * lin.max(1e-7).log10()
}

#[inline]
fn one_pole_coeff(time_sec: f32, sample_rate: f32) -> f32 {
    let tau = time_sec.max(1e-5);
    (-1.0 / (tau * sample_rate.max(8000.0))).exp().clamp(0.0, 0.999995)
}

#[inline]
fn soft_ceiling(x: f32) -> f32 {
    // Smooth limiter ceiling keeping |out| <= 1.0 without hard digital clipping.
    if x.abs() <= 0.88 {
        x
    } else {
        let s = x.signum();
        let excess = x.abs() - 0.88;
        s * (0.88 + 0.12 * (excess / 0.12).tanh())
    }
}

/// Simple second-order TPT biquad (peaking, low shelf, high shelf, lowpass, highpass)
/// used for tone stacks and modal cabinet voicings. Unconditionally stable and allocation-free.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    const fn identity() -> Self {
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

    fn clear(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn set_peaking(&mut self, sr: f32, fc: f32, q: f32, gain_db: f32) {
        let freq = fc.clamp(20.0, sr * 0.45);
        let a = 10.0_f32.powf(gain_db * 0.025);
        let w0 = TAU * freq / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let a0 = 1.0 + alpha / a;
        let inv_a0 = 1.0 / a0;
        self.b0 = (1.0 + alpha * a) * inv_a0;
        self.b1 = (-2.0 * cos_w0) * inv_a0;
        self.b2 = (1.0 - alpha * a) * inv_a0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha / a) * inv_a0;
    }

    fn set_low_shelf(&mut self, sr: f32, fc: f32, slope: f32, gain_db: f32) {
        let freq = fc.clamp(20.0, sr * 0.45);
        let a = 10.0_f32.powf(gain_db * 0.025);
        let w0 = TAU * freq / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * 0.5 * ((a + 1.0 / a) * (1.0 / slope.max(0.25) - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        self.b0 = (a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0;
        self.b1 = (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0;
        self.b2 = (a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0;
        self.a1 = (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0;
        self.a2 = ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
    }

    fn set_high_shelf(&mut self, sr: f32, fc: f32, slope: f32, gain_db: f32) {
        let freq = fc.clamp(20.0, sr * 0.45);
        let a = 10.0_f32.powf(gain_db * 0.025);
        let w0 = TAU * freq / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * 0.5 * ((a + 1.0 / a) * (1.0 / slope.max(0.25) - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        self.b0 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0;
        self.b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0;
        self.b2 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0;
        self.a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0;
        self.a2 = ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
    }

    fn set_lowpass(&mut self, sr: f32, fc: f32, q: f32) {
        let freq = fc.clamp(20.0, sr * 0.45);
        let w0 = TAU * freq / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let inv_a0 = 1.0 / (1.0 + alpha);
        self.b0 = ((1.0 - cos_w0) * 0.5) * inv_a0;
        self.b1 = (1.0 - cos_w0) * inv_a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    fn set_highpass(&mut self, sr: f32, fc: f32, q: f32) {
        let freq = fc.clamp(20.0, sr * 0.45);
        let w0 = TAU * freq / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let inv_a0 = 1.0 / (1.0 + alpha);
        self.b0 = ((1.0 + cos_w0) * 0.5) * inv_a0;
        self.b1 = -(1.0 + cos_w0) * inv_a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        // Direct Form II Transposed for superior numerical stability in f32.
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

// ============================================================================
// 1. Shared 4x Polyphase All-Pass Half-Band Oversampler (`Oversampler4x`)
// ============================================================================

/// First-order all-pass section `H(z) = (a + z^-1) / (1 + a*z^-1)` evaluated in polyphase
/// (`z^2`) domain for half-band interpolation and decimation.
#[derive(Debug, Clone, Copy)]
struct Allpass1 {
    coeff: f32,
    x1: f32,
    y1: f32,
}

impl Allpass1 {
    const fn new(coeff: f32) -> Self {
        Self {
            coeff,
            x1: 0.0,
            y1: 0.0,
        }
    }

    fn clear(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.coeff * (x - self.y1) + self.x1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

/// 2x Polyphase Half-Band Upsampler/Downsampler with N allpass pairs.
#[derive(Debug, Clone, Copy)]
struct HalfBand2x<const N: usize> {
    up_a: [Allpass1; N],
    up_b: [Allpass1; N],
    dn_a: [Allpass1; N],
    dn_b: [Allpass1; N],
}

impl<const N: usize> HalfBand2x<N> {
    const fn new(coeffs_a: [f32; N], coeffs_b: [f32; N]) -> Self {
        let mut up_a = [Allpass1::new(0.0); N];
        let mut up_b = [Allpass1::new(0.0); N];
        let mut dn_a = [Allpass1::new(0.0); N];
        let mut dn_b = [Allpass1::new(0.0); N];
        let mut i = 0;
        while i < N {
            up_a[i] = Allpass1::new(coeffs_a[i]);
            up_b[i] = Allpass1::new(coeffs_b[i]);
            dn_a[i] = Allpass1::new(coeffs_a[i]);
            dn_b[i] = Allpass1::new(coeffs_b[i]);
            i += 1;
        }
        Self {
            up_a,
            up_b,
            dn_a,
            dn_b,
        }
    }

    fn clear(&mut self) {
        for s in &mut self.up_a {
            s.clear();
        }
        for s in &mut self.up_b {
            s.clear();
        }
        for s in &mut self.dn_a {
            s.clear();
        }
        for s in &mut self.dn_b {
            s.clear();
        }
    }

    #[inline]
    fn upsample(&mut self, x: f32) -> [f32; 2] {
        let mut ya = x;
        let mut yb = x;
        for i in 0..N {
            ya = self.up_a[i].process(ya);
            yb = self.up_b[i].process(yb);
        }
        [ya, yb]
    }

    #[inline]
    fn downsample(&mut self, pair: [f32; 2]) -> f32 {
        // Align z^-1 phase between polyphase branches: A processes pair[1], B processes pair[0].
        let mut ya = pair[1];
        let mut yb = pair[0];
        for i in 0..N {
            ya = self.dn_a[i].process(ya);
            yb = self.dn_b[i].process(yb);
        }
        0.5 * (ya + yb)
    }
}

/// Zero-allocation 4x polyphase half-band oversampler (`1x -> 2x -> 4x -> 2x -> 1x`).
///
/// Outer stage uses a steep 8th-order (4+4 all-pass) elliptic half-band filter; inner stage uses
/// a lightweight 4th-order (2+2 all-pass) half-band filter exploiting the wide 2x guard band.
#[derive(Debug, Clone, Copy)]
pub struct Oversampler4x {
    stage1: HalfBand2x<4>,
    stage2: HalfBand2x<2>,
}

impl Oversampler4x {
    // Classic elliptic polyphase all-pass half-band coefficients (monotonic interleaved).
    const S1_A: [f32; 4] = [0.036681502, 0.27463176, 0.5610987, 0.76974183];
    const S1_B: [f32; 4] = [0.13654763, 0.42313862, 0.67754006, 0.83988965];
    const S2_A: [f32; 2] = [0.079866424, 0.54535365];
    const S2_B: [f32; 2] = [0.28382933, 0.8344119];

    pub const fn new() -> Self {
        Self {
            stage1: HalfBand2x::new(Self::S1_A, Self::S1_B),
            stage2: HalfBand2x::new(Self::S2_A, Self::S2_B),
        }
    }

    pub fn clear(&mut self) {
        self.stage1.clear();
        self.stage2.clear();
    }

    /// Upsample a single 1x sample into 4 consecutive 4x samples.
    #[inline]
    pub fn upsample(&mut self, x: f32) -> [f32; 4] {
        let s2 = self.stage1.upsample(x);
        let a = self.stage2.upsample(s2[0]);
        let b = self.stage2.upsample(s2[1]);
        [a[0], a[1], b[0], b[1]]
    }

    /// Downsample 4 consecutive 4x samples back into a single 1x sample.
    #[inline]
    pub fn downsample(&mut self, samples: [f32; 4]) -> f32 {
        let d0 = self.stage2.downsample([samples[0], samples[1]]);
        let d1 = self.stage2.downsample([samples[2], samples[3]]);
        self.stage1.downsample([d0, d1])
    }

    /// Run a nonlinear per-sample closure at 4x oversampling and decimate back to 1x.
    #[inline]
    pub fn process_with<F: FnMut(f32) -> f32>(&mut self, x: f32, mut f: F) -> f32 {
        let up = self.upsample(x);
        let out = [f(up[0]), f(up[1]), f(up[2]), f(up[3])];
        self.downsample(out)
    }
}

impl Default for Oversampler4x {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 2. WDF Amp, Distortion Pedal & Cabinet Rig (`SympToneRig`)
// ============================================================================

pub const TONE_RIG_PARAM_COUNT: usize = 16;
pub const TONE_RIG_PRESET_COUNT: usize = 12;

/// Wave Digital Filter (WDF) diode clipper pedal topology.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiodeTopology {
    /// Clean bypass of the front-end diode clipper stage.
    Bypass = 0,
    /// Matched anti-parallel silicon diode pair (odd-harmonic tight crunch).
    SymmetricSilicon = 1,
    /// 2-forward / 1-reverse asymmetric diode pair (warm 2nd-harmonic soft overdrive).
    AsymmetricOverdrive = 2,
    /// Low-threshold asymmetric fuzz clipper with coupling-cap bias sag.
    HardClipFuzz = 3,
}

impl DiodeTopology {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Bypass,
            1 => Self::SymmetricSilicon,
            2 => Self::AsymmetricOverdrive,
            _ => Self::HardClipFuzz,
        }
    }
}

/// Modal speaker cabinet voicing models.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CabinetVoicing {
    /// Flat direct output (no speaker cabinet filtering).
    DirectBypass = 0,
    /// Classic closed-back 4x12 British stack (tight 105 Hz punch, 2.4 kHz bite).
    Stack4x12British = 1,
    /// Open-back 1x12 Tweed combo (warm 145 Hz body, 900 Hz bark, open top).
    Combo1x12Tweed = 2,
    /// Crisp 2x12 Jazz Clean combo (deep 85 Hz low end, scooped mids, glossy top).
    Twin2x12JazzClean = 3,
    /// Punchy 4x10 Bass Cabinet (65 Hz sub thump, 420 Hz growl, smooth 3.6 kHz roll-off).
    Cab4x10Bass = 4,
}

impl CabinetVoicing {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::DirectBypass,
            1 => Self::Stack4x12British,
            2 => Self::Combo1x12Tweed,
            3 => Self::Twin2x12JazzClean,
            _ => Self::Cab4x10Bass,
        }
    }
}

pub const TONE_RIG_PARAM_SPECS: [ParamSpec; TONE_RIG_PARAM_COUNT] = [
    ParamSpec::new(0, "Pedal Topology", "Pedal", 0.0, 3.0, 2.0, "", true),
    ParamSpec::new(1, "Pedal Drive", "Pedal", 0.0, 1.0, 0.45, "%", false),
    ParamSpec::new(2, "Pedal Tone", "Pedal", 0.0, 1.0, 0.58, "%", false),
    ParamSpec::new(3, "Preamp Gain", "Amp", 0.0, 1.0, 0.48, "%", false),
    ParamSpec::new(4, "Power Sag", "Amp", 0.0, 1.0, 0.35, "%", false),
    ParamSpec::new(5, "Bass", "Tone Stack", -1.0, 1.0, 0.10, "", false),
    ParamSpec::new(6, "Mid", "Tone Stack", -1.0, 1.0, 0.05, "", false),
    ParamSpec::new(7, "Treble", "Tone Stack", -1.0, 1.0, 0.15, "", false),
    ParamSpec::new(8, "Presence", "Tone Stack", -1.0, 1.0, 0.10, "", false),
    ParamSpec::new(9, "Cabinet Voicing", "Cabinet", 0.0, 4.0, 1.0, "", true),
    ParamSpec::new(10, "Cab Air", "Cabinet", 0.0, 1.0, 0.50, "%", false),
    ParamSpec::new(11, "Stereo Width", "Cabinet", 0.0, 1.0, 0.25, "%", false),
    ParamSpec::new(12, "Noise Gate dB", "Utility", -90.0, -20.0, -90.0, "dB", false),
    ParamSpec::new(13, "Dry/Wet Mix", "Output", 0.0, 1.0, 1.0, "%", false),
    ParamSpec::new(14, "Master Volume", "Output", 0.0, 2.0, 0.85, "x", false),
    ParamSpec::new(15, "Oversample 4x", "Engine", 0.0, 1.0, 1.0, "", true),
];

#[derive(Debug, Clone, Copy)]
pub struct ToneRigPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
    pub params: [f32; TONE_RIG_PARAM_COUNT],
}

pub const TONE_RIG_PRESETS: [ToneRigPreset; TONE_RIG_PRESET_COUNT] = [
    ToneRigPreset {
        name: "Clean Tweed",
        category: "Clean",
        author: "SYMP Studio",
        // Top, PDrv, PTone, Pre, Sag, Bass, Mid, Treb, Pres, Cab, Air, Width, Gate, Mix, Vol, OS4x
        params: [0.0, 0.15, 0.55, 0.22, 0.28, 0.15, 0.10, 0.12, 0.05, 2.0, 0.55, 0.20, -90.0, 1.0, 0.92, 1.0],
    },
    ToneRigPreset {
        name: "Edge of Breakup",
        category: "Crunch",
        author: "SYMP Studio",
        params: [2.0, 0.32, 0.60, 0.42, 0.42, 0.05, 0.18, 0.22, 0.15, 2.0, 0.52, 0.25, -90.0, 1.0, 0.88, 1.0],
    },
    ToneRigPreset {
        name: "Asymmetric Overdrive",
        category: "Overdrive",
        author: "SYMP Studio",
        params: [2.0, 0.62, 0.62, 0.50, 0.38, -0.05, 0.28, 0.20, 0.18, 1.0, 0.50, 0.25, -90.0, 1.0, 0.85, 1.0],
    },
    ToneRigPreset {
        name: "British Crunch Stack",
        category: "Crunch",
        author: "SYMP Studio",
        params: [1.0, 0.48, 0.58, 0.62, 0.48, 0.12, 0.25, 0.28, 0.25, 1.0, 0.55, 0.30, -90.0, 1.0, 0.85, 1.0],
    },
    ToneRigPreset {
        name: "High-Gain Stack",
        category: "High-Gain",
        author: "SYMP Studio",
        params: [1.0, 0.78, 0.68, 0.85, 0.30, 0.22, -0.15, 0.35, 0.32, 1.0, 0.58, 0.35, -72.0, 1.0, 0.80, 1.0],
    },
    ToneRigPreset {
        name: "Fuzz Wall",
        category: "Fuzz",
        author: "SYMP Studio",
        params: [3.0, 0.88, 0.52, 0.68, 0.62, 0.35, -0.10, 0.15, 0.10, 1.0, 0.45, 0.30, -78.0, 1.0, 0.78, 1.0],
    },
    ToneRigPreset {
        name: "Warm Bass Amp",
        category: "Bass",
        author: "SYMP Studio",
        params: [0.0, 0.20, 0.45, 0.38, 0.40, 0.38, 0.15, -0.10, -0.05, 4.0, 0.45, 0.10, -90.0, 1.0, 0.90, 1.0],
    },
    ToneRigPreset {
        name: "Jazz Clean Twin",
        category: "Clean",
        author: "SYMP Studio",
        params: [0.0, 0.0, 0.50, 0.15, 0.12, 0.18, -0.20, 0.22, 0.15, 3.0, 0.62, 0.32, -90.0, 1.0, 0.95, 1.0],
    },
    ToneRigPreset {
        name: "Blues Lead Bloom",
        category: "Lead",
        author: "SYMP Studio",
        params: [2.0, 0.58, 0.54, 0.64, 0.68, 0.08, 0.35, 0.18, 0.12, 2.0, 0.48, 0.28, -90.0, 1.0, 0.84, 1.0],
    },
    ToneRigPreset {
        name: "Direct Studio Pedal",
        category: "Pedal",
        author: "SYMP Studio",
        params: [2.0, 0.55, 0.65, 0.18, 0.15, 0.0, 0.12, 0.08, 0.0, 0.0, 0.50, 0.0, -90.0, 1.0, 0.85, 1.0],
    },
    ToneRigPreset {
        name: "Saturated Bass Growl",
        category: "Bass",
        author: "SYMP Studio",
        params: [1.0, 0.52, 0.48, 0.55, 0.45, 0.42, 0.22, 0.05, 0.08, 4.0, 0.52, 0.15, -85.0, 0.85, 0.86, 1.0],
    },
    ToneRigPreset {
        name: "Scooped Modern Metal",
        category: "High-Gain",
        author: "SYMP Studio",
        params: [1.0, 0.84, 0.74, 0.92, 0.22, 0.30, -0.45, 0.42, 0.40, 1.0, 0.65, 0.40, -68.0, 1.0, 0.78, 1.0],
    },
];

/// Wave Digital Filter (WDF) diode clipper with Newton-Raphson implicit solver.
#[derive(Debug, Clone, Copy)]
struct WdfDiodeClipper {
    v_prev: f32,
    cap_state: f32,
    bias_env: f32,
    pre_hp: Biquad,
    post_lp: Biquad,
}

impl WdfDiodeClipper {
    fn new(sr_os: f32) -> Self {
        let mut s = Self {
            v_prev: 0.0,
            cap_state: 0.0,
            bias_env: 0.0,
            pre_hp: Biquad::identity(),
            post_lp: Biquad::identity(),
        };
        s.update_filters(sr_os, 0.58);
        s
    }

    fn clear(&mut self) {
        self.v_prev = 0.0;
        self.cap_state = 0.0;
        self.bias_env = 0.0;
        self.pre_hp.clear();
        self.post_lp.clear();
    }

    fn update_filters(&mut self, sr_os: f32, tone: f32) {
        // Classic overdrive mid-hump high-pass before clipping (~180..360 Hz)
        self.pre_hp.set_highpass(sr_os, 160.0 + 180.0 * tone, 0.707);
        // Post-clipper tone low-pass (~1.4 kHz .. 7.8 kHz)
        let lp_hz = 1400.0 * (5.6_f32).powf(tone.clamp(0.0, 1.0));
        self.post_lp.set_lowpass(sr_os, lp_hz, 0.72);
    }

    /// Solve WDF nonlinear diode port `v + R * i_d(v) - a = 0` via damped Newton-Raphson.
    #[inline]
    fn solve_diode(&mut self, a: f32, topo: DiodeTopology, drive: f32) -> f32 {
        // Port impedance scales with drive to sweep seamlessly from clean to saturated.
        let r_port = 1.0 + 14.0 * drive * drive;
        let is_cur = 2.52e-4_f32; // Scaled saturation current for normalized audio volts
        let mut v = self.v_prev.clamp(-2.5, 2.5);

        match topo {
            DiodeTopology::Bypass => a,
            DiodeTopology::SymmetricSilicon => {
                let inv_nvt = 1.0 / 0.14;
                for _ in 0..5 {
                    let arg = (v * inv_nvt).clamp(-16.0, 16.0);
                    let ep = arg.exp();
                    let em = 1.0 / ep;
                    let sh = 0.5 * (ep - em);
                    let ch = 0.5 * (ep + em);
                    let id = 2.0 * is_cur * sh;
                    let did = 2.0 * is_cur * inv_nvt * ch;
                    let f = v + r_port * id - a;
                    let df = 1.0 + r_port * did;
                    let step = (f / df).clamp(-0.6, 0.6);
                    v -= step;
                    if step.abs() < 1e-5 {
                        break;
                    }
                }
                self.v_prev = v;
                v
            }
            DiodeTopology::AsymmetricOverdrive => {
                // 2 series diodes forward (n_fwd = 2*n) vs 1 diode reverse (n_rev = n)
                let inv_fwd = 1.0 / 0.26;
                let inv_rev = 1.0 / 0.13;
                for _ in 0..5 {
                    let arg_f = (v * inv_fwd).clamp(-16.0, 16.0);
                    let arg_r = (-v * inv_rev).clamp(-16.0, 16.0);
                    let ef = arg_f.exp();
                    let er = arg_r.exp();
                    let id = is_cur * (ef - er);
                    let did = is_cur * (inv_fwd * ef + inv_rev * er);
                    let f = v + r_port * id - a;
                    let df = 1.0 + r_port * did;
                    let step = (f / df).clamp(-0.6, 0.6);
                    v -= step;
                    if step.abs() < 1e-5 {
                        break;
                    }
                }
                self.v_prev = v;
                v
            }
            DiodeTopology::HardClipFuzz => {
                // Low-threshold asymmetric fuzz with dynamic coupling-cap bias sag
                self.bias_env += 0.0008 * (a.abs() - self.bias_env);
                let a_biased = a - 0.24 * drive * self.bias_env;
                let inv_fwd = 1.0 / 0.075;
                let inv_rev = 1.0 / 0.11;
                let r_fuzz = 2.0 + 28.0 * drive * drive;
                for _ in 0..6 {
                    let arg_f = (v * inv_fwd).clamp(-16.0, 16.0);
                    let arg_r = (-v * inv_rev).clamp(-16.0, 16.0);
                    let ef = arg_f.exp();
                    let er = arg_r.exp();
                    let id = is_cur * (ef - er);
                    let did = is_cur * (inv_fwd * ef + inv_rev * er);
                    let f = v + r_fuzz * id - a_biased;
                    let df = 1.0 + r_fuzz * did;
                    let step = (f / df).clamp(-0.45, 0.45);
                    v -= step;
                    if step.abs() < 1e-5 {
                        break;
                    }
                }
                self.v_prev = v;
                v
            }
        }
    }

    #[inline]
    fn process(&mut self, x: f32, topo: DiodeTopology, drive: f32) -> f32 {
        if topo == DiodeTopology::Bypass {
            return x;
        }
        // Pre-clipper HPF + WDF shunt capacitor coupling state
        let hp = self.pre_hp.process(x);
        let gain = 1.0 + 18.0 * drive * drive;
        let incident = hp * gain + 0.15 * self.cap_state;
        let v_out = self.solve_diode(incident, topo, drive);
        self.cap_state = 0.85 * self.cap_state + 0.15 * (incident - v_out);
        // Compensate gain slightly so bypassed vs engaged levels feel musical
        let norm = v_out * (1.35 + 0.45 * drive);
        self.post_lp.process(norm)
    }
}

/// Multi-stage tube triode preamp + dynamic power-amp sag stage.
#[derive(Debug, Clone, Copy)]
struct TriodeAmpStage {
    inter_dc: SrDcBlocker,
    sag_env: f32,
    sag_atk: f32,
    sag_rel: f32,
}

impl TriodeAmpStage {
    fn new(sr_os: f32) -> Self {
        Self {
            inter_dc: SrDcBlocker::new(sr_os, 38.0),
            sag_env: 0.0,
            sag_atk: one_pole_coeff(0.012, sr_os),
            sag_rel: one_pole_coeff(0.140, sr_os),
        }
    }

    fn set_sample_rate(&mut self, sr_os: f32) {
        self.inter_dc.set_sample_rate(sr_os, 38.0);
        self.sag_atk = one_pole_coeff(0.012, sr_os);
        self.sag_rel = one_pole_coeff(0.140, sr_os);
    }

    fn clear(&mut self) {
        self.inter_dc.clear();
        self.sag_env = 0.0;
    }

    /// Asymmetric triode transfer curve: positive grid conduction rounds softly earlier than
    /// negative cutoff, generating warm 2nd + 3rd harmonics.
    #[inline]
    fn triode_transfer(v_in: f32, bias: f32, rail: f32) -> f32 {
        let g = v_in + bias;
        // Grid conduction attenuation on positive peaks
        let g_eff = if g > 0.25 {
            0.25 + (g - 0.25) / (1.0 + 0.65 * (g - 0.25))
        } else {
            g
        };
        let inv_rail = 1.0 / rail.max(0.35);
        let y = rail * (g_eff * inv_rail).tanh();
        let y0 = rail * (bias * inv_rail).tanh();
        y - y0
    }

    #[inline]
    fn process(&mut self, x: f32, preamp_gain: f32, sag_amt: f32) -> f32 {
        let g1 = 1.0 + 8.5 * preamp_gain * preamp_gain;
        // Triode stage 1 (cathode biased)
        let s1 = Self::triode_transfer(x * g1, -0.14, 1.0);
        let s1_ac = self.inter_dc.process(s1);

        // Triode stage 2 (hotter second gain stage)
        let g2 = 1.0 + 4.5 * preamp_gain;
        let s2 = Self::triode_transfer(s1_ac * g2, 0.11, 1.0);

        // Power-amp B+ supply sag envelope
        let current_draw = s2.abs().min(2.5);
        let coeff = if current_draw > self.sag_env {
            self.sag_atk
        } else {
            self.sag_rel
        };
        self.sag_env = coeff * self.sag_env + (1.0 - coeff) * current_draw;

        // Dynamic B+ rail drops under heavy chords -> natural bloom & compression
        let rail = (1.0 - 0.52 * sag_amt * (self.sag_env / (1.0 + self.sag_env))).clamp(0.45, 1.0);
        let power_out = rail * ((s2 * (1.15 + 0.6 * sag_amt)) / rail).tanh();
        power_out * (1.0 / (1.0 + 0.25 * preamp_gain))
    }
}

/// Passive 3-band tone stack + power-amp presence + 4 modal cabinet voicings.
#[derive(Debug, Clone, Copy)]
struct ToneStackAndCab {
    bass: Biquad,
    mid: Biquad,
    treble: Biquad,
    presence: Biquad,
    cab_hp: Biquad,
    cab_res1: Biquad,
    cab_res2: Biquad,
    cab_notch: Biquad,
    cab_lp1: Biquad,
    cab_lp2: Biquad,
}

impl ToneStackAndCab {
    fn new() -> Self {
        Self {
            bass: Biquad::identity(),
            mid: Biquad::identity(),
            treble: Biquad::identity(),
            presence: Biquad::identity(),
            cab_hp: Biquad::identity(),
            cab_res1: Biquad::identity(),
            cab_res2: Biquad::identity(),
            cab_notch: Biquad::identity(),
            cab_lp1: Biquad::identity(),
            cab_lp2: Biquad::identity(),
        }
    }

    fn clear(&mut self) {
        self.bass.clear();
        self.mid.clear();
        self.treble.clear();
        self.presence.clear();
        self.cab_hp.clear();
        self.cab_res1.clear();
        self.cab_res2.clear();
        self.cab_notch.clear();
        self.cab_lp1.clear();
        self.cab_lp2.clear();
    }

    fn update_tone(&mut self, sr: f32, bass: f32, mid: f32, treble: f32, presence: f32) {
        self.bass.set_low_shelf(sr, 115.0, 0.75, bass * 10.0);
        // Passive TMB interaction: boosting mids slightly shifts center frequency
        let mid_fc = 620.0 + 140.0 * mid;
        self.mid.set_peaking(sr, mid_fc, 0.95, mid * 9.0);
        self.treble.set_high_shelf(sr, 2600.0, 0.72, treble * 10.0);
        self.presence.set_high_shelf(sr, 4300.0, 0.85, presence * 7.5);
    }

    fn update_cab(&mut self, sr: f32, voicing: CabinetVoicing, air: f32, ch_offset: f32) {
        // Subtle stereo mic offset (+/- 4%) for dual-mic width when stereo_width > 0
        let detune = 1.0 + ch_offset;
        let air_scale = 0.72 + 0.56 * air.clamp(0.0, 1.0);
        match voicing {
            CabinetVoicing::DirectBypass => {
                self.cab_hp = Biquad::identity();
                self.cab_res1 = Biquad::identity();
                self.cab_res2 = Biquad::identity();
                self.cab_notch = Biquad::identity();
                self.cab_lp1 = Biquad::identity();
                self.cab_lp2 = Biquad::identity();
            }
            CabinetVoicing::Stack4x12British => {
                self.cab_hp.set_highpass(sr, 72.0, 0.85);
                self.cab_res1.set_peaking(sr, 108.0 * detune, 1.8, 4.5);
                self.cab_res2.set_peaking(sr, 2450.0 * detune, 1.4, 4.2);
                self.cab_notch.set_peaking(sr, 4050.0 * detune, 3.2, -6.5);
                self.cab_lp1.set_lowpass(sr, 5200.0 * air_scale, 0.82);
                self.cab_lp2.set_lowpass(sr, 6400.0 * air_scale, 0.707);
            }
            CabinetVoicing::Combo1x12Tweed => {
                self.cab_hp.set_highpass(sr, 85.0, 0.78);
                self.cab_res1.set_peaking(sr, 148.0 * detune, 1.5, 3.8);
                self.cab_res2.set_peaking(sr, 920.0 * detune, 1.2, 3.2);
                self.cab_notch.set_peaking(sr, 3300.0 * detune, 2.4, -4.0);
                self.cab_lp1.set_lowpass(sr, 6100.0 * air_scale, 0.76);
                self.cab_lp2.set_lowpass(sr, 7600.0 * air_scale, 0.707);
            }
            CabinetVoicing::Twin2x12JazzClean => {
                self.cab_hp.set_highpass(sr, 60.0, 0.72);
                self.cab_res1.set_peaking(sr, 92.0 * detune, 1.3, 3.0);
                self.cab_res2.set_peaking(sr, 540.0 * detune, 1.0, -3.2);
                self.cab_notch.set_peaking(sr, 2850.0 * detune, 2.2, 2.5);
                self.cab_lp1.set_lowpass(sr, 7200.0 * air_scale, 0.72);
                self.cab_lp2.set_lowpass(sr, 9200.0 * air_scale, 0.707);
            }
            CabinetVoicing::Cab4x10Bass => {
                self.cab_hp.set_highpass(sr, 38.0, 0.80);
                self.cab_res1.set_peaking(sr, 68.0 * detune, 1.6, 5.2);
                self.cab_res2.set_peaking(sr, 420.0 * detune, 1.3, 2.8);
                self.cab_notch.set_peaking(sr, 1450.0 * detune, 2.0, -3.5);
                self.cab_lp1.set_lowpass(sr, 3600.0 * air_scale, 0.78);
                self.cab_lp2.set_lowpass(sr, 4800.0 * air_scale, 0.707);
            }
        }
    }

    #[inline]
    fn process(&mut self, x: f32, voicing: CabinetVoicing) -> f32 {
        let mut y = self.bass.process(x);
        y = self.mid.process(y);
        y = self.treble.process(y);
        y = self.presence.process(y);
        if voicing != CabinetVoicing::DirectBypass {
            y = self.cab_hp.process(y);
            y = self.cab_res1.process(y);
            y = self.cab_res2.process(y);
            y = self.cab_notch.process(y);
            y = self.cab_lp1.process(y);
            y = self.cab_lp2.process(y);
        }
        y
    }
}

/// WDF Amp, Distortion Pedal & Modal Speaker Cabinet Rig.
pub struct SympToneRig {
    sr: f32,
    params: [f32; TONE_RIG_PARAM_COUNT],
    os_l: Oversampler4x,
    os_r: Oversampler4x,
    diode_l: WdfDiodeClipper,
    diode_r: WdfDiodeClipper,
    amp_l: TriodeAmpStage,
    amp_r: TriodeAmpStage,
    cab_l: ToneStackAndCab,
    cab_r: ToneStackAndCab,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    gate_env: f32,
    gate_gain: f32,
    gate_atk: f32,
    gate_rel: f32,
    dirty_filters: bool,
}

impl SympToneRig {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut params = [0.0; TONE_RIG_PARAM_COUNT];
        for (i, spec) in TONE_RIG_PARAM_SPECS.iter().enumerate() {
            params[i] = spec.default;
        }
        let mut rig = Self {
            sr,
            params,
            os_l: Oversampler4x::new(),
            os_r: Oversampler4x::new(),
            diode_l: WdfDiodeClipper::new(sr * 4.0),
            diode_r: WdfDiodeClipper::new(sr * 4.0),
            amp_l: TriodeAmpStage::new(sr * 4.0),
            amp_r: TriodeAmpStage::new(sr * 4.0),
            cab_l: ToneStackAndCab::new(),
            cab_r: ToneStackAndCab::new(),
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
            gate_env: 0.0,
            gate_gain: 1.0,
            gate_atk: one_pole_coeff(0.002, sr),
            gate_rel: one_pole_coeff(0.065, sr),
            dirty_filters: true,
        };
        rig.sync_filters();
        rig
    }

    fn sync_filters(&mut self) {
        let os_on = self.params[15] >= 0.5;
        let sr_nl = if os_on { self.sr * 4.0 } else { self.sr };
        let pedal_tone = self.params[2];
        self.diode_l.update_filters(sr_nl, pedal_tone);
        self.diode_r.update_filters(sr_nl, pedal_tone);
        self.amp_l.set_sample_rate(sr_nl);
        self.amp_r.set_sample_rate(sr_nl);

        let bass = self.params[5];
        let mid = self.params[6];
        let treble = self.params[7];
        let presence = self.params[8];
        self.cab_l.update_tone(self.sr, bass, mid, treble, presence);
        self.cab_r.update_tone(self.sr, bass, mid, treble, presence);

        let voicing = CabinetVoicing::from_index(self.params[9].round() as usize);
        let air = self.params[10];
        let width_detune = 0.055 * self.params[11];
        self.cab_l.update_cab(self.sr, voicing, air, -width_detune);
        self.cab_r.update_cab(self.sr, voicing, air, width_detune);
        self.dirty_filters = false;
    }
}

impl SympEffect for SympToneRig {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.tone_rig"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Tone Rig"
    }

    fn category(&self) -> &'static str {
        "Amp & Drive"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &TONE_RIG_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < TONE_RIG_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < TONE_RIG_PARAM_COUNT {
            let clamped = TONE_RIG_PARAM_SPECS[idx].clamp(value);
            if (self.params[idx] - clamped).abs() > 1e-7 {
                self.params[idx] = clamped;
                if matches!(idx, 2 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 15) {
                    self.dirty_filters = true;
                }
            }
        }
    }

    fn preset_count(&self) -> usize {
        TONE_RIG_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(TONE_RIG_PRESET_COUNT - 1);
        let p = &TONE_RIG_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: p.author,
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(TONE_RIG_PRESET_COUNT - 1);
        self.params = TONE_RIG_PRESETS[idx].params;
        self.dirty_filters = true;
        self.sync_filters();
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr, 18.0);
        self.dc_r.set_sample_rate(self.sr, 18.0);
        self.gate_atk = one_pole_coeff(0.002, self.sr);
        self.gate_rel = one_pole_coeff(0.065, self.sr);
        self.dirty_filters = true;
        self.sync_filters();
    }

    fn reset(&mut self) {
        self.os_l.clear();
        self.os_r.clear();
        self.diode_l.clear();
        self.diode_r.clear();
        self.amp_l.clear();
        self.amp_r.clear();
        self.cab_l.clear();
        self.cab_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.gate_env = 0.0;
        self.gate_gain = 1.0;
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        if self.dirty_filters {
            self.sync_filters();
        }
        let n = l.len().min(r.len());
        let topo = DiodeTopology::from_index(self.params[0].round() as usize);
        let pedal_drive = self.params[1];
        let preamp_gain = self.params[3];
        let sag_amt = self.params[4];
        let voicing = CabinetVoicing::from_index(self.params[9].round() as usize);
        let gate_db = self.params[12];
        let gate_active = gate_db > -89.5;
        let gate_thresh = db_to_lin(gate_db);
        let mix = self.params[13];
        let master = self.params[14];
        let os_on = self.params[15] >= 0.5;

        for i in 0..n {
            let dry_l = l[i];
            let dry_r = r[i];

            // Optional input noise gate
            let g_in = if gate_active {
                let peak = dry_l.abs().max(dry_r.abs());
                let c = if peak > self.gate_env { self.gate_atk } else { self.gate_rel };
                self.gate_env = c * self.gate_env + (1.0 - c) * peak;
                let target = if self.gate_env >= gate_thresh {
                    1.0
                } else {
                    (self.gate_env / gate_thresh.max(1e-6)).powi(2)
                };
                self.gate_gain = 0.992 * self.gate_gain + 0.008 * target;
                self.gate_gain
            } else {
                1.0
            };

            let in_l = dry_l * g_in;
            let in_r = dry_r * g_in;

            // Nonlinear pedal + triode preamp + power-amp sag (4x oversampled by default)
            let (nl_l, nl_r) = if os_on {
                let diode_l = &mut self.diode_l;
                let amp_l = &mut self.amp_l;
                let yl = self.os_l.process_with(in_l, |s| {
                    let p = diode_l.process(s, topo, pedal_drive);
                    amp_l.process(p, preamp_gain, sag_amt)
                });
                let diode_r = &mut self.diode_r;
                let amp_r = &mut self.amp_r;
                let yr = self.os_r.process_with(in_r, |s| {
                    let p = diode_r.process(s, topo, pedal_drive);
                    amp_r.process(p, preamp_gain, sag_amt)
                });
                (yl, yr)
            } else {
                let pl = self.diode_l.process(in_l, topo, pedal_drive);
                let pr = self.diode_r.process(in_r, topo, pedal_drive);
                (
                    self.amp_l.process(pl, preamp_gain, sag_amt),
                    self.amp_r.process(pr, preamp_gain, sag_amt),
                )
            };

            // Tone stack + modal cabinet + DC blocker
            let wet_l = self.dc_l.process(self.cab_l.process(nl_l, voicing));
            let wet_r = self.dc_r.process(self.cab_r.process(nl_r, voicing));

            let out_l = (dry_l * (1.0 - mix) + wet_l * mix) * master;
            let out_r = (dry_r * (1.0 - mix) + wet_r * mix) * master;

            l[i] = soft_ceiling(out_l);
            r[i] = soft_ceiling(out_r);
        }
    }
}

// ============================================================================
// 3. Dual-Channel 512-Stage BBD Stereo Flanger (`SympBbdFlanger`)
// ============================================================================

pub const BBD_FLANGER_PARAM_COUNT: usize = 14;
pub const BBD_FLANGER_PRESET_COUNT: usize = 16;
const BBD_STAGES: usize = 512;
const THROUGH_ZERO_BUF_LEN: usize = 512;

/// Modulation source for `SympBbdFlanger`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlangeModSource {
    Sine = 0,
    Triangle = 1,
    Manual = 2,
    EnvFollow = 3,
}

impl FlangeModSource {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Sine,
            1 => Self::Triangle,
            2 => Self::Manual,
            _ => Self::EnvFollow,
        }
    }
}

pub const BBD_FLANGER_PARAM_SPECS: [ParamSpec; BBD_FLANGER_PARAM_COUNT] = [
    ParamSpec::new(0, "Mod Source", "LFO", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(1, "LFO Rate Hz", "LFO", 0.05, 10.0, 0.35, "Hz", false),
    ParamSpec::new(2, "Sweep Depth", "LFO", 0.0, 1.0, 0.65, "%", false),
    ParamSpec::new(3, "Manual Delay ms", "Delay", 0.52, 10.10, 2.35, "ms", false),
    ParamSpec::new(4, "Regeneration", "Feedback", -0.92, 0.92, 0.55, "%", false),
    ParamSpec::new(5, "Cross Feedback", "Feedback", 0.0, 1.0, 0.35, "%", false),
    ParamSpec::new(6, "Stereo Phase", "Stereo", 0.0, 180.0, 180.0, "deg", false),
    ParamSpec::new(7, "Through-Zero", "Delay", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(8, "Filter Track", "BBD", 0.0, 1.0, 0.75, "%", false),
    ParamSpec::new(9, "Compander", "BBD", 0.0, 1.0, 0.70, "%", false),
    ParamSpec::new(10, "BBD Drive", "BBD", 0.0, 1.0, 0.25, "%", false),
    ParamSpec::new(11, "Env Sensitivity", "LFO", 0.0, 1.0, 0.50, "%", false),
    ParamSpec::new(12, "Dry/Wet Mix", "Output", 0.0, 1.0, 0.50, "%", false),
    ParamSpec::new(13, "Output Gain", "Output", 0.0, 1.5, 1.0, "x", false),
];

#[derive(Debug, Clone, Copy)]
pub struct BbdFlangerPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
    pub params: [f32; BBD_FLANGER_PARAM_COUNT],
}

pub const BBD_FLANGER_PRESETS: [BbdFlangerPreset; BBD_FLANGER_PRESET_COUNT] = [
    BbdFlangerPreset {
        name: "Classic 80s Jet",
        category: "Classic",
        author: "SYMP Studio",
        // Src, Rate, Depth, Delay, Regen, XFb, Phase, TZ, Track, Comp, Drive, Env, Mix, Out
        params: [1.0, 0.09, 0.95, 2.35, 0.86, 0.35, 180.0, 0.0, 0.88, 0.78, 0.32, 0.40, 0.54, 1.0],
    },
    BbdFlangerPreset {
        name: "Through-Zero Hollow",
        category: "Tape",
        author: "SYMP Studio",
        params: [1.0, 0.25, 0.94, 2.35, -0.82, 0.25, 180.0, 1.0, 0.82, 0.80, 0.28, 0.30, 0.50, 1.0],
    },
    BbdFlangerPreset {
        name: "Deep Stereo Choir",
        category: "Stereo",
        author: "SYMP Studio",
        params: [0.0, 0.95, 0.42, 2.20, 0.42, 0.38, 180.0, 0.0, 0.76, 0.82, 0.20, 0.30, 0.45, 1.0],
    },
    BbdFlangerPreset {
        name: "Negative-Regen Metallic",
        category: "Resonant",
        author: "SYMP Studio",
        params: [1.0, 0.20, 0.72, 1.65, -0.86, 0.45, 180.0, 0.0, 0.90, 0.68, 0.38, 0.40, 0.56, 1.0],
    },
    BbdFlangerPreset {
        name: "Slow Ambient Waves",
        category: "Ambient",
        author: "SYMP Studio",
        params: [0.0, 0.14, 0.86, 2.80, 0.62, 0.52, 180.0, 0.0, 0.80, 0.82, 0.24, 0.30, 0.48, 1.0],
    },
    BbdFlangerPreset {
        name: "Auto-Env Funk Wah",
        category: "Creative",
        author: "SYMP Studio",
        params: [3.0, 0.30, 0.84, 1.25, 0.82, 0.30, 140.0, 0.0, 0.88, 0.75, 0.30, 0.85, 0.50, 1.0],
    },
    BbdFlangerPreset {
        name: "Warm Analog Chorus",
        category: "Modulation",
        author: "SYMP Studio",
        params: [0.0, 0.68, 0.24, 6.40, 0.05, 0.18, 150.0, 0.0, 0.68, 0.82, 0.22, 0.20, 0.48, 1.0],
    },
    BbdFlangerPreset {
        name: "Vocal Rack Flange",
        category: "Vocal",
        author: "SYMP Studio",
        params: [0.0, 0.26, 0.74, 2.40, 0.34, 0.28, 140.0, 0.0, 0.80, 0.85, 0.20, 0.35, 0.44, 1.0],
    },
    BbdFlangerPreset {
        name: "Through-Zero Breakdown",
        category: "Tape",
        author: "SYMP Studio",
        params: [0.0, 0.22, 0.48, 2.35, 0.78, 0.30, 180.0, 1.0, 0.85, 0.78, 0.30, 0.30, 0.60, 1.0],
    },
    BbdFlangerPreset {
        name: "Dynamic Horn Flange",
        category: "Creative",
        author: "SYMP Studio",
        params: [3.0, 0.20, 0.92, 1.80, 0.28, 0.32, 180.0, 0.0, 0.78, 0.80, 0.25, 0.72, 0.42, 1.0],
    },
    BbdFlangerPreset {
        name: "Vintage Cassette Flutter",
        category: "Lo-Fi",
        author: "SYMP Studio",
        params: [0.0, 0.58, 0.68, 1.60, 0.0, 0.10, 90.0, 0.0, 0.92, 0.88, 0.55, 0.20, 0.85, 1.0],
    },
    BbdFlangerPreset {
        name: "Manual Phase Comb",
        category: "Filter",
        author: "SYMP Studio",
        params: [2.0, 0.25, 0.0, 2.50, 0.82, 0.20, 90.0, 1.0, 0.88, 0.72, 0.28, 0.0, 0.52, 1.0],
    },
    BbdFlangerPreset {
        name: "Manual Stereo Widener",
        category: "Stereo",
        author: "SYMP Studio",
        params: [2.0, 0.25, 0.0, 3.20, 0.30, 0.22, 180.0, 0.0, 0.72, 0.78, 0.18, 0.0, 0.42, 1.0],
    },
    BbdFlangerPreset {
        name: "Drum Comb Enhancer",
        category: "Drums",
        author: "SYMP Studio",
        params: [3.0, 0.35, 0.56, 1.15, 0.74, 0.20, 120.0, 1.0, 0.86, 0.76, 0.32, 0.78, 0.38, 1.0],
    },
    BbdFlangerPreset {
        name: "Liquid Cross-Matrix",
        category: "Stereo",
        author: "SYMP Studio",
        params: [0.0, 0.85, 0.52, 2.90, 0.66, 0.85, 180.0, 0.0, 0.80, 0.76, 0.30, 0.40, 0.52, 1.0],
    },
    BbdFlangerPreset {
        name: "Negative-Regen Vapor",
        category: "Resonant",
        author: "SYMP Studio",
        params: [1.0, 1.65, 0.72, 1.45, -0.88, 0.62, 180.0, 1.0, 0.92, 0.84, 0.42, 0.50, 0.56, 1.0],
    },
];

/// Single 512-stage variable-clock bucket-brigade delay line with charge-transfer HF roll-off,
/// clock-tracking 4th-order Sallen-Key anti-aliasing & reconstruction filters, and RMS compander.
struct BbdChannel {
    buckets: [f32; BBD_STAGES],
    write_idx: usize,
    clock_phase: f32,
    last_in: f32,
    last_out: f32,
    prev_out: f32,
    cti_state: f32,
    // 4th-order Sallen-Key anti-aliasing (pre) and reconstruction (post) low-pass filters
    // (cascaded 4th + 4th = 8th-order >= 48 dB/oct roll-off) + wet pre-emphasis shelf
    aa_lp: CytomicSvf,
    rec_lp: CytomicSvf,
    pre_emph: Biquad,
    // RMS Compander envelopes (pre-compress -> BBD -> matched post-expand)
    comp_env: f32,
    exp_env: f32,
    comp_coeff: f32,
    exp_coeff: f32,
    // Matched short dry delay for through-zero flanging
    dry_buf: [f32; THROUGH_ZERO_BUF_LEN],
    dry_idx: usize,
    dc: SrDcBlocker,
}

impl BbdChannel {
    fn new(sr: f32) -> Self {
        let mut pre_emph = Biquad::identity();
        pre_emph.set_high_shelf(sr, 680.0, 0.72, 3.8);
        Self {
            buckets: [0.0; BBD_STAGES],
            write_idx: 0,
            clock_phase: 0.0,
            last_in: 0.0,
            last_out: 0.0,
            prev_out: 0.0,
            cti_state: 0.0,
            aa_lp: CytomicSvf::new(),
            rec_lp: CytomicSvf::new(),
            pre_emph,
            comp_env: 1e-4,
            exp_env: 1e-4,
            comp_coeff: one_pole_coeff(0.0165, sr),
            exp_coeff: one_pole_coeff(0.0240, sr),
            dry_buf: [0.0; THROUGH_ZERO_BUF_LEN],
            dry_idx: 0,
            dc: SrDcBlocker::new(sr, 16.0),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.pre_emph.set_high_shelf(sr, 680.0, 0.72, 3.8);
        self.comp_coeff = one_pole_coeff(0.0165, sr);
        self.exp_coeff = one_pole_coeff(0.0240, sr);
        self.dc.set_sample_rate(sr, 16.0);
    }

    fn clear(&mut self) {
        self.buckets.fill(0.0);
        self.write_idx = 0;
        self.clock_phase = 0.0;
        self.last_in = 0.0;
        self.last_out = 0.0;
        self.prev_out = 0.0;
        self.cti_state = 0.0;
        self.aa_lp.clear();
        self.rec_lp.clear();
        self.pre_emph.clear();
        self.comp_env = 1e-4;
        self.exp_env = 1e-4;
        self.dry_buf.fill(0.0);
        self.dry_idx = 0;
        self.dc.clear();
    }

    #[inline]
    fn process(
        &mut self,
        x_in: f32,
        delay_ms: f32,
        filter_track: f32,
        compander_amt: f32,
        bbd_drive: f32,
        sr: f32,
    ) -> f32 {
        // 1. RMS Pre-Compressor (2:1) into BBD (calibrated 16.5 ms attack time constant)
        let sq_in = x_in * x_in;
        self.comp_env = self.comp_coeff * self.comp_env + (1.0 - self.comp_coeff) * sq_in;
        let rms_in = (self.comp_env + 1e-5).sqrt();
        let comp_gain = 1.0 + compander_amt * ((0.28 / rms_in).sqrt().clamp(0.35, 3.2) - 1.0);
        let pre_comp = self.pre_emph.process(x_in * comp_gain) * 0.87;

        // 2. Clock rate for a 512-stage BBD: T_d = N / (2 * f_clk) => f_clk = 256 / T_d
        //    Calibrated sweep: 0.52 ms (492 kHz) .. 10.10 ms (25.3 kHz)
        let delay_sec = (delay_ms * 0.001).clamp(0.00050, 0.012);
        let f_clk = (BBD_STAGES as f32 * 0.5) / delay_sec;

        // 3. Clock-tracking 4th-order Sallen-Key Anti-Aliasing LPF (pairs with post 4th-order = 8th-order)
        //    Calibrated -3 dB corner: ~11.3 kHz at 0.52 ms down to ~9.0 kHz at 10.10 ms
        let max_fc = (sr * 0.38).min(12_400.0);
        let track_fc = (0.36 * f_clk).clamp(8_900.0, max_fc);
        let fixed_fc = (sr * 0.38).min(12_200.0);
        let aa_fc = fixed_fc + filter_track * (track_fc - fixed_fc);
        let aa_q = 0.88 + 0.14 * filter_track;
        let filtered_in = self.aa_lp.process(pre_comp, aa_fc, aa_q, SvfMode::Lp24, sr);

        // 4. Variable-clock 512-stage BBD stepping with charge-transfer inefficiency & asymmetric headroom
        let drive_gain = 1.0 + 1.85 * bbd_drive;
        let inv_drive = 1.0 / drive_gain;
        let asym_bias = 0.024 * bbd_drive;
        let step_ratio = (f_clk / sr).clamp(0.15, 64.0);
        self.clock_phase += step_ratio;

        // Number of bucket transfers occurring within this audio sample period
        let ticks = self.clock_phase.floor() as usize;
        if ticks > 0 {
            self.clock_phase -= ticks as f32;
            let inv_ticks = 1.0 / ticks as f32;
            // Charge-transfer inefficiency (CTI) softens HF gracefully as clock slows toward 25 kHz
            let cti = 0.018 + 0.032 * (1.0 - (f_clk / 120_000.0).clamp(0.0, 1.0));
            for t in 1..=ticks {
                let frac = t as f32 * inv_ticks;
                let sample_at_tick = self.last_in + frac * (filtered_in - self.last_in);
                let driven = sample_at_tick * drive_gain;
                let asym = driven + asym_bias * driven * driven;
                let sat = asym.tanh() * inv_drive;
                self.cti_state = (1.0 - cti) * sat + cti * self.cti_state;

                // Read oldest bucket before overwriting
                self.prev_out = self.last_out;
                self.last_out = self.buckets[self.write_idx];
                self.buckets[self.write_idx] = self.cti_state;
                self.write_idx = (self.write_idx + 1) & (BBD_STAGES - 1);
            }
        }
        self.last_in = filtered_in;

        // Fractional interpolation between last two bucket outputs removes zipper noise
        // while preserving sample-and-hold BBD character.
        let bbd_raw = self.prev_out + self.clock_phase.clamp(0.0, 1.0) * (self.last_out - self.prev_out);

        // 5. Clock-tracking 4th-order Sallen-Key Reconstruction LPF (completes 8th-order response)
        let rec_out = self.rec_lp.process(bbd_raw, aa_fc, aa_q, SvfMode::Lp24, sr);

        // 6. Matched RMS Post-Expander (1:2) restoring dynamics (calibrated 24 ms release time constant)
        let sq_out = rec_out * rec_out;
        self.exp_env = self.exp_coeff * self.exp_env + (1.0 - self.exp_coeff) * sq_out;
        let rms_out = (self.exp_env + 1e-5).sqrt();
        let exp_ratio = (rms_out / 0.28).clamp(0.32, 2.8).powf(0.94);
        let exp_gain = 1.0 + compander_amt * (exp_ratio - 1.0);
        self.dc.process(rec_out * exp_gain)
    }

    #[inline]
    fn delay_dry(&mut self, dry: f32, delay_samples: f32) -> f32 {
        self.dry_buf[self.dry_idx] = dry;
        let d = delay_samples.clamp(1.0, (THROUGH_ZERO_BUF_LEN - 2) as f32);
        let d_int = d.floor() as usize;
        let frac = d - d_int as f32;
        let i0 = (self.dry_idx + THROUGH_ZERO_BUF_LEN - d_int) & (THROUGH_ZERO_BUF_LEN - 1);
        let i1 = (i0 + THROUGH_ZERO_BUF_LEN - 1) & (THROUGH_ZERO_BUF_LEN - 1);
        self.dry_idx = (self.dry_idx + 1) & (THROUGH_ZERO_BUF_LEN - 1);
        self.dry_buf[i0] + frac * (self.dry_buf[i1] - self.dry_buf[i0])
    }
}

/// Dual-channel 512-stage BBD stereo flanger with compander, tracking Sallen-Key filters,
/// opposing stereo LFO, through-zero mode, and cross-channel regeneration.
pub struct SympBbdFlanger {
    sr: f32,
    params: [f32; BBD_FLANGER_PARAM_COUNT],
    ch_l: BbdChannel,
    ch_r: BbdChannel,
    lfo_phase: f32,
    fb_l: f32,
    fb_r: f32,
    env_follow: f32,
    env_atk: f32,
    env_rel: f32,
}

impl SympBbdFlanger {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut params = [0.0; BBD_FLANGER_PARAM_COUNT];
        for (i, spec) in BBD_FLANGER_PARAM_SPECS.iter().enumerate() {
            params[i] = spec.default;
        }
        Self {
            sr,
            params,
            ch_l: BbdChannel::new(sr),
            ch_r: BbdChannel::new(sr),
            lfo_phase: 0.0,
            fb_l: 0.0,
            fb_r: 0.0,
            env_follow: 0.0,
            env_atk: one_pole_coeff(0.008, sr),
            env_rel: one_pole_coeff(0.160, sr),
        }
    }

    #[inline]
    fn eval_lfo(phase: f32, src: FlangeModSource) -> f32 {
        let p = phase - phase.floor();
        match src {
            FlangeModSource::Sine => (p * TAU).sin(),
            FlangeModSource::Triangle => {
                if p < 0.25 {
                    4.0 * p
                } else if p < 0.75 {
                    2.0 - 4.0 * p
                } else {
                    4.0 * p - 4.0
                }
            }
            FlangeModSource::Manual | FlangeModSource::EnvFollow => 0.0,
        }
    }
}

impl SympEffect for SympBbdFlanger {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.bbd_flanger"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Bucket Flanger"
    }

    fn category(&self) -> &'static str {
        "Modulation"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &BBD_FLANGER_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < BBD_FLANGER_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < BBD_FLANGER_PARAM_COUNT {
            self.params[idx] = BBD_FLANGER_PARAM_SPECS[idx].clamp(value);
        }
    }

    fn preset_count(&self) -> usize {
        BBD_FLANGER_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(BBD_FLANGER_PRESET_COUNT - 1);
        let p = &BBD_FLANGER_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: p.author,
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(BBD_FLANGER_PRESET_COUNT - 1);
        self.params = BBD_FLANGER_PRESETS[idx].params;
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.ch_l.set_sample_rate(self.sr);
        self.ch_r.set_sample_rate(self.sr);
        self.env_atk = one_pole_coeff(0.008, self.sr);
        self.env_rel = one_pole_coeff(0.160, self.sr);
    }

    fn reset(&mut self) {
        self.ch_l.clear();
        self.ch_r.clear();
        self.lfo_phase = 0.0;
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.env_follow = 0.0;
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = l.len().min(r.len());
        let src = FlangeModSource::from_index(self.params[0].round() as usize);
        let rate_hz = self.params[1];
        let depth = self.params[2];
        let base_ms = self.params[3];
        let regen = self.params[4];
        let cross_fb = self.params[5];
        let phase_offset = self.params[6] / 360.0;
        let through_zero = self.params[7] >= 0.5;
        let filter_track = self.params[8];
        let compander = self.params[9];
        let bbd_drive = self.params[10];
        let env_sens = self.params[11];
        let mix = self.params[12];
        let out_gain = self.params[13];

        let phase_inc = rate_hz / self.sr;
        // Compensate 8th-order Sallen-Key group delay (~0.11 ms) for accurate through-zero alignment
        let tz_dry_samples = ((base_ms + 0.11) * 0.001 * self.sr)
            .clamp(4.0, (THROUGH_ZERO_BUF_LEN - 4) as f32);

        for i in 0..n {
            let dry_l = l[i];
            let dry_r = r[i];

            // Envelope follower for dynamic flange mode
            let det = 0.5 * (dry_l.abs() + dry_r.abs());
            let ec = if det > self.env_follow { self.env_atk } else { self.env_rel };
            self.env_follow = ec * self.env_follow + (1.0 - ec) * det;

            let (mod_l, mod_r) = match src {
                FlangeModSource::Sine | FlangeModSource::Triangle => {
                    let ml = Self::eval_lfo(self.lfo_phase, src);
                    let mr = Self::eval_lfo(self.lfo_phase + phase_offset, src);
                    (ml, mr)
                }
                FlangeModSource::Manual => (0.0, 0.0),
                FlangeModSource::EnvFollow => {
                    let e = (self.env_follow * (1.5 + 4.5 * env_sens)).clamp(0.0, 1.0);
                    // Opposing stereo offset for envelope sweep
                    let ml = 2.0 * e - 1.0;
                    let mr = if phase_offset > 0.25 { -ml } else { ml };
                    (ml, mr)
                }
            };

            self.lfo_phase += phase_inc;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }

            // Exponential delay sweep calibrated to 19:1 BBD clock ratio (~0.52 ms .. 10.10 ms)
            let span = depth * 2.05;
            let delay_l = (base_ms * (2.0_f32).powf(mod_l * span)).clamp(0.52, 10.10);
            let delay_r = (base_ms * (2.0_f32).powf(mod_r * span)).clamp(0.52, 10.10);

            // Cross-channel regeneration matrix (soft-limited for runaway safety)
            let fb_to_l = regen * ((1.0 - cross_fb) * self.fb_l + cross_fb * self.fb_r);
            let fb_to_r = regen * ((1.0 - cross_fb) * self.fb_r + cross_fb * self.fb_l);

            let bbd_in_l = (dry_l + fb_to_l).tanh();
            let bbd_in_r = (dry_r + fb_to_r).tanh();

            let wet_l = self.ch_l.process(bbd_in_l, delay_l, filter_track, compander, bbd_drive, self.sr);
            let wet_r = self.ch_r.process(bbd_in_r, delay_r, filter_track, compander, bbd_drive, self.sr);

            self.fb_l = wet_l;
            self.fb_r = wet_r;

            let ref_l = if through_zero {
                self.ch_l.delay_dry(dry_l, tz_dry_samples)
            } else {
                dry_l
            };
            let ref_r = if through_zero {
                self.ch_r.delay_dry(dry_r, tz_dry_samples)
            } else {
                dry_r
            };

            // Align wet polarity with regeneration sign so feedback poles reinforce comb peaks
            // while opposing phases produce deep comb cancellation notches (and deep through-zero null).
            let wet_pol = if regen < 0.0 { -1.0 } else { 1.0 };
            let out_l = (ref_l * (1.0 - mix) + wet_pol * wet_l * mix) * out_gain;
            let out_r = (ref_r * (1.0 - mix) + wet_pol * wet_r * mix) * out_gain;

            l[i] = soft_ceiling(out_l);
            r[i] = soft_ceiling(out_r);
        }
    }
}

// ============================================================================
// 4. Circuit-Topology FET & Dual-Stage Opto Studio Compressor (`SympAnalogComp`)
// ============================================================================

pub const ANALOG_COMP_PARAM_COUNT: usize = 14;
pub const ANALOG_COMP_PRESET_COUNT: usize = 10;

/// Circuit topology selectable on `SympAnalogComp`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnalogCompMode {
    /// Feedback FET peak limiter with nonlinear JFET gain cell and All-Buttons Slam mode.
    FetFeedback = 0,
    /// Dual-stage photoresistor optical leveler with electro-luminescent tail memory.
    OptoCell = 1,
    /// Serial studio chain: fast feedback FET catching peaks into smooth optical leveler.
    FetIntoOpto = 2,
}

impl AnalogCompMode {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::FetFeedback,
            1 => Self::OptoCell,
            _ => Self::FetIntoOpto,
        }
    }
}

/// Stepped ratio selector for the FET stage, including authentic All-Buttons-In Slam mode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FetRatioMode {
    Ratio2 = 0,
    Ratio4 = 1,
    Ratio8 = 2,
    Ratio20 = 3,
    AllButtonsSlam = 4,
}

impl FetRatioMode {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Ratio2,
            1 => Self::Ratio4,
            2 => Self::Ratio8,
            3 => Self::Ratio20,
            _ => Self::AllButtonsSlam,
        }
    }

    #[inline]
    pub fn ratio_value(self) -> f32 {
        match self {
            Self::Ratio2 => 2.0,
            Self::Ratio4 => 4.0,
            Self::Ratio8 => 8.0,
            Self::Ratio20 => 20.0,
            Self::AllButtonsSlam => 18.0,
        }
    }
}

pub const ANALOG_COMP_PARAM_SPECS: [ParamSpec; ANALOG_COMP_PARAM_COUNT] = [
    ParamSpec::new(0, "Topology", "Circuit", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(1, "Input Drive dB", "Input", -12.0, 24.0, 6.0, "dB", false),
    ParamSpec::new(2, "Threshold dB", "Detector", -42.0, 0.0, -18.0, "dB", false),
    ParamSpec::new(3, "FET Ratio", "FET", 0.0, 4.0, 1.0, "", true),
    ParamSpec::new(4, "Attack ms", "Envelope", 0.05, 25.0, 1.0, "ms", false),
    ParamSpec::new(5, "Release ms", "Envelope", 40.0, 1100.0, 220.0, "ms", false),
    ParamSpec::new(6, "Opto Peak Red", "Opto", 0.0, 1.0, 0.50, "%", false),
    ParamSpec::new(7, "Opto Memory s", "Opto", 1.5, 4.0, 2.5, "s", false),
    ParamSpec::new(8, "Sidechain HPF Hz", "Sidechain", 20.0, 250.0, 60.0, "Hz", false),
    ParamSpec::new(9, "Stereo Link", "Sidechain", 0.0, 1.0, 1.0, "%", false),
    ParamSpec::new(10, "Transformer Iron", "Color", 0.0, 1.0, 0.35, "%", false),
    ParamSpec::new(11, "Makeup Gain dB", "Output", -12.0, 24.0, 2.0, "dB", false),
    ParamSpec::new(12, "Dry/Wet Mix", "Output", 0.0, 1.0, 1.0, "%", false),
    ParamSpec::new(13, "Output Gain", "Output", 0.0, 1.5, 1.0, "x", false),
];

#[derive(Debug, Clone, Copy)]
pub struct AnalogCompPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
    pub params: [f32; ANALOG_COMP_PARAM_COUNT],
}

pub const ANALOG_COMP_PRESETS: [AnalogCompPreset; ANALOG_COMP_PRESET_COUNT] = [
    AnalogCompPreset {
        name: "Vocal Opto Leveler",
        category: "Vocal",
        author: "SYMP Studio",
        // Topo, InDrv, Thr, Ratio, Atk, Rel, OptoPR, OptoMem, ScHpf, Link, Iron, Makeup, Mix, Out
        params: [1.0, 4.0, -18.0, 1.0, 10.0, 300.0, 0.58, 2.6, 85.0, 1.0, 0.42, 3.5, 1.0, 1.0],
    },
    AnalogCompPreset {
        name: "Drum Bus Slam",
        category: "Drums",
        author: "SYMP Studio",
        params: [0.0, 9.0, -22.0, 4.0, 0.4, 95.0, 0.0, 2.0, 55.0, 1.0, 0.68, 5.0, 0.72, 1.0],
    },
    AnalogCompPreset {
        name: "FET Snare Crack",
        category: "Drums",
        author: "SYMP Studio",
        params: [0.0, 6.0, -20.0, 2.0, 3.5, 80.0, 0.0, 2.0, 70.0, 0.85, 0.48, 4.0, 1.0, 1.0],
    },
    AnalogCompPreset {
        name: "Bass Glue",
        category: "Bass",
        author: "SYMP Studio",
        params: [1.0, 5.0, -20.0, 1.0, 8.0, 260.0, 0.62, 2.2, 42.0, 1.0, 0.52, 4.0, 1.0, 1.0],
    },
    AnalogCompPreset {
        name: "Acoustic Guitar Silk",
        category: "Instrument",
        author: "SYMP Studio",
        params: [1.0, 3.0, -16.0, 0.0, 12.0, 320.0, 0.44, 2.8, 110.0, 0.90, 0.28, 2.5, 0.88, 1.0],
    },
    AnalogCompPreset {
        name: "Master Bus Transformer",
        category: "Mastering",
        author: "SYMP Studio",
        params: [0.0, 2.5, -14.0, 0.0, 12.0, 240.0, 0.0, 2.5, 95.0, 1.0, 0.40, 1.5, 0.90, 1.0],
    },
    AnalogCompPreset {
        name: "Vocal Chain Serial",
        category: "Vocal",
        author: "SYMP Studio",
        params: [2.0, 5.5, -18.0, 1.0, 1.2, 140.0, 0.48, 2.6, 90.0, 1.0, 0.38, 4.0, 1.0, 1.0],
    },
    AnalogCompPreset {
        name: "Parallel Room Crush",
        category: "Drums",
        author: "SYMP Studio",
        params: [0.0, 12.0, -26.0, 4.0, 0.15, 70.0, 0.0, 1.8, 45.0, 1.0, 0.78, 7.0, 0.42, 1.0],
    },
    AnalogCompPreset {
        name: "Warm Piano Opto",
        category: "Keys",
        author: "SYMP Studio",
        params: [1.0, 3.5, -17.0, 0.0, 10.0, 360.0, 0.50, 3.4, 65.0, 1.0, 0.36, 3.0, 0.92, 1.0],
    },
    AnalogCompPreset {
        name: "Aggressive Rock Vocals",
        category: "Vocal",
        author: "SYMP Studio",
        params: [0.0, 8.0, -21.0, 3.0, 0.35, 110.0, 0.0, 2.0, 100.0, 1.0, 0.58, 5.5, 1.0, 1.0],
    },
];

/// Class-A transformer core hysteresis model (run at 4x oversampling).
#[derive(Debug, Clone, Copy)]
struct TransformerStage {
    flux: f32,
    flux_decay: f32,
}

impl TransformerStage {
    fn new(sr_os: f32) -> Self {
        Self {
            flux: 0.0,
            flux_decay: one_pole_coeff(0.0045, sr_os),
        }
    }

    fn set_sample_rate(&mut self, sr_os: f32) {
        self.flux_decay = one_pole_coeff(0.0045, sr_os);
    }

    fn clear(&mut self) {
        self.flux = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32, iron: f32) -> f32 {
        if iron <= 1e-4 {
            return x;
        }
        // Low-frequency magnetic core flux integration creates frequency-dependent
        // hysteresis warmth (richer lows, clean non-fizzy highs).
        self.flux = self.flux_decay * self.flux + (1.0 - self.flux_decay) * x;
        let drive = 1.0 + 2.4 * iron;
        let asym = 0.08 * iron * self.flux * self.flux;
        let sat = ((x + 0.28 * iron * self.flux) * drive + asym).tanh() / drive;
        x * (1.0 - iron) + sat * iron
    }
}

/// Circuit-topology Feedback FET & Dual-Stage Opto Studio Compressor.
pub struct SympAnalogComp {
    sr: f32,
    params: [f32; ANALOG_COMP_PARAM_COUNT],
    // Sidechain HPF filters
    sc_hpf_l: Biquad,
    sc_hpf_r: Biquad,
    // Feedback FET state (post-gain-cell feedback signal + JFET control voltage)
    fb_sig_l: f32,
    fb_sig_r: f32,
    fet_gr_db_l: f32,
    fet_gr_db_r: f32,
    // Dual-stage photoresistor memory state (fast ~60 ms + slow 1.5..4.0 s tail)
    opto_fast_l: f32,
    opto_fast_r: f32,
    opto_slow_l: f32,
    opto_slow_r: f32,
    // 4x oversampled transformer stages
    os_l: Oversampler4x,
    os_r: Oversampler4x,
    xfmr_l: TransformerStage,
    xfmr_r: TransformerStage,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    dirty_sc: bool,
    // Last measured gain reduction in dB (useful for metering & tests)
    last_gr_db: f32,
}

impl SympAnalogComp {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut params = [0.0; ANALOG_COMP_PARAM_COUNT];
        for (i, spec) in ANALOG_COMP_PARAM_SPECS.iter().enumerate() {
            params[i] = spec.default;
        }
        let mut c = Self {
            sr,
            params,
            sc_hpf_l: Biquad::identity(),
            sc_hpf_r: Biquad::identity(),
            fb_sig_l: 0.0,
            fb_sig_r: 0.0,
            fet_gr_db_l: 0.0,
            fet_gr_db_r: 0.0,
            opto_fast_l: 0.0,
            opto_fast_r: 0.0,
            opto_slow_l: 0.0,
            opto_slow_r: 0.0,
            os_l: Oversampler4x::new(),
            os_r: Oversampler4x::new(),
            xfmr_l: TransformerStage::new(sr * 4.0),
            xfmr_r: TransformerStage::new(sr * 4.0),
            dc_l: SrDcBlocker::new(sr, 14.0),
            dc_r: SrDcBlocker::new(sr, 14.0),
            dirty_sc: true,
            last_gr_db: 0.0,
        };
        c.sync_sidechain();
        c
    }

    /// Instantaneous gain reduction in dB (0.0 = no reduction, positive = dB reduced).
    #[inline]
    pub fn gain_reduction_db(&self) -> f32 {
        self.last_gr_db
    }

    fn sync_sidechain(&mut self) {
        let hpf_hz = self.params[8];
        self.sc_hpf_l.set_highpass(self.sr, hpf_hz, 0.707);
        self.sc_hpf_r.set_highpass(self.sr, hpf_hz, 0.707);
        self.dirty_sc = false;
    }

    /// Feedback FET gain computer + nonlinear JFET voltage-divider gain cell.
    #[inline]
    fn process_fet_cell(
        x: f32,
        fb_det: f32,
        gr_db_state: &mut f32,
        thresh_db: f32,
        ratio_mode: FetRatioMode,
        atk_coeff: f32,
        rel_coeff: f32,
    ) -> f32 {
        let is_slam = ratio_mode == FetRatioMode::AllButtonsSlam;
        let ratio = ratio_mode.ratio_value();

        // Feedback detector reads post-cell amplitude
        let det_db = lin_to_db(fb_det.abs());
        // In All-Buttons-In (Slam) mode, the bias network lowers effective threshold and
        // creates an aggressive hard-knee/plateau interaction.
        let eff_thresh = if is_slam { thresh_db - 4.5 } else { thresh_db };
        let knee = if is_slam { 2.5 } else { 6.0 };

        let over = det_db - eff_thresh;
        let target_gr_db = if over <= -knee * 0.5 {
            0.0
        } else if over < knee * 0.5 {
            let u = over + knee * 0.5;
            (1.0 - 1.0 / ratio) * (u * u) / (2.0 * knee)
        } else {
            (1.0 - 1.0 / ratio) * over
        };

        // Feedback topology scales steady-state GR smoothly; clamp to physical 36 dB max
        let target_gr_db = (target_gr_db * if is_slam { 1.35 } else { 1.0 }).clamp(0.0, 36.0);

        // In Slam mode, release accelerates aggressively for classic pumping
        let c = if target_gr_db > *gr_db_state {
            atk_coeff
        } else if is_slam {
            rel_coeff * rel_coeff
        } else {
            rel_coeff
        };
        *gr_db_state = c * *gr_db_state + (1.0 - c) * target_gr_db;

        // Nonlinear JFET voltage-divider gain cell:
        // R_ds modulates slightly with drain-source voltage `x`, imparting authentic FET grit.
        let lin_gain = db_to_lin(-*gr_db_state);
        let jfet_nl = if is_slam { 0.24 } else { 0.08 } * (*gr_db_state / 20.0).min(1.0);
        let v_cell = x * lin_gain;
        // Subtle 2nd/3rd harmonic JFET channel modulation
        v_cell - jfet_nl * v_cell * v_cell.abs() + 0.35 * jfet_nl * v_cell * v_cell
    }

    /// Dual-stage photoresistor optical gain cell (fast ~60 ms initial release + slow 1.5..4.0 s tail).
    #[inline]
    fn process_opto_cell(
        x: f32,
        det_sig: f32,
        fast_state: &mut f32,
        slow_state: &mut f32,
        thresh_db: f32,
        peak_red: f32,
        atk_coeff: f32,
        fast_rel: f32,
        slow_rel: f32,
    ) -> (f32, f32) {
        let det_db = lin_to_db(det_sig.abs());
        // Peak reduction scales illumination drive into the electro-luminescent panel
        let illum_thresh = thresh_db + (1.0 - peak_red) * 14.0 - peak_red * 10.0;
        let over = (det_db - illum_thresh).max(0.0);
        // Smooth optical compression curve (~3.5:1..6:1 progressive ratio)
        let target_gr = (over * (0.48 + 0.35 * peak_red)).clamp(0.0, 28.0);

        // Fast photoresistor component (~60 ms release)
        let cf = if target_gr > *fast_state { atk_coeff } else { fast_rel };
        *fast_state = cf * *fast_state + (1.0 - cf) * target_gr;

        // Slow memory tail (1.5..4.0 s release) charges more gradually and holds memory
        let slow_atk = 1.0 - (1.0 - atk_coeff) * 0.25;
        let cs = if target_gr > *slow_state { slow_atk } else { slow_rel };
        *slow_state = cs * *slow_state + (1.0 - cs) * target_gr;

        // Dual-stage release: 52% fast recovery + 48% slow electro-luminescent memory tail
        let total_gr = 0.52 * *fast_state + 0.48 * *slow_state;
        let gain = db_to_lin(-total_gr);
        (x * gain, total_gr)
    }
}

impl SympEffect for SympAnalogComp {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.analog_comp"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Analog Comp"
    }

    fn category(&self) -> &'static str {
        "Dynamics"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &ANALOG_COMP_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < ANALOG_COMP_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < ANALOG_COMP_PARAM_COUNT {
            let clamped = ANALOG_COMP_PARAM_SPECS[idx].clamp(value);
            if (self.params[idx] - clamped).abs() > 1e-7 {
                self.params[idx] = clamped;
                if idx == 8 {
                    self.dirty_sc = true;
                }
            }
        }
    }

    fn preset_count(&self) -> usize {
        ANALOG_COMP_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(ANALOG_COMP_PRESET_COUNT - 1);
        let p = &ANALOG_COMP_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: p.author,
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(ANALOG_COMP_PRESET_COUNT - 1);
        self.params = ANALOG_COMP_PRESETS[idx].params;
        self.dirty_sc = true;
        self.sync_sidechain();
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.xfmr_l.set_sample_rate(self.sr * 4.0);
        self.xfmr_r.set_sample_rate(self.sr * 4.0);
        self.dc_l.set_sample_rate(self.sr, 14.0);
        self.dc_r.set_sample_rate(self.sr, 14.0);
        self.dirty_sc = true;
        self.sync_sidechain();
    }

    fn reset(&mut self) {
        self.sc_hpf_l.clear();
        self.sc_hpf_r.clear();
        self.fb_sig_l = 0.0;
        self.fb_sig_r = 0.0;
        self.fet_gr_db_l = 0.0;
        self.fet_gr_db_r = 0.0;
        self.opto_fast_l = 0.0;
        self.opto_fast_r = 0.0;
        self.opto_slow_l = 0.0;
        self.opto_slow_r = 0.0;
        self.os_l.clear();
        self.os_r.clear();
        self.xfmr_l.clear();
        self.xfmr_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.last_gr_db = 0.0;
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        if self.dirty_sc {
            self.sync_sidechain();
        }
        let n = l.len().min(r.len());
        let mode = AnalogCompMode::from_index(self.params[0].round() as usize);
        let in_drive = db_to_lin(self.params[1]);
        let thresh_db = self.params[2];
        let ratio_mode = FetRatioMode::from_index(self.params[3].round() as usize);
        let atk_coeff = one_pole_coeff(self.params[4] * 0.001, self.sr);
        let rel_coeff = one_pole_coeff(self.params[5] * 0.001, self.sr);
        let opto_pr = self.params[6];
        let opto_mem_sec = self.params[7];
        let link = self.params[9];
        let iron = self.params[10];
        let makeup = db_to_lin(self.params[11]);
        let mix = self.params[12];
        let out_gain = self.params[13];

        // Optical time constants: ~10 ms attack, ~60 ms fast release, 1.5..4.0 s slow memory
        let opto_atk = one_pole_coeff(0.010, self.sr);
        let opto_fast_rel = one_pole_coeff(0.060, self.sr);
        let opto_slow_rel = one_pole_coeff(opto_mem_sec, self.sr);

        for i in 0..n {
            let dry_l = l[i];
            let dry_r = r[i];
            let x_l = dry_l * in_drive;
            let x_r = dry_r * in_drive;

            let (comp_l, comp_r, gr_db) = match mode {
                AnalogCompMode::FetFeedback => {
                    // Feedback detector reads post-cell signal through sidechain HPF
                    let sc_l = self.sc_hpf_l.process(self.fb_sig_l);
                    let sc_r = self.sc_hpf_r.process(self.fb_sig_r);
                    let linked = sc_l.abs().max(sc_r.abs());
                    let det_l = sc_l.abs() * (1.0 - link) + linked * link;
                    let det_r = sc_r.abs() * (1.0 - link) + linked * link;

                    let yl = Self::process_fet_cell(
                        x_l,
                        det_l,
                        &mut self.fet_gr_db_l,
                        thresh_db,
                        ratio_mode,
                        atk_coeff,
                        rel_coeff,
                    );
                    let yr = Self::process_fet_cell(
                        x_r,
                        det_r,
                        &mut self.fet_gr_db_r,
                        thresh_db,
                        ratio_mode,
                        atk_coeff,
                        rel_coeff,
                    );
                    self.fb_sig_l = yl;
                    self.fb_sig_r = yr;
                    (yl, yr, 0.5 * (self.fet_gr_db_l + self.fet_gr_db_r))
                }
                AnalogCompMode::OptoCell => {
                    let sc_l = self.sc_hpf_l.process(x_l);
                    let sc_r = self.sc_hpf_r.process(x_r);
                    let linked = sc_l.abs().max(sc_r.abs());
                    let det_l = sc_l.abs() * (1.0 - link) + linked * link;
                    let det_r = sc_r.abs() * (1.0 - link) + linked * link;

                    let (yl, gr_l) = Self::process_opto_cell(
                        x_l,
                        det_l,
                        &mut self.opto_fast_l,
                        &mut self.opto_slow_l,
                        thresh_db,
                        opto_pr,
                        opto_atk,
                        opto_fast_rel,
                        opto_slow_rel,
                    );
                    let (yr, gr_r) = Self::process_opto_cell(
                        x_r,
                        det_r,
                        &mut self.opto_fast_r,
                        &mut self.opto_slow_r,
                        thresh_db,
                        opto_pr,
                        opto_atk,
                        opto_fast_rel,
                        opto_slow_rel,
                    );
                    (yl, yr, 0.5 * (gr_l + gr_r))
                }
                AnalogCompMode::FetIntoOpto => {
                    // Stage 1: Fast feedback FET peak catcher
                    let sc_l = self.sc_hpf_l.process(self.fb_sig_l);
                    let sc_r = self.sc_hpf_r.process(self.fb_sig_r);
                    let linked = sc_l.abs().max(sc_r.abs());
                    let det_l = sc_l.abs() * (1.0 - link) + linked * link;
                    let det_r = sc_r.abs() * (1.0 - link) + linked * link;

                    let fl = Self::process_fet_cell(
                        x_l,
                        det_l,
                        &mut self.fet_gr_db_l,
                        thresh_db + 3.0,
                        ratio_mode,
                        atk_coeff,
                        rel_coeff,
                    );
                    let fr = Self::process_fet_cell(
                        x_r,
                        det_r,
                        &mut self.fet_gr_db_r,
                        thresh_db + 3.0,
                        ratio_mode,
                        atk_coeff,
                        rel_coeff,
                    );
                    self.fb_sig_l = fl;
                    self.fb_sig_r = fr;

                    // Stage 2: Smooth dual-stage optical leveler
                    let opto_linked = fl.abs().max(fr.abs());
                    let odet_l = fl.abs() * (1.0 - link) + opto_linked * link;
                    let odet_r = fr.abs() * (1.0 - link) + opto_linked * link;

                    let (yl, ogr_l) = Self::process_opto_cell(
                        fl,
                        odet_l,
                        &mut self.opto_fast_l,
                        &mut self.opto_slow_l,
                        thresh_db,
                        opto_pr,
                        opto_atk,
                        opto_fast_rel,
                        opto_slow_rel,
                    );
                    let (yr, ogr_r) = Self::process_opto_cell(
                        fr,
                        odet_r,
                        &mut self.opto_fast_r,
                        &mut self.opto_slow_r,
                        thresh_db,
                        opto_pr,
                        opto_atk,
                        opto_fast_rel,
                        opto_slow_rel,
                    );
                    let gr = 0.5 * (self.fet_gr_db_l + self.fet_gr_db_r) + 0.5 * (ogr_l + ogr_r);
                    (yl, yr, gr)
                }
            };

            self.last_gr_db = gr_db;

            // Makeup gain + 4x oversampled Class-A output transformer hysteresis
            let mk_l = comp_l * makeup;
            let mk_r = comp_r * makeup;

            let xfmr_l = &mut self.xfmr_l;
            let wet_l = self.dc_l.process(self.os_l.process_with(mk_l, |s| xfmr_l.process(s, iron)));
            let xfmr_r = &mut self.xfmr_r;
            let wet_r = self.dc_r.process(self.os_r.process_with(mk_r, |s| xfmr_r.process(s, iron)));

            let out_l = (dry_l * (1.0 - mix) + wet_l * mix) * out_gain;
            let out_r = (dry_r * (1.0 - mix) + wet_r * mix) * out_gain;

            l[i] = soft_ceiling(out_l);
            r[i] = soft_ceiling(out_r);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_signal(len: usize, sr: f32) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0_f32; len];
        let mut r = vec![0.0_f32; len];
        for i in 0..len {
            let t = i as f32 / sr;
            let env = (1.0 - (-t * 25.0).exp()) * (-t * 1.2).exp();
            let s = 0.45 * (TAU * 220.0 * t).sin()
                + 0.25 * (TAU * 330.0 * t).sin()
                + 0.15 * (TAU * 660.0 * t).sin();
            l[i] = s * env;
            r[i] = s * env * 0.95;
        }
        (l, r)
    }

    #[test]
    fn oversampler4x_unity_gain_and_stopband_rejection() {
        let mut os = Oversampler4x::new();

        // 1. Exact unity DC gain
        let mut dc_out = 0.0_f32;
        for _ in 0..256 {
            dc_out = os.process_with(1.0, |x| x);
        }
        assert!(
            (dc_out - 1.0).abs() < 1e-4,
            "Oversampler4x DC gain drifted from 1.0: got {dc_out}"
        );

        // 2. Unity passband gain at 1 kHz (48 kHz SR)
        os.clear();
        let sr = 48_000.0_f32;
        let mut in_energy = 0.0_f32;
        let mut out_energy = 0.0_f32;
        for i in 0..2048 {
            let x = (TAU * 1000.0 * i as f32 / sr).sin();
            let y = os.process_with(x, |s| s);
            if i >= 256 {
                in_energy += x * x;
                out_energy += y * y;
            }
        }
        let ratio = (out_energy / in_energy).sqrt();
        assert!(
            (ratio - 1.0).abs() < 0.01,
            "Oversampler4x 1 kHz unity gain out of tolerance: ratio={ratio}"
        );

        // 3. Stopband rejection: inject 4x-Nyquist alternating +1/-1 inside the 4x domain
        os.clear();
        let mut hf_rms = 0.0_f32;
        for i in 0..256 {
            let y = os.downsample([1.0, -1.0, 1.0, -1.0]);
            if i >= 64 {
                hf_rms += y * y;
            }
        }
        hf_rms = (hf_rms / 192.0).sqrt();
        assert!(
            hf_rms < 1e-3,
            "Oversampler4x failed to reject 4x-Nyquist aliasing: hf_rms={hf_rms}"
        );
    }

    #[test]
    fn all_presets_finite_bounded_and_audible() {
        let sr = 48_000.0_f32;
        let (base_l, base_r) = make_test_signal(4096, sr);

        let mut rig = SympToneRig::new(sr);
        let mut flanger = SympBbdFlanger::new(sr);
        let mut comp = SympAnalogComp::new(sr);

        let effects: [&mut dyn SympEffect; 3] = [&mut rig, &mut flanger, &mut comp];
        for fx in effects {
            let name = fx.display_name();
            let count = fx.preset_count();
            assert!(count >= 10, "{name} has only {count} presets");

            for idx in 0..count {
                let meta = fx.preset_meta(idx);
                fx.load_preset(idx);
                fx.reset();

                let mut l = base_l.clone();
                let mut r = base_r.clone();
                fx.process_stereo(&mut l, &mut r);

                let mut peak = 0.0_f32;
                let mut energy = 0.0_f32;
                for (&sl, &sr_s) in l.iter().zip(r.iter()) {
                    assert!(
                        sl.is_finite() && sr_s.is_finite(),
                        "{name} preset '{}' produced non-finite output",
                        meta.name
                    );
                    peak = peak.max(sl.abs()).max(sr_s.abs());
                    energy += sl * sl + sr_s * sr_s;
                }
                let rms = (energy / (2.0 * l.len() as f32)).sqrt();
                assert!(
                    peak <= 1.0001,
                    "{name} preset '{}' exceeded ceiling: peak={peak}",
                    meta.name
                );
                assert!(
                    rms > 0.01,
                    "{name} preset '{}' too quiet / silent: rms={rms}",
                    meta.name
                );
            }
        }
    }

    #[test]
    fn fet_slam_vs_opto_dual_stage_release() {
        let sr = 48_000.0_f32;

        // 1. Verify FET All-Buttons-In (Slam) compresses harder and adds more harmonic energy than 2:1
        let mut comp_2 = SympAnalogComp::new(sr);
        let mut comp_slam = SympAnalogComp::new(sr);
        for c in [&mut comp_2, &mut comp_slam] {
            c.set_param(0, 0.0); // FetFeedback
            c.set_param(1, 10.0); // Input Drive
            c.set_param(2, -22.0); // Threshold
            c.set_param(4, 0.2); // Fast attack
            c.set_param(5, 100.0); // Release
            c.set_param(11, 0.0); // 0 dB makeup
        }
        comp_2.set_param(3, 0.0); // 2:1
        comp_slam.set_param(3, 4.0); // All-Buttons Slam

        let mut l2 = vec![0.0_f32; 4096];
        let mut r2 = vec![0.0_f32; 4096];
        for i in 0..4096 {
            let s = 0.65 * (TAU * 200.0 * i as f32 / sr).sin();
            l2[i] = s;
            r2[i] = s;
        }
        let mut ls = l2.clone();
        let mut rs = r2.clone();

        comp_2.process_stereo(&mut l2, &mut r2);
        comp_slam.process_stereo(&mut ls, &mut rs);

        assert!(
            comp_slam.gain_reduction_db() > comp_2.gain_reduction_db() + 3.0,
            "Expected FET Slam GR ({}) > 2:1 GR ({}) + 3 dB",
            comp_slam.gain_reduction_db(),
            comp_2.gain_reduction_db()
        );

        // 2. Verify Opto dual-stage release: fast initial drop in first 120 ms, then slow memory tail still holding at 600 ms
        let mut opto = SympAnalogComp::new(sr);
        opto.set_param(0, 1.0); // OptoCell
        opto.set_param(1, 8.0);
        opto.set_param(2, -24.0);
        opto.set_param(6, 0.85); // Peak Red
        opto.set_param(7, 3.0); // 3.0 s slow memory tail

        // Drive hard for 0.5 s to charge both fast and slow photoresistor states
        let mut loud_l = vec![0.0_f32; 24_000];
        let mut loud_r = vec![0.0_f32; 24_000];
        for i in 0..24_000 {
            let s = 0.75 * (TAU * 440.0 * i as f32 / sr).sin();
            loud_l[i] = s;
            loud_r[i] = s;
        }
        opto.process_stereo(&mut loud_l, &mut loud_r);
        let gr_peak = opto.gain_reduction_db();
        assert!(gr_peak > 6.0, "Expected strong Opto GR, got {gr_peak}");

        // Silence for 150 ms -> fast stage drops noticeably
        let mut sil_l = vec![0.0_f32; 7_200];
        let mut sil_r = vec![0.0_f32; 7_200];
        opto.process_stereo(&mut sil_l, &mut sil_r);
        let gr_150ms = opto.gain_reduction_db();

        // Another 450 ms silence (600 ms total) -> slow memory tail still holds > 1.5 dB
        let mut sil2_l = vec![0.0_f32; 21_600];
        let mut sil2_r = vec![0.0_f32; 21_600];
        opto.process_stereo(&mut sil2_l, &mut sil2_r);
        let gr_600ms = opto.gain_reduction_db();

        assert!(
            gr_150ms < gr_peak * 0.78,
            "Opto fast stage did not recover quickly enough: peak={gr_peak}, 150ms={gr_150ms}"
        );
        assert!(
            gr_600ms > 1.5 && gr_600ms < gr_150ms,
            "Opto slow memory tail missing or non-monotonic: 150ms={gr_150ms}, 600ms={gr_600ms}"
        );
    }

    #[test]
    fn bbd_flanger_stereo_decorrelation() {
        let sr = 48_000.0_f32;
        let mut flanger = SympBbdFlanger::new(sr);
        flanger.load_preset(0); // Jet Plane Sweep (180 deg stereo phase)

        // Feed identical mono signal to L and R
        let mut l = vec![0.0_f32; 8192];
        let mut r = vec![0.0_f32; 8192];
        for i in 0..8192 {
            let t = i as f32 / sr;
            let s = 0.35 * (TAU * 330.0 * t).sin() + 0.25 * (TAU * 880.0 * t).sin();
            l[i] = s;
            r[i] = s;
        }
        flanger.process_stereo(&mut l, &mut r);

        let mut diff_energy = 0.0_f32;
        let mut sum_energy = 0.0_f32;
        for i in 1024..8192 {
            let d = l[i] - r[i];
            let s = l[i] + r[i];
            diff_energy += d * d;
            sum_energy += s * s;
        }
        let side_ratio = (diff_energy / sum_energy.max(1e-6)).sqrt();
        assert!(
            side_ratio > 0.08,
            "Expected wide stereo decorrelation from opposing BBD sweeps, got side_ratio={side_ratio}"
        );
    }

    #[test]
    fn bbd_flanger_calibrated_filter_comb_and_harmonics() {
        let sr = 48_000.0_f32;

        // Helper: measure steady-state sine gain (dB) through SympBbdFlanger
        let measure_sine = |flanger: &mut SympBbdFlanger, freq_hz: f32, amp: f32| -> (f32, f32, f32) {
            flanger.reset();
            let settle = 12_000usize;
            let meas = 8_192usize;
            let total = settle + meas;
            let mut l = vec![0.0_f32; total];
            let mut r = vec![0.0_f32; total];
            let w = TAU * freq_hz / sr;
            for i in 0..total {
                let s = amp * (w * i as f32).sin();
                l[i] = s;
                r[i] = s;
            }
            flanger.process_stereo(&mut l, &mut r);

            let harmonic_mag = |mult: f32| -> f32 {
                let mut re = 0.0_f32;
                let mut im = 0.0_f32;
                let mut wsum = 0.0_f32;
                for i in 0..meas {
                    let win = 0.5 * (1.0 - (TAU * i as f32 / meas as f32).cos());
                    let y = l[settle + i];
                    let ph = w * mult * (settle + i) as f32;
                    re += win * y * ph.sin();
                    im += win * y * ph.cos();
                    wsum += win;
                }
                (2.0 * (re * re + im * im).sqrt() / wsum).max(1e-9)
            };
            let h1 = harmonic_mag(1.0);
            let h2 = harmonic_mag(2.0);
            let h3 = harmonic_mag(3.0);
            (lin_to_db(h1 / amp), lin_to_db(h2 / h1), lin_to_db(h3 / h1))
        };

        // 1. Verify 8th-order Sallen-Key wet LPF at min delay (0.56 ms) & max delay (9.81 ms)
        let mut fl = SympBbdFlanger::new(sr);
        fl.set_param(0, 2.0); // Manual
        fl.set_param(2, 0.0); // Depth 0
        fl.set_param(4, 0.0); // Regen 0
        fl.set_param(8, 1.0); // Filter Track 100%
        fl.set_param(9, 0.7); // Compander
        fl.set_param(10, 0.25); // Drive
        fl.set_param(12, 1.0); // 100% Wet

        fl.set_param(3, 0.56);
        let (g4k_min, _, _) = measure_sine(&mut fl, 4_000.0, 0.25);
        let (g11k_min, _, _) = measure_sine(&mut fl, 11_000.0, 0.25);
        let (g18k_min, _, _) = measure_sine(&mut fl, 18_000.0, 0.25);

        fl.set_param(3, 9.81);
        let (g4k_max, _, _) = measure_sine(&mut fl, 4_000.0, 0.25);
        let (g9k_max, _, _) = measure_sine(&mut fl, 9_000.0, 0.25);
        let (g18k_max, _, _) = measure_sine(&mut fl, 18_000.0, 0.25);

        // Passband near 11 kHz at min delay should be gently rolling off; 18 kHz deeply attenuated
        assert!(
            g11k_min - g4k_min > -6.0 && g11k_min - g4k_min < 2.0,
            "Min-delay 11 kHz rel 4 kHz out of range: {:.2} dB",
            g11k_min - g4k_min
        );
        assert!(
            g18k_min - g4k_min < -28.0,
            "Min-delay 18 kHz 8th-order stopband too shallow: {:.2} dB",
            g18k_min - g4k_min
        );
        assert!(
            g9k_max - g4k_max < g11k_min - g4k_min + 2.0 && g18k_max - g4k_max < -32.0,
            "Max-delay 8th-order roll-off mismatch: 9k={:.2} dB, 18k={:.2} dB",
            g9k_max - g4k_max,
            g18k_max - g4k_max
        );

        // 2. Verify BBD saturation produces both even (H2) and odd (H3) harmonics at -6 dBFS
        fl.set_param(3, 0.71);
        let (_, h2_dbc, h3_dbc) = measure_sine(&mut fl, 1_000.0, 0.5);
        assert!(
            h2_dbc > -65.0 && h2_dbc < -25.0,
            "Expected authentic asymmetric H2 in [-65, -25] dBc, got {h2_dbc:.1} dBc"
        );
        assert!(
            h3_dbc > -45.0 && h3_dbc < -12.0,
            "Expected authentic odd H3 in [-45, -12] dBc, got {h3_dbc:.1} dBc"
        );

        // 3. Verify deep comb notch & resonant peak at Manual=2.39 ms, Mix=0.5, Regen=0.80
        fl.set_param(3, 2.39);
        fl.set_param(4, 0.80);
        fl.set_param(12, 0.50);
        let mut min_db = 100.0_f32;
        let mut max_db = -100.0_f32;
        for step in 0..130 {
            let f = 200.0 + step as f32 * 10.0;
            let (g, _, _) = measure_sine(&mut fl, f, 0.20);
            min_db = min_db.min(g);
            max_db = max_db.max(g);
        }
        let comb_span = max_db - min_db;
        assert!(
            comb_span > 18.0,
            "Expected deep resonant comb peak-to-notch span > 18 dB, got {comb_span:.2} dB (max={max_db:.2}, min={min_db:.2})"
        );
    }

    #[test]
    fn bit_determinism_across_all_three_effects() {
        let sr = 48_000.0_f32;
        let (in_l, in_r) = make_test_signal(2048, sr);

        let run_pair = |a: &mut dyn SympEffect, b: &mut dyn SympEffect| {
            a.load_preset(2);
            b.load_preset(2);
            let mut al = in_l.clone();
            let mut ar = in_r.clone();
            let mut bl = in_l.clone();
            let mut br = in_r.clone();
            a.process_stereo(&mut al, &mut ar);
            b.process_stereo(&mut bl, &mut br);
            assert_eq!(al, bl, "{} L channel not bit-deterministic", a.display_name());
            assert_eq!(ar, br, "{} R channel not bit-deterministic", a.display_name());
        };

        run_pair(&mut SympToneRig::new(sr), &mut SympToneRig::new(sr));
        run_pair(&mut SympBbdFlanger::new(sr), &mut SympBbdFlanger::new(sr));
        run_pair(&mut SympAnalogComp::new(sr), &mut SympAnalogComp::new(sr));
    }

    #[test]
    fn sample_rate_invariance_48k_vs_96k() {
        let dur_sec = 0.20_f32;
        let n48 = (48_000.0 * dur_sec) as usize;
        let n96 = (96_000.0 * dur_sec) as usize;

        let (l48_base, r48_base) = make_test_signal(n48, 48_000.0);
        let (l96_base, r96_base) = make_test_signal(n96, 96_000.0);

        let check_sr = |a: &mut dyn SympEffect, b: &mut dyn SympEffect, preset: usize| {
            a.load_preset(preset);
            b.load_preset(preset);
            let mut l48 = l48_base.clone();
            let mut r48 = r48_base.clone();
            let mut l96 = l96_base.clone();
            let mut r96 = r96_base.clone();
            a.process_stereo(&mut l48, &mut r48);
            b.process_stereo(&mut l96, &mut r96);

            let rms48 = (l48.iter().map(|&x| x * x).sum::<f32>() / n48 as f32).sqrt();
            let rms96 = (l96.iter().map(|&x| x * x).sum::<f32>() / n96 as f32).sqrt();
            let db_diff = (lin_to_db(rms48) - lin_to_db(rms96)).abs();
            assert!(
                db_diff < 1.5,
                "{} RMS diverged between 48k ({rms48}) and 96k ({rms96}): {db_diff:.2} dB",
                a.display_name()
            );
        };

        check_sr(&mut SympToneRig::new(48_000.0), &mut SympToneRig::new(96_000.0), 2);
        check_sr(&mut SympBbdFlanger::new(48_000.0), &mut SympBbdFlanger::new(96_000.0), 1);
        check_sr(&mut SympAnalogComp::new(48_000.0), &mut SympAnalogComp::new(96_000.0), 0);
    }

    #[test]
    fn strict_zero_trademarks_in_all_public_strings() {
        const FORBIDDEN: &[&str] = &[
            "tonex",
            "arturia",
            "bl-20",
            "bf-20",
            "bel",
            "1176",
            "la-2a",
            "la2a",
            "tube screamer",
            "marshall",
            "fender",
            "sad512",
            "ne570",
            "ne571",
            "urei",
            "teletronix",
            "boss",
            "ibanez",
            "mesa",
            "vox",
            "ampeg",
            "celestion",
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

        let rig = SympToneRig::new(48_000.0);
        let flanger = SympBbdFlanger::new(48_000.0);
        let comp = SympAnalogComp::new(48_000.0);
        let effects: [&dyn SympEffect; 3] = [&rig, &flanger, &comp];

        for fx in effects {
            check("effect_id", fx.effect_id());
            check("display_name", fx.display_name());
            check("category", fx.category());
            for spec in fx.param_specs() {
                check("param_name", spec.name);
                check("param_group", spec.group);
            }
            for idx in 0..fx.preset_count() {
                let meta = fx.preset_meta(idx);
                check("preset_name", meta.name);
                check("preset_category", meta.category);
                check("preset_author", meta.author);
            }
        }
    }
}
