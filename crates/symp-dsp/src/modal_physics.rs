//! Project SYMP — Modal & Kinetic Physics Synthesis Engines (`modal_physics.rs`).
//!
//! Two zero-dependency, zero-allocation, zero-trademark `SympInstrument` engines:
//! 1. `SympResonatorEngine` (`"org.symp.resonator"`, `"SYMP Resonator"`, `"Physical"`) —
//!    8-voice Dual Coupled Modal Resonator Synthesizer featuring 9 physical acoustic body models
//!    (`String`, `Beam`, `SquaredMembrane`, `Drumhead`, `Plate`, `Marimba`, `OpenTube`,
//!    `ClosedTube`, `GlassBell`), up to 32 damped second-order modal partials per resonator
//!    (64 coupled modes per voice), switchable `Serial A->B` (with eigenmode frequency splitting)
//!    or `Parallel A+B` coupling, dual mallet + continuous noise/bow exciter, spatial strike
//!    position `sin(n * pi * x)`, 18 automatable parameters, and 16 factory presets.
//! 2. `SympCollideEngine` (`"org.symp.collide"`, `"SYMP Collide"`, `"Physics"`) —
//!    Real-time 2D Newtonian Elastic Impact Physics Synthesizer simulating up to 16 kinetic
//!    bodies bouncing inside an acoustic chamber with gravity, restitution, drag, chamber size,
//!    inter-body impact coupling, and 6-scale pitch quantization. Every wall bounce and elastic
//!    body-body impact triggers a velocity-proportional, stereo-panned 6-mode modal resonator
//!    voice feeding a modulated Dattorro `PlateReverb`, with 14 automatable parameters and
//!    10 factory presets.
//!
//! Hard real-time & numerical invariants:
//! - Zero external crate dependencies beyond `symp-model` and internal `symp-dsp` primitives.
//! - Strict 0 heap allocations in `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, and `reset()`.
//! - Sample-rate-invariant resonators, exciters, physics sub-stepping, and reverb across 44.1 / 48 / 96 kHz.
//! - Bit-deterministic (`DetRng`), finite, bounded stereo output (`peak <= 1.0`).

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{FRAC_PI_2, PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::space::soft_limit;

// ============================================================================
// Shared Constants & Helpers
// ============================================================================

pub const RESONATOR_MAX_VOICES: usize = 8;
pub const RESONATOR_MAX_MODES: usize = 32;
pub const RESONATOR_PARAM_COUNT: usize = 18;
pub const RESONATOR_PRESET_COUNT: usize = 16;

pub const COLLIDE_MAX_BODIES: usize = 16;
pub const COLLIDE_MAX_VOICES: usize = 16;
pub const COLLIDE_VOICE_MODES: usize = 6;
pub const COLLIDE_PARAM_COUNT: usize = 14;
pub const COLLIDE_PRESET_COUNT: usize = 10;

const PHYSICS_DT: f32 = 1.0 / 240.0; // Sample-rate-invariant 240 Hz Newtonian physics tick

#[inline]
fn exp_coeff(time_s: f32, sr: f32) -> f32 {
    let samples = (time_s.max(0.0005) * sr).max(1.0);
    1.0 - (-1.0 / samples).exp()
}

#[inline]
fn semitones_ratio(semi: f32) -> f32 {
    2.0_f32.powf(semi * (1.0 / 12.0))
}

#[inline]
fn constant_power_pan(pan: f32) -> (f32, f32) {
    let p = (pan.clamp(-1.0, 1.0) + 1.0) * 0.5;
    let angle = p * FRAC_PI_2;
    (angle.cos(), angle.sin())
}

// ============================================================================
// Physical Acoustic Modal Tables (32 modes each)
// ============================================================================

/// Free-free flexural beam roots (solutions of cos(pi*x)*cosh(pi*x) = 1).
const BEAM_B_FREE: [f32; RESONATOR_MAX_MODES] = [
    1.505_618_7, 2.499_752_7, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5,
    9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5,
    17.5, 18.5, 19.5, 20.5, 21.5, 22.5, 23.5, 24.5,
    25.5, 26.5, 27.5, 28.5, 29.5, 30.5, 31.5, 32.5,
];

/// Circular drumhead membrane Bessel J_{m,n} root ratios normalized to J_{0,1}.
const DRUMHEAD_BESSEL: [f32; RESONATOR_MAX_MODES] = [
    1.000_000, 1.593_341, 2.135_549, 2.295_417, 2.653_066, 2.917_295, 3.155_465, 3.500_147,
    3.598_485, 3.647_451, 4.058_932, 4.131_738, 4.230_439, 4.601_045, 4.610_052, 4.831_885,
    4.903_281, 5.130_769, 5.412_118, 5.540_399, 5.650_842, 5.976_540, 6.152_609, 6.163_137,
    6.208_732, 6.528_612, 6.746_213, 6.848_992, 7.070_708, 7.325_257, 7.468_242, 7.514_501,
];

/// Carved hardwood marimba bar modal ratios (tuned 1:4:10 fundamental + arch-cut overtones).
const MARIMBA_RATIOS: [f32; RESONATOR_MAX_MODES] = [
    1.000_0, 3.939_4, 10.575_8, 19.000_0, 26.757_6, 36.939_4, 49.181_8, 63.181_8,
    78.909_1, 96.393_9, 115.636_4, 136.606_1, 159.363_6, 183.818_2, 210.060_6, 238.030_3,
    267.757_6, 299.242_4, 332.500_0, 367.500_0, 404.250_0, 442.636_4, 482.800_0, 524.700_0,
    568.545_5, 614.000_0, 661.200_0, 710.100_0, 760.800_0, 813.200_0, 867.400_0, 923.300_0,
];

const MARIMBA_GAINS: [f32; RESONATOR_MAX_MODES] = [
    1.00, 0.86, 0.72, 0.58, 0.46, 0.38, 0.32, 0.25,
    0.22, 0.19, 0.16, 0.14, 0.12, 0.11, 0.10, 0.09,
    0.08, 0.07, 0.06, 0.06, 0.05, 0.05, 0.04, 0.04,
    0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02,
];

/// Resonant glass/cast bell modal ratios featuring natural beating doublet pairs.
const GLASS_BELL_RATIOS: [f32; RESONATOR_MAX_MODES] = [
    1.000_000, 1.003_678, 1.897_267, 1.907_971, 2.318_771, 2.332_852, 2.885_574, 2.886_277,
    3.331_211, 3.425_108, 3.689_604, 3.689_919, 3.886_439, 3.890_732, 3.964_833, 4.001_451,
    4.237_190, 4.248_392, 4.835_702, 5.189_684, 5.252_509, 5.254_817, 5.684_219, 5.685_874,
    5.739_285, 5.740_084, 5.779_368, 5.784_035, 5.863_785, 5.910_748, 6.423_826, 6.450_392,
];

const GLASS_BELL_GAINS: [f32; RESONATOR_MAX_MODES] = [
    0.95, 0.62, 0.18, 0.46, 0.96, 0.58, 0.51, 0.16,
    0.70, 0.30, 0.66, 0.31, 0.10, 0.29, 0.55, 0.92,
    0.26, 0.14, 0.43, 0.34, 0.60, 0.22, 0.12, 0.24,
    0.52, 0.54, 0.35, 0.78, 0.74, 0.66, 0.28, 0.14,
];

// ============================================================================
// ENGINE 1: SympResonatorEngine ("org.symp.resonator", "SYMP Resonator")
// ============================================================================

/// Nine physical acoustic resonator geometries.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModalBodyModel {
    String = 0,
    Beam = 1,
    SquaredMembrane = 2,
    Drumhead = 3,
    Plate = 4,
    Marimba = 5,
    OpenTube = 6,
    ClosedTube = 7,
    GlassBell = 8,
}

impl ModalBodyModel {
    #[inline]
    pub fn from_index(idx: u8) -> Self {
        match idx {
            0 => Self::String,
            1 => Self::Beam,
            2 => Self::SquaredMembrane,
            3 => Self::Drumhead,
            4 => Self::Plate,
            5 => Self::Marimba,
            6 => Self::OpenTube,
            7 => Self::ClosedTube,
            _ => Self::GlassBell,
        }
    }
}

/// Coupling topology between Resonator A and Resonator B.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CouplingMode {
    /// Exciter -> Resonator A -> Resonator B with eigenmode frequency splitting.
    Serial = 0,
    /// Exciter -> Resonator A + Resonator B in parallel blend.
    Parallel = 1,
}

impl CouplingMode {
    #[inline]
    pub fn from_index(idx: u8) -> Self {
        if idx == 0 {
            Self::Serial
        } else {
            Self::Parallel
        }
    }
}

/// Fill `ratios` and `gains` for a given `ModalBodyModel` and `material_ratio` (`0.25..=2.0`).
fn fill_body_modes(
    model: ModalBodyModel,
    material_ratio: f32,
    ratios: &mut [f32; RESONATOR_MAX_MODES],
    gains: &mut [f32; RESONATOR_MAX_MODES],
) {
    let r = material_ratio.clamp(0.25, 2.0);
    match model {
        ModalBodyModel::String => {
            for k in 0..RESONATOR_MAX_MODES {
                let n = (k + 1) as f32;
                // Slight material stiffness dispersion controlled by r around 0.78
                let stiff = ((r - 0.78).max(0.0)) * 0.0025;
                ratios[k] = n * (1.0 + stiff * n * n).sqrt();
                gains[k] = 1.0 / (1.0 + 0.04 * (k as f32));
            }
        }
        ModalBodyModel::Beam => {
            // 2D/1D flexural beam modes from free-free roots
            let mut idx = 0usize;
            for m in 1..=4 {
                for n in 0..8 {
                    let mf = m as f32;
                    let bf = BEAM_B_FREE[n] * r;
                    let val = (mf * mf * mf * mf + bf * bf * bf * bf).sqrt();
                    ratios[idx] = val;
                    gains[idx] = 1.0 / (1.0 + 0.05 * (idx as f32));
                    idx += 1;
                }
            }
            let f0 = ratios[0].max(1e-5);
            for k in 0..RESONATOR_MAX_MODES {
                ratios[k] /= f0;
            }
        }
        ModalBodyModel::SquaredMembrane => {
            // 2D rectangular membrane: sqrt(m^2 + (r * n)^2)
            let mut idx = 0usize;
            for m in 1..=4 {
                for n in 1..=8 {
                    let mf = m as f32;
                    let nf = n as f32;
                    ratios[idx] = (mf * mf + (r * nf) * (r * nf)).sqrt();
                    gains[idx] = 1.0 / (1.0 + 0.04 * (idx as f32));
                    idx += 1;
                }
            }
            let f0 = ratios[0].max(1e-5);
            for k in 0..RESONATOR_MAX_MODES {
                ratios[k] /= f0;
            }
        }
        ModalBodyModel::Drumhead => {
            let stretch = 0.75 + 0.32 * r;
            for k in 0..RESONATOR_MAX_MODES {
                ratios[k] = if k == 0 {
                    1.0
                } else {
                    1.0 + (DRUMHEAD_BESSEL[k] - 1.0) * stretch
                };
                gains[k] = 1.0 / (1.0 + 0.035 * (k as f32));
            }
        }
        ModalBodyModel::Plate => {
            // Thin rectangular plate: m^2 + (r * n)^2
            let mut idx = 0usize;
            for m in 1..=4 {
                for n in 1..=8 {
                    let mf = m as f32;
                    let nf = n as f32;
                    ratios[idx] = mf * mf + (r * nf) * (r * nf);
                    gains[idx] = 1.0 / (1.0 + 0.03 * (idx as f32));
                    idx += 1;
                }
            }
            let f0 = ratios[0].max(1e-5);
            for k in 0..RESONATOR_MAX_MODES {
                ratios[k] /= f0;
            }
        }
        ModalBodyModel::Marimba => {
            let arch = 0.85 + 0.19 * r;
            for k in 0..RESONATOR_MAX_MODES {
                ratios[k] = if k == 0 {
                    1.0
                } else {
                    1.0 + (MARIMBA_RATIOS[k] - 1.0) * arch
                };
                gains[k] = MARIMBA_GAINS[k];
            }
        }
        ModalBodyModel::OpenTube => {
            // Open cylindrical pipe: all harmonics 1, 2, 3, ... with end-correction bore factor
            let bore = (r - 0.78) * 0.008;
            for k in 0..RESONATOR_MAX_MODES {
                let n = (k + 1) as f32;
                ratios[k] = n * (1.0 + bore * (n - 1.0)).max(0.5);
                // Open pipe formant rolloff
                gains[k] = 1.0 / (1.0 + 0.12 * (k as f32));
            }
        }
        ModalBodyModel::ClosedTube => {
            // Stopped cylindrical pipe: odd harmonics 1, 3, 5, 7, ...
            let bore = (r - 0.78) * 0.008;
            for k in 0..RESONATOR_MAX_MODES {
                let n = (2 * k + 1) as f32;
                ratios[k] = n * (1.0 + bore * (k as f32)).max(0.5);
                gains[k] = 1.0 / (1.0 + 0.14 * (k as f32));
            }
        }
        ModalBodyModel::GlassBell => {
            let rim = 0.85 + 0.19 * r;
            for k in 0..RESONATOR_MAX_MODES {
                ratios[k] = if k == 0 {
                    1.0
                } else {
                    1.0 + (GLASS_BELL_RATIOS[k] - 1.0) * rim
                };
                gains[k] = GLASS_BELL_GAINS[k];
            }
        }
    }
}

/// Single damped second-order modal resonator partial (zero-allocation, unconditionally stable).
#[derive(Debug, Clone, Copy)]
struct ModalPartial {
    active: bool,
    b0: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl ModalPartial {
    const fn new() -> Self {
        Self {
            active: false,
            b0: 0.0,
            a1: 0.0,
            a2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn clear(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    #[allow(clippy::too_many_arguments)]
    fn configure(
        &mut self,
        mode_index: usize,
        f0_hz: f32,
        ratio: f32,
        model_gain: f32,
        inharmonicity: f32,
        decay_s: f32,
        tone: f32,
        hit_pos: f32,
        sr: f32,
    ) {
        let rm1 = (ratio - 1.0).max(0.0);
        let inharm_mul = (1.0 + inharmonicity * inharmonicity * 0.25 * rm1 * rm1).sqrt();
        let fk = f0_hz * ratio * inharm_mul;
        let max_freq = (sr * 0.44).min(19_500.0);

        if !fk.is_finite() || fk < 18.0 || fk >= max_freq {
            self.active = false;
            self.b0 = 0.0;
            return;
        }

        self.active = true;
        let omega = TAU * fk / sr;

        // Frequency-dependent HF decay tilt (physical internal friction)
        let freq_ratio = (fk / f0_hz.max(20.0)).max(1.0);
        // tone < 0 darkens high modes faster; tone > 0 preserves / brightens high modes
        let hf_damp_exp = (0.55 - 0.45 * tone.clamp(-1.0, 1.0)).clamp(0.08, 1.25);
        let mode_decay = (decay_s / freq_ratio.powf(hf_damp_exp)).clamp(0.008, 18.0);

        // Exact sample-rate-invariant pole radius (e^-3 in mode_decay seconds)
        let r = (-3.0 / (mode_decay * sr)).exp().clamp(0.45, 0.999_95);
        self.a1 = -2.0 * r * omega.cos();
        self.a2 = r * r;

        // Spatial strike amplitude sin(k * pi * hit_pos)
        let k = (mode_index + 1) as f32;
        let hp = hit_pos.clamp(0.03, 0.50);
        let spatial = (PI * k * hp).sin().abs();
        let spatial_safe = if mode_index == 0 {
            spatial.max(0.38)
        } else {
            spatial
        };

        // Spectral tilt gain
        let tone_tilt = freq_ratio.powf(tone.clamp(-1.0, 1.0) * 0.55).clamp(0.08, 2.4);

        // Impulse-invariant & sample-rate-invariant gain factor:
        // alpha = TAU / sr cancels fixed-duration mallet pulse sample count across 48/96 kHz.
        let alpha = TAU / sr;
        self.b0 = alpha * 6.0 * spatial_safe * tone_tilt * model_gain;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        if !self.active {
            return 0.0;
        }
        let y = self.b0 * (x - self.x2) - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Bank of up to 32 damped modal partials forming one physical resonator body.
#[derive(Clone)]
struct ModalBank {
    partials: [ModalPartial; RESONATOR_MAX_MODES],
    num_partials: usize,
}

impl ModalBank {
    fn new() -> Self {
        Self {
            partials: [ModalPartial::new(); RESONATOR_MAX_MODES],
            num_partials: 24,
        }
    }

    fn clear(&mut self) {
        for p in &mut self.partials {
            p.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn configure(
        &mut self,
        f0_hz: f32,
        ratios: &[f32; RESONATOR_MAX_MODES],
        gains: &[f32; RESONATOR_MAX_MODES],
        num_partials: usize,
        inharmonicity: f32,
        decay_s: f32,
        tone: f32,
        hit_pos: f32,
        sr: f32,
    ) {
        self.num_partials = num_partials.clamp(1, RESONATOR_MAX_MODES);
        for k in 0..self.num_partials {
            self.partials[k].configure(
                k,
                f0_hz,
                ratios[k],
                gains[k],
                inharmonicity,
                decay_s,
                tone,
                hit_pos,
                sr,
            );
        }
        for k in self.num_partials..RESONATOR_MAX_MODES {
            self.partials[k].active = false;
            self.partials[k].clear();
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let mut sum = 0.0_f32;
        for k in 0..self.num_partials {
            sum += self.partials[k].process(input);
        }
        sum
    }
}

/// Dual exciter: physical mallet impact pulse + continuous filtered bow/air noise.
#[derive(Clone)]
struct DualExciter {
    // Mallet impact pulse
    mallet_env: f32,
    mallet_decay_mul: f32,
    mallet_click_env: f32,
    mallet_click_mul: f32,
    mallet_svf: CytomicSvf,
    mallet_cutoff_hz: f32,
    // Continuous bow/air noise envelope
    noise_env: f32,
    noise_gate: bool,
    noise_svf: CytomicSvf,
}

impl DualExciter {
    fn new() -> Self {
        Self {
            mallet_env: 0.0,
            mallet_decay_mul: 0.99,
            mallet_click_env: 0.0,
            mallet_click_mul: 0.95,
            mallet_svf: CytomicSvf::new(),
            mallet_cutoff_hz: 2400.0,
            noise_env: 0.0,
            noise_gate: false,
            noise_svf: CytomicSvf::new(),
        }
    }

    fn clear(&mut self) {
        self.mallet_env = 0.0;
        self.mallet_click_env = 0.0;
        self.mallet_svf.clear();
        self.noise_env = 0.0;
        self.noise_gate = false;
        self.noise_svf.clear();
    }

    fn trigger(&mut self, velocity: f32, hardness: f32, sr: f32) {
        let vel = velocity.clamp(0.05, 1.0);
        let hard = hardness.clamp(0.0, 1.0);
        // Hertzian contact law: harder mallet & higher velocity shorten contact time (1.0 ms .. 9.0 ms)
        let vel_contact = vel.powf(-0.2).clamp(0.75, 1.5);
        let contact_s = (0.009 * (0.0010 / 0.009_f32).powf(hard) * vel_contact).clamp(0.0008, 0.014);
        self.mallet_decay_mul = (-1.0 / (contact_s * sr)).exp();
        self.mallet_env = vel;

        // Crisp 0.5..1.6 ms stick/mallet click transient
        let click_s = 0.0016 * (0.0005 / 0.0016_f32).powf(hard);
        self.mallet_click_mul = (-1.0 / (click_s * sr)).exp();
        self.mallet_click_env = vel * (0.20 + 0.80 * hard);

        // Velocity + hardness brighten mallet contact spectrum
        let eff_hard = (hard * 0.72 + vel * 0.28).clamp(0.0, 1.0);
        self.mallet_cutoff_hz = 420.0 * (13_500.0 / 420.0_f32).powf(eff_hard);
        self.noise_gate = true;
    }

    fn release(&mut self) {
        self.noise_gate = false;
    }

    #[inline]
    fn process(
        &mut self,
        mallet_level: f32,
        noise_level: f32,
        noise_cutoff: f32,
        rng: &mut DetRng,
        sr: f32,
    ) -> f32 {
        let mut out = 0.0_f32;
        let sr_comp = (sr / 48_000.0).sqrt();

        // 1. Mallet strike impulse + crisp wood/felt contact click
        if self.mallet_env > 1e-5 || self.mallet_click_env > 1e-5 {
            let raw_noise = rng.next_bipolar() * sr_comp;
            let pulse = self.mallet_env * (1.0 + 0.32 * raw_noise) + self.mallet_click_env * raw_noise * 0.65;
            let shaped = self
                .mallet_svf
                .process(pulse, self.mallet_cutoff_hz, 0.85, SvfMode::Lp12, sr);
            out += shaped * mallet_level * 2.35;
            self.mallet_env *= self.mallet_decay_mul;
            self.mallet_click_env *= self.mallet_click_mul;
        }

        // 2. Continuous bow / blown air noise exciter
        let target = if self.noise_gate { 1.0 } else { 0.0 };
        let c = if self.noise_gate {
            exp_coeff(0.035, sr)
        } else {
            exp_coeff(0.090, sr)
        };
        self.noise_env += c * (target - self.noise_env);

        if noise_level > 1e-4 && self.noise_env > 1e-5 {
            // Scale white noise by sqrt(sr / 48000) for sample-rate-invariant modal excitation energy
            let n = rng.next_bipolar() * sr_comp;
            let bp = self
                .noise_svf
                .process(n, noise_cutoff, 1.4, SvfMode::Bp12, sr);
            out += bp * noise_level * self.noise_env * 1.65;
        }

        out
    }
}

/// Single polyphonic voice of `SympResonatorEngine`.
#[derive(Clone)]
struct ResonatorVoice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    silence_samples: u32,
    pan_l: f32,
    pan_r: f32,
    exciter: DualExciter,
    res_a: ModalBank,
    res_b: ModalBank,
    serial_lp: f32,
}

impl ResonatorVoice {
    fn new() -> Self {
        Self {
            active: false,
            held: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            silence_samples: 0,
            pan_l: 0.7071,
            pan_r: 0.7071,
            exciter: DualExciter::new(),
            res_a: ModalBank::new(),
            res_b: ModalBank::new(),
            serial_lp: 0.0,
        }
    }

    fn clear(&mut self) {
        self.active = false;
        self.held = false;
        self.silence_samples = 0;
        self.exciter.clear();
        self.res_a.clear();
        self.res_b.clear();
        self.serial_lp = 0.0;
    }

    #[allow(clippy::too_many_arguments)]
    fn configure_banks(
        &mut self,
        f0_hz: f32,
        params: &ResonatorParams,
        pitch_bend_mul: f32,
        is_release: bool,
        sr: f32,
    ) {
        let mut ratios_a = [1.0_f32; RESONATOR_MAX_MODES];
        let mut gains_a = [1.0_f32; RESONATOR_MAX_MODES];
        let mut ratios_b = [1.0_f32; RESONATOR_MAX_MODES];
        let mut gains_b = [1.0_f32; RESONATOR_MAX_MODES];

        let model_a = ModalBodyModel::from_index(params.model_a);
        let model_b = ModalBodyModel::from_index(params.model_b);

        fill_body_modes(model_a, params.material_a, &mut ratios_a, &mut gains_a);
        fill_body_modes(model_b, params.material_b, &mut ratios_b, &mut gains_b);

        let tune_b_mul = semitones_ratio(params.tune_b);
        for r in &mut ratios_b {
            *r *= tune_b_mul;
        }

        let n_modes = (params.partials.round() as usize).clamp(8, RESONATOR_MAX_MODES);

        // In Serial A->B coupling, apply physical coupled-oscillator eigenmode frequency splitting
        // f_+- = (fa + fb)/2 +- sqrt(((fa - fb)/2)^2 + k^2)
        if CouplingMode::from_index(params.coupling_mode) == CouplingMode::Serial
            && params.res_mix > 0.02
        {
            let k_couple = 0.015 * params.res_mix;
            let mut shift_a = [0.0_f32; RESONATOR_MAX_MODES];
            let mut shift_b = [0.0_f32; RESONATOR_MAX_MODES];
            for i in 0..n_modes {
                let fa = ratios_a[i];
                for j in 0..n_modes {
                    let fb = ratios_b[j];
                    let diff = (fa - fb).abs();
                    if diff < 0.35 {
                        let half = 0.5 * diff;
                        let split = (half * half + k_couple * k_couple).sqrt() - half;
                        if fa >= fb {
                            shift_a[i] += split;
                            shift_b[j] -= split;
                        } else {
                            shift_a[i] -= split;
                            shift_b[j] += split;
                        }
                    }
                }
            }
            for i in 0..n_modes {
                ratios_a[i] = (ratios_a[i] + shift_a[i]).max(0.25);
                ratios_b[i] = (ratios_b[i] + shift_b[i]).max(0.25);
            }
        }

        let rel_scale = if is_release { 0.45 } else { 1.0 };
        let base_hz = f0_hz * pitch_bend_mul;

        self.res_a.configure(
            base_hz,
            &ratios_a,
            &gains_a,
            n_modes,
            params.inharmonicity_a,
            params.decay_a * rel_scale,
            params.tone_a,
            params.hit_pos,
            sr,
        );
        self.res_b.configure(
            base_hz,
            &ratios_b,
            &gains_b,
            n_modes,
            params.inharmonicity_a * 0.75,
            params.decay_b * rel_scale,
            params.tone_a * 0.8,
            (params.hit_pos * 1.15).clamp(0.03, 0.50),
            sr,
        );
    }

    #[inline]
    fn process(
        &mut self,
        params: &ResonatorParams,
        rng: &mut DetRng,
        sr: f32,
    ) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }

        let exc = self.exciter.process(
            params.mallet_level,
            params.noise_level,
            params.noise_cutoff,
            rng,
            sr,
        );

        let mix = params.res_mix.clamp(0.0, 1.0);
        let out = match CouplingMode::from_index(params.coupling_mode) {
            CouplingMode::Parallel => {
                let a = self.res_a.process(exc);
                let b = self.res_b.process(exc);
                a * (1.0 - mix) + b * mix
            }
            CouplingMode::Serial => {
                let a = self.res_a.process(exc);
                // Gentle coupling bridge filter between A and B
                let c = exp_coeff(0.00018, sr);
                self.serial_lp += c * (a - self.serial_lp);
                let b_in = self.serial_lp * (1.25 + 1.35 * mix) + exc * (0.24 * mix);
                let b = self.res_b.process(b_in);
                a * (1.0 - 0.50 * mix) + b * (0.85 * mix)
            }
        };

        if out.abs() + exc.abs() < 1e-5 && !self.held {
            self.silence_samples += 1;
            if self.silence_samples > (sr * 0.35) as u32 {
                self.active = false;
            }
        } else {
            self.silence_samples = 0;
        }

        (out * self.pan_l, out * self.pan_r)
    }
}

/// Complete parameter state for `SympResonatorEngine`.
#[derive(Debug, Clone, Copy)]
pub struct ResonatorParams {
    pub model_a: u8,
    pub decay_a: f32,
    pub material_a: f32,
    pub inharmonicity_a: f32,
    pub tone_a: f32,
    pub hit_pos: f32,
    pub model_b: u8,
    pub decay_b: f32,
    pub material_b: f32,
    pub tune_b: f32,
    pub coupling_mode: u8,
    pub res_mix: f32,
    pub partials: f32,
    pub mallet_level: f32,
    pub mallet_hardness: f32,
    pub noise_level: f32,
    pub noise_cutoff: f32,
    pub reverb_mix: f32,
}

impl Default for ResonatorParams {
    fn default() -> Self {
        RESONATOR_PRESETS[0].params
    }
}

/// Factory preset descriptor for `SympResonatorEngine`.
#[derive(Debug, Clone, Copy)]
pub struct ResonatorPreset {
    pub meta: PresetMeta,
    pub params: ResonatorParams,
}

pub const RESONATOR_PARAM_SPECS: [ParamSpec; RESONATOR_PARAM_COUNT] = [
    ParamSpec::new(0, "Model A", "Resonator A", 0.0, 8.0, 5.0, "", true),
    ParamSpec::new(1, "Decay A", "Resonator A", 0.05, 12.0, 1.6, "s", false),
    ParamSpec::new(2, "Material A", "Resonator A", 0.25, 2.0, 0.78, "", false),
    ParamSpec::new(3, "Inharmonicity", "Resonator A", 0.0, 1.0, 0.04, "", false),
    ParamSpec::new(4, "Tone", "Resonator A", -1.0, 1.0, -0.05, "", false),
    ParamSpec::new(5, "Hit Position", "Resonator A", 0.03, 0.50, 0.24, "", false),
    ParamSpec::new(6, "Model B", "Resonator B", 0.0, 8.0, 6.0, "", true),
    ParamSpec::new(7, "Decay B", "Resonator B", 0.05, 12.0, 1.1, "s", false),
    ParamSpec::new(8, "Material B", "Resonator B", 0.25, 2.0, 0.78, "", false),
    ParamSpec::new(9, "Tune B", "Resonator B", -24.0, 24.0, 0.0, "st", false),
    ParamSpec::new(10, "Coupling Mode", "Coupling", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(11, "Resonator Mix", "Coupling", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(12, "Partials", "Coupling", 8.0, 32.0, 24.0, "", true),
    ParamSpec::new(13, "Mallet Level", "Exciter", 0.0, 1.0, 0.88, "", false),
    ParamSpec::new(14, "Mallet Hardness", "Exciter", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(15, "Noise Bow Level", "Exciter", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(16, "Noise Cutoff", "Exciter", 120.0, 12000.0, 2400.0, "Hz", false),
    ParamSpec::new(17, "Reverb Mix", "Output", 0.0, 1.0, 0.24, "", false),
];

pub const RESONATOR_PRESETS: [ResonatorPreset; RESONATOR_PRESET_COUNT] = [
    // 0: Concert Marimba
    ResonatorPreset {
        meta: PresetMeta { index: 0, name: "Concert Marimba", category: "Mallet", author: "SYMP" },
        params: ResonatorParams {
            model_a: 5, decay_a: 1.55, material_a: 0.78, inharmonicity_a: 0.03, tone_a: -0.10, hit_pos: 0.26,
            model_b: 6, decay_b: 0.95, material_b: 0.78, tune_b: 0.0, coupling_mode: 1, res_mix: 0.26, partials: 24.0,
            mallet_level: 0.90, mallet_hardness: 0.38, noise_level: 0.0, noise_cutoff: 1800.0, reverb_mix: 0.22,
        },
    },
    // 1: Bowed Glass Bell
    ResonatorPreset {
        meta: PresetMeta { index: 1, name: "Bowed Glass Bell", category: "Bowed", author: "SYMP" },
        params: ResonatorParams {
            model_a: 8, decay_a: 4.5, material_a: 0.82, inharmonicity_a: 0.05, tone_a: 0.25, hit_pos: 0.18,
            model_b: 4, decay_b: 3.2, material_b: 0.92, tune_b: 12.0, coupling_mode: 1, res_mix: 0.30, partials: 28.0,
            mallet_level: 0.25, mallet_hardness: 0.35, noise_level: 0.78, noise_cutoff: 3600.0, reverb_mix: 0.42,
        },
    },
    // 2: Coupled String + Plate
    ResonatorPreset {
        meta: PresetMeta { index: 2, name: "Coupled String + Plate", category: "Coupled", author: "SYMP" },
        params: ResonatorParams {
            model_a: 0, decay_a: 2.8, material_a: 0.82, inharmonicity_a: 0.06, tone_a: 0.10, hit_pos: 0.19,
            model_b: 4, decay_b: 1.8, material_b: 0.74, tune_b: 0.0, coupling_mode: 0, res_mix: 0.55, partials: 28.0,
            mallet_level: 0.85, mallet_hardness: 0.62, noise_level: 0.0, noise_cutoff: 2600.0, reverb_mix: 0.26,
        },
    },
    // 3: Tuned Steel Drumhead
    ResonatorPreset {
        meta: PresetMeta { index: 3, name: "Tuned Steel Drumhead", category: "Percussion", author: "SYMP" },
        params: ResonatorParams {
            model_a: 3, decay_a: 1.4, material_a: 0.85, inharmonicity_a: 0.12, tone_a: 0.20, hit_pos: 0.16,
            model_b: 4, decay_b: 1.1, material_b: 1.05, tune_b: 12.0, coupling_mode: 1, res_mix: 0.35, partials: 26.0,
            mallet_level: 0.92, mallet_hardness: 0.72, noise_level: 0.0, noise_cutoff: 3200.0, reverb_mix: 0.24,
        },
    },
    // 4: Bamboo Open Tube
    ResonatorPreset {
        meta: PresetMeta { index: 4, name: "Bamboo Open Tube", category: "Tube", author: "SYMP" },
        params: ResonatorParams {
            model_a: 6, decay_a: 1.35, material_a: 0.80, inharmonicity_a: 0.02, tone_a: -0.15, hit_pos: 0.32,
            model_b: 5, decay_b: 0.75, material_b: 0.76, tune_b: 0.0, coupling_mode: 1, res_mix: 0.32, partials: 22.0,
            mallet_level: 0.75, mallet_hardness: 0.48, noise_level: 0.28, noise_cutoff: 2200.0, reverb_mix: 0.28,
        },
    },
    // 5: Metallic Beam Strike
    ResonatorPreset {
        meta: PresetMeta { index: 5, name: "Metallic Beam Strike", category: "Metal", author: "SYMP" },
        params: ResonatorParams {
            model_a: 1, decay_a: 3.4, material_a: 1.15, inharmonicity_a: 0.18, tone_a: 0.35, hit_pos: 0.11,
            model_b: 8, decay_b: 2.8, material_b: 0.90, tune_b: 7.0, coupling_mode: 1, res_mix: 0.40, partials: 30.0,
            mallet_level: 0.94, mallet_hardness: 0.88, noise_level: 0.0, noise_cutoff: 4500.0, reverb_mix: 0.30,
        },
    },
    // 6: Vibraphone Shimmer
    ResonatorPreset {
        meta: PresetMeta { index: 6, name: "Vibraphone Shimmer", category: "Mallet", author: "SYMP" },
        params: ResonatorParams {
            model_a: 1, decay_a: 4.8, material_a: 0.72, inharmonicity_a: 0.04, tone_a: 0.05, hit_pos: 0.28,
            model_b: 6, decay_b: 3.6, material_b: 0.78, tune_b: 0.0, coupling_mode: 1, res_mix: 0.36, partials: 24.0,
            mallet_level: 0.86, mallet_hardness: 0.32, noise_level: 0.0, noise_cutoff: 2000.0, reverb_mix: 0.38,
        },
    },
    // 7: Kalimba Tines
    ResonatorPreset {
        meta: PresetMeta { index: 7, name: "Kalimba Tines", category: "Pluck", author: "SYMP" },
        params: ResonatorParams {
            model_a: 1, decay_a: 1.85, material_a: 0.62, inharmonicity_a: 0.09, tone_a: 0.22, hit_pos: 0.14,
            model_b: 2, decay_b: 0.55, material_b: 0.95, tune_b: -12.0, coupling_mode: 0, res_mix: 0.38, partials: 22.0,
            mallet_level: 0.90, mallet_hardness: 0.76, noise_level: 0.0, noise_cutoff: 3000.0, reverb_mix: 0.25,
        },
    },
    // 8: Singing Bowl Drone
    ResonatorPreset {
        meta: PresetMeta { index: 8, name: "Singing Bowl Drone", category: "Bowed", author: "SYMP" },
        params: ResonatorParams {
            model_a: 8, decay_a: 7.5, material_a: 0.78, inharmonicity_a: 0.03, tone_a: -0.05, hit_pos: 0.25,
            model_b: 8, decay_b: 6.8, material_b: 0.84, tune_b: 0.08, coupling_mode: 1, res_mix: 0.48, partials: 28.0,
            mallet_level: 0.32, mallet_hardness: 0.22, noise_level: 0.82, noise_cutoff: 1900.0, reverb_mix: 0.48,
        },
    },
    // 9: Tubular Chimes
    ResonatorPreset {
        meta: PresetMeta { index: 9, name: "Tubular Chimes", category: "Bell", author: "SYMP" },
        params: ResonatorParams {
            model_a: 6, decay_a: 5.2, material_a: 0.96, inharmonicity_a: 0.14, tone_a: 0.32, hit_pos: 0.12,
            model_b: 1, decay_b: 4.4, material_b: 0.88, tune_b: 12.0, coupling_mode: 1, res_mix: 0.42, partials: 30.0,
            mallet_level: 0.92, mallet_hardness: 0.82, noise_level: 0.0, noise_cutoff: 4000.0, reverb_mix: 0.36,
        },
    },
    // 10: Wooden Xylophone
    ResonatorPreset {
        meta: PresetMeta { index: 10, name: "Wooden Xylophone", category: "Mallet", author: "SYMP" },
        params: ResonatorParams {
            model_a: 5, decay_a: 0.55, material_a: 0.90, inharmonicity_a: 0.05, tone_a: 0.38, hit_pos: 0.17,
            model_b: 1, decay_b: 0.42, material_b: 0.80, tune_b: 12.0, coupling_mode: 1, res_mix: 0.22, partials: 24.0,
            mallet_level: 0.95, mallet_hardness: 0.92, noise_level: 0.0, noise_cutoff: 4800.0, reverb_mix: 0.18,
        },
    },
    // 11: Industrial Tank Resonator
    ResonatorPreset {
        meta: PresetMeta { index: 11, name: "Industrial Tank Resonator", category: "Metal", author: "SYMP" },
        params: ResonatorParams {
            model_a: 4, decay_a: 3.6, material_a: 1.45, inharmonicity_a: 0.28, tone_a: -0.22, hit_pos: 0.09,
            model_b: 3, decay_b: 2.9, material_b: 1.30, tune_b: -12.0, coupling_mode: 0, res_mix: 0.68, partials: 32.0,
            mallet_level: 0.95, mallet_hardness: 0.86, noise_level: 0.18, noise_cutoff: 1200.0, reverb_mix: 0.35,
        },
    },
    // 12: Plucked Harp + Body
    ResonatorPreset {
        meta: PresetMeta { index: 12, name: "Plucked Harp + Body", category: "Pluck", author: "SYMP" },
        params: ResonatorParams {
            model_a: 0, decay_a: 3.1, material_a: 0.78, inharmonicity_a: 0.02, tone_a: 0.08, hit_pos: 0.21,
            model_b: 2, decay_b: 0.85, material_b: 0.88, tune_b: -5.0, coupling_mode: 0, res_mix: 0.42, partials: 26.0,
            mallet_level: 0.88, mallet_hardness: 0.58, noise_level: 0.0, noise_cutoff: 2400.0, reverb_mix: 0.30,
        },
    },
    // 13: Wind-Blown Pipe
    ResonatorPreset {
        meta: PresetMeta { index: 13, name: "Wind-Blown Pipe", category: "Tube", author: "SYMP" },
        params: ResonatorParams {
            model_a: 7, decay_a: 1.9, material_a: 0.78, inharmonicity_a: 0.01, tone_a: -0.20, hit_pos: 0.50,
            model_b: 6, decay_b: 1.5, material_b: 0.82, tune_b: 12.0, coupling_mode: 1, res_mix: 0.28, partials: 20.0,
            mallet_level: 0.15, mallet_hardness: 0.25, noise_level: 0.90, noise_cutoff: 2100.0, reverb_mix: 0.34,
        },
    },
    // 14: Crystal Celesta
    ResonatorPreset {
        meta: PresetMeta { index: 14, name: "Crystal Celesta", category: "Bell", author: "SYMP" },
        params: ResonatorParams {
            model_a: 8, decay_a: 2.6, material_a: 0.74, inharmonicity_a: 0.04, tone_a: 0.42, hit_pos: 0.22,
            model_b: 0, decay_b: 2.2, material_b: 0.78, tune_b: 12.0, coupling_mode: 1, res_mix: 0.35, partials: 28.0,
            mallet_level: 0.88, mallet_hardness: 0.65, noise_level: 0.0, noise_cutoff: 5000.0, reverb_mix: 0.36,
        },
    },
    // 15: Percussive Membrane
    ResonatorPreset {
        meta: PresetMeta { index: 15, name: "Percussive Membrane", category: "Percussion", author: "SYMP" },
        params: ResonatorParams {
            model_a: 2, decay_a: 0.72, material_a: 1.00, inharmonicity_a: 0.10, tone_a: -0.18, hit_pos: 0.20,
            model_b: 3, decay_b: 0.58, material_b: 0.92, tune_b: -7.0, coupling_mode: 1, res_mix: 0.44, partials: 24.0,
            mallet_level: 0.96, mallet_hardness: 0.70, noise_level: 0.0, noise_cutoff: 1600.0, reverb_mix: 0.20,
        },
    },
];

/// 8-voice Dual Coupled Physical Modal Resonator Synthesizer.
#[derive(Clone)]
pub struct SympResonatorEngine {
    sr: f32,
    params: ResonatorParams,
    voices: [ResonatorVoice; RESONATOR_MAX_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    rng: DetRng,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl SympResonatorEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        Self {
            sr,
            params: ResonatorParams::default(),
            voices: core::array::from_fn(|_| ResonatorVoice::new()),
            age_counter: 0,
            pitch_bend_semi: 0.0,
            rng: DetRng::new(0x5245_534F_4E41_544F),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
        }
    }

    pub fn with_preset(sample_rate: f32, preset_index: usize) -> Self {
        let mut engine = Self::new(sample_rate);
        engine.load_preset(preset_index);
        engine
    }

    fn alloc_voice(&mut self, note: u8) -> usize {
        // 1. Reuse same note if already playing
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                return i;
            }
        }
        // 2. First inactive voice
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        // 3. Oldest released voice, else oldest active voice
        let mut best_idx = 0usize;
        let mut best_score = u64::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            let score = if v.held { v.age.saturating_add(1 << 62) } else { v.age };
            if score < best_score {
                best_score = score;
                best_idx = i;
            }
        }
        best_idx
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let idx = self.alloc_voice(note);
        self.age_counter = self.age_counter.wrapping_add(1);
        let age = self.age_counter;
        let vel = velocity.clamp(0.05, 1.0);
        let f0 = midi_note_to_hz(note as f32);
        let pb = semitones_ratio(self.pitch_bend_semi);
        let params = self.params;
        let sr = self.sr;

        // Subtle keyboard stereo spread
        let pan = (((note as f32) - 60.0) * 0.018).clamp(-0.55, 0.55);
        let (pl, pr) = constant_power_pan(pan);

        let v = &mut self.voices[idx];
        v.clear();
        v.active = true;
        v.held = true;
        v.note = note;
        v.velocity = vel;
        v.age = age;
        v.pan_l = pl;
        v.pan_r = pr;
        v.exciter.trigger(vel, params.mallet_hardness, sr);
        v.configure_banks(f0, &params, pb, false, sr);
    }

    fn note_off(&mut self, note: u8) {
        let pb = semitones_ratio(self.pitch_bend_semi);
        let params = self.params;
        let sr = self.sr;
        for v in &mut self.voices {
            if v.active && v.held && v.note == note {
                v.held = false;
                v.exciter.release();
                // Gentle damper shortening only when bow/noise was active
                if params.noise_level > 0.15 {
                    let f0 = midi_note_to_hz(v.note as f32);
                    v.configure_banks(f0, &params, pb, true, sr);
                }
            }
        }
    }

    fn refresh_active_voices(&mut self) {
        let pb = semitones_ratio(self.pitch_bend_semi);
        let params = self.params;
        let sr = self.sr;
        for v in &mut self.voices {
            if v.active {
                let f0 = midi_note_to_hz(v.note as f32);
                v.configure_banks(f0, &params, pb, !v.held && params.noise_level > 0.15, sr);
            }
        }
    }
}

impl SympInstrument for SympResonatorEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.resonator"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Resonator"
    }

    fn category(&self) -> &'static str {
        "Physical"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &RESONATOR_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.params.model_a as f32,
            1 => self.params.decay_a,
            2 => self.params.material_a,
            3 => self.params.inharmonicity_a,
            4 => self.params.tone_a,
            5 => self.params.hit_pos,
            6 => self.params.model_b as f32,
            7 => self.params.decay_b,
            8 => self.params.material_b,
            9 => self.params.tune_b,
            10 => self.params.coupling_mode as f32,
            11 => self.params.res_mix,
            12 => self.params.partials,
            13 => self.params.mallet_level,
            14 => self.params.mallet_hardness,
            15 => self.params.noise_level,
            16 => self.params.noise_cutoff,
            17 => self.params.reverb_mix,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx >= RESONATOR_PARAM_COUNT {
            return;
        }
        let v = RESONATOR_PARAM_SPECS[idx].clamp(value);
        let mut needs_refresh = false;
        match id {
            0 => { self.params.model_a = v.round() as u8; needs_refresh = true; }
            1 => { self.params.decay_a = v; needs_refresh = true; }
            2 => { self.params.material_a = v; needs_refresh = true; }
            3 => { self.params.inharmonicity_a = v; needs_refresh = true; }
            4 => { self.params.tone_a = v; needs_refresh = true; }
            5 => { self.params.hit_pos = v; needs_refresh = true; }
            6 => { self.params.model_b = v.round() as u8; needs_refresh = true; }
            7 => { self.params.decay_b = v; needs_refresh = true; }
            8 => { self.params.material_b = v; needs_refresh = true; }
            9 => { self.params.tune_b = v; needs_refresh = true; }
            10 => { self.params.coupling_mode = v.round() as u8; needs_refresh = true; }
            11 => { self.params.res_mix = v; needs_refresh = true; }
            12 => { self.params.partials = v; needs_refresh = true; }
            13 => { self.params.mallet_level = v; }
            14 => { self.params.mallet_hardness = v; }
            15 => { self.params.noise_level = v; }
            16 => { self.params.noise_cutoff = v; }
            17 => { self.params.reverb_mix = v; }
            _ => {}
        }
        if needs_refresh {
            self.refresh_active_voices();
        }
    }

    fn preset_count(&self) -> usize {
        RESONATOR_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        RESONATOR_PRESETS[index.min(RESONATOR_PRESET_COUNT - 1)].meta
    }

    fn load_preset(&mut self, index: usize) {
        let p = RESONATOR_PRESETS[index.min(RESONATOR_PRESET_COUNT - 1)].params;
        self.params = p;
        self.refresh_active_voices();
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8_000.0);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
        self.refresh_active_voices();
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.rng = DetRng::new(0x5245_534F_4E41_544F);
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let rev_mix = self.params.reverb_mix.clamp(0.0, 1.0);

        for i in 0..frames {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        if velocity > 0.0 {
                            self.note_on(note, velocity);
                        } else {
                            self.note_off(note);
                        }
                    }
                    SympEventKind::NoteOff { note } => {
                        self.note_off(note);
                    }
                    SympEventKind::PitchBend { semitones } => {
                        self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
                        self.refresh_active_voices();
                    }
                    _ => {}
                }
                ev_idx += 1;
            }

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            for v in &mut self.voices {
                if v.active {
                    let (vl, vr) = v.process(&self.params, &mut self.rng, self.sr);
                    sum_l += vl;
                    sum_r += vr;
                }
            }

            // Headroom scaling across 8 polyphonic voices
            let dry_l = self.dc_l.process(sum_l * 0.42);
            let dry_r = self.dc_r.process(sum_r * 0.42);

            let (wet_l, wet_r) = self.reverb.process(dry_l, dry_r, 0.62, 0.35);
            let l = dry_l * (1.0 - 0.35 * rev_mix) + wet_l * rev_mix * 0.85;
            let r = dry_r * (1.0 - 0.35 * rev_mix) + wet_r * rev_mix * 0.85;

            out_l[i] = soft_limit(l);
            out_r[i] = soft_limit(r);
        }
    }
}

// ============================================================================
// ENGINE 2: SympCollideEngine ("org.symp.collide", "SYMP Collide")
// ============================================================================

/// Musical scale quantizer for kinetic impact voices.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollideScale {
    Pentatonic = 0,
    Major = 1,
    Minor = 2,
    Lydian = 3,
    WholeTone = 4,
    Chromatic = 5,
}

impl CollideScale {
    #[inline]
    pub fn from_index(idx: u8) -> Self {
        match idx {
            0 => Self::Pentatonic,
            1 => Self::Major,
            2 => Self::Minor,
            3 => Self::Lydian,
            4 => Self::WholeTone,
            _ => Self::Chromatic,
        }
    }

    #[inline]
    fn degrees(self) -> &'static [i32] {
        match self {
            Self::Pentatonic => &[0, 2, 4, 7, 9],
            Self::Major => &[0, 2, 4, 5, 7, 9, 11],
            Self::Minor => &[0, 2, 3, 5, 7, 8, 10],
            Self::Lydian => &[0, 2, 4, 6, 7, 9, 11],
            Self::WholeTone => &[0, 2, 4, 6, 8, 10],
            Self::Chromatic => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        }
    }

    /// Quantize a signed semitone offset around `root_note` to the nearest degree in `self`.
    #[inline]
    pub fn quantize_note(self, root_note: f32, raw_offset_semi: f32) -> f32 {
        let degs = self.degrees();
        let rounded = raw_offset_semi.round() as i32;
        let octave = rounded.div_euclid(12);
        let rem = rounded.rem_euclid(12);

        let mut best_deg = degs[0];
        let mut best_dist = 99;
        for &d in degs {
            let dist = (d - rem).abs();
            if dist < best_dist {
                best_dist = dist;
                best_deg = d;
            }
        }
        (root_note + (octave * 12 + best_deg) as f32).clamp(24.0, 108.0)
    }
}

/// Simulated 2D Newtonian kinetic body inside the acoustic chamber.
#[derive(Debug, Clone, Copy)]
struct KineticBody {
    active: bool,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    mass: f32,
    radius: f32,
    root_note: f32,
    pitch_bias: f32, // -1.0..=1.0
    cooldown: u16,
    age: u64,
    idle_ticks: u16,
}

impl KineticBody {
    const fn new() -> Self {
        Self {
            active: false,
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            mass: 1.0,
            radius: 0.08,
            root_note: 60.0,
            pitch_bias: 0.0,
            cooldown: 0,
            age: 0,
            idle_ticks: 0,
        }
    }
}

/// Lightweight 6-mode damped modal bell/bar/pluck voice triggered by each kinetic impact.
#[derive(Clone)]
struct ImpactModalVoice {
    active: bool,
    age: u64,
    silence_samples: u32,
    pan_l: f32,
    pan_r: f32,
    exc_env: f32,
    exc_decay: f32,
    modes: [ModalPartial; COLLIDE_VOICE_MODES],
}

impl ImpactModalVoice {
    fn new() -> Self {
        Self {
            active: false,
            age: 0,
            silence_samples: 0,
            pan_l: 0.7071,
            pan_r: 0.7071,
            exc_env: 0.0,
            exc_decay: 0.96,
            modes: [ModalPartial::new(); COLLIDE_VOICE_MODES],
        }
    }

    fn clear(&mut self) {
        self.active = false;
        self.silence_samples = 0;
        self.exc_env = 0.0;
        for m in &mut self.modes {
            m.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn trigger(
        &mut self,
        freq_hz: f32,
        impact_vel: f32,
        pan: f32,
        material: f32,
        brightness: f32,
        decay_s: f32,
        age: u64,
        sr: f32,
    ) {
        self.clear();
        self.active = true;
        self.age = age;
        let (pl, pr) = constant_power_pan(pan);
        self.pan_l = pl;
        self.pan_r = pr;

        let vel = impact_vel.clamp(0.06, 1.0);
        let bright = (brightness * 0.6 + vel * 0.4).clamp(0.0, 1.0);
        let contact_s = 0.006 * (0.0007 / 0.006_f32).powf(bright);
        self.exc_decay = (-1.0 / (contact_s * sr)).exp();
        self.exc_env = vel;

        // Morph 6 modal ratios continuously:
        // 0.0 = harmonic pluck, 0.5 = woody marimba bar, 1.0 = glass/metal bell
        const PLUCK: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        const BAR: [f32; 6] = [1.0, 3.939, 9.82, 16.5, 24.8, 34.2];
        const BELL: [f32; 6] = [1.0, 1.0045, 2.318, 2.886, 4.237, 5.685];
        const GAINS: [f32; 6] = [1.0, 0.78, 0.56, 0.42, 0.30, 0.22];

        let mat = material.clamp(0.0, 1.0);
        let tone = (bright * 1.6 - 0.8).clamp(-0.9, 0.9);
        let hit_pos = 0.14 + 0.22 * (1.0 - bright);

        for k in 0..COLLIDE_VOICE_MODES {
            let ratio = if mat < 0.5 {
                let t = mat * 2.0;
                PLUCK[k] + t * (BAR[k] - PLUCK[k])
            } else {
                let t = (mat - 0.5) * 2.0;
                BAR[k] + t * (BELL[k] - BAR[k])
            };
            self.modes[k].configure(
                k,
                freq_hz,
                ratio,
                GAINS[k],
                0.04 * mat,
                decay_s * (0.65 + 0.35 * vel),
                tone,
                hit_pos,
                sr,
            );
        }
    }

    #[inline]
    fn process(&mut self, rng: &mut DetRng, sr: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let exc = if self.exc_env > 1e-5 {
            let sr_comp = (sr / 48_000.0).sqrt();
            let e = self.exc_env * (0.85 + 0.30 * rng.next_bipolar() * sr_comp) * 1.9;
            self.exc_env *= self.exc_decay;
            e
        } else {
            0.0
        };

        let mut sum = 0.0_f32;
        for m in &mut self.modes {
            sum += m.process(exc);
        }

        if sum.abs() + exc.abs() < 1e-5 {
            self.silence_samples += 1;
            if self.silence_samples > (sr * 0.20) as u32 {
                self.active = false;
            }
        } else {
            self.silence_samples = 0;
        }

        (sum * self.pan_l, sum * self.pan_r)
    }
}

/// Complete parameter state for `SympCollideEngine`.
#[derive(Debug, Clone, Copy)]
pub struct CollideParams {
    pub gravity: f32,
    pub restitution: f32,
    pub drag: f32,
    pub chamber_size: f32,
    pub impact_coupling: f32,
    pub spawn_count: f32,
    pub launch_speed: f32,
    pub scale: u8,
    pub pitch_spread: f32,
    pub voice_decay: f32,
    pub material: f32,
    pub brightness: f32,
    pub reverb_mix: f32,
    pub reverb_size: f32,
}

impl Default for CollideParams {
    fn default() -> Self {
        COLLIDE_PRESETS[0].params
    }
}

/// Factory preset descriptor for `SympCollideEngine`.
#[derive(Debug, Clone, Copy)]
pub struct CollidePreset {
    pub meta: PresetMeta,
    pub params: CollideParams,
}

pub const COLLIDE_PARAM_SPECS: [ParamSpec; COLLIDE_PARAM_COUNT] = [
    ParamSpec::new(0, "Gravity", "Physics", 0.0, 25.0, 9.8, "m/s2", false),
    ParamSpec::new(1, "Restitution", "Physics", 0.25, 1.0, 0.88, "", false),
    ParamSpec::new(2, "Drag", "Physics", 0.0, 2.5, 0.12, "", false),
    ParamSpec::new(3, "Chamber Size", "Physics", 0.35, 3.0, 1.2, "m", false),
    ParamSpec::new(4, "Impact Coupling", "Physics", 0.0, 1.0, 0.80, "", false),
    ParamSpec::new(5, "Spawn Count", "Physics", 1.0, 8.0, 3.0, "", true),
    ParamSpec::new(6, "Launch Speed", "Physics", 0.5, 12.0, 4.5, "m/s", false),
    ParamSpec::new(7, "Scale", "Pitch", 0.0, 5.0, 0.0, "", true),
    ParamSpec::new(8, "Pitch Spread", "Pitch", 0.0, 24.0, 12.0, "st", false),
    ParamSpec::new(9, "Voice Decay", "Resonator", 0.08, 6.0, 1.2, "s", false),
    ParamSpec::new(10, "Material", "Resonator", 0.0, 1.0, 0.75, "", false),
    ParamSpec::new(11, "Brightness", "Resonator", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(12, "Reverb Mix", "Space", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(13, "Reverb Size", "Space", 0.10, 0.95, 0.68, "", false),
];

pub const COLLIDE_PRESETS: [CollidePreset; COLLIDE_PRESET_COUNT] = [
    // 0: Zero-G Glass Marbles
    CollidePreset {
        meta: PresetMeta { index: 0, name: "Zero-G Glass Marbles", category: "Kinetic", author: "SYMP" },
        params: CollideParams {
            gravity: 0.0, restitution: 0.96, drag: 0.06, chamber_size: 1.15, impact_coupling: 0.90,
            spawn_count: 4.0, launch_speed: 4.8, scale: 0, pitch_spread: 14.0, voice_decay: 1.8,
            material: 0.92, brightness: 0.72, reverb_mix: 0.42, reverb_size: 0.74,
        },
    },
    // 1: Bouncing Raindrops
    CollidePreset {
        meta: PresetMeta { index: 1, name: "Bouncing Raindrops", category: "Kinetic", author: "SYMP" },
        params: CollideParams {
            gravity: 14.5, restitution: 0.80, drag: 0.14, chamber_size: 0.85, impact_coupling: 0.65,
            spawn_count: 4.0, launch_speed: 3.4, scale: 0, pitch_spread: 16.0, voice_decay: 0.65,
            material: 0.62, brightness: 0.78, reverb_mix: 0.38, reverb_size: 0.65,
        },
    },
    // 2: Gravity Bell Cascade
    CollidePreset {
        meta: PresetMeta { index: 2, name: "Gravity Bell Cascade", category: "Bell", author: "SYMP" },
        params: CollideParams {
            gravity: 18.0, restitution: 0.88, drag: 0.08, chamber_size: 1.35, impact_coupling: 0.85,
            spawn_count: 5.0, launch_speed: 5.5, scale: 3, pitch_spread: 19.0, voice_decay: 2.6,
            material: 0.95, brightness: 0.68, reverb_mix: 0.46, reverb_size: 0.78,
        },
    },
    // 3: Chaotic Pinball Plucks
    CollidePreset {
        meta: PresetMeta { index: 3, name: "Chaotic Pinball Plucks", category: "Pluck", author: "SYMP" },
        params: CollideParams {
            gravity: 7.5, restitution: 0.94, drag: 0.10, chamber_size: 0.72, impact_coupling: 0.98,
            spawn_count: 5.0, launch_speed: 9.2, scale: 2, pitch_spread: 15.0, voice_decay: 0.75,
            material: 0.12, brightness: 0.82, reverb_mix: 0.24, reverb_size: 0.52,
        },
    },
    // 4: Slow Orbit Chimes
    CollidePreset {
        meta: PresetMeta { index: 4, name: "Slow Orbit Chimes", category: "Ambient", author: "SYMP" },
        params: CollideParams {
            gravity: 0.35, restitution: 0.98, drag: 0.03, chamber_size: 1.95, impact_coupling: 0.75,
            spawn_count: 3.0, launch_speed: 2.4, scale: 1, pitch_spread: 12.0, voice_decay: 3.4,
            material: 0.88, brightness: 0.54, reverb_mix: 0.55, reverb_size: 0.86,
        },
    },
    // 5: Micro-Particle Shimmer
    CollidePreset {
        meta: PresetMeta { index: 5, name: "Micro-Particle Shimmer", category: "Shimmer", author: "SYMP" },
        params: CollideParams {
            gravity: 2.2, restitution: 0.92, drag: 0.09, chamber_size: 0.46, impact_coupling: 0.92,
            spawn_count: 6.0, launch_speed: 6.5, scale: 4, pitch_spread: 22.0, voice_decay: 1.4,
            material: 0.96, brightness: 0.88, reverb_mix: 0.50, reverb_size: 0.82,
        },
    },
    // 6: Elastic Steel Balls
    CollidePreset {
        meta: PresetMeta { index: 6, name: "Elastic Steel Balls", category: "Metal", author: "SYMP" },
        params: CollideParams {
            gravity: 12.0, restitution: 0.95, drag: 0.05, chamber_size: 1.05, impact_coupling: 1.00,
            spawn_count: 4.0, launch_speed: 7.0, scale: 5, pitch_spread: 10.0, voice_decay: 1.5,
            material: 0.68, brightness: 0.76, reverb_mix: 0.30, reverb_size: 0.62,
        },
    },
    // 7: Sub-Chamber Thuds
    CollidePreset {
        meta: PresetMeta { index: 7, name: "Sub-Chamber Thuds", category: "Percussion", author: "SYMP" },
        params: CollideParams {
            gravity: 16.0, restitution: 0.72, drag: 0.25, chamber_size: 1.60, impact_coupling: 0.70,
            spawn_count: 3.0, launch_speed: 4.2, scale: 2, pitch_spread: 7.0, voice_decay: 0.42,
            material: 0.35, brightness: 0.24, reverb_mix: 0.28, reverb_size: 0.58,
        },
    },
    // 8: Crystalline Swarm
    CollidePreset {
        meta: PresetMeta { index: 8, name: "Crystalline Swarm", category: "Ambient", author: "SYMP" },
        params: CollideParams {
            gravity: 1.4, restitution: 0.95, drag: 0.04, chamber_size: 1.25, impact_coupling: 0.88,
            spawn_count: 6.0, launch_speed: 5.2, scale: 3, pitch_spread: 20.0, voice_decay: 2.8,
            material: 0.98, brightness: 0.80, reverb_mix: 0.52, reverb_size: 0.84,
        },
    },
    // 9: Perpetual Kinetic Arp
    CollidePreset {
        meta: PresetMeta { index: 9, name: "Perpetual Kinetic Arp", category: "Arp", author: "SYMP" },
        params: CollideParams {
            gravity: 0.0, restitution: 1.00, drag: 0.0, chamber_size: 0.95, impact_coupling: 0.82,
            spawn_count: 3.0, launch_speed: 5.8, scale: 0, pitch_spread: 12.0, voice_decay: 0.95,
            material: 0.48, brightness: 0.66, reverb_mix: 0.34, reverb_size: 0.68,
        },
    },
];

/// Real-Time 2D Newtonian Elastic Impact Physics Synthesizer.
#[derive(Clone)]
pub struct SympCollideEngine {
    sr: f32,
    params: CollideParams,
    bodies: [KineticBody; COLLIDE_MAX_BODIES],
    voices: [ImpactModalVoice; COLLIDE_MAX_VOICES],
    physics_accum: f32,
    age_counter: u64,
    pitch_bend_semi: f32,
    rng: DetRng,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl SympCollideEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        Self {
            sr,
            params: CollideParams::default(),
            bodies: [KineticBody::new(); COLLIDE_MAX_BODIES],
            voices: core::array::from_fn(|_| ImpactModalVoice::new()),
            physics_accum: 0.0,
            age_counter: 0,
            pitch_bend_semi: 0.0,
            rng: DetRng::new(0x434F_4C4C_4944_4552),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
        }
    }

    pub fn with_preset(sample_rate: f32, preset_index: usize) -> Self {
        let mut engine = Self::new(sample_rate);
        engine.load_preset(preset_index);
        engine
    }

    fn alloc_body(&mut self) -> usize {
        for (i, b) in self.bodies.iter().enumerate() {
            if !b.active {
                return i;
            }
        }
        let mut oldest_idx = 0usize;
        let mut oldest_age = u64::MAX;
        for (i, b) in self.bodies.iter().enumerate() {
            if b.age < oldest_age {
                oldest_age = b.age;
                oldest_idx = i;
            }
        }
        oldest_idx
    }

    fn alloc_voice(&mut self) -> usize {
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        let mut oldest_idx = 0usize;
        let mut oldest_age = u64::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if v.age < oldest_age {
                oldest_age = v.age;
                oldest_idx = i;
            }
        }
        oldest_idx
    }

    fn trigger_impact_voice(&mut self, root_note: f32, pitch_bias: f32, impact_speed: f32, norm_x: f32) {
        let v_idx = self.alloc_voice();
        self.age_counter = self.age_counter.wrapping_add(1);
        let age = self.age_counter;

        let scale = CollideScale::from_index(self.params.scale);
        let raw_offset = pitch_bias * self.params.pitch_spread;
        let q_note = scale.quantize_note(root_note, raw_offset) + self.pitch_bend_semi;
        let freq_hz = midi_note_to_hz(q_note);

        // Map impact speed (m/s) smoothly into velocity 0.08..1.0
        let vel = (impact_speed / (self.params.launch_speed.max(1.5) * 1.15)).clamp(0.08, 1.0);
        let pan = norm_x.clamp(-1.0, 1.0);

        self.voices[v_idx].trigger(
            freq_hz,
            vel,
            pan,
            self.params.material,
            self.params.brightness,
            self.params.voice_decay,
            age,
            self.sr,
        );
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let vel = velocity.clamp(0.05, 1.0);
        let half = self.params.chamber_size.clamp(0.35, 3.0) * 0.5;
        let count = (self.params.spawn_count.round() as usize).clamp(1, 8);
        let base_speed = self.params.launch_speed * (0.45 + 0.75 * vel);

        // Immediate launch strike so NoteOn has crisp zero-latency onset
        self.trigger_impact_voice(note as f32, 0.0, base_speed * 0.85, 0.0);

        // Inject kinetic energy into newly spawned bodies
        for k in 0..count {
            let b_idx = self.alloc_body();
            self.age_counter = self.age_counter.wrapping_add(1);
            let age = self.age_counter;

            let angle = (self.rng.next_bipolar() + 1.0) * PI;
            let speed = base_speed * (0.70 + 0.55 * (self.rng.next_bipolar() * 0.5 + 0.5));
            let radius = (0.045 + 0.045 * (self.rng.next_bipolar() * 0.5 + 0.5)) * (half * 0.65).clamp(0.4, 1.5);
            let mass = (radius / 0.06).powi(2).clamp(0.4, 3.0);
            let spawn_r = half * 0.45;
            let sx = self.rng.next_bipolar() * spawn_r;
            let sy = self.rng.next_bipolar() * spawn_r;

            let bias = if count == 1 {
                0.0
            } else {
                let frac = (k as f32) / ((count - 1) as f32);
                frac * 2.0 - 1.0
            };

            self.bodies[b_idx] = KineticBody {
                active: true,
                x: sx.clamp(-half + radius, half - radius),
                y: sy.clamp(-half + radius, half - radius),
                vx: angle.cos() * speed,
                vy: angle.sin() * speed,
                mass,
                radius,
                root_note: note as f32,
                pitch_bias: bias,
                cooldown: 2,
                age,
                idle_ticks: 0,
            };
        }
    }

    fn note_off(&mut self, note: u8) {
        // Softly damp bodies owned by this note when perpetual mode is off
        if self.params.restitution < 0.995 {
            for b in &mut self.bodies {
                if b.active && (b.root_note as u8) == note {
                    b.vx *= 0.82;
                    b.vy *= 0.82;
                }
            }
        }
    }

    fn step_physics(&mut self) {
        let half = self.params.chamber_size.clamp(0.35, 3.0) * 0.5;
        let inv_half = 1.0 / half.max(0.1);
        let gravity = self.params.gravity;
        let rest = self.params.restitution.clamp(0.25, 1.0);
        let drag_mul = (-self.params.drag * PHYSICS_DT).exp();
        let coupling = self.params.impact_coupling.clamp(0.0, 1.0);
        const MAX_SPEED: f32 = 18.0;
        const MIN_IMPACT: f32 = 0.28;

        // Collect triggered impacts into fixed stack array (zero heap allocation!)
        #[derive(Clone, Copy)]
        struct PendingImpact {
            root: f32,
            bias: f32,
            speed: f32,
            norm_x: f32,
        }
        let mut pending = [PendingImpact { root: 60.0, bias: 0.0, speed: 0.0, norm_x: 0.0 }; 16];
        let mut pending_count = 0usize;

        // 1. Integrate motion & wall bounces
        for i in 0..COLLIDE_MAX_BODIES {
            let b = &mut self.bodies[i];
            if !b.active {
                continue;
            }
            if b.cooldown > 0 {
                b.cooldown -= 1;
            }

            b.vy -= gravity * PHYSICS_DT;
            b.vx *= drag_mul;
            b.vy *= drag_mul;

            // Clamp speed to guarantee numerical stability even at restitution == 1.0
            let speed_sq = b.vx * b.vx + b.vy * b.vy;
            if speed_sq > MAX_SPEED * MAX_SPEED {
                let s = MAX_SPEED / speed_sq.sqrt();
                b.vx *= s;
                b.vy *= s;
            }

            b.x += b.vx * PHYSICS_DT;
            b.y += b.vy * PHYSICS_DT;

            let bound = (half - b.radius).max(0.02);
            let mut wall_impact = 0.0_f32;
            let mut wall_bias_shift = 0.0_f32;

            if b.x < -bound {
                b.x = -bound;
                if b.vx < 0.0 {
                    wall_impact = wall_impact.max(-b.vx);
                    b.vx = -b.vx * rest;
                    wall_bias_shift = -0.18;
                }
            } else if b.x > bound {
                b.x = bound;
                if b.vx > 0.0 {
                    wall_impact = wall_impact.max(b.vx);
                    b.vx = -b.vx * rest;
                    wall_bias_shift = 0.18;
                }
            }

            if b.y < -bound {
                b.y = -bound;
                if b.vy < 0.0 {
                    wall_impact = wall_impact.max(-b.vy);
                    b.vy = -b.vy * rest;
                    wall_bias_shift = -0.32;
                }
            } else if b.y > bound {
                b.y = bound;
                if b.vy > 0.0 {
                    wall_impact = wall_impact.max(b.vy);
                    b.vy = -b.vy * rest;
                    wall_bias_shift = 0.35;
                }
            }

            if wall_impact > MIN_IMPACT && b.cooldown == 0 && pending_count < pending.len() {
                pending[pending_count] = PendingImpact {
                    root: b.root_note,
                    bias: (b.pitch_bias + wall_bias_shift).clamp(-1.0, 1.0),
                    speed: wall_impact,
                    norm_x: b.x * inv_half,
                };
                pending_count += 1;
                b.cooldown = 5;
            }

            // Retire resting bodies that have lost kinetic energy
            if speed_sq < 0.008 && (b.y <= -bound + 0.01 || gravity < 0.05) {
                b.idle_ticks += 1;
                if b.idle_ticks > 240 {
                    b.active = false;
                }
            } else {
                b.idle_ticks = 0;
            }
        }

        // 2. Pairwise 2D elastic body-body impacts
        if coupling > 0.01 {
            for i in 0..COLLIDE_MAX_BODIES {
                if !self.bodies[i].active {
                    continue;
                }
                for j in (i + 1)..COLLIDE_MAX_BODIES {
                    if !self.bodies[j].active {
                        continue;
                    }
                    let dx = self.bodies[j].x - self.bodies[i].x;
                    let dy = self.bodies[j].y - self.bodies[i].y;
                    let min_dist = self.bodies[i].radius + self.bodies[j].radius;
                    let dist_sq = dx * dx + dy * dy;

                    if dist_sq < min_dist * min_dist && dist_sq > 1e-8 {
                        let dist = dist_sq.sqrt();
                        let nx = dx / dist;
                        let ny = dy / dist;

                        let inv_mi = 1.0 / self.bodies[i].mass.max(0.2);
                        let inv_mj = 1.0 / self.bodies[j].mass.max(0.2);
                        let inv_sum = inv_mi + inv_mj;

                        // Positional overlap resolution
                        let overlap = min_dist - dist;
                        let corr = overlap / inv_sum;
                        self.bodies[i].x -= nx * corr * inv_mi;
                        self.bodies[i].y -= ny * corr * inv_mi;
                        self.bodies[j].x += nx * corr * inv_mj;
                        self.bodies[j].y += ny * corr * inv_mj;

                        // Relative velocity along impact normal
                        let rvx = self.bodies[j].vx - self.bodies[i].vx;
                        let rvy = self.bodies[j].vy - self.bodies[i].vy;
                        let vn = rvx * nx + rvy * ny;

                        if vn < 0.0 {
                            let j_imp = -(1.0 + rest) * vn * coupling / inv_sum;
                            self.bodies[i].vx -= j_imp * inv_mi * nx;
                            self.bodies[i].vy -= j_imp * inv_mi * ny;
                            self.bodies[j].vx += j_imp * inv_mj * nx;
                            self.bodies[j].vy += j_imp * inv_mj * ny;

                            let impact = -vn * coupling;
                            if impact > MIN_IMPACT
                                && self.bodies[i].cooldown == 0
                                && self.bodies[j].cooldown == 0
                                && pending_count < pending.len()
                            {
                                let mid_x = 0.5 * (self.bodies[i].x + self.bodies[j].x);
                                let avg_root = 0.5 * (self.bodies[i].root_note + self.bodies[j].root_note);
                                let avg_bias = (0.5 * (self.bodies[i].pitch_bias + self.bodies[j].pitch_bias) + 0.25)
                                    .clamp(-1.0, 1.0);
                                pending[pending_count] = PendingImpact {
                                    root: avg_root,
                                    bias: avg_bias,
                                    speed: impact * 1.15,
                                    norm_x: mid_x * inv_half,
                                };
                                pending_count += 1;
                                self.bodies[i].cooldown = 6;
                                self.bodies[j].cooldown = 6;
                            }
                        }
                    }
                }
            }
        }

        // 3. Trigger modal voices for all impacts detected in this tick
        for p in pending.iter().take(pending_count) {
            self.trigger_impact_voice(p.root, p.bias, p.speed, p.norm_x);
        }
    }
}

impl SympInstrument for SympCollideEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.collide"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Collide"
    }

    fn category(&self) -> &'static str {
        "Physics"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &COLLIDE_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.params.gravity,
            1 => self.params.restitution,
            2 => self.params.drag,
            3 => self.params.chamber_size,
            4 => self.params.impact_coupling,
            5 => self.params.spawn_count,
            6 => self.params.launch_speed,
            7 => self.params.scale as f32,
            8 => self.params.pitch_spread,
            9 => self.params.voice_decay,
            10 => self.params.material,
            11 => self.params.brightness,
            12 => self.params.reverb_mix,
            13 => self.params.reverb_size,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx >= COLLIDE_PARAM_COUNT {
            return;
        }
        let v = COLLIDE_PARAM_SPECS[idx].clamp(value);
        match id {
            0 => self.params.gravity = v,
            1 => self.params.restitution = v,
            2 => self.params.drag = v,
            3 => self.params.chamber_size = v,
            4 => self.params.impact_coupling = v,
            5 => self.params.spawn_count = v,
            6 => self.params.launch_speed = v,
            7 => self.params.scale = v.round() as u8,
            8 => self.params.pitch_spread = v,
            9 => self.params.voice_decay = v,
            10 => self.params.material = v,
            11 => self.params.brightness = v,
            12 => self.params.reverb_mix = v,
            13 => self.params.reverb_size = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        COLLIDE_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        COLLIDE_PRESETS[index.min(COLLIDE_PRESET_COUNT - 1)].meta
    }

    fn load_preset(&mut self, index: usize) {
        self.params = COLLIDE_PRESETS[index.min(COLLIDE_PRESET_COUNT - 1)].params;
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8_000.0);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for b in &mut self.bodies {
            b.active = false;
        }
        for v in &mut self.voices {
            v.clear();
        }
        self.physics_accum = 0.0;
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.rng = DetRng::new(0x434F_4C4C_4944_4552);
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let inv_sr = 1.0 / self.sr;
        let rev_mix = self.params.reverb_mix.clamp(0.0, 1.0);
        let rev_size = self.params.reverb_size.clamp(0.10, 0.95);
        let rev_damp = (1.0 - self.params.brightness).clamp(0.12, 0.78);

        for i in 0..frames {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        if velocity > 0.0 {
                            self.note_on(note, velocity);
                        } else {
                            self.note_off(note);
                        }
                    }
                    SympEventKind::NoteOff { note } => {
                        self.note_off(note);
                    }
                    SympEventKind::PitchBend { semitones } => {
                        self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
                    }
                    _ => {}
                }
                ev_idx += 1;
            }

            // Sample-rate-invariant fixed-timestep physics integration
            self.physics_accum += inv_sr;
            while self.physics_accum >= PHYSICS_DT {
                self.physics_accum -= PHYSICS_DT;
                self.step_physics();
            }

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            for v in &mut self.voices {
                if v.active {
                    let (vl, vr) = v.process(&mut self.rng, self.sr);
                    sum_l += vl;
                    sum_r += vr;
                }
            }

            let dry_l = self.dc_l.process(sum_l * 0.45);
            let dry_r = self.dc_r.process(sum_r * 0.45);

            let (wet_l, wet_r) = self.reverb.process(dry_l, dry_r, rev_size, rev_damp);
            let l = dry_l * (1.0 - 0.35 * rev_mix) + wet_l * rev_mix * 0.90;
            let r = dry_r * (1.0 - 0.35 * rev_mix) + wet_r * rev_mix * 0.90;

            out_l[i] = soft_limit(l);
            out_r[i] = soft_limit(r);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const FORBIDDEN_TRADEMARKS: &[&str] = &[
        "ripplerx",
        "chromaphone",
        "collision",
        "aas",
        "ableton",
        "vitling",
        "particles",
        "mechanodd",
        "swam",
        "modo",
        "juno",
        "moog",
        "prophet",
        "rhodes",
        "dx7",
        "fender",
        "wurlitzer",
    ];

    fn assert_no_trademarks(label: &str, text: &str) {
        let lower = text.to_ascii_lowercase();
        for &bad in FORBIDDEN_TRADEMARKS {
            assert!(
                !lower.contains(bad),
                "Forbidden trademark '{bad}' found in {label}: '{text}'"
            );
        }
    }

    fn verify_instrument(inst: &mut dyn SympInstrument, expected_params: usize, expected_presets: usize) {
        assert_no_trademarks("instrument_id", inst.instrument_id());
        assert_no_trademarks("display_name", inst.display_name());
        assert_no_trademarks("category", inst.category());

        let specs = inst.param_specs();
        assert_eq!(specs.len(), expected_params, "{} param count mismatch", inst.display_name());
        assert_eq!(inst.preset_count(), expected_presets, "{} preset count mismatch", inst.display_name());

        // Round-trip every parameter
        for spec in specs {
            assert_no_trademarks("param_name", spec.name);
            assert_no_trademarks("param_group", spec.group);
            let val = if spec.is_stepped {
                spec.clamp((spec.min + spec.max) * 0.5)
            } else {
                spec.clamp(spec.min + (spec.max - spec.min) * 0.41)
            };
            inst.set_param(spec.id, val);
            let got = inst.get_param(spec.id);
            assert!(
                (got - val).abs() <= 1e-3,
                "{} param {} ('{}') round-trip failed: set={val}, got={got}",
                inst.display_name(),
                spec.id,
                spec.name
            );
        }

        // Verify all presets at 48 kHz and 96 kHz render finite, bounded, audible stereo audio
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.88,
            },
        }];
        let mut out_l = [0.0_f32; 128];
        let mut out_r = [0.0_f32; 128];

        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            inst.set_sample_rate(sr);
            for p in 0..inst.preset_count() {
                let meta = inst.preset_meta(p);
                assert_no_trademarks("preset_name", meta.name);
                assert_no_trademarks("preset_category", meta.category);
                assert_no_trademarks("preset_author", meta.author);

                inst.reset();
                inst.load_preset(p);

                let blocks = if sr > 60_000.0 { 96 } else { 48 };
                let mut peak = 0.0_f32;
                let mut energy = 0.0_f32;

                for blk in 0..blocks {
                    let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                    inst.process(evs, &mut out_l, &mut out_r);
                    for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                        assert!(
                            l.is_finite() && r.is_finite(),
                            "{} preset '{}' produced non-finite sample at {sr} Hz",
                            inst.display_name(),
                            meta.name
                        );
                        peak = peak.max(l.abs()).max(r.abs());
                        energy += l * l + r * r;
                    }
                }

                let rms = (energy / (blocks as f32 * 256.0)).sqrt();
                assert!(
                    peak <= 1.0,
                    "{} preset '{}' exceeded peak 1.0 at {sr} Hz: peak={peak}",
                    inst.display_name(),
                    meta.name
                );
                assert!(
                    rms > 0.002,
                    "{} preset '{}' was silent at {sr} Hz: rms={rms}",
                    inst.display_name(),
                    meta.name
                );
            }
        }
    }

    #[test]
    fn resonator_engine_params_presets_and_audio() {
        let mut engine = SympResonatorEngine::new(48_000.0);
        assert_eq!(engine.instrument_id(), "org.symp.resonator");
        assert_eq!(engine.display_name(), "SYMP Resonator");
        assert_eq!(engine.category(), "Physical");
        verify_instrument(&mut engine, RESONATOR_PARAM_COUNT, RESONATOR_PRESET_COUNT);
    }

    #[test]
    fn collide_engine_params_presets_and_audio() {
        let mut engine = SympCollideEngine::new(48_000.0);
        assert_eq!(engine.instrument_id(), "org.symp.collide");
        assert_eq!(engine.display_name(), "SYMP Collide");
        assert_eq!(engine.category(), "Physics");
        verify_instrument(&mut engine, COLLIDE_PARAM_COUNT, COLLIDE_PRESET_COUNT);
    }

    #[test]
    fn both_engines_are_bit_deterministic_across_reset() {
        let events = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 62,
                    velocity: 0.85,
                },
            },
            SympEvent {
                sample_offset: 32,
                kind: SympEventKind::NoteOn {
                    note: 69,
                    velocity: 0.75,
                },
            },
        ];

        // 1. SympResonatorEngine determinism
        let mut res = SympResonatorEngine::with_preset(48_000.0, 2);
        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        let mut bl = [0.0_f32; 256];
        let mut br = [0.0_f32; 256];
        res.process(&events, &mut al, &mut ar);
        res.reset();
        res.process(&events, &mut bl, &mut br);
        assert_eq!(al, bl, "SympResonatorEngine left channel diverged after reset");
        assert_eq!(ar, br, "SympResonatorEngine right channel diverged after reset");

        // 2. SympCollideEngine determinism
        let mut col = SympCollideEngine::with_preset(48_000.0, 0);
        col.process(&events, &mut al, &mut ar);
        col.reset();
        col.process(&events, &mut bl, &mut br);
        assert_eq!(al, bl, "SympCollideEngine left channel diverged after reset");
        assert_eq!(ar, br, "SympCollideEngine right channel diverged after reset");
    }

    #[test]
    fn collide_physics_generates_multiple_bounces_over_time() {
        let mut col = SympCollideEngine::with_preset(48_000.0, 9); // Perpetual Kinetic Arp
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 64,
                velocity: 0.90,
            },
        }];
        let mut out_l = [0.0_f32; 256];
        let mut out_r = [0.0_f32; 256];

        // Render 1.5 seconds (~281 blocks of 256 samples at 48 kHz)
        let mut late_energy = 0.0_f32;
        for blk in 0..280 {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            col.process(evs, &mut out_l, &mut out_r);
            if blk >= 180 {
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(l.is_finite() && r.is_finite());
                    late_energy += l * l + r * r;
                }
            }
        }
        let late_rms = (late_energy / (100.0 * 512.0)).sqrt();
        assert!(
            late_rms > 0.005,
            "Expected sustained perpetual kinetic bounces after 1s, got late_rms={late_rms}"
        );
    }
}
