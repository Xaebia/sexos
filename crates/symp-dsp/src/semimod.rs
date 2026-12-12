//! Project SYMP — **SYMP Monolith 4** (`SympMonolithEngine`).
//!
//! Clean-room, zero-dependency, zero-allocation, zero-trademark 4-Oscillator Semi-Modular
//! Paraphonic Analog Synthesizer + 8-Step Analog Pitch/Velocity Percussion Sequencer.
//!
//! Signal Architecture:
//! 1. **4 PolyBLEP/PolyBLAMP Oscillators** (`Triangle / Sawtooth / Square / Pulse`)
//!    with 16'/8'/4'/2' octave ranges, fine detune, subsample-accurate hard sync
//!    (`Osc 2..4 -> Osc 1`), and audio-rate linear FM (`Osc 1 -> Osc 2`).
//! 2. **Paraphonic Voice Allocator**: `Mono`, `Duo` (2-voice), `Quad` (4-voice paraphonic),
//!    and `Unison4` (4-oscillator stereo unison stack).
//! 3. **CP3-Style Discrete Overdrive Mixer**: Asymmetric transistor saturation (`Adaa1Tanh`)
//!    with DC blocking plus sample-rate-invariant white/pink noise generator.
//! 4. **Dual 24 dB/oct Nonlinear Transistor Ladder Filters** (Filter 1 & Filter 2) with
//!    bass-preserving resonance compensation, self-oscillation, Cutoff Spacing, and 3 routing
//!    modes: `SeriesHpLp` (24 dB HPF -> 24 dB LPF), `StereoDualLp`, and `Parallel`.
//! 5. **Dual Snappy ADSR Envelopes** (Filter & Amp) + **Audio-Rate Modulation LFO**
//!    (`Triangle / Sawtooth / Square / SampleHold`, 0.05..240 Hz).
//! 6. **8-Step Analog Pitch/Velocity Percussion Sequencer**: Internal clock (BPM),
//!    8 pitch offsets, 8 velocity steps, and snappy percussion pitch-drop envelope.
//! 7. **Stereo Analog BBD Delay** (`Stereo / PingPong` with warm BBD LPF roll-off & saturation)
//!    + **3-Tank Analog Spring Reverb** (dispersive allpass spring tanks + warm damping).
//! 8. **Real-Time Patch-Cable Matrix**: Fixed-size `[PatchCable; 8]` (zero heap alloc)
//!    connecting 15 modulation sources to 15 destinations at audio rate.
//! 9. **Zero-Alloc Live Oscilloscope Ring Buffer** (`[f32; 512]` with `scope_snapshot`).

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::PI;

use symp_model::{ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument, TuningTable};

use crate::primitives::{Adaa1Tanh, SrDcBlocker};
use crate::rng::DetRng;
use crate::semimod_presets::{MONOLITH_PRESETS, MONOLITH_PRESET_COUNT};
use crate::simd_core::VoiceSleepGate;
use crate::smoother::Smoother;
use crate::space::soft_limit;

// ============================================================================
// Constants & Parameter Specifications (32 Parameters)
// ============================================================================

pub const MONOLITH_PARAM_COUNT: usize = 32;
pub const MONOLITH_CABLE_SLOTS: usize = 8;
pub const MONOLITH_SCOPE_LEN: usize = 512;

const BBD_BUF_LEN: usize = 131_072; // Power-of-two: >680 ms at 192 kHz, >1.3 s at 96 kHz
const BBD_BUF_MASK: usize = BBD_BUF_LEN - 1;
const SPRING_BUF_LEN: usize = 16_384; // Power-of-two: >85 ms at 192 kHz
const SPRING_BUF_MASK: usize = SPRING_BUF_LEN - 1;
const HELD_NOTE_CAP: usize = 16;

pub const MONOLITH_PARAM_SPECS: [ParamSpec; MONOLITH_PARAM_COUNT] = [
    // Voice (0..3)
    ParamSpec::new(0, "Voice Mode", "Voice", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(1, "Glide", "Voice", 0.0, 400.0, 12.0, "ms", false),
    ParamSpec::new(2, "FM Depth", "Voice", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(3, "Pulse Width", "Voice", 0.10, 0.90, 0.50, "", false),
    // Oscillators (4..11)
    ParamSpec::new(4, "Osc 1 Level", "Osc", 0.0, 1.0, 0.85, "", false),
    ParamSpec::new(5, "Osc 2 Level", "Osc", 0.0, 1.0, 0.70, "", false),
    ParamSpec::new(6, "Osc 3 Level", "Osc", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(7, "Osc 4 Level", "Osc", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(8, "Osc 2 Detune", "Osc", -12.0, 12.0, 0.08, "st", false),
    ParamSpec::new(9, "Osc 3 Detune", "Osc", -12.0, 12.0, -0.07, "st", false),
    ParamSpec::new(10, "Osc 4 Detune", "Osc", -12.0, 12.0, 0.12, "st", false),
    ParamSpec::new(11, "Hard Sync", "Osc", 0.0, 1.0, 0.0, "", true),
    // Mixer (12..13)
    ParamSpec::new(12, "Noise Level", "Mixer", 0.0, 1.0, 0.05, "", false),
    ParamSpec::new(13, "Mixer Drive", "Mixer", 0.0, 1.0, 0.25, "", false),
    // Dual Ladder Filter (14..20)
    ParamSpec::new(14, "Filter Mode", "Filter", 0.0, 2.0, 1.0, "", true),
    ParamSpec::new(15, "Cutoff", "Filter", 30.0, 18000.0, 1400.0, "Hz", false),
    ParamSpec::new(16, "Cutoff Spacing", "Filter", -36.0, 36.0, 4.0, "st", false),
    ParamSpec::new(17, "Resonance 1", "Filter", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(18, "Resonance 2", "Filter", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(19, "Filter Env Amt", "Filter", -1.0, 1.0, 0.55, "", false),
    ParamSpec::new(20, "Key Track", "Filter", 0.0, 1.0, 0.50, "", false),
    // Envelopes (21..24)
    ParamSpec::new(21, "Filter Attack", "Env", 0.001, 4.0, 0.008, "s", false),
    ParamSpec::new(22, "Filter Decay", "Env", 0.005, 5.0, 0.32, "s", false),
    ParamSpec::new(23, "Amp Attack", "Env", 0.001, 4.0, 0.005, "s", false),
    ParamSpec::new(24, "Amp Release", "Env", 0.005, 6.0, 0.35, "s", false),
    // Mod & Sequencer (25..28)
    ParamSpec::new(25, "LFO Rate", "Mod", 0.05, 240.0, 2.2, "Hz", false),
    ParamSpec::new(26, "LFO to Cutoff", "Mod", 0.0, 4.0, 0.15, "oct", false),
    ParamSpec::new(27, "Seq Enable", "Seq", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(28, "Seq BPM", "Seq", 40.0, 260.0, 120.0, "BPM", false),
    // Stereo BBD & Spring Reverb (29..31)
    ParamSpec::new(29, "BBD Time", "FX", 15.0, 650.0, 260.0, "ms", false),
    ParamSpec::new(30, "BBD Mix", "FX", 0.0, 0.85, 0.22, "", false),
    ParamSpec::new(31, "Spring Mix", "FX", 0.0, 0.85, 0.18, "", false),
];

// ============================================================================
// Public Enums & Preset Structs
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonolithWave {
    Triangle,
    Sawtooth,
    Square,
    Pulse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParaphonicMode {
    Mono,
    Duo,
    Quad,
    Unison4,
}

impl ParaphonicMode {
    #[inline]
    pub const fn to_f32(self) -> f32 {
        match self {
            Self::Mono => 0.0,
            Self::Duo => 1.0,
            Self::Quad => 2.0,
            Self::Unison4 => 3.0,
        }
    }

    #[inline]
    pub fn from_f32(v: f32) -> Self {
        match v.round() as i32 {
            1 => Self::Duo,
            2 => Self::Quad,
            3 => Self::Unison4,
            _ => Self::Mono,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualFilterMode {
    /// Filter 1 = 24 dB/oct HPF feeding Filter 2 = 24 dB/oct LPF.
    SeriesHpLp,
    /// Filter 1 = Left 24 dB/oct LPF, Filter 2 = Right 24 dB/oct LPF with Cutoff Spacing.
    StereoDualLp,
    /// Filter 1 & Filter 2 in parallel with stereo spread.
    Parallel,
}

impl DualFilterMode {
    #[inline]
    pub const fn to_f32(self) -> f32 {
        match self {
            Self::SeriesHpLp => 0.0,
            Self::StereoDualLp => 1.0,
            Self::Parallel => 2.0,
        }
    }

    #[inline]
    pub fn from_f32(v: f32) -> Self {
        match v.round() as i32 {
            0 => Self::SeriesHpLp,
            2 => Self::Parallel,
            _ => Self::StereoDualLp,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LfoWave {
    Triangle,
    Sawtooth,
    Square,
    SampleHold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DelayMode {
    Stereo,
    PingPong,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchSrc {
    None,
    Osc1,
    Osc2,
    Osc3,
    Osc4,
    Lfo,
    SampleHold,
    FilterEnv,
    AmpEnv,
    Noise,
    SeqPitch,
    SeqVel,
    KeyTrack,
    Velocity,
    ModWheel,
    Filter1Out,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchDst {
    None,
    Osc1Pitch,
    Osc2Pitch,
    Osc3Pitch,
    Osc4Pitch,
    Osc2Fm,
    Pwm,
    Cutoff1,
    Cutoff2,
    Resonance,
    MixDrive,
    DelayTime,
    DelayFbk,
    SpringMix,
    VcaAmp,
    Pan,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchCable {
    pub src: PatchSrc,
    pub dst: PatchDst,
    /// Bipolar modulation depth in `-1.0..=1.0`.
    pub amount: f32,
}

impl PatchCable {
    pub const EMPTY: Self = Self {
        src: PatchSrc::None,
        dst: PatchDst::None,
        amount: 0.0,
    };

    pub const fn new(src: PatchSrc, dst: PatchDst, amount: f32) -> Self {
        Self { src, dst, amount }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonolithOscSpec {
    pub wave: MonolithWave,
    /// Octave shift: -2 = 16', -1 = 8', 0 = 4', +1 = 2'.
    pub octave: i8,
    /// Semitone offset (coarse + fine detune, -12.0..=12.0).
    pub detune_semi: f32,
    /// Mixer level (0.0..=1.0).
    pub level: f32,
    /// Hard-sync this oscillator's phase to Osc 1 (applies to Osc 2..4).
    pub hard_sync: bool,
}

impl MonolithOscSpec {
    pub const fn new(
        wave: MonolithWave,
        octave: i8,
        detune_semi: f32,
        level: f32,
        hard_sync: bool,
    ) -> Self {
        Self {
            wave,
            octave,
            detune_semi,
            level,
            hard_sync,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MonolithPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
    pub voice_mode: ParaphonicMode,
    pub oscs: [MonolithOscSpec; 4],
    pub pwm_width: f32,
    pub fm_depth: f32,
    pub noise_level: f32,
    pub noise_pink: f32,
    pub mix_drive: f32,
    pub glide_ms: f32,
    pub filter_mode: DualFilterMode,
    pub cutoff_hz: f32,
    pub cutoff_spacing: f32,
    pub resonance1: f32,
    pub resonance2: f32,
    pub filter_env_amt: f32,
    pub key_track: f32,
    pub filter_adsr: [f32; 4],
    pub amp_adsr: [f32; 4],
    pub lfo_wave: LfoWave,
    pub lfo_rate_hz: f32,
    pub lfo_to_pitch: f32,
    pub lfo_to_cutoff: f32,
    pub lfo_to_pwm: f32,
    pub seq_enabled: bool,
    pub seq_bpm: f32,
    pub seq_pitch: [f32; 8],
    pub seq_vel: [f32; 8],
    pub seq_pitch_env_semi: f32,
    pub seq_pitch_decay_ms: f32,
    pub bbd_mode: DelayMode,
    pub bbd_time_ms: f32,
    pub bbd_feedback: f32,
    pub bbd_mix: f32,
    pub bbd_tone_hz: f32,
    pub spring_mix: f32,
    pub spring_decay: f32,
    pub cables: [PatchCable; MONOLITH_CABLE_SLOTS],
    pub master_gain: f32,
}

// ============================================================================
// Internal DSP Building Blocks (Zero-Alloc, Sample-Rate Invariant)
// ============================================================================

#[inline]
fn exp_coeff(tau_sec: f32, sample_rate: f32) -> f32 {
    let samples = (tau_sec.max(0.0002) * sample_rate.max(8000.0)).max(1.0);
    1.0 - (-1.0 / samples).exp()
}

#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if dt <= 1e-7 {
        return 0.0;
    }
    if t < dt {
        let u = t / dt;
        u + u - u * u - 1.0
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt;
        u * u + u + u + 1.0
    } else {
        0.0
    }
}

#[inline]
fn poly_blamp(t: f32, dt: f32) -> f32 {
    if dt <= 1e-7 {
        return 0.0;
    }
    if t < dt {
        let u = t / dt - 1.0;
        -0.333_333_34 * u * u * u * dt
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt + 1.0;
        0.333_333_34 * u * u * u * dt
    } else {
        0.0
    }
}

/// Band-limited PolyBLEP Sawtooth with subtle vintage analog capacitor-discharge
/// curvature (`s^2 - 1/3` zero-mean term, fading cleanly toward Nyquist, exact 0 DC offset).
#[inline]
fn blep_saw(p: f32, dt: f32) -> f32 {
    let s = (2.0 * p - 1.0) - poly_blep(p, dt);
    let bend = -0.085 * (1.0 - (dt * 4.0).clamp(0.0, 1.0));
    (s + bend * (s * s - 0.333_333_34)) * 0.96
}

#[inline]
fn blep_pulse(p: f32, dt: f32, pw: f32) -> f32 {
    let w = pw.clamp(0.06, 0.94);
    let mut y = if p < w { 1.0 } else { -1.0 };
    y += poly_blep(p, dt);
    let mut p2 = p - w;
    if p2 < 0.0 {
        p2 += 1.0;
    }
    y -= poly_blep(p2, dt);
    y - (2.0 * w - 1.0)
}

/// Band-limited PolyBLAMP Triangle with gently rounded analog diode-shaper peaks
/// (odd-symmetric cubic rounding `t - c*t^3`, fading cleanly toward Nyquist, exact 0 DC offset).
#[inline]
fn blamp_triangle(p: f32, dt: f32) -> f32 {
    let naive = if p < 0.5 { 4.0 * p - 1.0 } else { 3.0 - 4.0 * p };
    let mut p2 = p + 0.5;
    if p2 >= 1.0 {
        p2 -= 1.0;
    }
    let tri = naive + 8.0 * poly_blamp(p, dt) - 8.0 * poly_blamp(p2, dt);
    let round = 0.14 * (1.0 - (dt * 4.0).clamp(0.0, 1.0));
    (tri - round * tri * tri * tri) * 1.05
}

#[inline]
fn eval_wave(wave: MonolithWave, p: f32, dt: f32, pw: f32) -> f32 {
    match wave {
        MonolithWave::Triangle => blamp_triangle(p, dt),
        MonolithWave::Sawtooth => blep_saw(p, dt),
        MonolithWave::Square => blep_pulse(p, dt, 0.5),
        MonolithWave::Pulse => blep_pulse(p, dt, pw),
    }
}

#[inline]
fn read_ring_linear(buf: &[f32], mask: usize, write_idx: usize, delay_samples: f32) -> f32 {
    let d = delay_samples.clamp(1.0, (mask - 2) as f32);
    let fl = d.floor();
    let i0 = write_idx.wrapping_sub(fl as usize) & mask;
    let i1 = write_idx.wrapping_sub(fl as usize + 1) & mask;
    let frac = d - fl;
    buf[i0] + frac * (buf[i1] - buf[i0])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Debug, Clone, Copy)]
struct SnappyAdsr {
    stage: EnvStage,
    value: f32,
}

impl SnappyAdsr {
    const fn new() -> Self {
        Self {
            stage: EnvStage::Idle,
            value: 0.0,
        }
    }

    fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.value = 0.0;
    }

    #[inline]
    fn trigger(&mut self) {
        self.stage = EnvStage::Attack;
    }

    #[inline]
    fn release(&mut self) {
        if self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
    }

    #[inline]
    fn next(&mut self, adsr: [f32; 4], sample_rate: f32) -> f32 {
        let atk = adsr[0].max(0.0004);
        let dec = adsr[1].max(0.001);
        let sus = adsr[2].clamp(0.0, 1.0);
        let rel = adsr[3].max(0.001);

        match self.stage {
            EnvStage::Idle => {
                self.value = 0.0;
            }
            EnvStage::Attack => {
                let c = exp_coeff(atk * 0.36, sample_rate);
                self.value += c * (1.08 - self.value);
                if self.value >= 1.0 {
                    self.value = 1.0;
                    self.stage = EnvStage::Decay;
                }
            }
            EnvStage::Decay => {
                let c = exp_coeff(dec * 0.35, sample_rate);
                self.value += c * (sus - self.value);
                if (self.value - sus).abs() < 1e-4 {
                    self.value = sus;
                    self.stage = EnvStage::Sustain;
                }
            }
            EnvStage::Sustain => {
                let c = exp_coeff(0.015, sample_rate);
                self.value += c * (sus - self.value);
            }
            EnvStage::Release => {
                let c = exp_coeff(rel * 0.35, sample_rate);
                self.value += c * (0.0 - self.value);
                if self.value < 1e-5 {
                    self.value = 0.0;
                    self.stage = EnvStage::Idle;
                }
            }
        }
        self.value
    }
}

/// 24 dB/oct transistor ladder after Huovilainen's nonlinear Moog model (DAFx-04: "Non-linear
/// digital implementation of the Moog ladder filter"): every stage is a tanh-limited one-pole
/// (tanh(in) - tanh(out)), resonance feeds back from the fourth stage through a half-sample
/// delay, with the paper's cutoff/resonance tuning polynomials, run at 2x the host rate.
/// Only light passband compensation, so the bass still thins out as resonance rises, as on the hardware.
/// Returns low-pass and pole-mixed 24 dB high-pass.
#[derive(Debug, Clone, Copy)]
struct LadderFilter24 {
    stage: [f32; 4],
    stage_tanh: [f32; 3],
    delay: [f32; 6],
    last_in: f32,
    denormal_flip: f32,
}

impl LadderFilter24 {
    /// Signal level (in our +/-1 units) where a ladder stage starts to bend, ~ 2 Vt.
    const THERMAL: f32 = 1.0 / 1.25;
    const MAKEUP: f32 = 1.45;

    const fn new() -> Self {
        Self {
            stage: [0.0; 4],
            stage_tanh: [0.0; 3],
            delay: [0.0; 6],
            last_in: 0.0,
            denormal_flip: 1e-20,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn tanh_fast(x: f32) -> f32 {
        if x > 4.97 {
            return 1.0;
        }
        if x < -4.97 {
            return -1.0;
        }
        let x2 = x * x;
        let a = (((x2 + 378.0) * x2 + 17325.0) * x2 + 135135.0) * x;
        let b = ((28.0 * x2 + 3150.0) * x2 + 62370.0) * x2 + 135135.0;
        a / b
    }

    /// Process one sample; returns `(lp24, hp24)`. `resonance` 0..1 (self-oscillates near 1).
    #[inline]
    fn process_both(&mut self, input: f32, cutoff_hz: f32, resonance: f32, sample_rate: f32) -> (f32, f32) {
        self.denormal_flip = -self.denormal_flip;
        // Tuning polynomials take cutoff relative to the host rate; the stages run at 2x.
        let fc = (cutoff_hz.clamp(20.0, sample_rate * 0.45) / sample_rate).min(0.45);
        let f = fc * 0.5;
        let fc2 = fc * fc;
        let fc3 = fc2 * fc;
        let fcr = 1.8730 * fc3 + 0.4955 * fc2 - 0.6490 * fc + 0.9988;
        let acr = -3.9364 * fc2 + 1.8409 * fc + 0.9968;
        let t = Self::THERMAL;
        let tune = (1.0 - (-2.0 * PI * f * fcr).exp()) / t;
        let res_quad = 4.0 * resonance.clamp(0.0, 1.05) * acr;

        let x_prev = self.last_in;
        self.last_in = input;
        let mut u_last = 0.0;
        for k in 0..2 {
            // Linear interpolation is the 2x upsampler; the two outputs are averaged on the way down.
            let x = if k == 0 { 0.5 * (x_prev + input) } else { input } + self.denormal_flip;
            let u = x - res_quad * self.delay[5];
            u_last = u;
            self.stage[0] = self.delay[0] + tune * (Self::tanh_fast(u * t) - self.stage_tanh[0]);
            self.delay[0] = self.stage[0];
            for j in 1..4 {
                let inp = self.stage[j - 1];
                self.stage_tanh[j - 1] = Self::tanh_fast(inp * t);
                let fb = if j != 3 {
                    self.stage_tanh[j]
                } else {
                    Self::tanh_fast(self.delay[j] * t)
                };
                self.stage[j] = self.delay[j] + tune * (self.stage_tanh[j - 1] - fb);
                self.delay[j] = self.stage[j];
            }
            self.delay[5] = (self.stage[3] + self.delay[4]) * 0.5;
            self.delay[4] = self.stage[3];
        }
        // Make-up gain keeps preset levels where they were with the previous filter; the mild
        // resonance term only softens (does not remove) the ladder's bass loss.
        let makeup = Self::MAKEUP * (1.0 + 0.45 * resonance.clamp(0.0, 1.0));
        let lp24 = self.delay[5] * makeup;
        let y = self.stage;
        // Pole-mixing 24 dB/oct high-pass: u - 4*y1 + 6*y2 - 4*y3 + y4
        let hp24 = (u_last - 4.0 * y[0] + 6.0 * y[1] - 4.0 * y[2] + y[3]) * makeup;
        (lp24, hp24)
    }
}

/// Slow analog VCO drift: a smoothed random walk of a few cents plus faint per-cycle jitter.
#[derive(Debug, Clone, Copy)]
struct VcoDrift {
    walk: f32,
    target: f32,
    timer: f32,
}

impl VcoDrift {
    const fn new() -> Self {
        Self { walk: 0.0, target: 0.0, timer: 0.0 }
    }

    /// Returns a pitch offset in semitones (about +/-0.04 at most).
    #[inline]
    fn next(&mut self, rng: &mut DetRng, sample_rate: f32) -> f32 {
        self.timer -= 1.0 / sample_rate;
        if self.timer <= 0.0 {
            self.timer = 0.6 + 1.8 * (0.5 + 0.5 * rng.next_bipolar());
            self.target = 0.035 * rng.next_bipolar();
        }
        self.walk += exp_coeff(0.9, sample_rate) * (self.target - self.walk);
        self.walk + 0.0015 * rng.next_bipolar()
    }
}

/// Sample-rate-invariant 3-pole pinking filter for analog white/pink noise.
#[derive(Debug, Clone, Copy)]
struct PinkFilter {
    p0: f32,
    p1: f32,
    p2: f32,
}

impl PinkFilter {
    const fn new() -> Self {
        Self {
            p0: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    fn reset(&mut self) {
        self.p0 = 0.0;
        self.p1 = 0.0;
        self.p2 = 0.0;
    }

    #[inline]
    fn process(&mut self, white: f32, sample_rate: f32) -> f32 {
        let c0 = exp_coeff(1.0 / (2.0 * PI * 75.0), sample_rate);
        let c1 = exp_coeff(1.0 / (2.0 * PI * 420.0), sample_rate);
        let c2 = exp_coeff(1.0 / (2.0 * PI * 2200.0), sample_rate);
        self.p0 += c0 * (white - self.p0);
        self.p1 += c1 * (white - self.p1);
        self.p2 += c2 * (white - self.p2);
        (self.p0 * 1.15 + self.p1 * 0.72 + self.p2 * 0.42 + white * 0.14) * 0.62
    }
}

/// 1-pole allpass dispersion cell for authentic spring-tank chirp.
#[derive(Debug, Clone, Copy)]
struct SpringAllpass {
    x1: f32,
    y1: f32,
}

impl SpringAllpass {
    const fn new() -> Self {
        Self { x1: 0.0, y1: 0.0 }
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32, a: f32) -> f32 {
        let y = -a * x + self.x1 + a * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

/// 3-Tank Analog Spring Reverb (zero-alloc in `process()`, sample-rate invariant).
#[derive(Clone)]
struct SpringReverb3Tank {
    tanks: [Vec<f32>; 3],
    write_idx: usize,
    ap_a: [SpringAllpass; 3],
    ap_b: [SpringAllpass; 3],
    lp_state: [f32; 3],
    hp_state: [f32; 3],
}

impl SpringReverb3Tank {
    fn new() -> Self {
        Self {
            tanks: [
                vec![0.0; SPRING_BUF_LEN],
                vec![0.0; SPRING_BUF_LEN],
                vec![0.0; SPRING_BUF_LEN],
            ],
            write_idx: 0,
            ap_a: [SpringAllpass::new(); 3],
            ap_b: [SpringAllpass::new(); 3],
            lp_state: [0.0; 3],
            hp_state: [0.0; 3],
        }
    }

    fn reset(&mut self) {
        for t in &mut self.tanks {
            t.fill(0.0);
        }
        self.write_idx = 0;
        for i in 0..3 {
            self.ap_a[i].reset();
            self.ap_b[i].reset();
            self.lp_state[i] = 0.0;
            self.hp_state[i] = 0.0;
        }
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, decay: f32, sample_rate: f32) -> (f32, f32) {
        // Classic 3-spring tank nominal delay times in ms (mutually prime-ish)
        const TANK_MS: [f32; 3] = [28.7, 37.3, 46.9];
        const DISP_HZ: [f32; 3] = [1450.0, 1850.0, 1180.0];

        let mono_in = 0.5 * (in_l + in_r);
        let fb = (0.35 + decay.clamp(0.05, 0.96) * 0.52).clamp(0.25, 0.87);
        let lp_c = exp_coeff(1.0 / (2.0 * PI * 3600.0), sample_rate);
        let hp_c = exp_coeff(1.0 / (2.0 * PI * 140.0), sample_rate);

        let mut taps = [0.0_f32; 3];
        for i in 0..3 {
            let d_samp = TANK_MS[i] * 0.001 * sample_rate;
            taps[i] = read_ring_linear(&self.tanks[i], SPRING_BUF_MASK, self.write_idx, d_samp);
        }

        // Cross-coupled 3-tank diffusion matrix (Householder-like energy preserving)
        let sum = (taps[0] + taps[1] + taps[2]) * 0.333_333_34;
        for i in 0..3 {
            let mixed = taps[i] - 0.62 * sum;
            // Sample-rate-invariant 1-pole allpass coefficient for spring chirp dispersion
            let tan_w = (PI * DISP_HZ[i] / sample_rate).tan();
            let a = ((tan_w - 1.0) / (tan_w + 1.0)).clamp(-0.85, 0.85);
            let d1 = self.ap_a[i].process(mixed, a);
            let d2 = self.ap_b[i].process(d1, a * 0.85);
            // Warm spring tank band-limiting (LP + gentle HP)
            self.lp_state[i] += lp_c * (d2 - self.lp_state[i]);
            self.hp_state[i] += hp_c * (self.lp_state[i] - self.hp_state[i]);
            let damped = self.lp_state[i] - self.hp_state[i];
            let drive = (mono_in * 0.45 + damped * fb).tanh();
            self.tanks[i][self.write_idx] = drive;
        }

        self.write_idx = (self.write_idx + 1) & SPRING_BUF_MASK;
        let out_l = (taps[0] + 0.62 * taps[1] - 0.34 * taps[2]) * 0.68;
        let out_r = (taps[2] + 0.62 * taps[1] - 0.34 * taps[0]) * 0.68;
        (out_l, out_r)
    }
}

/// Stereo Analog BBD Delay (`Stereo` & `PingPong`, warm BBD LPF + saturation).
#[derive(Clone)]
struct StereoBbdDelay {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    write_idx: usize,
    lp_l: f32,
    lp_r: f32,
    time_smoother: Smoother,
}

impl StereoBbdDelay {
    fn new(sample_rate: f32) -> Self {
        Self {
            buf_l: vec![0.0; BBD_BUF_LEN],
            buf_r: vec![0.0; BBD_BUF_LEN],
            write_idx: 0,
            lp_l: 0.0,
            lp_r: 0.0,
            time_smoother: Smoother::new(260.0, 28.0, sample_rate),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.time_smoother.set_time_ms(28.0, sample_rate);
    }

    fn reset(&mut self, time_ms: f32) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.time_smoother.reset(time_ms.clamp(15.0, 650.0));
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        mode: DelayMode,
        time_ms: f32,
        feedback: f32,
        tone_hz: f32,
        sample_rate: f32,
    ) -> (f32, f32) {
        self.time_smoother.set_target(time_ms.clamp(12.0, 650.0));
        let t_ms = self.time_smoother.next();
        let d_l = (t_ms * 0.001 * sample_rate).clamp(4.0, (BBD_BUF_LEN - 4) as f32);
        let d_r = match mode {
            DelayMode::Stereo => (t_ms * 1.032 * 0.001 * sample_rate).clamp(4.0, (BBD_BUF_LEN - 4) as f32),
            DelayMode::PingPong => d_l,
        };

        let tap_l = read_ring_linear(&self.buf_l, BBD_BUF_MASK, self.write_idx, d_l);
        let tap_r = read_ring_linear(&self.buf_r, BBD_BUF_MASK, self.write_idx, d_r);

        // Warm BBD anti-aliasing clock low-pass roll-off
        let lp_c = exp_coeff(1.0 / (2.0 * PI * tone_hz.clamp(600.0, 9500.0)), sample_rate);
        self.lp_l += lp_c * (tap_l - self.lp_l);
        self.lp_r += lp_c * (tap_r - self.lp_r);

        let fbk = feedback.clamp(0.0, 0.92);
        let (wr_l, wr_r) = match mode {
            DelayMode::Stereo => (
                (in_l + self.lp_l * fbk).tanh(),
                (in_r + self.lp_r * fbk).tanh(),
            ),
            DelayMode::PingPong => (
                (0.75 * (in_l + in_r) + self.lp_r * fbk).tanh(),
                (self.lp_l * fbk).tanh(),
            ),
        };

        self.buf_l[self.write_idx] = wr_l;
        self.buf_r[self.write_idx] = wr_r;
        self.write_idx = (self.write_idx + 1) & BBD_BUF_MASK;

        (self.lp_l, self.lp_r)
    }
}

// ============================================================================
// SympMonolithEngine — Flagship 4-Osc Semi-Modular Paraphonic Synth
// ============================================================================

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn log_lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    let lo = a.max(1e-5);
    let hi = b.max(1e-5);
    lo * (hi / lo).powf(t)
}

/// Zero-allocation continuous morph between two `MonolithPreset` scenes (`t in 0.0..=1.0`).
fn morph_presets(a: &MonolithPreset, b: &MonolithPreset, morph: f32) -> MonolithPreset {
    let t = morph.clamp(0.0, 1.0);
    if t <= 0.0 {
        return *a;
    }
    if t >= 1.0 {
        return *b;
    }
    let pick_b = t >= 0.5;

    let mut oscs = a.oscs;
    for i in 0..4 {
        let total_a = (a.oscs[i].octave as f32) * 12.0 + a.oscs[i].detune_semi;
        let total_b = (b.oscs[i].octave as f32) * 12.0 + b.oscs[i].detune_semi;
        let morphed_semi = lerp_f32(total_a, total_b, t);
        let oct = if pick_b { b.oscs[i].octave } else { a.oscs[i].octave };
        oscs[i] = MonolithOscSpec {
            wave: if pick_b { b.oscs[i].wave } else { a.oscs[i].wave },
            octave: oct,
            detune_semi: morphed_semi - (oct as f32) * 12.0,
            level: lerp_f32(a.oscs[i].level, b.oscs[i].level, t),
            hard_sync: if pick_b { b.oscs[i].hard_sync } else { a.oscs[i].hard_sync },
        };
    }

    let filter_adsr = [
        log_lerp_f32(a.filter_adsr[0], b.filter_adsr[0], t),
        log_lerp_f32(a.filter_adsr[1], b.filter_adsr[1], t),
        lerp_f32(a.filter_adsr[2], b.filter_adsr[2], t),
        log_lerp_f32(a.filter_adsr[3], b.filter_adsr[3], t),
    ];
    let amp_adsr = [
        log_lerp_f32(a.amp_adsr[0], b.amp_adsr[0], t),
        log_lerp_f32(a.amp_adsr[1], b.amp_adsr[1], t),
        lerp_f32(a.amp_adsr[2], b.amp_adsr[2], t),
        log_lerp_f32(a.amp_adsr[3], b.amp_adsr[3], t),
    ];

    let mut seq_pitch = [0.0_f32; 8];
    let mut seq_vel = [0.0_f32; 8];
    for i in 0..8 {
        seq_pitch[i] = lerp_f32(a.seq_pitch[i], b.seq_pitch[i], t);
        seq_vel[i] = lerp_f32(a.seq_vel[i], b.seq_vel[i], t);
    }

    // Crossfade patch cables smoothly (zero clicks when source/dest differ between scenes)
    let mut cables = [PatchCable::EMPTY; MONOLITH_CABLE_SLOTS];
    for i in 0..MONOLITH_CABLE_SLOTS {
        let ca = a.cables[i];
        let cb = b.cables[i];
        if ca.src == cb.src && ca.dst == cb.dst {
            cables[i] = PatchCable::new(ca.src, ca.dst, lerp_f32(ca.amount, cb.amount, t));
        } else if !pick_b {
            let fade = 1.0 - 2.0 * t;
            cables[i] = PatchCable::new(ca.src, ca.dst, ca.amount * fade);
        } else {
            let fade = 2.0 * t - 1.0;
            cables[i] = PatchCable::new(cb.src, cb.dst, cb.amount * fade);
        }
    }

    MonolithPreset {
        name: if pick_b { b.name } else { a.name },
        category: if pick_b { b.category } else { a.category },
        author: if pick_b { b.author } else { a.author },
        voice_mode: if pick_b { b.voice_mode } else { a.voice_mode },
        oscs,
        pwm_width: lerp_f32(a.pwm_width, b.pwm_width, t),
        fm_depth: lerp_f32(a.fm_depth, b.fm_depth, t),
        noise_level: lerp_f32(a.noise_level, b.noise_level, t),
        noise_pink: lerp_f32(a.noise_pink, b.noise_pink, t),
        mix_drive: lerp_f32(a.mix_drive, b.mix_drive, t),
        glide_ms: lerp_f32(a.glide_ms, b.glide_ms, t),
        filter_mode: if pick_b { b.filter_mode } else { a.filter_mode },
        cutoff_hz: log_lerp_f32(a.cutoff_hz, b.cutoff_hz, t),
        cutoff_spacing: lerp_f32(a.cutoff_spacing, b.cutoff_spacing, t),
        resonance1: lerp_f32(a.resonance1, b.resonance1, t),
        resonance2: lerp_f32(a.resonance2, b.resonance2, t),
        filter_env_amt: lerp_f32(a.filter_env_amt, b.filter_env_amt, t),
        key_track: lerp_f32(a.key_track, b.key_track, t),
        filter_adsr,
        amp_adsr,
        lfo_wave: if pick_b { b.lfo_wave } else { a.lfo_wave },
        lfo_rate_hz: log_lerp_f32(a.lfo_rate_hz, b.lfo_rate_hz, t),
        lfo_to_pitch: lerp_f32(a.lfo_to_pitch, b.lfo_to_pitch, t),
        lfo_to_cutoff: lerp_f32(a.lfo_to_cutoff, b.lfo_to_cutoff, t),
        lfo_to_pwm: lerp_f32(a.lfo_to_pwm, b.lfo_to_pwm, t),
        seq_enabled: if pick_b { b.seq_enabled } else { a.seq_enabled },
        seq_bpm: lerp_f32(a.seq_bpm, b.seq_bpm, t),
        seq_pitch,
        seq_vel,
        seq_pitch_env_semi: lerp_f32(a.seq_pitch_env_semi, b.seq_pitch_env_semi, t),
        seq_pitch_decay_ms: lerp_f32(a.seq_pitch_decay_ms, b.seq_pitch_decay_ms, t),
        bbd_mode: if pick_b { b.bbd_mode } else { a.bbd_mode },
        bbd_time_ms: lerp_f32(a.bbd_time_ms, b.bbd_time_ms, t),
        bbd_feedback: lerp_f32(a.bbd_feedback, b.bbd_feedback, t),
        bbd_mix: lerp_f32(a.bbd_mix, b.bbd_mix, t),
        bbd_tone_hz: log_lerp_f32(a.bbd_tone_hz, b.bbd_tone_hz, t),
        spring_mix: lerp_f32(a.spring_mix, b.spring_mix, t),
        spring_decay: lerp_f32(a.spring_decay, b.spring_decay, t),
        cables,
        master_gain: lerp_f32(a.master_gain, b.master_gain, t),
    }
}

#[derive(Clone)]
pub struct SympMonolithEngine {
    sample_rate: f32,
    preset_index: usize,
    preset: MonolithPreset,
    scene_a: MonolithPreset,
    scene_b_index: usize,
    scene_b: MonolithPreset,
    scene_morph: f32,

    // Paraphonic note & voice state
    held_notes: [u8; HELD_NOTE_CAP],
    held_count: usize,
    voice_notes: [f32; 4],
    voice_smoothers: [Smoother; 4],
    velocity: f32,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    tuning: TuningTable,
    voice_mpe_pitch: [f32; 4],
    voice_mpe_pressure: [f32; 4],
    voice_mpe_timbre: [f32; 4],
    gate: bool,
    sleep_gate: VoiceSleepGate,

    // Oscillators & audio-rate state
    osc_phase: [f32; 4],
    drift: [VcoDrift; 4],
    last_osc: [f32; 4],
    last_f1_out: f32,

    // Mixer & Noise
    rng: DetRng,
    pink: PinkFilter,
    mixer_sat: Adaa1Tanh,
    mixer_dc: SrDcBlocker,

    // Dual 24 dB Transistor Ladder Filters
    filter1: LadderFilter24,
    filter2: LadderFilter24,
    cutoff_smoother: Smoother,
    spacing_smoother: Smoother,
    res1_smoother: Smoother,
    res2_smoother: Smoother,

    // Envelopes & Audio-Rate LFO
    filter_env: SnappyAdsr,
    amp_env: SnappyAdsr,
    lfo_phase: f32,
    sh_value: f32,

    // 8-Step Analog Pitch/Velocity Percussion Sequencer
    seq_phase: f32,
    seq_step: usize,
    seq_pitch_env: f32,
    seq_cur_pitch: f32,
    seq_cur_vel: f32,

    // Stereo BBD Delay & 3-Tank Spring Reverb
    bbd: StereoBbdDelay,
    spring: SpringReverb3Tank,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,

    // Zero-alloc Live Oscilloscope Ring Buffer
    scope_ring: [f32; MONOLITH_SCOPE_LEN],
    scope_write: usize,
}

impl SympMonolithEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let preset = MONOLITH_PRESETS[0];
        let mut sleep_gate = VoiceSleepGate::from_hold_ms(20.0, sr);
        sleep_gate.sleep_now();
        let mut engine = Self {
            sample_rate: sr,
            preset_index: 0,
            preset,
            scene_a: preset,
            scene_b_index: 0,
            scene_b: preset,
            scene_morph: 0.0,
            held_notes: [0; HELD_NOTE_CAP],
            held_count: 0,
            voice_notes: [60.0; 4],
            voice_smoothers: [
                Smoother::new(60.0, preset.glide_ms.max(0.5), sr),
                Smoother::new(60.0, preset.glide_ms.max(0.5), sr),
                Smoother::new(60.0, preset.glide_ms.max(0.5), sr),
                Smoother::new(60.0, preset.glide_ms.max(0.5), sr),
            ],
            velocity: 0.85,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            tuning: TuningTable::default(),
            voice_mpe_pitch: [0.0; 4],
            voice_mpe_pressure: [0.0; 4],
            voice_mpe_timbre: [0.0; 4],
            gate: false,
            sleep_gate,
            osc_phase: [0.0; 4],
            drift: [VcoDrift::new(); 4],
            last_osc: [0.0; 4],
            last_f1_out: 0.0,
            rng: DetRng::new(0x51A0_0417_9E37_79B9),
            pink: PinkFilter::new(),
            mixer_sat: Adaa1Tanh::new(),
            mixer_dc: SrDcBlocker::new(sr, 12.0),
            filter1: LadderFilter24::new(),
            filter2: LadderFilter24::new(),
            cutoff_smoother: Smoother::new(preset.cutoff_hz, 8.0, sr),
            spacing_smoother: Smoother::new(preset.cutoff_spacing, 8.0, sr),
            res1_smoother: Smoother::new(preset.resonance1, 8.0, sr),
            res2_smoother: Smoother::new(preset.resonance2, 8.0, sr),
            filter_env: SnappyAdsr::new(),
            amp_env: SnappyAdsr::new(),
            lfo_phase: 0.0,
            sh_value: 0.0,
            seq_phase: 0.0,
            seq_step: 0,
            seq_pitch_env: 0.0,
            seq_cur_pitch: preset.seq_pitch[0],
            seq_cur_vel: preset.seq_vel[0],
            bbd: StereoBbdDelay::new(sr),
            spring: SpringReverb3Tank::new(),
            out_dc_l: SrDcBlocker::new(sr, 10.0),
            out_dc_r: SrDcBlocker::new(sr, 10.0),
            scope_ring: [0.0; MONOLITH_SCOPE_LEN],
            scope_write: 0,
        };
        engine.reset();
        engine
    }

    /// Access current active preset state.
    pub fn preset(&self) -> &MonolithPreset {
        &self.preset
    }

    /// Install a Scala `.scl` or custom 128-note microtuning table (zero-alloc, RT-safe).
    pub fn set_tuning(&mut self, tuning: TuningTable) {
        self.tuning = tuning;
    }

    /// Read the active 128-note microtuning table.
    pub fn tuning(&self) -> &TuningTable {
        &self.tuning
    }

    /// Returns `true` when the voice DSP path is silence-gated asleep.
    #[inline]
    pub fn is_voice_asleep(&self) -> bool {
        self.sleep_gate.is_asleep()
    }

    /// Load a custom preset struct directly into Scene A (zero allocation).
    pub fn set_custom_preset(&mut self, preset: MonolithPreset) {
        self.scene_a = preset;
        self.apply_scene_morph();
    }

    /// Select Scene B from any of the 240 Monolith factory presets for real-time A<->B morphing
    /// (zero allocation).
    pub fn set_scene_b_preset(&mut self, preset_idx: usize) {
        let idx = preset_idx.min(MONOLITH_PRESET_COUNT - 1);
        self.scene_b_index = idx;
        self.scene_b = MONOLITH_PRESETS[idx];
        if self.scene_morph > 0.0 {
            self.apply_scene_morph();
        }
    }

    /// Continuously morph between Scene A (`0.0`) and Scene B (`1.0`) in real time
    /// with zero heap allocation.
    pub fn set_scene_morph(&mut self, morph: f32) {
        self.scene_morph = morph.clamp(0.0, 1.0);
        self.apply_scene_morph();
    }

    /// Current A<->B scene morph position (`0.0..=1.0`).
    pub fn scene_morph(&self) -> f32 {
        self.scene_morph
    }

    /// Currently selected Scene B factory preset index.
    pub fn scene_b_preset_index(&self) -> usize {
        self.scene_b_index
    }

    fn apply_scene_morph(&mut self) {
        self.preset = morph_presets(&self.scene_a, &self.scene_b, self.scene_morph);
        self.sync_smoothers_from_preset();
        self.update_paraphonic_targets();
    }

    /// Read a patch cable slot (`0..8`).
    pub fn get_cable(&self, slot: usize) -> PatchCable {
        self.preset.cables[slot.min(MONOLITH_CABLE_SLOTS - 1)]
    }

    /// Set a patch cable slot (`0..8`) in real time (zero allocation).
    pub fn set_cable(&mut self, slot: usize, cable: PatchCable) {
        if slot < MONOLITH_CABLE_SLOTS {
            self.preset.cables[slot] = PatchCable {
                src: cable.src,
                dst: cable.dst,
                amount: cable.amount.clamp(-1.0, 1.0),
            };
        }
    }

    /// Edit one step (`0..8`) of the 8-step analog sequencer in real time.
    pub fn set_seq_step(&mut self, step: usize, pitch_semi: f32, velocity: f32) {
        if step < 8 {
            self.preset.seq_pitch[step] = pitch_semi.clamp(-24.0, 24.0);
            self.preset.seq_vel[step] = velocity.clamp(0.0, 1.0);
        }
    }

    /// Copy the live oscilloscope ring buffer chronologically (oldest -> newest) into `out`.
    pub fn scope_snapshot(&self, out: &mut [f32]) {
        let n = out.len().min(MONOLITH_SCOPE_LEN);
        if n == 0 {
            return;
        }
        let start = (self.scope_write + MONOLITH_SCOPE_LEN - n) & (MONOLITH_SCOPE_LEN - 1);
        for (i, dst) in out.iter_mut().take(n).enumerate() {
            *dst = self.scope_ring[(start + i) & (MONOLITH_SCOPE_LEN - 1)];
        }
    }

    fn sync_smoothers_from_preset(&mut self) {
        let glide = self.preset.glide_ms.max(0.5);
        for s in &mut self.voice_smoothers {
            s.set_time_ms(glide, self.sample_rate);
        }
        self.cutoff_smoother.set_target(self.preset.cutoff_hz.clamp(30.0, 18000.0));
        self.spacing_smoother.set_target(self.preset.cutoff_spacing.clamp(-36.0, 36.0));
        self.res1_smoother.set_target(self.preset.resonance1.clamp(0.0, 1.0));
        self.res2_smoother.set_target(self.preset.resonance2.clamp(0.0, 1.0));
    }

    fn update_paraphonic_targets(&mut self) {
        if self.held_count == 0 {
            return;
        }
        let latest = self.held_notes[self.held_count - 1] as f32;
        match self.preset.voice_mode {
            ParaphonicMode::Mono | ParaphonicMode::Unison4 => {
                for i in 0..4 {
                    self.voice_notes[i] = latest;
                    self.voice_smoothers[i].set_target(latest);
                }
            }
            ParaphonicMode::Duo => {
                let n0 = self.held_notes[0] as f32;
                let n1 = if self.held_count >= 2 {
                    self.held_notes[self.held_count - 1] as f32
                } else {
                    n0
                };
                self.voice_notes = [n0, n0, n1, n1];
                for i in 0..4 {
                    self.voice_smoothers[i].set_target(self.voice_notes[i]);
                }
            }
            ParaphonicMode::Quad => {
                for i in 0..4 {
                    let note = self.held_notes[i % self.held_count] as f32;
                    self.voice_notes[i] = note;
                    self.voice_smoothers[i].set_target(note);
                }
            }
        }
    }

    fn handle_event(&mut self, ev: &SympEventKind) {
        match *ev {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    self.handle_event(&SympEventKind::NoteOff { note });
                    return;
                }
                let was_empty = self.held_count == 0;
                // Remove duplicate if already held
                let mut pos = None;
                for i in 0..self.held_count {
                    if self.held_notes[i] == note {
                        pos = Some(i);
                        break;
                    }
                }
                if let Some(idx) = pos {
                    for j in idx..self.held_count - 1 {
                        self.held_notes[j] = self.held_notes[j + 1];
                    }
                    self.held_count -= 1;
                }
                if self.held_count < HELD_NOTE_CAP {
                    self.held_notes[self.held_count] = note;
                    self.held_count += 1;
                } else {
                    self.held_notes[HELD_NOTE_CAP - 1] = note;
                }

                self.velocity = velocity.clamp(0.05, 1.0);
                self.gate = true;
                self.sleep_gate.wake();
                self.update_paraphonic_targets();

                for i in 0..4 {
                    if (self.voice_notes[i] - note as f32).abs() < 0.5 || was_empty {
                        self.voice_mpe_pitch[i] = 0.0;
                        self.voice_mpe_pressure[i] = 0.0;
                        self.voice_mpe_timbre[i] = 0.0;
                    }
                }

                if was_empty && self.preset.glide_ms < 2.0 {
                    for i in 0..4 {
                        self.voice_smoothers[i].reset(self.voice_notes[i]);
                    }
                }

                if self.preset.seq_enabled {
                    // Restart 8-step sequence cleanly on first note for tight determinism
                    if was_empty {
                        self.seq_step = 0;
                        self.seq_phase = 0.0;
                        self.trigger_seq_step(0);
                    }
                } else {
                    self.filter_env.trigger();
                    self.amp_env.trigger();
                }
            }
            SympEventKind::NoteOff { note } => {
                let mut pos = None;
                for i in 0..self.held_count {
                    if self.held_notes[i] == note {
                        pos = Some(i);
                        break;
                    }
                }
                if let Some(idx) = pos {
                    for j in idx..self.held_count - 1 {
                        self.held_notes[j] = self.held_notes[j + 1];
                    }
                    self.held_count -= 1;
                }
                if self.held_count == 0 {
                    self.gate = false;
                    self.filter_env.release();
                    self.amp_env.release();
                } else {
                    self.update_paraphonic_targets();
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::PolyPressure { note, pressure } => {
                let p = pressure.clamp(0.0, 1.0);
                if self.gate || self.amp_env.stage != EnvStage::Idle {
                    for i in 0..4 {
                        if (self.voice_notes[i] - note as f32).abs() < 0.5 {
                            self.voice_mpe_pressure[i] = p;
                        }
                    }
                }
            }
            SympEventKind::NotePitchOffset { note, semitones } => {
                let st = semitones.clamp(-48.0, 48.0);
                if self.gate || self.amp_env.stage != EnvStage::Idle {
                    for i in 0..4 {
                        if (self.voice_notes[i] - note as f32).abs() < 0.5 {
                            self.voice_mpe_pitch[i] = st;
                        }
                    }
                }
            }
            SympEventKind::NoteTimbre { note, value } => {
                let t = value.clamp(-1.0, 1.0);
                if self.gate || self.amp_env.stage != EnvStage::Idle {
                    for i in 0..4 {
                        if (self.voice_notes[i] - note as f32).abs() < 0.5 {
                            self.voice_mpe_timbre[i] = t;
                        }
                    }
                }
            }
            SympEventKind::ControlChange { cc, value } => {
                if cc == 1 {
                    self.mod_wheel = value.clamp(0.0, 1.0);
                } else if cc == 74 {
                    // CC74 brightness modulates cutoff smoothly
                    let hz = 60.0 * (300.0_f32).powf(value.clamp(0.0, 1.0));
                    self.preset.cutoff_hz = hz.clamp(30.0, 18000.0);
                    self.cutoff_smoother.set_target(self.preset.cutoff_hz);
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = pressure.clamp(0.0, 1.0);
            }
            SympEventKind::ParamSet { .. } => {}
        }
    }

    #[inline]
    fn trigger_seq_step(&mut self, step: usize) {
        let s = step & 7;
        self.seq_cur_pitch = self.preset.seq_pitch[s];
        self.seq_cur_vel = self.preset.seq_vel[s].clamp(0.0, 1.0);
        if self.seq_cur_vel > 0.01 {
            self.sleep_gate.wake();
            self.seq_pitch_env = 1.0;
            self.filter_env.trigger();
            self.amp_env.trigger();
        } else {
            self.filter_env.release();
            self.amp_env.release();
        }
    }

    #[inline]
    fn tick_sample(&mut self) -> (f32, f32) {
        let sr = self.sample_rate;

        let (dry_l, dry_r, mod_delay_time, mod_delay_fbk, mod_spring_mix) = if self.sleep_gate.is_asleep() {
            (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32)
        } else {
            // 1. Advance 8-Step Analog Pitch/Velocity Percussion Sequencer
            if self.preset.seq_enabled && self.gate {
                let steps_per_sec = (self.preset.seq_bpm.clamp(40.0, 260.0) / 60.0) * 4.0;
                self.seq_phase += steps_per_sec / sr;
                if self.seq_phase >= 1.0 {
                    self.seq_phase -= 1.0;
                    self.seq_step = (self.seq_step + 1) & 7;
                    self.trigger_seq_step(self.seq_step);
                }
                // Release envelopes partway through each step for snappy analog percussion/acid gates
                if self.seq_phase > 0.55 && self.seq_cur_vel > 0.01 {
                    self.filter_env.release();
                    self.amp_env.release();
                }
            }
            // Decay percussion pitch-drop envelope
            let pitch_dec_sec = (self.preset.seq_pitch_decay_ms * 0.001).max(0.003);
            let pitch_c = exp_coeff(pitch_dec_sec * 0.45, sr);
            self.seq_pitch_env += pitch_c * (0.0 - self.seq_pitch_env);

            // 2. Envelopes & Audio-Rate LFO
            let f_env = self.filter_env.next(self.preset.filter_adsr, sr);
            let a_env = self.amp_env.next(self.preset.amp_adsr, sr);

            let lfo_dt = (self.preset.lfo_rate_hz.clamp(0.05, 240.0) / sr).min(0.45);
            self.lfo_phase += lfo_dt;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
                self.sh_value = self.rng.next_bipolar();
            }
            let lfo_val = match self.preset.lfo_wave {
                LfoWave::Triangle => {
                    if self.lfo_phase < 0.5 {
                        4.0 * self.lfo_phase - 1.0
                    } else {
                        3.0 - 4.0 * self.lfo_phase
                    }
                }
                LfoWave::Sawtooth => 2.0 * self.lfo_phase - 1.0,
                LfoWave::Square => {
                    if self.lfo_phase < 0.5 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                LfoWave::SampleHold => self.sh_value,
            };

            // Noise (white & sample-rate-invariant pink)
            let white_noise = self.rng.next_bipolar();
            let pink_noise = self.pink.process(white_noise, sr);
            let noise_sig = white_noise * (1.0 - self.preset.noise_pink) + pink_noise * self.preset.noise_pink;

            // 3. Evaluate Real-Time Patch-Cable Matrix ([PatchCable; 8], zero alloc)
            let key_track_norm = ((self.voice_notes[0] - 60.0) / 36.0).clamp(-1.5, 1.5);
            let mut mod_osc_pitch = [0.0_f32; 4]; // semitones
            let mut mod_osc2_fm = 0.0_f32;
            let mut mod_pwm = 0.0_f32;
            let mut mod_cut1 = 0.0_f32; // octaves
            let mut mod_cut2 = 0.0_f32; // octaves
            let mut mod_res = 0.0_f32;
            let mut mod_drive = 0.0_f32;
            let mut mod_delay_time = 0.0_f32; // ms
            let mut mod_delay_fbk = 0.0_f32;
            let mut mod_spring_mix = 0.0_f32;
            let mut mod_vca = 0.0_f32;
            let mut mod_pan = 0.0_f32;

            for cable in &self.preset.cables {
                if cable.src == PatchSrc::None || cable.dst == PatchDst::None || cable.amount == 0.0 {
                    continue;
                }
                let src_val = match cable.src {
                    PatchSrc::None => 0.0,
                    PatchSrc::Osc1 => self.last_osc[0],
                    PatchSrc::Osc2 => self.last_osc[1],
                    PatchSrc::Osc3 => self.last_osc[2],
                    PatchSrc::Osc4 => self.last_osc[3],
                    PatchSrc::Lfo => lfo_val,
                    PatchSrc::SampleHold => self.sh_value,
                    PatchSrc::FilterEnv => f_env,
                    PatchSrc::AmpEnv => a_env,
                    PatchSrc::Noise => noise_sig,
                    PatchSrc::SeqPitch => self.seq_cur_pitch / 12.0,
                    PatchSrc::SeqVel => self.seq_cur_vel,
                    PatchSrc::KeyTrack => key_track_norm,
                    PatchSrc::Velocity => self.velocity,
                    PatchSrc::ModWheel => self.mod_wheel,
                    PatchSrc::Filter1Out => self.last_f1_out,
                };
                let v = src_val * cable.amount;
                match cable.dst {
                    PatchDst::None => {}
                    PatchDst::Osc1Pitch => mod_osc_pitch[0] += v * 12.0,
                    PatchDst::Osc2Pitch => mod_osc_pitch[1] += v * 12.0,
                    PatchDst::Osc3Pitch => mod_osc_pitch[2] += v * 12.0,
                    PatchDst::Osc4Pitch => mod_osc_pitch[3] += v * 12.0,
                    PatchDst::Osc2Fm => mod_osc2_fm += v,
                    PatchDst::Pwm => mod_pwm += v * 0.42,
                    PatchDst::Cutoff1 => mod_cut1 += v * 4.0,
                    PatchDst::Cutoff2 => mod_cut2 += v * 4.0,
                    PatchDst::Resonance => mod_res += v * 0.55,
                    PatchDst::MixDrive => mod_drive += v * 0.75,
                    PatchDst::DelayTime => mod_delay_time += v * 90.0,
                    PatchDst::DelayFbk => mod_delay_fbk += v * 0.45,
                    PatchDst::SpringMix => mod_spring_mix += v * 0.50,
                    PatchDst::VcaAmp => mod_vca += v * 0.55,
                    PatchDst::Pan => mod_pan += v * 0.85,
                }
            }

            // 4. 4 PolyBLEP/PolyBLAMP Oscillators (Paraphonic + Hard Sync + Audio-Rate FM)
            const UNISON_SPREAD: [f32; 4] = [-0.14, -0.045, 0.045, 0.14];
            let is_unison = self.preset.voice_mode == ParaphonicMode::Unison4;
            let seq_offset = if self.preset.seq_enabled {
                self.seq_cur_pitch + self.seq_pitch_env * self.preset.seq_pitch_env_semi
            } else {
                0.0
            };
            let pw = (self.preset.pwm_width + lfo_val * self.preset.lfo_to_pwm + mod_pwm).clamp(0.08, 0.92);
            let lfo_pitch = lfo_val * (self.preset.lfo_to_pitch + self.mod_wheel * 0.35);

            let mut drift_semi = [0.0_f32; 4];
            for (i, d) in self.drift.iter_mut().enumerate() {
                drift_semi[i] = d.next(&mut self.rng, sr);
            }
            let mut osc_out = [0.0_f32; 4];
            let mut osc1_wrapped = false;
            let mut osc1_frac = 0.0_f32;

            // Osc 1 first (master for Hard Sync & FM source for Osc 2)
            {
                let spec = self.preset.oscs[0];
                let base_note = self.voice_smoothers[0].next();
                let unison = if is_unison { UNISON_SPREAD[0] } else { 0.0 };
                let tuned_hz = self.tuning.note_to_hz_f32(base_note.clamp(0.0, 127.0));
                let offset_semi = (spec.octave as f32) * 12.0
                    + spec.detune_semi
                    + unison
                    + self.pitch_bend_semi
                    + self.voice_mpe_pitch[0]
                    + seq_offset
                    + lfo_pitch
                    + drift_semi[0]
                    + mod_osc_pitch[0];
                let freq = (if offset_semi.abs() > 1e-6 {
                    tuned_hz * 2.0_f32.powf(offset_semi / 12.0)
                } else {
                    tuned_hz
                })
                .clamp(12.0, sr * 0.44);
                let dt = freq / sr;
                self.osc_phase[0] += dt;
                if self.osc_phase[0] >= 1.0 {
                    self.osc_phase[0] -= 1.0;
                    osc1_wrapped = true;
                    osc1_frac = (self.osc_phase[0] / dt.max(1e-7)).clamp(0.0, 1.0);
                }
                osc_out[0] = eval_wave(spec.wave, self.osc_phase[0], dt, pw);
            }

            // Osc 2..4
            let fm_amt = (self.preset.fm_depth + mod_osc2_fm).clamp(0.0, 1.8);
            for i in 1..4 {
                let spec = self.preset.oscs[i];
                let base_note = self.voice_smoothers[i].next();
                let unison = if is_unison { UNISON_SPREAD[i] } else { 0.0 };
                let tuned_hz = self.tuning.note_to_hz_f32(base_note.clamp(0.0, 127.0));
                let offset_semi = (spec.octave as f32) * 12.0
                    + spec.detune_semi
                    + unison
                    + self.pitch_bend_semi
                    + self.voice_mpe_pitch[i]
                    + seq_offset
                    + lfo_pitch
                    + drift_semi[i]
                    + mod_osc_pitch[i];
                let mut freq = if offset_semi.abs() > 1e-6 {
                    tuned_hz * 2.0_f32.powf(offset_semi / 12.0)
                } else {
                    tuned_hz
                };
                if i == 1 && fm_amt > 1e-4 {
                    // Audio-rate linear FM from Osc 1 -> Osc 2
                    freq *= (1.0 + osc_out[0] * fm_amt * 2.6).clamp(0.1, 8.0);
                }
                let freq = freq.clamp(12.0, sr * 0.44);
                let dt = freq / sr;
                if spec.hard_sync && osc1_wrapped {
                    self.osc_phase[i] = (osc1_frac * dt) % 1.0;
                } else {
                    self.osc_phase[i] += dt;
                    if self.osc_phase[i] >= 1.0 {
                        self.osc_phase[i] -= 1.0;
                    }
                }
                osc_out[i] = eval_wave(spec.wave, self.osc_phase[i], dt, pw);
            }
            self.last_osc = osc_out;

            // 5. CP3-Style Discrete Overdrive Mixer (asymmetric transistor warmth + noise)
            let mut mix = 0.0_f32;
            for i in 0..4 {
                mix += osc_out[i] * self.preset.oscs[i].level;
            }
            mix += noise_sig * self.preset.noise_level;
            mix *= 0.42;

            let drive = (self.preset.mix_drive + mod_drive).clamp(0.0, 1.5);
            let pre = mix * (1.0 + drive * 4.2);
            // Subtle CP3-style asymmetric 2nd-harmonic nonlinearity before ADAA1 tanh
            let asym = pre + 0.14 * drive * pre * pre;
            let driven = self.mixer_dc.process(self.mixer_sat.process(asym));

            // 6. Dual 24 dB/oct Transistor Ladder Filters
            let base_cut = self.cutoff_smoother.next();
            let spacing_semi = self.spacing_smoother.next();
            let res1 = (self.res1_smoother.next() + mod_res).clamp(0.0, 0.995);
            let res2 = (self.res2_smoother.next() + mod_res).clamp(0.0, 0.995);

            let avg_mpe_pressure = 0.25
                * (self.voice_mpe_pressure[0]
                    + self.voice_mpe_pressure[1]
                    + self.voice_mpe_pressure[2]
                    + self.voice_mpe_pressure[3]);
            let avg_mpe_timbre = 0.25
                * (self.voice_mpe_timbre[0]
                    + self.voice_mpe_timbre[1]
                    + self.voice_mpe_timbre[2]
                    + self.voice_mpe_timbre[3]);
            let mpe_cut_oct = avg_mpe_pressure * 1.5 + avg_mpe_timbre * 1.0;

            let kbd_oct = ((self.voice_notes[0] - 60.0) / 12.0) * self.preset.key_track;
            let env_oct = f_env * self.preset.filter_env_amt * 5.2;
            let lfo_oct = lfo_val * self.preset.lfo_to_cutoff;

            let cut1 = (base_cut * 2.0_f32.powf(kbd_oct + env_oct + lfo_oct + mod_cut1 + mpe_cut_oct))
                .clamp(24.0, sr * 0.42);
            let cut2 = (base_cut
                * 2.0_f32.powf(kbd_oct + env_oct + lfo_oct + spacing_semi / 12.0 + mod_cut2 + mpe_cut_oct))
                .clamp(24.0, sr * 0.42);

            let (filt_l, filt_r) = match self.preset.filter_mode {
                DualFilterMode::SeriesHpLp => {
                    // Filter 1 = 24 dB HPF at cut1 -> Filter 2 = 24 dB LPF at cut2
                    let (_lp1, hp1) = self.filter1.process_both(driven, cut1 * 0.45, res1 * 0.72, sr);
                    self.last_f1_out = hp1;
                    let (lp2, _hp2) = self.filter2.process_both(hp1, cut2, res2, sr);
                    (lp2, lp2)
                }
                DualFilterMode::StereoDualLp => {
                    // Dual Stereo 24 dB LPFs with Cutoff Spacing (and slight unison stereo feed)
                    let in_l = if is_unison {
                        driven + 0.12 * (osc_out[0] - osc_out[3])
                    } else {
                        driven
                    };
                    let in_r = if is_unison {
                        driven + 0.12 * (osc_out[3] - osc_out[0])
                    } else {
                        driven
                    };
                    let (lp1, _) = self.filter1.process_both(in_l, cut1, res1, sr);
                    let (lp2, _) = self.filter2.process_both(in_r, cut2, res2, sr);
                    self.last_f1_out = lp1;
                    (lp1, lp2)
                }
                DualFilterMode::Parallel => {
                    let (lp1, _) = self.filter1.process_both(driven, cut1, res1, sr);
                    let (lp2, _) = self.filter2.process_both(driven, cut2, res2, sr);
                    self.last_f1_out = lp1;
                    (0.74 * lp1 + 0.26 * lp2, 0.26 * lp1 + 0.74 * lp2)
                }
            };

            // 7. VCA & Stereo Panning + Silence-Gating Detector
            let vel_scale = if self.preset.seq_enabled {
                (0.25 + 0.75 * self.seq_cur_vel) * (0.4 + 0.6 * self.velocity)
            } else {
                0.30 + 0.70 * self.velocity
            };
            let vca = (a_env
                * vel_scale
                * (1.0 + avg_mpe_pressure * 0.35)
                * (1.0 + mod_vca).clamp(0.0, 1.8))
            .clamp(0.0, 2.0);
            let pan = mod_pan.clamp(-0.95, 0.95);
            let gain_l = (0.7071 * (1.0 - pan)).clamp(0.05, 1.35);
            let gain_r = (0.7071 * (1.0 + pan)).clamp(0.05, 1.35);
            let dry_l = filt_l * vca * gain_l;
            let dry_r = filt_r * vca * gain_r;

            let voice_peak = dry_l.abs().max(dry_r.abs());
            if self.amp_env.stage == EnvStage::Attack || (self.preset.seq_enabled && self.gate) {
                self.sleep_gate.wake();
            } else if self.amp_env.stage == EnvStage::Idle
                || self.amp_env.stage == EnvStage::Release
                || a_env <= 1e-4
            {
                self.sleep_gate.update_sample(voice_peak);
            } else if voice_peak > self.sleep_gate.threshold() {
                self.sleep_gate.wake();
            }

            (dry_l, dry_r, mod_delay_time, mod_delay_fbk, mod_spring_mix)
        };

        // 8. Stereo Analog BBD Delay
        let bbd_mix = self.preset.bbd_mix.clamp(0.0, 0.85);
        let (post_bbd_l, post_bbd_r) = if bbd_mix > 1e-4 {
            let (dl, dr) = self.bbd.process(
                dry_l,
                dry_r,
                self.preset.bbd_mode,
                self.preset.bbd_time_ms + mod_delay_time,
                self.preset.bbd_feedback + mod_delay_fbk,
                self.preset.bbd_tone_hz,
                sr,
            );
            (
                dry_l * (1.0 - 0.35 * bbd_mix) + dl * bbd_mix,
                dry_r * (1.0 - 0.35 * bbd_mix) + dr * bbd_mix,
            )
        } else {
            (dry_l, dry_r)
        };

        // 9. 3-Tank Analog Spring Reverb
        let sp_mix = (self.preset.spring_mix + mod_spring_mix).clamp(0.0, 0.85);
        let (wet_l, wet_r) = if sp_mix > 1e-4 {
            let (sl, sr_out) = self.spring.process(
                post_bbd_l,
                post_bbd_r,
                self.preset.spring_decay,
                sr,
            );
            (
                post_bbd_l * (1.0 - 0.30 * sp_mix) + sl * sp_mix,
                post_bbd_r * (1.0 - 0.30 * sp_mix) + sr_out * sp_mix,
            )
        } else {
            (post_bbd_l, post_bbd_r)
        };

        // 10. Output Stage (Master Gain, DC Block, Soft Limit, Scope Ring)
        let mg = self.preset.master_gain.clamp(0.0, 1.25) * 1.15;
        let out_l = soft_limit(self.out_dc_l.process(wet_l * mg));
        let out_r = soft_limit(self.out_dc_r.process(wet_r * mg));

        self.scope_ring[self.scope_write] = 0.5 * (out_l + out_r);
        self.scope_write = (self.scope_write + 1) & (MONOLITH_SCOPE_LEN - 1);

        (out_l, out_r)
    }
}

impl SympInstrument for SympMonolithEngine {
    fn instrument_id(&self) -> &'static str {
        "symp.monolith"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Monolith 4"
    }

    fn category(&self) -> &'static str {
        "Semi-Modular Analog"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &MONOLITH_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.voice_mode.to_f32(),
            1 => self.preset.glide_ms,
            2 => self.preset.fm_depth,
            3 => self.preset.pwm_width,
            4 => self.preset.oscs[0].level,
            5 => self.preset.oscs[1].level,
            6 => self.preset.oscs[2].level,
            7 => self.preset.oscs[3].level,
            8 => self.preset.oscs[1].detune_semi,
            9 => self.preset.oscs[2].detune_semi,
            10 => self.preset.oscs[3].detune_semi,
            11 => if self.preset.oscs[1].hard_sync { 1.0 } else { 0.0 },
            12 => self.preset.noise_level,
            13 => self.preset.mix_drive,
            14 => self.preset.filter_mode.to_f32(),
            15 => self.preset.cutoff_hz,
            16 => self.preset.cutoff_spacing,
            17 => self.preset.resonance1,
            18 => self.preset.resonance2,
            19 => self.preset.filter_env_amt,
            20 => self.preset.key_track,
            21 => self.preset.filter_adsr[0],
            22 => self.preset.filter_adsr[1],
            23 => self.preset.amp_adsr[0],
            24 => self.preset.amp_adsr[3],
            25 => self.preset.lfo_rate_hz,
            26 => self.preset.lfo_to_cutoff,
            27 => if self.preset.seq_enabled { 1.0 } else { 0.0 },
            28 => self.preset.seq_bpm,
            29 => self.preset.bbd_time_ms,
            30 => self.preset.bbd_mix,
            31 => self.preset.spring_mix,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = MONOLITH_PARAM_SPECS.get(id as usize) else {
            return;
        };
        let v = spec.clamp(value);
        match id {
            0 => {
                self.preset.voice_mode = ParaphonicMode::from_f32(v);
                self.update_paraphonic_targets();
            }
            1 => {
                self.preset.glide_ms = v;
                let g = v.max(0.5);
                for s in &mut self.voice_smoothers {
                    s.set_time_ms(g, self.sample_rate);
                }
            }
            2 => self.preset.fm_depth = v,
            3 => self.preset.pwm_width = v,
            4 => self.preset.oscs[0].level = v,
            5 => self.preset.oscs[1].level = v,
            6 => self.preset.oscs[2].level = v,
            7 => self.preset.oscs[3].level = v,
            8 => self.preset.oscs[1].detune_semi = v,
            9 => self.preset.oscs[2].detune_semi = v,
            10 => self.preset.oscs[3].detune_semi = v,
            11 => self.preset.oscs[1].hard_sync = v >= 0.5,
            12 => self.preset.noise_level = v,
            13 => self.preset.mix_drive = v,
            14 => self.preset.filter_mode = DualFilterMode::from_f32(v),
            15 => {
                self.preset.cutoff_hz = v;
                self.cutoff_smoother.set_target(v);
            }
            16 => {
                self.preset.cutoff_spacing = v;
                self.spacing_smoother.set_target(v);
            }
            17 => {
                self.preset.resonance1 = v;
                self.res1_smoother.set_target(v);
            }
            18 => {
                self.preset.resonance2 = v;
                self.res2_smoother.set_target(v);
            }
            19 => self.preset.filter_env_amt = v,
            20 => self.preset.key_track = v,
            21 => self.preset.filter_adsr[0] = v,
            22 => self.preset.filter_adsr[1] = v,
            23 => self.preset.amp_adsr[0] = v,
            24 => self.preset.amp_adsr[3] = v,
            25 => self.preset.lfo_rate_hz = v,
            26 => self.preset.lfo_to_cutoff = v,
            27 => self.preset.seq_enabled = v >= 0.5,
            28 => self.preset.seq_bpm = v,
            29 => self.preset.bbd_time_ms = v,
            30 => self.preset.bbd_mix = v,
            31 => self.preset.spring_mix = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        MONOLITH_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(MONOLITH_PRESET_COUNT - 1);
        let p = &MONOLITH_PRESETS[i];
        PresetMeta {
            index: i,
            name: p.name,
            category: p.category,
            author: p.author,
        }
    }

    fn load_preset(&mut self, index: usize) {
        let i = index.min(MONOLITH_PRESET_COUNT - 1);
        self.preset_index = i;
        self.scene_a = MONOLITH_PRESETS[i];
        self.apply_scene_morph();
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.max(8000.0);
        let glide = self.preset.glide_ms.max(0.5);
        for s in &mut self.voice_smoothers {
            s.set_time_ms(glide, self.sample_rate);
        }
        self.cutoff_smoother.set_time_ms(8.0, self.sample_rate);
        self.spacing_smoother.set_time_ms(8.0, self.sample_rate);
        self.res1_smoother.set_time_ms(8.0, self.sample_rate);
        self.res2_smoother.set_time_ms(8.0, self.sample_rate);
        self.mixer_dc.set_sample_rate(self.sample_rate, 12.0);
        self.out_dc_l.set_sample_rate(self.sample_rate, 10.0);
        self.out_dc_r.set_sample_rate(self.sample_rate, 10.0);
        self.bbd.set_sample_rate(self.sample_rate);
        let was_asleep = self.sleep_gate.is_asleep();
        self.sleep_gate = VoiceSleepGate::from_hold_ms(20.0, self.sample_rate);
        if was_asleep {
            self.sleep_gate.sleep_now();
        }
    }

    fn reset(&mut self) {
        self.held_notes = [0; HELD_NOTE_CAP];
        self.held_count = 0;
        self.voice_notes = [60.0; 4];
        for s in &mut self.voice_smoothers {
            s.reset(60.0);
        }
        self.velocity = 0.85;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.voice_mpe_pitch = [0.0; 4];
        self.voice_mpe_pressure = [0.0; 4];
        self.voice_mpe_timbre = [0.0; 4];
        self.gate = false;
        self.sleep_gate.sleep_now();
        self.osc_phase = [0.0; 4];
        self.last_osc = [0.0; 4];
        self.last_f1_out = 0.0;
        self.rng = DetRng::new(0x51A0_0417_9E37_79B9);
        self.pink.reset();
        self.mixer_sat.clear();
        self.mixer_dc.clear();
        self.filter1.reset();
        self.drift = [VcoDrift::new(); 4];
        self.filter2.reset();
        self.cutoff_smoother.reset(self.preset.cutoff_hz.clamp(30.0, 18000.0));
        self.spacing_smoother.reset(self.preset.cutoff_spacing.clamp(-36.0, 36.0));
        self.res1_smoother.reset(self.preset.resonance1.clamp(0.0, 1.0));
        self.res2_smoother.reset(self.preset.resonance2.clamp(0.0, 1.0));
        self.filter_env.reset();
        self.amp_env.reset();
        self.lfo_phase = 0.0;
        self.sh_value = 0.0;
        self.seq_phase = 0.0;
        self.seq_step = 0;
        self.seq_pitch_env = 0.0;
        self.seq_cur_pitch = self.preset.seq_pitch[0];
        self.seq_cur_vel = self.preset.seq_vel[0];
        self.bbd.reset(self.preset.bbd_time_ms);
        self.spring.reset();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
        self.scope_ring = [0.0; MONOLITH_SCOPE_LEN];
        self.scope_write = 0;
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for i in 0..len {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(&events[ev_idx].kind);
                ev_idx += 1;
            }
            let (l, r) = self.tick_sample();
            out_l[i] = l;
            out_r[i] = r;
        }
        while ev_idx < events.len() {
            self.handle_event(&events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// Unit Tests — Soundness, Determinism, 48k/96k Invariance, Zero Trademarks
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn render_note(engine: &mut SympMonolithEngine, note: u8, sr: f32, dur_sec: f32) -> (Vec<f32>, Vec<f32>) {
        let total = (sr * dur_sec) as usize;
        let mut l = vec![0.0_f32; total];
        let mut r = vec![0.0_f32; total];
        let off_sample = ((sr * dur_sec * 0.7) as u32).min(total.saturating_sub(1) as u32);
        let evs = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note, velocity: 0.88 },
            },
            SympEvent {
                sample_offset: off_sample,
                kind: SympEventKind::NoteOff { note },
            },
        ];
        engine.process(&evs, &mut l, &mut r);
        (l, r)
    }

    #[test]
    fn monolith_all_240_presets_audible_finite_bounded() {
        let mut eng = SympMonolithEngine::new(48_000.0);
        assert_eq!(eng.preset_count(), 240);
        assert_eq!(eng.param_specs().len(), 32);
        assert_eq!(eng.instrument_id(), "symp.monolith");
        assert_eq!(eng.display_name(), "SYMP Monolith 4");
        assert_eq!(eng.category(), "Semi-Modular Analog");

        for i in 0..eng.preset_count() {
            eng.load_preset(i);
            eng.reset();
            let meta = eng.preset_meta(i);
            let (l, r) = render_note(&mut eng, 57, 48_000.0, 0.35);

            let mut peak = 0.0_f32;
            let mut sum_sq = 0.0_f32;
            for (&sl, &sr) in l.iter().zip(r.iter()) {
                assert!(
                    sl.is_finite() && sr.is_finite(),
                    "Preset {i} ('{}') produced non-finite audio",
                    meta.name
                );
                peak = peak.max(sl.abs()).max(sr.abs());
                sum_sq += 0.5 * (sl * sl + sr * sr);
            }
            let rms = (sum_sq / l.len() as f32).sqrt();
            assert!(
                peak <= 1.05,
                "Preset {i} ('{}') exceeded peak bound: {peak}",
                meta.name
            );
            assert!(
                rms > 0.002,
                "Preset {i} ('{}') is too quiet / inaudible: rms={rms}",
                meta.name
            );
        }

        // Verify oscilloscope ring buffer captures live waveform
        let mut scope = [0.0_f32; MONOLITH_SCOPE_LEN];
        eng.scope_snapshot(&mut scope);
        assert!(scope.iter().all(|s| s.is_finite()));
        assert!(scope.iter().any(|&s| s.abs() > 1e-4));
    }

    #[test]
    fn monolith_bit_deterministic_and_48k_96k_invariant() {
        // 1. Bit-determinism across reset()
        let mut eng = SympMonolithEngine::new(48_000.0);
        for &idx in &[0usize, 42, 95, 130, 215] {
            eng.load_preset(idx);
            eng.reset();
            let (l1, r1) = render_note(&mut eng, 60, 48_000.0, 0.25);

            eng.reset();
            let (l2, r2) = render_note(&mut eng, 60, 48_000.0, 0.25);

            assert_eq!(l1, l2, "Preset {idx} L channel not bit-deterministic");
            assert_eq!(r1, r2, "Preset {idx} R channel not bit-deterministic");
        }

        // 2. Sample-rate invariance (48 kHz vs 96 kHz RMS within tight tolerance)
        for &idx in &[0usize, 30, 88, 125, 180] {
            let mut e48 = SympMonolithEngine::new(48_000.0);
            e48.load_preset(idx);
            e48.reset();
            let (l48, r48) = render_note(&mut e48, 60, 48_000.0, 0.30);
            let rms48 = (l48
                .iter()
                .zip(r48.iter())
                .map(|(a, b)| 0.5 * (a * a + b * b))
                .sum::<f32>()
                / l48.len() as f32)
                .sqrt();

            let mut e96 = SympMonolithEngine::new(96_000.0);
            e96.load_preset(idx);
            e96.reset();
            let (l96, r96) = render_note(&mut e96, 60, 96_000.0, 0.30);
            let rms96 = (l96
                .iter()
                .zip(r96.iter())
                .map(|(a, b)| 0.5 * (a * a + b * b))
                .sum::<f32>()
                / l96.len() as f32)
                .sqrt();

            let ratio = (rms48 / rms96.max(1e-6)).max(rms96 / rms48.max(1e-6));
            assert!(
                ratio < 1.35,
                "Preset {idx} diverged between 48k (rms={rms48:.4}) and 96k (rms={rms96:.4}), ratio={ratio:.2}"
            );
        }
    }

    #[test]
    fn ladder_self_oscillates_at_cutoff_and_tracks_it() {
        for &(sr, fc) in &[(48_000.0_f32, 440.0_f32), (48_000.0, 1760.0), (96_000.0, 880.0), (44_100.0, 220.0)] {
            let mut f = LadderFilter24::new();
            let n = (sr * 1.5) as usize;
            let mut out = vec![0.0_f32; n];
            for (i, o) in out.iter_mut().enumerate() {
                let x = if i == 0 { 0.5 } else { 0.0 };
                *o = f.process_both(x, fc, 1.02, sr).0;
            }
            // Count zero crossings over the last half second, once the oscillation has settled.
            let tail = &out[n - (sr * 0.5) as usize..];
            let peak = tail.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
            assert!(peak > 0.05 && peak < 3.0, "sr {sr} fc {fc}: self-oscillation level {peak}");
            let crossings = tail.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count() as f32;
            let freq = crossings / 0.5;
            let err = (freq / fc - 1.0).abs();
            assert!(err < 0.06, "sr {sr}: rings at {freq} Hz for cutoff {fc}");
        }
    }

    #[test]
    fn monolith_zero_forbidden_trademarks() {
        const FORBIDDEN: &[&str] = &[
            "moog",
            "matriarch",
            "grandmother",
            "minimoog",
            "dfam",
            "subsequent",
            "sub37",
            "prophet",
            "roland",
            "yamaha",
            "korg",
            "oberheim",
            "sequential",
            "juno",
            "jupiter",
            "buchla",
            "serge",
            "fender",
            "rhodes",
            "wurlitzer",
            "hammond",
            "steinway",
            "stradivari",
            "clavinet",
            "mellotron",
            "fairlight",
            "synclavier",
            "dx7",
            "tb303",
            "tr808",
            "tr909",
        ];

        let eng = SympMonolithEngine::new(48_000.0);
        let check_clean = |label: &str, text: &str| {
            let lower = text.to_ascii_lowercase();
            for &bad in FORBIDDEN {
                assert!(
                    !lower.contains(bad),
                    "Forbidden trademark '{bad}' found in {label}: '{text}'"
                );
            }
        };

        check_clean("instrument_id", eng.instrument_id());
        check_clean("display_name", eng.display_name());
        check_clean("category", eng.category());
        for spec in eng.param_specs() {
            check_clean("param.name", spec.name);
            check_clean("param.group", spec.group);
            check_clean("param.unit", spec.unit);
        }
        for i in 0..eng.preset_count() {
            let m = eng.preset_meta(i);
            check_clean("preset.name", m.name);
            check_clean("preset.category", m.category);
            check_clean("preset.author", m.author);
        }
    }

    #[test]
    fn monolith_patch_cables_and_sequencer_modulate_cleanly() {
        // 1. Verify patch cables measurably alter the audio signal
        let mut eng = SympMonolithEngine::new(48_000.0);
        eng.load_preset(0);
        for slot in 0..MONOLITH_CABLE_SLOTS {
            eng.set_cable(slot, PatchCable::EMPTY);
        }
        eng.reset();
        let (base_l, base_r) = render_note(&mut eng, 55, 48_000.0, 0.25);

        eng.set_cable(0, PatchCable::new(PatchSrc::Lfo, PatchDst::Cutoff1, 0.85));
        eng.set_cable(1, PatchCable::new(PatchSrc::Osc1, PatchDst::Osc2Fm, 0.65));
        eng.set_cable(2, PatchCable::new(PatchSrc::FilterEnv, PatchDst::Pan, 0.70));
        eng.reset();
        let (mod_l, mod_r) = render_note(&mut eng, 55, 48_000.0, 0.25);

        let diff: f32 = base_l
            .iter()
            .zip(mod_l.iter())
            .zip(base_r.iter().zip(mod_r.iter()))
            .map(|((bl, ml), (br, mr))| (bl - ml).abs() + (br - mr).abs())
            .sum::<f32>()
            / base_l.len() as f32;
        assert!(
            diff > 0.02,
            "Patch cables did not audibly modulate signal (avg diff={diff:.6})"
        );

        // 2. Verify 8-step analog percussion sequencer fires multiple distinct steps
        let mut seq_eng = SympMonolithEngine::new(48_000.0);
        seq_eng.load_preset(85); // 8-Step Percussion & Sequences bank
        assert!(seq_eng.preset().seq_enabled);
        seq_eng.reset();
        let (sl, sr) = render_note(&mut seq_eng, 48, 48_000.0, 0.80);
        assert!(sl.iter().all(|s| s.is_finite()) && sr.iter().all(|s| s.is_finite()));
        let rms = (sl.iter().map(|x| x * x).sum::<f32>() / sl.len() as f32).sqrt();
        assert!(rms > 0.01, "Sequencer preset produced too little energy: rms={rms}");

        // 3. Verify Quad paraphonic mode handles 4 simultaneous notes cleanly
        let mut quad = SympMonolithEngine::new(48_000.0);
        quad.load_preset(25); // Paraphonic Brass & Strings
        quad.set_param(0, ParaphonicMode::Quad.to_f32());
        quad.reset();
        let mut ql = vec![0.0_f32; 12_000];
        let mut qr = vec![0.0_f32; 12_000];
        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 48, velocity: 0.8 } },
            SympEvent { sample_offset: 10, kind: SympEventKind::NoteOn { note: 55, velocity: 0.8 } },
            SympEvent { sample_offset: 20, kind: SympEventKind::NoteOn { note: 60, velocity: 0.8 } },
            SympEvent { sample_offset: 30, kind: SympEventKind::NoteOn { note: 64, velocity: 0.8 } },
        ];
        quad.process(&chord, &mut ql, &mut qr);
        let q_rms = (ql.iter().map(|x| x * x).sum::<f32>() / ql.len() as f32).sqrt();
        assert!(q_rms > 0.01 && ql.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn monolith_vintage_waveshape_zero_dc_offset() {
        let n = 4096usize;
        let dt = 1.0 / n as f32;
        let mut saw_sum = 0.0_f64;
        let mut tri_sum = 0.0_f64;
        for i in 0..n {
            let p = i as f32 * dt;
            saw_sum += blep_saw(p, dt) as f64;
            tri_sum += blamp_triangle(p, dt) as f64;
        }
        let saw_dc = (saw_sum / n as f64).abs();
        let tri_dc = (tri_sum / n as f64).abs();
        assert!(saw_dc < 1e-3, "Sawtooth curvature introduced DC offset: {saw_dc}");
        assert!(tri_dc < 1e-3, "Triangle peak rounding introduced DC offset: {tri_dc}");
    }

    #[test]
    fn monolith_dual_scene_ab_morphing() {
        let mut eng = SympMonolithEngine::new(48_000.0);
        // Morph between two contrasting factory presets (e.g., Acid Bass <-> Strings/Pad)
        let scene_a_idx = 0usize;
        let scene_b_idx = 45usize;
        eng.load_preset(scene_a_idx);
        eng.set_scene_b_preset(scene_b_idx);
        assert_eq!(eng.scene_b_preset_index(), scene_b_idx);

        // Morph = 0.0 must match Scene A
        eng.set_scene_morph(0.0);
        assert_eq!(eng.scene_morph(), 0.0);
        let cut_a = eng.preset().cutoff_hz;
        eng.reset();
        let (al, ar) = render_note(&mut eng, 52, 48_000.0, 0.25);

        // Morph = 0.5 must blend smoothly between Scene A and Scene B
        eng.set_scene_morph(0.5);
        assert!((eng.scene_morph() - 0.5).abs() < 1e-6);
        let cut_mid = eng.preset().cutoff_hz;
        eng.reset();
        let (ml, mr) = render_note(&mut eng, 52, 48_000.0, 0.25);

        // Morph = 1.0 must match Scene B
        eng.set_scene_morph(1.0);
        assert_eq!(eng.scene_morph(), 1.0);
        let cut_b = eng.preset().cutoff_hz;
        eng.reset();
        let (bl, br) = render_note(&mut eng, 52, 48_000.0, 0.25);

        // Geometric midpoint check for cutoff interpolation
        let expected_mid = (cut_a * cut_b).sqrt();
        assert!(
            (cut_mid - expected_mid).abs() / expected_mid.max(1.0) < 0.01,
            "Midpoint cutoff not geometric mean: got {cut_mid}, expected {expected_mid}"
        );

        // All morph stages must be finite, bounded, audible, and distinct
        for (label, l, r) in [("A", &al, &ar), ("Mid", &ml, &mr), ("B", &bl, &br)] {
            let mut peak = 0.0_f32;
            let mut sum_sq = 0.0_f32;
            for (&sl, &sr) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr.is_finite(), "Non-finite audio at morph {label}");
                peak = peak.max(sl.abs()).max(sr.abs());
                sum_sq += 0.5 * (sl * sl + sr * sr);
            }
            let rms = (sum_sq / l.len() as f32).sqrt();
            assert!(peak <= 1.05, "Peak exceeded bound at morph {label}: {peak}");
            assert!(rms > 0.005, "Too quiet at morph {label}: rms={rms}");
        }

        let diff_a_mid: f32 = al.iter().zip(ml.iter()).map(|(x, y)| (x - y).abs()).sum::<f32>() / al.len() as f32;
        let diff_mid_b: f32 = ml.iter().zip(bl.iter()).map(|(x, y)| (x - y).abs()).sum::<f32>() / ml.len() as f32;
        assert!(diff_a_mid > 0.005, "Morph 0.0 -> 0.5 did not audibly change signal");
        assert!(diff_mid_b > 0.005, "Morph 0.5 -> 1.0 did not audibly change signal");

        // Verify continuous real-time morph sweep during playback produces zero NaNs/clips
        eng.set_scene_morph(0.0);
        eng.reset();
        let mut sweep_l = [0.0_f32; 256];
        let mut sweep_r = [0.0_f32; 256];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 48, velocity: 0.9 },
        }];
        eng.process(&note_on, &mut sweep_l, &mut sweep_r);
        for step in 1..=20 {
            eng.set_scene_morph(step as f32 / 20.0);
            eng.process(&[], &mut sweep_l, &mut sweep_r);
            assert!(sweep_l.iter().all(|s| s.is_finite() && s.abs() <= 1.05));
            assert!(sweep_r.iter().all(|s| s.is_finite() && s.abs() <= 1.05));
        }
    }

    #[test]
    fn monolith_voice_sleep_gate_sleeps_when_idle_and_wakes_on_note_on() {
        let mut eng = SympMonolithEngine::new(48_000.0);
        let mut preset = *eng.preset();
        preset.amp_adsr = [0.002, 0.02, 0.7, 0.012];
        preset.bbd_mix = 0.0;
        preset.spring_mix = 0.0;
        preset.seq_enabled = false;
        eng.set_custom_preset(preset);
        eng.reset();

        assert!(eng.is_voice_asleep(), "Engine should start asleep after reset()");

        let mut l = [0.0_f32; 256];
        let mut r = [0.0_f32; 256];

        // Idle process stays asleep with zero allocations and exact silence
        crate::tests::assert_zero_allocs("monolith_idle_sleep", || {
            eng.process(&[], &mut l, &mut r);
        });
        assert!(eng.is_voice_asleep());
        assert!(l.iter().all(|&s| s == 0.0) && r.iter().all(|&s| s == 0.0));

        // NoteOn wakes immediately and produces audible output
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.9,
            },
        }];
        crate::tests::assert_zero_allocs("monolith_wake_note_on", || {
            eng.process(&note_on, &mut l, &mut r);
        });
        assert!(!eng.is_voice_asleep(), "NoteOn must wake voice immediately");
        assert!(l.iter().any(|&s| s.abs() > 1e-3), "Expected audible attack after wake");

        // NoteOff followed by ~200 ms of decay must put the voice back to sleep
        let note_off = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOff { note: 60 },
        }];
        crate::tests::assert_zero_allocs("monolith_release_to_sleep", || {
            eng.process(&note_off, &mut l, &mut r);
            for _ in 0..40 {
                eng.process(&[], &mut l, &mut r);
            }
        });
        assert!(
            eng.is_voice_asleep(),
            "Voice should transition to sleep after NoteOff release decay"
        );

        // Changing sample rate while asleep preserves asleep state, and next NoteOn wakes cleanly
        eng.set_sample_rate(96_000.0);
        assert!(eng.is_voice_asleep());
        crate::tests::assert_zero_allocs("monolith_rewake_96k", || {
            eng.process(&note_on, &mut l, &mut r);
        });
        assert!(!eng.is_voice_asleep(), "NoteOn at 96 kHz must wake voice immediately");
        assert!(l.iter().any(|&s| s.abs() > 1e-3), "Expected audible audio after re-wake");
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
    fn monolith_scl_microtuning_shifts_pitch_accurately_zero_alloc() {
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
            let mut eng = SympMonolithEngine::new(sr);
            let mut preset = *eng.preset();
            preset.voice_mode = ParaphonicMode::Mono;
            preset.seq_enabled = false;
            preset.glide_ms = 0.0;
            preset.fm_depth = 0.0;
            preset.lfo_to_pitch = 0.0;
            preset.lfo_to_cutoff = 0.0;
            preset.noise_level = 0.0;
            preset.mix_drive = 0.0;
            preset.cutoff_hz = 12_000.0;
            preset.resonance1 = 0.0;
            preset.resonance2 = 0.0;
            preset.filter_env_amt = 0.0;
            preset.filter_mode = DualFilterMode::StereoDualLp;
            preset.amp_adsr = [0.002, 0.05, 1.0, 0.05];
            preset.bbd_mix = 0.0;
            preset.spring_mix = 0.0;
            preset.cables = [PatchCable::EMPTY; MONOLITH_CABLE_SLOTS];
            for (i, osc) in preset.oscs.iter_mut().enumerate() {
                osc.wave = MonolithWave::Triangle;
                osc.octave = 0;
                osc.detune_semi = 0.0;
                osc.hard_sync = false;
                osc.level = if i == 0 { 1.0 } else { 0.0 };
            }
            eng.set_custom_preset(preset);
            eng.reset();
            if let Some(t) = tuning {
                eng.set_tuning(t);
            }
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 61, velocity: 0.9 },
            }];
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            crate::tests::assert_zero_allocs("monolith_scl", || {
                eng.process(&ev, &mut l, &mut r);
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
    fn monolith_mpe_per_note_expression_isolation_zero_alloc() {
        let sr = 48_000.0_f32;
        let setup = |eng: &mut SympMonolithEngine| {
            let mut preset = *eng.preset();
            preset.voice_mode = ParaphonicMode::Quad;
            preset.seq_enabled = false;
            preset.glide_ms = 0.0;
            preset.cutoff_hz = 800.0;
            preset.filter_env_amt = 0.0;
            preset.bbd_mix = 0.0;
            preset.spring_mix = 0.0;
            preset.amp_adsr = [0.002, 0.05, 1.0, 0.05];
            eng.set_custom_preset(preset);
            eng.reset();
        };

        // 1. Paraphonic voice-slot isolation + zero-alloc check
        let mut eng = SympMonolithEngine::new(sr);
        setup(&mut eng);
        let events = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 5.0 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NoteTimbre { note: 67, value: 0.75 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.6 } },
        ];
        let mut l = [0.0_f32; 512];
        let mut r = [0.0_f32; 512];
        crate::tests::assert_zero_allocs("monolith_mpe", || {
            eng.process(&events, &mut l, &mut r);
        });

        for i in 0..4 {
            if (eng.voice_notes[i] - 60.0).abs() < 0.5 {
                assert_eq!(eng.voice_mpe_pitch[i], 0.0);
                assert_eq!(eng.voice_mpe_timbre[i], 0.0);
                assert_eq!(eng.voice_mpe_pressure[i], 0.0);
            } else if (eng.voice_notes[i] - 67.0).abs() < 0.5 {
                assert!((eng.voice_mpe_pitch[i] - 5.0).abs() < 1e-6);
                assert!((eng.voice_mpe_timbre[i] - 0.75).abs() < 1e-6);
                assert!((eng.voice_mpe_pressure[i] - 0.6).abs() < 1e-6);
            }
        }

        // 2. Audio-level isolation
        let mut eng_base = SympMonolithEngine::new(sr);
        let mut eng_other = SympMonolithEngine::new(sr);
        let mut eng_target = SympMonolithEngine::new(sr);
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
