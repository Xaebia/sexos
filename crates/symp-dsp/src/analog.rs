//! Project SYMP — Studio-Grade Pure-Rust Analog Synthesizers (`analog.rs`).
//!
//! Three iconic analog synthesizer architectures engineered from first principles
//! following `dsp-for-vibecoders` invariants:
//!
//! 1. `SympPoly60Engine`:
//!    - 6-voice polyphonic DCO synth (PolyBLEP Saw + DC-compensated PWM Square +
//!      Sub -1 oct + White Noise), 3-step HPF (`Off / Step1 / Step2 / Step3`),
//!      warm `IR3109`-voiced 24 dB resonant `CytomicSvf` with Env/LFO/Kbd tracking,
//!      ADSR, Age drift, and an authentic stereo `MN3009` BBD Chorus
//!      (`Off / ModeI / ModeII / ModeIAndII`, dual triangle-LFO modulated fractional
//!      delay lines).
//!
//! 2. `SympMonoDEngine`:
//!    - Monophonic / legato 3-oscillator PolyBLEP synth (Osc 1/2/3 with octave range,
//!      detune, Saw/Triangle/Pulse) + CP3-style mixer with `Adaa1Tanh` feedback overload +
//!      **24 dB Nonlinear Zero-Delay Transistor Ladder Filter** (4 cascaded 1-pole TPT
//!      stages with per-stage `tanh` saturation, bass-preserving resonance, self-oscillation) +
//!      dual Filter/Loudness ADS envelopes + glide + stereo delay & plate reverb.
//!
//! 3. `SympPoly5Engine`:
//!    - 8-voice polyphonic analog synth with selectable `VintageWarm` (warm/liquid) vs
//!      `BrightModern` (punchy/focused) 24 dB filter voicings, per-voice audio-rate **Poly-Mod**
//!      (Filter Env & Osc B modulating Osc A freq / PW / Filter cutoff), Osc A & B with
//!      windowed hard sync, Vintage per-voice micro-detune/drift, and Chorus/Delay/Plate FX.
//!
//! Hard real-time & numerical invariants:
//! - Zero external crate dependencies beyond `symp-model`
//! - Zero heap allocations inside `process()` (all buffers pre-allocated in `new()`)
//! - Exact sample-rate-invariant time constants (`exp(-1 / (tau * fs))`)
//! - Bit-deterministic PRNG (`DetRng`), prime-block-size invariant, peak <= 1.0, 0 NaNs/Infs.

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument, TuningTable,
};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, PolyBlepOsc, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

// ============================================================================
// Shared Analog DSP Building Blocks (Zero-Alloc, Sample-Rate Invariant)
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

/// Second-order integrated 2-point PolyBLAMP residual for a unit slope change
/// (`Δs = +1` per unit phase; Esqueda et al. 2016, coefficient `1/6`).
#[inline]
fn poly_blamp(t: f32, dt: f32) -> f32 {
    if dt <= 1e-7 {
        return 0.0;
    }
    if t < dt {
        let u = t / dt - 1.0;
        -(1.0 / 6.0) * u * u * u * dt
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt + 1.0;
        (1.0 / 6.0) * u * u * u * dt
    } else {
        0.0
    }
}

/// Band-limited PolyBLEP Sawtooth at phase `p in [0, 1)`.
#[inline]
fn blep_saw(p: f32, dt: f32) -> f32 {
    let naive = 2.0 * p - 1.0;
    naive - poly_blep(p, dt)
}

/// Band-limited, DC-compensated PolyBLEP Pulse/PWM wave at phase `p in [0, 1)`.
#[inline]
fn blep_pulse(p: f32, dt: f32, pw: f32) -> f32 {
    let w = pw.clamp(0.05, 0.95);
    let mut y = if p < w { 1.0 } else { -1.0 };
    y += poly_blep(p, dt);
    let mut p2 = p - w;
    if p2 < 0.0 {
        p2 += 1.0;
    }
    y -= poly_blep(p2, dt);
    // Remove pulse-width DC offset so PWM modulation stays centered
    y - (2.0 * w - 1.0)
}

/// Band-limited PolyBLAMP Triangle wave at phase `p in [0, 1)`.
#[inline]
fn blamp_triangle(p: f32, dt: f32) -> f32 {
    let naive = if p < 0.5 {
        4.0 * p - 1.0
    } else {
        3.0 - 4.0 * p
    };
    let mut p2 = p + 0.5;
    if p2 >= 1.0 {
        p2 -= 1.0;
    }
    // Slope changes by +8 at p=0 and -8 at p=0.5
    naive + 8.0 * poly_blamp(p, dt) - 8.0 * poly_blamp(p2, dt)
}

/// Sample-rate-invariant exponential ADSR envelope generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Debug, Clone, Copy)]
struct AnalogAdsr {
    stage: EnvStage,
    value: f32,
}

impl AnalogAdsr {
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
    fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }

    #[inline]
    fn next(&mut self, adsr: [f32; 4], sample_rate: f32) -> f32 {
        let atk = adsr[0].max(0.0005);
        let dec = adsr[1].max(0.001);
        let sus = adsr[2].clamp(0.0, 1.0);
        let rel = adsr[3].max(0.001);

        match self.stage {
            EnvStage::Idle => {
                self.value = 0.0;
            }
            EnvStage::Attack => {
                // Concave analog RC attack (target = 1.25 asymptotic curve for snappy transients)
                let c = exp_coeff(atk * 0.62, sample_rate);
                self.value += c * (1.25 - self.value);
                if self.value >= 1.0 {
                    self.value = 1.0;
                    self.stage = EnvStage::Decay;
                }
            }
            EnvStage::Decay => {
                let c = exp_coeff(dec * 0.32, sample_rate);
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

/// Linear interpolation read from power-of-two ring buffer.
#[inline]
fn read_ring_linear(buf: &[f32], mask: usize, write_idx: usize, delay_samples: f32) -> f32 {
    let d = delay_samples.clamp(1.0, (mask - 2) as f32);
    let fl = d.floor();
    let i0 = write_idx.wrapping_sub(fl as usize) & mask;
    let i1 = write_idx.wrapping_sub(fl as usize + 1) & mask;
    let frac = d - fl;
    buf[i0] + frac * (buf[i1] - buf[i0])
}

/// Slow deterministic thermal drift oscillator (smooth random walk bounded to `[-1, 1]`).
#[derive(Debug, Clone, Copy)]
struct ThermalDrift {
    value: f32,
    target: f32,
    phase: f32,
    rate_hz: f32,
    init_value: f32,
    init_target: f32,
    init_phase: f32,
}

impl ThermalDrift {
    fn new(rng: &mut DetRng) -> Self {
        let init_value = rng.next_bipolar() * 0.25;
        let init_target = rng.next_bipolar() * 0.5;
        let init_phase = (rng.next_bipolar() * 0.5 + 0.5) * 0.99;
        Self {
            value: init_value,
            target: init_target,
            phase: init_phase,
            rate_hz: 0.14 + (rng.next_bipolar() * 0.5 + 0.5) * 0.18,
            init_value,
            init_target,
            init_phase,
        }
    }

    fn reset(&mut self) {
        self.value = self.init_value;
        self.target = self.init_target;
        self.phase = self.init_phase;
    }

    #[inline]
    fn next(&mut self, sample_rate: f32, rng: &mut DetRng) -> f32 {
        self.phase += self.rate_hz / sample_rate;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.target = rng.next_bipolar();
        }
        let c = exp_coeff(0.85, sample_rate);
        self.value += c * (self.target - self.value);
        self.value
    }
}

// ============================================================================
// 1. SympPoly60Engine — 6-Voice Polyphonic DCO Synth + MN3009 Stereo BBD Chorus
// ============================================================================

const POLY60_VOICES: usize = 6;
const BBD_BUF: usize = 4096; // > 21 ms even at 192 kHz
const BBD_MASK: usize = BBD_BUF - 1;

/// Classic Poly-60 4-position High-Pass Filter switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Poly60HpfMode {
    Off,
    Step1,
    Step2,
    Step3,
}

/// Authentic Vintage Poly-60 MN3009 BBD Stereo Chorus modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Poly60ChorusMode {
    Off,
    ModeI,
    ModeII,
    ModeIAndII,
}

/// Preset specification for `SympPoly60Engine`.
#[derive(Debug, Clone, Copy)]
pub struct Poly60Preset {
    pub saw_level: f32,
    pub pulse_level: f32,
    pub sub_level: f32,
    pub noise_level: f32,
    pub pwm_width: f32,
    pub pwm_lfo_depth: f32,
    pub lfo_rate_hz: f32,
    pub lfo_to_pitch_semi: f32,
    pub lfo_to_filter_hz: f32,
    pub hpf_mode: Poly60HpfMode,
    pub cutoff_hz: f32,
    pub resonance: f32,
    pub env_to_cutoff_hz: f32,
    pub kbd_tracking: f32,
    pub adsr: [f32; 4],
    pub age_drift: f32,
    pub chorus_mode: Poly60ChorusMode,
    pub plate_mix: f32,
    pub plate_size: f32,
    pub plate_damp: f32,
    pub master_gain: f32,
}

impl Poly60Preset {
    /// Punchy 80s synthwave pluck with resonant IR3109 sweep and MN3009 Chorus I.
    pub fn synthwave_pluck() -> Self {
        Self {
            saw_level: 0.78,
            pulse_level: 0.56,
            sub_level: 0.44,
            noise_level: 0.03,
            pwm_width: 0.58,
            pwm_lfo_depth: 0.16,
            lfo_rate_hz: 1.45,
            lfo_to_pitch_semi: 0.02,
            lfo_to_filter_hz: 120.0,
            hpf_mode: Poly60HpfMode::Step1,
            cutoff_hz: 520.0,
            resonance: 2.35,
            env_to_cutoff_hz: 5400.0,
            kbd_tracking: 0.65,
            adsr: [0.003, 0.24, 0.20, 0.28],
            age_drift: 0.22,
            chorus_mode: Poly60ChorusMode::ModeI,
            plate_mix: 0.24,
            plate_size: 0.62,
            plate_damp: 0.42,
            master_gain: 0.85,
        }
    }

    /// Lush, wide Poly-60 warm brass/string pad with MN3009 Chorus I+II shimmer.
    pub fn warm_brass_pad() -> Self {
        Self {
            saw_level: 0.72,
            pulse_level: 0.68,
            sub_level: 0.36,
            noise_level: 0.02,
            pwm_width: 0.52,
            pwm_lfo_depth: 0.30,
            lfo_rate_hz: 0.68,
            lfo_to_pitch_semi: 0.05,
            lfo_to_filter_hz: 260.0,
            hpf_mode: Poly60HpfMode::Off,
            cutoff_hz: 680.0,
            resonance: 1.45,
            env_to_cutoff_hz: 2900.0,
            kbd_tracking: 0.55,
            adsr: [0.32, 0.72, 0.78, 0.95],
            age_drift: 0.38,
            chorus_mode: Poly60ChorusMode::ModeIAndII,
            plate_mix: 0.36,
            plate_size: 0.78,
            plate_damp: 0.34,
            master_gain: 0.82,
        }
    }
}

/// Authentic stereo MN3009 BBD Chorus (dual triangle-LFO fractional delay lines, zero alloc).
#[derive(Clone)]
struct Mn3009Chorus {
    sample_rate: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    idx: usize,
    lfo_a: f32,
    lfo_b: f32,
    bbd_lp_l: f32,
    bbd_lp_r: f32,
    lp_coeff: f32,
}

impl Mn3009Chorus {
    fn new(sample_rate: f32) -> Self {
        let mut c = Self {
            sample_rate: 48_000.0,
            buf_l: vec![0.0; BBD_BUF],
            buf_r: vec![0.0; BBD_BUF],
            idx: 0,
            lfo_a: 0.0,
            lfo_b: 0.25,
            bbd_lp_l: 0.0,
            bbd_lp_r: 0.0,
            lp_coeff: 0.5,
        };
        c.set_sample_rate(sample_rate);
        c
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        // Authentic BBD anti-aliasing/reconstruction filter around ~9.2 kHz
        self.lp_coeff = (-TAU * 9200.0 / self.sample_rate).exp().clamp(0.05, 0.98);
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.idx = 0;
        self.lfo_a = 0.0;
        self.lfo_b = 0.25;
        self.bbd_lp_l = 0.0;
        self.bbd_lp_r = 0.0;
    }

    #[inline]
    fn triangle(phase: f32) -> f32 {
        if phase < 0.5 {
            4.0 * phase - 1.0
        } else {
            3.0 - 4.0 * phase
        }
    }

    #[inline]
    fn process(&mut self, mono_in: f32, mode: Poly60ChorusMode) -> (f32, f32) {
        self.buf_l[self.idx] = mono_in;
        self.buf_r[self.idx] = mono_in;

        // Always advance LFOs deterministically so switching modes is smooth
        let (rate_a, depth_ms, center_ms, rate_b, depth_b_ms) = match mode {
            Poly60ChorusMode::Off => (0.513, 0.0, 3.2, 0.863, 0.0),
            Poly60ChorusMode::ModeI => (0.513, 1.75, 3.35, 0.0, 0.0),
            Poly60ChorusMode::ModeII => (0.863, 1.95, 3.45, 0.0, 0.0),
            Poly60ChorusMode::ModeIAndII => (0.98, 1.65, 3.25, 1.37, 0.72),
        };

        self.lfo_a += rate_a / self.sample_rate;
        if self.lfo_a >= 1.0 {
            self.lfo_a -= 1.0;
        }
        if rate_b > 0.0 {
            self.lfo_b += rate_b / self.sample_rate;
            if self.lfo_b >= 1.0 {
                self.lfo_b -= 1.0;
            }
        }

        let tri_a = Self::triangle(self.lfo_a);
        let tri_b = if rate_b > 0.0 {
            Self::triangle(self.lfo_b)
        } else {
            0.0
        };

        // Opposite polarity modulation across stereo MN3009 chips creates classic analog chorus width
        let mod_ms_l = center_ms + depth_ms * tri_a + depth_b_ms * tri_b;
        let mod_ms_r = center_ms - depth_ms * tri_a + depth_b_ms * (-tri_b);

        let dl = read_ring_linear(
            &self.buf_l,
            BBD_MASK,
            self.idx,
            mod_ms_l * 0.001 * self.sample_rate,
        );
        let dr = read_ring_linear(
            &self.buf_r,
            BBD_MASK,
            self.idx,
            mod_ms_r * 0.001 * self.sample_rate,
        );

        self.idx = (self.idx + 1) & BBD_MASK;

        // BBD warmth reconstruction LP
        self.bbd_lp_l = (1.0 - self.lp_coeff) * dl + self.lp_coeff * self.bbd_lp_l;
        self.bbd_lp_r = (1.0 - self.lp_coeff) * dr + self.lp_coeff * self.bbd_lp_r;

        match mode {
            Poly60ChorusMode::Off => (mono_in, mono_in),
            Poly60ChorusMode::ModeI => (
                0.68 * mono_in + 0.52 * self.bbd_lp_l,
                0.68 * mono_in + 0.52 * self.bbd_lp_r,
            ),
            Poly60ChorusMode::ModeII => (
                0.64 * mono_in + 0.58 * self.bbd_lp_l,
                0.64 * mono_in + 0.58 * self.bbd_lp_r,
            ),
            Poly60ChorusMode::ModeIAndII => (
                0.60 * mono_in + 0.62 * self.bbd_lp_l,
                0.60 * mono_in + 0.62 * self.bbd_lp_r,
            ),
        }
    }
}

#[derive(Clone)]
struct Poly60Voice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    phase: f32,
    sub_osc: PolyBlepOsc,
    env: AnalogAdsr,
    ir3109_svf: CytomicSvf,
    ota_sat: Adaa1Tanh,
    dc: SrDcBlocker,
    drift: ThermalDrift,
    cal_detune_cents: f32,
    cal_cutoff_ratio: f32,
    cal_env_scale: f32,
}

impl Poly60Voice {
    fn new(sample_rate: f32, rng: &mut DetRng) -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            phase: 0.0,
            sub_osc: PolyBlepOsc::new(),
            env: AnalogAdsr::new(),
            ir3109_svf: CytomicSvf::new(),
            ota_sat: Adaa1Tanh::new(),
            dc: SrDcBlocker::new(sample_rate, 15.0),
            drift: ThermalDrift::new(rng),
            cal_detune_cents: rng.next_bipolar() * 4.5,
            cal_cutoff_ratio: 1.0 + rng.next_bipolar() * 0.045,
            cal_env_scale: 1.0 + rng.next_bipolar() * 0.035,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.dc.set_sample_rate(sample_rate, 15.0);
    }

    fn reset(&mut self) {
        self.active = false;
        self.phase = 0.0;
        self.sub_osc.reset();
        self.env.reset();
        self.ir3109_svf.clear();
        self.ota_sat.clear();
        self.dc.clear();
        self.drift.reset();
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64, voice_idx: usize) {
        if !self.active {
            // Free-running analog-style deterministic phase offset so chords bloom in 3D
            self.phase = ((voice_idx as f32) * 0.173 + (note as f32) * 0.071).fract();
            self.sub_osc.reset();
        }
        self.active = true;
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.env.trigger();
    }

    fn note_off(&mut self) {
        self.env.release();
    }
}

/// 6-Voice Polyphonic DCO Analog Synthesizer (`SympPoly60Engine`).
#[derive(Clone)]
pub struct SympPoly60Engine {
    sample_rate: f32,
    preset: Poly60Preset,
    voices: [Poly60Voice; POLY60_VOICES],
    voice_age_counter: u64,
    rng: DetRng,
    rng_init: DetRng,
    lfo_phase: f32,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    cutoff_smoother: Smoother,
    res_smoother: Smoother,
    hpf: CytomicSvf,
    chorus: Mn3009Chorus,
    plate: Box<PlateReverb>,
    master_sat_l: Adaa1Tanh,
    master_sat_r: Adaa1Tanh,
}

impl SympPoly60Engine {
    pub fn new(sample_rate: f32, preset: Poly60Preset) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut rng = DetRng::new(0x4A55_4E4F_5836_3001);
        let voices = core::array::from_fn(|_| Poly60Voice::new(sr, &mut rng));
        let rng_init = rng.clone();
        Self {
            sample_rate: sr,
            preset,
            voices,
            voice_age_counter: 0,
            rng,
            rng_init,
            lfo_phase: 0.0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            cutoff_smoother: Smoother::new(preset.cutoff_hz, 8.0, sr),
            res_smoother: Smoother::new(preset.resonance, 8.0, sr),
            hpf: CytomicSvf::new(),
            chorus: Mn3009Chorus::new(sr),
            plate: Box::new(PlateReverb::new(sr)),
            master_sat_l: Adaa1Tanh::new(),
            master_sat_r: Adaa1Tanh::new(),
        }
    }

    pub fn set_sample_rate(&mut self, fs: f32) {
        let sr = fs.max(8000.0);
        self.sample_rate = sr;
        for v in &mut self.voices {
            v.set_sample_rate(sr);
        }
        self.cutoff_smoother.set_time_ms(8.0, sr);
        self.res_smoother.set_time_ms(8.0, sr);
        self.chorus.set_sample_rate(sr);
        self.plate.set_sample_rate(sr);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.voice_age_counter = 0;
        self.rng = self.rng_init.clone();
        self.lfo_phase = 0.0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.cutoff_smoother.reset(self.preset.cutoff_hz);
        self.res_smoother.reset(self.preset.resonance);
        self.hpf.clear();
        self.chorus.clear();
        self.plate.clear();
        self.master_sat_l.clear();
        self.master_sat_r.clear();
    }

    pub fn set_preset(&mut self, preset: Poly60Preset) {
        self.preset = preset;
        self.cutoff_smoother.set_target(preset.cutoff_hz);
        self.res_smoother.set_target(preset.resonance);
    }

    pub fn set_cutoff_hz(&mut self, hz: f32) {
        let clamped = hz.clamp(30.0, 18_000.0);
        self.preset.cutoff_hz = clamped;
        self.cutoff_smoother.set_target(clamped);
    }

    pub fn set_resonance(&mut self, q: f32) {
        let clamped = q.clamp(0.5, 14.0);
        self.preset.resonance = clamped;
        self.res_smoother.set_target(clamped);
    }

    pub fn set_chorus_mode(&mut self, mode: Poly60ChorusMode) {
        self.preset.chorus_mode = mode;
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice_age_counter += 1;
                let age = self.voice_age_counter;
                // Prefer reusing same note, then idle voice, then oldest voice
                let mut slot = 0usize;
                let mut found = false;
                for (i, v) in self.voices.iter().enumerate() {
                    if v.active && v.note == note {
                        slot = i;
                        found = true;
                        break;
                    }
                }
                if !found {
                    let mut oldest_age = u64::MAX;
                    for (i, v) in self.voices.iter().enumerate() {
                        if !v.active {
                            slot = i;
                            break;
                        }
                        if v.age < oldest_age {
                            oldest_age = v.age;
                            slot = i;
                        }
                    }
                }
                self.voices[slot].note_on(note, velocity, age, slot);
            }
            SympEventKind::NoteOff { note } => {
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.note_off();
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    71 => self.set_resonance(0.7 + v * 9.3),
                    74 => {
                        let hz = 80.0 * (14_000.0 / 80.0_f32).powf(v);
                        self.set_cutoff_hz(hz);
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

    /// Zero-allocation, sample-accurate 6-voice Poly-60 audio rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let mut ev_idx = 0usize;
        let sr = self.sample_rate;
        let hpf_fc = match self.preset.hpf_mode {
            Poly60HpfMode::Off => 0.0,
            Poly60HpfMode::Step1 => 180.0,
            Poly60HpfMode::Step2 => 340.0,
            Poly60HpfMode::Step3 => 680.0,
        };

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let base_cutoff = self.cutoff_smoother.next();
            let base_res = self.res_smoother.next();

            self.lfo_phase += self.preset.lfo_rate_hz / sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo = (self.lfo_phase * TAU).sin();
            let mod_scale = 1.0 + self.mod_wheel * 1.5;

            const POLY60_PAN_SPREAD: [f32; POLY60_VOICES] = [-0.28, 0.28, -0.18, 0.18, -0.09, 0.09];
            let mut mono_sum = 0.0_f32;
            let mut side_sum = 0.0_f32;

            for (v_idx, v) in self.voices.iter_mut().enumerate() {
                if !v.active {
                    continue;
                }
                let tol = 0.25 + 0.75 * self.preset.age_drift;
                let env_scale = 1.0 + (v.cal_env_scale - 1.0) * tol;
                let voice_adsr = [
                    self.preset.adsr[0] * env_scale,
                    self.preset.adsr[1] * env_scale,
                    self.preset.adsr[2],
                    self.preset.adsr[3] * env_scale,
                ];
                let env = v.env.next(voice_adsr, sr);
                if !v.env.is_active() {
                    v.active = false;
                    continue;
                }

                let drift = v.drift.next(sr, &mut self.rng) * tol;
                let detune_semi = (v.cal_detune_cents * tol + drift * 5.0) / 100.0;
                let midi = v.note as f32
                    + self.pitch_bend_semi
                    + detune_semi
                    + lfo * self.preset.lfo_to_pitch_semi * mod_scale;
                let freq = midi_note_to_hz(midi);
                let dt = (freq / sr).clamp(1e-6, 0.47);

                // DCO: PolyBLEP Saw + PWM Square + Sub (-1 oct) + White Noise
                let saw = blep_saw(v.phase, dt);
                let pw = (self.preset.pwm_width + lfo * self.preset.pwm_lfo_depth * 0.40)
                    .clamp(0.08, 0.92);
                let pulse = blep_pulse(v.phase, dt, pw);
                let sub = v.sub_osc.next_square(freq * 0.5, sr);
                let noise = self.rng.next_bipolar();

                v.phase += dt;
                if v.phase >= 1.0 {
                    v.phase -= 1.0;
                }

                let dco = saw * self.preset.saw_level
                    + pulse * self.preset.pulse_level
                    + sub * self.preset.sub_level
                    + noise * self.preset.noise_level;

                // Warm IR3109 OTA pre-drive with subtle even-harmonic analog warmth
                let dco_warm = dco * 0.80 + 0.06 * dco * dco;
                let pre = v.ota_sat.process(dco_warm) * 1.18;

                // Keyboard tracking relative to middle C (MIDI 60)
                let kbd_ratio = 2.0_f32.powf(((v.note as f32 - 60.0) / 12.0) * self.preset.kbd_tracking);
                let age_fc = 1.0 + (v.cal_cutoff_ratio - 1.0) * tol + drift * 0.03;
                let fc = ((base_cutoff * kbd_ratio
                    + env * self.preset.env_to_cutoff_hz * (0.45 + 0.55 * v.velocity)
                    + lfo * self.preset.lfo_to_filter_hz * mod_scale)
                    * age_fc)
                    .clamp(25.0, sr * 0.42);

                let filtered = v.ir3109_svf.process(pre, fc, base_res, SvfMode::Lp24, sr);
                let clean = v.dc.process(filtered);
                let voice_out = clean * env * (0.35 + 0.65 * v.velocity) * 0.42;
                mono_sum += voice_out;
                side_sum += voice_out * POLY60_PAN_SPREAD[v_idx];
            }

            // Master 3-step Poly-60 HPF
            let hpf_out = if hpf_fc > 0.0 {
                self.hpf.process(mono_sum, hpf_fc, 0.7071, SvfMode::Hp12, sr)
            } else {
                mono_sum
            };

            // Authentic Stereo MN3009 BBD Chorus + subtle per-voice stereo pan bloom
            let (mut l, mut r) = self.chorus.process(hpf_out, self.preset.chorus_mode);
            l += side_sum * 0.65;
            r -= side_sum * 0.65;

            // Optional Plate Reverb
            if self.preset.plate_mix > 1e-4 {
                let (pl, pr) = self.plate.process(l, r, self.preset.plate_size, self.preset.plate_damp);
                let pm = self.preset.plate_mix.clamp(0.0, 1.0);
                l = l * (1.0 - 0.30 * pm) + pl * pm;
                r = r * (1.0 - 0.30 * pm) + pr * pm;
            }

            let gain = self.preset.master_gain;
            out_l[i] = soft_limit(self.master_sat_l.process(l * gain));
            out_r[i] = soft_limit(self.master_sat_r.process(r * gain));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// 2. SympMonoDEngine — Mono/Legato 3-Osc Synth + 24 dB Nonlinear Transistor Ladder
// ============================================================================

const MONOD_DELAY_BUF: usize = 131072; // > 680 ms even at 192 kHz
const MONOD_DELAY_MASK: usize = MONOD_DELAY_BUF - 1;
const NOTE_STACK_CAP: usize = 16;

/// Oscillator waveform for `SympMonoDEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonoDWave {
    Saw,
    Triangle,
    Pulse,
}

/// Per-oscillator configuration for `SympMonoDEngine`.
#[derive(Debug, Clone, Copy)]
pub struct MonoDOscSpec {
    pub wave: MonoDWave,
    pub octave: i8,
    pub detune_cents: f32,
    pub pulse_width: f32,
    pub level: f32,
}

/// Preset specification for `SympMonoDEngine`.
#[derive(Debug, Clone, Copy)]
pub struct MonoDPreset {
    pub osc1: MonoDOscSpec,
    pub osc2: MonoDOscSpec,
    pub osc3: MonoDOscSpec,
    pub noise_level: f32,
    pub mixer_drive: f32,
    pub feedback_overload: f32,
    pub cutoff_hz: f32,
    pub resonance: f32,
    pub filter_env_amount_hz: f32,
    pub kbd_tracking: f32,
    pub filter_ads: [f32; 4],
    pub loudness_ads: [f32; 4],
    pub glide_ms: f32,
    pub legato: bool,
    pub delay_mix: f32,
    pub delay_time_ms: f32,
    pub delay_feedback: f32,
    pub reverb_mix: f32,
    pub reverb_size: f32,
    pub reverb_damp: f32,
    pub master_gain: f32,
}

impl MonoDPreset {
    /// Iconic 1971 Mono-D sub bass: fat CP3 overload + bass-preserving 24 dB transistor ladder.
    pub fn sub_bass_1971() -> Self {
        Self {
            osc1: MonoDOscSpec {
                wave: MonoDWave::Triangle,
                octave: -1,
                detune_cents: 0.0,
                pulse_width: 0.5,
                level: 0.85,
            },
            osc2: MonoDOscSpec {
                wave: MonoDWave::Saw,
                octave: 0,
                detune_cents: 6.5,
                pulse_width: 0.5,
                level: 0.72,
            },
            osc3: MonoDOscSpec {
                wave: MonoDWave::Pulse,
                octave: -1,
                detune_cents: -5.5,
                pulse_width: 0.38,
                level: 0.55,
            },
            noise_level: 0.015,
            mixer_drive: 2.1,
            feedback_overload: 0.32,
            cutoff_hz: 165.0,
            resonance: 0.42,
            filter_env_amount_hz: 2400.0,
            kbd_tracking: 0.50,
            filter_ads: [0.002, 0.22, 0.16, 0.14],
            loudness_ads: [0.002, 0.32, 0.78, 0.16],
            glide_ms: 14.0,
            legato: true,
            delay_mix: 0.08,
            delay_time_ms: 210.0,
            delay_feedback: 0.25,
            reverb_mix: 0.10,
            reverb_size: 0.45,
            reverb_damp: 0.55,
            master_gain: 0.88,
        }
    }

    /// Singing, saturated 3-oscillator Mono-D lead with legato glide & stereo delay/reverb.
    pub fn fat_lead() -> Self {
        Self {
            osc1: MonoDOscSpec {
                wave: MonoDWave::Saw,
                octave: 0,
                detune_cents: 0.0,
                pulse_width: 0.5,
                level: 0.82,
            },
            osc2: MonoDOscSpec {
                wave: MonoDWave::Saw,
                octave: 0,
                detune_cents: 11.0,
                pulse_width: 0.5,
                level: 0.76,
            },
            osc3: MonoDOscSpec {
                wave: MonoDWave::Pulse,
                octave: -1,
                detune_cents: -9.0,
                pulse_width: 0.34,
                level: 0.58,
            },
            noise_level: 0.025,
            mixer_drive: 2.6,
            feedback_overload: 0.44,
            cutoff_hz: 620.0,
            resonance: 0.64,
            filter_env_amount_hz: 4600.0,
            kbd_tracking: 0.75,
            filter_ads: [0.006, 0.34, 0.32, 0.24],
            loudness_ads: [0.005, 0.28, 0.85, 0.28],
            glide_ms: 48.0,
            legato: true,
            delay_mix: 0.26,
            delay_time_ms: 310.0,
            delay_feedback: 0.40,
            reverb_mix: 0.28,
            reverb_size: 0.70,
            reverb_damp: 0.40,
            master_gain: 0.84,
        }
    }
}

/// 24 dB/oct Nonlinear Zero-Delay-Feedback Transistor Ladder Filter.
///
/// 4 cascaded TPT 1-pole stages with per-stage thermal `tanh` saturation,
/// bass-preserving resonance compensation, and musical self-oscillation.
#[derive(Debug, Clone, Copy)]
pub struct TransistorLadder {
    s: [f32; 4],
    denormal_flip: f32,
}

impl TransistorLadder {
    pub const fn new() -> Self {
        Self {
            s: [0.0; 4],
            denormal_flip: 1e-20,
        }
    }

    pub fn clear(&mut self) {
        self.s = [0.0; 4];
        self.denormal_flip = 1e-20;
    }

    #[inline]
    fn stage_sat(x: f32) -> f32 {
        // Thermal voltage scaling (~2.0) models the bottom differential pair of the
        // transistor ladder: preserves linear headroom for resonant self-oscillation
        // while smoothly bounding high drive and oscillation amplitude.
        const VT: f32 = 2.0;
        VT * (x / VT).tanh()
    }

    /// Process one sample through the 4-pole nonlinear ZDF transistor ladder.
    /// `resonance` in `0.0..=1.0` (self-oscillation threshold ~0.88..0.92).
    #[inline]
    pub fn process(&mut self, input: f32, cutoff_hz: f32, resonance: f32, sample_rate: f32) -> f32 {
        self.denormal_flip = -self.denormal_flip;
        let fc = cutoff_hz.clamp(20.0, sample_rate * 0.42);
        let g = (PI * fc / sample_rate).tan();
        let big_g = g / (1.0 + g);
        let one_minus_g = 1.0 - big_g;
        let g2 = big_g * big_g;
        let g3 = g2 * big_g;
        let g4 = g2 * g2;

        // Resonance feedback gain (0..4.55; self-oscillation above 4.0 for res >= ~0.90)
        let r = resonance.clamp(0.0, 1.0);
        let k = r * 4.55;

        // Exact TPT zero-delay feedback state sum (states are already bounded by input pair tanh)
        let s_sum = one_minus_g
            * (g3 * self.s[0] + g2 * self.s[1] + big_g * self.s[2] + self.s[3]);

        // Tamed bass-compensated resonance (~0.70*k) applied symmetrically before differential-pair
        // saturation: preserves low-end passband within ~2 dB at high Q without +11 dB bass boom.
        let x_comp = input * (1.0 + 0.70 * k) + self.denormal_flip;
        let u = (x_comp - k * s_sum) / (1.0 + k * g4);

        // Nonlinear bottom differential pair (Q1/Q2) + 4 cascaded TPT 1-pole ladder stages
        let mut sig = Self::stage_sat(u);
        for st in &mut self.s {
            let v = (sig - *st) * big_g;
            let y = v + *st;
            *st = y + v;
            sig = y;
        }
        sig
    }
}

/// Monophonic / Legato 3-Oscillator Analog Synthesizer (`SympMonoDEngine`).
#[derive(Clone)]
pub struct SympMonoDEngine {
    sample_rate: f32,
    preset: MonoDPreset,
    note_stack: [u8; NOTE_STACK_CAP],
    note_count: usize,
    current_note: u8,
    velocity: f32,
    gate: bool,
    pitch_midi_smoother: Smoother,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    tuning: TuningTable,
    mpe_pressure: f32,
    mpe_pitch_offset: f32,
    mpe_timbre: f32,
    osc_phase: [f32; 3],
    osc_drift: [ThermalDrift; 2],
    fb_prev: f32,
    mixer_sat: Adaa1Tanh,
    ladder: TransistorLadder,
    dc: SrDcBlocker,
    filter_env: AnalogAdsr,
    loudness_env: AnalogAdsr,
    cutoff_smoother: Smoother,
    res_smoother: Smoother,
    rng: DetRng,
    rng_init: DetRng,
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    delay_idx: usize,
    plate: Box<PlateReverb>,
    master_sat_l: Adaa1Tanh,
    master_sat_r: Adaa1Tanh,
}

impl SympMonoDEngine {
    pub fn new(sample_rate: f32, preset: MonoDPreset) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut rng = DetRng::new(0x4D4F_4F47_5844_1971);
        let osc_drift = [ThermalDrift::new(&mut rng), ThermalDrift::new(&mut rng)];
        let rng_init = rng.clone();
        Self {
            sample_rate: sr,
            preset,
            note_stack: [0; NOTE_STACK_CAP],
            note_count: 0,
            current_note: 48,
            velocity: 0.8,
            gate: false,
            pitch_midi_smoother: Smoother::new(48.0, preset.glide_ms.max(0.5), sr),
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            tuning: TuningTable::default(),
            mpe_pressure: 0.0,
            mpe_pitch_offset: 0.0,
            mpe_timbre: 0.0,
            osc_phase: [0.0; 3],
            osc_drift,
            fb_prev: 0.0,
            mixer_sat: Adaa1Tanh::new(),
            ladder: TransistorLadder::new(),
            dc: SrDcBlocker::new(sr, 12.0),
            filter_env: AnalogAdsr::new(),
            loudness_env: AnalogAdsr::new(),
            cutoff_smoother: Smoother::new(preset.cutoff_hz, 8.0, sr),
            res_smoother: Smoother::new(preset.resonance, 8.0, sr),
            rng,
            rng_init,
            delay_l: vec![0.0; MONOD_DELAY_BUF],
            delay_r: vec![0.0; MONOD_DELAY_BUF],
            delay_idx: 0,
            plate: Box::new(PlateReverb::new(sr)),
            master_sat_l: Adaa1Tanh::new(),
            master_sat_r: Adaa1Tanh::new(),
        }
    }

    pub fn set_sample_rate(&mut self, fs: f32) {
        let sr = fs.max(8000.0);
        self.sample_rate = sr;
        self.pitch_midi_smoother
            .set_time_ms(self.preset.glide_ms.max(0.5), sr);
        self.cutoff_smoother.set_time_ms(8.0, sr);
        self.res_smoother.set_time_ms(8.0, sr);
        self.dc.set_sample_rate(sr, 12.0);
        self.plate.set_sample_rate(sr);
    }

    pub fn reset(&mut self) {
        self.note_count = 0;
        self.current_note = 48;
        self.velocity = 0.8;
        self.gate = false;
        self.pitch_midi_smoother.reset(48.0);
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.mpe_pressure = 0.0;
        self.mpe_pitch_offset = 0.0;
        self.mpe_timbre = 0.0;
        self.osc_phase = [0.0; 3];
        for d in &mut self.osc_drift {
            d.reset();
        }
        self.fb_prev = 0.0;
        self.mixer_sat.clear();
        self.ladder.clear();
        self.dc.clear();
        self.filter_env.reset();
        self.loudness_env.reset();
        self.cutoff_smoother.reset(self.preset.cutoff_hz);
        self.res_smoother.reset(self.preset.resonance);
        self.rng = self.rng_init.clone();
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.delay_idx = 0;
        self.plate.clear();
        self.master_sat_l.clear();
        self.master_sat_r.clear();
    }

    pub fn set_preset(&mut self, preset: MonoDPreset) {
        self.preset = preset;
        self.cutoff_smoother.set_target(preset.cutoff_hz);
        self.res_smoother.set_target(preset.resonance);
        self.pitch_midi_smoother
            .set_time_ms(preset.glide_ms.max(0.5), self.sample_rate);
    }

    pub fn set_cutoff_hz(&mut self, hz: f32) {
        let clamped = hz.clamp(25.0, 18_000.0);
        self.preset.cutoff_hz = clamped;
        self.cutoff_smoother.set_target(clamped);
    }

    pub fn set_resonance(&mut self, res: f32) {
        let clamped = res.clamp(0.0, 1.0);
        self.preset.resonance = clamped;
        self.res_smoother.set_target(clamped);
    }

    /// Install a Scala `.scl` or custom 128-note microtuning table (zero-alloc, RT-safe).
    pub fn set_tuning(&mut self, tuning: TuningTable) {
        self.tuning = tuning;
    }

    /// Read the active 128-note microtuning table.
    pub fn tuning(&self) -> &TuningTable {
        &self.tuning
    }

    fn push_note(&mut self, note: u8) {
        // Remove existing duplicate if present
        self.remove_note(note);
        if self.note_count < NOTE_STACK_CAP {
            self.note_stack[self.note_count] = note;
            self.note_count += 1;
        } else {
            self.note_stack.copy_within(1..NOTE_STACK_CAP, 0);
            self.note_stack[NOTE_STACK_CAP - 1] = note;
        }
    }

    fn remove_note(&mut self, note: u8) {
        let mut write = 0usize;
        for read in 0..self.note_count {
            if self.note_stack[read] != note {
                self.note_stack[write] = self.note_stack[read];
                write += 1;
            }
        }
        self.note_count = write;
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                let was_held = self.note_count > 0;
                self.push_note(note);
                self.current_note = note;
                self.velocity = velocity.clamp(0.05, 1.0);
                self.mpe_pressure = 0.0;
                self.mpe_pitch_offset = 0.0;
                self.mpe_timbre = 0.0;
                if !was_held && !self.loudness_env.is_active() {
                    self.pitch_midi_smoother.reset(note as f32);
                } else {
                    self.pitch_midi_smoother.set_target(note as f32);
                }
                if !was_held || !self.preset.legato {
                    self.filter_env.trigger();
                    self.loudness_env.trigger();
                }
                self.gate = true;
            }
            SympEventKind::NoteOff { note } => {
                self.remove_note(note);
                if self.note_count > 0 {
                    let prev_note = self.note_stack[self.note_count - 1];
                    self.current_note = prev_note;
                    self.pitch_midi_smoother.set_target(prev_note as f32);
                    if !self.preset.legato {
                        self.filter_env.trigger();
                        self.loudness_env.trigger();
                    }
                } else {
                    self.gate = false;
                    self.filter_env.release();
                    self.loudness_env.release();
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::PolyPressure { note, pressure } => {
                if (self.gate || self.loudness_env.is_active()) && self.current_note == note {
                    self.mpe_pressure = pressure.clamp(0.0, 1.0);
                }
            }
            SympEventKind::NotePitchOffset { note, semitones } => {
                if (self.gate || self.loudness_env.is_active()) && self.current_note == note {
                    self.mpe_pitch_offset = semitones.clamp(-48.0, 48.0);
                }
            }
            SympEventKind::NoteTimbre { note, value } => {
                if (self.gate || self.loudness_env.is_active()) && self.current_note == note {
                    self.mpe_timbre = value.clamp(-1.0, 1.0);
                }
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    71 => self.set_resonance(v),
                    74 => {
                        let hz = 40.0 * (12_000.0 / 40.0_f32).powf(v);
                        self.set_cutoff_hz(hz);
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = pressure.clamp(0.0, 1.0);
            }
            SympEventKind::ParamSet { .. } => {}
        }
    }

    #[inline]
    fn render_osc_hz(
        phase: &mut f32,
        spec: MonoDOscSpec,
        base_hz: f32,
        drift_semi: f32,
        sr: f32,
    ) -> f32 {
        let offset_semi = (spec.octave as f32) * 12.0 + spec.detune_cents * 0.01 + drift_semi;
        let freq = if offset_semi.abs() > 1e-6 {
            base_hz * 2.0_f32.powf(offset_semi / 12.0)
        } else {
            base_hz
        };
        let dt = (freq / sr).clamp(1e-6, 0.47);
        let y = match spec.wave {
            MonoDWave::Saw => blep_saw(*phase, dt),
            MonoDWave::Triangle => blamp_triangle(*phase, dt),
            MonoDWave::Pulse => blep_pulse(*phase, dt, spec.pulse_width),
        };
        *phase += dt;
        if *phase >= 1.0 {
            *phase -= 1.0;
        }
        y * spec.level
    }

    /// Zero-allocation, sample-accurate monophonic/legato Mono-D audio rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let mut ev_idx = 0usize;
        let sr = self.sample_rate;
        let d_samps_l = (self.preset.delay_time_ms * 0.001 * sr)
            .clamp(16.0, (MONOD_DELAY_BUF - 8) as f32);
        let d_samps_r = (self.preset.delay_time_ms * 0.0015 * sr)
            .clamp(16.0, (MONOD_DELAY_BUF - 8) as f32);
        let d_fb = self.preset.delay_feedback.clamp(0.0, 0.78);

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let base_cutoff = self.cutoff_smoother.next();
            let base_res = self.res_smoother.next();
            let midi_glide = self.pitch_midi_smoother.next();

            let f_env = self.filter_env.next(self.preset.filter_ads, sr);
            let a_env = self.loudness_env.next(self.preset.loudness_ads, sr);

            let mut mono = 0.0_f32;
            if self.loudness_env.is_active() || self.gate {
                let tuned_hz = self.tuning.note_to_hz_f32(midi_glide);
                let bend_semi = self.pitch_bend_semi + self.mpe_pitch_offset;
                let base_hz = if bend_semi.abs() > 1e-6 {
                    tuned_hz * 2.0_f32.powf(bend_semi / 12.0)
                } else {
                    tuned_hz
                };
                let d2_semi = self.osc_drift[0].next(sr, &mut self.rng) * 0.008;
                let d3_semi = self.osc_drift[1].next(sr, &mut self.rng) * 0.010;
                let o1 = Self::render_osc_hz(
                    &mut self.osc_phase[0],
                    self.preset.osc1,
                    base_hz,
                    0.0,
                    sr,
                );
                let o2 = Self::render_osc_hz(
                    &mut self.osc_phase[1],
                    self.preset.osc2,
                    base_hz,
                    d2_semi,
                    sr,
                );
                let o3 = Self::render_osc_hz(
                    &mut self.osc_phase[2],
                    self.preset.osc3,
                    base_hz,
                    d3_semi,
                    sr,
                );
                let noise = self.rng.next_bipolar() * self.preset.noise_level;

                // CP3-style mixer with inverting headphone-out-to-ext-in feedback overload + even-harmonic warmth + ADAA1 tanh
                let raw_mix = (o1 + o2 + o3 + noise) * 0.46
                    - self.fb_prev * self.preset.feedback_overload * 0.20;
                let warm_mix = raw_mix + 0.07 * raw_mix * raw_mix;
                let drive = self.preset.mixer_drive.clamp(0.5, 6.0);
                let driven = self.mixer_sat.process(warm_mix * drive) / drive.sqrt();

                // Keyboard tracking + Filter ADS + Mod wheel lift + MPE pressure/timbre
                let kbd_ratio = 2.0_f32
                    .powf(((midi_glide - 48.0) / 12.0) * self.preset.kbd_tracking);
                let mpe_cut_mul = if self.mpe_pressure > 1e-6 || self.mpe_timbre.abs() > 1e-6 {
                    2.0_f32.powf(self.mpe_pressure * 1.5 + self.mpe_timbre * 1.0)
                } else {
                    1.0
                };
                let fc = ((base_cutoff * kbd_ratio
                    + f_env * self.preset.filter_env_amount_hz * (0.45 + 0.55 * self.velocity)
                    + self.mod_wheel * 2200.0)
                    * mpe_cut_mul)
                    .clamp(25.0, sr * 0.42);

                let ladder_out = self.ladder.process(driven, fc, base_res, sr);
                let clean = self.dc.process(ladder_out);
                self.fb_prev = clean.clamp(-1.5, 1.5);
                mono = clean
                    * a_env
                    * (0.40 + 0.60 * self.velocity)
                    * (1.0 + self.mpe_pressure * 0.35)
                    * 0.94;
            } else {
                self.fb_prev *= 1.0 - exp_coeff(0.002, sr);
            }

            // Stereo Ping-Pong Delay
            let dl = read_ring_linear(&self.delay_l, MONOD_DELAY_MASK, self.delay_idx, d_samps_l);
            let dr = read_ring_linear(&self.delay_r, MONOD_DELAY_MASK, self.delay_idx, d_samps_r);
            self.delay_l[self.delay_idx] = mono + dr * d_fb;
            self.delay_r[self.delay_idx] = mono + dl * d_fb;
            self.delay_idx = (self.delay_idx + 1) & MONOD_DELAY_MASK;

            let d_mix = self.preset.delay_mix.clamp(0.0, 1.0);
            let mut l = mono + dl * d_mix;
            let mut r = mono + dr * d_mix;

            // Modulated Plate Reverb
            if self.preset.reverb_mix > 1e-4 {
                let (pl, pr) =
                    self.plate
                        .process(l, r, self.preset.reverb_size, self.preset.reverb_damp);
                let rm = self.preset.reverb_mix.clamp(0.0, 1.0);
                l = l * (1.0 - 0.30 * rm) + pl * rm;
                r = r * (1.0 - 0.30 * rm) + pr * rm;
            }

            let gain = self.preset.master_gain;
            out_l[i] = soft_limit(self.master_sat_l.process(l * gain));
            out_r[i] = soft_limit(self.master_sat_r.process(r * gain));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// 3. SympPoly5Engine — 8-Voice Poly Analog Synth (Vintage Warm / Bright Modern + Poly-Mod)
// ============================================================================

const POLY5_VOICES: usize = 8;
const POLY5_CHORUS_BUF: usize = 8192;
const POLY5_CHORUS_MASK: usize = POLY5_CHORUS_BUF - 1;
const POLY5_DELAY_BUF: usize = 131072;
const POLY5_DELAY_MASK: usize = POLY5_DELAY_BUF - 1;

/// Selectable Poly-5 hardware filter revision voicing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Poly5Revision {
    /// Rev 2 (`SSM2040`-class): warm soft-knee 4-pole saturation & natural low-end bass drop under high resonance.
    VintageWarm,
    /// Rev 4 (`SSI2140`-class): higher saturation headroom knee, tighter bass retention & punchier Poly-Mod response.
    BrightModern,
}

/// Oscillator waveform for `SympPoly5Engine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Poly5Wave {
    Saw,
    Pulse,
    Triangle,
}

/// Preset specification for `SympPoly5Engine`.
#[derive(Debug, Clone, Copy)]
pub struct Poly5Preset {
    pub revision: Poly5Revision,
    pub osc_a_wave: Poly5Wave,
    pub osc_a_level: f32,
    pub osc_a_pw: f32,
    pub osc_b_wave: Poly5Wave,
    pub osc_b_level: f32,
    pub osc_b_semi: f32,
    pub osc_b_detune_cents: f32,
    pub osc_b_pw: f32,
    pub osc_a_sync: bool,
    pub noise_level: f32,
    pub cutoff_hz: f32,
    pub resonance: f32,
    pub filter_env_amount_hz: f32,
    pub kbd_tracking: f32,
    // Per-voice audio-rate Poly-Mod routing
    pub poly_mod_env_to_freq_a_semi: f32,
    pub poly_mod_env_to_pw_a: f32,
    pub poly_mod_env_to_cutoff_hz: f32,
    pub poly_mod_osc_b_to_freq_a_semi: f32,
    pub poly_mod_osc_b_to_pw_a: f32,
    pub poly_mod_osc_b_to_cutoff_hz: f32,
    pub filter_adsr: [f32; 4],
    pub amp_adsr: [f32; 4],
    pub lfo_rate_hz: f32,
    pub lfo_to_pitch_semi: f32,
    pub lfo_to_cutoff_hz: f32,
    pub vintage_drift: f32,
    pub chorus_mix: f32,
    pub delay_mix: f32,
    pub plate_mix: f32,
    pub plate_size: f32,
    pub plate_damp: f32,
    pub master_gain: f32,
}

impl Poly5Preset {
    /// Cinematic Vangelis-inspired Vintage Warm brass-pad swell with lush Poly-Mod & plate reverb.
    pub fn blade_swell() -> Self {
        Self {
            revision: Poly5Revision::VintageWarm,
            osc_a_wave: Poly5Wave::Saw,
            osc_a_level: 0.76,
            osc_a_pw: 0.50,
            osc_b_wave: Poly5Wave::Saw,
            osc_b_level: 0.72,
            osc_b_semi: 0.0,
            osc_b_detune_cents: 12.0,
            osc_b_pw: 0.50,
            osc_a_sync: false,
            noise_level: 0.02,
            cutoff_hz: 440.0,
            resonance: 1.85,
            filter_env_amount_hz: 3800.0,
            kbd_tracking: 0.60,
            poly_mod_env_to_freq_a_semi: 0.04,
            poly_mod_env_to_pw_a: 0.0,
            poly_mod_env_to_cutoff_hz: 600.0,
            poly_mod_osc_b_to_freq_a_semi: 0.06,
            poly_mod_osc_b_to_pw_a: 0.0,
            poly_mod_osc_b_to_cutoff_hz: 160.0,
            filter_adsr: [0.58, 1.20, 0.55, 1.60],
            amp_adsr: [0.45, 0.95, 0.82, 1.85],
            lfo_rate_hz: 0.42,
            lfo_to_pitch_semi: 0.05,
            lfo_to_cutoff_hz: 140.0,
            vintage_drift: 0.48,
            chorus_mix: 0.34,
            delay_mix: 0.24,
            plate_mix: 0.48,
            plate_size: 0.86,
            plate_damp: 0.32,
            master_gain: 0.82,
        }
    }

    /// Punchy 80s Poly-5 Bright Modern polyphonic brass with Poly-Mod attack bite.
    pub fn poly_brass() -> Self {
        Self {
            revision: Poly5Revision::BrightModern,
            osc_a_wave: Poly5Wave::Saw,
            osc_a_level: 0.80,
            osc_a_pw: 0.45,
            osc_b_wave: Poly5Wave::Saw,
            osc_b_level: 0.74,
            osc_b_semi: 0.0,
            osc_b_detune_cents: 9.0,
            osc_b_pw: 0.50,
            osc_a_sync: false,
            noise_level: 0.015,
            cutoff_hz: 680.0,
            resonance: 2.10,
            filter_env_amount_hz: 5200.0,
            kbd_tracking: 0.70,
            poly_mod_env_to_freq_a_semi: 0.14,
            poly_mod_env_to_pw_a: 0.08,
            poly_mod_env_to_cutoff_hz: 450.0,
            poly_mod_osc_b_to_freq_a_semi: 0.0,
            poly_mod_osc_b_to_pw_a: 0.0,
            poly_mod_osc_b_to_cutoff_hz: 0.0,
            filter_adsr: [0.022, 0.34, 0.42, 0.32],
            amp_adsr: [0.014, 0.28, 0.80, 0.35],
            lfo_rate_hz: 4.8,
            lfo_to_pitch_semi: 0.03,
            lfo_to_cutoff_hz: 60.0,
            vintage_drift: 0.32,
            chorus_mix: 0.22,
            delay_mix: 0.14,
            plate_mix: 0.26,
            plate_size: 0.64,
            plate_damp: 0.42,
            master_gain: 0.84,
        }
    }
}

/// 24 dB/oct 4-Pole Zero-Delay OTA Filter with Rev 2 (`SSM2040`-class) vs
/// Rev 4 (`SSI2140`-class) hardware differentiation.
#[derive(Debug, Clone, Copy)]
struct Poly5Filter24 {
    s: [f32; 4],
    denormal_flip: f32,
}

impl Poly5Filter24 {
    const fn new() -> Self {
        Self {
            s: [0.0; 4],
            denormal_flip: 1e-20,
        }
    }

    fn clear(&mut self) {
        self.s = [0.0; 4];
        self.denormal_flip = 1e-20;
    }

    #[inline]
    fn process(
        &mut self,
        input: f32,
        cutoff_hz: f32,
        resonance_q: f32,
        revision: Poly5Revision,
        sample_rate: f32,
    ) -> f32 {
        self.denormal_flip = -self.denormal_flip;
        let fc_scale = match revision {
            Poly5Revision::VintageWarm => 0.96,
            Poly5Revision::BrightModern => 1.04,
        };
        let fc = (cutoff_hz * fc_scale).clamp(22.0, sample_rate * 0.42);
        let g = (PI * fc / sample_rate).tan();
        let big_g = g / (1.0 + g);
        let one_minus_g = 1.0 - big_g;
        let g2 = big_g * big_g;
        let g3 = g2 * big_g;
        let g4 = g2 * g2;

        // Smoothly map Q in [0.5, 14.0] to 4-pole feedback gain k in [0.0, 3.92]
        let res_norm = ((resonance_q - 0.5) / 13.5).clamp(0.0, 1.0);
        let k = 3.92 * res_norm.powf(0.55);

        let s_sum =
            one_minus_g * (g3 * self.s[0] + g2 * self.s[1] + big_g * self.s[2] + self.s[3]);

        // Rev 2 (SSM2040-class): natural passband bass drop under high resonance + warmer soft knee
        // Rev 4 (SSI2140-class): tighter bass retention + higher saturation headroom knee
        let (x_comp, vt, asym) = match revision {
            Poly5Revision::VintageWarm => (input + self.denormal_flip, 0.88_f32, 0.045_f32),
            Poly5Revision::BrightModern => (
                input * (1.0 + 0.72 * k) + self.denormal_flip,
                1.85_f32,
                0.01_f32,
            ),
        };

        let fb = match revision {
            Poly5Revision::VintageWarm => k * (1.35 * (s_sum / 1.35).tanh()),
            Poly5Revision::BrightModern => k * s_sum,
        };

        let u = (x_comp - fb) / (1.0 + k * g4);
        let inv_vt = 1.0 / vt;

        let mut sig = u;
        for state in &mut self.s {
            let shaped = sig + asym * sig * sig.clamp(-1.5, 1.5);
            let sat_in = vt * (shaped * inv_vt).tanh();
            let v = (sat_in - *state) * big_g;
            let out = v + *state;
            *state = out + v;
            sig = out;
        }
        sig
    }
}

/// Deterministic per-voice CD4051 sample-and-hold calibration spreads across voice cards
/// (balanced near zero-mean so 5-voice chords bloom organically without losing tuning center).
const CD4051_PITCH_CENTS: [f32; POLY5_VOICES] = [-4.2, 3.1, -1.8, 4.6, -2.9, 2.4, -3.5, 1.9];
const CD4051_CUTOFF_RATIO: [f32; POLY5_VOICES] =
    [0.972, 1.028, 0.986, 1.034, 0.968, 1.019, 0.981, 1.022];
const CD4051_ENV_SCALE: [f32; POLY5_VOICES] =
    [0.960, 1.045, 0.980, 1.030, 0.955, 1.025, 0.975, 1.035];
const CD4051_RES_SCALE: [f32; POLY5_VOICES] =
    [0.970, 1.030, 0.990, 1.020, 0.980, 1.010, 0.985, 1.015];

#[derive(Clone)]
struct Poly5Voice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    phase_a: f32,
    phase_b: f32,
    filter_env: AnalogAdsr,
    amp_env: AnalogAdsr,
    filter24: Poly5Filter24,
    pre_sat: Adaa1Tanh,
    post_sat: Adaa1Tanh,
    dc: SrDcBlocker,
    drift: ThermalDrift,
    // Deterministic per-voice CD4051 S&H voice-card tolerances
    cal_detune_cents: f32,
    cal_cutoff_ratio: f32,
    cal_env_scale: f32,
    cal_res_scale: f32,
    pan: f32,
}

impl Poly5Voice {
    fn new(sample_rate: f32, voice_idx: usize, rng: &mut DetRng) -> Self {
        let idx = voice_idx % POLY5_VOICES;
        let spread = ((voice_idx as f32 / (POLY5_VOICES - 1) as f32) * 2.0 - 1.0) * 0.55;
        Self {
            active: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            phase_a: 0.0,
            phase_b: 0.0,
            filter_env: AnalogAdsr::new(),
            amp_env: AnalogAdsr::new(),
            filter24: Poly5Filter24::new(),
            pre_sat: Adaa1Tanh::new(),
            post_sat: Adaa1Tanh::new(),
            dc: SrDcBlocker::new(sample_rate, 15.0),
            drift: ThermalDrift::new(rng),
            cal_detune_cents: CD4051_PITCH_CENTS[idx] + rng.next_bipolar() * 1.1,
            cal_cutoff_ratio: CD4051_CUTOFF_RATIO[idx] + rng.next_bipolar() * 0.008,
            cal_env_scale: CD4051_ENV_SCALE[idx] + rng.next_bipolar() * 0.010,
            cal_res_scale: CD4051_RES_SCALE[idx],
            pan: spread,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.dc.set_sample_rate(sample_rate, 15.0);
    }

    fn reset(&mut self) {
        self.active = false;
        self.phase_a = 0.0;
        self.phase_b = 0.0;
        self.filter_env.reset();
        self.amp_env.reset();
        self.filter24.clear();
        self.pre_sat.clear();
        self.post_sat.clear();
        self.dc.clear();
        self.drift.reset();
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64, rng: &mut DetRng) {
        if !self.active {
            // Free-running analog VCO phase feel (deterministic)
            self.phase_a = (rng.next_bipolar() * 0.5 + 0.5) * 0.99;
            self.phase_b = (rng.next_bipolar() * 0.5 + 0.5) * 0.99;
        }
        self.active = true;
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.filter_env.trigger();
        self.amp_env.trigger();
    }

    fn note_off(&mut self) {
        self.filter_env.release();
        self.amp_env.release();
    }
}

/// 8-Voice Polyphonic Analog Synthesizer (`SympPoly5Engine`).
#[derive(Clone)]
pub struct SympPoly5Engine {
    sample_rate: f32,
    preset: Poly5Preset,
    voices: [Poly5Voice; POLY5_VOICES],
    voice_age_counter: u64,
    rng: DetRng,
    rng_init: DetRng,
    lfo_phase: f32,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    cutoff_smoother: Smoother,
    res_smoother: Smoother,
    // FX rack (pre-allocated in new(), zero alloc in process())
    chorus_l: Vec<f32>,
    chorus_r: Vec<f32>,
    chorus_idx: usize,
    chorus_lfo: f32,
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    delay_idx: usize,
    plate: Box<PlateReverb>,
    master_sat_l: Adaa1Tanh,
    master_sat_r: Adaa1Tanh,
}

impl SympPoly5Engine {
    pub fn new(sample_rate: f32, preset: Poly5Preset) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut rng = DetRng::new(0x5052_4F50_4845_5435);
        let voices = core::array::from_fn(|idx| Poly5Voice::new(sr, idx, &mut rng));
        let rng_init = rng.clone();
        Self {
            sample_rate: sr,
            preset,
            voices,
            voice_age_counter: 0,
            rng,
            rng_init,
            lfo_phase: 0.0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            cutoff_smoother: Smoother::new(preset.cutoff_hz, 8.0, sr),
            res_smoother: Smoother::new(preset.resonance, 8.0, sr),
            chorus_l: vec![0.0; POLY5_CHORUS_BUF],
            chorus_r: vec![0.0; POLY5_CHORUS_BUF],
            chorus_idx: 0,
            chorus_lfo: 0.0,
            delay_l: vec![0.0; POLY5_DELAY_BUF],
            delay_r: vec![0.0; POLY5_DELAY_BUF],
            delay_idx: 0,
            plate: Box::new(PlateReverb::new(sr)),
            master_sat_l: Adaa1Tanh::new(),
            master_sat_r: Adaa1Tanh::new(),
        }
    }

    pub fn set_sample_rate(&mut self, fs: f32) {
        let sr = fs.max(8000.0);
        self.sample_rate = sr;
        for v in &mut self.voices {
            v.set_sample_rate(sr);
        }
        self.cutoff_smoother.set_time_ms(8.0, sr);
        self.res_smoother.set_time_ms(8.0, sr);
        self.plate.set_sample_rate(sr);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.voice_age_counter = 0;
        self.rng = self.rng_init.clone();
        self.lfo_phase = 0.0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.cutoff_smoother.reset(self.preset.cutoff_hz);
        self.res_smoother.reset(self.preset.resonance);
        self.chorus_l.fill(0.0);
        self.chorus_r.fill(0.0);
        self.chorus_idx = 0;
        self.chorus_lfo = 0.0;
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.delay_idx = 0;
        self.plate.clear();
        self.master_sat_l.clear();
        self.master_sat_r.clear();
    }

    pub fn set_preset(&mut self, preset: Poly5Preset) {
        self.preset = preset;
        self.cutoff_smoother.set_target(preset.cutoff_hz);
        self.res_smoother.set_target(preset.resonance);
    }

    pub fn set_cutoff_hz(&mut self, hz: f32) {
        let clamped = hz.clamp(30.0, 18_000.0);
        self.preset.cutoff_hz = clamped;
        self.cutoff_smoother.set_target(clamped);
    }

    pub fn set_resonance(&mut self, q: f32) {
        let clamped = q.clamp(0.5, 14.0);
        self.preset.resonance = clamped;
        self.res_smoother.set_target(clamped);
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice_age_counter += 1;
                let age = self.voice_age_counter;
                let mut slot = 0usize;
                let mut found = false;
                for (i, v) in self.voices.iter().enumerate() {
                    if v.active && v.note == note {
                        slot = i;
                        found = true;
                        break;
                    }
                }
                if !found {
                    let mut oldest_age = u64::MAX;
                    for (i, v) in self.voices.iter().enumerate() {
                        if !v.active {
                            slot = i;
                            break;
                        }
                        if v.age < oldest_age {
                            oldest_age = v.age;
                            slot = i;
                        }
                    }
                }
                self.voices[slot].note_on(note, velocity, age, &mut self.rng);
            }
            SympEventKind::NoteOff { note } => {
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.note_off();
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    71 => self.set_resonance(0.7 + v * 9.3),
                    74 => {
                        let hz = 70.0 * (14_000.0 / 70.0_f32).powf(v);
                        self.set_cutoff_hz(hz);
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

    #[inline]
    fn eval_wave(wave: Poly5Wave, phase: f32, dt: f32, pw: f32) -> f32 {
        match wave {
            Poly5Wave::Saw => blep_saw(phase, dt),
            Poly5Wave::Pulse => blep_pulse(phase, dt, pw),
            Poly5Wave::Triangle => blamp_triangle(phase, dt),
        }
    }

    /// Zero-allocation, sample-accurate 8-voice Poly-5 audio rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let mut ev_idx = 0usize;
        let sr = self.sample_rate;
        let d_samps_l = (0.280 * sr).min((POLY5_DELAY_BUF - 8) as f32);
        let d_samps_r = (0.420 * sr).min((POLY5_DELAY_BUF - 8) as f32);

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let base_cutoff = self.cutoff_smoother.next();
            let base_res = self.res_smoother.next();

            self.lfo_phase += self.preset.lfo_rate_hz / sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo = (self.lfo_phase * TAU).sin();
            let mod_scale = 1.0 + self.mod_wheel * 1.8;

            let mut mix_l = 0.0_f32;
            let mut mix_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let tol = 0.20 + 0.80 * self.preset.vintage_drift;
                let env_scale = 1.0 + (v.cal_env_scale - 1.0) * tol;
                let f_adsr = [
                    self.preset.filter_adsr[0] * env_scale,
                    self.preset.filter_adsr[1] * env_scale,
                    self.preset.filter_adsr[2],
                    self.preset.filter_adsr[3] * env_scale,
                ];
                let a_adsr = [
                    self.preset.amp_adsr[0] * env_scale,
                    self.preset.amp_adsr[1] * env_scale,
                    self.preset.amp_adsr[2],
                    self.preset.amp_adsr[3] * env_scale,
                ];

                let f_env = v.filter_env.next(f_adsr, sr);
                let a_env = v.amp_env.next(a_adsr, sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }

                let drift = v.drift.next(sr, &mut self.rng) * tol;
                let vintage_semi =
                    (v.cal_detune_cents * tol + drift * 7.5) * 0.01;
                let base_midi = v.note as f32
                    + self.pitch_bend_semi
                    + vintage_semi
                    + lfo * self.preset.lfo_to_pitch_semi * mod_scale;

                // 1. Evaluate Osc B first so it can drive audio-rate Poly-Mod & Hard Sync
                let midi_b =
                    base_midi + self.preset.osc_b_semi + self.preset.osc_b_detune_cents * 0.01;
                let freq_b = midi_note_to_hz(midi_b);
                let dt_b = (freq_b / sr).clamp(1e-6, 0.47);
                let osc_b = Self::eval_wave(
                    self.preset.osc_b_wave,
                    v.phase_b,
                    dt_b,
                    self.preset.osc_b_pw,
                );

                // 2. Per-voice audio-rate Poly-Mod targeting Osc A frequency & pulse width
                // Rev 4 (BrightModern) delivers tighter, punchier Poly-Mod articulation
                let poly_mod_scale = match self.preset.revision {
                    Poly5Revision::VintageWarm => 1.0,
                    Poly5Revision::BrightModern => 1.18,
                };
                let poly_freq_a_semi = (f_env * self.preset.poly_mod_env_to_freq_a_semi
                    + osc_b * self.preset.poly_mod_osc_b_to_freq_a_semi)
                    * poly_mod_scale;
                let poly_pw_a = (self.preset.osc_a_pw
                    + f_env * self.preset.poly_mod_env_to_pw_a
                    + osc_b * self.preset.poly_mod_osc_b_to_pw_a)
                    .clamp(0.06, 0.94);

                let freq_a = midi_note_to_hz(base_midi + poly_freq_a_semi);
                let dt_a = (freq_a / sr).clamp(1e-6, 0.47);

                let mut osc_a = Self::eval_wave(self.preset.osc_a_wave, v.phase_a, dt_a, poly_pw_a);
                if self.preset.osc_a_sync {
                    // Hann window across Osc B master cycle suppresses hard-sync edge aliasing
                    let sync_win = 0.5 * (1.0 - (v.phase_b * TAU).cos());
                    osc_a *= sync_win;
                }

                // Advance Osc B & Osc A phases (with subsample-aligned hard sync reset)
                v.phase_b += dt_b;
                if v.phase_b >= 1.0 {
                    v.phase_b -= 1.0;
                    if self.preset.osc_a_sync {
                        let frac = v.phase_b / dt_b.max(1e-6);
                        v.phase_a = (frac * dt_a).fract();
                    } else {
                        v.phase_a += dt_a;
                        if v.phase_a >= 1.0 {
                            v.phase_a -= 1.0;
                        }
                    }
                } else {
                    v.phase_a += dt_a;
                    if v.phase_a >= 1.0 {
                        v.phase_a -= 1.0;
                    }
                }

                let noise = self.rng.next_bipolar() * self.preset.noise_level;
                let osc_mix = osc_a * self.preset.osc_a_level
                    + osc_b * self.preset.osc_b_level
                    + noise;

                // 3. Filter Cutoff with Keyboard Tracking + Env + Audio-Rate Poly-Mod + CD4051 S&H
                let kbd_ratio =
                    2.0_f32.powf(((v.note as f32 - 60.0) / 12.0) * self.preset.kbd_tracking);
                let vintage_fc = 1.0
                    + (v.cal_cutoff_ratio - 1.0) * tol
                    + drift * 0.035;
                let fc = ((base_cutoff * kbd_ratio
                    + f_env
                        * (self.preset.filter_env_amount_hz
                            + self.preset.poly_mod_env_to_cutoff_hz * poly_mod_scale)
                        * (0.45 + 0.55 * v.velocity)
                    + osc_b * self.preset.poly_mod_osc_b_to_cutoff_hz * poly_mod_scale
                    + lfo * self.preset.lfo_to_cutoff_hz * mod_scale)
                    * vintage_fc)
                    .clamp(25.0, sr * 0.42);

                // 4. Rev 2 (SSM2040-class warm/liquid) vs Rev 4 (SSI2140-class headroom/tight bass)
                let voice_res = (base_res * (1.0 + (v.cal_res_scale - 1.0) * tol)).clamp(0.5, 14.0);
                let filtered = match self.preset.revision {
                    Poly5Revision::VintageWarm => {
                        let pre = v.pre_sat.process(osc_mix * 0.94);
                        let lp = v.filter24.process(pre, fc, voice_res, Poly5Revision::VintageWarm, sr);
                        v.post_sat.process(lp * 1.24) * 0.92
                    }
                    Poly5Revision::BrightModern => {
                        let pre = v.pre_sat.process(osc_mix * 0.66) * 1.24;
                        let lp = v.filter24.process(pre, fc, voice_res, Poly5Revision::BrightModern, sr);
                        v.post_sat.process(lp * 1.04)
                    }
                };

                let clean = v.dc.process(filtered);
                let voice_amp = clean * a_env * (0.38 + 0.62 * v.velocity) * 0.25;

                let pan = v.pan * self.preset.vintage_drift.clamp(0.15, 1.0);
                let gl = (0.5 * (1.0 - pan)).sqrt();
                let gr = (0.5 * (1.0 + pan)).sqrt();
                mix_l += voice_amp * gl;
                mix_r += voice_amp * gr;
            }

            // Stereo Chorus
            self.chorus_lfo += 0.58 / sr;
            if self.chorus_lfo >= 1.0 {
                self.chorus_lfo -= 1.0;
            }
            let c_l = (self.chorus_lfo * TAU).sin();
            let c_r = (self.chorus_lfo * TAU + 1.5708).sin();
            let c_del_l = (0.010 + 0.0032 * c_l) * sr;
            let c_del_r = (0.012 + 0.0032 * c_r) * sr;
            self.chorus_l[self.chorus_idx] = mix_l;
            self.chorus_r[self.chorus_idx] = mix_r;
            let ch_l = read_ring_linear(&self.chorus_l, POLY5_CHORUS_MASK, self.chorus_idx, c_del_l);
            let ch_r = read_ring_linear(&self.chorus_r, POLY5_CHORUS_MASK, self.chorus_idx, c_del_r);
            self.chorus_idx = (self.chorus_idx + 1) & POLY5_CHORUS_MASK;

            let cm = self.preset.chorus_mix.clamp(0.0, 1.0);
            let mut l = mix_l * (1.0 - 0.30 * cm) + ch_l * cm;
            let mut r = mix_r * (1.0 - 0.30 * cm) + ch_r * cm;

            // Stereo Ping-Pong Delay
            let dl = read_ring_linear(&self.delay_l, POLY5_DELAY_MASK, self.delay_idx, d_samps_l);
            let dr = read_ring_linear(&self.delay_r, POLY5_DELAY_MASK, self.delay_idx, d_samps_r);
            self.delay_l[self.delay_idx] = l + dr * 0.36;
            self.delay_r[self.delay_idx] = r + dl * 0.36;
            self.delay_idx = (self.delay_idx + 1) & POLY5_DELAY_MASK;

            let dm = self.preset.delay_mix.clamp(0.0, 1.0);
            l += dl * dm;
            r += dr * dm;

            // Modulated Plate Reverb
            if self.preset.plate_mix > 1e-4 {
                let (pl, pr) =
                    self.plate
                        .process(l, r, self.preset.plate_size, self.preset.plate_damp);
                let pm = self.preset.plate_mix.clamp(0.0, 1.0);
                l = l * (1.0 - 0.32 * pm) + pl * pm;
                r = r * (1.0 - 0.32 * pm) + pr * pm;
            }

            let gain = self.preset.master_gain;
            out_l[i] = soft_limit(self.master_sat_l.process(l * gain));
            out_r[i] = soft_limit(self.master_sat_r.process(r * gain));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

/// Safely parse a classic 5-voice analog `.syx` single-patch MIDI SysEx payload into a
/// [`Poly5Preset`] with zero heap allocation and strict bounds checking.
///
/// Supported framing:
/// `0xF0, <mfg_id: 0x01 | 0x7D>, <opcode: 0x01..=0x03>, <program: 0..=127>, <payload...>, 0xF7`
///
/// Supported payload encodings:
/// - **Direct 7-bit parameter dump** (24..=64 bytes, each `0..=127`)
/// - **Classic 4-bit nibble-packed dump** (64 bytes, each `0..=15`, unpacked to 32 bytes)
///
/// Never panics on malformed, truncated, or corrupted input.
pub fn parse_poly5_syx(bytes: &[u8]) -> Result<Poly5Preset, &'static str> {
    if bytes.len() < 29 {
        return Err("syx buffer too short for Poly-5 single-patch payload");
    }
    if bytes.len() > 4096 {
        return Err("syx buffer exceeds maximum supported patch size");
    }
    if bytes[0] != 0xF0 {
        return Err("syx must begin with 0xF0 status byte");
    }
    if bytes[bytes.len() - 1] != 0xF7 {
        return Err("syx must end with 0xF7 end-of-exclusive byte");
    }

    // All interior MIDI SysEx bytes must be 7-bit (< 0x80)
    let body = &bytes[1..bytes.len() - 1];
    if body.iter().any(|&b| b >= 0x80) {
        return Err("syx payload contains non-7-bit MIDI data byte");
    }

    let mfg_id = body[0];
    if mfg_id != 0x01 && mfg_id != 0x7D {
        return Err("unsupported syx manufacturer id");
    }
    let opcode = body[1];
    if !(1..=3).contains(&opcode) {
        return Err("unsupported syx program dump opcode");
    }
    // body[2] is program number (0..=127), already verified < 0x80
    let raw_payload = &body[3..];
    if raw_payload.len() < 24 {
        return Err("syx parameter payload too short (expected >= 24 bytes)");
    }

    // Unpack either 64-byte nibble-encoded payload or direct 7-bit parameter bytes onto stack
    let mut params = [0u8; 32];
    let mut max_val = 127.0_f32;
    let param_count: usize;

    if raw_payload.len() == 64 && raw_payload.iter().all(|&b| b < 0x10) {
        for (i, dst) in params.iter_mut().enumerate() {
            let lo = raw_payload[i * 2] & 0x0F;
            let hi = raw_payload[i * 2 + 1] & 0x0F;
            *dst = lo | (hi << 4);
        }
        max_val = 255.0;
        param_count = 32;
    } else if raw_payload.len() <= 64 {
        param_count = raw_payload.len().min(32);
        params[..param_count].copy_from_slice(&raw_payload[..param_count]);
    } else {
        return Err("unsupported syx parameter payload length");
    }

    let norm = |idx: usize, fallback: f32| -> f32 {
        if idx < param_count {
            (params[idx] as f32 / max_val).clamp(0.0, 1.0)
        } else {
            fallback
        }
    };
    let exp_range = |u: f32, lo: f32, hi: f32| -> f32 { lo * (hi / lo).powf(u.clamp(0.0, 1.0)) };
    let decode_wave = |u: f32| -> Poly5Wave {
        if u < 0.34 {
            Poly5Wave::Saw
        } else if u < 0.67 {
            Poly5Wave::Pulse
        } else {
            Poly5Wave::Triangle
        }
    };

    let osc_a_wave = decode_wave(norm(0, 0.0));
    let osc_a_pw = 0.08 + norm(1, 0.5) * 0.84;
    let osc_a_level = norm(2, 0.78);
    let osc_b_wave = decode_wave(norm(3, 0.0));
    let osc_b_semi = ((norm(4, 0.5) * 48.0) - 24.0).round().clamp(-24.0, 24.0);
    let osc_b_detune_cents = ((norm(5, 0.5) * 100.0) - 50.0).clamp(-50.0, 50.0);
    let osc_b_pw = 0.08 + norm(6, 0.5) * 0.84;
    let osc_b_level = norm(7, 0.72);
    let noise_level = norm(8, 0.02) * 0.45;
    let osc_a_sync = norm(9, 0.0) >= 0.5;

    let cutoff_hz = exp_range(norm(10, 0.45), 40.0, 16_000.0);
    let resonance = 0.5 + norm(11, 0.12) * 13.0;
    let filter_env_amount_hz = norm(12, 0.42) * 9500.0;
    let kbd_tracking = norm(13, 0.60);

    let filter_adsr = [
        exp_range(norm(14, 0.15), 0.002, 3.5),
        exp_range(norm(15, 0.45), 0.005, 4.0),
        norm(16, 0.45),
        exp_range(norm(17, 0.40), 0.005, 4.5),
    ];
    let amp_adsr = [
        exp_range(norm(18, 0.12), 0.002, 3.5),
        exp_range(norm(19, 0.42), 0.005, 4.0),
        norm(20, 0.75),
        exp_range(norm(21, 0.42), 0.005, 4.5),
    ];

    let pm_env = (norm(22, 0.5) * 2.0 - 1.0).clamp(-1.0, 1.0);
    let pm_oscb = (norm(23, 0.5) * 2.0 - 1.0).clamp(-1.0, 1.0);
    let pm_dest_bits = if param_count > 29 { params[29] } else { 0x05 };
    let dst_freq = (pm_dest_bits & 0x01) != 0;
    let dst_pw = (pm_dest_bits & 0x02) != 0;
    let dst_cut = (pm_dest_bits & 0x04) != 0;

    let lfo_rate_hz = exp_range(norm(24, 0.35), 0.10, 20.0);
    let lfo_to_pitch_semi = norm(25, 0.02) * 2.0;
    let lfo_to_cutoff_hz = norm(26, 0.05) * 1800.0;
    let vintage_drift = norm(27, 0.38);
    let revision = if norm(28, 0.0) < 0.5 {
        Poly5Revision::VintageWarm
    } else {
        Poly5Revision::BrightModern
    };
    let chorus_mix = norm(30, 0.25) * 0.85;
    let plate_mix = norm(31, 0.30) * 0.85;

    Ok(Poly5Preset {
        revision,
        osc_a_wave,
        osc_a_level,
        osc_a_pw,
        osc_b_wave,
        osc_b_level,
        osc_b_semi,
        osc_b_detune_cents,
        osc_b_pw,
        osc_a_sync,
        noise_level,
        cutoff_hz,
        resonance,
        filter_env_amount_hz,
        kbd_tracking,
        poly_mod_env_to_freq_a_semi: if dst_freq { pm_env * 12.0 } else { 0.0 },
        poly_mod_env_to_pw_a: if dst_pw { pm_env * 0.35 } else { 0.0 },
        poly_mod_env_to_cutoff_hz: if dst_cut { pm_env * 3200.0 } else { 0.0 },
        poly_mod_osc_b_to_freq_a_semi: if dst_freq { pm_oscb * 6.0 } else { 0.0 },
        poly_mod_osc_b_to_pw_a: if dst_pw { pm_oscb * 0.35 } else { 0.0 },
        poly_mod_osc_b_to_cutoff_hz: if dst_cut { pm_oscb * 1600.0 } else { 0.0 },
        filter_adsr,
        amp_adsr,
        lfo_rate_hz,
        lfo_to_pitch_semi,
        lfo_to_cutoff_hz,
        vintage_drift,
        chorus_mix,
        delay_mix: 0.16,
        plate_mix,
        plate_size: 0.68,
        plate_damp: 0.38,
        master_gain: 0.84,
    })
}

// ============================================================================
// Rich Factory Preset Banks & SympInstrument Control Surfaces
// ============================================================================

impl Poly60Preset {
    pub fn dreamy_strings() -> Self {
        let mut p = Self::warm_brass_pad();
        p.saw_level = 0.85; p.pulse_level = 0.45; p.sub_level = 0.25;
        p.cutoff_hz = 1250.0; p.resonance = 1.2; p.env_to_cutoff_hz = 1800.0;
        p.adsr = [0.55, 0.90, 0.85, 1.35]; p.chorus_mode = Poly60ChorusMode::ModeIAndII;
        p.plate_mix = 0.44; p
    }
    pub fn sub_bass_pulse() -> Self {
        let mut p = Self::synthwave_pluck();
        p.saw_level = 0.45; p.pulse_level = 0.72; p.sub_level = 0.88;
        p.hpf_mode = Poly60HpfMode::Off; p.cutoff_hz = 240.0; p.resonance = 2.8;
        p.env_to_cutoff_hz = 2600.0; p.adsr = [0.002, 0.22, 0.45, 0.16];
        p.chorus_mode = Poly60ChorusMode::Off; p.plate_mix = 0.08; p
    }
    pub fn neon_arp() -> Self {
        let mut p = Self::synthwave_pluck();
        p.saw_level = 0.82; p.pulse_level = 0.65; p.pwm_width = 0.35;
        p.cutoff_hz = 720.0; p.resonance = 3.2; p.env_to_cutoff_hz = 6200.0;
        p.adsr = [0.002, 0.14, 0.08, 0.18]; p.chorus_mode = Poly60ChorusMode::ModeII;
        p.plate_mix = 0.28; p
    }
    pub fn velvet_keys() -> Self {
        let mut p = Self::warm_brass_pad();
        p.saw_level = 0.35; p.pulse_level = 0.82; p.sub_level = 0.30;
        p.pwm_width = 0.48; p.pwm_lfo_depth = 0.18; p.cutoff_hz = 980.0;
        p.resonance = 1.1; p.env_to_cutoff_hz = 2400.0;
        p.adsr = [0.006, 0.55, 0.38, 0.48]; p.chorus_mode = Poly60ChorusMode::ModeI; p
    }
    pub fn analog_organ() -> Self {
        let mut p = Self::warm_brass_pad();
        p.saw_level = 0.20; p.pulse_level = 0.90; p.sub_level = 0.75;
        p.pwm_width = 0.50; p.pwm_lfo_depth = 0.05; p.cutoff_hz = 2800.0;
        p.resonance = 0.9; p.env_to_cutoff_hz = 400.0;
        p.adsr = [0.005, 0.10, 0.92, 0.14]; p.chorus_mode = Poly60ChorusMode::ModeII; p
    }
    pub fn laser_lead() -> Self {
        let mut p = Self::synthwave_pluck();
        p.saw_level = 0.92; p.pulse_level = 0.48; p.sub_level = 0.20;
        p.hpf_mode = Poly60HpfMode::Step2; p.cutoff_hz = 1100.0; p.resonance = 5.2;
        p.env_to_cutoff_hz = 6800.0; p.adsr = [0.004, 0.26, 0.72, 0.30];
        p.chorus_mode = Poly60ChorusMode::ModeI; p
    }
    pub fn midnight_pad() -> Self {
        let mut p = Self::warm_brass_pad();
        p.saw_level = 0.60; p.pulse_level = 0.75; p.sub_level = 0.50;
        p.cutoff_hz = 380.0; p.resonance = 1.8; p.env_to_cutoff_hz = 1600.0;
        p.adsr = [0.85, 1.10, 0.80, 1.65]; p.chorus_mode = Poly60ChorusMode::ModeIAndII;
        p.plate_mix = 0.50; p
    }
    pub fn retro_stab() -> Self {
        let mut p = Self::synthwave_pluck();
        p.saw_level = 0.88; p.pulse_level = 0.78; p.sub_level = 0.55;
        p.cutoff_hz = 480.0; p.resonance = 2.6; p.env_to_cutoff_hz = 7400.0;
        p.adsr = [0.002, 0.18, 0.15, 0.20]; p.chorus_mode = Poly60ChorusMode::ModeIAndII; p
    }
}

const POLY60_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Saw Level", "Osc", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(1, "Pulse Level", "Osc", 0.0, 1.0, 0.56, "", false),
    ParamSpec::new(2, "Sub Level", "Osc", 0.0, 1.0, 0.44, "", false),
    ParamSpec::new(3, "Pulse Width", "Osc", 0.1, 0.9, 0.58, "", false),
    ParamSpec::new(4, "PWM Depth", "Osc", 0.0, 0.45, 0.16, "", false),
    ParamSpec::new(5, "HPF Mode", "Filter", 0.0, 3.0, 1.0, "", true),
    ParamSpec::new(6, "Cutoff", "Filter", 30.0, 18000.0, 520.0, "Hz", false),
    ParamSpec::new(7, "Resonance", "Filter", 0.5, 14.0, 2.35, "Q", false),
    ParamSpec::new(8, "Env Amt", "Filter", 0.0, 10000.0, 5400.0, "Hz", false),
    ParamSpec::new(9, "Chorus Mode", "FX", 0.0, 3.0, 1.0, "", true),
    ParamSpec::new(10, "Attack", "Env", 0.001, 4.0, 0.003, "s", false),
    ParamSpec::new(11, "Decay", "Env", 0.002, 4.0, 0.24, "s", false),
    ParamSpec::new(12, "Sustain", "Env", 0.0, 1.0, 0.20, "", false),
    ParamSpec::new(13, "Release", "Env", 0.004, 5.0, 0.28, "s", false),
    ParamSpec::new(14, "Master", "Out", 0.0, 1.0, 0.85, "", false),
];

const POLY60_PRESETS: &[(&str, &str)] = &[
    ("Synthwave Pluck", "Pluck"),
    ("Warm Brass Pad", "Pad"),
    ("Dreamy Strings", "Strings"),
    ("Sub Bass Pulse", "Bass"),
    ("Neon Arp", "Arp"),
    ("Velvet Keys", "Keys"),
    ("Analog Organ", "Organ"),
    ("Laser Lead", "Lead"),
    ("Midnight Pad", "Pad"),
    ("Retro Stab", "Brass"),
];

impl SympInstrument for SympPoly60Engine {
    fn instrument_id(&self) -> &'static str { "org.symp.poly60" }
    fn display_name(&self) -> &'static str { "SYMP Poly-60" }
    fn category(&self) -> &'static str { "Synth" }
    fn param_specs(&self) -> &'static [ParamSpec] { POLY60_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.saw_level,
            1 => self.preset.pulse_level,
            2 => self.preset.sub_level,
            3 => self.preset.pwm_width,
            4 => self.preset.pwm_lfo_depth,
            5 => match self.preset.hpf_mode {
                Poly60HpfMode::Off => 0.0,
                Poly60HpfMode::Step1 => 1.0,
                Poly60HpfMode::Step2 => 2.0,
                Poly60HpfMode::Step3 => 3.0,
            },
            6 => self.preset.cutoff_hz,
            7 => self.preset.resonance,
            8 => self.preset.env_to_cutoff_hz,
            9 => match self.preset.chorus_mode {
                Poly60ChorusMode::Off => 0.0,
                Poly60ChorusMode::ModeI => 1.0,
                Poly60ChorusMode::ModeII => 2.0,
                Poly60ChorusMode::ModeIAndII => 3.0,
            },
            10 => self.preset.adsr[0],
            11 => self.preset.adsr[1],
            12 => self.preset.adsr[2],
            13 => self.preset.adsr[3],
            14 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = POLY60_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.saw_level = v,
            1 => self.preset.pulse_level = v,
            2 => self.preset.sub_level = v,
            3 => self.preset.pwm_width = v,
            4 => self.preset.pwm_lfo_depth = v,
            5 => self.preset.hpf_mode = match v as u32 {
                0 => Poly60HpfMode::Off,
                1 => Poly60HpfMode::Step1,
                2 => Poly60HpfMode::Step2,
                _ => Poly60HpfMode::Step3,
            },
            6 => self.set_cutoff_hz(v),
            7 => self.set_resonance(v),
            8 => self.preset.env_to_cutoff_hz = v,
            9 => self.set_chorus_mode(match v as u32 {
                0 => Poly60ChorusMode::Off,
                1 => Poly60ChorusMode::ModeI,
                2 => Poly60ChorusMode::ModeII,
                _ => Poly60ChorusMode::ModeIAndII,
            }),
            10 => self.preset.adsr[0] = v,
            11 => self.preset.adsr[1] = v,
            12 => self.preset.adsr[2] = v,
            13 => self.preset.adsr[3] = v,
            14 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize { POLY60_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(POLY60_PRESETS.len() - 1);
        let (name, category) = POLY60_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(POLY60_PRESETS.len() - 1) {
            0 => Poly60Preset::synthwave_pluck(),
            1 => Poly60Preset::warm_brass_pad(),
            2 => Poly60Preset::dreamy_strings(),
            3 => Poly60Preset::sub_bass_pulse(),
            4 => Poly60Preset::neon_arp(),
            5 => Poly60Preset::velvet_keys(),
            6 => Poly60Preset::analog_organ(),
            7 => Poly60Preset::laser_lead(),
            8 => Poly60Preset::midnight_pad(),
            _ => Poly60Preset::retro_stab(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympPoly60Engine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympPoly60Engine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympPoly60Engine::process(self, events, out_l, out_r);
    }
}

impl MonoDPreset {
    pub fn funk_bass() -> Self {
        let mut p = Self::sub_bass_1971();
        p.osc1.wave = MonoDWave::Saw; p.osc2.wave = MonoDWave::Pulse;
        p.cutoff_hz = 220.0; p.resonance = 0.62; p.filter_env_amount_hz = 4200.0;
        p.filter_ads = [0.002, 0.16, 0.12, 0.10]; p.glide_ms = 6.0; p
    }
    pub fn acid_squelch() -> Self {
        let mut p = Self::sub_bass_1971();
        p.osc1.wave = MonoDWave::Saw; p.osc2.level = 0.20; p.osc3.level = 0.0;
        p.mixer_drive = 3.2; p.cutoff_hz = 260.0; p.resonance = 0.86;
        p.filter_env_amount_hz = 5200.0; p.filter_ads = [0.001, 0.18, 0.08, 0.12]; p
    }
    pub fn silky_solo() -> Self {
        let mut p = Self::fat_lead();
        p.osc1.wave = MonoDWave::Triangle; p.osc2.wave = MonoDWave::Saw;
        p.cutoff_hz = 950.0; p.resonance = 0.35; p.glide_ms = 65.0;
        p.reverb_mix = 0.32; p
    }
    pub fn prog_square_lead() -> Self {
        let mut p = Self::fat_lead();
        p.osc1.wave = MonoDWave::Pulse; p.osc1.pulse_width = 0.50;
        p.osc2.wave = MonoDWave::Pulse; p.osc2.octave = 1; p.osc2.detune_cents = 8.0;
        p.cutoff_hz = 1100.0; p.resonance = 0.48; p.glide_ms = 35.0; p
    }
    pub fn deep_sub_boom() -> Self {
        let mut p = Self::sub_bass_1971();
        p.osc1.wave = MonoDWave::Triangle; p.osc1.level = 1.0;
        p.osc2.level = 0.25; p.osc3.level = 0.40;
        p.cutoff_hz = 120.0; p.resonance = 0.25; p.filter_env_amount_hz = 900.0; p
    }
    pub fn overdrive_growl() -> Self {
        let mut p = Self::fat_lead();
        p.mixer_drive = 4.2; p.feedback_overload = 0.65;
        p.cutoff_hz = 420.0; p.resonance = 0.72; p.filter_env_amount_hz = 3800.0; p
    }
    pub fn percussive_zap() -> Self {
        let mut p = Self::sub_bass_1971();
        p.cutoff_hz = 180.0; p.resonance = 0.78; p.filter_env_amount_hz = 7200.0;
        p.filter_ads = [0.001, 0.09, 0.0, 0.08]; p.loudness_ads = [0.001, 0.14, 0.0, 0.10]; p
    }
    pub fn brassy_fifth() -> Self {
        let mut p = Self::fat_lead();
        p.osc2.detune_cents = 0.0; p.osc3.wave = MonoDWave::Saw; p.osc3.octave = 0;
        p.cutoff_hz = 540.0; p.resonance = 0.40; p.filter_env_amount_hz = 3600.0;
        p.filter_ads = [0.03, 0.40, 0.50, 0.28]; p
    }
}

const MONOD_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Osc 1 Level", "Osc", 0.0, 1.0, 0.85, "", false),
    ParamSpec::new(1, "Osc 2 Level", "Osc", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(2, "Osc 3 Level", "Osc", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(3, "Detune", "Osc", 0.0, 50.0, 6.5, "ct", false),
    ParamSpec::new(4, "Glide", "Pitch", 0.5, 500.0, 14.0, "ms", false),
    ParamSpec::new(5, "Ladder Cutoff", "Filter", 25.0, 18000.0, 165.0, "Hz", false),
    ParamSpec::new(6, "Resonance", "Filter", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(7, "Drive", "Mixer", 0.5, 5.0, 2.1, "x", false),
    ParamSpec::new(8, "Filter Env", "Filter", 0.0, 10000.0, 2400.0, "Hz", false),
    ParamSpec::new(9, "Attack", "Env", 0.001, 4.0, 0.002, "s", false),
    ParamSpec::new(10, "Decay", "Env", 0.002, 4.0, 0.32, "s", false),
    ParamSpec::new(11, "Sustain", "Env", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(12, "Release", "Env", 0.004, 5.0, 0.16, "s", false),
    ParamSpec::new(13, "Reverb", "FX", 0.0, 1.0, 0.10, "", false),
    ParamSpec::new(14, "Master", "Out", 0.0, 1.0, 0.88, "", false),
];

const MONOD_PRESETS: &[(&str, &str)] = &[
    ("Sub Bass 1971", "Bass"),
    ("Fat Lead", "Lead"),
    ("Funk Bass", "Bass"),
    ("Acid Squelch", "Bass"),
    ("Silky Solo", "Lead"),
    ("Prog Square Lead", "Lead"),
    ("Deep Sub Boom", "Bass"),
    ("Overdrive Growl", "Lead"),
    ("Percussive Zap", "FX"),
    ("Brassy Fifth", "Brass"),
];

impl SympInstrument for SympMonoDEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.monod" }
    fn display_name(&self) -> &'static str { "SYMP Mono-D" }
    fn category(&self) -> &'static str { "Synth" }
    fn param_specs(&self) -> &'static [ParamSpec] { MONOD_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.osc1.level,
            1 => self.preset.osc2.level,
            2 => self.preset.osc3.level,
            3 => self.preset.osc2.detune_cents,
            4 => self.preset.glide_ms,
            5 => self.preset.cutoff_hz,
            6 => self.preset.resonance,
            7 => self.preset.mixer_drive,
            8 => self.preset.filter_env_amount_hz,
            9 => self.preset.loudness_ads[0],
            10 => self.preset.loudness_ads[1],
            11 => self.preset.loudness_ads[2],
            12 => self.preset.loudness_ads[3],
            13 => self.preset.reverb_mix,
            14 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = MONOD_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.osc1.level = v,
            1 => self.preset.osc2.level = v,
            2 => self.preset.osc3.level = v,
            3 => self.preset.osc2.detune_cents = v,
            4 => {
                self.preset.glide_ms = v;
                self.pitch_midi_smoother.set_time_ms(v.max(0.5), self.sample_rate);
            }
            5 => self.set_cutoff_hz(v),
            6 => self.set_resonance(v),
            7 => self.preset.mixer_drive = v,
            8 => self.preset.filter_env_amount_hz = v,
            9 => self.preset.loudness_ads[0] = v,
            10 => self.preset.loudness_ads[1] = v,
            11 => self.preset.loudness_ads[2] = v,
            12 => self.preset.loudness_ads[3] = v,
            13 => self.preset.reverb_mix = v,
            14 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize { MONOD_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(MONOD_PRESETS.len() - 1);
        let (name, category) = MONOD_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(MONOD_PRESETS.len() - 1) {
            0 => MonoDPreset::sub_bass_1971(),
            1 => MonoDPreset::fat_lead(),
            2 => MonoDPreset::funk_bass(),
            3 => MonoDPreset::acid_squelch(),
            4 => MonoDPreset::silky_solo(),
            5 => MonoDPreset::prog_square_lead(),
            6 => MonoDPreset::deep_sub_boom(),
            7 => MonoDPreset::overdrive_growl(),
            8 => MonoDPreset::percussive_zap(),
            _ => MonoDPreset::brassy_fifth(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympMonoDEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympMonoDEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympMonoDEngine::process(self, events, out_l, out_r);
    }
}

impl Poly5Preset {
    pub fn sync_lead() -> Self {
        let mut p = Self::poly_brass();
        p.revision = Poly5Revision::BrightModern;
        p.osc_a_sync = true; p.osc_b_semi = 7.0;
        p.poly_mod_env_to_freq_a_semi = 12.0; p.poly_mod_osc_b_to_freq_a_semi = 2.0;
        p.cutoff_hz = 1800.0; p.resonance = 2.4; p.amp_adsr = [0.005, 0.25, 0.80, 0.30]; p
    }
    pub fn warm_vintage_pad() -> Self {
        let mut p = Self::blade_swell();
        p.revision = Poly5Revision::VintageWarm;
        p.osc_a_wave = Poly5Wave::Triangle; p.osc_b_wave = Poly5Wave::Saw;
        p.cutoff_hz = 520.0; p.resonance = 1.4; p.vintage_drift = 0.65;
        p.plate_mix = 0.52; p
    }
    pub fn polymod_bells() -> Self {
        let mut p = Self::poly_brass();
        p.osc_a_wave = Poly5Wave::Triangle; p.osc_b_wave = Poly5Wave::Triangle;
        p.osc_b_semi = 19.0; p.poly_mod_osc_b_to_freq_a_semi = 5.5;
        p.cutoff_hz = 2600.0; p.resonance = 1.2; p.amp_adsr = [0.002, 0.65, 0.12, 0.85];
        p.delay_mix = 0.30; p.plate_mix = 0.40; p
    }
    pub fn analog_strings() -> Self {
        let mut p = Self::blade_swell();
        p.osc_b_detune_cents = 16.0; p.cutoff_hz = 960.0; p.resonance = 1.3;
        p.amp_adsr = [0.35, 0.80, 0.84, 1.15]; p.chorus_mix = 0.44; p
    }
    pub fn punchy_poly_keys() -> Self {
        let mut p = Self::poly_brass();
        p.osc_a_wave = Poly5Wave::Pulse; p.osc_a_pw = 0.32; p.osc_b_wave = Poly5Wave::Saw;
        p.cutoff_hz = 620.0; p.resonance = 2.0; p.filter_env_amount_hz = 4800.0;
        p.amp_adsr = [0.004, 0.36, 0.25, 0.32]; p
    }
    pub fn dark_cinema_bass() -> Self {
        let mut p = Self::poly_brass();
        p.revision = Poly5Revision::VintageWarm;
        p.osc_b_semi = -12.0; p.cutoff_hz = 240.0; p.resonance = 2.6;
        p.filter_env_amount_hz = 2200.0; p.amp_adsr = [0.004, 0.28, 0.68, 0.22];
        p.chorus_mix = 0.12; p.plate_mix = 0.14; p
    }
    pub fn glass_harp() -> Self {
        let mut p = Self::poly_brass();
        p.osc_a_wave = Poly5Wave::Pulse; p.osc_a_pw = 0.18; p.osc_b_semi = 12.0;
        p.cutoff_hz = 1200.0; p.resonance = 1.8; p.filter_env_amount_hz = 5600.0;
        p.amp_adsr = [0.002, 0.22, 0.04, 0.42]; p.delay_mix = 0.32; p
    }
    pub fn resonant_sweep() -> Self {
        let mut p = Self::blade_swell();
        p.revision = Poly5Revision::BrightModern;
        p.cutoff_hz = 320.0; p.resonance = 6.2; p.filter_env_amount_hz = 6200.0;
        p.filter_adsr = [0.42, 0.90, 0.35, 0.85]; p
    }
}

const POLY5_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Revision", "Voice", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(1, "Osc B Mix", "Osc", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(2, "Detune", "Osc", 0.0, 50.0, 12.0, "ct", false),
    ParamSpec::new(3, "Sync", "Osc", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(4, "Poly-Mod Amt", "Mod", 0.0, 12.0, 0.06, "st", false),
    ParamSpec::new(5, "Cutoff", "Filter", 30.0, 18000.0, 440.0, "Hz", false),
    ParamSpec::new(6, "Resonance", "Filter", 0.5, 14.0, 1.85, "Q", false),
    ParamSpec::new(7, "Filter Env", "Filter", 0.0, 10000.0, 3800.0, "Hz", false),
    ParamSpec::new(8, "Attack", "Env", 0.001, 4.0, 0.45, "s", false),
    ParamSpec::new(9, "Decay", "Env", 0.002, 4.0, 0.95, "s", false),
    ParamSpec::new(10, "Sustain", "Env", 0.0, 1.0, 0.82, "", false),
    ParamSpec::new(11, "Release", "Env", 0.004, 5.0, 1.85, "s", false),
    ParamSpec::new(12, "Chorus", "FX", 0.0, 1.0, 0.34, "", false),
    ParamSpec::new(13, "Reverb", "FX", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(14, "Master", "Out", 0.0, 1.0, 0.82, "", false),
];

const POLY5_PRESETS: &[(&str, &str)] = &[
    ("Blade Swell", "Pad"),
    ("Poly Brass", "Brass"),
    ("Sync Lead", "Lead"),
    ("Warm Vintage Pad", "Pad"),
    ("Poly-Mod Bells", "Keys"),
    ("Analog Strings", "Strings"),
    ("Punchy Poly Keys", "Keys"),
    ("Dark Cinema Bass", "Bass"),
    ("Glass Harp", "Pluck"),
    ("Resonant Sweep", "Pad"),
];

impl SympInstrument for SympPoly5Engine {
    fn instrument_id(&self) -> &'static str { "org.symp.poly5" }
    fn display_name(&self) -> &'static str { "SYMP Poly-5" }
    fn category(&self) -> &'static str { "Synth" }
    fn param_specs(&self) -> &'static [ParamSpec] { POLY5_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => match self.preset.revision {
                Poly5Revision::VintageWarm => 0.0,
                Poly5Revision::BrightModern => 1.0,
            },
            1 => self.preset.osc_b_level,
            2 => self.preset.osc_b_detune_cents,
            3 => if self.preset.osc_a_sync { 1.0 } else { 0.0 },
            4 => self.preset.poly_mod_osc_b_to_freq_a_semi,
            5 => self.preset.cutoff_hz,
            6 => self.preset.resonance,
            7 => self.preset.filter_env_amount_hz,
            8 => self.preset.amp_adsr[0],
            9 => self.preset.amp_adsr[1],
            10 => self.preset.amp_adsr[2],
            11 => self.preset.amp_adsr[3],
            12 => self.preset.chorus_mix,
            13 => self.preset.plate_mix,
            14 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = POLY5_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.revision = if v < 0.5 {
                Poly5Revision::VintageWarm
            } else {
                Poly5Revision::BrightModern
            },
            1 => self.preset.osc_b_level = v,
            2 => self.preset.osc_b_detune_cents = v,
            3 => self.preset.osc_a_sync = v >= 0.5,
            4 => self.preset.poly_mod_osc_b_to_freq_a_semi = v,
            5 => self.set_cutoff_hz(v),
            6 => self.set_resonance(v),
            7 => self.preset.filter_env_amount_hz = v,
            8 => self.preset.amp_adsr[0] = v,
            9 => self.preset.amp_adsr[1] = v,
            10 => self.preset.amp_adsr[2] = v,
            11 => self.preset.amp_adsr[3] = v,
            12 => self.preset.chorus_mix = v,
            13 => self.preset.plate_mix = v,
            14 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize { POLY5_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(POLY5_PRESETS.len() - 1);
        let (name, category) = POLY5_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(POLY5_PRESETS.len() - 1) {
            0 => Poly5Preset::blade_swell(),
            1 => Poly5Preset::poly_brass(),
            2 => Poly5Preset::sync_lead(),
            3 => Poly5Preset::warm_vintage_pad(),
            4 => Poly5Preset::polymod_bells(),
            5 => Poly5Preset::analog_strings(),
            6 => Poly5Preset::punchy_poly_keys(),
            7 => Poly5Preset::dark_cinema_bass(),
            8 => Poly5Preset::glass_harp(),
            _ => Poly5Preset::resonant_sweep(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympPoly5Engine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympPoly5Engine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympPoly5Engine::process(self, events, out_l, out_r);
    }
}

// ============================================================================
// Unit Tests (Compilation, Peak/NaN Safety, Prime-Block & Sample-Rate Invariance)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_clean_stereo(l: &[f32], r: &[f32], min_rms: f32) {
        let mut peak = 0.0_f32;
        let mut sum_sq = 0.0_f64;
        for (&a, &b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "NaN/Inf detected");
            peak = peak.max(a.abs()).max(b.abs());
            sum_sq += (a as f64) * (a as f64) + (b as f64) * (b as f64);
        }
        assert!(peak <= 1.0, "Peak exceeded 1.0: {}", peak);
        let rms = (sum_sq / (2.0 * l.len() as f64)).sqrt() as f32;
        assert!(rms >= min_rms, "RMS too low ({rms} < {min_rms})");
    }

    #[test]
    fn poly60_presets_and_sr_invariance() {
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 } },
            SympEvent { sample_offset: 64, kind: SympEventKind::NoteOn { note: 64, velocity: 0.85 } },
            SympEvent { sample_offset: 128, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
            SympEvent { sample_offset: 6000, kind: SympEventKind::NoteOff { note: 60 } },
        ];
        for preset in [Poly60Preset::synthwave_pluck(), Poly60Preset::warm_brass_pad()] {
            let mut eng = SympPoly60Engine::new(48_000.0, preset);
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            eng.process(&evs, &mut l, &mut r);
            assert_clean_stereo(&l, &r, 0.01);

            eng.set_sample_rate(96_000.0);
            eng.process(&[], &mut l, &mut r);
            assert_clean_stereo(&l, &r, 0.0);
            eng.reset();
        }
    }

    #[test]
    fn monod_presets_and_ladder_self_osc() {
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 36, velocity: 0.95 } },
            SympEvent { sample_offset: 1200, kind: SympEventKind::NoteOn { note: 43, velocity: 0.9 } },
            SympEvent { sample_offset: 3600, kind: SympEventKind::NoteOff { note: 43 } },
            SympEvent { sample_offset: 5400, kind: SympEventKind::NoteOff { note: 36 } },
        ];
        for preset in [MonoDPreset::sub_bass_1971(), MonoDPreset::fat_lead()] {
            let mut eng = SympMonoDEngine::new(48_000.0, preset);
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            eng.process(&evs, &mut l, &mut r);
            assert_clean_stereo(&l, &r, 0.02);

            eng.set_resonance(0.99);
            eng.set_sample_rate(192_000.0);
            eng.process(&[], &mut l, &mut r);
            assert_clean_stereo(&l, &r, 0.0);
            eng.reset();
        }
    }

    #[test]
    fn poly5_presets_and_polymod_sync() {
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 57, velocity: 0.88 } },
            SympEvent { sample_offset: 48, kind: SympEventKind::NoteOn { note: 64, velocity: 0.84 } },
            SympEvent { sample_offset: 96, kind: SympEventKind::NoteOn { note: 69, velocity: 0.84 } },
            SympEvent { sample_offset: 5000, kind: SympEventKind::NoteOff { note: 57 } },
        ];
        for mut preset in [Poly5Preset::blade_swell(), Poly5Preset::poly_brass()] {
            let mut eng = SympPoly5Engine::new(48_000.0, preset);
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            eng.process(&evs, &mut l, &mut r);
            assert_clean_stereo(&l, &r, 0.01);

            // Also verify windowed hard sync + audio-rate Poly-Mod
            preset.osc_a_sync = true;
            preset.poly_mod_osc_b_to_freq_a_semi = 3.5;
            eng.set_preset(preset);
            eng.set_sample_rate(88_200.0);
            eng.process(&evs, &mut l, &mut r);
            assert_clean_stereo(&l, &r, 0.01);
            eng.reset();
        }
    }

    #[test]
    fn prime_block_size_invariance_all_engines() {
        let sr = 48_000.0_f32;
        let total = 2048usize;
        let events = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 313, kind: SympEventKind::NoteOn { note: 67, velocity: 0.80 } },
            SympEvent { sample_offset: 997, kind: SympEventKind::NoteOff { note: 60 } },
        ];
        let primes = [1usize, 3, 7, 13, 37, 113, 257];

        // SympPoly60Engine
        {
            let mut a = SympPoly60Engine::new(sr, Poly60Preset::synthwave_pluck());
            let mut b = SympPoly60Engine::new(sr, Poly60Preset::synthwave_pluck());
            let (mut al, mut ar) = (vec![0.0; total], vec![0.0; total]);
            let (mut bl, mut br) = (vec![0.0; total], vec![0.0; total]);
            a.process(&events, &mut al, &mut ar);
            let mut pos = 0;
            let mut pi = 0;
            while pos < total {
                let len = primes[pi % primes.len()].min(total - pos);
                pi += 1;
                let sub: Vec<SympEvent> = events
                    .iter()
                    .filter(|e| (e.sample_offset as usize) >= pos && (e.sample_offset as usize) < pos + len)
                    .map(|e| SympEvent { sample_offset: e.sample_offset - pos as u32, kind: e.kind })
                    .collect();
                b.process(&sub, &mut bl[pos..pos + len], &mut br[pos..pos + len]);
                pos += len;
            }
            for i in 0..total {
                assert!((al[i] - bl[i]).abs() <= 1e-6);
                assert!((ar[i] - br[i]).abs() <= 1e-6);
            }
        }

        // SympMonoDEngine
        {
            let mut a = SympMonoDEngine::new(sr, MonoDPreset::fat_lead());
            let mut b = SympMonoDEngine::new(sr, MonoDPreset::fat_lead());
            let (mut al, mut ar) = (vec![0.0; total], vec![0.0; total]);
            let (mut bl, mut br) = (vec![0.0; total], vec![0.0; total]);
            a.process(&events, &mut al, &mut ar);
            let mut pos = 0;
            let mut pi = 0;
            while pos < total {
                let len = primes[pi % primes.len()].min(total - pos);
                pi += 1;
                let sub: Vec<SympEvent> = events
                    .iter()
                    .filter(|e| (e.sample_offset as usize) >= pos && (e.sample_offset as usize) < pos + len)
                    .map(|e| SympEvent { sample_offset: e.sample_offset - pos as u32, kind: e.kind })
                    .collect();
                b.process(&sub, &mut bl[pos..pos + len], &mut br[pos..pos + len]);
                pos += len;
            }
            for i in 0..total {
                assert!((al[i] - bl[i]).abs() <= 1e-6);
                assert!((ar[i] - br[i]).abs() <= 1e-6);
            }
        }

        // SympPoly5Engine
        {
            let mut a = SympPoly5Engine::new(sr, Poly5Preset::poly_brass());
            let mut b = SympPoly5Engine::new(sr, Poly5Preset::poly_brass());
            let (mut al, mut ar) = (vec![0.0; total], vec![0.0; total]);
            let (mut bl, mut br) = (vec![0.0; total], vec![0.0; total]);
            a.process(&events, &mut al, &mut ar);
            let mut pos = 0;
            let mut pi = 0;
            while pos < total {
                let len = primes[pi % primes.len()].min(total - pos);
                pi += 1;
                let sub: Vec<SympEvent> = events
                    .iter()
                    .filter(|e| (e.sample_offset as usize) >= pos && (e.sample_offset as usize) < pos + len)
                    .map(|e| SympEvent { sample_offset: e.sample_offset - pos as u32, kind: e.kind })
                    .collect();
                b.process(&sub, &mut bl[pos..pos + len], &mut br[pos..pos + len]);
                pos += len;
            }
            for i in 0..total {
                assert!((al[i] - bl[i]).abs() <= 1e-6);
                assert!((ar[i] - br[i]).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn reset_bit_determinism_all_engines() {
        let sr = 48_000.0_f32;
        let n = 1024usize;
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 48, velocity: 0.9 } },
            SympEvent { sample_offset: 64, kind: SympEventKind::NoteOn { note: 55, velocity: 0.85 } },
            SympEvent { sample_offset: 512, kind: SympEventKind::NoteOff { note: 48 } },
        ];

        // Poly60
        {
            let mut eng = SympPoly60Engine::new(sr, Poly60Preset::warm_brass_pad());
            let (mut l1, mut r1) = (vec![0.0; n], vec![0.0; n]);
            let (mut l2, mut r2) = (vec![0.0; n], vec![0.0; n]);
            eng.process(&evs, &mut l1, &mut r1);
            eng.reset();
            eng.process(&evs, &mut l2, &mut r2);
            assert_eq!(l1, l2, "Poly60 L not bit-deterministic across reset()");
            assert_eq!(r1, r2, "Poly60 R not bit-deterministic across reset()");
        }

        // MonoD
        {
            let mut eng = SympMonoDEngine::new(sr, MonoDPreset::sub_bass_1971());
            let (mut l1, mut r1) = (vec![0.0; n], vec![0.0; n]);
            let (mut l2, mut r2) = (vec![0.0; n], vec![0.0; n]);
            eng.process(&evs, &mut l1, &mut r1);
            eng.reset();
            eng.process(&evs, &mut l2, &mut r2);
            assert_eq!(l1, l2, "MonoD L not bit-deterministic across reset()");
            assert_eq!(r1, r2, "MonoD R not bit-deterministic across reset()");
        }

        // Poly5
        {
            let mut eng = SympPoly5Engine::new(sr, Poly5Preset::blade_swell());
            let (mut l1, mut r1) = (vec![0.0; n], vec![0.0; n]);
            let (mut l2, mut r2) = (vec![0.0; n], vec![0.0; n]);
            eng.process(&evs, &mut l1, &mut r1);
            eng.reset();
            eng.process(&evs, &mut l2, &mut r2);
            assert_eq!(l1, l2, "Poly5 L not bit-deterministic across reset()");
            assert_eq!(r1, r2, "Poly5 R not bit-deterministic across reset()");
        }
    }

    #[test]
    fn transistor_ladder_bass_compensation_and_sr_invariance() {
        // Measure 80 Hz fundamental passband level at cutoff = 800 Hz across resonance = 0.0 vs 0.85
        let measure_rms = |sr: f32, reso: f32| -> f32 {
            let mut ladder = TransistorLadder::new();
            let total = (sr * 0.25) as usize;
            let skip = total / 2;
            let mut sum_sq = 0.0_f64;
            for i in 0..total {
                let x = 0.25 * (TAU * 80.0 * (i as f32) / sr).sin();
                let y = ladder.process(x, 800.0, reso, sr);
                assert!(y.is_finite());
                if i >= skip {
                    sum_sq += (y as f64) * (y as f64);
                }
            }
            (sum_sq / (total - skip) as f64).sqrt() as f32
        };

        let rms_low_q_48 = measure_rms(48_000.0, 0.0);
        let rms_hi_q_48 = measure_rms(48_000.0, 0.85);
        let rms_hi_q_96 = measure_rms(96_000.0, 0.85);

        // Bass compensation must keep 80 Hz fundamental within ~2.5 dB (> 0.75x) even at Q=0.85
        let bass_ratio = rms_hi_q_48 / rms_low_q_48;
        assert!(
            bass_ratio > 0.75,
            "Bass collapsed under high resonance: ratio={bass_ratio} (low_q={rms_low_q_48}, hi_q={rms_hi_q_48})"
        );

        // 48k vs 96k invariance within 3%
        let sr_ratio = (rms_hi_q_48 / rms_hi_q_96).max(rms_hi_q_96 / rms_hi_q_48);
        assert!(
            sr_ratio < 1.03,
            "Ladder 48k/96k RMS diverged: rms48={rms_hi_q_48}, rms96={rms_hi_q_96}"
        );
    }

    #[test]
    fn poly5_rev2_vs_rev4_filter_resonance_and_headroom() {
        let measure_80hz_rms = |rev: Poly5Revision, q: f32, sr: f32| -> f32 {
            let mut f = Poly5Filter24::new();
            let total = (sr * 0.25) as usize;
            let skip = total / 2;
            let mut sum_sq = 0.0_f64;
            for i in 0..total {
                let x = 0.30 * (TAU * 80.0 * (i as f32) / sr).sin();
                let y = f.process(x, 1000.0, q, rev, sr);
                assert!(y.is_finite());
                if i >= skip {
                    sum_sq += (y as f64) * (y as f64);
                }
            }
            (sum_sq / (total - skip) as f64).sqrt() as f32
        };

        let rev2_low_q = measure_80hz_rms(Poly5Revision::VintageWarm, 0.5, 48_000.0);
        let rev2_hi_q = measure_80hz_rms(Poly5Revision::VintageWarm, 8.5, 48_000.0);
        let rev4_low_q = measure_80hz_rms(Poly5Revision::BrightModern, 0.5, 48_000.0);
        let rev4_hi_q = measure_80hz_rms(Poly5Revision::BrightModern, 8.5, 48_000.0);
        let rev4_hi_q_96 = measure_80hz_rms(Poly5Revision::BrightModern, 8.5, 96_000.0);

        let rev2_bass_retention = rev2_hi_q / rev2_low_q;
        let rev4_bass_retention = rev4_hi_q / rev4_low_q;

        // Rev 2 (SSM2040-class) exhibits authentic natural low-end bass drop under high resonance
        assert!(
            rev2_bass_retention < 0.45,
            "Rev 2 should drop low-end under high resonance: ratio={rev2_bass_retention:.3}"
        );
        // Rev 4 (SSI2140-class) retains significantly tighter bass under identical high resonance
        assert!(
            rev4_bass_retention > 0.72 && rev4_bass_retention > rev2_bass_retention * 1.8,
            "Rev 4 should retain tighter bass than Rev 2: rev2={rev2_bass_retention:.3}, rev4={rev4_bass_retention:.3}"
        );

        // Verify 48k vs 96k sample-rate invariance on Poly5Filter24
        let sr_ratio = (rev4_hi_q / rev4_hi_q_96).max(rev4_hi_q_96 / rev4_hi_q);
        assert!(
            sr_ratio < 1.03,
            "Poly5Filter24 48k/96k diverged: rms48={rev4_hi_q:.4}, rms96={rev4_hi_q_96:.4}"
        );

        // Verify full engine produces distinct Rev 2 vs Rev 4 output on the same patch
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 48, velocity: 0.9 } },
            SympEvent { sample_offset: 32, kind: SympEventKind::NoteOn { note: 55, velocity: 0.85 } },
            SympEvent { sample_offset: 64, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
        ];
        let mut p_rev2 = Poly5Preset::poly_brass();
        p_rev2.revision = Poly5Revision::VintageWarm;
        p_rev2.resonance = 7.5;
        let mut p_rev4 = p_rev2;
        p_rev4.revision = Poly5Revision::BrightModern;

        let mut e2 = SympPoly5Engine::new(48_000.0, p_rev2);
        let mut e4 = SympPoly5Engine::new(48_000.0, p_rev4);
        let (mut l2, mut r2) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
        let (mut l4, mut r4) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
        e2.process(&evs, &mut l2, &mut r2);
        e4.process(&evs, &mut l4, &mut r4);
        assert_clean_stereo(&l2, &r2, 0.01);
        assert_clean_stereo(&l4, &r4, 0.01);

        let diff: f32 = l2.iter().zip(l4.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / l2.len() as f32;
        assert!(diff > 0.015, "Rev 2 vs Rev 4 engine output too similar: diff={diff:.5}");
    }

    #[test]
    fn poly5_syx_parser_valid_and_malformed() {
        // 1. Valid direct 7-bit 32-byte single-patch dump
        let mut syx = vec![0xF0, 0x01, 0x02, 0x05];
        let payload: [u8; 32] = [
            10,  // Osc A: Saw
            64,  // Osc A PW
            105, // Osc A level
            55,  // Osc B: Pulse
            64,  // Osc B semi (0)
            74,  // Osc B detune
            50,  // Osc B PW
            95,  // Osc B level
            8,   // Noise
            100, // Hard sync ON
            62,  // Cutoff
            38,  // Resonance
            78,  // Filter env amt
            80,  // Kbd track
            18, 55, 60, 50, // Filter ADSR
            12, 48, 96, 52, // Amp ADSR
            84, 72, // Poly-Mod Env & Osc B
            40, 12, 20, 48, // LFO & vintage drift
            96, // BrightModern (Rev 4)
            0x05, // Poly-Mod dest: Freq A + Cutoff
            36, 44, // Chorus & Plate
        ];
        syx.extend_from_slice(&payload);
        syx.push(0xF7);

        let preset = parse_poly5_syx(&syx).expect("valid 7-bit syx should parse");
        assert_eq!(preset.revision, Poly5Revision::BrightModern);
        assert_eq!(preset.osc_a_wave, Poly5Wave::Saw);
        assert_eq!(preset.osc_b_wave, Poly5Wave::Pulse);
        assert!(preset.osc_a_sync);
        assert!(preset.cutoff_hz.is_finite() && preset.cutoff_hz >= 40.0 && preset.cutoff_hz <= 16_000.0);

        // Render audio from parsed preset to verify clean output
        let mut eng = SympPoly5Engine::new(48_000.0, preset);
        let evs = [SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 } }];
        let (mut l, mut r) = (vec![0.0_f32; 2048], vec![0.0_f32; 2048]);
        eng.process(&evs, &mut l, &mut r);
        assert_clean_stereo(&l, &r, 0.01);

        // 2. Valid 64-byte nibble-packed dump
        let mut nib_syx = vec![0xF0, 0x01, 0x02, 0x00];
        for &b in &payload {
            let scaled = b.saturating_mul(2);
            nib_syx.push(scaled & 0x0F);
            nib_syx.push((scaled >> 4) & 0x0F);
        }
        nib_syx.push(0xF7);
        let nib_preset = parse_poly5_syx(&nib_syx).expect("valid nibble-packed syx should parse");
        assert_eq!(nib_preset.revision, Poly5Revision::BrightModern);
        assert!(nib_preset.cutoff_hz.is_finite());

        // 3. Malformed inputs must return Err without panicking
        assert!(parse_poly5_syx(&[]).is_err());
        assert!(parse_poly5_syx(&[0xF0, 0x01, 0x02, 0x00, 0xF7]).is_err());
        let mut bad_start = syx.clone();
        bad_start[0] = 0xF1;
        assert!(parse_poly5_syx(&bad_start).is_err());
        let mut bad_end = syx.clone();
        *bad_end.last_mut().unwrap() = 0x00;
        assert!(parse_poly5_syx(&bad_end).is_err());
        let mut bad_7bit = syx.clone();
        bad_7bit[10] = 0x80;
        assert!(parse_poly5_syx(&bad_7bit).is_err());
        let mut bad_mfg = syx.clone();
        bad_mfg[1] = 0x42;
        assert!(parse_poly5_syx(&bad_mfg).is_err());
        let mut bad_op = syx.clone();
        bad_op[2] = 0x7F;
        assert!(parse_poly5_syx(&bad_op).is_err());
        let oversized = vec![0x00; 5000];
        assert!(parse_poly5_syx(&oversized).is_err());
    }

    #[test]
    fn blamp_triangle_reduces_aliasing_vs_naive() {
        // Use 2017 Hz at 48 kHz (near 2 kHz, non-divisor of 48 kHz so aliased partials
        // sit at distinct bins from the true odd harmonics).
        let sr = 48_000.0_f32;
        let freq = 2017.0_f32;
        let dt = freq / sr;
        let n = 4096usize;

        let mut naive_buf = vec![0.0_f32; n];
        let mut blamp_buf = vec![0.0_f32; n];
        let mut p = 0.0_f32;
        for i in 0..n {
            naive_buf[i] = if p < 0.5 { 4.0 * p - 1.0 } else { 3.0 - 4.0 * p };
            blamp_buf[i] = blamp_triangle(p, dt);
            p += dt;
            if p >= 1.0 {
                p -= 1.0;
            }
        }

        // Measure non-harmonic (aliased) energy using a 4-term Blackman-Harris windowed DFT
        // (sidelobes < -92 dB so fundamental leakage cannot mask the PolyBLAMP residual).
        // Returns (full_band_alias_power, audible_band_alias_power_below_18khz).
        let measure_alias_power = |buf: &[f32]| -> (f64, f64) {
            let mut full_power = 0.0_f64;
            let mut audible_power = 0.0_f64;
            let mut harm_bins = [0usize; 16];
            let mut n_harms = 0usize;
            let mut h = 1usize;
            while (h as f32) * freq < sr * 0.5 && n_harms < harm_bins.len() {
                harm_bins[n_harms] = ((h as f32) * freq * n as f32 / sr).round() as usize;
                n_harms += 1;
                h += 2;
            }
            let audible_max_bin = (18_000.0_f32 * n as f32 / sr).round() as usize;
            for k in 1..(n / 2) {
                let is_harm = harm_bins[..n_harms].iter().any(|&hb| k.abs_diff(hb) <= 6);
                if is_harm {
                    continue;
                }
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let w_step = core::f64::consts::TAU * k as f64 / n as f64;
                for (i, &s) in buf.iter().enumerate() {
                    let xw = core::f64::consts::TAU * i as f64 / n as f64;
                    let win = 0.35875
                        - 0.48829 * xw.cos()
                        + 0.14128 * (2.0 * xw).cos()
                        - 0.01168 * (3.0 * xw).cos();
                    let x = s as f64 * win;
                    let ang = w_step * i as f64;
                    re += x * ang.cos();
                    im -= x * ang.sin();
                }
                let pwr = re * re + im * im;
                full_power += pwr;
                if k <= audible_max_bin {
                    audible_power += pwr;
                }
            }
            (full_power, audible_power)
        };

        let (naive_full, naive_aud) = measure_alias_power(&naive_buf);
        let (blamp_full, blamp_aud) = measure_alias_power(&blamp_buf);
        let full_supp_db = 10.0 * (naive_full / blamp_full.max(1e-30)).log10();
        let aud_supp_db = 10.0 * (naive_aud / blamp_aud.max(1e-30)).log10();
        assert!(
            full_supp_db > 12.0 && aud_supp_db > 15.0,
            "PolyBLAMP triangle should suppress aliasing (>12 dB full-band, >15 dB <18 kHz), \
             got full={full_supp_db:.2} dB, audible={aud_supp_db:.2} dB"
        );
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
    fn mono_d_scl_microtuning_shifts_pitch_accurately_zero_alloc() {
        let sr = 48_000.0_f32;
        let mut preset = MonoDPreset::sub_bass_1971();
        preset.osc1 = MonoDOscSpec {
            wave: MonoDWave::Triangle,
            octave: 0,
            detune_cents: 0.0,
            pulse_width: 0.5,
            level: 1.0,
        };
        preset.osc2.level = 0.0;
        preset.osc3.level = 0.0;
        preset.noise_level = 0.0;
        preset.feedback_overload = 0.0;
        preset.mixer_drive = 1.0;
        preset.cutoff_hz = 12_000.0;
        preset.resonance = 0.0;
        preset.filter_env_amount_hz = 0.0;
        preset.loudness_ads = [0.002, 0.05, 1.0, 0.05];
        preset.delay_mix = 0.0;
        preset.reverb_mix = 0.0;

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
            let mut engine = Box::new(SympMonoDEngine::new(sr, preset));
            if let Some(t) = tuning {
                engine.set_tuning(t);
            }
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 61, velocity: 0.9 },
            }];
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            crate::tests::assert_zero_allocs("mono_d_scl", || {
                engine.process(&ev, &mut l, &mut r);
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
    fn mono_d_mpe_per_note_expression_isolation_zero_alloc() {
        let sr = 48_000.0_f32;
        let mut preset = MonoDPreset::fat_lead();
        preset.cutoff_hz = 700.0;
        preset.filter_env_amount_hz = 0.0;
        preset.delay_mix = 0.0;
        preset.reverb_mix = 0.0;
        preset.loudness_ads = [0.002, 0.05, 1.0, 0.05];

        // 1. State isolation + zero-alloc check
        let mut engine = Box::new(SympMonoDEngine::new(sr, preset));
        let events_other = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 5.0 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NoteTimbre { note: 67, value: 0.75 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.6 } },
        ];
        let mut l = [0.0_f32; 512];
        let mut r = [0.0_f32; 512];
        crate::tests::assert_zero_allocs("mono_d_mpe_other", || {
            engine.process(&events_other, &mut l, &mut r);
        });
        assert_eq!(engine.mpe_pitch_offset, 0.0);
        assert_eq!(engine.mpe_timbre, 0.0);
        assert_eq!(engine.mpe_pressure, 0.0);

        let events_target = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NotePitchOffset { note: 60, semitones: 5.0 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteTimbre { note: 60, value: 0.75 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::PolyPressure { note: 60, pressure: 0.6 } },
        ];
        crate::tests::assert_zero_allocs("mono_d_mpe_target", || {
            engine.process(&events_target, &mut l, &mut r);
        });
        assert!((engine.mpe_pitch_offset - 5.0).abs() < 1e-6);
        assert!((engine.mpe_timbre - 0.75).abs() < 1e-6);
        assert!((engine.mpe_pressure - 0.6).abs() < 1e-6);

        // 2. Audio-level isolation: MPE for note 67 does NOT alter note 60; MPE for note 60 DOES alter it
        let mut eng_base = Box::new(SympMonoDEngine::new(sr, preset));
        let mut eng_other = Box::new(SympMonoDEngine::new(sr, preset));
        let mut eng_target = Box::new(SympMonoDEngine::new(sr, preset));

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

    #[test]
    fn analog_poly60_and_monod_punch_loudness_crest_and_width() {
        let sr = 48_000.0_f32;
        // 1) Poly60 chord with Chorus Off still blooms in 3D stereo + hits calibrated loudness
        let mut p60_preset = Poly60Preset::synthwave_pluck();
        p60_preset.chorus_mode = Poly60ChorusMode::Off;
        p60_preset.plate_mix = 0.0;
        let mut p60 = SympPoly60Engine::new(sr, p60_preset);
        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 64, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
        ];
        let mut l = vec![0.0_f32; 12_000];
        let mut r = vec![0.0_f32; 12_000];
        crate::tests::assert_zero_allocs("poly60_punch", || {
            p60.process(&chord, &mut l, &mut r);
        });
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f32;
        let mut side_sq = 0.0_f64;
        let mut mid_sq = 0.0_f64;
        for (&sl, &sr_s) in l.iter().zip(r.iter()) {
            assert!(sl.is_finite() && sr_s.is_finite());
            peak = peak.max(sl.abs()).max(sr_s.abs());
            sum_sq += (sl * sl + sr_s * sr_s) as f64;
            let m = 0.5 * (sl + sr_s) as f64;
            let s = 0.5 * (sl - sr_s) as f64;
            mid_sq += m * m;
            side_sq += s * s;
        }
        let rms = (sum_sq / (2.0 * l.len() as f64)).sqrt() as f32;
        let rms_db = 20.0 * rms.max(1e-9).log10();
        let crest_db = 20.0 * (peak / rms.max(1e-9)).log10();
        let width = (side_sq / mid_sq.max(1e-12)).sqrt();
        assert!(peak <= 1.0, "Poly60 peak exceeded 1.0: {peak}");
        assert!(rms_db > -20.0 && rms_db < -6.0, "Poly60 RMS out of range: {rms_db:.2} dBFS");
        assert!(crest_db > 4.0, "Poly60 pluck crest too flat: {crest_db:.2} dB");
        assert!(width > 0.04, "Poly60 voice pan spread should create stereo width even with chorus off: {width:.4}");

        // 2) MonoD fat lead punch & loudness
        let mut md = SympMonoDEngine::new(sr, MonoDPreset::fat_lead());
        let note = [SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 48, velocity: 0.9 } }];
        crate::tests::assert_zero_allocs("monod_punch", || {
            md.process(&note, &mut l, &mut r);
        });
        let md_peak = l.iter().chain(r.iter()).fold(0.0_f32, |m, &s| {
            assert!(s.is_finite());
            m.max(s.abs())
        });
        let md_rms = ((l.iter().map(|&s| (s * s) as f64).sum::<f64>()) / l.len() as f64).sqrt() as f32;
        let md_rms_db = 20.0 * md_rms.max(1e-9).log10();
        assert!(md_peak <= 1.0, "MonoD peak exceeded 1.0: {md_peak}");
        assert!(md_rms_db > -20.0 && md_rms_db < -6.0, "MonoD RMS out of range: {md_rms_db:.2} dBFS");
    }
}
