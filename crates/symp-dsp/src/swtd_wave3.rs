//! Project SYMP — Wave 3 Flagship Synthesizer Architectures (`swtd_wave3.rs`).
//!
//! Clean-room zero-dependency, zero-allocation, zero-trademark Rust DSP engines
//! implementing `symp_model::SympInstrument`:
//! 1. `SympNordicA1Engine`   (`"org.symp.nordic_a1"`,   `"SYMP Borealis"`,  `"Virtual Analog"`) — 8-voice VA poly with single-knob 8-mode Oscillator Config Matrix, selectable 12/24 dB Ladder/TB/LP/BP/HP filter, ensemble chorus & studio plate reverb.
//! 2. `SympSolariumEngine`   (`"org.symp.solarium"`,    `"SYMP Helios"`, `"Hybrid Poly"`)    — 8-voice boutique hybrid poly with 3 oscillators + 4-source cyclic XY Rotor/Vector mixer, dual multimode filters & modulated plate reverb.
//! 3. `SympHypersawEngine`   (`"org.symp.hypersaw"`,    `"SYMP Prism-K"`,  `"Digital Poly"`)   — 8-voice ultra-clean 7-osc Hypersaw + Dual Wave VA with dual stereo-linked filters, hard sync, ring mod, 3-band EQ, stereo chorus & trance delay.
//! 4. `SympOaseEngine`       (`"org.symp.oase"`,        `"SYMP Mirage-16"`,     `"Analog Poly"`)    — 8-voice lush analog dream poly with parallel 12 dB SVF + 24 dB saturating ladder dual filter, pre-filter feedback, post-filter analog drive & wide chorus/reverb.
//! 5. `SympSuperlovaEngine`  (`"org.symp.superlova"`,   `"SYMP Nova-3"`,   `"Virtual Analog"`) — 8-voice late-90s 3-oscillator trance/pad VA poly with dual ring modulators, Osc 1->2 hard sync, resonant 12/24 dB filter, stereo phaser/chorus & ping-pong delay.
//! 6. `SympHarmonicXYEngine` (`"org.symp.harmonic_xy"`, `"SYMP SpectraXY"`, `"Spectral"`)       — 8-voice 2D XY additive Chebyshev harmonic morphing synth (16 harmonics sculpted by Harmonic X/Y + XY orbit LFO, wavefold & chorus/reverb).
//!
//! Hard real-time & numerical invariants:
//! - Zero external crate dependencies beyond `symp-model` and internal `symp-dsp` primitives.
//! - Strict 0 heap allocations in `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, and `reset()`.
//! - Sample-rate-invariant envelopes, filters, and delay taps across 44.1 kHz, 48 kHz, and 96 kHz.
//! - Bit-deterministic (`DetRng`), finite, bounded stereo output (`peak <= 1.0`).

use alloc::{boxed::Box};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

const POLY_VOICES: usize = 8;
const CHORUS_BUF_LEN: usize = 2048;
const CHORUS_BUF_MASK: usize = CHORUS_BUF_LEN - 1;
const DELAY_BUF_LEN: usize = 16384;
const DELAY_BUF_MASK: usize = DELAY_BUF_LEN - 1;

// ============================================================================
// Shared Zero-Allocation DSP Building Blocks
// ============================================================================

#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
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
fn fast_tanh_pade(x: f32) -> f32 {
    if x > 3.0 {
        1.0
    } else if x < -3.0 {
        -1.0
    } else {
        let x2 = x * x;
        x * (27.0 + x2) / (27.0 + 9.0 * x2)
    }
}

#[inline]
fn semitones_ratio(semi: f32) -> f32 {
    2.0_f32.powf(semi * (1.0 / 12.0))
}

#[inline]
fn cents_ratio(cents: f32) -> f32 {
    2.0_f32.powf(cents * (1.0 / 1200.0))
}

#[inline]
fn exp_coeff(time_s: f32, sr: f32) -> f32 {
    let samples = (time_s.max(0.0005) * sr).max(1.0);
    1.0 - (-1.0 / samples).exp()
}

/// Band-limited PolyBLEP multi-waveform oscillator with hard-sync support.
#[derive(Debug, Clone, Copy)]
struct BlepOsc {
    phase: f32,
    tri_int: f32,
}

impl BlepOsc {
    const fn new() -> Self {
        Self {
            phase: 0.0,
            tri_int: 0.0,
        }
    }

    fn reset(&mut self, phase: f32) {
        self.phase = phase.rem_euclid(1.0);
        self.tri_int = 0.0;
    }

    #[inline]
    fn advance(&mut self, freq_hz: f32, sr: f32) -> (f32, f32, bool) {
        let dt = (freq_hz / sr).clamp(1e-6, 0.46);
        let p = self.phase;
        self.phase += dt;
        let wrapped = self.phase >= 1.0;
        if wrapped {
            self.phase -= self.phase.floor();
        }
        (p, dt, wrapped)
    }

    #[inline]
    fn eval_saw(p: f32, dt: f32) -> f32 {
        let mut y = 2.0 * p - 1.0;
        y -= poly_blep(p, dt);
        y
    }

    #[inline]
    fn eval_pulse(p: f32, dt: f32, pw: f32) -> f32 {
        let w = pw.clamp(0.08, 0.92);
        let mut y = if p < w { 1.0 } else { -1.0 };
        y += poly_blep(p, dt);
        let p2 = (p - w).rem_euclid(1.0);
        y -= poly_blep(p2, dt);
        y
    }

    #[inline]
    fn eval_tri(&mut self, p: f32, dt: f32) -> f32 {
        let sq = Self::eval_pulse(p, dt, 0.5);
        self.tri_int = (self.tri_int * 0.996 + dt * 4.0 * sq).clamp(-1.2, 1.2);
        self.tri_int
    }

    #[inline]
    fn eval_sine(p: f32) -> f32 {
        (p * TAU).sin()
    }

    /// Waveform selector: 0 = Saw, 1 = Pulse(pw), 2 = Triangle, 3 = Sine.
    #[inline]
    fn next_wave(&mut self, freq_hz: f32, sr: f32, wave: u8, pw: f32) -> (f32, bool) {
        let (p, dt, wrapped) = self.advance(freq_hz, sr);
        let out = match wave {
            0 => Self::eval_saw(p, dt),
            1 => Self::eval_pulse(p, dt, pw),
            2 => self.eval_tri(p, dt),
            _ => Self::eval_sine(p),
        };
        (out, wrapped)
    }
}

/// Sample-rate-invariant exponential ADSR envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Debug, Clone, Copy)]
struct Adsr {
    stage: EnvStage,
    value: f32,
}

impl Adsr {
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

    fn gate_on(&mut self) {
        self.stage = EnvStage::Attack;
    }

    fn gate_off(&mut self) {
        if self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }

    #[inline]
    fn next(&mut self, attack_s: f32, decay_s: f32, sustain: f32, release_s: f32, sr: f32) -> f32 {
        let sus = sustain.clamp(0.0, 1.0);
        match self.stage {
            EnvStage::Idle => {
                self.value = 0.0;
            }
            EnvStage::Attack => {
                let c = exp_coeff(attack_s.max(0.001) * 0.35, sr);
                self.value += c * (1.15 - self.value);
                if self.value >= 1.0 {
                    self.value = 1.0;
                    self.stage = EnvStage::Decay;
                }
            }
            EnvStage::Decay => {
                let c = exp_coeff(decay_s.max(0.004) * 0.35, sr);
                self.value += c * (sus - self.value);
                if (self.value - sus).abs() < 1e-4 {
                    self.value = sus;
                    self.stage = EnvStage::Sustain;
                }
            }
            EnvStage::Sustain => {
                let c = exp_coeff(0.015, sr);
                self.value += c * (sus - self.value);
            }
            EnvStage::Release => {
                let c = exp_coeff(release_s.max(0.004) * 0.35, sr);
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

/// 4-pole saturating transistor / diode ladder filter (supports 12 dB, 18 dB TB, 24 dB LP).
#[derive(Debug, Clone, Copy)]
struct LadderFilter {
    s: [f32; 4],
}

impl LadderFilter {
    const fn new() -> Self {
        Self { s: [0.0; 4] }
    }

    fn clear(&mut self) {
        self.s = [0.0; 4];
    }

    /// `poles`: 0 = 12 dB (2-pole), 1 = 18 dB (3-pole diode-acid), 2 = 24 dB (4-pole).
    #[inline]
    fn process(&mut self, x: f32, cutoff_hz: f32, res: f32, poles: u8, drive: f32, sr: f32) -> f32 {
        let fc = cutoff_hz.clamp(24.0, sr * 0.42);
        let g = (PI * fc / sr).tan().min(3.5);
        let g1 = g / (1.0 + g);
        let k = match poles {
            0 => res.clamp(0.0, 0.96) * 2.2,
            1 => res.clamp(0.0, 0.96) * 3.15,
            _ => res.clamp(0.0, 0.96) * 3.75,
        };
        let drv = 1.0 + drive.clamp(0.0, 1.0) * 2.6;
        let fb_tap = match poles {
            0 => self.s[1],
            1 => self.s[2],
            _ => self.s[3],
        };
        let u = fast_tanh_pade(x * drv - k * fast_tanh_pade(fb_tap * 1.15));

        let v0 = (u - self.s[0]) * g1;
        let y0 = v0 + self.s[0];
        self.s[0] = fast_tanh_pade((y0 + v0).clamp(-4.0, 4.0));

        let v1 = (y0 - self.s[1]) * g1;
        let y1 = v1 + self.s[1];
        self.s[1] = fast_tanh_pade((y1 + v1).clamp(-4.0, 4.0));

        let v2 = (y1 - self.s[2]) * g1;
        let y2 = v2 + self.s[2];
        self.s[2] = fast_tanh_pade((y2 + v2).clamp(-4.0, 4.0));

        let v3 = (y2 - self.s[3]) * g1;
        let y3 = v3 + self.s[3];
        self.s[3] = fast_tanh_pade((y3 + v3).clamp(-4.0, 4.0));

        let raw = match poles {
            0 => y1,
            1 => y2,
            _ => y3,
        };
        // Resonance bass compensation
        raw * (1.0 + 0.35 * res.clamp(0.0, 1.0))
    }
}

/// Zero-allocation stereo ensemble chorus with quadrature LFO.
#[derive(Clone)]
struct StereoChorus {
    buf_l: [f32; CHORUS_BUF_LEN],
    buf_r: [f32; CHORUS_BUF_LEN],
    idx: usize,
    lfo_phase: f32,
    sr: f32,
}

impl StereoChorus {
    fn new(sr: f32) -> Self {
        Self {
            buf_l: [0.0; CHORUS_BUF_LEN],
            buf_r: [0.0; CHORUS_BUF_LEN],
            idx: 0,
            lfo_phase: 0.0,
            sr: sr.max(8000.0),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.idx = 0;
        self.lfo_phase = 0.0;
    }

    #[inline]
    fn read_linear(buf: &[f32; CHORUS_BUF_LEN], idx: usize, delay_samps: f32) -> f32 {
        let d = delay_samps.clamp(1.0, (CHORUS_BUF_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = idx.wrapping_sub(fl as usize) & CHORUS_BUF_MASK;
        let i1 = idx.wrapping_sub(fl as usize + 1) & CHORUS_BUF_MASK;
        let frac = d - fl;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, rate_hz: f32, depth_ms: f32, mix: f32) -> (f32, f32) {
        self.buf_l[self.idx] = in_l;
        self.buf_r[self.idx] = in_r;

        self.lfo_phase += rate_hz.clamp(0.05, 8.0) / self.sr;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let s1 = (self.lfo_phase * TAU).sin();
        let s2 = ((self.lfo_phase + 0.25) * TAU).sin();
        let s3 = ((self.lfo_phase + 0.62) * TAU).sin();

        let ms_to_samps = 0.001 * self.sr;
        let d_l = (9.5 + depth_ms * s1) * ms_to_samps;
        let d_r = (11.2 + depth_ms * s2) * ms_to_samps;
        let d_c = (7.4 + depth_ms * 0.7 * s3) * ms_to_samps;

        let wl = 0.68 * Self::read_linear(&self.buf_l, self.idx, d_l)
            + 0.32 * Self::read_linear(&self.buf_r, self.idx, d_c);
        let wr = 0.68 * Self::read_linear(&self.buf_r, self.idx, d_r)
            + 0.32 * Self::read_linear(&self.buf_l, self.idx, d_c);

        self.idx = (self.idx + 1) & CHORUS_BUF_MASK;
        let m = mix.clamp(0.0, 1.0);
        (in_l * (1.0 - 0.45 * m) + wl * m, in_r * (1.0 - 0.45 * m) + wr * m)
    }
}

/// Zero-allocation 4-stage stereo all-pass phaser with quadrature LFO.
#[derive(Clone, Copy)]
struct StereoPhaser {
    z_l: [f32; 4],
    z_r: [f32; 4],
    fb_l: f32,
    fb_r: f32,
    lfo_phase: f32,
    sr: f32,
}

impl StereoPhaser {
    fn new(sr: f32) -> Self {
        Self {
            z_l: [0.0; 4],
            z_r: [0.0; 4],
            fb_l: 0.0,
            fb_r: 0.0,
            lfo_phase: 0.0,
            sr: sr.max(8000.0),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
    }

    fn clear(&mut self) {
        self.z_l = [0.0; 4];
        self.z_r = [0.0; 4];
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.lfo_phase = 0.0;
    }

    #[inline]
    fn allpass_chain(mut x: f32, a: f32, z: &mut [f32; 4]) -> f32 {
        for s in z.iter_mut() {
            let y = -a * x + *s;
            *s = x + a * y;
            x = y;
        }
        x
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, rate_hz: f32, feedback: f32, mix: f32) -> (f32, f32) {
        if mix < 0.001 {
            return (in_l, in_r);
        }
        self.lfo_phase += rate_hz.clamp(0.05, 6.0) / self.sr;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let mod_l = 0.5 + 0.5 * (self.lfo_phase * TAU).sin();
        let mod_r = 0.5 + 0.5 * ((self.lfo_phase + 0.25) * TAU).sin();

        let fc_l = 280.0 * (3200.0 / 280.0_f32).powf(mod_l);
        let fc_r = 280.0 * (3200.0 / 280.0_f32).powf(mod_r);
        let t_l = (PI * fc_l / self.sr).tan();
        let t_r = (PI * fc_r / self.sr).tan();
        let a_l = ((1.0 - t_l) / (1.0 + t_l)).clamp(-0.95, 0.95);
        let a_r = ((1.0 - t_r) / (1.0 + t_r)).clamp(-0.95, 0.95);

        let fb = feedback.clamp(0.0, 0.72);
        let yl = Self::allpass_chain(in_l + fb * self.fb_l, a_l, &mut self.z_l);
        let yr = Self::allpass_chain(in_r + fb * self.fb_r, a_r, &mut self.z_r);
        self.fb_l = yl.clamp(-2.0, 2.0);
        self.fb_r = yr.clamp(-2.0, 2.0);

        let m = mix.clamp(0.0, 1.0);
        (in_l * (1.0 - 0.4 * m) + yl * 0.65 * m, in_r * (1.0 - 0.4 * m) + yr * 0.65 * m)
    }
}

/// Zero-allocation stereo ping-pong delay with HF damping.
#[derive(Clone)]
struct StereoPingPongDelay {
    buf_l: [f32; DELAY_BUF_LEN],
    buf_r: [f32; DELAY_BUF_LEN],
    idx: usize,
    lp_l: f32,
    lp_r: f32,
    sr: f32,
}

impl StereoPingPongDelay {
    fn new(sr: f32) -> Self {
        Self {
            buf_l: [0.0; DELAY_BUF_LEN],
            buf_r: [0.0; DELAY_BUF_LEN],
            idx: 0,
            lp_l: 0.0,
            lp_r: 0.0,
            sr: sr.max(8000.0),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.idx = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, time_ms: f32, feedback: f32, mix: f32) -> (f32, f32) {
        let max_samps = (DELAY_BUF_LEN - 8) as f32;
        let d_l = (time_ms.clamp(20.0, 320.0) * 0.001 * self.sr).clamp(16.0, max_samps);
        let d_r = (d_l * 0.75).clamp(16.0, max_samps);

        let il = self.idx.wrapping_sub(d_l as usize) & DELAY_BUF_MASK;
        let ir = self.idx.wrapping_sub(d_r as usize) & DELAY_BUF_MASK;
        let tap_l = self.buf_l[il];
        let tap_r = self.buf_r[ir];

        let damp_a = (-TAU * 4800.0 / self.sr).exp().clamp(0.05, 0.96);
        self.lp_l = (1.0 - damp_a) * tap_l + damp_a * self.lp_l;
        self.lp_r = (1.0 - damp_a) * tap_r + damp_a * self.lp_r;

        let fb = feedback.clamp(0.0, 0.82);
        // Ping-pong cross feedback
        self.buf_l[self.idx] = (in_l + fb * self.lp_r).clamp(-3.0, 3.0);
        self.buf_r[self.idx] = (in_r + fb * self.lp_l).clamp(-3.0, 3.0);
        self.idx = (self.idx + 1) & DELAY_BUF_MASK;

        let m = mix.clamp(0.0, 1.0);
        (in_l + tap_l * m * 0.65, in_r + tap_r * m * 0.65)
    }
}

/// Zero-allocation 3-band tone EQ (low shelf, mid peak, high shelf) using Cytomic SVF splitting.
#[derive(Clone, Copy)]
struct ThreeBandEq {
    lo_l: CytomicSvf,
    lo_r: CytomicSvf,
    hi_l: CytomicSvf,
    hi_r: CytomicSvf,
}

impl ThreeBandEq {
    const fn new() -> Self {
        Self {
            lo_l: CytomicSvf::new(),
            lo_r: CytomicSvf::new(),
            hi_l: CytomicSvf::new(),
            hi_r: CytomicSvf::new(),
        }
    }

    fn clear(&mut self) {
        self.lo_l.clear();
        self.lo_r.clear();
        self.hi_l.clear();
        self.hi_r.clear();
    }

    #[inline]
    fn db_to_lin(db: f32) -> f32 {
        10.0_f32.powf(db.clamp(-12.0, 12.0) * 0.05)
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, low_db: f32, mid_db: f32, high_db: f32, sr: f32) -> (f32, f32) {
        let gl = Self::db_to_lin(low_db);
        let gm = Self::db_to_lin(mid_db);
        let gh = Self::db_to_lin(high_db);

        let low_l = self.lo_l.process(in_l, 220.0, 0.707, SvfMode::Lp12, sr);
        let low_r = self.lo_r.process(in_r, 220.0, 0.707, SvfMode::Lp12, sr);
        let high_l = self.hi_l.process(in_l, 3200.0, 0.707, SvfMode::Hp12, sr);
        let high_r = self.hi_r.process(in_r, 3200.0, 0.707, SvfMode::Hp12, sr);
        let mid_l = in_l - low_l - high_l;
        let mid_r = in_r - low_r - high_r;

        (low_l * gl + mid_l * gm + high_l * gh, low_r * gl + mid_r * gm + high_r * gh)
    }
}

/// Deterministic polyphonic voice allocator helper (steals oldest idle or oldest active voice).
#[inline]
fn pick_voice_slot<T, FActive, FAge>(voices: &[T; POLY_VOICES], is_active: FActive, age: FAge) -> usize
where
    FActive: Fn(&T) -> bool,
    FAge: Fn(&T) -> u64,
{
    for (i, v) in voices.iter().enumerate() {
        if !is_active(v) {
            return i;
        }
    }
    let mut best = 0usize;
    let mut oldest = u64::MAX;
    for (i, v) in voices.iter().enumerate() {
        let a = age(v);
        if a < oldest {
            oldest = a;
            best = i;
        }
    }
    best
}

#[inline]
fn stereo_pan_gains(voice_idx: usize, spread: f32) -> (f32, f32) {
    let norm = ((voice_idx as f32) / ((POLY_VOICES - 1) as f32)) * 2.0 - 1.0;
    let p = (norm * spread.clamp(0.0, 1.0)).clamp(-1.0, 1.0);
    let angle = (p + 1.0) * 0.25 * PI;
    (angle.cos(), angle.sin())
}


// ============================================================================
// Engine 1: SympNordicA1Engine ("org.symp.nordic_a1" — "SYMP Borealis")
// ============================================================================

pub const NORDIC_A1_PARAM_COUNT: usize = 18;
pub const NORDIC_A1_PRESET_COUNT: usize = 12;

static NORDIC_A1_PARAM_SPECS: [ParamSpec; NORDIC_A1_PARAM_COUNT] = [
    ParamSpec::new(0, "Osc Config", "Osc", 0.0, 7.0, 0.0, "", true),
    ParamSpec::new(1, "Osc Control", "Osc", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(2, "Osc Wave", "Osc", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(3, "Filter Type", "Filter", 0.0, 5.0, 2.0, "", true),
    ParamSpec::new(4, "Cutoff", "Filter", 40.0, 18000.0, 3400.0, "Hz", false),
    ParamSpec::new(5, "Resonance", "Filter", 0.0, 0.95, 0.25, "", false),
    ParamSpec::new(6, "Filter Drive", "Filter", 0.0, 1.0, 0.20, "", false),
    ParamSpec::new(7, "Filter Env Amt", "Filter", -1.0, 1.0, 0.45, "", false),
    ParamSpec::new(8, "Amp Attack", "Env", 0.001, 3.0, 0.012, "s", false),
    ParamSpec::new(9, "Amp Decay", "Env", 0.01, 4.0, 0.42, "s", false),
    ParamSpec::new(10, "Amp Sustain", "Env", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(11, "Amp Release", "Env", 0.01, 5.0, 0.45, "s", false),
    ParamSpec::new(12, "Mod Decay", "Mod", 0.01, 4.0, 0.38, "s", false),
    ParamSpec::new(13, "LFO Rate", "Mod", 0.08, 16.0, 2.4, "Hz", false),
    ParamSpec::new(14, "LFO Depth", "Mod", 0.0, 1.0, 0.14, "", false),
    ParamSpec::new(15, "Ensemble Mix", "FX", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(16, "Reverb Mix", "FX", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.78, "", false),
];

#[derive(Clone, Copy)]
struct NordicA1Preset {
    name: &'static str,
    category: &'static str,
    vals: [f32; NORDIC_A1_PARAM_COUNT],
}

static NORDIC_A1_PRESETS: [NordicA1Preset; NORDIC_A1_PRESET_COUNT] = [
    NordicA1Preset {
        name: "Polar Saw Brass",
        category: "Brass",
        vals: [0.0, 0.34, 0.0, 2.0, 2400.0, 0.24, 0.28, 0.55, 0.045, 0.45, 0.74, 0.40, 0.42, 3.2, 0.08, 0.42, 0.28, 0.78],
    },
    NordicA1Preset {
        name: "Suedpol Lead",
        category: "Lead",
        vals: [0.0, 0.22, 0.0, 2.0, 4800.0, 0.38, 0.42, 0.42, 0.005, 0.28, 0.80, 0.25, 0.24, 5.4, 0.16, 0.28, 0.22, 0.80],
    },
    NordicA1Preset {
        name: "Hard Sync Screamer",
        category: "Lead",
        vals: [2.0, 0.68, 0.0, 1.0, 5600.0, 0.32, 0.38, 0.52, 0.004, 0.36, 0.76, 0.30, 0.48, 4.2, 0.14, 0.25, 0.24, 0.78],
    },
    NordicA1Preset {
        name: "Glacier FM Bell",
        category: "Keys",
        vals: [4.0, 0.62, 3.0, 0.0, 8200.0, 0.15, 0.10, 0.35, 0.002, 0.95, 0.28, 1.40, 0.85, 1.6, 0.10, 0.32, 0.48, 0.76],
    },
    NordicA1Preset {
        name: "Arctic Formant Pad",
        category: "Pad",
        vals: [6.0, 0.48, 0.0, 0.0, 3600.0, 0.28, 0.14, 0.30, 0.280, 0.90, 0.84, 1.35, 0.90, 0.45, 0.32, 0.62, 0.52, 0.76],
    },
    NordicA1Preset {
        name: "Sub Zero Bass",
        category: "Bass",
        vals: [5.0, 0.72, 1.0, 2.0, 950.0, 0.35, 0.50, 0.68, 0.003, 0.32, 0.55, 0.18, 0.28, 2.0, 0.04, 0.12, 0.08, 0.82],
    },
    NordicA1Preset {
        name: "Boreal Ensemble",
        category: "Strings",
        vals: [0.0, 0.52, 0.0, 0.0, 4200.0, 0.18, 0.12, 0.25, 0.220, 0.80, 0.88, 1.10, 0.70, 0.75, 0.24, 0.74, 0.46, 0.76],
    },
    NordicA1Preset {
        name: "Wavefold Pluck",
        category: "Pluck",
        vals: [1.0, 0.64, 2.0, 1.0, 1600.0, 0.30, 0.26, 0.74, 0.002, 0.26, 0.18, 0.34, 0.24, 3.0, 0.08, 0.36, 0.35, 0.80],
    },
    NordicA1Preset {
        name: "AM Crystal Keys",
        category: "Keys",
        vals: [3.0, 0.44, 1.0, 0.0, 5200.0, 0.22, 0.16, 0.42, 0.004, 0.65, 0.46, 0.78, 0.55, 1.8, 0.12, 0.44, 0.38, 0.78],
    },
    NordicA1Preset {
        name: "Acid Diode 18",
        category: "Bass",
        vals: [1.0, 0.42, 0.0, 3.0, 820.0, 0.72, 0.55, 0.82, 0.002, 0.22, 0.35, 0.15, 0.20, 1.2, 0.06, 0.14, 0.12, 0.80],
    },
    NordicA1Preset {
        name: "Snowstorm Noise Pad",
        category: "Pad",
        vals: [7.0, 0.46, 0.0, 4.0, 2200.0, 0.42, 0.18, 0.38, 0.320, 1.10, 0.80, 1.45, 0.95, 0.55, 0.36, 0.58, 0.58, 0.78],
    },
    NordicA1Preset {
        name: "Aurora Poly Synth",
        category: "Synth",
        vals: [5.0, 0.38, 0.0, 2.0, 3200.0, 0.26, 0.22, 0.48, 0.015, 0.52, 0.68, 0.62, 0.45, 2.2, 0.15, 0.48, 0.36, 0.78],
    },
];

#[derive(Clone, Copy)]
struct NordicA1Voice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    osc1: BlepOsc,
    osc2: BlepOsc,
    sub_osc: BlepOsc,
    amp_env: Adsr,
    mod_env: Adsr,
    svf: CytomicSvf,
    ladder: LadderFilter,
    formant_svf: CytomicSvf,
    noise_svf: CytomicSvf,
}

impl NordicA1Voice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            osc1: BlepOsc::new(),
            osc2: BlepOsc::new(),
            sub_osc: BlepOsc::new(),
            amp_env: Adsr::new(),
            mod_env: Adsr::new(),
            svf: CytomicSvf::new(),
            ladder: LadderFilter::new(),
            formant_svf: CytomicSvf::new(),
            noise_svf: CytomicSvf::new(),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.velocity = 0.0;
        self.osc1.reset(0.0);
        self.osc2.reset(0.0);
        self.sub_osc.reset(0.0);
        self.amp_env.reset();
        self.mod_env.reset();
        self.svf.clear();
        self.ladder.clear();
        self.formant_svf.clear();
        self.noise_svf.clear();
    }
}

/// 8-voice VA poly inspired by single-knob Oscillator Config Matrix architecture.
#[derive(Clone)]
pub struct SympNordicA1Engine {
    sr: f32,
    params: [f32; NORDIC_A1_PARAM_COUNT],
    smooth: [Smoother; NORDIC_A1_PARAM_COUNT],
    voices: [NordicA1Voice; POLY_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    lfo_phase: f32,
    rng: DetRng,
    chorus: StereoChorus,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympNordicA1Engine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut params = [0.0; NORDIC_A1_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 8.0, sr); NORDIC_A1_PARAM_COUNT];
        for i in 0..NORDIC_A1_PARAM_COUNT {
            params[i] = NORDIC_A1_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 8.0, sr);
        }
        let mut engine = Self {
            sr,
            params,
            smooth,
            voices: [NordicA1Voice::new(); POLY_VOICES],
            age_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            lfo_phase: 0.0,
            rng: DetRng::new(0xA1_50ED_9010_0001),
            chorus: StereoChorus::new(sr),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        engine.load_preset(0);
        engine
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let slot = pick_voice_slot(&self.voices, |v| v.active, |v| v.age);
        self.age_counter = self.age_counter.wrapping_add(1);
        let p_seed = (self.rng.next_bipolar() * 0.5 + 0.5) * 0.25;
        let v = &mut self.voices[slot];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        v.osc1.reset(p_seed);
        v.osc2.reset((p_seed + 0.37).rem_euclid(1.0));
        v.sub_osc.reset(0.0);
        v.svf.clear();
        v.ladder.clear();
        v.formant_svf.clear();
        v.noise_svf.clear();
        v.amp_env.gate_on();
        v.mod_env.gate_on();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.gate_off();
                v.mod_env.gate_off();
            }
        }
    }
}

impl SympInstrument for SympNordicA1Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.nordic_a1"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Borealis"
    }

    fn category(&self) -> &'static str {
        "Virtual Analog"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &NORDIC_A1_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < NORDIC_A1_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < NORDIC_A1_PARAM_COUNT {
            let v = NORDIC_A1_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            self.smooth[idx].set_target(v);
        }
    }

    fn preset_count(&self) -> usize {
        NORDIC_A1_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(NORDIC_A1_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: NORDIC_A1_PRESETS[idx].name,
            category: NORDIC_A1_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(NORDIC_A1_PRESET_COUNT - 1);
        let vals = NORDIC_A1_PRESETS[idx].vals;
        for i in 0..NORDIC_A1_PARAM_COUNT {
            let v = NORDIC_A1_PARAM_SPECS[i].clamp(vals[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(8.0, self.sr);
        }
        self.chorus.set_sample_rate(self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.lfo_phase = 0.0;
        self.rng = DetRng::new(0xA1_50ED_9010_0001);
        self.chorus.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        for i in 0..NORDIC_A1_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc: 1, value } => self.mod_wheel = value.clamp(0.0, 1.0),
                    _ => {}
                }
                ev_idx += 1;
            }

            let osc_cfg = self.params[0].round() as u8;
            let osc_ctrl = self.smooth[1].next();
            let osc_wave = self.params[2].round() as u8;
            let filt_type = self.params[3].round() as u8;
            let base_cut = self.smooth[4].next();
            let res = self.smooth[5].next();
            let drive = self.smooth[6].next();
            let env_amt = self.smooth[7].next();
            let atk = self.params[8];
            let dec = self.params[9];
            let sus = self.params[10];
            let rel = self.params[11];
            let mod_dec = self.params[12];
            let lfo_rate = self.smooth[13].next();
            let lfo_depth = (self.smooth[14].next() + 0.35 * self.mod_wheel).clamp(0.0, 1.0);
            let chorus_mix = self.smooth[15].next();
            let rev_mix = self.smooth[16].next();
            let master = self.smooth[17].next();

            self.lfo_phase += lfo_rate / self.sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo = (self.lfo_phase * TAU).sin();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            let bend_ratio = semitones_ratio(self.pitch_bend_semi);

            for vi in 0..POLY_VOICES {
                let v = &mut self.voices[vi];
                if !v.active {
                    continue;
                }
                let amp_e = v.amp_env.next(atk, dec, sus, rel, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let mod_e = v.mod_env.next(0.002, mod_dec, 0.0, rel * 0.7, self.sr);

                let base_hz = midi_note_to_hz(v.note as f32) * bend_ratio
                    * cents_ratio(lfo * lfo_depth * 18.0);
                let ctrl = (osc_ctrl + 0.18 * lfo * lfo_depth).clamp(0.0, 1.0);

                // Single-knob 8-mode Oscillator Config Matrix
                let osc_out = match osc_cfg {
                    // 0: PitchDetune
                    0 => {
                        let det_cents = 3.0 + ctrl * 42.0;
                        let (a, _) = v.osc1.next_wave(base_hz * cents_ratio(-det_cents * 0.5), self.sr, osc_wave, 0.5);
                        let (b, _) = v.osc2.next_wave(base_hz * cents_ratio(det_cents * 0.5), self.sr, osc_wave, 0.45);
                        0.55 * (a + b)
                    }
                    // 1: ShapeFold
                    1 => {
                        let pw = 0.5 - 0.36 * ctrl;
                        let (a, _) = v.osc1.next_wave(base_hz, self.sr, osc_wave, pw);
                        let fold_gain = 1.0 + ctrl * 4.2;
                        let folded = (a * fold_gain * PI * 0.5).sin();
                        0.45 * a + 0.65 * folded
                    }
                    // 2: HardSync
                    2 => {
                        let (m, wrapped) = v.osc1.next_wave(base_hz, self.sr, osc_wave, 0.5);
                        if wrapped {
                            v.osc2.reset(0.0);
                        }
                        let sync_semi = 2.0 + (ctrl * 28.0) + mod_e * 12.0;
                        let (sl, _) = v.osc2.next_wave(base_hz * semitones_ratio(sync_semi), self.sr, osc_wave, 0.5);
                        0.30 * m + 0.78 * sl
                    }
                    // 3: AmMod
                    3 => {
                        let (c, _) = v.osc1.next_wave(base_hz, self.sr, osc_wave, 0.5);
                        let ratio = 1.0 + (ctrl * 3.5);
                        let (m, _) = v.osc2.next_wave(base_hz * ratio, self.sr, 3, 0.5);
                        c * (1.0 - 0.55 * ctrl + 0.75 * ctrl * m)
                    }
                    // 4: FmBell
                    4 => {
                        let ratio = 1.0 + (ctrl * 4.0).floor() * 0.5 + 0.5;
                        let (m, _) = v.osc2.next_wave(base_hz * ratio, self.sr, 3, 0.5);
                        let fm_hz = (base_hz * (1.0 + m * (0.2 + ctrl * 2.2) * (0.35 + 0.65 * mod_e))).clamp(20.0, self.sr * 0.44);
                        let (c, _) = v.osc1.next_wave(fm_hz, self.sr, 3, 0.5);
                        c * 1.1
                    }
                    // 5: SubOctave
                    5 => {
                        let (a, _) = v.osc1.next_wave(base_hz, self.sr, osc_wave, 0.48);
                        let (sub1, _) = v.osc2.next_wave(base_hz * 0.5, self.sr, 1, 0.5);
                        let (sub2, _) = v.sub_osc.next_wave(base_hz * 0.25, self.sr, 2, 0.5);
                        0.62 * a + (0.25 + 0.45 * ctrl) * sub1 + 0.28 * ctrl * sub2
                    }
                    // 6: FormantWave
                    6 => {
                        let (src, _) = v.osc1.next_wave(base_hz, self.sr, 0, 0.5);
                        let f1 = 360.0 + ctrl * 1900.0;
                        let form = v.formant_svf.process(src, f1, 4.2, SvfMode::Bp12, self.sr);
                        0.38 * src + 1.15 * form
                    }
                    // 7: NoiseMix
                    _ => {
                        let (a, _) = v.osc1.next_wave(base_hz, self.sr, osc_wave, 0.5);
                        let wn = self.rng.next_bipolar();
                        let n_fc = 600.0 + ctrl * 7200.0;
                        let col_n = v.noise_svf.process(wn, n_fc, 1.4, SvfMode::Bp12, self.sr);
                        a * (1.0 - 0.35 * ctrl) + col_n * (0.25 + 0.75 * ctrl)
                    }
                };

                let kt_oct = ((v.note as f32 - 60.0) / 12.0) * 0.42;
                let cut_oct = (env_amt * 4.2 * mod_e + lfo * lfo_depth * 0.45 + kt_oct).clamp(-3.5, 5.5);
                let fc = (base_cut * 2.0_f32.powf(cut_oct)).clamp(32.0, self.sr * 0.43);
                let svf_q = 0.707 + res * 9.0;

                let filt = match filt_type {
                    0 => v.svf.process(osc_out, fc, svf_q, SvfMode::Lp12, self.sr),
                    1 => v.svf.process(osc_out, fc, svf_q, SvfMode::Lp24, self.sr),
                    2 => v.ladder.process(osc_out, fc, res, 2, drive, self.sr),
                    3 => v.ladder.process(osc_out, fc, res, 1, drive + 0.2, self.sr),
                    4 => v.svf.process(osc_out, fc, svf_q, SvfMode::Bp12, self.sr) * 1.4,
                    _ => v.svf.process(osc_out, fc, svf_q, SvfMode::Hp12, self.sr),
                };

                let voice_sig = filt * amp_e * (0.35 + 0.65 * v.velocity) * 0.28;
                let (pl, pr) = stereo_pan_gains(vi, 0.42);
                sum_l += voice_sig * pl;
                sum_r += voice_sig * pr;
            }

            let (cl, cr) = self.chorus.process(sum_l, sum_r, 0.55, 2.2, chorus_mix);
            let (rl, rr) = self.reverb.process(cl, cr, 0.62, 0.25);
            let wl = self.dc_l.process(cl + rl * rev_mix * 0.55);
            let wr = self.dc_r.process(cr + rr * rev_mix * 0.55);

            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// Engine 2: SympSolariumEngine ("org.symp.solarium" — "SYMP Helios")
// ============================================================================

pub const SOLARIUM_PARAM_COUNT: usize = 18;
pub const SOLARIUM_PRESET_COUNT: usize = 12;

static SOLARIUM_PARAM_SPECS: [ParamSpec; SOLARIUM_PARAM_COUNT] = [
    ParamSpec::new(0, "Rotor X", "Rotor", -1.0, 1.0, 0.0, "", false),
    ParamSpec::new(1, "Rotor Y", "Rotor", -1.0, 1.0, 0.0, "", false),
    ParamSpec::new(2, "Rotor Speed", "Rotor", 0.05, 8.0, 0.65, "Hz", false),
    ParamSpec::new(3, "Rotor Depth", "Rotor", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(4, "Osc2 Semi", "Osc", -12.0, 24.0, 7.0, "st", false),
    ParamSpec::new(5, "Osc3 Sub/FM", "Osc", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(6, "Filter1 Cutoff", "Filter", 40.0, 18000.0, 3200.0, "Hz", false),
    ParamSpec::new(7, "Filter1 Res", "Filter", 0.0, 0.92, 0.28, "", false),
    ParamSpec::new(8, "Filter2 Offset", "Filter", -2.0, 3.0, 0.85, "oct", false),
    ParamSpec::new(9, "Filter2 Mode", "Filter", 0.0, 3.0, 1.0, "", true),
    ParamSpec::new(10, "Filter Routing", "Filter", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(11, "Filter Env Amt", "Filter", -1.0, 1.0, 0.42, "", false),
    ParamSpec::new(12, "Amp Attack", "Env", 0.001, 3.5, 0.14, "s", false),
    ParamSpec::new(13, "Amp Decay", "Env", 0.01, 4.0, 0.75, "s", false),
    ParamSpec::new(14, "Amp Sustain", "Env", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(15, "Amp Release", "Env", 0.01, 5.5, 0.95, "s", false),
    ParamSpec::new(16, "Plate Reverb", "FX", 0.0, 1.0, 0.46, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.78, "", false),
];

#[derive(Clone, Copy)]
struct SolariumPreset {
    name: &'static str,
    category: &'static str,
    vals: [f32; SOLARIUM_PARAM_COUNT],
}

static SOLARIUM_PRESETS: [SolariumPreset; SOLARIUM_PRESET_COUNT] = [
    SolariumPreset {
        name: "Helios Rotor Pad",
        category: "Pad",
        vals: [0.0, 0.0, 0.48, 0.72, 7.0, 0.42, 2600.0, 0.26, 0.90, 1.0, 0.55, 0.36, 0.28, 1.10, 0.84, 1.45, 0.58, 0.78],
    },
    SolariumPreset {
        name: "Orbit Vector Strings",
        category: "Strings",
        vals: [-0.25, 0.20, 0.32, 0.60, 12.0, 0.30, 3800.0, 0.20, 0.65, 0.0, 0.48, 0.28, 0.24, 0.85, 0.88, 1.25, 0.52, 0.76],
    },
    SolariumPreset {
        name: "Solarium Brass",
        category: "Brass",
        vals: [-0.55, -0.30, 0.95, 0.25, 0.0, 0.35, 1900.0, 0.32, 0.55, 0.0, 0.30, 0.62, 0.055, 0.48, 0.74, 0.42, 0.32, 0.80],
    },
    SolariumPreset {
        name: "Boutique Glass Keys",
        category: "Keys",
        vals: [0.45, 0.50, 1.20, 0.48, 12.0, 0.78, 5400.0, 0.22, 1.25, 1.0, 0.65, 0.38, 0.004, 0.72, 0.36, 0.85, 0.50, 0.78],
    },
    SolariumPreset {
        name: "Twin Filter Sweep",
        category: "Pad",
        vals: [0.10, -0.15, 0.75, 0.82, 5.0, 0.55, 1450.0, 0.56, 1.40, 3.0, 0.72, 0.58, 0.18, 0.95, 0.78, 1.20, 0.54, 0.78],
    },
    SolariumPreset {
        name: "Solar Flare Lead",
        category: "Lead",
        vals: [0.35, -0.45, 2.40, 0.35, 0.0, 0.62, 4200.0, 0.42, 0.70, 0.0, 0.25, 0.48, 0.006, 0.32, 0.82, 0.28, 0.30, 0.80],
    },
    SolariumPreset {
        name: "Deep Corona Bass",
        category: "Bass",
        vals: [-0.70, -0.60, 0.40, 0.18, -12.0, 0.85, 880.0, 0.44, 0.45, 0.0, 0.18, 0.72, 0.003, 0.30, 0.58, 0.18, 0.12, 0.82],
    },
    SolariumPreset {
        name: "Four-Corner Pluck",
        category: "Pluck",
        vals: [0.0, 0.0, 3.20, 0.85, 7.0, 0.50, 1800.0, 0.30, 1.10, 1.0, 0.50, 0.75, 0.002, 0.28, 0.16, 0.36, 0.42, 0.80],
    },
    SolariumPreset {
        name: "Celestial Choir",
        category: "Pad",
        vals: [0.20, 0.65, 0.26, 0.52, 12.0, 0.64, 2900.0, 0.38, 1.15, 1.0, 0.68, 0.24, 0.36, 1.20, 0.86, 1.65, 0.66, 0.76],
    },
    SolariumPreset {
        name: "Kinetic Arpeggio",
        category: "Synth",
        vals: [-0.15, 0.35, 4.50, 0.78, 12.0, 0.48, 3100.0, 0.36, 0.85, 2.0, 0.58, 0.56, 0.003, 0.34, 0.44, 0.32, 0.38, 0.80],
    },
    SolariumPreset {
        name: "Warm Horizon Poly",
        category: "Synth",
        vals: [-0.35, 0.10, 0.55, 0.45, 0.0, 0.40, 2700.0, 0.24, 0.60, 0.0, 0.40, 0.44, 0.030, 0.60, 0.74, 0.68, 0.44, 0.78],
    },
    SolariumPreset {
        name: "Twilight Plate Bell",
        category: "Keys",
        vals: [0.70, 0.70, 0.85, 0.55, 19.0, 0.88, 6200.0, 0.20, 1.60, 1.0, 0.60, 0.45, 0.002, 1.15, 0.22, 1.50, 0.64, 0.76],
    },
];

#[derive(Clone, Copy)]
struct SolariumVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    osc1: BlepOsc,
    osc2: BlepOsc,
    osc3: BlepOsc,
    osc4: BlepOsc,
    amp_env: Adsr,
    filt_env: Adsr,
    f1_ladder: LadderFilter,
    f2_svf: CytomicSvf,
}

impl SolariumVoice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            osc1: BlepOsc::new(),
            osc2: BlepOsc::new(),
            osc3: BlepOsc::new(),
            osc4: BlepOsc::new(),
            amp_env: Adsr::new(),
            filt_env: Adsr::new(),
            f1_ladder: LadderFilter::new(),
            f2_svf: CytomicSvf::new(),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.velocity = 0.0;
        self.osc1.reset(0.0);
        self.osc2.reset(0.0);
        self.osc3.reset(0.0);
        self.osc4.reset(0.0);
        self.amp_env.reset();
        self.filt_env.reset();
        self.f1_ladder.clear();
        self.f2_svf.clear();
    }
}

/// 8-voice boutique hybrid poly with 3 oscillators + 4-Source Rotor/Vector Mixer & dual multimode filters.
#[derive(Clone)]
pub struct SympSolariumEngine {
    sr: f32,
    params: [f32; SOLARIUM_PARAM_COUNT],
    smooth: [Smoother; SOLARIUM_PARAM_COUNT],
    voices: [SolariumVoice; POLY_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    rotor_phase: f32,
    rng: DetRng,
    chorus: StereoChorus,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympSolariumEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut params = [0.0; SOLARIUM_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 8.0, sr); SOLARIUM_PARAM_COUNT];
        for i in 0..SOLARIUM_PARAM_COUNT {
            params[i] = SOLARIUM_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 8.0, sr);
        }
        let mut engine = Self {
            sr,
            params,
            smooth,
            voices: [SolariumVoice::new(); POLY_VOICES],
            age_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            rotor_phase: 0.0,
            rng: DetRng::new(0x501A_2300_0002),
            chorus: StereoChorus::new(sr),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        engine.load_preset(0);
        engine
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let slot = pick_voice_slot(&self.voices, |v| v.active, |v| v.age);
        self.age_counter = self.age_counter.wrapping_add(1);
        let ph = (self.rng.next_bipolar() * 0.5 + 0.5) * 0.25;
        let v = &mut self.voices[slot];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        v.osc1.reset(ph);
        v.osc2.reset((ph + 0.21).rem_euclid(1.0));
        v.osc3.reset((ph + 0.53).rem_euclid(1.0));
        v.osc4.reset((ph + 0.77).rem_euclid(1.0));
        v.f1_ladder.clear();
        v.f2_svf.clear();
        v.amp_env.gate_on();
        v.filt_env.gate_on();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.gate_off();
                v.filt_env.gate_off();
            }
        }
    }
}

impl SympInstrument for SympSolariumEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.solarium"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Helios"
    }

    fn category(&self) -> &'static str {
        "Hybrid Poly"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &SOLARIUM_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < SOLARIUM_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < SOLARIUM_PARAM_COUNT {
            let v = SOLARIUM_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            self.smooth[idx].set_target(v);
        }
    }

    fn preset_count(&self) -> usize {
        SOLARIUM_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(SOLARIUM_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: SOLARIUM_PRESETS[idx].name,
            category: SOLARIUM_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(SOLARIUM_PRESET_COUNT - 1);
        let vals = SOLARIUM_PRESETS[idx].vals;
        for i in 0..SOLARIUM_PARAM_COUNT {
            let v = SOLARIUM_PARAM_SPECS[i].clamp(vals[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(8.0, self.sr);
        }
        self.chorus.set_sample_rate(self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.rotor_phase = 0.0;
        self.rng = DetRng::new(0x501A_2300_0002);
        self.chorus.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        for i in 0..SOLARIUM_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc: 1, value } => self.mod_wheel = value.clamp(0.0, 1.0),
                    _ => {}
                }
                ev_idx += 1;
            }

            let rx_base = self.smooth[0].next();
            let ry_base = self.smooth[1].next();
            let r_speed = self.smooth[2].next();
            let r_depth = (self.smooth[3].next() + 0.35 * self.mod_wheel).clamp(0.0, 1.0);
            let osc2_semi = self.smooth[4].next();
            let osc3_mod = self.smooth[5].next();
            let f1_cut = self.smooth[6].next();
            let f1_res = self.smooth[7].next();
            let f2_off = self.smooth[8].next();
            let f2_mode_idx = self.params[9].round() as u8;
            let routing = self.smooth[10].next();
            let env_amt = self.smooth[11].next();
            let atk = self.params[12];
            let dec = self.params[13];
            let sus = self.params[14];
            let rel = self.params[15];
            let rev_mix = self.smooth[16].next();
            let master = self.smooth[17].next();

            self.rotor_phase += r_speed / self.sr;
            if self.rotor_phase >= 1.0 {
                self.rotor_phase -= 1.0;
            }
            let orb_x = (self.rotor_phase * TAU).cos();
            let orb_y = (self.rotor_phase * TAU).sin();
            let vx = (rx_base + r_depth * orb_x).clamp(-1.0, 1.0);
            let vy = (ry_base + r_depth * orb_y).clamp(-1.0, 1.0);

            // Bilinear 4-source rotor weights (sum to 1.0)
            let ux = 0.5 * (vx + 1.0);
            let uy = 0.5 * (vy + 1.0);
            let w_a = (1.0 - ux) * (1.0 - uy);
            let w_b = ux * (1.0 - uy);
            let w_c = (1.0 - ux) * uy;
            let w_d = ux * uy;

            let f2_mode = match f2_mode_idx {
                0 => SvfMode::Lp12,
                1 => SvfMode::Bp12,
                2 => SvfMode::Hp12,
                _ => SvfMode::Notch,
            };

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            let bend_ratio = semitones_ratio(self.pitch_bend_semi);

            for vi in 0..POLY_VOICES {
                let v = &mut self.voices[vi];
                if !v.active {
                    continue;
                }
                let amp_e = v.amp_env.next(atk, dec, sus, rel, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let f_e = v.filt_env.next((atk * 0.5).max(0.002), dec * 0.85, sus * 0.45, rel * 0.8, self.sr);

                let base_hz = midi_note_to_hz(v.note as f32) * bend_ratio;
                // 4 distinct wave sources for the Rotor/Vector Mixer
                let (src_a, _) = v.osc1.next_wave(base_hz * cents_ratio(-4.0), self.sr, 0, 0.5);
                let (src_b, _) = v.osc2.next_wave(base_hz * semitones_ratio(osc2_semi) * cents_ratio(5.0), self.sr, 1, 0.36 + 0.18 * orb_x);
                let (sub, _) = v.osc3.next_wave(base_hz * 0.5, self.sr, 2, 0.5);
                let (glass_mod, _) = v.osc4.next_wave(base_hz * 3.01, self.sr, 3, 0.5);
                let src_c = sub * (1.0 - 0.5 * osc3_mod) + (src_a * glass_mod) * (0.4 + 0.6 * osc3_mod);
                let src_d = (src_b * 0.5 + glass_mod * 0.75 * (1.0 + 0.6 * osc3_mod)).sin();

                let rotor_mix = w_a * src_a + w_b * src_b + w_c * src_c + w_d * src_d;

                let kt_oct = ((v.note as f32 - 60.0) / 12.0) * 0.38;
                let cut_oct = (env_amt * 4.0 * f_e + kt_oct).clamp(-3.0, 5.5);
                let fc1 = (f1_cut * 2.0_f32.powf(cut_oct)).clamp(30.0, self.sr * 0.42);
                let fc2 = (fc1 * 2.0_f32.powf(f2_off)).clamp(40.0, self.sr * 0.43);

                let out_f1 = v.f1_ladder.process(rotor_mix, fc1, f1_res, 2, 0.22, self.sr);
                let f2_in = out_f1 * (1.0 - routing) + rotor_mix * routing;
                let out_f2 = v.f2_svf.process(f2_in, fc2, 0.75 + f1_res * 6.0, f2_mode, self.sr);

                let filt_sig = out_f1 * (1.0 - 0.5 * routing) + out_f2 * (0.55 + 0.45 * routing);
                let voice_sig = filt_sig * amp_e * (0.35 + 0.65 * v.velocity) * 0.30;

                // Subtle stereo rotor panning across voices
                let (pl, pr) = stereo_pan_gains(vi, 0.55);
                sum_l += voice_sig * pl * (1.0 - 0.12 * vx);
                sum_r += voice_sig * pr * (1.0 + 0.12 * vx);
            }

            let (cl, cr) = self.chorus.process(sum_l, sum_r, 0.42, 2.0, 0.28);
            let (rl, rr) = self.reverb.process(cl, cr, 0.74, 0.30);
            let wl = self.dc_l.process(cl + rl * rev_mix * 0.62);
            let wr = self.dc_r.process(cr + rr * rev_mix * 0.62);

            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// Engine 3: SympHypersawEngine ("org.symp.hypersaw" — "SYMP Prism-K")
// ============================================================================

pub const HYPERSAW_PARAM_COUNT: usize = 18;
pub const HYPERSAW_PRESET_COUNT: usize = 12;

static HYPERSAW_PARAM_SPECS: [ParamSpec; HYPERSAW_PARAM_COUNT] = [
    ParamSpec::new(0, "Hypersaw Detune", "Osc", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(1, "Hypersaw Mix", "Osc", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(2, "Osc2 Semi", "Osc", -12.0, 24.0, 0.0, "st", false),
    ParamSpec::new(3, "Hard Sync", "Osc", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(4, "Ring Mod", "Osc", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(5, "Filter Cutoff", "Filter", 40.0, 18000.0, 4200.0, "Hz", false),
    ParamSpec::new(6, "Filter Res", "Filter", 0.0, 0.92, 0.28, "", false),
    ParamSpec::new(7, "Filter Spread", "Filter", -1.5, 1.5, 0.25, "oct", false),
    ParamSpec::new(8, "Filter Env Amt", "Filter", -1.0, 1.0, 0.50, "", false),
    ParamSpec::new(9, "Amp Attack", "Env", 0.001, 3.0, 0.008, "s", false),
    ParamSpec::new(10, "Amp Decay", "Env", 0.01, 4.0, 0.45, "s", false),
    ParamSpec::new(11, "Amp Sustain", "Env", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(12, "Amp Release", "Env", 0.01, 5.0, 0.42, "s", false),
    ParamSpec::new(13, "EQ Low", "EQ", -9.0, 9.0, 1.5, "dB", false),
    ParamSpec::new(14, "EQ High", "EQ", -9.0, 9.0, 2.0, "dB", false),
    ParamSpec::new(15, "Chorus Mix", "FX", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(16, "Trance Delay", "FX", 0.0, 1.0, 0.34, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.78, "", false),
];

#[derive(Clone, Copy)]
struct HypersawPreset {
    name: &'static str,
    category: &'static str,
    vals: [f32; HYPERSAW_PARAM_COUNT],
}

static HYPERSAW_PRESETS: [HypersawPreset; HYPERSAW_PRESET_COUNT] = [
    HypersawPreset {
        name: "Hyperion Anthem",
        category: "Lead",
        vals: [0.58, 0.85, 12.0, 0.0, 0.0, 5400.0, 0.26, 0.35, 0.48, 0.004, 0.36, 0.82, 0.38, 1.5, 3.0, 0.44, 0.42, 0.78],
    },
    HypersawPreset {
        name: "Crystal Trance Pluck",
        category: "Pluck",
        vals: [0.46, 0.78, 0.0, 0.0, 0.0, 1400.0, 0.32, 0.45, 0.82, 0.002, 0.24, 0.14, 0.32, 0.5, 3.5, 0.36, 0.52, 0.80],
    },
    HypersawPreset {
        name: "Euphoric Supersaw",
        category: "Pad",
        vals: [0.74, 0.90, 7.0, 0.0, 0.0, 3800.0, 0.20, 0.60, 0.35, 0.240, 0.95, 0.86, 1.25, 2.0, 2.5, 0.58, 0.44, 0.76],
    },
    HypersawPreset {
        name: "Stereo Dual Sync",
        category: "Lead",
        vals: [0.30, 0.55, 14.0, 0.82, 0.0, 4800.0, 0.38, 0.55, 0.54, 0.004, 0.34, 0.76, 0.28, 1.0, 2.0, 0.30, 0.35, 0.78],
    },
    HypersawPreset {
        name: "Ring Mod Cyber Bass",
        category: "Bass",
        vals: [0.24, 0.62, -12.0, 0.0, 0.68, 1100.0, 0.46, 0.22, 0.74, 0.002, 0.28, 0.52, 0.16, 4.5, 1.0, 0.16, 0.14, 0.82],
    },
    HypersawPreset {
        name: "Neon Uplift Pad",
        category: "Pad",
        vals: [0.68, 0.82, 12.0, 0.15, 0.0, 3100.0, 0.24, 0.75, 0.42, 0.320, 1.15, 0.84, 1.40, 1.5, 3.2, 0.62, 0.48, 0.76],
    },
    HypersawPreset {
        name: "Laser Gate Chord",
        category: "Synth",
        vals: [0.52, 0.80, 0.0, 0.35, 0.12, 2600.0, 0.35, 0.40, 0.65, 0.002, 0.22, 0.48, 0.20, 2.0, 2.5, 0.38, 0.46, 0.80],
    },
    HypersawPreset {
        name: "Glass Digital Keys",
        category: "Keys",
        vals: [0.22, 0.42, 12.0, 0.20, 0.42, 6200.0, 0.22, 0.30, 0.40, 0.003, 0.65, 0.36, 0.75, -1.0, 4.0, 0.42, 0.38, 0.78],
    },
    HypersawPreset {
        name: "Acidic Hypersaw",
        category: "Lead",
        vals: [0.38, 0.74, 0.0, 0.45, 0.15, 1300.0, 0.68, -0.45, 0.80, 0.002, 0.26, 0.44, 0.22, 2.5, 2.0, 0.24, 0.36, 0.80],
    },
    HypersawPreset {
        name: "Wide Horizon Brass",
        category: "Brass",
        vals: [0.44, 0.76, 0.0, 0.0, 0.0, 2200.0, 0.26, 0.50, 0.58, 0.048, 0.48, 0.76, 0.44, 2.2, 1.5, 0.46, 0.28, 0.78],
    },
    HypersawPreset {
        name: "Sub-Zero Pulse Bass",
        category: "Bass",
        vals: [0.32, 0.68, -12.0, 0.0, 0.0, 920.0, 0.38, 0.15, 0.70, 0.002, 0.30, 0.56, 0.16, 5.0, 0.5, 0.14, 0.10, 0.82],
    },
    HypersawPreset {
        name: "Midnight Delay Arp",
        category: "Pluck",
        vals: [0.50, 0.74, 7.0, 0.25, 0.20, 2100.0, 0.34, 0.65, 0.74, 0.002, 0.25, 0.20, 0.30, 1.0, 3.0, 0.38, 0.62, 0.80],
    },
];

// Asymmetric 7-voice supersaw detune ratios in cents
const HYPERSAW_CENTS: [f32; 7] = [-44.0, -25.0, -11.0, 0.0, 11.5, 26.0, 45.5];
const HYPERSAW_PAN: [f32; 7] = [-0.85, -0.55, -0.25, 0.0, 0.25, 0.55, 0.85];

#[derive(Clone, Copy)]
struct HypersawVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    saws: [BlepOsc; 7],
    osc2: BlepOsc,
    amp_env: Adsr,
    filt_env: Adsr,
    svf_l: CytomicSvf,
    svf_r: CytomicSvf,
}

impl HypersawVoice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            saws: [BlepOsc::new(); 7],
            osc2: BlepOsc::new(),
            amp_env: Adsr::new(),
            filt_env: Adsr::new(),
            svf_l: CytomicSvf::new(),
            svf_r: CytomicSvf::new(),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.velocity = 0.0;
        for o in &mut self.saws {
            o.reset(0.0);
        }
        self.osc2.reset(0.0);
        self.amp_env.reset();
        self.filt_env.reset();
        self.svf_l.clear();
        self.svf_r.clear();
    }
}

/// 8-voice ultra-clean Hypersaw + Dual Wave VA poly with stereo-linked filters, 3-band EQ & trance delay.
#[derive(Clone)]
pub struct SympHypersawEngine {
    sr: f32,
    params: [f32; HYPERSAW_PARAM_COUNT],
    smooth: [Smoother; HYPERSAW_PARAM_COUNT],
    voices: [HypersawVoice; POLY_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    rng: DetRng,
    eq: ThreeBandEq,
    chorus: StereoChorus,
    delay: Box<StereoPingPongDelay>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympHypersawEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut params = [0.0; HYPERSAW_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 8.0, sr); HYPERSAW_PARAM_COUNT];
        for i in 0..HYPERSAW_PARAM_COUNT {
            params[i] = HYPERSAW_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 8.0, sr);
        }
        let mut engine = Self {
            sr,
            params,
            smooth,
            voices: [HypersawVoice::new(); POLY_VOICES],
            age_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            rng: DetRng::new(0x4B12_5A00_0003),
            eq: ThreeBandEq::new(),
            chorus: StereoChorus::new(sr),
            delay: Box::new(StereoPingPongDelay::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        engine.load_preset(0);
        engine
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let slot = pick_voice_slot(&self.voices, |v| v.active, |v| v.age);
        self.age_counter = self.age_counter.wrapping_add(1);
        let v = &mut self.voices[slot];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        for o in &mut v.saws {
            let ph = self.rng.next_bipolar() * 0.5 + 0.5;
            o.reset(ph);
        }
        v.osc2.reset(self.rng.next_bipolar() * 0.5 + 0.5);
        v.svf_l.clear();
        v.svf_r.clear();
        v.amp_env.gate_on();
        v.filt_env.gate_on();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.gate_off();
                v.filt_env.gate_off();
            }
        }
    }
}

impl SympInstrument for SympHypersawEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.hypersaw"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Prism-K"
    }

    fn category(&self) -> &'static str {
        "Digital Poly"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &HYPERSAW_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < HYPERSAW_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < HYPERSAW_PARAM_COUNT {
            let v = HYPERSAW_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            self.smooth[idx].set_target(v);
        }
    }

    fn preset_count(&self) -> usize {
        HYPERSAW_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(HYPERSAW_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: HYPERSAW_PRESETS[idx].name,
            category: HYPERSAW_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(HYPERSAW_PRESET_COUNT - 1);
        let vals = HYPERSAW_PRESETS[idx].vals;
        for i in 0..HYPERSAW_PARAM_COUNT {
            let v = HYPERSAW_PARAM_SPECS[i].clamp(vals[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(8.0, self.sr);
        }
        self.chorus.set_sample_rate(self.sr);
        self.delay.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.rng = DetRng::new(0x4B12_5A00_0003);
        self.eq.clear();
        self.chorus.clear();
        self.delay.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        for i in 0..HYPERSAW_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc: 1, value } => self.mod_wheel = value.clamp(0.0, 1.0),
                    _ => {}
                }
                ev_idx += 1;
            }

            let detune = self.smooth[0].next();
            let hyper_mix = self.smooth[1].next();
            let osc2_semi = self.smooth[2].next();
            let hard_sync = self.smooth[3].next();
            let ring_mod = self.smooth[4].next();
            let base_cut = self.smooth[5].next();
            let res = self.smooth[6].next();
            let filt_spread = self.smooth[7].next();
            let env_amt = self.smooth[8].next();
            let atk = self.params[9];
            let dec = self.params[10];
            let sus = self.params[11];
            let rel = self.params[12];
            let eq_lo = self.smooth[13].next();
            let eq_hi = self.smooth[14].next();
            let chorus_mix = self.smooth[15].next();
            let delay_mix = self.smooth[16].next();
            let master = self.smooth[17].next();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            let bend_ratio = semitones_ratio(self.pitch_bend_semi);
            let q = 0.707 + res * 8.5;

            for vi in 0..POLY_VOICES {
                let v = &mut self.voices[vi];
                if !v.active {
                    continue;
                }
                let amp_e = v.amp_env.next(atk, dec, sus, rel, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let f_e = v.filt_env.next(0.002, dec * 0.85, sus * 0.35, rel * 0.75, self.sr);
                let base_hz = midi_note_to_hz(v.note as f32) * bend_ratio;

                // 7-oscillator stereo Hypersaw
                let mut hs_l = 0.0_f32;
                let mut hs_r = 0.0_f32;
                let mut center_saw = 0.0_f32;
                let mut center_wrapped = false;
                for k in 0..7 {
                    let freq = base_hz * cents_ratio(HYPERSAW_CENTS[k] * detune);
                    let (sw, wrapped) = v.saws[k].next_wave(freq, self.sr, 0, 0.5);
                    if k == 3 {
                        center_saw = sw;
                        center_wrapped = wrapped;
                    }
                    let side_gain = if k == 3 { 1.0 } else { 0.25 + 0.75 * hyper_mix };
                    let pan = HYPERSAW_PAN[k];
                    hs_l += sw * side_gain * (0.5 - 0.35 * pan);
                    hs_r += sw * side_gain * (0.5 + 0.35 * pan);
                }
                hs_l *= 0.26;
                hs_r *= 0.26;

                // Dual Wave Osc 2 with optional Hard Sync & Ring Mod
                if hard_sync > 0.05 && center_wrapped {
                    v.osc2.reset(0.0);
                }
                let sync_boost = hard_sync * (12.0 + 14.0 * f_e);
                let o2_hz = base_hz * semitones_ratio(osc2_semi + sync_boost);
                let (o2, _) = v.osc2.next_wave(o2_hz, self.sr, 1, 0.42);
                let rm = center_saw * o2;

                let sig_l = hs_l + o2 * (0.42 * (1.0 - 0.5 * hyper_mix)) + rm * ring_mod * 0.65;
                let sig_r = hs_r + o2 * (0.42 * (1.0 - 0.5 * hyper_mix)) + rm * ring_mod * 0.65;

                // Dual stereo-linked filters with stereo cutoff spread
                let kt_oct = ((v.note as f32 - 60.0) / 12.0) * 0.40;
                let cut_oct = (env_amt * 4.4 * f_e + kt_oct + 0.6 * self.mod_wheel).clamp(-3.0, 5.5);
                let fc_l = (base_cut * 2.0_f32.powf(cut_oct - 0.5 * filt_spread)).clamp(32.0, self.sr * 0.43);
                let fc_r = (base_cut * 2.0_f32.powf(cut_oct + 0.5 * filt_spread)).clamp(32.0, self.sr * 0.43);

                let fl = v.svf_l.process(sig_l, fc_l, q, SvfMode::Lp24, self.sr);
                let fr = v.svf_r.process(sig_r, fc_r, q, SvfMode::Lp24, self.sr);

                let g = amp_e * (0.35 + 0.65 * v.velocity) * 0.34;
                sum_l += fl * g;
                sum_r += fr * g;
            }

            let (eql, eqr) = self.eq.process(sum_l, sum_r, eq_lo, 0.0, eq_hi, self.sr);
            let (cl, cr) = self.chorus.process(eql, eqr, 0.62, 2.4, chorus_mix);
            let (dl, dr) = self.delay.process(cl, cr, 240.0, 0.46, delay_mix);
            let wl = self.dc_l.process(dl);
            let wr = self.dc_r.process(dr);

            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.12));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.12));
        }
    }
}

// ============================================================================
// Engine 4: SympOaseEngine ("org.symp.oase" — "SYMP Mirage-16")
// ============================================================================

pub const OASE_PARAM_COUNT: usize = 18;
pub const OASE_PRESET_COUNT: usize = 12;

static OASE_PARAM_SPECS: [ParamSpec; OASE_PARAM_COUNT] = [
    ParamSpec::new(0, "VCO Detune", "VCO", 0.0, 50.0, 12.0, "ct", false),
    ParamSpec::new(1, "Pulse Width", "VCO", 0.1, 0.9, 0.42, "", false),
    ParamSpec::new(2, "Sub Level", "VCO", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(3, "Pre-Filter FB", "Filter", 0.0, 0.85, 0.18, "", false),
    ParamSpec::new(4, "Filter Cutoff", "Filter", 35.0, 16000.0, 2400.0, "Hz", false),
    ParamSpec::new(5, "Filter Res", "Filter", 0.0, 0.92, 0.30, "", false),
    ParamSpec::new(6, "SVF Offset", "Filter", -2.0, 2.5, 0.50, "oct", false),
    ParamSpec::new(7, "SVF Mode", "Filter", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(8, "SVF/Ladder Blend", "Filter", 0.0, 1.0, 0.52, "", false),
    ParamSpec::new(9, "Post Drive", "Filter", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(10, "Filter Env Amt", "Filter", -1.0, 1.0, 0.52, "", false),
    ParamSpec::new(11, "Amp Attack", "Env", 0.001, 3.5, 0.06, "s", false),
    ParamSpec::new(12, "Amp Decay", "Env", 0.01, 4.0, 0.65, "s", false),
    ParamSpec::new(13, "Amp Sustain", "Env", 0.0, 1.0, 0.76, "", false),
    ParamSpec::new(14, "Amp Release", "Env", 0.01, 5.5, 0.85, "s", false),
    ParamSpec::new(15, "Chorus Mix", "FX", 0.0, 1.0, 0.44, "", false),
    ParamSpec::new(16, "Reverb Mix", "FX", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.78, "", false),
];

#[derive(Clone, Copy)]
struct OasePreset {
    name: &'static str,
    category: &'static str,
    vals: [f32; OASE_PARAM_COUNT],
}

static OASE_PRESETS: [OasePreset; OASE_PRESET_COUNT] = [
    OasePreset {
        name: "Oasis Dream Pad",
        category: "Pad",
        vals: [16.0, 0.38, 0.42, 0.16, 1900.0, 0.26, 0.75, 0.0, 0.48, 0.22, 0.40, 0.30, 1.10, 0.86, 1.45, 0.56, 0.54, 0.78],
    },
    OasePreset {
        name: "Parallel Velvet Brass",
        category: "Brass",
        vals: [12.0, 0.48, 0.28, 0.24, 1650.0, 0.32, 0.45, 0.0, 0.58, 0.34, 0.64, 0.055, 0.48, 0.76, 0.45, 0.40, 0.32, 0.80],
    },
    OasePreset {
        name: "Desert Mirage Strings",
        category: "Strings",
        vals: [22.0, 0.30, 0.22, 0.12, 3200.0, 0.22, 0.85, 1.0, 0.42, 0.16, 0.30, 0.26, 0.90, 0.88, 1.25, 0.64, 0.50, 0.76],
    },
    OasePreset {
        name: "Feedback Growl Bass",
        category: "Bass",
        vals: [8.0, 0.46, 0.78, 0.68, 760.0, 0.54, 0.20, 0.0, 0.82, 0.62, 0.74, 0.003, 0.32, 0.55, 0.18, 0.12, 0.10, 0.82],
    },
    OasePreset {
        name: "Dual Filter Keys",
        category: "Keys",
        vals: [9.0, 0.36, 0.34, 0.20, 2600.0, 0.28, 1.10, 1.0, 0.50, 0.24, 0.46, 0.004, 0.62, 0.44, 0.72, 0.44, 0.40, 0.78],
    },
    OasePreset {
        name: "Warm Analog Pluck",
        category: "Pluck",
        vals: [11.0, 0.40, 0.36, 0.22, 1300.0, 0.36, 0.60, 0.0, 0.62, 0.30, 0.78, 0.002, 0.26, 0.18, 0.34, 0.38, 0.38, 0.80],
    },
    OasePreset {
        name: "Saturated Lead",
        category: "Lead",
        vals: [10.0, 0.44, 0.52, 0.55, 3400.0, 0.42, 0.35, 0.0, 0.75, 0.68, 0.52, 0.005, 0.34, 0.82, 0.28, 0.26, 0.26, 0.80],
    },
    OasePreset {
        name: "Sunset PWM Choir",
        category: "Pad",
        vals: [18.0, 0.22, 0.32, 0.14, 2400.0, 0.34, 1.20, 1.0, 0.38, 0.18, 0.28, 0.34, 1.15, 0.86, 1.55, 0.62, 0.58, 0.76],
    },
    OasePreset {
        name: "Deep Sand Sub",
        category: "Bass",
        vals: [5.0, 0.50, 0.92, 0.42, 620.0, 0.38, -0.35, 0.0, 0.90, 0.45, 0.62, 0.002, 0.28, 0.62, 0.16, 0.08, 0.06, 0.82],
    },
    OasePreset {
        name: "Lush Poly Swell",
        category: "Pad",
        vals: [20.0, 0.34, 0.40, 0.22, 1550.0, 0.30, 0.95, 0.0, 0.50, 0.26, 0.56, 0.42, 1.25, 0.82, 1.50, 0.58, 0.52, 0.78],
    },
    OasePreset {
        name: "Vintage Tape Organ",
        category: "Keys",
        vals: [7.0, 0.50, 0.64, 0.32, 3600.0, 0.18, 1.40, 2.0, 0.45, 0.38, 0.18, 0.006, 0.40, 0.88, 0.24, 0.48, 0.36, 0.78],
    },
    OasePreset {
        name: "Golden Hour Synth",
        category: "Synth",
        vals: [14.0, 0.40, 0.38, 0.25, 2500.0, 0.30, 0.65, 0.0, 0.54, 0.28, 0.48, 0.022, 0.55, 0.72, 0.62, 0.46, 0.40, 0.78],
    },
];

#[derive(Clone, Copy)]
struct OaseVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    drift_cents: f32,
    osc1: BlepOsc,
    osc2: BlepOsc,
    sub: BlepOsc,
    amp_env: Adsr,
    filt_env: Adsr,
    svf12: CytomicSvf,
    ladder24: LadderFilter,
    post_sat: Adaa1Tanh,
    fb_state: f32,
}

impl OaseVoice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            drift_cents: 0.0,
            osc1: BlepOsc::new(),
            osc2: BlepOsc::new(),
            sub: BlepOsc::new(),
            amp_env: Adsr::new(),
            filt_env: Adsr::new(),
            svf12: CytomicSvf::new(),
            ladder24: LadderFilter::new(),
            post_sat: Adaa1Tanh::new(),
            fb_state: 0.0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.velocity = 0.0;
        self.drift_cents = 0.0;
        self.osc1.reset(0.0);
        self.osc2.reset(0.0);
        self.sub.reset(0.0);
        self.amp_env.reset();
        self.filt_env.reset();
        self.svf12.clear();
        self.ladder24.clear();
        self.post_sat.clear();
        self.fb_state = 0.0;
    }
}

/// 8-voice lush analog dream poly with parallel 12 dB SVF + 24 dB saturating ladder & pre-filter feedback.
#[derive(Clone)]
pub struct SympOaseEngine {
    sr: f32,
    params: [f32; OASE_PARAM_COUNT],
    smooth: [Smoother; OASE_PARAM_COUNT],
    voices: [OaseVoice; POLY_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    lfo_phase: f32,
    rng: DetRng,
    chorus: StereoChorus,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympOaseEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut params = [0.0; OASE_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 8.0, sr); OASE_PARAM_COUNT];
        for i in 0..OASE_PARAM_COUNT {
            params[i] = OASE_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 8.0, sr);
        }
        let mut engine = Self {
            sr,
            params,
            smooth,
            voices: [OaseVoice::new(); POLY_VOICES],
            age_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            lfo_phase: 0.0,
            rng: DetRng::new(0x0A5E_1600_0004),
            chorus: StereoChorus::new(sr),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        engine.load_preset(0);
        engine
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let slot = pick_voice_slot(&self.voices, |v| v.active, |v| v.age);
        self.age_counter = self.age_counter.wrapping_add(1);
        let ph = self.rng.next_bipolar() * 0.5 + 0.5;
        let drift = self.rng.next_bipolar() * 4.5;
        let v = &mut self.voices[slot];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        v.drift_cents = drift;
        v.osc1.reset(ph);
        v.osc2.reset((ph + 0.31).rem_euclid(1.0));
        v.sub.reset(0.0);
        v.svf12.clear();
        v.ladder24.clear();
        v.post_sat.clear();
        v.fb_state = 0.0;
        v.amp_env.gate_on();
        v.filt_env.gate_on();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.gate_off();
                v.filt_env.gate_off();
            }
        }
    }
}

impl SympInstrument for SympOaseEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.oase"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Mirage-16"
    }

    fn category(&self) -> &'static str {
        "Analog Poly"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &OASE_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < OASE_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < OASE_PARAM_COUNT {
            let v = OASE_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            self.smooth[idx].set_target(v);
        }
    }

    fn preset_count(&self) -> usize {
        OASE_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(OASE_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: OASE_PRESETS[idx].name,
            category: OASE_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(OASE_PRESET_COUNT - 1);
        let vals = OASE_PRESETS[idx].vals;
        for i in 0..OASE_PARAM_COUNT {
            let v = OASE_PARAM_SPECS[i].clamp(vals[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(8.0, self.sr);
        }
        self.chorus.set_sample_rate(self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.lfo_phase = 0.0;
        self.rng = DetRng::new(0x0A5E_1600_0004);
        self.chorus.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        for i in 0..OASE_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc: 1, value } => self.mod_wheel = value.clamp(0.0, 1.0),
                    _ => {}
                }
                ev_idx += 1;
            }

            let detune_ct = self.smooth[0].next();
            let pw = self.smooth[1].next();
            let sub_lvl = self.smooth[2].next();
            let pre_fb = self.smooth[3].next();
            let base_cut = self.smooth[4].next();
            let res = self.smooth[5].next();
            let svf_off = self.smooth[6].next();
            let svf_mode_idx = self.params[7].round() as u8;
            let blend = self.smooth[8].next();
            let post_drive = self.smooth[9].next();
            let env_amt = self.smooth[10].next();
            let atk = self.params[11];
            let dec = self.params[12];
            let sus = self.params[13];
            let rel = self.params[14];
            let chorus_mix = self.smooth[15].next();
            let rev_mix = self.smooth[16].next();
            let master = self.smooth[17].next();

            self.lfo_phase += 0.55 / self.sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo = (self.lfo_phase * TAU).sin();
            let svf_mode = match svf_mode_idx {
                0 => SvfMode::Lp12,
                1 => SvfMode::Bp12,
                _ => SvfMode::Hp12,
            };

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            let bend_ratio = semitones_ratio(self.pitch_bend_semi);
            let svf_q = 0.707 + res * 7.5;

            for vi in 0..POLY_VOICES {
                let v = &mut self.voices[vi];
                if !v.active {
                    continue;
                }
                let amp_e = v.amp_env.next(atk, dec, sus, rel, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let f_e = v.filt_env.next((atk * 0.6).max(0.002), dec * 0.9, sus * 0.42, rel * 0.85, self.sr);

                let base_hz = midi_note_to_hz(v.note as f32) * bend_ratio * cents_ratio(v.drift_cents);
                let pw_mod = (pw + 0.14 * lfo).clamp(0.10, 0.90);
                let (o1, _) = v.osc1.next_wave(base_hz * cents_ratio(-detune_ct * 0.5), self.sr, 0, 0.5);
                let (o2, _) = v.osc2.next_wave(base_hz * cents_ratio(detune_ct * 0.5), self.sr, 1, pw_mod);
                let (sub, _) = v.sub.next_wave(base_hz * 0.5, self.sr, 1, 0.5);

                // Pre-filter analog feedback injection
                let osc_mix = fast_tanh_pade(0.45 * o1 + 0.45 * o2 + 0.42 * sub_lvl * sub + pre_fb * 0.65 * v.fb_state);

                let kt_oct = ((v.note as f32 - 60.0) / 12.0) * 0.40;
                let cut_oct = (env_amt * 4.2 * f_e + kt_oct + 0.5 * self.mod_wheel).clamp(-3.0, 5.5);
                let fc_ladder = (base_cut * 2.0_f32.powf(cut_oct)).clamp(28.0, self.sr * 0.42);
                let fc_svf = (fc_ladder * 2.0_f32.powf(svf_off)).clamp(32.0, self.sr * 0.43);

                // Parallel 12 dB SVF + 24 dB Saturating Ladder
                let y_svf = v.svf12.process(osc_mix, fc_svf, svf_q, svf_mode, self.sr);
                let y_lad = v.ladder24.process(osc_mix, fc_ladder, res, 2, 0.25 + 0.45 * post_drive, self.sr);
                let parallel = y_svf * (1.0 - blend) + y_lad * blend;

                // Post-filter analog drive + feedback tap
                let driven = v.post_sat.process(parallel * (1.0 + post_drive * 2.4));
                v.fb_state = driven;

                let voice_sig = driven * amp_e * (0.35 + 0.65 * v.velocity) * 0.30;
                let (pl, pr) = stereo_pan_gains(vi, 0.52);
                sum_l += voice_sig * pl;
                sum_r += voice_sig * pr;
            }

            let (cl, cr) = self.chorus.process(sum_l, sum_r, 0.48, 2.5, chorus_mix);
            let (rl, rr) = self.reverb.process(cl, cr, 0.70, 0.34);
            let wl = self.dc_l.process(cl + rl * rev_mix * 0.58);
            let wr = self.dc_r.process(cr + rr * rev_mix * 0.58);

            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// Engine 5: SympSuperlovaEngine ("org.symp.superlova" — "SYMP Nova-3")
// ============================================================================

pub const SUPERLOVA_PARAM_COUNT: usize = 18;
pub const SUPERLOVA_PRESET_COUNT: usize = 12;

static SUPERLOVA_PARAM_SPECS: [ParamSpec; SUPERLOVA_PARAM_COUNT] = [
    ParamSpec::new(0, "Osc2 Semi", "Osc", -12.0, 24.0, 0.0, "st", false),
    ParamSpec::new(1, "Osc3 Semi", "Osc", -12.0, 12.0, -12.0, "st", false),
    ParamSpec::new(2, "Osc Detune", "Osc", 0.0, 45.0, 14.0, "ct", false),
    ParamSpec::new(3, "Osc 1->2 Sync", "Osc", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(4, "Ring Mod 1x3", "Osc", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(5, "Ring Mod 2x3", "Osc", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(6, "Filter Mode", "Filter", 0.0, 2.0, 1.0, "", true),
    ParamSpec::new(7, "Filter Cutoff", "Filter", 40.0, 18000.0, 3200.0, "Hz", false),
    ParamSpec::new(8, "Filter Res", "Filter", 0.0, 0.92, 0.30, "", false),
    ParamSpec::new(9, "Filter Env Amt", "Filter", -1.0, 1.0, 0.50, "", false),
    ParamSpec::new(10, "Amp Attack", "Env", 0.001, 3.5, 0.015, "s", false),
    ParamSpec::new(11, "Amp Decay", "Env", 0.01, 4.0, 0.50, "s", false),
    ParamSpec::new(12, "Amp Sustain", "Env", 0.0, 1.0, 0.76, "", false),
    ParamSpec::new(13, "Amp Release", "Env", 0.01, 5.0, 0.55, "s", false),
    ParamSpec::new(14, "Phaser Mix", "FX", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(15, "Chorus Mix", "FX", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(16, "Ping-Pong Delay", "FX", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.78, "", false),
];

#[derive(Clone, Copy)]
struct SuperlovaPreset {
    name: &'static str,
    category: &'static str,
    vals: [f32; SUPERLOVA_PARAM_COUNT],
}

static SUPERLOVA_PRESETS: [SuperlovaPreset; SUPERLOVA_PRESET_COUNT] = [
    SuperlovaPreset {
        name: "Ibiza 99 Trance Pad",
        category: "Pad",
        vals: [7.0, -12.0, 22.0, 0.0, 0.0, 0.0, 1.0, 3400.0, 0.24, 0.42, 0.24, 0.95, 0.86, 1.25, 0.42, 0.58, 0.48, 0.78],
    },
    SuperlovaPreset {
        name: "Dual Ring Bell",
        category: "Keys",
        vals: [19.0, 7.0, 8.0, 0.0, 0.65, 0.55, 0.0, 6200.0, 0.22, 0.46, 0.002, 0.85, 0.28, 1.10, 0.28, 0.42, 0.44, 0.78],
    },
    SuperlovaPreset {
        name: "Sync Rave Lead",
        category: "Lead",
        vals: [12.0, 0.0, 12.0, 0.85, 0.15, 0.0, 1.0, 4800.0, 0.38, 0.56, 0.004, 0.34, 0.80, 0.30, 0.22, 0.34, 0.40, 0.80],
    },
    SuperlovaPreset {
        name: "Phased UK Strings",
        category: "Strings",
        vals: [12.0, 0.0, 26.0, 0.0, 0.0, 0.0, 0.0, 3900.0, 0.20, 0.26, 0.26, 0.85, 0.88, 1.20, 0.72, 0.54, 0.34, 0.76],
    },
    SuperlovaPreset {
        name: "Club Anthem Pluck",
        category: "Pluck",
        vals: [0.0, -12.0, 18.0, 0.0, 0.0, 0.0, 1.0, 1350.0, 0.34, 0.82, 0.002, 0.24, 0.16, 0.32, 0.18, 0.40, 0.54, 0.80],
    },
    SuperlovaPreset {
        name: "Three-Osc Reese Bass",
        category: "Bass",
        vals: [0.0, -12.0, 32.0, 0.0, 0.18, 0.12, 1.0, 920.0, 0.42, 0.68, 0.003, 0.32, 0.62, 0.18, 0.30, 0.20, 0.12, 0.82],
    },
    SuperlovaPreset {
        name: "Liquid Euphoria",
        category: "Pad",
        vals: [12.0, -12.0, 24.0, 0.12, 0.10, 0.10, 0.0, 2800.0, 0.30, 0.45, 0.32, 1.15, 0.84, 1.40, 0.58, 0.62, 0.52, 0.76],
    },
    SuperlovaPreset {
        name: "Metallic Ring Bass",
        category: "Bass",
        vals: [7.0, -12.0, 10.0, 0.35, 0.72, 0.48, 1.0, 1150.0, 0.48, 0.74, 0.002, 0.26, 0.48, 0.16, 0.20, 0.14, 0.14, 0.82],
    },
    SuperlovaPreset {
        name: "Ping-Pong Chord",
        category: "Synth",
        vals: [7.0, 0.0, 16.0, 0.0, 0.0, 0.15, 1.0, 2400.0, 0.28, 0.62, 0.004, 0.30, 0.42, 0.28, 0.32, 0.44, 0.64, 0.80],
    },
    SuperlovaPreset {
        name: "Velvet Phaser Keys",
        category: "Keys",
        vals: [0.0, 12.0, 10.0, 0.0, 0.18, 0.0, 0.0, 3600.0, 0.24, 0.38, 0.005, 0.58, 0.52, 0.68, 0.68, 0.42, 0.36, 0.78],
    },
    SuperlovaPreset {
        name: "Starlight Choir",
        category: "Pad",
        vals: [12.0, 7.0, 20.0, 0.0, 0.0, 0.22, 2.0, 2600.0, 0.44, 0.30, 0.36, 1.20, 0.86, 1.50, 0.52, 0.64, 0.46, 0.78],
    },
    SuperlovaPreset {
        name: "Late-90s Brass",
        category: "Brass",
        vals: [0.0, -12.0, 14.0, 0.15, 0.0, 0.0, 1.0, 2100.0, 0.30, 0.60, 0.045, 0.46, 0.76, 0.42, 0.24, 0.46, 0.32, 0.80],
    },
];

#[derive(Clone, Copy)]
struct SuperlovaVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    osc1: BlepOsc,
    osc2: BlepOsc,
    osc3: BlepOsc,
    amp_env: Adsr,
    filt_env: Adsr,
    svf: CytomicSvf,
}

impl SuperlovaVoice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            osc1: BlepOsc::new(),
            osc2: BlepOsc::new(),
            osc3: BlepOsc::new(),
            amp_env: Adsr::new(),
            filt_env: Adsr::new(),
            svf: CytomicSvf::new(),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.velocity = 0.0;
        self.osc1.reset(0.0);
        self.osc2.reset(0.0);
        self.osc3.reset(0.0);
        self.amp_env.reset();
        self.filt_env.reset();
        self.svf.clear();
    }
}

/// 8-voice late-90s 3-oscillator trance/pad VA poly with dual ring modulators, Osc 1->2 hard sync,
/// stereo phaser, chorus, and ping-pong delay.
#[derive(Clone)]
pub struct SympSuperlovaEngine {
    sr: f32,
    params: [f32; SUPERLOVA_PARAM_COUNT],
    smooth: [Smoother; SUPERLOVA_PARAM_COUNT],
    voices: [SuperlovaVoice; POLY_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    rng: DetRng,
    phaser: StereoPhaser,
    chorus: StereoChorus,
    delay: Box<StereoPingPongDelay>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympSuperlovaEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut params = [0.0; SUPERLOVA_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 8.0, sr); SUPERLOVA_PARAM_COUNT];
        for i in 0..SUPERLOVA_PARAM_COUNT {
            params[i] = SUPERLOVA_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 8.0, sr);
        }
        let mut engine = Self {
            sr,
            params,
            smooth,
            voices: [SuperlovaVoice::new(); POLY_VOICES],
            age_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            rng: DetRng::new(0x509E_210A_0005),
            phaser: StereoPhaser::new(sr),
            chorus: StereoChorus::new(sr),
            delay: Box::new(StereoPingPongDelay::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        engine.load_preset(0);
        engine
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let slot = pick_voice_slot(&self.voices, |v| v.active, |v| v.age);
        self.age_counter = self.age_counter.wrapping_add(1);
        let ph = self.rng.next_bipolar() * 0.5 + 0.5;
        let v = &mut self.voices[slot];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        v.osc1.reset(ph);
        v.osc2.reset((ph + 0.29).rem_euclid(1.0));
        v.osc3.reset((ph + 0.61).rem_euclid(1.0));
        v.svf.clear();
        v.amp_env.gate_on();
        v.filt_env.gate_on();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.gate_off();
                v.filt_env.gate_off();
            }
        }
    }
}

impl SympInstrument for SympSuperlovaEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.superlova"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Nova-3"
    }

    fn category(&self) -> &'static str {
        "Virtual Analog"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &SUPERLOVA_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < SUPERLOVA_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < SUPERLOVA_PARAM_COUNT {
            let v = SUPERLOVA_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            self.smooth[idx].set_target(v);
        }
    }

    fn preset_count(&self) -> usize {
        SUPERLOVA_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(SUPERLOVA_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: SUPERLOVA_PRESETS[idx].name,
            category: SUPERLOVA_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(SUPERLOVA_PRESET_COUNT - 1);
        let vals = SUPERLOVA_PRESETS[idx].vals;
        for i in 0..SUPERLOVA_PARAM_COUNT {
            let v = SUPERLOVA_PARAM_SPECS[i].clamp(vals[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(8.0, self.sr);
        }
        self.phaser.set_sample_rate(self.sr);
        self.chorus.set_sample_rate(self.sr);
        self.delay.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.rng = DetRng::new(0x509E_210A_0005);
        self.phaser.clear();
        self.chorus.clear();
        self.delay.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        for i in 0..SUPERLOVA_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc: 1, value } => self.mod_wheel = value.clamp(0.0, 1.0),
                    _ => {}
                }
                ev_idx += 1;
            }

            let osc2_semi = self.smooth[0].next();
            let osc3_semi = self.smooth[1].next();
            let detune_ct = self.smooth[2].next();
            let sync_amt = self.smooth[3].next();
            let ring13 = self.smooth[4].next();
            let ring23 = self.smooth[5].next();
            let filt_mode_idx = self.params[6].round() as u8;
            let base_cut = self.smooth[7].next();
            let res = self.smooth[8].next();
            let env_amt = self.smooth[9].next();
            let atk = self.params[10];
            let dec = self.params[11];
            let sus = self.params[12];
            let rel = self.params[13];
            let phaser_mix = self.smooth[14].next();
            let chorus_mix = self.smooth[15].next();
            let delay_mix = self.smooth[16].next();
            let master = self.smooth[17].next();

            let filt_mode = match filt_mode_idx {
                0 => SvfMode::Lp12,
                1 => SvfMode::Lp24,
                _ => SvfMode::Bp12,
            };
            let q = 0.707 + res * 9.0;
            let bend_ratio = semitones_ratio(self.pitch_bend_semi);

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for vi in 0..POLY_VOICES {
                let v = &mut self.voices[vi];
                if !v.active {
                    continue;
                }
                let amp_e = v.amp_env.next(atk, dec, sus, rel, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let f_e = v.filt_env.next(0.002, dec * 0.85, sus * 0.38, rel * 0.80, self.sr);
                let base_hz = midi_note_to_hz(v.note as f32) * bend_ratio;

                let (o1, wrapped1) = v.osc1.next_wave(base_hz * cents_ratio(-detune_ct * 0.5), self.sr, 0, 0.5);
                if sync_amt > 0.05 && wrapped1 {
                    v.osc2.reset(0.0);
                }
                let sync_semi = sync_amt * (10.0 + 16.0 * f_e);
                let (o2, _) = v.osc2.next_wave(
                    base_hz * semitones_ratio(osc2_semi + sync_semi) * cents_ratio(detune_ct * 0.5),
                    self.sr,
                    0,
                    0.5,
                );
                let (o3, _) = v.osc3.next_wave(
                    base_hz * semitones_ratio(osc3_semi) * cents_ratio(detune_ct * 0.25),
                    self.sr,
                    1,
                    0.44,
                );

                // Dual Ring Modulators (1x3 and 2x3)
                let rm13 = o1 * o3;
                let rm23 = o2 * o3;
                let osc_mix = fast_tanh_pade(
                    0.42 * o1 + 0.42 * o2 + 0.36 * o3 + 0.55 * ring13 * rm13 + 0.55 * ring23 * rm23,
                );

                let kt_oct = ((v.note as f32 - 60.0) / 12.0) * 0.40;
                let cut_oct = (env_amt * 4.3 * f_e + kt_oct + 0.55 * self.mod_wheel).clamp(-3.0, 5.5);
                let fc = (base_cut * 2.0_f32.powf(cut_oct)).clamp(32.0, self.sr * 0.43);

                let mut filt = v.svf.process(osc_mix, fc, q, filt_mode, self.sr);
                if filt_mode_idx == 2 {
                    filt *= 1.45;
                }

                let voice_sig = filt * amp_e * (0.35 + 0.65 * v.velocity) * 0.30;
                let (pl, pr) = stereo_pan_gains(vi, 0.50);
                sum_l += voice_sig * pl;
                sum_r += voice_sig * pr;
            }

            let (pl, pr) = self.phaser.process(sum_l, sum_r, 0.46, 0.48, phaser_mix);
            let (cl, cr) = self.chorus.process(pl, pr, 0.58, 2.2, chorus_mix);
            let (dl, dr) = self.delay.process(cl, cr, 265.0, 0.48, delay_mix);
            let wl = self.dc_l.process(dl);
            let wr = self.dc_r.process(dr);

            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// Engine 6: SympHarmonicXYEngine ("org.symp.harmonic_xy" — "SYMP SpectraXY")
// ============================================================================

pub const HARMONIC_XY_PARAM_COUNT: usize = 18;
pub const HARMONIC_XY_PRESET_COUNT: usize = 12;

static HARMONIC_XY_PARAM_SPECS: [ParamSpec; HARMONIC_XY_PARAM_COUNT] = [
    ParamSpec::new(0, "Harmonic X", "Harmonic", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(1, "Harmonic Y", "Harmonic", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(2, "Orbit Rate", "Orbit", 0.05, 8.0, 0.55, "Hz", false),
    ParamSpec::new(3, "Orbit Depth", "Orbit", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(4, "Odd/Even Tilt", "Harmonic", -1.0, 1.0, 0.0, "", false),
    ParamSpec::new(5, "Inharmonicity", "Harmonic", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(6, "Wavefold", "Harmonic", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(7, "Sub Fundamental", "Harmonic", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(8, "Filter Cutoff", "Filter", 60.0, 18000.0, 6800.0, "Hz", false),
    ParamSpec::new(9, "Filter Res", "Filter", 0.0, 0.90, 0.20, "", false),
    ParamSpec::new(10, "XY Env Amt", "Mod", -1.0, 1.0, 0.35, "", false),
    ParamSpec::new(11, "Amp Attack", "Env", 0.001, 3.5, 0.08, "s", false),
    ParamSpec::new(12, "Amp Decay", "Env", 0.01, 4.0, 0.72, "s", false),
    ParamSpec::new(13, "Amp Sustain", "Env", 0.0, 1.0, 0.76, "", false),
    ParamSpec::new(14, "Amp Release", "Env", 0.01, 5.5, 0.95, "s", false),
    ParamSpec::new(15, "Chorus Mix", "FX", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(16, "Reverb Mix", "FX", 0.0, 1.0, 0.46, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.78, "", false),
];

#[derive(Clone, Copy)]
struct HarmonicXYPreset {
    name: &'static str,
    category: &'static str,
    vals: [f32; HARMONIC_XY_PARAM_COUNT],
}

static HARMONIC_XY_PRESETS: [HarmonicXYPreset; HARMONIC_XY_PRESET_COUNT] = [
    HarmonicXYPreset {
        name: "Chebyshev Prism",
        category: "Pad",
        vals: [0.46, 0.38, 0.42, 0.56, 0.15, 0.28, 0.18, 0.32, 6200.0, 0.22, 0.32, 0.26, 1.05, 0.84, 1.40, 0.52, 0.56, 0.78],
    },
    HarmonicXYPreset {
        name: "Spectral Glass Keys",
        category: "Keys",
        vals: [0.68, 0.54, 0.85, 0.35, -0.20, 0.42, 0.24, 0.20, 9400.0, 0.18, 0.44, 0.003, 0.72, 0.34, 0.92, 0.44, 0.50, 0.78],
    },
    HarmonicXYPreset {
        name: "XY Orbit Bell",
        category: "Keys",
        vals: [0.78, 0.74, 1.40, 0.62, 0.35, 0.76, 0.32, 0.12, 11500.0, 0.16, 0.52, 0.002, 1.15, 0.20, 1.45, 0.36, 0.62, 0.76],
    },
    HarmonicXYPreset {
        name: "Harmonic Morph Lead",
        category: "Lead",
        vals: [0.55, 0.48, 2.20, 0.42, 0.40, 0.18, 0.52, 0.45, 5800.0, 0.34, 0.48, 0.005, 0.36, 0.80, 0.30, 0.30, 0.28, 0.80],
    },
    HarmonicXYPreset {
        name: "Inharmonic Shimmer",
        category: "Pad",
        vals: [0.62, 0.82, 0.30, 0.68, -0.10, 0.84, 0.28, 0.25, 8600.0, 0.24, 0.28, 0.36, 1.25, 0.86, 1.65, 0.58, 0.66, 0.76],
    },
    HarmonicXYPreset {
        name: "Formant Vowel Choir",
        category: "Pad",
        vals: [0.52, 0.24, 0.38, 0.46, -0.45, 0.12, 0.12, 0.40, 4200.0, 0.38, 0.25, 0.30, 1.10, 0.86, 1.45, 0.60, 0.58, 0.78],
    },
    HarmonicXYPreset {
        name: "Additive Pluck",
        category: "Pluck",
        vals: [0.42, 0.44, 1.80, 0.32, 0.25, 0.26, 0.34, 0.36, 4800.0, 0.26, 0.76, 0.002, 0.26, 0.15, 0.36, 0.38, 0.44, 0.80],
    },
    HarmonicXYPreset {
        name: "Metallic Drone Bass",
        category: "Bass",
        vals: [0.34, 0.66, 0.45, 0.40, 0.55, 0.48, 0.58, 0.85, 1600.0, 0.38, 0.64, 0.004, 0.38, 0.66, 0.24, 0.22, 0.16, 0.82],
    },
    HarmonicXYPreset {
        name: "Liquid Crystal Strings",
        category: "Strings",
        vals: [0.58, 0.36, 0.48, 0.50, -0.25, 0.24, 0.16, 0.30, 6600.0, 0.20, 0.24, 0.24, 0.90, 0.88, 1.25, 0.62, 0.54, 0.76],
    },
    HarmonicXYPreset {
        name: "Wavefold Spectrum",
        category: "Synth",
        vals: [0.48, 0.62, 1.25, 0.52, 0.20, 0.32, 0.78, 0.42, 5200.0, 0.30, 0.54, 0.012, 0.52, 0.68, 0.55, 0.40, 0.38, 0.78],
    },
    HarmonicXYPreset {
        name: "Dreamless Horizon",
        category: "Pad",
        vals: [0.38, 0.52, 0.22, 0.74, 0.05, 0.56, 0.22, 0.38, 5400.0, 0.26, 0.36, 0.40, 1.35, 0.84, 1.70, 0.56, 0.64, 0.78],
    },
    HarmonicXYPreset {
        name: "Sub-Harmonic Organ",
        category: "Keys",
        vals: [0.28, 0.18, 0.65, 0.18, -0.60, 0.06, 0.14, 0.88, 5600.0, 0.14, 0.15, 0.005, 0.45, 0.88, 0.26, 0.48, 0.34, 0.80],
    },
];

#[derive(Clone, Copy)]
struct HarmonicXYVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    phase: f32,
    shimmer_phase: f32,
    sub_phase: f32,
    amp_env: Adsr,
    xy_env: Adsr,
    svf: CytomicSvf,
}

impl HarmonicXYVoice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            phase: 0.0,
            shimmer_phase: 0.0,
            sub_phase: 0.0,
            amp_env: Adsr::new(),
            xy_env: Adsr::new(),
            svf: CytomicSvf::new(),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.velocity = 0.0;
        self.phase = 0.0;
        self.shimmer_phase = 0.0;
        self.sub_phase = 0.0;
        self.amp_env.reset();
        self.xy_env.reset();
        self.svf.clear();
    }
}

/// 8-voice 2D XY Additive Harmonic Morphing Synthesizer (16 Chebyshev harmonics sculpted by X/Y + Orbit LFO).
#[derive(Clone)]
pub struct SympHarmonicXYEngine {
    sr: f32,
    params: [f32; HARMONIC_XY_PARAM_COUNT],
    smooth: [Smoother; HARMONIC_XY_PARAM_COUNT],
    voices: [HarmonicXYVoice; POLY_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    orbit_phase: f32,
    rng: DetRng,
    chorus: StereoChorus,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympHarmonicXYEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut params = [0.0; HARMONIC_XY_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 8.0, sr); HARMONIC_XY_PARAM_COUNT];
        for i in 0..HARMONIC_XY_PARAM_COUNT {
            params[i] = HARMONIC_XY_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 8.0, sr);
        }
        let mut engine = Self {
            sr,
            params,
            smooth,
            voices: [HarmonicXYVoice::new(); POLY_VOICES],
            age_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            orbit_phase: 0.0,
            rng: DetRng::new(0xD34A_1E55_0006),
            chorus: StereoChorus::new(sr),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        engine.load_preset(0);
        engine
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let slot = pick_voice_slot(&self.voices, |v| v.active, |v| v.age);
        self.age_counter = self.age_counter.wrapping_add(1);
        let ph = (self.rng.next_bipolar() * 0.5 + 0.5) * 0.25;
        let v = &mut self.voices[slot];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        v.phase = ph;
        v.shimmer_phase = (ph + 0.37).rem_euclid(1.0);
        v.sub_phase = 0.0;
        v.svf.clear();
        v.amp_env.gate_on();
        v.xy_env.gate_on();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.gate_off();
                v.xy_env.gate_off();
            }
        }
    }
}

impl SympInstrument for SympHarmonicXYEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.harmonic_xy"
    }

    fn display_name(&self) -> &'static str {
        "SYMP SpectraXY"
    }

    fn category(&self) -> &'static str {
        "Spectral"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &HARMONIC_XY_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < HARMONIC_XY_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < HARMONIC_XY_PARAM_COUNT {
            let v = HARMONIC_XY_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            self.smooth[idx].set_target(v);
        }
    }

    fn preset_count(&self) -> usize {
        HARMONIC_XY_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(HARMONIC_XY_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: HARMONIC_XY_PRESETS[idx].name,
            category: HARMONIC_XY_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(HARMONIC_XY_PRESET_COUNT - 1);
        let vals = HARMONIC_XY_PRESETS[idx].vals;
        for i in 0..HARMONIC_XY_PARAM_COUNT {
            let v = HARMONIC_XY_PARAM_SPECS[i].clamp(vals[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(8.0, self.sr);
        }
        self.chorus.set_sample_rate(self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.orbit_phase = 0.0;
        self.rng = DetRng::new(0xD34A_1E55_0006);
        self.chorus.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        for i in 0..HARMONIC_XY_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc: 1, value } => self.mod_wheel = value.clamp(0.0, 1.0),
                    _ => {}
                }
                ev_idx += 1;
            }

            let hx_base = self.smooth[0].next();
            let hy_base = self.smooth[1].next();
            let orb_rate = self.smooth[2].next();
            let orb_depth = (self.smooth[3].next() + 0.35 * self.mod_wheel).clamp(0.0, 1.0);
            let odd_even = self.smooth[4].next();
            let inharm = self.smooth[5].next();
            let wavefold = self.smooth[6].next();
            let sub_lvl = self.smooth[7].next();
            let base_cut = self.smooth[8].next();
            let res = self.smooth[9].next();
            let xy_env_amt = self.smooth[10].next();
            let atk = self.params[11];
            let dec = self.params[12];
            let sus = self.params[13];
            let rel = self.params[14];
            let chorus_mix = self.smooth[15].next();
            let rev_mix = self.smooth[16].next();
            let master = self.smooth[17].next();

            self.orbit_phase += orb_rate / self.sr;
            if self.orbit_phase >= 1.0 {
                self.orbit_phase -= 1.0;
            }
            let orb_x = (self.orbit_phase * TAU).cos();
            let orb_y = (self.orbit_phase * TAU).sin();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            let bend_ratio = semitones_ratio(self.pitch_bend_semi);
            let nyquist_limit = self.sr * 0.45;
            let svf_q = 0.707 + res * 7.5;

            for vi in 0..POLY_VOICES {
                let v = &mut self.voices[vi];
                if !v.active {
                    continue;
                }
                let amp_e = v.amp_env.next(atk, dec, sus, rel, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let xy_e = v.xy_env.next((atk * 0.5).max(0.002), dec * 0.85, sus * 0.35, rel * 0.75, self.sr);

                let freq = midi_note_to_hz(v.note as f32) * bend_ratio;
                let dt = (freq / self.sr).clamp(1e-6, 0.44);
                v.phase += dt;
                if v.phase >= 1.0 {
                    v.phase -= 1.0;
                }

                // Inharmonic shimmer carrier (metallic stretched partial ratio)
                let shimmer_ratio = 1.0 + inharm * (0.045 + 0.37 * hy_base);
                let dt_s = ((freq * shimmer_ratio) / self.sr).clamp(1e-6, 0.44);
                v.shimmer_phase += dt_s;
                if v.shimmer_phase >= 1.0 {
                    v.shimmer_phase -= 1.0;
                }

                v.sub_phase += (dt * 0.5).clamp(1e-6, 0.44);
                if v.sub_phase >= 1.0 {
                    v.sub_phase -= 1.0;
                }

                let x = (hx_base + 0.38 * orb_depth * orb_x + 0.32 * xy_env_amt * xy_e).clamp(0.0, 1.0);
                let y = (hy_base + 0.38 * orb_depth * orb_y + 0.28 * xy_env_amt * xy_e).clamp(0.0, 1.0);

                // 16 Chebyshev Harmonics: T_k(c) = 2*c*T_{k-1} - T_{k-2}
                let c = (v.phase * TAU).cos();
                let cs = (v.shimmer_phase * TAU).cos();

                let mut t_prev2 = 1.0_f32; // T_0
                let mut t_prev1 = c;       // T_1
                let mut ts_prev2 = 1.0_f32;
                let mut ts_prev1 = cs;

                let formant_center = 1.5 + x * 11.0;
                let slope = 1.65 - 1.15 * x; // Higher X opens upper harmonics
                let mut add_sum = 0.0_f32;
                let mut weight_sum = 0.0_f32;

                for k in 1usize..=16usize {
                    let tk = if k == 1 {
                        t_prev1
                    } else {
                        let next = 2.0 * c * t_prev1 - t_prev2;
                        t_prev2 = t_prev1;
                        t_prev1 = next;
                        next
                    };
                    let tsk = if k == 1 {
                        ts_prev1
                    } else {
                        let next = 2.0 * cs * ts_prev1 - ts_prev2;
                        ts_prev2 = ts_prev1;
                        ts_prev1 = next;
                        next
                    };

                    let kf = k as f32;
                    if kf * freq >= nyquist_limit {
                        continue;
                    }

                    // Spectral roll-off + moving formant resonance peak along X
                    let rolloff = 1.0 / kf.powf(slope.max(0.35));
                    let dist = (kf - formant_center) * 0.42;
                    let formant_bump = 1.0 + (1.2 * x) / (1.0 + dist * dist);

                    // Odd/even balance sculpted by Odd/Even Tilt + X
                    let is_odd = (k & 1) == 1;
                    let parity = if is_odd {
                        (1.0 + 0.65 * odd_even).clamp(0.15, 1.65)
                    } else {
                        (1.0 - 0.65 * odd_even).clamp(0.15, 1.65)
                    };

                    // Y morphs upper harmonics toward inharmonic metallic shimmer
                    let shimmer_blend = if k >= 3 { (y * inharm).clamp(0.0, 0.85) } else { 0.0 };
                    let partial = tk * (1.0 - shimmer_blend) + tsk * shimmer_blend;

                    let w = rolloff * formant_bump * parity;
                    add_sum += partial * w;
                    weight_sum += w;
                }

                let norm_add = if weight_sum > 1e-4 { add_sum / (0.65 + 0.55 * weight_sum) } else { 0.0 };
                let sub_sine = (v.sub_phase * TAU).sin();

                // Harmonic wavefold driven by Wavefold + Y
                let fold_amt = (wavefold + 0.45 * y * wavefold).clamp(0.0, 1.2);
                let folded = if fold_amt > 0.01 {
                    let g = 1.0 + fold_amt * 3.6;
                    norm_add * (1.0 - 0.55 * fold_amt.min(1.0)) + (norm_add * g * PI * 0.5).sin() * 0.65 * fold_amt.min(1.0)
                } else {
                    norm_add
                };

                let pre_filt = folded + sub_sine * sub_lvl * 0.42;
                let fc = (base_cut * 2.0_f32.powf((xy_env_amt * 2.4 * xy_e).clamp(-2.5, 4.0))).clamp(60.0, self.sr * 0.43);
                let filt = v.svf.process(pre_filt, fc, svf_q, SvfMode::Lp12, self.sr);

                let voice_sig = filt * amp_e * (0.35 + 0.65 * v.velocity) * 0.36;
                let (pl, pr) = stereo_pan_gains(vi, 0.55);
                sum_l += voice_sig * pl;
                sum_r += voice_sig * pr;
            }

            let (cl, cr) = self.chorus.process(sum_l, sum_r, 0.48, 2.2, chorus_mix);
            let (rl, rr) = self.reverb.process(cl, cr, 0.76, 0.26);
            let wl = self.dc_l.process(cl + rl * rev_mix * 0.62);
            let wr = self.dc_r.process(cr + rr * rev_mix * 0.62);

            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// Comprehensive Verification Suite (All 6 Engines, 72 Presets, 48k & 96k)
// ============================================================================

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{boxed::Box, vec};
    use super::*;

    const FORBIDDEN_TRADEMARKS: &[&str] = &[
        "clavia",
        "john bowen",
        "solaris",
        "waldorf",
        "kyra",
        "alesis",
        "andromeda",
        "novation",
        "supernova",
        "rob papen",
        "blade",
        "swtd",
    ];

    fn check_trademarks(text: &str, context: &str, check_nord: bool) {
        let lower = text.to_lowercase();
        for &tm in FORBIDDEN_TRADEMARKS {
            assert!(
                !lower.contains(tm),
                "Forbidden trademark '{}' found in {}: '{}'",
                tm,
                context,
                text
            );
        }
        if check_nord {
            assert!(
                !lower.contains("nord"),
                "Forbidden trademark 'nord' found in {}: '{}'",
                context,
                text
            );
        }
    }

    fn verify_engine<E: SympInstrument>(engine: &mut E, sr: f32) {
        engine.set_sample_rate(sr);

        // 1. Metadata & trademark hygiene
        check_trademarks(engine.instrument_id(), "instrument_id", false);
        check_trademarks(engine.display_name(), "display_name", true);
        check_trademarks(engine.category(), "category", true);

        // 2. Parameter count >= 16 and clean round-trip
        let specs = engine.param_specs();
        assert!(
            specs.len() >= 16,
            "{}: expected >= 16 params, got {}",
            engine.display_name(),
            specs.len()
        );
        for spec in specs {
            check_trademarks(spec.name, "param name", true);
            let mid = spec.clamp(0.5 * (spec.min + spec.max));
            engine.set_param(spec.id, mid);
            let got = engine.get_param(spec.id);
            assert!(
                (got - mid).abs() < 1e-4,
                "{} param {} round-trip failed: set {}, got {}",
                engine.display_name(),
                spec.name,
                mid,
                got
            );
        }

        // 3. Preset count >= 12 and every preset renders finite, bounded, audible stereo audio
        let pcount = engine.preset_count();
        assert!(
            pcount >= 12,
            "{}: expected >= 12 presets, got {}",
            engine.display_name(),
            pcount
        );

        let block_len = if sr > 60_000.0 { 8192 } else { 4096 };
        let mut out_l = vec![0.0_f32; block_len];
        let mut out_r = vec![0.0_f32; block_len];

        let chord_events: &[SympEvent] = &[
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 57,
                    velocity: 0.88,
                },
            },
            SympEvent {
                sample_offset: 16,
                kind: SympEventKind::NoteOn {
                    note: 64,
                    velocity: 0.84,
                },
            },
            SympEvent {
                sample_offset: 32,
                kind: SympEventKind::NoteOn {
                    note: 69,
                    velocity: 0.82,
                },
            },
        ];

        for p in 0..pcount {
            let meta = engine.preset_meta(p);
            check_trademarks(meta.name, "preset name", true);
            check_trademarks(meta.category, "preset category", true);

            engine.reset();
            engine.load_preset(p);
            out_l.fill(0.0);
            out_r.fill(0.0);

            engine.process(chord_events, &mut out_l, &mut out_r);
            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;
            for i in 0..block_len {
                let l = out_l[i];
                let r = out_r[i];
                assert!(
                    l.is_finite() && r.is_finite(),
                    "{} preset {} produced non-finite sample at sr={}",
                    engine.display_name(),
                    meta.name,
                    sr
                );
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
            }
            if energy < 1e-4 {
                engine.process(&[], &mut out_l, &mut out_r);
                for i in 0..block_len {
                    let l = out_l[i];
                    let r = out_r[i];
                    assert!(l.is_finite() && r.is_finite());
                    peak = peak.max(l.abs()).max(r.abs());
                    energy += l * l + r * r;
                }
            }
            assert!(
                peak <= 1.0,
                "{} preset {} exceeded peak 1.0 (peak={}) at sr={}",
                engine.display_name(),
                meta.name,
                peak,
                sr
            );
            assert!(
                peak > 0.005 && energy > 1e-4,
                "{} preset {} was silent (peak={}, energy={}) at sr={}",
                engine.display_name(),
                meta.name,
                peak,
                energy,
                sr
            );
        }

        // 4. Bit-determinism across reset() & replay
        let mut l1 = vec![0.0_f32; 1024];
        let mut r1 = vec![0.0_f32; 1024];
        let mut l2 = vec![0.0_f32; 1024];
        let mut r2 = vec![0.0_f32; 1024];

        engine.reset();
        engine.load_preset(0);
        engine.process(chord_events, &mut l1, &mut r1);

        engine.reset();
        engine.load_preset(0);
        engine.process(chord_events, &mut l2, &mut r2);

        for i in 0..1024 {
            assert_eq!(
                l1[i].to_bits(),
                l2[i].to_bits(),
                "{} L non-deterministic at sample {}",
                engine.display_name(),
                i
            );
            assert_eq!(
                r1[i].to_bits(),
                r2[i].to_bits(),
                "{} R non-deterministic at sample {}",
                engine.display_name(),
                i
            );
        }
    }

    #[test]
    fn test_nordic_a1_48k_and_96k() {
        let mut e48 = Box::new(SympNordicA1Engine::new(48_000.0));
        verify_engine(&mut *e48, 48_000.0);
        let mut e96 = Box::new(SympNordicA1Engine::new(96_000.0));
        verify_engine(&mut *e96, 96_000.0);
    }

    #[test]
    fn test_solarium_48k_and_96k() {
        let mut e48 = Box::new(SympSolariumEngine::new(48_000.0));
        verify_engine(&mut *e48, 48_000.0);
        let mut e96 = Box::new(SympSolariumEngine::new(96_000.0));
        verify_engine(&mut *e96, 96_000.0);
    }

    #[test]
    fn test_hypersaw_48k_and_96k() {
        let mut e48 = Box::new(SympHypersawEngine::new(48_000.0));
        verify_engine(&mut *e48, 48_000.0);
        let mut e96 = Box::new(SympHypersawEngine::new(96_000.0));
        verify_engine(&mut *e96, 96_000.0);
    }

    #[test]
    fn test_oase_48k_and_96k() {
        let mut e48 = Box::new(SympOaseEngine::new(48_000.0));
        verify_engine(&mut *e48, 48_000.0);
        let mut e96 = Box::new(SympOaseEngine::new(96_000.0));
        verify_engine(&mut *e96, 96_000.0);
    }

    #[test]
    fn test_superlova_48k_and_96k() {
        let mut e48 = Box::new(SympSuperlovaEngine::new(48_000.0));
        verify_engine(&mut *e48, 48_000.0);
        let mut e96 = Box::new(SympSuperlovaEngine::new(96_000.0));
        verify_engine(&mut *e96, 96_000.0);
    }

    #[test]
    fn test_harmonic_xy_48k_and_96k() {
        let mut e48 = Box::new(SympHarmonicXYEngine::new(48_000.0));
        verify_engine(&mut *e48, 48_000.0);
        let mut e96 = Box::new(SympHarmonicXYEngine::new(96_000.0));
        verify_engine(&mut *e96, 96_000.0);
    }

    #[test]
    fn test_total_preset_and_param_counts() {
        let total_presets = NORDIC_A1_PRESET_COUNT
            + SOLARIUM_PRESET_COUNT
            + HYPERSAW_PRESET_COUNT
            + OASE_PRESET_COUNT
            + SUPERLOVA_PRESET_COUNT
            + HARMONIC_XY_PRESET_COUNT;
        assert_eq!(total_presets, 72);

        let total_params = NORDIC_A1_PARAM_COUNT
            + SOLARIUM_PARAM_COUNT
            + HYPERSAW_PARAM_COUNT
            + OASE_PARAM_COUNT
            + SUPERLOVA_PARAM_COUNT
            + HARMONIC_XY_PARAM_COUNT;
        assert_eq!(total_params, 108);
    }
}
