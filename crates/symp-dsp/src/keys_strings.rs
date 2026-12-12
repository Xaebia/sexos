//! Project SYMP — Studio-Grade Electro-Mechanical Keys & Plucked/Struck String Engines.
//!
//! Four zero-external-dependency, zero-allocation-in-`process()`, bit-deterministic
//! pure-Rust physical & modal modeling instruments:
//! 1. `SympTineEngine` — 8-voice Physical Tine Piano (coupled tine/tonebar, asymmetric magnetic
//!    pickup bark, 12AX7/6L6 tube preamp, 3-band EQ, Stage Tine autopan, 4-stage optical phaser,
//!    BBD chorus, vintage plate reverb).
//! 2. `SympGrandEngine` — 12-voice Continuum Physical Modeling Piano (Hunt-Crossley `p = 2.6`
//!    nonlinear felt hammer, coupled 2-string unison waveguides, 2-stage all-pass dispersion,
//!    continuous `CC64` sustain pedal, shared bridge sympathetic resonance bus, 16-mode spruce
//!    soundboard, plate reverb).
//! 3. `SympGuitarEngine` — 6-voice Pure-DSP Electric Guitar, Amp & Swell Rig (Pick/Finger/Swell/
//!    Palm-Mute waveguides, 5-way magnetic pickup comb filter, 4 cascaded `Adaa1Tanh` tube amp
//!    heads + tone stack + 4x12 cab, tremolo, stereo chorus, tape delay, shimmer/plate reverb).
//! 4. `SympElecBassEngine` — 4-voice Physical Modeling Electric Bass (Split-Coil Bass / Dual-Coil Bass waveguides,
//!    pluck-position comb, fret-buzz nonlinearity, active 3-band preamp, optical compressor,
//!    Tube Stack all-tube head, 8x10 Fridge cab, subtle room).

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;
use crate::waveguide::{Allpass1, FracDelayLine, LossFilter, MAX_DELAY};

// ============================================================================
// Shared Sample-Rate-Invariant DSP Helpers (Zero-Allocation in `process()`)
// ============================================================================

/// Sample-rate-invariant exponential decay multiplier per sample: `exp(-1 / (tau * fs))`.
#[inline]
fn sr_decay(tau_s: f32, fs: f32) -> f32 {
    (-1.0 / (tau_s.max(1e-5) * fs.max(8000.0))).exp()
}

/// Sample-rate-invariant 1-pole low-pass pole coefficient `a = exp(-2*pi*fc/fs)`.
#[inline]
fn lp_pole(fc_hz: f32, fs: f32) -> f32 {
    let f = fc_hz.clamp(5.0, fs * 0.45);
    (-TAU * f / fs.max(8000.0)).exp().clamp(0.0, 0.9999)
}

/// Maps a 48 kHz `LossFilter` brightness parameter into an equivalent sample-rate-invariant
/// brightness at `fs` so string damping timbre matches across 48 kHz and 96 kHz.
#[inline]
fn sr_brightness(bright_48k: f32, fs: f32) -> f32 {
    let a_48k = (1.0 - bright_48k.clamp(0.08, 0.98)).clamp(0.02, 0.92);
    let a_sr = a_48k.powf(48_000.0 / fs.max(8000.0)).clamp(0.02, 0.92);
    (1.0 - a_sr).clamp(0.08, 0.98)
}

/// Railsback stretched piano tuning offset in cents for MIDI key `note`.
#[inline]
fn railsback_cents(note: u8) -> f32 {
    let m = note as f32;
    if m < 50.0 {
        let x = 50.0 - m;
        (-0.014 * x * x).max(-11.5)
    } else {
        let x = m - 50.0;
        (0.0096 * x * x).min(28.0)
    }
}

/// Equal-power stereo pan gains for `pan` in `[-1.0, 1.0]`.
#[inline]
fn pan_gains(pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    let angle = (p + 1.0) * 0.25 * PI;
    (angle.cos(), angle.sin())
}

/// Pre-allocated power-of-two ring buffer delay line (heap-allocated once in `new()`).
#[derive(Clone)]
struct RingDelay {
    buf: Vec<f32>,
    mask: usize,
    idx: usize,
}

impl RingDelay {
    fn new(size_pow2: usize) -> Self {
        let len = size_pow2.next_power_of_two().max(64);
        Self {
            buf: vec![0.0; len],
            mask: len - 1,
            idx: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn max_delay(&self) -> f32 {
        (self.buf.len() - 4) as f32
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.idx] = x;
        self.idx = (self.idx + 1) & self.mask;
    }

    #[inline]
    fn read_linear(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.0, self.max_delay());
        let fl = d.floor();
        let i0 = self.idx.wrapping_sub(fl as usize) & self.mask;
        let i1 = self.idx.wrapping_sub(fl as usize + 1) & self.mask;
        let frac = d - fl;
        self.buf[i0] + frac * (self.buf[i1] - self.buf[i0])
    }
}

/// 3-band studio EQ built from unconditionally stable Cytomic ZDF-SVF bands.
/// Gains are in linear dB-like offsets (`-1.0..=1.0` maps roughly to `-12..+12 dB`).
#[derive(Clone, Copy)]
struct ThreeBandEq {
    low_svf: CytomicSvf,
    mid_svf: CytomicSvf,
    high_svf: CytomicSvf,
    low_hz: f32,
    mid_hz: f32,
    high_hz: f32,
}

impl ThreeBandEq {
    fn new(low_hz: f32, mid_hz: f32, high_hz: f32) -> Self {
        Self {
            low_svf: CytomicSvf::new(),
            mid_svf: CytomicSvf::new(),
            high_svf: CytomicSvf::new(),
            low_hz,
            mid_hz,
            high_hz,
        }
    }

    fn clear(&mut self) {
        self.low_svf.clear();
        self.mid_svf.clear();
        self.high_svf.clear();
    }

    #[inline]
    fn process(&mut self, x: f32, low: f32, mid: f32, high: f32, fs: f32) -> f32 {
        let lo = self.low_svf.process(x, self.low_hz, 0.707, SvfMode::Lp12, fs);
        let md = self.mid_svf.process(x, self.mid_hz, 1.1, SvfMode::Bp12, fs);
        let hi = self.high_svf.process(x, self.high_hz, 0.707, SvfMode::Hp12, fs);
        let g_lo = 2.0_f32.powf(low.clamp(-1.0, 1.0) * 1.5) - 1.0;
        let g_md = 2.0_f32.powf(mid.clamp(-1.0, 1.0) * 1.5) - 1.0;
        let g_hi = 2.0_f32.powf(high.clamp(-1.0, 1.0) * 1.5) - 1.0;
        x + lo * g_lo + md * g_md + hi * g_hi
    }
}

/// 4-Stage Stereo Optical Phaser with quadrature LFO modulation.
#[derive(Clone)]
struct OpticalPhaser {
    sample_rate: f32,
    stages_l: [Allpass1; 4],
    stages_r: [Allpass1; 4],
    fb_l: f32,
    fb_r: f32,
    lfo_phase: f32,
}

impl OpticalPhaser {
    fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(8000.0),
            stages_l: [Allpass1::new(); 4],
            stages_r: [Allpass1::new(); 4],
            fb_l: 0.0,
            fb_r: 0.0,
            lfo_phase: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
    }

    fn clear(&mut self) {
        for s in &mut self.stages_l {
            s.clear();
        }
        for s in &mut self.stages_r {
            s.clear();
        }
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.lfo_phase = 0.0;
    }

    #[inline]
    fn allpass_coeff(fc_hz: f32, fs: f32) -> f32 {
        let fc = fc_hz.clamp(80.0, fs * 0.40);
        let t = (PI * fc / fs).tan();
        ((t - 1.0) / (t + 1.0)).clamp(-0.85, 0.85)
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        rate_hz: f32,
        depth: f32,
        feedback: f32,
        mix: f32,
    ) -> (f32, f32) {
        if mix <= 1e-4 {
            return (in_l, in_r);
        }
        self.lfo_phase += rate_hz.clamp(0.05, 8.0) / self.sample_rate;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let lfo_l = 0.5 + 0.5 * (self.lfo_phase * TAU).sin();
        let lfo_r = 0.5 + 0.5 * ((self.lfo_phase + 0.25) * TAU).sin();

        let d = depth.clamp(0.0, 1.0);
        let fc_l = 240.0 * (2800.0 / 240.0_f32).powf(lfo_l * d);
        let fc_r = 240.0 * (2800.0 / 240.0_f32).powf(lfo_r * d);
        let c_l = Self::allpass_coeff(fc_l, self.sample_rate);
        let c_r = Self::allpass_coeff(fc_r, self.sample_rate);

        let fb = feedback.clamp(0.0, 0.72);
        let mut xl = in_l + self.fb_l * fb;
        let mut xr = in_r + self.fb_r * fb;
        for s in &mut self.stages_l {
            xl = s.process(xl, c_l);
        }
        for s in &mut self.stages_r {
            xr = s.process(xr, c_r);
        }
        self.fb_l = xl.tanh();
        self.fb_r = xr.tanh();

        let m = mix.clamp(0.0, 1.0);
        (in_l * (1.0 - 0.5 * m) + xl * 0.5 * m, in_r * (1.0 - 0.5 * m) + xr * 0.5 * m)
    }
}

/// Stereo BBD (Bucket-Brigade Device) Analog Chorus with warm HF rolloff.
#[derive(Clone)]
struct BbdChorus {
    sample_rate: f32,
    delay_l: RingDelay,
    delay_r: RingDelay,
    lp_l: f32,
    lp_r: f32,
    lfo_phase: f32,
}

impl BbdChorus {
    fn new(sample_rate: f32) -> Self {
        // 8192 samples covers > 42 ms even at 192 kHz
        Self {
            sample_rate: sample_rate.max(8000.0),
            delay_l: RingDelay::new(8192),
            delay_r: RingDelay::new(8192),
            lp_l: 0.0,
            lp_r: 0.0,
            lfo_phase: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
    }

    fn clear(&mut self) {
        self.delay_l.clear();
        self.delay_r.clear();
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.lfo_phase = 0.0;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, rate_hz: f32, depth_ms: f32, mix: f32) -> (f32, f32) {
        self.delay_l.push(in_l);
        self.delay_r.push(in_r);
        if mix <= 1e-4 {
            return (in_l, in_r);
        }
        self.lfo_phase += rate_hz.clamp(0.05, 6.0) / self.sample_rate;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let s1 = (self.lfo_phase * TAU).sin();
        let s2 = ((self.lfo_phase + 0.25) * TAU).sin();

        let ms_to_samp = 0.001 * self.sample_rate;
        let base_ms = 11.5;
        let d_ms = depth_ms.clamp(0.2, 6.0);
        let tap_l = self.delay_l.read_linear((base_ms + s1 * d_ms) * ms_to_samp);
        let tap_r = self.delay_r.read_linear((base_ms + 1.8 + s2 * d_ms) * ms_to_samp);

        // BBD clock reconstruction warmth (~6.8 kHz 1-pole LP)
        let p = lp_pole(6800.0, self.sample_rate);
        self.lp_l = (1.0 - p) * tap_l + p * self.lp_l;
        self.lp_r = (1.0 - p) * tap_r + p * self.lp_r;

        let m = mix.clamp(0.0, 1.0);
        (in_l * (1.0 - 0.35 * m) + self.lp_l * m, in_r * (1.0 - 0.35 * m) + self.lp_r * m)
    }
}

/// Stereo Tape Delay with wow/flutter modulation, `Adaa1Tanh` tape saturation, and ping-pong.
#[derive(Clone)]
struct TapeDelay {
    sample_rate: f32,
    buf_l: RingDelay,
    buf_r: RingDelay,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    lp_l: f32,
    lp_r: f32,
    wow_phase: f32,
}

impl TapeDelay {
    fn new(sample_rate: f32) -> Self {
        let fs = sample_rate.max(8000.0);
        // 131072 samples: ~2.73 s at 48 kHz, ~1.36 s at 96 kHz
        Self {
            sample_rate: fs,
            buf_l: RingDelay::new(131_072),
            buf_r: RingDelay::new(131_072),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            dc_l: SrDcBlocker::new(fs, 85.0),
            dc_r: SrDcBlocker::new(fs, 85.0),
            lp_l: 0.0,
            lp_r: 0.0,
            wow_phase: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.dc_l.set_sample_rate(self.sample_rate, 85.0);
        self.dc_r.set_sample_rate(self.sample_rate, 85.0);
    }

    fn clear(&mut self) {
        self.buf_l.clear();
        self.buf_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.wow_phase = 0.0;
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        time_ms: f32,
        feedback: f32,
        mix: f32,
    ) -> (f32, f32) {
        if mix <= 1e-4 {
            return (in_l, in_r);
        }
        self.wow_phase += 0.68 / self.sample_rate;
        if self.wow_phase >= 1.0 {
            self.wow_phase -= 1.0;
        }
        let wow_ms = 0.85 * (self.wow_phase * TAU).sin();
        let ms_to_s = 0.001 * self.sample_rate;
        let dl = ((time_ms + wow_ms) * ms_to_s).clamp(16.0, self.buf_l.max_delay());
        let dr = ((time_ms * 0.75 - wow_ms * 0.8) * ms_to_s).clamp(16.0, self.buf_r.max_delay());

        let tap_l = self.buf_l.read_linear(dl);
        let tap_r = self.buf_r.read_linear(dr);

        let p = lp_pole(3400.0, self.sample_rate);
        self.lp_l = (1.0 - p) * tap_l + p * self.lp_l;
        self.lp_r = (1.0 - p) * tap_r + p * self.lp_r;

        let fb = feedback.clamp(0.0, 0.84);
        let write_l = self.sat_l.process(self.dc_l.process(in_l + self.lp_r * fb) * 1.15) * 0.92;
        let write_r = self.sat_r.process(self.dc_r.process(in_r + self.lp_l * fb) * 1.15) * 0.92;
        self.buf_l.push(write_l);
        self.buf_r.push(write_r);

        let m = mix.clamp(0.0, 1.0);
        (in_l + self.lp_l * m, in_r + self.lp_r * m)
    }
}

/// Dual-tap Hanning-windowed octave-up pitch shifter for ambient Shimmer Reverb.
#[derive(Clone)]
struct OctaveShimmer {
    buf: RingDelay,
    phase: f32,
    win_samples: f32,
}

impl OctaveShimmer {
    fn new(sample_rate: f32) -> Self {
        Self {
            buf: RingDelay::new(8192),
            phase: 0.0,
            win_samples: (0.048 * sample_rate.max(8000.0)).clamp(256.0, 4096.0),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.win_samples = (0.048 * sample_rate.max(8000.0)).clamp(256.0, 4096.0);
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.phase = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        self.buf.push(x);
        // Advancing read pointer at 2x speed => delay shrinks by 1 sample per sample
        self.phase += 1.0 / self.win_samples;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let p0 = self.phase;
        let p1 = if p0 + 0.5 >= 1.0 { p0 - 0.5 } else { p0 + 0.5 };

        let d0 = (1.0 - p0) * self.win_samples + 4.0;
        let d1 = (1.0 - p1) * self.win_samples + 4.0;

        let w0 = 0.5 * (1.0 - (TAU * p0).cos());
        let w1 = 0.5 * (1.0 - (TAU * p1).cos());

        self.buf.read_linear(d0) * w0 + self.buf.read_linear(d1) * w1
    }
}

/// Smooth Optical Compressor for bass leveling (SR-invariant attack/release).
#[derive(Clone, Copy)]
struct OptoCompressor {
    sample_rate: f32,
    env: f32,
    att_a: f32,
    rel_a: f32,
}

impl OptoCompressor {
    fn new(sample_rate: f32) -> Self {
        let mut c = Self {
            sample_rate: sample_rate.max(8000.0),
            env: 0.0,
            att_a: 0.0,
            rel_a: 0.0,
        };
        c.set_sample_rate(sample_rate);
        c
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.att_a = sr_decay(0.008, self.sample_rate);
        self.rel_a = sr_decay(0.140, self.sample_rate);
    }

    fn clear(&mut self) {
        self.env = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32, amount: f32) -> f32 {
        let amt = amount.clamp(0.0, 1.0);
        if amt <= 1e-4 {
            return x;
        }
        let level = x.abs();
        let coeff = if level > self.env { self.att_a } else { self.rel_a };
        self.env = coeff * self.env + (1.0 - coeff) * level;

        let thresh = 0.24 - 0.14 * amt;
        let ratio = 1.0 + 5.0 * amt;
        let gain = if self.env > thresh {
            let over = self.env / thresh.max(1e-4);
            over.powf(1.0 / ratio - 1.0)
        } else {
            1.0
        };
        let makeup = 1.0 + 0.65 * amt;
        x * gain * makeup
    }
}

// ============================================================================
// 1. SympTineEngine — Physical Tine Piano (8 voices)
// ============================================================================

const TINE_VOICES: usize = 8;

#[derive(Debug, Clone, Copy)]
pub struct TinePreset {
    pub bell_amount: f32,
    pub chime_amount: f32,
    pub key_thump: f32,
    pub pickup_bark: f32,
    pub pickup_bias: f32,
    pub preamp_drive: f32,
    pub eq_low: f32,
    pub eq_mid: f32,
    pub eq_high: f32,
    pub tremolo_rate_hz: f32,
    pub tremolo_depth: f32,
    pub phaser_rate_hz: f32,
    pub phaser_depth: f32,
    pub phaser_feedback: f32,
    pub phaser_mix: f32,
    pub chorus_rate_hz: f32,
    pub chorus_depth_ms: f32,
    pub chorus_mix: f32,
    pub plate_mix: f32,
    pub plate_size: f32,
    pub plate_damp: f32,
    pub master_gain: f32,
}

impl TinePreset {
    /// Warm, buttery neo-soul Vintage Stage Tine with lush stereo autopan, BBD chorus & silky plate.
    pub fn neo_soul_butter() -> Self {
        Self {
            bell_amount: 0.42,
            chime_amount: 0.14,
            key_thump: 0.24,
            pickup_bark: 0.34,
            pickup_bias: 0.18,
            preamp_drive: 1.35,
            eq_low: 0.22,
            eq_mid: -0.08,
            eq_high: -0.10,
            tremolo_rate_hz: 3.4,
            tremolo_depth: 0.58,
            phaser_rate_hz: 0.42,
            phaser_depth: 0.62,
            phaser_feedback: 0.35,
            phaser_mix: 0.22,
            chorus_rate_hz: 0.65,
            chorus_depth_ms: 2.8,
            chorus_mix: 0.36,
            plate_mix: 0.28,
            plate_size: 0.64,
            plate_damp: 0.45,
            master_gain: 0.85,
        }
    }

    /// Hot, aggressive barking Stage Tine with close-set asymmetric pickup & driven 12AX7/6L6 stage.
    pub fn barking_stage() -> Self {
        Self {
            bell_amount: 0.62,
            chime_amount: 0.22,
            key_thump: 0.38,
            pickup_bark: 0.82,
            pickup_bias: 0.34,
            preamp_drive: 2.45,
            eq_low: 0.18,
            eq_mid: 0.32,
            eq_high: 0.20,
            tremolo_rate_hz: 5.2,
            tremolo_depth: 0.72,
            phaser_rate_hz: 0.75,
            phaser_depth: 0.70,
            phaser_feedback: 0.48,
            phaser_mix: 0.16,
            chorus_rate_hz: 0.85,
            chorus_depth_ms: 1.8,
            chorus_mix: 0.12,
            plate_mix: 0.18,
            plate_size: 0.48,
            plate_damp: 0.36,
            master_gain: 0.82,
        }
    }
}

#[derive(Clone)]
struct TineVoice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    phase1: f32,
    phase2: f32,
    phase3: f32,
    env1: f32,
    env2: f32,
    env3: f32,
    attack_env: f32,
    thump_env: f32,
    thump_svf: CytomicSvf,
    pickup_sat: Adaa1Tanh,
    pickup_dc: SrDcBlocker,
}

impl TineVoice {
    fn new(sample_rate: f32) -> Self {
        Self {
            active: false,
            held: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            phase1: 0.0,
            phase2: 0.0,
            phase3: 0.0,
            env1: 0.0,
            env2: 0.0,
            env3: 0.0,
            attack_env: 0.0,
            thump_env: 0.0,
            thump_svf: CytomicSvf::new(),
            pickup_sat: Adaa1Tanh::new(),
            pickup_dc: SrDcBlocker::new(sample_rate, 18.0),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.pickup_dc.set_sample_rate(sample_rate, 18.0);
    }

    fn clear(&mut self) {
        self.active = false;
        self.held = false;
        self.env1 = 0.0;
        self.env2 = 0.0;
        self.env3 = 0.0;
        self.attack_env = 0.0;
        self.thump_env = 0.0;
        self.thump_svf.clear();
        self.pickup_sat.clear();
        self.pickup_dc.clear();
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64) {
        let vel = velocity.clamp(0.05, 1.0);
        self.active = true;
        self.held = true;
        self.note = note;
        self.velocity = vel;
        self.age = age;
        self.phase1 = 0.0;
        self.phase2 = 0.0;
        self.phase3 = 0.0;
        self.env1 = vel;
        self.env2 = vel * vel;
        self.env3 = vel * vel * vel;
        self.attack_env = 0.0;
        self.thump_env = vel;
        self.thump_svf.clear();
    }
}

pub struct SympTineEngine {
    sample_rate: f32,
    preset: TinePreset,
    voices: [TineVoice; TINE_VOICES],
    voice_counter: u64,
    sustain_pedal: bool,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    rng: DetRng,
    drive_smooth: Smoother,
    preamp_12ax7: Adaa1Tanh,
    power_6l6: Adaa1Tanh,
    preamp_dc: SrDcBlocker,
    eq: ThreeBandEq,
    trem_phase: f32,
    phaser: OpticalPhaser,
    chorus: BbdChorus,
    plate: Box<PlateReverb>,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,
}

impl SympTineEngine {
    pub fn new(sample_rate: f32, preset: TinePreset) -> Self {
        let fs = sample_rate.max(8000.0);
        let voices = core::array::from_fn(|_| TineVoice::new(fs));
        Self {
            sample_rate: fs,
            preset,
            voices,
            voice_counter: 0,
            sustain_pedal: false,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            rng: DetRng::new(0x5248_4F44_4553_5801),
            drive_smooth: Smoother::new(preset.preamp_drive, 8.0, fs),
            preamp_12ax7: Adaa1Tanh::new(),
            power_6l6: Adaa1Tanh::new(),
            preamp_dc: SrDcBlocker::new(fs, 16.0),
            eq: ThreeBandEq::new(130.0, 820.0, 3800.0),
            trem_phase: 0.0,
            phaser: OpticalPhaser::new(fs),
            chorus: BbdChorus::new(fs),
            plate: Box::new(PlateReverb::new(fs)),
            out_dc_l: SrDcBlocker::new(fs, 15.0),
            out_dc_r: SrDcBlocker::new(fs, 15.0),
        }
    }

    pub fn set_preset(&mut self, preset: TinePreset) {
        self.preset = preset;
        self.drive_smooth.set_target(preset.preamp_drive);
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        for v in &mut self.voices {
            v.set_sample_rate(fs);
        }
        self.drive_smooth.set_time_ms(8.0, fs);
        self.preamp_dc.set_sample_rate(fs, 16.0);
        self.phaser.set_sample_rate(fs);
        self.chorus.set_sample_rate(fs);
        self.plate.set_sample_rate(fs);
        self.out_dc_l.set_sample_rate(fs, 15.0);
        self.out_dc_r.set_sample_rate(fs, 15.0);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.sustain_pedal = false;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.preamp_12ax7.clear();
        self.power_6l6.clear();
        self.preamp_dc.clear();
        self.eq.clear();
        self.trem_phase = 0.0;
        self.phaser.clear();
        self.chorus.clear();
        self.plate.clear();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0001 {
                    self.release_note(note);
                    return;
                }
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let age = self.voice_counter;
                let mut slot = 0usize;
                let mut best_score = f32::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        slot = i;
                        break;
                    }
                    let score = if v.note == note {
                        -1.0
                    } else {
                        v.env1 + (v.age as f32) * 1e-9
                    };
                    if score < best_score {
                        best_score = score;
                        slot = i;
                    }
                }
                self.voices[slot].note_on(note, velocity, age);
            }
            SympEventKind::NoteOff { note } => {
                self.release_note(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc, value } => match cc {
                1 => self.mod_wheel = value.clamp(0.0, 1.0),
                64 => self.sustain_pedal = value >= 0.5,
                _ => {}
            },
            _ => {}
        }
    }

    fn release_note(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.held = false;
            }
        }
    }

    /// Zero-allocation, sample-accurate polyphonic rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let fs = self.sample_rate;
        let att_a = sr_decay(0.0018, fs);
        let thump_a = sr_decay(0.009, fs);
        let damp_a = sr_decay(0.045, fs);
        let nyq_guard = fs * 0.44;
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let drive = self.drive_smooth.next().clamp(0.5, 4.0);
            let mut bus_mono = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let f0 = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi);
                // Register-dependent tine decay times (longer in bass, tighter in treble)
                let reg = ((v.note as f32 - 36.0) / 48.0).clamp(0.0, 1.2);
                let tau1 = (4.2 - 2.6 * reg).clamp(0.9, 4.8);
                let tau2 = (0.48 - 0.30 * reg).clamp(0.08, 0.55);
                let tau3 = (0.075 - 0.045 * reg).clamp(0.018, 0.09);

                let damped = !v.held && !self.sustain_pedal;
                let d1 = if damped { damp_a } else { sr_decay(tau1, fs) };
                let d2 = if damped { damp_a } else { sr_decay(tau2, fs) };
                let d3 = if damped { damp_a } else { sr_decay(tau3, fs) };

                v.attack_env = 1.0 - (1.0 - v.attack_env) * att_a;
                v.env1 *= d1;
                v.env2 *= d2;
                v.env3 *= d3;
                v.thump_env *= thump_a;

                if v.env1 < 1e-5 && v.env2 < 1e-5 && v.thump_env < 1e-5 {
                    v.active = false;
                    continue;
                }

                // Slight pitch excursion at strike onset from nonlinear tine stiffness
                let strike_pitch = 1.0 + 0.0035 * v.velocity * v.thump_env;
                let f1 = f0 * strike_pitch;
                let f2 = f0 * 6.267;
                let f3 = f0 * 17.54;

                v.phase1 += (f1 / fs).clamp(1e-6, 0.46);
                if v.phase1 >= 1.0 {
                    v.phase1 -= 1.0;
                }
                let s1 = (v.phase1 * TAU).sin() * v.env1;
                // Subtle tonebar 2nd harmonic warmth for singing sustain body
                let s_bar = if f1 * 2.0 < nyq_guard {
                    (v.phase1 * 2.0 * TAU).sin() * v.env1 * (0.04 + 0.06 * v.velocity)
                } else {
                    0.0
                };

                let s2 = if f2 < nyq_guard {
                    v.phase2 += f2 / fs;
                    if v.phase2 >= 1.0 {
                        v.phase2 -= 1.0;
                    }
                    (v.phase2 * TAU).sin() * v.env2 * self.preset.bell_amount
                } else {
                    0.0
                };

                let s3 = if f3 < nyq_guard {
                    v.phase3 += f3 / fs;
                    if v.phase3 >= 1.0 {
                        v.phase3 -= 1.0;
                    }
                    (v.phase3 * TAU).sin() * v.env3 * self.preset.chime_amount
                } else {
                    0.0
                };

                // Mechanical keybed / neoprene hammer tip thump (velocity-scaled brightness)
                let noise = self.rng.next_bipolar();
                let thump_fc = ((150.0 + f0 * 0.42) * (0.75 + 0.55 * v.velocity)).clamp(120.0, 1100.0);
                let thump = v.thump_svf.process(noise * v.thump_env, thump_fc, 2.4, SvfMode::Bp12, fs)
                    * self.preset.key_thump
                    * 1.4;

                let tine = (s1 + s_bar + s2 + s3) * v.attack_env;

                // Asymmetric nonlinear magnetic pickup ("bark" even-harmonic overdrive on high velocity)
                let bark_gain = 1.0 + self.preset.pickup_bark * (1.2 + 2.4 * v.velocity);
                let asym = self.preset.pickup_bias * self.preset.pickup_bark;
                let flux_in = tine * bark_gain + asym * (tine * tine * 1.6 + 0.35);
                let picked = v.pickup_dc.process(v.pickup_sat.process(flux_in)) / bark_gain.sqrt();

                bus_mono += (picked + thump) * 0.36;
            }

            // 12AX7 preamp -> 6L6 power stage (ADAA1 anti-aliased) -> 3-band EQ
            let pre = self.preamp_12ax7.process(bus_mono * drive + 0.06 * (drive - 1.0).max(0.0));
            let pwr = self.power_6l6.process(pre * 1.15) / drive.sqrt();
            let eqd = self.eq.process(
                self.preamp_dc.process(pwr),
                self.preset.eq_low,
                self.preset.eq_mid,
                self.preset.eq_high,
                fs,
            );

            // Stage Tine Stereo Autopan Vibrato
            let trem_depth = (self.preset.tremolo_depth + self.mod_wheel * 0.35).clamp(0.0, 1.0);
            self.trem_phase += self.preset.tremolo_rate_hz.clamp(0.2, 12.0) / fs;
            if self.trem_phase >= 1.0 {
                self.trem_phase -= 1.0;
            }
            let pan_lfo = (self.trem_phase * TAU).sin() * trem_depth * 0.85;
            let (gl, gr) = pan_gains(pan_lfo);
            let mut l = eqd * gl * 1.32;
            let mut r = eqd * gr * 1.32;

            // 4-Stage Optical Phaser
            (l, r) = self.phaser.process(
                l,
                r,
                self.preset.phaser_rate_hz,
                self.preset.phaser_depth,
                self.preset.phaser_feedback,
                self.preset.phaser_mix,
            );

            // BBD Stereo Chorus
            (l, r) = self.chorus.process(
                l,
                r,
                self.preset.chorus_rate_hz,
                self.preset.chorus_depth_ms,
                self.preset.chorus_mix,
            );

            // Vintage Plate Reverb
            let (pl, pr) = self.plate.process(l, r, self.preset.plate_size, self.preset.plate_damp);
            let pm = self.preset.plate_mix.clamp(0.0, 1.0);
            l = (l * (1.0 - 0.35 * pm) + pl * pm) * self.preset.master_gain;
            r = (r * (1.0 - 0.35 * pm) + pr * pm) * self.preset.master_gain;

            out_l[i] = soft_limit(self.out_dc_l.process(l));
            out_r[i] = soft_limit(self.out_dc_r.process(r));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// 2. SympGrandEngine — Continuum Physical Modeling Piano (12 voices)
// ============================================================================

const PIANO_VOICES: usize = 12;
const SOUNDBOARD_MODES: usize = 16;

/// 16-mode spruce grand piano soundboard modal parameters: `(freq_hz, q, gain, pan)`.
const PIANO_SOUNDBOARD_TABLE: [(f32, f32, f32, f32); SOUNDBOARD_MODES] = [
    (92.0,   12.0, 0.95, -0.35),
    (128.0,  14.0, 1.05,  0.30),
    (176.0,  13.0, 0.88, -0.45),
    (238.0,  12.0, 0.92,  0.42),
    (318.0,  11.0, 0.82, -0.25),
    (412.0,  11.0, 0.78,  0.28),
    (536.0,  10.0, 0.74, -0.50),
    (685.0,  10.0, 0.70,  0.48),
    (870.0,   9.5, 0.64, -0.32),
    (1120.0,  9.0, 0.58,  0.35),
    (1440.0,  8.5, 0.52, -0.42),
    (1830.0,  8.5, 0.46,  0.40),
    (2290.0,  8.0, 0.38, -0.28),
    (2840.0,  8.0, 0.32,  0.30),
    (3480.0,  7.5, 0.25, -0.22),
    (4250.0,  7.5, 0.18,  0.22),
];

#[derive(Clone)]
struct SpruceSoundboard {
    sample_rate: f32,
    b0: [f32; SOUNDBOARD_MODES],
    c1: [f32; SOUNDBOARD_MODES],
    c2: [f32; SOUNDBOARD_MODES],
    y1: [f32; SOUNDBOARD_MODES],
    y2: [f32; SOUNDBOARD_MODES],
    pan_l: [f32; SOUNDBOARD_MODES],
    pan_r: [f32; SOUNDBOARD_MODES],
}

impl SpruceSoundboard {
    fn new(sample_rate: f32) -> Self {
        let mut sb = Self {
            sample_rate: sample_rate.max(8000.0),
            b0: [0.0; SOUNDBOARD_MODES],
            c1: [0.0; SOUNDBOARD_MODES],
            c2: [0.0; SOUNDBOARD_MODES],
            y1: [0.0; SOUNDBOARD_MODES],
            y2: [0.0; SOUNDBOARD_MODES],
            pan_l: [0.0; SOUNDBOARD_MODES],
            pan_r: [0.0; SOUNDBOARD_MODES],
        };
        sb.configure(sample_rate);
        sb
    }

    fn configure(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        let nyq = self.sample_rate * 0.44;
        for (i, &(f_raw, q, gain, pan)) in PIANO_SOUNDBOARD_TABLE.iter().enumerate() {
            let f = f_raw.clamp(40.0, nyq);
            let w0 = TAU * f / self.sample_rate;
            let bw = f / q.max(3.0);
            let r = (-PI * bw / self.sample_rate).exp().clamp(0.45, 0.9985);
            self.b0[i] = (1.0 - r) * gain * 0.18;
            self.c1[i] = 2.0 * r * w0.cos();
            self.c2[i] = -(r * r);
            let (gl, gr) = pan_gains(pan);
            self.pan_l[i] = gl;
            self.pan_r[i] = gr;
        }
    }

    fn clear(&mut self) {
        self.y1.fill(0.0);
        self.y2.fill(0.0);
    }

    #[inline]
    fn process(&mut self, x: f32) -> (f32, f32) {
        let mut l = 0.0_f32;
        let mut r = 0.0_f32;
        for i in 0..SOUNDBOARD_MODES {
            let y = self.b0[i] * x + self.c1[i] * self.y1[i] + self.c2[i] * self.y2[i];
            self.y2[i] = self.y1[i];
            self.y1[i] = y;
            l += y * self.pan_l[i];
            r += y * self.pan_r[i];
        }
        (l, r)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GrandPreset {
    pub hammer_stiffness_k: f32,
    pub hammer_damping: f32,
    pub felt_thump: f32,
    pub unison_detune_cents: f32,
    pub unison_coupling: f32,
    pub inharmonicity_b: f32,
    pub string_brightness: f32,
    pub sympathetic_amount: f32,
    pub soundboard_mix: f32,
    pub stereo_width: f32,
    pub plate_mix: f32,
    pub plate_size: f32,
    pub plate_damp: f32,
    pub master_gain: f32,
}

impl GrandPreset {
    /// 9-foot Concert Grand with crisp felt hammer, shimmering unison aftersound & hall plate.
    pub fn concert_grand() -> Self {
        Self {
            hammer_stiffness_k: 1.05,
            hammer_damping: 0.18,
            felt_thump: 0.14,
            unison_detune_cents: 0.95,
            unison_coupling: 0.018,
            inharmonicity_b: 0.36,
            string_brightness: 0.86,
            sympathetic_amount: 0.24,
            soundboard_mix: 0.42,
            stereo_width: 0.72,
            plate_mix: 0.28,
            plate_size: 0.72,
            plate_damp: 0.38,
            master_gain: 0.90,
        }
    }

    /// Intimate soft-felt upright/studio piano with warm damping, close felt thump & cozy room.
    pub fn felt_intimate() -> Self {
        Self {
            hammer_stiffness_k: 0.42,
            hammer_damping: 0.46,
            felt_thump: 0.44,
            unison_detune_cents: 1.35,
            unison_coupling: 0.012,
            inharmonicity_b: 0.28,
            string_brightness: 0.56,
            sympathetic_amount: 0.18,
            soundboard_mix: 0.52,
            stereo_width: 0.54,
            plate_mix: 0.18,
            plate_size: 0.44,
            plate_damp: 0.68,
            master_gain: 0.95,
        }
    }
}

#[derive(Clone)]
struct PianoVoice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    // Hunt-Crossley nonlinear felt hammer state (p = 2.6)
    hammer_active: bool,
    hammer_y: f32,
    hammer_v: f32,
    hammer_prev_delta: f32,
    hammer_mass: f32,
    hammer_k: f32,
    felt_env: f32,
    felt_svf: CytomicSvf,
    // Per-voice velocity-to-brightness hammer shaper, two-stage shimmer, and woody bridge knock
    hammer_svf: CytomicSvf,
    shimmer_env: f32,
    knock_env: f32,
    knock_svf: CytomicSvf,
    // Coupled 2-string unison waveguides + 2-stage all-pass dispersion
    str_a: FracDelayLine,
    str_b: FracDelayLine,
    loss_a: LossFilter,
    loss_b: LossFilter,
    disp_a1: Allpass1,
    disp_a2: Allpass1,
    disp_b1: Allpass1,
    disp_b2: Allpass1,
    dc_a: SrDcBlocker,
    dc_b: SrDcBlocker,
    energy_env: f32,
}

impl PianoVoice {
    fn new(sample_rate: f32) -> Self {
        Self {
            active: false,
            held: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            hammer_active: false,
            hammer_y: 0.0,
            hammer_v: 0.0,
            hammer_prev_delta: 0.0,
            hammer_mass: 1.0,
            hammer_k: 1.0,
            felt_env: 0.0,
            felt_svf: CytomicSvf::new(),
            hammer_svf: CytomicSvf::new(),
            shimmer_env: 0.0,
            knock_env: 0.0,
            knock_svf: CytomicSvf::new(),
            str_a: FracDelayLine::new(),
            str_b: FracDelayLine::new(),
            loss_a: LossFilter::new(),
            loss_b: LossFilter::new(),
            disp_a1: Allpass1::new(),
            disp_a2: Allpass1::new(),
            disp_b1: Allpass1::new(),
            disp_b2: Allpass1::new(),
            dc_a: SrDcBlocker::new(sample_rate, 16.0),
            dc_b: SrDcBlocker::new(sample_rate, 16.0),
            energy_env: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.dc_a.set_sample_rate(sample_rate, 16.0);
        self.dc_b.set_sample_rate(sample_rate, 16.0);
    }

    fn clear(&mut self) {
        self.active = false;
        self.held = false;
        self.hammer_active = false;
        self.hammer_y = 0.0;
        self.hammer_v = 0.0;
        self.hammer_prev_delta = 0.0;
        self.felt_env = 0.0;
        self.felt_svf.clear();
        self.hammer_svf.clear();
        self.shimmer_env = 0.0;
        self.knock_env = 0.0;
        self.knock_svf.clear();
        self.str_a.clear();
        self.str_b.clear();
        self.loss_a.clear();
        self.loss_b.clear();
        self.disp_a1.clear();
        self.disp_a2.clear();
        self.disp_b1.clear();
        self.disp_b2.clear();
        self.dc_a.clear();
        self.dc_b.clear();
        self.energy_env = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64, preset: &GrandPreset) {
        let vel = velocity.clamp(0.05, 1.0);
        let reuse_same = self.active && self.note == note;
        if !reuse_same {
            self.str_a.clear();
            self.str_b.clear();
            self.loss_a.clear();
            self.loss_b.clear();
            self.disp_a1.clear();
            self.disp_a2.clear();
            self.disp_b1.clear();
            self.disp_b2.clear();
            self.dc_a.clear();
            self.dc_b.clear();
        }
        self.active = true;
        self.held = true;
        self.note = note;
        self.velocity = vel;
        self.age = age;

        // Register-scaled hammer mass & Hunt-Crossley stiffness K
        let reg = ((note as f32 - 21.0) / 87.0).clamp(0.0, 1.0);
        self.hammer_mass = (1.35 - 0.85 * reg).clamp(0.35, 1.5);
        self.hammer_k = preset.hammer_stiffness_k * (0.75 + 1.25 * reg);
        self.hammer_y = 0.001;
        // Strike velocity scaled smoothly for Hunt-Crossley compression
        self.hammer_v = 0.35 + 1.45 * vel.powf(1.25);
        self.hammer_prev_delta = 0.0;
        self.hammer_active = true;
        self.felt_env = vel;
        self.shimmer_env = vel;
        self.knock_env = vel;
        self.energy_env = vel;
        self.felt_svf.clear();
        self.hammer_svf.clear();
        self.knock_svf.clear();
    }
}

pub struct SympGrandEngine {
    sample_rate: f32,
    preset: GrandPreset,
    voices: Vec<PianoVoice>,
    voice_counter: u64,
    sustain_pedal: f32,
    sustain_smooth: Smoother,
    pitch_bend_semi: f32,
    sympathetic_bus: f32,
    symp_lp: f32,
    rng: DetRng,
    soundboard: SpruceSoundboard,
    plate: Box<PlateReverb>,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,
}

impl SympGrandEngine {
    pub fn new(sample_rate: f32, preset: GrandPreset) -> Self {
        let fs = sample_rate.max(8000.0);
        let mut voices = Vec::with_capacity(PIANO_VOICES);
        for _ in 0..PIANO_VOICES {
            voices.push(PianoVoice::new(fs));
        }
        Self {
            sample_rate: fs,
            preset,
            voices,
            voice_counter: 0,
            sustain_pedal: 0.0,
            sustain_smooth: Smoother::new(0.0, 12.0, fs),
            pitch_bend_semi: 0.0,
            sympathetic_bus: 0.0,
            symp_lp: 0.0,
            rng: DetRng::new(0x5048_5953_4958_5002),
            soundboard: SpruceSoundboard::new(fs),
            plate: Box::new(PlateReverb::new(fs)),
            out_dc_l: SrDcBlocker::new(fs, 14.0),
            out_dc_r: SrDcBlocker::new(fs, 14.0),
        }
    }

    pub fn set_preset(&mut self, preset: GrandPreset) {
        self.preset = preset;
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        for v in &mut self.voices {
            v.set_sample_rate(fs);
        }
        self.sustain_smooth.set_time_ms(12.0, fs);
        self.soundboard.configure(fs);
        self.plate.set_sample_rate(fs);
        self.out_dc_l.set_sample_rate(fs, 14.0);
        self.out_dc_r.set_sample_rate(fs, 14.0);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.sustain_pedal = 0.0;
        self.sustain_smooth.reset(0.0);
        self.pitch_bend_semi = 0.0;
        self.sympathetic_bus = 0.0;
        self.symp_lp = 0.0;
        self.soundboard.clear();
        self.plate.clear();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0001 {
                    self.release_note(note);
                    return;
                }
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let age = self.voice_counter;
                let mut slot = 0usize;
                let mut best_score = f32::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        slot = i;
                        break;
                    }
                    let score = if v.note == note {
                        -1.0
                    } else {
                        v.energy_env + (v.age as f32) * 1e-9
                    };
                    if score < best_score {
                        best_score = score;
                        slot = i;
                    }
                }
                self.voices[slot].note_on(note, velocity, age, &self.preset);
            }
            SympEventKind::NoteOff { note } => {
                self.release_note(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                if cc == 64 {
                    self.sustain_pedal = value.clamp(0.0, 1.0);
                    self.sustain_smooth.set_target(self.sustain_pedal);
                }
            }
            _ => {}
        }
    }

    fn release_note(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.held = false;
            }
        }
    }

    /// Zero-allocation, sample-accurate polyphonic piano rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let fs = self.sample_rate;
        let felt_decay = sr_decay(0.011, fs);
        let knock_decay = sr_decay(0.028, fs);
        let shimmer_decay = sr_decay(0.115, fs);
        let env_decay = sr_decay(0.035, fs);
        let symp_pole = lp_pole(2200.0, fs);
        // Normalized discrete time step for Hunt-Crossley felt hammer ODE (2 sub-steps/sample)
        let dt_sub = 48_000.0 / (2.0 * fs) * 0.042;
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let pedal = self.sustain_smooth.next().clamp(0.0, 1.0);
            let symp_in = self.symp_lp * self.preset.sympathetic_amount * (0.12 + 0.88 * pedal);
            let mut bridge_sum = 0.0_f32;
            let mut dry_l = 0.0_f32;
            let mut dry_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let reg = ((v.note as f32 - 21.0) / 87.0).clamp(0.0, 1.0);
                // Railsback stretched piano tuning + slight unison spread
                let stretch_semi = railsback_cents(v.note) * 0.01;
                let midi_f = v.note as f32 + stretch_semi + self.pitch_bend_semi;
                let detune_semi = self.preset.unison_detune_cents * 0.005;
                let fa = midi_note_to_hz(midi_f - detune_semi);
                let fb = midi_note_to_hz(midi_f + detune_semi);

                // Dispersion coefficient B increases toward extreme bass & high treble
                let disp_c = (self.preset.inharmonicity_b * (0.20 + 0.65 * reg)).clamp(0.02, 0.58);
                let disp_delay = 2.0 * Allpass1::phase_delay_samples(disp_c);

                // Two-stage brightness: initial transient shimmer + singing sustain tail (SR-invariant)
                v.shimmer_env *= shimmer_decay;
                let damper = if v.held { 0.0 } else { (1.0 - pedal).clamp(0.0, 1.0) };
                let vel_bright_scale = 0.82 + 0.18 * v.velocity;
                let base_bright = (self.preset.string_brightness * vel_bright_scale
                    - 0.22 * reg
                    + 0.07 * v.shimmer_env)
                    .clamp(0.24, 0.95);
                let bright_48k = (base_bright * (1.0 - 0.55 * damper)).clamp(0.12, 0.95);
                let bright = sr_brightness(bright_48k, fs);
                let loss_delay = LossFilter::phase_delay_samples(bright);

                // Sample-rate-invariant loop gain (RT60 shorter in treble, fast under damper)
                let tau_ring = (7.8 - 5.2 * reg).clamp(1.3, 8.8);
                let tau_eff = tau_ring * (1.0 - damper) + 0.055 * damper;
                let per_cycle_a = (-1.0 / (tau_eff * fa.max(25.0))).exp().clamp(0.86, 0.9993);
                let per_cycle_b = (-1.0 / ((tau_eff * 1.05) * fb.max(25.0))).exp().clamp(0.86, 0.9993);

                let delay_a = (fs / fa - disp_delay - loss_delay).clamp(2.0, (MAX_DELAY - 8) as f32);
                let delay_b = (fs / fb - disp_delay - loss_delay).clamp(2.0, (MAX_DELAY - 8) as f32);

                let raw_a = v.str_a.read(delay_a);
                let raw_b = v.str_b.read(delay_b);

                // Hunt-Crossley nonlinear felt hammer interaction: F = K * delta^2.6 * (1 + alpha * delta_dot)
                let mut hammer_force = 0.0_f32;
                if v.hammer_active {
                    let y_string = 0.5 * (raw_a + raw_b);
                    for _ in 0..2 {
                        let delta = (v.hammer_y - y_string).max(0.0);
                        let delta_dot = (delta - v.hammer_prev_delta) / dt_sub.max(1e-4);
                        v.hammer_prev_delta = delta;
                        if delta > 0.0 {
                            let h_damp = (1.0 + self.preset.hammer_damping * delta_dot).clamp(0.15, 2.5);
                            let f_hc = (v.hammer_k * delta.powf(2.6) * h_damp).min(2.2);
                            hammer_force += f_hc * 0.5;
                            v.hammer_v -= (f_hc / v.hammer_mass) * dt_sub;
                        }
                        v.hammer_y += v.hammer_v * dt_sub;
                        if v.hammer_y < y_string && v.hammer_v < 0.0 {
                            v.hammer_active = false;
                            break;
                        }
                    }
                }

                // Per-voice velocity-to-brightness felt hammer LP (pp = warm/soft, ff = bright/hard)
                let stiff_scale = (self.preset.hammer_stiffness_k / 1.05).clamp(0.35, 1.9);
                let hammer_fc =
                    ((650.0 + 9200.0 * v.velocity.powf(1.55) * stiff_scale) * (0.75 + 0.5 * reg))
                        .clamp(450.0, fs * 0.42);
                let shaped_hammer = v.hammer_svf.process(hammer_force, hammer_fc, 0.72, SvfMode::Lp12, fs);

                // Subtle mechanical felt thump + woody soundboard knock in first 25-45 ms
                v.felt_env *= felt_decay;
                v.knock_env *= knock_decay;
                let noise = self.rng.next_bipolar();
                let felt_noise = noise * v.felt_env;
                let felt_thump = v
                    .felt_svf
                    .process(felt_noise, 260.0 + 380.0 * reg, 1.6, SvfMode::Bp12, fs)
                    * self.preset.felt_thump
                    * 0.35;
                let knock_fc = (135.0 + 165.0 * reg).clamp(110.0, 340.0);
                let wood_knock = v
                    .knock_svf
                    .process(noise * v.knock_env, knock_fc, 2.2, SvfMode::Bp12, fs)
                    * (0.06 + 0.14 * self.preset.felt_thump);

                // Weinreich resistive bridge coupling: in-phase motion decays faster (prompt sound)
                // while anti-phase motion rings on as a singing aftersound with organic unison beating.
                let bridge_r = (self.preset.unison_coupling * 0.45).clamp(0.0, 0.032);
                let symp_drive = symp_in * (1.0 - damper) * 0.025;
                let sr_impulse_scale = (48_000.0 / fs).clamp(0.25, 2.0);
                let exc = shaped_hammer * 0.30 * sr_impulse_scale + symp_drive;

                let fb_a = v.dc_a.process(
                    v.disp_a2
                        .process(v.disp_a1.process(v.loss_a.process(raw_a, bright, per_cycle_a), disp_c), disp_c),
                );
                let fb_b = v.dc_b.process(
                    v.disp_b2
                        .process(v.disp_b1.process(v.loss_b.process(raw_b, bright, per_cycle_b), disp_c), disp_c),
                );

                // Passive Weinreich resistive bridge coupling (`|1 - 2*bridge_r| < 1`)
                let in_phase_loss = bridge_r * (fb_a + fb_b);
                let next_a = (fb_a - in_phase_loss + exc).clamp(-2.0, 2.0);
                let next_b = (fb_b - in_phase_loss + exc * 0.92).clamp(-2.0, 2.0);
                v.str_a.push(next_a);
                v.str_b.push(next_b);

                let voice_sig = (raw_a + raw_b) * 0.5 + felt_thump + wood_knock;
                v.energy_env = v.energy_env * env_decay + voice_sig.abs() * (1.0 - env_decay);
                if !v.hammer_active && !v.held && v.energy_env < 2e-5 && v.felt_env < 1e-5 {
                    v.active = false;
                }

                bridge_sum += voice_sig;

                // Natural bass-left to treble-right player perspective
                let key_pan = ((v.note as f32 - 60.0) / 42.0).clamp(-1.0, 1.0) * self.preset.stereo_width;
                let (gl, gr) = pan_gains(key_pan);
                dry_l += voice_sig * gl;
                dry_r += voice_sig * gr;
            }

            // Update shared bridge sympathetic resonance bus
            self.sympathetic_bus = bridge_sum * 0.25;
            self.symp_lp = (1.0 - symp_pole) * self.sympathetic_bus + symp_pole * self.symp_lp;

            // 16-mode spruce soundboard + direct radiation
            let (sb_l, sb_r) = self.soundboard.process(bridge_sum);
            let sbm = self.preset.soundboard_mix.clamp(0.0, 1.0);
            let mix_l = dry_l * (1.0 - 0.35 * sbm) + sb_l * sbm * 1.45;
            let mix_r = dry_r * (1.0 - 0.35 * sbm) + sb_r * sbm * 1.45;

            // Concert / Studio Plate Reverb
            let (pl, pr) = self.plate.process(mix_l, mix_r, self.preset.plate_size, self.preset.plate_damp);
            let pm = self.preset.plate_mix.clamp(0.0, 1.0);
            let l = (mix_l * (1.0 - 0.30 * pm) + pl * pm) * self.preset.master_gain * 0.65;
            let r = (mix_r * (1.0 - 0.30 * pm) + pr * pm) * self.preset.master_gain * 0.65;

            out_l[i] = soft_limit(self.out_dc_l.process(l));
            out_r[i] = soft_limit(self.out_dc_r.process(r));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// 3. SympGuitarEngine — Pure-DSP Electric Guitar, Amp & Swell Rig (6 voices)
// ============================================================================

const GUITAR_VOICES: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuitarArticulation {
    Pick,
    Finger,
    VolumeSwell,
    PalmMute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickupPosition {
    Neck,
    NeckMid,
    Mid,
    BridgeMid,
    Bridge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmpHead {
    CleanCombo,
    AcChime,
    CrunchStack,
    HiGainLead,
}

#[derive(Debug, Clone, Copy)]
pub struct GuitarPreset {
    pub articulation: GuitarArticulation,
    pub pickup: PickupPosition,
    pub amp_head: AmpHead,
    pub amp_gain: f32,
    pub eq_low: f32,
    pub eq_mid: f32,
    pub eq_high: f32,
    pub cab_resonance: f32,
    pub tremolo_rate_hz: f32,
    pub tremolo_depth: f32,
    pub chorus_rate_hz: f32,
    pub chorus_depth_ms: f32,
    pub chorus_mix: f32,
    pub delay_time_ms: f32,
    pub delay_feedback: f32,
    pub delay_mix: f32,
    pub plate_mix: f32,
    pub plate_size: f32,
    pub plate_damp: f32,
    pub shimmer_amount: f32,
    pub master_gain: f32,
}

impl GuitarPreset {
    /// Vintage Humbucker through a Crunch Stack head & 4x12 cab with subtle tape slap & plate.
    pub fn humbucker_vintage() -> Self {
        Self {
            articulation: GuitarArticulation::Pick,
            pickup: PickupPosition::Bridge,
            amp_head: AmpHead::CrunchStack,
            amp_gain: 0.62,
            eq_low: 0.16,
            eq_mid: 0.24,
            eq_high: 0.12,
            cab_resonance: 0.65,
            tremolo_rate_hz: 4.5,
            tremolo_depth: 0.0,
            chorus_rate_hz: 0.7,
            chorus_depth_ms: 1.5,
            chorus_mix: 0.08,
            delay_time_ms: 340.0,
            delay_feedback: 0.28,
            delay_mix: 0.18,
            plate_mix: 0.22,
            plate_size: 0.56,
            plate_damp: 0.44,
            shimmer_amount: 0.0,
            master_gain: 0.82,
        }
    }

    /// Ethereal volume-swell ambient guitar through AC Chime, stereo chorus, tape delay & shimmer.
    pub fn ambient_swell() -> Self {
        Self {
            articulation: GuitarArticulation::VolumeSwell,
            pickup: PickupPosition::NeckMid,
            amp_head: AmpHead::AcChime,
            amp_gain: 0.36,
            eq_low: -0.05,
            eq_mid: 0.08,
            eq_high: 0.28,
            cab_resonance: 0.48,
            tremolo_rate_hz: 2.6,
            tremolo_depth: 0.18,
            chorus_rate_hz: 0.55,
            chorus_depth_ms: 3.4,
            chorus_mix: 0.44,
            delay_time_ms: 460.0,
            delay_feedback: 0.54,
            delay_mix: 0.38,
            plate_mix: 0.48,
            plate_size: 0.88,
            plate_damp: 0.28,
            shimmer_amount: 0.42,
            master_gain: 0.84,
        }
    }
}

#[derive(Clone)]
struct GuitarVoice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    str_line: FracDelayLine,
    loss: LossFilter,
    disp: Allpass1,
    dc: SrDcBlocker,
    pluck_svf: CytomicSvf,
    knock_svf: CytomicSvf,
    pluck_remaining: usize,
    pluck_total: usize,
    shimmer_env: f32,
    knock_env: f32,
    swell_env: f32,
    energy_env: f32,
}

impl GuitarVoice {
    fn new(sample_rate: f32) -> Self {
        Self {
            active: false,
            held: false,
            note: 52,
            velocity: 0.0,
            age: 0,
            str_line: FracDelayLine::new(),
            loss: LossFilter::new(),
            disp: Allpass1::new(),
            dc: SrDcBlocker::new(sample_rate, 22.0),
            pluck_svf: CytomicSvf::new(),
            knock_svf: CytomicSvf::new(),
            pluck_remaining: 0,
            pluck_total: 1,
            shimmer_env: 0.0,
            knock_env: 0.0,
            swell_env: 1.0,
            energy_env: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.dc.set_sample_rate(sample_rate, 22.0);
    }

    fn clear(&mut self) {
        self.active = false;
        self.held = false;
        self.str_line.clear();
        self.loss.clear();
        self.disp.clear();
        self.dc.clear();
        self.pluck_svf.clear();
        self.knock_svf.clear();
        self.pluck_remaining = 0;
        self.shimmer_env = 0.0;
        self.knock_env = 0.0;
        self.swell_env = 1.0;
        self.energy_env = 0.0;
    }

    fn note_on(
        &mut self,
        note: u8,
        velocity: f32,
        age: u64,
        articulation: GuitarArticulation,
        sample_rate: f32,
    ) {
        let vel = velocity.clamp(0.05, 1.0);
        let reuse_same = self.active && self.note == note;
        if !reuse_same {
            self.str_line.clear();
            self.loss.clear();
            self.disp.clear();
            self.dc.clear();
        }
        self.active = true;
        self.held = true;
        self.note = note;
        self.velocity = vel;
        self.age = age;
        let f0 = midi_note_to_hz(note as f32).max(55.0);
        // Excitation burst lasts ~1 period for natural Karplus-Strong / waveguide pluck
        let burst = ((sample_rate / f0) as usize).clamp(24, 512);
        self.pluck_remaining = burst;
        self.pluck_total = burst;
        self.shimmer_env = vel;
        self.knock_env = vel;
        self.swell_env = if articulation == GuitarArticulation::VolumeSwell {
            0.0
        } else {
            1.0
        };
        self.energy_env = vel;
        self.pluck_svf.clear();
        self.knock_svf.clear();
    }
}

pub struct SympGuitarEngine {
    sample_rate: f32,
    preset: GuitarPreset,
    voices: Vec<GuitarVoice>,
    voice_counter: u64,
    sustain_pedal: bool,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    expression: f32,
    expr_smooth: Smoother,
    vib_phase: f32,
    rng: DetRng,
    // Pickup RLC + 4-stage cascaded tube amp + tone stack + 4x12 cab
    pickup_svf: CytomicSvf,
    pre_hp: CytomicSvf,
    tube_stages: [Adaa1Tanh; 4],
    amp_dc: SrDcBlocker,
    tone_stack: ThreeBandEq,
    cab_hp: CytomicSvf,
    cab_mid: CytomicSvf,
    cab_lp: CytomicSvf,
    // Post-amp FX chain
    trem_phase: f32,
    chorus: BbdChorus,
    tape_delay: TapeDelay,
    shimmer: OctaveShimmer,
    shimmer_fb: f32,
    plate: Box<PlateReverb>,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,
}

impl SympGuitarEngine {
    pub fn new(sample_rate: f32, preset: GuitarPreset) -> Self {
        let fs = sample_rate.max(8000.0);
        let mut voices = Vec::with_capacity(GUITAR_VOICES);
        for _ in 0..GUITAR_VOICES {
            voices.push(GuitarVoice::new(fs));
        }
        Self {
            sample_rate: fs,
            preset,
            voices,
            voice_counter: 0,
            sustain_pedal: false,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            expression: 1.0,
            expr_smooth: Smoother::new(1.0, 12.0, fs),
            vib_phase: 0.0,
            rng: DetRng::new(0x4755_4954_4152_5803),
            pickup_svf: CytomicSvf::new(),
            pre_hp: CytomicSvf::new(),
            tube_stages: [Adaa1Tanh::new(); 4],
            amp_dc: SrDcBlocker::new(fs, 25.0),
            tone_stack: ThreeBandEq::new(140.0, 950.0, 3400.0),
            cab_hp: CytomicSvf::new(),
            cab_mid: CytomicSvf::new(),
            cab_lp: CytomicSvf::new(),
            trem_phase: 0.0,
            chorus: BbdChorus::new(fs),
            tape_delay: TapeDelay::new(fs),
            shimmer: OctaveShimmer::new(fs),
            shimmer_fb: 0.0,
            plate: Box::new(PlateReverb::new(fs)),
            out_dc_l: SrDcBlocker::new(fs, 16.0),
            out_dc_r: SrDcBlocker::new(fs, 16.0),
        }
    }

    pub fn set_preset(&mut self, preset: GuitarPreset) {
        self.preset = preset;
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        for v in &mut self.voices {
            v.set_sample_rate(fs);
        }
        self.expr_smooth.set_time_ms(12.0, fs);
        self.amp_dc.set_sample_rate(fs, 25.0);
        self.chorus.set_sample_rate(fs);
        self.tape_delay.set_sample_rate(fs);
        self.shimmer.set_sample_rate(fs);
        self.plate.set_sample_rate(fs);
        self.out_dc_l.set_sample_rate(fs, 16.0);
        self.out_dc_r.set_sample_rate(fs, 16.0);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.sustain_pedal = false;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.expression = 1.0;
        self.expr_smooth.reset(1.0);
        self.vib_phase = 0.0;
        self.pickup_svf.clear();
        self.pre_hp.clear();
        for s in &mut self.tube_stages {
            s.clear();
        }
        self.amp_dc.clear();
        self.tone_stack.clear();
        self.cab_hp.clear();
        self.cab_mid.clear();
        self.cab_lp.clear();
        self.trem_phase = 0.0;
        self.chorus.clear();
        self.tape_delay.clear();
        self.shimmer.clear();
        self.shimmer_fb = 0.0;
        self.plate.clear();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0001 {
                    self.release_note(note);
                    return;
                }
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let age = self.voice_counter;
                let mut slot = 0usize;
                let mut best_score = f32::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        slot = i;
                        break;
                    }
                    let score = if v.note == note {
                        -1.0
                    } else {
                        v.energy_env + (v.age as f32) * 1e-9
                    };
                    if score < best_score {
                        best_score = score;
                        slot = i;
                    }
                }
                self.voices[slot].note_on(note, velocity, age, self.preset.articulation, self.sample_rate);
            }
            SympEventKind::NoteOff { note } => {
                self.release_note(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc, value } => match cc {
                1 => self.mod_wheel = value.clamp(0.0, 1.0),
                11 | 7 => {
                    self.expression = value.clamp(0.0, 1.0);
                    self.expr_smooth.set_target(self.expression);
                }
                64 => self.sustain_pedal = value >= 0.5,
                _ => {}
            },
            _ => {}
        }
    }

    fn release_note(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.held = false;
            }
        }
    }

    #[inline]
    fn pickup_sample(line: &FracDelayLine, raw: f32, total_delay: f32, pos: PickupPosition) -> f32 {
        // Exact magnetic pickup spatial comb: |1 - z^(-beta*L)| = 2 * |sin(pi * k * beta)|
        // (avoids the 2x comb-delay bug of reading `beta*L` vs `(1-beta)*L`).
        let comb = |beta: f32| -> f32 {
            let d_beta = (total_delay * beta).clamp(1.5, (total_delay - 1.5).max(1.5));
            0.5 * (raw - line.read(d_beta))
        };
        match pos {
            PickupPosition::Neck => comb(0.24),
            PickupPosition::NeckMid => 0.55 * comb(0.24) + 0.55 * comb(0.145),
            PickupPosition::Mid => comb(0.145),
            PickupPosition::BridgeMid => 0.55 * comb(0.145) + 0.55 * comb(0.085),
            PickupPosition::Bridge => comb(0.085),
        }
    }

    #[inline]
    fn process_amp_and_cab(&mut self, x: f32) -> f32 {
        let fs = self.sample_rate;
        // Pickup resonant RLC peak
        let (pk_fc, pk_q) = match self.preset.pickup {
            PickupPosition::Neck => (2700.0, 1.7),
            PickupPosition::NeckMid => (3400.0, 2.0),
            PickupPosition::Mid => (3600.0, 1.9),
            PickupPosition::BridgeMid => (4000.0, 2.1),
            PickupPosition::Bridge => (3100.0, 2.2),
        };
        let pk_sig = self.pickup_svf.process(x, pk_fc, pk_q, SvfMode::Lp12, fs);

        let g = self.preset.amp_gain.clamp(0.05, 1.0);
        let pre_tight = match self.preset.amp_head {
            AmpHead::CleanCombo => pk_sig,
            AmpHead::AcChime => self.pre_hp.process(pk_sig, 95.0, 0.707, SvfMode::Hp12, fs),
            AmpHead::CrunchStack => self.pre_hp.process(pk_sig, 115.0, 0.707, SvfMode::Hp12, fs),
            AmpHead::HiGainLead => self.pre_hp.process(pk_sig, 155.0, 0.75, SvfMode::Hp12, fs),
        };

        let amp_out = match self.preset.amp_head {
            AmpHead::CleanCombo => {
                let d = 1.0 + g * 1.4;
                self.tube_stages[0].process(pre_tight * d) / d.sqrt()
            }
            AmpHead::AcChime => {
                let d1 = 1.2 + g * 2.6;
                let s1 = self.tube_stages[0].process(pre_tight * d1 + 0.08);
                let s2 = self.tube_stages[1].process(s1 * 1.45 - 0.05);
                s2 * 0.78
            }
            AmpHead::CrunchStack => {
                let d1 = 1.8 + g * 4.2;
                let s1 = self.tube_stages[0].process(pre_tight * d1 + 0.10);
                let s2 = self.tube_stages[1].process(s1 * (1.5 + g * 1.8) - 0.06);
                let s3 = self.tube_stages[2].process(s2 * 1.35);
                s3 * 0.66
            }
            AmpHead::HiGainLead => {
                let d1 = 2.6 + g * 6.5;
                let s1 = self.tube_stages[0].process(pre_tight * d1 + 0.14);
                let s2 = self.tube_stages[1].process(s1 * (2.2 + g * 2.4) - 0.10);
                let s3 = self.tube_stages[2].process(s2 * 1.9 + 0.08);
                let s4 = self.tube_stages[3].process(s3 * 1.4);
                s4 * 0.56
            }
        };

        let clean_dc = self.amp_dc.process(amp_out);
        let toned = self.tone_stack.process(
            clean_dc,
            self.preset.eq_low,
            self.preset.eq_mid,
            self.preset.eq_high,
            fs,
        );

        // 4x12 Speaker Cabinet: resonant HP (~85 Hz) + speaker cone LP (~4.6 kHz) + mid bark
        let cab_q = 0.8 + self.preset.cab_resonance.clamp(0.0, 1.0) * 0.85;
        let hp = self.cab_hp.process(toned, 86.0, cab_q, SvfMode::Hp12, fs);
        let lp_fc = match self.preset.amp_head {
            AmpHead::CleanCombo => 5400.0,
            AmpHead::AcChime => 5000.0,
            AmpHead::CrunchStack => 4400.0,
            AmpHead::HiGainLead => 3900.0,
        };
        let lp = self.cab_lp.process(hp, lp_fc, 0.92, SvfMode::Lp24, fs);
        let mid_bump = self.cab_mid.process(lp, 1850.0, 1.4, SvfMode::Bp12, fs);
        lp + mid_bump * 0.22 * self.preset.cab_resonance
    }

    /// Zero-allocation, sample-accurate 6-voice electric guitar & rig rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let fs = self.sample_rate;
        let swell_a = sr_decay(0.32, fs);
        let shimmer_decay = sr_decay(0.095, fs);
        let knock_decay = sr_decay(0.030, fs);
        let env_decay = sr_decay(0.030, fs);
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let expr = self.expr_smooth.next().clamp(0.0, 1.0);
            self.vib_phase += 5.4 / fs;
            if self.vib_phase >= 1.0 {
                self.vib_phase -= 1.0;
            }
            let vib_semi = (self.vib_phase * TAU).sin() * self.mod_wheel * 0.35;
            // Acoustic / clean / hollowbody presets get tactile woody body-knock in first 25-45 ms
            let woody_body_gain = ((1.0 - self.preset.amp_gain).clamp(0.0, 1.0)
                * self.preset.cab_resonance.clamp(0.0, 1.0))
                * if matches!(self.preset.amp_head, AmpHead::CleanCombo) {
                    0.22
                } else {
                    0.06
                };

            let mut strings_sum = 0.0_f32;
            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let f0 = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi + vib_semi).max(50.0);
                let damped = !v.held && !self.sustain_pedal;

                v.shimmer_env *= shimmer_decay;
                v.knock_env *= knock_decay;

                let (bright, tau_ring, pluck_fc): (f32, f32, f32) = match self.preset.articulation {
                    GuitarArticulation::Pick => (0.84, 4.8, 4200.0 + 3600.0 * v.velocity),
                    GuitarArticulation::Finger => (0.66, 4.2, 1800.0 + 1800.0 * v.velocity),
                    GuitarArticulation::VolumeSwell => (0.80, 6.2, 3200.0 + 2200.0 * v.velocity),
                    GuitarArticulation::PalmMute => (0.34, 0.32, 1600.0 + 1200.0 * v.velocity),
                };

                // Two-stage plucked string decay: crisp transient shimmer + warm singing sustain
                let bright_48k = if damped {
                    (bright * 0.45).max(0.15)
                } else {
                    (bright + 0.09 * v.shimmer_env).clamp(0.15, 0.96)
                };
                let eff_bright = sr_brightness(bright_48k, fs);
                let eff_tau = if damped { 0.065 } else { tau_ring };
                let loop_gain = (-1.0 / (eff_tau * f0)).exp().clamp(0.84, 0.9992);
                let disp_c = 0.14;
                let total_delay = (fs / f0
                    - LossFilter::phase_delay_samples(eff_bright)
                    - Allpass1::phase_delay_samples(disp_c))
                .clamp(2.0, (MAX_DELAY - 8) as f32);

                let raw = v.str_line.read(total_delay);
                let noise = self.rng.next_bipolar();

                // Pluck excitation burst
                let exc = if v.pluck_remaining > 0 {
                    let frac = v.pluck_remaining as f32 / v.pluck_total.max(1) as f32;
                    let win = (PI * frac).sin();
                    v.pluck_remaining -= 1;
                    let n = noise * win * v.velocity * 0.85;
                    v.pluck_svf.process(n, pluck_fc, 0.9, SvfMode::Lp12, fs)
                } else {
                    0.0
                };

                let fb = v.dc.process(v.disp.process(v.loss.process(raw, eff_bright, loop_gain), disp_c));
                v.str_line.push((fb + exc).clamp(-2.0, 2.0));

                if self.preset.articulation == GuitarArticulation::VolumeSwell {
                    v.swell_env = 1.0 - (1.0 - v.swell_env) * swell_a;
                } else {
                    v.swell_env = 1.0;
                }

                let knock = if woody_body_gain > 1e-4 && v.knock_env > 1e-4 {
                    let k_fc = (125.0 + 0.22 * f0).clamp(115.0, 240.0);
                    v.knock_svf.process(noise * v.knock_env, k_fc, 2.4, SvfMode::Bp12, fs) * woody_body_gain
                } else {
                    0.0
                };

                let picked =
                    (Self::pickup_sample(&v.str_line, raw, total_delay, self.preset.pickup) + knock)
                        * v.swell_env;
                v.energy_env = v.energy_env * env_decay + picked.abs() * (1.0 - env_decay);
                if v.pluck_remaining == 0 && !v.held && v.energy_env < 2e-5 {
                    v.active = false;
                }
                strings_sum += picked;
            }

            // Tube Amp + 4x12 Cab
            let amped = self.process_amp_and_cab(strings_sum * expr * 0.72);

            // Amp Tremolo
            self.trem_phase += self.preset.tremolo_rate_hz.clamp(0.2, 14.0) / fs;
            if self.trem_phase >= 1.0 {
                self.trem_phase -= 1.0;
            }
            let trem = 1.0 - self.preset.tremolo_depth.clamp(0.0, 1.0) * (0.5 + 0.5 * (self.trem_phase * TAU).sin());
            let mut l = amped * trem;
            let mut r = amped * trem;

            // Stereo Chorus
            (l, r) = self.chorus.process(
                l,
                r,
                self.preset.chorus_rate_hz,
                self.preset.chorus_depth_ms,
                self.preset.chorus_mix,
            );

            // Tape Delay
            (l, r) = self.tape_delay.process(
                l,
                r,
                self.preset.delay_time_ms,
                self.preset.delay_feedback,
                self.preset.delay_mix,
            );

            // Shimmer + Plate Reverb
            let shim_amt = self.preset.shimmer_amount.clamp(0.0, 0.75);
            let shim_in = 0.5 * (l + r) + self.shimmer_fb * 0.35;
            let shim_oct = if shim_amt > 1e-4 {
                self.shimmer.process(shim_in)
            } else {
                0.0
            };
            let (pl, pr) = self.plate.process(
                l + shim_oct * shim_amt,
                r + shim_oct * shim_amt,
                self.preset.plate_size,
                self.preset.plate_damp,
            );
            self.shimmer_fb = (0.5 * (pl + pr)).tanh() * shim_amt;

            let pm = self.preset.plate_mix.clamp(0.0, 1.0);
            l = (l * (1.0 - 0.35 * pm) + pl * pm) * self.preset.master_gain;
            r = (r * (1.0 - 0.35 * pm) + pr * pm) * self.preset.master_gain;

            out_l[i] = soft_limit(self.out_dc_l.process(l));
            out_r[i] = soft_limit(self.out_dc_r.process(r));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// 4. SympElecBassEngine — Physical Modeling Electric Bass (4 voices)
// ============================================================================

const BASS_VOICES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElecBassStyle {
    SplitCoil,
    DualCoil,
}

#[derive(Debug, Clone, Copy)]
pub struct ElecBassPreset {
    pub style: ElecBassStyle,
    pub pluck_position: f32,
    pub pluck_brightness: f32,
    pub fret_buzz: f32,
    pub eq_low: f32,
    pub eq_mid: f32,
    pub eq_high: f32,
    pub comp_amount: f32,
    pub tube_drive: f32,
    pub cab_cutoff_hz: f32,
    pub room_mix: f32,
    pub master_gain: f32,
}

impl ElecBassPreset {
    /// Thick, authoritative studio Split-Coil Bass through optical comp, warm Tube Stack & 8x10 Fridge.
    pub fn fat_splitcoil_studio() -> Self {
        Self {
            style: ElecBassStyle::SplitCoil,
            pluck_position: 0.28,
            pluck_brightness: 0.62,
            fret_buzz: 0.24,
            eq_low: 0.32,
            eq_mid: 0.18,
            eq_high: -0.10,
            comp_amount: 0.52,
            tube_drive: 1.55,
            cab_cutoff_hz: 3600.0,
            room_mix: 0.12,
            master_gain: 0.88,
        }
    }

    /// Snappy scooped-mid Slap Dual-Coil Bass with crisp fret-buzz clank, punchy comp & tube grind.
    pub fn slap_dualcoil() -> Self {
        Self {
            style: ElecBassStyle::DualCoil,
            pluck_position: 0.16,
            pluck_brightness: 0.88,
            fret_buzz: 0.78,
            eq_low: 0.36,
            eq_mid: -0.28,
            eq_high: 0.42,
            comp_amount: 0.66,
            tube_drive: 2.10,
            cab_cutoff_hz: 4900.0,
            room_mix: 0.14,
            master_gain: 0.86,
        }
    }
}

#[derive(Clone)]
struct BassVoice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    str_line: FracDelayLine,
    loss: LossFilter,
    disp: Allpass1,
    dc: SrDcBlocker,
    pluck_svf: CytomicSvf,
    buzz_svf: CytomicSvf,
    pluck_remaining: usize,
    pluck_total: usize,
    shimmer_env: f32,
    buzz_env: f32,
    energy_env: f32,
}

impl BassVoice {
    fn new(sample_rate: f32) -> Self {
        Self {
            active: false,
            held: false,
            note: 40,
            velocity: 0.0,
            age: 0,
            str_line: FracDelayLine::new(),
            loss: LossFilter::new(),
            disp: Allpass1::new(),
            dc: SrDcBlocker::new(sample_rate, 16.0),
            pluck_svf: CytomicSvf::new(),
            buzz_svf: CytomicSvf::new(),
            pluck_remaining: 0,
            pluck_total: 1,
            shimmer_env: 0.0,
            buzz_env: 0.0,
            energy_env: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.dc.set_sample_rate(sample_rate, 16.0);
    }

    fn clear(&mut self) {
        self.active = false;
        self.held = false;
        self.str_line.clear();
        self.loss.clear();
        self.disp.clear();
        self.dc.clear();
        self.pluck_svf.clear();
        self.buzz_svf.clear();
        self.pluck_remaining = 0;
        self.shimmer_env = 0.0;
        self.buzz_env = 0.0;
        self.energy_env = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64, sample_rate: f32) {
        let vel = velocity.clamp(0.05, 1.0);
        let reuse_same = self.active && self.note == note;
        if !reuse_same {
            self.str_line.clear();
            self.loss.clear();
            self.disp.clear();
            self.dc.clear();
        }
        self.active = true;
        self.held = true;
        self.note = note;
        self.velocity = vel;
        self.age = age;
        let f0 = midi_note_to_hz(note as f32).max(30.0);
        let burst = ((sample_rate / f0) as usize).clamp(32, 960);
        self.pluck_remaining = burst;
        self.pluck_total = burst;
        self.shimmer_env = vel;
        self.buzz_env = vel;
        self.energy_env = vel;
        self.pluck_svf.clear();
        self.buzz_svf.clear();
    }
}

pub struct SympElecBassEngine {
    sample_rate: f32,
    preset: ElecBassPreset,
    voices: Vec<BassVoice>,
    voice_counter: u64,
    sustain_pedal: bool,
    pitch_bend_semi: f32,
    rng: DetRng,
    // Active 3-band preamp -> Optical Compressor -> Tube Stack -> 8x10 Fridge Cab -> Room
    preamp_eq: ThreeBandEq,
    comp: OptoCompressor,
    svt_pre: Adaa1Tanh,
    svt_pwr: Adaa1Tanh,
    svt_dc: SrDcBlocker,
    cab_hp: CytomicSvf,
    cab_bump: CytomicSvf,
    cab_lp: CytomicSvf,
    room: Box<PlateReverb>,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,
}

impl SympElecBassEngine {
    pub fn new(sample_rate: f32, preset: ElecBassPreset) -> Self {
        let fs = sample_rate.max(8000.0);
        let mut voices = Vec::with_capacity(BASS_VOICES);
        for _ in 0..BASS_VOICES {
            voices.push(BassVoice::new(fs));
        }
        Self {
            sample_rate: fs,
            preset,
            voices,
            voice_counter: 0,
            sustain_pedal: false,
            pitch_bend_semi: 0.0,
            rng: DetRng::new(0x4241_5353_5845_4E04),
            preamp_eq: ThreeBandEq::new(68.0, 520.0, 3100.0),
            comp: OptoCompressor::new(fs),
            svt_pre: Adaa1Tanh::new(),
            svt_pwr: Adaa1Tanh::new(),
            svt_dc: SrDcBlocker::new(fs, 18.0),
            cab_hp: CytomicSvf::new(),
            cab_bump: CytomicSvf::new(),
            cab_lp: CytomicSvf::new(),
            room: Box::new(PlateReverb::new(fs)),
            out_dc_l: SrDcBlocker::new(fs, 14.0),
            out_dc_r: SrDcBlocker::new(fs, 14.0),
        }
    }

    pub fn set_preset(&mut self, preset: ElecBassPreset) {
        self.preset = preset;
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        for v in &mut self.voices {
            v.set_sample_rate(fs);
        }
        self.comp.set_sample_rate(fs);
        self.svt_dc.set_sample_rate(fs, 18.0);
        self.room.set_sample_rate(fs);
        self.out_dc_l.set_sample_rate(fs, 14.0);
        self.out_dc_r.set_sample_rate(fs, 14.0);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.sustain_pedal = false;
        self.pitch_bend_semi = 0.0;
        self.preamp_eq.clear();
        self.comp.clear();
        self.svt_pre.clear();
        self.svt_pwr.clear();
        self.svt_dc.clear();
        self.cab_hp.clear();
        self.cab_bump.clear();
        self.cab_lp.clear();
        self.room.clear();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0001 {
                    self.release_note(note);
                    return;
                }
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let age = self.voice_counter;
                let mut slot = 0usize;
                let mut best_score = f32::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        slot = i;
                        break;
                    }
                    let score = if v.note == note {
                        -1.0
                    } else {
                        v.energy_env + (v.age as f32) * 1e-9
                    };
                    if score < best_score {
                        best_score = score;
                        slot = i;
                    }
                }
                self.voices[slot].note_on(note, velocity, age, self.sample_rate);
            }
            SympEventKind::NoteOff { note } => {
                self.release_note(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                if cc == 64 {
                    self.sustain_pedal = value >= 0.5;
                }
            }
            _ => {}
        }
    }

    fn release_note(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.held = false;
            }
        }
    }

    /// Zero-allocation, sample-accurate 4-voice physical modeling bass rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let fs = self.sample_rate;
        let buzz_decay = sr_decay(0.065, fs);
        let shimmer_decay = sr_decay(0.085, fs);
        let env_decay = sr_decay(0.035, fs);
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let mut bass_sum = 0.0_f32;
            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let f0 = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi).max(28.0);
                let damped = !v.held && !self.sustain_pedal;

                v.shimmer_env *= shimmer_decay;
                let base_bright = self.preset.pluck_brightness.clamp(0.30, 0.94);
                let bright_48k = if damped {
                    (base_bright * 0.40).max(0.14)
                } else {
                    (base_bright + 0.08 * v.shimmer_env).clamp(0.18, 0.96)
                };
                let eff_bright = sr_brightness(bright_48k, fs);
                let eff_tau = if damped { 0.055 } else { 4.6 };
                let loop_gain = (-1.0 / (eff_tau * f0)).exp().clamp(0.85, 0.9993);
                let disp_c = 0.18;

                let total_delay = (fs / f0
                    - LossFilter::phase_delay_samples(eff_bright)
                    - Allpass1::phase_delay_samples(disp_c))
                .clamp(2.0, (MAX_DELAY - 8) as f32);

                let raw = v.str_line.read(total_delay);

                // Pluck excitation with pluck-position comb filtering
                let exc = if v.pluck_remaining > 0 {
                    let frac = v.pluck_remaining as f32 / v.pluck_total.max(1) as f32;
                    let win = (PI * frac).sin();
                    v.pluck_remaining -= 1;
                    let n = self.rng.next_bipolar() * win * v.velocity * 0.95;
                    let fc = 900.0 + 3800.0 * base_bright * v.velocity;
                    v.pluck_svf.process(n, fc, 0.85, SvfMode::Lp12, fs)
                } else {
                    0.0
                };

                // Fret-buzz nonlinearity on hard plucks (unilateral fret clearance clipping + metallic rattle)
                v.buzz_env *= buzz_decay;
                let buzz_amt = self.preset.fret_buzz.clamp(0.0, 1.0);
                let clearance = (0.48 - 0.34 * buzz_amt * v.velocity).clamp(0.08, 0.55);
                let fret_contact = (raw.abs() - clearance).max(0.0) * v.buzz_env;
                let fret_clank = if fret_contact > 0.0 {
                    let rattle = fret_contact * (1.2 + 0.6 * self.rng.next_bipolar());
                    v.buzz_svf.process(rattle, 2850.0, 2.2, SvfMode::Bp12, fs) * buzz_amt * 1.8
                } else {
                    v.buzz_svf.process(0.0, 2850.0, 2.2, SvfMode::Bp12, fs)
                };

                let fb = v.dc.process(v.disp.process(v.loss.process(raw, eff_bright, loop_gain), disp_c));
                v.str_line.push((fb + exc).clamp(-2.0, 2.0));

                // Pickup & pluck-position comb: exact |1 - z^(-beta*L)| = 2*|sin(pi*k*beta)|
                // (avoids 2x comb-delay bug).
                let p_beta = self.preset.pluck_position.clamp(0.08, 0.42);
                let pickup = match self.preset.style {
                    ElecBassStyle::SplitCoil => {
                        let d_p = (total_delay * p_beta).clamp(1.5, (total_delay - 1.5).max(1.5));
                        0.62 * raw + 0.38 * (raw - v.str_line.read(d_p))
                    }
                    ElecBassStyle::DualCoil => {
                        let dn = (total_delay * 0.22).clamp(1.5, (total_delay - 1.5).max(1.5));
                        let db = (total_delay * 0.095).clamp(1.5, (total_delay - 1.5).max(1.5));
                        0.50 * (raw - v.str_line.read(dn)) + 0.50 * (raw - v.str_line.read(db))
                    }
                };

                let sig = pickup + fret_clank;
                v.energy_env = v.energy_env * env_decay + sig.abs() * (1.0 - env_decay);
                if v.pluck_remaining == 0 && !v.held && v.energy_env < 2e-5 {
                    v.active = false;
                }
                bass_sum += sig;
            }

            // Active 3-band onboard preamp
            let pre = self.preamp_eq.process(
                bass_sum * 0.85,
                self.preset.eq_low,
                self.preset.eq_mid,
                self.preset.eq_high,
                fs,
            );

            // Optical Compressor
            let comped = self.comp.process(pre, self.preset.comp_amount);

            // Tube Stack All-Tube Head (12AX7 preamp + 6550 power tube stage)
            let drive = self.preset.tube_drive.clamp(0.6, 3.5);
            let t1 = self.svt_pre.process(comped * drive + 0.05 * (drive - 1.0).max(0.0));
            let t2 = self.svt_pwr.process(t1 * 1.25) / drive.sqrt();
            let svt = self.svt_dc.process(t2);

            // 8x10 Fridge Sealed Cabinet (tight 42 Hz HP, 95 Hz sealed punch, smooth HF rolloff)
            let hp = self.cab_hp.process(svt, 42.0, 0.85, SvfMode::Hp12, fs);
            let punch = self.cab_bump.process(hp, 95.0, 1.35, SvfMode::Bp12, fs);
            let cab = self.cab_lp.process(
                hp + punch * 0.32,
                self.preset.cab_cutoff_hz.clamp(1400.0, 6500.0),
                0.82,
                SvfMode::Lp24,
                fs,
            );

            // Subtle Studio Room
            let (rl, rr) = self.room.process(cab, cab, 0.34, 0.58);
            let rm = self.preset.room_mix.clamp(0.0, 0.6);
            let l = (cab * (1.0 - 0.25 * rm) + rl * rm) * self.preset.master_gain;
            let r = (cab * (1.0 - 0.25 * rm) + rr * rm) * self.preset.master_gain;

            out_l[i] = soft_limit(self.out_dc_l.process(l));
            out_r[i] = soft_limit(self.out_dc_r.process(r));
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

impl TinePreset {
    pub fn crystal_bell() -> Self {
        let mut p = Self::neo_soul_butter();
        p.bell_amount = 0.85; p.chime_amount = 0.42; p.pickup_bark = 0.18;
        p.preamp_drive = 1.05; p.eq_high = 0.35; p.chorus_mix = 0.48; p.plate_mix = 0.42; p
    }
    pub fn vintage_tremolo() -> Self {
        let mut p = Self::neo_soul_butter();
        p.tremolo_rate_hz = 4.8; p.tremolo_depth = 0.85; p.phaser_mix = 0.0;
        p.chorus_mix = 0.10; p.pickup_bark = 0.45; p
    }
    pub fn phaser_funk() -> Self {
        let mut p = Self::barking_stage();
        p.phaser_rate_hz = 1.1; p.phaser_depth = 0.85; p.phaser_feedback = 0.62;
        p.phaser_mix = 0.58; p.tremolo_depth = 0.15; p
    }
    pub fn warm_ballad() -> Self {
        let mut p = Self::neo_soul_butter();
        p.bell_amount = 0.25; p.pickup_bark = 0.16; p.preamp_drive = 1.10;
        p.eq_low = 0.30; p.eq_high = -0.25; p.plate_mix = 0.38; p.plate_size = 0.78; p
    }
    pub fn reed_crunch() -> Self {
        let mut p = Self::barking_stage();
        p.bell_amount = 0.32; p.key_thump = 0.52; p.pickup_bark = 0.90;
        p.preamp_drive = 3.10; p.eq_mid = 0.45; p.tremolo_rate_hz = 6.2; p.tremolo_depth = 0.55; p
    }
    pub fn studio_direct() -> Self {
        let mut p = Self::neo_soul_butter();
        p.tremolo_depth = 0.0; p.phaser_mix = 0.0; p.chorus_mix = 0.0;
        p.plate_mix = 0.10; p.preamp_drive = 1.15; p.bell_amount = 0.52; p
    }
    pub fn gospel_chorus() -> Self {
        let mut p = Self::neo_soul_butter();
        p.bell_amount = 0.68; p.chime_amount = 0.28; p.chorus_mix = 0.62;
        p.chorus_depth_ms = 3.6; p.plate_mix = 0.36; p.eq_low = 0.28; p
    }
    pub fn lo_fi_dusty() -> Self {
        let mut p = Self::neo_soul_butter();
        p.bell_amount = 0.18; p.key_thump = 0.58; p.eq_high = -0.55; p.eq_mid = 0.22;
        p.preamp_drive = 1.85; p.tremolo_rate_hz = 2.2; p.tremolo_depth = 0.42; p
    }
}

const TINE_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Bark", "Tone", 0.0, 1.0, 0.34, "", false),
    ParamSpec::new(1, "Bell", "Tone", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(2, "Chime", "Tone", 0.0, 1.0, 0.14, "", false),
    ParamSpec::new(3, "Hammer Thump", "Tone", 0.0, 1.0, 0.24, "", false),
    ParamSpec::new(4, "Tremolo Rate", "Mod", 0.2, 12.0, 3.4, "Hz", false),
    ParamSpec::new(5, "Tremolo Depth", "Mod", 0.0, 1.0, 0.58, "", false),
    ParamSpec::new(6, "Phaser Mix", "FX", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(7, "Chorus Mix", "FX", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(8, "Tube Drive", "Amp", 0.5, 4.0, 1.35, "x", false),
    ParamSpec::new(9, "Bass", "EQ", -1.0, 1.0, 0.22, "", false),
    ParamSpec::new(10, "Mid", "EQ", -1.0, 1.0, -0.08, "", false),
    ParamSpec::new(11, "Treble", "EQ", -1.0, 1.0, -0.10, "", false),
    ParamSpec::new(12, "Reverb", "FX", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(13, "Master", "Out", 0.0, 1.0, 0.85, "", false),
];

const TINE_PRESETS: &[(&str, &str)] = &[
    ("Neo-Soul Butter", "Electric Piano"),
    ("Barking Stage", "Electric Piano"),
    ("Crystal Bell", "Electric Piano"),
    ("Vintage Tremolo", "Electric Piano"),
    ("Phaser Funk", "Electric Piano"),
    ("Warm Ballad", "Electric Piano"),
    ("Reed Crunch", "Electric Piano"),
    ("Studio Direct", "Electric Piano"),
    ("Gospel Chorus", "Electric Piano"),
    ("Lo-Fi Dusty", "Electric Piano"),
];

impl SympInstrument for SympTineEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.tine" }
    fn display_name(&self) -> &'static str { "SYMP Tine" }
    fn category(&self) -> &'static str { "Keys" }
    fn param_specs(&self) -> &'static [ParamSpec] { TINE_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.pickup_bark,
            1 => self.preset.bell_amount,
            2 => self.preset.chime_amount,
            3 => self.preset.key_thump,
            4 => self.preset.tremolo_rate_hz,
            5 => self.preset.tremolo_depth,
            6 => self.preset.phaser_mix,
            7 => self.preset.chorus_mix,
            8 => self.preset.preamp_drive,
            9 => self.preset.eq_low,
            10 => self.preset.eq_mid,
            11 => self.preset.eq_high,
            12 => self.preset.plate_mix,
            13 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = TINE_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.pickup_bark = v,
            1 => self.preset.bell_amount = v,
            2 => self.preset.chime_amount = v,
            3 => self.preset.key_thump = v,
            4 => self.preset.tremolo_rate_hz = v,
            5 => self.preset.tremolo_depth = v,
            6 => self.preset.phaser_mix = v,
            7 => self.preset.chorus_mix = v,
            8 => {
                self.preset.preamp_drive = v;
                self.drive_smooth.set_target(v);
            }
            9 => self.preset.eq_low = v,
            10 => self.preset.eq_mid = v,
            11 => self.preset.eq_high = v,
            12 => self.preset.plate_mix = v,
            13 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize { TINE_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(TINE_PRESETS.len() - 1);
        let (name, category) = TINE_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(TINE_PRESETS.len() - 1) {
            0 => TinePreset::neo_soul_butter(),
            1 => TinePreset::barking_stage(),
            2 => TinePreset::crystal_bell(),
            3 => TinePreset::vintage_tremolo(),
            4 => TinePreset::phaser_funk(),
            5 => TinePreset::warm_ballad(),
            6 => TinePreset::reed_crunch(),
            7 => TinePreset::studio_direct(),
            8 => TinePreset::gospel_chorus(),
            _ => TinePreset::lo_fi_dusty(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympTineEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympTineEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympTineEngine::process(self, events, out_l, out_r);
    }
}

impl GrandPreset {
    pub fn studio_grand() -> Self {
        let mut p = Self::concert_grand();
        p.plate_mix = 0.16; p.plate_size = 0.50; p.stereo_width = 0.60; p.string_brightness = 0.80; p
    }
    pub fn jazz_club() -> Self {
        let mut p = Self::concert_grand();
        p.hammer_stiffness_k = 0.82; p.string_brightness = 0.72; p.unison_detune_cents = 1.25;
        p.plate_mix = 0.22; p.plate_size = 0.55; p.plate_damp = 0.52; p
    }
    pub fn bright_pop_grand() -> Self {
        let mut p = Self::concert_grand();
        p.hammer_stiffness_k = 1.45; p.hammer_damping = 0.12; p.string_brightness = 0.96;
        p.soundboard_mix = 0.36; p.plate_mix = 0.20; p
    }
    pub fn cathedral_grand() -> Self {
        let mut p = Self::concert_grand();
        p.sympathetic_amount = 0.42; p.plate_mix = 0.52; p.plate_size = 0.90; p.plate_damp = 0.26; p
    }
    pub fn saloon_honky_tonk() -> Self {
        let mut p = Self::concert_grand();
        p.unison_detune_cents = 3.4; p.inharmonicity_b = 0.58; p.hammer_stiffness_k = 1.38;
        p.plate_mix = 0.14; p.plate_size = 0.38; p
    }
    pub fn cinematic_felt() -> Self {
        let mut p = Self::felt_intimate();
        p.felt_thump = 0.62; p.sympathetic_amount = 0.36; p.plate_mix = 0.44; p.plate_size = 0.82; p
    }
    pub fn chamber_parlor() -> Self {
        let mut p = Self::concert_grand();
        p.hammer_stiffness_k = 0.74; p.inharmonicity_b = 0.44; p.soundboard_mix = 0.56;
        p.plate_mix = 0.24; p.plate_size = 0.58; p
    }
    pub fn tack_piano() -> Self {
        let mut p = Self::concert_grand();
        p.hammer_stiffness_k = 1.85; p.hammer_damping = 0.08; p.string_brightness = 0.98;
        p.inharmonicity_b = 0.62; p.unison_detune_cents = 1.8; p
    }
}

const GRAND_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Hammer Hardness", "Action", 0.2, 2.0, 1.05, "", false),
    ParamSpec::new(1, "Hammer Damping", "Action", 0.05, 0.8, 0.18, "", false),
    ParamSpec::new(2, "Felt Thump", "Action", 0.0, 0.8, 0.14, "", false),
    ParamSpec::new(3, "Brightness", "String", 0.2, 1.0, 0.86, "", false),
    ParamSpec::new(4, "Inharmonicity", "String", 0.05, 0.8, 0.36, "", false),
    ParamSpec::new(5, "Unison Detune", "String", 0.0, 4.0, 0.95, "ct", false),
    ParamSpec::new(6, "Sympathetic Reso", "Body", 0.0, 0.8, 0.24, "", false),
    ParamSpec::new(7, "Soundboard Mix", "Body", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(8, "Stereo Width", "Space", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(9, "Room Size", "Space", 0.2, 0.95, 0.72, "", false),
    ParamSpec::new(10, "Room Mix", "Space", 0.0, 0.8, 0.28, "", false),
    ParamSpec::new(11, "Master", "Out", 0.0, 1.0, 0.90, "", false),
];

const GRAND_PRESETS: &[(&str, &str)] = &[
    ("Concert Grand", "Acoustic Piano"),
    ("Felt Intimate", "Acoustic Piano"),
    ("Studio Grand", "Acoustic Piano"),
    ("Jazz Club", "Acoustic Piano"),
    ("Bright Pop Grand", "Acoustic Piano"),
    ("Cathedral Grand", "Acoustic Piano"),
    ("Saloon Upright", "Acoustic Piano"),
    ("Cinematic Felt", "Acoustic Piano"),
    ("Chamber Parlor", "Acoustic Piano"),
    ("Tack Piano", "Acoustic Piano"),
];

impl SympInstrument for SympGrandEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.grand" }
    fn display_name(&self) -> &'static str { "SYMP Grand" }
    fn category(&self) -> &'static str { "Keys" }
    fn param_specs(&self) -> &'static [ParamSpec] { GRAND_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.hammer_stiffness_k,
            1 => self.preset.hammer_damping,
            2 => self.preset.felt_thump,
            3 => self.preset.string_brightness,
            4 => self.preset.inharmonicity_b,
            5 => self.preset.unison_detune_cents,
            6 => self.preset.sympathetic_amount,
            7 => self.preset.soundboard_mix,
            8 => self.preset.stereo_width,
            9 => self.preset.plate_size,
            10 => self.preset.plate_mix,
            11 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = GRAND_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.hammer_stiffness_k = v,
            1 => self.preset.hammer_damping = v,
            2 => self.preset.felt_thump = v,
            3 => self.preset.string_brightness = v,
            4 => self.preset.inharmonicity_b = v,
            5 => self.preset.unison_detune_cents = v,
            6 => self.preset.sympathetic_amount = v,
            7 => self.preset.soundboard_mix = v,
            8 => self.preset.stereo_width = v,
            9 => self.preset.plate_size = v,
            10 => self.preset.plate_mix = v,
            11 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize { GRAND_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(GRAND_PRESETS.len() - 1);
        let (name, category) = GRAND_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(GRAND_PRESETS.len() - 1) {
            0 => GrandPreset::concert_grand(),
            1 => GrandPreset::felt_intimate(),
            2 => GrandPreset::studio_grand(),
            3 => GrandPreset::jazz_club(),
            4 => GrandPreset::bright_pop_grand(),
            5 => GrandPreset::cathedral_grand(),
            6 => GrandPreset::saloon_honky_tonk(),
            7 => GrandPreset::cinematic_felt(),
            8 => GrandPreset::chamber_parlor(),
            _ => GrandPreset::tack_piano(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympGrandEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympGrandEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympGrandEngine::process(self, events, out_l, out_r);
    }
}

impl GuitarPreset {
    pub fn single_coil_glass() -> Self {
        let mut p = Self::humbucker_vintage();
        p.pickup = PickupPosition::NeckMid; p.amp_head = AmpHead::CleanCombo;
        p.amp_gain = 0.24; p.eq_high = 0.32; p.eq_mid = -0.12; p.chorus_mix = 0.20; p
    }
    pub fn acoustic_dreadnought() -> Self {
        let mut p = Self::humbucker_vintage();
        p.articulation = GuitarArticulation::Finger; p.pickup = PickupPosition::Mid;
        p.amp_head = AmpHead::CleanCombo; p.amp_gain = 0.14; p.cab_resonance = 0.85;
        p.eq_low = 0.24; p.eq_high = 0.28; p.delay_mix = 0.06; p.plate_mix = 0.24; p
    }
    pub fn jazz_hollowbody() -> Self {
        let mut p = Self::humbucker_vintage();
        p.articulation = GuitarArticulation::Finger; p.pickup = PickupPosition::Neck;
        p.amp_head = AmpHead::CleanCombo; p.amp_gain = 0.22; p.eq_low = 0.28;
        p.eq_high = -0.35; p.delay_mix = 0.08; p.plate_mix = 0.20; p
    }
    pub fn clean_chime() -> Self {
        let mut p = Self::ambient_swell();
        p.articulation = GuitarArticulation::Pick; p.pickup = PickupPosition::BridgeMid;
        p.amp_head = AmpHead::AcChime; p.amp_gain = 0.34; p.shimmer_amount = 0.0;
        p.chorus_mix = 0.26; p.delay_mix = 0.22; p
    }
    pub fn crunch_stack() -> Self {
        let mut p = Self::humbucker_vintage();
        p.articulation = GuitarArticulation::PalmMute; p.pickup = PickupPosition::Bridge;
        p.amp_head = AmpHead::CrunchStack; p.amp_gain = 0.78; p.eq_mid = 0.30; p.delay_mix = 0.10; p
    }
    pub fn lead_sustain() -> Self {
        let mut p = Self::humbucker_vintage();
        p.pickup = PickupPosition::Bridge; p.amp_head = AmpHead::HiGainLead;
        p.amp_gain = 0.88; p.eq_mid = 0.35; p.delay_mix = 0.28; p.plate_mix = 0.26; p
    }
    pub fn nylon_concert() -> Self {
        let mut p = Self::acoustic_dreadnought();
        p.pickup = PickupPosition::Neck; p.eq_high = -0.18; p.eq_mid = 0.15;
        p.plate_mix = 0.30; p.plate_size = 0.68; p
    }
    pub fn surf_tremolo() -> Self {
        let mut p = Self::single_coil_glass();
        p.pickup = PickupPosition::Bridge; p.tremolo_rate_hz = 6.4; p.tremolo_depth = 0.72;
        p.plate_mix = 0.46; p.plate_size = 0.76; p
    }
}

const GUITAR_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Articulation", "Play", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(1, "Pickup Pos", "Guitar", 0.0, 4.0, 4.0, "", true),
    ParamSpec::new(2, "Amp Head", "Amp", 0.0, 3.0, 2.0, "", true),
    ParamSpec::new(3, "Amp Gain", "Amp", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(4, "Bass", "EQ", -1.0, 1.0, 0.16, "", false),
    ParamSpec::new(5, "Mid", "EQ", -1.0, 1.0, 0.24, "", false),
    ParamSpec::new(6, "Treble", "EQ", -1.0, 1.0, 0.12, "", false),
    ParamSpec::new(7, "Cab Resonance", "Cab", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(8, "Tremolo Depth", "FX", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(9, "Chorus Mix", "FX", 0.0, 1.0, 0.08, "", false),
    ParamSpec::new(10, "Delay Mix", "FX", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(11, "Reverb Mix", "FX", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(12, "Shimmer", "FX", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(13, "Master", "Out", 0.0, 1.0, 0.82, "", false),
];

const GUITAR_PRESETS: &[(&str, &str)] = &[
    ("Humbucker Vintage", "Electric Guitar"),
    ("Ambient Swell", "Ambient"),
    ("Single-Coil Glass", "Electric Guitar"),
    ("Acoustic Dreadnought", "Acoustic Guitar"),
    ("Jazz Hollowbody", "Jazz Guitar"),
    ("Clean Chime", "Electric Guitar"),
    ("Crunch Stack", "Rock Guitar"),
    ("Lead Sustain", "Lead Guitar"),
    ("Nylon Concert", "Classical Guitar"),
    ("Surf Tremolo", "Vintage Guitar"),
];

impl SympInstrument for SympGuitarEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.guitar" }
    fn display_name(&self) -> &'static str { "SYMP Guitar" }
    fn category(&self) -> &'static str { "Strings" }
    fn param_specs(&self) -> &'static [ParamSpec] { GUITAR_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => match self.preset.articulation {
                GuitarArticulation::Pick => 0.0,
                GuitarArticulation::Finger => 1.0,
                GuitarArticulation::VolumeSwell => 2.0,
                GuitarArticulation::PalmMute => 3.0,
            },
            1 => match self.preset.pickup {
                PickupPosition::Neck => 0.0,
                PickupPosition::NeckMid => 1.0,
                PickupPosition::Mid => 2.0,
                PickupPosition::BridgeMid => 3.0,
                PickupPosition::Bridge => 4.0,
            },
            2 => match self.preset.amp_head {
                AmpHead::CleanCombo => 0.0,
                AmpHead::AcChime => 1.0,
                AmpHead::CrunchStack => 2.0,
                AmpHead::HiGainLead => 3.0,
            },
            3 => self.preset.amp_gain,
            4 => self.preset.eq_low,
            5 => self.preset.eq_mid,
            6 => self.preset.eq_high,
            7 => self.preset.cab_resonance,
            8 => self.preset.tremolo_depth,
            9 => self.preset.chorus_mix,
            10 => self.preset.delay_mix,
            11 => self.preset.plate_mix,
            12 => self.preset.shimmer_amount,
            13 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = GUITAR_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.articulation = match v as u32 {
                0 => GuitarArticulation::Pick,
                1 => GuitarArticulation::Finger,
                2 => GuitarArticulation::VolumeSwell,
                _ => GuitarArticulation::PalmMute,
            },
            1 => self.preset.pickup = match v as u32 {
                0 => PickupPosition::Neck,
                1 => PickupPosition::NeckMid,
                2 => PickupPosition::Mid,
                3 => PickupPosition::BridgeMid,
                _ => PickupPosition::Bridge,
            },
            2 => self.preset.amp_head = match v as u32 {
                0 => AmpHead::CleanCombo,
                1 => AmpHead::AcChime,
                2 => AmpHead::CrunchStack,
                _ => AmpHead::HiGainLead,
            },
            3 => self.preset.amp_gain = v,
            4 => self.preset.eq_low = v,
            5 => self.preset.eq_mid = v,
            6 => self.preset.eq_high = v,
            7 => self.preset.cab_resonance = v,
            8 => self.preset.tremolo_depth = v,
            9 => self.preset.chorus_mix = v,
            10 => self.preset.delay_mix = v,
            11 => self.preset.plate_mix = v,
            12 => self.preset.shimmer_amount = v,
            13 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize { GUITAR_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(GUITAR_PRESETS.len() - 1);
        let (name, category) = GUITAR_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(GUITAR_PRESETS.len() - 1) {
            0 => GuitarPreset::humbucker_vintage(),
            1 => GuitarPreset::ambient_swell(),
            2 => GuitarPreset::single_coil_glass(),
            3 => GuitarPreset::acoustic_dreadnought(),
            4 => GuitarPreset::jazz_hollowbody(),
            5 => GuitarPreset::clean_chime(),
            6 => GuitarPreset::crunch_stack(),
            7 => GuitarPreset::lead_sustain(),
            8 => GuitarPreset::nylon_concert(),
            _ => GuitarPreset::surf_tremolo(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympGuitarEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympGuitarEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympGuitarEngine::process(self, events, out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render_engine<F>(mut process_fn: F, note: u8, velocity: f32, blocks: usize) -> (f32, f32, Vec<f32>, Vec<f32>)
    where
        F: FnMut(&[SympEvent], &mut [f32], &mut [f32]),
    {
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note, velocity },
        }];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let mut cap_l = Vec::with_capacity(blocks * 64);
        let mut cap_r = Vec::with_capacity(blocks * 64);
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;

        for b in 0..blocks {
            let evs: &[SympEvent] = if b == 0 { &note_on } else { &[] };
            process_fn(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite keys_strings sample!");
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
                cap_l.push(l);
                cap_r.push(r);
            }
        }
        let rms = (energy / (blocks as f32 * 128.0)).sqrt();
        (rms, peak, cap_l, cap_r)
    }

    #[test]
    fn keys_strings_all_four_engines_audible_bounded_deterministic_48k_and_96k() {
        for &fs in &[48_000.0_f32, 96_000.0_f32] {
            let blocks = if fs > 60_000.0 { 300 } else { 150 };

            let mut tine = SympTineEngine::new(fs, TinePreset::neo_soul_butter());
            tine.set_param(8, 2.2);
            let (rms, peak, l1, r1) = render_engine(|e, l, r| tine.process(e, l, r), 60, 0.85, blocks);
            assert!(rms > 0.01 && peak <= 1.0, "Tine failed at {fs}: rms={rms} peak={peak}");
            let mut tine2 = SympTineEngine::new(fs, TinePreset::neo_soul_butter());
            tine2.set_param(8, 2.2);
            let (_, _, l2, r2) = render_engine(|e, l, r| tine2.process(e, l, r), 60, 0.85, blocks);
            assert_eq!(l1, l2);
            assert_eq!(r1, r2);

            let mut grand = SympGrandEngine::new(fs, GrandPreset::concert_grand());
            let (rms, peak, g1l, g1r) = render_engine(|e, l, r| grand.process(e, l, r), 60, 0.88, blocks);
            assert!(rms > 0.01 && peak <= 1.0, "Grand failed at {fs}: rms={rms} peak={peak}");
            let mut grand2 = SympGrandEngine::new(fs, GrandPreset::concert_grand());
            let (_, _, g2l, g2r) = render_engine(|e, l, r| grand2.process(e, l, r), 60, 0.88, blocks);
            assert_eq!(g1l, g2l);
            assert_eq!(g1r, g2r);

            let mut gtr = SympGuitarEngine::new(fs, GuitarPreset::acoustic_dreadnought());
            let (rms, peak, _, _) = render_engine(|e, l, r| gtr.process(e, l, r), 52, 0.85, blocks);
            assert!(rms > 0.01 && peak <= 1.0, "Guitar failed at {fs}: rms={rms} peak={peak}");

            let mut bass = SympElecBassEngine::new(fs, ElecBassPreset::fat_splitcoil_studio());
            let (rms, peak, _, _) = render_engine(|e, l, r| bass.process(e, l, r), 40, 0.88, blocks);
            assert!(rms > 0.01 && peak <= 1.0, "ElecBass failed at {fs}: rms={rms} peak={peak}");
        }
    }
}
