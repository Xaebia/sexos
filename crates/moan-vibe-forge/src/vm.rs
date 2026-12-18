// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` zero-allocation Register/DAG DSP Virtual Machine.
//!
//! Executes validated [`ForgeProgram`] bytecode with fixed register and state
//! pools, bounded forward-only jumps, per-frame fuel enforcement, denormal
//! flushing, and non-finite sanitization across `16_000..=192_000` Hz.

use alloc::boxed::Box;
use alloc::vec;
use core::array;

use moan_core::dsp_math::{abs_f32, exp_f32, floor_f32, sin_f32, tan_f32, PI, TAU};
use symp_dsp::{Adaa1Tanh, CytomicSvf, SvfMode};

use crate::opcodes::{
    ForgeOp, ForgeProgram, ForgeSvfMode, OscWaveform, VmParamBounds, MAX_DELAYS,
    MAX_DELAY_SAMPLES, MAX_ENVS, MAX_FILTERS, MAX_OPS, MAX_OSCS, MAX_SAMPLE_RATE,
    MIN_SAMPLE_RATE, NUM_PARAMS, NUM_REGS,
};

const DENORMAL_THRESH: f32 = 1.0e-24;

#[inline(always)]
pub(crate) fn sanitize_sample(x: f32) -> (f32, bool) {
    if !x.is_finite() {
        (0.0, true)
    } else if abs_f32(x) < DENORMAL_THRESH {
        (0.0, false)
    } else {
        (x, false)
    }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || abs_f32(x) < DENORMAL_THRESH {
        0.0
    } else {
        x
    }
}

#[inline(always)]
fn fast_tanh(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    if x > 12.0 {
        return 1.0;
    }
    if x < -12.0 {
        return -1.0;
    }
    let e2x = exp_f32(2.0 * x);
    (e2x - 1.0) / (e2x + 1.0)
}

#[inline(always)]
fn fold_once(x: f32) -> f32 {
    // Continuous West Coast triangle-sine hybrid wavefolder
    let scaled = x * 0.25 + 0.25;
    let tri = 4.0 * abs_f32(scaled - floor_f32(scaled + 0.5)) - 1.0;
    sin_f32(tri * (PI * 0.5))
}

#[inline]
pub fn midi_note_to_hz(note: u8) -> f32 {
    let semitones = (note as f32) - 69.0;
    440.0 * moan_core::dsp_math::exp2_f32(semitones / 12.0)
}

/// Pre-allocated oscillator state slot.
#[derive(Clone, Copy, Debug)]
pub struct VmOscState {
    phase: f32,
    rng_state: u32,
    fold_prev: f32,
}

impl Default for VmOscState {
    fn default() -> Self {
        Self::new(0x1357_9BDF)
    }
}

impl VmOscState {
    pub const fn new(seed: u32) -> Self {
        Self {
            phase: 0.0,
            rng_state: if seed == 0 { 0x1357_9BDF } else { seed },
            fold_prev: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.fold_prev = 0.0;
    }

    #[inline(always)]
    fn poly_blep(t: f32, dt: f32) -> f32 {
        if dt <= 1e-9 {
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
    pub fn next_sample(
        &mut self,
        freq_hz: f32,
        mod_val: f32,
        waveform: OscWaveform,
        sample_rate: f32,
    ) -> f32 {
        let freq = if freq_hz.is_finite() {
            freq_hz.clamp(0.01, sample_rate * 0.48)
        } else {
            0.0
        };
        let dt = (freq / sample_rate).clamp(0.0, 0.48);
        let m = if mod_val.is_finite() { mod_val } else { 0.0 };

        let out = match waveform {
            OscWaveform::Sine => sin_f32(self.phase * TAU),
            OscWaveform::FmSine => sin_f32((self.phase + m) * TAU),
            OscWaveform::Saw => {
                let mut y = 2.0 * self.phase - 1.0;
                y -= Self::poly_blep(self.phase, dt);
                y
            }
            OscWaveform::Pulse => {
                let pw = (0.5 + 0.45 * m.clamp(-1.0, 1.0)).clamp(0.05, 0.95);
                let mut y = if self.phase < pw { 1.0 } else { -1.0 };
                y += Self::poly_blep(self.phase, dt);
                let mut t2 = self.phase - pw;
                if t2 < 0.0 {
                    t2 += 1.0;
                }
                y -= Self::poly_blep(t2, dt);
                y
            }
            OscWaveform::Triangle => {
                // Clean band-reduced triangle
                1.0 - 4.0 * abs_f32(self.phase - 0.5)
            }
            OscWaveform::Noise => {
                let mut s = self.rng_state;
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                self.rng_state = s;
                ((s as i32) as f32) * (1.0 / 2_147_483_648.0)
            }
        };

        self.phase += dt;
        if self.phase >= 1.0 {
            self.phase -= floor_f32(self.phase);
        }
        flush_denormal(out)
    }
}

/// Pre-allocated filter & nonlinearity state slot (Cytomic SVF, 4-pole ZDF Ladder, ADAA1 Tanh).
#[derive(Clone, Copy, Debug)]
pub struct VmFilterState {
    svf: CytomicSvf,
    ladder_s: [f32; 4],
    adaa: Adaa1Tanh,
    fold_x1: f32,
}

impl Default for VmFilterState {
    fn default() -> Self {
        Self::new()
    }
}

impl VmFilterState {
    pub const fn new() -> Self {
        Self {
            svf: CytomicSvf::new(),
            ladder_s: [0.0; 4],
            adaa: Adaa1Tanh::new(),
            fold_x1: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.svf.clear();
        self.ladder_s = [0.0; 4];
        self.adaa.clear();
        self.fold_x1 = 0.0;
    }

    #[inline]
    pub fn process_svf(
        &mut self,
        input: f32,
        cutoff_hz: f32,
        q: f32,
        mode: ForgeSvfMode,
        sample_rate: f32,
    ) -> f32 {
        let x = flush_denormal(input).clamp(-16.0, 16.0);
        let fc = if cutoff_hz.is_finite() {
            cutoff_hz.clamp(20.0, sample_rate * 0.44)
        } else {
            1000.0
        };
        let q_clamped = if q.is_finite() {
            q.clamp(0.5, 18.0)
        } else {
            0.707
        };
        let svf_mode = match mode {
            ForgeSvfMode::Lp12 => SvfMode::Lp12,
            ForgeSvfMode::Lp24 => SvfMode::Lp24,
            ForgeSvfMode::Bp12 => SvfMode::Bp12,
            ForgeSvfMode::Hp12 => SvfMode::Hp12,
            ForgeSvfMode::Notch => SvfMode::Notch,
        };
        let y = self.svf.process(x, fc, q_clamped, svf_mode, sample_rate);
        if !y.is_finite() {
            self.svf.clear();
            0.0
        } else {
            flush_denormal(y)
        }
    }

    /// 4-pole TPT zero-delay-feedback ladder with per-stage `tanh` saturation.
    #[inline]
    pub fn process_ladder(
        &mut self,
        input: f32,
        cutoff_hz: f32,
        resonance: f32,
        sample_rate: f32,
    ) -> f32 {
        let x = flush_denormal(input).clamp(-8.0, 8.0);
        let fc = if cutoff_hz.is_finite() {
            cutoff_hz.clamp(20.0, sample_rate * 0.42)
        } else {
            1000.0
        };
        let k = if resonance.is_finite() {
            resonance.clamp(0.0, 3.85)
        } else {
            0.0
        };

        let g = tan_f32(PI * fc / sample_rate).clamp(1e-5, 2.5);
        let big_g = g / (1.0 + g);
        let g2 = big_g * big_g;
        let g3 = g2 * big_g;
        let g4 = g2 * g2;

        let s0 = self.ladder_s[0];
        let s1 = self.ladder_s[1];
        let s2 = self.ladder_s[2];
        let s3 = self.ladder_s[3];

        let big_s = g3 * s0 + g2 * s1 + big_g * s2 + s3;
        let u = fast_tanh((x - k * big_s) / (1.0 + k * g4));

        let mut sig = u;
        for state in &mut self.ladder_s {
            let v = (sig - *state) * big_g;
            let y = fast_tanh(v + *state);
            *state = flush_denormal(y + v);
            sig = y;
        }
        flush_denormal(sig)
    }

    #[inline]
    pub fn process_adaa_tanh(&mut self, x: f32) -> f32 {
        let safe_x = if x.is_finite() {
            x.clamp(-32.0, 32.0)
        } else {
            0.0
        };
        let y = self.adaa.process(safe_x);
        if !y.is_finite() {
            self.adaa.clear();
            0.0
        } else {
            flush_denormal(y)
        }
    }

    #[inline]
    pub fn process_fold(&mut self, x: f32, stages: u8) -> f32 {
        let safe_x = if x.is_finite() {
            x.clamp(-24.0, 24.0)
        } else {
            0.0
        };
        let n = stages.clamp(1, 8);
        // 2x midpoint oversampling for smoother wavefolding harmonics
        let mid = 0.5 * (self.fold_x1 + safe_x);
        self.fold_x1 = safe_x;

        let mut y_mid = mid;
        let mut y_cur = safe_x;
        for _ in 0..n {
            y_mid = fold_once(y_mid);
            y_cur = fold_once(y_cur);
        }
        flush_denormal(0.5 * (y_mid + y_cur))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// Pre-allocated ADSR envelope generator with sample-rate-invariant smoothing.
#[derive(Clone, Copy, Debug)]
pub struct VmEnvState {
    stage: EnvStage,
    level: f32,
    prev_gate: bool,
}

impl Default for VmEnvState {
    fn default() -> Self {
        Self::new()
    }
}

impl VmEnvState {
    pub const fn new() -> Self {
        Self {
            stage: EnvStage::Idle,
            level: 0.0,
            prev_gate: false,
        }
    }

    pub fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.level = 0.0;
        self.prev_gate = false;
    }

    pub fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle || self.level > 1.0e-5
    }

    #[inline]
    pub fn tick(
        &mut self,
        gate: f32,
        attack_s: f32,
        decay_s: f32,
        sustain: f32,
        release_s: f32,
        sample_rate: f32,
    ) -> f32 {
        let gate_high = gate.is_finite() && gate > 0.5;
        if gate_high && !self.prev_gate {
            self.stage = EnvStage::Attack;
        } else if !gate_high && self.prev_gate && self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
        self.prev_gate = gate_high;

        let sus = if sustain.is_finite() {
            sustain.clamp(0.0, 1.0)
        } else {
            0.7
        };

        match self.stage {
            EnvStage::Idle => {
                self.level = 0.0;
            }
            EnvStage::Attack => {
                let atk = if attack_s.is_finite() {
                    attack_s.clamp(0.0005, 10.0)
                } else {
                    0.01
                };
                let step = 1.0 / (atk * sample_rate).max(1.0);
                self.level += step;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = EnvStage::Decay;
                }
            }
            EnvStage::Decay => {
                let dec = if decay_s.is_finite() {
                    decay_s.clamp(0.001, 10.0)
                } else {
                    0.2
                };
                let coeff = exp_f32(-4.6 / (dec * sample_rate).max(1.0));
                self.level = sus + (self.level - sus) * coeff;
                if abs_f32(self.level - sus) < 1e-4 {
                    self.level = sus;
                    self.stage = EnvStage::Sustain;
                }
            }
            EnvStage::Sustain => {
                self.level = sus;
            }
            EnvStage::Release => {
                let rel = if release_s.is_finite() {
                    release_s.clamp(0.001, 15.0)
                } else {
                    0.25
                };
                let coeff = exp_f32(-4.6 / (rel * sample_rate).max(1.0));
                self.level *= coeff;
                if self.level < 1e-5 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
            }
        }
        self.level = flush_denormal(self.level).clamp(0.0, 1.0);
        self.level
    }
}

/// Pre-allocated circular delay line (fixed capacity allocated off the audio thread).
#[derive(Clone, Debug)]
pub struct VmDelayLine {
    buf: Box<[f32]>,
    write_pos: usize,
}

impl VmDelayLine {
    /// Allocates a zeroed delay buffer with `capacity` samples (off the audio thread).
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: vec![0.0_f32; capacity].into_boxed_slice(),
            write_pos: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
    }

    #[inline]
    pub fn write(&mut self, sample: f32) {
        let len = self.buf.len();
        if len == 0 {
            return;
        }
        let clean = flush_denormal(sample).clamp(-32.0, 32.0);
        self.buf[self.write_pos] = clean;
        self.write_pos += 1;
        if self.write_pos >= len {
            self.write_pos = 0;
        }
    }

    #[inline]
    pub fn read_linear(&self, delay_samples: f32) -> f32 {
        let len = self.buf.len();
        if len < 2 {
            return 0.0;
        }
        let max_tap = (len - 2) as f32;
        let d = if delay_samples.is_finite() {
            delay_samples.clamp(1.0, max_tap)
        } else {
            1.0
        };
        let d0 = floor_f32(d) as usize;
        let frac = d - (d0 as f32);
        let d1 = (d0 + 1).min(len - 1);

        let idx0 = if self.write_pos >= d0 {
            self.write_pos - d0
        } else {
            self.write_pos + len - d0
        };
        let idx1 = if self.write_pos >= d1 {
            self.write_pos - d1
        } else {
            self.write_pos + len - d1
        };

        let s0 = self.buf[idx0];
        let s1 = self.buf[idx1];
        flush_denormal(s0 + frac * (s1 - s0))
    }
}

/// Outcome metrics returned by [`VibeForgeVm::process_quantum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessOutcome {
    pub frames_processed: usize,
    pub ops_executed: u64,
    pub fuel_tripped: bool,
    pub sanitized_non_finite: bool,
}

/// `#![no_std]` zero-allocation Register/DAG DSP Virtual Machine.
#[derive(Clone, Debug)]
pub struct VibeForgeVm {
    pub regs: [f32; NUM_REGS],
    pub params: [f32; NUM_PARAMS],
    params_target: [f32; NUM_PARAMS],
    param_bounds: [VmParamBounds; NUM_PARAMS],
    active_param_count: usize,
    pub oscs: [VmOscState; MAX_OSCS],
    pub filters: [VmFilterState; MAX_FILTERS],
    pub envs: [VmEnvState; MAX_ENVS],
    pub delays: [VmDelayLine; MAX_DELAYS],
    sample_rate: f32,
    bpm: f32,
    bpm_phase: f32,
    midi_pitch_hz: f32,
    midi_gate: f32,
    midi_vel: f32,
    pitch_bend_ratio: f32,
    fuel_exhausted_count: u64,
    nan_sanitized_count: u64,
}

impl VibeForgeVm {
    /// Constructs a VM with all 4 delay lines pre-allocated to [`MAX_DELAY_SAMPLES`] (off-thread).
    pub fn new(sample_rate: f32) -> Self {
        Self::new_with_delay_mask(sample_rate, 0b1111)
    }

    /// Constructs a VM allocating `MAX_DELAY_SAMPLES` only for delay lines flagged in `delay_mask`.
    pub fn new_with_delay_mask(sample_rate: f32, delay_mask: u8) -> Self {
        let sr = if sample_rate.is_finite() {
            sample_rate.clamp(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE)
        } else {
            48_000.0
        };
        let delays = array::from_fn(|i| {
            if (delay_mask & (1u8 << i)) != 0 {
                VmDelayLine::with_capacity(MAX_DELAY_SAMPLES)
            } else {
                VmDelayLine::with_capacity(0)
            }
        });
        Self {
            regs: [0.0; NUM_REGS],
            params: [0.0; NUM_PARAMS],
            params_target: [0.0; NUM_PARAMS],
            param_bounds: [VmParamBounds::default(); NUM_PARAMS],
            active_param_count: 0,
            oscs: array::from_fn(|i| VmOscState::new(0x1357_9BDFu32.wrapping_add(i as u32 * 7919))),
            filters: [VmFilterState::new(); MAX_FILTERS],
            envs: [VmEnvState::new(); MAX_ENVS],
            delays,
            sample_rate: sr,
            bpm: 120.0,
            bpm_phase: 0.0,
            midi_pitch_hz: 440.0,
            midi_gate: 0.0,
            midi_vel: 0.0,
            pitch_bend_ratio: 1.0,
            fuel_exhausted_count: 0,
            nan_sanitized_count: 0,
        }
    }

    /// Ensures any delay indices in `delay_mask` are allocated (off-thread only).
    pub fn ensure_delay_mask(&mut self, delay_mask: u8) {
        for (i, d) in self.delays.iter_mut().enumerate() {
            if (delay_mask & (1u8 << i)) != 0 && d.capacity() < MAX_DELAY_SAMPLES {
                *d = VmDelayLine::with_capacity(MAX_DELAY_SAMPLES);
            }
        }
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Clamps sample rate safely to `16_000..=192_000` Hz.
    #[inline]
    pub fn set_sample_rate(&mut self, sr: f32) {
        if sr.is_finite() {
            self.sample_rate = sr.clamp(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE);
        }
    }

    #[inline]
    pub fn bpm(&self) -> f32 {
        self.bpm
    }

    #[inline]
    pub fn set_bpm(&mut self, bpm: f32) {
        if bpm.is_finite() {
            self.bpm = bpm.clamp(20.0, 300.0);
        }
    }

    #[inline]
    pub fn fuel_exhausted_count(&self) -> u64 {
        self.fuel_exhausted_count
    }

    #[inline]
    pub fn nan_sanitized_count(&self) -> u64 {
        self.nan_sanitized_count
    }

    /// Loads parameter metadata and initializes default normalized parameter values (off-thread).
    pub fn load_program_meta(&mut self, program: &ForgeProgram) {
        let count = program.param_meta.len().min(NUM_PARAMS);
        self.active_param_count = count;
        for i in 0..NUM_PARAMS {
            if let Some(spec) = program.param_meta.get(i) {
                let b = VmParamBounds::from_spec(spec);
                self.param_bounds[i] = b;
                self.params_target[i] = b.default_norm;
                self.params[i] = b.default_norm;
            } else {
                self.param_bounds[i] = VmParamBounds::default();
                self.params_target[i] = 0.0;
                self.params[i] = 0.0;
            }
        }
    }

    /// Sets normalized parameter `index` (`0..64`) to `norm` clamped to `[0.0, 1.0]`.
    #[inline]
    pub fn set_param(&mut self, index: usize, norm: f32) {
        if index < NUM_PARAMS && norm.is_finite() {
            self.params_target[index] = norm.clamp(0.0, 1.0);
            if index >= self.active_param_count {
                self.active_param_count = index + 1;
            }
        }
    }

    /// Snaps smoothed parameters immediately to targets (off-thread or on reset).
    pub fn snap_params(&mut self) {
        self.params = self.params_target;
    }

    #[inline]
    pub fn set_midi_note(&mut self, pitch: u8, velocity_norm: f32, gate: bool) {
        self.midi_pitch_hz = midi_note_to_hz(pitch);
        self.midi_vel = if velocity_norm.is_finite() {
            velocity_norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.midi_gate = if gate { 1.0 } else { 0.0 };
    }

    #[inline]
    pub fn set_gate(&mut self, gate: bool) {
        self.midi_gate = if gate { 1.0 } else { 0.0 };
    }

    #[inline]
    pub fn set_pitch_bend_semitones(&mut self, semitones: f32) {
        if semitones.is_finite() {
            let st = semitones.clamp(-24.0, 24.0);
            self.pitch_bend_ratio = moan_core::dsp_math::exp2_f32(st / 12.0);
        }
    }

    /// Returns true if any envelope is currently active or gate is held.
    pub fn is_voice_active(&self) -> bool {
        self.midi_gate > 0.5 || self.envs.iter().any(VmEnvState::is_active)
    }

    /// Deterministically resets all DSP state (zero allocations).
    pub fn reset(&mut self) {
        self.regs.fill(0.0);
        self.params = self.params_target;
        for osc in &mut self.oscs {
            osc.reset();
        }
        for flt in &mut self.filters {
            flt.reset();
        }
        for env in &mut self.envs {
            env.reset();
        }
        for d in &mut self.delays {
            d.reset();
        }
        self.bpm_phase = 0.0;
        self.midi_gate = 0.0;
        self.pitch_bend_ratio = 1.0;
    }

    /// Processes a stereo audio quantum strictly without allocations, locks, or panics.
    pub fn process_quantum(
        &mut self,
        program: &ForgeProgram,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> ProcessOutcome {
        let frames = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        if frames == 0 || program.ops.len() > MAX_OPS || program.fuel_limit == 0 {
            for s in &mut out_l[..frames] {
                *s = 0.0;
            }
            for s in &mut out_r[..frames] {
                *s = 0.0;
            }
            return ProcessOutcome {
                frames_processed: frames,
                ops_executed: 0,
                fuel_tripped: program.fuel_limit == 0,
                sanitized_non_finite: false,
            };
        }

        let ops = program.ops.as_slice();
        let ops_len = ops.len();
        let smooth_count = self.active_param_count.min(NUM_PARAMS);
        let smooth_coeff = 1.0 - exp_f32(-1.0 / (0.005 * self.sample_rate));
        let bpm_phase_inc = (self.bpm / 60.0) / self.sample_rate;

        let mut total_ops = 0u64;
        let mut any_fuel_tripped = false;
        let mut any_sanitized = false;

        for frame_idx in 0..frames {
            // Smooth active parameters
            for p in 0..smooth_count {
                self.params[p] += (self.params_target[p] - self.params[p]) * smooth_coeff;
            }

            let in_sample_l = flush_denormal(in_l[frame_idx]);
            let in_sample_r = flush_denormal(in_r[frame_idx]);
            let mut acc_l = 0.0_f32;
            let mut acc_r = 0.0_f32;

            let mut pc = 0usize;
            let mut fuel = program.fuel_limit;

            while pc < ops_len {
                if fuel == 0 {
                    any_fuel_tripped = true;
                    self.fuel_exhausted_count = self.fuel_exhausted_count.saturating_add(1);
                    break;
                }
                fuel -= 1;
                total_ops = total_ops.saturating_add(1);

                let op = ops[pc];
                let mut next_pc = pc + 1;

                match op {
                    ForgeOp::LoadConst { dst, value } => {
                        if (dst as usize) < NUM_REGS {
                            let (clean, bad) = sanitize_sample(value);
                            if bad {
                                any_sanitized = true;
                                self.nan_sanitized_count = self.nan_sanitized_count.saturating_add(1);
                            }
                            self.regs[dst as usize] = clean;
                        }
                    }
                    ForgeOp::LoadParam { dst, param } => {
                        if (dst as usize) < NUM_REGS && (param as usize) < NUM_PARAMS {
                            let pi = param as usize;
                            let v = self.param_bounds[pi].denormalize(self.params[pi]);
                            self.regs[dst as usize] = flush_denormal(v);
                        }
                    }
                    ForgeOp::LoadInputL { dst } => {
                        if (dst as usize) < NUM_REGS {
                            self.regs[dst as usize] = in_sample_l;
                        }
                    }
                    ForgeOp::LoadInputR { dst } => {
                        if (dst as usize) < NUM_REGS {
                            self.regs[dst as usize] = in_sample_r;
                        }
                    }
                    ForgeOp::LoadMidiPitchHz { dst } => {
                        if (dst as usize) < NUM_REGS {
                            self.regs[dst as usize] = self.midi_pitch_hz * self.pitch_bend_ratio;
                        }
                    }
                    ForgeOp::LoadMidiGate { dst } => {
                        if (dst as usize) < NUM_REGS {
                            self.regs[dst as usize] = self.midi_gate;
                        }
                    }
                    ForgeOp::LoadMidiVel { dst } => {
                        if (dst as usize) < NUM_REGS {
                            self.regs[dst as usize] = self.midi_vel;
                        }
                    }
                    ForgeOp::LoadBpmPhase { dst } => {
                        if (dst as usize) < NUM_REGS {
                            self.regs[dst as usize] = self.bpm_phase;
                        }
                    }
                    ForgeOp::Add { dst, a, b } => {
                        if (dst as usize) < NUM_REGS
                            && (a as usize) < NUM_REGS
                            && (b as usize) < NUM_REGS
                        {
                            self.regs[dst as usize] =
                                self.regs[a as usize] + self.regs[b as usize];
                        }
                    }
                    ForgeOp::Sub { dst, a, b } => {
                        if (dst as usize) < NUM_REGS
                            && (a as usize) < NUM_REGS
                            && (b as usize) < NUM_REGS
                        {
                            self.regs[dst as usize] =
                                self.regs[a as usize] - self.regs[b as usize];
                        }
                    }
                    ForgeOp::Mul { dst, a, b } => {
                        if (dst as usize) < NUM_REGS
                            && (a as usize) < NUM_REGS
                            && (b as usize) < NUM_REGS
                        {
                            self.regs[dst as usize] =
                                self.regs[a as usize] * self.regs[b as usize];
                        }
                    }
                    ForgeOp::MulAdd { dst, a, b, c } => {
                        if (dst as usize) < NUM_REGS
                            && (a as usize) < NUM_REGS
                            && (b as usize) < NUM_REGS
                            && (c as usize) < NUM_REGS
                        {
                            self.regs[dst as usize] = self.regs[a as usize] * self.regs[b as usize]
                                + self.regs[c as usize];
                        }
                    }
                    ForgeOp::Clamp { dst, src, min, max } => {
                        if (dst as usize) < NUM_REGS && (src as usize) < NUM_REGS && min <= max {
                            let v = self.regs[src as usize];
                            self.regs[dst as usize] = if v.is_finite() {
                                v.clamp(min, max)
                            } else {
                                min
                            };
                        }
                    }
                    ForgeOp::Tanh { dst, src } => {
                        if (dst as usize) < NUM_REGS && (src as usize) < NUM_REGS {
                            let s = self.regs[src as usize];
                            let slot = (dst as usize).min(MAX_FILTERS - 1);
                            self.regs[dst as usize] = self.filters[slot].process_adaa_tanh(s);
                        }
                    }
                    ForgeOp::Fold { dst, src, stages } => {
                        if (dst as usize) < NUM_REGS && (src as usize) < NUM_REGS {
                            let s = self.regs[src as usize];
                            let slot = (dst as usize).min(MAX_FILTERS - 1);
                            self.regs[dst as usize] = self.filters[slot].process_fold(s, stages);
                        }
                    }
                    ForgeOp::Sin { dst, src } => {
                        if (dst as usize) < NUM_REGS && (src as usize) < NUM_REGS {
                            let s = self.regs[src as usize];
                            self.regs[dst as usize] = if s.is_finite() { sin_f32(s) } else { 0.0 };
                        }
                    }
                    ForgeOp::Osc {
                        dst,
                        osc,
                        freq_reg,
                        mod_reg,
                        waveform,
                    } => {
                        if (dst as usize) < NUM_REGS
                            && (osc as usize) < MAX_OSCS
                            && (freq_reg as usize) < NUM_REGS
                            && (mod_reg as usize) < NUM_REGS
                        {
                            let f = self.regs[freq_reg as usize];
                            let m = self.regs[mod_reg as usize];
                            self.regs[dst as usize] = self.oscs[osc as usize].next_sample(
                                f,
                                m,
                                waveform,
                                self.sample_rate,
                            );
                        }
                    }
                    ForgeOp::Svf {
                        dst,
                        filter,
                        input_reg,
                        cutoff_reg,
                        q_reg,
                        mode,
                    } => {
                        if (dst as usize) < NUM_REGS
                            && (filter as usize) < MAX_FILTERS
                            && (input_reg as usize) < NUM_REGS
                            && (cutoff_reg as usize) < NUM_REGS
                            && (q_reg as usize) < NUM_REGS
                        {
                            let inp = self.regs[input_reg as usize];
                            let fc = self.regs[cutoff_reg as usize];
                            let q = self.regs[q_reg as usize];
                            self.regs[dst as usize] = self.filters[filter as usize].process_svf(
                                inp,
                                fc,
                                q,
                                mode,
                                self.sample_rate,
                            );
                        }
                    }
                    ForgeOp::Ladder {
                        dst,
                        filter,
                        input_reg,
                        cutoff_reg,
                        res_reg,
                    } => {
                        if (dst as usize) < NUM_REGS
                            && (filter as usize) < MAX_FILTERS
                            && (input_reg as usize) < NUM_REGS
                            && (cutoff_reg as usize) < NUM_REGS
                            && (res_reg as usize) < NUM_REGS
                        {
                            let inp = self.regs[input_reg as usize];
                            let fc = self.regs[cutoff_reg as usize];
                            let res = self.regs[res_reg as usize];
                            self.regs[dst as usize] = self.filters[filter as usize]
                                .process_ladder(inp, fc, res, self.sample_rate);
                        }
                    }
                    ForgeOp::Env {
                        dst,
                        env,
                        gate_reg,
                        attack_reg,
                        decay_reg,
                        sustain_reg,
                        release_reg,
                    } => {
                        if (dst as usize) < NUM_REGS
                            && (env as usize) < MAX_ENVS
                            && (gate_reg as usize) < NUM_REGS
                            && (attack_reg as usize) < NUM_REGS
                            && (decay_reg as usize) < NUM_REGS
                            && (sustain_reg as usize) < NUM_REGS
                            && (release_reg as usize) < NUM_REGS
                        {
                            let g = self.regs[gate_reg as usize];
                            let a = self.regs[attack_reg as usize];
                            let d = self.regs[decay_reg as usize];
                            let s = self.regs[sustain_reg as usize];
                            let r = self.regs[release_reg as usize];
                            self.regs[dst as usize] =
                                self.envs[env as usize].tick(g, a, d, s, r, self.sample_rate);
                        }
                    }
                    ForgeOp::DelayRead {
                        dst,
                        delay,
                        time_samples_reg,
                    } => {
                        if (dst as usize) < NUM_REGS
                            && (delay as usize) < MAX_DELAYS
                            && (time_samples_reg as usize) < NUM_REGS
                        {
                            let tap = self.regs[time_samples_reg as usize];
                            self.regs[dst as usize] = self.delays[delay as usize].read_linear(tap);
                        }
                    }
                    ForgeOp::DelayWrite { delay, input_reg } => {
                        if (delay as usize) < MAX_DELAYS && (input_reg as usize) < NUM_REGS {
                            let s = self.regs[input_reg as usize];
                            self.delays[delay as usize].write(s);
                        }
                    }
                    ForgeOp::MixOutL { src } => {
                        if (src as usize) < NUM_REGS {
                            acc_l += self.regs[src as usize];
                        }
                    }
                    ForgeOp::MixOutR { src } => {
                        if (src as usize) < NUM_REGS {
                            acc_r += self.regs[src as usize];
                        }
                    }
                    ForgeOp::JumpForwardIfGate {
                        gate_reg,
                        target_pc,
                    } => {
                        if (gate_reg as usize) < NUM_REGS && self.regs[gate_reg as usize] > 0.5 {
                            let target = target_pc as usize;
                            // Strictly forward-only jump enforced at runtime as well as statically
                            if target > pc && target <= ops_len {
                                next_pc = target;
                            }
                        }
                    }
                }

                pc = next_pc;
            }

            let (clean_l, bad_l) = sanitize_sample(acc_l);
            let (clean_r, bad_r) = sanitize_sample(acc_r);
            if bad_l || bad_r {
                any_sanitized = true;
                self.nan_sanitized_count = self.nan_sanitized_count.saturating_add(1);
            }
            out_l[frame_idx] = clean_l;
            out_r[frame_idx] = clean_r;

            self.bpm_phase += bpm_phase_inc;
            if self.bpm_phase >= 1.0 {
                self.bpm_phase -= floor_f32(self.bpm_phase);
            }
        }

        ProcessOutcome {
            frames_processed: frames,
            ops_executed: total_ops,
            fuel_tripped: any_fuel_tripped,
            sanitized_non_finite: any_sanitized,
        }
    }
}
