// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP — `#![no_std]` Zero-Alloc Body IR Convolver & Pitch-Synchronous Residual Shaper.
//!
//! Shared acoustic realism building blocks for `ddsp_neural.rs`, `bowed_v3.rs`,
//! `winds_v3.rs`, and `piano_pluck_v3.rs`:
//! - [`BodyIrConvolver`]: Zero-latency, 1-sample block-size-invariant SIMD FIR convolver
//!   using a single `4096`-sample circular delay ring (two contiguous slice dot-products
//!   across the wrap boundary) and anti-aliased windowed-sinc resampling with continuous-time
//!   impulse-invariance gain scaling (`48_000.0 / sr`) across `8_000..=192_000 Hz`.
//! - [`PitchSyncResidualShaper`]: 24 dB/oct (`CytomicSvf` `Lp24`) pitch-tracked low-pass
//!   turbulence shaper with pitch-synchronous AM modulation and envelope-tracked sustain
//!   gating calibrated to `<= -35 dB` (`-35..-45 dB`) below harmonic fundamental RMS.
//! - Static calibrated 48 kHz minimum-phase body IRs, 16-knot attack trajectories,
//!   and *pp*-to-*ff* spectral tilt tables for the 5 flagship instruments and fallbacks.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::PI;

use crate::primitives::{CytomicSvf, SrDcBlocker, SvfMode};
use crate::simd_core::{F32x4, F32x8};

// ============================================================================
// Architecture Constants
// ============================================================================

/// Maximum canonical 48 kHz body impulse response length (`256..=1024` taps).
pub const MAX_IR_TAPS_48K: usize = 1024;
/// Default 48 kHz body impulse response length (`10.67 ms`).
pub const DEFAULT_IR_TAPS_48K: usize = 512;
/// Fixed circular ring / active tap capacity supporting `8_000..=192_000 Hz` without overflow.
pub const MAX_ACTIVE_IR_TAPS: usize = 4096;
const RING_MASK: usize = MAX_ACTIVE_IR_TAPS - 1;

/// Number of knots in the `[0, 80 ms]` attack transient curves (`5 ms` resolution).
pub const DDSP_ATTACK_KNOTS: usize = 16;
/// Number of log-spaced bands in the *pp*-to-*ff* spectral tilt curve.
pub const DDSP_TILT_BANDS: usize = 16;
/// Number of spectral residual envelope bands in v2 `.sympddsp` profiles.
pub const DDSP_RESIDUAL_BANDS: usize = 8;

// ============================================================================
// SIMD Contiguous Dot-Product Helper
// ============================================================================

#[inline]
fn simd_dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let mut i = 0usize;
    let mut acc8 = F32x8::zero();

    while i + 8 <= len {
        let va = F32x8::from_array([
            a[i],
            a[i + 1],
            a[i + 2],
            a[i + 3],
            a[i + 4],
            a[i + 5],
            a[i + 6],
            a[i + 7],
        ]);
        let vb = F32x8::from_array([
            b[i],
            b[i + 1],
            b[i + 2],
            b[i + 3],
            b[i + 4],
            b[i + 5],
            b[i + 6],
            b[i + 7],
        ]);
        acc8 = va.mul_add(vb, acc8);
        i += 8;
    }

    let mut sum = acc8.horizontal_sum();

    if i + 4 <= len {
        let va4 = F32x4::from_array([a[i], a[i + 1], a[i + 2], a[i + 3]]);
        let vb4 = F32x4::from_array([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        sum += va4.mul(vb4).horizontal_sum();
        i += 4;
    }

    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

// ============================================================================
// BodyIrConvolver — Zero-Latency, Single-Ring, Anti-Aliased SIMD FIR Convolver
// ============================================================================

/// Real-time `#![no_std]` acoustic body / bell / soundboard impulse response convolver.
///
/// Uses a single `4096`-sample circular delay ring read via two contiguous SIMD slice
/// dot-products across the wrap boundary, guaranteeing:
/// - `0`-sample latency and exact bit-for-bit block-size invariance (`1..=512+`)
/// - Anti-aliased windowed-sinc downsampling when `sr < 48_000.0`
/// - Continuous-time impulse-invariance gain scaling (`48_000.0 / sr`) across `8_000..=192_000 Hz`
/// - Strict zero heap allocations in every method
#[derive(Clone)]
pub struct BodyIrConvolver {
    sample_rate: f32,
    active_len: usize,
    /// Time-reversed tap weights `[h[active_len - 1], ..., h[0]]` for forward SIMD dot-product.
    rev_taps: [f32; MAX_ACTIVE_IR_TAPS],
    /// Single circular delay ring (`4096` samples, power-of-2 mask).
    ring: [f32; MAX_ACTIVE_IR_TAPS],
    write_idx: usize,
}

impl BodyIrConvolver {
    /// Construct a new convolver initialized to a neutral unit Dirac impulse `[1.0]`.
    pub fn new(sample_rate: f32) -> Self {
        let mut c = Self {
            sample_rate: sample_rate.clamp(8_000.0, 192_000.0),
            active_len: 1,
            rev_taps: [0.0; MAX_ACTIVE_IR_TAPS],
            ring: [0.0; MAX_ACTIVE_IR_TAPS],
            write_idx: 0,
        };
        c.rev_taps[0] = 1.0;
        c
    }

    /// Construct a new convolver preloaded with a canonical 48 kHz body impulse response.
    pub fn with_ir_48k(ir_48k: &[f32], sample_rate: f32) -> Self {
        let mut c = Self::new(sample_rate);
        c.load_ir_48k(ir_48k, sample_rate);
        c
    }

    /// Currently active resampled tap count (`1..=MAX_ACTIVE_IR_TAPS`).
    #[inline]
    pub fn active_len(&self) -> usize {
        self.active_len
    }

    /// Currently configured sample rate in Hz.
    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Deterministically zero the circular delay ring and reset the write cursor (0-alloc).
    pub fn clear(&mut self) {
        self.ring.fill(0.0);
        self.write_idx = 0;
    }

    /// Load and resample a canonical 48 kHz IR (`1..=MAX_IR_TAPS_48K` taps) to `sr` (`8_000..=192_000 Hz`).
    ///
    /// Performs zero heap allocations. Uses anti-aliased Blackman-windowed sinc resampling with
    /// cutoff scaled by `sr / 48_000.0` when `sr < 48_000.0`, and scales tap weights by
    /// `48_000.0 / sr` to preserve continuous-time passband/RMS gain invariance.
    pub fn load_ir_48k(&mut self, ir_48k: &[f32], sr: f32) {
        let sr_clamped = sr.clamp(8_000.0, 192_000.0);
        self.sample_rate = sr_clamped;

        if ir_48k.is_empty() {
            self.active_len = 1;
            self.rev_taps.fill(0.0);
            self.rev_taps[0] = 1.0;
            return;
        }

        let src_len = ir_48k.len().min(MAX_IR_TAPS_48K);
        let ratio = sr_clamped / 48_000.0;
        let active_len = ((src_len as f32 * ratio).round() as usize).clamp(1, MAX_ACTIVE_IR_TAPS);
        self.active_len = active_len;

        // Clear unused upper slots deterministically.
        self.rev_taps[active_len..].fill(0.0);

        if (sr_clamped - 48_000.0).abs() < 0.5 && active_len == src_len {
            for m in 0..active_len {
                let v = ir_48k[m];
                self.rev_taps[active_len - 1 - m] = if v.is_finite() { v } else { 0.0 };
            }
            return;
        }

        // Anti-aliased windowed-sinc resampling:
        // When downsampling (ratio < 1.0), scale the sinc low-pass cutoff by `ratio = sr / 48_000`
        // to prevent foldover aliasing of upper body/bell peaks.
        let cutoff = if ratio < 1.0 { ratio } else { 1.0 };
        let half_width = ((12.0 / cutoff).ceil() as isize).clamp(12, 48);
        let half_w_f = half_width as f32;
        let inv_ratio = 48_000.0 / sr_clamped;

        // Fold causal pre-ringing (m < 0) into tap 0 so DC gain & passband magnitude
        // remain invariant across 8_000..=192_000 Hz with zero latency.
        let m_min = -((half_w_f * ratio).ceil() as isize);
        let mut tap0_pre = 0.0_f32;

        for m in m_min..(active_len as isize) {
            let t = (m as f32) / ratio;
            let center = t.floor() as isize;
            let mut acc = 0.0_f32;
            let mut w_sum = 0.0_f32;

            let k_start = center - half_width;
            let k_end = center + half_width;
            for k in k_start..=k_end {
                let d = t - (k as f32);
                if d.abs() > half_w_f {
                    continue;
                }
                // 3-term Blackman window over [-half_width, +half_width]
                let u = (d + half_w_f) / (2.0 * half_w_f); // [0, 1]
                let win = 0.42 - 0.50 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos();
                let sinc_c = if d.abs() < 1e-6 {
                    cutoff
                } else {
                    (PI * cutoff * d).sin() / (PI * d)
                };
                let w = win * sinc_c;
                w_sum += w;
                if k >= 0 && (k as usize) < src_len {
                    let s = ir_48k[k as usize];
                    if s.is_finite() {
                        acc += s * w;
                    }
                }
            }

            let interp = if w_sum.abs() > 1e-8 {
                acc / w_sum
            } else {
                0.0
            };
            // Continuous-time impulse-invariance scaling (48_000 / sr)
            let val = interp * inv_ratio;
            if m < 0 {
                tap0_pre += val;
            } else {
                let idx = active_len - 1 - (m as usize);
                self.rev_taps[idx] = if m == 0 { val + tap0_pre } else { val };
            }
        }
    }

    /// Process a single sample through the body IR convolver (zero latency, 0-alloc).
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let input = if x.is_finite() { x } else { 0.0 };
        self.ring[self.write_idx] = input;

        let n = self.active_len;
        let start = (self.write_idx + MAX_ACTIVE_IR_TAPS + 1 - n) & RING_MASK;
        let first_len = (MAX_ACTIVE_IR_TAPS - start).min(n);
        let second_len = n - first_len;

        let mut y = simd_dot(
            &self.rev_taps[..first_len],
            &self.ring[start..start + first_len],
        );
        if second_len > 0 {
            y += simd_dot(&self.rev_taps[first_len..n], &self.ring[..second_len]);
        }

        self.write_idx = (self.write_idx + 1) & RING_MASK;
        y
    }

    /// Process a slice of samples in-place (bit-identical to sample-by-sample calls).
    #[inline]
    pub fn process_block(&mut self, buf: &mut [f32]) {
        for s in buf.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

// ============================================================================
// PitchSyncResidualShaper — Envelope-Tracked, Pitch-Sync 24 dB/oct Residual
// ============================================================================

/// Parameters controlling [`PitchSyncResidualShaper`].
#[derive(Debug, Clone, Copy)]
pub struct ResidualShaperParams {
    /// Sustain residual floor in dB relative to fundamental RMS (clamped `<= -35.0 dB`).
    pub sustain_floor_db: f32,
    /// Transient burst linear depth driven by `transient_env`.
    pub transient_gain: f32,
    /// Pitch-tracking harmonic ceiling multiplier (`cutoff <= min(k_max * f0, ceiling_hz)`).
    pub k_max: f32,
    /// Absolute sustain low-pass ceiling in Hz (prevents `> 6 kHz` hiss during sustain).
    pub ceiling_hz: f32,
    /// Pitch-synchronous AM depth `(1.0 + mod_depth * sin(phase))`.
    pub mod_depth: f32,
    /// Cascaded `Lp24` filter Q.
    pub q: f32,
}

impl Default for ResidualShaperParams {
    fn default() -> Self {
        Self {
            sustain_floor_db: -38.0,
            transient_gain: 0.08,
            k_max: 6.5,
            ceiling_hz: 3_600.0,
            mod_depth: 0.28,
            q: 0.78,
        }
    }
}

/// Envelope-tracked, pitch-synchronous 24 dB/oct residual noise shaper.
///
/// Replaces raw broadband white noise across SYMP acoustic engines, keeping sustain
/// noise floor `<= -35 dB` (`-35..-45 dB`) below harmonic fundamental RMS and peaking
/// only on authentic bow-capture, tonguing, hammer, or onset transient envelopes.
#[derive(Clone)]
pub struct PitchSyncResidualShaper {
    lp24: CytomicSvf,
    low_svf: CytomicSvf,
    pres_svf: CytomicSvf,
    dc_blocker: SrDcBlocker,
    fund_rms_env: f32,
}

impl PitchSyncResidualShaper {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.clamp(8_000.0, 192_000.0);
        Self {
            lp24: CytomicSvf::new(),
            low_svf: CytomicSvf::new(),
            pres_svf: CytomicSvf::new(),
            dc_blocker: SrDcBlocker::new(sr, 22.0),
            fund_rms_env: 0.0,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.clamp(8_000.0, 192_000.0);
        self.dc_blocker.set_sample_rate(sr, 22.0);
    }

    pub fn clear(&mut self) {
        self.lp24.clear();
        self.low_svf.clear();
        self.pres_svf.clear();
        self.dc_blocker.clear();
        self.fund_rms_env = 0.0;
    }

    /// Shape raw bipolar `white` noise (`[-1, 1]`) with pitch-tracked 24 dB/oct `Lp24`,
    /// pitch-synchronous AM `(1.0 + mod_depth * sin(phase_rad))`, and strict `<= -35 dB`
    /// envelope-tracked sustain gating.
    #[inline]
    pub fn process(
        &mut self,
        white: f32,
        f0_hz: f32,
        phase_rad: f32,
        fundamental_rms: f32,
        transient_env: f32,
        noise_depth: f32,
        params: &ResidualShaperParams,
        sr: f32,
    ) -> f32 {
        let sr = sr.clamp(8_000.0, 192_000.0);
        let w = if white.is_finite() {
            white.clamp(-2.0, 2.0)
        } else {
            0.0
        };
        let t_env = transient_env.clamp(0.0, 2.0);
        let depth = noise_depth.clamp(0.0, 1.5);

        let coeff = (-1.0 / (0.012 * sr)).exp();
        let f_abs = fundamental_rms.abs();
        self.fund_rms_env = coeff * self.fund_rms_env + (1.0 - coeff) * f_abs;
        let eff_fund = f_abs.max(self.fund_rms_env);

        let sustain_ceil = params.ceiling_hz.clamp(200.0, 4_800.0);
        let base_fc = (params.k_max.max(1.5) * f0_hz.max(20.0)).min(sustain_ceil);
        let fc = (base_fc * (1.0 + 0.50 * t_env.min(1.0))).clamp(120.0, sr * 0.42);

        let filtered = self.lp24.process(w, fc, params.q, SvfMode::Lp24, sr);
        let clean = self.dc_blocker.process(filtered);

        // Sample-rate & bandwidth invariant RMS normalization (~1.0 RMS for uniform white noise).
        let bw_norm = (1.21 * (sr / fc.max(80.0)).sqrt()).clamp(1.0, 12.0);
        let unit_res = clean * bw_norm;

        // Enforce strict <= -35 dB sustain floor relative to fundamental RMS.
        let sustain_cap_lin = 10.0_f32.powf(params.sustain_floor_db.clamp(-60.0, -35.0) * 0.05);
        let sustain_g = eff_fund * sustain_cap_lin * depth.min(1.0);
        let trans_g = t_env * params.transient_gain * depth;

        let mod_d = params.mod_depth.clamp(0.0, 0.75);
        let am = (1.0 + mod_d * phase_rad.sin()) / (1.0 + 0.25 * mod_d * mod_d);

        unit_res * (sustain_g + trans_g) * am
    }

    /// Multi-band weighted variant for `SympDdspEngine` driven by `mlp_out[12..16]` and `Noise Tone`.
    ///
    /// Keeps sustain energy strictly below `params.ceiling_hz` (never generating 6.8 kHz sustain hiss)
    /// while shaping low/mid/presence tilt within the pitch-tracked passband.
    #[inline]
    pub fn process_ddsp_bands(
        &mut self,
        white: f32,
        f0_hz: f32,
        phase_rad: f32,
        fundamental_rms: f32,
        transient_env: f32,
        mlp_noise_bands: [f32; 4],
        noise_tone: f32,
        noise_residual_param: f32,
        params: &ResidualShaperParams,
        sr: f32,
    ) -> f32 {
        let sr = sr.clamp(8_000.0, 192_000.0);
        let w = if white.is_finite() {
            white.clamp(-2.0, 2.0)
        } else {
            0.0
        };
        let t_env = transient_env.clamp(0.0, 2.0);
        let tone = noise_tone.clamp(0.0, 1.0);
        let depth = noise_residual_param.clamp(0.0, 1.0);

        let coeff = (-1.0 / (0.012 * sr)).exp();
        let f_abs = fundamental_rms.abs();
        self.fund_rms_env = coeff * self.fund_rms_env + (1.0 - coeff) * f_abs;
        let eff_fund = f_abs.max(self.fund_rms_env);

        // Noise Tone scales pitch-tracked cutoff `(0.55 + 0.90 * noise_tone)` while strictly capped
        // below the sustain hiss ceiling during sustain.
        let sustain_ceil = params.ceiling_hz.clamp(200.0, 4_600.0);
        let tracked = (params.k_max.max(1.5) * f0_hz.max(20.0)).min(sustain_ceil);
        let tone_scaled = tracked * (0.55 + 0.90 * tone);
        let sustain_fc = tone_scaled.min(sustain_ceil);
        let fc = (sustain_fc * (1.0 + 0.55 * t_env.min(1.0))).clamp(120.0, sr * 0.42);

        let lp_sig = self.lp24.process(w, fc, params.q, SvfMode::Lp24, sr);

        // Within the Lp24 passband, sculpt Low / Mid / Presence balance using mlp_out[12..16].
        let low_fc = (f0_hz * 1.6).clamp(120.0, fc * 0.65);
        let pres_fc = (fc * 0.68).clamp(320.0, sustain_ceil * 0.85);
        let low_band = self.low_svf.process(lp_sig, low_fc, 0.9, SvfMode::Lp12, sr);
        let pres_band = self.pres_svf.process(lp_sig, pres_fc, 1.1, SvfMode::Bp12, sr);

        let w_low = mlp_noise_bands[0].clamp(0.0, 1.5) * (1.15 - 0.45 * tone);
        let w_mid = mlp_noise_bands[1].clamp(0.0, 1.5);
        // Upper presence & air weights peak on transients and stay muted in sustain.
        let w_pres = (mlp_noise_bands[2].clamp(0.0, 1.5) * (0.45 + 0.70 * tone))
            + mlp_noise_bands[3].clamp(0.0, 1.5) * 0.85 * t_env.min(1.0);

        let norm_w = (w_low + w_mid + w_pres).max(0.25);
        let sculpted = (low_band * w_low + lp_sig * w_mid + pres_band * w_pres) / norm_w;
        let clean = self.dc_blocker.process(sculpted);

        let bw_norm = (1.21 * (sr / fc.max(80.0)).sqrt()).clamp(1.0, 12.0);
        let unit_res = clean * bw_norm;

        let sustain_cap_lin = 10.0_f32.powf(params.sustain_floor_db.clamp(-60.0, -35.0) * 0.05);
        let sustain_g = eff_fund * sustain_cap_lin * depth;
        let trans_g = t_env * params.transient_gain * (0.25 + 0.75 * depth);

        let mod_d = params.mod_depth.clamp(0.0, 0.75);
        let am = (1.0 + mod_d * phase_rad.sin()) / (1.0 + 0.25 * mod_d * mod_d);

        unit_res * (sustain_g + trans_g) * am
    }
}

// ============================================================================
// Calibrated Static Acoustic Profiles & 48 kHz Body IR Tables
// ============================================================================

/// Complete calibrated acoustic target profile shared across DDSP & V3 physical engines.
#[derive(Debug, Clone, Copy)]
pub struct AcousticTargetProfile {
    pub body_ir_48k: &'static [f32],
    pub attack_pitch_cents: [f32; DDSP_ATTACK_KNOTS],
    pub attack_noise_burst: [f32; DDSP_ATTACK_KNOTS],
    pub attack_subharmonic: [f32; DDSP_ATTACK_KNOTS],
    pub tilt_pp_to_ff: [f32; DDSP_TILT_BANDS],
    pub residual_lowpass_hz: f32,
    pub residual_k_max: f32,
    pub residual_sustain_db: f32,
    pub residual_mod_depth: f32,
    pub residual_transient_gain: f32,
    pub residual_bands: [f32; DDSP_RESIDUAL_BANDS],
}

pub const VIOLIN_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    0.352338, 0.487147, 0.215797, 0.029023, -0.180944, -0.316524, -0.332174, -0.364831,
    -0.280042, -0.122336, -0.046762, 0.045719, 0.126083, 0.112988, 0.106845, 0.104199,
    0.054644, 0.031457, 0.023102, 0.002175, 0.020748, 0.043500, 0.033233, 0.031244,
    0.013459, -0.024005, -0.031916, -0.048288, -0.088276, -0.092293, -0.081148, -0.073918,
    -0.032479, 0.010037, 0.022923, 0.040319, 0.049025, 0.040655, 0.046667, 0.043960,
    0.022926, 0.020524, 0.014158, -0.011448, -0.017490, -0.012928, -0.012501, 0.005779,
    0.017583, 0.005300, 0.000721, -0.004138, -0.021912, -0.023497, -0.014520, -0.009068,
    0.008042, 0.020796, 0.016581, 0.018958, 0.019618, 0.008386, 0.006890, 0.005881,
    -0.006422, -0.008451, -0.005834, -0.008205, 0.002636, 0.015349, 0.013143, 0.012229,
    0.008394, -0.007310, -0.016414, -0.020938, -0.028463, -0.022982, -0.010377, -0.001212,
    0.016176, 0.030044, 0.025476, 0.018822, 0.011180, -0.003625, -0.010771, -0.013387,
    -0.020224, -0.017674, -0.009737, -0.007164, 0.000458, 0.007962, 0.005425, 0.005355,
    0.005238, -0.002536, -0.003863, -0.000802, -0.003660, -0.000999, 0.005077, 0.003733,
    0.004596, 0.006498, 0.000778, -0.001913, -0.001822, -0.006621, -0.006162, -0.002169,
    -0.004501, -0.003977, -0.000807, -0.002834, -0.000323, 0.006088, 0.006181, 0.006930,
    0.007877, 0.001622, -0.002293, -0.002775, -0.007356, -0.007437, -0.002584, -0.001527,
    0.002031, 0.006955, 0.004310, 0.002173, 0.002594, -0.001648, -0.003329, -0.001251,
    -0.003126, -0.002540, 0.000915, -0.000732, -0.000742, 0.002049, -0.000575, -0.002281,
    -0.000938, -0.003643, -0.004113, -0.000455, -0.000474, 0.001006, 0.005295, 0.004340,
    0.003398, 0.005138, 0.002425, -0.000008, 0.000349, -0.002765, -0.004289, -0.002093,
    -0.003146, -0.002938, 0.000481, 0.000135, 0.000623, 0.004128, 0.003254, 0.002404,
    0.004714, 0.003481, 0.002678, 0.005122, 0.003579, 0.001304, 0.001614, -0.001295,
    -0.003541, -0.002104, -0.003685, -0.004949, -0.002533, -0.002927, -0.003124, 0.000321,
    0.000577, -0.000086, 0.002302, 0.001966, 0.000871, 0.002584, 0.001770, 0.000663,
    0.002499, 0.001646, 0.000380, 0.002253, 0.001474, 0.000052, 0.001842, 0.000903,
    -0.001602, -0.001305, -0.002753, -0.004651, -0.003293, -0.003328, -0.003602, -0.000904,
    -0.000339, -0.000669, 0.001842, 0.002242, 0.001314, 0.002813, 0.002169, 0.000485,
    0.001993, 0.002102, 0.000740, 0.001584, 0.000846, -0.000972, -0.000468, -0.001491,
    -0.003220, -0.002090, -0.002265, -0.003107, -0.000823, 0.000180, -0.000380, 0.001210,
    0.001375, 0.000327, 0.001762, 0.001931, 0.000651, 0.001571, 0.001298, -0.000209,
    0.000571, 0.000256, -0.001125, 0.000004, 0.000013, -0.001363, -0.000363, -0.000350,
    -0.001767, -0.000745, -0.000353, -0.001250, 0.000075, 0.000617, -0.000241, 0.001012,
    0.001395, 0.000281, 0.001211, 0.001223, -0.000333, 0.000380, 0.000539, -0.000884,
    -0.000169, 0.000138, -0.001095, -0.000280, 0.000132, -0.001125, -0.000583, -0.000376,
    -0.001527, -0.000551, 0.000296, -0.000272, 0.000991, 0.001664, 0.000380, 0.000904,
    0.001341, -0.000017, 0.000234, 0.000606, -0.000493, -0.000066, 0.000280, -0.000843,
    -0.000384, 0.000016, -0.001053, -0.000410, 0.000314, -0.000564, 0.000047, 0.000721,
    -0.000299, 0.000049, 0.000611, -0.000350, -0.000004, 0.000579, -0.000248, 0.000213,
    0.000768, -0.000236, 0.000014, 0.000510, -0.000431, -0.000110, 0.000392, -0.000694,
    -0.000544, 0.000068, -0.000730, -0.000369, 0.000420, -0.000213, 0.000161, 0.000843,
    0.000040, 0.000216, 0.000762, -0.000116, -0.000016, 0.000478, -0.000485, -0.000475,
    0.000108, -0.000612, -0.000378, 0.000422, -0.000198, -0.000097, 0.000531, -0.000134,
    -0.000064, 0.000564, -0.000022, 0.000110, 0.000706, 0.000020, 0.000031, 0.000572,
    -0.000148, -0.000182, 0.000403, -0.000209, -0.000236, 0.000307, -0.000314, -0.000345,
    0.000250, -0.000223, -0.000136, 0.000478, -0.000039, -0.000031, 0.000467, -0.000190,
    -0.000238, 0.000396, -0.000106, -0.000124, 0.000579, 0.000202, 0.000078, 0.000464,
    -0.000158, -0.000361, 0.000028, -0.000530, -0.000579, 0.000060, -0.000279, -0.000239,
    0.000409, 0.000024, -0.000081, 0.000403, -0.000125, -0.000348, 0.000160, -0.000170,
    -0.000246, 0.000262, -0.000108, -0.000197, 0.000292, -0.000114, -0.000219, 0.000308,
    -0.000104, -0.000291, 0.000222, -0.000119, -0.000321, 0.000129, -0.000189, -0.000308,
    0.000230, -0.000015, -0.000143, 0.000318, 0.000005, -0.000153, 0.000307, -0.000007,
    -0.000205, 0.000253, -0.000005, -0.000178, 0.000271, 0.000022, -0.000166, 0.000249,
    -0.000006, -0.000204, 0.000183, -0.000065, -0.000240, 0.000164, -0.000072, -0.000234,
    0.000204, 0.000009, -0.000170, 0.000223, 0.000010, -0.000188, 0.000183, -0.000009,
    -0.000180, 0.000203, 0.000026, -0.000140, 0.000215, 0.000002, -0.000202, 0.000140,
    -0.000055, -0.000234, 0.000127, -0.000033, -0.000190, 0.000187, 0.000045, -0.000124,
    0.000207, 0.000030, -0.000165, 0.000146, -0.000027, -0.000200, 0.000132, -0.000015,
    -0.000170, 0.000180, 0.000045, -0.000123, 0.000193, 0.000034, -0.000156, 0.000155,
    0.000015, -0.000156, 0.000154, 0.000018, -0.000151, 0.000160, 0.000028, -0.000141,
    0.000166, 0.000038, -0.000135, 0.000165, 0.000034, -0.000144, 0.000152, 0.000031,
    -0.000142, 0.000156, 0.000037, -0.000136, 0.000144, 0.000029, -0.000139, 0.000116,
    0.000014, -0.000129, 0.000101, 0.000018, -0.000103, 0.000091, 0.000024, -0.000073,
    0.000077, 0.000023, -0.000057, 0.000045, 0.000006, -0.000044, 0.000024, 0.000004,
    -0.000023, 0.000013, 0.000002, -0.000009, 0.000004, 0.000000, -0.000002, -0.000000,
];

pub const VIOLA_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    5.4854817e-01, 6.1749280e-01, 3.4034489e-01, 1.5362301e-01, 6.5550897e-02, 4.4940579e-02, 3.0235881e-02, 1.1316359e-02,
    -2.0982325e-02, -5.4606772e-02, -8.7160448e-02, -1.0915697e-01, -1.2074461e-01, -1.1859424e-01, -1.0689444e-01, -8.7116769e-02,
    -6.5479015e-02, -4.4578383e-02, -2.8967525e-02, -1.8819944e-02, -1.5010389e-02, -1.4806346e-02, -1.6770229e-02, -1.7692114e-02,
    -1.6783775e-02, -1.2841163e-02, -7.2599596e-03, -9.8802271e-04, 3.4381017e-03, 4.8426013e-03, 1.6746717e-03, -5.6663196e-03,
    -1.6774636e-02, -2.9666875e-02, -4.2885237e-02, -5.4312707e-02, -6.3034457e-02, -6.8083434e-02, -6.9797330e-02, -6.8370420e-02,
    -6.4831576e-02, -5.9629578e-02, -5.3560018e-02, -4.6640185e-02, -3.9164886e-02, -3.0876120e-02, -2.2045880e-02, -1.2727091e-02,
    -3.6545103e-03, 4.6036513e-03, 1.0992055e-02, 1.4887698e-02, 1.5556420e-02, 1.2972220e-02, 7.2039878e-03, -9.7932896e-04,
    -1.0835098e-02, -2.1202481e-02, -3.1233298e-02, -3.9961859e-02, -4.6915613e-02, -5.1612429e-02, -5.4034283e-02, -5.4087483e-02,
    -5.2020852e-02, -4.7934058e-02, -4.2212134e-02, -3.5108922e-02, -2.7184881e-02, -1.8911685e-02, -1.1048220e-02, -4.2059130e-03,
    8.6320413e-04, 3.7285895e-03, 4.0251676e-03, 1.8634247e-03, -2.4826694e-03, -8.2847913e-03, -1.4762169e-02, -2.0895637e-02,
    -2.5865011e-02, -2.8881705e-02, -2.9567834e-02, -2.7722836e-02, -2.3590519e-02, -1.7541957e-02, -1.0252781e-02, -2.3524776e-03,
    5.4205526e-03, 1.2537441e-02, 1.8491914e-02, 2.3055448e-02, 2.6049485e-02, 2.7549531e-02, 2.7639794e-02, 2.6594604e-02,
    2.4639226e-02, 2.2125859e-02, 1.9308343e-02, 1.6515249e-02, 1.3937318e-02, 1.1798413e-02, 1.0158594e-02, 9.0898937e-03,
    8.5024127e-03, 8.3314005e-03, 8.3873222e-03, 8.5494312e-03, 8.6277223e-03, 8.5471092e-03, 8.2035863e-03, 7.6248331e-03,
    6.8118949e-03, 5.8760742e-03, 4.8731413e-03, 3.9298051e-03, 3.0855728e-03, 2.4231809e-03, 1.9276216e-03, 1.6244893e-03,
    1.4535212e-03, 1.4080252e-03, 1.4134593e-03, 1.4594305e-03, 1.4771141e-03, 1.4619392e-03, 1.3513948e-03, 1.1429984e-03,
    7.7756740e-04, 2.5689857e-04, -4.6581341e-04, -1.3694944e-03, -2.4713880e-03, -3.7165766e-03, -5.0857312e-03, -6.4936460e-03,
    -7.8992624e-03, -9.2108658e-03, -1.0394068e-02, -1.1377986e-02, -1.2156050e-02, -1.2689339e-02, -1.2999028e-02, -1.3068048e-02,
    -1.2928731e-02, -1.2567368e-02, -1.2011939e-02, -1.1243252e-02, -1.0284844e-02, -9.1204643e-03, -7.7841650e-03, -6.2805375e-03,
    -4.6709472e-03, -2.9925177e-03, -1.3375739e-03, 2.3038181e-04, 1.6040687e-03, 2.7182218e-03, 3.4812531e-03, 3.8595755e-03,
    3.8097283e-03, 3.3575600e-03, 2.5273393e-03, 1.4131106e-03, 1.0290535e-04, -1.2583050e-03, -2.5486498e-03, -3.6126168e-03,
    -4.3419408e-03, -4.6204781e-03, -4.4008441e-03, -3.6456578e-03, -2.3954230e-03, -7.0278720e-04, 1.3098350e-03, 3.5225866e-03,
    5.7683210e-03, 7.9074625e-03, 9.7806813e-03, 1.1280723e-02, 1.2302269e-02, 1.2806458e-02, 1.2765003e-02, 1.2216224e-02,
    1.1203790e-02, 9.8261212e-03, 8.1725449e-03, 6.3694786e-03, 4.5174300e-03, 2.7371748e-03, 1.1101732e-03, -2.7333124e-04,
    -1.3693805e-03, -2.1298195e-03, -2.5530584e-03, -2.6318122e-03, -2.4005525e-03, -1.8825995e-03, -1.1355395e-03, -1.9886725e-04,
    8.6146777e-04, 2.0039236e-03, 3.1668947e-03, 4.3175731e-03, 5.4072254e-03, 6.4179949e-03, 7.3179878e-03, 8.1062493e-03,
    8.7679015e-03, 9.3175934e-03, 9.7549119e-03, 1.0106527e-02, 1.0382002e-02, 1.0614785e-02, 1.0818515e-02, 1.1027027e-02,
    1.1251349e-02, 1.1519005e-02, 1.1831997e-02, 1.2205814e-02, 1.2628775e-02, 1.3101131e-02, 1.3596091e-02, 1.4099296e-02,
    1.4571643e-02, 1.4989153e-02, 1.5307417e-02, 1.5501545e-02, 1.5531713e-02, 1.5382552e-02, 1.5028999e-02, 1.4474279e-02,
    1.3715190e-02, 1.2777935e-02, 1.1682219e-02, 1.0474613e-02, 9.1914396e-03, 7.8900183e-03, 6.6110224e-03, 5.4086162e-03,
    4.3134801e-03, 3.3631637e-03, 2.5670304e-03, 1.9379259e-03, 1.4598125e-03, 1.1211571e-03, 8.8519367e-04, 7.2455991e-04,
    5.9330973e-04, 4.6165836e-04, 2.8841942e-04, 5.4536644e-05, -2.6528035e-04, -6.7119858e-04, -1.1680784e-03, -1.7365342e-03,
    -2.3640761e-03, -3.0180811e-03, -3.6774850e-03, -4.3066758e-03, -4.8866892e-03, -5.3889892e-03, -5.8052875e-03, -6.1205250e-03,
    -6.3409137e-03, -6.4659836e-03, -6.5150004e-03, -6.4984429e-03, -6.4433490e-03, -6.3648532e-03, -6.2911291e-03, -6.2355881e-03,
    -6.2219311e-03, -6.2573633e-03, -6.3579673e-03, -6.5229712e-03, -6.7603611e-03, -7.0619983e-03, -7.4292140e-03, -7.8484761e-03,
    -8.3166917e-03, -8.8171715e-03, -9.3444626e-03, -9.8804879e-03, -1.0418869e-02, -1.0941251e-02, -1.1441180e-02, -1.1900699e-02,
    -1.2313893e-02, -1.2663835e-02, -1.2945876e-02, -1.3144973e-02, -1.3258730e-02, -1.3275065e-02, -1.3194932e-02, -1.3010234e-02,
    -1.2726133e-02, -1.2339098e-02, -1.1858738e-02, -1.1285920e-02, -1.0634115e-02, -9.9076120e-03, -9.1224298e-03, -8.2847134e-03,
    -7.4113363e-03, -6.5085912e-03, -5.5926055e-03, -4.6684240e-03, -3.7503170e-03, -2.8412924e-03, -1.9533068e-03, -1.0871739e-03,
    -2.5262648e-04, 5.5145854e-04, 1.3172219e-03, 2.0473607e-03, 2.7355685e-03, 3.3858756e-03, 3.9933683e-03, 4.5633121e-03,
    5.0920992e-03, 5.5860998e-03, 6.0427704e-03, 6.4691852e-03, 6.8632701e-03, 7.2320177e-03, 7.5728775e-03, 7.8917267e-03,
    8.1845101e-03, 8.4550856e-03, 8.6972293e-03, 8.9124673e-03, 9.0925218e-03, 9.2371757e-03, 9.3371493e-03, 9.3919414e-03,
    9.3930277e-03, 9.3415361e-03, 9.2315902e-03, 9.0676429e-03, 8.8477914e-03, 8.5806305e-03, 8.2684377e-03, 7.9235068e-03,
    7.5512157e-03, 7.1659188e-03, 6.7740223e-03, 6.3896050e-03, 6.0176881e-03, 5.6697838e-03, 5.3475396e-03, 5.0583709e-03,
    4.7995876e-03, 4.5741734e-03, 4.3753964e-03, 4.2026898e-03, 4.0466490e-03, 3.9048871e-03, 3.7672629e-03, 3.6315536e-03,
    3.4887579e-03, 3.3384535e-03, 3.1740668e-03, 2.9978483e-03, 2.8060750e-03, 2.6036532e-03, 2.3892912e-03, 2.1698011e-03,
    1.9453273e-03, 1.7234473e-03, 1.5045537e-03, 1.2958488e-03, 1.0969568e-03, 9.1387596e-04, 7.4485846e-04, 5.9434137e-04,
    4.5909000e-04, 3.4209059e-04, 2.3892199e-04, 1.5156986e-04, 7.4976857e-05, 1.0732243e-05, -4.6247354e-05, -9.4191384e-05,
    -1.3769977e-04, -1.7440303e-04, -2.0811175e-04, -2.3567153e-04, -2.6004304e-04, -2.7734704e-04, -2.8986907e-04, -2.9328010e-04,
    -2.8955112e-04, -2.7432675e-04, -2.4972756e-04, -2.1184766e-04, -1.6341710e-04, -1.0139077e-04, -2.9442439e-05, 5.4385034e-05,
    1.4537591e-04, 2.4444865e-04, 3.4604852e-04, 4.5041103e-04, 5.5163465e-04, 6.4987621e-04, 7.3956508e-04, 8.2148655e-04,
    8.9108466e-04, 9.5038233e-04, 9.9632111e-04, 1.0324767e-03, 1.0574024e-03, 1.0761238e-03, 1.0884839e-03, 1.1004356e-03,
    1.1124188e-03, 1.1304996e-03, 1.1548351e-03, 1.1907234e-03, 1.2372191e-03, 1.2981531e-03, 1.3709462e-03, 1.4576372e-03,
    1.5539113e-03, 1.6601399e-03, 1.7706074e-03, 1.8845336e-03, 1.9954550e-03, 2.1021798e-03, 2.1982674e-03, 2.2828638e-03,
    2.3502299e-03, 2.4004170e-03, 2.4288145e-03, 2.4366519e-03, 2.4205596e-03, 2.3829079e-03, 2.3213999e-03, 2.2392746e-03,
    2.1349628e-03, 2.0121890e-03, 1.8697211e-03, 1.7114018e-03, 1.5360138e-03, 1.3472589e-03, 1.1437479e-03, 9.2893149e-04,
    7.0121012e-04, 4.6381089e-04, 2.1500513e-04, -4.2081798e-05, -3.0915990e-04, -5.8304413e-04, -8.6526420e-04, -1.1524228e-03,
    -1.4457350e-03, -1.7414801e-03, -2.0404758e-03, -2.3386251e-03, -2.6363278e-03, -2.9291221e-03, -3.2170342e-03, -3.4953128e-03,
    -3.7637169e-03, -4.0130429e-03, -4.2376456e-03, -4.4313751e-03, -4.5930247e-03, -4.7174472e-03, -4.8045549e-03, -4.8506144e-03,
    -4.8569679e-03, -4.8215597e-03, -4.7472970e-03, -4.6338624e-03, -4.4856491e-03, -4.3039179e-03, -4.0942586e-03, -3.8591549e-03,
    -3.6049405e-03, -3.3348351e-03, -3.0553766e-03, -2.7699849e-03, -2.4848611e-03, -2.2031245e-03, -1.9301734e-03, -1.6684258e-03,
    -1.4221398e-03, -1.1927721e-03, -9.8325925e-04, -7.9399238e-04, -6.2656425e-04, -4.8034575e-04, -3.5570779e-04, -2.5117209e-04,
    -1.6612303e-04, -9.8493622e-05, -4.6987967e-05, -9.2536957e-06, 1.6357861e-05, 3.2188355e-05, 3.9939511e-05, 4.1698184e-05,
    3.8986029e-05, 3.3472769e-05, 2.6353535e-05, 1.8808970e-05, 1.1646324e-05, 5.5639087e-06, 9.8607698e-07, -1.8101012e-06,
];

pub const CELLO_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    0.363964, 0.625292, 0.279386, 0.019238, 0.087317, 0.043179, -0.078040, -0.078409,
    -0.102775, -0.175344, -0.179089, -0.184602, -0.227110, -0.216336, -0.187354, -0.178765,
    -0.130550, -0.071417, -0.052125, -0.023084, 0.018209, 0.030639, 0.038779, 0.063096,
    0.090137, 0.111297, 0.100995, 0.062479, 0.036628, 0.019745, -0.000240, -0.006510,
    -0.017026, -0.038380, -0.036986, -0.029340, -0.040364, -0.038536, -0.023439, -0.017699,
    -0.002554, 0.017385, 0.016561, 0.013631, 0.017229, 0.012381, 0.009312, 0.009736,
    0.006605, 0.015992, 0.028056, 0.019840, 0.010208, 0.011675, 0.013467, 0.018449,
    0.015829, -0.003738, -0.013400, -0.008322, -0.008503, -0.008856, -0.014753, -0.033596,
    -0.036189, -0.023213, -0.024561, -0.023815, -0.009553, -0.004800, -0.002222, 0.006121,
    0.003447, 0.003367, 0.015066, 0.015512, 0.011845, 0.016039, 0.008509, -0.003877,
    -0.005273, -0.011969, -0.021113, -0.017677, -0.013807, -0.008975, 0.002665, 0.003127,
    -0.003301, 0.000884, 0.005556, 0.011124, 0.024396, 0.026439, 0.017982, 0.017023,
    0.013758, 0.006393, 0.006521, 0.001594, -0.009620, -0.011522, -0.014421, -0.022315,
    -0.020250, -0.016617, -0.018268, -0.012635, -0.004893, -0.001156, 0.006862, 0.012820,
    0.013896, 0.020830, 0.025890, 0.023364, 0.023945, 0.022635, 0.015583, 0.014411,
    0.013928, 0.008188, 0.007536, 0.007253, 0.000979, -0.000923, -0.001984, -0.008355,
    -0.009676, -0.009663, -0.016611, -0.019623, -0.018360, -0.021685, -0.022838, -0.020288,
    -0.020069, -0.017430, -0.012734, -0.010587, -0.006236, -0.001074, 0.001674, 0.007721,
    0.013323, 0.013742, 0.016261, 0.018159, 0.014584, 0.014416, 0.015579, 0.010855,
    0.008427, 0.007999, 0.001863, -0.002589, -0.003459, -0.007345, -0.008880, -0.007395,
    -0.009244, -0.008831, -0.005134, -0.004868, -0.004050, -0.001918, -0.003130, -0.001994,
    0.001727, 0.002024, 0.003719, 0.006430, 0.004661, 0.005199, 0.007580, 0.004414,
    0.003734, 0.007138, 0.004878, 0.003068, 0.005212, 0.002202, -0.000069, 0.003638,
    0.003066, 0.000692, 0.002725, 0.001447, -0.001024, 0.001750, 0.002205, -0.000258,
    0.000125, -0.000800, -0.002500, -0.001678, -0.003479, -0.005507, -0.003294, -0.003353,
    -0.004690, -0.002298, -0.002244, -0.003704, -0.001133, -0.000778, -0.002702, -0.000423,
    0.000491, -0.001302, 0.000790, 0.002163, 0.000410, 0.001921, 0.003280, 0.001041,
    0.000785, 0.001175, -0.000618, -0.000579, -0.000001, -0.001211, -0.000962, -0.000380,
    -0.001117, -0.000598, -0.000277, -0.000860, 0.000233, 0.000582, -0.000325, 0.000937,
    0.001384, -0.000132, 0.001082, 0.002851, 0.002350, 0.003303, 0.004687, 0.003927,
    0.004009, 0.004543, 0.003612, 0.003610, 0.003901, 0.002631, 0.001640, 0.000648,
    -0.001000, -0.001771, -0.003007, -0.004861, -0.005174, -0.005985, -0.007514, -0.006695,
    -0.006034, -0.006793, -0.005427, -0.003865, -0.003780, -0.001619, 0.000654, 0.000739,
    0.002656, 0.005147, 0.004762, 0.004905, 0.005738, 0.004269, 0.003075, 0.002825,
    0.001238, 0.000055, -0.000583, -0.002148, -0.002575, -0.002412, -0.003488, -0.003475,
    -0.002946, -0.003841, -0.003474, -0.002420, -0.003077, -0.002338, -0.000401, -0.000679,
    -0.000425, 0.001237, 0.000869, 0.000530, 0.001662, 0.001053, 0.000116, 0.000760,
    0.000326, -0.000504, -0.000085, -0.000652, -0.001765, -0.001640, -0.001808, -0.002157,
    -0.001516, -0.001054, -0.000630, 0.000291, 0.000685, 0.001276, 0.002342, 0.002372,
    0.002293, 0.002715, 0.002051, 0.001365, 0.001570, 0.000741, -0.000461, -0.000559,
    -0.001070, -0.001909, -0.001830, -0.001986, -0.002597, -0.002708, -0.002781, -0.002657,
    -0.001996, -0.001567, -0.001050, -0.000212, 0.000159, 0.000632, 0.001311, 0.001329,
    0.001679, 0.002453, 0.002212, 0.002017, 0.002372, 0.001693, 0.001005, 0.001136,
    0.000302, -0.000645, -0.000381, -0.000656, -0.001248, -0.000816, -0.000732, -0.000983,
    -0.000450, -0.000291, -0.000467, 0.000006, 0.000091, -0.000030, 0.000410, 0.000192,
    -0.000195, 0.000337, 0.000287, -0.000115, 0.000389, 0.000279, -0.000304, 0.000222,
    0.000266, -0.000453, -0.000066, 0.000185, -0.000428, -0.000147, 0.000178, -0.000329,
    -0.000142, 0.000144, -0.000336, -0.000211, 0.000043, -0.000433, -0.000326, 0.000070,
    -0.000219, -0.000192, 0.000036, -0.000182, 0.000016, 0.000247, -0.000110, 0.000026,
    0.000351, 0.000140, 0.000451, 0.000947, 0.000684, 0.000755, 0.001103, 0.000737,
    0.000615, 0.000847, 0.000455, 0.000263, 0.000473, 0.000078, -0.000246, -0.000060,
    -0.000230, -0.000423, -0.000301, -0.000413, -0.000385, -0.000093, -0.000121, -0.000030,
    0.000284, 0.000236, 0.000307, 0.000625, 0.000591, 0.000683, 0.000963, 0.000768,
    0.000697, 0.000959, 0.000750, 0.000559, 0.000739, 0.000529, 0.000301, 0.000456,
    0.000271, 0.000044, 0.000218, 0.000118, -0.000051, 0.000143, 0.000073, -0.000086,
    0.000096, 0.000040, -0.000101, 0.000095, 0.000058, -0.000067, 0.000145, 0.000117,
    0.000012, 0.000303, 0.000332, 0.000173, 0.000399, 0.000412, 0.000196, 0.000366,
    0.000377, 0.000145, 0.000314, 0.000385, 0.000161, 0.000289, 0.000372, 0.000151,
    0.000240, 0.000333, 0.000128, 0.000188, 0.000267, 0.000065, 0.000101, 0.000174,
    -0.000023, -0.000000, 0.000079, -0.000096, -0.000066, 0.000025, -0.000127, -0.000071,
    0.000061, -0.000061, -0.000002, 0.000140, 0.000035, 0.000092, 0.000232, 0.000134,
    0.000169, 0.000287, 0.000181, 0.000173, 0.000247, 0.000142, 0.000109, 0.000150,
    0.000060, 0.000027, 0.000061, 0.000008, -0.000010, 0.000013, -0.000018, -0.000022,
    -0.000002, -0.000013, -0.000010, 0.000002, 0.000000, 0.000002, 0.000004, 0.000003,
];

pub const CONTRABASS_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    3.9749631e-01, 5.8651219e-01, 4.9041336e-01, 3.3324432e-01, 1.8800683e-01, 9.6276512e-02, 4.7464277e-02, 3.2701500e-02,
    3.2752807e-02, 4.0024760e-02, 4.5514858e-02, 4.8685865e-02, 4.7104761e-02, 4.2828511e-02, 3.5337129e-02, 2.6664924e-02,
    1.6517528e-02, 6.4406552e-03, -3.8539183e-03, -1.3170034e-02, -2.1778545e-02, -2.8756232e-02, -3.4420214e-02, -3.8136635e-02,
    -4.0346708e-02, -4.0713327e-02, -3.9820597e-02, -3.7576923e-02, -3.4657300e-02, -3.1113030e-02, -2.7614198e-02, -2.4233656e-02,
    -2.1535445e-02, -1.9509709e-02, -1.8541854e-02, -1.8478999e-02, -1.9504489e-02, -2.1317497e-02, -2.3928617e-02, -2.6934074e-02,
    -3.0241208e-02, -3.3419023e-02, -3.6358018e-02, -3.8680410e-02, -4.0337153e-02, -4.1064287e-02, -4.0920592e-02, -3.9780728e-02,
    -3.7818864e-02, -3.5033623e-02, -3.1685134e-02, -2.7850372e-02, -2.3822369e-02, -1.9696647e-02, -1.5741259e-02, -1.2015410e-02,
    -8.7175158e-03, -5.8360334e-03, -3.4802691e-03, -1.5615465e-03, -1.0873263e-04, 1.0240560e-03, 1.8575302e-03, 2.5580573e-03,
    3.1549561e-03, 3.7951376e-03, 4.4793195e-03, 5.3048688e-03, 6.2216895e-03, 7.2659970e-03, 8.3351076e-03, 9.4129736e-03,
    1.0361575e-02, 1.1137457e-02, 1.1596406e-02, 1.1699366e-02, 1.1326870e-02, 1.0472723e-02, 9.0652554e-03, 7.1479414e-03,
    4.7057244e-03, 1.8328963e-03, -1.4358699e-03, -4.9688826e-03, -8.7009320e-03, -1.2485612e-02, -1.6251987e-02, -1.9863415e-02,
    -2.3266054e-02, -2.6352153e-02, -2.9099661e-02, -3.1438813e-02, -3.3382987e-02, -3.4898389e-02, -3.6027166e-02, -3.6760817e-02,
    -3.7157124e-02, -3.7218326e-02, -3.7003550e-02, -3.6512709e-02, -3.5795794e-02, -3.4842988e-02, -3.3691533e-02, -3.2321891e-02,
    -3.0762179e-02, -2.8989568e-02, -2.7031713e-02, -2.4872190e-02, -2.2548074e-02, -2.0058191e-02, -1.7456096e-02, -1.4760200e-02,
    -1.2041835e-02, -9.3368307e-03, -6.7288924e-03, -4.2627978e-03, -2.0238184e-03, -5.3155119e-05, 1.5755528e-03, 2.8377430e-03,
    3.6832618e-03, 4.1141211e-03, 4.1108522e-03, 3.7061399e-03, 2.9118183e-03, 1.7884853e-03, 3.7325049e-04, -1.2541254e-03,
    -3.0422258e-03, -4.9044767e-03, -6.7881835e-03, -8.6127620e-03, -1.0336152e-02, -1.1894031e-02, -1.3263177e-02, -1.4401233e-02,
    -1.5306934e-02, -1.5960366e-02, -1.6380331e-02, -1.6565355e-02, -1.6548711e-02, -1.6340630e-02, -1.5981594e-02, -1.5486215e-02,
    -1.4895352e-02, -1.4221985e-02, -1.3502517e-02, -1.2744763e-02, -1.1978541e-02, -1.1205665e-02, -1.0449727e-02, -9.7078040e-03,
    -8.9991978e-03, -8.3184988e-03, -7.6830383e-03, -7.0869902e-03, -6.5473649e-03, -6.0589561e-03, -5.6388464e-03, -5.2821557e-03,
    -5.0051740e-03, -4.8019996e-03, -4.6865128e-03, -4.6500629e-03, -4.7025241e-03, -4.8311806e-03, -5.0410587e-03, -5.3150877e-03,
    -5.6538007e-03, -6.0367379e-03, -6.4614967e-03, -6.9062396e-03, -7.3679804e-03, -7.8259954e-03, -8.2791924e-03, -8.7102159e-03,
    -9.1217665e-03, -9.5012411e-03, -9.8559402e-03, -1.0178171e-02, -1.0479375e-02, -1.0755718e-02, -1.1021257e-02, -1.1274120e-02,
    -1.1528880e-02, -1.1783459e-02, -1.2050888e-02, -1.2327054e-02, -1.2621984e-02, -1.2928496e-02, -1.3253079e-02, -1.3585429e-02,
    -1.3928923e-02, -1.4270965e-02, -1.4612969e-02, -1.4941398e-02, -1.5257165e-02, -1.5547221e-02, -1.5813293e-02, -1.6043912e-02,
    -1.6242445e-02, -1.6399507e-02, -1.6520288e-02, -1.6597361e-02, -1.6637360e-02, -1.6634230e-02, -1.6595344e-02, -1.6515268e-02,
    -1.6401414e-02, -1.6248370e-02, -1.6063169e-02, -1.5840209e-02, -1.5586170e-02, -1.5295507e-02, -1.4975001e-02, -1.4619778e-02,
    -1.4237440e-02, -1.3824521e-02, -1.3390156e-02, -1.2932881e-02, -1.2463778e-02, -1.1983574e-02, -1.1505230e-02, -1.1031305e-02,
    -1.0576014e-02, -1.0142858e-02, -9.7462043e-03, -9.3892336e-03, -9.0851097e-03, -8.8353080e-03, -8.6504576e-03, -8.5291114e-03,
    -8.4783331e-03, -8.4929500e-03, -8.5759335e-03, -8.7181469e-03, -8.9185351e-03, -9.1643508e-03, -9.4511390e-03, -9.7633989e-03,
    -1.0094328e-02, -1.0426864e-02, -1.0753140e-02, -1.1055854e-02, -1.1327393e-02, -1.1551468e-02, -1.1721896e-02, -1.1824455e-02,
    -1.1855305e-02, -1.1803059e-02, -1.1666827e-02, -1.1438502e-02, -1.1120452e-02, -1.0708002e-02, -1.0206797e-02, -9.6154934e-03,
    -8.9427970e-03, -8.1903745e-03, -7.3695809e-03, -6.4845889e-03, -5.5488231e-03, -4.5683071e-03, -3.5578190e-03, -2.5244598e-03,
    -1.4835477e-03, -4.4241598e-04, 5.8393251e-04, 1.5887846e-03, 2.5582763e-03, 3.4870929e-03, 4.3632158e-03, 5.1833471e-03,
    5.9378196e-03, 6.6257360e-03, 7.2400248e-03, 7.7822915e-03, 8.2480158e-03, 8.6411234e-03, 8.9593308e-03, 9.2084581e-03,
    9.3879365e-03, 9.5048917e-03, 9.5598361e-03, 9.5605536e-03, 9.5080002e-03, 9.4100198e-03, 9.2674712e-03, 9.0877976e-03,
    8.8713896e-03, 8.6250209e-03, 8.3484468e-03, 8.0477080e-03, 7.7219530e-03, 7.3766041e-03, 7.0103856e-03, 6.6283383e-03,
    6.2290335e-03, 5.8174208e-03, 5.3922081e-03, 4.9585303e-03, 4.5154779e-03, 4.0685806e-03, 3.6174729e-03, 3.1681905e-03,
    2.7209679e-03, 2.2823513e-03, 1.8531280e-03, 1.4402622e-03, 1.0449589e-03, 6.7443176e-04, 3.3010375e-04, 1.9216882e-05,
    -2.5682762e-04, -4.9101062e-04, -6.8221342e-04, -8.2390340e-04, -9.1551047e-04, -9.5125122e-04, -9.3136324e-04, -8.5106221e-04,
    -7.1163341e-04, -5.0951552e-04, -2.4724784e-04, 7.7326222e-05, 4.6025861e-04, 9.0218094e-04, 1.3976533e-03, 1.9457438e-03,
    2.5395285e-03, 3.1765719e-03, 3.8485791e-03, 4.5517803e-03, 5.2767324e-03, 6.0186090e-03, 6.7671456e-03, 7.5168328e-03,
    8.2569969e-03, 8.9818902e-03, 9.6808977e-03, 1.0348517e-02, 1.0974680e-02, 1.1554612e-02, 1.2079257e-02, 1.2545016e-02,
    1.2944255e-02, 1.3274918e-02, 1.3531115e-02, 1.3712598e-02, 1.3815429e-02, 1.3841317e-02, 1.3788353e-02, 1.3660213e-02,
    1.3456968e-02, 1.3184146e-02, 1.2843614e-02, 1.2442517e-02, 1.1984227e-02, 1.1477162e-02, 1.0925819e-02, 1.0339473e-02,
    9.7232960e-03, 9.0869581e-03, 8.4358335e-03, 7.7795108e-03, 7.1230985e-03, 6.4756540e-03, 5.8415948e-03, 5.2290558e-03,
    4.6414134e-03, 4.0855780e-03, 3.5636345e-03, 3.0810769e-03, 2.6385651e-03, 2.2401046e-03, 1.8849178e-03, 1.5755678e-03,
    1.3099401e-03, 1.0893064e-03, 9.1040968e-04, 7.7346234e-04, 6.7432533e-04, 6.1243430e-04, 5.8306273e-04, 5.8516894e-04,
    6.1373428e-04, 6.6752463e-04, 7.4149586e-04, 8.3446542e-04, 9.4157923e-04, 1.0618913e-03, 1.1908885e-03, 1.3279789e-03,
    1.4690734e-03, 1.6139844e-03, 1.7590665e-03, 1.9045297e-03, 2.0471408e-03, 2.1874570e-03, 2.3225917e-03, 2.4533733e-03,
    2.5771787e-03, 2.6950235e-03, 2.8044660e-03, 2.9066323e-03, 2.9991928e-03, 3.0833266e-03, 3.1567710e-03, 3.2207260e-03,
    3.2729774e-03, 3.3147426e-03, 3.3438643e-03, 3.3615986e-03, 3.3658765e-03, 3.3580330e-03, 3.3361339e-03, 3.3016434e-03,
    3.2528140e-03, 3.1912909e-03, 3.1155606e-03, 3.0274920e-03, 2.9258404e-03, 2.8127238e-03, 2.6871807e-03, 2.5515813e-03,
    2.4052371e-03, 2.2507478e-03, 2.0876617e-03, 1.9187600e-03, 1.7437684e-03, 1.5655797e-03, 1.3840183e-03, 1.2020037e-03,
    1.0193687e-03, 8.3896728e-04, 6.6054761e-04, 4.8680765e-04, 3.1732451e-04, 1.5456042e-04, -2.1501932e-06, -1.5064181e-04,
    -2.9187225e-04, -4.2400909e-04, -5.4832536e-04, -6.6332999e-04, -7.7060542e-04, -8.6898151e-04, -9.6031625e-04, -1.0437133e-03,
    -1.1212475e-03, -1.1922270e-03, -1.2588656e-03, -1.3205903e-03, -1.3796638e-03, -1.4355385e-03, -1.4904312e-03, -1.5437257e-03,
    -1.5975025e-03, -1.6509909e-03, -1.7060561e-03, -1.7617024e-03, -1.8195196e-03, -1.8782380e-03, -1.9391358e-03, -2.0006459e-03,
    -2.0637264e-03, -2.1234099e-03, -2.1769888e-03, -2.2219989e-03, -2.2585450e-03, -2.2841235e-03, -2.2988322e-03, -2.3003186e-03,
    -2.2888512e-03, -2.2624257e-03, -2.2216516e-03, -2.1650458e-03, -2.0936911e-03, -2.0067450e-03, -1.9058328e-03, -1.7907975e-03,
    -1.6637974e-03, -1.5253219e-03, -1.3779716e-03, -1.2227624e-03, -1.0625751e-03, -8.9876850e-04, -7.3429277e-04, -5.7062854e-04,
    -4.1056504e-04, -2.5547839e-04, -1.0778058e-04, 3.1456565e-05, 1.6037079e-04, 2.7834064e-04, 3.8415986e-04, 4.7773244e-04,
    5.5853668e-04, 6.2700068e-04, 6.8323905e-04, 7.2813298e-04, 7.6232083e-04, 7.8701312e-04, 8.0321613e-04, 8.1231688e-04,
    8.1551593e-04, 8.1422060e-04, 8.0965962e-04, 8.0312429e-04, 7.9573396e-04, 7.8856456e-04, 7.8253039e-04, 7.7843859e-04,
];

pub const TENOR_SAX_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    0.284722, 0.601657, 0.461769, 0.091722, -0.146121, -0.196448, -0.198614, -0.242679,
    -0.232097, -0.123930, -0.035661, -0.019267, -0.049806, -0.102499, -0.114423, -0.065847,
    -0.027549, -0.029840, -0.038155, -0.011662, 0.069401, 0.142854, 0.116817, 0.022603,
    -0.036489, -0.032080, -0.004387, 0.004202, -0.010318, -0.014045, -0.003421, -0.004611,
    -0.009529, -0.010908, -0.025691, -0.033975, -0.012870, 0.004953, -0.005201, -0.023325,
    -0.029243, -0.016095, 0.005478, 0.011504, 0.003415, -0.000056, 0.004217, 0.017595,
    0.033831, 0.030439, 0.013621, 0.009463, 0.007290, -0.007407, -0.013814, -0.007828,
    -0.011806, -0.015285, 0.006141, 0.028362, 0.015089, -0.014392, -0.021421, -0.010822,
    -0.005323, -0.007289, -0.012010, -0.009127, 0.012910, 0.031046, 0.014400, -0.014079,
    -0.017399, -0.006572, -0.003631, -0.003670, 0.000417, 0.007102, 0.014048, 0.013985,
    0.005306, 0.004054, 0.021578, 0.040724, 0.035449, 0.008876, -0.011987, -0.017565,
    -0.020567, -0.025587, -0.025653, -0.018576, -0.009825, -0.008051, -0.014216, -0.016880,
    -0.010502, -0.003275, -0.002313, -0.008618, -0.015549, -0.008728, 0.012929, 0.031237,
    0.034194, 0.023056, 0.003039, -0.014807, -0.021480, -0.020330, -0.016736, -0.011591,
    -0.005942, -0.001274, -0.000183, -0.002480, -0.001721, 0.001738, 0.000043, -0.003999,
    -0.002204, 0.004916, 0.014101, 0.020433, 0.018002, 0.010972, 0.004206, -0.006505,
    -0.016244, -0.012688, -0.000812, 0.004571, 0.000927, -0.003534, -0.001298, 0.005405,
    0.006168, -0.001751, -0.009740, -0.010308, -0.003645, 0.002286, 0.000266, -0.004098,
    -0.002542, 0.000899, -0.000580, -0.006424, -0.011324, -0.008838, -0.001067, 0.001239,
    -0.003012, -0.005464, -0.004263, -0.001927, -0.000970, -0.004669, -0.008998, -0.006827,
    -0.001097, 0.002754, 0.004548, 0.003944, 0.002733, 0.004231, 0.006098, 0.006638,
    0.008449, 0.011036, 0.012423, 0.011175, 0.005482, 0.000220, 0.001218, 0.003026,
    0.000818, -0.001199, -0.002142, -0.003644, -0.003633, -0.002958, -0.003164, -0.001933,
    -0.000181, -0.000076, -0.000054, -0.000321, -0.001158, -0.000334, 0.000230, -0.001405,
    -0.001531, 0.000613, 0.001616, 0.000684, -0.000990, 0.000157, 0.007168, 0.015196,
    0.018689, 0.018795, 0.015883, 0.009818, 0.004102, -0.000151, -0.002747, -0.001334,
    0.001162, 0.000549, -0.000874, -0.002356, -0.005559, -0.007839, -0.008490, -0.009256,
    -0.007519, -0.003003, -0.000041, 0.000997, 0.001175, -0.000009, -0.000426, 0.000669,
    0.001039, 0.001536, 0.002992, 0.003312, 0.002419, 0.001052, -0.000735, -0.000910,
    0.000622, 0.001176, 0.000864, 0.000477, -0.000365, -0.000085, 0.001231, 0.000891,
    -0.000367, -0.000561, -0.000215, 0.000736, 0.002592, 0.004698, 0.006556, 0.005966,
    0.002016, -0.000959, -0.000651, 0.000465, 0.001849, 0.003512, 0.004039, 0.004473,
    0.004916, 0.002974, -0.000029, -0.001579, -0.002059, -0.000537, 0.003638, 0.008069,
    0.011937, 0.014537, 0.012711, 0.006752, 0.000129, -0.005490, -0.008571, -0.008595,
    -0.007750, -0.006345, -0.003735, -0.001930, -0.001646, -0.001846, -0.002777, -0.003318,
    -0.001899, 0.000064, 0.001661, 0.003408, 0.004533, 0.004968, 0.004872, 0.002992,
    0.000695, 0.000407, 0.000436, -0.000707, -0.001424, -0.001350, -0.000925, 0.000077,
    0.000642, 0.000424, 0.000559, 0.000679, 0.000374, 0.000624, 0.001266, 0.001746,
    0.002357, 0.002519, 0.001794, 0.001133, 0.001195, 0.001878, 0.002232, 0.001055,
    -0.000431, -0.000153, 0.001237, 0.002706, 0.004563, 0.006206, 0.006981, 0.007217,
    0.006580, 0.004885, 0.002793, 0.000472, -0.001699, -0.003147, -0.004300, -0.004926,
    -0.004267, -0.003339, -0.003132, -0.003190, -0.003434, -0.003654, -0.003115, -0.002155,
    -0.001090, 0.000376, 0.001530, 0.001863, 0.001823, 0.001092, -0.000338, -0.001382,
    -0.001962, -0.002315, -0.001918, -0.001238, -0.001081, -0.001175, -0.001625, -0.002667,
    -0.003569, -0.004064, -0.004372, -0.004055, -0.003087, -0.002113, -0.001312, -0.000632,
    -0.000160, -0.000007, -0.000269, -0.000489, -0.000119, 0.000577, 0.001337, 0.002028,
    0.002009, 0.001315, 0.000640, -0.000133, -0.000964, -0.001159, -0.000917, -0.000680,
    -0.000264, 0.000046, -0.000052, -0.000183, -0.000390, -0.000799, -0.000933, -0.000624,
    0.000048, 0.001069, 0.001859, 0.002079, 0.002166, 0.002195, 0.002012, 0.001742,
    0.001269, 0.000714, 0.000498, 0.000277, -0.000310, -0.000877, -0.001287, -0.001578,
    -0.001618, -0.001747, -0.002123, -0.002213, -0.001856, -0.001296, -0.000784, -0.000696,
    -0.000748, -0.000338, 0.000004, -0.000302, -0.000715, -0.000880, -0.000990, -0.001115,
    -0.001379, -0.001581, -0.001299, -0.000878, -0.000726, -0.000638, -0.000639, -0.000725,
    -0.000592, -0.000535, -0.000798, -0.000890, -0.000742, -0.000624, -0.000403, -0.000180,
    -0.000142, -0.000069, -0.000057, -0.000277, -0.000384, -0.000250, -0.000037, 0.000222,
    0.000345, 0.000315, 0.000362, 0.000292, -0.000000, -0.000175, -0.000290, -0.000458,
    -0.000427, -0.000313, -0.000282, -0.000124, 0.000014, -0.000032, -0.000022, -0.000060,
    -0.000266, -0.000334, -0.000304, -0.000315, -0.000151, 0.000073, 0.000188, 0.000365,
    0.000424, 0.000218, 0.000083, 0.000021, -0.000109, -0.000109, -0.000074, -0.000134,
    -0.000093, -0.000108, -0.000325, -0.000449, -0.000521, -0.000665, -0.000656, -0.000607,
    -0.000637, -0.000478, -0.000280, -0.000266, -0.000184, -0.000064, -0.000032, 0.000110,
    0.000240, 0.000231, 0.000294, 0.000326, 0.000203, 0.000130, 0.000078, -0.000016,
    -0.000018, -0.000015, -0.000076, -0.000073, -0.000049, -0.000061, -0.000038, -0.000011,
    -0.000005, 0.000026, 0.000053, 0.000054, 0.000053, 0.000047, 0.000037, 0.000033,
];

pub const ALTO_SOPRANO_SAX_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    5.6426647e-01, 6.3756451e-01, 3.4664145e-01, 1.4286747e-01, 4.4443213e-02, 2.3425419e-02, 1.5639147e-02, 7.3873921e-03,
    -1.4016938e-02, -3.8964092e-02, -6.6964745e-02, -8.9390697e-02, -1.0632436e-01, -1.1309119e-01, -1.1173306e-01, -1.0111105e-01,
    -8.5249017e-02, -6.5445844e-02, -4.6368520e-02, -2.9590154e-02, -1.8398689e-02, -1.2726589e-02, -1.3393603e-02, -1.8319165e-02,
    -2.6445930e-02, -3.4863517e-02, -4.2288562e-02, -4.6612555e-02, -4.7732447e-02, -4.5178913e-02, -4.0267988e-02, -3.3754325e-02,
    -2.7509416e-02, -2.2363757e-02, -1.9611256e-02, -1.9222110e-02, -2.1371290e-02, -2.5055605e-02, -2.9649721e-02, -3.3793962e-02,
    -3.6847323e-02, -3.7856878e-02, -3.6783027e-02, -3.3436785e-02, -2.8459093e-02, -2.2237106e-02, -1.5723229e-02, -9.4156045e-03,
    -4.1267611e-03, -9.7645923e-05, 2.2278954e-03, 2.9542173e-03, 1.9681201e-03, -3.9400727e-04, -4.0595896e-03, -8.5871631e-03,
    -1.3807014e-02, -1.9212711e-02, -2.4548526e-02, -2.9247578e-02, -3.2999993e-02, -3.5255980e-02, -3.5786081e-02, -3.4235186e-02,
    -3.0651191e-02, -2.5049318e-02, -1.7872584e-02, -9.5316019e-03, -7.8250838e-04, 7.7573605e-03, 1.5289061e-02, 2.1303828e-02,
    2.5270602e-02, 2.7049766e-02, 2.6548300e-02, 2.4054350e-02, 1.9854853e-02, 1.4507947e-02, 8.4524415e-03, 2.2592353e-03,
    -3.7274659e-03, -9.1231172e-03, -1.3807072e-02, -1.7629307e-02, -2.0666205e-02, -2.2917062e-02, -2.4536956e-02, -2.5548877e-02,
    -2.6078428e-02, -2.6097758e-02, -2.5670867e-02, -2.4727347e-02, -2.3310088e-02, -2.1364326e-02, -1.8973042e-02, -1.6146854e-02,
    -1.3037850e-02, -9.7250810e-03, -6.4080467e-03, -3.1922882e-03, -2.7088505e-04, 2.2815277e-03, 4.3306458e-03, 5.8742592e-03,
    6.8633103e-03, 7.3785576e-03, 7.4511151e-03, 7.2264536e-03, 6.7867243e-03, 6.3052534e-03, 5.8729493e-03, 5.6461345e-03,
    5.6792624e-03, 6.0692056e-03, 6.7971629e-03, 7.8731631e-03, 9.1903079e-03, 1.0672621e-02, 1.2143033e-02, 1.3474750e-02,
    1.4470552e-02, 1.5013600e-02, 1.4951723e-02, 1.4240697e-02, 1.2825988e-02, 1.0772287e-02, 8.1379446e-03, 5.0889520e-03,
    1.7667276e-03, -1.6096727e-03, -4.8767723e-03, -7.8288824e-03, -1.0344956e-02, -1.2288193e-02, -1.3621370e-02, -1.4300494e-02,
    -1.4377898e-02, -1.3891173e-02, -1.2957350e-02, -1.1661308e-02, -1.0145941e-02, -8.5044578e-03, -6.8704035e-03, -5.3163377e-03,
    -3.9451614e-03, -2.7952172e-03, -1.9322409e-03, -1.3593640e-03, -1.1081272e-03, -1.1516740e-03, -1.4936079e-03, -2.0833929e-03,
    -2.9027203e-03, -3.8830054e-03, -4.9896270e-03, -6.1418650e-03, -7.2955477e-03, -8.3656991e-03, -9.3078387e-03, -1.0043195e-02,
    -1.0538419e-02, -1.0732753e-02, -1.0615505e-02, -1.0154243e-02, -9.3692015e-03, -8.2615753e-03, -6.8841838e-03, -5.2692922e-03,
    -3.4953942e-03, -1.6146678e-03, 2.8349187e-04, 2.1444772e-03, 3.8868285e-03, 5.4722203e-03, 6.8440417e-03, 7.9938760e-03,
    8.8989610e-03, 9.5843337e-03, 1.0058764e-02, 1.0372836e-02, 1.0554103e-02, 1.0662438e-02, 1.0726004e-02, 1.0795721e-02,
    1.0883794e-02, 1.1018906e-02, 1.1188428e-02, 1.1395057e-02, 1.1602806e-02, 1.1794717e-02, 1.1921734e-02, 1.1960330e-02,
    1.1862834e-02, 1.1613581e-02, 1.1179352e-02, 1.0563013e-02, 9.7532663e-03, 8.7754151e-03, 7.6403565e-03, 6.3927608e-03,
    5.0598044e-03, 3.6974897e-03, 2.3398608e-03, 1.0442772e-03, -1.5819953e-04, -1.2179462e-03, -2.1147842e-03, -2.8132002e-03,
    -3.3086082e-03, -3.5825873e-03, -3.6474888e-03, -3.5017969e-03, -3.1732746e-03, -2.6746091e-03, -2.0453029e-03, -1.3077526e-03,
    -5.0806729e-04, 3.2728655e-04, 1.1515596e-03, 1.9403560e-03, 2.6523819e-03, 3.2711553e-03, 3.7661525e-03, 4.1333393e-03,
    4.3564238e-03, 4.4459795e-03, 4.4005896e-03, 4.2444630e-03, 3.9884356e-03, 3.6661976e-03, 3.2953570e-03, 2.9126298e-03,
    2.5353769e-03, 2.1962624e-03, 1.9057547e-03, 1.6867526e-03, 1.5384512e-03, 1.4712586e-03, 1.4721846e-03, 1.5400851e-03,
    1.6524281e-03, 1.8006117e-03, 1.9577131e-03, 2.1134381e-03, 2.2423520e-03, 2.3379998e-03, 2.3811838e-03, 2.3729350e-03,
    2.3026041e-03, 2.1796009e-03, 2.0013168e-03, 1.7837874e-03, 1.5296725e-03, 1.2581576e-03, 9.7331676e-04, 6.9360468e-04,
    4.2090613e-04, 1.6989489e-04, -6.2044863e-05, -2.6546180e-04, -4.4801292e-04, -6.0513120e-04, -7.4840398e-04, -8.7639940e-04,
    -1.0024341e-03, -1.1257403e-03, -1.2588239e-03, -1.3991406e-03, -1.5562080e-03, -1.7239058e-03, -1.9074428e-03, -2.0963301e-03,
    -2.2912382e-03, -2.4776322e-03, -2.6524996e-03, -2.7985906e-03, -2.9109565e-03, -2.9717032e-03, -2.9762519e-03, -2.9084887e-03,
    -2.7666381e-03, -2.5386799e-03, -2.2277204e-03, -1.8275509e-03, -1.3474186e-03, -7.8763148e-04, -1.6367433e-04, 5.1817731e-04,
    1.2373830e-03, 1.9834763e-03, 2.7331424e-03, 3.4743988e-03, 4.1840720e-03, 4.8516604e-03, 5.4570306e-03, 5.9937992e-03,
    6.4470895e-03, 6.8163135e-03, 7.0928943e-03, 7.2824098e-03, 7.3822749e-03, 7.4032992e-03, 7.3474115e-03, 7.2287559e-03,
    7.0515967e-03, 6.8311152e-03, 6.5716435e-03, 6.2873112e-03, 5.9807250e-03, 5.6635625e-03, 5.3357511e-03, 5.0060350e-03,
    4.6716350e-03, 4.3387488e-03, 4.0026148e-03, 3.6678618e-03, 3.3288722e-03, 2.9898847e-03, 2.6455568e-03, 2.3007415e-03,
    1.9511791e-03, 1.6029067e-03, 1.2530506e-03, 9.0887032e-04, 5.6866351e-04, 2.4048162e-04, -7.6811388e-05, -3.7509401e-04,
    -6.5572096e-04, -9.1128630e-04, -1.1440988e-03, -1.3481005e-03, -1.5270472e-03, -1.6765486e-03, -1.8019393e-03, -1.9004296e-03,
    -1.9786756e-03, -2.0350532e-03, -2.0769575e-03, -2.1032321e-03, -2.1212429e-03, -2.1295061e-03, -2.1345903e-03, -2.1339879e-03,
    -2.1328934e-03, -2.1273540e-03, -2.1209577e-03, -2.1082788e-03, -2.0914852e-03, -2.0640674e-03, -2.0273479e-03, -1.9744584e-03,
    -1.9067092e-03, -1.8177601e-03, -1.7097974e-03, -1.5778371e-03, -1.4256590e-03, -1.2501919e-03, -1.0571691e-03, -8.4556848e-04,
    -6.2298186e-04, -3.9011023e-04, -1.5586911e-04, 7.8031850e-05, 3.0220262e-04, 5.1486074e-04, 7.0710704e-04, 8.7802861e-04,
    1.0200817e-03, 1.1339667e-03, 1.2140788e-03, 1.2631322e-03, 1.2776624e-03, 1.2624002e-03, 1.2158346e-03, 1.1443597e-03,
    1.0479242e-03, 9.3398869e-04, 8.0329838e-04, 6.6369241e-04, 5.1603421e-04, 3.6790904e-04, 2.1973809e-04, 7.8387522e-05,
    -5.6521890e-05, -1.7908575e-04, -2.9061417e-04, -3.8618822e-04, -4.6798105e-04, -5.3191526e-04, -5.8082930e-04, -6.1125523e-04,
    -6.2645409e-04, -6.2333208e-04, -6.0536437e-04, -5.6966180e-04, -5.1979479e-04, -4.5301385e-04, -3.7297587e-04, -2.7711237e-04,
    -1.6925187e-04, -4.7122319e-05, 8.5142901e-05, 2.2938585e-04, 3.8104856e-04, 5.4145421e-04, 7.0557373e-04, 8.7421931e-04,
    1.0419579e-03, 1.2092213e-03, 1.3703622e-03, 1.5256762e-03, 1.6695884e-03, 1.8025734e-03, 1.9194550e-03, 2.0212081e-03,
    2.1033502e-03, 2.1676100e-03, 2.2103943e-03, 2.2343125e-03, 2.2367098e-03, 2.2210461e-03, 2.1854950e-03, 2.1341854e-03,
    2.0658761e-03, 1.9850746e-03, 1.8908033e-03, 1.7876160e-03, 1.6744718e-03, 1.5556693e-03, 1.4298430e-03, 1.3008289e-03,
    1.1667920e-03, 1.0310302e-03, 8.9123258e-04, 7.5022004e-04, 6.0532594e-04, 4.5906492e-04, 3.0862238e-04, 1.5643830e-04,
    -2.1068096e-07, -1.5872585e-04, -3.2152667e-04, -4.8567448e-04, -6.5314591e-04, -8.2057120e-04, -9.8944575e-04, -1.1559825e-03,
    -1.3212606e-03, -1.4811855e-03, -1.6365687e-03, -1.7831857e-03, -1.9217778e-03, -2.0481963e-03, -2.1633169e-03, -2.2632595e-03,
    -2.3492077e-03, -2.4176961e-03, -2.4703315e-03, -2.5041433e-03, -2.5212064e-03, -2.5190552e-03, -2.5002124e-03, -2.4626700e-03,
    -2.4093302e-03, -2.3360533e-03, -2.2438986e-03, -2.1322367e-03, -2.0053358e-03, -1.8631144e-03, -1.7101921e-03, -1.5468545e-03,
    -1.3778596e-03, -1.2036890e-03, -1.0290417e-03, -8.5443644e-04, -6.8432840e-04, -5.1912063e-04, -3.6284784e-04, -2.1564920e-04,
    -8.0972355e-05, 4.1443894e-05, 1.4888095e-04, 2.4210590e-04, 3.1922310e-04, 3.8155476e-04, 4.2804922e-04, 4.6055544e-04,
    4.7879850e-04, 4.8504084e-04, 4.7963107e-04, 4.6505966e-04, 4.4208253e-04, 4.1319224e-04, 3.7931138e-04, 3.4271106e-04,
    3.0426008e-04, 2.6582930e-04, 2.2807134e-04, 1.9235311e-04, 1.5902815e-04, 1.2894167e-04, 1.0214540e-04, 7.9021051e-05,
    5.9377876e-05, 4.3242936e-05, 3.0274986e-05, 2.0274158e-05, 1.2842644e-05, 7.6717070e-06, 4.3795565e-06, 2.6389395e-06,
];

pub const CLARINET_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    4.7785664e-01, 6.2875132e-01, 4.3759579e-01, 2.3599582e-01, 9.6035354e-02, 3.6755464e-02, 1.8325915e-02, 1.9323651e-02,
    1.6043834e-02, 5.9340810e-03, -1.4402646e-02, -3.8256609e-02, -6.3378551e-02, -8.3428726e-02, -9.7216351e-02, -1.0168375e-01,
    -9.8268395e-02, -8.7134883e-02, -7.1740318e-02, -5.3969239e-02, -3.7558470e-02, -2.4077115e-02, -1.5798707e-02, -1.2591253e-02,
    -1.4613596e-02, -2.0035403e-02, -2.7616940e-02, -3.4975783e-02, -4.0888764e-02, -4.3760652e-02, -4.3475619e-02, -3.9846452e-02,
    -3.3993997e-02, -2.6763447e-02, -1.9781986e-02, -1.3978182e-02, -1.0534896e-02, -9.6580890e-03, -1.1573927e-02, -1.5589145e-02,
    -2.1144741e-02, -2.7085828e-02, -3.2679401e-02, -3.6955562e-02, -3.9583599e-02, -4.0183359e-02, -3.9019972e-02, -3.6271513e-02,
    -3.2586080e-02, -2.8362189e-02, -2.4252355e-02, -2.0523994e-02, -1.7573014e-02, -1.5392058e-02, -1.4103307e-02, -1.3508494e-02,
    -1.3606819e-02, -1.4177007e-02, -1.5241437e-02, -1.6645894e-02, -1.8459218e-02, -2.0551965e-02, -2.2954004e-02, -2.5458746e-02,
    -2.7972794e-02, -3.0170198e-02, -3.1852511e-02, -3.2653494e-02, -3.2400086e-02, -3.0843223e-02, -2.7992565e-02, -2.3842563e-02,
    -1.8658427e-02, -1.2681711e-02, -6.3666726e-03, -7.4064226e-05, 5.7209691e-03, 1.0721981e-02, 1.4603321e-02, 1.7267073e-02,
    1.8617290e-02, 1.8774317e-02, 1.7832907e-02, 1.6046176e-02, 1.3584409e-02, 1.0709757e-02, 7.5545200e-03, 4.3028474e-03,
    9.9736146e-04, -2.2689795e-03, -5.5225459e-03, -8.7156076e-03, -1.1884992e-02, -1.4969296e-02, -1.7968115e-02, -2.0777179e-02,
    -2.3352163e-02, -2.5560558e-02, -2.7346113e-02, -2.8590271e-02, -2.9269872e-02, -2.9320467e-02, -2.8781909e-02, -2.7659728e-02,
    -2.6057958e-02, -2.4039507e-02, -2.1749421e-02, -1.9277772e-02, -1.6777587e-02, -1.4333459e-02, -1.2077021e-02, -1.0062629e-02,
    -8.3813116e-03, -7.0433492e-03, -6.0906397e-03, -5.4856123e-03, -5.2220465e-03, -5.2201341e-03, -5.4360678e-03, -5.7631093e-03,
    -6.1398712e-03, -6.4564529e-03, -6.6602145e-03, -6.6648600e-03, -6.4514875e-03, -5.9779484e-03, -5.2730217e-03, -4.3441710e-03,
    -3.2641177e-03, -2.0770423e-03, -8.7894418e-04, 2.7564296e-04, 1.2965138e-03, 2.1475197e-03, 2.7694887e-03, 3.1639612e-03,
    3.3143117e-03, 3.2628357e-03, 3.0302280e-03, 2.6872989e-03, 2.2745880e-03, 1.8710863e-03, 1.5162603e-03, 1.2780213e-03,
    1.1787696e-03, 1.2637862e-03, 1.5316488e-03, 2.0029452e-03, 2.6543053e-03, 3.4865055e-03, 4.4608956e-03, 5.5658510e-03,
    6.7545850e-03, 8.0093474e-03, 9.2801964e-03, 1.0546948e-02, 1.1759035e-02, 1.2895630e-02, 1.3906977e-02, 1.4773196e-02,
    1.5447405e-02, 1.5913504e-02, 1.6131134e-02, 1.6092430e-02, 1.5768535e-02, 1.5165038e-02, 1.4269572e-02, 1.3105500e-02,
    1.1680079e-02, 1.0036017e-02, 8.1998214e-03, 6.2310448e-03, 4.1707138e-03, 2.0884248e-03, 3.1089035e-05, -1.9316330e-03,
    -3.7577152e-03, -5.3882681e-03, -6.7963535e-03, -7.9426710e-03, -8.8222022e-03, -9.4195512e-03, -9.7531448e-03, -9.8301072e-03,
    -9.6881924e-03, -9.3505236e-03, -8.8658362e-03, -8.2637313e-03, -7.5940070e-03, -6.8831453e-03, -6.1734379e-03, -5.4812323e-03,
    -4.8362647e-03, -4.2418319e-03, -3.7143559e-03, -3.2452755e-03, -2.8405418e-03, -2.4837767e-03, -2.1752406e-03, -1.8957495e-03,
    -1.6446955e-03, -1.4043335e-03, -1.1766110e-03, -9.4765137e-04, -7.2337161e-04, -4.9419741e-04, -2.6962469e-04, -4.3333920e-05,
    1.7307150e-04, 3.8435658e-04, 5.7852803e-04, 7.6039453e-04, 9.1892518e-04, 1.0600380e-03, 1.1744134e-03, 1.2695538e-03,
    1.3380860e-03, 1.3891709e-03, 1.4173414e-03, 1.4333265e-03, 1.4334375e-03, 1.4298251e-03, 1.4203766e-03, 1.4183805e-03,
    1.4228679e-03, 1.4476444e-03, 1.4920191e-03, 1.5691978e-03, 1.6773947e-03, 1.8276447e-03, 2.0153661e-03, 2.2477174e-03,
    2.5157359e-03, 2.8213993e-03, 3.1504736e-03, 3.4994193e-03, 3.8490306e-03, 4.1912486e-03, 4.5035786e-03, 4.7757632e-03,
    4.9848549e-03, 5.1216023e-03, 5.1659763e-03, 5.1130672e-03, 4.9488390e-03, 4.6753482e-03, 4.2865459e-03, 3.7927000e-03,
    3.1961598e-03, 2.5149716e-03, 1.7586339e-03, 9.5100386e-04, 1.0616485e-04, -7.4920353e-04, -1.5996729e-03, -2.4190377e-03,
    -3.1937076e-03, -3.9008544e-03, -4.5312286e-03, -5.0673786e-03, -5.5058429e-03, -5.8354150e-03, -6.0587343e-03, -6.1706345e-03,
    -6.1792082e-03, -6.0843147e-03, -5.8982161e-03, -5.6243273e-03, -5.2775161e-03, -4.8631649e-03, -4.3972033e-03, -3.8855234e-03,
    -3.3437881e-03, -2.7772163e-03, -2.2001875e-03, -1.6163979e-03, -1.0382688e-03, -4.6746728e-04, 8.5877327e-05, 6.2229843e-04,
    1.1339664e-03, 1.6234713e-03, 2.0849931e-03, 2.5227635e-03, 2.9324466e-03, 3.3193121e-03, 3.6798538e-03, 4.0197160e-03,
    4.3355833e-03, 4.6329034e-03, 4.9080790e-03, 5.1660205e-03, 5.4026540e-03, 5.6223175e-03, 5.8205756e-03, 6.0014475e-03,
    6.1604943e-03, 6.3018461e-03, 6.4215137e-03, 6.5241712e-03, 6.6066420e-03, 6.6744013e-03, 6.7252002e-03, 6.7652721e-03,
    6.7930835e-03, 6.8152556e-03, 6.8304592e-03, 6.8450875e-03, 6.8573331e-03, 6.8726640e-03, 6.8881297e-03, 6.9076934e-03,
    6.9268067e-03, 6.9476379e-03, 6.9639367e-03, 6.9761750e-03, 6.9766975e-03, 6.9647657e-03, 6.9319667e-03, 6.8771305e-03,
    6.7919521e-03, 6.6757402e-03, 6.5212042e-03, 6.3289921e-03, 6.0935974e-03, 5.8176563e-03, 5.4979440e-03, 5.1394144e-03,
    4.7412738e-03, 4.3107646e-03, 3.8493194e-03, 3.3661054e-03, 2.8642737e-03, 2.3542907e-03, 1.8403061e-03, 1.3333010e-03,
    8.3759995e-04, 3.6386705e-04, -8.4213816e-05, -4.9706747e-04, -8.7235808e-04, -1.2022190e-03, -1.4861797e-03, -1.7184804e-03,
    -1.9007873e-03, -2.0295839e-03, -2.1086760e-03, -2.1366590e-03, -2.1192242e-03, -2.0567128e-03, -1.9562410e-03, -1.8193589e-03,
    -1.6540203e-03, -1.4623686e-03, -1.2525780e-03, -1.0267886e-03, -7.9284411e-04, -5.5239271e-04, -3.1253828e-04, -7.4115297e-05,
    1.5673883e-04, 3.8013718e-04, 5.9095296e-04, 7.9021259e-04, 9.7369817e-04, 1.1431976e-03, 1.2952148e-03, 1.4320952e-03,
    1.5508578e-03, 1.6542119e-03, 1.7395194e-03, 1.8097133e-03, 1.8623918e-03, 1.9006405e-03, 1.9222550e-03, 1.9304623e-03,
    1.9232620e-03, 1.9040416e-03, 1.8710244e-03, 1.8277710e-03, 1.7727258e-03, 1.7095995e-03, 1.6370093e-03, 1.5587425e-03,
    1.4734891e-03, 1.3849919e-03, 1.2918749e-03, 1.1976879e-03, 1.1008372e-03, 1.0045349e-03, 9.0683772e-04, 8.1051073e-04,
    7.1318009e-04, 6.1711780e-04, 5.1951091e-04, 4.2217110e-04, 3.2191936e-04, 2.2022049e-04, 1.1367860e-04, 3.5932618e-06,
    -1.1344162e-04, -2.3606604e-04, -3.6746120e-04, -5.0596960e-04, -6.5431906e-04, -8.1034239e-04, -9.7612826e-04, -1.1488472e-03,
    -1.3298377e-03, -1.5155428e-03, -1.7065367e-03, -1.8985738e-03, -2.0915563e-03, -2.2806926e-03, -2.4654047e-03, -2.6405877e-03,
    -2.8054505e-03, -2.9548673e-03, -3.0881420e-03, -3.2004392e-03, -3.2914629e-03, -3.3569555e-03, -3.3972816e-03, -3.4089840e-03,
    -3.3932679e-03, -3.3476071e-03, -3.2741253e-03, -3.1712518e-03, -3.0420007e-03, -2.8856785e-03, -2.7060678e-03, -2.5031907e-03,
    -2.2814060e-03, -2.0412361e-03, -1.7873867e-03, -1.5206443e-03, -1.2458276e-03, -9.6376161e-04, -6.7916803e-04, -3.9271978e-04,
    -1.0887486e-04, 1.7198724e-04, 4.4578629e-04, 7.1252397e-04, 9.6855947e-04, 1.2143139e-03, 1.4466025e-03, 1.6662643e-03,
    1.8705533e-03, 2.0606972e-03, 2.2343497e-03, 2.3930822e-03, 2.5348976e-03, 2.6616583e-03, 2.7716625e-03, 2.8670102e-03,
    2.9462415e-03, 3.0116413e-03, 3.0619398e-03, 3.0995565e-03, 3.1233611e-03, 3.1358574e-03, 3.1360044e-03, 3.1263398e-03,
    3.1058605e-03, 3.0736896e-03, 3.0255903e-03, 2.9643704e-03, 2.8894368e-03, 2.8036768e-03, 2.7065987e-03, 2.6010606e-03,
    2.4866049e-03, 2.3659837e-03, 2.2387394e-03, 2.1074786e-03, 1.9717451e-03, 1.8339947e-03, 1.6938001e-03, 1.5534836e-03,
    1.4126861e-03, 1.2736184e-03, 1.1360197e-03, 1.0019968e-03, 8.7139172e-04, 7.4618585e-04, 6.2629152e-04, 5.1350911e-04,
    4.0775343e-04, 3.1056088e-04, 2.2175766e-04, 1.4252375e-04, 7.2504271e-05, 1.2445086e-05, -3.8258460e-05, -7.9333454e-05,
    -1.1165749e-04, -1.3541333e-04, -1.5171722e-04, -1.6112896e-04, -1.6491324e-04, -1.6387571e-04, -1.5929838e-04, -1.5207013e-04,
    -1.4334349e-04, -1.3392505e-04, -1.2470487e-04, -1.1626821e-04, -1.0915039e-04, -1.0362659e-04, -9.9844270e-05, -9.7743115e-05,
];

pub const OBOE_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    5.3323857e-01, 6.2247533e-01, 3.5889540e-01, 1.5919701e-01, 5.2987434e-02, 2.0152541e-02, 6.7215908e-04, -2.0188379e-02,
    -5.3770671e-02, -8.8341589e-02, -1.1969530e-01, -1.3725388e-01, -1.4082310e-01, -1.2846289e-01, -1.0639419e-01, -7.8640991e-02,
    -5.3272051e-02, -3.3934084e-02, -2.4819593e-02, -2.4797311e-02, -3.2594146e-02, -4.3316152e-02, -5.3637523e-02, -5.9330190e-02,
    -5.9373692e-02, -5.3177391e-02, -4.3110940e-02, -3.1239878e-02, -2.0889273e-02, -1.3651053e-02, -1.0986348e-02, -1.2168824e-02,
    -1.6349220e-02, -2.1322042e-02, -2.5686757e-02, -2.7796083e-02, -2.7451852e-02, -2.4575466e-02, -2.0303800e-02, -1.5465255e-02,
    -1.1405925e-02, -8.6390905e-03, -7.7641422e-03, -8.4813667e-03, -1.0653373e-02, -1.3553617e-02, -1.6875601e-02, -1.9989212e-02,
    -2.2756434e-02, -2.4737146e-02, -2.5872859e-02, -2.5753415e-02, -2.4307378e-02, -2.1212973e-02, -1.6615981e-02, -1.0613390e-02,
    -3.8818663e-03, 2.9061261e-03, 8.6393780e-03, 1.2453350e-02, 1.3413781e-02, 1.1180053e-02, 5.6464553e-03, -2.5716672e-03,
    -1.2650706e-02, -2.3277759e-02, -3.3266377e-02, -4.1355668e-02, -4.6772750e-02, -4.8954734e-02, -4.7944393e-02, -4.3980133e-02,
    -3.7742269e-02, -2.9881876e-02, -2.1225391e-02, -1.2351729e-02, -3.8467629e-03, 4.0203357e-03, 1.0981773e-02, 1.7023781e-02,
    2.2058913e-02, 2.6164405e-02, 2.9287767e-02, 3.1500511e-02, 3.2744019e-02, 3.3090373e-02, 3.2508516e-02, 3.1112095e-02,
    2.8928770e-02, 2.6127318e-02, 2.2788518e-02, 1.9116526e-02, 1.5216622e-02, 1.1296264e-02, 7.4513568e-03, 3.8578304e-03,
    5.6586980e-04, -2.3157880e-03, -4.8137153e-03, -6.9052938e-03, -8.6934560e-03, -1.0215883e-02, -1.1600206e-02, -1.2872093e-02,
    -1.4103321e-02, -1.5234699e-02, -1.6234421e-02, -1.6948972e-02, -1.7278353e-02, -1.7051435e-02, -1.6205778e-02, -1.4667419e-02,
    -1.2512839e-02, -9.8319204e-03, -6.8575744e-03, -3.8061772e-03, -9.8004962e-04, 1.4007387e-03, 3.1023864e-03, 4.0318188e-03,
    4.1264073e-03, 3.4798976e-03, 2.2103646e-03, 5.5889047e-04, -1.2559844e-03, -2.9529160e-03, -4.3307163e-03, -5.1800836e-03,
    -5.4105819e-03, -4.9497923e-03, -3.8497706e-03, -2.1734602e-03, -8.4771458e-05, 2.2710037e-03, 4.6848203e-03, 7.0006886e-03,
    9.0326654e-03, 1.0672367e-02, 1.1800679e-02, 1.2383961e-02, 1.2380540e-02, 1.1827889e-02, 1.0747327e-02, 9.2264631e-03,
    7.3260641e-03, 5.1611327e-03, 2.8118709e-03, 4.0411608e-04, -1.9763227e-03, -4.2052184e-03, -6.2039822e-03, -7.8644132e-03,
    -9.1316572e-03, -9.9313779e-03, -1.0249945e-02, -1.0061466e-02, -9.4026269e-03, -8.2973088e-03, -6.8249613e-03, -5.0429289e-03,
    -3.0500975e-03, -9.0977881e-04, 1.2876055e-03, 3.4973069e-03, 5.6551643e-03, 7.7439278e-03, 9.7250086e-03, 1.1599290e-02,
    1.3337958e-02, 1.4941155e-02, 1.6371560e-02, 1.7614455e-02, 1.8616752e-02, 1.9350069e-02, 1.9755264e-02, 1.9807276e-02,
    1.9462658e-02, 1.8722976e-02, 1.7581763e-02, 1.6083260e-02, 1.4266209e-02, 1.2216509e-02, 1.0007599e-02, 7.7481226e-03,
    5.5209836e-03, 3.4289364e-03, 1.5355100e-03, -8.8310236e-05, -1.4186848e-03, -2.4292652e-03, -3.1404895e-03, -3.5670581e-03,
    -3.7629954e-03, -3.7679420e-03, -3.6501289e-03, -3.4536591e-03, -3.2414380e-03, -3.0450284e-03, -2.9086582e-03, -2.8421574e-03,
    -2.8661112e-03, -2.9675070e-03, -3.1454720e-03, -3.3689143e-03, -3.6221923e-03, -3.8641266e-03, -4.0731349e-03, -4.2071889e-03,
    -4.2480852e-03, -4.1619681e-03, -3.9423661e-03, -3.5708120e-03, -3.0581860e-03, -2.4049437e-03, -1.6404000e-03, -7.8231363e-04,
    1.2587726e-04, 1.0558850e-03, 1.9588500e-03, 2.8058629e-03, 3.5528433e-03, 4.1798307e-03, 4.6555718e-03, 4.9749040e-03,
    5.1226071e-03, 5.1087919e-03, 4.9322230e-03, 4.6142418e-03, 4.1622645e-03, 3.6030754e-03, 2.9472827e-03, 2.2226621e-03,
    1.4399928e-03, 6.2662681e-04, -2.0643619e-04, -1.0311176e-03, -1.8345177e-03, -2.5862485e-03, -3.2706540e-03, -3.8553854e-03,
    -4.3238904e-03, -4.6452657e-03, -4.8068255e-03, -4.7847950e-03, -4.5763864e-03, -4.1706581e-03, -3.5794556e-03, -2.8078622e-03,
    -1.8836132e-03, -8.2692483e-04, 3.2159089e-04, 1.5315106e-03, 2.7557823e-03, 3.9612252e-03, 5.1022315e-03, 6.1506237e-03,
    7.0693477e-03, 7.8412702e-03, 8.4425416e-03, 8.8701561e-03, 9.1149062e-03, 9.1877567e-03, 9.0925131e-03, 8.8512167e-03,
    8.4767663e-03, 7.9976237e-03, 7.4306753e-03, 6.8055600e-03, 6.1380580e-03, 5.4543274e-03, 4.7650628e-03, 4.0898566e-03,
    3.4322700e-03, 2.8044085e-03, 2.2029013e-03, 1.6336193e-03, 1.0883945e-03, 5.6966105e-04, 6.7628544e-05, -4.1544962e-04,
    -8.8795210e-04, -1.3452504e-03, -1.7924432e-03, -2.2214618e-03, -2.6339036e-03, -3.0188197e-03, -3.3755221e-03, -3.6918591e-03,
    -3.9667830e-03, -4.1888850e-03, -4.3585337e-03, -4.4665123e-03, -4.5156432e-03, -4.4994961e-03, -4.4235389e-03, -4.2839930e-03,
    -4.0886289e-03, -3.8358832e-03, -3.5354134e-03, -3.1875529e-03, -2.8036710e-03, -2.3859571e-03, -1.9475470e-03, -1.4925526e-03,
    -1.0358633e-03, -5.8331659e-04, -1.5109152e-04, 2.5404418e-04, 6.1576678e-04, 9.2785964e-04, 1.1756064e-03, 1.3552724e-03,
    1.4557296e-03, 1.4776225e-03, 1.4150795e-03, 1.2744372e-03, 1.0559260e-03, 7.7187856e-04, 4.2834276e-04, 4.2773817e-05,
    -3.7439792e-04, -8.0252051e-04, -1.2291069e-03, -1.6329123e-03, -2.0021462e-03, -2.3177284e-03, -2.5711895e-03, -2.7479694e-03,
    -2.8448913e-03, -2.8534031e-03, -2.7765602e-03, -2.6121674e-03, -2.3692719e-03, -2.0512345e-03, -1.6717984e-03, -1.2381791e-03,
    -7.6682664e-04, -2.6665653e-04, 2.4535947e-04, 7.6070085e-04, 1.2637658e-03, 1.7480326e-03, 2.2005234e-03, 2.6175937e-03,
    2.9893897e-03, 3.3152974e-03, 3.5884411e-03, 3.8108585e-03, 3.9781082e-03, 4.0942454e-03, 4.1565985e-03, 4.1705988e-03,
    4.1347593e-03, 4.0553817e-03, 3.9317401e-03, 3.7706609e-03, 3.5718955e-03, 3.3425585e-03, 3.0826693e-03, 2.7994381e-03,
    2.4929668e-03, 2.1703859e-03, 1.8317162e-03, 1.4838693e-03, 1.1266808e-03, 7.6678628e-04, 4.0383168e-04, 4.4230184e-05,
    -3.1245841e-04, -6.5989869e-04, -9.9845153e-04, -1.3216941e-03, -1.6297711e-03, -1.9160870e-03, -2.1805627e-03, -2.4165163e-03,
    -2.6238380e-03, -2.7960606e-03, -2.9334482e-03, -3.0302382e-03, -3.0876222e-03, -3.1011255e-03, -3.0734453e-03, -3.0019269e-03,
    -2.8912210e-03, -2.7408176e-03, -2.5574927e-03, -2.3428726e-03, -2.1056574e-03, -1.8492099e-03, -1.5835658e-03, -1.3130652e-03,
    -1.0481807e-03, -7.9323067e-04, -5.5807491e-04, -3.4595795e-04, -1.6512709e-04, -1.6854508e-05, 9.2976361e-05, 1.6563534e-04,
    1.9796343e-04, 1.9391216e-04, 1.5296310e-04, 8.1455004e-05, -1.8974665e-05, -1.4024218e-04, -2.7931816e-04, -4.2721702e-04,
    -5.8039958e-04, -7.2985807e-04, -8.7238639e-04, -9.9972900e-04, -1.1096969e-03, -1.1953626e-03, -1.2560134e-03, -1.2863876e-03,
    -1.2874691e-03, -1.2557687e-03, -1.1939693e-03, -1.1002626e-03, -9.7885766e-04, -8.2938239e-04, -6.5726966e-04, -4.6323287e-04,
    -2.5354234e-04, -2.9585338e-05, 2.0195541e-04, 4.3944714e-04, 6.7621395e-04, 9.1077796e-04, 1.1368397e-03, 1.3534065e-03,
    1.5548368e-03, 1.7408500e-03, 1.9066288e-03, 2.0527105e-03, 2.1751459e-03, 2.2752773e-03, 2.3499596e-03, 2.4012337e-03,
    2.4266204e-03, 2.4287018e-03, 2.4054992e-03, 2.3599769e-03, 2.2905132e-03, 2.2003368e-03, 2.0880981e-03, 1.9572428e-03,
    1.8066819e-03, 1.6401020e-03, 1.4567268e-03, 1.2605554e-03, 1.0512041e-03, 8.3306085e-04, 6.0619292e-04, 3.7540714e-04,
    1.4121072e-04, -9.1229874e-05, -3.2108080e-04, -5.4298435e-04, -7.5600167e-04, -9.5485150e-04, -1.1387949e-03, -1.3029552e-03,
    -1.4471311e-03, -1.5654980e-03, -1.6566104e-03, -1.7169896e-03, -1.7483301e-03, -1.7490275e-03, -1.7225438e-03, -1.6690486e-03,
    -1.5934822e-03, -1.4973909e-03, -1.3866469e-03, -1.2635686e-03, -1.1342722e-03, -1.0011676e-03, -8.6992544e-04, -7.4242906e-04,
    -6.2334079e-04, -5.1357484e-04, -4.1644209e-04, -3.3168641e-04, -2.6118179e-04, -2.0355243e-04, -1.5939159e-04, -1.2646581e-04,
    -1.0442437e-04, -9.0572189e-05, -8.4043449e-05, -8.2117337e-05, -8.3838767e-05, -8.6845803e-05, -9.0434474e-05, -9.2865270e-05,
    -9.3885583e-05, -9.2483931e-05, -8.8900638e-05, -8.2800252e-05, -7.4816537e-05, -6.5114117e-05, -5.4525817e-05, -4.3472455e-05,
    -3.2757870e-05, -2.2810568e-05, -1.4204229e-05, -7.1770355e-06, -1.9439698e-06, 1.5594159e-06, 3.5104454e-06, 4.2927476e-06,
];

pub const TRUMPET_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    0.149991, 0.373168, 0.384887, 0.194196, -0.013830, -0.211601, -0.377140, -0.399137,
    -0.296387, -0.202806, -0.159019, -0.120385, -0.068138, -0.003696, 0.059585, 0.099104,
    0.117645, 0.129452, 0.134591, 0.132367, 0.119974, 0.094644, 0.069527, 0.054018,
    0.038024, 0.018311, 0.001731, -0.009508, -0.013550, -0.013123, -0.016419, -0.022961,
    -0.029865, -0.037504, -0.040487, -0.037697, -0.037377, -0.038940, -0.038297, -0.037787,
    -0.033655, -0.023139, -0.013738, -0.005055, 0.007586, 0.016945, 0.019021, 0.019141,
    0.016646, 0.010749, 0.006423, 0.005691, 0.010155, 0.018885, 0.021994, 0.015564,
    0.007101, 0.000610, -0.003311, -0.003854, -0.005541, -0.010107, -0.012879, -0.013749,
    -0.013146, -0.007961, -0.001980, -0.000290, 0.000522, 0.002557, 0.003656, 0.004501,
    0.004798, 0.003071, 0.001695, 0.002228, 0.003422, 0.004371, 0.003514, 0.001556,
    0.002219, 0.004864, 0.006303, 0.006517, 0.004247, -0.001913, -0.008467, -0.012542,
    -0.014212, -0.013281, -0.011831, -0.011883, -0.010778, -0.007120, -0.002947, 0.001458,
    0.005483, 0.007551, 0.008906, 0.009986, 0.009314, 0.008090, 0.007271, 0.005701,
    0.004219, 0.003474, 0.002016, 0.000327, -0.000740, -0.001863, -0.002215, -0.001644,
    -0.002142, -0.003351, -0.003972, -0.004568, -0.004565, -0.003417, -0.002807, -0.002697,
    -0.001840, -0.001126, -0.000810, -0.000058, 0.000402, 0.000425, 0.000984, 0.001537,
    0.001350, 0.000826, 0.000216, -0.000106, -0.000028, -0.000213, -0.000437, -0.000255,
    -0.000215, 0.000019, 0.000999, 0.001774, 0.001893, 0.001709, 0.000926, 0.000079,
    0.000013, -0.000137, -0.000836, -0.001315, -0.001648, -0.001952, -0.001769, -0.001328,
    -0.000648, 0.000622, 0.001753, 0.002164, 0.002079, 0.001258, -0.000055, -0.000796,
    -0.000792, -0.000312, 0.000427, 0.000579, -0.000012, -0.000421, -0.000445, -0.000271,
    0.000054, -0.000157, -0.000963, -0.001444, -0.001629, -0.001775, -0.001335, -0.000523,
    -0.000044, 0.000238, 0.000421, 0.000523, 0.000972, 0.001582, 0.001840, 0.001807,
    0.001474, 0.000946, 0.000652, 0.000371, -0.000095, -0.000300, -0.000525, -0.001172,
    -0.001514, -0.001283, -0.000995, -0.000477, 0.000338, 0.000914, 0.001269, 0.001576,
    0.001605, 0.001444, 0.001249, 0.000936, 0.000654, 0.000405, 0.000015, -0.000329,
    -0.000686, -0.001296, -0.001780, -0.001872, -0.001855, -0.001739, -0.001548, -0.001494,
    -0.001299, -0.000863, -0.000618, -0.000466, -0.000110, 0.000301, 0.000851, 0.001607,
    0.002150, 0.002454, 0.002687, 0.002555, 0.002142, 0.001865, 0.001540, 0.000996,
    0.000466, -0.000035, -0.000486, -0.000740, -0.000940, -0.001063, -0.000891, -0.000650,
    -0.000532, -0.000386, -0.000252, -0.000036, 0.000531, 0.001131, 0.001344, 0.001258,
    0.000793, -0.000066, -0.000708, -0.000860, -0.000886, -0.000839, -0.000641, -0.000516,
    -0.000417, -0.000082, 0.000354, 0.000589, 0.000597, 0.000536, 0.000536, 0.000567,
    0.000579, 0.000629, 0.000677, 0.000602, 0.000466, 0.000419, 0.000514, 0.000707,
    0.000786, 0.000600, 0.000326, 0.000146, 0.000050, 0.000029, 0.000014, -0.000076,
    -0.000140, -0.000133, -0.000149, -0.000093, 0.000085, 0.000167, 0.000097, 0.000046,
    0.000069, 0.000143, 0.000202, 0.000156, 0.000120, 0.000205, 0.000265, 0.000253,
    0.000280, 0.000304, 0.000339, 0.000451, 0.000451, 0.000285, 0.000212, 0.000234,
    0.000193, 0.000205, 0.000294, 0.000302, 0.000274, 0.000271, 0.000198, 0.000134,
    0.000191, 0.000248, 0.000230, 0.000258, 0.000352, 0.000392, 0.000332, 0.000265,
    0.000269, 0.000277, 0.000238, 0.000227, 0.000240, 0.000202, 0.000149, 0.000131,
    0.000103, 0.000061, 0.000026, -0.000011, -0.000037, -0.000037, 0.000002, 0.000084,
    0.000120, 0.000061, 0.000037, 0.000101, 0.000155, 0.000195, 0.000234, 0.000229,
    0.000222, 0.000230, 0.000200, 0.000200, 0.000257, 0.000253, 0.000212, 0.000214,
    0.000190, 0.000154, 0.000152, 0.000087, 0.000008, 0.000048, 0.000071, -0.000002,
    -0.000008, 0.000046, 0.000040, 0.000043, 0.000082, 0.000085, 0.000076, 0.000060,
    0.000006, -0.000009, 0.000039, 0.000062, 0.000053, 0.000052, 0.000059, 0.000091,
    0.000121, 0.000117, 0.000121, 0.000129, 0.000100, 0.000072, 0.000060, 0.000033,
    0.000023, 0.000045, 0.000046, 0.000028, 0.000009, -0.000017, -0.000035, -0.000047,
    -0.000054, -0.000020, 0.000013, -0.000015, -0.000035, -0.000014, -0.000018, -0.000031,
    -0.000027, -0.000038, -0.000032, -0.000004, -0.000013, -0.000018, 0.000032, 0.000077,
    0.000106, 0.000126, 0.000070, -0.000034, -0.000111, -0.000193, -0.000265, -0.000254,
    -0.000227, -0.000234, -0.000215, -0.000178, -0.000164, -0.000138, -0.000104, -0.000087,
    -0.000061, -0.000032, -0.000021, -0.000008, -0.000000, -0.000008, -0.000013, -0.000030,
    -0.000071, -0.000096, -0.000105, -0.000125, -0.000135, -0.000135, -0.000144, -0.000144,
    -0.000140, -0.000154, -0.000162, -0.000156, -0.000160, -0.000168, -0.000172, -0.000178,
    -0.000175, -0.000172, -0.000171, -0.000153, -0.000131, -0.000132, -0.000134, -0.000128,
    -0.000133, -0.000137, -0.000132, -0.000137, -0.000141, -0.000136, -0.000143, -0.000152,
    -0.000151, -0.000154, -0.000160, -0.000156, -0.000159, -0.000165, -0.000159, -0.000158,
    -0.000161, -0.000156, -0.000153, -0.000160, -0.000161, -0.000162, -0.000167, -0.000167,
    -0.000168, -0.000173, -0.000171, -0.000167, -0.000168, -0.000167, -0.000161, -0.000158,
    -0.000153, -0.000147, -0.000141, -0.000131, -0.000119, -0.000116, -0.000111, -0.000102,
    -0.000094, -0.000084, -0.000072, -0.000062, -0.000053, -0.000043, -0.000037, -0.000031,
    -0.000024, -0.000018, -0.000014, -0.000010, -0.000006, -0.000003, -0.000002, -0.000000,
];

pub const TROMBONE_HORN_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    5.0719208e-01, 6.3393752e-01, 4.0286185e-01, 1.9377695e-01, 7.4114957e-02, 4.8309531e-02, 6.0219885e-02, 8.0862491e-02,
    8.3954413e-02, 6.9738155e-02, 3.8723521e-02, 2.4598990e-03, -3.3515475e-02, -6.0707298e-02, -7.7962604e-02, -8.3372280e-02,
    -8.0665054e-02, -7.2046987e-02, -6.2546509e-02, -5.4193292e-02, -4.9736856e-02, -4.8514512e-02, -5.0225209e-02, -5.2214170e-02,
    -5.3109185e-02, -5.0727054e-02, -4.5018694e-02, -3.5900161e-02, -2.5260996e-02, -1.4586806e-02, -6.3278653e-03, -1.6682979e-03,
    -1.7980466e-03, -6.2200572e-03, -1.4255569e-02, -2.3940023e-02, -3.3678349e-02, -4.1431012e-02, -4.6196829e-02, -4.7128939e-02,
    -4.4612809e-02, -3.9174575e-02, -3.2196175e-02, -2.4750037e-02, -1.8189107e-02, -1.3137230e-02, -1.0168000e-02, -9.0651850e-03,
    -9.6280676e-03, -1.1132523e-02, -1.3145834e-02, -1.5029603e-02, -1.6629734e-02, -1.7715531e-02, -1.8508672e-02, -1.9070638e-02,
    -1.9739079e-02, -2.0547505e-02, -2.1661818e-02, -2.2896392e-02, -2.4188311e-02, -2.5203187e-02, -2.5815596e-02, -2.5748499e-02,
    -2.5006252e-02, -2.3499806e-02, -2.1410130e-02, -1.8796531e-02, -1.5913373e-02, -1.2833773e-02, -9.7590660e-03, -6.6872835e-03,
    -3.7347103e-03, -8.4879541e-04, 1.8706053e-03, 4.4393617e-03, 6.6941693e-03, 8.5665756e-03, 9.8275825e-03, 1.0371006e-02,
    9.9870557e-03, 8.6377985e-03, 6.2364298e-03, 2.8945769e-03, -1.3091999e-03, -6.1165862e-03, -1.1330579e-02, -1.6626527e-02,
    -2.1788521e-02, -2.6527033e-02, -3.0696458e-02, -3.4108150e-02, -3.6724686e-02, -3.8468191e-02, -3.9396681e-02, -3.9514459e-02,
    -3.8938902e-02, -3.7719178e-02, -3.5998483e-02, -3.3842699e-02, -3.1398459e-02, -2.8729972e-02, -2.5971573e-02, -2.3171033e-02,
    -2.0436604e-02, -1.7787137e-02, -1.5295343e-02, -1.2946008e-02, -1.0777031e-02, -8.7458440e-03, -6.8678684e-03, -5.0892390e-03,
    -3.4206345e-03, -1.8135234e-03, -2.8741115e-04, 1.1921253e-03, 2.5930811e-03, 3.9369981e-03, 5.1840850e-03, 6.3497765e-03,
    7.3934523e-03, 8.3304072e-03, 9.1231584e-03, 9.7888258e-03, 1.0293240e-02, 1.0654682e-02, 1.0841554e-02, 1.0873454e-02,
    1.0722777e-02, 1.0413397e-02, 9.9257575e-03, 9.2926881e-03, 8.5070383e-03, 7.6139355e-03, 6.6201245e-03, 5.5823133e-03,
    4.5179144e-03, 3.4896991e-03, 2.5181868e-03, 1.6632686e-03, 9.3880701e-04, 3.9205521e-04, 2.1083103e-05, -1.4724032e-04,
    -1.3650472e-04, 5.6354569e-05, 3.8535718e-04, 8.3197435e-04, 1.3328745e-03, 1.8556525e-03, 2.3294977e-03, 2.7196096e-03,
    2.9599439e-03, 3.0255432e-03, 2.8664406e-03, 2.4772051e-03, 1.8313074e-03, 9.4752176e-04, -1.7550760e-04, -1.4959113e-03,
    -2.9936517e-03, -4.6097480e-03, -6.3104998e-03, -8.0286630e-03, -9.7263186e-03, -1.1337402e-02, -1.2828793e-02, -1.4143746e-02,
    -1.5260947e-02, -1.6138568e-02, -1.6771195e-02, -1.7134414e-02, -1.7239668e-02, -1.7079408e-02, -1.6680082e-02, -1.6047999e-02,
    -1.5220730e-02, -1.4213912e-02, -1.3071360e-02, -1.1813021e-02, -1.0484070e-02, -9.1041708e-03, -7.7157370e-03, -6.3345746e-03,
    -4.9974170e-03, -3.7139541e-03, -2.5136920e-03, -1.3993291e-03, -3.9294887e-04, 5.0933219e-04, 1.2918727e-03, 1.9637064e-03,
    2.5138351e-03, 2.9544438e-03, 3.2771035e-03, 3.4951889e-03, 3.6011177e-03, 3.6081300e-03, 3.5086340e-03, 3.3154249e-03,
    3.0211107e-03, 2.6387430e-03, 2.1622008e-03, 1.6061205e-03, 9.6705784e-04, 2.6257656e-04, -5.0699100e-04, -1.3204081e-03,
    -2.1732985e-03, -3.0410070e-03, -3.9159333e-03, -4.7713494e-03, -5.5982660e-03, -6.3700977e-03, -7.0789626e-03, -7.7010389e-03,
    -8.2321689e-03, -8.6537366e-03, -8.9674483e-03, -9.1615843e-03, -9.2448654e-03, -9.2129865e-03, -9.0815467e-03, -8.8528460e-03,
    -8.5479340e-03, -8.1737303e-03, -7.7543122e-03, -7.2984742e-03, -6.8304146e-03, -6.3578683e-03, -5.9023525e-03, -5.4679900e-03,
    -5.0714413e-03, -4.7114950e-03, -4.3987611e-03, -4.1260502e-03, -3.8978495e-03, -3.7014605e-03, -3.5362295e-03, -3.3853709e-03,
    -3.2448867e-03, -3.0959735e-03, -2.9335430e-03, -2.7390954e-03, -2.5087483e-03, -2.2264648e-03, -1.8915085e-03, -1.4919380e-03,
    -1.0314373e-03, -5.0302315e-04, 8.4759021e-05, 7.3392457e-04, 1.4314576e-03, 2.1751671e-03, 2.9486346e-03, 3.7467804e-03,
    4.5512687e-03, 5.3557171e-03, 6.1414741e-03, 6.9024111e-03, 7.6210024e-03, 8.2926556e-03, 8.9020473e-03, 9.4469756e-03,
    9.9149312e-03, 1.0306483e-02, 1.0612090e-02, 1.0835054e-02, 1.0968603e-02, 1.1018447e-02, 1.0980169e-02, 1.0861445e-02,
    1.0659757e-02, 1.0384312e-02, 1.0034107e-02, 9.6195650e-03, 9.1409389e-03, 8.6096725e-03, 8.0271292e-03, 7.4056620e-03,
    6.7476383e-03, 6.0662032e-03, 5.3645708e-03, 4.6564658e-03, 3.9456597e-03, 3.2460860e-03, 2.5616124e-03, 1.9058388e-03,
    1.2821099e-03, 7.0301987e-04, 1.7068244e-04, -3.0402507e-04, -7.2090850e-04, -1.0714363e-03, -1.3578774e-03, -1.5744701e-03,
    -1.7262317e-03, -1.8102919e-03, -1.8343677e-03, -1.7982519e-03, -1.7119612e-03, -1.5773870e-03, -1.4061407e-03, -1.2013885e-03,
    -9.7542923e-04, -7.3174386e-04, -4.8234893e-04, -2.3009368e-04, 1.4170189e-05, 2.4901432e-04, 4.6541444e-04, 6.6388042e-04,
    8.3756705e-04, 9.8910386e-04, 1.1138306e-03, 1.2163376e-03, 1.2938353e-03, 1.3524285e-03, 1.3906420e-03, 1.4154607e-03,
    1.4260383e-03, 1.4295394e-03, 1.4250584e-03, 1.4192967e-03, 1.4107128e-03, 1.4050595e-03, 1.3997782e-03, 1.3994082e-03,
    1.4002266e-03, 1.4055323e-03, 1.4105207e-03, 1.4174343e-03, 1.4206548e-03, 1.4217060e-03, 1.4145405e-03, 1.4003788e-03,
    1.3731679e-03, 1.3342424e-03, 1.2779352e-03, 1.2060506e-03, 1.1136149e-03, 1.0031560e-03, 8.7058791e-04, 7.1929910e-04,
    5.4616934e-04, 3.5547387e-04, 1.4503569e-04, -8.0045017e-05, -3.2109866e-04, -5.7232155e-04, -8.3433968e-04, -1.1008003e-03,
    -1.3717898e-03, -1.6405752e-03, -1.9068769e-03, -2.1637573e-03, -2.4107497e-03, -2.6408934e-03, -2.8537228e-03, -3.0424468e-03,
    -3.2068024e-03, -3.3403759e-03, -3.4433224e-03, -3.5098254e-03, -3.5406815e-03, -3.5308913e-03, -3.4821062e-03, -3.3903432e-03,
    -3.2582878e-03, -3.0831230e-03, -2.8686847e-03, -2.6133949e-03, -2.3222654e-03, -1.9949297e-03, -1.6374936e-03, -1.2506626e-03,
    -8.4144295e-04, -4.1136505e-04, 3.1957409e-05, 4.8650214e-04, 9.4441098e-04, 1.4035539e-03, 1.8562204e-03, 2.3005627e-03,
    2.7293921e-03, 3.1414925e-03, 3.5305087e-03, 3.8961233e-03, 4.2330283e-03, 4.5419613e-03, 4.8187558e-03, 5.0652377e-03,
    5.2783542e-03, 5.4609353e-03, 5.6109058e-03, 5.7319205e-03, 5.8226653e-03, 5.8873780e-03, 5.9252464e-03, 5.9408257e-03,
    5.9335417e-03, 5.9080151e-03, 5.8636764e-03, 5.8050041e-03, 5.7312554e-03, 5.6466238e-03, 5.5500843e-03, 5.4454732e-03,
    5.3314461e-03, 5.2114771e-03, 5.0839255e-03, 4.9519525e-03, 4.8136889e-03, 4.6720663e-03, 4.5250800e-03, 4.3755297e-03,
    4.2213727e-03, 4.0653714e-03, 3.9055309e-03, 3.7446534e-03, 3.5808564e-03, 3.4170334e-03, 3.2514515e-03, 3.0871190e-03,
    2.9224622e-03, 2.7606015e-03, 2.6001071e-03, 2.4441865e-03, 2.2915187e-03, 2.1453556e-03, 2.0044347e-03, 1.8719967e-03,
    1.7467769e-03, 1.6319408e-03, 1.5261532e-03, 1.4324344e-03, 1.3493078e-03, 1.2795771e-03, 1.2215523e-03, 1.1777517e-03,
    1.1462061e-03, 1.1290874e-03, 1.1240919e-03, 1.1329993e-03, 1.1531353e-03, 1.1858633e-03, 1.2281284e-03, 1.2808831e-03,
    1.3407129e-03, 1.4081995e-03, 1.4796258e-03, 1.5552776e-03, 1.6312272e-03, 1.7075727e-03, 1.7802974e-03, 1.8494450e-03,
    1.9110516e-03, 1.9652542e-03, 2.0082900e-03, 2.0405363e-03, 2.0585719e-03, 2.0631451e-03, 2.0512936e-03, 2.0242372e-03,
    1.9795534e-03, 1.9170627e-03, 1.8333305e-03, 1.7313249e-03, 1.6106626e-03, 1.4751859e-03, 1.3253658e-03, 1.1656782e-03,
    9.9719150e-04, 8.2469404e-04, 6.4953437e-04, 4.7645866e-04, 3.0676840e-04, 1.4482999e-04, -8.3923783e-06, -1.4918907e-04,
    -2.7714912e-04, -3.8940586e-04, -4.8622131e-04, -5.6565361e-04, -6.2865658e-04, -6.7419368e-04, -7.0383876e-04, -7.1735633e-04,
    -7.1679953e-04, -7.0256995e-04, -6.7701758e-04, -6.4098569e-04, -5.9692484e-04, -5.4591958e-04, -4.9033512e-04, -4.3131340e-04,
    -3.7097653e-04, -3.1037100e-04, -2.5125712e-04, -1.9447176e-04, -1.4133790e-04, -9.2408936e-05, -4.8536937e-05, -9.9555482e-06,
    2.2950293e-05, 5.0270882e-05, 7.2053815e-05, 8.8691808e-05, 1.0060655e-04, 1.0845224e-04, 1.1294872e-04, 1.1495674e-04,
];

pub const TUBA_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    3.6397464e-01, 5.6770847e-01, 5.1335100e-01, 3.7819098e-01, 2.2990877e-01, 1.1699712e-01, 4.2279962e-02, 5.4270206e-03,
    -7.7601203e-03, -4.8700805e-03, 3.6498728e-03, 1.4433249e-02, 2.2997907e-02, 2.9517211e-02, 3.2615465e-02, 3.3600657e-02,
    3.2015613e-02, 2.9096815e-02, 2.4505844e-02, 1.9185497e-02, 1.2813773e-02, 6.1428124e-03, -1.0843162e-03, -8.2113977e-03,
    -1.5420309e-02, -2.2127097e-02, -2.8473265e-02, -3.3962450e-02, -3.8740847e-02, -4.2419483e-02, -4.5182250e-02, -4.6755652e-02,
    -4.7375511e-02, -4.6876955e-02, -4.5544700e-02, -4.3303079e-02, -4.0469832e-02, -3.7030776e-02, -3.3313194e-02, -2.9333208e-02,
    -2.5401875e-02, -2.1535790e-02, -1.8006578e-02, -1.4807004e-02, -1.2152478e-02, -9.9961168e-03, -8.4891227e-03, -7.5390051e-03,
    -7.2341884e-03, -7.4401603e-03, -8.1924086e-03, -9.3257164e-03, -1.0838564e-02, -1.2551224e-02, -1.4444074e-02, -1.6340610e-02,
    -1.8221689e-02, -1.9930107e-02, -2.1462547e-02, -2.2692936e-02, -2.3643825e-02, -2.4226297e-02, -2.4492510e-02, -2.4390497e-02,
    -2.3999638e-02, -2.3299143e-02, -2.2388271e-02, -2.1267621e-02, -2.0045885e-02, -1.8733322e-02, -1.7436688e-02, -1.6164395e-02,
    -1.5011078e-02, -1.3973927e-02, -1.3128120e-02, -1.2453736e-02, -1.2002996e-02, -1.1737078e-02, -1.1685823e-02, -1.1793660e-02,
    -1.2072211e-02, -1.2454435e-02, -1.2940399e-02, -1.3458743e-02, -1.4005750e-02, -1.4513282e-02, -1.4981267e-02, -1.5351331e-02,
    -1.5632863e-02, -1.5781713e-02, -1.5820069e-02, -1.5719755e-02, -1.5516250e-02, -1.5196292e-02, -1.4806460e-02, -1.4344925e-02,
    -1.3865096e-02, -1.3371454e-02, -1.2918789e-02, -1.2512122e-02, -1.2202039e-02, -1.1988696e-02, -1.1913720e-02, -1.1968255e-02,
    -1.2181790e-02, -1.2534161e-02, -1.3041559e-02, -1.3672307e-02, -1.4430209e-02, -1.5273855e-02, -1.6197368e-02, -1.7152930e-02,
    -1.8128931e-02, -1.9075381e-02, -1.9979425e-02, -2.0793311e-02, -2.1507237e-02, -2.2079584e-02, -2.2507076e-02, -2.2757053e-02,
    -2.2834975e-02, -2.2718564e-02, -2.2422758e-02, -2.1935610e-02, -2.1280840e-02, -2.0455470e-02, -1.9490144e-02, -1.8388508e-02,
    -1.7185517e-02, -1.5888585e-02, -1.4534087e-02, -1.3130317e-02, -1.1712368e-02, -1.0286914e-02, -8.8856302e-03, -7.5117790e-03,
    -6.1922798e-03, -4.9260523e-03, -3.7348001e-03, -2.6130254e-03, -1.5775555e-03, -6.1911547e-04, 2.4940309e-04, 1.0399380e-03,
    1.7422614e-03, 2.3696722e-03, 2.9132899e-03, 3.3865608e-03, 3.7808443e-03, 4.1088273e-03, 4.3613882e-03, 4.5499865e-03,
    4.6647667e-03, 4.7159624e-03, 4.6931797e-03, 4.6058327e-03, 4.4435300e-03, 4.2155408e-03, 3.9122010e-03, 3.5434008e-03,
    3.1009288e-03, 2.5959742e-03, 2.0223346e-03, 1.3929369e-03, 7.0385030e-04, -3.0156781e-05, -8.1083718e-04, -1.6218397e-03,
    -2.4631827e-03, -3.3175123e-03, -4.1838344e-03, -5.0445982e-03, -5.8986800e-03, -6.7292301e-03, -7.5358983e-03, -8.3033830e-03,
    -9.0328918e-03, -9.7113379e-03, -1.0342037e-02, -1.0914511e-02, -1.1434430e-02, -1.1893994e-02, -1.2301148e-02, -1.2650527e-02,
    -1.2951977e-02, -1.3202061e-02, -1.3411926e-02, -1.3579382e-02, -1.3716159e-02, -1.3820563e-02, -1.3904174e-02, -1.3965087e-02,
    -1.4014091e-02, -1.4048492e-02, -1.4077815e-02, -1.4098203e-02, -1.4117655e-02, -1.4131003e-02, -1.4144695e-02, -1.4152318e-02,
    -1.4158942e-02, -1.4157165e-02, -1.4151011e-02, -1.4132464e-02, -1.4104921e-02, -1.4060186e-02, -1.4001467e-02, -1.3920808e-02,
    -1.3821625e-02, -1.3696550e-02, -1.3549516e-02, -1.3373985e-02, -1.3174594e-02, -1.2945757e-02, -1.2692882e-02, -1.2411333e-02,
    -1.2107246e-02, -1.1776843e-02, -1.1426857e-02, -1.1054207e-02, -1.0666047e-02, -1.0259802e-02, -9.8428574e-03, -9.4129526e-03,
    -8.9775291e-03, -8.5344747e-03, -8.0911446e-03, -7.6454492e-03, -7.2045558e-03, -6.7663119e-03, -6.3376344e-03, -5.9162563e-03,
    -5.5088087e-03, -5.1128794e-03, -4.7347917e-03, -4.3719627e-03, -4.0303835e-03, -3.7072674e-03, -3.4082364e-03, -3.1302503e-03,
    -2.8785066e-03, -2.6496445e-03, -2.4483662e-03, -2.2709112e-03, -2.1214090e-03, -1.9956197e-03, -1.8970293e-03, -1.8208546e-03,
    -1.7698902e-03, -1.7387756e-03, -1.7296040e-03, -1.7364479e-03, -1.7607376e-03, -1.7960409e-03, -1.8432167e-03, -1.8954438e-03,
    -1.9531533e-03, -2.0092976e-03, -2.0640652e-03, -2.1103804e-03, -2.1484009e-03, -2.1712389e-03, -2.1792414e-03, -2.1659227e-03,
    -2.1320272e-03, -2.0716635e-03, -1.9861507e-03, -1.8703459e-03, -1.7262748e-03, -1.5496454e-03, -1.3432664e-03, -1.1037416e-03,
    -8.3468020e-04, -5.3356788e-04, -2.0477478e-04, 1.5339864e-04, 5.3591004e-04, 9.4375564e-04, 1.3713478e-03, 1.8191223e-03,
    2.2810981e-03, 2.7573115e-03, 3.2415509e-03, 3.7336190e-03, 4.2272353e-03, 4.7221278e-03, 5.2120974e-03, 5.6969405e-03,
    6.1706709e-03, 6.6332747e-03, 7.0790861e-03, 7.5083780e-03, 7.9158872e-03, 8.3022444e-03, 8.6626465e-03, 8.9981289e-03,
    9.3043824e-03, 9.5828715e-03, 9.8297941e-03, 1.0047049e-02, 1.0231336e-02, 1.0384976e-02, 1.0505151e-02, 1.0594578e-02,
    1.0650884e-02, 1.0677145e-02, 1.0671392e-02, 1.0637008e-02, 1.0572372e-02, 1.0481119e-02, 1.0361913e-02, 1.0218582e-02,
    1.0050008e-02, 9.8601413e-03, 9.6480193e-03, 9.4176503e-03, 9.1681574e-03, 8.9035450e-03, 8.6229628e-03, 8.3303547e-03,
    8.0248447e-03, 7.7102704e-03, 7.3856886e-03, 7.0547971e-03, 6.7165574e-03, 6.3745068e-03, 6.0274976e-03, 5.6789006e-03,
    5.3274577e-03, 4.9763797e-03, 4.6243094e-03, 4.2743146e-03, 3.9249596e-03, 3.5791938e-03, 3.2355287e-03, 2.8968239e-03,
    2.5615658e-03, 2.2325524e-03, 1.9082709e-03, 1.5914815e-03, 1.2806928e-03, 9.7864458e-04, 6.8387853e-04, 3.9912241e-04,
    1.2295337e-04, -1.4191492e-04, -3.9687771e-04, -6.3924743e-04, -8.7040920e-04, -1.0877224e-03, -1.2925874e-03, -1.4824382e-03,
    -1.6587213e-03, -1.8189771e-03, -1.9647317e-03, -2.0936647e-03, -2.2074148e-03, -2.3038320e-03, -2.3846968e-03, -2.4480557e-03,
    -2.4958549e-03, -2.5263561e-03, -2.5416866e-03, -2.5403333e-03, -2.5246103e-03, -2.4932298e-03, -2.4486881e-03, -2.3899123e-03,
    -2.3195657e-03, -2.2367699e-03, -2.1443304e-03, -2.0415332e-03, -1.9312928e-03, -1.8130218e-03, -1.6897030e-03, -1.5608317e-03,
    -1.4294138e-03, -1.2949794e-03, -1.1605091e-03, -1.0255184e-03, -8.9291372e-04, -7.6214748e-04, -6.3600503e-04, -5.1383025e-04,
    -3.9824498e-04, -2.8844440e-04, -1.8685078e-04, -9.2477876e-05, -7.5205525e-06, 6.9212537e-05, 1.3577215e-04, 1.9356820e-04,
    2.4090469e-04, 2.7941272e-04, 3.0764615e-04, 3.2744895e-04, 3.3761068e-04, 3.4016935e-04, 3.3412608e-04, 3.2168470e-04,
    3.0202502e-04, 2.7748059e-04, 2.4737017e-04, 2.1411503e-04, 1.7712832e-04, 1.3887338e-04, 9.8810771e-05, 5.9399027e-05,
    2.0099112e-05, -1.6680967e-05, -5.1524542e-05, -8.2116432e-05, -1.0912451e-04, -1.3036334e-04, -1.4661936e-04, -1.5586682e-04,
    -1.5903712e-04, -1.5428609e-04, -1.4270801e-04, -1.2265341e-04, -9.5388541e-05, -5.9462935e-05, -1.6315125e-05, 3.5310565e-05,
    9.3811146e-05, 1.6025946e-04, 2.3290314e-04, 3.1265079e-04, 3.9762171e-04, 4.8858413e-04, 5.8355465e-04, 6.8318877e-04,
    7.8542896e-04, 8.9084787e-04, 9.9734388e-04, 1.1054373e-03, 1.2130123e-03, 1.3205666e-03, 1.4259990e-03, 1.5298121e-03,
    1.6299452e-03, 1.7269306e-03, 1.8187707e-03, 1.9060485e-03, 1.9868475e-03, 2.0618180e-03, 2.1291390e-03, 2.1895398e-03,
    2.2413044e-03, 2.2852488e-03, 2.3197671e-03, 2.3457653e-03, 2.3617489e-03, 2.3687138e-03, 2.3652745e-03, 2.3525138e-03,
    2.3291505e-03, 2.2963485e-03, 2.2529246e-03, 2.2001168e-03, 2.1368320e-03, 2.0643745e-03, 1.9817333e-03, 1.8902713e-03,
    1.7890517e-03, 1.6782701e-03, 1.5563511e-03, 1.4256021e-03, 1.2861743e-03, 1.1405879e-03, 9.8921991e-04, 8.3472229e-04,
    6.7762990e-04, 5.2063783e-04, 3.6436396e-04, 2.1145386e-04, 6.2530140e-05, -7.9903518e-05, -2.1529748e-04, -3.4137799e-04,
    -4.5774166e-04, -5.6242411e-04, -6.5523302e-04, -7.3458019e-04, -8.0053677e-04, -8.5194110e-04, -8.8916431e-04, -9.1150170e-04,
    -9.1964194e-04, -9.1334531e-04, -8.9361463e-04, -8.6065916e-04, -8.1577061e-04, -7.5956721e-04, -6.9358301e-04, -6.1878263e-04,
    -5.3687679e-04, -4.4909446e-04, -3.5724208e-04, -2.6271617e-04, -1.6732786e-04, -7.2535654e-05, 1.9939478e-05, 1.0868438e-04,
    1.9215997e-04, 2.6910039e-04, 3.3823003e-04, 3.9851983e-04, 4.4902277e-04, 4.8901753e-04, 5.1792915e-04, 5.3539169e-04,
];

pub const FLUTE_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    6.2873465e-01, 6.4452589e-01, 2.7637697e-01, 6.2315907e-02, -1.4252330e-02, -9.0962423e-03, -2.8577950e-03, -7.0410940e-03,
    -3.0881180e-02, -5.8404737e-02, -8.6324376e-02, -1.0332590e-01, -1.1021958e-01, -1.0369088e-01, -8.9406884e-02, -6.9264092e-02,
    -5.0322300e-02, -3.4656616e-02, -2.6383121e-02, -2.4301427e-02, -2.8423735e-02, -3.4955223e-02, -4.2285552e-02, -4.7088359e-02,
    -4.9118050e-02, -4.7426356e-02, -4.3778315e-02, -3.8860334e-02, -3.4859903e-02, -3.2141853e-02, -3.1695469e-02, -3.2619820e-02,
    -3.4679119e-02, -3.6413747e-02, -3.7539991e-02, -3.7223694e-02, -3.6002755e-02, -3.3959259e-02, -3.2170297e-02, -3.0894177e-02,
    -3.0842611e-02, -3.1645559e-02, -3.3199123e-02, -3.4498661e-02, -3.5053256e-02, -3.3923867e-02, -3.1009504e-02, -2.6064802e-02,
    -1.9717267e-02, -1.2390901e-02, -5.1031176e-03, 1.6009362e-03, 6.9096986e-03, 1.0663041e-02, 1.2561865e-02, 1.2907682e-02,
    1.1780040e-02, 9.6777951e-03, 6.7518598e-03, 3.4383747e-03, -2.0401242e-04, -3.8500306e-03, -7.4930697e-03, -1.0832077e-02,
    -1.3834766e-02, -1.6191515e-02, -1.7876660e-02, -1.8657253e-02, -1.8626421e-02, -1.7726023e-02, -1.6220355e-02, -1.4209957e-02,
    -1.2047433e-02, -9.8583902e-03, -7.9325257e-03, -6.2843012e-03, -5.0500383e-03, -4.1025436e-03, -3.4561887e-03, -2.9198381e-03,
    -2.4881450e-03, -2.0055346e-03, -1.5234471e-03, -9.6120086e-04, -4.2819508e-04, 1.1234202e-04, 5.4175827e-04, 9.0542412e-04,
    1.1180285e-03, 1.2595709e-03, 1.2848627e-03, 1.3002401e-03, 1.2825978e-03, 1.3442839e-03, 1.4658768e-03, 1.7522582e-03,
    2.1778836e-03, 2.8323853e-03, 3.6749461e-03, 4.7683686e-03, 6.0421569e-03, 7.5179208e-03, 9.0843349e-03, 1.0718486e-02,
    1.2275317e-02, 1.3706575e-02, 1.4862963e-02, 1.5707559e-02, 1.6125041e-02, 1.6124368e-02, 1.5649716e-02, 1.4769475e-02,
    1.3487324e-02, 1.1918876e-02, 1.0105215e-02, 8.1812651e-03, 6.1954056e-03, 4.2733753e-03, 2.4462633e-03, 8.1177583e-04,
    -6.2914585e-04, -1.8136061e-03, -2.7724130e-03, -3.4744521e-03, -3.9757005e-03, -4.2672447e-03, -4.4186901e-03, -4.4304614e-03,
    -4.3728019e-03, -4.2431907e-03, -4.1021713e-03, -3.9365493e-03, -3.7927965e-03, -3.6459570e-03, -3.5304627e-03, -3.4138067e-03,
    -3.3239121e-03, -3.2262939e-03, -3.1471603e-03, -3.0532146e-03, -2.9703491e-03, -2.8660522e-03, -2.7643007e-03, -2.6311098e-03,
    -2.4865068e-03, -2.2937542e-03, -2.0690057e-03, -1.7742877e-03, -1.4249005e-03, -9.8574358e-04, -4.7611316e-04, 1.3130315e-04,
    8.0869629e-04, 1.5721040e-03, 2.3830684e-03, 3.2459606e-03, 4.1130653e-03, 4.9803353e-03, 5.7956268e-03, 6.5526470e-03,
    7.2017936e-03, 7.7418341e-03, 8.1326713e-03, 8.3842512e-03, 8.4706528e-03, 8.4159059e-03, 8.2090938e-03, 7.8871115e-03,
    7.4508563e-03, 6.9453215e-03, 6.3772613e-03, 5.7932264e-03, 5.1991954e-03, 4.6371405e-03, 4.1070003e-03, 3.6421556e-03,
    3.2338634e-03, 2.9057447e-03, 2.6405363e-03, 2.4534616e-03, 2.3209865e-03, 2.2528290e-03, 2.2223624e-03, 2.2370325e-03,
    2.2701174e-03, 2.3294208e-03, 2.3902238e-03, 2.4622538e-03, 2.5237917e-03, 2.5870195e-03, 2.6333288e-03, 2.6771960e-03,
    2.7027506e-03, 2.7263065e-03, 2.7342115e-03, 2.7441048e-03, 2.7440104e-03, 2.7523404e-03, 2.7581618e-03, 2.7799483e-03,
    2.8069610e-03, 2.8567802e-03, 2.9177860e-03, 3.0055530e-03, 3.1064696e-03, 3.2331172e-03, 3.3690937e-03, 3.5235019e-03,
    3.6770232e-03, 3.8355992e-03, 3.9777436e-03, 4.1074268e-03, 4.2025419e-03, 4.2669277e-03, 4.2798422e-03, 4.2470144e-03,
    4.1509555e-03, 4.0009299e-03, 3.7839603e-03, 3.5136547e-03, 3.1818265e-03, 2.8061883e-03, 2.3825916e-03, 1.9316722e-03,
    1.4517800e-03, 9.6471463e-04, 4.6944657e-04, -1.2910522e-05, -4.8449218e-04, -9.2635754e-04, -1.3429436e-03, -1.7183210e-03,
    -2.0597139e-03, -2.3543283e-03, -2.6119902e-03, -2.8225774e-03, -2.9978574e-03, -3.1295716e-03, -3.2305575e-03, -3.2935288e-03,
    -3.3315500e-03, -3.3375371e-03, -3.3241296e-03, -3.2839108e-03, -3.2287007e-03, -3.1504778e-03, -3.0601011e-03, -2.9489076e-03,
    -2.8268653e-03, -2.6848187e-03, -2.5320760e-03, -2.3592758e-03, -2.1754106e-03, -1.9712888e-03, -1.7559928e-03, -1.5209068e-03,
    -1.2756048e-03, -1.0124083e-03, -7.4169610e-04, -4.5695701e-04, -1.6951278e-04, 1.2596255e-04, 4.1730539e-04, 7.0889261e-04,
    9.8807405e-04, 1.2587506e-03, 1.5083437e-03, 1.7409047e-03, 1.9445767e-03, 2.1242087e-03, 2.2692610e-03, 2.3859001e-03,
    2.4653066e-03, 2.5152365e-03, 2.5287064e-03, 2.5150258e-03, 2.4688547e-03, 2.4007305e-03, 2.3065090e-03, 2.1974248e-03,
    2.0699390e-03, 1.9353751e-03, 1.7901990e-03, 1.6452693e-03, 1.4965658e-03, 1.3540832e-03, 1.2130127e-03, 1.0822928e-03,
    9.5623471e-04, 8.4273205e-04, 7.3530979e-04, 6.4098620e-04, 5.5271988e-04, 4.7691312e-04, 4.0623169e-04, 3.4674037e-04,
    2.9107347e-04, 2.4519766e-04, 2.0191663e-04, 1.6726182e-04, 1.3432030e-04, 1.0925907e-04, 8.5470171e-05, 6.9238069e-05,
    5.4199806e-05, 4.6667938e-05, 4.0406085e-05, 4.1621688e-05, 4.4059115e-05, 5.3677354e-05, 6.4063457e-05, 8.0809992e-05,
    9.7250904e-05, 1.1855174e-04, 1.3776769e-04, 1.5965614e-04, 1.7705284e-04, 1.9441172e-04, 2.0449035e-04, 2.1161696e-04,
    2.0867193e-04, 2.0007783e-04, 1.7906088e-04, 1.5035763e-04, 1.0773983e-04, 5.6432285e-05, -9.1132859e-06, -8.3091419e-05,
    -1.7032979e-04, -2.6445070e-04, -3.6962280e-04, -4.7900280e-04, -5.9625081e-04, -7.1423983e-04, -8.3633004e-04, -9.5533123e-04,
    -1.0745301e-03, -1.1868913e-03, -1.2958328e-03, -1.3946534e-03, -1.4870546e-03, -1.5667863e-03, -1.6379172e-03, -1.6946944e-03,
    -1.7415679e-03, -1.7732633e-03, -1.7945693e-03, -1.8006239e-03, -1.7964748e-03, -1.7775819e-03, -1.7491585e-03, -1.7068928e-03,
    -1.6560782e-03, -1.5925528e-03, -1.5216264e-03, -1.4392358e-03, -1.3506726e-03, -1.2519512e-03, -1.1483400e-03, -1.0359363e-03,
    -9.2000236e-04, -7.9674158e-04, -6.7143845e-04, -5.4042988e-04, -4.0904920e-04, -2.7378571e-04, -1.4003326e-04, -4.4324674e-06,
    1.2757484e-04, 2.5922484e-04, 3.8506866e-04, 5.0827545e-04, 6.2345636e-04, 7.3379220e-04, 8.3403875e-04, 9.2747855e-04,
    1.0091009e-03, 1.0823769e-03, 1.1426073e-03, 1.1935199e-03, 1.2307801e-03, 1.2584102e-03, 1.2724584e-03, 1.2772423e-03,
    1.2691725e-03, 1.2528251e-03, 1.2249191e-03, 1.1902213e-03, 1.1456791e-03, 1.0961637e-03, 1.0387588e-03, 9.7834834e-04,
    9.1206200e-04, 8.4471259e-04, 7.7339912e-04, 7.0279803e-04, 6.2992257e-04, 5.5927129e-04, 4.8774150e-04, 4.1963685e-04,
    3.5173177e-04, 2.8813886e-04, 2.2552061e-04, 1.6781693e-04, 1.1159999e-04, 6.0662171e-05, 1.1510159e-05, -3.2186152e-05,
    -7.3963707e-05, -1.1025539e-04, -1.4462682e-04, -1.7360179e-04, -2.0076776e-04, -2.2273529e-04, -2.4311356e-04, -2.5860108e-04,
    -2.7283203e-04, -2.8259539e-04, -2.9155279e-04, -2.9658314e-04, -3.0137293e-04, -3.0288364e-04, -3.0481580e-04, -3.0419712e-04,
    -3.0472194e-04, -3.0345868e-04, -3.0406690e-04, -3.0362310e-04, -3.0571824e-04, -3.0740133e-04, -3.1216032e-04, -3.1698330e-04,
    -3.2522563e-04, -3.3378843e-04, -3.4587466e-04, -3.5828417e-04, -3.7406091e-04, -3.8990335e-04, -4.0870452e-04, -4.2707589e-04,
    -4.4778125e-04, -4.6737189e-04, -4.8851466e-04, -5.0773595e-04, -5.2764414e-04, -5.4477951e-04, -5.6173141e-04, -5.7509144e-04,
    -5.8746556e-04, -5.9552835e-04, -6.0193073e-04, -6.0345331e-04, -6.0281083e-04, -5.9690324e-04, -5.8851824e-04, -5.7467900e-04,
    -5.5824664e-04, -5.3636384e-04, -5.1195901e-04, -4.8228529e-04, -4.5032834e-04, -4.1343996e-04, -3.7465135e-04, -3.3140057e-04,
    -2.8675284e-04, -2.3796442e-04, -1.8807980e-04, -1.3502515e-04, -8.2238993e-05, -2.7751767e-05, 2.5033630e-05, 7.8013173e-05,
    1.2789411e-04, 1.7653181e-04, 2.2081587e-04, 2.6259323e-04, 2.9900177e-04, 3.3190768e-04, 3.5875212e-04, 3.8143953e-04,
    3.9775376e-04, 4.0964363e-04, 4.1525544e-04, 4.1657270e-04, 4.1210186e-04, 4.0383452e-04, 3.9061286e-04, 3.7439465e-04,
    3.5431418e-04, 3.3224232e-04, 3.0754807e-04, 2.8195769e-04, 2.5501091e-04, 2.2823456e-04, 2.0127644e-04, 1.7541936e-04,
    1.5036483e-04, 1.2712316e-04, 1.0540870e-04, 8.5950342e-05, 6.8450297e-05, 5.3367305e-05, 4.0382112e-05, 2.9712699e-05,
    2.1022073e-05, 1.4330889e-05, 9.2970458e-06, 5.7961673e-06, 3.4978206e-06, 2.1883662e-06, 1.5654526e-06, 1.3805952e-06,
];

pub const GRAND_PIANO_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    0.407753, 0.657168, 0.122354, -0.171669, 0.173528, 0.231062, -0.018867, 0.042895,
    0.090457, -0.137818, -0.165902, -0.038280, -0.122953, -0.164172, -0.051823, -0.095509,
    -0.188974, -0.138796, -0.128600, -0.153295, -0.086649, -0.066810, -0.103994, -0.071223,
    -0.050821, -0.059477, -0.016353, -0.010843, -0.038925, 0.008389, 0.029783, -0.007080,
    0.026323, 0.051413, 0.003157, 0.019734, 0.055913, 0.009481, 0.005098, 0.046835,
    0.017425, 0.002011, 0.033465, 0.007202, -0.015133, 0.016771, 0.009837, 0.001385,
    0.039389, 0.033715, 0.011620, 0.035112, 0.019603, -0.022291, -0.009868, -0.009611,
    -0.033085, -0.009904, -0.001968, -0.034321, -0.026428, -0.012572, -0.029302, -0.014383,
    0.004432, -0.009086, 0.002783, 0.014185, -0.012082, -0.006761, 0.013821, -0.006592,
    -0.006169, 0.013224, -0.010963, -0.016734, 0.013868, 0.001767, -0.013670, 0.011728,
    0.010116, -0.005954, 0.009549, 0.005554, -0.012514, 0.003271, 0.008721, -0.005965,
    0.002317, 0.003672, -0.010368, -0.000658, 0.004086, -0.006735, 0.008120, 0.019415,
    0.004365, 0.008316, 0.019820, 0.012146, 0.017505, 0.024539, 0.007249, 0.002066,
    0.008531, -0.001925, -0.003313, 0.003999, -0.005908, -0.005297, 0.006220, -0.004001,
    -0.007755, 0.006212, -0.000002, -0.008814, 0.000014, -0.005352, -0.014065, -0.002643,
    -0.001590, -0.011700, -0.006864, -0.003831, -0.007974, -0.003953, -0.004368, -0.007281,
    0.001090, 0.003516, 0.000982, 0.008912, 0.009402, 0.004035, 0.012033, 0.012611,
    0.002278, 0.006545, 0.009106, -0.000485, 0.002227, 0.006056, -0.001636, 0.001953,
    0.007367, -0.000786, 0.000494, 0.006156, -0.000447, 0.002656, 0.010934, 0.003015,
    0.002151, 0.011389, 0.005107, 0.000739, 0.007764, 0.002301, -0.003327, 0.003388,
    0.000388, -0.005391, -0.000644, -0.002495, -0.004944, 0.001705, -0.001792, -0.006891,
    0.000813, -0.000732, -0.006937, 0.000377, -0.001156, -0.009801, -0.001425, 0.000683,
    -0.011618, -0.008129, -0.001969, -0.009698, -0.007393, -0.001822, -0.009063, -0.006401,
    0.002583, -0.002553, -0.003133, 0.003466, -0.001019, -0.001520, 0.004289, -0.002855,
    -0.006499, 0.001974, 0.000192, -0.003521, 0.002873, 0.001857, -0.001222, 0.005151,
    0.004115, -0.001047, 0.003869, 0.005054, 0.001543, 0.004250, 0.001786, -0.002824,
    0.003194, 0.003947, -0.002100, 0.002865, 0.006186, 0.000700, 0.003937, 0.006891,
    -0.000696, -0.000566, 0.003934, -0.001499, -0.003618, -0.000283, -0.003579, -0.005096,
    -0.002598, -0.005703, -0.007017, -0.004128, -0.005424, -0.004566, -0.000682, -0.002505,
    -0.002374, 0.001991, 0.000241, -0.001135, 0.002421, 0.001090, -0.000429, 0.002856,
    0.001686, 0.000033, 0.003459, 0.003204, 0.002609, 0.006477, 0.004587, 0.001307,
    0.005258, 0.005168, 0.001640, 0.005081, 0.005756, 0.001800, 0.004589, 0.005823,
    0.000506, 0.000821, 0.002870, -0.000532, -0.001252, -0.000924, -0.003641, -0.002276,
    -0.000870, -0.004107, -0.003108, -0.001013, -0.003557, -0.001703, 0.000812, -0.003698,
    -0.003384, 0.001177, -0.002015, -0.003596, 0.000206, -0.001996, -0.003464, 0.000519,
    -0.001758, -0.004746, -0.000931, -0.001798, -0.005208, -0.002672, -0.003424, -0.005906,
    -0.001539, -0.000990, -0.005029, -0.001598, 0.001241, -0.001794, -0.000003, 0.002217,
    -0.000649, 0.001015, 0.004189, 0.001968, 0.002381, 0.004684, 0.002940, 0.003523,
    0.005036, 0.002046, 0.002176, 0.004280, 0.000851, -0.000339, 0.001788, -0.001411,
    -0.003020, 0.000027, -0.002384, -0.005229, -0.002042, -0.002171, -0.004465, -0.001852,
    -0.001154, -0.002775, -0.000314, 0.000650, -0.001138, 0.000479, 0.001190, -0.000578,
    0.000943, 0.001696, -0.000664, 0.000041, 0.001114, -0.000627, 0.000159, 0.001642,
    0.000366, 0.001051, 0.002524, 0.001147, 0.000999, 0.001877, 0.001063, 0.001890,
    0.002765, 0.000798, 0.001051, 0.002675, 0.001006, 0.000733, 0.002412, 0.000841,
    0.000201, 0.002285, 0.001021, -0.000790, 0.000706, 0.000544, -0.000835, -0.000308,
    -0.001226, -0.002565, -0.001453, -0.001622, -0.002738, -0.001809, -0.001802, -0.002148,
    -0.000453, -0.000776, -0.002229, -0.000434, 0.000399, -0.000960, 0.000133, 0.000877,
    -0.000349, 0.000765, 0.001457, -0.000403, 0.000227, 0.001548, 0.000350, 0.000981,
    0.002126, 0.000444, 0.000822, 0.002600, 0.000936, 0.000332, 0.001975, 0.000686,
    -0.000308, 0.001159, 0.000061, -0.001289, 0.000296, 0.000170, -0.000911, 0.000351,
    0.000397, -0.000418, 0.000774, 0.000583, -0.000564, 0.000605, 0.000538, -0.000910,
    0.000101, 0.000203, -0.001513, -0.000553, 0.000226, -0.001355, -0.000745, 0.000283,
    -0.001165, -0.000811, 0.000506, -0.000730, -0.000822, 0.000435, -0.000530, -0.000782,
    0.000323, -0.000689, -0.001125, 0.000200, -0.000501, -0.001177, 0.000085, -0.000314,
    -0.001062, 0.000128, -0.000093, -0.001019, 0.000032, 0.000150, -0.000721, 0.000003,
    -0.000002, -0.000851, -0.000002, 0.000190, -0.000761, -0.000048, 0.000298, -0.000622,
    0.000056, 0.000522, -0.000516, 0.000071, 0.000846, -0.000241, -0.000099, 0.000735,
    -0.000118, -0.000098, 0.000725, -0.000103, -0.000304, 0.000539, -0.000083, -0.000349,
    0.000439, -0.000101, -0.000380, 0.000462, -0.000058, -0.000518, 0.000335, -0.000045,
    -0.000608, 0.000220, -0.000070, -0.000751, 0.000113, 0.000060, -0.000726, 0.000004,
    0.000119, -0.000659, -0.000009, 0.000230, -0.000556, -0.000031, 0.000345, -0.000343,
    -0.000003, 0.000323, -0.000314, -0.000062, 0.000313, -0.000214, -0.000085, 0.000286,
    -0.000078, -0.000035, 0.000252, -0.000005, -0.000016, 0.000200, 0.000054, 0.000011,
    0.000123, 0.000050, 0.000020, 0.000068, 0.000043, 0.000034, 0.000046, 0.000043,
];

pub const GUITAR_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    5.7362600e-01, 6.7119382e-01, 3.7723806e-01, 1.4457905e-01, 2.0878614e-02, -6.3470803e-03, -1.1251070e-03, 1.5092268e-02,
    2.2103989e-02, 2.4034039e-02, 1.8066784e-02, 1.0480960e-02, -2.5019227e-04, -1.0103390e-02, -2.0515406e-02, -2.8575290e-02,
    -3.5428327e-02, -3.8978133e-02, -4.0465843e-02, -3.8699401e-02, -3.5237942e-02, -2.9646397e-02, -2.3661037e-02, -1.7219582e-02,
    -1.1901648e-02, -7.5907459e-03, -5.4037092e-03, -4.8850796e-03, -6.5689458e-03, -9.6162674e-03, -1.4089987e-02, -1.8942093e-02,
    -2.4036305e-02, -2.8392508e-02, -3.1968348e-02, -3.4083625e-02, -3.4972219e-02, -3.4336405e-02, -3.2694646e-02, -3.0045950e-02,
    -2.7054302e-02, -2.3825088e-02, -2.0972602e-02, -1.8517619e-02, -1.6876748e-02, -1.5883128e-02, -1.5719097e-02, -1.6047766e-02,
    -1.6891805e-02, -1.7851485e-02, -1.8920510e-02, -1.9762679e-02, -2.0454662e-02, -2.0800022e-02, -2.0996955e-02, -2.0981171e-02,
    -2.1028064e-02, -2.1128227e-02, -2.1541721e-02, -2.2216184e-02, -2.3311647e-02, -2.4669270e-02, -2.6318681e-02, -2.7997494e-02,
    -2.9643122e-02, -3.0954258e-02, -3.1860702e-02, -3.2112669e-02, -3.1719155e-02, -3.0551762e-02, -2.8745283e-02, -2.6308804e-02,
    -2.3489237e-02, -2.0390448e-02, -1.7307476e-02, -1.4360424e-02, -1.1810617e-02, -9.7174256e-03, -8.2462633e-03, -7.3533138e-03,
    -7.0901524e-03, -7.3156106e-03, -7.9957084e-03, -8.9366783e-03, -1.0074718e-02, -1.1221917e-02, -1.2339722e-02, -1.3290869e-02,
    -1.4093155e-02, -1.4674386e-02, -1.5107262e-02, -1.5368634e-02, -1.5559841e-02, -1.5674174e-02, -1.5808215e-02, -1.5941421e-02,
    -1.6142684e-02, -1.6363758e-02, -1.6642400e-02, -1.6908438e-02, -1.7182067e-02, -1.7389257e-02, -1.7552431e-02, -1.7611591e-02,
    -1.7605134e-02, -1.7494454e-02, -1.7334518e-02, -1.7101870e-02, -1.6856636e-02, -1.6575606e-02, -1.6308474e-02, -1.6018169e-02,
    -1.5733835e-02, -1.5399708e-02, -1.5025907e-02, -1.4545463e-02, -1.3962256e-02, -1.3214267e-02, -1.2316814e-02, -1.1229499e-02,
    -9.9928322e-03, -8.5968957e-03, -7.1104455e-03, -5.5506728e-03, -4.0053549e-03, -2.5045624e-03, -1.1376450e-03, 7.1386246e-05,
    1.0498482e-03, 1.7956535e-03, 2.2646038e-03, 2.4834901e-03, 2.4381341e-03, 2.1806829e-03, 1.7189822e-03, 1.1193620e-03,
    3.9858949e-04, -3.7625723e-04, -1.1920398e-03, -1.9913655e-03, -2.7724250e-03, -3.4920099e-03, -4.1611132e-03, -4.7494427e-03,
    -5.2775538e-03, -5.7235419e-03, -6.1126327e-03, -6.4266756e-03, -6.6918450e-03, -6.8911601e-03, -7.0504738e-03, -7.1537785e-03,
    -7.2272559e-03, -7.2568553e-03, -7.2700422e-03, -7.2551678e-03, -7.2407169e-03, -7.2162640e-03, -7.2093457e-03, -7.2081336e-03,
    -7.2363394e-03, -7.2779369e-03, -7.3505847e-03, -7.4326915e-03, -7.5356802e-03, -7.6334422e-03, -7.7334569e-03, -7.8083653e-03,
    -7.8656665e-03, -7.8809214e-03, -7.8656192e-03, -7.8015107e-03, -7.7063306e-03, -7.5689534e-03, -7.4129188e-03, -7.2324074e-03,
    -7.0538148e-03, -6.8728126e-03, -6.7144177e-03, -6.5715241e-03, -6.4639319e-03, -6.3786678e-03, -6.3282860e-03, -6.2930870e-03,
    -6.2787612e-03, -6.2603724e-03, -6.2391927e-03, -6.1881461e-03, -6.1075689e-03, -5.9717657e-03, -5.7834491e-03, -5.5211416e-03,
    -5.1921685e-03, -4.7807856e-03, -4.2997474e-03, -3.7391778e-03, -3.1168450e-03, -2.4278682e-03, -1.6938635e-03, -9.1358007e-04,
    -1.1104754e-04, 7.1281504e-04, 1.5329794e-03, 2.3477411e-03, 3.1324034e-03, 3.8857917e-03, 4.5848257e-03, 5.2301418e-03,
    5.8015094e-03, 6.3025504e-03, 6.7169211e-03, 7.0520864e-03, 7.2961751e-03, 7.4607687e-03, 7.5383613e-03, 7.5441660e-03,
    7.4741664e-03, 7.3460062e-03, 7.1576855e-03, 6.9276532e-03, 6.6542442e-03, 6.3551158e-03, 6.0275203e-03, 5.6872011e-03,
    5.3295513e-03, 4.9680250e-03, 4.5961634e-03, 4.2255041e-03, 3.8483924e-03, 3.4753177e-03, 3.0983918e-03, 2.7280262e-03,
    2.3569628e-03, 1.9962284e-03, 1.6396446e-03, 1.2990418e-03, 9.6922945e-04, 6.6250590e-04, 3.7411546e-04, 1.1612721e-04,
    -1.1656967e-04, -3.1293595e-04, -4.7919854e-04, -6.0600136e-04, -7.0120472e-04, -7.5747630e-04, -7.8447393e-04, -7.7686399e-04,
    -7.4591129e-04, -6.8793168e-04, -6.1532553e-04, -5.2547939e-04, -4.3128215e-04, -3.3049057e-04, -2.3576462e-04, -1.4450893e-04,
    -6.8460473e-05, -4.0164366e-06, 3.8593945e-05, 6.4485173e-05, 6.5329131e-05, 4.8026436e-05, 6.2799899e-06, -5.1239297e-05,
    -1.2897408e-04, -2.1680875e-04, -3.1780535e-04, -4.2099743e-04, -5.2876263e-04, -6.3003930e-04, -7.2730597e-04, -8.1017073e-04,
    -8.8192549e-04, -9.3346220e-04, -9.6937911e-04, -9.8219240e-04, -9.7798961e-04, -9.5092622e-04, -9.0844227e-04, -8.4605364e-04,
    -7.7216492e-04, -6.8317872e-04, -5.8794612e-04, -4.8322075e-04, -3.7778608e-04, -2.6827459e-04, -1.6300081e-04, -5.8153416e-05,
    3.8651411e-05, 1.3181096e-04, 2.1446103e-04, 2.9156692e-04, 3.5693419e-04, 4.1597208e-04, 4.6300035e-04, 5.0370752e-04,
    5.3276201e-04, 5.5598350e-04, 5.6826181e-04, 5.7545370e-04, 5.7260714e-04, 5.6559014e-04, 5.4961291e-04, 5.3059051e-04,
    5.0395183e-04, 4.7573455e-04, 4.4166747e-04, 4.0799458e-04, 3.7081657e-04, 3.3664035e-04, 3.0196650e-04, 2.7356202e-04,
    2.4828297e-04, 2.3307158e-04, 2.2500758e-04, 2.3103560e-04, 2.4824418e-04, 2.8333470e-04, 3.3313261e-04, 4.0381381e-04,
    4.9165655e-04, 6.0204367e-04, 7.3046474e-04, 8.8131174e-04, 1.0491388e-03, 1.2372649e-03, 1.4392932e-03, 1.6575271e-03,
    1.8847451e-03, 2.1224300e-03, 2.3627861e-03, 2.6067756e-03, 2.8463624e-03, 3.0823444e-03, 3.3068050e-03, 3.5207316e-03,
    3.7166573e-03, 3.8960577e-03, 4.0521698e-03, 4.1871630e-03, 4.2951283e-03, 4.3790256e-03, 4.4338405e-03, 4.4633147e-03,
    4.4632724e-03, 4.4381440e-03, 4.3844663e-03, 4.3072114e-03, 4.2034652e-03, 4.0785730e-03, 3.9300010e-03, 3.7633068e-03,
    3.5761866e-03, 3.3742782e-03, 3.1553923e-03, 2.9251523e-03, 2.6814078e-03, 2.4297118e-03, 2.1679112e-03, 1.9014619e-03,
    1.6281903e-03, 1.3534449e-03, 1.0750220e-03, 7.9815439e-04, 5.2059460e-04, 2.4744151e-04, -2.3622091e-05, -2.8766347e-04,
    -5.4710968e-04, -7.9723794e-04, -1.0406329e-03, -1.2728278e-03, -1.4966085e-03, -1.7077996e-03, -1.9094141e-03, -2.0975793e-03,
    -2.2755316e-03, -2.4396791e-03, -2.5934437e-03, -2.7334574e-03, -2.8632566e-03, -2.9796128e-03, -3.0860839e-03, -3.1794818e-03,
    -3.2632877e-03, -3.3342587e-03, -3.3957144e-03, -3.4442846e-03, -3.4830727e-03, -3.5085455e-03, -3.5235776e-03, -3.5244821e-03,
    -3.5139376e-03, -3.4881570e-03, -3.4496966e-03, -3.3947580e-03, -3.3258771e-03, -3.2393535e-03, -3.1378172e-03, -3.0177775e-03,
    -2.8820653e-03, -2.7274965e-03, -2.5571868e-03, -2.3683250e-03, -2.1643600e-03, -1.9428808e-03, -1.7076770e-03, -1.4567234e-03,
    -1.1941168e-03, -9.1816566e-04, -6.3320736e-04, -3.3780336e-04, -3.6441877e-05, 2.7215946e-04, 5.8346097e-04, 8.9868914e-04,
    1.2133496e-03, 1.5287052e-03, 1.8403912e-03, 2.1497833e-03, 2.4527120e-03, 2.7507220e-03, 3.0398847e-03, 3.3219499e-03,
    3.5932558e-03, 3.8557761e-03, 4.1061271e-03, 4.3465118e-03, 4.5738239e-03, 4.7904924e-03, 4.9936807e-03, 5.1860334e-03,
    5.3649704e-03, 5.5333363e-03, 5.6887881e-03, 5.8343491e-03, 5.9678870e-03, 6.0925739e-03, 6.2064538e-03, 6.3128081e-03,
    6.4098118e-03, 6.5008063e-03, 6.5840433e-03, 6.6628660e-03, 6.7355409e-03, 6.8053500e-03, 6.8705101e-03, 6.9341797e-03,
    6.9944655e-03, 7.0543465e-03, 7.1117694e-03, 7.1694924e-03, 7.2252686e-03, 7.2816125e-03, 7.3360719e-03, 7.3909170e-03,
    7.4435005e-03, 7.4958709e-03, 7.5452173e-03, 7.5934083e-03, 7.6375189e-03, 7.6792932e-03, 7.7157522e-03, 7.7485787e-03,
    7.7748025e-03, 7.7874499e-03, 7.7749401e-03, 7.7390961e-03, 7.6774138e-03, 7.5921455e-03, 7.4813357e-03, 7.3476848e-03,
    7.1898158e-03, 7.0108484e-03, 6.8099661e-03, 6.5906366e-03, 6.3525439e-03, 6.0993998e-03, 5.8312996e-03, 5.5520766e-03,
    5.2621319e-03, 4.9652915e-03, 4.6621536e-03, 4.3564145e-03, 4.0487663e-03, 3.7426676e-03, 3.4388138e-03, 3.1403367e-03,
    2.8478604e-03, 2.5641215e-03, 2.2896139e-03, 2.0266317e-03, 1.7754960e-03, 1.5380306e-03, 1.3143548e-03, 1.1058127e-03,
    9.1230618e-04, 7.3470577e-04, 5.7269197e-04, 4.2668289e-04, 2.9614325e-04, 1.8107250e-04, 8.0733988e-05, -5.2469273e-06,
    -7.7786559e-05, -1.3757980e-04, -1.8569455e-04, -2.2308412e-04, -2.5093400e-04, -2.7038693e-04, -2.8270624e-04, -2.8914847e-04,
];

pub const VOCAL_CHOIR_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    5.2028644e-01, 6.4259416e-01, 4.0154129e-01, 1.8644920e-01, 5.6405378e-02, 1.2932474e-02, 3.0590442e-03, 5.2833244e-03,
    -9.9837116e-04, -1.3068808e-02, -3.1946043e-02, -4.9577482e-02, -6.4721523e-02, -7.2243201e-02, -7.3121115e-02, -6.5990481e-02,
    -5.4198358e-02, -3.9002708e-02, -2.4710267e-02, -1.3069314e-02, -7.2787174e-03, -7.5468887e-03, -1.4632851e-02, -2.6553912e-02,
    -4.1938896e-02, -5.7611537e-02, -7.1656268e-02, -8.1431898e-02, -8.6115681e-02, -8.4779662e-02, -7.8311733e-02, -6.7443034e-02,
    -5.4179072e-02, -3.9903168e-02, -2.6586109e-02, -1.5156471e-02, -6.7081943e-03, -1.2217101e-03, 1.1767545e-03, 1.2181898e-03,
    -7.3187600e-04, -3.7913180e-03, -7.6336683e-03, -1.1613313e-02, -1.5651319e-02, -1.9357573e-02, -2.2787349e-02, -2.5621848e-02,
    -2.7881740e-02, -2.9219016e-02, -2.9627840e-02, -2.8837660e-02, -2.6993775e-02, -2.4090239e-02, -2.0565112e-02, -1.6717363e-02,
    -1.3194341e-02, -1.0390601e-02, -8.8640406e-03, -8.7674717e-03, -1.0262571e-02, -1.3042805e-02, -1.6794023e-02, -2.0825587e-02,
    -2.4570736e-02, -2.7286309e-02, -2.8538732e-02, -2.7904838e-02, -2.5384241e-02, -2.1052539e-02, -1.5377719e-02, -8.8250095e-03,
    -2.1037530e-03, 4.2353499e-03, 9.5699643e-03, 1.3566981e-02, 1.5925444e-02, 1.6669798e-02, 1.5855550e-02, 1.3803954e-02,
    1.0790715e-02, 7.2527417e-03, 3.4905402e-03, -1.2376828e-04, -3.4103679e-03, -6.1599974e-03, -8.3626119e-03, -9.9761602e-03,
    -1.1130486e-02, -1.1897381e-02, -1.2481052e-02, -1.2997004e-02, -1.3654921e-02, -1.4548481e-02, -1.5832498e-02, -1.7524230e-02,
    -1.9677286e-02, -2.2197252e-02, -2.5017232e-02, -2.7931889e-02, -3.0778532e-02, -3.3290173e-02, -3.5280180e-02, -3.6507816e-02,
    -3.6857361e-02, -3.6204147e-02, -3.4576462e-02, -3.2011261e-02, -2.8692038e-02, -2.4791429e-02, -2.0588080e-02, -1.6303467e-02,
    -1.2209393e-02, -8.4721304e-03, -5.2641799e-03, -2.6268745e-03, -5.9446537e-04, 9.2175356e-04, 1.9982664e-03, 2.7996094e-03,
    3.4407362e-03, 4.0824069e-03, 4.8014996e-03, 5.6909453e-03, 6.7445900e-03, 7.9655636e-03, 9.2660268e-03, 1.0581765e-02,
    1.1782060e-02, 1.2784696e-02, 1.3469341e-02, 1.3786938e-02, 1.3671226e-02, 1.3138735e-02, 1.2195888e-02, 1.0928842e-02,
    9.4065379e-03, 7.7621828e-03, 6.0947403e-03, 4.5454615e-03, 3.2014115e-03, 2.1710001e-03, 1.4931463e-03, 1.2151915e-03,
    1.3101708e-03, 1.7588107e-03, 2.4752636e-03, 3.3924815e-03, 4.3943063e-03, 5.4012458e-03, 6.3050389e-03, 7.0507978e-03,
    7.5700060e-03, 7.8557668e-03, 7.8918466e-03, 7.7200996e-03, 7.3658943e-03, 6.8995375e-03, 6.3608676e-03, 5.8183097e-03,
    5.2963870e-03, 4.8360525e-03, 4.4279725e-03, 4.0761149e-03, 3.7374815e-03, 3.3885326e-03, 2.9697483e-03, 2.4525446e-03,
    1.7857092e-03, 9.5983339e-04, -4.7222799e-05, -1.2105911e-03, -2.5154500e-03, -3.9025581e-03, -5.3276230e-03, -6.7110161e-03,
    -7.9978223e-03, -9.1096060e-03, -1.0002924e-02, -1.0620912e-02, -1.0948392e-02, -1.0961788e-02, -1.0679991e-02, -1.0112306e-02,
    -9.3054819e-03, -8.2905780e-03, -7.1275490e-03, -5.8526477e-03, -4.5223531e-03, -3.1629618e-03, -1.8153391e-03, -4.8772930e-04,
    7.9805620e-04, 2.0505863e-03, 3.2616180e-03, 4.4477443e-03, 5.6034204e-03, 6.7417771e-03, 7.8492949e-03, 8.9271202e-03,
    9.9483790e-03, 1.0900638e-02, 1.1745992e-02, 1.2464383e-02, 1.3015718e-02, 1.3383028e-02, 1.3535355e-02, 1.3469501e-02,
    1.3172482e-02, 1.2660950e-02, 1.1942573e-02, 1.1052914e-02, 1.0015885e-02, 8.8786174e-03, 7.6717745e-03, 6.4434341e-03,
    5.2203046e-03, 4.0416592e-03, 2.9223109e-03, 1.8872518e-03, 9.3671950e-04, 8.1599992e-05, -6.8968763e-04, -1.3755135e-03,
    -1.9930394e-03, -2.5430400e-03, -3.0416082e-03, -3.4861835e-03, -3.8875518e-03, -4.2374378e-03, -4.5409529e-03, -4.7856403e-03,
    -4.9740740e-03, -5.0938596e-03, -5.1498064e-03, -5.1342391e-03, -5.0581571e-03, -4.9213432e-03, -4.7421742e-03, -4.5273500e-03,
    -4.3004030e-03, -4.0712606e-03, -3.8638497e-03, -3.6859775e-03, -3.5565974e-03, -3.4765453e-03, -3.4559604e-03, -3.4862348e-03,
    -3.5678191e-03, -3.6834242e-03, -3.8261041e-03, -3.9734325e-03, -4.1154917e-03, -4.2295613e-03, -4.3075528e-03, -4.3307601e-03,
    -4.2963844e-03, -4.1920828e-03, -4.0214671e-03, -3.7784528e-03, -3.4718795e-03, -3.0998930e-03, -2.6740097e-03, -2.1938703e-03,
    -1.6710963e-03, -1.1047013e-03, -5.0496787e-04, 1.3036778e-04, 7.9219075e-04, 1.4831399e-03, 2.1937979e-03, 2.9253829e-03,
    3.6663164e-03, 4.4147547e-03, 5.1557717e-03, 5.8839269e-03, 6.5811700e-03, 7.2394797e-03, 7.8394229e-03, 8.3727320e-03,
    8.8213089e-03, 9.1795060e-03, 9.4333128e-03, 9.5821044e-03, 9.6178018e-03, 9.5459474e-03, 9.3647569e-03, 9.0855294e-03,
    8.7116567e-03, 8.2585070e-03, 7.7325652e-03, 7.1509997e-03, 6.5211317e-03, 5.8598772e-03, 5.1736898e-03, 4.4779808e-03,
    3.7775724e-03, 3.0860857e-03, 2.4068315e-03, 1.7520631e-03, 1.1241668e-03, 5.3464434e-04, -1.4535736e-05, -5.1232932e-04,
    -9.5718049e-04, -1.3388119e-03, -1.6566927e-03, -1.9021658e-03, -2.0767329e-03, -2.1744001e-03, -2.1996620e-03, -2.1499424e-03,
    -2.0331830e-03, -1.8503050e-03, -1.6123721e-03, -1.3230758e-03, -9.9552136e-04, -6.3481052e-04, -2.5455836e-04, 1.4031425e-04,
    5.3720990e-04, 9.3274681e-04, 1.3164416e-03, 1.6872283e-03, 2.0371621e-03, 2.3675728e-03, 2.6728208e-03, 2.9561498e-03,
    3.2135681e-03, 3.4494896e-03, 3.6608217e-03, 3.8524720e-03, 4.0216957e-03, 4.1735053e-03, 4.3052855e-03, 4.4220950e-03,
    4.5215126e-03, 4.6087870e-03, 4.6818548e-03, 4.7462860e-03, 4.8004215e-03, 4.8500814e-03, 4.8937997e-03, 4.9372982e-03,
    4.9788346e-03, 5.0234811e-03, 5.0686318e-03, 5.1181440e-03, 5.1680590e-03, 5.2206610e-03, 5.2704487e-03, 5.3181409e-03,
    5.3569052e-03, 5.3863023e-03, 5.3987433e-03, 5.3933353e-03, 5.3625131e-03, 5.3057338e-03, 5.2162265e-03, 5.0944883e-03,
    4.9351108e-03, 4.7400532e-03, 4.5055310e-03, 4.2350712e-03, 3.9264753e-03, 3.5846844e-03, 3.2088461e-03, 2.8050262e-03,
    2.3734102e-03, 1.9208916e-03, 1.4484262e-03, 9.6351050e-04, 4.6768787e-04, -3.1088553e-05, -5.3081511e-04, -1.0232075e-03,
    -1.5059483e-03, -1.9706077e-03, -2.4147964e-03, -2.8302433e-03, -3.2148570e-03, -3.5609502e-03, -3.8671948e-03, -4.1269694e-03,
    -4.3401824e-03, -4.5017115e-03, -4.6130690e-03, -4.6709064e-03, -4.6785057e-03, -4.6343364e-03, -4.5433723e-03, -4.4057049e-03,
    -4.2277007e-03, -4.0106901e-03, -3.7619906e-03, -3.4836956e-03, -3.1835905e-03, -2.8640624e-03, -2.5329304e-03, -2.1924876e-03,
    -1.8502540e-03, -1.5081505e-03, -1.1731733e-03, -8.4669080e-04, -5.3503004e-04, -2.3888576e-04, 3.6189077e-05, 2.9027157e-04,
    5.1867635e-04, 7.2234300e-04, 8.9753688e-04, 1.0461308e-03, 1.1653890e-03, 1.2581354e-03, 1.3226101e-03, 1.3625175e-03,
    1.3769506e-03, 1.3703184e-03, 1.3423397e-03, 1.2978594e-03, 1.2369196e-03, 1.1644809e-03, 1.0805846e-03, 9.8999530e-04,
    8.9246878e-04, 7.9232941e-04, 6.8885276e-04, 5.8578518e-04, 4.8184213e-04, 3.8016992e-04, 2.7895334e-04, 1.8081304e-04,
    8.3511704e-05, -1.0722279e-05, -1.0440163e-04, -1.9553843e-04, -2.8677272e-04, -3.7621719e-04, -4.6651206e-04, -5.5575614e-04,
    -6.4648864e-04, -7.3670369e-04, -8.2875754e-04, -9.2046317e-04, -1.0139221e-03, -1.1066972e-03, -1.2005710e-03, -1.2927978e-03,
    -1.3847925e-03, -1.4734658e-03, -1.5598491e-03, -1.6405163e-03, -1.7161507e-03, -1.7830545e-03, -1.8416597e-03, -1.8881239e-03,
    -1.9227835e-03, -1.9418297e-03, -1.9456981e-03, -1.9308170e-03, -1.8979250e-03, -1.8438831e-03, -1.7699128e-03, -1.6734628e-03,
    -1.5563648e-03, -1.4152484e-03, -1.2518028e-03, -1.0661058e-03, -8.6277463e-04, -6.4299851e-04, -4.1228061e-04, -1.7262216e-04,
    6.9971351e-05, 3.1307965e-04, 5.5064171e-04, 7.8024817e-04, 9.9623616e-04, 1.1966208e-03, 1.3765473e-03, 1.5348060e-03,
    1.6676740e-03, 1.7749666e-03, 1.8542960e-03, 1.9066230e-03, 1.9309552e-03, 1.9293740e-03, 1.9021921e-03, 1.8524435e-03,
    1.7815168e-03, 1.6931096e-03, 1.5893513e-03, 1.4742369e-03, 1.3502461e-03, 1.2212823e-03, 1.0897894e-03, 9.5922655e-04,
    8.3167441e-04, 7.0988010e-04, 5.9533287e-04, 4.8991532e-04, 3.9441490e-04, 3.0981912e-04, 2.3621822e-04, 1.7378257e-04,
    1.2200359e-04, 8.0393409e-05, 4.8005246e-05, 2.3898511e-05, 6.8765179e-06, -4.2361405e-06, -1.0701840e-05, -1.3729916e-05,
];

pub const HYBRID_BODY_IR_48K: [f32; DEFAULT_IR_TAPS_48K] = [
    6.8775788e-01, 6.4333163e-01, 2.3401040e-01, 4.9706488e-02, 4.3112014e-03, 2.1618401e-02, 2.5261886e-02, 1.9075002e-02,
    -2.2425207e-03, -2.2410733e-02, -4.2624911e-02, -5.3689632e-02, -5.8659695e-02, -5.3748385e-02, -4.4240900e-02, -3.0141947e-02,
    -1.7371008e-02, -6.4578409e-03, -1.2112913e-03, -2.1352030e-04, -4.3271456e-03, -1.0440926e-02, -1.8049296e-02, -2.4280029e-02,
    -2.9269346e-02, -3.1673946e-02, -3.2801744e-02, -3.2416733e-02, -3.2045824e-02, -3.1327649e-02, -3.1022803e-02, -3.0096596e-02,
    -2.8637251e-02, -2.5509581e-02, -2.1017078e-02, -1.4764270e-02, -7.8443386e-03, -6.9501134e-04, 5.1673067e-03, 9.2183074e-03,
    1.0397870e-02, 8.8972711e-03, 4.6098842e-03, -1.4483790e-03, -8.7279670e-03, -1.5966675e-02, -2.2669563e-02, -2.7975537e-02,
    -3.1901498e-02, -3.4167092e-02, -3.5221965e-02, -3.5088857e-02, -3.4294336e-02, -3.2831199e-02, -3.1083987e-02, -2.8936199e-02,
    -2.6682817e-02, -2.4221516e-02, -2.1890120e-02, -1.9674437e-02, -1.7942361e-02, -1.6663479e-02, -1.6077779e-02, -1.5974333e-02,
    -1.6353493e-02, -1.6800075e-02, -1.7156952e-02, -1.6973897e-02, -1.6157463e-02, -1.4441382e-02, -1.1966927e-02, -8.7371433e-03,
    -5.1175071e-03, -1.2813600e-03, 2.3384066e-03, 5.5775195e-03, 8.0986291e-03, 9.8678206e-03, 1.0707875e-02, 1.0726827e-02,
    9.8775854e-03, 8.3589882e-03, 6.1981286e-03, 3.6377905e-03, 7.4438302e-04, -2.2198252e-03, -5.1719710e-03, -7.8582997e-03,
    -1.0218712e-02, -1.2056712e-02, -1.3388183e-02, -1.4120425e-02, -1.4375127e-02, -1.4166881e-02, -1.3697634e-02, -1.3036371e-02,
    -1.2394249e-02, -1.1816817e-02, -1.1453786e-02, -1.1274320e-02, -1.1339302e-02, -1.1540889e-02, -1.1874781e-02, -1.2196518e-02,
    -1.2485667e-02, -1.2609805e-02, -1.2574545e-02, -1.2290686e-02, -1.1809340e-02, -1.1092576e-02, -1.0236104e-02, -9.2451019e-03,
    -8.2465643e-03, -7.2708550e-03, -6.4546032e-03, -5.8280100e-03, -5.5096212e-03, -5.5007829e-03, -5.8752962e-03, -6.5838570e-03,
    -7.6420706e-03, -8.9469456e-03, -1.0464642e-02, -1.2058092e-02, -1.3672494e-02, -1.5170190e-02, -1.6509933e-02, -1.7584561e-02,
    -1.8390838e-02, -1.8867432e-02, -1.9054766e-02, -1.8933614e-02, -1.8576785e-02, -1.7990362e-02, -1.7259907e-02, -1.6396441e-02,
    -1.5479307e-02, -1.4508148e-02, -1.3543613e-02, -1.2565744e-02, -1.1612959e-02, -1.0646659e-02, -9.6883750e-03, -8.6898258e-03,
    -7.6674709e-03, -6.5766479e-03, -5.4422251e-03, -4.2351159e-03, -2.9977193e-03, -1.7215094e-03, -4.6671179e-04, 7.5926056e-04,
    1.8872485e-03, 2.9061323e-03, 3.7518218e-03, 4.4237576e-03, 4.8757528e-03, 5.1279847e-03, 5.1586249e-03, 5.0109410e-03,
    4.6855935e-03, 4.2433481e-03, 3.6986640e-03, 3.1190537e-03, 2.5209097e-03, 1.9666512e-03, 1.4636676e-03, 1.0601674e-03,
    7.4778948e-04, 5.5664879e-04, 4.6169503e-04, 4.7693681e-04, 5.6512225e-04, 7.3065035e-04, 9.3176332e-04, 1.1713891e-03,
    1.4109382e-03, 1.6583940e-03, 1.8830594e-03, 2.1006016e-03, 2.2885829e-03, 2.4686839e-03, 2.6233422e-03, 2.7757685e-03,
    2.9082797e-03, 3.0408231e-03, 3.1515409e-03, 3.2543255e-03, 3.3218633e-03, 3.3623901e-03, 3.3450928e-03, 3.2758841e-03,
    3.1247478e-03, 2.9001290e-03, 2.5776816e-03, 2.1728322e-03, 1.6704466e-03, 1.0952651e-03, 4.4221440e-04, -2.5533140e-04,
    -9.9457985e-04, -1.7369998e-03, -2.4764208e-03, -3.1742173e-03, -3.8260771e-03, -4.3982099e-03, -4.8924246e-03, -5.2830080e-03,
    -5.5799374e-03, -5.7663096e-03, -5.8597648e-03, -5.8505843e-03, -5.7616041e-03, -5.5872532e-03, -5.3523171e-03, -5.0522059e-03,
    -4.7108784e-03, -4.3225240e-03, -3.9088127e-03, -3.4620091e-03, -3.0015384e-03, -2.5183904e-03, -2.0308586e-03, -1.5299991e-03,
    -1.0343475e-03, -5.3619586e-04, -5.5137670e-05, 4.1498893e-04, 8.5376812e-04, 1.2666167e-03, 1.6335699e-03, 1.9609434e-03,
    2.2310475e-03, 2.4529339e-03, 2.6128227e-03, 2.7237817e-03, 2.7767051e-03, 2.7888569e-03, 2.7553482e-03, 2.6965907e-03,
    2.6103339e-03, 2.5181758e-03, 2.4182975e-03, 2.3312257e-03, 2.2534202e-03, 2.2024626e-03, 2.1716063e-03, 2.1744967e-03,
    2.2007072e-03, 2.2600039e-03, 2.3388021e-03, 2.4439075e-03, 2.5597664e-03, 2.6915757e-03, 2.8231845e-03, 2.9594745e-03,
    3.0848024e-03, 3.2046006e-03, 3.3043123e-03, 3.3902265e-03, 3.4489224e-03, 3.4874068e-03, 3.4931246e-03, 3.4734923e-03,
    3.4165364e-03, 3.3299011e-03, 3.2021497e-03, 3.0412849e-03, 2.8366987e-03, 2.5971955e-03, 2.3135340e-03, 1.9959046e-03,
    1.6369845e-03, 1.2488122e-03, 8.2628129e-04, 3.8337540e-04, -8.2942500e-05, -5.5713301e-04, -1.0407944e-03, -1.5176591e-03,
    -1.9888716e-03, -2.4385044e-03, -2.8683386e-03, -3.2638193e-03, -3.6282841e-03, -3.9492916e-03, -4.2322708e-03, -4.4671922e-03,
    -4.6616435e-03, -4.8078503e-03, -4.9152189e-03, -4.9777385e-03, -5.0060489e-03, -4.9952668e-03, -4.9566354e-03, -4.8858070e-03,
    -4.7941148e-03, -4.6773221e-03, -4.5465330e-03, -4.3973947e-03, -4.2406402e-03, -4.0717161e-03, -3.9009395e-03, -3.7235173e-03,
    -3.5493043e-03, -3.3731892e-03, -3.2044515e-03, -3.0375069e-03, -2.8808777e-03, -2.7283048e-03, -2.5873594e-03, -2.4509382e-03,
    -2.3255463e-03, -2.2031894e-03, -2.0893523e-03, -1.9752903e-03, -1.8657106e-03, -1.7514500e-03, -1.6368508e-03, -1.5127963e-03,
    -1.3837614e-03, -1.2411697e-03, -1.0900955e-03, -9.2291004e-04, -7.4561713e-04, -5.5176551e-04, -3.4841513e-04, -1.3030721e-04,
    9.4528006e-05, 3.3033721e-04, 5.6837271e-04, 8.1217984e-04, 1.0526351e-03, 1.2929392e-03, 1.5239403e-03, 1.7488227e-03,
    1.9586981e-03, 2.1569880e-03, 2.3352764e-03, 2.4973927e-03, 2.6355250e-03, 2.7540155e-03, 2.8457375e-03, 2.9156145e-03,
    2.9572617e-03, 2.9762369e-03, 2.9669428e-03, 2.9356124e-03, 2.8774626e-03, 2.7994127e-03, 2.6974783e-03, 2.5792206e-03,
    2.4413697e-03, 2.2920055e-03, 2.1284049e-03, 1.9589597e-03, 1.7812489e-03, 1.6037054e-03, 1.4239198e-03, 1.2500715e-03,
    1.0794733e-03, 9.1978402e-04, 7.6780161e-04, 6.3047151e-04, 5.0393198e-04, 3.9432622e-04, 2.9709776e-04, 2.1760823e-04,
    1.5067441e-04, 1.0098834e-04, 6.2883890e-05, 4.0553041e-05, 2.8028832e-05, 2.9192142e-05, 3.7959425e-05, 5.8076757e-05,
    8.3504241e-05, 1.1799751e-04, 1.5568417e-04, 2.0043593e-04, 2.4663493e-04, 2.9834128e-04, 3.5024781e-04, 4.0664773e-04,
    4.6257592e-04, 5.2258002e-04, 5.8204500e-04, 6.4576984e-04, 7.0947103e-04, 7.7816622e-04, 8.4785250e-04, 9.2369891e-04,
    1.0018967e-03, 1.0876641e-03, 1.1772680e-03, 1.2758473e-03, 1.3796068e-03, 1.4934666e-03, 1.6134323e-03, 1.7440789e-03,
    1.8810992e-03, 2.0286305e-03, 2.1819835e-03, 2.3448171e-03, 2.5120470e-03, 2.6868714e-03, 2.8638557e-03, 3.0458093e-03,
    3.2270413e-03, 3.4100854e-03, 3.5891194e-03, 3.7665368e-03, 3.9365220e-03, 4.1014660e-03, 4.2556917e-03, 4.4017129e-03,
    4.5341040e-03, 4.6556029e-03, 4.7611228e-03, 4.8536992e-03, 4.9286421e-03, 4.9893302e-03, 5.0315004e-03, 5.0588919e-03,
    5.0676722e-03, 5.0619329e-03, 5.0382497e-03, 5.0010329e-03, 4.9472198e-03, 4.8814819e-03, 4.8010486e-03, 4.7107735e-03,
    4.6080899e-03, 4.4979397e-03, 4.3778600e-03, 4.2527802e-03, 4.1202405e-03, 3.9850613e-03, 3.8446957e-03, 3.7037752e-03,
    3.5595970e-03, 3.4165500e-03, 3.2717356e-03, 3.1292778e-03, 2.9860761e-03, 2.8459991e-03, 2.7057675e-03, 2.5690322e-03,
    2.4323821e-03, 2.2993063e-03, 2.1663233e-03, 2.0368253e-03, 1.9073252e-03, 1.7811821e-03, 1.6549624e-03, 1.5320472e-03,
    1.4091039e-03, 1.2895758e-03, 1.1702627e-03, 1.0546937e-03, 9.3981502e-04, 8.2924765e-04, 7.2008110e-04, 6.1601758e-04,
    5.1427081e-04, 4.1826170e-04, 3.2535447e-04, 2.3984875e-04, 1.5957050e-04, 8.8571492e-05, 2.4509939e-05, -2.8937481e-05,
    -7.4347355e-05, -1.0851953e-04, -1.3430219e-04, -1.4903200e-04, -1.5582289e-04, -1.5255742e-04, -1.4256092e-04, -1.2421744e-04,
    -1.0096383e-04, -7.1594562e-05, -3.9523973e-05, -3.8341523e-06, 3.2232883e-05, 6.9441847e-05, 1.0486709e-04, 1.3924477e-04,
    1.7008344e-04, 1.9818718e-04, 2.2157478e-04, 2.4117443e-04, 2.5554132e-04, 2.6573951e-04, 2.7083691e-04, 2.7200444e-04,
    2.6875668e-04, 2.6231152e-04, 2.5253430e-04, 2.4061281e-04, 2.2665239e-04, 2.1173119e-04, 1.9608383e-04, 1.8061005e-04,
    1.6557559e-04, 1.5165387e-04, 1.3906473e-04, 1.2823382e-04, 1.1928331e-04, 1.1239703e-04, 1.0757233e-04, 1.0478128e-04,
];


pub const VIOLIN_ACOUSTIC_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &VIOLIN_BODY_IR_48K,
    attack_pitch_cents: [0.0000, 0.2363, 0.1460, 0.2520, 0.1913, 0.0708, 0.0796, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    attack_noise_burst: [1.2418, 1.1676, 1.0856, 1.0605, 1.0300, 0.9874, 0.8842, 0.8051, 0.7208, 0.6467, 0.5694, 0.5031, 0.4535, 0.3800, 0.2997, 0.2047],
    attack_subharmonic: [0.0066, 0.0072, 0.0020, 0.0015, 0.0033, 0.0020, 0.0000, 0.0009, 0.0016, 0.0010, 0.0000, 0.0001, 0.0003, 0.0002, 0.0001, 0.0000],
    tilt_pp_to_ff: [0.0000, -1.6261, -0.8269, 3.5539, 6.7098, 7.7180, 7.0382, 9.1843, 8.4007, 10.9539, 12.3978, 13.6476, 11.3592, 11.3497, 10.4231, 9.1849],
    residual_lowpass_hz: 4500.0,
    residual_k_max: 6.5,
    residual_sustain_db: -39.5,
    residual_mod_depth: 0.32,
    residual_transient_gain: 0.075,
    residual_bands: [0.2334, 0.1644, 0.8045, 1.0000, 0.7030, 0.2799, 0.4610, 0.3701],
};

pub const CELLO_ACOUSTIC_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &CELLO_BODY_IR_48K,
    attack_pitch_cents: [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, -0.8919, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, -0.1050, -0.0813, 0.0000],
    attack_noise_burst: [0.4545, 0.6366, 0.7089, 0.7335, 0.7953, 0.7882, 0.7369, 0.7266, 0.6531, 0.5970, 0.5468, 0.4800, 0.4155, 0.3561, 0.2997, 0.2152],
    attack_subharmonic: [0.4120, 0.1907, 0.1911, 0.2031, 0.2139, 0.2085, 0.1011, 0.0718, 0.0500, 0.0389, 0.0516, 0.0217, 0.0067, 0.0000, 0.0017, 0.0000],
    tilt_pp_to_ff: [0.0000, -1.1617, -1.1804, -0.5146, 1.6961, 2.8401, 4.3527, 3.1190, 1.9278, 2.5342, 1.4413, 1.0134, 1.7626, 3.9938, 3.1842, 0.3116],
    residual_lowpass_hz: 1800.0,
    residual_k_max: 6.0,
    residual_sustain_db: -40.5,
    residual_mod_depth: 0.34,
    residual_transient_gain: 0.068,
    residual_bands: [1.0000, 0.1222, 0.3588, 0.1099, 0.8294, 0.1465, 0.1609, 0.0736],
};

pub const TENOR_SAX_ACOUSTIC_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &TENOR_SAX_BODY_IR_48K,
    attack_pitch_cents: [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    attack_noise_burst: [1.0580, 1.1759, 1.1670, 1.0479, 0.9961, 0.9351, 0.8631, 0.7696, 0.7035, 0.6352, 0.5754, 0.5132, 0.4355, 0.3697, 0.2997, 0.2160],
    attack_subharmonic: [0.1312, 0.0774, 0.0000, 0.0112, 0.0000, 0.0000, 0.0000, 0.0000, 0.0100, 0.0000, 0.0000, 0.0020, 0.0008, 0.0016, 0.0004, 0.0000],
    tilt_pp_to_ff: [0.0000, 1.2505, 2.5327, 4.0176, 6.9371, 8.4266, 8.5250, 9.4324, 11.5933, 12.7030, 14.0896, 16.1990, 17.1729, 16.0549, 17.0711, 19.2514],
    residual_lowpass_hz: 1800.0,
    residual_k_max: 5.5,
    residual_sustain_db: -39.0,
    residual_mod_depth: 0.36,
    residual_transient_gain: 0.072,
    residual_bands: [0.0200, 0.0200, 0.0200, 1.0000, 0.1364, 0.0318, 0.0200, 0.0467],
};

pub const TRUMPET_ACOUSTIC_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &TRUMPET_BODY_IR_48K,
    attack_pitch_cents: [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    attack_noise_burst: [1.3762, 1.3150, 1.2307, 1.1231, 1.0879, 1.0062, 0.9186, 0.8448, 0.7828, 0.7070, 0.6124, 0.5336, 0.4491, 0.3818, 0.2945, 0.2108],
    attack_subharmonic: [0.0004, 0.0003, 0.0002, 0.0006, 0.0001, 0.0000, 0.0004, 0.0002, 0.0000, 0.0002, 0.0001, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    tilt_pp_to_ff: [0.0000, 2.6770, 5.4141, 7.7913, 13.5674, 19.7470, 22.0000, 22.0000, 22.0000, 22.0000, 22.0000, 22.0000, 22.0000, 21.9912, 18.3207, 12.0327],
    residual_lowpass_hz: 3515.6,
    residual_k_max: 6.0,
    residual_sustain_db: -40.0,
    residual_mod_depth: 0.3,
    residual_transient_gain: 0.065,
    residual_bands: [0.0262, 0.0407, 0.0410, 0.1051, 0.2517, 0.8544, 0.9174, 1.0000],
};

pub const GRAND_PIANO_ACOUSTIC_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &GRAND_PIANO_BODY_IR_48K,
    attack_pitch_cents: [0.0000, 1.6438, 0.0000, 0.0000, 1.6624, 2.6517, 0.4884, 0.6184, 0.3774, 1.0414, 0.5619, 0.7452, 0.3206, 0.2218, 0.0933, 0.0000],
    attack_noise_burst: [0.4015, 0.9894, 1.2857, 1.1601, 0.9502, 0.6716, 0.5786, 0.5323, 0.4472, 0.4237, 0.3615, 0.2910, 0.2499, 0.2163, 0.2273, 0.1667],
    attack_subharmonic: [0.4354, 0.2075, 0.1776, 0.1911, 0.0458, 0.0218, 0.0216, 0.0208, 0.0251, 0.0159, 0.0247, 0.0328, 0.0154, 0.0060, 0.0020, 0.0000],
    tilt_pp_to_ff: [0.0000, 1.8507, 3.1109, 3.8239, 5.7292, 11.3114, 14.0910, 17.4163, 16.7069, 14.1473, 10.3918, 10.7982, 10.5697, 2.2518, -5.0598, -13.6719],
    residual_lowpass_hz: 1800.0,
    residual_k_max: 5.0,
    residual_sustain_db: -45.0,
    residual_mod_depth: 0.12,
    residual_transient_gain: 0.095,
    residual_bands: [1.0000, 0.2015, 0.1171, 0.1190, 0.0666, 0.2802, 0.1958, 0.0649],
};

pub const VIOLA_FALLBACK_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &VIOLA_BODY_IR_48K,
    ..VIOLIN_ACOUSTIC_PROFILE
};

pub const CONTRABASS_FALLBACK_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &CONTRABASS_BODY_IR_48K,
    residual_lowpass_hz: 2_100.0,
    ..CELLO_ACOUSTIC_PROFILE
};

pub const FLUTE_FALLBACK_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &FLUTE_BODY_IR_48K,
    attack_pitch_cents: [
        -10.0, -7.0, -4.5, -2.5, -1.2, -0.5, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    attack_noise_burst: [
        1.55, 1.30, 0.95, 0.65, 0.42, 0.25, 0.14, 0.08, 0.04, 0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    attack_subharmonic: [0.0; DDSP_ATTACK_KNOTS],
    tilt_pp_to_ff: [
        0.0, 0.3, 0.7, 1.2, 1.8, 2.4, 3.0, 3.5, 4.0, 4.2, 4.2, 3.8, 3.2, 2.4, 1.6, 1.0,
    ],
    residual_lowpass_hz: 3_600.0,
    residual_k_max: 6.5,
    residual_sustain_db: -36.5,
    residual_mod_depth: 0.28,
    residual_transient_gain: 0.085,
    residual_bands: [0.22, 0.45, 0.72, 0.68, 0.48, 0.28, 0.14, 0.06],
};

pub const GUITAR_FALLBACK_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &GUITAR_BODY_IR_48K,
    attack_pitch_cents: [
        10.0, 6.0, 3.0, 1.2, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    attack_noise_burst: [
        1.50, 0.90, 0.42, 0.18, 0.07, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    attack_subharmonic: [0.0; DDSP_ATTACK_KNOTS],
    tilt_pp_to_ff: [
        0.0, 0.3, 0.8, 1.4, 2.2, 3.0, 3.8, 4.6, 5.2, 5.8, 6.2, 6.4, 6.0, 5.2, 4.2, 3.0,
    ],
    residual_lowpass_hz: 3_000.0,
    residual_k_max: 5.5,
    residual_sustain_db: -42.0,
    residual_mod_depth: 0.16,
    residual_transient_gain: 0.080,
    residual_bands: [0.46, 0.62, 0.58, 0.42, 0.26, 0.14, 0.06, 0.02],
};

pub const CLARINET_FALLBACK_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &CLARINET_BODY_IR_48K,
    ..TENOR_SAX_ACOUSTIC_PROFILE
};

pub const VOCAL_CHOIR_FALLBACK_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &VOCAL_CHOIR_BODY_IR_48K,
    attack_pitch_cents: [
        -12.0, -9.0, -6.5, -4.2, -2.5, -1.4, -0.6, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    attack_noise_burst: [
        0.95, 0.85, 0.70, 0.55, 0.40, 0.28, 0.18, 0.11, 0.06, 0.03, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    attack_subharmonic: [0.0; DDSP_ATTACK_KNOTS],
    tilt_pp_to_ff: [
        0.0, 0.3, 0.7, 1.2, 1.8, 2.4, 3.0, 3.6, 4.0, 4.4, 4.5, 4.2, 3.6, 2.8, 2.0, 1.2,
    ],
    residual_lowpass_hz: 3_100.0,
    residual_k_max: 5.5,
    residual_sustain_db: -38.0,
    residual_mod_depth: 0.22,
    residual_transient_gain: 0.055,
    residual_bands: [0.30, 0.52, 0.70, 0.58, 0.38, 0.22, 0.10, 0.04],
};

pub const HYBRID_FALLBACK_PROFILE: AcousticTargetProfile = AcousticTargetProfile {
    body_ir_48k: &HYBRID_BODY_IR_48K,
    attack_pitch_cents: [0.0; DDSP_ATTACK_KNOTS],
    attack_noise_burst: [
        1.10, 0.75, 0.45, 0.25, 0.12, 0.05, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    attack_subharmonic: [0.0; DDSP_ATTACK_KNOTS],
    tilt_pp_to_ff: [
        0.0, 0.5, 1.2, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.8, 8.2, 8.4, 8.0, 7.2, 6.0, 4.8,
    ],
    residual_lowpass_hz: 3_500.0,
    residual_k_max: 6.5,
    residual_sustain_db: -38.0,
    residual_mod_depth: 0.20,
    residual_transient_gain: 0.065,
    residual_bands: [0.35, 0.55, 0.68, 0.55, 0.38, 0.22, 0.12, 0.05],
};

/// Calibrated 48 kHz body IR for `bowed_v3::BowedInstrument` (`0=Violin, 1=Viola, 2=Cello, 3=Contrabass`).
#[inline]
pub fn bowed_body_ir_48k(instrument_idx: usize) -> &'static [f32] {
    bowed_acoustic_profile(instrument_idx).body_ir_48k
}

/// Calibrated acoustic profile for `bowed_v3::BowedInstrument` (`0..=3`).
#[inline]
pub fn bowed_acoustic_profile(instrument_idx: usize) -> &'static AcousticTargetProfile {
    match instrument_idx {
        0 => &VIOLIN_ACOUSTIC_PROFILE,
        1 => &VIOLA_FALLBACK_PROFILE,
        2 => &CELLO_ACOUSTIC_PROFILE,
        _ => &CONTRABASS_FALLBACK_PROFILE,
    }
}

/// Calibrated 48 kHz body/bell IR for `winds_v3::WindsV3Model` (`0..=10`).
#[inline]
pub fn winds_body_ir_48k(model_idx: usize) -> &'static [f32] {
    match model_idx {
        0 => &TENOR_SAX_BODY_IR_48K,
        1 | 2 => &ALTO_SOPRANO_SAX_BODY_IR_48K,
        3 => &CLARINET_BODY_IR_48K,
        4 => &OBOE_BODY_IR_48K,
        5 => &TRUMPET_BODY_IR_48K,
        6 | 7 => &TROMBONE_HORN_BODY_IR_48K,
        8 => &TUBA_BODY_IR_48K,
        _ => &FLUTE_BODY_IR_48K,
    }
}

/// Calibrated acoustic profile for `winds_v3::WindsV3Model` (`0..=10`).
#[inline]
pub fn winds_acoustic_profile(model_idx: usize) -> &'static AcousticTargetProfile {
    match model_idx {
        0..=2 => &TENOR_SAX_ACOUSTIC_PROFILE,
        3 | 4 => &CLARINET_FALLBACK_PROFILE,
        5..=8 => &TRUMPET_ACOUSTIC_PROFILE,
        _ => &FLUTE_FALLBACK_PROFILE,
    }
}

/// Calibrated 48 kHz soundboard IR for `SympUnsampledGrandEngine`.
#[inline]
pub fn grand_piano_ir_48k() -> &'static [f32] {
    &GRAND_PIANO_BODY_IR_48K
}

/// Calibrated acoustic profile for `SympUnsampledGrandEngine`.
#[inline]
pub fn grand_piano_acoustic_profile() -> &'static AcousticTargetProfile {
    &GRAND_PIANO_ACOUSTIC_PROFILE
}

/// Calibrated acoustic profile for `ddsp_neural::DdspPreset` (`0..=11`).
#[inline]
pub fn ddsp_preset_profile(preset_idx: usize) -> &'static AcousticTargetProfile {
    match preset_idx {
        0 => &VIOLIN_ACOUSTIC_PROFILE,
        1 => &CELLO_ACOUSTIC_PROFILE,
        2 => &TENOR_SAX_ACOUSTIC_PROFILE,
        3 => &TRUMPET_ACOUSTIC_PROFILE,
        4 => &FLUTE_FALLBACK_PROFILE,
        5 | 6 | 9 => &GUITAR_FALLBACK_PROFILE,
        7 => &CLARINET_FALLBACK_PROFILE,
        8 => &CONTRABASS_FALLBACK_PROFILE,
        10 => &VOCAL_CHOIR_FALLBACK_PROFILE,
        _ => &HYBRID_FALLBACK_PROFILE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::DetRng;
    use core::f32::consts::TAU;

    #[test]
    fn body_ir_convolver_prime_block_invariance_and_wraparound() {
        let ir = &VIOLIN_BODY_IR_48K;
        let primes = [1usize, 3, 7, 13, 37, 113, 257, 512];
        let total = 4608usize; // > MAX_ACTIVE_IR_TAPS (4096) to force full ring wraparound

        let mut rng = DetRng::new(0x1234_5678_9ABC_DEF0);
        let mut input = std::vec![0.0_f32; total];
        for s in &mut input {
            *s = rng.next_bipolar() * 0.5;
        }

        let mut ref_conv = BodyIrConvolver::with_ir_48k(ir, 48_000.0);
        let mut ref_out = input.clone();
        crate::tests::assert_zero_allocs("BodyIrConvolver::process_block", || {
            ref_conv.process_block(&mut ref_out);
        });

        // Verify exact sample-by-sample convolution matches direct FIR sum at wraparound
        for idx in [0usize, 1, 511, 4095, 4096, 4607] {
            let mut direct = 0.0_f32;
            for k in 0..ir.len() {
                if idx >= k {
                    direct += ir[k] * input[idx - k];
                }
            }
            assert!(
                (ref_out[idx] - direct).abs() <= 2e-6,
                "Wraparound FIR mismatch at {idx}: got={}, expected={direct}",
                ref_out[idx]
            );
        }

        for &bs in &primes {
            let mut conv = BodyIrConvolver::with_ir_48k(ir, 48_000.0);
            let mut out = input.clone();
            let mut pos = 0;
            while pos < total {
                let n = bs.min(total - pos);
                conv.process_block(&mut out[pos..pos + n]);
                pos += n;
            }
            for i in 0..total {
                assert!(
                    (out[i] - ref_out[i]).abs() <= 1e-6,
                    "Prime block size {bs} diverged at sample {i}"
                );
            }
        }
    }

    #[test]
    fn body_ir_convolver_passband_gain_invariance_across_8k_to_192k() {
        let ir = &VIOLIN_BODY_IR_48K;
        // Measure steady-state response to a 440 Hz sine (well inside passband for all SRs)
        let measure_sine_rms = |sr: f32| -> f32 {
            let mut conv = BodyIrConvolver::new(48_000.0);
            crate::tests::assert_zero_allocs("BodyIrConvolver::load_ir_48k", || {
                conv.load_ir_48k(ir, sr);
                conv.clear();
            });
            let total = (sr * 0.25) as usize;
            let skip = (sr * 0.10) as usize;
            let mut energy = 0.0_f32;
            let mut count = 0usize;
            for n in 0..total {
                let x = (TAU * 440.0 * (n as f32) / sr).sin();
                let y = conv.process_sample(x);
                assert!(y.is_finite());
                if n >= skip {
                    energy += y * y;
                    count += 1;
                }
            }
            (energy / count.max(1) as f32).sqrt()
        };

        let ref_48k = measure_sine_rms(48_000.0);
        for &sr in &[16_000.0_f32, 44_100.0, 88_200.0, 96_000.0, 192_000.0] {
            let r = measure_sine_rms(sr);
            let ratio = r / ref_48k.max(1e-6);
            assert!(
                (0.88..=1.12).contains(&ratio),
                "Passband gain drift at sr={sr}: rms={r}, ref_48k={ref_48k}, ratio={ratio}"
            );
        }
    }

    #[test]
    fn residual_shaper_enforces_sustain_floor_below_minus_35_db() {
        let sr = 48_000.0_f32;
        let mut shaper = PitchSyncResidualShaper::new(sr);
        let mut rng = DetRng::new(0xDEAD_BEEF_CAFE_BABE);
        let params = ResidualShaperParams::default();

        let f0 = 440.0_f32;
        let fund_rms = 0.35_f32;
        let mut phase = 0.0_f32;
        let mut res_e = 0.0_f32;
        let total = 16_384usize;
        let skip = 4_096usize;

        for n in 0..total {
            phase += TAU * f0 / sr;
            if phase >= TAU {
                phase -= TAU;
            }
            let y = shaper.process(
                rng.next_bipolar(),
                f0,
                phase,
                fund_rms,
                0.0, // sustain: no transient
                1.0,
                &params,
                sr,
            );
            assert!(y.is_finite());
            if n >= skip {
                res_e += y * y;
            }
        }
        let res_rms = (res_e / (total - skip) as f32).sqrt();
        let db = 20.0 * (res_rms / fund_rms).max(1e-12).log10();
        assert!(
            db <= -35.0,
            "Sustain residual floor violated: {db:.2} dB (expected <= -35.0 dB)"
        );
    }
}
