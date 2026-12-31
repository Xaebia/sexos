// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc` HOPE Multi-Frequency Continuum Memory, Bounded Tiered
//! Continuum Store, SleepGate Conflict-Aware Forgetting, RRR Selectionist Sleep
//! Renormalizer, and Eviction-Boundary Micro-Sleep (`#![forbid(unsafe_code)]`, zero new deps).
//!
//! All collections use `alloc::collections::BTreeMap` / bounded `alloc::vec::Vec` with
//! deterministic iteration order and strict capacity caps (zero unbounded heap growth):
//! - [`ContinuumMemorySystem`]: 4 nested clock bands (`Fast = 1`, `Mid = 16`, `Slow = 256`,
//!   `Sleep = 4096`) with self-modifying `(w_write, w_erase)` gates, hierarchical residual
//!   cascading, and pure-Rust `SOMA-CM1` binary encode/decode.
//! - [`TieredContinuumMemory`]: discrete Fast (working) / Medium (session) / Slow
//!   (consolidated) tiers with surprise-gated promotion, multi-timescale decay, threshold
//!   pruning, and deterministic bounded-capacity eviction.
//! - [`SleepGate`]: temporal fact store with proactive-interference eviction and bounded
//!   `max_facts` / `max_eviction_log` limits.
//! - [`RrrRenormalizer`]: selectionist sleep pruning, verified trace reinforcement, and
//!   global synaptic energy renormalization.
//! - [`EvictionBoundaryMicroSleep`]: offline recurrent baking into [`ContinuumMemorySystem`]
//!   at the KV eviction boundary with hard span-cap enforcement.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::mem;

use crate::error::SomaDaemonError;
use crate::homeostasis::sqrt_f64;
use crate::spectral_craft::{abs_f32, exp_f32, ln_1p_f32, sqrt_f32, validate_finite_slice, Cursor};

/// Nested clock periods (in step counts) for the 4 HOPE continuum bands.
pub const PERIOD_FAST: u64 = 1;
pub const PERIOD_MID: u64 = 16;
pub const PERIOD_SLOW: u64 = 256;
pub const PERIOD_SLEEP: u64 = 4096;

/// Default hard bound on active facts retained in [`SleepGate`].
pub const DEFAULT_SLEEP_GATE_MAX_FACTS: usize = 256;
/// Default hard bound on eviction history records retained in [`SleepGate`].
pub const DEFAULT_SLEEP_GATE_MAX_LOG: usize = 128;

/// Maximum total float-buffer allocation accepted by [`ContinuumMemorySystem::decode_bytes`] (`64 MiB`).
pub const MAX_CMS_DECODE_BYTES: usize = 64 * 1024 * 1024;
/// Fixed header size of a `SOMA-CM1` snapshot (`magic[8] + version u32 + dim u32 + step_count u64`).
const CMS_GLOBAL_HEADER_BYTES: usize = 8 + 4 + 4 + 8;
/// Fixed header size of each encoded [`MemoryClockBand`] (`period u64 + 8 f32 + 2 u64`).
const CMS_BAND_HEADER_BYTES: usize = 8 + 8 * 4 + 8 + 8;
/// Maximum L2 norm allowed for learned self-modifying gate vectors `(w_write, w_erase)`.
const MAX_GATE_VECTOR_NORM: f32 = 4.0;
/// Maximum Frobenius norm per band fast-weight matrix for bounded stability.
const MAX_BAND_WEIGHT_NORM: f32 = 64.0;
/// Default meta-learning rate for self-modifying `(w_write, w_erase)` gates.
const DEFAULT_GATE_LR: f32 = 0.04;
/// Small floor to prevent division by zero.
const EPS: f32 = 1.0e-8;

const CMS_MAGIC: [u8; 8] = *b"SOMA-CM1";
const CMS_FORMAT_VERSION: u32 = 1;

/// Identifier for one of the four nested HOPE continuum clock bands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum ClockBandKind {
    Fast = PERIOD_FAST,
    Mid = PERIOD_MID,
    Slow = PERIOD_SLOW,
    Sleep = PERIOD_SLEEP,
}

impl ClockBandKind {
    /// Return the exact update period (in steps) for this clock band.
    #[inline]
    pub const fn period(self) -> u64 {
        self as u64
    }
}

/// Single nested frequency band in [`ContinuumMemorySystem`].
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryClockBand {
    pub kind: ClockBandKind,
    pub period: u64,
    pub dim: usize,
    pub fast_weights: Vec<f32>,
    pub w_write: Vec<f32>,
    pub w_erase: Vec<f32>,
    pub b_write: f32,
    pub b_erase: f32,
    pub surprise_gain_write: f32,
    pub surprise_gain_erase: f32,
    pub gate_lr: f32,
    pub residual_vk: Vec<f32>,
    pub residual_kk: Vec<f32>,
    pub residual_key_acc: Vec<f32>,
    pub residual_surprise_acc: f32,
    pub residual_steps: u64,
    pub last_write_rate: f32,
    pub last_erase_rate: f32,
    pub updates_applied: u64,
}

impl MemoryClockBand {
    /// Construct a zero-initialized clock band for `kind` and hidden dimension `dim`.
    pub fn new(kind: ClockBandKind, dim: usize) -> Self {
        let mat_len = dim.saturating_mul(dim);
        let (b_write, b_erase, surprise_gain_write, surprise_gain_erase) = match kind {
            ClockBandKind::Fast => (-0.2, -0.4, 1.5, 1.3),
            ClockBandKind::Mid => (-0.4, -0.6, 1.3, 1.1),
            ClockBandKind::Slow => (-0.6, -0.8, 1.1, 0.9),
            ClockBandKind::Sleep => (-0.8, -1.0, 0.9, 0.7),
        };
        Self {
            kind,
            period: kind.period(),
            dim,
            fast_weights: vec![0.0; mat_len],
            w_write: vec![0.0; dim],
            w_erase: vec![0.0; dim],
            b_write,
            b_erase,
            surprise_gain_write,
            surprise_gain_erase,
            gate_lr: DEFAULT_GATE_LR,
            residual_vk: vec![0.0; mat_len],
            residual_kk: vec![0.0; mat_len],
            residual_key_acc: vec![0.0; dim],
            residual_surprise_acc: 0.0,
            residual_steps: 0,
            last_write_rate: 0.0,
            last_erase_rate: 0.0,
            updates_applied: 0,
        }
    }

    /// Project a normalized key through this band's associative fast-weight matrix.
    #[inline]
    pub fn predict_normalized(&self, k_hat: &[f32]) -> Vec<f32> {
        let dim = self.dim;
        if dim == 0
            || k_hat.len() != dim
            || self.fast_weights.len() != dim.saturating_mul(dim)
        {
            return vec![0.0; k_hat.len()];
        }
        let mut out = Vec::with_capacity(dim);
        for i in 0..dim {
            let row = &self.fast_weights[i * dim..(i + 1) * dim];
            out.push(dot(row, k_hat));
        }
        out
    }

    /// Compute `(write_rate, erase_rate)` from learned `(w_write, w_erase)` and `surprise`.
    #[inline]
    pub fn compute_gates(&self, k_hat: &[f32], surprise: f32) -> (f32, f32) {
        let s = sanitize_surprise(surprise);
        let w_logit = dot(&self.w_write, k_hat) + self.surprise_gain_write * s + self.b_write;
        let e_logit = dot(&self.w_erase, k_hat) + self.surprise_gain_erase * s + self.b_erase;
        (sigmoid(w_logit), sigmoid(e_logit))
    }

    fn accumulate_residual(&mut self, k_hat: &[f32], target: &[f32], surprise: f32) {
        let dim = self.dim;
        if dim == 0 || k_hat.len() != dim || target.len() != dim {
            return;
        }
        for i in 0..dim {
            let t_i = target[i];
            let k_i = k_hat[i];
            let row_vk = &mut self.residual_vk[i * dim..(i + 1) * dim];
            let row_kk = &mut self.residual_kk[i * dim..(i + 1) * dim];
            for j in 0..dim {
                let k_j = k_hat[j];
                row_vk[j] += t_i * k_j;
                row_kk[j] += k_i * k_j;
            }
            self.residual_key_acc[i] += k_i;
        }
        self.residual_surprise_acc += sanitize_surprise(surprise);
        self.residual_steps = self.residual_steps.saturating_add(1);
    }

    fn apply_direct_update(
        &mut self,
        k_hat: &[f32],
        target: &[f32],
        surprise: f32,
        pred: &[f32],
    ) -> f32 {
        let dim = self.dim;
        if dim == 0 || k_hat.len() != dim || target.len() != dim || pred.len() != dim {
            return 0.0;
        }
        let err_norm = l2_diff(target, pred);
        let (write_rate, erase_rate) = self.compute_gates(k_hat, surprise);

        for i in 0..dim {
            let delta = write_rate * target[i] - erase_rate * pred[i];
            let row = &mut self.fast_weights[i * dim..(i + 1) * dim];
            for (w_ij, &k_j) in row.iter_mut().zip(k_hat.iter()) {
                *w_ij += delta * k_j;
            }
        }

        self.self_modify_gates(k_hat, surprise, err_norm, write_rate, erase_rate);
        clamp_frobenius(&mut self.fast_weights, MAX_BAND_WEIGHT_NORM);

        self.last_write_rate = write_rate;
        self.last_erase_rate = erase_rate;
        self.updates_applied = self.updates_applied.saturating_add(1);
        write_rate
    }

    fn flush_accumulated_residuals(&mut self) -> Option<f32> {
        if self.residual_steps == 0 || self.dim == 0 {
            return None;
        }
        let dim = self.dim;
        let (k_avg, k_norm) = normalize_vec(&self.residual_key_acc);
        let avg_surprise = self.residual_surprise_acc / (self.residual_steps as f32);
        let (write_rate, erase_rate) = if k_norm > EPS {
            self.compute_gates(&k_avg, avg_surprise)
        } else {
            let s = sanitize_surprise(avg_surprise);
            (
                sigmoid(self.surprise_gain_write * s + self.b_write),
                sigmoid(self.surprise_gain_erase * s + self.b_erase),
            )
        };

        let mut max_row_l1 = 1.0_f32;
        for i in 0..dim {
            let row = &self.residual_kk[i * dim..(i + 1) * dim];
            let mut l1 = 0.0_f32;
            for &x in row {
                l1 += abs_f32(x);
            }
            if l1 > max_row_l1 {
                max_row_l1 = l1;
            }
        }
        let inv_scale = 1.0 / max_row_l1;

        let mut wk = vec![0.0_f32; dim * dim];
        let mut err_sq = 0.0_f32;
        for i in 0..dim {
            let w_row = &self.fast_weights[i * dim..(i + 1) * dim];
            let vk_row = &self.residual_vk[i * dim..(i + 1) * dim];
            let wk_row = &mut wk[i * dim..(i + 1) * dim];
            for j in 0..dim {
                let mut acc = 0.0_f32;
                for m in 0..dim {
                    acc += w_row[m] * self.residual_kk[m * dim + j];
                }
                wk_row[j] = acc;
                let diff = (vk_row[j] - acc) * inv_scale;
                err_sq += diff * diff;
            }
        }

        for i in 0..dim {
            let w_row = &mut self.fast_weights[i * dim..(i + 1) * dim];
            let vk_row = &self.residual_vk[i * dim..(i + 1) * dim];
            let wk_row = &wk[i * dim..(i + 1) * dim];
            for j in 0..dim {
                w_row[j] += (write_rate * vk_row[j] - erase_rate * wk_row[j]) * inv_scale;
            }
        }

        if k_norm > EPS {
            self.self_modify_gates(&k_avg, avg_surprise, sqrt_f32(err_sq), write_rate, erase_rate);
        }
        clamp_frobenius(&mut self.fast_weights, MAX_BAND_WEIGHT_NORM);

        self.residual_vk.fill(0.0);
        self.residual_kk.fill(0.0);
        self.residual_key_acc.fill(0.0);
        self.residual_surprise_acc = 0.0;
        self.residual_steps = 0;

        self.last_write_rate = write_rate;
        self.last_erase_rate = erase_rate;
        self.updates_applied = self.updates_applied.saturating_add(1);
        Some(write_rate)
    }

    fn self_modify_gates(
        &mut self,
        k_hat: &[f32],
        surprise: f32,
        err_norm: f32,
        write_rate: f32,
        erase_rate: f32,
    ) {
        let s = sanitize_surprise(surprise);
        let err_signal = (err_norm / (err_norm + 1.0)).clamp(0.0, 1.0);
        let surprise_signal = sigmoid(s - 0.35);
        let target_write = (0.5 * err_signal + 0.5 * surprise_signal).clamp(0.05, 0.98);
        let target_erase = (0.65 * err_signal + 0.35 * surprise_signal).clamp(0.05, 0.98);

        let grad_w = self.gate_lr * (target_write - write_rate) * write_rate * (1.0 - write_rate);
        let grad_e = self.gate_lr * (target_erase - erase_rate) * erase_rate * (1.0 - erase_rate);

        for (w, &k_i) in self.w_write.iter_mut().zip(k_hat.iter()) {
            *w += grad_w * k_i;
        }
        for (e, &k_i) in self.w_erase.iter_mut().zip(k_hat.iter()) {
            *e += grad_e * k_i;
        }
        self.b_write = (self.b_write + 0.25 * grad_w).clamp(-3.0, 3.0);
        self.b_erase = (self.b_erase + 0.25 * grad_e).clamp(-3.0, 3.0);

        clamp_l2(&mut self.w_write, MAX_GATE_VECTOR_NORM);
        clamp_l2(&mut self.w_erase, MAX_GATE_VECTOR_NORM);
    }

    /// Multiply this band's fast-weight matrix by `factor.clamp(0.0, 1.0)`.
    pub fn scale_weights(&mut self, factor: f32) {
        let f = if factor.is_finite() {
            factor.clamp(0.0, 1.0)
        } else {
            1.0
        };
        for w in &mut self.fast_weights {
            *w *= f;
        }
    }

    fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), SomaDaemonError> {
        let scalars = [
            self.b_write,
            self.b_erase,
            self.surprise_gain_write,
            self.surprise_gain_erase,
            self.gate_lr,
            self.residual_surprise_acc,
            self.last_write_rate,
            self.last_erase_rate,
        ];
        validate_finite_slice(&scalars, "band scalars")?;
        validate_finite_slice(&self.fast_weights, "fast_weights")?;
        validate_finite_slice(&self.w_write, "w_write")?;
        validate_finite_slice(&self.w_erase, "w_erase")?;
        validate_finite_slice(&self.residual_key_acc, "residual_key_acc")?;
        validate_finite_slice(&self.residual_vk, "residual_vk")?;
        validate_finite_slice(&self.residual_kk, "residual_kk")?;

        out.extend_from_slice(&self.period.to_le_bytes());
        for s in scalars {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.extend_from_slice(&self.residual_steps.to_le_bytes());
        out.extend_from_slice(&self.updates_applied.to_le_bytes());
        for slice in [
            self.fast_weights.as_slice(),
            self.w_write.as_slice(),
            self.w_erase.as_slice(),
            self.residual_key_acc.as_slice(),
            self.residual_vk.as_slice(),
            self.residual_kk.as_slice(),
        ] {
            for &v in slice {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(())
    }

    fn decode_from(
        cur: &mut Cursor<'_>,
        kind: ClockBandKind,
        dim: usize,
    ) -> Result<Self, SomaDaemonError> {
        let period = cur.read_u64()?;
        if period != kind.period() {
            return Err(SomaDaemonError::CraftConflict(format!(
                "band period {period} != expected {}",
                kind.period()
            )));
        }
        let b_write = read_finite_f32(cur, "b_write")?;
        let b_erase = read_finite_f32(cur, "b_erase")?;
        let surprise_gain_write = read_finite_f32(cur, "surprise_gain_write")?;
        let surprise_gain_erase = read_finite_f32(cur, "surprise_gain_erase")?;
        let gate_lr = read_finite_f32(cur, "gate_lr")?;
        let residual_surprise_acc = read_finite_f32(cur, "residual_surprise_acc")?;
        let last_write_rate = read_finite_f32(cur, "last_write_rate")?;
        let last_erase_rate = read_finite_f32(cur, "last_erase_rate")?;
        let residual_steps = cur.read_u64()?;
        let updates_applied = cur.read_u64()?;
        let mat_len = dim.checked_mul(dim).ok_or_else(|| {
            SomaDaemonError::CraftConflict("band dim*dim overflow".into())
        })?;
        let fast_weights = read_finite_vec(cur, mat_len, "fast_weights")?;
        let w_write = read_finite_vec(cur, dim, "w_write")?;
        let w_erase = read_finite_vec(cur, dim, "w_erase")?;
        let residual_key_acc = read_finite_vec(cur, dim, "residual_key_acc")?;
        let residual_vk = read_finite_vec(cur, mat_len, "residual_vk")?;
        let residual_kk = read_finite_vec(cur, mat_len, "residual_kk")?;

        Ok(Self {
            kind,
            period,
            dim,
            fast_weights,
            w_write,
            w_erase,
            b_write,
            b_erase,
            surprise_gain_write,
            surprise_gain_erase,
            gate_lr,
            residual_vk,
            residual_kk,
            residual_key_acc,
            residual_surprise_acc,
            residual_steps,
            last_write_rate,
            last_erase_rate,
            updates_applied,
        })
    }
}

/// Telemetry emitted for each [`ContinuumMemorySystem::step_observe`] call.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ContinuumStepStats {
    pub step: u64,
    pub fast_updated: bool,
    pub mid_updated: bool,
    pub slow_updated: bool,
    pub sleep_updated: bool,
    pub fast_write_rate: f32,
    pub fast_erase_rate: f32,
    pub mid_write_rate: f32,
    pub slow_write_rate: f32,
    pub sleep_write_rate: f32,
    pub pre_recall_error: f32,
    pub post_recall_error: f32,
}

/// HOPE Multi-Frequency Continuum Memory System (fixed `O(dim^2)` per band).
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuumMemorySystem {
    pub dim: usize,
    pub step_count: u64,
    pub fast: MemoryClockBand,
    pub mid: MemoryClockBand,
    pub slow: MemoryClockBand,
    pub sleep: MemoryClockBand,
}

impl ContinuumMemorySystem {
    /// Construct a fresh 4-band [`ContinuumMemorySystem`] for hidden dimension `dim`.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            step_count: 0,
            fast: MemoryClockBand::new(ClockBandKind::Fast, dim),
            mid: MemoryClockBand::new(ClockBandKind::Mid, dim),
            slow: MemoryClockBand::new(ClockBandKind::Slow, dim),
            sleep: MemoryClockBand::new(ClockBandKind::Sleep, dim),
        }
    }

    /// Access a band by [`ClockBandKind`].
    pub fn band(&self, kind: ClockBandKind) -> &MemoryClockBand {
        match kind {
            ClockBandKind::Fast => &self.fast,
            ClockBandKind::Mid => &self.mid,
            ClockBandKind::Slow => &self.slow,
            ClockBandKind::Sleep => &self.sleep,
        }
    }

    /// Mutably access a band by [`ClockBandKind`].
    pub fn band_mut(&mut self, kind: ClockBandKind) -> &mut MemoryClockBand {
        match kind {
            ClockBandKind::Fast => &mut self.fast,
            ClockBandKind::Mid => &mut self.mid,
            ClockBandKind::Slow => &mut self.slow,
            ClockBandKind::Sleep => &mut self.sleep,
        }
    }

    /// Apply multiplicative decay to a single clock band.
    pub fn decay_band(&mut self, kind: ClockBandKind, factor: f32) {
        self.band_mut(kind).scale_weights(factor);
    }

    /// Query the combined associative recall across all four nested clock bands.
    pub fn query(&self, key: &[f32]) -> Vec<f32> {
        if self.dim == 0 || key.len() != self.dim || !key.iter().all(|x| x.is_finite()) {
            return vec![0.0; key.len()];
        }
        let (k_hat, k_norm) = normalize_vec(key);
        if k_norm <= EPS {
            return vec![0.0; self.dim];
        }
        let p_fast = self.fast.predict_normalized(&k_hat);
        let p_mid = self.mid.predict_normalized(&k_hat);
        let p_slow = self.slow.predict_normalized(&k_hat);
        let p_sleep = self.sleep.predict_normalized(&k_hat);

        let mut out = vec![0.0_f32; self.dim];
        for i in 0..self.dim {
            out[i] = p_fast[i] + p_mid[i] + p_slow[i] + p_sleep[i];
        }
        out
    }

    /// Observe one `(key, value, surprise)` transition, cascading residuals upward at
    /// `Mid` (`% 16`), `Slow` (`% 256`), and `Sleep` (`% 4096`) clock boundaries.
    ///
    /// Non-finite `key`/`value` vectors are ignored safely without corrupting weights.
    pub fn step_observe(
        &mut self,
        key: &[f32],
        value: &[f32],
        surprise: f32,
    ) -> ContinuumStepStats {
        if self.dim == 0
            || key.len() != self.dim
            || value.len() != self.dim
            || !key.iter().all(|x| x.is_finite())
            || !value.iter().all(|x| x.is_finite())
        {
            return ContinuumStepStats::default();
        }

        let (k_hat, k_norm) = normalize_vec(key);
        if k_norm <= EPS {
            return ContinuumStepStats::default();
        }

        self.step_count = self.step_count.saturating_add(1);
        let step = self.step_count;

        let p_fast = self.fast.predict_normalized(&k_hat);
        let p_mid = self.mid.predict_normalized(&k_hat);
        let p_slow = self.slow.predict_normalized(&k_hat);
        let p_sleep = self.sleep.predict_normalized(&k_hat);

        let mut pre_pred = vec![0.0_f32; self.dim];
        let mut r_fast = vec![0.0_f32; self.dim];
        let mut r_mid = vec![0.0_f32; self.dim];
        let mut r_slow = vec![0.0_f32; self.dim];
        for i in 0..self.dim {
            let slow_up = p_slow[i] + p_sleep[i];
            pre_pred[i] = p_fast[i] + p_mid[i] + slow_up;
            r_fast[i] = value[i] - (p_mid[i] + slow_up);
            r_mid[i] = value[i] - slow_up;
            r_slow[i] = value[i] - p_sleep[i];
        }
        let pre_recall_error = l2_diff(value, &pre_pred);

        self.fast.apply_direct_update(&k_hat, &r_fast, surprise, &p_fast);
        self.mid.accumulate_residual(&k_hat, &r_mid, surprise);
        self.slow.accumulate_residual(&k_hat, &r_slow, surprise);
        self.sleep.accumulate_residual(&k_hat, value, surprise);

        let mut mid_updated = false;
        let mut slow_updated = false;
        let mut sleep_updated = false;
        let mut mid_write_rate = 0.0_f32;
        let mut slow_write_rate = 0.0_f32;
        let mut sleep_write_rate = 0.0_f32;

        if step % PERIOD_MID == 0 {
            if let Some(wr) = self.mid.flush_accumulated_residuals() {
                mid_updated = true;
                mid_write_rate = wr;
                self.fast.scale_weights((1.0 - wr).clamp(0.1, 0.95));
            }
        }
        if step % PERIOD_SLOW == 0 {
            if let Some(wr) = self.slow.flush_accumulated_residuals() {
                slow_updated = true;
                slow_write_rate = wr;
                self.mid.scale_weights((1.0 - wr).clamp(0.1, 0.95));
            }
        }
        if step % PERIOD_SLEEP == 0 {
            if let Some(wr) = self.sleep.flush_accumulated_residuals() {
                sleep_updated = true;
                sleep_write_rate = wr;
                self.slow.scale_weights((1.0 - wr).clamp(0.1, 0.95));
            }
        }

        let post_pred = self.query(key);
        let post_recall_error = l2_diff(value, &post_pred);

        ContinuumStepStats {
            step,
            fast_updated: true,
            mid_updated,
            slow_updated,
            sleep_updated,
            fast_write_rate: self.fast.last_write_rate,
            fast_erase_rate: self.fast.last_erase_rate,
            mid_write_rate,
            slow_write_rate,
            sleep_write_rate,
            pre_recall_error,
            post_recall_error,
        }
    }

    /// Explicitly flush pending `Mid` residuals (used at eviction-boundary micro-sleep).
    pub fn flush_mid_residuals(&mut self) -> bool {
        if let Some(wr) = self.mid.flush_accumulated_residuals() {
            self.fast.scale_weights((1.0 - wr).clamp(0.1, 0.95));
            true
        } else {
            false
        }
    }

    /// Encode this 4-band continuum memory into a deterministic `SOMA-CM1` binary snapshot.
    pub fn encode_bytes(&self) -> Result<Vec<u8>, SomaDaemonError> {
        let mut out = Vec::new();
        out.extend_from_slice(&CMS_MAGIC);
        out.extend_from_slice(&CMS_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&self.step_count.to_le_bytes());
        self.fast.encode_into(&mut out)?;
        self.mid.encode_into(&mut out)?;
        self.slow.encode_into(&mut out)?;
        self.sleep.encode_into(&mut out)?;
        Ok(out)
    }

    /// Decode a deterministic `SOMA-CM1` binary snapshot, rejecting corruption and non-finite floats.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, SomaDaemonError> {
        let mut cur = Cursor::new(bytes);
        if cur.take(8)? != CMS_MAGIC {
            return Err(SomaDaemonError::CraftConflict(
                "invalid SOMA-CM1 continuum memory magic".into(),
            ));
        }
        let version = cur.read_u32()?;
        if version != CMS_FORMAT_VERSION {
            return Err(SomaDaemonError::CraftConflict(format!(
                "unsupported SOMA-CM1 version {version}"
            )));
        }
        let dim = cur.read_u32()? as usize;
        let total_alloc_bytes = cms_total_alloc_bytes(dim).ok_or_else(|| {
            SomaDaemonError::CraftConflict("continuum memory allocation size overflow".into())
        })?;
        if total_alloc_bytes > MAX_CMS_DECODE_BYTES {
            return Err(SomaDaemonError::CraftConflict(format!(
                "continuum memory allocation {total_alloc_bytes} bytes exceeds MAX_CMS_DECODE_BYTES {MAX_CMS_DECODE_BYTES}"
            )));
        }
        let expected_payload_bytes = total_alloc_bytes
            .checked_add(4 * CMS_BAND_HEADER_BYTES)
            .and_then(|n| n.checked_add(CMS_GLOBAL_HEADER_BYTES))
            .ok_or_else(|| {
                SomaDaemonError::CraftConflict("continuum memory payload size overflow".into())
            })?;
        if bytes.len() != expected_payload_bytes {
            return Err(SomaDaemonError::CraftConflict(format!(
                "SOMA-CM1 payload length {} != expected {expected_payload_bytes}",
                bytes.len()
            )));
        }
        let step_count = cur.read_u64()?;
        let fast = MemoryClockBand::decode_from(&mut cur, ClockBandKind::Fast, dim)?;
        let mid = MemoryClockBand::decode_from(&mut cur, ClockBandKind::Mid, dim)?;
        let slow = MemoryClockBand::decode_from(&mut cur, ClockBandKind::Slow, dim)?;
        let sleep = MemoryClockBand::decode_from(&mut cur, ClockBandKind::Sleep, dim)?;
        if !cur.is_eof() {
            return Err(SomaDaemonError::CraftConflict(
                "trailing bytes after SOMA-CM1 payload".into(),
            ));
        }
        Ok(Self {
            dim,
            step_count,
            fast,
            mid,
            slow,
            sleep,
        })
    }
}

/// Discrete memory timescale tier for [`TieredContinuumMemory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryTier {
    /// Fast working memory (high turnover, rapid decay).
    Fast,
    /// Medium session memory (promoted by surprise from `Fast`).
    Medium,
    /// Slow consolidated memory (promoted by sustained/high surprise from `Medium`).
    Slow,
}

/// Bounded capacity, surprise-promotion, and decay policy for [`TieredContinuumMemory`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TierPolicy {
    pub fast_cap: usize,
    pub medium_cap: usize,
    pub slow_cap: usize,
    pub promote_to_medium_surprise: f32,
    pub promote_to_slow_surprise: f32,
    pub fast_decay: f32,
    pub medium_decay: f32,
    pub slow_decay: f32,
    pub evict_threshold: f32,
}

impl Default for TierPolicy {
    fn default() -> Self {
        Self {
            fast_cap: 64,
            medium_cap: 128,
            slow_cap: 256,
            promote_to_medium_surprise: 0.6,
            promote_to_slow_surprise: 1.2,
            fast_decay: 0.80,
            medium_decay: 0.94,
            slow_decay: 0.99,
            evict_threshold: 0.05,
        }
    }
}

/// Single entry inside [`TieredContinuumMemory`].
#[derive(Debug, Clone, PartialEq)]
pub struct TierEntry {
    pub key: String,
    pub value: Vec<f32>,
    pub tier: MemoryTier,
    pub salience: f32,
    pub surprise: f32,
    pub access_count: u32,
    pub last_step: u64,
}

/// Multi-timescale bounded-capacity Continuum Memory store backed solely by `BTreeMap`
/// (deterministic iteration order, surprise-gated promotion `Fast -> Medium -> Slow`,
/// differential decay rates, and zero unbounded heap growth).
#[derive(Debug, Clone, PartialEq)]
pub struct TieredContinuumMemory {
    policy: TierPolicy,
    step: u64,
    fast: BTreeMap<String, TierEntry>,
    medium: BTreeMap<String, TierEntry>,
    slow: BTreeMap<String, TierEntry>,
    pub total_evictions: u64,
    pub total_promotions: u64,
}

impl TieredContinuumMemory {
    /// Construct a new empty tiered store obeying `policy`.
    pub fn new(policy: TierPolicy) -> Self {
        Self {
            policy,
            step: 0,
            fast: BTreeMap::new(),
            medium: BTreeMap::new(),
            slow: BTreeMap::new(),
            total_evictions: 0,
            total_promotions: 0,
        }
    }

    /// Active capacity/decay/promotion policy.
    #[inline]
    pub fn policy(&self) -> TierPolicy {
        self.policy
    }

    /// Number of entries in `tier`.
    pub fn tier_len(&self, tier: MemoryTier) -> usize {
        self.map_ref(tier).len()
    }

    /// Total entries across all three tiers.
    pub fn total_len(&self) -> usize {
        self.fast.len() + self.medium.len() + self.slow.len()
    }

    /// Look up the tier currently holding `key`.
    pub fn tier_of(&self, key: &str) -> Option<MemoryTier> {
        if self.fast.contains_key(key) {
            Some(MemoryTier::Fast)
        } else if self.medium.contains_key(key) {
            Some(MemoryTier::Medium)
        } else if self.slow.contains_key(key) {
            Some(MemoryTier::Slow)
        } else {
            None
        }
    }

    /// Look up an entry across `Fast`, `Medium`, and `Slow` tiers.
    pub fn get(&self, key: &str) -> Option<&TierEntry> {
        self.fast
            .get(key)
            .or_else(|| self.medium.get(key))
            .or_else(|| self.slow.get(key))
    }

    /// Return keys in `tier` in deterministic lexicographic order.
    pub fn keys_in_tier(&self, tier: MemoryTier) -> Vec<&str> {
        self.map_ref(tier).keys().map(|s| s.as_str()).collect()
    }

    /// Observe `(key, value, surprise)` with surprise-gated promotion (`Fast -> Medium -> Slow`)
    /// and strict bounded-capacity eviction. Rejects `NaN`/`±Inf`.
    pub fn observe(
        &mut self,
        key: impl Into<String>,
        value: Vec<f32>,
        surprise: f32,
    ) -> Result<MemoryTier, SomaDaemonError> {
        validate_finite_slice(&value, "tier value")?;
        if !surprise.is_finite() || surprise < 0.0 {
            return Err(SomaDaemonError::CraftConflict(
                "tier surprise must be finite and non-negative".into(),
            ));
        }
        let key_s = key.into();
        self.step = self.step.saturating_add(1);
        let step = self.step;
        let s = surprise.min(10.0);

        let existing_tier = self.tier_of(&key_s);
        let mut entry = match existing_tier.and_then(|t| self.map_mut(t).remove(&key_s)) {
            Some(mut e) => {
                e.value = value;
                e.surprise = s;
                e.salience = (e.salience + s).min(10.0);
                e.access_count = e.access_count.saturating_add(1);
                e.last_step = step;
                e
            }
            None => TierEntry {
                key: key_s.clone(),
                value,
                tier: MemoryTier::Fast,
                salience: s,
                surprise: s,
                access_count: 1,
                last_step: step,
            },
        };

        let target_tier = match entry.tier {
            MemoryTier::Fast if s >= self.policy.promote_to_medium_surprise => {
                self.total_promotions = self.total_promotions.saturating_add(1);
                MemoryTier::Medium
            }
            MemoryTier::Medium if s >= self.policy.promote_to_slow_surprise => {
                self.total_promotions = self.total_promotions.saturating_add(1);
                MemoryTier::Slow
            }
            other => other,
        };
        entry.tier = target_tier;

        let cap = self.tier_cap(target_tier);
        if cap == 0 {
            self.total_evictions = self.total_evictions.saturating_add(1);
            return Ok(target_tier);
        }
        let evicted = self.insert_bounded(target_tier, key_s, entry, cap);
        self.total_evictions = self.total_evictions.saturating_add(evicted);
        Ok(target_tier)
    }

    /// Advance one decay step across all three tiers using each tier's decay factor,
    /// pruning entries whose `salience` drops below `evict_threshold`.
    /// Returns the number of entries evicted.
    pub fn decay_step(&mut self) -> usize {
        let thr = self.policy.evict_threshold;
        let mut evicted = 0_usize;
        for (tier, factor) in [
            (MemoryTier::Fast, self.policy.fast_decay),
            (MemoryTier::Medium, self.policy.medium_decay),
            (MemoryTier::Slow, self.policy.slow_decay),
        ] {
            let f = if factor.is_finite() {
                factor.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let map = self.map_mut(tier);
            let before = map.len();
            map.retain(|_, entry| {
                entry.salience *= f;
                entry.salience.is_finite() && entry.salience >= thr
            });
            evicted += before - map.len();
        }
        self.total_evictions = self.total_evictions.saturating_add(evicted as u64);
        evicted
    }

    fn tier_cap(&self, tier: MemoryTier) -> usize {
        match tier {
            MemoryTier::Fast => self.policy.fast_cap,
            MemoryTier::Medium => self.policy.medium_cap,
            MemoryTier::Slow => self.policy.slow_cap,
        }
    }

    fn map_ref(&self, tier: MemoryTier) -> &BTreeMap<String, TierEntry> {
        match tier {
            MemoryTier::Fast => &self.fast,
            MemoryTier::Medium => &self.medium,
            MemoryTier::Slow => &self.slow,
        }
    }

    fn map_mut(&mut self, tier: MemoryTier) -> &mut BTreeMap<String, TierEntry> {
        match tier {
            MemoryTier::Fast => &mut self.fast,
            MemoryTier::Medium => &mut self.medium,
            MemoryTier::Slow => &mut self.slow,
        }
    }

    fn insert_bounded(
        &mut self,
        tier: MemoryTier,
        key: String,
        entry: TierEntry,
        cap: usize,
    ) -> u64 {
        let map = self.map_mut(tier);
        map.insert(key, entry);
        let mut evicted = 0_u64;
        while map.len() > cap {
            let victim = map
                .iter()
                .min_by(|(ka, a), (kb, b)| {
                    a.salience
                        .total_cmp(&b.salience)
                        .then_with(|| a.access_count.cmp(&b.access_count))
                        .then_with(|| a.last_step.cmp(&b.last_step))
                        .then_with(|| ka.cmp(kb))
                })
                .map(|(k, _)| k.clone());
            if let Some(vk) = victim {
                map.remove(&vk);
                evicted += 1;
            } else {
                break;
            }
        }
        evicted
    }
}

/// A temporal fact tracked by [`SleepGate`].
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalFact {
    pub entity: String,
    pub attribute: String,
    pub value: String,
    pub timestamp: u64,
    pub confidence: f32,
    pub verified: bool,
}

impl TemporalFact {
    /// Convenience constructor for a [`TemporalFact`].
    pub fn new(
        entity: impl Into<String>,
        attribute: impl Into<String>,
        value: impl Into<String>,
        timestamp: u64,
        confidence: f32,
        verified: bool,
    ) -> Self {
        Self {
            entity: entity.into(),
            attribute: attribute.into(),
            value: value.into(),
            timestamp,
            confidence,
            verified,
        }
    }
}

/// Audit record emitted when [`SleepGate`] detects proactive interference or capacity eviction.
#[derive(Debug, Clone, PartialEq)]
pub struct ConflictEviction {
    pub entity: String,
    pub attribute: String,
    pub evicted_value: String,
    pub evicted_timestamp: u64,
    pub evicted_confidence: f32,
    pub evicted_verified: bool,
    pub retained_value: String,
    pub retained_timestamp: u64,
    pub retained_confidence: f32,
    pub retained_verified: bool,
    pub reason: String,
}

/// SleepGate Conflict-Aware Forgetting with strict bounded `max_facts` / `max_eviction_log`.
#[derive(Debug, Clone, PartialEq)]
pub struct SleepGate {
    facts: BTreeMap<(String, String), TemporalFact>,
    eviction_log: Vec<ConflictEviction>,
    max_facts: usize,
    max_eviction_log: usize,
}

impl Default for SleepGate {
    fn default() -> Self {
        Self::with_capacity_limits(DEFAULT_SLEEP_GATE_MAX_FACTS, DEFAULT_SLEEP_GATE_MAX_LOG)
    }
}

impl SleepGate {
    /// Construct an empty [`SleepGate`] with default bounded capacities.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct an empty [`SleepGate`] with explicit hard limits on facts and eviction log entries.
    pub fn with_capacity_limits(max_facts: usize, max_eviction_log: usize) -> Self {
        Self {
            facts: BTreeMap::new(),
            eviction_log: Vec::new(),
            max_facts,
            max_eviction_log,
        }
    }

    /// Hard limit on retained active facts.
    #[inline]
    pub fn max_facts(&self) -> usize {
        self.max_facts
    }

    /// Hard limit on retained eviction audit records.
    #[inline]
    pub fn max_eviction_log(&self) -> usize {
        self.max_eviction_log
    }

    /// Number of active conflict-free facts currently retained.
    #[inline]
    pub fn len(&self) -> usize {
        self.facts.len()
    }

    /// Whether the active fact store is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Look up the active retained fact for `(entity, attribute)`.
    pub fn get_fact(&self, entity: &str, attribute: &str) -> Option<&TemporalFact> {
        self.facts.get(&(entity.to_string(), attribute.to_string()))
    }

    /// Return all active facts in deterministic `(entity, attribute)` order.
    pub fn active_facts(&self) -> Vec<&TemporalFact> {
        self.facts.values().collect()
    }

    /// Return the bounded chronological log of recent [`ConflictEviction`] events.
    pub fn eviction_history(&self) -> &[ConflictEviction] {
        &self.eviction_log
    }

    /// Ingest a [`TemporalFact`], resolving proactive interference and enforcing `max_facts`.
    pub fn ingest_fact(&mut self, fact: TemporalFact) -> Option<ConflictEviction> {
        if self.max_facts == 0 {
            return None;
        }
        let key = (fact.entity.clone(), fact.attribute.clone());
        match self.facts.get(&key) {
            None => {
                let cap_eviction = if self.facts.len() >= self.max_facts {
                    self.evict_lowest_priority_fact(&fact)
                } else {
                    None
                };
                self.facts.insert(key, fact);
                cap_eviction
            }
            Some(existing) if existing.value == fact.value => {
                if fact_has_higher_priority(&fact, existing) {
                    self.facts.insert(key, fact);
                }
                None
            }
            Some(existing) => {
                let existing_cloned = existing.clone();
                let (retained, evicted, reason) =
                    if fact_has_higher_priority(&fact, &existing_cloned) {
                        let r = format!(
                            "superseded stale value '{}' (t={}) with '{}' (t={})",
                            existing_cloned.value,
                            existing_cloned.timestamp,
                            fact.value,
                            fact.timestamp
                        );
                        (fact, existing_cloned, r)
                    } else {
                        let r = format!(
                            "rejected lower-priority value '{}' (t={}) in favor of '{}' (t={})",
                            fact.value,
                            fact.timestamp,
                            existing_cloned.value,
                            existing_cloned.timestamp
                        );
                        (existing_cloned, fact, r)
                    };

                let eviction = ConflictEviction {
                    entity: retained.entity.clone(),
                    attribute: retained.attribute.clone(),
                    evicted_value: evicted.value,
                    evicted_timestamp: evicted.timestamp,
                    evicted_confidence: evicted.confidence,
                    evicted_verified: evicted.verified,
                    retained_value: retained.value.clone(),
                    retained_timestamp: retained.timestamp,
                    retained_confidence: retained.confidence,
                    retained_verified: retained.verified,
                    reason,
                };

                self.facts.insert(key, retained);
                self.push_eviction(eviction.clone());
                Some(eviction)
            }
        }
    }

    /// Export all conflict-free active facts in deterministic order.
    pub fn export_consolidated_facts(&self) -> Vec<TemporalFact> {
        self.facts.values().cloned().collect()
    }

    fn evict_lowest_priority_fact(&mut self, incoming: &TemporalFact) -> Option<ConflictEviction> {
        let victim_key = self
            .facts
            .iter()
            .min_by(|(ka, a), (kb, b)| {
                a.verified
                    .cmp(&b.verified)
                    .then_with(|| a.timestamp.cmp(&b.timestamp))
                    .then_with(|| sanitize_conf(a.confidence).total_cmp(&sanitize_conf(b.confidence)))
                    .then_with(|| ka.cmp(kb))
            })
            .map(|(k, _)| k.clone())?;
        let evicted = self.facts.remove(&victim_key)?;
        let eviction = ConflictEviction {
            entity: evicted.entity,
            attribute: evicted.attribute,
            evicted_value: evicted.value,
            evicted_timestamp: evicted.timestamp,
            evicted_confidence: evicted.confidence,
            evicted_verified: evicted.verified,
            retained_value: incoming.value.clone(),
            retained_timestamp: incoming.timestamp,
            retained_confidence: incoming.confidence,
            retained_verified: incoming.verified,
            reason: format!("capacity eviction (max_facts={})", self.max_facts),
        };
        self.push_eviction(eviction.clone());
        Some(eviction)
    }

    fn push_eviction(&mut self, eviction: ConflictEviction) {
        if self.max_eviction_log == 0 {
            return;
        }
        if self.eviction_log.len() >= self.max_eviction_log {
            let excess = self.eviction_log.len() + 1 - self.max_eviction_log;
            self.eviction_log.drain(0..excess);
        }
        self.eviction_log.push(eviction);
    }
}

#[inline]
fn sanitize_conf(c: f32) -> f32 {
    if c.is_finite() {
        c
    } else {
        f32::NEG_INFINITY
    }
}

fn fact_has_higher_priority(candidate: &TemporalFact, incumbent: &TemporalFact) -> bool {
    if candidate.verified != incumbent.verified {
        return candidate.verified;
    }
    if candidate.timestamp != incumbent.timestamp {
        return candidate.timestamp > incumbent.timestamp;
    }
    sanitize_conf(candidate.confidence) > sanitize_conf(incumbent.confidence)
}

/// Candidate memory trace processed by [`RrrRenormalizer`].
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryTrace {
    pub id: String,
    pub energy: f32,
    pub resonance_hits: u32,
    pub verified_coactivations: u32,
    pub weight_vec: Vec<f32>,
}

/// Summary report returned by [`RrrRenormalizer::consolidate`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RrrSleepReport {
    pub input_traces: usize,
    pub pruned_count: usize,
    pub pruned_ids: Vec<String>,
    pub surviving_count: usize,
    pub reinforced_count: usize,
    pub pre_total_energy: f32,
    pub post_reinforce_energy: f32,
    pub post_renormalized_energy: f32,
    pub renormalization_scale: f32,
}

/// RRR Selectionist Sleep Renormalizer (Ringing, Resonance, Renormalization).
#[derive(Debug, Clone, PartialEq)]
pub struct RrrRenormalizer {
    pub min_resonance: u32,
    pub target_total_energy: f32,
    pub reinforce_gain: f32,
}

impl Default for RrrRenormalizer {
    fn default() -> Self {
        Self {
            min_resonance: 2,
            target_total_energy: 1.0,
            reinforce_gain: 0.35,
        }
    }
}

impl RrrRenormalizer {
    /// Construct a new [`RrrRenormalizer`].
    pub fn new(min_resonance: u32, target_total_energy: f32, reinforce_gain: f32) -> Self {
        Self {
            min_resonance,
            target_total_energy: if target_total_energy.is_finite() {
                target_total_energy.max(0.0)
            } else {
                0.0
            },
            reinforce_gain: if reinforce_gain.is_finite() {
                reinforce_gain.max(0.0)
            } else {
                0.0
            },
        }
    }

    /// Execute selectionist pruning, verified reinforcement, and energy renormalization in place.
    pub fn consolidate(&self, traces: &mut Vec<MemoryTrace>) -> RrrSleepReport {
        let input_traces = traces.len();
        let pre_total_energy: f32 = traces
            .iter()
            .map(|t| {
                if t.energy.is_finite() {
                    t.energy.max(0.0)
                } else {
                    0.0
                }
            })
            .sum();

        let mut pruned_ids = Vec::new();
        let mut surviving = Vec::with_capacity(traces.len());

        for trace in traces.drain(..) {
            let energy_valid = trace.energy.is_finite() && trace.energy > 0.0;
            let unresonant_unverified =
                trace.resonance_hits < self.min_resonance && trace.verified_coactivations == 0;
            if unresonant_unverified || !energy_valid {
                pruned_ids.push(trace.id);
            } else {
                surviving.push(trace);
            }
        }

        let mut reinforced_count = 0_usize;
        for trace in &mut surviving {
            if trace.verified_coactivations > 0 && trace.resonance_hits >= self.min_resonance {
                reinforced_count += 1;
                let boost = 1.0
                    + self.reinforce_gain
                        * ln_1p_f32(trace.verified_coactivations as f32)
                        * (1.0 + 0.25 * ln_1p_f32(trace.resonance_hits as f32));
                let bounded_boost = boost.clamp(1.0, 8.0);
                trace.energy *= bounded_boost;
                for w in &mut trace.weight_vec {
                    *w *= bounded_boost;
                }
            }
        }

        let post_reinforce_energy: f32 = surviving.iter().map(|t| t.energy).sum();
        let renormalization_scale =
            if !surviving.is_empty() && post_reinforce_energy > EPS && self.target_total_energy > 0.0
            {
                self.target_total_energy / post_reinforce_energy
            } else {
                0.0
            };

        if renormalization_scale > 0.0 {
            for trace in &mut surviving {
                trace.energy *= renormalization_scale;
                for w in &mut trace.weight_vec {
                    *w *= renormalization_scale;
                }
            }
        } else if self.target_total_energy == 0.0 {
            for trace in &mut surviving {
                trace.energy = 0.0;
                trace.weight_vec.fill(0.0);
            }
        }

        let post_renormalized_energy: f32 = surviving.iter().map(|t| t.energy).sum();
        let pruned_count = pruned_ids.len();
        let surviving_count = surviving.len();
        *traces = surviving;

        RrrSleepReport {
            input_traces,
            pruned_count,
            pruned_ids,
            surviving_count,
            reinforced_count,
            pre_total_energy,
            post_reinforce_energy,
            post_renormalized_energy,
            renormalization_scale,
        }
    }
}

/// One KV token entry buffered before an eviction boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct KvSpanToken {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub surprise: f32,
}

impl KvSpanToken {
    /// Construct a [`KvSpanToken`] from key, value, and surprise.
    pub fn new(key: Vec<f32>, value: Vec<f32>, surprise: f32) -> Self {
        Self {
            key,
            value,
            surprise,
        }
    }
}

/// Telemetry returned by [`EvictionBoundaryMicroSleep`] checks and triggers.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MicroSleepReport {
    pub triggered: bool,
    pub pre_kv_len: usize,
    pub post_kv_len: usize,
    pub evict_kv_tokens: usize,
    pub passes_executed: usize,
    pub tokens_baked: usize,
    pub final_recall_mse: f32,
    pub total_evictions: u64,
}

/// Eviction-Boundary Micro-Sleep controller with hard `kv_eviction_limit` bounding.
#[derive(Debug, Clone, PartialEq)]
pub struct EvictionBoundaryMicroSleep {
    pub kv_eviction_limit: usize,
    pub micro_sleep_passes: usize,
    pub kv_len: usize,
    pub kv_span: Vec<KvSpanToken>,
    pub total_evictions: u64,
    pub total_tokens_evicted: usize,
}

impl EvictionBoundaryMicroSleep {
    /// Construct an [`EvictionBoundaryMicroSleep`] controller.
    pub fn new(kv_eviction_limit: usize, micro_sleep_passes: usize) -> Self {
        Self {
            kv_eviction_limit,
            micro_sleep_passes: micro_sleep_passes.max(1),
            kv_len: 0,
            kv_span: Vec::new(),
            total_evictions: 0,
            total_tokens_evicted: 0,
        }
    }

    /// Record a KV token into the bounded active span and trigger micro-sleep at the boundary.
    /// When `kv_eviction_limit == 0`, returns immediately without growing `kv_span`.
    pub fn observe_kv_token(
        &mut self,
        key: Vec<f32>,
        value: Vec<f32>,
        surprise: f32,
        cms: &mut ContinuumMemorySystem,
    ) -> MicroSleepReport {
        if self.kv_eviction_limit == 0 {
            return MicroSleepReport {
                total_evictions: self.total_evictions,
                ..MicroSleepReport::default()
            };
        }
        self.kv_span.push(KvSpanToken::new(key, value, surprise));
        self.kv_len += 1;
        self.check_and_sleep(cms)
    }

    /// Run offline baking passes into `cms` if `kv_len >= kv_eviction_limit`, then reset span.
    pub fn check_and_sleep(&mut self, cms: &mut ContinuumMemorySystem) -> MicroSleepReport {
        if self.kv_eviction_limit == 0 || self.kv_len < self.kv_eviction_limit {
            return MicroSleepReport {
                triggered: false,
                pre_kv_len: self.kv_len,
                post_kv_len: self.kv_len,
                evict_kv_tokens: 0,
                passes_executed: 0,
                tokens_baked: 0,
                final_recall_mse: 0.0,
                total_evictions: self.total_evictions,
            };
        }

        let pre_kv_len = self.kv_len;
        let span = mem::take(&mut self.kv_span);
        let report = Self::bake_span_into_cms(
            pre_kv_len,
            &span,
            self.micro_sleep_passes,
            cms,
            &mut self.total_evictions,
            &mut self.total_tokens_evicted,
        );
        self.kv_len = 0;
        report
    }

    /// External-span variant: inspect `kv_len` / `kv_span` and bake into `cms` at boundary.
    pub fn maybe_sleep_for_span(
        &mut self,
        kv_len: usize,
        kv_span: &[KvSpanToken],
        cms: &mut ContinuumMemorySystem,
    ) -> MicroSleepReport {
        self.kv_len = kv_len;
        if self.kv_eviction_limit == 0 || kv_len < self.kv_eviction_limit {
            return MicroSleepReport {
                triggered: false,
                pre_kv_len: kv_len,
                post_kv_len: kv_len,
                evict_kv_tokens: 0,
                passes_executed: 0,
                tokens_baked: 0,
                final_recall_mse: 0.0,
                total_evictions: self.total_evictions,
            };
        }

        let report = Self::bake_span_into_cms(
            kv_len,
            kv_span,
            self.micro_sleep_passes,
            cms,
            &mut self.total_evictions,
            &mut self.total_tokens_evicted,
        );
        self.kv_len = 0;
        self.kv_span.clear();
        report
    }

    fn bake_span_into_cms(
        pre_kv_len: usize,
        span: &[KvSpanToken],
        passes: usize,
        cms: &mut ContinuumMemorySystem,
        total_evictions: &mut u64,
        total_tokens_evicted: &mut usize,
    ) -> MicroSleepReport {
        let mut tokens_baked = 0_usize;
        for _ in 0..passes {
            for tok in span {
                let effective_surprise = if tok.surprise.is_finite() {
                    tok.surprise.max(0.6)
                } else {
                    0.6
                };
                cms.step_observe(&tok.key, &tok.value, effective_surprise);
                tokens_baked += 1;
            }
        }
        cms.flush_mid_residuals();

        let final_recall_mse = if span.is_empty() || cms.dim == 0 {
            0.0
        } else {
            let mut total_sq = 0.0_f32;
            let mut valid = 0_usize;
            for tok in span {
                if tok.key.len() == cms.dim
                    && tok.value.len() == cms.dim
                    && tok.key.iter().all(|x| x.is_finite())
                    && tok.value.iter().all(|x| x.is_finite())
                {
                    let pred = cms.query(&tok.key);
                    let d = l2_diff(&tok.value, &pred);
                    total_sq += (d * d) / (cms.dim as f32);
                    valid += 1;
                }
            }
            if valid > 0 {
                total_sq / (valid as f32)
            } else {
                0.0
            }
        };

        *total_evictions = total_evictions.saturating_add(1);
        *total_tokens_evicted = total_tokens_evicted.saturating_add(pre_kv_len);

        MicroSleepReport {
            triggered: true,
            pre_kv_len,
            post_kv_len: 0,
            evict_kv_tokens: pre_kv_len,
            passes_executed: passes,
            tokens_baked,
            final_recall_mse,
            total_evictions: *total_evictions,
        }
    }
}

#[inline]
fn sanitize_surprise(surprise: f32) -> f32 {
    if surprise.is_finite() {
        surprise.clamp(0.0, 10.0)
    } else {
        0.0
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.5;
    }
    1.0 / (1.0 + exp_f32(-x.clamp(-20.0, 20.0)))
}

#[inline]
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_f64(a, b) as f32
}

#[inline]
fn normalize_vec(v: &[f32]) -> (Vec<f32>, f32) {
    if !v.iter().all(|x| x.is_finite()) {
        return (vec![0.0; v.len()], 0.0);
    }
    let norm = sqrt_f64(dot_f64(v, v));
    if !norm.is_finite() || norm <= EPS as f64 {
        return (vec![0.0; v.len()], 0.0);
    }
    let inv = 1.0_f64 / norm;
    let out = v.iter().map(|&x| ((x as f64) * inv) as f32).collect();
    (out, norm.min(f32::MAX as f64) as f32)
}

#[inline]
fn l2_diff(a: &[f32], b: &[f32]) -> f32 {
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x as f64) - (y as f64);
            d * d
        })
        .sum();
    let norm = sqrt_f64(sum_sq);
    if norm.is_finite() {
        norm.min(f32::MAX as f64) as f32
    } else {
        norm as f32
    }
}

fn clamp_l2(v: &mut [f32], max_norm: f32) {
    if v.is_empty() {
        return;
    }
    if !max_norm.is_finite() || max_norm <= 0.0 {
        v.fill(0.0);
        return;
    }
    let mut sq = 0.0_f64;
    for &x in v.iter() {
        if !x.is_finite() {
            v.fill(0.0);
            return;
        }
        let xd = x as f64;
        sq += xd * xd;
    }
    let norm = sqrt_f64(sq);
    if !norm.is_finite() {
        v.fill(0.0);
        return;
    }
    let max_n = max_norm as f64;
    if norm > max_n {
        let scale = max_n / norm;
        for x in v.iter_mut() {
            let scaled = ((*x as f64) * scale) as f32;
            if !scaled.is_finite() {
                v.fill(0.0);
                return;
            }
            *x = scaled;
        }
    }
}

fn clamp_frobenius(mat: &mut [f32], max_norm: f32) {
    clamp_l2(mat, max_norm);
}

fn cms_total_alloc_bytes(dim: usize) -> Option<usize> {
    let mat_len = dim.checked_mul(dim)?;
    let floats_per_band = mat_len
        .checked_mul(3)?
        .checked_add(dim.checked_mul(3)?)?;
    floats_per_band
        .checked_mul(mem::size_of::<f32>())?
        .checked_mul(4)
}

fn read_finite_f32(cur: &mut Cursor<'_>, label: &str) -> Result<f32, SomaDaemonError> {
    let v = cur.read_f32()?;
    if !v.is_finite() {
        return Err(SomaDaemonError::CraftConflict(format!(
            "non-finite {label} in SOMA-CM1 payload"
        )));
    }
    Ok(v)
}

fn read_finite_vec(
    cur: &mut Cursor<'_>,
    len: usize,
    label: &str,
) -> Result<Vec<f32>, SomaDaemonError> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(read_finite_f32(cur, label)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f64_vec_helpers_handle_extreme_and_non_finite_inputs() {
        let huge = [1e20_f32; 4];

        // dot accumulates in f64 (1e40 * 4 overflows f32, exact in f64).
        let expected_dot = 4.0_f64 * (huge[0] as f64) * (huge[0] as f64);
        let got_dot = dot_f64(&huge, &huge);
        assert!(
            got_dot.is_finite() && (got_dot - expected_dot).abs() <= expected_dot * 1e-12,
            "got_dot={got_dot} expected_dot={expected_dot}"
        );
        let d_small = dot(&[1e20_f32, -1e20_f32, 3.0, 4.0], &[1e20_f32, 1e20_f32, 1.0, 1.0]);
        assert!((d_small - 7.0).abs() < 1e-5, "d_small={d_small}");

        // normalize_vec succeeds on [1e20; 4] and [f32::MAX; 4], zeroes non-finite.
        let (unit, norm) = normalize_vec(&huge);
        assert!((norm - 2e20_f32).abs() / 2e20_f32 < 1e-6, "norm={norm}");
        for &c in &unit {
            assert!((c - 0.5).abs() < 1e-6, "c={c}");
        }
        let (unit_max, norm_max) = normalize_vec(&[f32::MAX; 4]);
        assert!(norm_max.is_finite() && norm_max == f32::MAX);
        for &c in &unit_max {
            assert!((c - 0.5).abs() < 1e-6, "c={c}");
        }
        let (z, zn) = normalize_vec(&[1.0, f32::NAN, 0.0, 0.0]);
        assert_eq!(z, vec![0.0; 4]);
        assert_eq!(zn, 0.0);

        // l2_diff computes exact norm on [1e20; 4] vs zeros.
        let diff = l2_diff(&huge, &[0.0; 4]);
        assert!((diff - 2e20_f32).abs() / 2e20_f32 < 1e-6, "diff={diff}");
        assert!(l2_diff(&[f32::MAX; 4], &[-f32::MAX; 4]).is_finite());

        // clamp_l2 never silently skips clamping on [1e20; 4], [f32::MAX; 4], or non-finite.
        let mut c1 = huge;
        clamp_l2(&mut c1, 4.0);
        for &x in &c1 {
            assert!((x - 2.0).abs() < 1e-5, "x={x}");
        }
        let mut c2 = [f32::MAX; 4];
        clamp_l2(&mut c2, 4.0);
        for &x in &c2 {
            assert!((x - 2.0).abs() < 1e-5, "x={x}");
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut cb = [1.0, bad, 2.0, 3.0];
            clamp_l2(&mut cb, 4.0);
            assert_eq!(cb, [0.0; 4]);
        }
        let mut c0 = [3.0, 4.0];
        clamp_l2(&mut c0, 0.0);
        assert_eq!(c0, [0.0; 2]);
        let mut cnan = [3.0, 4.0];
        clamp_l2(&mut cnan, f32::NAN);
        assert_eq!(cnan, [0.0; 2]);

        // sqrt_f64 accuracy across range.
        assert_eq!(sqrt_f64(0.0), 0.0);
        assert!(sqrt_f64(-1.0).is_nan());
        assert!(sqrt_f64(f64::NAN).is_nan());
        assert_eq!(sqrt_f64(f64::INFINITY), f64::INFINITY);
        for &v in &[1e-320_f64, 1e-308, 1.0, 2.0, 4e40, f64::MAX] {
            let got = sqrt_f64(v);
            let exp = v.sqrt();
            let rel = (got - exp).abs() / exp;
            assert!(rel < 1e-14, "v={v} got={got} exp={exp} rel={rel}");
        }
    }
}
