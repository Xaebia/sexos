// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Pure-Rust `#![no_std]` reference oracles for RMSNorm, RoPE, LoRA `.craft`
//! forward/backward delta accumulation (with strictly immutable RO PKU `W_base`),
//! and Fnords/EGM nightly recovery.

use alloc::vec;
use alloc::vec::Vec;

use crate::math::{clamp_f32, pow_f32, rsqrt_f32, sin_cos_f32, sqrt_f32};
use crate::quant::{gemv_bf16, gemv_f16, gemv_q4k, gemv_q6k, BlockQ4K, BlockQ6K};
use crate::KernelError;

/// RMSNorm over a single vector: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rms_norm(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    let n = x.len();
    if n == 0 || weight.len() != n || out.len() != n {
        return Err(KernelError::DimensionMismatch);
    }
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = rsqrt_f32(sum_sq / (n as f32) + eps);
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
    Ok(())
}

/// Batched RMSNorm over `rows` contiguous vectors of length `dim`.
pub fn rms_norm_batch(
    x: &[f32],
    weight: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    let total = rows.checked_mul(dim).ok_or(KernelError::DimensionMismatch)?;
    if dim == 0 || x.len() != total || out.len() != total || weight.len() != dim {
        return Err(KernelError::DimensionMismatch);
    }
    for r in 0..rows {
        let off = r * dim;
        rms_norm(&x[off..off + dim], weight, eps, &mut out[off..off + dim])?;
    }
    Ok(())
}

/// RoPE pair-indexing convention (matching `crates/sex-satin/tests/zebra/rope.comp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RopeMode {
    /// Adjacent pairs `(2i, 2i + 1)` — Llama / Mistral.
    AdjacentPairs = 0,
    /// Split halves `(i, i + rot_dim / 2)` — Qwen / NeoX.
    SplitHalves = 1,
}

/// Compute RoPE inverse frequencies `theta_base^(-2i / rot_dim)` for `i in 0..rot_dim/2`.
pub fn rope_inv_freqs(rot_dim: usize, theta_base: f32) -> Result<Vec<f32>, KernelError> {
    if rot_dim == 0 || rot_dim % 2 != 0 {
        return Err(KernelError::UnalignedDimension);
    }
    let half = rot_dim / 2;
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        let exp = -(2.0 * (i as f32)) / (rot_dim as f32);
        freqs.push(pow_f32(theta_base, exp));
    }
    Ok(freqs)
}

/// Apply Rotary Position Embedding in place to `[heads, head_dim]`.
pub fn rope_inplace(
    x: &mut [f32],
    freqs: &[f32],
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    pos: u32,
    mode: RopeMode,
) -> Result<(), KernelError> {
    if rot_dim == 0 || rot_dim % 2 != 0 || rot_dim > head_dim {
        return Err(KernelError::UnalignedDimension);
    }
    let half = rot_dim / 2;
    let total = heads
        .checked_mul(head_dim)
        .ok_or(KernelError::DimensionMismatch)?;
    if x.len() != total || freqs.len() != half {
        return Err(KernelError::DimensionMismatch);
    }

    if heads == 0 {
        return Ok(());
    }

    let pos_f = pos as f32;
    const STACK_HALF: usize = 128;
    let mut sin_stack = [0.0f32; STACK_HALF];
    let mut cos_stack = [0.0f32; STACK_HALF];
    let mut sin_heap = Vec::new();
    let mut cos_heap = Vec::new();
    let (sins, coss): (&mut [f32], &mut [f32]) = if half <= STACK_HALF {
        (&mut sin_stack[..half], &mut cos_stack[..half])
    } else {
        sin_heap.resize(half, 0.0);
        cos_heap.resize(half, 0.0);
        (&mut sin_heap[..], &mut cos_heap[..])
    };
    for i in 0..half {
        let (s, c) = sin_cos_f32(pos_f * freqs[i]);
        sins[i] = s;
        coss[i] = c;
    }

    match mode {
        RopeMode::AdjacentPairs => {
            for h in 0..heads {
                let row = &mut x[h * head_dim..h * head_dim + rot_dim];
                for i in 0..half {
                    let s = sins[i];
                    let c = coss[i];
                    let x0 = row[2 * i];
                    let x1 = row[2 * i + 1];
                    row[2 * i] = x0 * c - x1 * s;
                    row[2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
        RopeMode::SplitHalves => {
            for h in 0..heads {
                let row = &mut x[h * head_dim..h * head_dim + rot_dim];
                let (lo, hi) = row.split_at_mut(half);
                for i in 0..half {
                    let s = sins[i];
                    let c = coss[i];
                    let x0 = lo[i];
                    let x1 = hi[i];
                    lo[i] = x0 * c - x1 * s;
                    hi[i] = x0 * s + x1 * c;
                }
            }
        }
    }
    Ok(())
}

/// Strictly immutable (Read-Only PKU) base model weights view.
///
/// SOMA enforces at both the hardware PKU page-table layer and the Rust type
/// layer that base model weights `W_base` are NEVER mutated during LoRA `.craft`
/// inference, backward gradient accumulation, or Fnords/EGM nightly recovery.
#[derive(Clone, Copy, Debug)]
pub enum BaseWeights<'a> {
    Q4K(&'a [BlockQ4K]),
    Q6K(&'a [BlockQ6K]),
    F16(&'a [u16]),
    Bf16(&'a [u16]),
    F32(&'a [f32]),
}

impl<'a> BaseWeights<'a> {
    /// Compute `out = W_base * x` without mutating `self`.
    pub fn gemv(
        &self,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        match *self {
            BaseWeights::Q4K(blocks) => gemv_q4k(blocks, rows, cols, x, out),
            BaseWeights::Q6K(blocks) => gemv_q6k(blocks, rows, cols, x, out),
            BaseWeights::F16(w) => gemv_f16(w, rows, cols, x, out),
            BaseWeights::Bf16(w) => gemv_bf16(w, rows, cols, x, out),
            BaseWeights::F32(w) => {
                let expected = rows.checked_mul(cols).ok_or(KernelError::DimensionMismatch)?;
                if w.len() != expected || x.len() != cols || out.len() != rows {
                    return Err(KernelError::DimensionMismatch);
                }
                for r in 0..rows {
                    let row = &w[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += row[c] * x[c];
                    }
                    out[r] = acc;
                }
                Ok(())
            }
        }
    }
}

/// Mutable SOMA `.craft` LoRA low-rank adapter (`scale * B @ (A @ x)`).
///
/// Shapes (row-major):
/// - `a`: `[rank, in_dim]`
/// - `b`: `[out_dim, rank]`
/// - effective scaling factor: `scale = alpha / rank as f32`
#[derive(Clone, Debug, PartialEq)]
pub struct LoraCraftAdapter {
    pub epoch_id: u64,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl LoraCraftAdapter {
    /// Create a validated LoRA `.craft` adapter from explicit `A` and `B` matrices.
    pub fn new(
        epoch_id: u64,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
        a: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<Self, KernelError> {
        if in_dim == 0 || out_dim == 0 || rank == 0 {
            return Err(KernelError::InvalidParameter);
        }
        let a_len = rank.checked_mul(in_dim).ok_or(KernelError::DimensionMismatch)?;
        let b_len = out_dim.checked_mul(rank).ok_or(KernelError::DimensionMismatch)?;
        if a.len() != a_len || b.len() != b_len {
            return Err(KernelError::DimensionMismatch);
        }
        Ok(Self {
            epoch_id,
            in_dim,
            out_dim,
            rank,
            alpha,
            a,
            b,
        })
    }

    /// Effective LoRA scaling factor `alpha / rank`.
    #[inline]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    /// Compute intermediate low-rank projection `h = A @ x` (`[rank]`).
    pub fn project_down(&self, x: &[f32]) -> Result<Vec<f32>, KernelError> {
        if x.len() != self.in_dim {
            return Err(KernelError::DimensionMismatch);
        }
        let mut h = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for k in 0..self.in_dim {
                acc += row[k] * x[k];
            }
            h[r] = acc;
        }
        Ok(h)
    }

    /// Compute pure LoRA delta `out_delta = scale * B @ (A @ x)`.
    pub fn forward_delta(&self, x: &[f32], out_delta: &mut [f32]) -> Result<(), KernelError> {
        if x.len() != self.in_dim || out_delta.len() != self.out_dim {
            return Err(KernelError::DimensionMismatch);
        }
        let h = self.project_down(x)?;
        let scale = self.scale();
        for m in 0..self.out_dim {
            let row = &self.b[m * self.rank..(m + 1) * self.rank];
            let mut acc = 0.0f32;
            for r in 0..self.rank {
                acc += row[r] * h[r];
            }
            out_delta[m] = scale * acc;
        }
        Ok(())
    }

    /// Fused forward pass `y_out = W_base * x + (scale * B @ (A @ x))`.
    ///
    /// Takes `w_base` strictly by shared immutable reference (`BaseWeights<'_>`),
    /// guaranteeing zero mutation of RO PKU base weights.
    pub fn forward_fused(
        &self,
        w_base: BaseWeights<'_>,
        x: &[f32],
        y_out: &mut [f32],
    ) -> Result<(), KernelError> {
        if x.len() != self.in_dim || y_out.len() != self.out_dim {
            return Err(KernelError::DimensionMismatch);
        }
        w_base.gemv(self.out_dim, self.in_dim, x, y_out)?;
        let h = self.project_down(x)?;
        let scale = self.scale();
        for m in 0..self.out_dim {
            let row = &self.b[m * self.rank..(m + 1) * self.rank];
            let mut acc = 0.0f32;
            for r in 0..self.rank {
                acc += row[r] * h[r];
            }
            y_out[m] += scale * acc;
        }
        Ok(())
    }
}

/// Backward gradient accumulator for a SOMA `.craft` LoRA adapter.
///
/// Accumulates `dL/dA` and `dL/dB` across micro-batches while leaving RO PKU
/// base weights `W_base` untouched.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraGradAccum {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub grad_a: Vec<f32>,
    pub grad_b: Vec<f32>,
    pub micro_steps: u32,
}

impl LoraGradAccum {
    /// Allocate a zero-initialized gradient accumulator matching `adapter`.
    pub fn zeros_for(adapter: &LoraCraftAdapter) -> Self {
        Self {
            in_dim: adapter.in_dim,
            out_dim: adapter.out_dim,
            rank: adapter.rank,
            grad_a: vec![0.0f32; adapter.rank * adapter.in_dim],
            grad_b: vec![0.0f32; adapter.out_dim * adapter.rank],
            micro_steps: 0,
        }
    }

    /// Reset accumulated gradients to zero.
    pub fn zero(&mut self) {
        for g in &mut self.grad_a {
            *g = 0.0;
        }
        for g in &mut self.grad_b {
            *g = 0.0;
        }
        self.micro_steps = 0;
    }

    /// Accumulate LoRA backward gradients for one sample `(x, grad_y)`:
    /// - `h = A @ x`
    /// - `g_h = scale * (B^T @ grad_y)`
    /// - `grad_b[m, r] += scale * grad_y[m] * h[r]`
    /// - `grad_a[r, k] += g_h[r] * x[k]`
    ///
    /// Also returns `(h, g_h)` which can be passed directly into `spv_lora_bwd`.
    pub fn backward_accumulate(
        &mut self,
        adapter: &LoraCraftAdapter,
        x: &[f32],
        grad_y: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), KernelError> {
        if self.in_dim != adapter.in_dim
            || self.out_dim != adapter.out_dim
            || self.rank != adapter.rank
            || x.len() != adapter.in_dim
            || grad_y.len() != adapter.out_dim
        {
            return Err(KernelError::DimensionMismatch);
        }

        let h = adapter.project_down(x)?;
        let scale = adapter.scale();

        // g_h[r] = scale * sum_m B[m, r] * grad_y[m]
        let mut g_h = vec![0.0f32; self.rank];
        for m in 0..self.out_dim {
            let gy = grad_y[m];
            let b_row = &adapter.b[m * self.rank..(m + 1) * self.rank];
            for r in 0..self.rank {
                g_h[r] += b_row[r] * gy;
            }
        }
        for g in &mut g_h {
            *g *= scale;
        }

        // grad_b[m, r] += scale * grad_y[m] * h[r]
        for m in 0..self.out_dim {
            let s_gy = scale * grad_y[m];
            let gb_row = &mut self.grad_b[m * self.rank..(m + 1) * self.rank];
            for r in 0..self.rank {
                gb_row[r] += s_gy * h[r];
            }
        }

        // grad_a[r, k] += g_h[r] * x[k]
        for r in 0..self.rank {
            let gh_r = g_h[r];
            let ga_row = &mut self.grad_a[r * self.in_dim..(r + 1) * self.in_dim];
            for k in 0..self.in_dim {
                ga_row[k] += gh_r * x[k];
            }
        }

        self.micro_steps = self.micro_steps.saturating_add(1);
        Ok((h, g_h))
    }

    /// Global L2 norm of accumulated `(grad_a, grad_b)`.
    pub fn l2_norm(&self) -> f32 {
        let mut s = 0.0f32;
        for &g in &self.grad_a {
            s += g * g;
        }
        for &g in &self.grad_b {
            s += g * g;
        }
        sqrt_f32(s)
    }

    /// Apply clipped SGD update with decoupled weight decay to the `.craft` adapter.
    ///
    /// Mutates ONLY `adapter.a` and `adapter.b`; base weights `W_base` are untouched.
    pub fn apply_sgd(
        &self,
        adapter: &mut LoraCraftAdapter,
        lr: f32,
        weight_decay: f32,
        max_grad_norm: f32,
    ) -> Result<(), KernelError> {
        if self.in_dim != adapter.in_dim
            || self.out_dim != adapter.out_dim
            || self.rank != adapter.rank
        {
            return Err(KernelError::DimensionMismatch);
        }
        if lr < 0.0 || weight_decay < 0.0 || max_grad_norm <= 0.0 {
            return Err(KernelError::InvalidParameter);
        }
        let inv_steps = if self.micro_steps > 0 {
            1.0 / (self.micro_steps as f32)
        } else {
            1.0
        };
        let norm = self.l2_norm() * inv_steps;
        let clip_scale = if norm > max_grad_norm {
            max_grad_norm / norm
        } else {
            1.0
        };
        let eff_scale = inv_steps * clip_scale;

        for i in 0..adapter.a.len() {
            let g = self.grad_a[i] * eff_scale;
            adapter.a[i] = adapter.a[i] * (1.0 - lr * weight_decay) - lr * g;
        }
        for i in 0..adapter.b.len() {
            let g = self.grad_b[i] * eff_scale;
            adapter.b[i] = adapter.b[i] * (1.0 - lr * weight_decay) - lr * g;
        }
        Ok(())
    }
}

/// Pure-Rust reference oracle for the SOMA Fnords / EGM nightly recovery kernel
/// (`spv_fnords_recover`).
///
/// Updates candidate `.craft` adapter parameters `weights` in place using
/// Fisher/EGM elastic anchoring to the verified `anchor` epoch and symmetric
/// gradient clipping to reject anomalous "fnord" spikes:
///
/// `g_eff[i] = clamp(grad[i] + lambda * fisher[i] * (weights[i] - anchor[i]), -clip_val, clip_val)`
/// `weights[i] -= lr * g_eff[i]`
pub fn fnords_recover_step(
    weights: &mut [f32],
    anchor: &[f32],
    grad: &[f32],
    fisher: &[f32],
    lr: f32,
    lambda: f32,
    clip_val: f32,
) -> Result<(), KernelError> {
    let n = weights.len();
    if anchor.len() != n || grad.len() != n || fisher.len() != n {
        return Err(KernelError::DimensionMismatch);
    }
    if lr < 0.0 || lambda < 0.0 || clip_val <= 0.0 {
        return Err(KernelError::InvalidParameter);
    }
    for i in 0..n {
        let elastic = lambda * fisher[i] * (weights[i] - anchor[i]);
        let g = clamp_f32(grad[i] + elastic, -clip_val, clip_val);
        weights[i] -= lr * g;
    }
    Ok(())
}
