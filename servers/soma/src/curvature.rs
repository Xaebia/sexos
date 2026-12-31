// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc` diagonal Fisher / Hessian curvature estimator
//! ([`DiagonalCurvature`]) (`#![forbid(unsafe_code)]`, zero new deps).
//!
//! Tracks per-coordinate curvature sensitivity `s_i >= 0` for `ContinuumMemory` /
//! Living-Spine folding:
//! - EMA diagonal Fisher updates (`s_i <- decay * s_i + (1 - decay) * g_i^2`).
//! - Deterministic top-`k` protected coordinate selection and null-space projection mask.
//! - Exact `f64`-accumulated sensitivity-weighted L2 drift penalty:
//!   `sum_i s_i * (after_i - before_i)^2`.
//! - Strict guards against `NaN`, `±Inf`, negative sensitivities, zero-division, and overflow.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::SomaDaemonError;

/// Default exponential decay factor for diagonal Fisher sensitivity updates.
pub const DEFAULT_CURVATURE_DECAY: f32 = 0.9;

/// Default numerical floor guarding normalization against zero-division.
pub const DEFAULT_CURVATURE_EPS: f32 = 1.0e-8;

/// Diagonal Fisher / Hessian curvature estimator over `dim` parameter coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagonalCurvature {
    sensitivities: Vec<f32>,
    samples: u64,
    decay: f32,
    eps: f32,
}

impl DiagonalCurvature {
    /// Create a zero-initialized [`DiagonalCurvature`] estimator using default decay and epsilon.
    pub fn new(dim: usize) -> Self {
        Self {
            sensitivities: vec![0.0_f32; dim],
            samples: 0,
            decay: DEFAULT_CURVATURE_DECAY,
            eps: DEFAULT_CURVATURE_EPS,
        }
    }

    /// Create a zero-initialized estimator with validated `decay ∈ [0, 1)` and `eps > 0`.
    pub fn with_params(dim: usize, decay: f32, eps: f32) -> Result<Self, SomaDaemonError> {
        validate_params(decay, eps)?;
        Ok(Self {
            sensitivities: vec![0.0_f32; dim],
            samples: 0,
            decay,
            eps,
        })
    }

    /// Construct from precomputed non-negative finite diagonal sensitivities (e.g. offline Fisher/eigvals).
    pub fn from_sensitivities(
        sensitivities: Vec<f32>,
        decay: f32,
        eps: f32,
    ) -> Result<Self, SomaDaemonError> {
        validate_params(decay, eps)?;
        for (idx, &s) in sensitivities.iter().enumerate() {
            if !s.is_finite() || s < 0.0 {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "invalid curvature sensitivity at index {idx}: {s}"
                )));
            }
        }
        Ok(Self {
            sensitivities,
            samples: 1,
            decay,
            eps,
        })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.sensitivities.len()
    }

    #[inline]
    pub fn sensitivities(&self) -> &[f32] {
        &self.sensitivities
    }

    #[inline]
    pub const fn samples(&self) -> u64 {
        self.samples
    }

    #[inline]
    pub const fn decay(&self) -> f32 {
        self.decay
    }

    #[inline]
    pub const fn eps(&self) -> f32 {
        self.eps
    }

    /// Reset all sensitivities and sample count back to zero while keeping dimensions and hyperparams.
    pub fn reset(&mut self) {
        self.sensitivities.fill(0.0);
        self.samples = 0;
    }

    /// Update the diagonal Fisher estimate from a gradient vector `grad`.
    ///
    /// Computes `g_i^2` in `f64`, validates all inputs are finite before mutating (atomic reject),
    /// initializes unbiased on the first sample (`s_i = g_i^2`), and saturates huge finite
    /// squares to `f32::MAX` so internal state never becomes `NaN` or `±Inf`.
    pub fn observe_grad(&mut self, grad: &[f32]) -> Result<(), SomaDaemonError> {
        if grad.len() != self.sensitivities.len() {
            return Err(SomaDaemonError::CraftConflict(format!(
                "curvature grad len {} != dim {}",
                grad.len(),
                self.sensitivities.len()
            )));
        }
        for (idx, &g) in grad.iter().enumerate() {
            if !g.is_finite() {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "non-finite curvature grad at index {idx}"
                )));
            }
        }

        let first = self.samples == 0;
        let d = self.decay as f64;
        let one_minus_d = 1.0 - d;
        let max_f32 = f32::MAX as f64;

        for (s, &g) in self.sensitivities.iter_mut().zip(grad.iter()) {
            let gd = g as f64;
            let sq = gd * gd;
            let updated = if first {
                sq
            } else {
                d * (*s as f64) + one_minus_d * sq
            };
            *s = if !updated.is_finite() || updated > max_f32 {
                f32::MAX
            } else if updated < 0.0 {
                0.0
            } else {
                updated as f32
            };
        }
        self.samples = self.samples.saturating_add(1);
        Ok(())
    }

    /// Update sensitivities directly from a non-negative finite diagonal Hessian / Fisher vector.
    ///
    /// Rejects length mismatches, negatives, `NaN`, and `±Inf` without mutating state.
    pub fn observe_diag(&mut self, diag: &[f32]) -> Result<(), SomaDaemonError> {
        if diag.len() != self.sensitivities.len() {
            return Err(SomaDaemonError::CraftConflict(format!(
                "curvature diag len {} != dim {}",
                diag.len(),
                self.sensitivities.len()
            )));
        }
        for (idx, &v) in diag.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "invalid curvature diag at index {idx}: {v}"
                )));
            }
        }

        let first = self.samples == 0;
        let d = self.decay as f64;
        let one_minus_d = 1.0 - d;
        let max_f32 = f32::MAX as f64;

        for (s, &v) in self.sensitivities.iter_mut().zip(diag.iter()) {
            let vd = v as f64;
            let updated = if first {
                vd
            } else {
                d * (*s as f64) + one_minus_d * vd
            };
            *s = if !updated.is_finite() || updated > max_f32 {
                f32::MAX
            } else {
                updated as f32
            };
        }
        self.samples = self.samples.saturating_add(1);
        Ok(())
    }

    /// Return up to `top_k` coordinate indices ordered by strictly descending sensitivity,
    /// breaking ties deterministically by ascending index.
    pub fn top_k_indices(&self, top_k: usize) -> Vec<usize> {
        if top_k == 0 || self.sensitivities.is_empty() {
            return Vec::new();
        }
        let k = top_k.min(self.sensitivities.len());
        let mut indices: Vec<usize> = (0..self.sensitivities.len()).collect();
        let sort_key = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
        indices.sort_by(|&a, &b| {
            sort_key(self.sensitivities[b])
                .total_cmp(&sort_key(self.sensitivities[a]))
                .then_with(|| a.cmp(&b))
        });
        indices.truncate(k);
        indices
    }

    /// Return a boolean protection mask of length `self.dim()` where `true` marks the top-`k`
    /// highest-sensitivity coordinates (protected from destructive drift during folding).
    pub fn protected_mask(&self, top_k: usize) -> Vec<bool> {
        let mut mask = vec![false; self.sensitivities.len()];
        for idx in self.top_k_indices(top_k) {
            if let Some(slot) = mask.get_mut(idx) {
                *slot = true;
            }
        }
        mask
    }

    /// Project a candidate update `delta` onto the approximate null space by zeroing the
    /// top-`k` highest-sensitivity coordinates. Returns the count of zeroed coordinates.
    pub fn project_null_space(
        &self,
        delta: &mut [f32],
        top_k: usize,
    ) -> Result<usize, SomaDaemonError> {
        if delta.len() != self.sensitivities.len() {
            return Err(SomaDaemonError::CraftConflict(format!(
                "curvature delta len {} != dim {}",
                delta.len(),
                self.sensitivities.len()
            )));
        }
        for (idx, &v) in delta.iter().enumerate() {
            if !v.is_finite() {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "non-finite curvature delta at index {idx}"
                )));
            }
        }
        let mask = self.protected_mask(top_k);
        let mut protected_count = 0usize;
        for (d, &is_protected) in delta.iter_mut().zip(mask.iter()) {
            if is_protected {
                *d = 0.0;
                protected_count += 1;
            }
        }
        Ok(protected_count)
    }

    /// Return normalized sensitivities summing to `1.0`, or all zeros when total sensitivity
    /// is at or below `self.eps` (zero-division safe).
    pub fn normalized_sensitivities(&self) -> Vec<f32> {
        let mut sum = 0.0_f64;
        for &s in &self.sensitivities {
            if s.is_finite() && s > 0.0 {
                sum += s as f64;
            }
        }
        if !sum.is_finite() || sum <= self.eps as f64 {
            return vec![0.0_f32; self.sensitivities.len()];
        }
        let inv = 1.0 / sum;
        self.sensitivities
            .iter()
            .map(|&s| {
                if s.is_finite() && s > 0.0 {
                    ((s as f64) * inv) as f32
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Compute the exact sensitivity-weighted quadratic L2 drift penalty:
    /// `sum_i s_i * (after[i] - before[i])^2` accumulated in `f64`.
    pub fn weighted_drift(&self, before: &[f32], after: &[f32]) -> Result<f64, SomaDaemonError> {
        let dim = self.sensitivities.len();
        if before.len() != dim || after.len() != dim {
            return Err(SomaDaemonError::CraftConflict(format!(
                "weighted_drift len mismatch: before={}, after={}, dim={dim}",
                before.len(),
                after.len()
            )));
        }
        let mut total = 0.0_f64;
        for i in 0..dim {
            let b = before[i];
            let a = after[i];
            if !b.is_finite() || !a.is_finite() {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "non-finite weighted_drift input at index {i}"
                )));
            }
            let diff = (a as f64) - (b as f64);
            let term = (self.sensitivities[i] as f64) * (diff * diff);
            total += term;
            if !total.is_finite() {
                return Err(SomaDaemonError::CraftConflict(
                    "weighted_drift accumulator overflow".into(),
                ));
            }
        }
        Ok(total)
    }

    /// Compute the sensitivity-weighted quadratic L2 penalty for a displacement `delta`:
    /// `sum_i s_i * delta[i]^2` accumulated in `f64`.
    pub fn weighted_drift_delta(&self, delta: &[f32]) -> Result<f64, SomaDaemonError> {
        let dim = self.sensitivities.len();
        if delta.len() != dim {
            return Err(SomaDaemonError::CraftConflict(format!(
                "weighted_drift_delta len {} != dim {dim}",
                delta.len()
            )));
        }
        let mut total = 0.0_f64;
        for i in 0..dim {
            let d = delta[i];
            if !d.is_finite() {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "non-finite weighted_drift_delta input at index {i}"
                )));
            }
            let dd = d as f64;
            let term = (self.sensitivities[i] as f64) * (dd * dd);
            total += term;
            if !total.is_finite() {
                return Err(SomaDaemonError::CraftConflict(
                    "weighted_drift_delta accumulator overflow".into(),
                ));
            }
        }
        Ok(total)
    }
}

#[inline]
fn validate_params(decay: f32, eps: f32) -> Result<(), SomaDaemonError> {
    if !decay.is_finite() || !(0.0..1.0).contains(&decay) {
        return Err(SomaDaemonError::CraftConflict(format!(
            "curvature decay must be finite and in [0, 1), got {decay}"
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(SomaDaemonError::CraftConflict(format!(
            "curvature eps must be finite and > 0, got {eps}"
        )));
    }
    Ok(())
}
