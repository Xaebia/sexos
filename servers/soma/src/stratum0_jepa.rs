// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]`, zero-alloc, zero-`unsafe` online-learning Stratum-0 JEPA world model.
//!
//! Architecture (4,000 bytes of trainable `f32` weights — fits comfortably in L1d):
//! - State dim `D_Z = 16`, action/context dim `D_A = 8`, hidden dim `D_H = 24`.
//! - Residual transition predictor:
//!   `z_hat_{t+1} = z_t + W_out * tanh_approx(W_z * z_t + W_a * a_t + b_h) + b_out`
//! - Rational `tanh_approx(x) = x * (27 + x^2) / (27 + 9 * x^2)` clamped to `[-1, 1]` on `|x| >= 3`,
//!   with exact `C^1` analytical derivative `((9 - x^2) / (9 + 3 * x^2))^2` (zero `libm`).
//! - SIGReg-inspired anti-collapse variance floor using Tony Finch's exact online EWMA variance
//!   (reports `collapse_risk_q16` and applies a bounded variance-hinge repulsion if predictions
//!   collapse relative to healthy varying states).
//! - Exact analytical backprop with closed-form rank-1 global L2 gradient norm clipping,
//!   optional per-coordinate `protected_mask` null-space freezing, and atomic `NaN`/`Inf` rejection.
//! - Deterministic `SOMA-J0` fixed-size binary snapshot encode/decode with FNV-1a 64-bit integrity check.

#![forbid(unsafe_code)]

use core::fmt;

/// Latent state dimension (`z_t`, `z_next`).
pub const D_Z: usize = 16;
/// Action / context dimension (`a_t`).
pub const D_A: usize = 8;
/// Hidden layer width.
pub const D_H: usize = 24;

/// Total scalar trainable weight count (`W_z + W_a + b_h + W_out + b_out = 1,000`).
pub const WEIGHT_FLOAT_COUNT: usize = D_H * D_Z + D_H * D_A + D_H + D_Z * D_H + D_Z;
/// Total trainable weight footprint in bytes (`4,000` bytes < 16 KiB, L1d-resident).
pub const WEIGHT_BYTES: usize = WEIGHT_FLOAT_COUNT * 4;

/// Fixed-point Q16.16 unity (`1.0 == 65_536`), matching `sex_soma_abi::SurpriseEvent::surprise_q16`.
pub const Q16_ONE: u32 = 65_536;

/// Default deterministic initialization seed.
pub const DEFAULT_SEED: u64 = 0x504D_4130_4A45_5041;
/// Default SIGReg-inspired per-dimension variance floor.
pub const DEFAULT_MIN_VAR_FLOOR: f32 = 1.0e-2;
/// Default global L2 gradient clipping threshold.
pub const DEFAULT_GRAD_CLIP: f32 = 5.0;
/// Default anti-collapse variance-hinge weight.
pub const DEFAULT_VAR_REG_WEIGHT: f32 = 0.05;
/// Maximum absolute input coordinate accepted before atomic rejection (prevents overflow in `x^2`).
const MAX_ABS_INPUT: f32 = 1.0e12;
/// Maximum learning rate accepted to prevent finite-input weight explosion.
const MAX_LR: f32 = 100.0;
/// EWMA decay rate used after warmup (`steps > EWMA_WARMUP_STEPS`).
const EWMA_ALPHA: f32 = 0.05;
/// Number of initial observations using exact `1 / n` cumulative variance weighting.
const EWMA_WARMUP_STEPS: u64 = 20;

/// Binary magic header for `SOMA-J0` snapshots.
pub const JEPA_MAGIC: [u8; 8] = *b"SOMA-J0\0";
/// Snapshot format version.
pub const JEPA_FORMAT_VERSION: u32 = 1;
/// Header layout: `magic[8] + version u32 + d_z u32 + d_a u32 + d_h u32 + steps u64`.
const SNAPSHOT_HEADER_BYTES: usize = 8 + 4 + 4 + 4 + 4 + 8;
/// Config/risk layout: `min_var_floor f32 + grad_clip f32 + var_reg_weight f32 + collapse_risk_q16 u32`.
const SNAPSHOT_CONFIG_BYTES: usize = 16;
/// Running variance state layout: `mean_z[16] + var_z[16] + mean_hat[16] + var_hat[16]`.
const SNAPSHOT_STATS_BYTES: usize = D_Z * 4 * 4;
/// Trailing FNV-1a 64-bit integrity checksum size.
const SNAPSHOT_CHECKSUM_BYTES: usize = 8;
/// Exact fixed byte length of a `SOMA-J0` snapshot (`4,312` bytes).
pub const JEPA_SNAPSHOT_BYTES: usize = SNAPSHOT_HEADER_BYTES
    + SNAPSHOT_CONFIG_BYTES
    + SNAPSHOT_STATS_BYTES
    + WEIGHT_BYTES
    + SNAPSHOT_CHECKSUM_BYTES;

/// Errors returned when decoding or configuring [`Stratum0Jepa`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JepaError {
    /// Snapshot slice length does not equal [`JEPA_SNAPSHOT_BYTES`].
    InvalidLength { expected: usize, actual: usize },
    /// Missing or corrupted `SOMA-J0` magic header.
    InvalidMagic,
    /// Unsupported snapshot format version.
    UnsupportedVersion(u32),
    /// Encoded dimensions do not match `(D_Z, D_A, D_H)`.
    DimensionMismatch { d_z: u32, d_a: u32, d_h: u32 },
    /// Snapshot FNV-1a checksum mismatch (corrupted payload).
    ChecksumMismatch { expected: u64, actual: u64 },
    /// Snapshot or config contained a `NaN`, `±Inf`, or out-of-range float.
    InvalidFloat,
}

impl fmt::Display for JepaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength { expected, actual } => {
                write!(f, "invalid SOMA-J0 length: expected {expected}, got {actual}")
            }
            Self::InvalidMagic => write!(f, "invalid SOMA-J0 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SOMA-J0 version {v}"),
            Self::DimensionMismatch { d_z, d_a, d_h } => {
                write!(f, "SOMA-J0 dimension mismatch: ({d_z}, {d_a}, {d_h})")
            }
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "SOMA-J0 checksum mismatch: expected {expected:#x}, got {actual:#x}")
            }
            Self::InvalidFloat => write!(f, "SOMA-J0 contains non-finite or out-of-range float"),
        }
    }
}

/// Receipt emitted by [`Stratum0Jepa::predict_and_learn`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JepaStepReceipt {
    /// Predicted next latent state `z_hat_{t+1}` (zeros if rejected).
    pub z_hat: [f32; D_Z],
    /// Exact L2 prediction error `||z_hat - z_next||_2`.
    pub surprise: f32,
    /// Q16.16 fixed-point surprise matching `sex_soma_abi::SurpriseEvent::surprise_q16`.
    pub surprise_q16: u32,
    /// SIGReg-inspired anti-collapse risk in Q16.16 (`0` = healthy, `65_536` = full collapse).
    pub collapse_risk_q16: u32,
    /// Unclipped global L2 gradient norm over all 1,000 trainable parameters.
    pub grad_norm: f32,
    /// Whether global gradient clipping activated on this step.
    pub clipped: bool,
    /// Total accepted online learning steps completed.
    pub step: u64,
    /// `false` when input validation rejected `NaN`/`Inf`/invalid `lr` without mutating state.
    pub accepted: bool,
}

/// Online-learning Stratum-0 JEPA residual latent transition predictor (`4,000` bytes weights).
#[derive(Clone, Debug, PartialEq)]
pub struct Stratum0Jepa {
    // Row-major contiguous layouts for L1d / SIMD-friendly dot products and rank-1 updates.
    w_z: [[f32; D_Z]; D_H],
    w_a: [[f32; D_A]; D_H],
    b_h: [f32; D_H],
    w_out: [[f32; D_H]; D_Z],
    b_out: [f32; D_Z],
    // Online EWMA variance trackers for SIGReg-inspired anti-collapse monitoring.
    mean_z: [f32; D_Z],
    var_z: [f32; D_Z],
    mean_hat: [f32; D_Z],
    var_hat: [f32; D_Z],
    // Config and counters.
    min_var_floor: f32,
    grad_clip: f32,
    var_reg_weight: f32,
    last_collapse_risk_q16: u32,
    steps: u64,
}

impl Default for Stratum0Jepa {
    fn default() -> Self {
        Self::new()
    }
}

impl Stratum0Jepa {
    /// Construct a deterministically initialized predictor with default seed and hyperparameters.
    pub fn new() -> Self {
        Self::new_with_seed(DEFAULT_SEED)
    }

    /// Construct a deterministically initialized predictor from an explicit 64-bit seed.
    pub fn new_with_seed(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        // Xavier-scaled initialization; small non-zero w_out enables immediate hidden gradients.
        let mut w_z = [[0.0_f32; D_Z]; D_H];
        let mut w_a = [[0.0_f32; D_A]; D_H];
        let mut w_out = [[0.0_f32; D_H]; D_Z];
        for h in 0..D_H {
            for k in 0..D_Z {
                w_z[h][k] = rng.next_signed(0.25);
            }
            for m in 0..D_A {
                w_a[h][m] = rng.next_signed(0.28);
            }
        }
        for i in 0..D_Z {
            for h in 0..D_H {
                w_out[i][h] = rng.next_signed(0.06);
            }
        }

        Self {
            w_z,
            w_a,
            b_h: [0.0_f32; D_H],
            w_out,
            b_out: [0.0_f32; D_Z],
            mean_z: [0.0_f32; D_Z],
            var_z: [0.0_f32; D_Z],
            mean_hat: [0.0_f32; D_Z],
            var_hat: [0.0_f32; D_Z],
            min_var_floor: DEFAULT_MIN_VAR_FLOOR,
            grad_clip: DEFAULT_GRAD_CLIP,
            var_reg_weight: DEFAULT_VAR_REG_WEIGHT,
            last_collapse_risk_q16: 0,
            steps: 0,
        }
    }

    /// Configure anti-collapse variance floor, gradient clip norm, and variance-hinge weight.
    pub fn set_hyperparams(
        &mut self,
        min_var_floor: f32,
        grad_clip: f32,
        var_reg_weight: f32,
    ) -> Result<(), JepaError> {
        if !validate_hyperparams(min_var_floor, grad_clip, var_reg_weight) {
            return Err(JepaError::InvalidFloat);
        }
        self.min_var_floor = min_var_floor;
        self.grad_clip = grad_clip;
        self.var_reg_weight = var_reg_weight;
        Ok(())
    }

    /// Total accepted online learning steps performed so far.
    #[inline]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Latest SIGReg-inspired collapse risk in Q16.16 (`0..=65_536`).
    #[inline]
    pub const fn collapse_risk_q16(&self) -> u32 {
        self.last_collapse_risk_q16
    }

    /// Online per-dimension running variance of observed states `z_t`.
    #[inline]
    pub const fn dim_variance(&self) -> &[f32; D_Z] {
        &self.var_z
    }

    /// Online per-dimension running variance of predicted states `z_hat`.
    #[inline]
    pub const fn predicted_variance(&self) -> &[f32; D_Z] {
        &self.var_hat
    }

    /// Read-only view of `W_out` (for null-space / protection inspection and tests).
    #[inline]
    pub const fn w_out(&self) -> &[[f32; D_H]; D_Z] {
        &self.w_out
    }

    /// Read-only view of `b_out` (for null-space / protection inspection and tests).
    #[inline]
    pub const fn b_out(&self) -> &[f32; D_Z] {
        &self.b_out
    }

    /// Trainable weight footprint in bytes (`4,000` bytes).
    #[inline]
    pub const fn weight_bytes() -> usize {
        WEIGHT_BYTES
    }

    /// Single-step residual latent prediction without learning or mutating state.
    #[inline]
    pub fn predict(&self, z_t: &[f32; D_Z], a_t: &[f32; D_A]) -> [f32; D_Z] {
        let mut hid = [0.0_f32; D_H];
        for h in 0..D_H {
            let mut acc = self.b_h[h];
            let wz = &self.w_z[h];
            for k in 0..D_Z {
                acc += wz[k] * z_t[k];
            }
            let wa = &self.w_a[h];
            for m in 0..D_A {
                acc += wa[m] * a_t[m];
            }
            hid[h] = tanh_approx(acc);
        }

        let mut z_hat = [0.0_f32; D_Z];
        for i in 0..D_Z {
            let mut delta = self.b_out[i];
            let wo = &self.w_out[i];
            for h in 0..D_H {
                delta += wo[h] * hid[h];
            }
            z_hat[i] = z_t[i] + delta;
        }
        z_hat
    }

    /// Multi-step latent imagination rollout using `actions` without executing real actions.
    #[inline]
    pub fn imagine(&self, z_0: &[f32; D_Z], actions: &[[f32; D_A]]) -> [f32; D_Z] {
        let mut z = *z_0;
        for a in actions {
            z = self.predict(&z, a);
        }
        z
    }

    /// Run one forward prediction, exact analytical backprop step, gradient clipping,
    /// optional `protected_mask` null-space freezing, and online anti-collapse variance update.
    ///
    /// Atomically rejects `NaN`, `±Inf`, excessively large coordinates, or invalid `lr`
    /// without mutating weights or running variance statistics.
    pub fn predict_and_learn(
        &mut self,
        z_t: &[f32; D_Z],
        a_t: &[f32; D_A],
        z_next: &[f32; D_Z],
        lr: f32,
        protected_mask: Option<&[bool; D_Z]>,
    ) -> JepaStepReceipt {
        if !lr.is_finite()
            || lr < 0.0
            || lr > MAX_LR
            || !all_bounded_finite(z_t)
            || !all_bounded_finite(a_t)
            || !all_bounded_finite(z_next)
        {
            return self.rejected_receipt();
        }

        // 1. Forward pass saving activations and exact rational-tanh derivatives (1 div / hidden unit).
        let mut hid = [0.0_f32; D_H];
        let mut d_tanh = [0.0_f32; D_H];
        let mut hid_sq = 0.0_f32;
        for h in 0..D_H {
            let mut acc = self.b_h[h];
            let wz = &self.w_z[h];
            for k in 0..D_Z {
                acc += wz[k] * z_t[k];
            }
            let wa = &self.w_a[h];
            for m in 0..D_A {
                acc += wa[m] * a_t[m];
            }
            let (yv, dyv) = tanh_approx_and_deriv(acc);
            hid[h] = yv;
            d_tanh[h] = dyv;
            hid_sq += yv * yv;
        }

        let mut z_hat = [0.0_f32; D_Z];
        let mut err = [0.0_f32; D_Z];
        let mut err_sq_full = 0.0_f32;
        for i in 0..D_Z {
            let mut delta = self.b_out[i];
            let wo = &self.w_out[i];
            for h in 0..D_H {
                delta += wo[h] * hid[h];
            }
            let pred = z_t[i] + delta;
            let e = pred - z_next[i];
            if !pred.is_finite() || !e.is_finite() {
                return self.rejected_receipt();
            }
            z_hat[i] = pred;
            err[i] = e;
            err_sq_full += e * e;
        }
        if !err_sq_full.is_finite() {
            return self.rejected_receipt();
        }

        // 2. Preview online EWMA variances (no mutation yet so rejection stays atomic).
        let next_step = self.steps.saturating_add(1);
        let alpha = if next_step <= EWMA_WARMUP_STEPS {
            1.0 / (next_step as f32)
        } else {
            EWMA_ALPHA
        };
        let one_minus_alpha = 1.0 - alpha;

        let mut next_mean_z = [0.0_f32; D_Z];
        let mut next_var_z = [0.0_f32; D_Z];
        let mut next_mean_hat = [0.0_f32; D_Z];
        let mut next_var_hat = [0.0_f32; D_Z];
        for i in 0..D_Z {
            let dz = z_t[i] - self.mean_z[i];
            next_mean_z[i] = self.mean_z[i] + alpha * dz;
            next_var_z[i] = (one_minus_alpha * (self.var_z[i] + alpha * dz * dz)).max(0.0);

            let dh = z_hat[i] - self.mean_hat[i];
            next_mean_hat[i] = self.mean_hat[i] + alpha * dh;
            next_var_hat[i] = (one_minus_alpha * (self.var_hat[i] + alpha * dh * dh)).max(0.0);
        }

        // 3. Build effective output gradient: null-space freeze protected coordinates + variance hinge.
        let target_std = sqrt_f32(self.min_var_floor);
        let mut err_eff = [0.0_f32; D_Z];
        let mut err_eff_sq = 0.0_f32;
        for i in 0..D_Z {
            if protected_mask.is_some_and(|m| m[i]) {
                err_eff[i] = 0.0;
                continue;
            }
            let mut g = err[i];
            if self.var_reg_weight > 0.0
                && next_step >= 4
                && next_var_z[i] >= self.min_var_floor
                && next_var_hat[i] < self.min_var_floor
            {
                let std_hat = sqrt_f32(next_var_hat[i] + 1.0e-8);
                let shortfall = target_std - std_hat;
                if shortfall > 0.0 {
                    let push = -self.var_reg_weight
                        * shortfall
                        * (z_hat[i] - next_mean_hat[i])
                        / std_hat;
                    g += clamp_f32(push, -0.5, 0.5);
                }
            }
            err_eff[i] = g;
            err_eff_sq += g * g;
        }

        // 4. Backpropagate to hidden pre-activations (using pre-update W_out).
        let mut d_hid = [0.0_f32; D_H];
        for i in 0..D_Z {
            let ei = err_eff[i];
            if ei == 0.0 {
                continue;
            }
            let wo = &self.w_out[i];
            for h in 0..D_H {
                d_hid[h] += ei * wo[h];
            }
        }
        let mut d_pre = [0.0_f32; D_H];
        let mut d_pre_sq = 0.0_f32;
        for h in 0..D_H {
            let dp = d_hid[h] * d_tanh[h];
            d_pre[h] = dp;
            d_pre_sq += dp * dp;
        }

        // 5. Exact closed-form global L2 gradient norm via rank-1 outer product identity:
        //    ||e * h^T||_F^2 = ||e||^2 * ||h||^2, etc. (zero temporary gradient matrices!).
        let mut z_sq = 0.0_f32;
        for k in 0..D_Z {
            z_sq += z_t[k] * z_t[k];
        }
        let mut a_sq = 0.0_f32;
        for m in 0..D_A {
            a_sq += a_t[m] * a_t[m];
        }
        let grad_norm_sq = err_eff_sq * (1.0 + hid_sq) + d_pre_sq * (1.0 + z_sq + a_sq);
        if !grad_norm_sq.is_finite() {
            return self.rejected_receipt();
        }
        let grad_norm = sqrt_f32(grad_norm_sq);
        let (scale, clipped) = if grad_norm > self.grad_clip && grad_norm > 0.0 {
            (self.grad_clip / grad_norm, true)
        } else {
            (1.0, false)
        };
        let eff_lr = lr * scale;
        if !eff_lr.is_finite() {
            return self.rejected_receipt();
        }

        // 6. Commit online variance stats and collapse risk.
        self.mean_z = next_mean_z;
        self.var_z = next_var_z;
        self.mean_hat = next_mean_hat;
        self.var_hat = next_var_hat;
        self.steps = next_step;

        let collapse_risk_q16 = if next_step < 2 {
            0
        } else {
            let inv_floor = 1.0 / self.min_var_floor;
            let mut risk_sum = 0.0_f32;
            for i in 0..D_Z {
                let eff_var = if next_var_hat[i] < next_var_z[i] {
                    next_var_hat[i]
                } else {
                    next_var_z[i]
                };
                if eff_var < self.min_var_floor {
                    risk_sum += (self.min_var_floor - eff_var) * inv_floor;
                }
            }
            risk_to_q16(risk_sum * (1.0 / D_Z as f32))
        };
        self.last_collapse_risk_q16 = collapse_risk_q16;

        // 7. Single-pass fused parameter update (skips protected output rows completely).
        if eff_lr > 0.0 {
            for i in 0..D_Z {
                let ei = err_eff[i];
                if ei == 0.0 || protected_mask.is_some_and(|m| m[i]) {
                    continue;
                }
                let step_i = eff_lr * ei;
                self.b_out[i] -= step_i;
                let wo = &mut self.w_out[i];
                for h in 0..D_H {
                    wo[h] -= step_i * hid[h];
                }
            }
            for h in 0..D_H {
                let dp = d_pre[h];
                if dp == 0.0 {
                    continue;
                }
                let step_h = eff_lr * dp;
                self.b_h[h] -= step_h;
                let wz = &mut self.w_z[h];
                for k in 0..D_Z {
                    wz[k] -= step_h * z_t[k];
                }
                let wa = &mut self.w_a[h];
                for m in 0..D_A {
                    wa[m] -= step_h * a_t[m];
                }
            }
        }

        let surprise = sqrt_f32(err_sq_full);
        JepaStepReceipt {
            z_hat,
            surprise,
            surprise_q16: to_q16_u32(surprise),
            collapse_risk_q16,
            grad_norm,
            clipped,
            step: self.steps,
            accepted: true,
        }
    }

    /// Encode weights, running variance state, config, and checksum into a `SOMA-J0` byte array.
    pub fn encode_bytes(&self) -> [u8; JEPA_SNAPSHOT_BYTES] {
        let mut out = [0u8; JEPA_SNAPSHOT_BYTES];
        let mut pos = 0usize;

        put_slice(&mut out, &mut pos, &JEPA_MAGIC);
        put_u32(&mut out, &mut pos, JEPA_FORMAT_VERSION);
        put_u32(&mut out, &mut pos, D_Z as u32);
        put_u32(&mut out, &mut pos, D_A as u32);
        put_u32(&mut out, &mut pos, D_H as u32);
        put_u64(&mut out, &mut pos, self.steps);

        put_f32(&mut out, &mut pos, self.min_var_floor);
        put_f32(&mut out, &mut pos, self.grad_clip);
        put_f32(&mut out, &mut pos, self.var_reg_weight);
        put_u32(&mut out, &mut pos, self.last_collapse_risk_q16);

        put_f32_array(&mut out, &mut pos, &self.mean_z);
        put_f32_array(&mut out, &mut pos, &self.var_z);
        put_f32_array(&mut out, &mut pos, &self.mean_hat);
        put_f32_array(&mut out, &mut pos, &self.var_hat);

        for row in &self.w_z {
            put_f32_array(&mut out, &mut pos, row);
        }
        for row in &self.w_a {
            put_f32_array(&mut out, &mut pos, row);
        }
        put_f32_array(&mut out, &mut pos, &self.b_h);
        for row in &self.w_out {
            put_f32_array(&mut out, &mut pos, row);
        }
        put_f32_array(&mut out, &mut pos, &self.b_out);

        let checksum = fnv1a_64(&out[..pos]);
        put_u64(&mut out, &mut pos, checksum);
        debug_assert_eq!(pos, JEPA_SNAPSHOT_BYTES);
        out
    }

    /// Decode a deterministic `SOMA-J0` binary snapshot, rejecting corruption and non-finite floats.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, JepaError> {
        if bytes.len() != JEPA_SNAPSHOT_BYTES {
            return Err(JepaError::InvalidLength {
                expected: JEPA_SNAPSHOT_BYTES,
                actual: bytes.len(),
            });
        }
        let body_len = JEPA_SNAPSHOT_BYTES - SNAPSHOT_CHECKSUM_BYTES;
        let expected_cksum = u64::from_le_bytes(
            bytes[body_len..JEPA_SNAPSHOT_BYTES]
                .try_into()
                .map_err(|_| JepaError::InvalidLength {
                    expected: JEPA_SNAPSHOT_BYTES,
                    actual: bytes.len(),
                })?,
        );
        let actual_cksum = fnv1a_64(&bytes[..body_len]);
        if actual_cksum != expected_cksum {
            return Err(JepaError::ChecksumMismatch {
                expected: expected_cksum,
                actual: actual_cksum,
            });
        }

        let mut pos = 0usize;
        if &bytes[pos..pos + 8] != &JEPA_MAGIC {
            return Err(JepaError::InvalidMagic);
        }
        pos += 8;

        let version = take_u32(bytes, &mut pos);
        if version != JEPA_FORMAT_VERSION {
            return Err(JepaError::UnsupportedVersion(version));
        }
        let d_z = take_u32(bytes, &mut pos);
        let d_a = take_u32(bytes, &mut pos);
        let d_h = take_u32(bytes, &mut pos);
        if d_z != D_Z as u32 || d_a != D_A as u32 || d_h != D_H as u32 {
            return Err(JepaError::DimensionMismatch { d_z, d_a, d_h });
        }
        let steps = take_u64(bytes, &mut pos);

        let min_var_floor = take_finite_f32(bytes, &mut pos)?;
        let grad_clip = take_finite_f32(bytes, &mut pos)?;
        let var_reg_weight = take_finite_f32(bytes, &mut pos)?;
        if !validate_hyperparams(min_var_floor, grad_clip, var_reg_weight) {
            return Err(JepaError::InvalidFloat);
        }
        let last_collapse_risk_q16 = take_u32(bytes, &mut pos);
        if last_collapse_risk_q16 > Q16_ONE {
            return Err(JepaError::InvalidFloat);
        }

        let mean_z = take_finite_array::<D_Z>(bytes, &mut pos)?;
        let var_z = take_nonneg_finite_array::<D_Z>(bytes, &mut pos)?;
        let mean_hat = take_finite_array::<D_Z>(bytes, &mut pos)?;
        let var_hat = take_nonneg_finite_array::<D_Z>(bytes, &mut pos)?;

        let mut w_z = [[0.0_f32; D_Z]; D_H];
        for row in &mut w_z {
            *row = take_finite_array::<D_Z>(bytes, &mut pos)?;
        }
        let mut w_a = [[0.0_f32; D_A]; D_H];
        for row in &mut w_a {
            *row = take_finite_array::<D_A>(bytes, &mut pos)?;
        }
        let b_h = take_finite_array::<D_H>(bytes, &mut pos)?;
        let mut w_out = [[0.0_f32; D_H]; D_Z];
        for row in &mut w_out {
            *row = take_finite_array::<D_H>(bytes, &mut pos)?;
        }
        let b_out = take_finite_array::<D_Z>(bytes, &mut pos)?;
        debug_assert_eq!(pos, body_len);

        Ok(Self {
            w_z,
            w_a,
            b_h,
            w_out,
            b_out,
            mean_z,
            var_z,
            mean_hat,
            var_hat,
            min_var_floor,
            grad_clip,
            var_reg_weight,
            last_collapse_risk_q16,
            steps,
        })
    }

    #[inline]
    fn rejected_receipt(&self) -> JepaStepReceipt {
        JepaStepReceipt {
            z_hat: [0.0_f32; D_Z],
            surprise: 0.0,
            surprise_q16: 0,
            collapse_risk_q16: self.last_collapse_risk_q16,
            grad_norm: 0.0,
            clipped: false,
            step: self.steps,
            accepted: false,
        }
    }
}

/// Rational `#![no_std]` `tanh(x) = x * (27 + x^2) / (27 + 9 * x^2)` clamped to `[-1, 1]`.
#[inline]
pub fn tanh_approx(x: f32) -> f32 {
    if x <= -3.0 {
        return -1.0;
    }
    if x >= 3.0 {
        return 1.0;
    }
    let x2 = x * x;
    let inv_d = 1.0 / (27.0 + 9.0 * x2);
    x * (27.0 + x2) * inv_d
}

/// Rational `tanh_approx(x)` paired with its exact `C^1` analytical derivative
/// `((9 - x^2) / (9 + 3 * x^2))^2`, sharing one reciprocal across both outputs.
#[inline]
pub fn tanh_approx_and_deriv(x: f32) -> (f32, f32) {
    if x <= -3.0 {
        return (-1.0, 0.0);
    }
    if x >= 3.0 {
        return (1.0, 0.0);
    }
    let x2 = x * x;
    let inv_d = 1.0 / (27.0 + 9.0 * x2);
    let y = x * (27.0 + x2) * inv_d;
    let r = (3.0 * (9.0 - x2)) * inv_d;
    (y, r * r)
}

/// Pure `#![no_std]` IEEE-754 seed + 3-step Newton-Raphson `sqrt(x)` for `x >= 0`.
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    if x < 0.0 || x.is_nan() {
        return f32::NAN;
    }
    if !x.is_finite() {
        return f32::INFINITY;
    }
    let (xs, scale) = if x < 1.175_494_4e-38_f32 {
        (x * 16_777_216.0, 1.0 / 4_096.0)
    } else {
        (x, 1.0)
    };
    let mut y = f32::from_bits((xs.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5 * (y + xs / y);
    y = 0.5 * (y + xs / y);
    y = 0.5 * (y + xs / y);
    y * scale
}

#[inline]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
fn all_bounded_finite(xs: &[f32]) -> bool {
    for &x in xs {
        if !x.is_finite() || x > MAX_ABS_INPUT || x < -MAX_ABS_INPUT {
            return false;
        }
    }
    true
}

#[inline]
fn validate_hyperparams(min_var_floor: f32, grad_clip: f32, var_reg_weight: f32) -> bool {
    min_var_floor.is_finite()
        && min_var_floor > 0.0
        && grad_clip.is_finite()
        && grad_clip > 0.0
        && var_reg_weight.is_finite()
        && var_reg_weight >= 0.0
}

#[inline]
fn to_q16_u32(x: f32) -> u32 {
    if !(x > 0.0) {
        return 0;
    }
    let scaled = (x as f64) * (Q16_ONE as f64);
    if scaled >= (u32::MAX as f64) {
        u32::MAX
    } else {
        (scaled + 0.5) as u32
    }
}

#[inline]
fn risk_to_q16(r: f32) -> u32 {
    if !(r > 0.0) {
        return 0;
    }
    if r >= 1.0 {
        return Q16_ONE;
    }
    ((r as f64) * (Q16_ONE as f64) + 0.5) as u32
}

/// Deterministic SplitMix64 PRNG for zero-dep weight initialization.
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform value in `[-limit, +limit]`.
    #[inline]
    fn next_signed(&mut self, limit: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 * (1.0 / ((1u32 << 24) as f32));
        (u * 2.0 - 1.0) * limit
    }
}

/// FNV-1a 64-bit checksum for `SOMA-J0` snapshot corruption detection.
#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[inline]
fn put_slice(out: &mut [u8], pos: &mut usize, src: &[u8]) {
    let end = *pos + src.len();
    out[*pos..end].copy_from_slice(src);
    *pos = end;
}

#[inline]
fn put_u32(out: &mut [u8], pos: &mut usize, v: u32) {
    put_slice(out, pos, &v.to_le_bytes());
}

#[inline]
fn put_u64(out: &mut [u8], pos: &mut usize, v: u64) {
    put_slice(out, pos, &v.to_le_bytes());
}

#[inline]
fn put_f32(out: &mut [u8], pos: &mut usize, v: f32) {
    put_slice(out, pos, &v.to_le_bytes());
}

#[inline]
fn put_f32_array<const N: usize>(out: &mut [u8], pos: &mut usize, xs: &[f32; N]) {
    for &x in xs {
        put_f32(out, pos, x);
    }
}

#[inline]
fn take_u32(src: &[u8], pos: &mut usize) -> u32 {
    let b = [src[*pos], src[*pos + 1], src[*pos + 2], src[*pos + 3]];
    *pos += 4;
    u32::from_le_bytes(b)
}

#[inline]
fn take_u64(src: &[u8], pos: &mut usize) -> u64 {
    let b = [
        src[*pos],
        src[*pos + 1],
        src[*pos + 2],
        src[*pos + 3],
        src[*pos + 4],
        src[*pos + 5],
        src[*pos + 6],
        src[*pos + 7],
    ];
    *pos += 8;
    u64::from_le_bytes(b)
}

#[inline]
fn take_finite_f32(src: &[u8], pos: &mut usize) -> Result<f32, JepaError> {
    let v = f32::from_bits(take_u32(src, pos));
    if v.is_finite() {
        Ok(v)
    } else {
        Err(JepaError::InvalidFloat)
    }
}

#[inline]
fn take_finite_array<const N: usize>(src: &[u8], pos: &mut usize) -> Result<[f32; N], JepaError> {
    let mut out = [0.0_f32; N];
    for slot in &mut out {
        *slot = take_finite_f32(src, pos)?;
    }
    Ok(out)
}

#[inline]
fn take_nonneg_finite_array<const N: usize>(
    src: &[u8],
    pos: &mut usize,
) -> Result<[f32; N], JepaError> {
    let out = take_finite_array::<N>(src, pos)?;
    for &x in &out {
        if x < 0.0 {
            return Err(JepaError::InvalidFloat);
        }
    }
    Ok(out)
}
