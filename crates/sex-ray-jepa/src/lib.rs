// SPDX-License-Identifier: Apache-2.0 OR MIT
//! `sex-ray-jepa`: Reusable `#![no_std]`, `#![forbid(unsafe_code)]`, WGSL/GPU-ready unbiased
//! Ray-JEPA tile SPP scheduler backed directly by `sex-soma-abi`.
//!
//! # Unbiasedness Contract
//! Current-frame Monte Carlo radiance (`sample_0`) is **structurally absent** from
//! [`TileGbufferSummary`]. Every SPP decision depends exclusively on:
//! - Completed prior-frame (`t-1`) luminance mean & perceptual ACES variance
//! - Deterministic primary-hit G-buffer geometry (`albedo_mean`, `normal_var`, `depth_var`,
//!   `edge_factor`, `disocclusion_flag`, `depth_mean`)
//! - Known [`FrameAction`] camera delta & light flux ratio (`surge` / `decay`)
//!
//! This eliminates optional-stopping negative energy drift while retaining 100% of traced rays.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod math;
pub mod wgsl;

use alloc::vec;
use alloc::vec::Vec;
use core::mem::{align_of, size_of};

use math::{
    abs_f32, clamp_nonneg_finite_fast, exp_f32_finite, exp_m1_nonneg_fast, exp_m1_strip,
    hash_latent6, is_nonfinite_bits, ln_1p_nonneg_fast, ln_1p_strip, ln_f32, round_to_i64,
    round_to_u32, rsqrt_f32, sanitize_finite, sqrt_f32, sqrt_nonneg_fast, sqrt_strip_inplace,
    STRIP,
};
pub use sex_soma_abi::{JepaDomain, SurpriseEvent, VERIFY_RAY_ENERGY_CONSERVED};
pub use wgsl::{
    WGSL_FRAME_ACTION_STRUCT, WGSL_PLUCKER_RAY_QUERY_STRUCT, WGSL_RAY_JEPA_ADAPTIVE_SPP,
    WGSL_TILE_BUDGET_STRUCT, WGSL_TILE_GBUFFER_SUMMARY_STRUCT,
};

/// Compact unbiased tile latent dimension:
/// `[ln(1 + prev_lum_mean), sqrt(prev_aces_var), albedo_mean, depth_mean, edge_factor, geom_std]`.
pub const LATENT_DIM: usize = 6;
/// Normalized action dimension: `[dx, dy, dz, dyaw*2, dpitch*2, dlum, 1.0]`.
pub const ACTION_DIM: usize = 7;

/// Companion blind-spot diagnostic flags stored in [`TileBudgetOut::blind_spot_mask`]
/// and `SurpriseEvent::reserved` (kept separate from `sex-soma-abi`'s 16-bit `verifier_flags`).
pub const BLIND_SPOT_FIREFLY: u32 = 1 << 0;
pub const BLIND_SPOT_CLAMPED: u32 = 1 << 1;
pub const BLIND_SPOT_DISOCCLUSION: u32 = 1 << 2;
pub const BLIND_SPOT_ENERGY_DRIFT: u32 = 1 << 3;
/// Rising chromatic/intensity light spike (e.g. Frame 8).
pub const BLIND_SPOT_LIGHT_PULSE_SURGE: u32 = 1 << 4;
/// Backwards-compatible alias for the surge bit.
pub const BLIND_SPOT_LIGHT_PULSE: u32 = BLIND_SPOT_LIGHT_PULSE_SURGE;
/// Falling recovery step immediately following a light surge (e.g. Frame 9).
pub const BLIND_SPOT_LIGHT_PULSE_DECAY: u32 = 1 << 5;

/// Optional bitflags packed into [`TileGbufferSummary::disocclusion_flag`].
/// Any non-zero value with bit 0 set marks the tile as disoccluded.
pub const GBUF_FLAG_DISOCCLUDED: u32 = 1 << 0;
/// Tile contains meaningful specular/dielectric primary hits.
pub const GBUF_FLAG_SPECULAR: u32 = 1 << 1;
/// Tile is fully covered by a flat saturated emitter (safe to keep at 1 SPP).
pub const GBUF_FLAG_FLAT_EMITTER: u32 = 1 << 2;
/// Prior frame (`t-1`) reported clamped path radiance in this tile.
pub const GBUF_FLAG_PREV_CLAMPED: u32 = 1 << 3;

/// [`FrameAction::pulse_state`] encodings (`0` auto-detects from `delta_light_flux`).
pub const PULSE_AUTO: u32 = 0;
pub const PULSE_SURGE: u32 = 1;
pub const PULSE_DECAY: u32 = 2;

/// Budget multiplier applied during a rising light pulse (`4.0 -> 7.5` SPP).
pub const SURGE_BUDGET_MULT: f32 = 1.875;
/// Budget multiplier applied during post-pulse recovery decay (`4.0 -> 5.8` SPP).
pub const DECAY_BUDGET_MULT: f32 = 1.45;
/// Log-flux threshold (`|ln(L_t / L_{t-1})| > 0.40`, ~1.49x / 0.67x) triggering pulse mode.
pub const PULSE_LOG_FLUX_THRESHOLD: f32 = 0.40;

// Fixed-point `u16` quantization scales for compact `21 B/tile` history blocks (`< 0.001` step).
const Q_Z0_SCALE: f32 = 4096.0;
const Q_Z0_INV: f32 = 1.0 / 4096.0;
const Q_Z1_SCALE: f32 = 65_535.0;
const Q_Z1_INV: f32 = 1.0 / 65_535.0;
const Q_Z2_SCALE: f32 = 32_768.0;
const Q_Z2_INV: f32 = 1.0 / 32_768.0;
const Q_Z3_SCALE: f32 = 65_535.0;
const Q_Z3_INV: f32 = 1.0 / 65_535.0;
const Q_Z4_SCALE: f32 = 16_384.0;
const Q_Z4_INV: f32 = 1.0 / 16_384.0;
const Q_Z5_SCALE: f32 = 16_384.0;
const Q_Z5_INV: f32 = 1.0 / 16_384.0;
const Q_SUR_SCALE: f32 = 1024.0;
const Q_SUR_INV: f32 = 1.0 / 1024.0;
const Q_GAIN_SCALE: f32 = 16_384.0;
const Q_GAIN_INV: f32 = 1.0 / 16_384.0;
const Q_GAIN_ONE: u16 = 16_384;

/// Classification of sudden scene lighting changes derived from [`FrameAction`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LightPulseKind {
    #[default]
    None = 0,
    Surge = 1,
    Decay = 2,
}

impl LightPulseKind {
    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub const fn blind_spot_flag(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Surge => BLIND_SPOT_LIGHT_PULSE_SURGE,
            Self::Decay => BLIND_SPOT_LIGHT_PULSE_DECAY,
        }
    }

    #[inline]
    pub const fn budget_multiplier(self) -> f32 {
        match self {
            Self::None => 1.0,
            Self::Surge => SURGE_BUDGET_MULT,
            Self::Decay => DECAY_BUDGET_MULT,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Surge => "surge",
            Self::Decay => "decay",
        }
    }
}

/// Strictly 32-byte WGSL/GPU-ready POD tile summary containing ONLY deterministic primary-hit
/// G-buffer statistics and completed previous-frame (`t-1`) luminance/ACES variance.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TileGbufferSummary {
    /// Mean primary albedo luminance (`[0, 1.5]`).
    pub albedo_mean: f32,
    /// Primary-hit surface normal variance (`>= 0`).
    pub normal_var: f32,
    /// Primary-hit normalized depth variance (`>= 0`).
    pub depth_var: f32,
    /// Geometric silhouette/material edge factor (`>= 0`, typically `[0, 1]`).
    pub edge_factor: f32,
    /// Bit 0 = disoccluded (`GBUF_FLAG_DISOCCLUDED`), plus optional `GBUF_FLAG_*` bits.
    pub disocclusion_flag: u32,
    /// Completed prior-frame (`t-1`) mean linear luminance (`>= 0`).
    pub prev_lum_mean: f32,
    /// Completed prior-frame (`t-1`) perceptual ACES+sRGB luminance variance (`>= 0`).
    pub prev_aces_var: f32,
    /// Mean normalized primary depth (`[0, 1]`).
    pub depth_mean: f32,
}

const _: () = assert!(size_of::<TileGbufferSummary>() == 32);
const _: () = assert!(align_of::<TileGbufferSummary>() == 4);

impl TileGbufferSummary {
    #[inline]
    pub const fn is_disoccluded(&self) -> bool {
        (self.disocclusion_flag & GBUF_FLAG_DISOCCLUDED) != 0
    }

    #[inline]
    pub const fn is_specular(&self) -> bool {
        (self.disocclusion_flag & GBUF_FLAG_SPECULAR) != 0
    }

    #[inline]
    pub const fn is_flat_emitter(&self) -> bool {
        (self.disocclusion_flag & GBUF_FLAG_FLAT_EMITTER) != 0
    }

    #[inline]
    pub const fn has_prev_clamped(&self) -> bool {
        (self.disocclusion_flag & GBUF_FLAG_PREV_CLAMPED) != 0
    }

    #[inline(always)]
    fn sanitized_parts(&self) -> (f32, f32, f32, f32, f32, f32, f32) {
        let sum = self.albedo_mean
            + self.normal_var
            + self.depth_var
            + self.edge_factor
            + self.prev_lum_mean
            + self.prev_aces_var
            + self.depth_mean;
        if !is_nonfinite_bits(sum) {
            (
                clamp_nonneg_finite_fast(self.albedo_mean, 1.5),
                clamp_nonneg_finite_fast(self.normal_var, 4.0),
                clamp_nonneg_finite_fast(self.depth_var, 1.0),
                clamp_nonneg_finite_fast(self.edge_factor, 4.0),
                clamp_nonneg_finite_fast(self.prev_lum_mean, 1.0e5),
                clamp_nonneg_finite_fast(self.prev_aces_var, 1.0),
                clamp_nonneg_finite_fast(self.depth_mean, 1.0),
            )
        } else {
            (
                sanitize_finite(self.albedo_mean, 0.0, 1.5, 0.0),
                sanitize_finite(self.normal_var, 0.0, 4.0, 0.0),
                sanitize_finite(self.depth_var, 0.0, 1.0, 0.0),
                sanitize_finite(self.edge_factor, 0.0, 4.0, 0.0),
                sanitize_finite(self.prev_lum_mean, 0.0, 1.0e5, 0.0),
                sanitize_finite(self.prev_aces_var, 0.0, 1.0, 0.0),
                sanitize_finite(self.depth_mean, 0.0, 1.0, 0.0),
            )
        }
    }

    /// Geometry-only variance proxy used on cold start (Frame 0) and newly disoccluded tiles.
    #[inline]
    pub fn geometric_variance_proxy(&self) -> f32 {
        if self.is_flat_emitter() {
            return 0.005;
        }
        let (albedo, normal_var, depth_var, edge, _, _, _) = self.sanitized_parts();
        let edge_term = 0.25 * sqrt_f32(normal_var) + 0.35 * sqrt_f32(depth_var) + 0.12 * edge;
        let spec_term = if self.is_specular() { 0.14 } else { 0.0 };
        let base_diffuse = 0.10 * (0.4 + 0.6 * albedo.min(1.0));
        (base_diffuse + edge_term + spec_term).max(0.01)
    }
}

/// Strictly 32-byte WGSL/GPU-ready POD per-frame camera & lighting action metadata.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameAction {
    pub dx: f32,
    pub dy: f32,
    pub dz: f32,
    pub dyaw: f32,
    pub dpitch: f32,
    /// Linear scene light flux ratio `L_t / L_{t-1}` (`1.0` = steady, `>1` = surge, `<1` = decay).
    pub delta_light_flux: f32,
    /// `PULSE_AUTO (0)` auto-detects from `delta_light_flux`, or force `PULSE_SURGE (1)` /
    /// `PULSE_DECAY (2)`.
    pub pulse_state: u32,
    pub pad: u32,
}

const _: () = assert!(size_of::<FrameAction>() == 32);
const _: () = assert!(align_of::<FrameAction>() == 4);

impl Default for FrameAction {
    #[inline]
    fn default() -> Self {
        Self {
            dx: 0.0,
            dy: 0.0,
            dz: 0.0,
            dyaw: 0.0,
            dpitch: 0.0,
            delta_light_flux: 1.0,
            pulse_state: PULSE_AUTO,
            pad: 0,
        }
    }
}

impl FrameAction {
    /// Construct a frame action and eagerly populate `pulse_state` from `delta_light_flux`.
    #[inline]
    pub fn from_deltas(
        dx: f32,
        dy: f32,
        dz: f32,
        dyaw: f32,
        dpitch: f32,
        delta_light_flux: f32,
    ) -> Self {
        let base = Self {
            dx,
            dy,
            dz,
            dyaw,
            dpitch,
            delta_light_flux,
            pulse_state: PULSE_AUTO,
            pad: 0,
        };
        let pulse_state = match base.pulse_kind() {
            LightPulseKind::None => PULSE_AUTO,
            LightPulseKind::Surge => PULSE_SURGE,
            LightPulseKind::Decay => PULSE_DECAY,
        };
        Self {
            pulse_state,
            ..base
        }
    }

    #[inline]
    fn log_light_flux(&self) -> f32 {
        if self.delta_light_flux == 1.0 {
            return 0.0;
        }
        if is_nonfinite_bits(self.delta_light_flux) || self.delta_light_flux <= 0.0 {
            return 0.0;
        }
        ln_f32(self.delta_light_flux.clamp(1.0e-4, 1.0e4))
    }

    /// Classify this frame's light transition as `None`, `Surge`, or `Decay`.
    #[inline]
    pub fn pulse_kind(&self) -> LightPulseKind {
        match self.pulse_state {
            PULSE_SURGE => LightPulseKind::Surge,
            PULSE_DECAY => LightPulseKind::Decay,
            _ => {
                let dlum = self.log_light_flux();
                if abs_f32(dlum) > PULSE_LOG_FLUX_THRESHOLD {
                    if dlum >= 0.0 {
                        LightPulseKind::Surge
                    } else {
                        LightPulseKind::Decay
                    }
                } else {
                    LightPulseKind::None
                }
            }
        }
    }

    #[inline]
    fn to_vec(&self) -> ([f32; ACTION_DIM], f32, LightPulseKind) {
        let dx = sanitize_finite(self.dx, -100.0, 100.0, 0.0);
        let dy = sanitize_finite(self.dy, -100.0, 100.0, 0.0);
        let dz = sanitize_finite(self.dz, -100.0, 100.0, 0.0);
        let dyaw = sanitize_finite(self.dyaw, -6.283_185, 6.283_185, 0.0);
        let dpitch = sanitize_finite(self.dpitch, -6.283_185, 6.283_185, 0.0);
        let dlum = sanitize_finite(self.log_light_flux(), -9.21, 9.21, 0.0);
        let pulse = self.pulse_kind();
        ([dx, dy, dz, dyaw * 2.0, dpitch * 2.0, dlum, 1.0], dlum, pulse)
    }
}

/// Strictly 16-byte WGSL/GPU-ready storage-buffer output (`array<TileBudgetOut>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileBudgetOut {
    pub spp: u32,
    pub surprise_q16: u32,
    pub blind_spot_mask: u32,
    pub pad: u32,
}

const _: () = assert!(size_of::<TileBudgetOut>() == 16);
const _: () = assert!(align_of::<TileBudgetOut>() == 4);

impl TileBudgetOut {
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 16] {
        let s = self.spp.to_le_bytes();
        let q = self.surprise_q16.to_le_bytes();
        let b = self.blind_spot_mask.to_le_bytes();
        let p = self.pad.to_le_bytes();
        [
            s[0], s[1], s[2], s[3], q[0], q[1], q[2], q[3], b[0], b[1], b[2], b[3], p[0], p[1],
            p[2], p[3],
        ]
    }
}

/// Strictly 32-byte WGSL/GPU-ready Plücker-ray `SceneMemory` cache query (Memor §5.4 Fig. 10).
///
/// Encodes a 4D spatiotemporal ray query in compact Plücker coordinates:
/// - `dir_t[0..3]`: unit ray direction `d = (dx, dy, dz)`
/// - `dir_t[3]`: relative capture timestamp `delta_t = tv - ttgt` for Memor 4D dynamic scenes
/// - `moment_flags[0..3]`: Plücker moment `m = origin × d` (satisfying Klein quadric `dot(d, m) == 0`)
/// - `moment_flags[3]`: `tile_idx` bitcast via `f32::from_bits(tile_idx)` (`bitcast<f32>(tile_idx)` in WGSL)
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PluckerRayQuery {
    pub dir_t: [f32; 4],
    pub moment_flags: [f32; 4],
}

const _: () = assert!(size_of::<PluckerRayQuery>() == 32);
const _: () = assert!(align_of::<PluckerRayQuery>() == 16);

impl PluckerRayQuery {
    /// Construct a normalized Plücker-ray query matching WGSL `ray_jepa_plucker_from_ray`.
    ///
    /// Non-finite inputs are sanitized to `0.0` and finite inputs are clamped to `[-1e6, 1e6]`;
    /// degenerate zero directions fall back to `-Z = [0.0, 0.0, -1.0]` so `||dir||_2 == 1.0`
    /// and `dot(dir, moment) == 0.0` always hold identically on Rust and WGSL.
    #[inline]
    pub fn from_origin_dir(
        origin: [f32; 3],
        dir: [f32; 3],
        delta_t: f32,
        tile_idx: u32,
    ) -> Self {
        let o = [
            sanitize_finite(origin[0], -1.0e6, 1.0e6, 0.0),
            sanitize_finite(origin[1], -1.0e6, 1.0e6, 0.0),
            sanitize_finite(origin[2], -1.0e6, 1.0e6, 0.0),
        ];
        let d = [
            sanitize_finite(dir[0], -1.0e6, 1.0e6, 0.0),
            sanitize_finite(dir[1], -1.0e6, 1.0e6, 0.0),
            sanitize_finite(dir[2], -1.0e6, 1.0e6, 0.0),
        ];
        let len_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        // `|d[i]| <= 1e6` guarantees `len_sq <= 3e12` is always finite; `rsqrt_f32` avoids `fdiv`.
        let dn = if len_sq > 1.0e-24 {
            let inv = rsqrt_f32(len_sq);
            [d[0] * inv, d[1] * inv, d[2] * inv]
        } else {
            [0.0, 0.0, -1.0]
        };
        let m = [
            o[1] * dn[2] - o[2] * dn[1],
            o[2] * dn[0] - o[0] * dn[2],
            o[0] * dn[1] - o[1] * dn[0],
        ];
        let dt = sanitize_finite(delta_t, -1.0e6, 1.0e6, 0.0);
        Self {
            dir_t: [dn[0], dn[1], dn[2], dt],
            moment_flags: [m[0], m[1], m[2], f32::from_bits(tile_idx)],
        }
    }

    #[inline]
    pub const fn dir(&self) -> [f32; 3] {
        [self.dir_t[0], self.dir_t[1], self.dir_t[2]]
    }

    #[inline]
    pub const fn delta_t(&self) -> f32 {
        self.dir_t[3]
    }

    #[inline]
    pub const fn moment(&self) -> [f32; 3] {
        [self.moment_flags[0], self.moment_flags[1], self.moment_flags[2]]
    }

    #[inline]
    pub const fn tile_idx(&self) -> u32 {
        self.moment_flags[3].to_bits()
    }

    /// Klein-quadric Plücker orthogonality residual `dot(dir, moment)` (identically `0.0`
    /// up to IEEE-754 rounding for every valid ray).
    #[inline]
    pub fn orthogonality_residual(&self) -> f32 {
        self.dir_t[0] * self.moment_flags[0]
            + self.dir_t[1] * self.moment_flags[1]
            + self.dir_t[2] * self.moment_flags[2]
    }

    /// Safe little-endian 32-byte WGSL storage-buffer serialization (`zero unsafe`).
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 32] {
        let d0 = self.dir_t[0].to_le_bytes();
        let d1 = self.dir_t[1].to_le_bytes();
        let d2 = self.dir_t[2].to_le_bytes();
        let d3 = self.dir_t[3].to_le_bytes();
        let m0 = self.moment_flags[0].to_le_bytes();
        let m1 = self.moment_flags[1].to_le_bytes();
        let m2 = self.moment_flags[2].to_le_bytes();
        let m3 = self.moment_flags[3].to_le_bytes();
        [
            d0[0], d0[1], d0[2], d0[3], d1[0], d1[1], d1[2], d1[3], d2[0], d2[1], d2[2], d2[3],
            d3[0], d3[1], d3[2], d3[3], m0[0], m0[1], m0[2], m0[3], m1[0], m1[1], m1[2], m1[3],
            m2[0], m2[1], m2[2], m2[3], m3[0], m3[1], m3[2], m3[3],
        ]
    }
}

/// Telemetry receipt returned by [`FluxScaleSepHead::predict_and_update`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluxStepReceipt {
    /// Cosine similarity between predicted unit direction `u_hat_t` and observed `u_t` (`[-1, 1]`).
    pub pred_dir_cos: f32,
    /// Absolute log-scale prediction error `|ln(||z_t||_2) - ln(||z_hat_t||_2)|` (`>= 0`).
    pub scale_err: f32,
    /// Combined L2 prediction error `||z_t - z_hat_t||_2` in tile latent space (`>= 0`).
    pub combined_l2: f32,
}

impl FluxStepReceipt {
    /// Non-negative directional cosine distortion `1 - pred_dir_cos` (`0.0` = exact alignment).
    #[inline]
    pub fn dir_cos_err(self) -> f32 {
        (1.0 - self.pred_dir_cos).max(0.0)
    }
}

const FLUX_MIN_NORM: f32 = 1.0e-5;
const FLUX_LOG_SCALE_MIN: f32 = -11.512_925; // ln(1e-5)
const FLUX_LOG_SCALE_MAX: f32 = 12.0;
const FLUX_DIR_ALPHA: f32 = 0.35;
const FLUX_SCALE_LR: f32 = 0.85;
const FLUX_SCALE_EPS: f32 = 0.05;
const FLUX_WS_MIN: f32 = 0.0;
const FLUX_WS_MAX: f32 = 2.5;
const FLUX_DEFAULT_DIR: [f32; LATENT_DIM] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];

/// Bias-free log-scale / direction-separated flux head for Ray-JEPA (Memor §4.1 carve-out
/// from Gate 2 `WB-M3a`).
///
/// Decouples unit-normalized tile chrominance/geometry direction `u_t = z_t / ||z_t||_2` from
/// explicit log-flux gain `w_s * ln(FrameAction::delta_light_flux)` in `60 B` (`<= 64 B`,
/// `#![no_std]`, zero heap allocations).
///
/// # Structural Zero-Bias Invariant
/// There is intentionally **no** constant log-scale bias `b_s` field in this struct: Gate 2
/// (`WB-M3a-v1`) falsified `b_s` because a single `3.6x` light surge poisoned `b_s` and caused
/// an exponential `0.34x` overshoot across subsequent flat frames. Omitting `b_s` enforces
/// `b_s == 0` at compile time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluxScaleSepHead {
    prev_dir: [f32; LATENT_DIM],
    dir_vel: [f32; LATENT_DIM],
    prev_log_scale: f32,
    w_s: f32,
    step_count: u32,
}

const _: () = assert!(size_of::<FluxScaleSepHead>() <= 64);

impl Default for FluxScaleSepHead {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FluxScaleSepHead {
    /// Create a physics-informed bias-free flux head (`w_s = 1.0`, exact multiplicative flux prior).
    #[inline]
    pub const fn new() -> Self {
        Self {
            prev_dir: FLUX_DEFAULT_DIR,
            dir_vel: [0.0; LATENT_DIM],
            prev_log_scale: 0.0,
            w_s: 1.0,
            step_count: 0,
        }
    }

    /// Create a zero-prior online-learning bias-free flux head (`w_s = 0.0`) for fair ablation
    /// against zero-initialized coupled predictors.
    #[inline]
    pub const fn cold() -> Self {
        Self {
            prev_dir: FLUX_DEFAULT_DIR,
            dir_vel: [0.0; LATENT_DIM],
            prev_log_scale: 0.0,
            w_s: 0.0,
            step_count: 0,
        }
    }

    /// Create a bias-free flux head with an explicit clamped initial log-scale gain `w_s`.
    #[inline]
    pub fn with_scale_weight(w_s: f32) -> Self {
        Self {
            w_s: sanitize_finite(w_s, FLUX_WS_MIN, FLUX_WS_MAX, 1.0),
            ..Self::new()
        }
    }

    #[inline]
    pub const fn scale_weight(&self) -> f32 {
        self.w_s
    }

    #[inline]
    pub const fn prev_dir(&self) -> [f32; LATENT_DIM] {
        self.prev_dir
    }

    #[inline]
    pub const fn prev_log_scale(&self) -> f32 {
        self.prev_log_scale
    }

    #[inline]
    pub const fn step_count(&self) -> u32 {
        self.step_count
    }

    /// Reset temporal direction/scale history while restoring the default `w_s = 1.0` prior.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline(always)]
    fn sanitize_vec(z: [f32; LATENT_DIM]) -> [f32; LATENT_DIM] {
        let sum = (z[0] + z[1]) + (z[2] + z[3]) + (z[4] + z[5]);
        if !is_nonfinite_bits(sum) {
            [
                z[0].max(-1.0e5).min(1.0e5),
                z[1].max(-1.0e5).min(1.0e5),
                z[2].max(-1.0e5).min(1.0e5),
                z[3].max(-1.0e5).min(1.0e5),
                z[4].max(-1.0e5).min(1.0e5),
                z[5].max(-1.0e5).min(1.0e5),
            ]
        } else {
            [
                sanitize_finite(z[0], -1.0e5, 1.0e5, 0.0),
                sanitize_finite(z[1], -1.0e5, 1.0e5, 0.0),
                sanitize_finite(z[2], -1.0e5, 1.0e5, 0.0),
                sanitize_finite(z[3], -1.0e5, 1.0e5, 0.0),
                sanitize_finite(z[4], -1.0e5, 1.0e5, 0.0),
                sanitize_finite(z[5], -1.0e5, 1.0e5, 0.0),
            ]
        }
    }

    #[inline(always)]
    fn decompose(
        z: [f32; LATENT_DIM],
        fallback_dir: [f32; LATENT_DIM],
    ) -> ([f32; LATENT_DIM], f32, f32) {
        let norm_sq =
            (z[0] * z[0] + z[1] * z[1]) + (z[2] * z[2] + z[3] * z[3]) + (z[4] * z[4] + z[5] * z[5]);
        if is_nonfinite_bits(norm_sq) || norm_sq <= FLUX_MIN_NORM * FLUX_MIN_NORM {
            return (fallback_dir, FLUX_MIN_NORM, FLUX_LOG_SCALE_MIN);
        }
        let inv_r = rsqrt_f32(norm_sq);
        let r = norm_sq * inv_r;
        let u = [
            z[0] * inv_r,
            z[1] * inv_r,
            z[2] * inv_r,
            z[3] * inv_r,
            z[4] * inv_r,
            z[5] * inv_r,
        ];
        let log_r = ln_f32(r).clamp(FLUX_LOG_SCALE_MIN, FLUX_LOG_SCALE_MAX);
        (u, r, log_r)
    }

    #[inline]
    fn predict_parts(&self, action: FrameAction) -> ([f32; LATENT_DIM], f32, f32) {
        let dlum = sanitize_finite(action.log_light_flux(), -9.21, 9.21, 0.0);
        let mut u_raw = [0.0f32; LATENT_DIM];
        let mut i = 0;
        while i < LATENT_DIM {
            u_raw[i] = self.prev_dir[i] + self.dir_vel[i];
            i += 1;
        }
        let (u_hat, _, _) = Self::decompose(u_raw, self.prev_dir);
        // Strictly bias-free log-scale prediction (`b_s = 0` structurally).
        let pred_log_scale =
            (self.prev_log_scale + self.w_s * dlum).clamp(FLUX_LOG_SCALE_MIN, FLUX_LOG_SCALE_MAX);
        (u_hat, pred_log_scale, dlum)
    }

    /// Predict the next tile latent vector strictly from `(t-1)` state + `FrameAction`
    /// without mutating state or observing current-frame samples.
    #[inline]
    pub fn predict(&self, action: FrameAction) -> [f32; LATENT_DIM] {
        if self.step_count == 0 {
            return [0.0; LATENT_DIM];
        }
        let (u_hat, pred_log_scale, _) = self.predict_parts(action);
        let pred_scale = exp_f32_finite(pred_log_scale);
        let mut pred_z = [0.0f32; LATENT_DIM];
        let mut i = 0;
        while i < LATENT_DIM {
            pred_z[i] = pred_scale * u_hat[i];
            i += 1;
        }
        pred_z
    }

    /// Predict from `(t-1)` state + `action`, evaluate directional cosine, log-scale error, and
    /// combined L2 error against `obs_z`, then perform decoupled unit-sphere & bias-free NLMS
    /// updates.
    #[inline]
    pub fn predict_and_update(
        &mut self,
        obs_z: [f32; LATENT_DIM],
        action: FrameAction,
    ) -> FluxStepReceipt {
        let z_clean = Self::sanitize_vec(obs_z);
        let fallback = if self.step_count == 0 {
            FLUX_DEFAULT_DIR
        } else {
            self.prev_dir
        };
        let (u_obs, r_obs, log_r_obs) = Self::decompose(z_clean, fallback);

        if self.step_count == 0 {
            self.prev_dir = u_obs;
            self.dir_vel = [0.0; LATENT_DIM];
            self.prev_log_scale = log_r_obs;
            self.step_count = 1;
            return FluxStepReceipt {
                pred_dir_cos: 1.0,
                scale_err: 0.0,
                combined_l2: 0.0,
            };
        }

        let (u_hat, pred_log_scale, dlum) = self.predict_parts(action);
        let pred_scale = exp_f32_finite(pred_log_scale);

        let mut cos_acc = 0.0f32;
        let mut l2_sq = 0.0f32;
        let mut i = 0;
        while i < LATENT_DIM {
            cos_acc += u_hat[i] * u_obs[i];
            let diff = z_clean[i] - pred_scale * u_hat[i];
            l2_sq += diff * diff;
            i += 1;
        }
        let pred_dir_cos = cos_acc.max(-1.0).min(1.0);
        let scale_err = abs_f32(log_r_obs - pred_log_scale).max(0.0).min(1.0e6);
        let combined_l2 = sqrt_f32(l2_sq).max(0.0).min(1.0e6);

        // Decoupled unit-sphere tangent velocity update (immune to multiplicative light pulses).
        let raw_delta = [
            u_obs[0] - self.prev_dir[0],
            u_obs[1] - self.prev_dir[1],
            u_obs[2] - self.prev_dir[2],
            u_obs[3] - self.prev_dir[3],
            u_obs[4] - self.prev_dir[4],
            u_obs[5] - self.prev_dir[5],
        ];
        let radial_proj = (raw_delta[0] * u_obs[0] + raw_delta[1] * u_obs[1])
            + (raw_delta[2] * u_obs[2] + raw_delta[3] * u_obs[3])
            + (raw_delta[4] * u_obs[4] + raw_delta[5] * u_obs[5]);
        let one_minus_a = 1.0 - FLUX_DIR_ALPHA;
        for k in 0..LATENT_DIM {
            let tangent = raw_delta[k] - radial_proj * u_obs[k];
            let updated = one_minus_a * self.dir_vel[k] + FLUX_DIR_ALPHA * tangent;
            self.dir_vel[k] = updated.max(-1.0).min(1.0);
        }
        self.prev_dir = u_obs;

        // Bias-free normalized-LMS update for `w_s` only on non-trivial explicit flux changes.
        if abs_f32(dlum) > 0.02 && r_obs > FLUX_MIN_NORM {
            let obs_dlog = log_r_obs - self.prev_log_scale;
            let err_s = obs_dlog - self.w_s * dlum;
            let step = (FLUX_SCALE_LR * err_s * dlum) / (dlum * dlum + FLUX_SCALE_EPS);
            self.w_s = sanitize_finite(self.w_s + step, FLUX_WS_MIN, FLUX_WS_MAX, 1.0);
        }
        self.prev_log_scale = log_r_obs;
        self.step_count = self.step_count.saturating_add(1);

        FluxStepReceipt {
            pred_dir_cos,
            scale_err,
            combined_l2,
        }
    }
}

/// Summary telemetry returned from a scheduled frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScheduleReport {
    pub epoch: u64,
    pub num_tiles: usize,
    pub total_rays: u64,
    pub target_rays: u64,
    pub effective_avg_spp: f32,
    pub pulse_kind: LightPulseKind,
    pub blind_spot_count: u32,
    pub disoccluded_count: u32,
    pub energy_drift_count: u32,
    pub firefly_count: u32,
    pub clamped_count: u32,
    pub surge_count: u32,
    pub decay_count: u32,
    pub max_surprise: f32,
    pub mean_surprise: f32,
    pub emitted_events: usize,
}

/// Ultra-compact `21 B/tile` (`1,344 B` = 21 cache lines per 64 tiles; `680 KB` total at 4K)
/// AoSoA-64 history block.
///
/// - `last_pred_z` (`24 B/tile` = `777 KB` at 4K) is replaced mathematically by 6 frame-level
///   sufficient-statistic scalars (`prev_pred_sum: [f32; 6]` = `24 B` total).
/// - `prev_z[0..6]`, `prev_surprise`, and `light_gain` are fixed-point `u16` (`10–16` bits
///   fractional precision), shrinking per-tile history by `3.05x` (`64 B` -> `21 B`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct TileHistory64 {
    prev_z_q: [[u16; STRIP]; LATENT_DIM], // 768 B (12 B/tile)
    prev_pred_lum: [f32; STRIP],          // 256 B ( 4 B/tile)
    prev_surprise_q: [u16; STRIP],        // 128 B ( 2 B/tile)
    light_gain_q: [u16; STRIP],           // 128 B ( 2 B/tile)
    prev_blind_spot: [u8; STRIP],         //  64 B ( 1 B/tile)
}

const _: () = assert!(size_of::<TileHistory64>() == 1344);

impl Default for TileHistory64 {
    #[inline]
    fn default() -> Self {
        Self {
            prev_z_q: [[0; STRIP]; LATENT_DIM],
            prev_pred_lum: [0.0; STRIP],
            prev_surprise_q: [0; STRIP],
            light_gain_q: [Q_GAIN_ONE; STRIP],
            prev_blind_spot: [0; STRIP],
        }
    }
}

/// Maximum per-tile SPP representable by the L1-resident `u16` water-filling scratch buffer.
pub const MAX_SUPPORTED_SPP: u32 = u16::MAX as u32;

/// Clamp an arbitrary `max_spp` request into the representable `[1, MAX_SUPPORTED_SPP]` range
/// so `effective_avg_spp`, `target_ray_budget`, and `RayJepaTileScheduler` never silently diverge
/// or truncate against the `u16` `spp_scratch` buffer.
#[inline]
pub const fn clamp_max_spp(max_spp: u32) -> u32 {
    if max_spp < 1 {
        1
    } else if max_spp > MAX_SUPPORTED_SPP {
        MAX_SUPPORTED_SPP
    } else {
        max_spp
    }
}

/// Compute the effective pulse-adjusted average SPP target clamped to `[1.0, clamp_max_spp(max_spp)]`.
#[inline]
pub fn effective_avg_spp(base_avg_spp: f32, max_spp: u32, pulse: LightPulseKind) -> f32 {
    let hi = clamp_max_spp(max_spp) as f32;
    let base = sanitize_finite(base_avg_spp, 1.0, hi, 1.0);
    (base * pulse.budget_multiplier()).clamp(1.0, hi)
}

/// Compute the exact integer total ray budget conserved by water-filling allocation.
#[inline]
pub fn target_ray_budget(
    num_tiles: usize,
    base_avg_spp: f32,
    max_spp: u32,
    pulse: LightPulseKind,
) -> u64 {
    let clamped_max = clamp_max_spp(max_spp);
    let eff = effective_avg_spp(base_avg_spp, clamped_max, pulse);
    let raw = round_to_i64(eff * num_tiles as f32);
    let lo = (num_tiles as u64).min(i64::MAX as u64) as i64;
    let hi = lo.saturating_mul(clamped_max as i64);
    raw.clamp(lo, hi) as u64
}

/// Zero-`unsafe`, `#![no_std]` unbiased online Ray-JEPA tile scheduler with `21 B/tile`
/// AoSoA-64 SIMD micro-strips, factored sufficient-statistic normalized-LMS updates,
/// 4-lane concave piecewise-linear Newton water-filling, L1-resident histogram rounding polish,
/// single-write `TileBudgetOut` emission, and direct `sex-soma-abi` [`SurpriseEvent`]s.
pub struct RayJepaTileScheduler {
    num_tiles: usize,
    max_spp: u32,
    has_history: bool,
    uniform_gain: bool,
    frame_count: u64,
    prev_dlum: f32,
    /// Shared linear residual predictor `W[j][k]` mapping `action[k]` -> `z_t[j] - z_{t-1}[j]`.
    weights: [[f32; ACTION_DIM]; LATENT_DIM],
    /// Frame-level sufficient statistic `sum_t pred_{t-1}[j]` (replaces 777 KB `last_pred_z`!).
    prev_pred_sum: [f32; LATENT_DIM],
    /// Live bias-free log-scale / direction-separated frame flux head updated once per frame
    /// strictly from `(t-1)` mean tile summary + `action.delta_light_flux` (`~20 ns/frame`).
    flux_head: FluxScaleSepHead,
    /// Telemetry receipt emitted by `flux_head` on the most recent scheduled frame.
    last_flux_receipt: Option<FluxStepReceipt>,
    /// Compact `21 B/tile` AoSoA-64 per-tile history (`680 KB` at 4K, 64B-aligned).
    history: Vec<TileHistory64>,
    // Reusable scratch buffers to keep steady-state `schedule()` 100% allocation-free and
    // defer `out_budgets` to a single write-only streaming pass.
    scores: Vec<f32>,
    surprise_q16: Vec<u32>,
    bs_mask: Vec<u8>,
    spp_scratch: Vec<u16>,
    /// Packed `((key_u32 as u64) << 32) | (tile_idx as u64)` for zero-indirection `select_nth_unstable`.
    order: Vec<u64>,
    top_k_scratch: Vec<(f32, usize)>,
}

/// Accumulate 64 `f32` lanes into a persistent 4-lane NEON `.4s` accumulator (`16 fadd.4s`, 0 shuffles).
#[inline(always)]
fn accum_sum4(dst: &mut [f32; 4], src: &[f32; STRIP]) {
    let mut s = *dst;
    for c in src.chunks_exact(4) {
        for l in 0..4 {
            s[l] += c[l];
        }
    }
    *dst = s;
}

#[inline(always)]
fn hsum4(v: [f32; 4]) -> f32 {
    (v[0] + v[1]) + (v[2] + v[3])
}

/// Auto-vectorizes cleanly to NEON `fmaxnm.4s` + `fmaxnmv.4s` (`0` scalar FP ops).
#[inline(always)]
fn max64(a: &[f32; STRIP]) -> f32 {
    let mut m = 0.0f32;
    for &x in a {
        m = m.max(x);
    }
    m
}

#[inline(always)]
fn sum_u16_64(a: &[u16; STRIP]) -> u32 {
    let mut s = 0u32;
    for &v in a {
        s += v as u32;
    }
    s
}

#[inline(always)]
fn or_u8_64(a: &[u8; STRIP]) -> u8 {
    let mut o = 0u8;
    for &v in a {
        o |= v;
    }
    o
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fixup_pos_inf_warm_64(
    tc: &[TileGbufferSummary; STRIP],
    albedo: &mut [f32; STRIP],
    edge: &mut [f32; STRIP],
    prev_lum: &mut [f32; STRIP],
    obs_aces_std: &mut [f32; STRIP],
    depth: &mut [f32; STRIP],
    geom_std: &mut [f32; STRIP],
) {
    for i in 0..STRIP {
        let (a, nv, dv, e, pl, pav, d) = tc[i].sanitized_parts();
        albedo[i] = a;
        edge[i] = e;
        prev_lum[i] = pl;
        obs_aces_std[i] = pav;
        depth[i] = d;
        geom_std[i] = nv + dv;
    }
}

/// Single-pass AoS -> SoA de-interleave & `[0, hi]` clamp for 64 tiles (warm path: drops
/// `normal_var`/`depth_var` stack arrays completely; rare disocclusions read directly from `tc`).
/// Auto-vectorizes cleanly with `0` scalar FP ops; `+Inf` is caught by `max_raw == +Inf` and
/// repaired in the `#[cold]` fallback.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn deinterleave_clamp_warm_64(
    tc: &[TileGbufferSummary; STRIP],
    albedo: &mut [f32; STRIP],
    edge: &mut [f32; STRIP],
    prev_lum: &mut [f32; STRIP],
    obs_aces_std: &mut [f32; STRIP],
    depth: &mut [f32; STRIP],
    geom_std: &mut [f32; STRIP],
    gflag: &mut [u32; STRIP],
) -> u32 {
    let mut gflag_or = 0u32;
    let mut max_raw = 0.0f32;
    for i in 0..STRIP {
        let g = &tc[i];
        let a = g.albedo_mean;
        let nv = g.normal_var;
        let dv = g.depth_var;
        let e = g.edge_factor;
        let pl = g.prev_lum_mean;
        let pav = g.prev_aces_var;
        let d = g.depth_mean;
        max_raw = max_raw.max(a.max(nv).max(dv.max(e)).max(pl.max(pav).max(d)));
        albedo[i] = a.max(0.0).min(1.5);
        geom_std[i] = nv.max(0.0).min(4.0) + dv.max(0.0).min(1.0);
        edge[i] = e.max(0.0).min(4.0);
        prev_lum[i] = pl.max(0.0).min(1.0e5);
        obs_aces_std[i] = pav.max(0.0).min(1.0);
        depth[i] = d.max(0.0).min(1.0);
        let gf = g.disocclusion_flag;
        gflag[i] = gf;
        gflag_or |= gf;
    }
    if max_raw == f32::INFINITY {
        fixup_pos_inf_warm_64(tc, albedo, edge, prev_lum, obs_aces_std, depth, geom_std);
    }
    gflag_or
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fixup_pos_inf_cold_64(
    tc: &[TileGbufferSummary; STRIP],
    albedo: &mut [f32; STRIP],
    normal_var: &mut [f32; STRIP],
    depth_var: &mut [f32; STRIP],
    edge: &mut [f32; STRIP],
    prev_lum: &mut [f32; STRIP],
    obs_aces_std: &mut [f32; STRIP],
    depth: &mut [f32; STRIP],
    geom_std: &mut [f32; STRIP],
) {
    for i in 0..STRIP {
        let (a, nv, dv, e, pl, pav, d) = tc[i].sanitized_parts();
        albedo[i] = a;
        normal_var[i] = nv;
        depth_var[i] = dv;
        edge[i] = e;
        prev_lum[i] = pl;
        obs_aces_std[i] = pav;
        depth[i] = d;
        geom_std[i] = nv + dv;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn deinterleave_clamp_cold_64(
    tc: &[TileGbufferSummary; STRIP],
    albedo: &mut [f32; STRIP],
    normal_var: &mut [f32; STRIP],
    depth_var: &mut [f32; STRIP],
    edge: &mut [f32; STRIP],
    prev_lum: &mut [f32; STRIP],
    obs_aces_std: &mut [f32; STRIP],
    depth: &mut [f32; STRIP],
    geom_std: &mut [f32; STRIP],
    gflag: &mut [u32; STRIP],
) -> u32 {
    let mut gflag_or = 0u32;
    let mut max_raw = 0.0f32;
    for i in 0..STRIP {
        let g = &tc[i];
        let a = g.albedo_mean;
        let nv = g.normal_var;
        let dv = g.depth_var;
        let e = g.edge_factor;
        let pl = g.prev_lum_mean;
        let pav = g.prev_aces_var;
        let d = g.depth_mean;
        max_raw = max_raw.max(a.max(nv).max(dv.max(e)).max(pl.max(pav).max(d)));
        albedo[i] = a.max(0.0).min(1.5);
        let nvc = nv.max(0.0).min(4.0);
        let dvc = dv.max(0.0).min(1.0);
        normal_var[i] = nvc;
        depth_var[i] = dvc;
        geom_std[i] = nvc + dvc;
        edge[i] = e.max(0.0).min(4.0);
        prev_lum[i] = pl.max(0.0).min(1.0e5);
        obs_aces_std[i] = pav.max(0.0).min(1.0);
        depth[i] = d.max(0.0).min(1.0);
        let gf = g.disocclusion_flag;
        gflag[i] = gf;
        gflag_or |= gf;
    }
    if max_raw == f32::INFINITY {
        fixup_pos_inf_cold_64(
            tc,
            albedo,
            normal_var,
            depth_var,
            edge,
            prev_lum,
            obs_aces_std,
            depth,
            geom_std,
        );
    }
    gflag_or
}

#[inline(always)]
fn pred_ch1_sum_64(prev_z1: &[u16; STRIP], d1: f32, ps1: &mut [f32; 4]) {
    if d1 >= 0.0 {
        ps1[0] += (sum_u16_64(prev_z1) as f32) * Q_Z1_INV + (STRIP as f32) * d1;
        return;
    }
    let mut pred1 = [0.0f32; STRIP];
    for i in 0..STRIP {
        pred1[i] = ((prev_z1[i] as f32) * Q_Z1_INV + d1).max(0.0);
    }
    accum_sum4(ps1, &pred1);
}

/// Zero-alloc single-pass 64-lane prediction + sufficient-statistic accumulation: keeps all
/// intermediate `p1..p5` in registers (zero extra `[f32; 64]` stack arrays) and writes `exp_m1`
/// directly into `h.prev_pred_lum`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pred_stage1c_64(
    h: &mut TileHistory64,
    obs_ln_lum: &[f32; STRIP],
    obs_aces_std: &[f32; STRIP],
    albedo: &[f32; STRIP],
    depth: &[f32; STRIP],
    edge: &[f32; STRIP],
    geom_std: &[f32; STRIP],
    prev_lum: &[f32; STRIP],
    gflag: &[u32; STRIP],
    shared_delta: [f32; LATENT_DIM],
    zero_d0: bool,
    uniform_gain: bool,
    update_gain: bool,
    inv_prev_dlum: f32,
    geom_sq: &mut [f32; STRIP],
    disocc_u8: &mut [u8; STRIP],
    obs_sum4: &mut [[f32; 4]; LATENT_DIM],
    pred_sum4: &mut [[f32; 4]; LATENT_DIM],
) {
    let [d0, d1, d2, d3, d4, d5] = shared_delta;
    if update_gain {
        for i in 0..STRIP {
            let pz0 = (h.prev_z_q[0][i] as f32) * Q_Z0_INV;
            let cur_g = (h.light_gain_q[i] as f32) * Q_GAIN_INV;
            let est_g = ((obs_ln_lum[i] - pz0) * inv_prev_dlum).max(0.25).min(2.5);
            let new_g = (0.7 * cur_g + 0.3 * est_g).max(0.25).min(2.5);
            h.light_gain_q[i] = (new_g * Q_GAIN_SCALE + 0.5) as u16;
        }
    }

    let mut pred0 = [0.0f32; STRIP];
    let mut o_v = *obs_sum4;
    let mut ps_v = *pred_sum4;

    if uniform_gain {
        for k in (0..STRIP).step_by(4) {
            for l in 0..4 {
                let i = k + l;
                let p0 = ((h.prev_z_q[0][i] as f32) * Q_Z0_INV + d0).max(0.0);
                let p2 = ((h.prev_z_q[2][i] as f32) * Q_Z2_INV + d2).max(0.0).min(1.5);
                let p3 = ((h.prev_z_q[3][i] as f32) * Q_Z3_INV + d3).max(0.0).min(1.0);
                let p4 = ((h.prev_z_q[4][i] as f32) * Q_Z4_INV + d4).max(0.0).min(4.0);
                let p5 = ((h.prev_z_q[5][i] as f32) * Q_Z5_INV + d5).max(0.0).min(3.0);
                pred0[i] = p0;

                o_v[0][l] += obs_ln_lum[i];
                o_v[1][l] += obs_aces_std[i];
                o_v[2][l] += albedo[i];
                o_v[3][l] += depth[i];
                o_v[4][l] += edge[i];
                o_v[5][l] += geom_std[i];
                ps_v[0][l] += p0;
                ps_v[2][l] += p2;
                ps_v[3][l] += p3;
                ps_v[4][l] += p4;
                ps_v[5][l] += p5;

                let aj = albedo[i] - p2;
                let dj = abs_f32(depth[i] - p3);
                let ej = abs_f32(edge[i] - p4);
                let gj = geom_std[i] - p5;
                geom_sq[i] = 0.7 * aj * aj + 2.2 * dj * dj + 1.3 * ej * ej + 1.2 * gj * gj;
                disocc_u8[i] = (((gflag[i] & GBUF_FLAG_DISOCCLUDED) != 0)
                    | (dj > 0.045)
                    | (ej > 0.35)) as u8;
            }
        }
    } else {
        for k in (0..STRIP).step_by(4) {
            for l in 0..4 {
                let i = k + l;
                let g_i = (h.light_gain_q[i] as f32) * Q_GAIN_INV;
                let p0 = ((h.prev_z_q[0][i] as f32) * Q_Z0_INV + g_i * d0).max(0.0);
                let p2 = ((h.prev_z_q[2][i] as f32) * Q_Z2_INV + d2).max(0.0).min(1.5);
                let p3 = ((h.prev_z_q[3][i] as f32) * Q_Z3_INV + d3).max(0.0).min(1.0);
                let p4 = ((h.prev_z_q[4][i] as f32) * Q_Z4_INV + d4).max(0.0).min(4.0);
                let p5 = ((h.prev_z_q[5][i] as f32) * Q_Z5_INV + d5).max(0.0).min(3.0);
                pred0[i] = p0;

                o_v[0][l] += obs_ln_lum[i];
                o_v[1][l] += obs_aces_std[i];
                o_v[2][l] += albedo[i];
                o_v[3][l] += depth[i];
                o_v[4][l] += edge[i];
                o_v[5][l] += geom_std[i];
                ps_v[0][l] += p0;
                ps_v[2][l] += p2;
                ps_v[3][l] += p3;
                ps_v[4][l] += p4;
                ps_v[5][l] += p5;

                let aj = albedo[i] - p2;
                let dj = abs_f32(depth[i] - p3);
                let ej = abs_f32(edge[i] - p4);
                let gj = geom_std[i] - p5;
                geom_sq[i] = 0.7 * aj * aj + 2.2 * dj * dj + 1.3 * ej * ej + 1.2 * gj * gj;
                disocc_u8[i] = (((gflag[i] & GBUF_FLAG_DISOCCLUDED) != 0)
                    | (dj > 0.045)
                    | (ej > 0.35)) as u8;
            }
        }
    }
    *obs_sum4 = o_v;
    *pred_sum4 = ps_v;
    pred_ch1_sum_64(&h.prev_z_q[1], d1, &mut pred_sum4[1]);

    if zero_d0 {
        h.prev_pred_lum = *prev_lum;
    } else {
        exp_m1_strip(&pred0, &mut h.prev_pred_lum);
    }
}

/// 2nd-level 256-bin radix partition on bits `[17:10]` of the packed `u64` key before falling back
/// to `select_nth_unstable` on the tiny remaining sub-bucket (`add_delta = +1` or `-1`).
#[inline]
fn apply_order_exact(
    order: &mut Vec<u64>,
    need: usize,
    bin_min_bits: u32,
    bin_max_bits: u32,
    spp_buf: &mut [u16],
    add: bool,
) -> i64 {
    if need == 0 || order.is_empty() {
        return 0;
    }
    if need >= order.len() || bin_max_bits == bin_min_bits {
        let take = need.min(order.len());
        if add {
            for &packed in &order[..take] {
                spp_buf[(packed & 0xFFFF_FFFF) as usize] += 1;
            }
        } else {
            for &packed in &order[..take] {
                spp_buf[(packed & 0xFFFF_FFFF) as usize] -= 1;
            }
        }
        return take as i64;
    }

    let mut applied = 0usize;
    let mut rem_need = need;
    if order.len() > 256 {
        let mut sub_counts = [0u32; 256];
        for &packed in order.iter() {
            let sub = ((packed >> 42) & 0xFF) as usize;
            sub_counts[sub] += 1;
        }
        let mut rem = rem_need;
        let mut sub_cut = 255usize;
        for (b, &c) in sub_counts.iter().enumerate() {
            let cu = c as usize;
            if cu == 0 {
                continue;
            }
            if cu <= rem {
                rem -= cu;
                if rem == 0 {
                    sub_cut = b;
                    break;
                }
            } else {
                sub_cut = b;
                break;
            }
        }
        let mut write = 0usize;
        let len = order.len();
        for read in 0..len {
            let packed = order[read];
            let sub = ((packed >> 42) & 0xFF) as usize;
            if sub < sub_cut {
                let idx = (packed & 0xFFFF_FFFF) as usize;
                if add {
                    spp_buf[idx] += 1;
                } else {
                    spp_buf[idx] -= 1;
                }
                applied += 1;
            } else if sub == sub_cut {
                order[write] = packed;
                write += 1;
            }
        }
        order.truncate(write);
        rem_need = rem_need.saturating_sub(applied);
    }

    if rem_need > 0 && !order.is_empty() {
        if rem_need < order.len() {
            order.select_nth_unstable(rem_need - 1);
        }
        let take = rem_need.min(order.len());
        if add {
            for &packed in &order[..take] {
                spp_buf[(packed & 0xFFFF_FFFF) as usize] += 1;
            }
        } else {
            for &packed in &order[..take] {
                spp_buf[(packed & 0xFFFF_FFFF) as usize] -= 1;
            }
        }
        applied += take;
    }
    applied as i64
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn water_fill_and_polish(
    n: usize,
    max_spp: u32,
    target_rays: u64,
    score_sum: f32,
    max_score: f32,
    scores: &[f32],
    spp_buf: &mut [u16],
    order: &mut Vec<u64>,
) -> i64 {
    let max_spp_u16 = max_spp as u16;
    let max_extra = max_spp - 1;
    let max_extra_f = max_extra as f32;
    let target_i64 = target_rays as i64;
    let extra_budget = (target_i64 - n as i64).max(0) as f32;
    let mut total_rays: i64 = n as i64;

    if extra_budget <= 0.0 || max_extra == 0 {
        spp_buf.fill(1);
        return total_rays;
    }

    let mut all_below_max = true;
    let mut alpha_used = 0.0f32;
    if score_sum > 1.0e-6 {
        let mut alpha = extra_budget / score_sum;
        if alpha * max_score > max_extra_f {
            let mut lo = alpha;
            let mut hi = (max_spp as f32) * (n as f32) / score_sum;
            for _ in 0..10 {
                let inv_alpha = max_extra_f / alpha;
                let mut a = [0.0f32; 4];
                let mut cnt = [0u32; 4];
                let chunks = scores.chunks_exact(4);
                let rem = chunks.remainder();
                for c in chunks {
                    for l in 0..4 {
                        let s = c[l];
                        let m = s < inv_alpha;
                        a[l] += if m { s } else { 0.0 };
                        cnt[l] += u32::from(!m);
                    }
                }
                let mut active_sum = hsum4(a);
                let mut capped_cnt = (cnt[0] + cnt[1]) + (cnt[2] + cnt[3]);
                for &s in rem {
                    if s < inv_alpha {
                        active_sum += s;
                    } else {
                        capped_cnt += 1;
                    }
                }

                let capped_rays = (capped_cnt as f32) * max_extra_f;
                let used = alpha * active_sum + capped_rays;
                if abs_f32(used - extra_budget) <= 0.5 {
                    break;
                }
                if used < extra_budget {
                    lo = alpha;
                } else {
                    hi = alpha;
                }
                if active_sum > 1.0e-6 {
                    let newton = (extra_budget - capped_rays) / active_sum;
                    if newton > lo && newton < hi {
                        alpha = newton;
                    } else if newton > lo && used < extra_budget {
                        hi = newton * 1.5;
                        alpha = newton;
                    } else {
                        alpha = 0.5 * (lo + hi);
                    }
                } else {
                    alpha = 0.5 * (lo + hi);
                }
            }
        }
        alpha_used = alpha;
        // Leave >= 0.1 margin below `max_extra_f - 0.5` so neither IEEE-754 half-way rounding
        // nor FMA contraction of `alpha * s + 0.5` can ever produce `spp == max_spp` when
        // `all_below_max` is true.
        let max_scaled = alpha * max_score;
        all_below_max =
            max_scaled < (max_extra_f - 0.6) && ((max_scaled + 0.5) as u32) < max_extra;

        // `for l in 0..4` auto-vectorizes into pure NEON `.4s`/`.8h` (`0` scalar FP ops!).
        let mut sum = [0u32; 4];
        let mut spp_chunks = spp_buf.chunks_exact_mut(4);
        let mut score_chunks = scores.chunks_exact(4);
        if all_below_max {
            for (sp, sc) in (&mut spp_chunks).zip(&mut score_chunks) {
                for l in 0..4 {
                    let p = (1 + (alpha * sc[l] + 0.5) as u32) as u16;
                    sp[l] = p;
                    sum[l] += p as u32;
                }
            }
        } else {
            for (sp, sc) in (&mut spp_chunks).zip(&mut score_chunks) {
                for l in 0..4 {
                    let extra = ((alpha * sc[l]).min(max_extra_f) + 0.5) as u32;
                    let p = (1 + extra.min(max_extra)) as u16;
                    sp[l] = p;
                    sum[l] += p as u32;
                }
            }
        }
        let mut sum_u64 =
            (sum[0] as u64 + sum[1] as u64) + (sum[2] as u64 + sum[3] as u64);
        for (sp, &s) in spp_chunks
            .into_remainder()
            .iter_mut()
            .zip(score_chunks.remainder().iter())
        {
            let extra = ((alpha * s).min(max_extra_f) + 0.5) as u32;
            let spp = (1 + extra.min(max_extra)) as u16;
            *sp = spp;
            sum_u64 += spp as u64;
        }
        total_rays = sum_u64 as i64;
    } else {
        spp_buf.fill(1);
    }

    // Pass 3: O(n) IEEE-754 log-radix histogram rounding polish (`0` float multiplies, `0` fcvtzu,
    // 32 log-uniform bins/octave over `[1e-4, 1e3]`). When the cut bin's continuous ray span
    // `(cut_hi - cut_lo) * alpha <= 0.25` (all tiles in `cut_bin` are tied within `< 0.25` of a
    // single ray!), applies adjustments strictly in-place with early exit (zero `order` push /
    // zero `select_nth`); otherwise runs exact 2-level radix + `select_nth_unstable`.
    let mut diff = target_i64 - total_rays;
    if diff != 0 {
        const RADIX_SHIFT: u32 = 18;
        const RADIX_BASE: u32 = 3635; // (1e-4_f32.to_bits() >> 18) - 1
        const RADIX_BINS: usize = 748; // covers 0.0 (bin 0) and [1e-4, 1e3] (bins 1..=747)

        #[inline(always)]
        fn score_bin(bits: u32) -> usize {
            ((bits >> RADIX_SHIFT).saturating_sub(RADIX_BASE) as usize).min(RADIX_BINS - 1)
        }

        let hi_bin = score_bin(max_score.to_bits());
        // 4-bank histogram eliminates consecutive same-bin store-to-load forwarding stalls (~4x faster!).
        let mut c0 = [0u32; RADIX_BINS];
        let mut c1 = [0u32; RADIX_BINS];
        let mut c2 = [0u32; RADIX_BINS];
        let mut c3 = [0u32; RADIX_BINS];

        if diff > 0 {
            if all_below_max {
                let chunks = scores.chunks_exact(4);
                let rem = chunks.remainder();
                for c in chunks {
                    c0[score_bin(c[0].to_bits())] += 1;
                    c1[score_bin(c[1].to_bits())] += 1;
                    c2[score_bin(c[2].to_bits())] += 1;
                    c3[score_bin(c[3].to_bits())] += 1;
                }
                for &s in rem {
                    c0[score_bin(s.to_bits())] += 1;
                }
            } else {
                let mut sp_chunks = spp_buf.chunks_exact(4);
                let mut sc_chunks = scores.chunks_exact(4);
                for (spc, sc) in (&mut sp_chunks).zip(&mut sc_chunks) {
                    c0[score_bin(sc[0].to_bits())] += u32::from(spc[0] < max_spp_u16);
                    c1[score_bin(sc[1].to_bits())] += u32::from(spc[1] < max_spp_u16);
                    c2[score_bin(sc[2].to_bits())] += u32::from(spc[2] < max_spp_u16);
                    c3[score_bin(sc[3].to_bits())] += u32::from(spc[3] < max_spp_u16);
                }
                for (&spp, &s) in sp_chunks.remainder().iter().zip(sc_chunks.remainder().iter()) {
                    c0[score_bin(s.to_bits())] += u32::from(spp < max_spp_u16);
                }
            }
            for bin in 0..=hi_bin {
                c0[bin] += c1[bin] + c2[bin] + c3[bin];
            }

            let mut rem = diff as usize;
            let mut above_count = 0usize;
            let mut need_in_cut = 0usize;
            let mut cut_bin = 0usize;
            let mut found = false;
            for bin in (0..=hi_bin).rev() {
                let c = c0[bin] as usize;
                if c == 0 {
                    continue;
                }
                if c < rem {
                    rem -= c;
                    above_count += c;
                } else {
                    cut_bin = bin;
                    need_in_cut = rem;
                    found = true;
                    break;
                }
            }
            if found {
                let cut_lo_bits: u32 = if cut_bin == 0 {
                    0
                } else {
                    ((cut_bin as u32) + RADIX_BASE) << RADIX_SHIFT
                };
                let cut_hi_bits: u32 = if cut_bin >= RADIX_BINS - 1 {
                    u32::MAX
                } else {
                    ((cut_bin as u32) + RADIX_BASE + 1) << RADIX_SHIFT
                };
                let cut_lo_f = f32::from_bits(cut_lo_bits);
                let cut_hi_f = if cut_hi_bits == u32::MAX {
                    max_score
                } else {
                    f32::from_bits(cut_hi_bits)
                };
                // Exact boundary-safe ray-equivalence theorem: if every tile in `cut_bin` rounded
                // to the identical integer SPP (`spp_lo == spp_hi`) and spans `<= 0.25` ray,
                // in-place scan order guarantees `|spp_opt - spp_base| <= 1` for every tile!
                let spp_lo = ((cut_lo_f * alpha_used).min(max_extra_f) + 0.5) as u32;
                let spp_hi = ((cut_hi_f * alpha_used).min(max_extra_f) + 0.5) as u32;
                let ray_equiv = spp_lo == spp_hi && (cut_hi_f - cut_lo_f) * alpha_used <= 0.25;
                let mut applied = 0i64;
                if ray_equiv {
                    let mut rem_cut = need_in_cut;
                    if above_count == 0 {
                        if all_below_max {
                            for (spp, &s) in spp_buf.iter_mut().zip(scores.iter()) {
                                if s.to_bits() >= cut_lo_bits {
                                    *spp += 1;
                                    applied += 1;
                                    rem_cut -= 1;
                                    if rem_cut == 0 {
                                        break;
                                    }
                                }
                            }
                        } else {
                            for (spp, &s) in spp_buf.iter_mut().zip(scores.iter()) {
                                if *spp < max_spp_u16 && s.to_bits() >= cut_lo_bits {
                                    *spp += 1;
                                    applied += 1;
                                    rem_cut -= 1;
                                    if rem_cut == 0 {
                                        break;
                                    }
                                }
                            }
                        }
                    } else if all_below_max {
                        for (spp, &s) in spp_buf.iter_mut().zip(scores.iter()) {
                            let bits = s.to_bits();
                            if bits >= cut_hi_bits {
                                *spp += 1;
                                applied += 1;
                            } else if bits >= cut_lo_bits && rem_cut > 0 {
                                *spp += 1;
                                applied += 1;
                                rem_cut -= 1;
                            }
                        }
                    } else {
                        for (spp, &s) in spp_buf.iter_mut().zip(scores.iter()) {
                            if *spp < max_spp_u16 {
                                let bits = s.to_bits();
                                if bits >= cut_hi_bits {
                                    *spp += 1;
                                    applied += 1;
                                } else if bits >= cut_lo_bits && rem_cut > 0 {
                                    *spp += 1;
                                    applied += 1;
                                    rem_cut -= 1;
                                }
                            }
                        }
                    }
                } else {
                    let mut bin_min = u32::MAX;
                    let mut bin_max = 0u32;
                    order.clear();
                    if all_below_max {
                        for (idx, (spp, &s)) in spp_buf.iter_mut().zip(scores.iter()).enumerate() {
                            let bits = s.to_bits();
                            if bits >= cut_lo_bits {
                                if bits >= cut_hi_bits {
                                    *spp += 1;
                                    applied += 1;
                                } else {
                                    if bits < bin_min {
                                        bin_min = bits;
                                    }
                                    if bits > bin_max {
                                        bin_max = bits;
                                    }
                                    order.push((((!bits) as u64) << 32) | (idx as u64));
                                }
                            }
                        }
                    } else {
                        for (idx, (spp, &s)) in spp_buf.iter_mut().zip(scores.iter()).enumerate() {
                            if *spp < max_spp_u16 {
                                let bits = s.to_bits();
                                if bits >= cut_lo_bits {
                                    if bits >= cut_hi_bits {
                                        *spp += 1;
                                        applied += 1;
                                    } else {
                                        if bits < bin_min {
                                            bin_min = bits;
                                        }
                                        if bits > bin_max {
                                            bin_max = bits;
                                        }
                                        order.push((((!bits) as u64) << 32) | (idx as u64));
                                    }
                                }
                            }
                        }
                    }
                    let need = (diff - applied).max(0) as usize;
                    applied += apply_order_exact(order, need, bin_min, bin_max, spp_buf, true);
                }
                total_rays += applied;
                diff -= applied;
            }
        } else {
            let mut sp_chunks = spp_buf.chunks_exact(4);
            let mut sc_chunks = scores.chunks_exact(4);
            for (spc, sc) in (&mut sp_chunks).zip(&mut sc_chunks) {
                c0[score_bin(sc[0].to_bits())] += u32::from(spc[0] > 1);
                c1[score_bin(sc[1].to_bits())] += u32::from(spc[1] > 1);
                c2[score_bin(sc[2].to_bits())] += u32::from(spc[2] > 1);
                c3[score_bin(sc[3].to_bits())] += u32::from(spc[3] > 1);
            }
            for (&spp, &s) in sp_chunks.remainder().iter().zip(sc_chunks.remainder().iter()) {
                c0[score_bin(s.to_bits())] += u32::from(spp > 1);
            }
            for bin in 0..=hi_bin {
                c0[bin] += c1[bin] + c2[bin] + c3[bin];
            }

            let mut rem = (-diff) as usize;
            let mut below_count = 0usize;
            let mut need_in_cut = 0usize;
            let mut cut_bin = hi_bin;
            let mut found = false;
            for bin in 0..=hi_bin {
                let c = c0[bin] as usize;
                if c == 0 {
                    continue;
                }
                if c < rem {
                    rem -= c;
                    below_count += c;
                } else {
                    cut_bin = bin;
                    need_in_cut = rem;
                    found = true;
                    break;
                }
            }
            if found {
                let cut_lo_bits: u32 = if cut_bin == 0 {
                    0
                } else {
                    ((cut_bin as u32) + RADIX_BASE) << RADIX_SHIFT
                };
                let cut_hi_bits: u32 = if cut_bin >= RADIX_BINS - 1 {
                    u32::MAX
                } else {
                    ((cut_bin as u32) + RADIX_BASE + 1) << RADIX_SHIFT
                };
                let cut_lo_f = f32::from_bits(cut_lo_bits);
                let cut_hi_f = if cut_hi_bits == u32::MAX {
                    max_score
                } else {
                    f32::from_bits(cut_hi_bits)
                };
                let spp_lo = ((cut_lo_f * alpha_used).min(max_extra_f) + 0.5) as u32;
                let spp_hi = ((cut_hi_f * alpha_used).min(max_extra_f) + 0.5) as u32;
                let ray_equiv = spp_lo == spp_hi && (cut_hi_f - cut_lo_f) * alpha_used <= 0.25;
                let mut applied = 0i64;
                if ray_equiv {
                    let mut rem_cut = need_in_cut;
                    if below_count == 0 {
                        for (spp, &s) in spp_buf.iter_mut().zip(scores.iter()) {
                            if *spp > 1 && s.to_bits() < cut_hi_bits {
                                *spp -= 1;
                                applied += 1;
                                rem_cut -= 1;
                                if rem_cut == 0 {
                                    break;
                                }
                            }
                        }
                    } else {
                        for (spp, &s) in spp_buf.iter_mut().zip(scores.iter()) {
                            if *spp > 1 {
                                let bits = s.to_bits();
                                if bits < cut_lo_bits {
                                    *spp -= 1;
                                    applied += 1;
                                } else if bits < cut_hi_bits && rem_cut > 0 {
                                    *spp -= 1;
                                    applied += 1;
                                    rem_cut -= 1;
                                }
                            }
                        }
                    }
                } else {
                    let mut bin_min = u32::MAX;
                    let mut bin_max = 0u32;
                    order.clear();
                    for (idx, (spp, &s)) in spp_buf.iter_mut().zip(scores.iter()).enumerate() {
                        if *spp > 1 {
                            let bits = s.to_bits();
                            if bits < cut_hi_bits {
                                if bits < cut_lo_bits {
                                    *spp -= 1;
                                    applied += 1;
                                } else {
                                    if bits < bin_min {
                                        bin_min = bits;
                                    }
                                    if bits > bin_max {
                                        bin_max = bits;
                                    }
                                    order.push(((bits as u64) << 32) | (idx as u64));
                                }
                            }
                        }
                    }
                    let need = ((-diff) - applied).max(0) as usize;
                    applied += apply_order_exact(order, need, bin_min, bin_max, spp_buf, false);
                }
                total_rays -= applied;
                diff += applied;
            }
        }
    }

    while diff > 0 {
        let mut changed = 0i64;
        for spp in spp_buf.iter_mut() {
            if *spp < max_spp_u16 {
                *spp += 1;
                changed += 1;
                diff -= 1;
                if diff == 0 {
                    break;
                }
            }
        }
        total_rays += changed;
        if changed == 0 {
            break;
        }
    }
    while diff < 0 {
        let mut changed = 0i64;
        for spp in spp_buf.iter_mut() {
            if *spp > 1 {
                *spp -= 1;
                changed += 1;
                diff += 1;
                if diff == 0 {
                    break;
                }
            }
        }
        total_rays -= changed;
        if changed == 0 {
            break;
        }
    }

    total_rays
}

/// Auto-vectorized write-only emit into `out_budgets` (clean indexed loop emits NEON `st4`).
#[inline(never)]
fn emit_budgets(
    out_budgets: &mut [TileBudgetOut],
    spp_buf: &[u16],
    sq16_buf: &[u32],
    bs_buf: &[u8],
) {
    let n = out_budgets
        .len()
        .min(spp_buf.len())
        .min(sq16_buf.len())
        .min(bs_buf.len());
    for i in 0..n {
        out_budgets[i] = TileBudgetOut {
            spp: spp_buf[i] as u32,
            surprise_q16: sq16_buf[i],
            blind_spot_mask: bs_buf[i] as u32,
            pad: 0,
        };
    }
}

struct Pass1Stats {
    obs_sum: [f32; LATENT_DIM],
    next_pred_sum: [f32; LATENT_DIM],
    score_sum: f32,
    max_score: f32,
    surprise_sum: f32,
    max_surprise: f32,
    blind_spot_count: u32,
    disoccluded_count: u32,
    energy_drift_count: u32,
    firefly_count: u32,
    clamped_count: u32,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_warm_pass1<const TRACK_EVENTS: bool>(
    tiles: &[TileGbufferSummary],
    history: &mut [TileHistory64],
    scores: &mut [f32],
    sq16_buf: &mut [u32],
    bs_buf: &mut [u8],
    shared_delta: [f32; LATENT_DIM],
    zero_d0: bool,
    pulse_flag: u32,
    pulse_active: bool,
    uniform_gain: bool,
    update_gain: bool,
    inv_prev_dlum: f32,
    track_k: usize,
    top_k_scratch: &mut Vec<(f32, usize)>,
) -> Pass1Stats {
    let n = tiles.len();
    let full_blocks = n / STRIP;
    let full_n = full_blocks * STRIP;
    let [d0, d1, d2, d3, d4, d5] = shared_delta;
    let pulse_flag_u8 = pulse_flag as u8;

    let mut obs_sum4 = [[0.0f32; 4]; LATENT_DIM];
    let mut pred_sum4 = [[0.0f32; 4]; LATENT_DIM];
    let mut score_sum4 = [0.0f32; 4];
    let mut surprise_sum4 = [0.0f32; 4];
    let mut max_score = 0.0f32;
    let mut max_surprise = 0.0f32;
    let mut blind_spot_count = 0u32;
    let mut disoccluded_count = 0u32;
    let mut energy_drift_count = 0u32;
    let mut firefly_count = 0u32;
    let mut clamped_count = 0u32;
    let mut min_top_idx = 0usize;
    let mut min_top_val = f32::NEG_INFINITY;

    // Minimal L1D-resident scratchpad (11 x 256 B + 2 x 64 B = 2.9 KB total!).
    let mut albedo = [0.0f32; STRIP];
    let mut edge = [0.0f32; STRIP];
    let mut prev_lum = [0.0f32; STRIP];
    let mut obs_aces_std = [0.0f32; STRIP];
    let mut depth = [0.0f32; STRIP];
    let mut geom_std = [0.0f32; STRIP];
    let mut gflag = [0u32; STRIP];

    let mut obs_ln_lum = [0.0f32; STRIP];
    let mut geom_surprise = [0.0f32; STRIP];
    let mut lum_surprise = [0.0f32; STRIP];
    let mut disocc_u8 = [0u8; STRIP];
    let mut drift_u8 = [0u8; STRIP];
    let mut surprise = [0.0f32; STRIP];
    let mut sigma_eff = [0.0f32; STRIP];

    let tile_chunks = tiles[..full_n].chunks_exact(STRIP);
    let score_chunks = scores[..full_n].chunks_exact_mut(STRIP);
    let sq16_chunks = sq16_buf[..full_n].chunks_exact_mut(STRIP);
    let bs_chunks = bs_buf[..full_n].chunks_exact_mut(STRIP);

    for (blk_idx, ((((tc, h), sc), sqc), bsc)) in tile_chunks
        .zip(history[..full_blocks].iter_mut())
        .zip(score_chunks)
        .zip(sq16_chunks)
        .zip(bs_chunks)
        .enumerate()
    {
        let tc_arr: &[TileGbufferSummary; STRIP] = tc.try_into().unwrap();
        let sc_arr: &mut [f32; STRIP] = sc.try_into().unwrap();
        let sqc_arr: &mut [u32; STRIP] = sqc.try_into().unwrap();
        let bsc_arr: &mut [u8; STRIP] = bsc.try_into().unwrap();

        // Stage 1a: Single-pass AoS -> SoA de-interleave & clamp (0 scalar FP ops).
        let gflag_or = deinterleave_clamp_warm_64(
            tc_arr,
            &mut albedo,
            &mut edge,
            &mut prev_lum,
            &mut obs_aces_std,
            &mut depth,
            &mut geom_std,
            &mut gflag,
        );

        // Stage 1b: Unit-stride 64-lane NEON transcendentals (in-place sqrt cuts stack traffic).
        ln_1p_strip(&prev_lum, &mut obs_ln_lum);
        sqrt_strip_inplace(&mut obs_aces_std);
        sqrt_strip_inplace(&mut geom_std);

        // Stage 1d (moved before ch0 write so `pred_ch0_64` writes directly into `h.prev_pred_lum`!).
        let mut drift_any = 0u8;
        let mut drift_all = 1u8;
        for i in 0..STRIP {
            let ppl = h.prev_pred_lum[i];
            let dr = (abs_f32(prev_lum[i] - ppl) > 0.45 * (ppl + 0.15)) as u8;
            drift_u8[i] = dr;
            drift_any |= dr;
            drift_all &= dr;
        }
        if drift_any != 0 {
            if drift_all != 0 {
                for i in 0..STRIP {
                    let ppl = h.prev_pred_lum[i];
                    let ed = abs_f32(prev_lum[i] - ppl);
                    lum_surprise[i] = (ed / (ppl + 0.15)).min(3.0) * 0.5;
                }
                energy_drift_count += STRIP as u32;
            } else {
                let mut dc = 0u32;
                for i in 0..STRIP {
                    let ppl = h.prev_pred_lum[i];
                    let dr = drift_u8[i] != 0;
                    let ed = abs_f32(prev_lum[i] - ppl);
                    lum_surprise[i] = if dr {
                        (ed / (ppl + 0.15)).min(3.0) * 0.5
                    } else {
                        0.0
                    };
                    dc += u32::from(dr);
                }
                energy_drift_count += dc;
            }
        }

        // Stage 1c: Flat single-pass NEON predictions + persistent 4-lane sufficient statistics.
        pred_stage1c_64(
            h,
            &obs_ln_lum,
            &obs_aces_std,
            &albedo,
            &depth,
            &edge,
            &geom_std,
            &prev_lum,
            &gflag,
            shared_delta,
            zero_d0,
            uniform_gain,
            update_gain,
            inv_prev_dlum,
            &mut geom_surprise,
            &mut disocc_u8,
            &mut obs_sum4,
            &mut pred_sum4,
        );

        // Stage 1e: In-place `geom_surprise`, `surprise` (skipping `lum_surprise` when `drift_any==0`), `sigma_eff`.
        sqrt_strip_inplace(&mut geom_surprise);
        let disocc_any = or_u8_64(&disocc_u8);
        if drift_any == 0 {
            for i in 0..STRIP {
                let prev_s = (h.prev_surprise_q[i] as f32) * Q_SUR_INV;
                surprise[i] = (geom_surprise[i] + 0.35 * prev_s).max(0.0).min(65_535.0);
                let sigma_floor = 0.025 * (0.4 + 0.6 * albedo[i].min(1.0))
                    + 0.075 * geom_std[i]
                    + 0.03 * edge[i];
                sigma_eff[i] = obs_aces_std[i].max(sigma_floor);
            }
        } else {
            for i in 0..STRIP {
                let prev_s = (h.prev_surprise_q[i] as f32) * Q_SUR_INV;
                surprise[i] = (geom_surprise[i] + lum_surprise[i] + 0.35 * prev_s)
                    .max(0.0)
                    .min(65_535.0);
                let sigma_floor = 0.025 * (0.4 + 0.6 * albedo[i].min(1.0))
                    + 0.075 * geom_std[i]
                    + 0.03 * edge[i];
                sigma_eff[i] = obs_aces_std[i].max(sigma_floor);
            }
        }
        if (gflag_or & GBUF_FLAG_FLAT_EMITTER) != 0 {
            for i in 0..STRIP {
                if (gflag[i] & GBUF_FLAG_FLAT_EMITTER) != 0 {
                    sigma_eff[i] = obs_aces_std[i].max(0.00125);
                }
            }
        }
        if disocc_any != 0 {
            for i in 0..STRIP {
                if disocc_u8[i] != 0 {
                    disoccluded_count += 1;
                    if (gflag[i] & GBUF_FLAG_FLAT_EMITTER) != 0 {
                        sigma_eff[i] = obs_aces_std[i].max(0.005);
                    } else {
                        let nv = sanitize_finite(tc_arr[i].normal_var, 0.0, 4.0, 0.0);
                        let dv = sanitize_finite(tc_arr[i].depth_var, 0.0, 1.0, 0.0);
                        let edge_term = 0.25 * sqrt_nonneg_fast(nv)
                            + 0.35 * sqrt_nonneg_fast(dv)
                            + 0.12 * edge[i];
                        let spec_term = if (gflag[i] & GBUF_FLAG_SPECULAR) != 0 {
                            0.14
                        } else {
                            0.0
                        };
                        let base_diffuse = 0.10 * (0.4 + 0.6 * albedo[i].min(1.0));
                        sigma_eff[i] =
                            obs_aces_std[i].max((base_diffuse + edge_term + spec_term).max(0.01));
                    }
                }
            }
        }

        // Stage 1f: Commit compact `21 B/tile` history (`0` scalar FP ops, `h.prev_pred_lum` already updated!).
        for i in 0..STRIP {
            h.prev_z_q[0][i] = (obs_ln_lum[i] * Q_Z0_SCALE) as u16;
            h.prev_z_q[1][i] = (obs_aces_std[i] * Q_Z1_SCALE).min(65_535.0) as u16;
            h.prev_z_q[2][i] = (albedo[i] * Q_Z2_SCALE) as u16;
            h.prev_z_q[3][i] = (depth[i] * Q_Z3_SCALE) as u16;
            h.prev_z_q[4][i] = (edge[i] * Q_Z4_SCALE).min(65_535.0) as u16;
            h.prev_z_q[5][i] = (geom_std[i] * Q_Z5_SCALE) as u16;
            h.prev_surprise_q[i] = (surprise[i] * Q_SUR_SCALE).min(65_535.0) as u16;
        }

        // Stage 1g: 3-tier NEON priority, score & blind-spot update.
        let prev_bs_or = or_u8_64(&h.prev_blind_spot);
        let max_aces = max64(&obs_aces_std);
        let no_geom_or_ff = (disocc_any == 0) & (gflag_or == 0) & (max_aces <= 0.30);
        let strip_is_clean =
            no_geom_or_ff & (pulse_flag == 0) & (drift_any == 0) & (prev_bs_or == 0);
        let strip_is_uniform_pulse = no_geom_or_ff
            & pulse_active
            & ((prev_bs_or
                & (BLIND_SPOT_FIREFLY | BLIND_SPOT_CLAMPED | BLIND_SPOT_ENERGY_DRIFT) as u8)
                == 0)
            & ((drift_any == 0) | (drift_all != 0));

        if strip_is_clean {
            for i in 0..STRIP {
                let sur = surprise[i];
                let sig = sigma_eff[i];
                let flat_lum = (prev_lum[i] > 8.0) & (obs_aces_std[i] < 0.025);
                let static_clean = flat_lum | ((sur < 0.35) & (sig < 0.060));
                let prio = (sig + 0.015 * sur.min(2.5)).max(1.0e-4).min(1.0e3);
                sc_arr[i] = if static_clean { 0.0 } else { prio };
                sqc_arr[i] = (sur * 65_536.0 + 0.5) as u32;
            }
            bsc_arr.fill(0);
        } else if strip_is_uniform_pulse {
            let f_u8 = pulse_flag_u8
                | if drift_all != 0 {
                    BLIND_SPOT_ENERGY_DRIFT as u8
                } else {
                    0
                };
            let drift_bonus = if drift_all != 0 { 0.015 } else { 0.0 };
            for i in 0..STRIP {
                let sur = surprise[i];
                let flat_lum = (prev_lum[i] > 8.0) & (obs_aces_std[i] < 0.025);
                let prio = (sigma_eff[i] + 0.015 * sur.min(2.5) + drift_bonus)
                    .max(1.0e-4)
                    .min(1.0e3);
                sc_arr[i] = if flat_lum { 0.0 } else { prio };
                sqc_arr[i] = (sur * 65_536.0 + 0.5) as u32;
            }
            h.prev_blind_spot.fill(f_u8);
            bsc_arr.fill(f_u8);
            blind_spot_count += STRIP as u32;
        } else {
            let mut bs_cnt = 0u32;
            let mut ff_cnt = 0u32;
            let mut cl_cnt = 0u32;
            for i in 0..STRIP {
                let gf = gflag[i];
                let disocc = disocc_u8[i] != 0;
                let is_ff = (obs_aces_std[i] > 0.30) & (prev_lum[i] > 0.05);
                let f = pulse_flag
                    | if (gf & GBUF_FLAG_PREV_CLAMPED) != 0 {
                        BLIND_SPOT_CLAMPED
                    } else {
                        0
                    }
                    | if drift_u8[i] != 0 {
                        BLIND_SPOT_ENERGY_DRIFT
                    } else {
                        0
                    }
                    | if is_ff { BLIND_SPOT_FIREFLY } else { 0 }
                    | if disocc { BLIND_SPOT_DISOCCLUSION } else { 0 };
                ff_cnt += u32::from(is_ff);
                bs_cnt += u32::from(f != 0);
                let combined = (h.prev_blind_spot[i] as u32) | f;
                cl_cnt += u32::from((combined & BLIND_SPOT_CLAMPED) != 0);
                let f_u8 = f as u8;
                h.prev_blind_spot[i] = f_u8;
                bsc_arr[i] = f_u8;

                let is_spec = (gf & GBUF_FLAG_SPECULAR) != 0;
                let is_flat_geom = (gf & GBUF_FLAG_FLAT_EMITTER) != 0;
                let is_flat =
                    is_flat_geom | ((prev_lum[i] > 8.0) & (obs_aces_std[i] < 0.025) & !disocc);

                let sur = surprise[i];
                let base_p = sigma_eff[i] + 0.015 * sur.min(2.5);
                let mut p = base_p
                    + if (combined & BLIND_SPOT_FIREFLY) != 0 { 0.015 } else { 0.0 }
                    + if (combined & BLIND_SPOT_CLAMPED) != 0 { 0.02 } else { 0.0 };
                p = if disocc { (p + 0.025) * 1.15 } else { p };
                p += if (combined & BLIND_SPOT_ENERGY_DRIFT) != 0 { 0.015 } else { 0.0 };
                p = if is_spec { p * 1.10 } else { p };
                let priority = if is_flat { base_p * 0.05 } else { p };

                let static_clean = is_flat
                    | (!pulse_active
                        & !disocc
                        & ((combined
                            & (BLIND_SPOT_FIREFLY
                                | BLIND_SPOT_CLAMPED
                                | BLIND_SPOT_ENERGY_DRIFT))
                            == 0)
                        & (sur < 0.35)
                        & (sigma_eff[i] < 0.060)
                        & !is_spec);

                sc_arr[i] = if static_clean {
                    0.0
                } else {
                    priority.max(1.0e-4).min(1.0e3)
                };
                sqc_arr[i] = (sur * 65_536.0 + 0.5) as u32;
            }
            firefly_count += ff_cnt;
            blind_spot_count += bs_cnt;
            clamped_count += cl_cnt;
        }

        accum_sum4(&mut score_sum4, sc_arr);
        accum_sum4(&mut surprise_sum4, &surprise);
        max_score = max_score.max(max64(sc_arr));
        let u_max = max64(&surprise);
        max_surprise = max_surprise.max(u_max);

        if TRACK_EVENTS
            && track_k > 0
            && (top_k_scratch.len() < track_k || u_max > min_top_val)
        {
            let base = blk_idx * STRIP;
            for i in 0..STRIP {
                RayJepaTileScheduler::push_top_k(
                    top_k_scratch,
                    track_k,
                    &mut min_top_idx,
                    &mut min_top_val,
                    surprise[i],
                    base + i,
                );
            }
        }
    }

    let mut obs_sum = [
        hsum4(obs_sum4[0]),
        hsum4(obs_sum4[1]),
        hsum4(obs_sum4[2]),
        hsum4(obs_sum4[3]),
        hsum4(obs_sum4[4]),
        hsum4(obs_sum4[5]),
    ];
    let mut next_pred_sum = [
        hsum4(pred_sum4[0]),
        hsum4(pred_sum4[1]),
        hsum4(pred_sum4[2]),
        hsum4(pred_sum4[3]),
        hsum4(pred_sum4[4]),
        hsum4(pred_sum4[5]),
    ];
    let mut score_sum = hsum4(score_sum4);
    let mut surprise_sum = hsum4(surprise_sum4);

    // Scalar tail (`0..63` tiles when `num_tiles` is not a multiple of 64).
    for t in full_n..n {
        let g = &tiles[t];
        let h = &mut history[t / STRIP];
        let lane = t % STRIP;
        let (albedo, normal_var, depth_var, edge, prev_lum, prev_aces_var, depth) =
            g.sanitized_parts();
        let obs_ln_lum = ln_1p_nonneg_fast(prev_lum);
        let obs_aces_std = sqrt_nonneg_fast(prev_aces_var);
        let geom_std = sqrt_nonneg_fast(normal_var + depth_var);

        let gflag = g.disocclusion_flag;
        let g_disocc = (gflag & GBUF_FLAG_DISOCCLUDED) != 0;
        let is_spec = (gflag & GBUF_FLAG_SPECULAR) != 0;
        let is_flat_geom = (gflag & GBUF_FLAG_FLAT_EMITTER) != 0;
        let prev_clamped = (gflag & GBUF_FLAG_PREV_CLAMPED) != 0;

        let mut flags = pulse_flag;
        if prev_clamped {
            flags |= BLIND_SPOT_CLAMPED;
        }

        let prev_bs = h.prev_blind_spot[lane] as u32;
        let gain = (h.light_gain_q[lane] as f32) * Q_GAIN_INV;

        let prev_pred_lum = h.prev_pred_lum[lane];
        let energy_diff = abs_f32(prev_lum - prev_pred_lum);
        let denom = prev_pred_lum + 0.15;
        let mut lum_surprise = 0.0f32;
        if energy_diff > 0.45 * denom {
            flags |= BLIND_SPOT_ENERGY_DRIFT;
            energy_drift_count += 1;
            lum_surprise = (energy_diff / denom).min(3.0) * 0.5;
        }

        if obs_aces_std > 0.30 && prev_lum > 0.05 {
            flags |= BLIND_SPOT_FIREFLY;
            firefly_count += 1;
        }
        if ((prev_bs | flags) & BLIND_SPOT_CLAMPED) != 0 {
            clamped_count += 1;
        }

        let pz0 = (h.prev_z_q[0][lane] as f32) * Q_Z0_INV;
        let pz1 = (h.prev_z_q[1][lane] as f32) * Q_Z1_INV;
        let pz2 = (h.prev_z_q[2][lane] as f32) * Q_Z2_INV;
        let pz3 = (h.prev_z_q[3][lane] as f32) * Q_Z3_INV;
        let pz4 = (h.prev_z_q[4][lane] as f32) * Q_Z4_INV;
        let pz5 = (h.prev_z_q[5][lane] as f32) * Q_Z5_INV;

        let eff_gain = if update_gain {
            let est_gain = ((obs_ln_lum - pz0) * inv_prev_dlum).clamp(0.25, 2.5);
            (0.7 * gain + 0.3 * est_gain).clamp(0.25, 2.5)
        } else {
            gain
        };

        let pred0 = (pz0 + eff_gain * d0).max(0.0);
        let pred1 = (pz1 + d1).max(0.0);
        let pred2 = (pz2 + d2).clamp(0.0, 1.5);
        let pred3 = (pz3 + d3).clamp(0.0, 1.0);
        let pred4 = (pz4 + d4).clamp(0.0, 4.0);
        let pred5 = (pz5 + d5).clamp(0.0, 3.0);

        obs_sum[0] += obs_ln_lum;
        obs_sum[1] += obs_aces_std;
        obs_sum[2] += albedo;
        obs_sum[3] += depth;
        obs_sum[4] += edge;
        obs_sum[5] += geom_std;
        next_pred_sum[0] += pred0;
        next_pred_sum[1] += pred1;
        next_pred_sum[2] += pred2;
        next_pred_sum[3] += pred3;
        next_pred_sum[4] += pred4;
        next_pred_sum[5] += pred5;

        let next_pred_lum = if zero_d0 {
            prev_lum
        } else {
            exp_m1_nonneg_fast(pred0)
        };

        let depth_jump = abs_f32(depth - pred3);
        let edge_jump = abs_f32(edge - pred4);
        let alb_jump = abs_f32(albedo - pred2);
        let geom_var_jump = abs_f32(geom_std - pred5);
        let disocc = g_disocc || depth_jump > 0.045 || edge_jump > 0.35;
        if disocc {
            flags |= BLIND_SPOT_DISOCCLUSION;
            disoccluded_count += 1;
        }
        if flags != 0 {
            blind_spot_count += 1;
        }

        let geom_surprise = sqrt_nonneg_fast(
            0.7 * alb_jump * alb_jump
                + 2.2 * depth_jump * depth_jump
                + 1.3 * edge_jump * edge_jump
                + 1.2 * geom_var_jump * geom_var_jump,
        );
        let prev_s = (h.prev_surprise_q[lane] as f32) * Q_SUR_INV;
        let surprise = geom_surprise + lum_surprise + 0.35 * prev_s;

        let sigma_eff = if is_flat_geom {
            if disocc {
                obs_aces_std.max(0.005)
            } else {
                obs_aces_std.max(0.00125)
            }
        } else if disocc {
            let edge_term = 0.25 * sqrt_nonneg_fast(normal_var)
                + 0.35 * sqrt_nonneg_fast(depth_var)
                + 0.12 * edge;
            let spec_term = if is_spec { 0.14 } else { 0.0 };
            let base_diffuse = 0.10 * (0.4 + 0.6 * albedo.min(1.0));
            obs_aces_std.max((base_diffuse + edge_term + spec_term).max(0.01))
        } else {
            let sigma_floor =
                0.025 * (0.4 + 0.6 * albedo.min(1.0)) + 0.075 * geom_std + 0.03 * edge;
            obs_aces_std.max(sigma_floor)
        };

        h.prev_z_q[0][lane] = (obs_ln_lum * Q_Z0_SCALE).min(65_535.0) as u16;
        h.prev_z_q[1][lane] = (obs_aces_std * Q_Z1_SCALE).min(65_535.0) as u16;
        h.prev_z_q[2][lane] = (albedo * Q_Z2_SCALE).min(65_535.0) as u16;
        h.prev_z_q[3][lane] = (depth * Q_Z3_SCALE).min(65_535.0) as u16;
        h.prev_z_q[4][lane] = (edge * Q_Z4_SCALE).min(65_535.0) as u16;
        h.prev_z_q[5][lane] = (geom_std * Q_Z5_SCALE).min(65_535.0) as u16;
        h.prev_pred_lum[lane] = next_pred_lum;
        h.prev_surprise_q[lane] = (surprise.max(0.0) * Q_SUR_SCALE).min(65_535.0) as u16;
        h.light_gain_q[lane] = (eff_gain * Q_GAIN_SCALE + 0.5) as u16;
        h.prev_blind_spot[lane] = flags as u8;
        bs_buf[t] = flags as u8;

        let is_flat_emitter =
            is_flat_geom || (prev_lum > 8.0 && obs_aces_std < 0.025 && !disocc);
        let combined_flags = prev_bs | flags;
        let mut priority = sigma_eff + 0.015 * surprise.min(2.5);
        if is_flat_emitter {
            priority *= 0.05;
        } else {
            if (combined_flags & BLIND_SPOT_FIREFLY) != 0 {
                priority += 0.015;
            }
            if (combined_flags & BLIND_SPOT_CLAMPED) != 0 {
                priority += 0.02;
            }
            if disocc {
                priority = (priority + 0.025) * 1.15;
            }
            if (combined_flags & BLIND_SPOT_ENERGY_DRIFT) != 0 {
                priority += 0.015;
            }
            if is_spec {
                priority *= 1.10;
            }
        }

        let static_clean = is_flat_emitter
            || (!pulse_active
                && !disocc
                && (combined_flags
                    & (BLIND_SPOT_FIREFLY | BLIND_SPOT_CLAMPED | BLIND_SPOT_ENERGY_DRIFT))
                    == 0
                && surprise < 0.35
                && sigma_eff < 0.060
                && !is_spec);

        let score = if static_clean {
            0.0
        } else {
            sanitize_finite(priority, 1.0e-4, 1.0e3, 1.0e-4)
        };
        scores[t] = score;
        score_sum += score;
        max_score = max_score.max(score);

        let surprise_clean = sanitize_finite(surprise, 0.0, 65_535.0, 0.0);
        surprise_sum += surprise_clean;
        max_surprise = max_surprise.max(surprise_clean);
        sq16_buf[t] = round_to_u32(surprise_clean * 65_536.0, u32::MAX);

        if TRACK_EVENTS && track_k > 0 {
            RayJepaTileScheduler::push_top_k(
                top_k_scratch,
                track_k,
                &mut min_top_idx,
                &mut min_top_val,
                surprise_clean,
                t,
            );
        }
    }

    Pass1Stats {
        obs_sum,
        next_pred_sum,
        score_sum,
        max_score,
        surprise_sum,
        max_surprise,
        blind_spot_count,
        disoccluded_count,
        energy_drift_count,
        firefly_count,
        clamped_count,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_cold_pass1<const TRACK_EVENTS: bool>(
    tiles: &[TileGbufferSummary],
    history: &mut [TileHistory64],
    scores: &mut [f32],
    sq16_buf: &mut [u32],
    bs_buf: &mut [u8],
    pulse_flag: u32,
    track_k: usize,
    top_k_scratch: &mut Vec<(f32, usize)>,
) -> Pass1Stats {
    let n = tiles.len();
    let full_blocks = n / STRIP;
    let full_n = full_blocks * STRIP;
    let pulse_flag_u8 = pulse_flag as u8;

    let mut pred_sum4 = [[0.0f32; 4]; LATENT_DIM];
    let mut score_sum4 = [0.0f32; 4];
    let mut surprise_sum4 = [0.0f32; 4];
    let mut max_score = 0.0f32;
    let mut max_surprise = 0.0f32;
    let mut blind_spot_count = 0u32;
    let mut disoccluded_count = 0u32;
    let mut clamped_count = 0u32;
    let mut min_top_idx = 0usize;
    let mut min_top_val = f32::NEG_INFINITY;

    let mut albedo = [0.0f32; STRIP];
    let mut normal_var = [0.0f32; STRIP];
    let mut depth_var = [0.0f32; STRIP];
    let mut edge = [0.0f32; STRIP];
    let mut prev_lum = [0.0f32; STRIP];
    let mut obs_aces_std = [0.0f32; STRIP];
    let mut depth = [0.0f32; STRIP];
    let mut geom_std = [0.0f32; STRIP];
    let mut gflag = [0u32; STRIP];
    let mut obs_ln_lum = [0.0f32; STRIP];
    let mut sigma_geom = [0.0f32; STRIP];

    let tile_chunks = tiles[..full_n].chunks_exact(STRIP);
    let score_chunks = scores[..full_n].chunks_exact_mut(STRIP);
    let sq16_chunks = sq16_buf[..full_n].chunks_exact_mut(STRIP);
    let bs_chunks = bs_buf[..full_n].chunks_exact_mut(STRIP);

    for (blk_idx, ((((tc, h), sc), sqc), bsc)) in tile_chunks
        .zip(history[..full_blocks].iter_mut())
        .zip(score_chunks)
        .zip(sq16_chunks)
        .zip(bs_chunks)
        .enumerate()
    {
        let tc_arr: &[TileGbufferSummary; STRIP] = tc.try_into().unwrap();
        let sc_arr: &mut [f32; STRIP] = sc.try_into().unwrap();
        let sqc_arr: &mut [u32; STRIP] = sqc.try_into().unwrap();
        let bsc_arr: &mut [u8; STRIP] = bsc.try_into().unwrap();

        let gflag_or = deinterleave_clamp_cold_64(
            tc_arr,
            &mut albedo,
            &mut normal_var,
            &mut depth_var,
            &mut edge,
            &mut prev_lum,
            &mut obs_aces_std,
            &mut depth,
            &mut geom_std,
            &mut gflag,
        );

        ln_1p_strip(&prev_lum, &mut obs_ln_lum);
        sqrt_strip_inplace(&mut obs_aces_std);
        sqrt_strip_inplace(&mut geom_std);
        sqrt_strip_inplace(&mut normal_var);
        sqrt_strip_inplace(&mut depth_var);

        accum_sum4(&mut pred_sum4[0], &obs_ln_lum);
        accum_sum4(&mut pred_sum4[1], &obs_aces_std);
        accum_sum4(&mut pred_sum4[2], &albedo);
        accum_sum4(&mut pred_sum4[3], &depth);
        accum_sum4(&mut pred_sum4[4], &edge);
        accum_sum4(&mut pred_sum4[5], &geom_std);

        if gflag_or == 0 {
            for i in 0..STRIP {
                let edge_term = 0.25 * normal_var[i] + 0.35 * depth_var[i] + 0.12 * edge[i];
                let base_diffuse = 0.10 * (0.4 + 0.6 * albedo[i].min(1.0));
                let sg = (base_diffuse + edge_term).max(0.01);
                sigma_geom[i] = sg;
                sc_arr[i] = (sg * 1.015).max(1.0e-4).min(1.0e3);
                sqc_arr[i] = (sg * 65_536.0 + 0.5) as u32;
            }
            h.prev_blind_spot.fill(pulse_flag_u8);
            bsc_arr.fill(pulse_flag_u8);
            if pulse_flag != 0 {
                blind_spot_count += STRIP as u32;
            }
        } else {
            let mut dc = 0u32;
            let mut cc = 0u32;
            let mut bc = 0u32;
            for i in 0..STRIP {
                let gf = gflag[i];
                let g_disocc = (gf & GBUF_FLAG_DISOCCLUDED) != 0;
                let is_spec = (gf & GBUF_FLAG_SPECULAR) != 0;
                let is_flat_geom = (gf & GBUF_FLAG_FLAT_EMITTER) != 0;
                let prev_clamped = (gf & GBUF_FLAG_PREV_CLAMPED) != 0;

                let flags = pulse_flag
                    | if g_disocc { BLIND_SPOT_DISOCCLUSION } else { 0 }
                    | if prev_clamped { BLIND_SPOT_CLAMPED } else { 0 };
                dc += u32::from(g_disocc);
                cc += u32::from(prev_clamped);
                bc += u32::from(flags != 0);

                let edge_term = 0.25 * normal_var[i] + 0.35 * depth_var[i] + 0.12 * edge[i];
                let spec_term = if is_spec { 0.14 } else { 0.0 };
                let base_diffuse = 0.10 * (0.4 + 0.6 * albedo[i].min(1.0));
                let sg = if is_flat_geom {
                    0.005
                } else {
                    (base_diffuse + edge_term + spec_term).max(0.01)
                };
                sigma_geom[i] = sg;

                let f_u8 = flags as u8;
                h.prev_blind_spot[i] = f_u8 | pulse_flag_u8;
                bsc_arr[i] = f_u8;

                let mut priority = sg * 1.015;
                if is_flat_geom {
                    priority *= 0.05;
                } else {
                    if prev_clamped {
                        priority += 0.02;
                    }
                    if g_disocc {
                        priority = (priority + 0.025) * 1.15;
                    }
                    if is_spec {
                        priority *= 1.10;
                    }
                }
                sc_arr[i] = if is_flat_geom {
                    0.0
                } else {
                    priority.max(1.0e-4).min(1.0e3)
                };
                sqc_arr[i] = (sg * 65_536.0 + 0.5) as u32;
            }
            disoccluded_count += dc;
            clamped_count += cc;
            blind_spot_count += bc;
        }

        for i in 0..STRIP {
            h.prev_z_q[0][i] = (obs_ln_lum[i] * Q_Z0_SCALE) as u16;
            h.prev_z_q[1][i] = (obs_aces_std[i] * Q_Z1_SCALE).min(65_535.0) as u16;
            h.prev_z_q[2][i] = (albedo[i] * Q_Z2_SCALE) as u16;
            h.prev_z_q[3][i] = (depth[i] * Q_Z3_SCALE) as u16;
            h.prev_z_q[4][i] = (edge[i] * Q_Z4_SCALE).min(65_535.0) as u16;
            h.prev_z_q[5][i] = (geom_std[i] * Q_Z5_SCALE) as u16;
            h.prev_surprise_q[i] = (sigma_geom[i] * Q_SUR_SCALE).min(65_535.0) as u16;
        }
        h.prev_pred_lum = prev_lum;
        h.light_gain_q.fill(Q_GAIN_ONE);

        accum_sum4(&mut score_sum4, sc_arr);
        accum_sum4(&mut surprise_sum4, &sigma_geom);
        max_score = max_score.max(max64(sc_arr));
        let u_max = max64(&sigma_geom);
        max_surprise = max_surprise.max(u_max);

        if TRACK_EVENTS
            && track_k > 0
            && (top_k_scratch.len() < track_k || u_max > min_top_val)
        {
            let base = blk_idx * STRIP;
            for i in 0..STRIP {
                RayJepaTileScheduler::push_top_k(
                    top_k_scratch,
                    track_k,
                    &mut min_top_idx,
                    &mut min_top_val,
                    sigma_geom[i],
                    base + i,
                );
            }
        }
    }

    let mut next_pred_sum = [
        hsum4(pred_sum4[0]),
        hsum4(pred_sum4[1]),
        hsum4(pred_sum4[2]),
        hsum4(pred_sum4[3]),
        hsum4(pred_sum4[4]),
        hsum4(pred_sum4[5]),
    ];
    let mut score_sum = hsum4(score_sum4);
    let mut surprise_sum = hsum4(surprise_sum4);

    for t in full_n..n {
        let g = &tiles[t];
        let h = &mut history[t / STRIP];
        let lane = t % STRIP;
        let (albedo, normal_var, depth_var, edge, prev_lum, prev_aces_var, depth) =
            g.sanitized_parts();
        let obs_ln_lum = ln_1p_nonneg_fast(prev_lum);
        let obs_aces_std = sqrt_nonneg_fast(prev_aces_var);
        let geom_std = sqrt_nonneg_fast(normal_var + depth_var);

        let gflag = g.disocclusion_flag;
        let g_disocc = (gflag & GBUF_FLAG_DISOCCLUDED) != 0;
        let is_spec = (gflag & GBUF_FLAG_SPECULAR) != 0;
        let is_flat_geom = (gflag & GBUF_FLAG_FLAT_EMITTER) != 0;
        let prev_clamped = (gflag & GBUF_FLAG_PREV_CLAMPED) != 0;

        let mut flags = pulse_flag;
        if g_disocc {
            flags |= BLIND_SPOT_DISOCCLUSION;
            disoccluded_count += 1;
        }
        if prev_clamped {
            flags |= BLIND_SPOT_CLAMPED;
            clamped_count += 1;
        }
        if flags != 0 {
            blind_spot_count += 1;
        }

        let sigma_geom = if is_flat_geom {
            0.005
        } else {
            let edge_term = 0.25 * sqrt_nonneg_fast(normal_var)
                + 0.35 * sqrt_nonneg_fast(depth_var)
                + 0.12 * edge;
            let spec_term = if is_spec { 0.14 } else { 0.0 };
            let base_diffuse = 0.10 * (0.4 + 0.6 * albedo.min(1.0));
            (base_diffuse + edge_term + spec_term).max(0.01)
        };

        next_pred_sum[0] += obs_ln_lum;
        next_pred_sum[1] += obs_aces_std;
        next_pred_sum[2] += albedo;
        next_pred_sum[3] += depth;
        next_pred_sum[4] += edge;
        next_pred_sum[5] += geom_std;

        h.prev_z_q[0][lane] = (obs_ln_lum * Q_Z0_SCALE).min(65_535.0) as u16;
        h.prev_z_q[1][lane] = (obs_aces_std * Q_Z1_SCALE).min(65_535.0) as u16;
        h.prev_z_q[2][lane] = (albedo * Q_Z2_SCALE).min(65_535.0) as u16;
        h.prev_z_q[3][lane] = (depth * Q_Z3_SCALE).min(65_535.0) as u16;
        h.prev_z_q[4][lane] = (edge * Q_Z4_SCALE).min(65_535.0) as u16;
        h.prev_z_q[5][lane] = (geom_std * Q_Z5_SCALE).min(65_535.0) as u16;
        h.prev_pred_lum[lane] = prev_lum;
        h.prev_surprise_q[lane] = (sigma_geom.max(0.0) * Q_SUR_SCALE).min(65_535.0) as u16;
        h.light_gain_q[lane] = Q_GAIN_ONE;
        h.prev_blind_spot[lane] = (flags as u8) | pulse_flag_u8;
        bs_buf[t] = flags as u8;

        let mut priority = sigma_geom * 1.015;
        if is_flat_geom {
            priority *= 0.05;
        } else {
            if prev_clamped {
                priority += 0.02;
            }
            if g_disocc {
                priority = (priority + 0.025) * 1.15;
            }
            if is_spec {
                priority *= 1.10;
            }
        }
        let score = if is_flat_geom {
            0.0
        } else {
            sanitize_finite(priority, 1.0e-4, 1.0e3, 1.0e-4)
        };
        scores[t] = score;
        score_sum += score;
        max_score = max_score.max(score);

        let surprise_clean = sanitize_finite(sigma_geom, 0.0, 65_535.0, 0.0);
        surprise_sum += surprise_clean;
        max_surprise = max_surprise.max(surprise_clean);
        sq16_buf[t] = round_to_u32(surprise_clean * 65_536.0, u32::MAX);

        if TRACK_EVENTS && track_k > 0 {
            RayJepaTileScheduler::push_top_k(
                top_k_scratch,
                track_k,
                &mut min_top_idx,
                &mut min_top_val,
                surprise_clean,
                t,
            );
        }
    }

    Pass1Stats {
        obs_sum: next_pred_sum,
        next_pred_sum,
        score_sum,
        max_score,
        surprise_sum,
        max_surprise,
        blind_spot_count,
        disoccluded_count,
        energy_drift_count: 0,
        firefly_count: 0,
        clamped_count,
    }
}

impl RayJepaTileScheduler {
    pub fn new(num_tiles: usize, max_spp: u32) -> Self {
        let blocks = num_tiles.div_ceil(STRIP);
        Self {
            num_tiles,
            max_spp: clamp_max_spp(max_spp),
            has_history: false,
            uniform_gain: true,
            frame_count: 0,
            prev_dlum: 0.0,
            weights: [[0.0f32; ACTION_DIM]; LATENT_DIM],
            prev_pred_sum: [0.0f32; LATENT_DIM],
            flux_head: FluxScaleSepHead::new(),
            last_flux_receipt: None,
            history: vec![TileHistory64::default(); blocks],
            scores: vec![0.0f32; num_tiles],
            surprise_q16: vec![0u32; num_tiles],
            bs_mask: vec![0u8; num_tiles],
            spp_scratch: vec![1u16; num_tiles],
            order: Vec::with_capacity(num_tiles),
            top_k_scratch: Vec::new(),
        }
    }

    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.num_tiles
    }

    #[inline]
    pub fn max_spp(&self) -> u32 {
        self.max_spp
    }

    #[inline]
    pub fn has_history(&self) -> bool {
        self.has_history
    }

    #[inline]
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Most recent per-frame [`FluxStepReceipt`] from the live embedded [`FluxScaleSepHead`].
    #[inline]
    pub fn last_flux_receipt(&self) -> Option<FluxStepReceipt> {
        self.last_flux_receipt
    }

    /// Clear learned weights, tile history, flux head, and blind-spot flags.
    pub fn reset(&mut self) {
        self.has_history = false;
        self.uniform_gain = true;
        self.frame_count = 0;
        self.prev_dlum = 0.0;
        self.weights = [[0.0f32; ACTION_DIM]; LATENT_DIM];
        self.prev_pred_sum = [0.0f32; LATENT_DIM];
        self.flux_head.reset();
        self.last_flux_receipt = None;
        self.history.fill(TileHistory64::default());
        self.scores.fill(0.0);
    }

    /// Feed back post-render blind-spot flags (e.g. firefly/clamped/energy-drift) from a
    /// completed frame strictly as `t-1` history for the next frame's unbiased allocation.
    pub fn record_post_render_flags(&mut self, flags: &[u32]) {
        assert_eq!(flags.len(), self.num_tiles, "flags len mismatch");
        for (t, &f) in flags.iter().enumerate() {
            self.history[t / STRIP].prev_blind_spot[t % STRIP] = (f & 0xFF) as u8;
        }
    }

    /// Safely serialize `budgets` into little-endian WGSL storage-buffer bytes (`zero unsafe`).
    pub fn encode_budgets_le_bytes(budgets: &[TileBudgetOut], out: &mut Vec<u8>) {
        out.clear();
        out.reserve(budgets.len().saturating_mul(size_of::<TileBudgetOut>()));
        const CHUNK: usize = 64;
        let mut block = [0u8; CHUNK * 16];
        let mut chunks = budgets.chunks_exact(CHUNK);
        for chunk in &mut chunks {
            for (dst, b) in block.chunks_exact_mut(16).zip(chunk.iter()) {
                dst.copy_from_slice(&b.to_le_bytes());
            }
            out.extend_from_slice(&block);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let n_bytes = rem.len() * 16;
            for (dst, b) in block[..n_bytes].chunks_exact_mut(16).zip(rem.iter()) {
                dst.copy_from_slice(&b.to_le_bytes());
            }
            out.extend_from_slice(&block[..n_bytes]);
        }
    }

    /// Schedule one frame without emitting [`SurpriseEvent`]s (zero heap allocation).
    pub fn schedule(
        &mut self,
        epoch: u64,
        tiles: &[TileGbufferSummary],
        action: FrameAction,
        avg_spp_target: f32,
        out_budgets: &mut [TileBudgetOut],
    ) -> ScheduleReport {
        self.schedule_inner::<false>(epoch, tiles, action, avg_spp_target, out_budgets, 0, None)
    }

    /// Schedule one frame and emit up to `top_k` highest-surprise [`SurpriseEvent`]s with
    /// `domain == JepaDomain::RayHouse as u16` and `verifier_flags == VERIFY_RAY_ENERGY_CONSERVED`.
    pub fn schedule_with_events(
        &mut self,
        epoch: u64,
        tiles: &[TileGbufferSummary],
        action: FrameAction,
        avg_spp_target: f32,
        out_budgets: &mut [TileBudgetOut],
        top_k: usize,
        out_events: &mut Vec<SurpriseEvent>,
    ) -> ScheduleReport {
        self.schedule_inner::<true>(
            epoch,
            tiles,
            action,
            avg_spp_target,
            out_budgets,
            top_k,
            Some(out_events),
        )
    }

    #[inline(always)]
    fn push_top_k(
        scratch: &mut Vec<(f32, usize)>,
        track_k: usize,
        min_top_idx: &mut usize,
        min_top_val: &mut f32,
        surprise_clean: f32,
        t: usize,
    ) {
        if scratch.len() < track_k {
            let idx = scratch.len();
            scratch.push((surprise_clean, t));
            if surprise_clean < *min_top_val || idx == 0 {
                *min_top_val = surprise_clean;
                *min_top_idx = idx;
            }
        } else if surprise_clean > *min_top_val {
            scratch[*min_top_idx] = (surprise_clean, t);
            let mut mv = scratch[0].0;
            let mut mi = 0usize;
            for (i, &(val, _)) in scratch.iter().enumerate().skip(1) {
                if val < mv {
                    mv = val;
                    mi = i;
                }
            }
            *min_top_val = mv;
            *min_top_idx = mi;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_inner<const TRACK_EVENTS: bool>(
        &mut self,
        epoch: u64,
        tiles: &[TileGbufferSummary],
        action: FrameAction,
        avg_spp_target: f32,
        out_budgets: &mut [TileBudgetOut],
        top_k: usize,
        mut out_events: Option<&mut Vec<SurpriseEvent>>,
    ) -> ScheduleReport {
        let n = self.num_tiles;
        assert_eq!(tiles.len(), n, "tiles len mismatch");
        assert_eq!(out_budgets.len(), n, "out_budgets len mismatch");

        let (u, dlum, pulse_kind) = action.to_vec();
        let eff_avg = effective_avg_spp(avg_spp_target, self.max_spp, pulse_kind);
        let target_rays = target_ray_budget(n, avg_spp_target, self.max_spp, pulse_kind);

        if n == 0 {
            if let Some(ev) = out_events.as_deref_mut() {
                ev.clear();
            }
            return ScheduleReport {
                epoch,
                effective_avg_spp: eff_avg,
                pulse_kind,
                ..ScheduleReport::default()
            };
        }

        // Hoist `W * u` once per frame (42 FMAs instead of 42 * N).
        let mut shared_delta = [0.0f32; LATENT_DIM];
        for j in 0..LATENT_DIM {
            let mut acc = 0.0f32;
            for k in 0..ACTION_DIM {
                acc += self.weights[j][k] * u[k];
            }
            shared_delta[j] = acc;
        }
        let zero_d0 = abs_f32(shared_delta[0]) <= 1.0e-7;

        let pulse_flag = pulse_kind.blind_spot_flag();
        let pulse_active = pulse_kind.is_active();
        let is_surge = pulse_kind == LightPulseKind::Surge;
        let is_decay = pulse_kind == LightPulseKind::Decay;
        let update_gain = self.has_history && abs_f32(self.prev_dlum) > 0.02;
        if update_gain {
            self.uniform_gain = false;
        }
        let uniform_gain = self.uniform_gain;
        let inv_prev_dlum = if update_gain {
            1.0 / self.prev_dlum
        } else {
            0.0
        };

        let track_k = if TRACK_EVENTS { top_k.min(n) } else { 0 };
        if TRACK_EVENTS {
            self.top_k_scratch.clear();
            if track_k > 0 && self.top_k_scratch.capacity() < track_k {
                self.top_k_scratch
                    .reserve(track_k - self.top_k_scratch.capacity());
            }
        }

        let history = &mut self.history;
        let scores = &mut self.scores[..n];
        let sq16_buf = &mut self.surprise_q16[..n];
        let bs_buf = &mut self.bs_mask[..n];

        let Pass1Stats {
            obs_sum,
            next_pred_sum,
            score_sum,
            max_score,
            surprise_sum,
            max_surprise,
            blind_spot_count,
            disoccluded_count,
            energy_drift_count,
            firefly_count,
            clamped_count,
        } = if self.has_history {
            run_warm_pass1::<TRACK_EVENTS>(
                tiles,
                history,
                scores,
                sq16_buf,
                bs_buf,
                shared_delta,
                zero_d0,
                pulse_flag,
                pulse_active,
                uniform_gain,
                update_gain,
                inv_prev_dlum,
                track_k,
                &mut self.top_k_scratch,
            )
        } else {
            run_cold_pass1::<TRACK_EVENTS>(
                tiles,
                history,
                scores,
                sq16_buf,
                bs_buf,
                pulse_flag,
                track_k,
                &mut self.top_k_scratch,
            )
        };

        let surge_count = if is_surge { n as u32 } else { 0 };
        let decay_count = if is_decay { n as u32 } else { 0 };

        // Factored online normalized-LMS weight update from sufficient statistics.
        let inv_n = 1.0 / (n as f32);
        let frame_mean_src = if self.has_history {
            &obs_sum
        } else {
            &next_pred_sum
        };
        let frame_mean_z = [
            frame_mean_src[0] * inv_n,
            frame_mean_src[1] * inv_n,
            frame_mean_src[2] * inv_n,
            frame_mean_src[3] * inv_n,
            frame_mean_src[4] * inv_n,
            frame_mean_src[5] * inv_n,
        ];
        self.last_flux_receipt = Some(self.flux_head.predict_and_update(frame_mean_z, action));

        if self.has_history {
            let mut norm_sq = 0.25f32;
            for &xk in &u {
                norm_sq += xk * xk;
            }
            let lr = 0.18 / (n as f32 * norm_sq);
            let max_err = 3.0 * (n as f32);
            const DECAY: f32 = 0.98;
            for j in 0..LATENT_DIM {
                let ej = (obs_sum[j] - self.prev_pred_sum[j]).clamp(-max_err, max_err);
                for k in 0..ACTION_DIM {
                    let w = self.weights[j][k] * DECAY + lr * ej * u[k];
                    self.weights[j][k] = sanitize_finite(w, -2.5, 2.5, 0.0);
                }
            }
        }
        self.prev_pred_sum = next_pred_sum;

        // Pass 2 + Pass 3: 4-lane Newton water-filling + packed-u64 histogram rounding polish.
        let max_spp = clamp_max_spp(self.max_spp);
        let spp_buf = &mut self.spp_scratch[..n];
        let total_rays = water_fill_and_polish(
            n,
            max_spp,
            target_rays,
            score_sum,
            max_score,
            scores,
            spp_buf,
            &mut self.order,
        );

        // Final Pass: single write-only sequential emit to `out_budgets` (zero prior reads!).
        emit_budgets(out_budgets, spp_buf, sq16_buf, bs_buf);

        // Emit top-K `sex_soma_abi::SurpriseEvent`s sorted descending by surprise.
        let mut emitted_events = 0usize;
        if TRACK_EVENTS {
            if let Some(events) = out_events.as_deref_mut() {
                events.clear();
                if track_k > 0 {
                    self.top_k_scratch.sort_unstable_by(|a, b| {
                        b.0.to_bits()
                            .cmp(&a.0.to_bits())
                            .then_with(|| a.1.cmp(&b.1))
                    });
                    events.reserve(self.top_k_scratch.len());
                    for &(s, t) in &self.top_k_scratch {
                        let out = out_budgets[t];
                        let conf = (1.0 / (1.0 + s)).clamp(0.0, 1.0);
                        let conf_q16 = round_to_u32(conf * 65_535.0, u16::MAX as u32) as u16;
                        let blk = &history[t / STRIP];
                        let lane = t % STRIP;
                        let z = [
                            (blk.prev_z_q[0][lane] as f32) * Q_Z0_INV,
                            (blk.prev_z_q[1][lane] as f32) * Q_Z1_INV,
                            (blk.prev_z_q[2][lane] as f32) * Q_Z2_INV,
                            (blk.prev_z_q[3][lane] as f32) * Q_Z3_INV,
                            (blk.prev_z_q[4][lane] as f32) * Q_Z4_INV,
                            (blk.prev_z_q[5][lane] as f32) * Q_Z5_INV,
                        ];
                        events.push(SurpriseEvent {
                            epoch,
                            domain: JepaDomain::RayHouse as u16,
                            tile_or_id: t.min(u16::MAX as usize) as u16,
                            surprise_q16: out.surprise_q16,
                            energy_budget: out.spp,
                            confidence_q16: conf_q16,
                            verifier_flags: VERIFY_RAY_ENERGY_CONSERVED,
                            hyp_fp16: 0,
                            pad: 0,
                            reserved: out.blind_spot_mask.to_le_bytes(),
                            latent_hash: hash_latent6(&z),
                            telepathy: [0u8; 16],
                            tail_reserved: [0u8; 8],
                        });
                    }
                    emitted_events = events.len();
                }
            }
        }

        self.has_history = true;
        self.prev_dlum = dlum;
        self.frame_count = self.frame_count.saturating_add(1);

        ScheduleReport {
            epoch,
            num_tiles: n,
            total_rays: total_rays as u64,
            target_rays,
            effective_avg_spp: eff_avg,
            pulse_kind,
            blind_spot_count,
            disoccluded_count,
            energy_drift_count,
            firefly_count,
            clamped_count,
            surge_count,
            decay_count,
            max_surprise,
            mean_surprise: surprise_sum / (n as f32),
            emitted_events,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_spp_above_u16_max_clamps_consistently_and_conserves_rays() {
        const OVERSIZED_MAX_SPP: u32 = (u16::MAX as u32) + 50_000;
        const NUM_TILES: usize = 32;

        // Constructor and free helpers must all agree on [1, MAX_SUPPORTED_SPP].
        assert_eq!(clamp_max_spp(0), 1);
        assert_eq!(clamp_max_spp(OVERSIZED_MAX_SPP), MAX_SUPPORTED_SPP);
        assert_eq!(clamp_max_spp(u32::MAX), MAX_SUPPORTED_SPP);

        let mut sched = RayJepaTileScheduler::new(NUM_TILES, OVERSIZED_MAX_SPP);
        assert_eq!(sched.max_spp(), MAX_SUPPORTED_SPP);
        assert_eq!(
            effective_avg_spp(80_000.0, OVERSIZED_MAX_SPP, LightPulseKind::None),
            MAX_SUPPORTED_SPP as f32
        );
        assert_eq!(
            target_ray_budget(NUM_TILES, 80_000.0, OVERSIZED_MAX_SPP, LightPulseKind::Surge),
            (NUM_TILES as u64) * (MAX_SUPPORTED_SPP as u64)
        );

        // Schedule with an avg_spp_target above u16::MAX: must NOT silently truncate
        // spp_scratch relative to target_rays or break exact ray conservation!
        let tiles = vec![
            TileGbufferSummary {
                albedo_mean: 0.6,
                normal_var: 0.05,
                depth_var: 0.02,
                edge_factor: 0.3,
                disocclusion_flag: 0,
                prev_lum_mean: 0.5,
                prev_aces_var: 0.04,
                depth_mean: 0.5,
            };
            NUM_TILES
        ];
        let mut out = vec![TileBudgetOut::default(); NUM_TILES];
        let rep = sched.schedule(0, &tiles, FrameAction::default(), 80_000.0, &mut out);

        let expected_rays = (NUM_TILES as u64) * (MAX_SUPPORTED_SPP as u64);
        assert_eq!(rep.target_rays, expected_rays);
        assert_eq!(rep.total_rays, expected_rays);
        assert_eq!(rep.effective_avg_spp, MAX_SUPPORTED_SPP as f32);
        let actual_sum: u64 = out.iter().map(|b| b.spp as u64).sum();
        assert_eq!(actual_sum, expected_rays);
        assert!(out.iter().all(|b| b.spp == MAX_SUPPORTED_SPP));
    }

    #[test]
    fn zero_tile_and_extreme_grid_inputs_stay_safe() {
        assert_eq!(target_ray_budget(0, 4.0, 32, LightPulseKind::None), 0);
        assert_eq!(
            target_ray_budget(0, f32::NAN, 0, LightPulseKind::Surge),
            0
        );
        // Saturating math prevents overflow on absurd grid dimensions.
        let extreme = target_ray_budget(usize::MAX, 4.0, 32, LightPulseKind::None);
        assert!(extreme <= i64::MAX as u64);

        let mut sched = RayJepaTileScheduler::new(0, 0);
        assert_eq!(sched.max_spp(), 1);
        let mut events = vec![SurpriseEvent::from_words([0; 8])];
        let rep = sched.schedule_with_events(
            7,
            &[],
            FrameAction::from_deltas(f32::NAN, f32::INFINITY, 0.0, 0.0, 0.0, -1.0),
            f32::INFINITY,
            &mut [],
            4,
            &mut events,
        );
        assert_eq!(rep.num_tiles, 0);
        assert_eq!(rep.total_rays, 0);
        assert_eq!(rep.emitted_events, 0);
        assert!(events.is_empty());
    }

    #[test]
    fn water_fill_halfway_rounding_respects_max_spp_2() {
        // Exact IEEE-754 half-way hazard: `0x3EFF_FFFF` (`0.49999997 < 0.5`), where
        // `0.49999997_f32 + 0.5_f32 == 1.0_f32` rounds up to `spp = 2 == max_spp` while
        // `diff > 0` requires incrementing remaining tiles. Must NEVER exceed `max_spp = 2`.
        let near_half = f32::from_bits(0x3EFF_FFFF);
        // With `extra_budget = 2` and `scores = [near_half, 0.4, 0.4, 0.4, 2.0 - near_half - 1.2]`,
        // sum = 2.0 => `alpha = 1.0`, `alpha * max_score == near_half < 0.5`, `spp[0]` rounds to 2,
        // remaining tiles round to 1 -> `total_rays = 6 < target_rays = 7` (`diff = +1 > 0`).
        let scores = [near_half, 0.4f32, 0.4, 0.4, 2.0 - near_half - 1.2];
        let score_sum: f32 = scores.iter().sum();
        let max_score = near_half;
        let mut spp = [1u16; 5];
        let mut order = Vec::new();
        let total = water_fill_and_polish(
            scores.len(),
            2,
            7, // 5 base + 2 extra
            score_sum,
            max_score,
            &scores,
            &mut spp,
            &mut order,
        );
        assert_eq!(total, 7);
        assert_eq!(spp.iter().map(|&v| v as i64).sum::<i64>(), 7);
        assert!(
            spp.iter().all(|&v| (1..=2).contains(&v)),
            "spp exceeded max_spp=2: {spp:?}"
        );
    }
}
