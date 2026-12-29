// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Ray-JEPA per-tile latent temporal predictor, mandatory energy-conservation blind-spot
//! verifier, unbiased adaptive SPP allocator (`1..=32`), and `sex-soma-abi` compatible telemetry.

use crate::integrator::PathSample;
use crate::math::Vec3;
use crate::scene::FrameState;

pub const LATENT_DIM: usize = 12;
pub const ACTION_DIM: usize = 12;

/// Matches `crates/sex-soma-abi::JepaDomain::RayHouse` (retained verbatim for 6-way ABI parity).
pub const JEPA_DOMAIN_RAY_HOUSE: u16 = 6;
/// Matches `crates/sex-soma-abi::VERIFY_RAY_ENERGY_CONSERVED` (`1 << 3`, retained for 6-way ABI parity).
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 3;

const _: () = assert!(JEPA_DOMAIN_RAY_HOUSE == crate::abi::JepaDomain::RayHouse as u16);
const _: () = assert!(VERIFY_RAY_ENERGY_CONSERVED == crate::abi::VERIFY_RAY_ENERGY_CONSERVED);

pub use crate::abi::{
    LightPulseKind, BLIND_SPOT_CLAMPED, BLIND_SPOT_DISOCCLUSION, BLIND_SPOT_ENERGY_DRIFT,
    BLIND_SPOT_FIREFLY, BLIND_SPOT_LIGHT_PULSE, BLIND_SPOT_LIGHT_PULSE_DECAY,
    BLIND_SPOT_LIGHT_PULSE_SURGE,
};

/// Perceptual ACES+sRGB scalar channel mapping shared by Neyman variance allocation.
#[inline]
fn aces_srgb_channel(x: f32) -> f32 {
    const EXP: f32 = 0.85;
    let v = x.max(0.0) * EXP;
    let mapped = ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0);
    if mapped <= 0.003_130_8 {
        12.92 * mapped
    } else {
        1.055 * mapped.powf(1.0 / 2.4) - 0.055
    }
}

/// Perceptual ACES+sRGB RGB vector in `[0, 1]^3` for exact RGB Neyman variance targeting.
#[inline]
pub fn perceptual_rgb(rgb: Vec3) -> Vec3 {
    Vec3::new(
        aces_srgb_channel(rgb.x),
        aces_srgb_channel(rgb.y),
        aces_srgb_channel(rgb.z),
    )
}

/// Perceptual ACES+sRGB scalar luminance proxy so flat HDR emitters stop stealing 32 SPP
/// from visible midtone/shadow noise.
#[inline]
pub fn perceptual_lum(rgb: Vec3) -> f32 {
    aces_srgb_channel(rgb.luminance())
}

/// Compact per-tile latent summary (`12` floats).
#[derive(Clone, Copy, Debug, Default)]
pub struct TileLatent {
    pub v: [f32; LATENT_DIM],
}

impl TileLatent {
    /// Extract a compact latent descriptor from a tile's pixel samples.
    ///
    /// Feature layout:
    /// - `0..3`: `ln(1 + mean_rgb)` (log-compressed so light pulses remain numerically stable)
    /// - `3`:    perceptual ACES+sRGB RGB RMS std dev (Neyman target matching sRGB PSNR!)
    /// - `4..7`: averaged primary hit normal `(nx, ny, nz)`
    /// - `7`:    mean primary albedo luminance
    /// - `8`:    mean normalized depth `[0, 1]`
    /// - `9`:    specular/dielectric pixel fraction (`[0, 1]`)
    /// - `10`:   mean roughness (`[0, 1]`)
    /// - `11`:   log tail ratio `ln(1 + max_lum / (mean_lum + 0.05))` (firefly indicator)
    pub fn from_samples(samples: &[PathSample]) -> Self {
        let n = samples.len().max(1) as f32;
        let mut sum_rgb = Vec3::ZERO;
        let mut sum_lum = 0.0f32;
        let mut sum_prgb = Vec3::ZERO;
        let mut sum_prgb_sq = Vec3::ZERO;
        let mut max_lum = 0.0f32;
        let mut sum_n = Vec3::ZERO;
        let mut sum_alb = 0.0f32;
        let mut sum_depth = 0.0f32;
        let mut spec_cnt = 0.0f32;
        let mut sum_rough = 0.0f32;

        for s in samples {
            sum_rgb += s.radiance;
            let lum = s.radiance.luminance().max(0.0);
            let prgb = perceptual_rgb(s.radiance);
            sum_lum += lum;
            sum_prgb += prgb;
            sum_prgb_sq += prgb.hadamard(prgb);
            if lum > max_lum {
                max_lum = lum;
            }
            sum_n += s.normal;
            sum_alb += s.albedo.luminance();
            sum_depth += s.depth;
            if s.is_specular {
                spec_cnt += 1.0;
            }
            sum_rough += s.roughness;
        }

        let mean_rgb = sum_rgb / n;
        let mean_lum = sum_lum / n;
        let mean_prgb = sum_prgb / n;
        let var_r = (sum_prgb_sq.x / n - mean_prgb.x * mean_prgb.x).max(0.0);
        let var_g = (sum_prgb_sq.y / n - mean_prgb.y * mean_prgb.y).max(0.0);
        let var_b = (sum_prgb_sq.z / n - mean_prgb.z * mean_prgb.z).max(0.0);
        let std_prgb = ((var_r + var_g + var_b) / 3.0).sqrt();
        let mean_n = (sum_n / n).normalize();

        Self {
            v: [
                mean_rgb.x.max(0.0).ln_1p(),
                mean_rgb.y.max(0.0).ln_1p(),
                mean_rgb.z.max(0.0).ln_1p(),
                std_prgb,
                mean_n.x,
                mean_n.y,
                mean_n.z,
                (sum_alb / n).clamp(0.0, 1.5),
                (sum_depth / n).clamp(0.0, 1.0),
                spec_cnt / n,
                (sum_rough / n).clamp(0.0, 1.0),
                (max_lum / (mean_lum + 0.05)).ln_1p(),
            ],
        }
    }

    #[inline]
    pub fn mean_linear_lum(&self) -> f32 {
        let r = self.v[0].exp_m1().max(0.0);
        let g = self.v[1].exp_m1().max(0.0);
        let b = self.v[2].exp_m1().max(0.0);
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    #[inline]
    pub fn std_percep_lum(&self) -> f32 {
        self.v[3].max(0.0)
    }

    #[inline]
    pub fn normal(&self) -> Vec3 {
        Vec3::new(self.v[4], self.v[5], self.v[6])
    }

    #[inline]
    pub fn depth(&self) -> f32 {
        self.v[8]
    }

    #[inline]
    pub fn specular_frac(&self) -> f32 {
        self.v[9]
    }

    #[inline]
    pub fn roughness(&self) -> f32 {
        self.v[10]
    }

    /// Weighted L2 latent distance (emphasizing RGB shift, variance, normal, depth, speculars).
    #[inline]
    pub fn surprise_l2(&self, other: &Self) -> f32 {
        const WEIGHTS: [f32; LATENT_DIM] = [
            1.4, 1.4, 1.4, // log mean RGB
            1.3,           // perceptual RGB std dev
            1.2, 1.2, 1.2, // normal
            0.7,           // albedo lum
            2.2,           // depth jump (disocclusion)
            1.6,           // specular fraction
            0.8,           // roughness
            1.0,           // firefly tail ratio
        ];
        let mut acc = 0.0f32;
        for i in 0..LATENT_DIM {
            let d = self.v[i] - other.v[i];
            acc += WEIGHTS[i] * d * d;
        }
        acc.sqrt()
    }

    /// Geometry-only latent distance (normal, albedo, depth, specular, roughness).
    /// Completely independent of current-frame Monte Carlo radiance noise!
    #[inline]
    pub fn geometry_surprise_l2(&self, other: &Self) -> f32 {
        const WEIGHTS: [f32; 8] = [
            1.2, 1.2, 1.2, // normal
            0.7,           // albedo lum
            2.2,           // depth jump (disocclusion)
            1.6,           // specular fraction
            0.8,           // roughness
            0.0,           // unused
        ];
        let mut acc = 0.0f32;
        for i in 0..7 {
            let d = self.v[4 + i] - other.v[4 + i];
            acc += WEIGHTS[i] * d * d;
        }
        acc.sqrt()
    }

    /// Fast deterministic 64-bit hash for `SurpriseEvent::latent_hash`.
    pub fn hash64(&self) -> [u8; 8] {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for &val in &self.v {
            let bits = (val * 4096.0).round() as i32;
            h ^= bits as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h.to_le_bytes()
    }
}

/// Purely geometric / material primary-hit G-buffer summary of a tile.
/// Contains ZERO Monte Carlo path radiance fields so conditioning SPP on it introduces
/// zero optional-stopping radiance bias.
#[derive(Clone, Copy, Debug, Default)]
pub struct GbufferStats {
    pub normal: Vec3,
    pub depth: f32,
    pub albedo_lum: f32,
    pub roughness: f32,
    pub specular_frac: f32,
    pub light_frac: f32,
    pub normal_std: f32,
    pub depth_std: f32,
    pub albedo_std: f32,
}

impl GbufferStats {
    pub fn from_samples(samples: &[PathSample]) -> Self {
        let n = samples.len().max(1) as f32;
        let mut sum_n = Vec3::ZERO;
        let mut sum_n_sq = Vec3::ZERO;
        let mut sum_d = 0.0f32;
        let mut sum_d_sq = 0.0f32;
        let mut sum_a = 0.0f32;
        let mut sum_a_sq = 0.0f32;
        let mut sum_r = 0.0f32;
        let mut spec_cnt = 0.0f32;
        let mut light_cnt = 0.0f32;

        for s in samples {
            sum_n += s.normal;
            sum_n_sq += s.normal.hadamard(s.normal);
            sum_d += s.depth;
            sum_d_sq += s.depth * s.depth;
            let a = s.albedo.luminance();
            sum_a += a;
            sum_a_sq += a * a;
            sum_r += s.roughness;
            if s.is_specular {
                spec_cnt += 1.0;
            }
            if s.is_light {
                light_cnt += 1.0;
            }
        }

        let mean_n = sum_n / n;
        let var_n = ((sum_n_sq.x / n - mean_n.x * mean_n.x)
            + (sum_n_sq.y / n - mean_n.y * mean_n.y)
            + (sum_n_sq.z / n - mean_n.z * mean_n.z))
            .max(0.0);
        let mean_d = sum_d / n;
        let var_d = (sum_d_sq / n - mean_d * mean_d).max(0.0);
        let mean_a = sum_a / n;
        let var_a = (sum_a_sq / n - mean_a * mean_a).max(0.0);

        Self {
            normal: mean_n.normalize(),
            depth: mean_d.clamp(0.0, 1.0),
            albedo_lum: mean_a.clamp(0.0, 1.5),
            roughness: (sum_r / n).clamp(0.0, 1.0),
            specular_frac: spec_cnt / n,
            light_frac: light_cnt / n,
            normal_std: var_n.sqrt(),
            depth_std: var_d.sqrt(),
            albedo_std: var_a.sqrt(),
        }
    }

    /// Geometry-only variance proxy used on cold start (Frame 0) and newly disoccluded tiles.
    #[inline]
    pub fn geometric_variance_proxy(&self) -> f32 {
        if self.light_frac > 0.99 {
            return 0.005;
        }
        let non_light = 1.0 - self.light_frac;
        let edge_term = 0.25 * self.normal_std + 0.35 * self.depth_std + 0.10 * self.albedo_std;
        let spec_term = 0.18 * self.specular_frac * (1.0 - 0.5 * self.roughness);
        // Diffuse surfaces in a Cornell box still receive indirect bounce variance (~0.10 baseline).
        let base_diffuse = 0.10 * non_light * (0.4 + 0.6 * self.albedo_lum.min(1.0));
        (base_diffuse + edge_term + spec_term).max(0.01)
    }
}

/// Raw blind-spot & perceptual variance stats collected from a tile's samples.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeStats {
    pub mean_lum: f32,
    pub max_lum: f32,
    pub raw_max_lum: f32,
    pub std_percep_lum: f32,
    pub clamped_count: u32,
    pub light_frac: f32,
}

impl ProbeStats {
    pub fn from_samples(samples: &[PathSample]) -> Self {
        let n = samples.len().max(1) as f32;
        let mut sum = 0.0f32;
        let mut sum_prgb = Vec3::ZERO;
        let mut sum_prgb_sq = Vec3::ZERO;
        let mut max_lum = 0.0f32;
        let mut raw_max = 0.0f32;
        let mut clamped_count = 0u32;
        let mut light_cnt = 0u32;
        for s in samples {
            let l = s.radiance.luminance().max(0.0);
            let p = perceptual_rgb(s.radiance);
            sum += l;
            sum_prgb += p;
            sum_prgb_sq += p.hadamard(p);
            if l > max_lum {
                max_lum = l;
            }
            if s.raw_luminance > raw_max {
                raw_max = s.raw_luminance;
            }
            if s.clamped {
                clamped_count += 1;
            }
            if s.is_light {
                light_cnt += 1;
            }
        }
        let mean_lum = sum / n;
        let mean_p = sum_prgb / n;
        let vr = (sum_prgb_sq.x / n - mean_p.x * mean_p.x).max(0.0);
        let vg = (sum_prgb_sq.y / n - mean_p.y * mean_p.y).max(0.0);
        let vb = (sum_prgb_sq.z / n - mean_p.z * mean_p.z).max(0.0);
        Self {
            mean_lum,
            max_lum,
            raw_max_lum: raw_max,
            std_percep_lum: ((vr + vg + vb) / 3.0).sqrt(),
            clamped_count,
            light_frac: light_cnt as f32 / n,
        }
    }
}

/// Outcome of the mandatory luminance energy-conservation blind-spot check.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlindSpotCheck {
    pub flags: u32,
    pub energy_ratio_err: f32,
    pub firefly_score: f32,
    pub depth_jump: f32,
    pub normal_jump: f32,
}

impl BlindSpotCheck {
    #[inline]
    pub fn triggered(&self) -> bool {
        self.flags != 0
    }
}

/// `SurpriseEvent`-compatible JSON telemetry entry mirroring `crates/sex-soma-abi::SurpriseEvent`.
#[derive(Clone, Debug)]
pub struct SurpriseEventTelemetry {
    pub epoch: u64,
    pub domain: u16,
    pub tile_or_id: u16,
    pub surprise_q16: u32,
    pub energy_budget: u32,
    pub confidence_q16: u16,
    pub verifier_flags: u16,
    pub blind_spot_mask: u32,
    pub latent_hash_hex: String,
}

/// Residual linear temporal predictor `P(z_{t-1}, delta_cam, delta_light) -> z_hat_t`
/// with online normalized-LMS updates and per-tile light-sensitivity state.
pub struct RayJepaPredictor {
    pub num_tiles: usize,
    /// Shared linear map `W[j][k]` predicting residual `z_t - z_{t-1}` from `action[k]`.
    weights: [[f32; ACTION_DIM]; LATENT_DIM],
    /// Previous clean (post-allocation) tile latents.
    prev_latents: Vec<TileLatent>,
    /// Per-tile smoothed surprise EMA from completed previous frames.
    prev_surprise: Vec<f32>,
    /// Previous frame post-render blind-spot flags (safe `t-1` input for unbiased allocation).
    prev_blind_spot: Vec<u32>,
    /// Per-tile RGB light-gain sensitivity scalar (initialized 1.0, learned online).
    tile_light_gain: Vec<f32>,
    prev_cam_pos: Option<Vec3>,
    prev_cam_yaw: f32,
    prev_light_pos: Vec3,
    prev_light_emission: Vec3,
}

impl RayJepaPredictor {
    pub fn new(num_tiles: usize) -> Self {
        Self {
            num_tiles,
            weights: [[0.0f32; ACTION_DIM]; LATENT_DIM],
            prev_latents: vec![TileLatent::default(); num_tiles],
            prev_surprise: vec![0.0f32; num_tiles],
            prev_blind_spot: vec![0u32; num_tiles],
            tile_light_gain: vec![1.0f32; num_tiles],
            prev_cam_pos: None,
            prev_cam_yaw: 0.0,
            prev_light_pos: Vec3::ZERO,
            prev_light_emission: Vec3::ONE,
        }
    }

    pub fn has_history(&self) -> bool {
        self.prev_cam_pos.is_some()
    }

    /// Build the 12D normalized action/context delta vector `u_t` and classify light pulse phase.
    pub fn build_action(&self, frame: &FrameState) -> ([f32; ACTION_DIM], f32, LightPulseKind) {
        let Some(prev_cam) = self.prev_cam_pos else {
            return ([0.0; ACTION_DIM], 0.0, LightPulseKind::None);
        };
        let dcam = frame.camera.pos - prev_cam;
        let dyaw = frame.camera.yaw - self.prev_cam_yaw;
        let dl = frame.light.center - self.prev_light_pos;
        let dr = ((frame.light.emission.x + 0.1) / (self.prev_light_emission.x + 0.1)).ln();
        let dg = ((frame.light.emission.y + 0.1) / (self.prev_light_emission.y + 0.1)).ln();
        let db = ((frame.light.emission.z + 0.1) / (self.prev_light_emission.z + 0.1)).ln();
        let alum_cur = frame.light.emission.luminance().max(0.1);
        let alum_prev = self.prev_light_emission.luminance().max(0.1);
        let dlum = (alum_cur / alum_prev).ln();
        let pulse_mag = (dr * dr + dg * dg + db * db).sqrt();
        // Distinguish rising chromatic/intensity surge (Frame 8) from recovery decay (Frame 9).
        let pulse_kind = if pulse_mag > 0.65 || dlum.abs() > 0.40 {
            if dlum >= 0.0 {
                LightPulseKind::Surge
            } else {
                LightPulseKind::Decay
            }
        } else {
            LightPulseKind::None
        };

        let u = [
            dcam.x, dcam.y, dcam.z, dyaw * 2.0,
            dl.x, dl.y, dl.z,
            dr, dg, db, dlum,
            1.0, // bias
        ];
        (u, dlum, pulse_kind)
    }

    /// Predict `z_hat_t` for a tile using `P(z_{t-1}, du)`.
    pub fn predict_tile(&self, tile_idx: usize, action: &[f32; ACTION_DIM]) -> TileLatent {
        let prev = self.prev_latents[tile_idx];
        let mut pred = prev;
        for j in 0..LATENT_DIM {
            let mut delta = 0.0f32;
            for k in 0..ACTION_DIM {
                delta += self.weights[j][k] * action[k];
            }
            // Per-tile light-response modulation for RGB channels on strong light changes.
            if j < 3 {
                delta *= self.tile_light_gain[tile_idx].clamp(0.25, 2.5);
            }
            pred.v[j] += delta;
        }
        // Clamp physically bounded channels.
        pred.v[0] = pred.v[0].max(0.0);
        pred.v[1] = pred.v[1].max(0.0);
        pred.v[2] = pred.v[2].max(0.0);
        pred.v[3] = pred.v[3].max(0.0);
        pred.v[7] = pred.v[7].clamp(0.0, 1.5);
        pred.v[8] = pred.v[8].clamp(0.0, 1.0);
        pred.v[9] = pred.v[9].clamp(0.0, 1.0);
        pred.v[10] = pred.v[10].clamp(0.0, 1.0);
        pred.v[11] = pred.v[11].max(0.0);
        pred
    }

    /// Mandatory luminance energy-conservation blind-spot verifier for one tile (post-render
    /// telemetry & `t+1` feedback).
    pub fn verify_blind_spots(
        pred: &TileLatent,
        probe: &TileLatent,
        stats: &ProbeStats,
        has_history: bool,
        pulse_kind: LightPulseKind,
    ) -> BlindSpotCheck {
        let mut flags = 0u32;
        if stats.clamped_count > 0 {
            flags |= BLIND_SPOT_CLAMPED;
        }
        let firefly_score = stats.max_lum / (stats.mean_lum + 0.10);
        if firefly_score > 7.5 || stats.raw_max_lum > 18.0 {
            flags |= BLIND_SPOT_FIREFLY;
        }

        let mut energy_ratio_err = 0.0f32;
        let mut depth_jump = 0.0f32;
        let mut normal_jump = 0.0f32;
        if has_history {
            let pred_lum = pred.mean_linear_lum();
            let probe_lum = stats.mean_lum;
            energy_ratio_err = (probe_lum - pred_lum).abs() / (pred_lum + 0.15);
            if energy_ratio_err > 0.45 {
                flags |= BLIND_SPOT_ENERGY_DRIFT;
            }
            depth_jump = (probe.depth() - pred.depth()).abs();
            let n0 = pred.normal();
            let n1 = probe.normal();
            normal_jump = if n0.len_sq() > 0.25 && n1.len_sq() > 0.25 {
                (1.0 - n0.dot(n1)).max(0.0)
            } else {
                0.0
            };
            if depth_jump > 0.045 || normal_jump > 0.25 {
                flags |= BLIND_SPOT_DISOCCLUSION;
            }
        }
        flags |= pulse_kind.blind_spot_flag();
        BlindSpotCheck {
            flags,
            energy_ratio_err,
            firefly_score,
            depth_jump,
            normal_jump,
        }
    }

    /// Online normalized-LMS update after observing the final post-allocation clean tile latents.
    pub fn update(
        &mut self,
        frame: &FrameState,
        action: &[f32; ACTION_DIM],
        dlum: f32,
        observed: &[TileLatent],
        surprises: &[f32],
    ) {
        let zeros = vec![0u32; observed.len()];
        self.update_with_flags(frame, action, dlum, observed, surprises, &zeros);
    }

    /// Online normalized-LMS update retaining post-render blind-spot flags for unbiased `t+1`
    /// adaptive sample allocation.
    pub fn update_with_flags(
        &mut self,
        frame: &FrameState,
        action: &[f32; ACTION_DIM],
        dlum: f32,
        observed: &[TileLatent],
        surprises: &[f32],
        blind_spot_flags: &[u32],
    ) {
        if self.has_history() {
            let norm_sq: f32 = action.iter().map(|x| x * x).sum::<f32>() + 0.25;
            let lr = 0.18 / (self.num_tiles as f32 * norm_sq);
            let decay = 0.98;
            let mut grad = [[0.0f32; ACTION_DIM]; LATENT_DIM];

            for (t, obs) in observed.iter().enumerate() {
                let pred = self.predict_tile(t, action);
                for j in 0..LATENT_DIM {
                    let err = (obs.v[j] - pred.v[j]).clamp(-3.0, 3.0);
                    for k in 0..ACTION_DIM {
                        grad[j][k] += err * action[k];
                    }
                }
                if dlum.abs() > 0.02 {
                    let obs_l = obs.v[0] + obs.v[1] + obs.v[2];
                    let prev_l =
                        self.prev_latents[t].v[0] + self.prev_latents[t].v[1] + self.prev_latents[t].v[2];
                    let est_gain = ((obs_l - prev_l) / (3.0 * dlum)).clamp(0.25, 2.5);
                    self.tile_light_gain[t] = 0.7 * self.tile_light_gain[t] + 0.3 * est_gain;
                }
            }
            for j in 0..LATENT_DIM {
                for k in 0..ACTION_DIM {
                    self.weights[j][k] =
                        (self.weights[j][k] * decay + lr * grad[j][k]).clamp(-2.5, 2.5);
                }
            }
        }

        self.prev_latents.copy_from_slice(observed);
        self.prev_surprise.copy_from_slice(surprises);
        self.prev_blind_spot.copy_from_slice(blind_spot_flags);
        self.prev_cam_pos = Some(frame.camera.pos);
        self.prev_cam_yaw = frame.camera.yaw;
        self.prev_light_pos = frame.light.center;
        self.prev_light_emission = frame.light.emission;
    }

    #[inline]
    pub fn prev_latent(&self, tile_idx: usize) -> TileLatent {
        self.prev_latents[tile_idx]
    }

    #[inline]
    pub fn prev_surprise(&self, tile_idx: usize) -> f32 {
        self.prev_surprise[tile_idx]
    }

    #[inline]
    pub fn prev_blind_spot(&self, tile_idx: usize) -> u32 {
        self.prev_blind_spot[tile_idx]
    }
}

/// Per-tile decision returned by the Ray-JEPA adaptive allocator.
#[derive(Clone, Copy, Debug)]
pub struct TileDecision {
    pub spp: u32,
    pub surprise: f32,
    pub priority: f32,
    pub blind_spot: BlindSpotCheck,
    pub pred_latent: TileLatent,
}

/// Allocate discrete integer SPP in `[1, max_spp]` across all tiles using **strictly unbiased**
/// prior-only (`t-1`) variance + primary-hit G-buffer geometry (`GbufferStats`) + known light
/// pulse action metadata.
///
/// Current-frame Monte Carlo radiance (`sample_0`) is NEVER consulted during allocation,
/// eliminating optional-stopping negative energy drift while retaining 100% of traced samples
/// inside the pixel accumulator.
pub fn allocate_tile_spp(
    predictor: &RayJepaPredictor,
    action: &[f32; ACTION_DIM],
    gbuf: &[GbufferStats],
    pulse_kind: LightPulseKind,
    target_avg_spp: f32,
    max_spp: u32,
) -> Vec<TileDecision> {
    let n_tiles = gbuf.len();
    let has_history = predictor.has_history();

    let mut decisions = Vec::with_capacity(n_tiles);
    let mut scores = Vec::with_capacity(n_tiles);

    for t in 0..n_tiles {
        let g = &gbuf[t];
        let pred = if has_history {
            predictor.predict_tile(t, action)
        } else {
            let mut z = TileLatent::default();
            z.v[4] = g.normal.x;
            z.v[5] = g.normal.y;
            z.v[6] = g.normal.z;
            z.v[7] = g.albedo_lum;
            z.v[8] = g.depth;
            z.v[9] = g.specular_frac;
            z.v[10] = g.roughness;
            z
        };

        // Geometry-only disocclusion check (zero dependence on frame `t` radiance).
        let mut flags = pulse_kind.blind_spot_flag();
        let mut depth_jump = 0.0f32;
        let mut normal_jump = 0.0f32;
        let geom_surprise = if has_history {
            depth_jump = (g.depth - pred.depth()).abs();
            let n0 = pred.normal();
            normal_jump = if n0.len_sq() > 0.25 && g.normal.len_sq() > 0.25 {
                (1.0 - n0.dot(g.normal)).max(0.0)
            } else {
                0.0
            };
            if depth_jump > 0.045 || normal_jump > 0.25 {
                flags |= BLIND_SPOT_DISOCCLUSION;
            }
            let dn = g.normal - n0;
            let da = g.albedo_lum - pred.v[7];
            let ds = g.specular_frac - pred.specular_frac();
            let dr = g.roughness - pred.roughness();
            (1.2 * dn.len_sq()
                + 0.7 * da * da
                + 2.2 * depth_jump * depth_jump
                + 1.6 * ds * ds
                + 0.8 * dr * dr)
                .sqrt()
        } else {
            g.geometric_variance_proxy()
        };

        // Carry prior frame (`t-1`) blind-spot flags strictly as history — never frame `t` radiance!
        let prev_bs = if has_history {
            predictor.prev_blind_spot(t)
        } else {
            0
        };
        let surprise = if has_history {
            geom_surprise + 0.35 * predictor.prev_surprise(t)
        } else {
            geom_surprise
        };

        // Strictly unbiased Neyman sigma estimate: `t-1` clean variance + geometry-only proxy.
        let sigma_geom = g.geometric_variance_proxy();
        let sigma_eff = if has_history {
            let sigma_prior = predictor.prev_latent(t).std_percep_lum();
            if flags & BLIND_SPOT_DISOCCLUSION != 0 {
                sigma_prior.max(sigma_geom)
            } else {
                // Blend weakly with geometry only as a floor for silent 1-SPP tiles.
                sigma_prior.max(0.25 * sigma_geom)
            }
        } else {
            sigma_geom
        };

        let mut priority = sigma_eff + 0.015 * surprise.min(2.5);
        // Flat saturated emitters keep 1 SPP without peeking at current-frame radiance:
        // geometric light coverage (`g.light_frac`) OR prior-frame saturated emitter state.
        let is_flat_emitter = g.light_frac > 0.99
            || (has_history
                && predictor.prev_latent(t).mean_linear_lum() > 8.0
                && predictor.prev_latent(t).std_percep_lum() < 0.025
                && (flags & BLIND_SPOT_DISOCCLUSION == 0));
        if is_flat_emitter {
            priority *= 0.05;
        } else {
            if prev_bs & BLIND_SPOT_FIREFLY != 0 {
                priority += 0.015;
            }
            if prev_bs & BLIND_SPOT_CLAMPED != 0 {
                priority += 0.02;
            }
            if flags & BLIND_SPOT_DISOCCLUSION != 0 {
                priority = (priority + 0.025) * 1.15;
            }
            if prev_bs & BLIND_SPOT_ENERGY_DRIFT != 0 {
                priority += 0.015;
            }
            if g.specular_frac > 0.10 {
                priority *= 1.0 + 0.10 * g.specular_frac;
            }
        }

        let static_clean = is_flat_emitter
            || (has_history
                && !pulse_kind.is_active()
                && (flags & BLIND_SPOT_DISOCCLUSION == 0)
                && (prev_bs & (BLIND_SPOT_FIREFLY | BLIND_SPOT_CLAMPED | BLIND_SPOT_ENERGY_DRIFT) == 0)
                && surprise < 0.35
                && sigma_eff < 0.060
                && g.specular_frac < 0.05);
        let score = if static_clean {
            0.0
        } else {
            priority.max(1e-4)
        };

        scores.push(score);
        decisions.push(TileDecision {
            spp: 1,
            surprise,
            priority: score,
            blind_spot: BlindSpotCheck {
                flags,
                energy_ratio_err: 0.0,
                firefly_score: 0.0,
                depth_jump,
                normal_jump,
            },
            pred_latent: pred,
        });
    }

    // Unified pulse multiplier (`SURGE_BUDGET_MULT` 1.875x, `DECAY_BUDGET_MULT` 1.45x, `None` 1.0x)
    // owned solely by `crate::abi::effective_avg_spp` (zero duplicated magic constants; closes G19).
    let effective_target = crate::abi::effective_avg_spp(target_avg_spp, max_spp, pulse_kind);
    let budget_total = (effective_target * n_tiles as f32).round() as i64;
    let extra_budget = (budget_total - n_tiles as i64).max(0) as f32;
    let score_sum: f32 = scores.iter().sum();

    if extra_budget > 0.0 && score_sum > 1e-6 {
        let mut lo = 0.0f32;
        let mut hi = (max_spp as f32) * (n_tiles as f32) / score_sum.max(1e-4);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            let used: f32 = scores
                .iter()
                .map(|&s| (mid * s).min((max_spp - 1) as f32))
                .sum();
            if used < extra_budget {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let alpha = 0.5 * (lo + hi);
        let mut used_total: i64 = 0;
        for (d, &s) in decisions.iter_mut().zip(scores.iter()) {
            let extra = (alpha * s).round().clamp(0.0, (max_spp - 1) as f32) as u32;
            d.spp = (1 + extra).min(max_spp);
            used_total += d.spp as i64;
        }

        // Exact rounding polish: trim or boost highest/lowest-priority eligible tiles.
        let mut diff = budget_total - used_total;
        if diff > 0 {
            let mut order: Vec<usize> = (0..n_tiles).collect();
            order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
            for idx in order {
                if diff == 0 {
                    break;
                }
                if decisions[idx].spp < max_spp {
                    decisions[idx].spp += 1;
                    diff -= 1;
                }
            }
        } else if diff < 0 {
            let mut order: Vec<usize> = (0..n_tiles).collect();
            order.sort_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap_or(std::cmp::Ordering::Equal));
            for idx in order {
                if diff == 0 {
                    break;
                }
                if decisions[idx].spp > 1 {
                    decisions[idx].spp -= 1;
                    diff += 1;
                }
            }
        }
    }

    decisions
}

pub fn make_telemetry_event(
    epoch: u64,
    tile_idx: usize,
    decision: &TileDecision,
    observed: &TileLatent,
) -> SurpriseEventTelemetry {
    let q16 = (decision.surprise.max(0.0) * 65_536.0).round().clamp(0.0, u32::MAX as f32) as u32;
    let conf = (1.0 / (1.0 + decision.surprise.max(0.0))).clamp(0.0, 1.0);
    let conf_q16 = (conf * 65_535.0).round() as u16;
    let hash = observed.hash64();
    let mut hex = String::with_capacity(16);
    for b in hash {
        hex.push_str(&format!("{b:02x}"));
    }
    SurpriseEventTelemetry {
        epoch,
        domain: crate::abi::JepaDomain::RayHouse as u16,
        tile_or_id: tile_idx as u16,
        surprise_q16: q16,
        energy_budget: decision.spp,
        confidence_q16: conf_q16,
        verifier_flags: crate::abi::VERIFY_RAY_ENERGY_CONSERVED,
        blind_spot_mask: decision.blind_spot.flags,
        latent_hash_hex: hex,
    }
}
