// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Strict parity tests against verbatim `origin/master` baselines and matched-load `--release`
//! `min / p50 / p99` benchmarks for `sex-ray-jepa` (`1080p`, `4K`, surge/decay, cold start,
//! events, WGSL serialization, `PluckerRayQuery`, `FluxScaleSepHead`).

use std::hint::black_box;
use std::time::Instant;

use sex_ray_jepa::{
    clamp_max_spp, effective_avg_spp, target_ray_budget, FluxScaleSepHead, FluxStepReceipt,
    FrameAction, JepaDomain, LightPulseKind, PluckerRayQuery, RayJepaTileScheduler,
    ScheduleReport, SurpriseEvent, TileBudgetOut, TileGbufferSummary, ACTION_DIM,
    BLIND_SPOT_CLAMPED, BLIND_SPOT_DISOCCLUSION, BLIND_SPOT_ENERGY_DRIFT, BLIND_SPOT_FIREFLY,
    GBUF_FLAG_DISOCCLUDED, GBUF_FLAG_FLAT_EMITTER, GBUF_FLAG_PREV_CLAMPED, GBUF_FLAG_SPECULAR,
    LATENT_DIM, MAX_SUPPORTED_SPP, PULSE_DECAY, PULSE_SURGE, VERIFY_RAY_ENERGY_CONSERVED,
};

// ============================================================================
// Verbatim `origin/master` baseline (`math.rs` + `lib.rs` core algorithms)
// ============================================================================
mod baseline {
    use super::*;
    use core::f32::consts::{LN_2, LOG2_E, SQRT_2};
    use core::mem::size_of;

    pub const STRIP: usize = 64;
    const EXP_MASK: u32 = 0x7F80_0000;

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

    const FLUX_MIN_NORM: f32 = 1.0e-5;
    const FLUX_LOG_SCALE_MIN: f32 = -11.512_925;
    const FLUX_LOG_SCALE_MAX: f32 = 12.0;
    const FLUX_DIR_ALPHA: f32 = 0.35;
    const FLUX_SCALE_LR: f32 = 0.85;
    const FLUX_SCALE_EPS: f32 = 0.05;
    const FLUX_WS_MIN: f32 = 0.0;
    const FLUX_WS_MAX: f32 = 2.5;
    const FLUX_DEFAULT_DIR: [f32; LATENT_DIM] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    #[inline(always)]
    const fn abs_f32(x: f32) -> f32 {
        f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
    }

    #[inline(always)]
    const fn is_nonfinite_bits(x: f32) -> bool {
        (x.to_bits() & EXP_MASK) == EXP_MASK
    }

    #[inline(always)]
    fn sanitize_finite(x: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
        if !is_nonfinite_bits(x) {
            x.max(lo).min(hi)
        } else {
            fallback
        }
    }

    #[inline(always)]
    fn clamp_nonneg_finite_fast(x: f32, hi: f32) -> f32 {
        x.max(0.0).min(hi)
    }

    #[inline]
    fn round_to_i64(x: f32) -> i64 {
        if !x.is_finite() {
            return 0;
        }
        let clamped = x.clamp(-1.0e15, 1.0e15);
        if clamped >= 0.0 {
            (clamped + 0.5) as i64
        } else {
            (clamped - 0.5) as i64
        }
    }

    #[inline]
    fn round_to_u32(x: f32, hi: u32) -> u32 {
        if !x.is_finite() || x <= 0.0 {
            return 0;
        }
        let max_f = hi as f32;
        if x >= max_f {
            return hi;
        }
        ((x + 0.5) as u32).min(hi)
    }

    #[inline(always)]
    fn sqrt_nonneg_fast(x: f32) -> f32 {
        let xs = x.max(1.0e-30);
        let half_x = 0.5 * xs;
        let mut y = f32::from_bits(0x5F37_5A86 - (xs.to_bits() >> 1));
        y *= 1.500_879 - half_x * y * y;
        xs * y
    }

    #[inline(always)]
    fn sqrt_strip(src: &[f32; STRIP], dst: &mut [f32; STRIP]) {
        for i in 0..STRIP {
            dst[i] = sqrt_nonneg_fast(src[i]);
        }
    }

    #[inline]
    fn sqrt_f32(x: f32) -> f32 {
        if !x.is_finite() || x <= 1.0e-30 {
            return 0.0;
        }
        let xs = x;
        let half_x = 0.5 * xs;
        let mut y = f32::from_bits(0x5F37_5A86 - (xs.to_bits() >> 1));
        y *= 1.5 - half_x * y * y;
        y *= 1.5 - half_x * y * y;
        xs * y
    }

    #[inline(always)]
    fn ln_1p_nonneg_fast(x: f32) -> f32 {
        let v = 1.0 + x;
        let bits = v.to_bits();
        let e = ((bits >> 23) as i32 - 127) as f32;
        let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
        let f = m - 1.0;
        let poly = 0.999_936_8
            + f * (-0.496_788_74 + f * (0.305_399_98 + f * (-0.156_029_53 + f * 0.040_663_44)));
        e * LN_2 + f * poly
    }

    #[inline(always)]
    fn ln_1p_strip(src: &[f32; STRIP], dst: &mut [f32; STRIP]) {
        for i in 0..STRIP {
            dst[i] = ln_1p_nonneg_fast(src[i]);
        }
    }

    #[inline]
    fn ln_f32(x: f32) -> f32 {
        if !x.is_finite() || x <= 0.0 {
            return 0.0;
        }
        let mut val = x;
        let mut exp_bias = 0i32;
        if val < f32::MIN_POSITIVE {
            val *= 16_777_216.0;
            exp_bias = -24;
        }
        let bits = val.to_bits();
        let mut e = ((bits >> 23) as i32) - 127 + exp_bias;
        let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
        if m > SQRT_2 {
            m *= 0.5;
            e += 1;
        }
        let t = (m - 1.0) / (m + 1.0);
        let t2 = t * t;
        let poly =
            1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0))));
        (e as f32) * LN_2 + 2.0 * t * poly
    }

    #[inline(always)]
    fn exp_m1_nonneg_fast(x: f32) -> f32 {
        let xc = x.min(14.0);
        let k = (xc * LOG2_E + 0.5) as i32;
        let r = xc - (k as f32) * LN_2;
        let exp_r = 1.0 + r * (1.0 + r * (0.5 + r * ((1.0 / 6.0) + r * (1.0 / 24.0))));
        let pow2k = f32::from_bits(((k + 127) as u32) << 23);
        (exp_r * pow2k - 1.0).max(0.0)
    }

    #[inline(always)]
    fn exp_m1_strip(src: &[f32; STRIP], dst: &mut [f32; STRIP]) {
        for i in 0..STRIP {
            dst[i] = exp_m1_nonneg_fast(src[i]);
        }
    }

    #[inline]
    fn exp_f32_finite(x: f32) -> f32 {
        if is_nonfinite_bits(x) {
            return 1.0;
        }
        let xc = x.clamp(-20.0, 20.0);
        let k = round_to_i64(xc * LOG2_E) as i32;
        let r = xc - (k as f32) * LN_2;
        let exp_r = 1.0
            + r * (1.0
                + r * (0.5 + r * ((1.0 / 6.0) + r * ((1.0 / 24.0) + r * (1.0 / 120.0)))));
        let pow2k = f32::from_bits(((k + 127) as u32) << 23);
        exp_r * pow2k
    }

    #[inline]
    fn hash_latent6(v: &[f32; 6]) -> [u8; 8] {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for &val in v {
            let q = round_to_i64(val * 4096.0) as i32;
            h ^= q as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h.to_le_bytes()
    }

    #[inline(always)]
    fn sanitized_parts(g: &TileGbufferSummary) -> (f32, f32, f32, f32, f32, f32, f32) {
        let sum = g.albedo_mean
            + g.normal_var
            + g.depth_var
            + g.edge_factor
            + g.prev_lum_mean
            + g.prev_aces_var
            + g.depth_mean;
        if !is_nonfinite_bits(sum) {
            (
                clamp_nonneg_finite_fast(g.albedo_mean, 1.5),
                clamp_nonneg_finite_fast(g.normal_var, 4.0),
                clamp_nonneg_finite_fast(g.depth_var, 1.0),
                clamp_nonneg_finite_fast(g.edge_factor, 4.0),
                clamp_nonneg_finite_fast(g.prev_lum_mean, 1.0e5),
                clamp_nonneg_finite_fast(g.prev_aces_var, 1.0),
                clamp_nonneg_finite_fast(g.depth_mean, 1.0),
            )
        } else {
            (
                sanitize_finite(g.albedo_mean, 0.0, 1.5, 0.0),
                sanitize_finite(g.normal_var, 0.0, 4.0, 0.0),
                sanitize_finite(g.depth_var, 0.0, 1.0, 0.0),
                sanitize_finite(g.edge_factor, 0.0, 4.0, 0.0),
                sanitize_finite(g.prev_lum_mean, 0.0, 1.0e5, 0.0),
                sanitize_finite(g.prev_aces_var, 0.0, 1.0, 0.0),
                sanitize_finite(g.depth_mean, 0.0, 1.0, 0.0),
            )
        }
    }

    #[inline]
    fn action_log_flux(action: &FrameAction) -> f32 {
        if !action.delta_light_flux.is_finite() || action.delta_light_flux <= 0.0 {
            return 0.0;
        }
        ln_f32(action.delta_light_flux.clamp(1.0e-4, 1.0e4))
    }

    #[inline]
    fn action_to_vec(action: &FrameAction) -> ([f32; ACTION_DIM], f32, LightPulseKind) {
        let dx = sanitize_finite(action.dx, -100.0, 100.0, 0.0);
        let dy = sanitize_finite(action.dy, -100.0, 100.0, 0.0);
        let dz = sanitize_finite(action.dz, -100.0, 100.0, 0.0);
        let dyaw = sanitize_finite(action.dyaw, -6.283_185, 6.283_185, 0.0);
        let dpitch = sanitize_finite(action.dpitch, -6.283_185, 6.283_185, 0.0);
        let dlum = sanitize_finite(action_log_flux(action), -9.21, 9.21, 0.0);
        let pulse = match action.pulse_state {
            PULSE_SURGE => LightPulseKind::Surge,
            PULSE_DECAY => LightPulseKind::Decay,
            _ => {
                if abs_f32(dlum) > sex_ray_jepa::PULSE_LOG_FLUX_THRESHOLD {
                    if dlum >= 0.0 {
                        LightPulseKind::Surge
                    } else {
                        LightPulseKind::Decay
                    }
                } else {
                    LightPulseKind::None
                }
            }
        };
        ([dx, dy, dz, dyaw * 2.0, dpitch * 2.0, dlum, 1.0], dlum, pulse)
    }

    #[inline]
    pub fn plucker_from_origin_dir(
        origin: [f32; 3],
        dir: [f32; 3],
        delta_t: f32,
        tile_idx: u32,
    ) -> PluckerRayQuery {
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
        let dn = if len_sq > 1.0e-24 && !is_nonfinite_bits(len_sq) {
            let inv = 1.0 / sqrt_f32(len_sq);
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
        PluckerRayQuery {
            dir_t: [dn[0], dn[1], dn[2], dt],
            moment_flags: [m[0], m[1], m[2], f32::from_bits(tile_idx)],
        }
    }

    pub fn encode_budgets_le_bytes(budgets: &[TileBudgetOut], out: &mut Vec<u8>) {
        out.clear();
        out.reserve(budgets.len() * size_of::<TileBudgetOut>());
        for b in budgets {
            out.extend_from_slice(&b.to_le_bytes());
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct BaselineFluxScaleSepHead {
        prev_dir: [f32; LATENT_DIM],
        dir_vel: [f32; LATENT_DIM],
        prev_log_scale: f32,
        w_s: f32,
        step_count: u32,
    }

    impl BaselineFluxScaleSepHead {
        pub const fn new() -> Self {
            Self {
                prev_dir: FLUX_DEFAULT_DIR,
                dir_vel: [0.0; LATENT_DIM],
                prev_log_scale: 0.0,
                w_s: 1.0,
                step_count: 0,
            }
        }

        pub const fn cold() -> Self {
            Self {
                w_s: 0.0,
                ..Self::new()
            }
        }

        fn sanitize_vec(z: [f32; LATENT_DIM]) -> [f32; LATENT_DIM] {
            let mut out = [0.0f32; LATENT_DIM];
            let mut i = 0;
            while i < LATENT_DIM {
                out[i] = sanitize_finite(z[i], -1.0e5, 1.0e5, 0.0);
                i += 1;
            }
            out
        }

        fn decompose(
            z: [f32; LATENT_DIM],
            fallback_dir: [f32; LATENT_DIM],
        ) -> ([f32; LATENT_DIM], f32, f32) {
            let mut norm_sq = 0.0f32;
            let mut i = 0;
            while i < LATENT_DIM {
                norm_sq += z[i] * z[i];
                i += 1;
            }
            let r = sqrt_f32(norm_sq);
            if is_nonfinite_bits(r) || r <= FLUX_MIN_NORM {
                return (fallback_dir, FLUX_MIN_NORM, FLUX_LOG_SCALE_MIN);
            }
            let inv_r = 1.0 / r;
            let mut u = [0.0f32; LATENT_DIM];
            let mut j = 0;
            while j < LATENT_DIM {
                u[j] = z[j] * inv_r;
                j += 1;
            }
            let log_r = ln_f32(r).clamp(FLUX_LOG_SCALE_MIN, FLUX_LOG_SCALE_MAX);
            (u, r, log_r)
        }

        fn predict_parts(&self, action: FrameAction) -> ([f32; LATENT_DIM], f32, f32) {
            let dlum = sanitize_finite(action_log_flux(&action), -9.21, 9.21, 0.0);
            let mut u_raw = [0.0f32; LATENT_DIM];
            let mut i = 0;
            while i < LATENT_DIM {
                u_raw[i] = self.prev_dir[i] + self.dir_vel[i];
                i += 1;
            }
            let (u_hat, _, _) = Self::decompose(u_raw, self.prev_dir);
            let pred_log_scale = (self.prev_log_scale + self.w_s * dlum)
                .clamp(FLUX_LOG_SCALE_MIN, FLUX_LOG_SCALE_MAX);
            (u_hat, pred_log_scale, dlum)
        }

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
            let pred_dir_cos = sanitize_finite(cos_acc, -1.0, 1.0, 0.0);
            let scale_err = sanitize_finite(abs_f32(log_r_obs - pred_log_scale), 0.0, 1.0e6, 0.0);
            let combined_l2 = sanitize_finite(sqrt_f32(l2_sq), 0.0, 1.0e6, 0.0);

            let mut raw_delta = [0.0f32; LATENT_DIM];
            let mut radial_proj = 0.0f32;
            let mut j = 0;
            while j < LATENT_DIM {
                let d = u_obs[j] - self.prev_dir[j];
                raw_delta[j] = d;
                radial_proj += d * u_obs[j];
                j += 1;
            }
            let mut k = 0;
            while k < LATENT_DIM {
                let tangent = raw_delta[k] - radial_proj * u_obs[k];
                let updated = (1.0 - FLUX_DIR_ALPHA) * self.dir_vel[k] + FLUX_DIR_ALPHA * tangent;
                self.dir_vel[k] = sanitize_finite(updated, -1.0, 1.0, 0.0);
                k += 1;
            }
            self.prev_dir = u_obs;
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

    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct TileHistory64 {
        prev_z_q: [[u16; STRIP]; LATENT_DIM],
        prev_pred_lum: [f32; STRIP],
        prev_surprise_q: [u16; STRIP],
        light_gain_q: [u16; STRIP],
        prev_blind_spot: [u8; STRIP],
    }

    impl Default for TileHistory64 {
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

    pub struct BaselineScheduler {
        num_tiles: usize,
        max_spp: u32,
        has_history: bool,
        uniform_gain: bool,
        frame_count: u64,
        prev_dlum: f32,
        weights: [[f32; ACTION_DIM]; LATENT_DIM],
        prev_pred_sum: [f32; LATENT_DIM],
        flux_head: BaselineFluxScaleSepHead,
        last_flux_receipt: Option<FluxStepReceipt>,
        history: Vec<TileHistory64>,
        scores: Vec<f32>,
        surprise_q16: Vec<u32>,
        bs_mask: Vec<u8>,
        spp_scratch: Vec<u16>,
        order: Vec<usize>,
        top_k_scratch: Vec<(f32, usize)>,
    }

    impl BaselineScheduler {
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
                flux_head: BaselineFluxScaleSepHead::new(),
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

        pub fn reset(&mut self) {
            self.has_history = false;
            self.uniform_gain = true;
            self.frame_count = 0;
            self.prev_dlum = 0.0;
            self.weights = [[0.0f32; ACTION_DIM]; LATENT_DIM];
            self.prev_pred_sum = [0.0f32; LATENT_DIM];
            self.flux_head = BaselineFluxScaleSepHead::new();
            self.last_flux_receipt = None;
            self.history.fill(TileHistory64::default());
            self.scores.fill(0.0);
        }

        pub fn record_post_render_flags(&mut self, flags: &[u32]) {
            assert_eq!(flags.len(), self.num_tiles);
            for (t, &f) in flags.iter().enumerate() {
                self.history[t / STRIP].prev_blind_spot[t % STRIP] = (f & 0xFF) as u8;
            }
        }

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
            assert_eq!(tiles.len(), n);
            assert_eq!(out_budgets.len(), n);

            let (u, dlum, pulse_kind) = action_to_vec(&action);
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

            let mut shared_delta = [0.0f32; LATENT_DIM];
            for j in 0..LATENT_DIM {
                let mut acc = 0.0f32;
                for k in 0..ACTION_DIM {
                    acc += self.weights[j][k] * u[k];
                }
                shared_delta[j] = acc;
            }
            let d0 = shared_delta[0];
            let d1 = shared_delta[1];
            let d2 = shared_delta[2];
            let d3 = shared_delta[3];
            let d4 = shared_delta[4];
            let d5 = shared_delta[5];
            let zero_d0 = abs_f32(d0) <= 1.0e-7;

            let pulse_flag = pulse_kind.blind_spot_flag();
            let pulse_flag_u8 = pulse_flag as u8;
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

            let mut obs_sum = [0.0f32; LATENT_DIM];
            let mut next_pred_sum = [0.0f32; LATENT_DIM];
            let mut score_sum = 0.0f32;
            let mut max_score = 0.0f32;
            let mut surprise_sum = 0.0f32;
            let mut max_surprise = 0.0f32;
            let mut blind_spot_count = 0u32;
            let mut disoccluded_count = 0u32;
            let mut energy_drift_count = 0u32;
            let mut firefly_count = 0u32;
            let mut clamped_count = 0u32;

            let track_k = if TRACK_EVENTS { top_k.min(n) } else { 0 };
            if TRACK_EVENTS {
                self.top_k_scratch.clear();
                if track_k > 0 && self.top_k_scratch.capacity() < track_k {
                    self.top_k_scratch
                        .reserve(track_k - self.top_k_scratch.capacity());
                }
            }
            let mut min_top_idx = 0usize;
            let mut min_top_val = f32::NEG_INFINITY;

            let full_blocks = n / STRIP;
            let full_n = full_blocks * STRIP;
            let history = &mut self.history;
            let scores = &mut self.scores[..n];
            let sq16_buf = &mut self.surprise_q16[..n];
            let bs_buf = &mut self.bs_mask[..n];

            if self.has_history {
                let mut albedo = [0.0f32; STRIP];
                let mut normal_var = [0.0f32; STRIP];
                let mut depth_var = [0.0f32; STRIP];
                let mut edge = [0.0f32; STRIP];
                let mut prev_lum = [0.0f32; STRIP];
                let mut prev_aces_var = [0.0f32; STRIP];
                let mut depth = [0.0f32; STRIP];
                let mut gflag = [0u32; STRIP];

                let mut obs_ln_lum = [0.0f32; STRIP];
                let mut obs_aces_std = [0.0f32; STRIP];
                let mut nv_plus_dv = [0.0f32; STRIP];
                let mut geom_std = [0.0f32; STRIP];
                let mut pred0 = [0.0f32; STRIP];
                let mut next_pred_lum = [0.0f32; STRIP];
                let mut geom_sq = [0.0f32; STRIP];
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
                    let mut gflag_or = 0u32;
                    let mut sum4 = [0.0f32; 4];
                    for k in (0..STRIP).step_by(4) {
                        for l in 0..4 {
                            let i = k + l;
                            let g = &tc[i];
                            let a = g.albedo_mean;
                            let nv = g.normal_var;
                            let dv = g.depth_var;
                            let e = g.edge_factor;
                            let pl = g.prev_lum_mean;
                            let pav = g.prev_aces_var;
                            let d = g.depth_mean;
                            sum4[l] += a + nv + dv + e + pl + pav + d;
                            albedo[i] = a;
                            normal_var[i] = nv;
                            depth_var[i] = dv;
                            edge[i] = e;
                            prev_lum[i] = pl;
                            prev_aces_var[i] = pav;
                            depth[i] = d;
                            let gf = g.disocclusion_flag;
                            gflag[i] = gf;
                            gflag_or |= gf;
                        }
                    }
                    let sum_check = (sum4[0] + sum4[1]) + (sum4[2] + sum4[3]);

                    if !is_nonfinite_bits(sum_check) {
                        for i in 0..STRIP {
                            albedo[i] = clamp_nonneg_finite_fast(albedo[i], 1.5);
                            normal_var[i] = clamp_nonneg_finite_fast(normal_var[i], 4.0);
                            depth_var[i] = clamp_nonneg_finite_fast(depth_var[i], 1.0);
                            edge[i] = clamp_nonneg_finite_fast(edge[i], 4.0);
                            prev_lum[i] = clamp_nonneg_finite_fast(prev_lum[i], 1.0e5);
                            prev_aces_var[i] = clamp_nonneg_finite_fast(prev_aces_var[i], 1.0);
                            depth[i] = clamp_nonneg_finite_fast(depth[i], 1.0);
                            nv_plus_dv[i] = normal_var[i] + depth_var[i];
                        }
                    } else {
                        for i in 0..STRIP {
                            let (a, nv, dv, e, pl, pav, d) = sanitized_parts(&tc[i]);
                            albedo[i] = a;
                            normal_var[i] = nv;
                            depth_var[i] = dv;
                            edge[i] = e;
                            prev_lum[i] = pl;
                            prev_aces_var[i] = pav;
                            depth[i] = d;
                            nv_plus_dv[i] = nv + dv;
                        }
                    }

                    ln_1p_strip(&prev_lum, &mut obs_ln_lum);
                    sqrt_strip(&prev_aces_var, &mut obs_aces_std);
                    sqrt_strip(&nv_plus_dv, &mut geom_std);

                    if update_gain {
                        for i in 0..STRIP {
                            let pz0 = (h.prev_z_q[0][i] as f32) * Q_Z0_INV;
                            let cur_g = (h.light_gain_q[i] as f32) * Q_GAIN_INV;
                            let est_g = ((obs_ln_lum[i] - pz0) * inv_prev_dlum).max(0.25).min(2.5);
                            let new_g = (0.7 * cur_g + 0.3 * est_g).max(0.25).min(2.5);
                            h.light_gain_q[i] = (new_g * Q_GAIN_SCALE + 0.5) as u16;
                        }
                    }

                    let mut o_v = [[0.0f32; 4]; LATENT_DIM];
                    let mut ps_v = [[0.0f32; 4]; LATENT_DIM];
                    if uniform_gain {
                        for k in (0..STRIP).step_by(4) {
                            for l in 0..4 {
                                let i = k + l;
                                let pz0 = (h.prev_z_q[0][i] as f32) * Q_Z0_INV;
                                let pz1 = (h.prev_z_q[1][i] as f32) * Q_Z1_INV;
                                let pz2 = (h.prev_z_q[2][i] as f32) * Q_Z2_INV;
                                let pz3 = (h.prev_z_q[3][i] as f32) * Q_Z3_INV;
                                let pz4 = (h.prev_z_q[4][i] as f32) * Q_Z4_INV;
                                let pz5 = (h.prev_z_q[5][i] as f32) * Q_Z5_INV;

                                let p0 = (pz0 + d0).max(0.0);
                                let p1 = (pz1 + d1).max(0.0);
                                let p2 = (pz2 + d2).max(0.0).min(1.5);
                                let p3 = (pz3 + d3).max(0.0).min(1.0);
                                let p4 = (pz4 + d4).max(0.0).min(4.0);
                                let p5 = (pz5 + d5).max(0.0).min(3.0);
                                pred0[i] = p0;

                                o_v[0][l] += obs_ln_lum[i];
                                o_v[1][l] += obs_aces_std[i];
                                o_v[2][l] += albedo[i];
                                o_v[3][l] += depth[i];
                                o_v[4][l] += edge[i];
                                o_v[5][l] += geom_std[i];
                                ps_v[0][l] += p0;
                                ps_v[1][l] += p1;
                                ps_v[2][l] += p2;
                                ps_v[3][l] += p3;
                                ps_v[4][l] += p4;
                                ps_v[5][l] += p5;

                                let alb_jump = abs_f32(albedo[i] - p2);
                                let depth_jump = abs_f32(depth[i] - p3);
                                let edge_jump = abs_f32(edge[i] - p4);
                                let geom_var_jump = abs_f32(geom_std[i] - p5);
                                geom_sq[i] = 0.7 * alb_jump * alb_jump
                                    + 2.2 * depth_jump * depth_jump
                                    + 1.3 * edge_jump * edge_jump
                                    + 1.2 * geom_var_jump * geom_var_jump;
                                disocc_u8[i] = (((gflag[i] & GBUF_FLAG_DISOCCLUDED) != 0)
                                    | (depth_jump > 0.045)
                                    | (edge_jump > 0.35)) as u8;
                            }
                        }
                    } else {
                        for k in (0..STRIP).step_by(4) {
                            for l in 0..4 {
                                let i = k + l;
                                let pz0 = (h.prev_z_q[0][i] as f32) * Q_Z0_INV;
                                let pz1 = (h.prev_z_q[1][i] as f32) * Q_Z1_INV;
                                let pz2 = (h.prev_z_q[2][i] as f32) * Q_Z2_INV;
                                let pz3 = (h.prev_z_q[3][i] as f32) * Q_Z3_INV;
                                let pz4 = (h.prev_z_q[4][i] as f32) * Q_Z4_INV;
                                let pz5 = (h.prev_z_q[5][i] as f32) * Q_Z5_INV;
                                let g_i = (h.light_gain_q[i] as f32) * Q_GAIN_INV;

                                let p0 = (pz0 + g_i * d0).max(0.0);
                                let p1 = (pz1 + d1).max(0.0);
                                let p2 = (pz2 + d2).max(0.0).min(1.5);
                                let p3 = (pz3 + d3).max(0.0).min(1.0);
                                let p4 = (pz4 + d4).max(0.0).min(4.0);
                                let p5 = (pz5 + d5).max(0.0).min(3.0);
                                pred0[i] = p0;

                                o_v[0][l] += obs_ln_lum[i];
                                o_v[1][l] += obs_aces_std[i];
                                o_v[2][l] += albedo[i];
                                o_v[3][l] += depth[i];
                                o_v[4][l] += edge[i];
                                o_v[5][l] += geom_std[i];
                                ps_v[0][l] += p0;
                                ps_v[1][l] += p1;
                                ps_v[2][l] += p2;
                                ps_v[3][l] += p3;
                                ps_v[4][l] += p4;
                                ps_v[5][l] += p5;

                                let alb_jump = abs_f32(albedo[i] - p2);
                                let depth_jump = abs_f32(depth[i] - p3);
                                let edge_jump = abs_f32(edge[i] - p4);
                                let geom_var_jump = abs_f32(geom_std[i] - p5);
                                geom_sq[i] = 0.7 * alb_jump * alb_jump
                                    + 2.2 * depth_jump * depth_jump
                                    + 1.3 * edge_jump * edge_jump
                                    + 1.2 * geom_var_jump * geom_var_jump;
                                disocc_u8[i] = (((gflag[i] & GBUF_FLAG_DISOCCLUDED) != 0)
                                    | (depth_jump > 0.045)
                                    | (edge_jump > 0.35)) as u8;
                            }
                        }
                    }
                    for j in 0..LATENT_DIM {
                        obs_sum[j] += (o_v[j][0] + o_v[j][1]) + (o_v[j][2] + o_v[j][3]);
                        next_pred_sum[j] += (ps_v[j][0] + ps_v[j][1]) + (ps_v[j][2] + ps_v[j][3]);
                    }

                    if zero_d0 {
                        next_pred_lum = prev_lum;
                    } else {
                        exp_m1_strip(&pred0, &mut next_pred_lum);
                    }

                    let mut drift_any = 0u8;
                    for i in 0..STRIP {
                        let ppl = h.prev_pred_lum[i];
                        let dr = (abs_f32(prev_lum[i] - ppl) > 0.45 * (ppl + 0.15)) as u8;
                        drift_u8[i] = dr;
                        drift_any |= dr;
                    }
                    if drift_any != 0 {
                        for i in 0..STRIP {
                            if drift_u8[i] != 0 {
                                let ppl = h.prev_pred_lum[i];
                                let ed = abs_f32(prev_lum[i] - ppl);
                                lum_surprise[i] = (ed / (ppl + 0.15)).min(3.0) * 0.5;
                                energy_drift_count += 1;
                            } else {
                                lum_surprise[i] = 0.0;
                            }
                        }
                    } else {
                        lum_surprise = [0.0; STRIP];
                    }

                    sqrt_strip(&geom_sq, &mut geom_surprise);
                    let mut disocc_any = 0u8;
                    for i in 0..STRIP {
                        disocc_any |= disocc_u8[i];
                        let prev_s = (h.prev_surprise_q[i] as f32) * Q_SUR_INV;
                        surprise[i] = geom_surprise[i] + lum_surprise[i] + 0.35 * prev_s;
                        let sigma_floor = 0.025 * (0.4 + 0.6 * albedo[i].min(1.0))
                            + 0.075 * geom_std[i]
                            + 0.03 * edge[i];
                        sigma_eff[i] = obs_aces_std[i].max(sigma_floor);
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
                                    let edge_term = 0.25 * sqrt_nonneg_fast(normal_var[i])
                                        + 0.35 * sqrt_nonneg_fast(depth_var[i])
                                        + 0.12 * edge[i];
                                    let spec_term = if (gflag[i] & GBUF_FLAG_SPECULAR) != 0 {
                                        0.14
                                    } else {
                                        0.0
                                    };
                                    let base_diffuse = 0.10 * (0.4 + 0.6 * albedo[i].min(1.0));
                                    sigma_eff[i] = obs_aces_std[i]
                                        .max((base_diffuse + edge_term + spec_term).max(0.01));
                                }
                            }
                        }
                    }

                    for i in 0..STRIP {
                        h.prev_z_q[0][i] = (obs_ln_lum[i] * Q_Z0_SCALE).min(65_535.0) as u16;
                        h.prev_z_q[1][i] = (obs_aces_std[i] * Q_Z1_SCALE).min(65_535.0) as u16;
                        h.prev_z_q[2][i] = (albedo[i] * Q_Z2_SCALE).min(65_535.0) as u16;
                        h.prev_z_q[3][i] = (depth[i] * Q_Z3_SCALE).min(65_535.0) as u16;
                        h.prev_z_q[4][i] = (edge[i] * Q_Z4_SCALE).min(65_535.0) as u16;
                        h.prev_z_q[5][i] = (geom_std[i] * Q_Z5_SCALE).min(65_535.0) as u16;
                        h.prev_surprise_q[i] =
                            (surprise[i].max(0.0) * Q_SUR_SCALE).min(65_535.0) as u16;
                    }
                    h.prev_pred_lum = next_pred_lum;

                    let mut prev_bs_or = 0u8;
                    let mut max_aces = 0.0f32;
                    for i in 0..STRIP {
                        prev_bs_or |= h.prev_blind_spot[i];
                        max_aces = max_aces.max(obs_aces_std[i]);
                    }
                    let strip_is_clean = (pulse_flag == 0)
                        & (disocc_any == 0)
                        & (drift_any == 0)
                        & (gflag_or == 0)
                        & (prev_bs_or == 0)
                        & (max_aces <= 0.30);

                    let mut s_sum4 = [0.0f32; 4];
                    let mut s_max4 = [0.0f32; 4];
                    let mut u_sum4 = [0.0f32; 4];
                    let mut u_max4 = [0.0f32; 4];

                    if strip_is_clean {
                        for k in (0..STRIP).step_by(4) {
                            for l in 0..4 {
                                let i = k + l;
                                let sur = surprise[i].max(0.0).min(65_535.0);
                                let sig = sigma_eff[i];
                                let flat_lum = (prev_lum[i] > 8.0) & (obs_aces_std[i] < 0.025);
                                let static_clean = flat_lum | ((sur < 0.35) & (sig < 0.060));
                                let prio = (sig + 0.015 * sur.min(2.5)).max(1.0e-4).min(1.0e3);
                                let score = if static_clean { 0.0 } else { prio };
                                sc[i] = score;
                                s_sum4[l] += score;
                                s_max4[l] = s_max4[l].max(score);
                                u_sum4[l] += sur;
                                u_max4[l] = u_max4[l].max(sur);
                                sqc[i] = (sur * 65_536.0 + 0.5).min(u32::MAX as f32) as u32;
                                bsc[i] = 0;
                            }
                        }
                    } else {
                        let mut bs_cnt = 0u32;
                        let mut ff_cnt = 0u32;
                        let mut cl_cnt = 0u32;
                        for k in (0..STRIP).step_by(4) {
                            for l in 0..4 {
                                let i = k + l;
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
                                bsc[i] = f_u8;

                                let is_spec = (gf & GBUF_FLAG_SPECULAR) != 0;
                                let is_flat_geom = (gf & GBUF_FLAG_FLAT_EMITTER) != 0;
                                let is_flat = is_flat_geom
                                    | ((prev_lum[i] > 8.0) & (obs_aces_std[i] < 0.025) & !disocc);

                                let sur = surprise[i].max(0.0).min(65_535.0);
                                let base_p = sigma_eff[i] + 0.015 * sur.min(2.5);
                                let mut p = base_p
                                    + if (combined & BLIND_SPOT_FIREFLY) != 0 {
                                        0.015
                                    } else {
                                        0.0
                                    }
                                    + if (combined & BLIND_SPOT_CLAMPED) != 0 {
                                        0.02
                                    } else {
                                        0.0
                                    };
                                p = if disocc { (p + 0.025) * 1.15 } else { p };
                                p += if (combined & BLIND_SPOT_ENERGY_DRIFT) != 0 {
                                    0.015
                                } else {
                                    0.0
                                };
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

                                let score = if static_clean {
                                    0.0
                                } else {
                                    priority.max(1.0e-4).min(1.0e3)
                                };
                                sc[i] = score;
                                s_sum4[l] += score;
                                s_max4[l] = s_max4[l].max(score);
                                u_sum4[l] += sur;
                                u_max4[l] = u_max4[l].max(sur);
                                sqc[i] = (sur * 65_536.0 + 0.5).min(u32::MAX as f32) as u32;
                            }
                        }
                        firefly_count += ff_cnt;
                        blind_spot_count += bs_cnt;
                        clamped_count += cl_cnt;
                    }

                    score_sum += (s_sum4[0] + s_sum4[1]) + (s_sum4[2] + s_sum4[3]);
                    max_score = max_score
                        .max(s_max4[0].max(s_max4[1]))
                        .max(s_max4[2].max(s_max4[3]));
                    surprise_sum += (u_sum4[0] + u_sum4[1]) + (u_sum4[2] + u_sum4[3]);
                    max_surprise = max_surprise
                        .max(u_max4[0].max(u_max4[1]))
                        .max(u_max4[2].max(u_max4[3]));

                    if TRACK_EVENTS && track_k > 0 {
                        let base = blk_idx * STRIP;
                        for i in 0..STRIP {
                            let sur = surprise[i].max(0.0).min(65_535.0);
                            Self::push_top_k(
                                &mut self.top_k_scratch,
                                track_k,
                                &mut min_top_idx,
                                &mut min_top_val,
                                sur,
                                base + i,
                            );
                        }
                    }
                }

                for t in full_n..n {
                    let g = &tiles[t];
                    let h = &mut history[t / STRIP];
                    let lane = t % STRIP;
                    let (albedo, normal_var, depth_var, edge, prev_lum, prev_aces_var, depth) =
                        sanitized_parts(g);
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
                        let sigma_floor = 0.025 * (0.4 + 0.6 * albedo.min(1.0))
                            + 0.075 * geom_std
                            + 0.03 * edge;
                        obs_aces_std.max(sigma_floor)
                    };

                    h.prev_z_q[0][lane] = (obs_ln_lum * Q_Z0_SCALE).min(65_535.0) as u16;
                    h.prev_z_q[1][lane] = (obs_aces_std * Q_Z1_SCALE).min(65_535.0) as u16;
                    h.prev_z_q[2][lane] = (albedo * Q_Z2_SCALE).min(65_535.0) as u16;
                    h.prev_z_q[3][lane] = (depth * Q_Z3_SCALE).min(65_535.0) as u16;
                    h.prev_z_q[4][lane] = (edge * Q_Z4_SCALE).min(65_535.0) as u16;
                    h.prev_z_q[5][lane] = (geom_std * Q_Z5_SCALE).min(65_535.0) as u16;
                    h.prev_pred_lum[lane] = next_pred_lum;
                    h.prev_surprise_q[lane] =
                        (surprise.max(0.0) * Q_SUR_SCALE).min(65_535.0) as u16;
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
                                & (BLIND_SPOT_FIREFLY
                                    | BLIND_SPOT_CLAMPED
                                    | BLIND_SPOT_ENERGY_DRIFT))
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
                        Self::push_top_k(
                            &mut self.top_k_scratch,
                            track_k,
                            &mut min_top_idx,
                            &mut min_top_val,
                            surprise_clean,
                            t,
                        );
                    }
                }
            } else {
                for t in 0..n {
                    let g = &tiles[t];
                    let h = &mut history[t / STRIP];
                    let lane = t % STRIP;
                    let (albedo, normal_var, depth_var, edge, prev_lum, prev_aces_var, depth) =
                        sanitized_parts(g);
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
                    h.prev_surprise_q[lane] =
                        (sigma_geom.max(0.0) * Q_SUR_SCALE).min(65_535.0) as u16;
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
                        Self::push_top_k(
                            &mut self.top_k_scratch,
                            track_k,
                            &mut min_top_idx,
                            &mut min_top_val,
                            surprise_clean,
                            t,
                        );
                    }
                }
            }

            let surge_count = if is_surge { n as u32 } else { 0 };
            let decay_count = if is_decay { n as u32 } else { 0 };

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

            let max_spp = clamp_max_spp(self.max_spp);
            let max_spp_u16 = max_spp as u16;
            let max_extra = max_spp - 1;
            let max_extra_f = max_extra as f32;
            let target_i64 = target_rays as i64;
            let extra_budget = (target_i64 - n as i64).max(0) as f32;
            let mut total_rays: i64 = n as i64;
            let spp_buf = &mut self.spp_scratch[..n];

            if extra_budget > 0.0 && max_extra > 0 {
                if score_sum > 1.0e-6 {
                    let mut alpha = extra_budget / score_sum;
                    if alpha * max_score > max_extra_f {
                        let mut lo = alpha;
                        let mut hi = (max_spp as f32) * (n as f32) / score_sum;
                        for _ in 0..10 {
                            let inv_alpha = max_extra_f / alpha;
                            let mut a4 = [0.0f32; 4];
                            let mut c4 = [0u32; 4];
                            let chunks = scores.chunks_exact(4);
                            let rem = chunks.remainder();
                            for c in chunks {
                                for l in 0..4 {
                                    let s = c[l];
                                    let active = s < inv_alpha;
                                    a4[l] += if active { s } else { 0.0 };
                                    c4[l] += u32::from(!active);
                                }
                            }
                            let mut active_sum = (a4[0] + a4[1]) + (a4[2] + a4[3]);
                            let mut capped_cnt = (c4[0] + c4[1]) + (c4[2] + c4[3]);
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

                    let mut sum4 = [0u32; 4];
                    let mut spp_chunks = spp_buf.chunks_exact_mut(4);
                    let mut score_chunks = scores.chunks_exact(4);
                    for (sp, sc) in (&mut spp_chunks).zip(&mut score_chunks) {
                        for l in 0..4 {
                            let extra = ((alpha * sc[l]).min(max_extra_f) + 0.5) as u32;
                            let spp = (1 + extra.min(max_extra)) as u16;
                            sp[l] = spp;
                            sum4[l] += spp as u32;
                        }
                    }
                    let mut sum_u64 =
                        (sum4[0] as u64 + sum4[1] as u64) + (sum4[2] as u64 + sum4[3] as u64);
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

                let mut diff = target_i64 - total_rays;
                if diff != 0 {
                    const BINS: usize = 256;
                    let inv_max = if max_score > 1.0e-6 {
                        ((BINS - 1) as f32) / max_score
                    } else {
                        0.0
                    };
                    let mut counts = [0u32; BINS];

                    if diff > 0 {
                        for (&spp, &s) in spp_buf.iter().zip(scores.iter()) {
                            if spp < max_spp_u16 {
                                counts[((s * inv_max) as usize).min(BINS - 1)] += 1;
                            }
                        }
                        let mut rem = diff as usize;
                        let mut cut_bin = 0usize;
                        let mut found = false;
                        for bin in (0..BINS).rev() {
                            let c = counts[bin] as usize;
                            if c == 0 {
                                continue;
                            }
                            if c <= rem {
                                rem -= c;
                                if rem == 0 {
                                    cut_bin = bin;
                                    found = true;
                                    break;
                                }
                            } else {
                                cut_bin = bin;
                                found = true;
                                break;
                            }
                        }
                        if found {
                            let mut applied = 0i64;
                            let mut bin_min = f32::INFINITY;
                            let mut bin_max = 0.0f32;
                            self.order.clear();
                            for (idx, (spp, &s)) in
                                spp_buf.iter_mut().zip(scores.iter()).enumerate()
                            {
                                if *spp < max_spp_u16 {
                                    let bin = ((s * inv_max) as usize).min(BINS - 1);
                                    if bin > cut_bin {
                                        *spp += 1;
                                        applied += 1;
                                    } else if bin == cut_bin {
                                        if s < bin_min {
                                            bin_min = s;
                                        }
                                        if s > bin_max {
                                            bin_max = s;
                                        }
                                        self.order.push(idx);
                                    }
                                }
                            }
                            let need = (diff - applied).max(0) as usize;
                            if need > 0 && !self.order.is_empty() {
                                if need < self.order.len() && bin_max > bin_min {
                                    self.order.select_nth_unstable_by(need - 1, |&a, &b| {
                                        scores[b].to_bits().cmp(&scores[a].to_bits())
                                    });
                                }
                                let take = need.min(self.order.len());
                                for &idx in &self.order[..take] {
                                    spp_buf[idx] += 1;
                                }
                                applied += take as i64;
                            }
                            total_rays += applied;
                            diff -= applied;
                        }
                    } else {
                        for (&spp, &s) in spp_buf.iter().zip(scores.iter()) {
                            if spp > 1 {
                                counts[((s * inv_max) as usize).min(BINS - 1)] += 1;
                            }
                        }
                        let mut rem = (-diff) as usize;
                        let mut cut_bin = BINS - 1;
                        let mut found = false;
                        for bin in 0..BINS {
                            let c = counts[bin] as usize;
                            if c == 0 {
                                continue;
                            }
                            if c <= rem {
                                rem -= c;
                                if rem == 0 {
                                    cut_bin = bin;
                                    found = true;
                                    break;
                                }
                            } else {
                                cut_bin = bin;
                                found = true;
                                break;
                            }
                        }
                        if found {
                            let mut applied = 0i64;
                            let mut bin_min = f32::INFINITY;
                            let mut bin_max = 0.0f32;
                            self.order.clear();
                            for (idx, (spp, &s)) in
                                spp_buf.iter_mut().zip(scores.iter()).enumerate()
                            {
                                if *spp > 1 {
                                    let bin = ((s * inv_max) as usize).min(BINS - 1);
                                    if bin < cut_bin {
                                        *spp -= 1;
                                        applied += 1;
                                    } else if bin == cut_bin {
                                        if s < bin_min {
                                            bin_min = s;
                                        }
                                        if s > bin_max {
                                            bin_max = s;
                                        }
                                        self.order.push(idx);
                                    }
                                }
                            }
                            let need = ((-diff) - applied).max(0) as usize;
                            if need > 0 && !self.order.is_empty() {
                                if need < self.order.len() && bin_max > bin_min {
                                    self.order.select_nth_unstable_by(need - 1, |&a, &b| {
                                        scores[a].to_bits().cmp(&scores[b].to_bits())
                                    });
                                }
                                let take = need.min(self.order.len());
                                for &idx in &self.order[..take] {
                                    spp_buf[idx] -= 1;
                                }
                                applied += take as i64;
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
            } else {
                spp_buf.fill(1);
            }

            for (((out, &spp), &sq16), &bs) in out_budgets
                .iter_mut()
                .zip(spp_buf.iter())
                .zip(sq16_buf.iter())
                .zip(bs_buf.iter())
            {
                *out = TileBudgetOut {
                    spp: spp as u32,
                    surprise_q16: sq16,
                    blind_spot_mask: bs as u32,
                    pad: 0,
                };
            }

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
}

// ============================================================================
// Synthetic scene generator (1080p / 4K realistic camera motion + light pulse)
// ============================================================================
fn build_scene_sequence(
    tiles_x: usize,
    tiles_y: usize,
    frames: usize,
) -> Vec<(Vec<TileGbufferSummary>, FrameAction)> {
    let n = tiles_x * tiles_y;
    let firefly_idx = n / 2;
    let mut prev_lums = vec![0.35f32; n];
    let mut prev_vars = vec![0.01f32; n];
    let mut seq = Vec::with_capacity(frames);

    for frame in 0..frames {
        let cam_shift = frame as f32 * 0.08;
        let mut tiles = Vec::with_capacity(n);
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let idx = ty * tiles_x + tx;
                let u = (tx as f32 + 0.5) / tiles_x as f32;
                let v = (ty as f32 + 0.5) / tiles_y as f32;

                let box_cx = 0.35 + cam_shift * 0.25;
                let in_box = (u - box_cx).abs() < 0.10 && (v - 0.52).abs() < 0.20;
                let on_edge =
                    ((u - box_cx).abs() - 0.10).abs() < 0.015 && (v - 0.52).abs() < 0.22;
                let is_emitter = v < 0.06 && (u - 0.5).abs() < 0.08;
                let is_specular = !in_box && (u - 0.72).abs() < 0.09 && (v - 0.58).abs() < 0.14;
                let disoccluded = frame > 0 && on_edge && (tx % 2 == 0);

                let mut flag = 0u32;
                if disoccluded {
                    flag |= GBUF_FLAG_DISOCCLUDED;
                }
                if is_specular {
                    flag |= GBUF_FLAG_SPECULAR;
                }
                if is_emitter {
                    flag |= GBUF_FLAG_FLAT_EMITTER;
                }
                if frame == 5 && idx == firefly_idx {
                    flag |= GBUF_FLAG_PREV_CLAMPED;
                }

                let albedo = if is_emitter {
                    1.0
                } else if in_box {
                    0.72
                } else if u < 0.25 {
                    0.55
                } else {
                    0.38
                };
                let depth = if is_emitter {
                    0.28
                } else if in_box {
                    0.35
                } else if is_specular {
                    0.48
                } else {
                    0.82 - 0.15 * v
                };
                let edge = if on_edge {
                    0.85
                } else if is_specular {
                    0.35
                } else {
                    0.04
                };
                let normal_var = if on_edge {
                    0.28
                } else if is_specular {
                    0.14
                } else {
                    0.01
                };
                let depth_var = if on_edge { 0.09 } else { 0.004 };

                tiles.push(TileGbufferSummary {
                    albedo_mean: albedo,
                    normal_var,
                    depth_var,
                    edge_factor: edge,
                    disocclusion_flag: flag,
                    prev_lum_mean: prev_lums[idx],
                    prev_aces_var: prev_vars[idx],
                    depth_mean: depth,
                });
            }
        }

        let flux = match frame {
            8 => 3.6,
            9 => 1.0 / 3.6,
            _ => 1.0,
        };
        let action = if frame == 0 {
            FrameAction::default()
        } else {
            FrameAction::from_deltas(0.08, 0.0, -0.02, 0.03, 0.0, flux)
        };

        let light_gain = if frame == 8 { 3.6 } else { 1.0 };
        let mut next_lums = Vec::with_capacity(n);
        let mut next_vars = Vec::with_capacity(n);
        for (idx, t) in tiles.iter().enumerate() {
            let base_lum = if t.is_flat_emitter() {
                16.0 * light_gain
            } else {
                (0.25 + 0.5 * t.albedo_mean) * light_gain
            };
            let mut var = if t.is_flat_emitter() {
                0.0001
            } else if t.is_specular() {
                0.045
            } else if t.edge_factor > 0.5 {
                0.060
            } else {
                0.008
            };
            if frame == 4 && idx == firefly_idx {
                var = 0.25;
            }
            next_lums.push(base_lum);
            next_vars.push(var);
        }
        prev_lums = next_lums;
        prev_vars = next_vars;
        seq.push((tiles, action));
    }
    seq
}

fn assert_reports_and_budgets_match(
    label: &str,
    frame: usize,
    rep_base: ScheduleReport,
    rep_opt: ScheduleReport,
    out_base: &[TileBudgetOut],
    out_opt: &[TileBudgetOut],
    max_spp: u32,
) {
    assert_eq!(rep_opt.epoch, rep_base.epoch, "{label} f{frame}: epoch");
    assert_eq!(
        rep_opt.num_tiles, rep_base.num_tiles,
        "{label} f{frame}: num_tiles"
    );
    assert_eq!(
        rep_opt.target_rays, rep_base.target_rays,
        "{label} f{frame}: target_rays"
    );
    assert_eq!(
        rep_opt.total_rays, rep_base.target_rays,
        "{label} f{frame}: exact conservation"
    );
    assert_eq!(
        rep_opt.total_rays, rep_base.total_rays,
        "{label} f{frame}: total_rays"
    );
    assert_eq!(
        rep_opt.pulse_kind, rep_base.pulse_kind,
        "{label} f{frame}: pulse_kind"
    );
    assert!(
        (rep_opt.effective_avg_spp - rep_base.effective_avg_spp).abs() <= 1e-6,
        "{label} f{frame}: effective_avg_spp"
    );
    assert_eq!(
        rep_opt.surge_count, rep_base.surge_count,
        "{label} f{frame}: surge_count"
    );
    assert_eq!(
        rep_opt.decay_count, rep_base.decay_count,
        "{label} f{frame}: decay_count"
    );
    assert_eq!(
        rep_opt.disoccluded_count, rep_base.disoccluded_count,
        "{label} f{frame}: disoccluded_count"
    );
    assert_eq!(
        rep_opt.energy_drift_count, rep_base.energy_drift_count,
        "{label} f{frame}: energy_drift_count"
    );
    assert_eq!(
        rep_opt.firefly_count, rep_base.firefly_count,
        "{label} f{frame}: firefly_count"
    );
    assert_eq!(
        rep_opt.clamped_count, rep_base.clamped_count,
        "{label} f{frame}: clamped_count"
    );
    assert_eq!(
        rep_opt.blind_spot_count, rep_base.blind_spot_count,
        "{label} f{frame}: blind_spot_count"
    );
    assert_eq!(
        rep_opt.emitted_events, rep_base.emitted_events,
        "{label} f{frame}: emitted_events"
    );
    assert!(
        (rep_opt.max_surprise - rep_base.max_surprise).abs() <= 5e-4,
        "{label} f{frame}: max_surprise base={} opt={}",
        rep_base.max_surprise,
        rep_opt.max_surprise
    );
    assert!(
        (rep_opt.mean_surprise - rep_base.mean_surprise).abs() <= 5e-4,
        "{label} f{frame}: mean_surprise base={} opt={}",
        rep_base.mean_surprise,
        rep_opt.mean_surprise
    );

    let mut sum_spp = 0u64;
    let mut spp_diff_tiles = 0usize;
    let mut max_spp_delta = 0u32;
    let mut max_sq16_delta = 0u32;
    for (i, (b, o)) in out_base.iter().zip(out_opt.iter()).enumerate() {
        assert!(
            o.spp >= 1 && o.spp <= max_spp,
            "{label} f{frame} tile {i}: spp {} out of [1, {max_spp}]",
            o.spp
        );
        assert_eq!(o.pad, 0, "{label} f{frame} tile {i}: pad non-zero");
        assert_eq!(
            o.blind_spot_mask, b.blind_spot_mask,
            "{label} f{frame} tile {i}: blind_spot_mask mismatch"
        );
        let d_spp = o.spp.abs_diff(b.spp);
        if d_spp > 0 {
            spp_diff_tiles += 1;
            max_spp_delta = max_spp_delta.max(d_spp);
        }
        let d_sq = o.surprise_q16.abs_diff(b.surprise_q16);
        max_sq16_delta = max_sq16_delta.max(d_sq);
        sum_spp += o.spp as u64;
    }
    assert_eq!(sum_spp, rep_opt.total_rays, "{label} f{frame}: sum_spp");
    assert!(
        max_spp_delta <= 1,
        "{label} f{frame}: max_spp_delta={max_spp_delta} (diff_tiles={spp_diff_tiles})"
    );
    // Tolerance <= 1e-3 in surprise units (~66 Q16 LSBs) covers floating-point FMA/reassociation.
    assert!(
        max_sq16_delta <= 66,
        "{label} f{frame}: max_sq16_delta={max_sq16_delta}"
    );
}

// ============================================================================
// Strict Parity Tests
// ============================================================================
#[test]
fn parity_1080p_12_frames_with_events_and_post_render_flags() {
    const W: usize = 120;
    const H: usize = 68;
    const N: usize = W * H;
    const MAX_SPP: u32 = 32;

    let seq = build_scene_sequence(W, H, 12);
    let mut base = baseline::BaselineScheduler::new(N, MAX_SPP);
    let mut opt = RayJepaTileScheduler::new(N, MAX_SPP);
    let mut out_base = vec![TileBudgetOut::default(); N];
    let mut out_opt = vec![TileBudgetOut::default(); N];
    let mut ev_base = Vec::new();
    let mut ev_opt = Vec::new();
    let mut bytes_base = Vec::new();
    let mut bytes_opt = Vec::new();

    for (frame, (tiles, action)) in seq.iter().enumerate() {
        if frame == 6 {
            let mut flags = vec![0u32; N];
            flags[13] = BLIND_SPOT_FIREFLY;
            flags[4096] = BLIND_SPOT_CLAMPED;
            flags[N - 1] = BLIND_SPOT_ENERGY_DRIFT;
            base.record_post_render_flags(&flags);
            opt.record_post_render_flags(&flags);
        }

        let rb = base.schedule_with_events(
            frame as u64,
            tiles,
            *action,
            4.0,
            &mut out_base,
            16,
            &mut ev_base,
        );
        let ro = opt.schedule_with_events(
            frame as u64,
            tiles,
            *action,
            4.0,
            &mut out_opt,
            16,
            &mut ev_opt,
        );
        assert_reports_and_budgets_match("1080p", frame, rb, ro, &out_base, &out_opt, MAX_SPP);

        assert_eq!(ev_opt.len(), ev_base.len());
        for w in ev_opt.windows(2) {
            assert!(w[0].surprise_q16 >= w[1].surprise_q16);
        }
        for ev in &ev_opt {
            assert_eq!(ev.epoch, frame as u64);
            assert_eq!(ev.domain, JepaDomain::RayHouse as u16);
            assert_eq!(ev.verifier_flags, VERIFY_RAY_ENERGY_CONSERVED);
            let idx = ev.tile_or_id as usize;
            assert_eq!(ev.energy_budget, out_opt[idx].spp);
            assert_eq!(ev.surprise_q16, out_opt[idx].surprise_q16);
            assert_eq!(ev.reserved, out_opt[idx].blind_spot_mask.to_le_bytes());
        }

        baseline::encode_budgets_le_bytes(&out_opt, &mut bytes_base);
        RayJepaTileScheduler::encode_budgets_le_bytes(&out_opt, &mut bytes_opt);
        assert_eq!(bytes_opt, bytes_base);
    }
}

#[test]
fn parity_4k_12_frames_surge_decay_and_disocclusions() {
    const W: usize = 240;
    const H: usize = 135;
    const N: usize = W * H;
    const MAX_SPP: u32 = 32;

    let seq = build_scene_sequence(W, H, 12);
    let mut base = baseline::BaselineScheduler::new(N, MAX_SPP);
    let mut opt = RayJepaTileScheduler::new(N, MAX_SPP);
    let mut out_base = vec![TileBudgetOut::default(); N];
    let mut out_opt = vec![TileBudgetOut::default(); N];

    for (frame, (tiles, action)) in seq.iter().enumerate() {
        let rb = base.schedule(frame as u64, tiles, *action, 4.0, &mut out_base);
        let ro = opt.schedule(frame as u64, tiles, *action, 4.0, &mut out_opt);
        assert_reports_and_budgets_match("4k", frame, rb, ro, &out_base, &out_opt, MAX_SPP);
    }
}

#[test]
fn parity_edge_cases_non_strip_hostile_nan_inf_and_extreme_budgets() {
    for &n in &[0usize, 1, 2, 3, 5, 63, 64, 65, 127, 128, 129, 513] {
        for &max_spp in &[0u32, 1, 2, 32, MAX_SUPPORTED_SPP, u32::MAX] {
            let clamped = clamp_max_spp(max_spp);
            let mut base = baseline::BaselineScheduler::new(n, max_spp);
            let mut opt = RayJepaTileScheduler::new(n, max_spp);
            let mut out_base = vec![TileBudgetOut::default(); n];
            let mut out_opt = vec![TileBudgetOut::default(); n];
            let mut ev_base = Vec::new();
            let mut ev_opt = Vec::new();

            let tiles: Vec<TileGbufferSummary> = (0..n)
                .map(|i| match i % 8 {
                    0 => TileGbufferSummary {
                        albedo_mean: f32::NAN,
                        normal_var: f32::INFINITY,
                        depth_var: f32::NEG_INFINITY,
                        edge_factor: -5.0,
                        disocclusion_flag: 0xFFFF_FFFF,
                        prev_lum_mean: f32::INFINITY,
                        prev_aces_var: f32::NAN,
                        depth_mean: -1.0,
                    },
                    1 => TileGbufferSummary {
                        albedo_mean: 1.0,
                        normal_var: 0.0,
                        depth_var: 0.0,
                        edge_factor: 0.0,
                        disocclusion_flag: GBUF_FLAG_FLAT_EMITTER,
                        prev_lum_mean: 20.0,
                        prev_aces_var: 0.0001,
                        depth_mean: 0.25,
                    },
                    2 => TileGbufferSummary {
                        albedo_mean: 0.7,
                        normal_var: 0.3,
                        depth_var: 0.1,
                        edge_factor: 0.9,
                        disocclusion_flag: GBUF_FLAG_DISOCCLUDED | GBUF_FLAG_SPECULAR,
                        prev_lum_mean: 0.8,
                        prev_aces_var: 0.25,
                        depth_mean: 0.4,
                    },
                    _ => TileGbufferSummary {
                        albedo_mean: 0.4 + 0.1 * ((i % 4) as f32),
                        normal_var: 0.015,
                        depth_var: 0.005,
                        edge_factor: 0.06,
                        disocclusion_flag: if i % 11 == 0 {
                            GBUF_FLAG_PREV_CLAMPED
                        } else {
                            0
                        },
                        prev_lum_mean: 0.5,
                        prev_aces_var: 0.012,
                        depth_mean: 0.6,
                    },
                })
                .collect();

            for (epoch, &(flux, avg)) in [
                (1.0f32, 4.0f32),
                (3.6, 4.0),
                (1.0 / 3.6, 4.0),
                (f32::NAN, f32::NAN),
                (0.0, 0.0),
                (1.0, 1.0e9),
            ]
            .iter()
            .enumerate()
            {
                let act = FrameAction::from_deltas(0.05, -0.02, 0.01, 0.03, -0.01, flux);
                let rb = base.schedule_with_events(
                    epoch as u64,
                    &tiles,
                    act,
                    avg,
                    &mut out_base,
                    4,
                    &mut ev_base,
                );
                let ro = opt.schedule_with_events(
                    epoch as u64,
                    &tiles,
                    act,
                    avg,
                    &mut out_opt,
                    4,
                    &mut ev_opt,
                );
                assert_reports_and_budgets_match(
                    &format!("edge_n{n}_m{max_spp}"),
                    epoch,
                    rb,
                    ro,
                    &out_base,
                    &out_opt,
                    clamped,
                );
            }
        }
    }
}

#[test]
fn parity_flux_head_and_plucker_ray_query() {
    let mut b_prior = baseline::BaselineFluxScaleSepHead::new();
    let mut o_prior = FluxScaleSepHead::new();
    let mut b_cold = baseline::BaselineFluxScaleSepHead::cold();
    let mut o_cold = FluxScaleSepHead::cold();

    let inputs = [
        ([0.4f32, 0.5, 0.3, 0.6, 0.2, 0.1], 1.0f32),
        ([0.42, 0.49, 0.31, 0.58, 0.21, 0.11], 1.0),
        ([1.51, 1.76, 1.12, 2.09, 0.76, 0.40], 3.6),
        ([0.41, 0.48, 0.31, 0.58, 0.21, 0.11], 1.0 / 3.6),
        ([f32::NAN, f32::INFINITY, 0.0, -1.0e20, 0.2, 0.1], f32::NAN),
        ([0.0; 6], -1.0),
    ];
    for (step, &(z, flux)) in inputs.iter().enumerate() {
        let act = FrameAction::from_deltas(0.05, 0.0, -0.02, 0.01, 0.0, flux);
        let rp_b = b_prior.predict_and_update(z, act);
        let rp_o = o_prior.predict_and_update(z, act);
        let rc_b = b_cold.predict_and_update(z, act);
        let rc_o = o_cold.predict_and_update(z, act);
        for (tag, rb, ro) in [("prior", rp_b, rp_o), ("cold", rc_b, rc_o)] {
            assert!(
                (rb.pred_dir_cos - ro.pred_dir_cos).abs() <= 1e-5,
                "{tag} step {step} cos: {} vs {}",
                rb.pred_dir_cos,
                ro.pred_dir_cos
            );
            assert!(
                (rb.scale_err - ro.scale_err).abs() <= 1e-5,
                "{tag} step {step} scale_err: {} vs {}",
                rb.scale_err,
                ro.scale_err
            );
            let l2_tol = 1.0e-5 * rb.combined_l2.abs().max(1.0);
            assert!(
                (rb.combined_l2 - ro.combined_l2).abs() <= l2_tol,
                "{tag} step {step} l2: {} vs {}",
                rb.combined_l2,
                ro.combined_l2
            );
        }
    }

    let rays = [
        ([1.5f32, -2.25, 3.75], [2.0f32, -4.0, 4.0], -0.016_667f32, 16_200u32),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0, 0),
        ([f32::NAN, 1e8, -1e8], [f32::INFINITY, 1.0, -1.0], f32::NAN, 77),
        ([0.2, 0.3, 0.4], [1.0e-12, 0.0, 0.0], 0.5, 999),
        ([-3.0, 4.0, -5.0], [0.3, -0.4, 0.866], 1.25, 32_399),
    ];
    for &(o, d, dt, idx) in &rays {
        let qb = baseline::plucker_from_origin_dir(o, d, dt, idx);
        let qo = PluckerRayQuery::from_origin_dir(o, d, dt, idx);
        assert_eq!(qo.tile_idx(), qb.tile_idx());
        assert_eq!(qo.delta_t(), qb.delta_t());
        for c in 0..3 {
            assert!((qo.dir()[c] - qb.dir()[c]).abs() <= 1e-5);
            assert!((qo.moment()[c] - qb.moment()[c]).abs() <= 1e-4);
        }
    }
}

#[test]
fn regression_max_spp_halfway_rounding_never_exceeds_max_spp() {
    // Regression test for IEEE-754 half-way rounding + FMA contraction on `alpha * max_score`
    // just below `max_extra_f - 0.5` (especially `max_spp == 2`, where `0.49999997 + 0.5 == 1.0`).
    for &max_spp in &[2u32, 3, 4, 8, 32] {
        let n = 64usize;
        let mut tiles = vec![
            TileGbufferSummary {
                albedo_mean: 0.4,
                normal_var: 0.01,
                depth_var: 0.004,
                edge_factor: 0.04,
                disocclusion_flag: 0,
                prev_lum_mean: 0.4,
                prev_aces_var: 0.01,
                depth_mean: 0.5,
            };
            n
        ];
        // One slightly hotter tile so `max_score` sits right below the `max_extra_f - 0.5` boundary
        // while `diff > 0` triggers Pass 3 increment on the highest-scoring tile.
        tiles[0].normal_var = 0.25;
        tiles[0].edge_factor = 0.6;
        tiles[0].prev_aces_var = 0.08;

        let mut base = baseline::BaselineScheduler::new(n, max_spp);
        let mut opt = RayJepaTileScheduler::new(n, max_spp);
        let mut out_base = vec![TileBudgetOut::default(); n];
        let mut out_opt = vec![TileBudgetOut::default(); n];
        let act = FrameAction::default();

        // Sweep fine `avg_spp_target` values near the boundary where `alpha * max_score` crosses
        // `max_extra_f - 0.5` (including `max_spp = 2` where `extra_budget / score_sum * max_score`
        // approaches `0.5 - 1 ULP`).
        for step in 0..40u32 {
            let avg = 1.0 + (max_spp - 1) as f32 * (0.05 + step as f32 * 0.023);
            let rb = base.schedule(step as u64, &tiles, act, avg, &mut out_base);
            let ro = opt.schedule(step as u64, &tiles, act, avg, &mut out_opt);
            assert_eq!(ro.total_rays, ro.target_rays);
            assert_eq!(ro.total_rays, rb.total_rays);
            let sum: u64 = out_opt.iter().map(|b| b.spp as u64).sum();
            assert_eq!(sum, ro.total_rays);
            for (i, b) in out_opt.iter().enumerate() {
                assert!(
                    b.spp >= 1 && b.spp <= max_spp,
                    "max_spp={max_spp} step={step} avg={avg} tile={i}: spp={} out of [1, {max_spp}]",
                    b.spp
                );
            }
        }
    }

    // Direct exact-boundary construction for `max_spp = 2`: all 64 tiles identical except tile 0
    // has ~1.9999999x score, so at `avg_spp = 1.25` (`extra_budget = 16`), `alpha * max_score`
    // lands right below `0.5` while `diff > 0`.
    let n = 64usize;
    let mut tiles = vec![
        TileGbufferSummary {
            albedo_mean: 0.3,
            normal_var: 0.01,
            depth_var: 0.002,
            edge_factor: 0.05,
            disocclusion_flag: 0,
            prev_lum_mean: 0.3,
            prev_aces_var: 0.01,
            depth_mean: 0.5,
        };
        n
    ];
    tiles[0].albedo_mean = 0.95;
    tiles[0].normal_var = 0.12;
    tiles[0].edge_factor = 0.35;
    tiles[0].prev_aces_var = 0.04;
    let mut opt = RayJepaTileScheduler::new(n, 2);
    let mut out = vec![TileBudgetOut::default(); n];
    for extra in 1..=63usize {
        let avg = 1.0 + (extra as f32) / (n as f32);
        let rep = opt.schedule(extra as u64, &tiles, FrameAction::default(), avg, &mut out);
        assert_eq!(rep.total_rays, rep.target_rays);
        assert_eq!(out.iter().map(|b| b.spp as u64).sum::<u64>(), rep.total_rays);
        assert!(
            out.iter().all(|b| b.spp >= 1 && b.spp <= 2),
            "max_spp=2 extra={extra}: found spp > 2"
        );
    }
}

// ============================================================================
// Matched-Load `--release` Benchmarks (min / p50 / p99, BEFORE vs AFTER)
// ============================================================================
fn measure_us(warmup: usize, runs: usize, mut f: impl FnMut()) -> (f64, f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1.0e6);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let min = samples[0];
    let p50 = samples[samples.len() / 2];
    let p99 = samples[(samples.len() * 99) / 100];
    (min, p50, p99)
}

fn report_bench(name: &str, base: (f64, f64, f64), opt: (f64, f64, f64)) {
    let speedup_p50 = base.1 / opt.1.max(1e-9);
    let speedup_min = base.0 / opt.0.max(1e-9);
    println!(
        "PERF {name:<26} | BEFORE min={:7.2} p50={:7.2} p99={:7.2} us | AFTER min={:7.2} p50={:7.2} p99={:7.2} us | speedup p50={:5.2}x min={:5.2}x",
        base.0, base.1, base.2, opt.0, opt.1, opt.2, speedup_p50, speedup_min
    );
}

#[test]
fn bench_before_vs_after_matched_load() {
    let (warmup, runs) = if cfg!(debug_assertions) {
        (1usize, 3usize)
    } else {
        (12usize, 41usize)
    };

    // 1080p sequence
    let seq_1080 = build_scene_sequence(120, 68, 10);
    let n_1080 = 120 * 68;
    let mut b_1080 = baseline::BaselineScheduler::new(n_1080, 32);
    let mut o_1080 = RayJepaTileScheduler::new(n_1080, 32);
    let mut bud_1080 = vec![TileBudgetOut::default(); n_1080];
    let mut ev_1080 = Vec::with_capacity(16);
    for (f, (t, a)) in seq_1080.iter().take(7).enumerate() {
        b_1080.schedule(f as u64, t, *a, 4.0, &mut bud_1080);
        o_1080.schedule(f as u64, t, *a, 4.0, &mut bud_1080);
    }

    let (t7_1080, a7_1080) = &seq_1080[7];
    let base_1080_steady = measure_us(warmup, runs, || {
        black_box(b_1080.schedule(
            7,
            black_box(t7_1080),
            black_box(*a7_1080),
            black_box(4.0),
            black_box(&mut bud_1080),
        ));
    });
    let opt_1080_steady = measure_us(warmup, runs, || {
        black_box(o_1080.schedule(
            7,
            black_box(t7_1080),
            black_box(*a7_1080),
            black_box(4.0),
            black_box(&mut bud_1080),
        ));
    });
    report_bench("1080p_steady_schedule", base_1080_steady, opt_1080_steady);

    let base_1080_ev = measure_us(warmup, runs, || {
        black_box(b_1080.schedule_with_events(
            7,
            black_box(t7_1080),
            black_box(*a7_1080),
            black_box(4.0),
            black_box(&mut bud_1080),
            16,
            black_box(&mut ev_1080),
        ));
    });
    let opt_1080_ev = measure_us(warmup, runs, || {
        black_box(o_1080.schedule_with_events(
            7,
            black_box(t7_1080),
            black_box(*a7_1080),
            black_box(4.0),
            black_box(&mut bud_1080),
            16,
            black_box(&mut ev_1080),
        ));
    });
    report_bench("1080p_events_schedule", base_1080_ev, opt_1080_ev);

    // 4K sequence
    let seq_4k = build_scene_sequence(240, 135, 10);
    let n_4k = 240 * 135;
    let mut b_4k = baseline::BaselineScheduler::new(n_4k, 32);
    let mut o_4k = RayJepaTileScheduler::new(n_4k, 32);
    let mut bud_4k = vec![TileBudgetOut::default(); n_4k];
    let mut ev_4k = Vec::with_capacity(16);

    // 4K cold start (frame 0)
    let (t0_4k, a0_4k) = &seq_4k[0];
    let base_4k_cold = measure_us(warmup, runs, || {
        b_4k.reset();
        black_box(b_4k.schedule(
            0,
            black_box(t0_4k),
            black_box(*a0_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
        ));
    });
    let opt_4k_cold = measure_us(warmup, runs, || {
        o_4k.reset();
        black_box(o_4k.schedule(
            0,
            black_box(t0_4k),
            black_box(*a0_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
        ));
    });
    report_bench("4k_cold_frame0", base_4k_cold, opt_4k_cold);

    // Advance both 4K schedulers through frames 0..7
    b_4k.reset();
    o_4k.reset();
    for (f, (t, a)) in seq_4k.iter().take(7).enumerate() {
        b_4k.schedule(f as u64, t, *a, 4.0, &mut bud_4k);
        o_4k.schedule(f as u64, t, *a, 4.0, &mut bud_4k);
    }

    // 4K steady frame 7
    let (t7_4k, a7_4k) = &seq_4k[7];
    let base_4k_steady = measure_us(warmup, runs, || {
        black_box(b_4k.schedule(
            7,
            black_box(t7_4k),
            black_box(*a7_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
        ));
    });
    let opt_4k_steady = measure_us(warmup, runs, || {
        black_box(o_4k.schedule(
            7,
            black_box(t7_4k),
            black_box(*a7_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
        ));
    });
    report_bench("4k_steady_schedule", base_4k_steady, opt_4k_steady);

    // 4K events frame 7
    let base_4k_ev = measure_us(warmup, runs, || {
        black_box(b_4k.schedule_with_events(
            7,
            black_box(t7_4k),
            black_box(*a7_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
            16,
            black_box(&mut ev_4k),
        ));
    });
    let opt_4k_ev = measure_us(warmup, runs, || {
        black_box(o_4k.schedule_with_events(
            7,
            black_box(t7_4k),
            black_box(*a7_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
            16,
            black_box(&mut ev_4k),
        ));
    });
    report_bench("4k_events_schedule", base_4k_ev, opt_4k_ev);

    // 4K surge frame 8 (pulse_active = true, non-clean strips)
    let (t8_4k, a8_4k) = &seq_4k[8];
    let base_4k_surge = measure_us(warmup, runs, || {
        black_box(b_4k.schedule(
            8,
            black_box(t8_4k),
            black_box(*a8_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
        ));
    });
    let opt_4k_surge = measure_us(warmup, runs, || {
        black_box(o_4k.schedule(
            8,
            black_box(t8_4k),
            black_box(*a8_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
        ));
    });
    report_bench("4k_surge_schedule", base_4k_surge, opt_4k_surge);

    // 4K decay frame 9 (pulse_active = true + energy drift + gain update)
    let (t9_4k, a9_4k) = &seq_4k[9];
    let base_4k_decay = measure_us(warmup, runs, || {
        black_box(b_4k.schedule(
            9,
            black_box(t9_4k),
            black_box(*a9_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
        ));
    });
    let opt_4k_decay = measure_us(warmup, runs, || {
        black_box(o_4k.schedule(
            9,
            black_box(t9_4k),
            black_box(*a9_4k),
            black_box(4.0),
            black_box(&mut bud_4k),
        ));
    });
    report_bench("4k_decay_schedule", base_4k_decay, opt_4k_decay);

    // 4K encode_budgets_le_bytes
    let mut enc_buf = Vec::with_capacity(n_4k * 16);
    let base_enc = measure_us(warmup, runs, || {
        baseline::encode_budgets_le_bytes(black_box(&bud_4k), black_box(&mut enc_buf));
    });
    let opt_enc = measure_us(warmup, runs, || {
        RayJepaTileScheduler::encode_budgets_le_bytes(black_box(&bud_4k), black_box(&mut enc_buf));
    });
    report_bench("4k_encode_budgets_le", base_enc, opt_enc);

    // 4K PluckerRayQuery batch
    let origins: Vec<[f32; 3]> = (0..n_4k)
        .map(|i| [i as f32 * 0.001, -1.5, 2.25])
        .collect();
    let dirs: Vec<[f32; 3]> = (0..n_4k)
        .map(|i| [0.2 + (i % 7) as f32 * 0.1, -0.4, 0.85])
        .collect();
    let mut plucker_out = vec![PluckerRayQuery::default(); n_4k];
    let base_plucker = measure_us(warmup, runs, || {
        for i in 0..n_4k {
            plucker_out[i] = baseline::plucker_from_origin_dir(
                black_box(origins[i]),
                black_box(dirs[i]),
                -0.016,
                i as u32,
            );
        }
        black_box(&plucker_out);
    });
    let opt_plucker = measure_us(warmup, runs, || {
        for i in 0..n_4k {
            plucker_out[i] = PluckerRayQuery::from_origin_dir(
                black_box(origins[i]),
                black_box(dirs[i]),
                -0.016,
                i as u32,
            );
        }
        black_box(&plucker_out);
    });
    report_bench("4k_plucker_batch", base_plucker, opt_plucker);

    // 4K FluxScaleSepHead batch
    let flux_act = FrameAction::from_deltas(0.05, 0.0, -0.02, 0.02, 0.0, 1.8);
    let mut bf = baseline::BaselineFluxScaleSepHead::new();
    let mut of = FluxScaleSepHead::new();
    let base_flux = measure_us(warmup, runs, || {
        let mut acc = 0.0f32;
        for i in 0..4096 {
            let s = 0.5 + (i & 31) as f32 * 0.03;
            let r = bf.predict_and_update(
                black_box([s, 0.4, 0.5, 0.3, 0.2, 0.1]),
                black_box(flux_act),
            );
            acc += r.combined_l2;
        }
        black_box(acc);
    });
    let opt_flux = measure_us(warmup, runs, || {
        let mut acc = 0.0f32;
        for i in 0..4096 {
            let s = 0.5 + (i & 31) as f32 * 0.03;
            let r = of.predict_and_update(
                black_box([s, 0.4, 0.5, 0.3, 0.2, 0.1]),
                black_box(flux_act),
            );
            acc += r.combined_l2;
        }
        black_box(acc);
    });
    report_bench("4k_flux_head_batch", base_flux, opt_flux);
}
