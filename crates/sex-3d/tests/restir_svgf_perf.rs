// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests and release micro-benchmarks for `RestirEngine` and `SvgfDenoiser`.

use core::hint::black_box;
use sex_3d::gpu::pack::GpuLight;
use sex_3d::gpu::restir_svgf::{
    evaluate_light_radiance, luminance, Reservoir, RestirConfig, RestirEngine, RestirSurfaceSample,
    SvgfConfig, SvgfDenoiser, SvgfGbufferPixel, RESTIR_INVALID_LIGHT,
};
use sex_3d::math::{Mat4, Vec3};
use std::f32::consts::{FRAC_1_PI, TAU};
use std::time::Instant;

// ============================================================================
// Verbatim `origin/master` (55cd038d4) oracle for parity verification
// ============================================================================
mod oracle {
    use super::*;

    #[inline]
    pub fn pcg_hash(v: u32) -> u32 {
        let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
        (word >> 22) ^ word
    }

    #[inline]
    pub fn rand01(rng: &mut u32) -> f32 {
        *rng = pcg_hash(*rng);
        (*rng as f32) * (1.0 / 4_294_967_296.0)
    }

    #[inline]
    fn lerp(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }

    #[inline]
    fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
        [
            lerp(a[0], b[0], t),
            lerp(a[1], b[1], t),
            lerp(a[2], b[2], t),
        ]
    }

    #[inline]
    fn reproject_world_to_pixel(
        world_pos: Vec3,
        prev_view_proj: &Mat4,
        width: u32,
        height: u32,
    ) -> Option<(f32, f32)> {
        let c = &prev_view_proj.cols;
        let clip_x =
            c[0][0] * world_pos.x + c[1][0] * world_pos.y + c[2][0] * world_pos.z + c[3][0];
        let clip_y =
            c[0][1] * world_pos.x + c[1][1] * world_pos.y + c[2][1] * world_pos.z + c[3][1];
        let clip_z =
            c[0][2] * world_pos.x + c[1][2] * world_pos.y + c[2][2] * world_pos.z + c[3][2];
        let clip_w =
            c[0][3] * world_pos.x + c[1][3] * world_pos.y + c[2][3] * world_pos.z + c[3][3];
        if !clip_w.is_finite() || clip_w <= 1e-6 {
            return None;
        }
        let inv_w = 1.0 / clip_w;
        let ndc_x = clip_x * inv_w;
        let ndc_y = clip_y * inv_w;
        let ndc_z = clip_z * inv_w;
        if !ndc_x.is_finite() || !ndc_y.is_finite() || !ndc_z.is_finite() {
            return None;
        }
        if !(-1.0..=1.0).contains(&ndc_x)
            || !(-1.0..=1.0).contains(&ndc_y)
            || !(-1.0..=1.0).contains(&ndc_z)
        {
            return None;
        }
        let u = ndc_x * 0.5 + 0.5;
        let v = 0.5 - ndc_y * 0.5;
        let px = u * (width as f32) - 0.5;
        let py = v * (height as f32) - 0.5;
        Some((px, py))
    }

    #[inline]
    fn eval_light_radiance(surface: &RestirSurfaceSample, light: &GpuLight) -> [f32; 3] {
        if !surface.valid {
            return [0.0; 3];
        }
        let n = surface.normal;
        let is_sun = light.pos_kind[3] > 0.5;
        let (l_dir, attenuation) = if is_sun {
            let dir = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]).normalize();
            (dir, 1.0)
        } else {
            let light_pos = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]);
            let to_light = light_pos - surface.world_pos;
            let dist_sq = to_light.length_squared();
            let dist = dist_sq.sqrt().max(1e-4);
            let dir = to_light / dist;
            let radius = light.color_radius[3].max(0.0);
            let mut atten = 1.0 / (dist_sq + radius * radius + 1e-4);

            let cos_spot = light.dir_spot[3];
            if cos_spot > -0.99 {
                let spot_dir = Vec3::new(light.dir_spot[0], light.dir_spot[1], light.dir_spot[2]);
                let spot_len = spot_dir.length();
                if spot_len > 1e-4 {
                    let cos_theta = (-dir).dot(spot_dir / spot_len);
                    if cos_theta < cos_spot {
                        atten = 0.0;
                    }
                }
            }
            (dir, atten)
        };

        let n_dot_l = n.dot(l_dir).max(0.0);
        if n_dot_l <= 0.0 || attenuation <= 0.0 {
            return [0.0; 3];
        }
        let factor = n_dot_l * attenuation * FRAC_1_PI;
        [
            surface.albedo[0] * light.color_radius[0] * factor,
            surface.albedo[1] * light.color_radius[1] * factor,
            surface.albedo[2] * light.color_radius[2] * factor,
        ]
    }

    #[inline]
    fn eval_target_pdf(surface: &RestirSurfaceSample, light: &GpuLight) -> f32 {
        luminance(eval_light_radiance(surface, light)).max(0.0)
    }

    pub struct OracleRestir {
        pub config: RestirConfig,
        pub width: u32,
        pub height: u32,
        pub prev_reservoirs: Vec<Reservoir>,
        pub prev_normals: Vec<Vec3>,
        pub prev_depths: Vec<f32>,
        pub prev_view_proj: Option<Mat4>,
        pub frame_index: u32,
    }

    impl OracleRestir {
        pub fn new(config: RestirConfig) -> Self {
            Self {
                config,
                width: 0,
                height: 0,
                prev_reservoirs: Vec::new(),
                prev_normals: Vec::new(),
                prev_depths: Vec::new(),
                prev_view_proj: None,
                frame_index: 0,
            }
        }

        pub fn reset(&mut self) {
            self.width = 0;
            self.height = 0;
            self.prev_reservoirs.clear();
            self.prev_normals.clear();
            self.prev_depths.clear();
            self.prev_view_proj = None;
            self.frame_index = 0;
        }

        #[inline]
        fn geometry_compatible(&self, n0: Vec3, d0: f32, n1: Vec3, d1: f32) -> bool {
            if d0 <= 0.0 || d1 <= 0.0 {
                return false;
            }
            if n0.dot(n1) < self.config.normal_threshold {
                return false;
            }
            let rel_depth = (d0 - d1).abs() / d0.abs().max(1e-3);
            rel_depth <= self.config.depth_threshold
        }

        pub fn step_frame(
            &mut self,
            surfaces: &[RestirSurfaceSample],
            lights: &[GpuLight],
            view_proj: Mat4,
            width: u32,
            height: u32,
            seed: u32,
        ) -> Vec<[f32; 3]> {
            let pixel_count = (width as usize).saturating_mul(height as usize);
            if pixel_count == 0 {
                return Vec::new();
            }
            assert!(surfaces.len() >= pixel_count);
            let light_count = lights.len();
            if light_count == 0 {
                self.width = width;
                self.height = height;
                self.prev_reservoirs = vec![Reservoir::empty(); pixel_count];
                self.prev_normals = surfaces[..pixel_count].iter().map(|s| s.normal).collect();
                self.prev_depths = surfaces[..pixel_count].iter().map(|s| s.depth).collect();
                self.prev_view_proj = Some(view_proj);
                self.frame_index = self.frame_index.wrapping_add(1);
                return vec![[0.0; 3]; pixel_count];
            }

            let inv_source_pdf = light_count as f32;
            let candidates = self.config.initial_candidates.max(1);
            let frame_seed = seed.wrapping_add(self.frame_index.wrapping_mul(1_664_525));

            let mut initial_reservoirs = vec![Reservoir::empty(); pixel_count];
            for idx in 0..pixel_count {
                let surf = &surfaces[idx];
                if !surf.valid {
                    continue;
                }
                let mut rng = pcg_hash((idx as u32) ^ frame_seed.wrapping_mul(747_796_405));
                let mut res = Reservoir::empty();
                for _ in 0..candidates {
                    let u_pick = rand01(&mut rng);
                    let l_idx = ((u_pick * (light_count as f32)) as usize).min(light_count - 1);
                    let p_hat = eval_target_pdf(surf, &lights[l_idx]);
                    let weight = p_hat * inv_source_pdf;
                    let u_accept = rand01(&mut rng);
                    res.update(l_idx as u32, weight, p_hat, u_accept);
                }
                res.finalize();
                if res.is_valid() {
                    res.m = 1;
                }
                initial_reservoirs[idx] = res;
            }

            let mut temporal_reservoirs = initial_reservoirs;
            let can_temporal = self.config.enable_temporal
                && self.prev_view_proj.is_some()
                && self.width == width
                && self.height == height
                && self.prev_reservoirs.len() == pixel_count;

            if can_temporal {
                let prev_vp = self.prev_view_proj.unwrap();
                let m_cap = self.config.temporal_m_cap.max(1);

                for idx in 0..pixel_count {
                    let surf = &surfaces[idx];
                    if !surf.valid {
                        continue;
                    }
                    let Some((px, py)) =
                        reproject_world_to_pixel(surf.world_pos, &prev_vp, width, height)
                    else {
                        continue;
                    };
                    let rx = px.round() as i32;
                    let ry = py.round() as i32;
                    if rx < 0 || ry < 0 || rx >= width as i32 || ry >= height as i32 {
                        continue;
                    }
                    let prev_idx = (ry as usize) * (width as usize) + (rx as usize);
                    let prev_n = self.prev_normals[prev_idx];
                    let prev_d = self.prev_depths[prev_idx];
                    if !self.geometry_compatible(surf.normal, surf.depth, prev_n, prev_d) {
                        continue;
                    }

                    let mut prev_res = self.prev_reservoirs[prev_idx];
                    if prev_res.m == 0 || prev_res.light_idx as usize >= light_count {
                        continue;
                    }
                    prev_res.m = prev_res.m.min(m_cap);

                    let cur_res = temporal_reservoirs[idx];
                    let mut combined = Reservoir::empty();
                    let mut rng = pcg_hash(
                        (idx as u32).wrapping_add(0x9E37_79B9)
                            ^ frame_seed.wrapping_mul(2_246_822_519),
                    );

                    let cur_p_hat = if cur_res.light_idx != RESTIR_INVALID_LIGHT {
                        cur_res.target_pdf
                    } else {
                        0.0
                    };
                    combined.merge(&cur_res, cur_p_hat, rand01(&mut rng));

                    let prev_p_hat = eval_target_pdf(surf, &lights[prev_res.light_idx as usize]);
                    combined.merge(&prev_res, prev_p_hat, rand01(&mut rng));
                    combined.finalize();
                    temporal_reservoirs[idx] = combined;
                }
            }

            let mut current_reservoirs = temporal_reservoirs;
            if self.config.enable_spatial && self.config.spatial_neighbors > 0 {
                let iterations = self.config.spatial_iterations.max(1);
                let mut next_reservoirs = vec![Reservoir::empty(); pixel_count];

                for iter in 0..iterations {
                    let iter_seed = frame_seed.wrapping_add((iter + 1).wrapping_mul(374_761_393));
                    for y in 0..height {
                        for x in 0..width {
                            let idx = (y as usize) * (width as usize) + (x as usize);
                            let surf = &surfaces[idx];
                            if !surf.valid {
                                next_reservoirs[idx] = Reservoir::empty();
                                continue;
                            }

                            let mut rng = pcg_hash((idx as u32) ^ iter_seed);
                            let center_res = current_reservoirs[idx];
                            let mut combined = Reservoir::empty();
                            let center_p_hat = if center_res.light_idx != RESTIR_INVALID_LIGHT {
                                center_res.target_pdf
                            } else {
                                0.0
                            };
                            combined.merge(&center_res, center_p_hat, rand01(&mut rng));

                            let mut accepted_neighbors: Vec<(usize, u32)> =
                                Vec::with_capacity(self.config.spatial_neighbors as usize + 1);
                            accepted_neighbors.push((idx, center_res.m));

                            for _ in 0..self.config.spatial_neighbors {
                                let angle = rand01(&mut rng) * TAU;
                                let radius = rand01(&mut rng).sqrt() * self.config.spatial_radius_px;
                                let nx = (x as f32 + angle.cos() * radius).round() as i32;
                                let ny = (y as f32 + angle.sin() * radius).round() as i32;
                                if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                                    continue;
                                }
                                let n_idx = (ny as usize) * (width as usize) + (nx as usize);
                                if n_idx == idx {
                                    continue;
                                }
                                let n_surf = &surfaces[n_idx];
                                if !n_surf.valid {
                                    continue;
                                }
                                if !self.geometry_compatible(
                                    surf.normal,
                                    surf.depth,
                                    n_surf.normal,
                                    n_surf.depth,
                                ) {
                                    continue;
                                }

                                let n_res = current_reservoirs[n_idx];
                                if n_res.m == 0 || n_res.light_idx as usize >= light_count {
                                    continue;
                                }

                                let p_hat_here =
                                    eval_target_pdf(surf, &lights[n_res.light_idx as usize]);
                                combined.merge(&n_res, p_hat_here, rand01(&mut rng));
                                accepted_neighbors.push((n_idx, n_res.m));
                            }

                            if combined.light_idx != RESTIR_INVALID_LIGHT
                                && (combined.light_idx as usize) < light_count
                            {
                                let winning_light = &lights[combined.light_idx as usize];
                                let mut z: u32 = 0;
                                for &(n_idx, n_m) in &accepted_neighbors {
                                    if eval_target_pdf(&surfaces[n_idx], winning_light) > 1e-8 {
                                        z = z.saturating_add(n_m);
                                    }
                                }
                                combined.finalize_with_z(z);
                            } else {
                                combined.w_y = 0.0;
                            }

                            next_reservoirs[idx] = combined;
                        }
                    }
                    std::mem::swap(&mut current_reservoirs, &mut next_reservoirs);
                }
            }

            let mut shaded = vec![[0.0; 3]; pixel_count];
            for idx in 0..pixel_count {
                let res = &current_reservoirs[idx];
                if !res.is_valid() || (res.light_idx as usize) >= light_count {
                    continue;
                }
                let rad = eval_light_radiance(&surfaces[idx], &lights[res.light_idx as usize]);
                shaded[idx] = [rad[0] * res.w_y, rad[1] * res.w_y, rad[2] * res.w_y];
            }

            self.width = width;
            self.height = height;
            self.prev_reservoirs = current_reservoirs;
            self.prev_normals = surfaces[..pixel_count].iter().map(|s| s.normal).collect();
            self.prev_depths = surfaces[..pixel_count].iter().map(|s| s.depth).collect();
            self.prev_view_proj = Some(view_proj);
            self.frame_index = self.frame_index.wrapping_add(1);
            shaded
        }
    }

    pub struct OracleSvgf {
        pub config: SvgfConfig,
        pub width: u32,
        pub height: u32,
        pub prev_color: Vec<[f32; 3]>,
        pub prev_moments: Vec<[f32; 2]>,
        pub history_len: Vec<u32>,
        pub prev_normal: Vec<Vec3>,
        pub prev_depth: Vec<f32>,
        pub prev_view_proj: Option<Mat4>,
    }

    impl OracleSvgf {
        pub fn new(config: SvgfConfig) -> Self {
            Self {
                config,
                width: 0,
                height: 0,
                prev_color: Vec::new(),
                prev_moments: Vec::new(),
                history_len: Vec::new(),
                prev_normal: Vec::new(),
                prev_depth: Vec::new(),
                prev_view_proj: None,
            }
        }

        pub fn reset(&mut self) {
            self.width = 0;
            self.height = 0;
            self.prev_color.clear();
            self.prev_moments.clear();
            self.history_len.clear();
            self.prev_normal.clear();
            self.prev_depth.clear();
            self.prev_view_proj = None;
        }

        #[inline]
        fn temporal_consistent(&self, n0: Vec3, d0: f32, n1: Vec3, d1: f32) -> bool {
            if d0 <= 0.0 || d1 <= 0.0 {
                return false;
            }
            if n0.dot(n1) < self.config.disocclusion_normal_threshold {
                return false;
            }
            let rel_depth = (d0 - d1).abs() / d0.abs().max(1e-3);
            rel_depth <= self.config.disocclusion_depth_threshold
        }

        pub fn denoise_frame(
            &mut self,
            noisy_color: &[[f32; 3]],
            gbuf: &[SvgfGbufferPixel],
            view_proj: Mat4,
            width: u32,
            height: u32,
        ) -> Vec<[f32; 3]> {
            let pixel_count = (width as usize).saturating_mul(height as usize);
            if pixel_count == 0 {
                return Vec::new();
            }
            let w = width as usize;
            let h = height as usize;

            let mut accum_color = vec![[0.0; 3]; pixel_count];
            let mut accum_moments = vec![[0.0; 2]; pixel_count];
            let mut new_history_len = vec![0u32; pixel_count];

            let has_history = self.prev_view_proj.is_some()
                && self.width == width
                && self.height == height
                && self.prev_color.len() == pixel_count;

            for idx in 0..pixel_count {
                let cur_c = noisy_color[idx];
                let lum = luminance(cur_c).max(0.0);
                let gp = &gbuf[idx];

                if !gp.valid {
                    accum_color[idx] = cur_c;
                    accum_moments[idx] = [lum, lum * lum];
                    new_history_len[idx] = 0;
                    continue;
                }

                let mut reprojected = false;
                if has_history {
                    let prev_vp = self.prev_view_proj.unwrap();
                    if let Some((px, py)) =
                        reproject_world_to_pixel(gp.world_pos, &prev_vp, width, height)
                    {
                        let x0 = px.floor() as i32;
                        let y0 = py.floor() as i32;
                        let fx = (px - x0 as f32).clamp(0.0, 1.0);
                        let fy = (py - y0 as f32).clamp(0.0, 1.0);
                        let taps = [
                            (x0, y0, (1.0 - fx) * (1.0 - fy)),
                            (x0 + 1, y0, fx * (1.0 - fy)),
                            (x0, y0 + 1, (1.0 - fx) * fy),
                            (x0 + 1, y0 + 1, fx * fy),
                        ];

                        let mut w_sum = 0.0f32;
                        let mut c_sum = [0.0f32; 3];
                        let mut m_sum = [0.0f32; 2];
                        let mut h_sum = 0.0f32;

                        for &(tx, ty, tw) in &taps {
                            if tw <= 1e-6
                                || tx < 0
                                || ty < 0
                                || tx >= width as i32
                                || ty >= height as i32
                            {
                                continue;
                            }
                            let tidx = (ty as usize) * w + (tx as usize);
                            let prev_h = self.history_len[tidx];
                            if prev_h == 0 {
                                continue;
                            }
                            if !self.temporal_consistent(
                                gp.normal,
                                gp.depth,
                                self.prev_normal[tidx],
                                self.prev_depth[tidx],
                            ) {
                                continue;
                            }
                            let pc = self.prev_color[tidx];
                            let pm = self.prev_moments[tidx];
                            c_sum[0] += pc[0] * tw;
                            c_sum[1] += pc[1] * tw;
                            c_sum[2] += pc[2] * tw;
                            m_sum[0] += pm[0] * tw;
                            m_sum[1] += pm[1] * tw;
                            h_sum += (prev_h as f32) * tw;
                            w_sum += tw;
                        }

                        if w_sum > 1e-4 {
                            let inv_w = 1.0 / w_sum;
                            let prev_c = [c_sum[0] * inv_w, c_sum[1] * inv_w, c_sum[2] * inv_w];
                            let prev_m = [m_sum[0] * inv_w, m_sum[1] * inv_w];
                            let hist_len = ((h_sum * inv_w).round() as u32)
                                .saturating_add(1)
                                .clamp(1, self.config.max_history_len.max(1));

                            let alpha = (1.0 / (hist_len as f32)).max(self.config.min_alpha);
                            let alpha_m =
                                (1.0 / (hist_len as f32)).max(self.config.min_moments_alpha);

                            accum_color[idx] = lerp3(prev_c, cur_c, alpha);
                            accum_moments[idx] = [
                                lerp(prev_m[0], lum, alpha_m),
                                lerp(prev_m[1], lum * lum, alpha_m),
                            ];
                            new_history_len[idx] = hist_len;
                            reprojected = true;
                        }
                    }
                }

                if !reprojected {
                    accum_color[idx] = cur_c;
                    accum_moments[idx] = [lum, lum * lum];
                    new_history_len[idx] = 1;
                }
            }

            let mut variance = vec![0.0f32; pixel_count];
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let gp = &gbuf[idx];
                    if !gp.valid {
                        continue;
                    }
                    let m = accum_moments[idx];
                    let temp_var = (m[1] - m[0] * m[0]).max(0.0);

                    if new_history_len[idx] < 4 {
                        let mut sum_w = 0.0f32;
                        let mut sum_m1 = 0.0f32;
                        let mut sum_m2 = 0.0f32;
                        for dy in -1i32..=1 {
                            let ny = y as i32 + dy;
                            if ny < 0 || ny >= height as i32 {
                                continue;
                            }
                            for dx in -1i32..=1 {
                                let nx = x as i32 + dx;
                                if nx < 0 || nx >= width as i32 {
                                    continue;
                                }
                                let nidx = (ny as usize) * w + (nx as usize);
                                let ng = &gbuf[nidx];
                                if !ng.valid {
                                    continue;
                                }
                                let wn = gp
                                    .normal
                                    .dot(ng.normal)
                                    .max(0.0)
                                    .powf(self.config.sigma_n);
                                let rel_dz =
                                    (gp.depth - ng.depth).abs() / gp.depth.abs().max(1e-3);
                                let wz = (-rel_dz
                                    / self.config.disocclusion_depth_threshold.max(1e-3))
                                .exp();
                                let weight = wn * wz;
                                if weight > 1e-6 {
                                    let nl = luminance(accum_color[nidx]).max(0.0);
                                    sum_m1 += weight * nl;
                                    sum_m2 += weight * nl * nl;
                                    sum_w += weight;
                                }
                            }
                        }
                        let spatial_var = if sum_w > 1e-6 {
                            let mean = sum_m1 / sum_w;
                            let mean_sq = sum_m2 / sum_w;
                            (mean_sq - mean * mean).max(0.0)
                        } else {
                            temp_var
                        };
                        variance[idx] = spatial_var.max(temp_var);
                    } else {
                        variance[idx] = temp_var;
                    }
                }
            }

            let mut depth_grad = vec![0.0f32; pixel_count];
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    if !gbuf[idx].valid {
                        continue;
                    }
                    let z = gbuf[idx].depth;
                    let gx_l = if x > 0 && gbuf[idx - 1].valid {
                        (z - gbuf[idx - 1].depth).abs()
                    } else {
                        f32::INFINITY
                    };
                    let gx_r = if x + 1 < w && gbuf[idx + 1].valid {
                        (gbuf[idx + 1].depth - z).abs()
                    } else {
                        f32::INFINITY
                    };
                    let gy_u = if y > 0 && gbuf[idx - w].valid {
                        (z - gbuf[idx - w].depth).abs()
                    } else {
                        f32::INFINITY
                    };
                    let gy_d = if y + 1 < h && gbuf[idx + w].valid {
                        (gbuf[idx + w].depth - z).abs()
                    } else {
                        f32::INFINITY
                    };
                    let gx = gx_l.min(gx_r);
                    let gy = gy_u.min(gy_d);
                    let gx_clean = if gx.is_finite() { gx } else { 0.0 };
                    let gy_clean = if gy.is_finite() { gy } else { 0.0 };
                    depth_grad[idx] = gx_clean.max(gy_clean);
                }
            }

            self.width = width;
            self.height = height;
            self.prev_color = accum_color.clone();
            self.prev_moments = accum_moments;
            self.history_len = new_history_len;
            self.prev_normal = gbuf[..pixel_count].iter().map(|g| g.normal).collect();
            self.prev_depth = gbuf[..pixel_count].iter().map(|g| g.depth).collect();
            self.prev_view_proj = Some(view_proj);

            const KERNEL_1D: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
            const GAUSS_3X3: [f32; 3] = [1.0 / 4.0, 1.0 / 2.0, 1.0 / 4.0];

            let mut src_color = accum_color;
            let mut dst_color = vec![[0.0; 3]; pixel_count];
            let mut src_var = variance;
            let mut dst_var = vec![0.0f32; pixel_count];
            let mut filt_var = vec![0.0f32; pixel_count];

            for iter in 0..self.config.atrous_iterations {
                let step = 1i32 << iter;

                for y in 0..h {
                    for x in 0..w {
                        let idx = y * w + x;
                        if !gbuf[idx].valid {
                            filt_var[idx] = 0.0;
                            continue;
                        }
                        let mut v_sum = 0.0f32;
                        let mut w_sum = 0.0f32;
                        for dy in -1i32..=1 {
                            let ny = (y as i32 + dy).clamp(0, height as i32 - 1) as usize;
                            let wy = GAUSS_3X3[(dy + 1) as usize];
                            for dx in -1i32..=1 {
                                let nx = (x as i32 + dx).clamp(0, width as i32 - 1) as usize;
                                let wx = GAUSS_3X3[(dx + 1) as usize];
                                let nidx = ny * w + nx;
                                if gbuf[nidx].valid {
                                    let kw = wx * wy;
                                    v_sum += src_var[nidx] * kw;
                                    w_sum += kw;
                                }
                            }
                        }
                        filt_var[idx] = if w_sum > 0.0 {
                            v_sum / w_sum
                        } else {
                            src_var[idx]
                        };
                    }
                }

                for y in 0..h {
                    for x in 0..w {
                        let idx = y * w + x;
                        let gp = &gbuf[idx];
                        if !gp.valid {
                            dst_color[idx] = src_color[idx];
                            dst_var[idx] = 0.0;
                            continue;
                        }

                        let c0 = src_color[idx];
                        let lum0 = luminance(c0);
                        let sigma_lum = self.config.sigma_l * filt_var[idx].max(0.0).sqrt() + 1e-4;
                        let grad_z = depth_grad[idx];

                        let mut c_sum = [0.0f32; 3];
                        let mut v_sum = 0.0f32;
                        let mut w_sum = 0.0f32;

                        for dy in -2i32..=2 {
                            let ny = y as i32 + dy * step;
                            if ny < 0 || ny >= height as i32 {
                                continue;
                            }
                            let ky = KERNEL_1D[(dy + 2) as usize];
                            for dx in -2i32..=2 {
                                let nx = x as i32 + dx * step;
                                if nx < 0 || nx >= width as i32 {
                                    continue;
                                }
                                let nidx = (ny as usize) * w + (nx as usize);
                                let ng = &gbuf[nidx];
                                if !ng.valid {
                                    continue;
                                }

                                let kw = KERNEL_1D[(dx + 2) as usize] * ky;
                                let weight = if dx == 0 && dy == 0 {
                                    kw
                                } else {
                                    let wn = gp
                                        .normal
                                        .dot(ng.normal)
                                        .max(0.0)
                                        .powf(self.config.sigma_n);
                                    let dist_px = (((dx * step) * (dx * step)
                                        + (dy * step) * (dy * step))
                                        as f32)
                                        .sqrt();
                                    let dz_denom =
                                        self.config.sigma_z.max(1e-4) * (grad_z * dist_px + 1e-3);
                                    let wz = (-(gp.depth - ng.depth).abs() / dz_denom).exp();
                                    let lum_q = luminance(src_color[nidx]);
                                    let wl = (-(lum0 - lum_q).abs() / sigma_lum).exp();
                                    kw * wn * wz * wl
                                };

                                if weight > 1e-8 {
                                    let cq = src_color[nidx];
                                    c_sum[0] += cq[0] * weight;
                                    c_sum[1] += cq[1] * weight;
                                    c_sum[2] += cq[2] * weight;
                                    v_sum += src_var[nidx] * weight * weight;
                                    w_sum += weight;
                                }
                            }
                        }

                        if w_sum > 1e-8 {
                            let inv_w = 1.0 / w_sum;
                            dst_color[idx] =
                                [c_sum[0] * inv_w, c_sum[1] * inv_w, c_sum[2] * inv_w];
                            dst_var[idx] = v_sum * inv_w * inv_w;
                        } else {
                            dst_color[idx] = c0;
                            dst_var[idx] = src_var[idx];
                        }
                    }
                }

                std::mem::swap(&mut src_color, &mut dst_color);
                std::mem::swap(&mut src_var, &mut dst_var);
            }

            src_color
        }
    }
}

// ============================================================================
// Scene builders
// ============================================================================

fn make_camera(eye: Vec3, width: u32, height: u32) -> (Mat4, Vec<Vec3>) {
    let view = Mat4::look_at(eye, Vec3::ZERO, Vec3::Y);
    let aspect = (width as f32) / (height.max(1) as f32);
    let proj = Mat4::perspective(std::f32::consts::FRAC_PI_3, aspect, 0.1, 100.0);
    let vp = proj * view;
    let inv_vp = vp.inverse();

    let mut world_pts = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let u = (x as f32 + 0.5) / (width as f32);
            let v = (y as f32 + 0.5) / (height as f32);
            let ndc_x = u * 2.0 - 1.0;
            let ndc_y = 1.0 - v * 2.0;
            let p_near = inv_vp.transform_point(Vec3::new(ndc_x, ndc_y, -1.0));
            let p_far = inv_vp.transform_point(Vec3::new(ndc_x, ndc_y, 1.0));
            let dir = (p_far - p_near).normalize();
            let t = if dir.z.abs() > 1e-6 {
                -p_near.z / dir.z
            } else {
                0.0
            };
            world_pts.push(p_near + dir * t);
        }
    }
    (vp, world_pts)
}

fn make_svgf_scene(width: u32, height: u32, frame: u32) -> (Mat4, Vec<SvgfGbufferPixel>, Vec<[f32; 3]>) {
    let (vp, world_pts) = make_camera(Vec3::new(0.0, 0.0, 5.0), width, height);
    let n = (width * height) as usize;
    let mut gbuf = Vec::with_capacity(n);
    let mut color = Vec::with_capacity(n);
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let mut rng = oracle::pcg_hash((idx as u32).wrapping_add(frame.wrapping_mul(97_117)));
            let jitter = (oracle::rand01(&mut rng) - 0.5) * 0.4;
            // Invalid sky strip on the outer top-right corner
            if x >= (width * 7) / 8 && y < height / 4 {
                gbuf.push(SvgfGbufferPixel {
                    world_pos: world_pts[idx],
                    normal: Vec3::Z,
                    depth: 0.0,
                    valid: false,
                });
                color.push([0.05, 0.08, 0.14]);
                continue;
            }
            if x < width / 2 {
                // Smoothly curving surface (exercises powf(sigma_n) across all dot products)
                let nx = ((x as f32 / width.max(1) as f32) - 0.25) * 0.8;
                let ny = ((y as f32 / height.max(1) as f32) - 0.5) * 0.8;
                let normal = Vec3::new(nx, ny, 1.0).normalize();
                let depth = 5.0 + 0.35 * ((x as f32) * 0.13).sin() + 0.25 * ((y as f32) * 0.09).cos();
                gbuf.push(SvgfGbufferPixel {
                    world_pos: world_pts[idx],
                    normal,
                    depth,
                    valid: true,
                });
                let base = [0.25, 0.30, 0.35];
                color.push([
                    (base[0] + jitter).max(0.0),
                    (base[1] + jitter * 0.9).max(0.0),
                    (base[2] + jitter * 1.1).max(0.0),
                ]);
            } else {
                // Stepped surface with sharp edge & varying slopes
                let tilt = ((y as f32) * 0.05).sin() * 0.3;
                let normal = Vec3::new(0.6, tilt, 0.8).normalize();
                let depth = 9.0 + (x as f32) * 0.02;
                gbuf.push(SvgfGbufferPixel {
                    world_pos: world_pts[idx],
                    normal,
                    depth,
                    valid: true,
                });
                let base = [0.85, 0.78, 0.70];
                color.push([
                    (base[0] + jitter).max(0.0),
                    (base[1] + jitter * 0.95).max(0.0),
                    (base[2] + jitter * 0.85).max(0.0),
                ]);
            }
        }
    }
    (vp, gbuf, color)
}

fn make_restir_scene(
    width: u32,
    height: u32,
    light_count: usize,
) -> (Mat4, Vec<RestirSurfaceSample>, Vec<GpuLight>) {
    let (vp, world_pts) = make_camera(Vec3::new(0.0, 0.0, 5.0), width, height);
    let mut lights = Vec::with_capacity(light_count);
    for i in 0..light_count {
        let u = i as u32;
        let h1 = oracle::pcg_hash(u * 3 + 1) as f32 / (u32::MAX as f32);
        let h2 = oracle::pcg_hash(u * 3 + 2) as f32 / (u32::MAX as f32);
        let h3 = oracle::pcg_hash(u * 3 + 3) as f32 / (u32::MAX as f32);
        if i % 16 == 0 {
            // Sun light
            lights.push(GpuLight {
                pos_kind: [h1 - 0.5, h2 - 0.5, 1.0, 1.0],
                color_radius: [1.5, 1.4, 1.2, 0.0],
                dir_spot: [0.0, 0.0, -1.0, -1.0],
            });
        } else if i % 8 == 0 {
            // Spot light
            lights.push(GpuLight {
                pos_kind: [(h1 - 0.5) * 6.0, (h2 - 0.5) * 6.0, 2.5, 0.0],
                color_radius: [4.0, 3.2, 2.8, 0.15],
                dir_spot: [0.0, 0.0, -1.0, 0.65],
            });
        } else {
            // Point light
            let power = if i < light_count / 10 { 4.5 } else { 0.25 + h3 * 0.5 };
            lights.push(GpuLight {
                pos_kind: [(h1 - 0.5) * 6.0, (h2 - 0.5) * 6.0, 1.8 + h3, 0.0],
                color_radius: [power, power * 0.9, power * 0.8, 0.1],
                dir_spot: [0.0, 0.0, -1.0, -1.0],
            });
        }
    }

    let mut surfaces = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let valid = !(x >= (width * 7) / 8 && y < height / 4);
            let nx = ((x as f32 / width.max(1) as f32) - 0.5) * 0.4;
            let ny = ((y as f32 / height.max(1) as f32) - 0.5) * 0.4;
            let normal = if x < width / 2 {
                Vec3::new(nx, ny, 1.0).normalize()
            } else {
                Vec3::new(0.25 + nx, ny, 1.0).normalize()
            };
            let depth = if x < width / 2 { 5.0 } else { 5.2 };
            surfaces.push(RestirSurfaceSample {
                world_pos: world_pts[idx],
                normal,
                albedo: [0.75, 0.68, 0.62],
                depth,
                roughness: 0.45,
                valid,
            });
        }
    }
    (vp, surfaces, lights)
}

fn check_rgb_err(got: &[[f32; 3]], exp: &[[f32; 3]], label: &str, max_abs_tol: f32, max_rel_tol: f32) -> (f32, f32) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        for c in 0..3 {
            let gv = g[c];
            let ev = e[c];
            if ev.is_nan() {
                assert!(gv.is_nan(), "{label}[{i}][{c}]: expected NaN, got {gv}");
                continue;
            }
            if ev.is_infinite() {
                assert_eq!(gv, ev, "{label}[{i}][{c}]: expected {ev}, got {gv}");
                continue;
            }
            let abs_err = (gv - ev).abs();
            let rel_err = abs_err / ev.abs().max(1e-3);
            if abs_err > max_abs {
                max_abs = abs_err;
            }
            if rel_err > max_rel {
                max_rel = rel_err;
            }
            assert!(
                abs_err <= max_abs_tol || rel_err <= max_rel_tol,
                "{label}[{i}][{c}]: got={gv} exp={ev} abs_err={abs_err} rel_err={rel_err}"
            );
        }
    }
    (max_abs, max_rel)
}

// ============================================================================
// Parity Tests
// ============================================================================

#[test]
fn svgf_parity_default_and_multiframe_history() {
    let w = 48u32;
    let h = 36u32;
    let cfg = SvgfConfig::default();
    let mut dut = SvgfDenoiser::new(cfg);
    let mut ora = oracle::OracleSvgf::new(cfg);

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    for frame in 0..6u32 {
        let (vp, mut gbuf, mut color) = make_svgf_scene(w, h, frame);
        if frame == 4 {
            // Simulate localized disocclusion patch
            for y in 10..16 {
                for x in 10..16 {
                    let idx = (y * w + x) as usize;
                    gbuf[idx].normal = Vec3::Y;
                    gbuf[idx].depth = 2.5;
                    color[idx] = [1.0, 0.1, 0.2];
                }
            }
        }
        let got = dut.denoise_frame(&color, &gbuf, vp, w, h);
        let exp = ora.denoise_frame(&color, &gbuf, vp, w, h);
        let (ma, mr) = check_rgb_err(&got, &exp, &format!("svgf_f{frame}"), 2e-5, 2e-4);
        worst_abs = worst_abs.max(ma);
        worst_rel = worst_rel.max(mr);

        assert_eq!(dut.history.width, ora.width);
        assert_eq!(dut.history.height, ora.height);
        assert_eq!(dut.history.history_len, ora.history_len);
        assert_eq!(dut.history.prev_view_proj, ora.prev_view_proj);
        check_rgb_err(&dut.history.prev_color, &ora.prev_color, "prev_color", 1e-6, 1e-6);
        assert_eq!(dut.history.prev_moments.len(), ora.prev_moments.len());
        for (i, (gm, em)) in dut.history.prev_moments.iter().zip(ora.prev_moments.iter()).enumerate() {
            assert!((gm[0] - em[0]).abs() <= 1e-6 && (gm[1] - em[1]).abs() <= 1e-6, "moment[{i}]: {gm:?} vs {em:?}");
        }
        assert_eq!(dut.history.prev_normal.len(), ora.prev_normal.len());
        for (i, (gn, en)) in dut.history.prev_normal.iter().zip(ora.prev_normal.iter()).enumerate() {
            assert_eq!(gn.x.to_bits(), en.x.to_bits(), "normal.x[{i}]");
            assert_eq!(gn.y.to_bits(), en.y.to_bits(), "normal.y[{i}]");
            assert_eq!(gn.z.to_bits(), en.z.to_bits(), "normal.z[{i}]");
        }
        assert_eq!(dut.history.prev_depth, ora.prev_depth);
    }
    eprintln!("svgf_parity_default_and_multiframe_history: worst_abs={worst_abs:.3e} worst_rel={worst_rel:.3e}");
}

#[test]
fn svgf_parity_sigma_n_variants() {
    let w = 24u32;
    let h = 24u32;
    let (vp, gbuf, color) = make_svgf_scene(w, h, 3);
    for &sigma_n in &[
        0.0f32, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 16.0, 17.5, 32.0, 64.0, 128.0, 128.5, 256.0,
    ] {
        let cfg = SvgfConfig {
            sigma_n,
            ..Default::default()
        };
        let mut dut = SvgfDenoiser::new(cfg);
        let mut ora = oracle::OracleSvgf::new(cfg);
        let got = dut.denoise_frame(&color, &gbuf, vp, w, h);
        let exp = ora.denoise_frame(&color, &gbuf, vp, w, h);
        let (ma, mr) = check_rgb_err(&got, &exp, &format!("sigma_n={sigma_n}"), 1e-4, 1e-3);
        eprintln!("sigma_n={sigma_n:>5}: max_abs={ma:.3e} max_rel={mr:.3e}");
    }
}

#[test]
fn svgf_parity_edge_cases() {
    let cfg = SvgfConfig::default();
    let mut dut = SvgfDenoiser::new(cfg);
    let mut ora = oracle::OracleSvgf::new(cfg);

    // 0x0
    let (vp0, _) = make_camera(Vec3::new(0.0, 0.0, 5.0), 1, 1);
    assert!(dut.denoise_frame(&[], &[], vp0, 0, 0).is_empty());
    assert!(ora.denoise_frame(&[], &[], vp0, 0, 0).is_empty());

    // 1x1, 1x7, 7x1, 3x3
    for &(w, h) in &[(1u32, 1u32), (1, 7), (7, 1), (3, 3)] {
        let (vp, gbuf, color) = make_svgf_scene(w, h, 1);
        let got = dut.denoise_frame(&color, &gbuf, vp, w, h);
        let exp = ora.denoise_frame(&color, &gbuf, vp, w, h);
        check_rgb_err(&got, &exp, &format!("size_{w}x{h}"), 2e-5, 2e-4);
    }

    // atrous_iterations = 0, 1, 4
    for &iters in &[0u32, 1, 4] {
        let c = SvgfConfig {
            atrous_iterations: iters,
            ..Default::default()
        };
        let mut d = SvgfDenoiser::new(c);
        let mut o = oracle::OracleSvgf::new(c);
        let (vp, gbuf, color) = make_svgf_scene(20, 16, 2);
        let got = d.denoise_frame(&color, &gbuf, vp, 20, 16);
        let exp = o.denoise_frame(&color, &gbuf, vp, 20, 16);
        check_rgb_err(&got, &exp, &format!("atrous_{iters}"), 2e-5, 2e-4);
    }

    // All-invalid G-buffer
    let (vp, mut gbuf, color) = make_svgf_scene(16, 16, 0);
    for g in &mut gbuf {
        g.valid = false;
    }
    let got = dut.denoise_frame(&color, &gbuf, vp, 16, 16);
    let exp = ora.denoise_frame(&color, &gbuf, vp, 16, 16);
    check_rgb_err(&got, &exp, "all_invalid", 0.0, 0.0);

    // NaN / Inf resilience (no panics, outputs finite where oracle is finite)
    let (vp, mut gbuf, mut color) = make_svgf_scene(16, 16, 5);
    color[3] = [f32::NAN, 0.5, 0.5];
    color[19] = [f32::INFINITY, 1.0, 0.2];
    color[35] = [f32::NEG_INFINITY, 0.2, 0.1];
    gbuf[50].depth = f32::NAN;
    gbuf[51].depth = f32::INFINITY;
    gbuf[52].normal = Vec3::new(f32::NAN, 0.0, 1.0);
    let mut d = SvgfDenoiser::new(SvgfConfig::default());
    let mut o = oracle::OracleSvgf::new(SvgfConfig::default());
    let got = d.denoise_frame(&color, &gbuf, vp, 16, 16);
    let exp = o.denoise_frame(&color, &gbuf, vp, 16, 16);
    assert_eq!(got.len(), exp.len());
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        for c in 0..3 {
            if e[c].is_finite() {
                assert!(
                    g[c].is_finite() && ((g[c] - e[c]).abs() <= 2e-4 || ((g[c] - e[c]).abs() / e[c].abs().max(1e-3)) <= 2e-3),
                    "nan_inf[{i}][{c}]: got={} exp={}", g[c], e[c]
                );
            }
        }
    }

    // Reset & resize
    d.reset();
    o.reset();
    let (vp_a, ga, ca) = make_svgf_scene(16, 12, 1);
    let _ = d.denoise_frame(&ca, &ga, vp_a, 16, 12);
    let _ = o.denoise_frame(&ca, &ga, vp_a, 16, 12);
    let (vp_b, gb, cb) = make_svgf_scene(12, 16, 2);
    let got_b = d.denoise_frame(&cb, &gb, vp_b, 12, 16);
    let exp_b = o.denoise_frame(&cb, &gb, vp_b, 12, 16);
    check_rgb_err(&got_b, &exp_b, "resize_12x16", 2e-5, 2e-4);
}

#[test]
fn restir_parity_multiframe_and_edge_cases() {
    let w = 32u32;
    let h = 24u32;
    let (vp, surfaces, lights) = make_restir_scene(w, h, 256);

    for &spatial_neighbors in &[0u32, 5, 20] {
        for &spatial_iters in &[1u32, 2] {
            let cfg = RestirConfig {
                initial_candidates: 16,
                temporal_m_cap: 20,
                spatial_neighbors,
                spatial_radius_px: 10.0,
                enable_temporal: true,
                enable_spatial: spatial_neighbors > 0,
                spatial_iterations: spatial_iters,
                ..Default::default()
            };
            let mut dut = RestirEngine::new(cfg);
            let mut ora = oracle::OracleRestir::new(cfg);

            for frame in 0..4u32 {
                let got = dut.step_frame(&surfaces, &lights, vp, w, h, 77 + frame * 13);
                let exp = ora.step_frame(&surfaces, &lights, vp, w, h, 77 + frame * 13);
                check_rgb_err(
                    &got,
                    &exp,
                    &format!("restir_n{spatial_neighbors}_i{spatial_iters}_f{frame}"),
                    1e-5,
                    1e-5,
                );
                assert_eq!(dut.state.frame_index, ora.frame_index);
                assert_eq!(dut.state.prev_reservoirs.len(), ora.prev_reservoirs.len());
                for (i, (gr, er)) in dut
                    .state
                    .prev_reservoirs
                    .iter()
                    .zip(ora.prev_reservoirs.iter())
                    .enumerate()
                {
                    assert_eq!(gr.light_idx, er.light_idx, "res[{i}].light_idx");
                    assert_eq!(gr.m, er.m, "res[{i}].m");
                    assert!((gr.weight_sum - er.weight_sum).abs() <= 1e-5 * er.weight_sum.abs().max(1.0));
                    assert!((gr.w_y - er.w_y).abs() <= 1e-5 * er.w_y.abs().max(1.0));
                    assert!((gr.target_pdf - er.target_pdf).abs() <= 1e-5 * er.target_pdf.abs().max(1.0));
                }
                assert_eq!(dut.state.prev_depths, ora.prev_depths);
            }
        }
    }

    // Edge cases: 0x0, 1x1, empty lights, all-invalid surfaces, reset/resize
    let mut dut = RestirEngine::new(RestirConfig::default());
    let mut ora = oracle::OracleRestir::new(RestirConfig::default());
    assert!(dut.step_frame(&[], &lights, vp, 0, 0, 1).is_empty());
    assert!(ora.step_frame(&[], &lights, vp, 0, 0, 1).is_empty());

    let (vp1, s1, l1) = make_restir_scene(1, 1, 8);
    let g1 = dut.step_frame(&s1, &l1, vp1, 1, 1, 5);
    let e1 = ora.step_frame(&s1, &l1, vp1, 1, 1, 5);
    check_rgb_err(&g1, &e1, "restir_1x1", 1e-6, 1e-6);

    let g0 = dut.step_frame(&surfaces, &[], vp, w, h, 9);
    let e0 = ora.step_frame(&surfaces, &[], vp, w, h, 9);
    check_rgb_err(&g0, &e0, "restir_0lights", 0.0, 0.0);
    assert_eq!(dut.state.prev_reservoirs.len(), (w * h) as usize);

    let inv_surfaces: Vec<RestirSurfaceSample> = surfaces
        .iter()
        .map(|s| RestirSurfaceSample { valid: false, ..*s })
        .collect();
    let gi = dut.step_frame(&inv_surfaces, &lights, vp, w, h, 11);
    let ei = ora.step_frame(&inv_surfaces, &lights, vp, w, h, 11);
    check_rgb_err(&gi, &ei, "restir_all_invalid", 0.0, 0.0);

    dut.reset();
    ora.reset();
    assert_eq!(dut.state.frame_index, ora.frame_index);
    // Sanity check evaluate_light_radiance still works identically
    let _ = evaluate_light_radiance(&surfaces[0], &lights[0]);
}

// ============================================================================
// Release Micro-Benchmarks
// ============================================================================

fn summarize_ms(mut samples_ns: Vec<u128>) -> (f64, f64, f64) {
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let min = samples_ns[0] as f64 / 1e6;
    let p50 = samples_ns[n / 2] as f64 / 1e6;
    let p99 = samples_ns[((n * 99) / 100).min(n - 1)] as f64 / 1e6;
    (min, p50, p99)
}

#[test]
fn bench_svgf_and_restir_perf() {
    if cfg!(debug_assertions) {
        eprintln!("bench_svgf_and_restir_perf: skipped in debug mode (run with --release)");
        return;
    }

    // --- SVGF 256x256 & 512x512 (cold frame + steady-state frame) ---
    for &(w, h, warmup, iters) in &[(256u32, 256u32, 2usize, 9usize), (512u32, 512u32, 1usize, 5usize)] {
        let (vp, gbuf, color) = make_svgf_scene(w, h, 1);

        // Cold frame (history_len == 1 < 4 -> triggers 3x3 variance boost + 3x A-Trous)
        let mut samples = Vec::with_capacity(iters);
        for i in 0..(warmup + iters) {
            let mut denoiser = SvgfDenoiser::new(SvgfConfig::default());
            let t0 = Instant::now();
            let out = denoiser.denoise_frame(black_box(&color), black_box(&gbuf), black_box(vp), w, h);
            let dt = t0.elapsed().as_nanos();
            black_box(out);
            if i >= warmup {
                samples.push(dt);
            }
        }
        let (mn, p50, p99) = summarize_ms(samples);
        eprintln!("BENCH svgf_cold_{w}x{h}_sigma128     min={mn:7.3}ms  p50={p50:7.3}ms  p99={p99:7.3}ms");

        // Steady-state frame (history_len >= 4 -> temporal + 3x A-Trous, reusing history)
        let mut denoiser = SvgfDenoiser::new(SvgfConfig::default());
        for _ in 0..(4 + warmup) {
            let out = denoiser.denoise_frame(&color, &gbuf, vp, w, h);
            black_box(out);
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let out = denoiser.denoise_frame(black_box(&color), black_box(&gbuf), black_box(vp), w, h);
            let dt = t0.elapsed().as_nanos();
            black_box(out);
            samples.push(dt);
        }
        let (mn, p50, p99) = summarize_ms(samples);
        eprintln!("BENCH svgf_steady_{w}x{h}_sigma128   min={mn:7.3}ms  p50={p50:7.3}ms  p99={p99:7.3}ms");
    }

    // --- SVGF 256x256 non-power-of-2 sigma_n=17.5 ---
    {
        let (w, h, warmup, iters) = (256u32, 256u32, 2usize, 7usize);
        let (vp, gbuf, color) = make_svgf_scene(w, h, 2);
        let mut denoiser = SvgfDenoiser::new(SvgfConfig {
            sigma_n: 17.5,
            ..Default::default()
        });
        for _ in 0..(4 + warmup) {
            let out = denoiser.denoise_frame(&color, &gbuf, vp, w, h);
            black_box(out);
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let out = denoiser.denoise_frame(black_box(&color), black_box(&gbuf), black_box(vp), w, h);
            let dt = t0.elapsed().as_nanos();
            black_box(out);
            samples.push(dt);
        }
        let (mn, p50, p99) = summarize_ms(samples);
        eprintln!("BENCH svgf_steady_{w}x{h}_sigma17.5  min={mn:7.3}ms  p50={p50:7.3}ms  p99={p99:7.3}ms");
    }

    // --- ReSTIR DI 256x256 & 512x512 (256 lights, 32 init, temporal+spatial) ---
    for &(w, h, warmup, iters) in &[(256u32, 256u32, 2usize, 7usize), (512u32, 512u32, 1usize, 5usize)] {
        let (vp, surfaces, lights) = make_restir_scene(w, h, 256);
        let mut engine = RestirEngine::new(RestirConfig::default());
        for f in 0..(2 + warmup as u32) {
            let out = engine.step_frame(&surfaces, &lights, vp, w, h, 100 + f);
            black_box(out);
        }
        let mut samples = Vec::with_capacity(iters);
        for f in 0..iters {
            let t0 = Instant::now();
            let out = engine.step_frame(
                black_box(&surfaces),
                black_box(&lights),
                black_box(vp),
                w,
                h,
                200 + f as u32,
            );
            let dt = t0.elapsed().as_nanos();
            black_box(out);
            samples.push(dt);
        }
        let (mn, p50, p99) = summarize_ms(samples);
        eprintln!("BENCH restir_steady_{w}x{h}_256L     min={mn:7.3}ms  p50={p50:7.3}ms  p99={p99:7.3}ms");
    }
}
