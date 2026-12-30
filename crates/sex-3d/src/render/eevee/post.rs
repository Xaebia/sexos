// SPDX-License-Identifier: GPL-3.0-only
//! EEVEE's screen-space passes over one sample: subsurface scattering,
//! screen-space reflections (and the depth-buffer march refraction uses),
//! depth of field and bloom.
//!
//! Every pass reads a snapshot and writes each pixel (or row) from one
//! worker, so the output never depends on the thread count. Random
//! rotations come from a hash of the pixel and the sample index, so the
//! noise changes per TAA sample and averages out in the accumulation.
use super::hash2;
use crate::math::Vec3;
use crate::render::parallel_for_each;
use crate::render::raster::{ffloor, Layout, RasterCamera, TILE, TILE_PX};
use crate::render::sampling::onb;
use core::f32::consts::TAU;

#[inline]
fn rand01(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Fast `(-x).exp()` for non-negative inputs (`max_abs_err < 2e-7` on
/// `[0, +Inf)`). Preserves exact results for `0`, negative inputs, `NaN`,
/// and `+Inf`.
#[inline(always)]
fn fast_exp_neg(x: f32) -> f32 {
    if !(x > 0.0) {
        return if x == 0.0 { 1.0 } else { (-x).exp() };
    }
    if x >= 87.0 {
        return 0.0;
    }
    const LOG2E: f32 = core::f32::consts::LOG2_E;
    // Exact split of ln(2): LN2_HI has 9 trailing zero mantissa bits so
    // `kf * LN2_HI` is exact in IEEE-754 f32 for all k <= 126.
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let k = (x * LOG2E + 0.5) as i32;
    let kf = k as f32;
    let r = (kf * LN2_HI - x) + kf * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    let pow2 = f32::from_bits(((127 - k) as u32) << 23);
    p * pow2
}

// ---------------------------------------------------------------- SSS

/// A pixel's subsurface part: its scattered irradiance (radiance per unit
/// albedo), the albedo it is multiplied by, and the radius per channel.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SssPx {
    pub irr: Vec3,
    pub albedo: Vec3,
    pub radius: Vec3,
}

/// Blur the subsurface irradiance over the surface (a Gaussian per channel
/// whose width is the radius, taps on a disk in screen space, weighted by
/// their 3D distance so other surfaces do not bleed in) and add it back.
#[allow(clippy::too_many_arguments)]
pub(super) fn subsurface(color: &mut [[f32; 4]], sss: &[SssPx], depth: &[f32], layout: &Layout, cam: &RasterCamera, samples: u32, sample: u32, threads: usize) {
    let taps = samples.clamp(1, 64) as usize;
    let inv_taps = 1.0 / taps as f32;
    // Precompute the unit golden-angle spiral once per pass (zero sqrt/trig
    // inside the per-pixel tap loop, zero accumulated rotation drift).
    let mut spiral = [(0.0f32, 0.0f32); 64];
    for (k, slot) in spiral[..taps].iter_mut().enumerate() {
        let r = ((k as f32 + 0.5) * inv_taps).sqrt();
        let (sa, ca) = (k as f32 * 2.399_963).sin_cos();
        *slot = (ca * r, sa * r);
    }
    let spiral = &spiral[..taps];
    let w_f = layout.w as f32;
    let h_f = layout.h as f32;
    let inv_scale = 1.0 / cam.scale;
    let sample_seed = sample.wrapping_mul(0x51ed_270b);
    let ortho = cam.ortho;
    let (cam_cx, cam_cy) = (cam.cx, cam.cy);

    parallel_for_each(color.chunks_mut(TILE_PX).enumerate(), threads, |(t, col)| {
        let (x0, y0, x1, y1) = layout.tile_rect(t);
        for y in y0..y1 {
            let cy_p = y as f32 + 0.5;
            let row_k = (y % TILE) * TILE;
            for x in x0..x1 {
                let k_local = row_k + x % TILE;
                let i = t * TILE_PX + k_local;
                let s = &sss[i];
                if s.albedo == Vec3::ZERO {
                    continue;
                }
                let rmax = s.radius.max_elem();
                let key_p = depth[i];
                let (p, r_px) = if ortho {
                    let r_px = (rmax * cam.scale).min(64.0);
                    let p = if rmax > 0.0 && r_px >= 0.5 {
                        Vec3::new((x as f32 + 0.5 - cam_cx) * inv_scale, (cam_cy - cy_p) * inv_scale, key_p)
                    } else {
                        Vec3::ZERO
                    };
                    (p, r_px)
                } else {
                    let ik_p = 1.0 / key_p;
                    let kp = ik_p * inv_scale;
                    let p = Vec3::new((x as f32 + 0.5 - cam_cx) * kp, (cam_cy - cy_p) * kp, -ik_p);
                    let dist = p.length().max(1e-4);
                    (p, (rmax * cam.scale / dist).min(64.0))
                };
                let blurred = if rmax > 0.0 && r_px >= 0.5 {
                    let cx_p = x as f32 + 0.5;
                    let sig = s.radius.max(Vec3::splat(rmax * 1e-3)) * 0.5;
                    let inv2 = Vec3::new(0.5 / (sig.x * sig.x), 0.5 / (sig.y * sig.y), 0.5 / (sig.z * sig.z));
                    let h = hash2(x as u32, y as u32, sample_seed);
                    let rot = rand01(h) * TAU;
                    let (sr, cr) = rot.sin_cos();
                    // Fold r_px into the per-pixel rotation basis.
                    let (ax, ay) = (cr * r_px, sr * r_px);
                    if inv2.x == inv2.y && inv2.y == inv2.z {
                        let inv2_u = inv2.x;
                        let mut sum = s.irr;
                        let mut wsum = 1.0f32;
                        for &(ux, uy) in spiral {
                            let qx = cx_p + ux * ax - uy * ay;
                            let qy = cy_p + ux * ay + uy * ax;
                            if !(qx >= 0.0 && qy >= 0.0 && qx < w_f && qy < h_f) {
                                continue;
                            }
                            let (qx_i, qy_i) = (qx as usize, qy as usize);
                            let j = layout.index(qx_i, qy_i);
                            let q = &sss[j];
                            if q.albedo == Vec3::ZERO {
                                continue;
                            }
                            let key_q = depth[j];
                            let d2 = if ortho {
                                let dx = (qx_i as f32 - x as f32) * inv_scale;
                                let dy = (y as f32 - qy_i as f32) * inv_scale;
                                let dz = key_q - p.z;
                                dx * dx + dy * dy + dz * dz
                            } else {
                                let ik_q = 1.0 / key_q;
                                let kq = ik_q * inv_scale;
                                let dx = (qx_i as f32 + 0.5 - cam_cx) * kq - p.x;
                                let dy = (cam_cy - (qy_i as f32 + 0.5)) * kq - p.y;
                                let dz = -ik_q - p.z;
                                dx * dx + dy * dy + dz * dz
                            };
                            let e = d2 * inv2_u;
                            if e >= 87.0 {
                                continue;
                            }
                            let w = fast_exp_neg(e);
                            sum += q.irr * w;
                            wsum += w;
                        }
                        sum * (1.0 / wsum)
                    } else {
                        let mut sum = s.irr;
                        let mut wsum = Vec3::ONE;
                        for &(ux, uy) in spiral {
                            let qx = cx_p + ux * ax - uy * ay;
                            let qy = cy_p + ux * ay + uy * ax;
                            if !(qx >= 0.0 && qy >= 0.0 && qx < w_f && qy < h_f) {
                                continue;
                            }
                            let (qx_i, qy_i) = (qx as usize, qy as usize);
                            let j = layout.index(qx_i, qy_i);
                            let q = &sss[j];
                            if q.albedo == Vec3::ZERO {
                                continue;
                            }
                            let key_q = depth[j];
                            let d2 = if ortho {
                                let dx = (qx_i as f32 - x as f32) * inv_scale;
                                let dy = (y as f32 - qy_i as f32) * inv_scale;
                                let dz = key_q - p.z;
                                dx * dx + dy * dy + dz * dz
                            } else {
                                let ik_q = 1.0 / key_q;
                                let kq = ik_q * inv_scale;
                                let dx = (qx_i as f32 + 0.5 - cam_cx) * kq - p.x;
                                let dy = (cam_cy - (qy_i as f32 + 0.5)) * kq - p.y;
                                let dz = -ik_q - p.z;
                                dx * dx + dy * dy + dz * dz
                            };
                            let e0 = d2 * inv2.x;
                            let e1 = d2 * inv2.y;
                            let e2 = d2 * inv2.z;
                            if e0 >= 87.0 && e1 >= 87.0 && e2 >= 87.0 {
                                continue;
                            }
                            let w = Vec3::new(fast_exp_neg(e0), fast_exp_neg(e1), fast_exp_neg(e2));
                            sum += w.mul_elem(q.irr);
                            wsum += w;
                        }
                        Vec3::new(sum.x / wsum.x, sum.y / wsum.y, sum.z / wsum.z)
                    }
                } else {
                    s.irr
                };
                let add = s.albedo.mul_elem(blurred);
                let c = &mut col[k_local];
                c[0] += add.x;
                c[1] += add.y;
                c[2] += add.z;
            }
        }
    });
}

// ---------------------------------------------------------------- SSR

/// A pixel's reflection: the reflectance of its glossy lobes, the probe
/// light they already received (which a screen-space hit replaces), the
/// world-space normal and the roughness.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SpecPx {
    pub weight: Vec3,
    pub probe: Vec3,
    pub n: Vec3,
    pub rough: f32,
}

/// Screen-space reflection settings.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ssr {
    pub max_roughness: f32,
    pub thickness: f32,
    pub fade: f32,
    pub max_distance: f32,
}

/// March view-space ray `o` + t `d` through the depth buffer. Returns the
/// hit pixel and how much of the hit to trust (screen-edge fade).
#[allow(clippy::too_many_arguments)]
pub(super) fn march(depth: &[f32], layout: &Layout, cam: &RasterCamera, o: Vec3, d: Vec3, max_dist: f32, thickness: f32, fade: f32, jit: f32) -> Option<(usize, usize, f32)> {
    // Clip the ray to the near plane.
    let mut len = max_dist;
    if !cam.ortho && d.z > 0.0 {
        len = len.min((-cam.near - o.z) / d.z * 0.999);
    }
    if !(len > 1e-5) {
        return None;
    }
    let (sx0, sy0, k0) = cam.project(o)?;
    let (sx1, sy1, k1) = cam.project(o + d * len)?;
    let (w, h) = (layout.w as f32, layout.h as f32);
    // Clip the screen segment to the frame (keys stay linear in screen space).
    let mut tmax = 1.0f32;
    let dx0 = sx1 - sx0;
    if dx0 > 0.0 && sx1 > w {
        tmax = tmax.min((w - sx0) / dx0);
    } else if dx0 < 0.0 && sx1 < 0.0 {
        tmax = tmax.min(-sx0 / dx0);
    }
    let dy0 = sy1 - sy0;
    if dy0 > 0.0 && sy1 > h {
        tmax = tmax.min((h - sy0) / dy0);
    } else if dy0 < 0.0 && sy1 < 0.0 {
        tmax = tmax.min(-sy0 / dy0);
    }
    if !(tmax > 0.0) {
        return None;
    }
    let (dsx, dsy, dk) = (dx0 * tmax, dy0 * tmax, (k1 - k0) * tmax);
    let len_px = dsx.abs().max(dsy.abs());
    // Steps of about 3 pixels, 8 to 64 of them.
    let span = (len_px / 3.0).clamp(8.0, 64.0) as usize;
    let edge_scale = if cam.ortho { 50.0 } else { 0.05 };
    let inv_fade_w = 1.0 / (fade * w).max(1e-3);
    let inv_fade_h = 1.0 / (fade * h).max(1e-3);
    // The depth key at a screen position: bilinear between pixel centres
    // (exact on planes, so a ray leaving a surface at a grazing angle does
    // not hit the pixel it starts on), nearest across depth edges.
    let key_at = |x: f32, y: f32, px: usize, py: usize| -> f32 {
        let k = depth[layout.index(px, py)];
        if k == f32::NEG_INFINITY {
            return k;
        }
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (ffloor(fx), ffloor(fy));
        if x0 < 0.0 || y0 < 0.0 || x0 + 1.0 >= w || y0 + 1.0 >= h {
            return k;
        }
        let (ix, iy) = (x0 as usize, y0 as usize);
        let j0 = layout.index(ix, iy);
        let (q0, q1, q2, q3) = if (ix & (TILE - 1)) != (TILE - 1) && (iy & (TILE - 1)) != (TILE - 1) {
            (depth[j0], depth[j0 + 1], depth[j0 + TILE], depth[j0 + TILE + 1])
        } else {
            (depth[j0], depth[layout.index(ix + 1, iy)], depth[layout.index(ix, iy + 1)], depth[layout.index(ix + 1, iy + 1)])
        };
        let lo = q0.min(q1).min(q2).min(q3);
        let hi = q0.max(q1).max(q2).max(q3);
        if lo == f32::NEG_INFINITY || (hi - lo).abs() > edge_scale * k.abs().max(1e-6) {
            return k;
        }
        let (tx, ty) = (fx - x0, fy - y0);
        let a = q0 * (1.0 - tx) + q1 * tx;
        let b = q2 * (1.0 - tx) + q3 * tx;
        a * (1.0 - ty) + b * ty
    };
    let test = |x: f32, y: f32, k: f32, dz: f32, slack: f32| -> Option<(bool, usize, usize)> {
        if !(x >= 0.0 && y >= 0.0 && x < w && y < h) {
            return None;
        }
        let (px, py) = (x as usize, y as usize);
        let ks = key_at(x, y, px, py);
        if ks == f32::NEG_INFINITY {
            return Some((false, px, py));
        }
        let behind = k < ks && dz - cam.depth_of(ks) < slack;
        Some((behind, px, py))
    };
    // Start a pixel away from the origin.
    let t0 = (1.0 / len_px.max(1e-3)).min(1.0);
    let step_dt = (1.0 - t0) / span as f32;
    let mut prev = t0;
    let mut prev_depth = cam.depth_of(k0 + dk * t0);
    for i in 0..span {
        let t = t0 + step_dt * (i as f32 + jit);
        let (x, y, k) = (sx0 + dsx * t, sy0 + dsy * t, k0 + dk * t);
        // A step can cross more than the thickness: allow what it travelled.
        let dz = cam.depth_of(k);
        let slack = thickness.max((dz - prev_depth).abs() * 1.01);
        prev_depth = dz;
        let (hit, mut hit_px, mut hit_py) = test(x, y, k, dz, slack)?;
        if hit {
            // Refine between the last miss and this hit.
            let (mut a, mut b) = (prev, t);
            let (mut hit_x, mut hit_y) = (x, y);
            for _ in 0..5 {
                let m = 0.5 * (a + b);
                let (mx, my, mk) = (sx0 + dsx * m, sy0 + dsy * m, k0 + dk * m);
                match test(mx, my, mk, cam.depth_of(mk), slack) {
                    Some((true, px, py)) => {
                        b = m;
                        hit_px = px;
                        hit_py = py;
                        hit_x = mx;
                        hit_y = my;
                    }
                    _ => a = m,
                }
            }
            let edge = (hit_x.min(w - hit_x) * inv_fade_w).min(hit_y.min(h - hit_y) * inv_fade_h).clamp(0.0, 1.0);
            return Some((hit_px, hit_py, edge));
        }
        prev = t;
    }
    None
}

/// Replace the probe reflection of glossy pixels by what a ray through the
/// depth buffer hits in `lit` (this sample's lit opaque surfaces).
#[allow(clippy::too_many_arguments)]
pub(super) fn reflections(color: &mut [[f32; 4]], lit: &[[f32; 4]], spec: &[SpecPx], depth: &[f32], normals: &[Vec3], layout: &Layout, cam: &RasterCamera, p: &Ssr, sample: u32, threads: usize) {
    let max_rough = p.max_roughness;
    let inv_rough_fade = 1.0 / (0.1 * max_rough.max(0.01));
    let s1 = sample.wrapping_mul(0x2c1b_3c6d) ^ 0x5bd1_e995;
    let s2 = sample ^ 0xa511_e9b3;
    let ortho = cam.ortho;
    parallel_for_each(color.chunks_mut(TILE_PX).enumerate(), threads, |(t, col)| {
        let (x0, y0, x1, y1) = layout.tile_rect(t);
        for y in y0..y1 {
            let row_k = (y % TILE) * TILE;
            for x in x0..x1 {
                let k = row_k + x % TILE;
                let i = t * TILE_PX + k;
                let s = &spec[i];
                if s.weight == Vec3::ZERO || s.rough > max_rough {
                    continue;
                }
                let rough_fade = ((max_rough - s.rough) * inv_rough_fade).clamp(0.0, 1.0);
                if rough_fade <= 0.0 {
                    continue;
                }
                let key = depth[i];
                if key == f32::NEG_INFINITY {
                    continue;
                }
                let pv = cam.unproject(x, y, key);
                let n = cam.rotate(s.n).normalize();
                let (v, dist) = if ortho {
                    (-Vec3::Z, 1.0)
                } else {
                    let len = pv.length();
                    let inv = if len > 1e-20 { 1.0 / len } else { 0.0 };
                    (if len > 1e-20 { pv * inv } else { Vec3::ZERO }, len)
                };
                let h = hash2(x as u32, y as u32, s1);
                let (u1, u2, jit) = (rand01(h), rand01(h.wrapping_mul(0x9E37_79B9) ^ (h >> 13)), rand01(hash2(y as u32, x as u32, s2)));
                // A GGX microfacet normal (roughness jitter that averages out).
                let a = (s.rough * s.rough).max(1e-4);
                let hn = if a > 2e-3 {
                    let cos_t = ((1.0 - u1) / (1.0 + (a * a - 1.0) * u1)).max(0.0).sqrt();
                    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                    let (tx, ty) = onb(n);
                    let (sp, cp) = (TAU * u2).sin_cos();
                    (tx * (sin_t * cp) + ty * (sin_t * sp) + n * cos_t).normalize()
                } else {
                    n
                };
                let mut r = v - hn * (2.0 * v.dot(hn));
                if r.dot(n) <= 0.0 {
                    r = v - n * (2.0 * v.dot(n));
                }
                let o = pv + n * (dist * 2e-3 + 1e-4);
                let Some((hx, hy, edge)) = march(depth, layout, cam, o, r, p.max_distance, p.thickness, p.fade, jit) else { continue };
                let j = layout.index(hx, hy);
                // Back faces of what we hit are not seen.
                if normals[j].dot(r) > 0.0 {
                    continue;
                }
                let f = edge * rough_fade;
                if f <= 0.0 {
                    continue;
                }
                let hc = lit[j];
                let hit = Vec3::new(hc[0], hc[1], hc[2]);
                let delta = (s.weight.mul_elem(hit) - s.probe) * f;
                let c = &mut col[k];
                c[0] = (c[0] + delta.x).max(0.0);
                c[1] = (c[1] + delta.y).max(0.0);
                c[2] = (c[2] + delta.z).max(0.0);
            }
        }
    });
}

// ---------------------------------------------------------------- DOF

/// Thin-lens depth of field for the gather filter.
#[derive(Clone, Copy, Debug)]
pub(super) struct DofBlur {
    /// Aperture radius times the camera's pixel scale.
    pub r_scale: f32,
    pub focus: f32,
    /// Largest circle of confusion radius in pixels.
    pub max_radius: f32,
}

impl DofBlur {
    /// Circle of confusion radius (pixels) for a depth key.
    #[inline]
    fn coc(&self, cam: &RasterCamera, key: f32) -> f32 {
        let c = if cam.ortho {
            if key == f32::NEG_INFINITY {
                self.max_radius
            } else {
                self.r_scale * (1.0 - cam.depth_of(key) / self.focus).abs()
            }
        } else if key == f32::NEG_INFINITY {
            self.r_scale / self.focus
        } else {
            self.r_scale * (1.0 / self.focus - key).abs()
        };
        c.min(self.max_radius)
    }
}

/// Gather depth of field: every pixel collects the neighbours whose circle
/// of confusion covers it. Out-of-focus foreground spreads over what is
/// behind it; background never spreads over sharper foreground.
pub(super) fn depth_of_field(color: &mut Vec<[f32; 4]>, depth: &[f32], layout: &Layout, cam: &RasterCamera, p: &DofBlur, sample: u32, threads: usize, scratch: &mut Vec<[f32; 4]>) {
    // Circle of confusion and view depth per pixel.
    let mut cd = vec![[0.0f32; 2]; layout.len()];
    parallel_for_each(cd.chunks_mut(TILE_PX).enumerate(), threads, |(t, out)| {
        let base = t * TILE_PX;
        for (k, o) in out.iter_mut().enumerate() {
            let key = depth[base + k];
            *o = [p.coc(cam, key), if key == f32::NEG_INFINITY { f32::INFINITY } else { cam.depth_of(key) }];
        }
    });
    // Largest CoC per tile, dilated over the tiles it can reach.
    let tiles = layout.tiles();
    let tmax: Vec<f32> = (0..tiles).map(|t| cd[t * TILE_PX..(t + 1) * TILE_PX].iter().map(|c| c[0]).fold(0.0, f32::max)).collect();
    let global = tmax.iter().copied().fold(0.0, f32::max);
    if global < 0.5 {
        return;
    }
    let reach = (global / TILE as f32).ceil() as isize + 1;
    let tx_i = layout.tx as isize;
    let ty_i = layout.ty as isize;
    let dil: Vec<f32> = (0..tiles)
        .map(|t| {
            let (tx, ty) = ((t % layout.tx) as isize, (t / layout.tx) as isize);
            let dy0 = (-ty).max(-reach);
            let dy1 = (ty_i - 1 - ty).min(reach);
            let dx0 = (-tx).max(-reach);
            let dx1 = (tx_i - 1 - tx).min(reach);
            let mut m = 0.0f32;
            for dy in dy0..=dy1 {
                let row_off = (ty + dy) as usize * layout.tx;
                let ay = (dy.abs() - 1).max(0);
                for dx in dx0..=dx1 {
                    let c = tmax[row_off + (tx + dx) as usize];
                    let gap = ((dx.abs() - 1).max(0).max(ay) * TILE as isize) as f32;
                    if c >= gap {
                        m = m.max(c);
                    }
                }
            }
            m
        })
        .collect();
    scratch.clear();
    scratch.extend_from_slice(color);
    let src = &scratch[..];
    const RINGS: usize = 3;
    const DIR_COUNT: usize = 8 + 16 + 24;
    // Unit tap directions on the stack (no heap allocation).
    let mut dirs = [(0.0f32, 0.0f32); DIR_COUNT];
    let mut di = 0;
    for ring in 1..=RINGS {
        let count = 8 * ring;
        let step = TAU / count as f32;
        let off = 0.5 * (ring & 1) as f32;
        for j in 0..count {
            let (sa, ca) = ((j as f32 + off) * step).sin_cos();
            dirs[di] = (ca, sa);
            di += 1;
        }
    }
    let w_f = layout.w as f32;
    let h_f = layout.h as f32;
    let sample_seed = sample.wrapping_mul(0x7feb_352d);
    parallel_for_each(color.chunks_mut(TILE_PX).enumerate(), threads, |(t, col)| {
        let r = dil[t];
        if r < 0.5 {
            return;
        }
        let rings = ((r / 4.0).ceil() as usize).clamp(1, RINGS);
        let ntaps = 1 + 4 * rings * (rings + 1);
        let tap_area = r * r / ntaps as f32;
        let inv_rings = 1.0 / rings as f32;
        let (x0, y0, x1, y1) = layout.tile_rect(t);
        for y in y0..y1 {
            let cy_p = y as f32 + 0.5;
            let row_k = (y % TILE) * TILE;
            for x in x0..x1 {
                let k = row_k + x % TILE;
                let i = t * TILE_PX + k;
                let [cc, dc] = cd[i];
                let fg_thresh = dc - 0.02 * dc.min(1e6);
                let h = hash2(x as u32, y as u32, sample_seed);
                let rot = rand01(h) * TAU;
                let rj = rand01(h.wrapping_mul(0x846c_a68b));
                let (mut bg, mut bgw) = ([0.0f32; 4], 0.0f32);
                let (mut fg, mut fgw) = ([0.0f32; 4], 0.0f32);
                let mut add = |q: usize, s: f32| {
                    let [cq, dq] = cd[q];
                    let c = &src[q];
                    if dq < fg_thresh {
                        let cover = (cq - s + 0.5).clamp(0.0, 1.0);
                        if cover > 0.0 {
                            let d = cq.max(0.5);
                            let w = cover * tap_area / (d * d);
                            for ch in 0..4 {
                                fg[ch] += c[ch] * w;
                            }
                            fgw += w;
                        }
                    } else {
                        let ce = if dq > dc { cq.min(cc) } else { cq };
                        let cover = (ce - s + 0.5).clamp(0.0, 1.0);
                        if cover > 0.0 {
                            let d = ce.max(0.5);
                            let w = cover / (d * d);
                            for ch in 0..4 {
                                bg[ch] += c[ch] * w;
                            }
                            bgw += w;
                        }
                    }
                };
                add(i, 0.0);
                let (sr, cr) = rot.sin_cos();
                let cx_p = x as f32 + 0.5;
                let mut di = 0;
                for ring in 1..=rings {
                    let count = 8 * ring;
                    let rad = (ring as f32 - 0.5 + rj) * inv_rings * r;
                    // Fold ring radius into the rotation basis (saves 2 muls/tap).
                    let (ar, br) = (cr * rad, sr * rad);
                    for _ in 0..count {
                        let (ux, uy) = dirs[di];
                        di += 1;
                        let qx = cx_p + ux * ar - uy * br;
                        let qy = cy_p + ux * br + uy * ar;
                        if !(qx >= 0.0 && qy >= 0.0 && qx < w_f && qy < h_f) {
                            continue;
                        }
                        add(layout.index(qx as usize, qy as usize), rad);
                    }
                }
                let alpha = fgw.min(1.0);
                let fgs = if fgw > 0.0 { alpha / fgw } else { 0.0 };
                let bgs = if bgw > 0.0 { (1.0 - alpha) / bgw } else { 0.0 };
                let o = &mut col[k];
                for ch in 0..4 {
                    o[ch] = fg[ch] * fgs + bg[ch] * bgs;
                }
            }
        }
    });
}

// ---------------------------------------------------------------- bloom

/// EEVEE's bloom settings.
#[derive(Clone, Copy, Debug)]
pub(super) struct BloomParams {
    pub threshold: f32,
    pub knee: f32,
    pub radius: f32,
    pub color: Vec3,
    pub intensity: f32,
    pub clamp: f32,
}

#[derive(Default)]
pub(super) struct Img {
    w: usize,
    h: usize,
    px: Vec<Vec3>,
}

impl Img {
    #[inline(always)]
    fn row_setup(&self, y: f32) -> (usize, usize, f32, f32) {
        // Floor of values above -1 without a libm call (exact match to origin/master).
        let fy = y - 0.5;
        let y0 = (fy + 1.0) as isize - 1;
        let ty = fy - y0 as f32;
        let max_y = self.h as isize - 1;
        (y0.clamp(0, max_y) as usize * self.w, (y0 + 1).clamp(0, max_y) as usize * self.w, ty, 1.0 - ty)
    }

    #[inline(always)]
    fn col_setup(&self, x: f32) -> (usize, usize, f32, f32) {
        let fx = x - 0.5;
        let x0 = (fx + 1.0) as isize - 1;
        let tx = fx - x0 as f32;
        let max_x = self.w as isize - 1;
        (x0.clamp(0, max_x) as usize, (x0 + 1).clamp(0, max_x) as usize, tx, 1.0 - tx)
    }

    #[inline(always)]
    fn sample_pre(&self, ra: usize, rb: usize, ty: f32, om_ty: f32, xa: usize, xb: usize, tx: f32, om_tx: f32) -> Vec3 {
        let p = &self.px;
        let a = p[ra + xa] * om_tx + p[ra + xb] * tx;
        let b = p[rb + xa] * om_tx + p[rb + xb] * tx;
        a * om_ty + b * ty
    }

    /// Half size with a separable 4x4 tent (weights 1 2 2 1 each way), into
    /// `out` (its memory is reused between samples).
    fn down_into(&self, out: &mut Img, threads: usize) {
        let (w, h) = (self.w.div_ceil(2).max(1), self.h.div_ceil(2).max(1));
        out.w = w;
        out.h = h;
        out.px.resize(w * h, Vec3::ZERO);
        let sw = self.w;
        let sh = self.h;
        let cl = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
        // Pass 1: horizontal 1-2-2-1 sum from `self.w` down to `w` (full height).
        let mut tmp = vec![Vec3::ZERO; w * sh];
        parallel_for_each(tmp.chunks_mut(w).enumerate(), threads, |(y, dst)| {
            let line = &self.px[y * sw..(y + 1) * sw];
            let interior_end = if sw >= 3 { ((sw - 3) / 2 + 1).min(w) } else { 0 };
            if w > 0 && interior_end > 0 {
                // x = 0 always clamps index -1 to 0.
                let c0 = cl(-1, sw);
                let c1 = cl(0, sw);
                let c2 = cl(1, sw);
                let c3 = cl(2, sw);
                dst[0] = line[c0] + line[c3] + (line[c1] + line[c2]) * 2.0;
                for x in 1..interior_end {
                    let b = 2 * x - 1;
                    dst[x] = line[b] + line[b + 3] + (line[b + 1] + line[b + 2]) * 2.0;
                }
            }
            let tail_start = if interior_end > 0 { interior_end } else { 0 };
            for x in tail_start..w {
                let bx = 2 * x as isize - 1;
                let c0 = cl(bx, sw);
                let c1 = cl(bx + 1, sw);
                let c2 = cl(bx + 2, sw);
                let c3 = cl(bx + 3, sw);
                dst[x] = line[c0] + line[c3] + (line[c1] + line[c2]) * 2.0;
            }
        });
        // Pass 2: vertical 1-2-2-1 sum from `sh` down to `h`, scaled by 1/36.
        parallel_for_each(out.px.chunks_mut(w).enumerate(), threads, |(y, row)| {
            let by = 2 * y as isize - 1;
            let r0 = &tmp[cl(by, sh) * w..][..w];
            let r1 = &tmp[cl(by + 1, sh) * w..][..w];
            let r2 = &tmp[cl(by + 2, sh) * w..][..w];
            let r3 = &tmp[cl(by + 3, sh) * w..][..w];
            for x in 0..w {
                row[x] = (r0[x] + r3[x] + (r1[x] + r2[x]) * 2.0) * (1.0 / 36.0);
            }
        });
    }
}

/// Add bloom (a soft glow of the parts brighter than the threshold) to the
/// sample, as EEVEE's: prefilter with a soft knee, a pyramid of blurs whose
/// depth the radius sets, then add `color * intensity` of it.
pub(super) fn bloom(color: &mut [[f32; 4]], layout: &Layout, p: &BloomParams, threads: usize, levels: &mut Vec<Img>) {
    let (w, h) = (layout.w, layout.h);
    if w < 2 || h < 2 || p.intensity <= 0.0 {
        return;
    }
    let knee = p.knee.max(1e-5);
    let two_knee = 2.0 * knee;
    let inv_4knee = 1.0 / (4.0 * knee + 1e-5);
    let threshold = p.threshold;
    let clamp = p.clamp;
    let maxdim = w.max(h) as f32;
    let logm = maxdim.log2() + p.radius.max(0.0) - 8.0;
    let iters = (logm.floor() as i32).clamp(1, 12) as usize;
    let spread = (0.5 + logm - iters as f32).clamp(0.5, 1.5);
    levels.resize_with(iters + 1, Img::default);
    // Prefiltered at half size (each texel averages 2x2 pixels).
    let prefilter = |c: [f32; 4]| -> Vec3 {
        let mut v = Vec3::new(c[0], c[1], c[2]);
        if !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) {
            return Vec3::ZERO;
        }
        if clamp > 0.0 {
            let m = v.max_elem();
            if m > clamp {
                v = v * (clamp / m);
            }
        }
        let br = v.max_elem();
        let rq = (br - threshold + knee).clamp(0.0, two_knee);
        let rq = rq * rq * inv_4knee;
        let contrib = (rq.max(br - threshold)) / br.max(1e-5);
        v * contrib.max(0.0)
    };
    let half = &mut levels[1];
    let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
    half.w = hw;
    half.h = hh;
    half.px.resize(hw * hh, Vec3::ZERO);
    // TILE (32) is even, so (2x, 2y)..=(2x+1, 2y+1) always share one tile.
    parallel_for_each(half.px.chunks_mut(hw).enumerate(), threads, |(y, row)| {
        let (y0, y1) = (2 * y, (2 * y + 1).min(h - 1));
        let dy = (y1 - y0) * TILE;
        for (x, o) in row.iter_mut().enumerate() {
            let (x0, x1) = (2 * x, (2 * x + 1).min(w - 1));
            let dx = x1 - x0;
            let j0 = layout.index(x0, y0);
            let s = prefilter(color[j0]) + prefilter(color[j0 + dx]) + prefilter(color[j0 + dy]) + prefilter(color[j0 + dy + dx]);
            *o = s * 0.25;
        }
    });
    // Down: level k + 1 is level k halved (stop at 2 pixels).
    let mut n = 2;
    while n <= iters {
        let (a, b) = levels.split_at_mut(n);
        let src = &a[n - 1];
        if src.w < 4 || src.h < 4 {
            break;
        }
        src.down_into(&mut b[0], threads);
        n += 1;
    }
    // Up: each level adds a tent-filtered copy of the one below.
    let d = spread * 0.75;
    for k in (2..n).rev() {
        let (a, b) = levels.split_at_mut(k);
        let (low, high) = (&b[0], &mut a[k - 1]);
        let (hw, sx, sy) = (high.w, low.w as f32 / high.w as f32, low.h as f32 / high.h as f32);
        parallel_for_each(high.px.chunks_mut(hw).enumerate(), threads, |(y, row)| {
            let cy = (y as f32 + 0.5) * sy;
            let (ra0, rb0, ty0, om_ty0) = low.row_setup(cy - d);
            let (ra1, rb1, ty1, om_ty1) = low.row_setup(cy + d);
            for (x, o) in row.iter_mut().enumerate() {
                let cx = (x as f32 + 0.5) * sx;
                let (xa0, xb0, tx0, om_tx0) = low.col_setup(cx - d);
                let (xa1, xb1, tx1, om_tx1) = low.col_setup(cx + d);
                // Tent from four bilinear taps on the diagonals, sharing row setups.
                let s = low.sample_pre(ra0, rb0, ty0, om_ty0, xa0, xb0, tx0, om_tx0)
                    + low.sample_pre(ra0, rb0, ty0, om_ty0, xa1, xb1, tx1, om_tx1)
                    + low.sample_pre(ra1, rb1, ty1, om_ty1, xa0, xb0, tx0, om_tx0)
                    + low.sample_pre(ra1, rb1, ty1, om_ty1, xa1, xb1, tx1, om_tx1);
                *o += s * 0.25;
            }
        });
    }
    if n < 2 {
        return;
    }
    let top = &levels[1];
    let (sx, sy) = (top.w as f32 / w as f32, top.h as f32 / h as f32);
    let tint = p.color * p.intensity;
    parallel_for_each(color.chunks_mut(TILE_PX).enumerate(), threads, |(t, col)| {
        let (x0, y0, x1, y1) = layout.tile_rect(t);
        for y in y0..y1 {
            let (ra, rb, ty, om_ty) = top.row_setup((y as f32 + 0.5) * sy);
            let row_k = (y % TILE) * TILE;
            for x in x0..x1 {
                let (xa, xb, tx, om_tx) = top.col_setup((x as f32 + 0.5) * sx);
                let b = top.sample_pre(ra, rb, ty, om_ty, xa, xb, tx, om_tx).mul_elem(tint);
                let c = &mut col[row_k + x % TILE];
                c[0] += b.x;
                c[1] += b.y;
                c[2] += b.z;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verbatim `origin/master` oracle for `subsurface`.
    #[allow(clippy::too_many_arguments)]
    fn oracle_subsurface(color: &mut [[f32; 4]], sss: &[SssPx], depth: &[f32], layout: &Layout, cam: &RasterCamera, samples: u32, sample: u32) {
        let taps = samples.clamp(1, 64) as usize;
        let pos = |x: usize, y: usize| cam.unproject(x, y, depth[layout.index(x, y)]);
        for t in 0..layout.tiles() {
            let col = &mut color[t * TILE_PX..(t + 1) * TILE_PX];
            let (x0, y0, x1, y1) = layout.tile_rect(t);
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = t * TILE_PX + (y % TILE) * TILE + x % TILE;
                    let s = &sss[i];
                    if s.albedo == Vec3::ZERO {
                        continue;
                    }
                    let rmax = s.radius.max_elem();
                    let p = pos(x, y);
                    let dist = if cam.ortho { 1.0 } else { p.length().max(1e-4) };
                    let r_px = (rmax * cam.scale / dist).min(64.0);
                    let mut sum = s.irr;
                    let mut wsum = Vec3::ONE;
                    if rmax > 0.0 && r_px >= 0.5 {
                        let sig = s.radius.max(Vec3::splat(rmax * 1e-3)) * 0.5;
                        let inv2 = Vec3::new(0.5 / (sig.x * sig.x), 0.5 / (sig.y * sig.y), 0.5 / (sig.z * sig.z));
                        let h = hash2(x as u32, y as u32, sample.wrapping_mul(0x51ed_270b));
                        let rot = rand01(h) * TAU;
                        for k in 0..taps {
                            let u = (k as f32 + 0.5) / taps as f32;
                            let a = rot + k as f32 * 2.399_963;
                            let r = u.sqrt() * r_px;
                            let (qx, qy) = (x as f32 + 0.5 + a.cos() * r, y as f32 + 0.5 + a.sin() * r);
                            if !(qx >= 0.0 && qy >= 0.0 && qx < layout.w as f32 && qy < layout.h as f32) {
                                continue;
                            }
                            let (qx, qy) = (qx as usize, qy as usize);
                            let j = layout.index(qx, qy);
                            let q = &sss[j];
                            if q.albedo == Vec3::ZERO {
                                continue;
                            }
                            let d2 = (pos(qx, qy) - p).length_squared();
                            let w = Vec3::new((-d2 * inv2.x).exp(), (-d2 * inv2.y).exp(), (-d2 * inv2.z).exp());
                            sum += w.mul_elem(q.irr);
                            wsum += w;
                        }
                    }
                    let blurred = Vec3::new(sum.x / wsum.x, sum.y / wsum.y, sum.z / wsum.z);
                    let add = s.albedo.mul_elem(blurred);
                    let c = &mut col[(y % TILE) * TILE + x % TILE];
                    c[0] += add.x;
                    c[1] += add.y;
                    c[2] += add.z;
                }
            }
        }
    }

    /// Verbatim `origin/master` oracle for `march`.
    #[allow(clippy::too_many_arguments)]
    fn oracle_march(depth: &[f32], layout: &Layout, cam: &RasterCamera, o: Vec3, d: Vec3, max_dist: f32, thickness: f32, fade: f32, jit: f32) -> Option<(usize, usize, f32)> {
        let mut len = max_dist;
        if !cam.ortho && d.z > 0.0 {
            len = len.min((-cam.near - o.z) / d.z * 0.999);
        }
        if !(len > 1e-5) {
            return None;
        }
        let (sx0, sy0, k0) = cam.project(o)?;
        let (sx1, sy1, k1) = cam.project(o + d * len)?;
        let (w, h) = (layout.w as f32, layout.h as f32);
        let mut tmax = 1.0f32;
        for (a, b, lim) in [(sx0, sx1, w), (sy0, sy1, h)] {
            let d = b - a;
            if d > 0.0 && b > lim {
                tmax = tmax.min((lim - a) / d);
            } else if d < 0.0 && b < 0.0 {
                tmax = tmax.min(-a / d);
            }
        }
        if !(tmax > 0.0) {
            return None;
        }
        let (sx1, sy1, k1) = (sx0 + (sx1 - sx0) * tmax, sy0 + (sy1 - sy0) * tmax, k0 + (k1 - k0) * tmax);
        let span = ((sx1 - sx0).abs().max((sy1 - sy0).abs()) / 3.0).clamp(8.0, 64.0) as usize;
        let at = |t: f32| (sx0 + (sx1 - sx0) * t, sy0 + (sy1 - sy0) * t, k0 + (k1 - k0) * t);
        let key_at = |x: f32, y: f32| -> f32 {
            let (px, py) = (x as usize, y as usize);
            let k = depth[layout.index(px, py)];
            let (fx, fy) = (x - 0.5, y - 0.5);
            let (x0, y0) = (fx.floor(), fy.floor());
            if k == f32::NEG_INFINITY || x0 < 0.0 || y0 < 0.0 || x0 + 1.0 >= w || y0 + 1.0 >= h {
                return k;
            }
            let (ix, iy) = (x0 as usize, y0 as usize);
            let q = [depth[layout.index(ix, iy)], depth[layout.index(ix + 1, iy)], depth[layout.index(ix, iy + 1)], depth[layout.index(ix + 1, iy + 1)]];
            let (lo, hi) = q.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            if lo == f32::NEG_INFINITY || (hi - lo).abs() > 0.05 * k.abs().max(1e-6) * if cam.ortho { 1e3 } else { 1.0 } {
                return k;
            }
            let (tx, ty) = (fx - x0, fy - y0);
            (q[0] * (1.0 - tx) + q[1] * tx) * (1.0 - ty) + (q[2] * (1.0 - tx) + q[3] * tx) * ty
        };
        let test = |t: f32, slack: f32| -> Option<(bool, usize, usize)> {
            let (x, y, k) = at(t);
            if !(x >= 0.0 && y >= 0.0 && x < w && y < h) {
                return None;
            }
            let (px, py) = (x as usize, y as usize);
            let ks = key_at(x, y);
            if ks == f32::NEG_INFINITY {
                return Some((false, px, py));
            }
            let behind = k < ks && cam.depth_of(k) - cam.depth_of(ks) < slack;
            Some((behind, px, py))
        };
        let len_px = (sx1 - sx0).abs().max((sy1 - sy0).abs()).max(1e-3);
        let t0 = (1.0 / len_px).min(1.0);
        let mut prev = t0;
        let mut prev_depth = cam.depth_of(at(t0).2);
        for i in 0..span {
            let t = t0 + (1.0 - t0) * (i as f32 + jit) / span as f32;
            let dz = cam.depth_of(at(t).2);
            let slack = thickness.max((dz - prev_depth).abs() * 1.01);
            prev_depth = dz;
            let (hit, _, _) = test(t, slack)?;
            if hit {
                let (mut a, mut b) = (prev, t);
                for _ in 0..5 {
                    let m = 0.5 * (a + b);
                    match test(m, slack) {
                        Some((true, _, _)) => b = m,
                        _ => a = m,
                    }
                }
                let (_, px, py) = test(b, slack)?;
                let (x, y, _) = at(b);
                let edge = (x.min(w - x) / (fade * w).max(1e-3)).min(y.min(h - y) / (fade * h).max(1e-3)).clamp(0.0, 1.0);
                return Some((px, py, edge));
            }
            prev = t;
        }
        None
    }

    /// Verbatim `origin/master` oracle for `bloom`.
    fn oracle_bloom(color: &mut [[f32; 4]], layout: &Layout, p: &BloomParams) {
        let (w, h) = (layout.w, layout.h);
        if w < 2 || h < 2 || p.intensity <= 0.0 {
            return;
        }
        let bilinear = |im: &Img, x: f32, y: f32| -> Vec3 {
            let (fx, fy) = (x - 0.5, y - 0.5);
            let (x0, y0) = ((fx + 1.0) as isize - 1, (fy + 1.0) as isize - 1);
            let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
            let xa = x0.clamp(0, im.w as isize - 1) as usize;
            let xb = (x0 + 1).clamp(0, im.w as isize - 1) as usize;
            let ra = y0.clamp(0, im.h as isize - 1) as usize * im.w;
            let rb = (y0 + 1).clamp(0, im.h as isize - 1) as usize * im.w;
            let a = im.px[ra + xa] * (1.0 - tx) + im.px[ra + xb] * tx;
            let b = im.px[rb + xa] * (1.0 - tx) + im.px[rb + xb] * tx;
            a * (1.0 - ty) + b * ty
        };
        let knee = p.knee.max(1e-5);
        let maxdim = w.max(h) as f32;
        let logm = maxdim.log2() + p.radius.max(0.0) - 8.0;
        let iters = (logm.floor() as i32).clamp(1, 12) as usize;
        let spread = (0.5 + logm - iters as f32).clamp(0.5, 1.5);
        let mut levels: Vec<Img> = (0..=iters).map(|_| Img::default()).collect();
        let prefilter = |c: [f32; 4]| -> Vec3 {
            let mut v = Vec3::new(c[0], c[1], c[2]);
            if !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) {
                return Vec3::ZERO;
            }
            if p.clamp > 0.0 {
                let m = v.max_elem();
                if m > p.clamp {
                    v = v * (p.clamp / m);
                }
            }
            let br = v.max_elem();
            let rq = (br - p.threshold + knee).clamp(0.0, 2.0 * knee);
            let rq = rq * rq / (4.0 * knee + 1e-5);
            let contrib = (rq.max(br - p.threshold)) / br.max(1e-5);
            v * contrib.max(0.0)
        };
        let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
        levels[1] = Img { w: hw, h: hh, px: vec![Vec3::ZERO; hw * hh] };
        for y in 0..hh {
            let (y0, y1) = (2 * y, (2 * y + 1).min(h - 1));
            for x in 0..hw {
                let (x0, x1) = (2 * x, (2 * x + 1).min(w - 1));
                let s = prefilter(color[layout.index(x0, y0)]) + prefilter(color[layout.index(x1, y0)]) + prefilter(color[layout.index(x0, y1)]) + prefilter(color[layout.index(x1, y1)]);
                levels[1].px[y * hw + x] = s * 0.25;
            }
        }
        let mut n = 2;
        while n <= iters {
            let (a, b) = levels.split_at_mut(n);
            let src = &a[n - 1];
            if src.w < 4 || src.h < 4 {
                break;
            }
            let (dw, dh) = (src.w.div_ceil(2).max(1), src.h.div_ceil(2).max(1));
            let cl = |v: isize, m: usize| v.clamp(0, m as isize - 1) as usize;
            const WT: [f32; 4] = [1.0, 2.0, 2.0, 1.0];
            let mut px = vec![Vec3::ZERO; dw * dh];
            for y in 0..dh {
                let rows: [usize; 4] = core::array::from_fn(|k| cl(2 * y as isize - 1 + k as isize, src.h) * src.w);
                for x in 0..dw {
                    let cols: [usize; 4] = core::array::from_fn(|k| cl(2 * x as isize - 1 + k as isize, src.w));
                    let mut s = Vec3::ZERO;
                    for (r, wy) in rows.iter().zip(WT) {
                        let line = &src.px[*r..];
                        s += (line[cols[0]] + line[cols[3]] + (line[cols[1]] + line[cols[2]]) * 2.0) * wy;
                    }
                    px[y * dw + x] = s * (1.0 / 36.0);
                }
            }
            b[0] = Img { w: dw, h: dh, px };
            n += 1;
        }
        for k in (2..n).rev() {
            let (a, b) = levels.split_at_mut(k);
            let (low, high) = (&b[0], &mut a[k - 1]);
            let (hw, sx, sy) = (high.w, low.w as f32 / high.w as f32, low.h as f32 / high.h as f32);
            let d = spread * 0.75;
            for y in 0..high.h {
                for x in 0..hw {
                    let (cx, cy) = ((x as f32 + 0.5) * sx, (y as f32 + 0.5) * sy);
                    let s = bilinear(low, cx - d, cy - d) + bilinear(low, cx + d, cy - d) + bilinear(low, cx - d, cy + d) + bilinear(low, cx + d, cy + d);
                    high.px[y * hw + x] += s * 0.25;
                }
            }
        }
        let top = &levels[1];
        let (sx, sy) = (top.w as f32 / w as f32, top.h as f32 / h as f32);
        let tint = p.color * p.intensity;
        for t in 0..layout.tiles() {
            let col = &mut color[t * TILE_PX..(t + 1) * TILE_PX];
            let (x0, y0, x1, y1) = layout.tile_rect(t);
            for y in y0..y1 {
                for x in x0..x1 {
                    let b = bilinear(top, (x as f32 + 0.5) * sx, (y as f32 + 0.5) * sy).mul_elem(tint);
                    let c = &mut col[(y % TILE) * TILE + x % TILE];
                    c[0] += b.x;
                    c[1] += b.y;
                    c[2] += b.z;
                }
            }
        }
    }

    fn test_cam(w: u32, h: u32, ortho: bool) -> RasterCamera {
        RasterCamera {
            eye: Vec3::ZERO,
            right: Vec3::X,
            up: Vec3::Y,
            back: Vec3::Z,
            ortho,
            scale: if ortho { 20.0 } else { h as f32 },
            cx: w as f32 * 0.5,
            cy: h as f32 * 0.5,
            near: 0.1,
            width: w,
            height: h,
        }
    }

    #[test]
    fn fast_exp_neg_matches_libm() {
        let mut worst_abs = 0.0f32;
        let mut worst_rel = 0.0f32;
        for i in 0..=8699 {
            let x = i as f32 * 0.01;
            let got = fast_exp_neg(x);
            let want = (-x).exp();
            let err = (got - want).abs();
            worst_abs = worst_abs.max(err);
            if want > 1e-30 {
                worst_rel = worst_rel.max(err / want);
            }
        }
        assert!(worst_abs < 5e-7, "worst_abs={worst_abs}");
        assert!(worst_rel < 1e-6, "worst_rel={worst_rel}");
        assert_eq!(fast_exp_neg(0.0), 1.0);
        assert_eq!(fast_exp_neg(-0.0), 1.0);
        assert_eq!(fast_exp_neg(87.0), 0.0);
        assert_eq!(fast_exp_neg(f32::INFINITY), 0.0);
        assert!(fast_exp_neg(f32::NAN).is_nan());
        assert!((fast_exp_neg(-1.0) - 1.0f32.exp()).abs() < 1e-6);
    }

    #[test]
    fn subsurface_parity_and_edges() {
        for (w, h, ortho, uniform, taps) in [
            (1, 1, false, false, 16),
            (1, 1, true, true, 1),
            (40, 36, false, false, 64),
            (40, 36, false, true, 32),
            (40, 36, true, false, 24),
            (40, 36, true, true, 1),
        ] {
            let layout = Layout::new(w, h);
            let cam = test_cam(w as u32, h as u32, ortho);
            let mut sss = vec![SssPx::default(); layout.len()];
            let mut depth = vec![f32::NEG_INFINITY; layout.len()];
            for y in 0..h {
                for x in 0..w {
                    let i = layout.index(x, y);
                    let d = if ortho { -3.0 - (x as f32) * 0.02 } else { 1.0 / (3.0 + (x as f32) * 0.03) };
                    depth[i] = d;
                    let radius = if x == 0 && y == 0 {
                        Vec3::ZERO
                    } else if uniform {
                        Vec3::splat(0.35)
                    } else {
                        Vec3::new(0.45, 0.2, 0.08)
                    };
                    let irr = Vec3::new((x as f32 + 1.0) * 0.05, (y as f32 + 1.0) * 0.03, ((x ^ y) as f32) * 0.02);
                    sss[i] = SssPx { irr, albedo: Vec3::new(0.8, 0.7, 0.6), radius };
                }
            }
            let base = vec![[0.1f32, 0.1, 0.1, 1.0]; layout.len()];
            let mut got = base.clone();
            let mut got_mt = base.clone();
            let mut want = base;
            subsurface(&mut got, &sss, &depth, &layout, &cam, taps, 3, 1);
            subsurface(&mut got_mt, &sss, &depth, &layout, &cam, taps, 3, 3);
            oracle_subsurface(&mut want, &sss, &depth, &layout, &cam, taps, 3);
            assert_eq!(got, got_mt, "thread determinism {w}x{h}");
            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(&want) {
                for ch in 0..4 {
                    worst = worst.max((a[ch] - b[ch]).abs());
                }
            }
            // Discontinuous XOR irradiance can flip a tap across a 1-ULP integer boundary.
            assert!(worst < 5e-4, "{w}x{h} ortho={ortho} uniform={uniform} taps={taps}: worst={worst}");
        }
        // Smooth irradiance field: tight numerical parity (< 1e-5).
        let (w, h) = (36, 36);
        let layout = Layout::new(w, h);
        let cam = test_cam(w as u32, h as u32, false);
        let mut sss = vec![SssPx::default(); layout.len()];
        let mut depth = vec![f32::NEG_INFINITY; layout.len()];
        for y in 0..h {
            for x in 0..w {
                let i = layout.index(x, y);
                depth[i] = 1.0 / (3.0 + (x as f32) * 0.01 + (y as f32) * 0.01);
                let irr = Vec3::new(0.2 + x as f32 * 0.005, 0.3 + y as f32 * 0.004, 0.1 + (x + y) as f32 * 0.002);
                sss[i] = SssPx { irr, albedo: Vec3::new(0.8, 0.7, 0.6), radius: Vec3::new(0.45, 0.2, 0.08) };
            }
        }
        let base = vec![[0.1f32, 0.1, 0.1, 1.0]; layout.len()];
        let mut got = base.clone();
        let mut want = base;
        subsurface(&mut got, &sss, &depth, &layout, &cam, 64, 3, 1);
        oracle_subsurface(&mut want, &sss, &depth, &layout, &cam, 64, 3);
        let mut worst = 0.0f32;
        for (a, b) in got.iter().zip(&want) {
            for ch in 0..4 {
                worst = worst.max((a[ch] - b[ch]).abs());
            }
        }
        // Single-tap 1-ULP rounding across an integer pixel center shifts by
        // at most ~0.005 * 0.8 / 64 ≈ 3e-5.
        assert!(worst < 5e-5, "smooth subsurface worst={worst}");

        // Constant irradiance with varying 3D depth: isolates weight/exp parity (< 1e-6).
        let mut sss_c = sss;
        for p in &mut sss_c {
            if p.albedo != Vec3::ZERO {
                p.irr = Vec3::new(0.4, 0.25, 0.15);
            }
        }
        let mut got_c = vec![[0.1f32, 0.1, 0.1, 1.0]; layout.len()];
        let mut want_c = got_c.clone();
        subsurface(&mut got_c, &sss_c, &depth, &layout, &cam, 64, 3, 1);
        oracle_subsurface(&mut want_c, &sss_c, &depth, &layout, &cam, 64, 3);
        let mut worst_c = 0.0f32;
        for (a, b) in got_c.iter().zip(&want_c) {
            for ch in 0..4 {
                worst_c = worst_c.max((a[ch] - b[ch]).abs());
            }
        }
        assert!(worst_c < 1e-6, "constant-irradiance subsurface worst={worst_c}");
    }

    #[test]
    fn march_parity_across_tile_seams_and_ortho() {
        for ortho in [false, true] {
            let (w, h) = (68, 40);
            let layout = Layout::new(w, h);
            let cam = test_cam(w as u32, h as u32, ortho);
            let mut depth = vec![f32::NEG_INFINITY; layout.len()];
            for y in 0..h {
                for x in 0..w {
                    let i = layout.index(x, y);
                    depth[i] = if x > 30 && x < 45 && y > 10 && y < 30 {
                        if ortho { -2.5 } else { 1.0 / 2.5 }
                    } else if ortho {
                        -6.0
                    } else {
                        1.0 / 6.0
                    };
                }
            }
            for oy in [-0.4f32, 0.0, 0.3] {
                for dx in [-0.5f32, 0.0, 0.5, 0.9] {
                    let o = Vec3::new(-0.8, oy, -4.0);
                    let d = Vec3::new(dx, 0.1, 0.6).normalize();
                    let a = march(&depth, &layout, &cam, o, d, 10.0, 0.4, 0.1, 0.35);
                    let b = oracle_march(&depth, &layout, &cam, o, d, 10.0, 0.4, 0.1, 0.35);
                    assert_eq!(a.map(|v| (v.0, v.1)), b.map(|v| (v.0, v.1)), "ortho={ortho} oy={oy} dx={dx}: {a:?} vs {b:?}");
                    if let (Some(va), Some(vb)) = (a, b) {
                        assert!((va.2 - vb.2).abs() < 1e-5, "{va:?} vs {vb:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn bloom_spreads_a_bright_pixel_and_keeps_dim_ones() {
        let layout = Layout::new(64, 64);
        let mut c = vec![[0.1f32, 0.1, 0.1, 1.0]; layout.len()];
        c[layout.index(32, 32)] = [500.0, 500.0, 500.0, 1.0];
        let p = BloomParams { threshold: 0.8, knee: 0.5, radius: 6.5, color: Vec3::ONE, intensity: 0.05, clamp: 0.0 };
        let mut a = c.clone();
        bloom(&mut a, &layout, &p, 1, &mut Vec::new());
        let mut b = c.clone();
        bloom(&mut b, &layout, &p, 3, &mut Vec::new());
        assert_eq!(a, b);
        assert!(a[layout.index(36, 32)][0] > 0.1 + 1e-3);
        // Far corners get (almost) nothing; the dim pixels stay below threshold.
        assert!((a[layout.index(0, 0)][0] - 0.1).abs() < 0.05);
    }

    #[test]
    fn bloom_matches_oracle_including_odd_sizes_and_nonfinite() {
        for (w, h, clamp) in [(2, 2, 0.0), (17, 13, 0.0), (67, 35, 100.0)] {
            let layout = Layout::new(w, h);
            let mut c = vec![[0.05f32, 0.05, 0.05, 1.0]; layout.len()];
            c[layout.index(w / 2, h / 2)] = [250.0, 120.0, 40.0, 1.0];
            c[layout.index(0, 0)] = [f32::NAN, 10.0, f32::INFINITY, 1.0];
            let p = BloomParams { threshold: 0.8, knee: 0.5, radius: 6.5, color: Vec3::new(1.0, 0.9, 0.8), intensity: 0.15, clamp };
            let mut got = c.clone();
            let mut want = c;
            bloom(&mut got, &layout, &p, 1, &mut Vec::new());
            oracle_bloom(&mut want, &layout, &p);
            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(&want) {
                for ch in 0..4 {
                    if a[ch].is_finite() && b[ch].is_finite() {
                        worst = worst.max((a[ch] - b[ch]).abs());
                    } else {
                        assert_eq!(a[ch].is_nan(), b[ch].is_nan());
                        assert_eq!(a[ch].is_infinite(), b[ch].is_infinite());
                    }
                }
            }
            assert!(worst < 5e-5, "{w}x{h} clamp={clamp}: worst={worst}");
        }
    }
}
