// SPDX-License-Identifier: GPL-3.0-only
//! The world light probe: the environment's radiance captured into an
//! equirectangular map, prefiltered for GGX at a range of roughnesses
//! (split-sum, filtered importance sampling from a box-filtered pyramid),
//! and projected onto order-2 spherical harmonics convolved with the cosine
//! lobe for diffuse irradiance. Also our procedural studio environment for
//! Material Preview.
use crate::math::Vec3;
use crate::render::parallel_for_each;
use crate::render::raster::ffloor;
use core::f32::consts::{FRAC_1_PI, PI, TAU};

/// Roughness levels of the prefiltered chain (0, 0.2, .. 1).
const LEVELS: usize = 6;
const BASE_W: usize = 256;
const BASE_H: usize = 128;
const INV_TAU: f32 = 1.0 / TAU;

/// An equirectangular map, row 0 at the top (+Z).
#[derive(Clone, Debug)]
pub(crate) struct EqMap {
    pub w: usize,
    pub h: usize,
    pub px: Vec<Vec3>,
}

/// Blender's equirectangular mapping (as the renderer's): direction to
/// (u, v) with v = 0 at the bottom.
#[inline]
pub(crate) fn dir_to_uv(d: Vec3) -> (f32, f32) {
    let u = -fast_atan2(d.y, d.x) * INV_TAU + 0.5;
    let v = fast_atan2(d.z, (d.x * d.x + d.y * d.y).sqrt()) * FRAC_1_PI + 0.5;
    (u, v)
}

/// `y.atan2(x)` to within about 1e-5 radians (a thousandth of a texel of a
/// 4K map), several times faster than libm's: environment lookups run it for
/// every background and reflection pixel of every sample.
#[inline]
pub(crate) fn fast_atan2(y: f32, x: f32) -> f32 {
    let (ax, ay) = (x.abs(), y.abs());
    let (lo, hi) = if ax < ay { (ax, ay) } else { (ay, ax) };
    if hi == 0.0 || !hi.is_finite() || lo.is_nan() {
        return y.atan2(x);
    }
    let t = lo / hi;
    let t2 = t * t;
    // Minimax polynomial for atan on [0, 1].
    let mut r = t * (0.999_977_26 + t2 * (-0.332_623_47 + t2 * (0.193_543_46 + t2 * (-0.116_432_87 + t2 * (0.052_653_32 + t2 * -0.011_721_2)))));
    if ay > ax {
        r = core::f32::consts::FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 {
        -r
    } else {
        r
    }
}

/// Precompute `(cos(phi), sin(phi))` for every column of a width-`w` map.
fn col_sincos(w: usize) -> Vec<(f32, f32)> {
    let inv_w = 1.0 / w as f32;
    (0..w)
        .map(|x| {
            let u = (x as f32 + 0.5) * inv_w;
            let (s, c) = ((0.5 - u) * TAU).sin_cos();
            (c, s)
        })
        .collect()
}

/// Precompute `(cos(el), sin(el))` for every row of a height-`h` map.
fn row_sincos(h: usize) -> Vec<(f32, f32)> {
    let inv_h = 1.0 / h as f32;
    (0..h)
        .map(|y| {
            let v = 1.0 - (y as f32 + 0.5) * inv_h;
            let (s, c) = ((v - 0.5) * PI).sin_cos();
            (c, s)
        })
        .collect()
}

impl EqMap {
    pub fn capture(w: usize, h: usize, threads: usize, f: &(dyn Fn(Vec3) -> Vec3 + Sync)) -> EqMap {
        if w == 0 || h == 0 {
            return EqMap { w, h, px: Vec::new() };
        }
        let cols = col_sincos(w);
        let rows = row_sincos(h);
        let mut m = EqMap { w, h, px: vec![Vec3::ZERO; w * h] };
        parallel_for_each(m.px.chunks_mut(w).enumerate(), threads, |(y, row)| {
            let (cos_el, sin_el) = rows[y];
            for (p, &(cos_phi, sin_phi)) in row.iter_mut().zip(&cols) {
                let c = f(Vec3::new(cos_phi * cos_el, sin_phi * cos_el, sin_el));
                *p = if c.x.is_finite() && c.y.is_finite() && c.z.is_finite() { c.max(Vec3::ZERO) } else { Vec3::ZERO };
            }
        });
        m
    }

    /// Bilinear lookup at precomputed equirectangular `(u, v)`, wrapping in u
    /// and clamping in v.
    #[inline(always)]
    fn sample_uv(&self, u: f32, v: f32) -> Vec3 {
        let x = u * self.w as f32 - 0.5;
        let y = (1.0 - v) * self.h as f32 - 0.5;
        let x0 = ffloor(x);
        let y0 = ffloor(y).clamp(0.0, self.h as f32 - 1.0);
        let fx = x - x0;
        let fy = (y - y0).clamp(0.0, 1.0);
        let wi = self.w as isize;
        let x0i = x0 as isize;
        let xa = if (0..wi).contains(&x0i) { x0i as usize } else { x0i.rem_euclid(wi) as usize };
        let xb = if xa + 1 < self.w { xa + 1 } else { 0 };
        let ya = y0 as usize;
        let yb = (ya + 1).min(self.h - 1);
        let ra = &self.px[ya * self.w..];
        let rb = &self.px[yb * self.w..];
        let om_fx = 1.0 - fx;
        let a = ra[xa] * om_fx + ra[xb] * fx;
        let b = rb[xa] * om_fx + rb[xb] * fx;
        a * (1.0 - fy) + b * fy
    }

    /// Bilinear lookup, wrapping in u and clamping in v.
    #[inline]
    pub fn sample(&self, d: Vec3) -> Vec3 {
        let (u, v) = dir_to_uv(d);
        self.sample_uv(u, v)
    }

    /// Half resolution: 2 x 2 texels averaged by solid angle, so the mean
    /// radiance is kept.
    fn half(&self) -> EqMap {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let inv_h = PI / self.h as f32;
        let row_w = |y: usize| ((y as f32 + 0.5) * inv_h).sin();
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            let (ya, yb) = ((y * 2).min(self.h - 1), (y * 2 + 1).min(self.h - 1));
            let (wa, wb) = (row_w(ya), row_w(yb));
            let norm = 0.5 / (wa + wb).max(1e-12);
            let (wa_n, wb_n) = (wa * norm, wb * norm);
            let ra = &self.px[ya * self.w..];
            let rb = &self.px[yb * self.w..];
            for x in 0..w {
                let (xa, xb) = ((x * 2).min(self.w - 1), (x * 2 + 1).min(self.w - 1));
                px.push((ra[xa] + ra[xb]) * wa_n + (rb[xa] + rb[xb]) * wb_n);
            }
        }
        EqMap { w, h, px }
    }

    /// Solid-angle weighted mean.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn mean(&self) -> Vec3 {
        let mut s = Vec3::ZERO;
        let mut wsum = 0.0;
        let inv_h = PI / self.h as f32;
        for y in 0..self.h {
            let wgt = ((y as f32 + 0.5) * inv_h).sin();
            let row = &self.px[y * self.w..(y + 1) * self.w];
            let mut rs = Vec3::ZERO;
            for &p in row {
                rs += p;
            }
            s += rs * wgt;
            wsum += wgt * self.w as f32;
        }
        s / wsum.max(1e-12)
    }
}

/// The prefiltered world.
#[derive(Clone, Debug)]
pub(crate) struct Probe {
    /// Prefiltered radiance per roughness level (level 0 is the capture).
    levels: Vec<EqMap>,
    /// Irradiance SH (cosine-convolved), order 2.
    sh: [Vec3; 9],
}

fn sh_basis(d: Vec3) -> [f32; 9] {
    let (x, y, z) = (d.x, d.y, d.z);
    [0.282_095, 0.488_603 * y, 0.488_603 * z, 0.488_603 * x, 1.092_548 * x * y, 1.092_548 * y * z, 0.315_392 * (3.0 * z * z - 1.0), 1.092_548 * x * z, 0.546_274 * (x * x - y * y)]
}

fn radical_inverse(mut b: u32) -> f32 {
    b = b.rotate_right(16);
    b = ((b & 0x5555_5555) << 1) | ((b & 0xAAAA_AAAA) >> 1);
    b = ((b & 0x3333_3333) << 2) | ((b & 0xCCCC_CCCC) >> 2);
    b = ((b & 0x0F0F_0F0F) << 4) | ((b & 0xF0F0_F0F0) >> 4);
    b = ((b & 0x00FF_00FF) << 8) | ((b & 0xFF00_FF00) >> 8);
    b as f32 * 2.328_306_4e-10
}

#[derive(Clone, Copy)]
struct GgxSample {
    lx: f32,
    ly: f32,
    lz: f32,
    l0: usize,
    l1: usize,
    t_lod: f32,
    omt_lod: f32,
}

impl Probe {
    /// Capture `radiance` (world direction to radiance) and prefilter it.
    pub fn build(threads: usize, radiance: &(dyn Fn(Vec3) -> Vec3 + Sync)) -> Probe {
        let base = EqMap::capture(BASE_W, BASE_H, threads, radiance);
        Probe::from_map(base, threads)
    }

    pub fn from_map(base: EqMap, threads: usize) -> Probe {
        let base_w = base.w;
        let base_h = base.h;
        // Box-filtered pyramid for filtered importance sampling (move base in;
        // swap it back out for levels[0] after prefiltering to avoid cloning).
        let mut pyramid = vec![base];
        while pyramid.last().is_some_and(|m| m.w > 8) {
            let next = pyramid.last().unwrap().half();
            pyramid.push(next);
        }
        let max_lod_idx = pyramid.len() - 1;
        let max_lod = max_lod_idx as f32;
        let texel_sa0 = 4.0 * PI / (base_w * base_h).max(1) as f32;
        const SAMPLES: u32 = 256;
        let inv_samples = 1.0 / SAMPLES as f32;
        // Precompute the base azimuthal sample angles once across all levels.
        let mut base_sincos = [(0.0f32, 0.0f32); SAMPLES as usize];
        for (i, slot) in base_sincos.iter_mut().enumerate() {
            let (sp, cp) = (TAU * radical_inverse(i as u32)).sin_cos();
            *slot = (cp, sp);
        }
        let mut levels = Vec::with_capacity(LEVELS);
        // Placeholder replaced by `pyramid.swap_remove(0)` after SH projection.
        levels.push(EqMap { w: 0, h: 0, px: Vec::new() });
        let mut samples = [GgxSample { lx: 0.0, ly: 0.0, lz: 0.0, l0: 0, l1: 0, t_lod: 0.0, omt_lod: 1.0 }; SAMPLES as usize];
        for k in 1..LEVELS {
            let rough = k as f32 / (LEVELS - 1) as f32;
            let a = (rough * rough).max(1e-3);
            let a2 = a * a;
            let a2_m1 = a2 - 1.0;
            // Precompute all texel-invariant GGX sample directions, weights, and LODs.
            let mut nsamp = 0usize;
            let mut wsum = 0.0f32;
            for i in 0..SAMPLES as usize {
                let u1 = (i as f32 + 0.5) * inv_samples;
                let cos_t = ((1.0 - u1) / (1.0 + a2_m1 * u1)).sqrt();
                let ct2 = cos_t * cos_t;
                let lz = 2.0 * ct2 - 1.0;
                if lz <= 0.0 {
                    continue;
                }
                let sin_t = (1.0 - ct2).max(0.0).sqrt();
                let two_ct_st = 2.0 * cos_t * sin_t;
                let (cp, sp) = base_sincos[i];
                let denom = ct2 * a2_m1 + 1.0;
                let d = a2 / (PI * denom * denom);
                let sa = 4.0 / (SAMPLES as f32 * d.max(1e-6));
                let lod = (0.5 * (sa / texel_sa0).log2() + 1.0).clamp(0.0, max_lod);
                let l0 = lod.floor() as usize;
                let l1 = (l0 + 1).min(max_lod_idx);
                let t_lod = lod - l0 as f32;
                samples[nsamp] = GgxSample { lx: two_ct_st * cp, ly: two_ct_st * sp, lz, l0, l1, t_lod, omt_lod: 1.0 - t_lod };
                nsamp += 1;
                wsum += lz;
            }
            let inv_wsum = 1.0 / wsum.max(1e-6);
            let active = &samples[..nsamp];
            let (w, h) = ((BASE_W >> k).max(32), (BASE_H >> k).max(16));
            let cols = col_sincos(w);
            let rows = row_sincos(h);
            let mut m = EqMap { w, h, px: vec![Vec3::ZERO; w * h] };
            parallel_for_each(m.px.chunks_mut(w).enumerate(), threads, |(y, row)| {
                let (cos_el, sin_el) = rows[y];
                let yw = y * w;
                for (x, (out, &(cos_phi, sin_phi))) in row.iter_mut().zip(&cols).enumerate() {
                    let n = Vec3::new(cos_phi * cos_el, sin_phi * cos_el, sin_el);
                    let (t, b) = crate::render::sampling::onb(n);
                    // Per-texel Cranley-Patterson rotation folded into (t, b).
                    let rot = radical_inverse((yw + x) as u32 ^ 0x9E37_79B9);
                    let (sr, cr) = (TAU * rot).sin_cos();
                    let tr = t * cr + b * sr;
                    let br = b * cr - t * sr;
                    let mut sum = Vec3::ZERO;
                    for s in active {
                        let l = Vec3::new(
                            tr.x * s.lx + br.x * s.ly + n.x * s.lz,
                            tr.y * s.lx + br.y * s.ly + n.y * s.lz,
                            tr.z * s.lx + br.z * s.ly + n.z * s.lz,
                        );
                        // Compute equirectangular (u, v) once for both mip levels.
                        let (u, v) = dir_to_uv(l);
                        let c = if s.l0 == s.l1 {
                            pyramid[s.l0].sample_uv(u, v)
                        } else {
                            pyramid[s.l0].sample_uv(u, v) * s.omt_lod + pyramid[s.l1].sample_uv(u, v) * s.t_lod
                        };
                        sum += c * s.lz;
                    }
                    *out = sum * inv_wsum;
                }
            });
            levels.push(m);
        }
        // Separable order-2 SH projection from a small mip map.
        let small = &pyramid[2.min(max_lod_idx)];
        let s_cols = col_sincos(small.w);
        let s_rows = row_sincos(small.h);
        let d_sa = (PI / small.h as f32) * (TAU / small.w as f32);
        let mut l = [Vec3::ZERO; 9];
        for y in 0..small.h {
            let (cos_el, sin_el) = s_rows[y];
            // sin((y + 0.5) / h * PI) == cos((v - 0.5) * PI) == cos_el.
            let sa = cos_el * d_sa;
            let row = &small.px[y * small.w..(y + 1) * small.w];
            let mut m0 = Vec3::ZERO;
            let mut mc = Vec3::ZERO;
            let mut ms = Vec3::ZERO;
            let mut m2c = Vec3::ZERO;
            let mut m2s = Vec3::ZERO;
            for (&c, &(cp, sp)) in row.iter().zip(&s_cols) {
                m0 += c;
                mc += c * cp;
                ms += c * sp;
                m2c += c * (cp * cp - sp * sp);
                m2s += c * (cp * sp);
            }
            let c2 = cos_el * cos_el;
            let sc = sin_el * cos_el;
            l[0] += m0 * (sa * 0.282_095);
            l[1] += ms * (sa * 0.488_603 * cos_el);
            l[2] += m0 * (sa * 0.488_603 * sin_el);
            l[3] += mc * (sa * 0.488_603 * cos_el);
            l[4] += m2s * (sa * 1.092_548 * c2);
            l[5] += ms * (sa * 1.092_548 * sc);
            l[6] += m0 * (sa * 0.315_392 * (3.0 * sin_el * sin_el - 1.0));
            l[7] += mc * (sa * 1.092_548 * sc);
            l[8] += m2c * (sa * 0.546_274 * c2);
        }
        let band = [PI, 2.0 * PI / 3.0, 2.0 * PI / 3.0, 2.0 * PI / 3.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0];
        let sh = core::array::from_fn(|k| l[k] * band[k]);
        levels[0] = pyramid.swap_remove(0);
        Probe { levels, sh }
    }

    /// Prefiltered radiance around `d` for GGX `roughness` (0..1).
    #[inline]
    pub fn specular(&self, d: Vec3, roughness: f32) -> Vec3 {
        let f = roughness.clamp(0.0, 1.0) * (LEVELS - 1) as f32;
        let l0 = (f as usize).min(LEVELS - 1);
        let l1 = (l0 + 1).min(LEVELS - 1);
        let t = f - l0 as f32;
        if t <= 1e-4 || l0 == l1 {
            return self.levels[l0].sample(d);
        }
        let (u, v) = dir_to_uv(d);
        self.levels[l0].sample_uv(u, v) * (1.0 - t) + self.levels[l1].sample_uv(u, v) * t
    }

    /// Irradiance (cosine-weighted incoming radiance) around normal `n`;
    /// a Lambertian surface reflects `albedo * E / pi`.
    #[inline]
    pub fn irradiance(&self, n: Vec3) -> Vec3 {
        let b = sh_basis(n);
        let mut e = Vec3::ZERO;
        for k in 0..9 {
            e += self.sh[k] * b[k];
        }
        e.max(Vec3::ZERO)
    }

    /// Mean radiance of a level (for tests and volumes).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn mean(&self, level: usize) -> Vec3 {
        self.levels[level.min(LEVELS - 1)].mean()
    }
}

/// The look-dev worlds Material Preview offers (Blender's studio HDRIs, as
/// procedural stand-ins of the same character).
pub const STUDIO_WORLDS: [&str; 8] = ["Studio", "Forest", "City", "Courtyard", "Interior", "Night", "Sunrise", "Sunset"];

/// Look-dev world `i` (see [`STUDIO_WORLDS`]) in view space (y up).
pub(crate) fn studio_world(i: usize, d: Vec3) -> Vec3 {
    // (zenith, horizon, ground, sun direction, sun colour, sun size, sun strength)
    let sky = |d: Vec3, zenith: Vec3, horizon: Vec3, ground: Vec3, sun: Vec3, sun_col: Vec3, size: f32, strength: f32| {
        let d = d.normalize();
        let up = d.y;
        let mut c = if up >= 0.0 { horizon + (zenith - horizon) * up.powf(0.5) } else { horizon * 0.6 + (ground - horizon * 0.6) * (-up).powf(0.3) };
        let cos = d.dot(sun.normalize()).clamp(-1.0, 1.0);
        let ang = cos.acos();
        c += sun_col * (strength * (1.0 - (ang / size).clamp(0.0, 1.0)).powi(2));
        // A wide glow around the sun.
        c += sun_col * (0.15 * strength.sqrt() * cos.max(0.0).powi(8));
        c
    };
    let v = Vec3::new;
    match i {
        1 => {
            // Forest: green-filtered sky, dappled ground, a high sun.
            let mut c = sky(d, v(0.30, 0.42, 0.35), v(0.20, 0.26, 0.16), v(0.06, 0.08, 0.04), v(0.3, 0.8, 0.2), v(1.0, 0.95, 0.8), 0.08, 30.0);
            let n = ((d.x * 23.0).sin() * (d.z * 17.0).sin() * (d.y * 11.0).cos()).abs();
            c = c * (0.7 + 0.3 * n);
            c
        }
        2 => sky(d, v(0.35, 0.45, 0.6), v(0.45, 0.45, 0.45), v(0.12, 0.12, 0.13), v(-0.5, 0.45, -0.6), v(1.0, 0.9, 0.75), 0.06, 40.0),
        3 => sky(d, v(0.45, 0.6, 0.85), v(0.55, 0.55, 0.5), v(0.22, 0.2, 0.17), v(0.6, 0.7, 0.3), v(1.0, 0.97, 0.9), 0.05, 60.0),
        4 => {
            // Interior: warm walls, a window on one side.
            let dn = d.normalize();
            let mut c = v(0.18, 0.15, 0.12) + v(0.05, 0.05, 0.05) * dn.y.max(0.0);
            let win = dn.dot(v(-0.9, 0.3, -0.3).normalize());
            c += v(1.6, 1.7, 1.9) * ((win - 0.85) / 0.05).clamp(0.0, 1.0);
            c
        }
        5 => sky(d, v(0.01, 0.015, 0.04), v(0.04, 0.04, 0.06), v(0.01, 0.01, 0.01), v(0.3, 0.6, 0.5), v(0.7, 0.8, 1.0), 0.03, 8.0),
        6 => sky(d, v(0.3, 0.4, 0.65), v(0.9, 0.6, 0.4), v(0.1, 0.08, 0.07), v(0.8, 0.08, -0.3), v(1.0, 0.7, 0.4), 0.06, 50.0),
        7 => sky(d, v(0.18, 0.2, 0.4), v(1.0, 0.45, 0.2), v(0.08, 0.05, 0.04), v(-0.7, 0.05, -0.5), v(1.0, 0.5, 0.2), 0.07, 40.0),
        _ => studio(d),
    }
}

/// Our studio environment for Material Preview, in view space (x right,
/// y up, z towards the viewer): a soft sky-to-floor gradient with a large
/// key softbox above left, a fill on the right, a rim strip behind and a
/// warm floor bounce.
pub(crate) fn studio(d: Vec3) -> Vec3 {
    let d = d.normalize();
    let up = d.y;
    let sky = Vec3::new(0.42, 0.45, 0.5);
    let horizon = Vec3::new(0.28, 0.28, 0.28);
    let floor = Vec3::new(0.16, 0.145, 0.13);
    let mut c = if up >= 0.0 { horizon + (sky - horizon) * up.powf(0.6) } else { horizon + (floor - horizon) * (-up).powf(0.35) };
    let soft = |axis: Vec3, radius: f32, edge: f32| {
        let cos = d.dot(axis);
        let ang = cos.clamp(-1.0, 1.0).acos();
        1.0 - ((ang - radius) / edge).clamp(0.0, 1.0)
    };
    // Pre-normalized softbox axes matching Vec3::new(...).normalize().
    const KEY_AXIS: Vec3 = Vec3::new(-0.549_862_55, 0.619_845_06, 0.559_860_05);
    const FILL_AXIS: Vec3 = Vec3::new(0.852_133_0, 0.150_376_41, 0.501_254_7);
    const RIM_AXIS: Vec3 = Vec3::new(0.249_377_33, 0.548_630_1, -0.798_007_47);
    // Key: above left in front.
    c += Vec3::new(1.0, 0.97, 0.92) * (6.0 * soft(KEY_AXIS, 0.28, 0.12));
    // Fill: right, lower, cooler.
    c += Vec3::new(0.8, 0.86, 1.0) * (1.6 * soft(FILL_AXIS, 0.35, 0.2));
    // Rim strip behind, above.
    c += Vec3::new(1.0, 1.0, 1.0) * (3.5 * soft(RIM_AXIS, 0.16, 0.08));
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oracle_uv_to_dir(u: f32, v: f32) -> Vec3 {
        let phi = (0.5 - u) * TAU;
        let el = (v - 0.5) * PI;
        Vec3::new(phi.cos() * el.cos(), phi.sin() * el.cos(), el.sin())
    }

    fn oracle_texel_dir(w: usize, h: usize, x: usize, y: usize) -> Vec3 {
        oracle_uv_to_dir((x as f32 + 0.5) / w as f32, 1.0 - (y as f32 + 0.5) / h as f32)
    }

    fn oracle_sample(m: &EqMap, d: Vec3) -> Vec3 {
        let (u, v) = dir_to_uv(d);
        let x = u * m.w as f32 - 0.5;
        let y = (1.0 - v) * m.h as f32 - 0.5;
        let x0 = x.floor();
        let y0 = y.floor().clamp(0.0, m.h as f32 - 1.0);
        let (fx, fy) = (x - x0, (y - y0).clamp(0.0, 1.0));
        let xi = |k: f32| (k as i64).rem_euclid(m.w as i64) as usize;
        let (xa, xb) = (xi(x0), xi(x0 + 1.0));
        let ya = y0 as usize;
        let yb = (ya + 1).min(m.h - 1);
        let p = |xx: usize, yy: usize| m.px[yy * m.w + xx];
        (p(xa, ya) * (1.0 - fx) + p(xb, ya) * fx) * (1.0 - fy) + (p(xa, yb) * (1.0 - fx) + p(xb, yb) * fx) * fy
    }

    fn oracle_from_map(base: EqMap) -> Probe {
        let mut pyramid = vec![base.clone()];
        while pyramid.last().is_some_and(|m| m.w > 8) {
            let src = pyramid.last().unwrap();
            let (w, h) = ((src.w / 2).max(1), (src.h / 2).max(1));
            let row_w = |y: usize| ((y as f32 + 0.5) / src.h as f32 * PI).sin();
            let mut px = Vec::with_capacity(w * h);
            for y in 0..h {
                let (ya, yb) = ((y * 2).min(src.h - 1), (y * 2 + 1).min(src.h - 1));
                let (wa, wb) = (row_w(ya), row_w(yb));
                let norm = 0.5 / (wa + wb).max(1e-12);
                for x in 0..w {
                    let (xa, xb) = ((x * 2).min(src.w - 1), (x * 2 + 1).min(src.w - 1));
                    let s = (src.px[ya * src.w + xa] + src.px[ya * src.w + xb]) * wa + (src.px[yb * src.w + xa] + src.px[yb * src.w + xb]) * wb;
                    px.push(s * norm);
                }
            }
            pyramid.push(EqMap { w, h, px });
        }
        let texel_sa0 = 4.0 * PI / (base.w * base.h) as f32;
        let lookup = |d: Vec3, lod: f32| -> Vec3 {
            let lod = lod.clamp(0.0, (pyramid.len() - 1) as f32);
            let l0 = lod.floor() as usize;
            let l1 = (l0 + 1).min(pyramid.len() - 1);
            let t = lod - l0 as f32;
            oracle_sample(&pyramid[l0], d) * (1.0 - t) + oracle_sample(&pyramid[l1], d) * t
        };
        let mut levels = vec![base.clone()];
        const SAMPLES: u32 = 256;
        for k in 1..LEVELS {
            let rough = k as f32 / (LEVELS - 1) as f32;
            let a = (rough * rough).max(1e-3);
            let a2 = a * a;
            let (w, h) = ((BASE_W >> k).max(32), (BASE_H >> k).max(16));
            let mut m = EqMap { w, h, px: vec![Vec3::ZERO; w * h] };
            for y in 0..h {
                for x in 0..w {
                    let n = oracle_texel_dir(w, h, x, y);
                    let (t, b) = crate::render::sampling::onb(n);
                    let mut sum = Vec3::ZERO;
                    let mut wsum = 0.0;
                    let rot = radical_inverse((y * w + x) as u32 ^ 0x9E37_79B9);
                    for i in 0..SAMPLES {
                        let (u1, u2) = ((i as f32 + 0.5) / SAMPLES as f32, (radical_inverse(i) + rot).fract());
                        let cos_t = ((1.0 - u1) / (1.0 + (a2 - 1.0) * u1)).sqrt();
                        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                        let phi = TAU * u2;
                        let hv = t * (sin_t * phi.cos()) + b * (sin_t * phi.sin()) + n * cos_t;
                        let l = hv * (2.0 * n.dot(hv)) - n;
                        let ndl = n.dot(l);
                        if ndl <= 0.0 {
                            continue;
                        }
                        let d = a2 / (PI * (cos_t * cos_t * (a2 - 1.0) + 1.0).powi(2));
                        let sa = 4.0 / (SAMPLES as f32 * d.max(1e-6));
                        let lod = 0.5 * (sa / texel_sa0).log2() + 1.0;
                        sum += lookup(l, lod) * ndl;
                        wsum += ndl;
                    }
                    m.px[y * w + x] = sum / wsum.max(1e-6);
                }
            }
            levels.push(m);
        }
        let small = &pyramid[2.min(pyramid.len() - 1)];
        let mut l = [Vec3::ZERO; 9];
        for y in 0..small.h {
            let theta = (y as f32 + 0.5) / small.h as f32 * PI;
            let sa = theta.sin() * (PI / small.h as f32) * (TAU / small.w as f32);
            for x in 0..small.w {
                let d = oracle_texel_dir(small.w, small.h, x, y);
                let c = small.px[y * small.w + x] * sa;
                for (k, y) in sh_basis(d).iter().enumerate() {
                    l[k] += c * *y;
                }
            }
        }
        let band = [PI, 2.0 * PI / 3.0, 2.0 * PI / 3.0, 2.0 * PI / 3.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0];
        let sh = core::array::from_fn(|k| l[k] * band[k]);
        Probe { levels, sh }
    }

    #[test]
    fn studio_axes_match_normalized_constants() {
        let check = |raw: Vec3, c: Vec3| {
            assert!((raw.normalize() - c).abs().max_elem() < 1e-6, "{:?} vs {:?}", raw.normalize(), c);
        };
        check(Vec3::new(-0.55, 0.62, 0.56), Vec3::new(-0.549_862_55, 0.619_845_06, 0.559_860_05));
        check(Vec3::new(0.85, 0.15, 0.5), Vec3::new(0.852_133_0, 0.150_376_41, 0.501_254_7));
        check(Vec3::new(0.25, 0.55, -0.8), Vec3::new(0.249_377_33, 0.548_630_1, -0.798_007_47));
    }

    #[test]
    fn capture_sample_and_prefilter_match_oracle() {
        // 0x0 and 1x1 edge cases.
        assert_eq!(EqMap::capture(0, 0, 1, &|_| Vec3::ONE).px.len(), 0);
        let one = EqMap::capture(1, 1, 1, &|_| Vec3::new(0.5, -1.0, f32::NAN));
        assert_eq!(one.px, vec![Vec3::ZERO]);
        assert_eq!(one.sample(Vec3::X), Vec3::ZERO);
        let one_pos = EqMap::capture(1, 1, 1, &|_| Vec3::new(0.5, -1.0, 2.0));
        assert_eq!(one_pos.px, vec![Vec3::new(0.5, 0.0, 2.0)]);
        assert_eq!(one_pos.sample(Vec3::X), Vec3::new(0.5, 0.0, 2.0));
        let p_one = Probe::from_map(one_pos, 1);
        assert!(p_one.irradiance(Vec3::Z).x.is_finite());

        // Capture parity + non-finite filtering.
        let env = |d: Vec3| {
            if d.x > 0.99 && d.z > 0.1 {
                Vec3::new(f32::NAN, f32::INFINITY, -5.0)
            } else {
                studio(d)
            }
        };
        let got = EqMap::capture(64, 32, 2, &env);
        let got1 = EqMap::capture(64, 32, 1, &env);
        assert_eq!(got.px, got1.px);
        let mut worst_cap = 0.0f32;
        for y in 0..32 {
            for x in 0..64 {
                let c = env(oracle_texel_dir(64, 32, x, y));
                let want = if c.x.is_finite() && c.y.is_finite() && c.z.is_finite() { c.max(Vec3::ZERO) } else { Vec3::ZERO };
                worst_cap = worst_cap.max((got.px[y * 64 + x] - want).abs().max_elem());
            }
        }
        assert!(worst_cap < 1e-6, "capture worst={worst_cap}");

        // Wrap/clamp seams in sample().
        for d in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z, Vec3::new(-1.0, 1e-6, 0.0).normalize(), Vec3::new(-1.0, -1e-6, 0.0).normalize()] {
            let a = got.sample(d);
            let b = oracle_sample(&got, d);
            assert!((a - b).abs().max_elem() < 1e-6, "sample seam {d:?}: {a:?} vs {b:?}");
        }
        let nan_s = got.sample(Vec3::new(f32::NAN, 0.0, 1.0));
        assert!(nan_s.x.is_nan());

        // Full Probe::from_map parity (levels + SH + specular + irradiance).
        let base = EqMap::capture(64, 32, 1, &studio);
        let got_p = Probe::from_map(base.clone(), 2);
        let got_p1 = Probe::from_map(base.clone(), 1);
        for k in 0..LEVELS {
            assert_eq!(got_p.levels[k].px, got_p1.levels[k].px, "thread determinism level {k}");
        }
        assert_eq!(got_p.sh, got_p1.sh);
        let want_p = oracle_from_map(base);
        let mut worst_lvl = 0.0f32;
        for k in 0..LEVELS {
            for (a, b) in got_p.levels[k].px.iter().zip(&want_p.levels[k].px) {
                worst_lvl = worst_lvl.max(((*a) - (*b)).abs().max_elem());
            }
        }
        let mut worst_sh = 0.0f32;
        for k in 0..9 {
            worst_sh = worst_sh.max((got_p.sh[k] - want_p.sh[k]).abs().max_elem());
        }
        assert!(worst_lvl < 2e-3, "prefilter level worst={worst_lvl}");
        assert!(worst_sh < 5e-5, "sh worst={worst_sh}");
    }

    #[test]
    fn constant_world_irradiance_and_energy() {
        let p = Probe::build(2, &|_| Vec3::splat(0.5));
        for n in [Vec3::Z, Vec3::X, -Vec3::Y, Vec3::new(0.3, -0.5, 0.8).normalize()] {
            let e = p.irradiance(n);
            assert!((e.x - 0.5 * PI).abs() < 0.02, "{e:?}");
            for r in [0.0, 0.3, 0.7, 1.0] {
                let s = p.specular(n, r);
                assert!((s.x - 0.5).abs() < 0.01, "{r}: {s:?}");
            }
        }
    }

    #[test]
    fn prefiltering_keeps_energy() {
        // A small bright sun and a dim sky: blurring spreads the sun out
        // but keeps the mean radiance.
        let sun = Vec3::new(0.3, 0.4, 0.8).normalize();
        let p = Probe::build(4, &|d| if d.dot(sun) > 0.995 { Vec3::splat(200.0) } else { Vec3::splat(0.2) });
        let m0 = p.mean(0).x;
        for k in 1..LEVELS {
            let m = p.mean(k).x;
            assert!((m - m0).abs() < 0.05 * m0, "level {k}: {m} vs {m0}");
        }
        // Sharp at roughness 0, spread at 1.
        assert!(p.specular(sun, 0.0).x > 10.0 * p.specular(sun, 1.0).x);
        assert!(p.specular(-sun, 1.0).x < p.specular(sun, 1.0).x);
        // Irradiance towards the sun beats away from it.
        assert!(p.irradiance(sun).x > p.irradiance(-sun).x * 2.0);
    }
}

#[cfg(test)]
mod fast_atan2_tests {
    #[test]
    fn close_to_libm_everywhere() {
        let mut worst = 0.0f32;
        for i in 0..2000 {
            let a = i as f32 / 2000.0 * core::f32::consts::TAU;
            for r in [1e-3f32, 0.5, 1.0, 7.0] {
                let (y, x) = (a.sin() * r, a.cos() * r);
                worst = worst.max((super::fast_atan2(y, x) - y.atan2(x)).abs().min(core::f32::consts::TAU - (super::fast_atan2(y, x) - y.atan2(x)).abs()));
            }
        }
        assert!(worst < 2e-5, "worst error {worst}");
        assert_eq!(super::fast_atan2(0.0, 0.0), 0.0f32.atan2(0.0));
        assert_eq!(super::fast_atan2(0.0, -1.0), core::f32::consts::PI);
    }
}
