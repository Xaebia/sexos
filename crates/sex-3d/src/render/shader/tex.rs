// SPDX-License-Identifier: GPL-3.0-only
//! Procedural textures, ported from Cycles' kernel (`util/hash.h`,
//! `kernel/svm/noise.h`, `fractal_noise.h`, `voronoi.h`, `wave.h`, `magic.h`,
//! `brick.h`, `checker.h`, `gradient.h`, `white_noise.h`, `gabor.h`) so the
//! outputs match Blender's for the same inputs.
//!
//! Points are `[f32; N]` for N = 1..4 dimensions.
use core::f32::consts::{FRAC_PI_2, PI, TAU};

const INV_TAU: f32 = 1.0 / TAU;
// Note: in IEEE 754 f32, `4294967295.0f32` rounds to `2.0^32`, so multiplying
// by `2.0^-32` is bit-exact to dividing by `4294967295.0f32` for every `u32`.
const INV_UINT_MAX_F: f32 = 1.0 / 4294967295.0;

// ---------------------------------------------------------------------------
// Jenkins lookup3 hashes (Blender's `hash_uint*` / `hash_float*`)

#[inline(always)]
const fn rot(x: u32, k: u32) -> u32 {
    x.rotate_left(k)
}

#[inline(always)]
const fn final_mix_val(mut a: u32, mut b: u32, mut c: u32) -> u32 {
    c ^= b;
    c = c.wrapping_sub(rot(b, 14));
    a ^= c;
    a = a.wrapping_sub(rot(c, 11));
    b ^= a;
    b = b.wrapping_sub(rot(a, 25));
    c ^= b;
    c = c.wrapping_sub(rot(b, 16));
    a ^= c;
    a = a.wrapping_sub(rot(c, 4));
    b ^= a;
    b = b.wrapping_sub(rot(a, 14));
    c ^= b;
    c.wrapping_sub(rot(b, 24))
}

#[inline(always)]
const fn mix_vals(mut a: u32, mut b: u32, mut c: u32) -> (u32, u32, u32) {
    a = a.wrapping_sub(c);
    a ^= rot(c, 4);
    c = c.wrapping_add(b);
    b = b.wrapping_sub(a);
    b ^= rot(a, 6);
    a = a.wrapping_add(c);
    c = c.wrapping_sub(b);
    c ^= rot(b, 8);
    b = b.wrapping_add(a);
    a = a.wrapping_sub(c);
    a ^= rot(c, 16);
    c = c.wrapping_add(b);
    b = b.wrapping_sub(a);
    b ^= rot(a, 19);
    a = a.wrapping_add(c);
    c = c.wrapping_sub(b);
    c ^= rot(b, 4);
    b = b.wrapping_add(a);
    (a, b, c)
}

#[inline(always)]
pub const fn hash_uint(kx: u32) -> u32 {
    let init = 0xdeadbeefu32.wrapping_add(1 << 2).wrapping_add(13);
    final_mix_val(init.wrapping_add(kx), init, init)
}

#[inline(always)]
pub const fn hash_uint2(kx: u32, ky: u32) -> u32 {
    let init = 0xdeadbeefu32.wrapping_add(2 << 2).wrapping_add(13);
    final_mix_val(init.wrapping_add(kx), init.wrapping_add(ky), init)
}

#[inline(always)]
pub const fn hash_uint3(kx: u32, ky: u32, kz: u32) -> u32 {
    let init = 0xdeadbeefu32.wrapping_add(3 << 2).wrapping_add(13);
    final_mix_val(init.wrapping_add(kx), init.wrapping_add(ky), init.wrapping_add(kz))
}

#[inline(always)]
const fn hash_uint4_premix(kx: u32, ky: u32, kz: u32) -> (u32, u32, u32) {
    let init = 0xdeadbeefu32.wrapping_add(4 << 2).wrapping_add(13);
    mix_vals(init.wrapping_add(kx), init.wrapping_add(ky), init.wrapping_add(kz))
}

#[inline(always)]
const fn hash_uint4_finish(a: u32, b: u32, c: u32, kw: u32) -> u32 {
    final_mix_val(a.wrapping_add(kw), b, c)
}

#[inline(always)]
pub const fn hash_uint4(kx: u32, ky: u32, kz: u32, kw: u32) -> u32 {
    let (a, b, c) = hash_uint4_premix(kx, ky, kz);
    hash_uint4_finish(a, b, c, kw)
}

const F32_BITS_1: u32 = 0x3f80_0000; // 1.0f32.to_bits()
const F32_BITS_2: u32 = 0x4000_0000; // 2.0f32.to_bits()

#[inline(always)]
pub fn hash_f1(k: f32) -> f32 {
    hash_uint(k.to_bits()) as f32 * INV_UINT_MAX_F
}

#[inline(always)]
pub fn hash_f2(k: [f32; 2]) -> f32 {
    hash_uint2(k[0].to_bits(), k[1].to_bits()) as f32 * INV_UINT_MAX_F
}

#[allow(dead_code)]
#[inline(always)]
pub fn hash_f3(k: [f32; 3]) -> f32 {
    hash_uint3(k[0].to_bits(), k[1].to_bits(), k[2].to_bits()) as f32 * INV_UINT_MAX_F
}

#[allow(dead_code)]
#[inline(always)]
pub fn hash_f4(k: [f32; 4]) -> f32 {
    hash_uint4(k[0].to_bits(), k[1].to_bits(), k[2].to_bits(), k[3].to_bits()) as f32 * INV_UINT_MAX_F
}

/// Hash of an N-D point to one float in [0, 1].
#[allow(dead_code)]
#[inline(always)]
pub fn hash_n<const N: usize>(k: [f32; N]) -> f32 {
    match N {
        1 => hash_f1(k[0]),
        2 => hash_f2([k[0], k[1]]),
        3 => hash_f3([k[0], k[1], k[2]]),
        _ => hash_f4([k[0], k[1], k[2], k[3]]),
    }
}

/// `hash_floatN_to_float3`: a colour from an N-D point.
#[inline(always)]
pub fn hash_to_color<const N: usize>(k: [f32; N]) -> [f32; 3] {
    match N {
        1 => {
            let b0 = k[0].to_bits();
            [
                hash_uint(b0) as f32 * INV_UINT_MAX_F,
                hash_uint2(b0, F32_BITS_1) as f32 * INV_UINT_MAX_F,
                hash_uint2(b0, F32_BITS_2) as f32 * INV_UINT_MAX_F,
            ]
        }
        2 => {
            let (b0, b1) = (k[0].to_bits(), k[1].to_bits());
            [
                hash_uint2(b0, b1) as f32 * INV_UINT_MAX_F,
                hash_uint3(b0, b1, F32_BITS_1) as f32 * INV_UINT_MAX_F,
                hash_uint3(b0, b1, F32_BITS_2) as f32 * INV_UINT_MAX_F,
            ]
        }
        3 => {
            let (b0, b1, b2) = (k[0].to_bits(), k[1].to_bits(), k[2].to_bits());
            // Share the expensive `mix` across the two `hash_uint4` channels.
            let (pa, pb, pc) = hash_uint4_premix(b0, b1, b2);
            [
                hash_uint3(b0, b1, b2) as f32 * INV_UINT_MAX_F,
                hash_uint4_finish(pa, pb, pc, F32_BITS_1) as f32 * INV_UINT_MAX_F,
                hash_uint4_finish(pa, pb, pc, F32_BITS_2) as f32 * INV_UINT_MAX_F,
            ]
        }
        _ => {
            let (b0, b1, b2, b3) = (k[0].to_bits(), k[1].to_bits(), k[2].to_bits(), k[3].to_bits());
            [
                hash_uint4(b0, b1, b2, b3) as f32 * INV_UINT_MAX_F,
                hash_uint4(b2, b0, b3, b1) as f32 * INV_UINT_MAX_F,
                hash_uint4(b3, b2, b1, b0) as f32 * INV_UINT_MAX_F,
            ]
        }
    }
}

/// `hash_floatN_to_floatN`: Voronoi feature point offsets.
#[inline(always)]
pub fn hash_to_vec<const N: usize>(k: [f32; N]) -> [f32; N] {
    let mut o = [0.0; N];
    match N {
        1 => o[0] = hash_f1(k[0]),
        2 => {
            let (b0, b1) = (k[0].to_bits(), k[1].to_bits());
            o[0] = hash_uint2(b0, b1) as f32 * INV_UINT_MAX_F;
            o[1] = hash_uint3(b0, b1, F32_BITS_1) as f32 * INV_UINT_MAX_F;
        }
        3 => {
            let c = hash_to_color(k);
            o[0] = c[0];
            o[1] = c[1];
            o[2] = c[2];
        }
        _ => {
            let (b0, b1, b2, b3) = (k[0].to_bits(), k[1].to_bits(), k[2].to_bits(), k[3].to_bits());
            o[0] = hash_uint4(b0, b1, b2, b3) as f32 * INV_UINT_MAX_F;
            o[1] = hash_uint4(b3, b0, b1, b2) as f32 * INV_UINT_MAX_F;
            o[2] = hash_uint4(b2, b3, b0, b1) as f32 * INV_UINT_MAX_F;
            o[3] = hash_uint4(b1, b2, b3, b0) as f32 * INV_UINT_MAX_F;
        }
    }
    o
}

/// Reuse an already-computed `hash_to_vec(k)` to obtain `hash_to_color(k)`
/// without recomputing overlapping channels.
#[inline(always)]
fn color_from_vec_hash<const N: usize>(k: [f32; N], h: [f32; N]) -> [f32; 3] {
    match N {
        1 => {
            let b0 = k[0].to_bits();
            [h[0], hash_uint2(b0, F32_BITS_1) as f32 * INV_UINT_MAX_F, hash_uint2(b0, F32_BITS_2) as f32 * INV_UINT_MAX_F]
        }
        2 => {
            let (b0, b1) = (k[0].to_bits(), k[1].to_bits());
            [h[0], h[1], hash_uint3(b0, b1, F32_BITS_2) as f32 * INV_UINT_MAX_F]
        }
        3 => [h[0], h[1], h[2]],
        _ => {
            let (b0, b1, b2, b3) = (k[0].to_bits(), k[1].to_bits(), k[2].to_bits(), k[3].to_bits());
            [
                h[0],
                hash_uint4(b2, b0, b3, b1) as f32 * INV_UINT_MAX_F,
                hash_uint4(b3, b2, b1, b0) as f32 * INV_UINT_MAX_F,
            ]
        }
    }
}

// ---------------------------------------------------------------------------
// Perlin noise (`noise.h`)

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn negate_if(v: f32, c: u32) -> f32 {
    if c != 0 {
        -v
    } else {
        v
    }
}

#[inline(always)]
fn floorfrac(x: f32) -> (i32, f32) {
    let fl = x.floor();
    (fl as i32, x - fl)
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    (1.0 - t) * a + t * b
}

#[inline(always)]
fn bi_mix(v0: f32, v1: f32, v2: f32, v3: f32, x: f32, y: f32) -> f32 {
    let x1 = 1.0 - x;
    (1.0 - y) * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x)
}

#[inline(always)]
fn grad1(hash: u32, x: f32) -> f32 {
    let h = hash & 15;
    let g = 1.0 + (h & 7) as f32;
    negate_if(g, h & 8) * x
}

#[inline(always)]
fn grad2(hash: u32, x: f32, y: f32) -> f32 {
    let h = hash & 7;
    let u = if h < 4 { x } else { y };
    let v = 2.0 * if h < 4 { y } else { x };
    negate_if(u, h & 1) + negate_if(v, h & 2)
}

#[inline(always)]
fn grad3(hash: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let vt = if h == 12 || h == 14 { x } else { z };
    let v = if h < 4 { y } else { vt };
    negate_if(u, h & 1) + negate_if(v, h & 2)
}

#[inline(always)]
fn grad4(hash: u32, x: f32, y: f32, z: f32, w: f32) -> f32 {
    let h = hash & 31;
    let u = if h < 24 { x } else { y };
    let v = if h < 16 { y } else { z };
    let s = if h < 8 { z } else { w };
    negate_if(u, h & 1) + negate_if(v, h & 2) + negate_if(s, h & 4)
}

#[inline(always)]
fn perlin_1d(x: f32) -> f32 {
    let (xi, fx) = floorfrac(x);
    let u = fade(fx);
    let x0 = xi as u32;
    let x1 = xi.wrapping_add(1) as u32;
    lerp(grad1(hash_uint(x0), fx), grad1(hash_uint(x1), fx - 1.0), u)
}

#[inline(always)]
fn perlin_2d(x: f32, y: f32) -> f32 {
    let ((xi, fx), (yi, fy)) = (floorfrac(x), floorfrac(y));
    let (u, v) = (fade(fx), fade(fy));
    let (x0, x1) = (xi as u32, xi.wrapping_add(1) as u32);
    let (y0, y1) = (yi as u32, yi.wrapping_add(1) as u32);
    let (fx1, fy1) = (fx - 1.0, fy - 1.0);
    bi_mix(
        grad2(hash_uint2(x0, y0), fx, fy),
        grad2(hash_uint2(x1, y0), fx1, fy),
        grad2(hash_uint2(x0, y1), fx, fy1),
        grad2(hash_uint2(x1, y1), fx1, fy1),
        u,
        v,
    )
}

#[inline(always)]
fn perlin_3d(x: f32, y: f32, z: f32) -> f32 {
    let ((xi, fx), (yi, fy), (zi, fz)) = (floorfrac(x), floorfrac(y), floorfrac(z));
    let (u, v, w) = (fade(fx), fade(fy), fade(fz));
    let (x0, x1) = (xi as u32, xi.wrapping_add(1) as u32);
    let (y0, y1) = (yi as u32, yi.wrapping_add(1) as u32);
    let (z0, z1) = (zi as u32, zi.wrapping_add(1) as u32);
    let (fx1, fy1, fz1) = (fx - 1.0, fy - 1.0, fz - 1.0);

    let a = bi_mix(
        grad3(hash_uint3(x0, y0, z0), fx, fy, fz),
        grad3(hash_uint3(x1, y0, z0), fx1, fy, fz),
        grad3(hash_uint3(x0, y1, z0), fx, fy1, fz),
        grad3(hash_uint3(x1, y1, z0), fx1, fy1, fz),
        u,
        v,
    );
    let b = bi_mix(
        grad3(hash_uint3(x0, y0, z1), fx, fy, fz1),
        grad3(hash_uint3(x1, y0, z1), fx1, fy, fz1),
        grad3(hash_uint3(x0, y1, z1), fx, fy1, fz1),
        grad3(hash_uint3(x1, y1, z1), fx1, fy1, fz1),
        u,
        v,
    );
    lerp(a, b, w)
}

#[inline(always)]
fn perlin_4d(x: f32, y: f32, z: f32, w: f32) -> f32 {
    let ((xi, fx), (yi, fy), (zi, fz), (wi, fw)) = (floorfrac(x), floorfrac(y), floorfrac(z), floorfrac(w));
    let (u, v, t, s) = (fade(fx), fade(fy), fade(fz), fade(fw));
    let (x0, x1) = (xi as u32, xi.wrapping_add(1) as u32);
    let (y0, y1) = (yi as u32, yi.wrapping_add(1) as u32);
    let (z0, z1) = (zi as u32, zi.wrapping_add(1) as u32);
    let (w0, w1) = (wi as u32, wi.wrapping_add(1) as u32);
    let (fx1, fy1, fz1, fw1) = (fx - 1.0, fy - 1.0, fz - 1.0, fw - 1.0);

    // Pre-mix each of the 8 (x, y, z) corners once and finish for w0 and w1,
    // cutting Jenkins `mix` calls in half (16 -> 8).
    let (a000, b000, c000) = hash_uint4_premix(x0, y0, z0);
    let (a100, b100, c100) = hash_uint4_premix(x1, y0, z0);
    let (a010, b010, c010) = hash_uint4_premix(x0, y1, z0);
    let (a110, b110, c110) = hash_uint4_premix(x1, y1, z0);
    let (a001, b001, c001) = hash_uint4_premix(x0, y0, z1);
    let (a101, b101, c101) = hash_uint4_premix(x1, y0, z1);
    let (a011, b011, c011) = hash_uint4_premix(x0, y1, z1);
    let (a111, b111, c111) = hash_uint4_premix(x1, y1, z1);

    let cube0 = {
        let a = bi_mix(
            grad4(hash_uint4_finish(a000, b000, c000, w0), fx, fy, fz, fw),
            grad4(hash_uint4_finish(a100, b100, c100, w0), fx1, fy, fz, fw),
            grad4(hash_uint4_finish(a010, b010, c010, w0), fx, fy1, fz, fw),
            grad4(hash_uint4_finish(a110, b110, c110, w0), fx1, fy1, fz, fw),
            u,
            v,
        );
        let b = bi_mix(
            grad4(hash_uint4_finish(a001, b001, c001, w0), fx, fy, fz1, fw),
            grad4(hash_uint4_finish(a101, b101, c101, w0), fx1, fy, fz1, fw),
            grad4(hash_uint4_finish(a011, b011, c011, w0), fx, fy1, fz1, fw),
            grad4(hash_uint4_finish(a111, b111, c111, w0), fx1, fy1, fz1, fw),
            u,
            v,
        );
        lerp(a, b, t)
    };
    let cube1 = {
        let a = bi_mix(
            grad4(hash_uint4_finish(a000, b000, c000, w1), fx, fy, fz, fw1),
            grad4(hash_uint4_finish(a100, b100, c100, w1), fx1, fy, fz, fw1),
            grad4(hash_uint4_finish(a010, b010, c010, w1), fx, fy1, fz, fw1),
            grad4(hash_uint4_finish(a110, b110, c110, w1), fx1, fy1, fz, fw1),
            u,
            v,
        );
        let b = bi_mix(
            grad4(hash_uint4_finish(a001, b001, c001, w1), fx, fy, fz1, fw1),
            grad4(hash_uint4_finish(a101, b101, c101, w1), fx1, fy, fz1, fw1),
            grad4(hash_uint4_finish(a011, b011, c011, w1), fx, fy1, fz1, fw1),
            grad4(hash_uint4_finish(a111, b111, c111, w1), fx1, fy1, fz1, fw1),
            u,
            v,
        );
        lerp(a, b, t)
    };
    lerp(cube0, cube1, s)
}

/// Large inputs lose precision in floats: wrap them like Cycles does.
/// Fast path avoids libm `fmodf` for all finite coordinates within `(-1e5, 1e5)`.
#[inline(always)]
fn precision_wrap(p: f32) -> f32 {
    if p.abs() < 100_000.0 {
        p
    } else {
        let corr = if p.abs() >= 1_000_000.0 { 0.5 } else { 0.0 };
        p % 100_000.0 + corr
    }
}

#[inline(always)]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Signed Perlin noise in about [-1, 1] (`snoise_Nd`).
#[inline(always)]
pub fn snoise<const N: usize>(p: [f32; N]) -> f32 {
    match N {
        1 => 0.2500 * finite_or_zero(perlin_1d(precision_wrap(p[0]))),
        2 => 0.6616 * finite_or_zero(perlin_2d(precision_wrap(p[0]), precision_wrap(p[1]))),
        3 => 0.9820 * finite_or_zero(perlin_3d(precision_wrap(p[0]), precision_wrap(p[1]), precision_wrap(p[2]))),
        _ => 0.8344 * finite_or_zero(perlin_4d(precision_wrap(p[0]), precision_wrap(p[1]), precision_wrap(p[2]), precision_wrap(p[3]))),
    }
}

#[inline(always)]
fn scale<const N: usize>(p: [f32; N], s: f32) -> [f32; N] {
    let mut o = p;
    let mut i = 0;
    while i < N {
        o[i] *= s;
        i += 1;
    }
    o
}

#[inline(always)]
fn add<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    let mut o = a;
    let mut i = 0;
    while i < N {
        o[i] += b[i];
        i += 1;
    }
    o
}

/// The fractal Noise Texture types (Blender 4.1+ merged Musgrave into Noise).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseType {
    MultiFractal,
    RidgedMultiFractal,
    HybridMultiFractal,
    Fbm,
    HeteroTerrain,
}

impl NoiseType {
    pub fn from_name(s: &str) -> NoiseType {
        match s {
            "MULTIFRACTAL" => NoiseType::MultiFractal,
            "RIDGED_MULTIFRACTAL" => NoiseType::RidgedMultiFractal,
            "HYBRID_MULTIFRACTAL" => NoiseType::HybridMultiFractal,
            "HETERO_TERRAIN" => NoiseType::HeteroTerrain,
            _ => NoiseType::Fbm,
        }
    }
}

/// Fractal parameters shared by the noise types.
#[derive(Clone, Copy, Debug)]
pub struct Fractal {
    pub detail: f32,
    pub roughness: f32,
    pub lacunarity: f32,
    pub offset: f32,
    pub gain: f32,
    pub normalize: bool,
}

pub fn noise_fbm<const N: usize>(p: [f32; N], detail: f32, roughness: f32, lacunarity: f32, normalize: bool) -> f32 {
    let mut fscale = 1.0;
    let mut amp = 1.0;
    let mut maxamp = 0.0;
    let mut sum = 0.0;
    for _ in 0..=(detail as i32) {
        let t = snoise(scale(p, fscale));
        sum += t * amp;
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 {
        let t = snoise(scale(p, fscale));
        let sum2 = sum + t * amp;
        if normalize {
            lerp(0.5 * sum / maxamp + 0.5, 0.5 * sum2 / (maxamp + amp) + 0.5, rmd)
        } else {
            lerp(sum, sum2, rmd)
        }
    } else if normalize {
        0.5 * sum / maxamp + 0.5
    } else {
        sum
    }
}

fn noise_multi_fractal<const N: usize>(mut p: [f32; N], detail: f32, roughness: f32, lacunarity: f32) -> f32 {
    let mut value = 1.0;
    let mut pwr = 1.0;
    for _ in 0..=(detail as i32) {
        value *= pwr * snoise(p) + 1.0;
        pwr *= roughness;
        p = scale(p, lacunarity);
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 {
        value *= rmd * pwr * snoise(p) + 1.0;
    }
    value
}

fn noise_hetero_terrain<const N: usize>(mut p: [f32; N], detail: f32, roughness: f32, lacunarity: f32, offset: f32) -> f32 {
    let mut pwr = roughness;
    let mut value = offset + snoise(p);
    p = scale(p, lacunarity);
    for _ in 1..=(detail as i32) {
        let increment = (snoise(p) + offset) * pwr * value;
        value += increment;
        pwr *= roughness;
        p = scale(p, lacunarity);
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 {
        let increment = (snoise(p) + offset) * pwr * value;
        value += rmd * increment;
    }
    value
}

fn noise_hybrid_multi_fractal<const N: usize>(mut p: [f32; N], detail: f32, roughness: f32, lacunarity: f32, offset: f32, gain: f32) -> f32 {
    let mut pwr = 1.0;
    let mut value = 0.0;
    let mut weight = 1.0f32;
    let mut i = 0;
    while weight > 0.001 && i <= detail as i32 {
        if weight > 1.0 {
            weight = 1.0;
        }
        let signal = (snoise(p) + offset) * pwr;
        pwr *= roughness;
        value += weight * signal;
        weight *= gain * signal;
        p = scale(p, lacunarity);
        i += 1;
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 && weight > 0.001 {
        if weight > 1.0 {
            weight = 1.0;
        }
        let signal = (snoise(p) + offset) * pwr;
        value += rmd * weight * signal;
    }
    value
}

fn noise_ridged_multi_fractal<const N: usize>(mut p: [f32; N], detail: f32, roughness: f32, lacunarity: f32, offset: f32, gain: f32) -> f32 {
    let mut pwr = roughness;
    let mut signal = offset - snoise(p).abs();
    signal *= signal;
    let mut value = signal;
    for _ in 1..=(detail as i32) {
        p = scale(p, lacunarity);
        let weight = (signal * gain).clamp(0.0, 1.0);
        signal = offset - snoise(p).abs();
        signal *= signal;
        signal *= weight;
        value += signal * pwr;
        pwr *= roughness;
    }
    value
}

pub fn noise_select<const N: usize>(p: [f32; N], f: &Fractal, ty: NoiseType) -> f32 {
    match ty {
        NoiseType::MultiFractal => noise_multi_fractal(p, f.detail, f.roughness, f.lacunarity),
        NoiseType::Fbm => noise_fbm(p, f.detail, f.roughness, f.lacunarity, f.normalize),
        NoiseType::HybridMultiFractal => noise_hybrid_multi_fractal(p, f.detail, f.roughness, f.lacunarity, f.offset, f.gain),
        NoiseType::RidgedMultiFractal => noise_ridged_multi_fractal(p, f.detail, f.roughness, f.lacunarity, f.offset, f.gain),
        NoiseType::HeteroTerrain => noise_hetero_terrain(p, f.detail, f.roughness, f.lacunarity, f.offset),
    }
}

// Precomputed decorrelating `random_floatN_offset(seed)` tables for constant
// integer seeds 0..=5 and dimensions 0..4, avoiding repeated Jenkins hashes.
const SEED_BITS: [u32; 6] = [
    0x0000_0000, // 0.0
    0x3f80_0000, // 1.0
    0x4000_0000, // 2.0
    0x4040_0000, // 3.0
    0x4080_0000, // 4.0
    0x40a0_0000, // 5.0
];

const RANDOM_OFFSET_1D: [f32; 6] = {
    let mut t = [0.0; 6];
    let mut s = 0;
    while s < 6 {
        t[s] = 100.0 + (hash_uint(SEED_BITS[s]) as f32 * INV_UINT_MAX_F) * 100.0;
        s += 1;
    }
    t
};

const RANDOM_OFFSET_ND: [[f32; 4]; 6] = {
    let mut t = [[0.0; 4]; 6];
    let mut s = 0;
    while s < 6 {
        let mut i = 0;
        while i < 4 {
            t[s][i] = 100.0 + (hash_uint2(SEED_BITS[s], SEED_BITS[i]) as f32 * INV_UINT_MAX_F) * 100.0;
            i += 1;
        }
        s += 1;
    }
    t
};

/// `random_floatN_offset(seed)`: decorrelating offsets for the colour channels.
#[inline(always)]
fn random_offset_const<const N: usize>(seed: usize) -> [f32; N] {
    let mut o = [0.0; N];
    if N == 1 {
        o[0] = if seed < 6 { RANDOM_OFFSET_1D[seed] } else { 100.0 + hash_f1(seed as f32) * 100.0 };
    } else if N <= 4 && seed < 6 {
        let row = RANDOM_OFFSET_ND[seed];
        let mut i = 0;
        while i < N {
            o[i] = row[i];
            i += 1;
        }
    } else {
        let fs = seed as f32;
        for (i, x) in o.iter_mut().enumerate() {
            *x = 100.0 + hash_f2([fs, i as f32]) * 100.0;
        }
    }
    o
}

/// Noise Texture: (Fac, Color) at the already scaled point `p`.
pub fn noise_texture<const N: usize>(p: [f32; N], f: &Fractal, ty: NoiseType, distortion: f32, want_color: bool) -> (f32, [f32; 3]) {
    let mut p = p;
    if distortion != 0.0 {
        let mut d = [0.0; N];
        for (i, x) in d.iter_mut().enumerate() {
            *x = snoise(add(p, random_offset_const::<N>(i))) * distortion;
        }
        p = add(p, d);
    }
    let v = noise_select(p, f, ty);
    let c = if want_color {
        [v, noise_select(add(p, random_offset_const::<N>(N)), f, ty), noise_select(add(p, random_offset_const::<N>(N + 1)), f, ty)]
    } else {
        [v; 3]
    };
    (v, c)
}

// ---------------------------------------------------------------------------
// Voronoi (`voronoi.h`, Blender 4.x with fractal detail)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoronoiFeature {
    F1,
    F2,
    SmoothF1,
    DistanceToEdge,
    NSphereRadius,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoronoiMetric {
    Euclidean,
    Manhattan,
    Chebychev,
    Minkowski,
}

#[derive(Clone, Copy, Debug)]
pub struct VoronoiParams {
    pub scale: f32,
    pub detail: f32,
    pub roughness: f32,
    pub lacunarity: f32,
    /// Already halved and clamped to [0, 0.5], as Cycles does.
    pub smoothness: f32,
    pub exponent: f32,
    pub randomness: f32,
    pub max_distance: f32,
    pub normalize: bool,
    pub feature: VoronoiFeature,
    pub metric: VoronoiMetric,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VoronoiOutput {
    pub distance: f32,
    pub color: [f32; 3],
    /// Position in up to four dimensions (x, y, z, w; 1D keeps it in x).
    pub position: [f32; 4],
}

#[inline(always)]
fn dist_sq<const N: usize>(a: [f32; N], b: [f32; N]) -> f32 {
    let mut s = 0.0f32;
    let mut i = 0;
    while i < N {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    s
}

#[inline(always)]
fn dist_manhattan<const N: usize>(a: [f32; N], b: [f32; N]) -> f32 {
    let mut s = 0.0f32;
    let mut i = 0;
    while i < N {
        s += (a[i] - b[i]).abs();
        i += 1;
    }
    s
}

#[inline(always)]
fn dist_chebychev<const N: usize>(a: [f32; N], b: [f32; N]) -> f32 {
    let mut m = 0.0f32;
    let mut i = 0;
    while i < N {
        m = m.max((a[i] - b[i]).abs());
        i += 1;
    }
    m
}

#[inline(always)]
fn dist_minkowski_sum<const N: usize>(a: [f32; N], b: [f32; N], exp: f32) -> f32 {
    let mut s = 0.0f32;
    let mut i = 0;
    while i < N {
        s += (a[i] - b[i]).abs().powf(exp);
        i += 1;
    }
    s
}

#[inline(always)]
fn vdist<const N: usize>(a: [f32; N], b: [f32; N], p: &VoronoiParams) -> f32 {
    if N == 1 {
        return (a[0] - b[0]).abs();
    }
    match p.metric {
        VoronoiMetric::Euclidean => dist_sq(a, b).sqrt(),
        VoronoiMetric::Manhattan => dist_manhattan(a, b),
        VoronoiMetric::Chebychev => dist_chebychev(a, b),
        VoronoiMetric::Minkowski => dist_minkowski_sum(a, b, p.exponent).powf(1.0 / p.exponent),
    }
}

#[inline(always)]
fn make_arr<const N: usize>(x: f32, y: f32, z: f32, w: f32) -> [f32; N] {
    let full = [x, y, z, w];
    let mut o = [0.0; N];
    let mut i = 0;
    while i < N {
        o[i] = full[i];
        i += 1;
    }
    o
}

/// Neighbour cell offsets in Cycles' exact loop order (x fastest), radius `r`,
/// using nested loops with zero integer division/modulo.
#[inline(always)]
fn for_each_offset<const N: usize>(r: i32, mut f: impl FnMut([f32; N])) {
    match N {
        1 => {
            for ox in -r..=r {
                f(make_arr(ox as f32, 0.0, 0.0, 0.0));
            }
        }
        2 => {
            for oy in -r..=r {
                let fy = oy as f32;
                for ox in -r..=r {
                    f(make_arr(ox as f32, fy, 0.0, 0.0));
                }
            }
        }
        3 => {
            for oz in -r..=r {
                let fz = oz as f32;
                for oy in -r..=r {
                    let fy = oy as f32;
                    for ox in -r..=r {
                        f(make_arr(ox as f32, fy, fz, 0.0));
                    }
                }
            }
        }
        _ => {
            for ow in -r..=r {
                let fw = ow as f32;
                for oz in -r..=r {
                    let fz = oz as f32;
                    for oy in -r..=r {
                        let fy = oy as f32;
                        for ox in -r..=r {
                            f(make_arr(ox as f32, fy, fz, fw));
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn to4<const N: usize>(a: [f32; N]) -> [f32; 4] {
    let mut o = [0.0; 4];
    let mut i = 0;
    while i < N {
        o[i] = a[i];
        i += 1;
    }
    o
}

#[inline(always)]
fn split<const N: usize>(coord: [f32; N]) -> ([f32; N], [f32; N]) {
    let mut cell = [0.0; N];
    let mut local = [0.0; N];
    let mut i = 0;
    while i < N {
        let c = coord[i].floor();
        cell[i] = c;
        local[i] = coord[i] - c;
        i += 1;
    }
    (cell, local)
}

#[inline(always)]
fn feature_point_with_hash<const N: usize>(cell: [f32; N], off: [f32; N], randomness: f32) -> ([f32; N], [f32; N], [f32; N]) {
    let cell_off = add(cell, off);
    let h = hash_to_vec(cell_off);
    let mut p = off;
    let mut i = 0;
    while i < N {
        p[i] += h[i] * randomness;
        i += 1;
    }
    (p, h, cell_off)
}

#[inline(always)]
fn feature_point<const N: usize>(cell: [f32; N], off: [f32; N], randomness: f32) -> [f32; N] {
    if randomness == 0.0 {
        return off;
    }
    feature_point_with_hash(cell, off, randomness).0
}

fn voronoi_f1<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> VoronoiOutput {
    let (cell, local) = split(coord);
    let mut min_d = f32::MAX;
    let mut target_cell = cell;
    let mut target_pos = [0.0; N];
    let mut target_h = [0.0; N];
    let mut found = false;
    let rnd = p.randomness;

    if N == 1 {
        for_each_offset::<N>(1, |off| {
            let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
            let d = (pp[0] - local[0]).abs();
            if d < min_d {
                min_d = d;
                target_cell = co;
                target_pos = pp;
                target_h = h;
                found = true;
            }
        });
    } else {
        match p.metric {
            VoronoiMetric::Euclidean => {
                for_each_offset::<N>(1, |off| {
                    let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    let d2 = dist_sq(pp, local);
                    if d2 < min_d {
                        min_d = d2;
                        target_cell = co;
                        target_pos = pp;
                        target_h = h;
                        found = true;
                    }
                });
                if found {
                    min_d = min_d.sqrt();
                }
            }
            VoronoiMetric::Manhattan => {
                for_each_offset::<N>(1, |off| {
                    let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    let d = dist_manhattan(pp, local);
                    if d < min_d {
                        min_d = d;
                        target_cell = co;
                        target_pos = pp;
                        target_h = h;
                        found = true;
                    }
                });
            }
            VoronoiMetric::Chebychev => {
                for_each_offset::<N>(1, |off| {
                    let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    let d = dist_chebychev(pp, local);
                    if d < min_d {
                        min_d = d;
                        target_cell = co;
                        target_pos = pp;
                        target_h = h;
                        found = true;
                    }
                });
            }
            VoronoiMetric::Minkowski => {
                let exp = p.exponent;
                let inv_exp = 1.0 / exp;
                if exp > 0.0 {
                    for_each_offset::<N>(1, |off| {
                        let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                        let ds = dist_minkowski_sum(pp, local, exp);
                        if ds < min_d {
                            min_d = ds;
                            target_cell = co;
                            target_pos = pp;
                            target_h = h;
                            found = true;
                        }
                    });
                    if found {
                        min_d = min_d.powf(inv_exp);
                    }
                } else {
                    for_each_offset::<N>(1, |off| {
                        let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                        let d = dist_minkowski_sum(pp, local, exp).powf(inv_exp);
                        if d < min_d {
                            min_d = d;
                            target_cell = co;
                            target_pos = pp;
                            target_h = h;
                            found = true;
                        }
                    });
                }
            }
        }
    }

    let color = if !found || rnd == 0.0 { hash_to_color(target_cell) } else { color_from_vec_hash(target_cell, target_h) };
    VoronoiOutput { distance: min_d, color, position: to4(add(target_pos, cell)) }
}

#[inline(always)]
fn smoothstep01(x: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        (3.0 - 2.0 * x) * x * x
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn smooth_f1_accum<const N: usize>(
    first: &mut bool,
    sd: &mut f32,
    sc: &mut [f32; 3],
    sp: &mut [f32; N],
    d: f32,
    pp: [f32; N],
    h_vec: [f32; N],
    co: [f32; N],
    sm: f32,
    inv_sm_half: f32,
    inv_corr_denom: f32,
    rnd: f32,
) {
    if *first {
        *first = false;
        *sd = d;
        *sc = if rnd == 0.0 { hash_to_color(co) } else { color_from_vec_hash(co, h_vec) };
        *sp = pp;
        return;
    }
    let t = 0.5 + (*sd - d) * inv_sm_half;
    if t <= 0.0 {
        return;
    }
    let h = smoothstep01(t);
    let mut corr = sm * h * (1.0 - h);
    *sd = lerp(*sd, d, h) - corr;
    corr *= inv_corr_denom;
    let cc = if rnd == 0.0 { hash_to_color(co) } else { color_from_vec_hash(co, h_vec) };
    sc[0] = lerp(sc[0], cc[0], h) - corr;
    sc[1] = lerp(sc[1], cc[1], h) - corr;
    sc[2] = lerp(sc[2], cc[2], h) - corr;
    let mut i = 0;
    while i < N {
        sp[i] = lerp(sp[i], pp[i], h) - corr;
        i += 1;
    }
}

fn voronoi_smooth_f1<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> VoronoiOutput {
    let (cell, local) = split(coord);
    let mut sd = 0.0f32;
    let mut sc = [0.0f32; 3];
    let mut sp = [0.0f32; N];
    let mut first = true;
    let sm = p.smoothness;
    let inv_sm_half = 0.5 / sm;
    let inv_corr_denom = 1.0 / (1.0 + 3.0 * sm);
    let rnd = p.randomness;

    if N == 1 {
        for_each_offset::<N>(2, |off| {
            let (pp, hv, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
            let d = (pp[0] - local[0]).abs();
            smooth_f1_accum(&mut first, &mut sd, &mut sc, &mut sp, d, pp, hv, co, sm, inv_sm_half, inv_corr_denom, rnd);
        });
    } else {
        match p.metric {
            VoronoiMetric::Euclidean => {
                for_each_offset::<N>(2, |off| {
                    let (pp, hv, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    let d2 = dist_sq(pp, local);
                    if sm > 0.0 && !first {
                        let thresh = sd + sm;
                        if thresh <= 0.0 || d2 >= thresh * thresh {
                            return;
                        }
                    }
                    smooth_f1_accum(&mut first, &mut sd, &mut sc, &mut sp, d2.sqrt(), pp, hv, co, sm, inv_sm_half, inv_corr_denom, rnd);
                });
            }
            VoronoiMetric::Manhattan => {
                for_each_offset::<N>(2, |off| {
                    let (pp, hv, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    let d = dist_manhattan(pp, local);
                    smooth_f1_accum(&mut first, &mut sd, &mut sc, &mut sp, d, pp, hv, co, sm, inv_sm_half, inv_corr_denom, rnd);
                });
            }
            VoronoiMetric::Chebychev => {
                for_each_offset::<N>(2, |off| {
                    let (pp, hv, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    let d = dist_chebychev(pp, local);
                    smooth_f1_accum(&mut first, &mut sd, &mut sc, &mut sp, d, pp, hv, co, sm, inv_sm_half, inv_corr_denom, rnd);
                });
            }
            VoronoiMetric::Minkowski => {
                let exp = p.exponent;
                let inv_exp = 1.0 / exp;
                for_each_offset::<N>(2, |off| {
                    let (pp, hv, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    let d = dist_minkowski_sum(pp, local, exp).powf(inv_exp);
                    smooth_f1_accum(&mut first, &mut sd, &mut sc, &mut sp, d, pp, hv, co, sm, inv_sm_half, inv_corr_denom, rnd);
                });
            }
        }
    }

    VoronoiOutput { distance: sd, color: sc, position: to4(add(cell, sp)) }
}

fn voronoi_f2<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> VoronoiOutput {
    let (cell, local) = split(coord);
    let (mut d1, mut d2) = (f32::MAX, f32::MAX);
    let (mut c1, mut c2) = (cell, cell);
    let (mut p1, mut p2) = ([0.0; N], [0.0; N]);
    let (mut h1, mut h2) = ([0.0; N], [0.0; N]);
    let mut found2 = false;
    let rnd = p.randomness;

    let mut update = |d: f32, pp: [f32; N], h: [f32; N], co: [f32; N]| {
        if d < d1 {
            if d1 < f32::MAX {
                found2 = true;
            }
            d2 = d1;
            d1 = d;
            c2 = c1;
            c1 = co;
            p2 = p1;
            p1 = pp;
            h2 = h1;
            h1 = h;
        } else if d < d2 {
            d2 = d;
            c2 = co;
            p2 = pp;
            h2 = h;
            found2 = true;
        }
    };

    if N == 1 {
        for_each_offset::<N>(1, |off| {
            let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
            update((pp[0] - local[0]).abs(), pp, h, co);
        });
    } else {
        match p.metric {
            VoronoiMetric::Euclidean => {
                for_each_offset::<N>(1, |off| {
                    let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    update(dist_sq(pp, local), pp, h, co);
                });
                if found2 {
                    d2 = d2.sqrt();
                }
            }
            VoronoiMetric::Manhattan => {
                for_each_offset::<N>(1, |off| {
                    let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    update(dist_manhattan(pp, local), pp, h, co);
                });
            }
            VoronoiMetric::Chebychev => {
                for_each_offset::<N>(1, |off| {
                    let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                    update(dist_chebychev(pp, local), pp, h, co);
                });
            }
            VoronoiMetric::Minkowski => {
                let exp = p.exponent;
                let inv_exp = 1.0 / exp;
                if exp > 0.0 {
                    for_each_offset::<N>(1, |off| {
                        let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                        update(dist_minkowski_sum(pp, local, exp), pp, h, co);
                    });
                    if found2 {
                        d2 = d2.powf(inv_exp);
                    }
                } else {
                    for_each_offset::<N>(1, |off| {
                        let (pp, h, co) = if rnd == 0.0 { (off, [0.0; N], add(cell, off)) } else { feature_point_with_hash(cell, off, rnd) };
                        update(dist_minkowski_sum(pp, local, exp).powf(inv_exp), pp, h, co);
                    });
                }
            }
        }
    }

    let color = if !found2 || rnd == 0.0 { hash_to_color(c2) } else { color_from_vec_hash(c2, h2) };
    VoronoiOutput { distance: d2, color, position: to4(add(p2, cell)) }
}

fn voronoi_distance_to_edge<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> f32 {
    let (cell, local) = split(coord);
    if N == 1 {
        let c = cell[0];
        let l = local[0];
        let mid = hash_f1(c) * p.randomness;
        let left = -1.0 + hash_f1(c - 1.0) * p.randomness;
        let right = 1.0 + hash_f1(c + 1.0) * p.randomness;
        return ((mid + left) * 0.5 - l).abs().min(((mid + right) * 0.5 - l).abs());
    }
    // Cache all 3^N neighbor vectors (<= 81 for N <= 4) so Pass 2 avoids
    // re-hashing every neighbor cell.
    let mut pts = [[0.0f32; N]; 81];
    let mut count = 0usize;
    let mut closest = [0.0; N];
    let mut min_d = f32::MAX;
    for_each_offset::<N>(1, |off| {
        let mut v = feature_point(cell, off, p.randomness);
        let mut d2 = 0.0f32;
        let mut i = 0;
        while i < N {
            v[i] -= local[i];
            d2 += v[i] * v[i];
            i += 1;
        }
        pts[count] = v;
        count += 1;
        if d2 < min_d {
            min_d = d2;
            closest = v;
        }
    });
    min_d = f32::MAX;
    for &v in &pts[..count] {
        let mut pl = 0.0f32;
        let mut dot_mid_perp = 0.0f32;
        let mut i = 0;
        while i < N {
            let perp = v[i] - closest[i];
            pl += perp * perp;
            dot_mid_perp += (closest[i] + v[i]) * perp;
            i += 1;
        }
        if pl > 0.0001 {
            let de = dot_mid_perp * (0.5 / pl.sqrt());
            min_d = min_d.min(de);
        }
    }
    min_d
}

fn voronoi_n_sphere_radius<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> f32 {
    let (cell, local) = split(coord);
    let mut closest = [0.0; N];
    let mut closest_off = [0.0; N];
    let mut min_d2 = f32::MAX;
    for_each_offset::<N>(1, |off| {
        let pp = feature_point(cell, off, p.randomness);
        let d2 = dist_sq(pp, local);
        if d2 < min_d2 {
            min_d2 = d2;
            closest = pp;
            closest_off = off;
        }
    });
    min_d2 = f32::MAX;
    for_each_offset::<N>(1, |off| {
        let mut all_zero = true;
        let mut i = 0;
        while i < N {
            if off[i] != 0.0 {
                all_zero = false;
                break;
            }
            i += 1;
        }
        if all_zero {
            return;
        }
        let o = add(off, closest_off);
        let pp = feature_point(cell, o, p.randomness);
        let d2 = dist_sq(closest, pp);
        if d2 < min_d2 {
            min_d2 = d2;
        }
    });
    min_d2.sqrt() * 0.5
}

#[inline(always)]
fn octave<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> VoronoiOutput {
    match p.feature {
        VoronoiFeature::F2 => voronoi_f2(p, coord),
        VoronoiFeature::SmoothF1 if p.smoothness != 0.0 => voronoi_smooth_f1(p, coord),
        _ => voronoi_f1(p, coord),
    }
}

/// `fractal_voronoi_x_fx`: F1/F2/Smooth F1 with fractal detail.
fn fractal_voronoi<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> VoronoiOutput {
    let mut amplitude = 1.0;
    let mut max_amplitude = 0.0;
    let mut sc = 1.0;
    let mut out = VoronoiOutput::default();
    let zero_input = p.detail == 0.0 || p.roughness == 0.0;
    let max_i = p.detail.ceil();
    let mut i = 0;
    while i as f32 <= max_i {
        let o = octave(p, scale(coord, sc));
        if zero_input {
            max_amplitude = 1.0;
            out = o;
            break;
        } else if i as f32 <= p.detail {
            max_amplitude += amplitude;
            out.distance += o.distance * amplitude;
            let inv_sc = 1.0 / sc;
            for k in 0..3 {
                out.color[k] += o.color[k] * amplitude;
            }
            for k in 0..4 {
                out.position[k] = lerp(out.position[k], o.position[k] * inv_sc, amplitude);
            }
            sc *= p.lacunarity;
            amplitude *= p.roughness;
        } else {
            let rem = p.detail - p.detail.floor();
            if rem != 0.0 {
                let inv_sc = 1.0 / sc;
                max_amplitude = lerp(max_amplitude, max_amplitude + amplitude, rem);
                out.distance = lerp(out.distance, out.distance + o.distance * amplitude, rem);
                for k in 0..3 {
                    out.color[k] = lerp(out.color[k], out.color[k] + o.color[k] * amplitude, rem);
                }
                for k in 0..4 {
                    out.position[k] = lerp(out.position[k], lerp(out.position[k], o.position[k] * inv_sc, amplitude), rem);
                }
            }
        }
        i += 1;
    }
    if p.normalize {
        let inv_max = 1.0 / max_amplitude;
        out.distance /= max_amplitude * p.max_distance;
        for c in &mut out.color {
            *c *= inv_max;
        }
    }
    if p.scale != 0.0 {
        let inv_scale = 1.0 / p.scale;
        for x in &mut out.position {
            *x *= inv_scale;
        }
    } else {
        out.position = [0.0; 4];
    }
    out
}

fn fractal_voronoi_distance_to_edge<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> f32 {
    let mut amplitude = 1.0;
    let mut max_amplitude = p.max_distance;
    let mut sc = 1.0;
    let mut distance = 8.0f32;
    let zero_input = p.detail == 0.0 || p.roughness == 0.0;
    let max_i = p.detail.ceil();
    let mut i = 0;
    while i as f32 <= max_i {
        let od = voronoi_distance_to_edge(p, scale(coord, sc));
        if zero_input {
            distance = od;
            break;
        } else if i as f32 <= p.detail {
            let inv_sc = 1.0 / sc;
            max_amplitude = lerp(max_amplitude, p.max_distance * inv_sc, amplitude);
            distance = lerp(distance, distance.min(od * inv_sc), amplitude);
            sc *= p.lacunarity;
            amplitude *= p.roughness;
        } else {
            let rem = p.detail - p.detail.floor();
            if rem != 0.0 {
                let inv_sc = 1.0 / sc;
                let la = lerp(max_amplitude, p.max_distance * inv_sc, amplitude);
                max_amplitude = lerp(max_amplitude, la, rem);
                let ld = lerp(distance, distance.min(od * inv_sc), amplitude);
                distance = lerp(distance, distance.min(ld), rem);
            }
        }
        i += 1;
    }
    if p.normalize {
        distance /= max_amplitude;
    }
    distance
}

/// Voronoi Texture at the already scaled point; `params.max_distance` is
/// filled in here.
pub fn voronoi<const N: usize>(mut params: VoronoiParams, coord: [f32; N]) -> (VoronoiOutput, f32) {
    let r = 0.5 + 0.5 * params.randomness;
    params.max_distance = match params.feature {
        VoronoiFeature::DistanceToEdge => r,
        _ => {
            let d = if N == 1 { r } else { vdist([0.0; N], [r; N], &params) };
            d * if params.feature == VoronoiFeature::F2 { 2.0 } else { 1.0 }
        }
    };
    match params.feature {
        VoronoiFeature::DistanceToEdge => (VoronoiOutput { distance: fractal_voronoi_distance_to_edge(&params, coord), ..Default::default() }, 0.0),
        VoronoiFeature::NSphereRadius => (VoronoiOutput::default(), voronoi_n_sphere_radius(&params, coord)),
        _ => (fractal_voronoi(&params, coord), 0.0),
    }
}

// ---------------------------------------------------------------------------
// Other procedurals

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveType {
    Bands,
    Rings,
}

/// Wave Texture (`svm_wave`): direction 0..3 = X, Y, Z, diagonal/spherical;
/// profile 0 sine, 1 saw, 2 triangle. `p` is already scaled.
#[allow(clippy::too_many_arguments)]
pub fn wave(ty: WaveType, direction: u8, profile: u8, p: [f32; 3], distortion: f32, detail: f32, dscale: f32, droughness: f32, phase: f32) -> f32 {
    let p = [(p[0] + 0.000001) * 0.999999, (p[1] + 0.000001) * 0.999999, (p[2] + 0.000001) * 0.999999];
    let mut n = match ty {
        WaveType::Bands => match direction {
            0 => p[0] * 20.0,
            1 => p[1] * 20.0,
            2 => p[2] * 20.0,
            _ => (p[0] + p[1] + p[2]) * 10.0,
        },
        WaveType::Rings => {
            let mut rp = p;
            match direction {
                0 => rp[0] = 0.0,
                1 => rp[1] = 0.0,
                2 => rp[2] = 0.0,
                _ => {}
            }
            (rp[0] * rp[0] + rp[1] * rp[1] + rp[2] * rp[2]).sqrt() * 20.0
        }
    };
    n += phase;
    if distortion != 0.0 {
        n += distortion * (noise_fbm([p[0] * dscale, p[1] * dscale, p[2] * dscale], detail, droughness, 2.0, true) * 2.0 - 1.0);
    }
    match profile {
        0 => 0.5 + 0.5 * (n - FRAC_PI_2).sin(),
        1 => {
            let n = n * INV_TAU;
            n - n.floor()
        }
        _ => {
            let n = n * INV_TAU;
            (n - (n + 0.5).floor()).abs() * 2.0
        }
    }
}

/// Magic Texture (`svm_magic`) at the already scaled point.
pub fn magic(p: [f32; 3], depth: i32, distortion: f32) -> [f32; 3] {
    let mut x = ((p[0] + p[1] + p[2]) * 5.0).sin();
    let mut y = ((-p[0] + p[1] - p[2]) * 5.0).cos();
    let mut z = -((-p[0] - p[1] + p[2]) * 5.0).cos();
    let d = distortion;
    if depth > 0 {
        x *= d;
        y *= d;
        z *= d;
        y = -(x - y + z).cos();
        y *= d;
        if depth > 1 {
            x = (x - y - z).cos();
            x *= d;
            if depth > 2 {
                z = (-x - y - z).sin();
                z *= d;
                if depth > 3 {
                    x = -(-x + y - z).cos();
                    x *= d;
                    if depth > 4 {
                        y = -(-x + y + z).sin();
                        y *= d;
                        if depth > 5 {
                            y = -(-x + y + z).cos();
                            y *= d;
                            if depth > 6 {
                                x = (x + y + z).cos();
                                x *= d;
                                if depth > 7 {
                                    z = (x + y - z).sin();
                                    z *= d;
                                    if depth > 8 {
                                        x = -(-x - y + z).cos();
                                        x *= d;
                                        if depth > 9 {
                                            y = -(x - y + z).sin();
                                            y *= d;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if d != 0.0 {
        let inv_d2 = 0.5 / d;
        x *= inv_d2;
        y *= inv_d2;
        z *= inv_d2;
    }
    [0.5 - x, 0.5 - y, 0.5 - z]
}

/// Checker Texture (`svm_checker`) at the already scaled point: 1 or 0.
#[inline]
pub fn checker(p: [f32; 3]) -> f32 {
    let xi = (((p[0] + 0.000001) * 0.999999).floor() as i32).unsigned_abs() & 1;
    let yi = (((p[1] + 0.000001) * 0.999999).floor() as i32).unsigned_abs() & 1;
    let zi = (((p[2] + 0.000001) * 0.999999).floor() as i32).unsigned_abs() & 1;
    if ((xi == yi) as u32) == zi {
        1.0
    } else {
        0.0
    }
}

#[inline(always)]
fn brick_noise(n: u32) -> f32 {
    let n = n.wrapping_add(1013) & 0x7fff_ffff;
    let n = (n >> 13) ^ n;
    let nn = n.wrapping_mul(n.wrapping_mul(n).wrapping_mul(60493).wrapping_add(19990303)).wrapping_add(1376312589) & 0x7fff_ffff;
    nn as f32 * (0.5 / 1073741824.0)
}

/// Brick Texture settings (the node's properties and inputs).
#[derive(Clone, Copy, Debug)]
pub struct Brick {
    pub mortar_size: f32,
    pub mortar_smooth: f32,
    pub bias: f32,
    pub brick_width: f32,
    pub row_height: f32,
    pub offset: f32,
    pub offset_frequency: i32,
    pub squash: f32,
    pub squash_frequency: i32,
}

/// `svm_brick`: (tint, mortar factor) at the already scaled point.
pub fn brick(p: [f32; 3], b: &Brick) -> (f32, f32) {
    let mut brick_width = b.brick_width;
    let row_height = b.row_height;
    let mut offset = 0.0;
    let rownum = (p[1] / row_height).floor() as i32;
    if b.offset_frequency != 0 && b.squash_frequency != 0 {
        if rownum.wrapping_rem(b.squash_frequency) == 0 {
            brick_width *= b.squash;
        }
        if rownum.wrapping_rem(b.offset_frequency) == 0 {
            offset = brick_width * b.offset;
        }
    }
    let px = p[0] + offset;
    let bricknum = (px / brick_width).floor() as i32;
    let x = px - brick_width * bricknum as f32;
    let y = p[1] - row_height * rownum as f32;
    let seed = (rownum.wrapping_shl(16)).wrapping_add(bricknum & 0xFFFF) as u32;
    let tint = (brick_noise(seed) + b.bias).clamp(0.0, 1.0);
    let min_dist = x.min(y).min((brick_width - x).min(row_height - y));
    let mortar = if min_dist >= b.mortar_size {
        0.0
    } else if b.mortar_smooth == 0.0 {
        1.0
    } else {
        let md = 1.0 - min_dist / b.mortar_size;
        if md < b.mortar_smooth {
            let f = md / b.mortar_smooth;
            let ff = f * f;
            3.0 * ff - 2.0 * ff * f
        } else {
            1.0
        }
    };
    (tint, mortar)
}

/// Gradient Texture types in Blender's enum order.
#[inline]
pub fn gradient(p: [f32; 3], ty: u8) -> f32 {
    let (x, y, z) = (p[0], p[1], p[2]);
    let f = match ty {
        0 => x,
        1 => {
            let r = x.max(0.0);
            r * r
        }
        2 => {
            let r = x.clamp(0.0, 1.0);
            let t = r * r;
            3.0 * t - 2.0 * t * r
        }
        3 => (x + y) * 0.5,
        4 => y.atan2(x) * INV_TAU + 0.5,
        _ => {
            let r = (1.0 - (x * x + y * y + z * z).sqrt()).max(0.0);
            if ty == 5 {
                r * r
            } else {
                r
            }
        }
    };
    f.clamp(0.0, 1.0)
}

/// White Noise Texture: (Value, Color).
#[inline]
pub fn white_noise<const N: usize>(p: [f32; N]) -> (f32, [f32; 3]) {
    let c = hash_to_color(p);
    (c[0], c)
}

// ---------------------------------------------------------------------------
// Gabor noise (Blender 4.3's `gabor.h`)

const GABOR_IMPULSES: usize = 8;

#[inline(always)]
fn unit_interval_dist_sq(x: f32) -> f32 {
    let d = if x < 0.0 {
        -x
    } else if x > 1.0 {
        x - 1.0
    } else {
        0.0
    };
    d * d
}

#[inline(always)]
fn gabor_kernel_2d(p: [f32; 2], d2: f32, frequency: f32, orientation: f32) -> [f32; 2] {
    let pi_d2 = PI * d2;
    let hann = 0.5 + 0.5 * pi_d2.cos();
    let env = (-pi_d2).exp() * hann;
    let (so, co) = orientation.sin_cos();
    let angle = TAU * frequency * (p[0] * co + p[1] * so);
    let (sa, ca) = angle.sin_cos();
    [env * ca, env * sa]
}

#[inline(always)]
fn gabor_kernel_3d(p: [f32; 3], d2: f32, frequency: f32, orientation: [f32; 3]) -> [f32; 2] {
    let pi_d2 = PI * d2;
    let hann = 0.5 + 0.5 * pi_d2.cos();
    let env = (-pi_d2).exp() * hann;
    let angle = TAU * frequency * (p[0] * orientation[0] + p[1] * orientation[1] + p[2] * orientation[2]);
    let (sa, ca) = angle.sin_cos();
    [env * ca, env * sa]
}

fn gabor_cell_2d(cell: [f32; 2], pos: [f32; 2], frequency: f32, isotropy: f32, base: f32) -> [f32; 2] {
    // Reject the entire cell if no point in [0, 1]^2 can be within unit radius of `pos`.
    if unit_interval_dist_sq(pos[0]) + unit_interval_dist_sq(pos[1]) >= 1.0 {
        return [0.0; 2];
    }
    let (b0, b1) = (cell[0].to_bits(), cell[1].to_bits());
    let mut noise = [0.0; 2];
    for i in 0..GABOR_IMPULSES {
        let fi = i as f32 * 3.0;
        let b_fi1 = (fi + 1.0).to_bits();
        // Progressive rejection on center coordinates before hashing orientation or weight.
        let cx = hash_uint3(b0, b1, b_fi1) as f32 * INV_UINT_MAX_F;
        let dx = pos[0] - cx;
        let d2x = dx * dx;
        if d2x >= 1.0 {
            continue;
        }
        let cy = hash_uint4(b0, b1, b_fi1, F32_BITS_1) as f32 * INV_UINT_MAX_F;
        let dy = pos[1] - cy;
        let d2 = d2x + dy * dy;
        if d2 >= 1.0 {
            continue;
        }
        let orientation = if isotropy == 0.0 {
            base
        } else {
            let rand_orient = (hash_uint3(b0, b1, fi.to_bits()) as f32 * INV_UINT_MAX_F - 0.5) * PI;
            base + rand_orient * isotropy
        };
        let w = if (hash_uint3(b0, b1, (fi + 2.0).to_bits()) as f32 * INV_UINT_MAX_F) < 0.5 { -1.0 } else { 1.0 };
        let k = gabor_kernel_2d([dx, dy], d2, frequency, orientation);
        noise[0] += w * k[0];
        noise[1] += w * k[1];
    }
    noise
}

#[allow(clippy::too_many_arguments)]
fn gabor_cell_3d(cell: [f32; 3], pos: [f32; 3], frequency: f32, isotropy: f32, base: [f32; 3], base_inc: f32, base_az: f32) -> [f32; 2] {
    // Reject the entire cell if no point in [0, 1]^3 can be within unit radius of `pos`.
    if unit_interval_dist_sq(pos[0]) + unit_interval_dist_sq(pos[1]) + unit_interval_dist_sq(pos[2]) >= 1.0 {
        return [0.0; 2];
    }
    let (b0, b1, b2) = (cell[0].to_bits(), cell[1].to_bits(), cell[2].to_bits());
    // `hash_uint4_premix(b0, b1, b2)` is identical for all 8 impulses' first channel,
    // orientation[0], and weight!
    let (pa, pb, pc) = hash_uint4_premix(b0, b1, b2);
    let mut noise = [0.0; 2];
    let pi_iso = PI * isotropy;
    for i in 0..GABOR_IMPULSES {
        let fi = i as f32 * 3.0;
        let b_fi1 = (fi + 1.0).to_bits();
        // Progressive rejection on center coordinates before computing orientation or weight.
        let cx = hash_uint4_finish(pa, pb, pc, b_fi1) as f32 * INV_UINT_MAX_F;
        let dx = pos[0] - cx;
        let d2x = dx * dx;
        if d2x >= 1.0 {
            continue;
        }
        let cy = hash_uint4(b2, b0, b_fi1, b1) as f32 * INV_UINT_MAX_F;
        let dy = pos[1] - cy;
        let d2xy = d2x + dy * dy;
        if d2xy >= 1.0 {
            continue;
        }
        let cz = hash_uint4(b_fi1, b2, b1, b0) as f32 * INV_UINT_MAX_F;
        let dz = pos[2] - cz;
        let d2 = d2xy + dz * dz;
        if d2 >= 1.0 {
            continue;
        }
        let orientation = if isotropy == 0.0 {
            base
        } else {
            let b_fi = fi.to_bits();
            let r0 = hash_uint4_finish(pa, pb, pc, b_fi) as f32 * INV_UINT_MAX_F;
            let r1 = hash_uint4(b_fi, b0, b1, b2) as f32 * INV_UINT_MAX_F;
            let (si, ci) = (base_inc + r0 * pi_iso).sin_cos();
            let (sa, ca) = (base_az + r1 * pi_iso).sin_cos();
            [si * ca, si * sa, ci]
        };
        let w = if (hash_uint4_finish(pa, pb, pc, (fi + 2.0).to_bits()) as f32 * INV_UINT_MAX_F) < 0.5 { -1.0 } else { 1.0 };
        let k = gabor_kernel_3d([dx, dy, dz], d2, frequency, orientation);
        noise[0] += w * k[0];
        noise[1] += w * k[1];
    }
    noise
}

/// Gabor Texture: (Value, Phase, Intensity) at the already scaled point.
/// `orientation` is the 2D angle in `[0]` or the 3D direction.
pub fn gabor(p: [f32; 3], three_d: bool, frequency: f32, anisotropy: f32, orientation_2d: f32, orientation_3d: [f32; 3]) -> (f32, f32, f32) {
    let frequency = frequency.max(0.001);
    let isotropy = 1.0 - anisotropy.clamp(0.0, 1.0);
    let (phasor, sd) = if three_d {
        let l = (orientation_3d[0] * orientation_3d[0] + orientation_3d[1] * orientation_3d[1] + orientation_3d[2] * orientation_3d[2]).sqrt();
        let o = if l > 0.0 {
            let inv_l = 1.0 / l;
            [orientation_3d[0] * inv_l, orientation_3d[1] * inv_l, orientation_3d[2] * inv_l]
        } else {
            [0.0, 0.0, 1.0]
        };
        // Hoist base spherical angles once across all 27 cells * 8 impulses.
        let (base_inc, base_az) = if isotropy == 0.0 {
            (0.0, 0.0)
        } else {
            let inc = o[2].clamp(-1.0, 1.0).acos();
            let rxy = (o[0] * o[0] + o[1] * o[1]).sqrt();
            let sgn = if o[1] > 0.0 {
                1.0
            } else if o[1] < 0.0 {
                -1.0
            } else {
                0.0
            };
            let az = sgn * if rxy > 0.0 { (o[0] / rxy).clamp(-1.0, 1.0).acos() } else { 0.0 };
            (inc, az)
        };
        let cell = [p[0].floor(), p[1].floor(), p[2].floor()];
        let local = [p[0] - cell[0], p[1] - cell[1], p[2] - cell[2]];
        let mut sum = [0.0; 2];
        for oz in -1..=1 {
            let fz = oz as f32;
            let cz = cell[2] + fz;
            let lz = local[2] - fz;
            for oy in -1..=1 {
                let fy = oy as f32;
                let cy = cell[1] + fy;
                let ly = local[1] - fy;
                for ox in -1..=1 {
                    let fx = ox as f32;
                    let v = gabor_cell_3d([cell[0] + fx, cy, cz], [local[0] - fx, ly, lz], frequency, isotropy, o, base_inc, base_az);
                    sum[0] += v[0];
                    sum[1] += v[1];
                }
            }
        }
        let integral = 1.0 / (4.0 * core::f32::consts::SQRT_2);
        (sum, (GABOR_IMPULSES as f32 * 0.5 * integral).sqrt())
    } else {
        let cell = [p[0].floor(), p[1].floor()];
        let local = [p[0] - cell[0], p[1] - cell[1]];
        let mut sum = [0.0; 2];
        for oy in -1..=1 {
            let fy = oy as f32;
            let cy = cell[1] + fy;
            let ly = local[1] - fy;
            for ox in -1..=1 {
                let fx = ox as f32;
                let v = gabor_cell_2d([cell[0] + fx, cy], [local[0] - fx, ly], frequency, isotropy, orientation_2d);
                sum[0] += v[0];
                sum[1] += v[1];
            }
        }
        (sum, (GABOR_IMPULSES as f32 * 0.5 * 0.25f32).sqrt())
    };
    let inv_norm = 1.0 / (6.0 * sd);
    let value = (phasor[1] * inv_norm) * 0.5 + 0.5;
    let phase = (phasor[1].atan2(phasor[0]) + PI) * INV_TAU;
    let intensity = (phasor[0] * phasor[0] + phasor[1] * phasor[1]).sqrt() * inv_norm;
    (value, phase, intensity)
}

// ---------------------------------------------------------------------------
// Coordinate maps

/// `map_to_tube`: cylindrical (u, v) of a direction about Z.
pub fn map_to_tube(d: [f32; 3]) -> (f32, f32) {
    let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
    if len > 0.0 {
        let inv_len = 1.0 / len;
        ((1.0 - (d[0] * inv_len).atan2(d[1] * inv_len) / PI) * 0.5, (d[2] + 1.0) * 0.5)
    } else {
        (0.0, 0.0)
    }
}

/// `map_to_sphere`: spherical (u, v) of a direction.
pub fn map_to_sphere(d: [f32; 3]) -> (f32, f32) {
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len > 0.0 {
        let u = if d[0] == 0.0 && d[1] == 0.0 { 0.0 } else { (1.0 - d[0].atan2(d[1]) / PI) * 0.5 };
        (u, 1.0 - (d[2] / len).clamp(-1.0, 1.0).acos() / PI)
    } else {
        (0.0, 0.0)
    }
}

/// `direction_to_mirrorball`.
pub fn direction_to_mirrorball(d: [f32; 3]) -> (f32, f32) {
    let mut d = d;
    d[1] -= 1.0;
    let div = 2.0 * (-0.5 * d[1]).max(0.0).sqrt();
    if div > 0.0 {
        let inv = 1.0 / div;
        d[0] *= inv;
        d[2] *= inv;
    }
    (0.5 * (d[0] + 1.0), 0.5 * (d[2] + 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn hashes_match_lookup3() {
        // Reference values from an independent Python port of Bob Jenkins'
        // lookup3 `hashword` with Blender's initval 13.
        assert_eq!(hash_uint(0), 0x9519dc65);
        assert_eq!(hash_uint(1), 0x4ad7c6a0);
        assert_eq!(hash_uint2(1, 2), 0x1037cb9d);
        assert_eq!(hash_uint3(1, 2, 3), 0xb8d17a0a);
        assert_eq!(hash_uint4(1, 2, 3, 4), 0x0584dec1);
        assert!(close(hash_f3([1.0, 2.0, 3.0]), 0.294_598_13, 1e-7));
        assert!(close(brick_noise(0), 0.263_250_63, 1e-6));
        assert!(close(brick_noise(65537), 0.108_561_56, 1e-6));
        // Perlin and fBm at a non-lattice point, same reference.
        assert!(close(snoise([1.5f32, 3.5, -1.0]), -0.12275, 1e-5));
        assert!(close(noise_fbm([1.5f32, 3.5, -1.0], 2.0, 0.5, 2.0, true), 0.464_928_57, 1e-5));
        assert!(close(noise_fbm([1.5f32, 3.5, -1.0], 2.5, 0.5, 2.0, true), 0.466_097_6, 1e-5));
    }

    #[test]
    fn perlin_vanishes_on_lattice() {
        for p in [[0.0f32, 0.0, 0.0], [1.0, 2.0, -3.0], [5.0, -7.0, 11.0]] {
            assert_eq!(snoise(p), 0.0);
            assert_eq!(noise_fbm(p, 0.0, 0.5, 2.0, true), 0.5);
        }
        assert_eq!(snoise([3.0f32]), 0.0);
        assert_eq!(snoise([3.0f32, -4.0]), 0.0);
        assert_eq!(snoise([3.0f32, -4.0, 1.0, 2.0]), 0.0);
        // Extreme / NaN / Inf inputs remain finite.
        assert!(snoise([f32::NAN, 1.0, 2.0]).is_finite());
        assert!(snoise([f32::INFINITY, -f32::INFINITY, 0.0]).is_finite());
        assert!(snoise([1_500_000.25, -2_500_000.75, 100_000.5]).is_finite());
        // Values stay in range and vary.
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for i in 0..2000 {
            let x = i as f32 * 0.137;
            let v = noise_fbm([x, x * 0.7 + 0.3, -x * 0.31], 2.0, 0.5, 2.0, true);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        assert!(lo > 0.0 && hi < 1.0 && hi - lo > 0.4, "{lo} {hi}");
    }

    #[test]
    fn voronoi_regular_grid() {
        // Randomness 0 puts every feature point at its cell's corner, so F1
        // is the distance to the nearest integer lattice point.
        let p = VoronoiParams {
            scale: 1.0,
            detail: 0.0,
            roughness: 0.5,
            lacunarity: 2.0,
            smoothness: 0.5,
            exponent: 0.5,
            randomness: 0.0,
            max_distance: 0.0,
            normalize: false,
            feature: VoronoiFeature::F1,
            metric: VoronoiMetric::Euclidean,
        };
        let (o, _) = voronoi(p, [0.3f32, 0.4, 0.0]);
        assert!(close(o.distance, 0.5, 1e-6), "{}", o.distance);
        assert_eq!(&o.position[..3], &[0.0, 0.0, 0.0]);
        let (o, _) = voronoi(VoronoiParams { feature: VoronoiFeature::F2, ..p }, [0.3f32, 0.4, 0.0]);
        assert!(close(o.distance, (0.3f32 * 0.3 + 0.6 * 0.6).sqrt(), 1e-6), "{}", o.distance);
        let (o, _) = voronoi(VoronoiParams { metric: VoronoiMetric::Manhattan, ..p }, [0.3f32, 0.4, 0.0]);
        assert!(close(o.distance, 0.7, 1e-6));
        let (o, _) = voronoi(VoronoiParams { metric: VoronoiMetric::Chebychev, ..p }, [0.3f32, 0.4, 0.2]);
        assert!(close(o.distance, 0.4, 1e-6));
        let (o, _) = voronoi(VoronoiParams { feature: VoronoiFeature::DistanceToEdge, ..p }, [0.3f32, 0.4, 0.1]);
        assert!(close(o.distance, 0.1, 1e-6), "{}", o.distance);
        let (_, r) = voronoi(VoronoiParams { feature: VoronoiFeature::NSphereRadius, ..p }, [0.3f32, 0.4, 0.1]);
        assert!(close(r, 0.5, 1e-6));
        // 1D: distance to the nearest integer.
        let (o, _) = voronoi(p, [2.25f32]);
        assert!(close(o.distance, 0.25, 1e-6));
        // Normalised F1 divides by the largest possible distance.
        let (o, _) = voronoi(VoronoiParams { normalize: true, ..p }, [0.5f32, 0.5]);
        assert!(close(o.distance, 0.5f32.hypot(0.5) / 0.5f32.hypot(0.5), 1e-5));
        // Randomness 1: the point is inside its own cell's neighbourhood.
        let (o, _) = voronoi(VoronoiParams { randomness: 1.0, ..p }, [7.3f32, -2.1, 0.4]);
        assert!(o.distance >= 0.0 && o.distance < 1.8);
        let c = o.color;
        assert!(c.iter().all(|x| (0.0..=1.0).contains(x)));
    }

    #[test]
    fn checker_gradient_wave_magic_brick() {
        assert_eq!(checker([0.5, 0.5, 0.5]), 0.0);
        assert_eq!(checker([1.5, 0.5, 0.5]), 1.0);
        assert_eq!(checker([1.5, 1.5, 0.5]), 0.0);
        assert_eq!(checker([1.5, 1.5, 1.5]), 1.0);
        assert_eq!(gradient([0.25, 0.0, 0.0], 0), 0.25);
        assert_eq!(gradient([0.5, 0.0, 0.0], 1), 0.25);
        assert!(close(gradient([0.5, 0.0, 0.0], 2), 0.5, 1e-6));
        assert!(close(gradient([0.2, 0.4, 0.0], 3), 0.3, 1e-6));
        assert!(close(gradient([0.0, 1.0, 0.0], 4), 0.75, 1e-6));
        assert!(close(gradient([0.5, 0.0, 0.0], 5), 0.25, 1e-6));
        assert!(close(gradient([0.5, 0.0, 0.0], 6), 0.5, 1e-6));
        // Sine bands: 0.5 + 0.5 sin(20 x - pi/2) (with the precision nudge).
        let x = 0.1f32;
        let px = (x + 0.000001) * 0.999999;
        assert!(close(wave(WaveType::Bands, 0, 0, [x, 0.0, 0.0], 0.0, 2.0, 1.0, 0.5, 0.0), 0.5 + 0.5 * (px * 20.0 - FRAC_PI_2).sin(), 1e-6));
        let saw = wave(WaveType::Bands, 0, 1, [x, 0.0, 0.0], 0.0, 2.0, 1.0, 0.5, 0.0);
        assert!(close(saw, (px * 20.0 / TAU).fract(), 1e-6));
        let rings = wave(WaveType::Rings, 3, 1, [0.3, 0.4, 0.0], 0.0, 2.0, 1.0, 0.5, 0.0);
        assert!(close(rings, (0.5f32 * 20.0 / TAU).fract(), 1e-4));
        // Magic depth 0, distortion 1: closed form.
        let p = [0.1f32, 0.2, 0.3];
        let m = magic(p, 0, 1.0);
        assert!(close(m[0], 0.5 - (0.6f32 * 5.0).sin() / 2.0, 1e-6));
        assert!(close(m[1], 0.5 - ((-0.1f32 + 0.2 - 0.3) * 5.0).cos() / 2.0, 1e-6));
        // Brick: mortar along the row boundary, none in the middle.
        let b = Brick { mortar_size: 0.02, mortar_smooth: 0.0, bias: 0.0, brick_width: 0.5, row_height: 0.25, offset: 0.5, offset_frequency: 2, squash: 1.0, squash_frequency: 2 };
        assert_eq!(brick([0.1, 0.01, 0.0], &b).1, 1.0);
        assert_eq!(brick([0.1, 0.1, 0.0], &b).1, 0.0);
        let t = brick([0.1, 0.1, 0.0], &b).0;
        assert!((0.0..=1.0).contains(&t));
        // Row 0 is offset by half a brick: x = 0.2 sits in brick 0 at 0.45.
        assert_eq!(brick([0.2, 0.1, 0.0], &b).0, brick([0.2 - 0.04, 0.1, 0.0], &b).0);
    }

    #[test]
    fn white_noise_is_the_hash() {
        let (v, c) = white_noise([0.25f32, 0.5, 0.75]);
        assert_eq!(v, hash_f3([0.25, 0.5, 0.75]));
        assert_eq!(c[0], v);
        let (v1, _) = white_noise([0.25f32]);
        assert_eq!(v1, hash_f1(0.25));
    }

    #[test]
    fn const_random_offset_table_matches_runtime_hash() {
        for s in 0..6 {
            assert_eq!(RANDOM_OFFSET_1D[s], 100.0 + hash_f1(s as f32) * 100.0);
            for i in 0..4 {
                assert_eq!(RANDOM_OFFSET_ND[s][i], 100.0 + hash_f2([s as f32, i as f32]) * 100.0);
            }
        }
    }
}
