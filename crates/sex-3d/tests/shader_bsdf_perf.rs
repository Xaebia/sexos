// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests (against verbatim `origin/master` Cycles procedural texture
//! oracles), BSDF closure energy conservation & determinism checks, shader VM
//! edge-case tests (NaN/Inf/extreme coords), and matched-load `--release`
//! benchmarks (`min/p50/p99`) for `shader/tex.rs`, `shader/vm.rs`, and
//! `bsdf/closure.rs`.

use sex_3d::math::{Mat4, Vec3};
use sex_3d::nodes::{NodeTree, Prop, TreeKind, Value};
use sex_3d::primitives;
use sex_3d::render::{self, LightPaths, Passes, RenderSettings};
use sex_3d::scene::{Camera, Image, Light, LightKind, Material, Object, ObjectData, Scene, Transform};
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Verbatim origin/master oracle for procedural textures (tex.rs)

mod oracle_tex {
    use core::f32::consts::{FRAC_PI_2, PI, TAU};

    #[inline]
    fn rot(x: u32, k: u32) -> u32 {
        x.rotate_left(k)
    }

    #[inline]
    fn final_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
        *c ^= *b;
        *c = c.wrapping_sub(rot(*b, 14));
        *a ^= *c;
        *a = a.wrapping_sub(rot(*c, 11));
        *b ^= *a;
        *b = b.wrapping_sub(rot(*a, 25));
        *c ^= *b;
        *c = c.wrapping_sub(rot(*b, 16));
        *a ^= *c;
        *a = a.wrapping_sub(rot(*c, 4));
        *b ^= *a;
        *b = b.wrapping_sub(rot(*a, 14));
        *c ^= *b;
        *c = c.wrapping_sub(rot(*b, 24));
    }

    #[inline]
    fn mix(a: &mut u32, b: &mut u32, c: &mut u32) {
        *a = a.wrapping_sub(*c);
        *a ^= rot(*c, 4);
        *c = c.wrapping_add(*b);
        *b = b.wrapping_sub(*a);
        *b ^= rot(*a, 6);
        *a = a.wrapping_add(*c);
        *c = c.wrapping_sub(*b);
        *c ^= rot(*b, 8);
        *b = b.wrapping_add(*a);
        *a = a.wrapping_sub(*c);
        *a ^= rot(*c, 16);
        *c = c.wrapping_add(*b);
        *b = b.wrapping_sub(*a);
        *b ^= rot(*a, 19);
        *a = a.wrapping_add(*c);
        *c = c.wrapping_sub(*b);
        *c ^= rot(*b, 4);
        *b = b.wrapping_add(*a);
    }

    pub fn hash_uint(kx: u32) -> u32 {
        let mut a = 0xdeadbeefu32.wrapping_add(1 << 2).wrapping_add(13);
        let (mut b, mut c) = (a, a);
        a = a.wrapping_add(kx);
        final_mix(&mut a, &mut b, &mut c);
        c
    }

    pub fn hash_uint2(kx: u32, ky: u32) -> u32 {
        let mut a = 0xdeadbeefu32.wrapping_add(2 << 2).wrapping_add(13);
        let (mut b, mut c) = (a, a);
        b = b.wrapping_add(ky);
        a = a.wrapping_add(kx);
        final_mix(&mut a, &mut b, &mut c);
        c
    }

    pub fn hash_uint3(kx: u32, ky: u32, kz: u32) -> u32 {
        let mut a = 0xdeadbeefu32.wrapping_add(3 << 2).wrapping_add(13);
        let (mut b, mut c) = (a, a);
        c = c.wrapping_add(kz);
        b = b.wrapping_add(ky);
        a = a.wrapping_add(kx);
        final_mix(&mut a, &mut b, &mut c);
        c
    }

    pub fn hash_uint4(kx: u32, ky: u32, kz: u32, kw: u32) -> u32 {
        let mut a = 0xdeadbeefu32.wrapping_add(4 << 2).wrapping_add(13);
        let (mut b, mut c) = (a, a);
        a = a.wrapping_add(kx);
        b = b.wrapping_add(ky);
        c = c.wrapping_add(kz);
        mix(&mut a, &mut b, &mut c);
        a = a.wrapping_add(kw);
        final_mix(&mut a, &mut b, &mut c);
        c
    }

    const UINT_MAX_F: f32 = 4294967295.0;

    pub fn hash_f1(k: f32) -> f32 {
        hash_uint(k.to_bits()) as f32 / UINT_MAX_F
    }
    pub fn hash_f2(k: [f32; 2]) -> f32 {
        hash_uint2(k[0].to_bits(), k[1].to_bits()) as f32 / UINT_MAX_F
    }
    pub fn hash_f3(k: [f32; 3]) -> f32 {
        hash_uint3(k[0].to_bits(), k[1].to_bits(), k[2].to_bits()) as f32 / UINT_MAX_F
    }
    pub fn hash_f4(k: [f32; 4]) -> f32 {
        hash_uint4(k[0].to_bits(), k[1].to_bits(), k[2].to_bits(), k[3].to_bits()) as f32 / UINT_MAX_F
    }

    pub fn hash_to_color<const N: usize>(k: [f32; N]) -> [f32; 3] {
        match N {
            1 => [hash_f1(k[0]), hash_f2([k[0], 1.0]), hash_f2([k[0], 2.0])],
            2 => [hash_f2([k[0], k[1]]), hash_f3([k[0], k[1], 1.0]), hash_f3([k[0], k[1], 2.0])],
            3 => [hash_f3([k[0], k[1], k[2]]), hash_f4([k[0], k[1], k[2], 1.0]), hash_f4([k[0], k[1], k[2], 2.0])],
            _ => {
                let k = [k[0], k[1], k[2], k[3]];
                [hash_f4(k), hash_f4([k[2], k[0], k[3], k[1]]), hash_f4([k[3], k[2], k[1], k[0]])]
            }
        }
    }

    pub fn hash_to_vec<const N: usize>(k: [f32; N]) -> [f32; N] {
        let mut o = [0.0; N];
        match N {
            1 => o[0] = hash_f1(k[0]),
            2 => {
                o[0] = hash_f2([k[0], k[1]]);
                o[1] = hash_f3([k[0], k[1], 1.0]);
            }
            3 => {
                let c = hash_to_color(k);
                o[..3].copy_from_slice(&c);
            }
            _ => {
                let k = [k[0], k[1], k[2], k[3]];
                o[0] = hash_f4(k);
                o[1] = hash_f4([k[3], k[0], k[1], k[2]]);
                o[2] = hash_f4([k[2], k[3], k[0], k[1]]);
                o[3] = hash_f4([k[1], k[2], k[3], k[0]]);
            }
        }
        o
    }

    fn fade(t: f32) -> f32 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    fn negate_if(v: f32, c: u32) -> f32 {
        if c != 0 { -v } else { v }
    }

    fn floorfrac(x: f32) -> (i32, f32) {
        let i = x.floor() as i32;
        (i, x - i as f32)
    }

    fn lerp(a: f32, b: f32, t: f32) -> f32 {
        (1.0 - t) * a + t * b
    }

    fn bi_mix(v0: f32, v1: f32, v2: f32, v3: f32, x: f32, y: f32) -> f32 {
        let x1 = 1.0 - x;
        (1.0 - y) * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x)
    }

    fn grad1(hash: u32, x: f32) -> f32 {
        let h = hash & 15;
        let g = 1.0 + (h & 7) as f32;
        negate_if(g, h & 8) * x
    }

    fn grad2(hash: u32, x: f32, y: f32) -> f32 {
        let h = hash & 7;
        let u = if h < 4 { x } else { y };
        let v = 2.0 * if h < 4 { y } else { x };
        negate_if(u, h & 1) + negate_if(v, h & 2)
    }

    fn grad3(hash: u32, x: f32, y: f32, z: f32) -> f32 {
        let h = hash & 15;
        let u = if h < 8 { x } else { y };
        let vt = if h == 12 || h == 14 { x } else { z };
        let v = if h < 4 { y } else { vt };
        negate_if(u, h & 1) + negate_if(v, h & 2)
    }

    fn grad4(hash: u32, x: f32, y: f32, z: f32, w: f32) -> f32 {
        let h = hash & 31;
        let u = if h < 24 { x } else { y };
        let v = if h < 16 { y } else { z };
        let s = if h < 8 { z } else { w };
        negate_if(u, h & 1) + negate_if(v, h & 2) + negate_if(s, h & 4)
    }

    fn perlin_1d(x: f32) -> f32 {
        let (xi, fx) = floorfrac(x);
        let u = fade(fx);
        lerp(grad1(hash_uint(xi as u32), fx), grad1(hash_uint(xi.wrapping_add(1) as u32), fx - 1.0), u)
    }

    fn perlin_2d(x: f32, y: f32) -> f32 {
        let ((xi, fx), (yi, fy)) = (floorfrac(x), floorfrac(y));
        let (u, v) = (fade(fx), fade(fy));
        let h = |dx: i32, dy: i32| hash_uint2(xi.wrapping_add(dx) as u32, yi.wrapping_add(dy) as u32);
        bi_mix(grad2(h(0, 0), fx, fy), grad2(h(1, 0), fx - 1.0, fy), grad2(h(0, 1), fx, fy - 1.0), grad2(h(1, 1), fx - 1.0, fy - 1.0), u, v)
    }

    fn perlin_3d(x: f32, y: f32, z: f32) -> f32 {
        let ((xi, fx), (yi, fy), (zi, fz)) = (floorfrac(x), floorfrac(y), floorfrac(z));
        let (u, v, w) = (fade(fx), fade(fy), fade(fz));
        let g = |dx: i32, dy: i32, dz: i32| {
            let hh = hash_uint3(xi.wrapping_add(dx) as u32, yi.wrapping_add(dy) as u32, zi.wrapping_add(dz) as u32);
            grad3(hh, fx - dx as f32, fy - dy as f32, fz - dz as f32)
        };
        let a = bi_mix(g(0, 0, 0), g(1, 0, 0), g(0, 1, 0), g(1, 1, 0), u, v);
        let b = bi_mix(g(0, 0, 1), g(1, 0, 1), g(0, 1, 1), g(1, 1, 1), u, v);
        lerp(a, b, w)
    }

    fn perlin_4d(x: f32, y: f32, z: f32, w: f32) -> f32 {
        let ((xi, fx), (yi, fy), (zi, fz), (wi, fw)) = (floorfrac(x), floorfrac(y), floorfrac(z), floorfrac(w));
        let (u, v, t, s) = (fade(fx), fade(fy), fade(fz), fade(fw));
        let g = |dx: i32, dy: i32, dz: i32, dw: i32| {
            let hh = hash_uint4(xi.wrapping_add(dx) as u32, yi.wrapping_add(dy) as u32, zi.wrapping_add(dz) as u32, wi.wrapping_add(dw) as u32);
            grad4(hh, fx - dx as f32, fy - dy as f32, fz - dz as f32, fw - dw as f32)
        };
        let cube = |dw: i32| {
            let a = bi_mix(g(0, 0, 0, dw), g(1, 0, 0, dw), g(0, 1, 0, dw), g(1, 1, 0, dw), u, v);
            let b = bi_mix(g(0, 0, 1, dw), g(1, 0, 1, dw), g(0, 1, 1, dw), g(1, 1, 1, dw), u, v);
            lerp(a, b, t)
        };
        lerp(cube(0), cube(1), s)
    }

    fn precision_wrap(p: f32) -> f32 {
        let corr = if p.abs() >= 1_000_000.0 { 0.5 } else { 0.0 };
        p % 100_000.0 + corr
    }

    fn finite_or_zero(v: f32) -> f32 {
        if v.is_finite() { v } else { 0.0 }
    }

    pub fn snoise<const N: usize>(p: [f32; N]) -> f32 {
        let q: [f32; N] = p.map(precision_wrap);
        match N {
            1 => 0.2500 * finite_or_zero(perlin_1d(q[0])),
            2 => 0.6616 * finite_or_zero(perlin_2d(q[0], q[1])),
            3 => 0.9820 * finite_or_zero(perlin_3d(q[0], q[1], q[2])),
            _ => 0.8344 * finite_or_zero(perlin_4d(q[0], q[1], q[2], q[3])),
        }
    }

    fn scale<const N: usize>(p: [f32; N], s: f32) -> [f32; N] {
        p.map(|x| x * s)
    }

    fn add<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
        let mut o = a;
        for i in 0..N {
            o[i] += b[i];
        }
        o
    }

    #[derive(Clone, Copy)]
    pub enum NoiseType {
        MultiFractal,
        RidgedMultiFractal,
        HybridMultiFractal,
        Fbm,
        HeteroTerrain,
    }

    #[derive(Clone, Copy)]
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

    fn noise_select<const N: usize>(p: [f32; N], f: &Fractal, ty: NoiseType) -> f32 {
        match ty {
            NoiseType::MultiFractal => noise_multi_fractal(p, f.detail, f.roughness, f.lacunarity),
            NoiseType::Fbm => noise_fbm(p, f.detail, f.roughness, f.lacunarity, f.normalize),
            NoiseType::HybridMultiFractal => noise_hybrid_multi_fractal(p, f.detail, f.roughness, f.lacunarity, f.offset, f.gain),
            NoiseType::RidgedMultiFractal => noise_ridged_multi_fractal(p, f.detail, f.roughness, f.lacunarity, f.offset, f.gain),
            NoiseType::HeteroTerrain => noise_hetero_terrain(p, f.detail, f.roughness, f.lacunarity, f.offset),
        }
    }

    fn random_offset<const N: usize>(seed: f32) -> [f32; N] {
        let mut o = [0.0; N];
        if N == 1 {
            o[0] = 100.0 + hash_f1(seed) * 100.0;
        } else {
            for (i, x) in o.iter_mut().enumerate() {
                *x = 100.0 + hash_f2([seed, i as f32]) * 100.0;
            }
        }
        o
    }

    pub fn noise_texture<const N: usize>(p: [f32; N], f: &Fractal, ty: NoiseType, distortion: f32) -> (f32, [f32; 3]) {
        let mut p = p;
        if distortion != 0.0 {
            let mut d = [0.0; N];
            for (i, x) in d.iter_mut().enumerate() {
                *x = snoise(add(p, random_offset::<N>(i as f32))) * distortion;
            }
            p = add(p, d);
        }
        let v = noise_select(p, f, ty);
        let c = [v, noise_select(add(p, random_offset::<N>(N as f32)), f, ty), noise_select(add(p, random_offset::<N>(N as f32 + 1.0)), f, ty)];
        (v, c)
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum VoronoiFeature {
        F1,
        F2,
        SmoothF1,
        DistanceToEdge,
        NSphereRadius,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum VoronoiMetric {
        Euclidean,
        Manhattan,
        Chebychev,
        Minkowski,
    }

    #[derive(Clone, Copy)]
    pub struct VoronoiParams {
        pub scale: f32,
        pub detail: f32,
        pub roughness: f32,
        pub lacunarity: f32,
        pub smoothness: f32,
        pub exponent: f32,
        pub randomness: f32,
        pub max_distance: f32,
        pub normalize: bool,
        pub feature: VoronoiFeature,
        pub metric: VoronoiMetric,
    }

    #[derive(Clone, Copy, Default)]
    pub struct VoronoiOutput {
        pub distance: f32,
        pub color: [f32; 3],
        pub position: [f32; 4],
    }

    fn vdist<const N: usize>(a: [f32; N], b: [f32; N], p: &VoronoiParams) -> f32 {
        if N == 1 {
            return (a[0] - b[0]).abs();
        }
        let d = |i: usize| (a[i] - b[i]).abs();
        match p.metric {
            VoronoiMetric::Euclidean => (0..N).map(|i| d(i) * d(i)).sum::<f32>().sqrt(),
            VoronoiMetric::Manhattan => (0..N).map(d).sum(),
            VoronoiMetric::Chebychev => (0..N).map(d).fold(0.0, f32::max),
            VoronoiMetric::Minkowski => (0..N).map(|i| d(i).powf(p.exponent)).sum::<f32>().powf(1.0 / p.exponent),
        }
    }

    fn offsets<const N: usize>(r: i32) -> impl Iterator<Item = [f32; N]> {
        let w = 2 * r + 1;
        (0..w.pow(N as u32)).map(move |m| {
            let mut o = [0.0; N];
            let mut k = m;
            for x in o.iter_mut() {
                *x = (k % w - r) as f32;
                k /= w;
            }
            o
        })
    }

    fn to4<const N: usize>(a: [f32; N]) -> [f32; 4] {
        let mut o = [0.0; 4];
        o[..N].copy_from_slice(&a);
        o
    }

    fn split<const N: usize>(coord: [f32; N]) -> ([f32; N], [f32; N]) {
        let cell = coord.map(f32::floor);
        let mut local = coord;
        for i in 0..N {
            local[i] -= cell[i];
        }
        (cell, local)
    }

    fn feature_point<const N: usize>(cell: [f32; N], off: [f32; N], randomness: f32) -> [f32; N] {
        let h = hash_to_vec(add(cell, off));
        let mut p = off;
        for i in 0..N {
            p[i] += h[i] * randomness;
        }
        p
    }

    fn voronoi_f1<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> VoronoiOutput {
        let (cell, local) = split(coord);
        let mut min_d = f32::MAX;
        let mut target_off = [0.0; N];
        let mut target_pos = [0.0; N];
        for off in offsets::<N>(1) {
            let pp = feature_point(cell, off, p.randomness);
            let d = vdist(pp, local, p);
            if d < min_d {
                target_off = off;
                min_d = d;
                target_pos = pp;
            }
        }
        VoronoiOutput { distance: min_d, color: hash_to_color(add(cell, target_off)), position: to4(add(target_pos, cell)) }
    }

    fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
        if x < e0 {
            0.0
        } else if x >= e1 {
            1.0
        } else {
            let t = (x - e0) / (e1 - e0);
            (3.0 - 2.0 * t) * t * t
        }
    }

    fn voronoi_smooth_f1<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> VoronoiOutput {
        let (cell, local) = split(coord);
        let mut sd = 0.0;
        let mut sc = [0.0f32; 3];
        let mut sp = [0.0f32; N];
        let mut h = -1.0f32;
        for off in offsets::<N>(2) {
            let pp = feature_point(cell, off, p.randomness);
            let d = vdist(pp, local, p);
            h = if h == -1.0 { 1.0 } else { smoothstep(0.0, 1.0, 0.5 + 0.5 * (sd - d) / p.smoothness) };
            let mut corr = p.smoothness * h * (1.0 - h);
            sd = lerp(sd, d, h) - corr;
            corr /= 1.0 + 3.0 * p.smoothness;
            let cc = hash_to_color(add(cell, off));
            for i in 0..3 {
                sc[i] = lerp(sc[i], cc[i], h) - corr;
            }
            for i in 0..N {
                sp[i] = lerp(sp[i], pp[i], h) - corr;
            }
        }
        VoronoiOutput { distance: sd, color: sc, position: to4(add(cell, sp)) }
    }

    fn voronoi_f2<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> VoronoiOutput {
        let (cell, local) = split(coord);
        let (mut d1, mut d2) = (f32::MAX, f32::MAX);
        let (mut o1, mut o2) = ([0.0; N], [0.0; N]);
        let (mut p1, mut p2) = ([0.0; N], [0.0; N]);
        for off in offsets::<N>(1) {
            let pp = feature_point(cell, off, p.randomness);
            let d = vdist(pp, local, p);
            if d < d1 {
                d2 = d1;
                d1 = d;
                o2 = o1;
                o1 = off;
                p2 = p1;
                p1 = pp;
            } else if d < d2 {
                d2 = d;
                o2 = off;
                p2 = pp;
            }
        }
        VoronoiOutput { distance: d2, color: hash_to_color(add(cell, o2)), position: to4(add(p2, cell)) }
    }

    fn voronoi_distance_to_edge<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> f32 {
        let (cell, local) = split(coord);
        if N == 1 {
            let c = cell[0];
            let l = local[0];
            let mid = hash_f1(c) * p.randomness;
            let left = -1.0 + hash_f1(c - 1.0) * p.randomness;
            let right = 1.0 + hash_f1(c + 1.0) * p.randomness;
            return ((mid + left) / 2.0 - l).abs().min(((mid + right) / 2.0 - l).abs());
        }
        let dot = |a: [f32; N], b: [f32; N]| (0..N).map(|i| a[i] * b[i]).sum::<f32>();
        let to_point = |off: [f32; N]| {
            let mut v = feature_point(cell, off, p.randomness);
            for i in 0..N {
                v[i] -= local[i];
            }
            v
        };
        let mut closest = [0.0; N];
        let mut min_d = f32::MAX;
        for off in offsets::<N>(1) {
            let v = to_point(off);
            let d = dot(v, v);
            if d < min_d {
                min_d = d;
                closest = v;
            }
        }
        min_d = f32::MAX;
        for off in offsets::<N>(1) {
            let v = to_point(off);
            let mut perp = v;
            for i in 0..N {
                perp[i] -= closest[i];
            }
            let pl = dot(perp, perp);
            if pl > 0.0001 {
                let inv = 1.0 / pl.sqrt();
                let mut mid = [0.0; N];
                for i in 0..N {
                    mid[i] = (closest[i] + v[i]) / 2.0;
                }
                let de = (0..N).map(|i| mid[i] * perp[i] * inv).sum::<f32>();
                min_d = min_d.min(de);
            }
        }
        min_d
    }

    fn voronoi_n_sphere_radius<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> f32 {
        let (cell, local) = split(coord);
        let mut closest = [0.0; N];
        let mut closest_off = [0.0; N];
        let mut min_d = f32::MAX;
        let euclid = |a: [f32; N], b: [f32; N]| (0..N).map(|i| (a[i] - b[i]) * (a[i] - b[i])).sum::<f32>().sqrt();
        for off in offsets::<N>(1) {
            let pp = feature_point(cell, off, p.randomness);
            let d = euclid(pp, local);
            if d < min_d {
                min_d = d;
                closest = pp;
                closest_off = off;
            }
        }
        min_d = f32::MAX;
        let mut cc = [0.0; N];
        for off in offsets::<N>(1) {
            if off.iter().all(|&x| x == 0.0) {
                continue;
            }
            let o = add(off, closest_off);
            let pp = feature_point(cell, o, p.randomness);
            let d = euclid(closest, pp);
            if d < min_d {
                min_d = d;
                cc = pp;
            }
        }
        euclid(cc, closest) / 2.0
    }

    fn octave<const N: usize>(p: &VoronoiParams, coord: [f32; N]) -> VoronoiOutput {
        match p.feature {
            VoronoiFeature::F2 => voronoi_f2(p, coord),
            VoronoiFeature::SmoothF1 if p.smoothness != 0.0 => voronoi_smooth_f1(p, coord),
            _ => voronoi_f1(p, coord),
        }
    }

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
            VoronoiFeature::DistanceToEdge => {
                let mut amplitude = 1.0;
                let mut max_amplitude = params.max_distance;
                let mut sc = 1.0;
                let mut distance = 8.0f32;
                let zero_input = params.detail == 0.0 || params.roughness == 0.0;
                let mut i = 0;
                while i as f32 <= params.detail.ceil() {
                    let od = voronoi_distance_to_edge(&params, scale(coord, sc));
                    if zero_input {
                        distance = od;
                        break;
                    } else if i as f32 <= params.detail {
                        max_amplitude = lerp(max_amplitude, params.max_distance / sc, amplitude);
                        distance = lerp(distance, distance.min(od / sc), amplitude);
                        sc *= params.lacunarity;
                        amplitude *= params.roughness;
                    } else {
                        let rem = params.detail - params.detail.floor();
                        if rem != 0.0 {
                            let la = lerp(max_amplitude, params.max_distance / sc, amplitude);
                            max_amplitude = lerp(max_amplitude, la, rem);
                            let ld = lerp(distance, distance.min(od / sc), amplitude);
                            distance = lerp(distance, distance.min(ld), rem);
                        }
                    }
                    i += 1;
                }
                if params.normalize {
                    distance /= max_amplitude;
                }
                (VoronoiOutput { distance, ..Default::default() }, 0.0)
            }
            VoronoiFeature::NSphereRadius => (VoronoiOutput::default(), voronoi_n_sphere_radius(&params, coord)),
            _ => {
                let mut amplitude = 1.0;
                let mut max_amplitude = 0.0;
                let mut sc = 1.0;
                let mut out = VoronoiOutput::default();
                let zero_input = params.detail == 0.0 || params.roughness == 0.0;
                let mut i = 0;
                while i as f32 <= params.detail.ceil() {
                    let o = octave(&params, scale(coord, sc));
                    if zero_input {
                        max_amplitude = 1.0;
                        out = o;
                        break;
                    } else if i as f32 <= params.detail {
                        max_amplitude += amplitude;
                        out.distance += o.distance * amplitude;
                        for k in 0..3 {
                            out.color[k] += o.color[k] * amplitude;
                        }
                        for k in 0..4 {
                            out.position[k] = lerp(out.position[k], o.position[k] / sc, amplitude);
                        }
                        sc *= params.lacunarity;
                        amplitude *= params.roughness;
                    } else {
                        let rem = params.detail - params.detail.floor();
                        if rem != 0.0 {
                            max_amplitude = lerp(max_amplitude, max_amplitude + amplitude, rem);
                            out.distance = lerp(out.distance, out.distance + o.distance * amplitude, rem);
                            for k in 0..3 {
                                out.color[k] = lerp(out.color[k], out.color[k] + o.color[k] * amplitude, rem);
                            }
                            for k in 0..4 {
                                out.position[k] = lerp(out.position[k], lerp(out.position[k], o.position[k] / sc, amplitude), rem);
                            }
                        }
                    }
                    i += 1;
                }
                if params.normalize {
                    out.distance /= max_amplitude * params.max_distance;
                    for c in &mut out.color {
                        *c /= max_amplitude;
                    }
                }
                for x in &mut out.position {
                    *x = if params.scale != 0.0 { *x / params.scale } else { 0.0 };
                }
                (out, 0.0)
            }
        }
    }

    pub fn wave(rings: bool, direction: u8, profile: u8, p: [f32; 3], distortion: f32, detail: f32, dscale: f32, droughness: f32, phase: f32) -> f32 {
        let p = p.map(|x| (x + 0.000001) * 0.999999);
        let mut n = if !rings {
            match direction {
                0 => p[0] * 20.0,
                1 => p[1] * 20.0,
                2 => p[2] * 20.0,
                _ => (p[0] + p[1] + p[2]) * 10.0,
            }
        } else {
            let mut rp = p;
            match direction {
                0 => rp[0] = 0.0,
                1 => rp[1] = 0.0,
                2 => rp[2] = 0.0,
                _ => {}
            }
            (rp[0] * rp[0] + rp[1] * rp[1] + rp[2] * rp[2]).sqrt() * 20.0
        };
        n += phase;
        if distortion != 0.0 {
            n += distortion * (noise_fbm(p.map(|x| x * dscale), detail, droughness, 2.0, true) * 2.0 - 1.0);
        }
        match profile {
            0 => 0.5 + 0.5 * (n - FRAC_PI_2).sin(),
            1 => {
                let n = n / TAU;
                n - n.floor()
            }
            _ => {
                let n = n / TAU;
                (n - (n + 0.5).floor()).abs() * 2.0
            }
        }
    }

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
            let d2 = d * 2.0;
            x /= d2;
            y /= d2;
            z /= d2;
        }
        [0.5 - x, 0.5 - y, 0.5 - z]
    }

    fn brick_noise(n: u32) -> f32 {
        let n = n.wrapping_add(1013) & 0x7fff_ffff;
        let n = (n >> 13) ^ n;
        let nn = n.wrapping_mul(n.wrapping_mul(n).wrapping_mul(60493).wrapping_add(19990303)).wrapping_add(1376312589) & 0x7fff_ffff;
        0.5 * (nn as f32 / 1073741824.0)
    }

    pub fn brick(p: [f32; 3], mortar_size: f32, mortar_smooth: f32, bias: f32, mut brick_width: f32, row_height: f32, offset_val: f32, offset_frequency: i32, squash: f32, squash_frequency: i32) -> (f32, f32) {
        let mut offset = 0.0;
        let rownum = (p[1] / row_height).floor() as i32;
        if offset_frequency != 0 && squash_frequency != 0 {
            brick_width *= if rownum.wrapping_rem(squash_frequency) != 0 { 1.0 } else { squash };
            offset = if rownum.wrapping_rem(offset_frequency) != 0 { 0.0 } else { brick_width * offset_val };
        }
        let bricknum = ((p[0] + offset) / brick_width).floor() as i32;
        let x = (p[0] + offset) - brick_width * bricknum as f32;
        let y = p[1] - row_height * rownum as f32;
        let seed = (rownum.wrapping_shl(16)).wrapping_add(bricknum & 0xFFFF) as u32;
        let tint = (brick_noise(seed) + bias).clamp(0.0, 1.0);
        let min_dist = x.min(y).min((brick_width - x).min(row_height - y));
        let mortar = if min_dist >= mortar_size {
            0.0
        } else if mortar_smooth == 0.0 {
            1.0
        } else {
            let md = 1.0 - min_dist / mortar_size;
            if md < mortar_smooth {
                let f = md / mortar_smooth;
                let ff = f * f;
                3.0 * ff - 2.0 * ff * f
            } else {
                1.0
            }
        };
        (tint, mortar)
    }

    const GABOR_IMPULSES: usize = 8;

    fn hash_f3_to_f2(k: [f32; 3]) -> [f32; 2] {
        [hash_f3(k), hash_f4([k[0], k[1], k[2], 1.0])]
    }
    fn hash_f4_to_f2(k: [f32; 4]) -> [f32; 2] {
        [hash_f4(k), hash_f4([k[3], k[0], k[1], k[2]])]
    }

    fn gabor_kernel_2d(p: [f32; 2], frequency: f32, orientation: f32) -> [f32; 2] {
        let d2 = p[0] * p[0] + p[1] * p[1];
        let hann = 0.5 + 0.5 * (PI * d2).cos();
        let env = (-PI * d2).exp() * hann;
        let fv = [frequency * orientation.cos(), frequency * orientation.sin()];
        let angle = TAU * (p[0] * fv[0] + p[1] * fv[1]);
        [env * angle.cos(), env * angle.sin()]
    }

    fn gabor_kernel_3d(p: [f32; 3], frequency: f32, orientation: [f32; 3]) -> [f32; 2] {
        let d2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        let hann = 0.5 + 0.5 * (PI * d2).cos();
        let env = (-PI * d2).exp() * hann;
        let angle = TAU * frequency * (p[0] * orientation[0] + p[1] * orientation[1] + p[2] * orientation[2]);
        [env * angle.cos(), env * angle.sin()]
    }

    fn gabor_cell_2d(cell: [f32; 2], pos: [f32; 2], frequency: f32, isotropy: f32, base: f32) -> [f32; 2] {
        let mut noise = [0.0; 2];
        for i in 0..GABOR_IMPULSES {
            let fi = i as f32 * 3.0;
            let rand_orient = (hash_f3([cell[0], cell[1], fi]) - 0.5) * PI;
            let orientation = base + rand_orient * isotropy;
            let center = hash_f3_to_f2([cell[0], cell[1], fi + 1.0]);
            let pk = [pos[0] - center[0], pos[1] - center[1]];
            if pk[0] * pk[0] + pk[1] * pk[1] >= 1.0 {
                continue;
            }
            let w = if hash_f3([cell[0], cell[1], fi + 2.0]) < 0.5 { -1.0 } else { 1.0 };
            let k = gabor_kernel_2d(pk, frequency, orientation);
            noise[0] += w * k[0];
            noise[1] += w * k[1];
        }
        noise
    }

    fn gabor_orientation_3d(orientation: [f32; 3], isotropy: f32, seed: [f32; 4]) -> [f32; 3] {
        if isotropy == 0.0 {
            return orientation;
        }
        let mut inclination = orientation[2].clamp(-1.0, 1.0).acos();
        let rxy = (orientation[0] * orientation[0] + orientation[1] * orientation[1]).sqrt();
        let sgn = if orientation[1] > 0.0 {
            1.0
        } else if orientation[1] < 0.0 {
            -1.0
        } else {
            0.0
        };
        let mut azimuth = sgn * if rxy > 0.0 { (orientation[0] / rxy).clamp(-1.0, 1.0).acos() } else { 0.0 };
        let r = hash_f4_to_f2(seed);
        inclination += r[0] * PI * isotropy;
        azimuth += r[1] * PI * isotropy;
        [inclination.sin() * azimuth.cos(), inclination.sin() * azimuth.sin(), inclination.cos()]
    }

    fn gabor_cell_3d(cell: [f32; 3], pos: [f32; 3], frequency: f32, isotropy: f32, base: [f32; 3]) -> [f32; 2] {
        let mut noise = [0.0; 2];
        for i in 0..GABOR_IMPULSES {
            let fi = i as f32 * 3.0;
            let orientation = gabor_orientation_3d(base, isotropy, [cell[0], cell[1], cell[2], fi]);
            let center = hash_to_color([cell[0], cell[1], cell[2], fi + 1.0]);
            let pk = [pos[0] - center[0], pos[1] - center[1], pos[2] - center[2]];
            if pk[0] * pk[0] + pk[1] * pk[1] + pk[2] * pk[2] >= 1.0 {
                continue;
            }
            let w = if hash_f4([cell[0], cell[1], cell[2], fi + 2.0]) < 0.5 { -1.0 } else { 1.0 };
            let k = gabor_kernel_3d(pk, frequency, orientation);
            noise[0] += w * k[0];
            noise[1] += w * k[1];
        }
        noise
    }

    pub fn gabor(p: [f32; 3], three_d: bool, frequency: f32, anisotropy: f32, orientation_2d: f32, orientation_3d: [f32; 3]) -> (f32, f32, f32) {
        let frequency = frequency.max(0.001);
        let isotropy = 1.0 - anisotropy.clamp(0.0, 1.0);
        let (phasor, sd) = if three_d {
            let l = (orientation_3d[0].powi(2) + orientation_3d[1].powi(2) + orientation_3d[2].powi(2)).sqrt();
            let o = if l > 0.0 { orientation_3d.map(|x| x / l) } else { [0.0, 0.0, 1.0] };
            let cell = p.map(f32::floor);
            let local = [p[0] - cell[0], p[1] - cell[1], p[2] - cell[2]];
            let mut sum = [0.0; 2];
            for off in offsets::<3>(1) {
                let c = add(cell, off);
                let lp = [local[0] - off[0], local[1] - off[1], local[2] - off[2]];
                let v = gabor_cell_3d(c, lp, frequency, isotropy, o);
                sum[0] += v[0];
                sum[1] += v[1];
            }
            let integral = 1.0 / (4.0 * core::f32::consts::SQRT_2);
            (sum, (GABOR_IMPULSES as f32 * 0.5 * integral).sqrt())
        } else {
            let cell = [p[0].floor(), p[1].floor()];
            let local = [p[0] - cell[0], p[1] - cell[1]];
            let mut sum = [0.0; 2];
            for off in offsets::<2>(1) {
                let c = add(cell, off);
                let lp = [local[0] - off[0], local[1] - off[1]];
                let v = gabor_cell_2d(c, lp, frequency, isotropy, orientation_2d);
                sum[0] += v[0];
                sum[1] += v[1];
            }
            (sum, (GABOR_IMPULSES as f32 * 0.5 * 0.25f32).sqrt())
        };
        let norm = 6.0 * sd;
        let value = (phasor[1] / norm) * 0.5 + 0.5;
        let phase = (phasor[1].atan2(phasor[0]) + PI) / TAU;
        let intensity = (phasor[0] * phasor[0] + phasor[1] * phasor[1]).sqrt() / norm;
        (value, phase, intensity)
    }
}

// ---------------------------------------------------------------------------
// Scene builders & helpers

fn add_camera(s: &mut Scene, eye: Vec3, target: Vec3, fov_y: f32) {
    let mut cam = Object::new("Camera", ObjectData::Camera(Camera { fov_y, ..Camera::default() }));
    let up = if (target - eye).normalize().dot(Vec3::Z).abs() > 0.99 { Vec3::Y } else { Vec3::Z };
    cam.transform = Transform::from_matrix(&Mat4::look_at(eye, target, up).inverse());
    let c = s.add_object(cam);
    s.active_camera = Some(c);
}

fn material(build: impl FnOnce(&mut NodeTree) -> (usize, &'static str)) -> Material {
    let mut t = NodeTree::new("Shader Nodetree", TreeKind::Shader);
    let out = t.add("ShaderNodeOutputMaterial", [400.0, 0.0]).unwrap();
    let (n, s) = build(&mut t);
    t.link(n, s, out, "Surface").unwrap();
    Material { node_tree: Some(t), ..Material::default() }
}

fn plane_eval_scene(build: impl FnOnce(&mut NodeTree, usize) -> (usize, &'static str)) -> Scene {
    let mut s = Scene::new();
    s.world.color = Vec3::ZERO;
    let mat = material(|t| {
        let geom = t.add("ShaderNodeNewGeometry", [-400.0, 0.0]).unwrap();
        let emit = t.add("ShaderNodeEmission", [200.0, 0.0]).unwrap();
        let (src, sock) = build(t, geom);
        t.link(src, sock, emit, "Color").unwrap();
        t.nodes[emit].set_input("Strength", Value::Float(1.0));
        (emit, "Emission")
    });
    let mi = s.add_material(mat);
    let o = s.add_mesh_object("Plane", primitives::plane(8.0));
    s.objects[o].materials.push(mi);
    // Tilt slightly so Z varies too, giving rich 3D coordinates!
    s.objects[o].transform.rotation = sex_3d::math::Quat::from_axis_angle(Vec3::new(0.6, 0.8, 0.0).normalize(), 0.45);
    add_camera(&mut s, Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, 0.7);
    s
}

fn eval_plane_with_positions(s: &Scene, w: u32, h: u32) -> (Vec<[f32; 4]>, Vec<[f32; 3]>) {
    // Emit `+Position` and `-Position` separately so `ShaderNodeEmission`'s
    // `.max(0)` recovers both positive and negative coordinates bit-exactly.
    let pos_pos = plane_eval_scene(|_t, geom| (geom, "Position"));
    let pos_neg = plane_eval_scene(|t, geom| {
        let sc = t.add("ShaderNodeVectorMath", [0.0, 0.0]).unwrap();
        t.nodes[sc].set_prop("operation", Prop::Enum("SCALE".into()));
        t.nodes[sc].set_input("Scale", Value::Float(-1.0));
        t.link(geom, "Position", sc, "Vector").unwrap();
        (sc, "Vector")
    });
    let st = RenderSettings {
        width: w,
        height: h,
        samples: 1,
        max_bounces: 0,
        threads: 1,
        denoise: false,
        clamp: 0.0,
        seed: 7,
        light_paths: LightPaths::unlimited(),
        passes: Passes::NONE,
        ..RenderSettings::default()
    };
    let r = render::render(s, &st);
    let rp = render::render(&pos_pos, &st);
    let rn = render::render(&pos_neg, &st);
    let positions: Vec<[f32; 3]> = rp
        .color
        .pixels
        .iter()
        .zip(&rn.color.pixels)
        .map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]])
        .collect();
    (r.color.pixels, positions)
}

fn world_scene(build: impl FnOnce(&mut NodeTree) -> (usize, &'static str)) -> Scene {
    let mut s = Scene::new();
    let mut t = NodeTree::new("World", TreeKind::Shader);
    let out = t.add("ShaderNodeOutputWorld", [400.0, 0.0]).unwrap();
    let bg = t.add("ShaderNodeBackground", [200.0, 0.0]).unwrap();
    let (src, sock) = build(&mut t);
    t.link(src, sock, bg, "Color").unwrap();
    t.nodes[bg].set_input("Strength", Value::Float(1.0));
    t.link(bg, "Background", out, "Surface").unwrap();
    s.world.node_tree = Some(t);
    add_camera(&mut s, Vec3::new(0.0, -4.0, 0.0), Vec3::ZERO, 0.9);
    s
}

fn assert_rgb_close(actual: [f32; 4], expected: [f32; 3], tol: f32, label: &str, idx: usize) {
    for c in 0..3 {
        let diff = (actual[c] - expected[c]).abs();
        assert!(
            diff <= tol,
            "{label} pixel {idx} ch {c}: actual={} expected={} diff={diff} > {tol}",
            actual[c],
            expected[c]
        );
    }
}

// ---------------------------------------------------------------------------
// Strict Parity Tests

#[test]
fn parity_noise_1d_to_4d_and_fractals() {
    let cases: &[(&str, &str, bool, f32, f32, f32, f32, f32, f32, oracle_tex::NoiseType)] = &[
        ("1D", "FBM", true, 3.7, 3.4, 0.55, 2.1, 0.0, 0.0, oracle_tex::NoiseType::Fbm),
        ("2D", "FBM", true, 4.2, 2.7, 0.5, 2.0, 0.0, 0.5, oracle_tex::NoiseType::Fbm),
        ("3D", "FBM", true, 2.5, 4.3, 0.6, 2.0, 0.0, 0.8, oracle_tex::NoiseType::Fbm),
        ("4D", "FBM", false, 1.9, 2.2, 0.5, 2.2, 0.0, 0.4, oracle_tex::NoiseType::Fbm),
        ("3D", "MULTIFRACTAL", false, 3.1, 3.5, 0.5, 2.0, 0.0, 0.0, oracle_tex::NoiseType::MultiFractal),
        ("3D", "RIDGED_MULTIFRACTAL", false, 2.7, 3.0, 0.5, 2.1, 1.0, 0.0, oracle_tex::NoiseType::RidgedMultiFractal),
        ("3D", "HYBRID_MULTIFRACTAL", false, 2.3, 3.5, 0.55, 2.0, 0.7, 0.0, oracle_tex::NoiseType::HybridMultiFractal),
        ("3D", "HETERO_TERRAIN", false, 2.9, 2.5, 0.5, 2.0, 0.8, 0.0, oracle_tex::NoiseType::HeteroTerrain),
    ];
    for &(dims, ty_name, norm, scale, detail, rough, lac, offset, dist, oty) in cases {
        let s = plane_eval_scene(|t, geom| {
            let n = t.add("ShaderNodeTexNoise", [0.0, 0.0]).unwrap();
            t.nodes[n].set_prop("noise_dimensions", Prop::Enum(dims.into()));
            t.nodes[n].set_prop("noise_type", Prop::Enum(ty_name.into()));
            t.nodes[n].set_prop("normalize", Prop::Bool(norm));
            t.nodes[n].set_input("W", Value::Float(1.37));
            t.nodes[n].set_input("Scale", Value::Float(scale));
            t.nodes[n].set_input("Detail", Value::Float(detail));
            t.nodes[n].set_input("Roughness", Value::Float(rough));
            t.nodes[n].set_input("Lacunarity", Value::Float(lac));
            t.nodes[n].set_input("Offset", Value::Float(offset));
            t.nodes[n].set_input("Gain", Value::Float(2.0));
            t.nodes[n].set_input("Distortion", Value::Float(dist));
            t.link(geom, "Position", n, "Vector").unwrap();
            let bias = t.add("ShaderNodeVectorMath", [100.0, 0.0]).unwrap();
            t.nodes[bias].set_prop("operation", Prop::Enum("ADD".into()));
            t.nodes[bias].inputs[1].value = Value::Vector([4.0, 4.0, 4.0]);
            t.link(n, "Color", bias, "Vector").unwrap();
            (bias, "Vector")
        });
        let (pixels, positions) = eval_plane_with_positions(&s, 16, 16);
        let fr = oracle_tex::Fractal { detail, roughness: rough, lacunarity: lac, offset, gain: 2.0, normalize: norm };
        for (i, (&px, &pos)) in pixels.iter().zip(&positions).enumerate() {
            let sp = [pos[0] * scale, pos[1] * scale, pos[2] * scale];
            let sw = 1.37 * scale;
            let (_, exp) = match dims {
                "1D" => oracle_tex::noise_texture([sw], &fr, oty, dist),
                "2D" => oracle_tex::noise_texture([sp[0], sp[1]], &fr, oty, dist),
                "4D" => oracle_tex::noise_texture([sp[0], sp[1], sp[2], sw], &fr, oty, dist),
                _ => oracle_tex::noise_texture(sp, &fr, oty, dist),
            };
            assert_rgb_close(px, [exp[0] + 4.0, exp[1] + 4.0, exp[2] + 4.0], 1e-5, &format!("Noise {dims} {ty_name}"), i);
        }
    }

    // Also verify ShaderNodeTexMusgrave (uses want_color=false optimization path)
    let sm = plane_eval_scene(|t, geom| {
        let m = t.add("ShaderNodeTexMusgrave", [0.0, 0.0]).unwrap();
        t.nodes[m].set_prop("musgrave_dimensions", Prop::Enum("3D".into()));
        t.nodes[m].set_prop("musgrave_type", Prop::Enum("FBM".into()));
        t.nodes[m].set_input("Scale", Value::Float(3.0));
        t.nodes[m].set_input("Detail", Value::Float(4.2));
        t.nodes[m].set_input("Dimension", Value::Float(1.2));
        t.nodes[m].set_input("Lacunarity", Value::Float(2.0));
        t.link(geom, "Position", m, "Vector").unwrap();
        let bias = t.add("ShaderNodeMath", [100.0, 0.0]).unwrap();
        t.nodes[bias].set_prop("operation", Prop::Enum("ADD".into()));
        t.nodes[bias].inputs[1].value = Value::Float(4.0);
        t.link(m, "Fac", bias, "Value").unwrap();
        (bias, "Value")
    });
    let (pixels, positions) = eval_plane_with_positions(&sm, 16, 16);
    let rough = 2.0f32.powf(-1.2);
    let fr = oracle_tex::Fractal { detail: 4.2, roughness: rough, lacunarity: 2.0, offset: 0.0, gain: 1.0, normalize: false };
    for (i, (&px, &pos)) in pixels.iter().zip(&positions).enumerate() {
        let (v, _) = oracle_tex::noise_texture([pos[0] * 3.0, pos[1] * 3.0, pos[2] * 3.0], &fr, oracle_tex::NoiseType::Fbm, 0.0);
        assert_rgb_close(px, [v + 4.0; 3], 1e-5, "Musgrave 3D FBM", i);
    }
}

#[test]
fn parity_voronoi_1d_to_4d_all_features_and_metrics() {
    let cases: &[(&str, &str, &str, f32, f32, f32, bool, oracle_tex::VoronoiFeature, oracle_tex::VoronoiMetric)] = &[
        ("1D", "F1", "EUCLIDEAN", 3.5, 1.5, 0.0, true, oracle_tex::VoronoiFeature::F1, oracle_tex::VoronoiMetric::Euclidean),
        ("2D", "F1", "EUCLIDEAN", 3.0, 2.3, 0.0, true, oracle_tex::VoronoiFeature::F1, oracle_tex::VoronoiMetric::Euclidean),
        ("3D", "F1", "EUCLIDEAN", 2.5, 2.4, 0.0, true, oracle_tex::VoronoiFeature::F1, oracle_tex::VoronoiMetric::Euclidean),
        ("4D", "F1", "EUCLIDEAN", 2.0, 0.0, 0.0, false, oracle_tex::VoronoiFeature::F1, oracle_tex::VoronoiMetric::Euclidean),
        ("3D", "F2", "EUCLIDEAN", 2.5, 1.6, 0.0, true, oracle_tex::VoronoiFeature::F2, oracle_tex::VoronoiMetric::Euclidean),
        ("2D", "F2", "MANHATTAN", 2.8, 0.0, 0.0, false, oracle_tex::VoronoiFeature::F2, oracle_tex::VoronoiMetric::Manhattan),
        ("3D", "F1", "CHEBYCHEV", 2.5, 0.0, 0.0, false, oracle_tex::VoronoiFeature::F1, oracle_tex::VoronoiMetric::Chebychev),
        ("3D", "F1", "MINKOWSKI", 2.5, 0.0, 0.0, false, oracle_tex::VoronoiFeature::F1, oracle_tex::VoronoiMetric::Minkowski),
        ("3D", "SMOOTH_F1", "EUCLIDEAN", 2.2, 0.0, 0.6, true, oracle_tex::VoronoiFeature::SmoothF1, oracle_tex::VoronoiMetric::Euclidean),
        ("2D", "SMOOTH_F1", "MANHATTAN", 2.2, 0.0, 0.5, false, oracle_tex::VoronoiFeature::SmoothF1, oracle_tex::VoronoiMetric::Manhattan),
        ("3D", "DISTANCE_TO_EDGE", "EUCLIDEAN", 2.5, 1.5, 0.0, true, oracle_tex::VoronoiFeature::DistanceToEdge, oracle_tex::VoronoiMetric::Euclidean),
        ("2D", "DISTANCE_TO_EDGE", "EUCLIDEAN", 2.5, 0.0, 0.0, false, oracle_tex::VoronoiFeature::DistanceToEdge, oracle_tex::VoronoiMetric::Euclidean),
        ("1D", "DISTANCE_TO_EDGE", "EUCLIDEAN", 2.5, 0.0, 0.0, false, oracle_tex::VoronoiFeature::DistanceToEdge, oracle_tex::VoronoiMetric::Euclidean),
        ("3D", "N_SPHERE_RADIUS", "EUCLIDEAN", 2.5, 0.0, 0.0, false, oracle_tex::VoronoiFeature::NSphereRadius, oracle_tex::VoronoiMetric::Euclidean),
    ];

    for &(dims, feat, metric, scale, detail, smooth, norm, ofeat, ometric) in cases {
        let out_sock = match ofeat {
            oracle_tex::VoronoiFeature::DistanceToEdge => "Distance",
            oracle_tex::VoronoiFeature::NSphereRadius => "Radius",
            _ => "Color",
        };
        let s = plane_eval_scene(|t, geom| {
            let v = t.add("ShaderNodeTexVoronoi", [0.0, 0.0]).unwrap();
            t.nodes[v].set_prop("voronoi_dimensions", Prop::Enum(dims.into()));
            t.nodes[v].set_prop("feature", Prop::Enum(feat.into()));
            t.nodes[v].set_prop("distance", Prop::Enum(metric.into()));
            t.nodes[v].set_prop("normalize", Prop::Bool(norm));
            t.nodes[v].set_input("W", Value::Float(0.73));
            t.nodes[v].set_input("Scale", Value::Float(scale));
            t.nodes[v].set_input("Detail", Value::Float(detail));
            t.nodes[v].set_input("Roughness", Value::Float(0.5));
            t.nodes[v].set_input("Lacunarity", Value::Float(2.0));
            t.nodes[v].set_input("Smoothness", Value::Float(smooth));
            t.nodes[v].set_input("Exponent", Value::Float(0.75));
            t.nodes[v].set_input("Randomness", Value::Float(0.9));
            t.link(geom, "Position", v, "Vector").unwrap();
            (v, out_sock)
        });
        let (pixels, positions) = eval_plane_with_positions(&s, 12, 12);
        let vp = oracle_tex::VoronoiParams {
            scale,
            detail,
            roughness: 0.5,
            lacunarity: 2.0,
            smoothness: (smooth * 0.5).clamp(0.0, 0.5),
            exponent: 0.75,
            randomness: 0.9,
            max_distance: 0.0,
            normalize: norm,
            feature: ofeat,
            metric: ometric,
        };
        for (i, (&px, &pos)) in pixels.iter().zip(&positions).enumerate() {
            let sp = [pos[0] * scale, pos[1] * scale, pos[2] * scale];
            let sw = 0.73 * scale;
            let (o, rad) = match dims {
                "1D" => oracle_tex::voronoi(vp, [sw]),
                "2D" => oracle_tex::voronoi(vp, [sp[0], sp[1]]),
                "4D" => oracle_tex::voronoi(vp, [sp[0], sp[1], sp[2], sw]),
                _ => oracle_tex::voronoi(vp, sp),
            };
            let exp = match ofeat {
                oracle_tex::VoronoiFeature::DistanceToEdge => [o.distance; 3],
                oracle_tex::VoronoiFeature::NSphereRadius => [rad; 3],
                _ => o.color,
            };
            assert_rgb_close(px, exp, 1e-5, &format!("Voronoi {dims} {feat} {metric}"), i);
        }
    }
}

#[test]
fn parity_wave_magic_brick_gabor_whitenoise() {
    // Wave (Rings + Distortion + Saw/Sin/Tri)
    for (wt, prof, prof_i) in [("BANDS", "SIN", 0u8), ("RINGS", "SAW", 1), ("RINGS", "TRI", 2)] {
        let s = plane_eval_scene(|t, geom| {
            let w = t.add("ShaderNodeTexWave", [0.0, 0.0]).unwrap();
            t.nodes[w].set_prop("wave_type", Prop::Enum(wt.into()));
            t.nodes[w].set_prop("rings_direction", Prop::Enum("SPHERICAL".into()));
            t.nodes[w].set_prop("bands_direction", Prop::Enum("DIAGONAL".into()));
            t.nodes[w].set_prop("wave_profile", Prop::Enum(prof.into()));
            t.nodes[w].set_input("Scale", Value::Float(2.5));
            t.nodes[w].set_input("Distortion", Value::Float(1.7));
            t.nodes[w].set_input("Detail", Value::Float(2.5));
            t.nodes[w].set_input("Detail Scale", Value::Float(1.5));
            t.nodes[w].set_input("Detail Roughness", Value::Float(0.5));
            t.nodes[w].set_input("Phase Offset", Value::Float(0.4));
            t.link(geom, "Position", w, "Vector").unwrap();
            (w, "Fac")
        });
        let (pixels, positions) = eval_plane_with_positions(&s, 14, 14);
        for (i, (&px, &pos)) in pixels.iter().zip(&positions).enumerate() {
            let v = oracle_tex::wave(wt == "RINGS", 3, prof_i, [pos[0] * 2.5, pos[1] * 2.5, pos[2] * 2.5], 1.7, 2.5, 1.5, 0.5, 0.4);
            assert_rgb_close(px, [v; 3], 1e-5, &format!("Wave {wt} {prof}"), i);
        }
    }

    // Magic
    let sm = plane_eval_scene(|t, geom| {
        let m = t.add("ShaderNodeTexMagic", [0.0, 0.0]).unwrap();
        t.nodes[m].set_prop("turbulence_depth", Prop::Int(6));
        t.nodes[m].set_input("Scale", Value::Float(2.2));
        t.nodes[m].set_input("Distortion", Value::Float(1.3));
        t.link(geom, "Position", m, "Vector").unwrap();
        (m, "Color")
    });
    let (pixels, positions) = eval_plane_with_positions(&sm, 14, 14);
    for (i, (&px, &pos)) in pixels.iter().zip(&positions).enumerate() {
        let c = oracle_tex::magic([pos[0] * 2.2, pos[1] * 2.2, pos[2] * 2.2], 6, 1.3);
        assert_rgb_close(px, c, 1e-5, "Magic depth 6", i);
    }

    // Brick
    let sb = plane_eval_scene(|t, geom| {
        let b = t.add("ShaderNodeTexBrick", [0.0, 0.0]).unwrap();
        t.nodes[b].set_prop("offset", Prop::Float(0.5));
        t.nodes[b].set_prop("offset_frequency", Prop::Int(2));
        t.nodes[b].set_prop("squash", Prop::Float(1.2));
        t.nodes[b].set_prop("squash_frequency", Prop::Int(3));
        t.nodes[b].set_input("Color1", Value::Color([0.8, 0.2, 0.1, 1.0]));
        t.nodes[b].set_input("Color2", Value::Color([0.3, 0.6, 0.2, 1.0]));
        t.nodes[b].set_input("Mortar", Value::Color([0.1, 0.1, 0.1, 1.0]));
        t.nodes[b].set_input("Scale", Value::Float(3.0));
        t.nodes[b].set_input("Mortar Size", Value::Float(0.04));
        t.nodes[b].set_input("Mortar Smooth", Value::Float(0.3));
        t.nodes[b].set_input("Bias", Value::Float(0.1));
        t.nodes[b].set_input("Brick Width", Value::Float(0.5));
        t.nodes[b].set_input("Row Height", Value::Float(0.25));
        t.link(geom, "Position", b, "Vector").unwrap();
        (b, "Color")
    });
    let (pixels, positions) = eval_plane_with_positions(&sb, 14, 14);
    for (i, (&px, &pos)) in pixels.iter().zip(&positions).enumerate() {
        let (tint, fac) = oracle_tex::brick([pos[0] * 3.0, pos[1] * 3.0, pos[2] * 3.0], 0.04, 0.3, 0.1, 0.5, 0.25, 0.5, 2, 1.2, 3);
        let c1 = [0.8, 0.2, 0.1];
        let c2 = [0.3, 0.6, 0.2];
        let mortar = [0.1, 0.1, 0.1];
        let mut c = c1;
        if fac != 1.0 {
            for k in 0..3 {
                c[k] = (1.0 - tint) * c1[k] + tint * c2[k];
            }
        }
        let exp = [c[0] * (1.0 - fac) + mortar[0] * fac, c[1] * (1.0 - fac) + mortar[1] * fac, c[2] * (1.0 - fac) + mortar[2] * fac];
        assert_rgb_close(px, exp, 1e-5, "Brick", i);
    }

    // Gabor 2D & 3D (value, phase, intensity via CombineXYZ)
    for (gty, three_d) in [("2D", false), ("3D", true)] {
        let sg = plane_eval_scene(|t, geom| {
            let g = t.add("ShaderNodeTexGabor", [0.0, 0.0]).unwrap();
            t.nodes[g].set_prop("gabor_type", Prop::Enum(gty.into()));
            t.nodes[g].set_input("Scale", Value::Float(2.5));
            t.nodes[g].set_input("Frequency", Value::Float(2.0));
            t.nodes[g].set_input("Anisotropy", Value::Float(0.6));
            t.nodes[g].set_input("Orientation 2D", Value::Float(0.7));
            t.nodes[g].set_input("Orientation 3D", Value::Vector([0.3, -0.5, 0.8]));
            t.link(geom, "Position", g, "Vector").unwrap();
            let comb = t.add("ShaderNodeCombineXYZ", [100.0, 0.0]).unwrap();
            t.link(g, "Value", comb, "X").unwrap();
            t.link(g, "Phase", comb, "Y").unwrap();
            t.link(g, "Intensity", comb, "Z").unwrap();
            (comb, "Vector")
        });
        let (pixels, positions) = eval_plane_with_positions(&sg, 12, 12);
        for (i, (&px, &pos)) in pixels.iter().zip(&positions).enumerate() {
            let (v, ph, inten) = oracle_tex::gabor([pos[0] * 2.5, pos[1] * 2.5, pos[2] * 2.5], three_d, 2.0, 0.6, 0.7, [0.3, -0.5, 0.8]);
            assert_rgb_close(px, [v, ph, inten], 1e-5, &format!("Gabor {gty}"), i);
        }
    }

    // White noise 3D
    let sw = plane_eval_scene(|t, geom| {
        let wn = t.add("ShaderNodeTexWhiteNoise", [0.0, 0.0]).unwrap();
        t.nodes[wn].set_prop("noise_dimensions", Prop::Enum("3D".into()));
        t.link(geom, "Position", wn, "Vector").unwrap();
        (wn, "Color")
    });
    let (pixels, positions) = eval_plane_with_positions(&sw, 12, 12);
    for (i, (&px, &pos)) in pixels.iter().zip(&positions).enumerate() {
        let exp = oracle_tex::hash_to_color(pos);
        assert_rgb_close(px, exp, 1e-6, "WhiteNoise 3D", i);
    }
}

#[test]
fn parity_vm_graph_and_extreme_coords_nan_inf() {
    // Deep VM graph with extreme coordinates, 0/0 NaN, 1/0 Inf, large offsets (1e7).
    let s = plane_eval_scene(|t, geom| {
        let map = t.add("ShaderNodeMapping", [-300.0, 0.0]).unwrap();
        t.nodes[map].set_input("Location", Value::Vector([1_250_000.0, -2_500_000.0, 999_999.5]));
        t.nodes[map].set_input("Scale", Value::Vector([1000.0, 1000.0, 1000.0]));
        t.link(geom, "Position", map, "Vector").unwrap();

        let noise = t.add("ShaderNodeTexNoise", [-150.0, 100.0]).unwrap();
        t.nodes[noise].set_input("Scale", Value::Float(1.0));
        t.nodes[noise].set_input("Detail", Value::Float(2.5));
        t.link(map, "Vector", noise, "Vector").unwrap();

        let ramp = t.add("ShaderNodeValToRGB", [0.0, 100.0]).unwrap();
        t.link(noise, "Fac", ramp, "Fac").unwrap();

        // Feed an Inf/NaN branch via Math Divide by 0 and Gamma to verify stability.
        let div = t.add("ShaderNodeMath", [-150.0, -100.0]).unwrap();
        t.nodes[div].set_prop("operation", Prop::Enum("DIVIDE".into()));
        t.nodes[div].inputs[0].value = Value::Float(0.0);
        t.nodes[div].inputs[1].value = Value::Float(0.0);

        let clamp = t.add("ShaderNodeClamp", [0.0, -100.0]).unwrap();
        t.link(div, "Value", clamp, "Value").unwrap();

        let mix = t.add("ShaderNodeMixRGB", [100.0, 0.0]).unwrap();
        t.link(clamp, "Result", mix, "Fac").unwrap();
        t.link(ramp, "Color", mix, "Color1").unwrap();
        t.nodes[mix].set_input("Color2", Value::Color([0.25, 0.5, 0.75, 1.0]));
        (mix, "Color")
    });
    let (pixels, _) = eval_plane_with_positions(&s, 16, 16);
    for (i, p) in pixels.iter().enumerate() {
        assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite(), "non-finite pixel {i}: {p:?}");
        assert!(p[0] >= 0.0 && p[1] >= 0.0 && p[2] >= 0.0, "negative pixel {i}: {p:?}");
    }
}

#[test]
fn parity_bsdf_closures_energy_and_determinism() {
    // White furnace tests across Principled materials (dielectric, conductor,
    // thin-film, glass, sheen, coat, MixShader) + thread determinism.
    let furnace_mat = |build: fn(&mut NodeTree) -> (usize, &'static str)| -> [f64; 3] {
        let mut s = Scene::new();
        s.world.color = Vec3::ONE;
        s.world.strength = 1.0;
        let mi = s.add_material(material(build));
        let o = s.add_mesh_object("Plane", primitives::plane(4.0));
        s.objects[o].materials.push(mi);
        add_camera(&mut s, Vec3::new(0.0, -1.5, 2.5), Vec3::ZERO, 0.35);
        let st = RenderSettings {
            width: 16,
            height: 16,
            samples: 64,
            max_bounces: 8,
            threads: 1,
            denoise: false,
            clamp: 0.0,
            seed: 42,
            light_paths: LightPaths::unlimited(),
            ..RenderSettings::default()
        };
        let r = render::render(&s, &st);
        let mut m = [0.0f64; 3];
        for p in &r.color.pixels {
            for c in 0..3 {
                m[c] += p[c] as f64;
            }
        }
        m.map(|v| v / r.color.pixels.len() as f64)
    };

    // 1. White opaque dielectric Principled (specular + diffuse)
    let diel = furnace_mat(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([1.0, 1.0, 1.0, 1.0]));
        t.nodes[p].set_input("Roughness", Value::Float(0.4));
        t.nodes[p].set_input("IOR", Value::Float(1.5));
        (p, "BSDF")
    });
    assert!(diel[1] > 0.90 && diel[1] < 1.08, "dielectric furnace: {diel:?}");

    // 2. White rough conductor metal with F82 tint (isotropic multiscatter GGX
    //    conserves ~1.0, and anisotropic GGX stays energy-bounded without gain).
    let metal_iso = furnace_mat(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([1.0, 1.0, 1.0, 1.0]));
        t.nodes[p].set_input("Metallic", Value::Float(1.0));
        t.nodes[p].set_input("Roughness", Value::Float(0.6));
        (p, "BSDF")
    });
    assert!(metal_iso[1] > 0.94 && metal_iso[1] < 1.06, "isotropic metal furnace: {metal_iso:?}");
    let metal_aniso = furnace_mat(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([1.0, 1.0, 1.0, 1.0]));
        t.nodes[p].set_input("Metallic", Value::Float(1.0));
        t.nodes[p].set_input("Roughness", Value::Float(0.6));
        t.nodes[p].set_input("Anisotropic", Value::Float(0.5));
        (p, "BSDF")
    });
    assert!(metal_aniso[1] > 0.80 && metal_aniso[1] < 1.05, "anisotropic metal furnace: {metal_aniso:?}");

    // 3. White glass Principled (rough glass)
    let glass = furnace_mat(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([1.0, 1.0, 1.0, 1.0]));
        t.nodes[p].set_input("Roughness", Value::Float(0.25));
        t.nodes[p].set_input("Transmission Weight", Value::Float(1.0));
        t.nodes[p].set_input("IOR", Value::Float(1.45));
        (p, "BSDF")
    });
    assert!(glass[1] > 0.85 && glass[1] < 1.08, "glass furnace: {glass:?}");

    // 4. Sheen + Coat + Thin-Film + Multi-lobe MixShader determinism check
    let mut s = Scene::new();
    s.world.color = Vec3::new(0.8, 0.9, 1.0);
    s.world.strength = 1.0;
    let m = material(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 100.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([0.6, 0.3, 0.2, 1.0]));
        t.nodes[p].set_input("Roughness", Value::Float(0.35));
        t.nodes[p].set_input("Coat Weight", Value::Float(0.8));
        t.nodes[p].set_input("Coat Roughness", Value::Float(0.15));
        t.nodes[p].set_input("Sheen Weight", Value::Float(0.5));
        t.nodes[p].set_input("Sheen Roughness", Value::Float(0.4));
        t.nodes[p].set_input("Thin Film Thickness", Value::Float(420.0));
        t.nodes[p].set_input("Thin Film IOR", Value::Float(1.33));
        let g = t.add("ShaderNodeBsdfGlass", [0.0, -100.0]).unwrap();
        t.nodes[g].set_input("Roughness", Value::Float(0.2));
        let mix = t.add("ShaderNodeMixShader", [200.0, 0.0]).unwrap();
        t.nodes[mix].set_input("Fac", Value::Float(0.25));
        t.link(p, "BSDF", mix, "Shader").unwrap();
        t.link(g, "BSDF", mix, "Shader_001").unwrap();
        (mix, "Shader")
    });
    let mi = s.add_material(m);
    let o = s.add_mesh_object("Sphere", primitives::uv_sphere(32, 16, 1.0));
    s.objects[o].materials.push(mi);
    add_camera(&mut s, Vec3::new(0.0, -3.5, 0.0), Vec3::ZERO, 0.4);
    let mut st = RenderSettings { width: 16, height: 16, samples: 8, max_bounces: 6, threads: 1, seed: 9, light_paths: LightPaths::unlimited(), ..RenderSettings::default() };
    let r1 = render::render(&s, &st);
    st.threads = 4;
    let r4 = render::render(&s, &st);
    assert_eq!(r1.color.pixels, r4.color.pixels);
    for p in &r1.color.pixels {
        assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
    }
}

#[test]
fn parity_box_projected_image_face_orientation_and_rough_glass_eta_one() {
    // 1. Box-projected Image Texture orientation parity vs origin/master:
    //    n.x < 0 -> 1 - co.y, n.y > 0 -> 1 - co.x, n.z > 0 -> 1 - co.y.
    //    2x1 image: left half (u < 0.5) = RED [1,0,0], right half (u >= 0.5) = BLUE [0,0,1].
    let img = Image { name: "LR".into(), width: 2, height: 1, pixels: vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]] };
    let render_face = |eye: Vec3, co: [f32; 3]| -> [f32; 4] {
        let mut s = Scene::new();
        s.images.push(img.clone());
        let mat = material(|t| {
            let cxyz = t.add("ShaderNodeCombineXYZ", [-200.0, 0.0]).unwrap();
            t.nodes[cxyz].set_input("X", Value::Float(co[0]));
            t.nodes[cxyz].set_input("Y", Value::Float(co[1]));
            t.nodes[cxyz].set_input("Z", Value::Float(co[2]));
            let ti = t.add("ShaderNodeTexImage", [0.0, 0.0]).unwrap();
            t.nodes[ti].set_prop("image", Prop::Id(Some(0)));
            t.nodes[ti].set_prop("interpolation", Prop::Enum("Closest".into()));
            t.nodes[ti].set_prop("projection", Prop::Enum("BOX".into()));
            t.nodes[ti].set_prop("projection_blend", Prop::Float(0.0));
            t.link(cxyz, "Vector", ti, "Vector").unwrap();
            let emit = t.add("ShaderNodeEmission", [200.0, 0.0]).unwrap();
            t.link(ti, "Color", emit, "Color").unwrap();
            (emit, "Emission")
        });
        let mi = s.add_material(mat);
        let o = s.add_mesh_object("Cube", primitives::cube(2.0));
        s.objects[o].materials.push(mi);
        add_camera(&mut s, eye, Vec3::ZERO, 0.4);
        let st = RenderSettings { width: 4, height: 4, samples: 1, max_bounces: 0, threads: 1, seed: 1, ..RenderSettings::default() };
        render::render(&s, &st).color.pixels[2 * 4 + 2]
    };
    let co = [0.25, 0.25, 0.5];
    // +X: n.x < 0 false -> u = co.y = 0.25 -> RED
    let c_pos_x = render_face(Vec3::new(4.0, 0.0, 0.0), co);
    assert!(c_pos_x[0] > 0.9 && c_pos_x[2] < 0.1, "+X face expected RED, got {c_pos_x:?}");
    // -X: n.x < 0 true -> u = 1 - co.y = 0.75 -> BLUE
    let c_neg_x = render_face(Vec3::new(-4.0, 0.0, 0.0), co);
    assert!(c_neg_x[2] > 0.9 && c_neg_x[0] < 0.1, "-X face expected BLUE, got {c_neg_x:?}");
    // +Y: n.y > 0 true -> u = 1 - co.x = 0.75 -> BLUE
    let c_pos_y = render_face(Vec3::new(0.0, 4.0, 0.0), co);
    assert!(c_pos_y[2] > 0.9 && c_pos_y[0] < 0.1, "+Y face expected BLUE, got {c_pos_y:?}");
    // -Y: n.y > 0 false -> u = co.x = 0.25 -> RED
    let c_neg_y = render_face(Vec3::new(0.0, -4.0, 0.0), co);
    assert!(c_neg_y[0] > 0.9 && c_neg_y[2] < 0.1, "-Y face expected RED, got {c_neg_y:?}");
    // +Z: n.z > 0 true -> u = 1 - co.y = 0.75 -> BLUE
    let c_pos_z = render_face(Vec3::new(0.0, 0.0, 4.0), co);
    assert!(c_pos_z[2] > 0.9 && c_pos_z[0] < 0.1, "+Z face expected BLUE, got {c_pos_z:?}");
    // -Z: n.z > 0 false -> u = co.y = 0.25 -> RED
    let c_neg_z = render_face(Vec3::new(0.0, 0.0, -4.0), co);
    assert!(c_neg_z[0] > 0.9 && c_neg_z[2] < 0.1, "-Z face expected RED, got {c_neg_z:?}");

    // 2. Rough Glass with eta == 1.0 (IOR = 1.0) must never produce NaN or Inf.
    let mut s = Scene::new();
    s.world.color = Vec3::ONE;
    s.world.strength = 1.0;
    let m = material(|t| {
        let g = t.add("ShaderNodeBsdfGlass", [0.0, 0.0]).unwrap();
        t.nodes[g].set_input("Roughness", Value::Float(0.3));
        t.nodes[g].set_input("IOR", Value::Float(1.0));
        (g, "BSDF")
    });
    let mi = s.add_material(m);
    let o = s.add_mesh_object("Plane", primitives::plane(4.0));
    s.objects[o].materials.push(mi);
    add_camera(&mut s, Vec3::new(0.0, -1.0, 3.0), Vec3::ZERO, 0.5);
    let st = RenderSettings { width: 8, height: 8, samples: 16, max_bounces: 4, threads: 1, seed: 3, light_paths: LightPaths::unlimited(), ..RenderSettings::default() };
    let r = render::render(&s, &st);
    for (i, p) in r.color.pixels.iter().enumerate() {
        assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite(), "rough glass eta=1 pixel {i}: {p:?}");
    }
}

// ---------------------------------------------------------------------------
// Matched-load --release benchmarks (min / p50 / p99)

fn bench(name: &str, warmup: usize, iters: usize, mut f: impl FnMut() -> f32) {
    for _ in 0..warmup {
        black_box(f());
    }
    let mut times_ms = Vec::with_capacity(iters);
    let mut sink = 0.0f32;
    for _ in 0..iters {
        let t0 = Instant::now();
        sink += black_box(f());
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    black_box(sink);
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let min = times_ms[0];
    let p50 = times_ms[times_ms.len() / 2];
    let p99 = times_ms[(times_ms.len() * 99 / 100).min(times_ms.len() - 1)];
    println!("BENCH {name:<34} min={min:7.2}ms  p50={p50:7.2}ms  p99={p99:7.2}ms  (sink={sink:.3})");
}

#[test]
fn perf_tex_noise_fbm_3d_4d() {
    let s = world_scene(|t| {
        let tc = t.add("ShaderNodeTexCoord", [-400.0, 0.0]).unwrap();
        let n3 = t.add("ShaderNodeTexNoise", [-150.0, 100.0]).unwrap();
        t.nodes[n3].set_prop("noise_dimensions", Prop::Enum("3D".into()));
        t.nodes[n3].set_prop("noise_type", Prop::Enum("FBM".into()));
        t.nodes[n3].set_input("Scale", Value::Float(6.0));
        t.nodes[n3].set_input("Detail", Value::Float(4.5));
        t.nodes[n3].set_input("Roughness", Value::Float(0.55));
        t.nodes[n3].set_input("Distortion", Value::Float(0.5));
        t.link(tc, "Generated", n3, "Vector").unwrap();

        let n4 = t.add("ShaderNodeTexNoise", [-150.0, -100.0]).unwrap();
        t.nodes[n4].set_prop("noise_dimensions", Prop::Enum("4D".into()));
        t.nodes[n4].set_prop("noise_type", Prop::Enum("RIDGED_MULTIFRACTAL".into()));
        t.nodes[n4].set_input("Scale", Value::Float(4.0));
        t.nodes[n4].set_input("Detail", Value::Float(3.0));
        t.nodes[n4].set_input("W", Value::Float(1.23));
        t.link(tc, "Generated", n4, "Vector").unwrap();

        let mix = t.add("ShaderNodeMixRGB", [50.0, 0.0]).unwrap();
        t.nodes[mix].set_input("Fac", Value::Float(0.5));
        t.link(n3, "Color", mix, "Color1").unwrap();
        t.link(n4, "Color", mix, "Color2").unwrap();
        (mix, "Color")
    });
    let st = RenderSettings { width: 64, height: 64, samples: 8, max_bounces: 0, threads: 1, seed: 1, ..RenderSettings::default() };
    bench("tex_noise_fbm_3d_4d", 1, 7, || {
        let r = render::render(black_box(&s), black_box(&st));
        r.color.pixels[0][0]
    });
}

#[test]
fn perf_tex_voronoi_f1_f2_smooth_d2e() {
    let s = world_scene(|t| {
        let tc = t.add("ShaderNodeTexCoord", [-500.0, 0.0]).unwrap();
        let v1 = t.add("ShaderNodeTexVoronoi", [-250.0, 200.0]).unwrap();
        t.nodes[v1].set_prop("voronoi_dimensions", Prop::Enum("3D".into()));
        t.nodes[v1].set_prop("feature", Prop::Enum("F1".into()));
        t.nodes[v1].set_input("Scale", Value::Float(5.0));
        t.nodes[v1].set_input("Detail", Value::Float(2.0));
        t.link(tc, "Generated", v1, "Vector").unwrap();

        let v2 = t.add("ShaderNodeTexVoronoi", [-250.0, 50.0]).unwrap();
        t.nodes[v2].set_prop("voronoi_dimensions", Prop::Enum("3D".into()));
        t.nodes[v2].set_prop("feature", Prop::Enum("F2".into()));
        t.nodes[v2].set_input("Scale", Value::Float(5.0));
        t.link(tc, "Generated", v2, "Vector").unwrap();

        let vs = t.add("ShaderNodeTexVoronoi", [-250.0, -100.0]).unwrap();
        t.nodes[vs].set_prop("voronoi_dimensions", Prop::Enum("3D".into()));
        t.nodes[vs].set_prop("feature", Prop::Enum("SMOOTH_F1".into()));
        t.nodes[vs].set_input("Scale", Value::Float(4.0));
        t.nodes[vs].set_input("Smoothness", Value::Float(0.5));
        t.link(tc, "Generated", vs, "Vector").unwrap();

        let ve = t.add("ShaderNodeTexVoronoi", [-250.0, -250.0]).unwrap();
        t.nodes[ve].set_prop("voronoi_dimensions", Prop::Enum("3D".into()));
        t.nodes[ve].set_prop("feature", Prop::Enum("DISTANCE_TO_EDGE".into()));
        t.nodes[ve].set_input("Scale", Value::Float(5.0));
        t.link(tc, "Generated", ve, "Vector").unwrap();

        let m1 = t.add("ShaderNodeMixRGB", [-50.0, 100.0]).unwrap();
        t.link(v1, "Color", m1, "Color1").unwrap();
        t.link(v2, "Color", m1, "Color2").unwrap();
        let m2 = t.add("ShaderNodeMixRGB", [-50.0, -150.0]).unwrap();
        t.link(vs, "Color", m2, "Color1").unwrap();
        t.link(ve, "Distance", m2, "Color2").unwrap();
        let m3 = t.add("ShaderNodeMixRGB", [80.0, 0.0]).unwrap();
        t.link(m1, "Color", m3, "Color1").unwrap();
        t.link(m2, "Color", m3, "Color2").unwrap();
        (m3, "Color")
    });
    let st = RenderSettings { width: 48, height: 48, samples: 4, max_bounces: 0, threads: 1, seed: 2, ..RenderSettings::default() };
    bench("tex_voronoi_f1_f2_smooth_d2e", 1, 7, || {
        let r = render::render(black_box(&s), black_box(&st));
        r.color.pixels[0][0]
    });
}

#[test]
fn perf_tex_gabor_wave_brick_magic() {
    let s = world_scene(|t| {
        let tc = t.add("ShaderNodeTexCoord", [-500.0, 0.0]).unwrap();
        let g3 = t.add("ShaderNodeTexGabor", [-250.0, 150.0]).unwrap();
        t.nodes[g3].set_prop("gabor_type", Prop::Enum("3D".into()));
        t.nodes[g3].set_input("Scale", Value::Float(4.0));
        t.nodes[g3].set_input("Anisotropy", Value::Float(0.5));
        t.link(tc, "Generated", g3, "Vector").unwrap();

        let wv = t.add("ShaderNodeTexWave", [-250.0, 0.0]).unwrap();
        t.nodes[wv].set_prop("wave_type", Prop::Enum("RINGS".into()));
        t.nodes[wv].set_input("Scale", Value::Float(3.0));
        t.nodes[wv].set_input("Distortion", Value::Float(2.0));
        t.nodes[wv].set_input("Detail", Value::Float(3.0));
        t.link(tc, "Generated", wv, "Vector").unwrap();

        let br = t.add("ShaderNodeTexBrick", [-250.0, -150.0]).unwrap();
        t.nodes[br].set_input("Scale", Value::Float(5.0));
        t.nodes[br].set_input("Mortar Smooth", Value::Float(0.2));
        t.link(tc, "Generated", br, "Vector").unwrap();

        let mg = t.add("ShaderNodeTexMagic", [-250.0, -300.0]).unwrap();
        t.nodes[mg].set_prop("turbulence_depth", Prop::Int(5));
        t.nodes[mg].set_input("Scale", Value::Float(3.0));
        t.link(tc, "Generated", mg, "Vector").unwrap();

        let m1 = t.add("ShaderNodeMixRGB", [-40.0, 75.0]).unwrap();
        t.link(g3, "Value", m1, "Color1").unwrap();
        t.link(wv, "Color", m1, "Color2").unwrap();
        let m2 = t.add("ShaderNodeMixRGB", [-40.0, -200.0]).unwrap();
        t.link(br, "Color", m2, "Color1").unwrap();
        t.link(mg, "Color", m2, "Color2").unwrap();
        let m3 = t.add("ShaderNodeMixRGB", [90.0, 0.0]).unwrap();
        t.link(m1, "Color", m3, "Color1").unwrap();
        t.link(m2, "Color", m3, "Color2").unwrap();
        (m3, "Color")
    });
    let st = RenderSettings { width: 48, height: 48, samples: 4, max_bounces: 0, threads: 1, seed: 3, ..RenderSettings::default() };
    bench("tex_gabor_wave_brick_magic", 1, 7, || {
        let r = render::render(black_box(&s), black_box(&st));
        r.color.pixels[0][0]
    });
}

#[test]
fn perf_vm_deep_shader_graph() {
    // Deep arithmetic/mix/ramp/color/mapping shader VM chain over 64x64x12 = 49,152 shader evals
    let s = world_scene(|t| {
        let tc = t.add("ShaderNodeTexCoord", [-600.0, 0.0]).unwrap();
        let map = t.add("ShaderNodeMapping", [-500.0, 0.0]).unwrap();
        t.nodes[map].set_input("Rotation", Value::Vector([0.3, 0.5, 0.7]));
        t.nodes[map].set_input("Scale", Value::Vector([2.5, 2.5, 2.5]));
        t.link(tc, "Generated", map, "Vector").unwrap();

        let sep = t.add("ShaderNodeSeparateXYZ", [-400.0, 0.0]).unwrap();
        t.link(map, "Vector", sep, "Vector").unwrap();

        let mut prev = (sep, "X");
        for step in 0..16 {
            let m = t.add("ShaderNodeMath", [-300.0 + step as f32 * 20.0, 0.0]).unwrap();
            let op = match step % 4 {
                0 => "ADD",
                1 => "MULTIPLY",
                2 => "SINE",
                _ => "PINGPONG",
            };
            t.nodes[m].set_prop("operation", Prop::Enum(op.into()));
            t.link(prev.0, prev.1, m, "Value").unwrap();
            t.link(sep, if step % 2 == 0 { "Y" } else { "Z" }, m, "Value_001").unwrap();
            prev = (m, "Value");
        }
        let mr = t.add("ShaderNodeMapRange", [40.0, 0.0]).unwrap();
        t.link(prev.0, prev.1, mr, "Value").unwrap();
        let ramp = t.add("ShaderNodeValToRGB", [100.0, 0.0]).unwrap();
        t.link(mr, "Result", ramp, "Fac").unwrap();
        let hs = t.add("ShaderNodeHueSaturation", [160.0, 0.0]).unwrap();
        t.nodes[hs].set_input("Saturation", Value::Float(1.2));
        t.link(ramp, "Color", hs, "Color").unwrap();
        let bc = t.add("ShaderNodeBrightContrast", [220.0, 0.0]).unwrap();
        t.nodes[bc].set_input("Contrast", Value::Float(0.2));
        t.link(hs, "Color", bc, "Color").unwrap();
        let gam = t.add("ShaderNodeGamma", [280.0, 0.0]).unwrap();
        t.nodes[gam].set_input("Gamma", Value::Float(1.0));
        t.link(bc, "Color", gam, "Color").unwrap();
        (gam, "Color")
    });
    let st = RenderSettings { width: 64, height: 64, samples: 16, max_bounces: 0, threads: 1, seed: 4, ..RenderSettings::default() };
    bench("vm_deep_shader_graph", 1, 7, || {
        let r = render::render(black_box(&s), black_box(&st));
        r.color.pixels[0][0]
    });
}

#[test]
fn perf_bsdf_principled_pathtrace() {
    let mut s = Scene::new();
    s.world.color = Vec3::new(0.45, 0.5, 0.6);
    s.world.strength = 1.0;

    let mut light = Object::new("Key", ObjectData::Light(Light { kind: LightKind::Area { size: 3.0 }, color: Vec3::ONE, power: 40.0, ..Light::default() }));
    light.transform.location = Vec3::new(2.0, -2.0, 4.0);
    s.add_object(light);

    let m_diel = s.add_material(material(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([0.7, 0.25, 0.15, 1.0]));
        t.nodes[p].set_input("Roughness", Value::Float(0.35));
        t.nodes[p].set_input("Coat Weight", Value::Float(0.6));
        t.nodes[p].set_input("Coat Roughness", Value::Float(0.1));
        (p, "BSDF")
    }));
    let m_metal = s.add_material(material(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([0.9, 0.7, 0.4, 1.0]));
        t.nodes[p].set_input("Metallic", Value::Float(1.0));
        t.nodes[p].set_input("Roughness", Value::Float(0.25));
        t.nodes[p].set_input("Anisotropic", Value::Float(0.4));
        t.nodes[p].set_input("Thin Film Thickness", Value::Float(350.0));
        t.nodes[p].set_input("Thin Film IOR", Value::Float(1.33));
        (p, "BSDF")
    }));
    let m_glass = s.add_material(material(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([0.95, 0.98, 1.0, 1.0]));
        t.nodes[p].set_input("Roughness", Value::Float(0.15));
        t.nodes[p].set_input("Transmission Weight", Value::Float(1.0));
        t.nodes[p].set_input("IOR", Value::Float(1.5));
        (p, "BSDF")
    }));
    let m_sheen = s.add_material(material(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([0.2, 0.35, 0.75, 1.0]));
        t.nodes[p].set_input("Roughness", Value::Float(0.8));
        t.nodes[p].set_input("Sheen Weight", Value::Float(0.9));
        t.nodes[p].set_input("Sheen Roughness", Value::Float(0.35));
        (p, "BSDF")
    }));
    let m_floor = s.add_material(material(|t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        t.nodes[p].set_input("Base Color", Value::Color([0.6, 0.6, 0.6, 1.0]));
        t.nodes[p].set_input("Roughness", Value::Float(0.6));
        (p, "BSDF")
    }));

    let floor = s.add_mesh_object("Floor", primitives::plane(12.0));
    s.objects[floor].materials.push(m_floor);
    s.objects[floor].transform.location = Vec3::new(0.0, 0.0, -1.0);

    for (name, x, mat) in [("Diel", -2.2, m_diel), ("Metal", -0.75, m_metal), ("Glass", 0.75, m_glass), ("Sheen", 2.2, m_sheen)] {
        let o = s.add_mesh_object(name, primitives::uv_sphere(32, 16, 0.68));
        s.objects[o].materials.push(mat);
        s.objects[o].transform.location = Vec3::new(x, 0.0, -0.32);
    }

    add_camera(&mut s, Vec3::new(0.0, -5.5, 1.4), Vec3::new(0.0, 0.0, -0.3), 0.55);
    let st = RenderSettings {
        width: 48,
        height: 36,
        samples: 32,
        max_bounces: 6,
        threads: 1,
        denoise: false,
        clamp: 10.0,
        seed: 5,
        light_paths: LightPaths::unlimited(),
        ..RenderSettings::default()
    };
    bench("bsdf_principled_pathtrace", 1, 7, || {
        let r = render::render(black_box(&s), black_box(&st));
        r.color.pixels[r.color.pixels.len() / 2][0]
    });
}
