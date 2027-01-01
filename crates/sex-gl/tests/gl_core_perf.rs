// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired wall-clock microbenchmark suite for
//! `sex-gl` core WebGL/OpenGL state machine & draw pipeline (`crates/sex-gl/src/lib.rs`).
//!
//! All parity checks compare the optimized `Context` / `Texture` directly against
//! verbatim `origin/master` baseline logic embedded in `mod baseline` (zero hardcoded
//! host-specific float hashes). Microbenchmarks report paired baseline vs optimized
//! medians without brittle wall-clock assertions.

use sex_gl::enums::*;
use sex_gl::exec::{self, Io, Lod, Textures};
use sex_gl::glsl::SamplerKind;
use sex_gl::program::Program;
use sex_gl::raster::{self, gl, Frag, Shade, Target, Vert};
use sex_gl::{Attrib, Class, Context, Level, Texture, MAX_ATTRIBS, MAX_UNITS};
use std::hint::black_box;
use std::time::Instant;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn compile_and_link(ctx: &mut Context, prog_id: u32, vs: &str, fs: &str) {
    let vs_id = prog_id * 10 + 1;
    let fs_id = prog_id * 10 + 2;
    ctx.create_shader(vs_id, VERTEX_SHADER);
    ctx.shader_source(vs_id, vs);
    ctx.compile_shader(vs_id);
    let (ok, log) = ctx.shader_status(vs_id);
    assert!(ok, "vs compile failed: {log}");

    ctx.create_shader(fs_id, FRAGMENT_SHADER);
    ctx.shader_source(fs_id, fs);
    ctx.compile_shader(fs_id);
    let (ok, log) = ctx.shader_status(fs_id);
    assert!(ok, "fs compile failed: {log}");

    ctx.create_program(prog_id);
    ctx.attach_shader(prog_id, vs_id);
    ctx.attach_shader(prog_id, fs_id);
    ctx.link_program(prog_id);
    assert!(
        ctx.program(prog_id).is_some(),
        "link failed: {}",
        ctx.programs[&prog_id].log
    );
    ctx.use_program(prog_id);
}

fn mat_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut o = [0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            o[c * 4 + r] = (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum();
        }
    }
    o
}

fn cube_geometry() -> (Vec<f32>, Vec<u16>) {
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([0., 0., 1.], [1., 0., 0.], [0., 1., 0.]),
        ([0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]),
        ([1., 0., 0.], [0., 0., -1.], [0., 1., 0.]),
        ([-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]),
        ([0., 1., 0.], [1., 0., 0.], [0., 0., -1.]),
        ([0., -1., 0.], [1., 0., 0.], [0., 0., 1.]),
    ];
    let mut v = Vec::new();
    let mut idx = Vec::new();
    for (f, (n, u, w)) in faces.iter().enumerate() {
        for (s, t) in [(-1f32, -1f32), (1., -1.), (1., 1.), (-1., 1.)] {
            for k in 0..3 {
                v.push(n[k] + u[k] * s + w[k] * t);
            }
            v.extend_from_slice(n);
            v.push((s + 1.) / 2.);
            v.push((t + 1.) / 2.);
        }
        let b = (f * 4) as u16;
        idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    (v, idx)
}

const CUBE_VS: &str = r#"
attribute vec3 aPos;
attribute vec3 aNormal;
attribute vec2 aUv;
uniform mat4 uProj;
uniform mat4 uModelView;
uniform mat3 uNormalMat;
varying vec3 vNormal;
varying vec2 vUv;
void main() {
  vNormal = uNormalMat * aNormal;
  vUv = aUv;
  gl_Position = uProj * uModelView * vec4(aPos, 1.0);
}"#;

const CUBE_FS: &str = r#"
precision mediump float;
uniform sampler2D uTex;
uniform vec3 uLight;
varying vec3 vNormal;
varying vec2 vUv;
void main() {
  float d = max(dot(normalize(vNormal), normalize(uLight)), 0.0);
  vec3 base = texture2D(uTex, vUv).rgb;
  gl_FragColor = vec4(base * (0.25 + 0.75 * d), 1.0);
}"#;

const INST_VS: &str = r#"#version 300 es
in vec2 aPos;
in mat4 aModel;
in vec4 aTint;
out vec4 vTint;
flat out int vId;
void main() {
  vTint = aTint;
  vId = gl_InstanceID;
  gl_Position = aModel * vec4(aPos, 0.0, 1.0);
}"#;

const INST_FS: &str = r#"#version 300 es
precision highp float;
in vec4 vTint;
flat in int vId;
out vec4 oCol;
void main() {
  float s = 0.5 + 0.5 * mod(float(vId), 2.0);
  oCol = vec4(vTint.rgb * s, vTint.a);
}"#;

/// Verbatim `origin/master` core algorithms extracted prior to Wave 13 optimization,
/// used as the exact cross-architecture parity oracle and paired benchmark baseline.
mod baseline {
    use super::*;

    fn half(h: u16) -> f32 {
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1F) as u32, (h & 0x3FF) as u32);
        let bits = if e == 0 {
            if m == 0 {
                s << 31
            } else {
                let mut e2 = 127 - 15 + 1;
                let mut m2 = m;
                while m2 & 0x400 == 0 {
                    m2 <<= 1;
                    e2 -= 1;
                }
                s << 31 | (e2 as u32) << 23 | (m2 & 0x3FF) << 13
            }
        } else if e == 31 {
            s << 31 | 0xFF << 23 | m << 13
        } else {
            s << 31 | (e + 127 - 15) << 23 | m << 13
        };
        f32::from_bits(bits)
    }

    pub fn clear(
        width: u32,
        height: u32,
        color: &mut [u32],
        depth: &mut [f32],
        clear_color: [f32; 4],
        clear_depth: f32,
        color_mask: [bool; 4],
        depth_mask: bool,
        scissor_test: bool,
        scissor_box: [i32; 4],
        mask: u32,
    ) {
        let (mut x0, mut y0, mut x1, mut y1) = (0, 0, width as i32, height as i32);
        if scissor_test {
            let s = scissor_box;
            x0 = x0.max(s[0]);
            y0 = y0.max(s[1]);
            x1 = x1.min(s[0] + s[2]);
            y1 = y1.min(s[1] + s[3]);
        }
        let (x1, y1) = (x1.max(x0), y1.max(y0));
        if mask & COLOR_BUFFER_BIT != 0 {
            let c = raster::pack(clear_color);
            let mut m = 0u32;
            for ch in 0..4 {
                if color_mask[ch] {
                    m |= 0xFF << (ch * 8);
                }
            }
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y as u32 * width + x as u32) as usize;
                    color[i] = (c & m) | (color[i] & !m);
                }
            }
        }
        if mask & DEPTH_BUFFER_BIT != 0 && depth_mask {
            for y in y0..y1 {
                for x in x0..x1 {
                    depth[(y as u32 * width + x as u32) as usize] = clear_depth;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn convert(
        unpack_alignment: u32,
        flip_y: bool,
        premultiply: bool,
        width: u32,
        height: u32,
        format: u32,
        ty: u32,
        data: &[u8],
    ) -> Option<Vec<u32>> {
        let comps = match format {
            RGBA | RGBA_INTEGER => 4,
            RGB | RGB_INTEGER => 3,
            LUMINANCE_ALPHA | RG | RG_INTEGER => 2,
            _ => 1,
        };
        let size = match ty {
            FLOAT | INT | UNSIGNED_INT => 4,
            HALF_FLOAT | HALF_FLOAT_OES | SHORT | UNSIGNED_SHORT => 2,
            _ => 1,
        };
        let bpp = match ty {
            UNSIGNED_SHORT_5_6_5 | UNSIGNED_SHORT_4_4_4_4 | UNSIGNED_SHORT_5_5_5_1 => 2,
            _ => size * comps,
        };
        let row = width as usize * bpp;
        let align = unpack_alignment as usize;
        let stride = row.div_ceil(align) * align;
        if height > 0 && data.len() < stride * (height as usize - 1) + row {
            return None;
        }
        let mut out = vec![0u32; (width * height) as usize];
        for y in 0..height as usize {
            let src_y = if flip_y { height as usize - 1 - y } else { y };
            let r = &data[src_y * stride..src_y * stride + row];
            for x in 0..width as usize {
                let mut c: [f32; 4];
                let comp = |i: usize| -> f32 {
                    match ty {
                        FLOAT => f32::from_le_bytes([
                            r[x * bpp + i * 4],
                            r[x * bpp + i * 4 + 1],
                            r[x * bpp + i * 4 + 2],
                            r[x * bpp + i * 4 + 3],
                        ]),
                        HALF_FLOAT | HALF_FLOAT_OES => {
                            half(u16::from_le_bytes([r[x * bpp + i * 2], r[x * bpp + i * 2 + 1]]))
                        }
                        _ => r[x * bpp + i * size] as f32 / 255.0,
                    }
                };
                match ty {
                    UNSIGNED_SHORT_5_6_5 | UNSIGNED_SHORT_4_4_4_4 | UNSIGNED_SHORT_5_5_5_1 => {
                        let v = u16::from_le_bytes([r[x * 2], r[x * 2 + 1]]) as u32;
                        c = match ty {
                            UNSIGNED_SHORT_5_6_5 => [
                                (v >> 11) as f32 / 31.0,
                                ((v >> 5) & 63) as f32 / 63.0,
                                (v & 31) as f32 / 31.0,
                                1.0,
                            ],
                            UNSIGNED_SHORT_4_4_4_4 => [
                                (v >> 12) as f32 / 15.0,
                                ((v >> 8) & 15) as f32 / 15.0,
                                ((v >> 4) & 15) as f32 / 15.0,
                                (v & 15) as f32 / 15.0,
                            ],
                            _ => [
                                (v >> 11) as f32 / 31.0,
                                ((v >> 6) & 31) as f32 / 31.0,
                                ((v >> 1) & 31) as f32 / 31.0,
                                (v & 1) as f32,
                            ],
                        };
                    }
                    _ => match format {
                        RGBA | RGBA_INTEGER => c = [comp(0), comp(1), comp(2), comp(3)],
                        RGB | RGB_INTEGER => c = [comp(0), comp(1), comp(2), 1.0],
                        LUMINANCE => {
                            let l = comp(0);
                            c = [l, l, l, 1.0];
                        }
                        LUMINANCE_ALPHA => {
                            let l = comp(0);
                            c = [l, l, l, comp(1)];
                        }
                        ALPHA => c = [0.0, 0.0, 0.0, comp(0)],
                        RG | RG_INTEGER => c = [comp(0), comp(1), 0.0, 1.0],
                        _ => c = [comp(0), 0.0, 0.0, 1.0],
                    },
                }
                if premultiply {
                    for i in 0..3 {
                        c[i] *= c[3];
                    }
                }
                out[y * width as usize + x] = raster::pack(c);
            }
        }
        Some(out)
    }

    pub fn tex_image_argb(width: u32, height: u32, argb: &[u32], flip_y: bool, premultiply: bool) -> Vec<u32> {
        let mut px = vec![0u32; (width * height) as usize];
        for y in 0..height as usize {
            let src_y = if flip_y { height as usize - 1 - y } else { y };
            for x in 0..width as usize {
                let p = argb[src_y * width as usize + x];
                let (a, r, g, b) = (p >> 24, (p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
                let (r, g, b) = if premultiply {
                    (r * a / 255, g * a / 255, b * a / 255)
                } else {
                    (r, g, b)
                };
                px[y * width as usize + x] = r | g << 8 | b << 16 | a << 24;
            }
        }
        px
    }

    pub fn halved(src: &Level) -> Level {
        let (w, h) = ((src.width / 2).max(1), (src.height / 2).max(1));
        let (sw, sh) = (src.width as usize, src.height as usize);
        let at = |x: usize, y: usize| y.min(sh - 1) * sw + x.min(sw - 1);
        let mut out = Level {
            width: w,
            height: h,
            class: src.class,
            ..Level::default()
        };
        for y in 0..h as usize {
            for x in 0..w as usize {
                let four = [
                    at(2 * x, 2 * y),
                    at(2 * x + 1, 2 * y),
                    at(2 * x, 2 * y + 1),
                    at(2 * x + 1, 2 * y + 1),
                ];
                if src.class == Class::Norm {
                    let mut p = 0u32;
                    for s in [0, 8, 16, 24] {
                        let sum: u32 = four.iter().map(|&i| (src.px[i] >> s) & 0xFF).sum();
                        p |= ((sum + 2) / 4) << s;
                    }
                    out.px.push(p);
                } else {
                    for k in 0..4 {
                        let sum: f32 = four.iter().map(|&i| f32::from_bits(src.raw[4 * i + k])).sum();
                        out.raw.push((sum * 0.25).to_bits());
                    }
                }
            }
        }
        out
    }

    fn wrap(mode: u32, i: i32, n: i32) -> i32 {
        match mode {
            CLAMP_TO_EDGE => i.clamp(0, n - 1),
            MIRRORED_REPEAT => {
                let p = i.rem_euclid(2 * n);
                if p < n { p } else { 2 * n - 1 - p }
            }
            _ => i.rem_euclid(n),
        }
    }

    fn fetch_texel(l: &Level, x: i32, y: i32) -> [f32; 4] {
        let i = (y as u32 * l.width + x as u32) as usize;
        match l.class {
            Class::Norm => {
                let p = l.px[i];
                [
                    (p & 0xFF) as f32 / 255.0,
                    ((p >> 8) & 0xFF) as f32 / 255.0,
                    ((p >> 16) & 0xFF) as f32 / 255.0,
                    (p >> 24) as f32 / 255.0,
                ]
            }
            Class::Float => [0, 1, 2, 3].map(|k| f32::from_bits(l.raw[4 * i + k])),
            Class::Uint => [0, 1, 2, 3].map(|k| l.raw[4 * i + k] as f32),
            Class::Int => [0, 1, 2, 3].map(|k| l.raw[4 * i + k] as i32 as f32),
        }
    }

    pub fn sample_2d(tex: &Texture, s: f32, t: f32, filter: u32) -> [f32; 4] {
        let l = &tex.faces[0];
        let (w, h) = (l.width as i32, l.height as i32);
        if filter == NEAREST {
            let x = wrap(tex.wrap_s, libm::floorf(s * w as f32) as i32, w);
            let y = wrap(tex.wrap_t, libm::floorf(t * h as f32) as i32, h);
            return fetch_texel(l, x, y);
        }
        let (u, v) = (s * w as f32 - 0.5, t * h as f32 - 0.5);
        let (x0, y0) = (libm::floorf(u), libm::floorf(v));
        let (fx, fy) = (u - x0, v - y0);
        let (x0, y0) = (x0 as i32, y0 as i32);
        let (xa, xb) = (wrap(tex.wrap_s, x0, w), wrap(tex.wrap_s, x0 + 1, w));
        let (ya, yb) = (wrap(tex.wrap_t, y0, h), wrap(tex.wrap_t, y0 + 1, h));
        let (a, b, c, d) = (
            fetch_texel(l, xa, ya),
            fetch_texel(l, xb, ya),
            fetch_texel(l, xa, yb),
            fetch_texel(l, xb, yb),
        );
        let mut o = [0f32; 4];
        for i in 0..4 {
            let top = a[i] + (b[i] - a[i]) * fx;
            let bot = c[i] + (d[i] - c[i]) * fx;
            o[i] = top + (bot - top) * fy;
        }
        o
    }

    pub fn present(w: usize, h: usize, color: &[u32], alpha: bool) -> Vec<u32> {
        let mut out = vec![0u32; w * h];
        for y in 0..h {
            let src = &color[(h - 1 - y) * w..(h - y) * w];
            for (x, &p) in src.iter().enumerate() {
                let (r, g, b, a) = (p & 0xFF, (p >> 8) & 0xFF, (p >> 16) & 0xFF, p >> 24);
                out[y * w + x] = if !alpha || a == 255 {
                    0xFF00_0000 | r << 16 | g << 8 | b
                } else if a == 0 {
                    0
                } else {
                    let un = |c: u32| ((c * 255 + a / 2) / a).min(255);
                    a << 24 | un(r) << 16 | un(g) << 8 | un(b)
                };
            }
        }
        out
    }

    pub fn read_pixels(width: u32, height: u32, color: &[u32], x: i32, y: i32, w: u32, h: u32) -> Vec<u8> {
        let mut out = vec![0u8; (w * h * 4) as usize];
        for row in 0..h as i32 {
            for col in 0..w as i32 {
                let (px, py) = (x + col, y + row);
                if px < 0 || py < 0 || px >= width as i32 || py >= height as i32 {
                    continue;
                }
                let p = color[(py as u32 * width + px as u32) as usize];
                let o = ((row as u32 * w + col as u32) * 4) as usize;
                out[o..o + 4].copy_from_slice(&p.to_le_bytes());
            }
        }
        out
    }

    pub fn blit(
        sw: i32,
        sh: i32,
        pixels: &[u32],
        dw: i32,
        dh: i32,
        dst_color: &mut [u32],
        src: [i32; 4],
        dst: [i32; 4],
    ) {
        let (sx0, sy0, sx1, sy1) = (src[0], src[1], src[2], src[3]);
        let (dx0, dy0, dx1, dy1) = (dst[0], dst[1], dst[2], dst[3]);
        if dx1 != dx0 && dy1 != dy0 {
            for y in dy0.min(dy1).max(0)..dy0.max(dy1).min(dh) {
                for x in dx0.min(dx1).max(0)..dx0.max(dx1).min(dw) {
                    let fx = (x - dx0) as f32 + 0.5;
                    let fy = (y - dy0) as f32 + 0.5;
                    let u = sx0 + libm::floorf(fx * (sx1 - sx0) as f32 / (dx1 - dx0) as f32) as i32;
                    let v = sy0 + libm::floorf(fy * (sy1 - sy0) as f32 / (dy1 - dy0) as f32) as i32;
                    if u < 0 || v < 0 || u >= sw || v >= sh {
                        continue;
                    }
                    dst_color[(y * dw + x) as usize] = pixels[(v * sw + u) as usize];
                }
            }
        }
    }

    fn kind_slot(kind: SamplerKind) -> usize {
        match kind {
            SamplerKind::Cube => 1,
            SamplerKind::D3 => 2,
            SamplerKind::D2Array => 3,
            _ => 0,
        }
    }

    struct BaseDrawTextures<'a> {
        by_global: Vec<Option<&'a Texture>>,
    }

    impl<'a> BaseDrawTextures<'a> {
        fn new(ctx: &'a Context, prog: &Program, vs: bool) -> Self {
            let mut by_global: Vec<Option<&Texture>> = Vec::new();
            for s in &prog.samplers {
                let globals = if vs { &s.vs_globals } else { &s.fs_globals };
                let slot = kind_slot(s.kind);
                for (i, g) in globals.iter().enumerate() {
                    let unit = s.units.get(i).copied().unwrap_or(0).clamp(0, MAX_UNITS as i32 - 1) as usize;
                    let id = ctx.units[unit][slot];
                    let g = *g as usize;
                    if by_global.len() <= g {
                        by_global.resize(g + 1, None);
                    }
                    by_global[g] = ctx.textures.get(&id);
                }
            }
            BaseDrawTextures { by_global }
        }
    }

    impl Textures for BaseDrawTextures<'_> {
        fn sample(&self, global: u32, coord: [f32; 4], lod: Lod, depth_ref: Option<f32>) -> [f32; 4] {
            match self.by_global.get(global as usize).copied().flatten() {
                Some(t) => t.sample(coord, depth_ref, &lod),
                None => [0.0, 0.0, 0.0, 1.0],
            }
        }
        fn load_level(&self, global: u32, coord: [i32; 3], level: usize) -> [u32; 4] {
            self.by_global
                .get(global as usize)
                .copied()
                .flatten()
                .map_or([0; 4], |t| {
                    let _ = level;
                    t.load(coord)
                })
        }
        fn size(&self, global: u32) -> [u32; 3] {
            self.by_global
                .get(global as usize)
                .copied()
                .flatten()
                .map_or([0; 3], |t| match t.faces.first() {
                    Some(l) => [l.width, l.height, 1],
                    None => [0; 3],
                })
        }
    }

    struct BaseFragShader<'a> {
        prog: &'a Program,
        m: exec::Machine,
        wide: Option<exec::WideMachine>,
        tex: &'a BaseDrawTextures<'a>,
        fin: Vec<(Io, u32, Option<u32>)>,
        quads: bool,
    }

    impl BaseFragShader<'_> {
        fn fill(fin: &[(Io, u32, Option<u32>)], frag: &Frag, vary: &[f32], io: Io, lanes: &mut [u32]) {
            match io {
                Io::Location(_) => {
                    if let Some((_, n, Some(at))) = fin.iter().find(|(i, _, _)| *i == io) {
                        for k in 0..(*n as usize).min(lanes.len()) {
                            lanes[k] = vary.get(*at as usize + k).copied().unwrap_or(0.0).to_bits();
                        }
                    }
                }
                Io::Position => {
                    let v = [frag.x, frag.y, frag.z, frag.inv_w];
                    for (k, l) in lanes.iter_mut().enumerate().take(4) {
                        *l = v[k].to_bits();
                    }
                }
                Io::FrontFacing => lanes[0] = frag.front as u32,
                Io::PointCoord => {
                    lanes[0] = frag.point[0].to_bits();
                    if lanes.len() > 1 {
                        lanes[1] = frag.point[1].to_bits();
                    }
                }
                _ => {}
            }
        }

        fn result(&self, out: impl Fn(u32) -> u32) -> ([f32; 4], Option<f32>) {
            let c = match self.prog.color {
                Some((o, n)) => {
                    let mut c = [0f32, 0.0, 0.0, 1.0];
                    for k in 0..(n as usize).min(4) {
                        c[k] = f32::from_bits(out(o + k as u32));
                    }
                    c
                }
                None => [0.0; 4],
            };
            let z = self.prog.frag_depth.map(|o| f32::from_bits(out(o)).clamp(0.0, 1.0));
            (c, z)
        }
    }

    impl Shade for BaseFragShader<'_> {
        fn writes_depth(&self) -> bool { self.prog.frag_depth.is_some() }
        fn batch(&self) -> usize { exec::WIDE }
        fn quads(&self) -> bool { self.quads }
        fn shade(&mut self, frag: &Frag, vary: &[f32]) -> Option<([f32; 4], Option<f32>)> {
            let fin = &self.fin;
            let ok = self.prog.fs.run(&mut self.m, &self.prog.fs_uniforms, self.tex, &mut |io, lanes| {
                Self::fill(fin, frag, vary, io, lanes)
            });
            if !ok { return None; }
            let out = &self.m.out;
            Some(self.result(|k| out[k as usize]))
        }
        fn shade_many(&mut self, frags: &[Frag], vary: &[f32], stride: usize, out: &mut [Option<([f32; 4], Option<f32>)>]) {
            let mut wm = self.wide.take().unwrap_or_else(|| self.prog.fs.wide_machine());
            wm.quads = self.quads;
            let fs = &self.prog.fs;
            for (b, (fr, o)) in frags.chunks(exec::WIDE).zip(out.chunks_mut(exec::WIDE)).enumerate() {
                let base = b * exec::WIDE;
                for &(io, off, n) in &fs.inputs {
                    match io {
                        Io::Location(_) => {
                            let Some(&(_, fnum, Some(at))) = self.fin.iter().find(|(i, _, _)| *i == io) else { continue };
                            for k in 0..n.min(fnum) {
                                let row = wm.reg(off + k);
                                for (l, v) in row.iter_mut().enumerate().take(fr.len()) {
                                    *v = vary.get((base + l) * stride + (at + k) as usize).copied().unwrap_or(0.0).to_bits();
                                }
                            }
                        }
                        Io::Position => for k in 0..n.min(4) {
                            let row = wm.reg(off + k);
                            for (l, f) in fr.iter().enumerate() {
                                row[l] = [f.x, f.y, f.z, f.inv_w][k as usize].to_bits();
                            }
                        },
                        Io::FrontFacing => {
                            let row = wm.reg(off);
                            for (l, f) in fr.iter().enumerate() { row[l] = f.front as u32; }
                        }
                        Io::PointCoord => for k in 0..n.min(2) {
                            let row = wm.reg(off + k);
                            for (l, f) in fr.iter().enumerate() { row[l] = f.point[k as usize].to_bits(); }
                        },
                        _ => {}
                    }
                }
                let live = fs.run_rows(&mut wm, fr.len(), &self.prog.fs_uniforms, self.tex);
                for (l, slot) in o.iter_mut().enumerate() {
                    *slot = if (live >> l) & 1 != 0 { Some(self.result(|k| wm.out(l, k))) } else { None };
                }
            }
            self.wide = Some(wm);
        }
    }

    fn base_fetch(ctx: &Context, a: &Attrib, i: u32, out: &mut [u32], lanes: usize) {
        let Some(buf) = ctx.buffers.get(&a.buffer) else { return };
        let csize = match a.ty {
            BYTE | UNSIGNED_BYTE => 1,
            SHORT | UNSIGNED_SHORT | HALF_FLOAT | HALF_FLOAT_OES => 2,
            _ => 4,
        };
        let stride = if a.stride == 0 { a.size * csize } else { a.stride } as usize;
        let base = a.offset as usize + i as usize * stride;
        if a.integer {
            let mut v = [0u32, 0, 0, 1];
            for c in 0..a.size as usize {
                let o = base + c * csize as usize;
                if o + csize as usize > buf.len() { return; }
                let b = &buf[o..o + csize as usize];
                v[c] = match a.ty {
                    UNSIGNED_BYTE => b[0] as u32,
                    BYTE => b[0] as i8 as i32 as u32,
                    UNSIGNED_SHORT => u16::from_le_bytes([b[0], b[1]]) as u32,
                    SHORT => i16::from_le_bytes([b[0], b[1]]) as i32 as u32,
                    _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                };
            }
            for (j, o) in out.iter_mut().enumerate().take(lanes.min(4)) { *o = v[j]; }
            return;
        }
        let mut v = [0f32, 0.0, 0.0, 1.0];
        for c in 0..a.size as usize {
            let o = base + c * csize as usize;
            if o + csize as usize > buf.len() { return; }
            let b = &buf[o..o + csize as usize];
            v[c] = match a.ty {
                FLOAT => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                HALF_FLOAT | HALF_FLOAT_OES => half(u16::from_le_bytes([b[0], b[1]])),
                UNSIGNED_BYTE => if a.normalized { b[0] as f32 / 255.0 } else { b[0] as f32 },
                BYTE => if a.normalized { (b[0] as i8 as f32 / 127.0).max(-1.0) } else { b[0] as i8 as f32 },
                UNSIGNED_SHORT => {
                    let x = u16::from_le_bytes([b[0], b[1]]);
                    if a.normalized { x as f32 / 65535.0 } else { x as f32 }
                }
                SHORT => {
                    let x = i16::from_le_bytes([b[0], b[1]]);
                    if a.normalized { (x as f32 / 32767.0).max(-1.0) } else { x as f32 }
                }
                UNSIGNED_INT => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                INT => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                _ => 0.0,
            };
        }
        for (j, o) in out.iter_mut().enumerate().take(lanes.min(4)) { *o = v[j].to_bits(); }
    }

    /// Verbatim `origin/master` uniform setter (per-call heap `Vec<u32>`).
    pub fn uniform_set(ctx: &mut Context, loc: u32, floats: Option<&[f32]>, ints: Option<&[i32]>) {
        let Some(p) = ctx.programs.get_mut(&ctx.current) else { return };
        let Some(&(u, elem)) = p.locations.get(loc as usize) else { return };
        let Some(prog) = p.linked.as_mut() else { return };
        let kind = prog.uniforms[u].vs.or(prog.uniforms[u].fs).map(|s| s.kind);
        let bits: Vec<u32> = match (floats, ints, kind) {
            (Some(f), _, Some(exec::K::B)) => f.iter().map(|v| (*v != 0.0) as u32).collect(),
            (_, Some(i), Some(exec::K::B)) => i.iter().map(|v| (*v != 0) as u32).collect(),
            (Some(f), _, Some(exec::K::I | exec::K::U)) => f.iter().map(|v| *v as i32 as u32).collect(),
            (Some(f), _, _) => f.iter().map(|v| v.to_bits()).collect(),
            (_, Some(i), Some(exec::K::F)) => i.iter().map(|v| (*v as f32).to_bits()).collect(),
            (_, Some(i), _) => i.iter().map(|v| *v as u32).collect(),
            _ => return,
        };
        prog.set(u, elem, &bits);
    }

    /// Verbatim `origin/master` `uniform_location` (no cache, double locate on `[0]`).
    pub fn uniform_location(ctx: &mut Context, prog: u32, name: &str) -> Option<u32> {
        let p = ctx.programs.get_mut(&prog)?;
        let lp = p.linked.as_ref()?;
        let name = name
            .strip_suffix("[0]")
            .filter(|n| lp.locate(n).is_some_and(|(u, _)| lp.uniforms[u].size > 1 || lp.uniforms[u].name.ends_with(']')))
            .unwrap_or(name);
        let loc = lp.locate(name)?;
        if let Some(i) = p.locations.iter().position(|l| *l == loc) {
            return Some(i as u32);
        }
        p.locations.push(loc);
        Some(p.locations.len() as u32 - 1)
    }

    /// Verbatim `origin/master` `draw_arrays_instanced` + `draw_into`.
    pub fn draw_arrays_instanced(ctx: &mut Context, mode: u32, first: i32, count: i32, instances: i32) {
        if first < 0 || count < 0 || instances < 0 { return; }
        let idx: Vec<u32> = (first as u32..(first + count) as u32).collect();
        draw_raw(ctx, mode, &idx, instances as u32);
    }

    /// Verbatim `origin/master` `draw_elements_instanced` + `draw_into`.
    pub fn draw_elements_instanced(ctx: &mut Context, mode: u32, count: i32, ty: u32, offset: u32, instances: i32) {
        if count < 0 || instances < 0 { return; }
        let vao = if ctx.vao == 0 { &ctx.default_vao } else { ctx.vaos.get(&ctx.vao).unwrap_or(&ctx.default_vao) };
        let Some(buf) = ctx.buffers.get(&vao.element) else { return };
        let size = match ty { UNSIGNED_BYTE => 1, UNSIGNED_SHORT => 2, UNSIGNED_INT => 4, _ => return };
        let mut idx = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let o = offset as usize + i * size;
            if o + size > buf.len() { return; }
            idx.push(match size {
                1 => buf[o] as u32,
                2 => u16::from_le_bytes([buf[o], buf[o + 1]]) as u32,
                _ => u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]),
            });
        }
        draw_raw(ctx, mode, &idx, instances as u32);
    }

    fn draw_raw(ctx: &mut Context, mode: u32, idx: &[u32], instances: u32) {
        if idx.is_empty() || instances == 0 { return; }
        let (mut color, mut depth) = (core::mem::take(&mut ctx.color), core::mem::take(&mut ctx.depth));
        for inst in 0..instances {
            let Some(prog) = ctx.programs.get(&ctx.current).and_then(|p| p.linked.as_ref()) else { break };
            let (lo, hi) = (*idx.iter().min().unwrap(), *idx.iter().max().unwrap());
            if hi - lo > 1 << 24 { break; }
            let vao = if ctx.vao == 0 { ctx.default_vao.clone() } else { ctx.vaos.get(&ctx.vao).unwrap_or(&ctx.default_vao).clone() };
            let tex_vs = BaseDrawTextures::new(ctx, prog, true);
            let mut vm = prog.vs.machine();
            let mut cache: Vec<Option<u32>> = vec![None; (hi - lo + 1) as usize];
            let mut verts: Vec<Vert> = Vec::new();
            let mut local = Vec::with_capacity(idx.len());
            for &i in idx {
                let slot = &mut cache[(i - lo) as usize];
                let vi = match slot {
                    Some(v) => *v,
                    None => {
                        prog.vs.run(&mut vm, &prog.vs_uniforms, &tex_vs, &mut |io, lanes| match io {
                            Io::Location(l) => {
                                let n = lanes.len();
                                let cols = if n > 4 { n / if n == 9 { 3 } else if n == 4 { 2 } else { 4 } } else { 1 };
                                let per = n / cols;
                                for c in 0..cols {
                                    let loc = (l as usize + c).min(MAX_ATTRIBS - 1);
                                    let a = &vao.attribs[loc];
                                    let part = &mut lanes[c * per..(c + 1) * per];
                                    if a.enabled {
                                        base_fetch(ctx, a, if a.divisor > 0 { inst / a.divisor } else { i }, part, per);
                                    } else {
                                        for (j, p) in part.iter_mut().enumerate() {
                                            *p = ctx.generic[loc][j.min(3)].to_bits();
                                        }
                                    }
                                }
                            }
                            Io::VertexIndex => lanes[0] = i,
                            Io::InstanceIndex => lanes[0] = inst,
                            _ => {}
                        });
                        let out = &vm.out;
                        let f = |o: usize| f32::from_bits(out[o]);
                        let p = prog.position as usize;
                        let mut vary = Vec::with_capacity(prog.varying_lanes as usize);
                        for &(vo, _, n) in &prog.links {
                            for k in 0..n as usize { vary.push(f(vo as usize + k)); }
                        }
                        verts.push(Vert {
                            pos: [f(p), f(p + 1), f(p + 2), f(p + 3)],
                            point_size: prog.point_size.map_or(1.0, |o| f(o as usize)),
                            vary,
                        });
                        *slot = Some(verts.len() as u32 - 1);
                        verts.len() as u32 - 1
                    }
                };
                local.push(vi);
            }
            let mut packed = Vec::new();
            let mut at = 0;
            for &(_, fo, n) in &prog.links { packed.push((fo, at, n)); at += n; }
            let fin: Vec<(Io, u32, Option<u32>)> = prog
                .fs
                .inputs
                .iter()
                .map(|(io, off, n)| (*io, *n, packed.iter().find(|p| p.0 == *off).map(|p| p.1)))
                .collect();
            let tex_fs = BaseDrawTextures::new(ctx, prog, false);
            let mut fixed = ctx.fixed;
            fixed.scissor = if ctx.scissor_test { Some(ctx.scissor_box) } else { None };
            fixed.polygon_offset = if ctx.polygon_offset_fill { Some(ctx.polygon_offset) } else { None };
            fixed.zero_one = prog.zero_one;
            fixed.flat = prog.flat;
            let quads = prog.fs.wants_quads();
            let (w, h) = (ctx.width as i32, ctx.height as i32);
            let mut shader = BaseFragShader { prog, m: prog.fs.machine(), wide: None, tex: &tex_fs, fin, quads };
            let mut target = Target { width: w, height: h, y0: 0, color: &mut color, depth: &mut depth };
            raster::assemble(&mut target, &fixed, mode, &local, &verts, &mut shader);
        }
        ctx.color = color;
        ctx.depth = depth;
        ctx.frame += 1;
    }
}

fn setup_cube_ctx(w: u32, h: u32) -> (Context, [u32; 5]) {
    let mut ctx = Context::new(w, h);
    compile_and_link(&mut ctx, 3, CUBE_VS, CUBE_FS);
    let (v, idx) = cube_geometry();
    // Populate realistic scene buffer table (64 VBOs) so BTreeMap handle lookup cost is representative.
    for extra in 100..164u32 {
        ctx.buffers.insert(extra, vec![0u8; 16]);
    }
    ctx.bind_buffer(ARRAY_BUFFER, 10);
    ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&v));
    ctx.bind_buffer(ELEMENT_ARRAY_BUFFER, 11);
    ctx.buffer_data(ELEMENT_ARRAY_BUFFER, &u16_bytes(&idx));
    let attrs = ctx.program(3).unwrap().attributes.clone();
    let loc = |n: &str| attrs.iter().find(|a| a.0 == n).unwrap().1;
    for (name, size, off) in [("aPos", 3, 0), ("aNormal", 3, 12), ("aUv", 2, 24)] {
        ctx.enable_attrib(loc(name), true);
        ctx.attrib_pointer(loc(name), size, FLOAT, false, 32, off);
    }
    let tex: Vec<u8> = (0..64 * 64)
        .flat_map(|i| {
            let (x, y) = (i % 64, i / 64);
            if (x / 8 + y / 8) % 2 == 0 { [255, 128, 32, 255] } else { [220, 235, 255, 255] }
        })
        .collect();
    ctx.active_texture(TEXTURE0);
    ctx.bind_texture(TEXTURE_2D, 20);
    ctx.tex_image(TEXTURE_2D, 0, 64, 64, RGBA, UNSIGNED_BYTE, Some(&tex));
    ctx.tex_parameter(TEXTURE_2D, TEXTURE_MIN_FILTER, LINEAR);
    ctx.tex_parameter(TEXTURE_2D, TEXTURE_MAG_FILTER, LINEAR);
    let (f, aspect, near, far) = (1.0 / (0.4f32).tan(), w as f32 / h as f32, 0.1f32, 100.0f32);
    let proj = [
        f / aspect, 0., 0., 0.,
        0., f, 0., 0.,
        0., 0., (far + near) / (near - far), -1.,
        0., 0., 2. * far * near / (near - far), 0.,
    ];
    let lp = ctx.uniform_location(3, "uProj").unwrap();
    let lmv = ctx.uniform_location(3, "uModelView").unwrap();
    let ln = ctx.uniform_location(3, "uNormalMat").unwrap();
    let ll = ctx.uniform_location(3, "uLight").unwrap();
    let lt = ctx.uniform_location(3, "uTex").unwrap();
    ctx.uniform(lp, Some(&proj), None);
    ctx.uniform(ll, Some(&[0.3, 0.6, 1.0]), None);
    ctx.uniform(lt, None, Some(&[0]));
    ctx.enable(DEPTH_TEST, true);
    ctx.enable(CULL_FACE, true);
    (ctx, [lp, lmv, ln, ll, lt])
}

fn cube_mv(angle: f32) -> ([f32; 16], [f32; 9]) {
    let (a, b) = (angle, 0.5f32);
    let ry = [a.cos(), 0., -a.sin(), 0., 0., 1., 0., 0., a.sin(), 0., a.cos(), 0., 0., 0., 0., 1.];
    let rx = [1., 0., 0., 0., 0., b.cos(), b.sin(), 0., 0., -b.sin(), b.cos(), 0., 0., 0., 0., 1.];
    let tr = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., -3.4, 1.];
    let mv = mat_mul(&tr, &mat_mul(&rx, &ry));
    let nm = [mv[0], mv[1], mv[2], mv[4], mv[5], mv[6], mv[8], mv[9], mv[10]];
    (mv, nm)
}

// ============================================================================
// 1. CROSS-ARCH BIT-EXACT PARITY TESTS (vs verbatim origin/master baseline)
// ============================================================================

#[test]
fn parity_clear_color_depth_scissor_and_masks() {
    let (w, h) = (96u32, 64u32);
    let mut opt = Context::new(w, h);
    let mut ref_color = vec![0u32; (w * h) as usize];
    let mut ref_depth = vec![1.0f32; (w * h) as usize];

    // Seed non-uniform pixels so partial masks are meaningfully exercised.
    for i in 0..(w * h) as usize {
        let p = ((i * 37) as u32) | (((i * 73) as u32 & 0xFF) << 8) | (((i * 19) as u32 & 0xFF) << 16) | 0xCC00_0000;
        opt.color[i] = p;
        ref_color[i] = p;
        opt.depth[i] = (i % 100) as f32 / 100.0;
        ref_depth[i] = opt.depth[i];
    }

    let cases: &[([f32; 4], f32, [bool; 4], bool, bool, [i32; 4], u32)] = &[
        ([0.2, 0.4, 0.6, 0.8], 0.75, [true; 4], true, false, [0, 0, 96, 64], COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT),
        ([1.0, 0.0, 0.5, 1.0], 0.25, [true, false, true, false], true, true, [10, 8, 40, 30], COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT),
        ([0.1, 0.9, 0.3, 0.5], 0.5, [false; 4], false, true, [0, 0, 96, 64], COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT),
        ([0.7, 0.3, 0.9, 0.2], 0.9, [false, true, false, true], true, false, [0, 0, 96, 64], COLOR_BUFFER_BIT),
        ([0.0, 0.0, 0.0, 1.0], 0.125, [true; 4], true, true, [-10, -5, 50, 40], COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT),
    ];

    for &(cc, cd, cm, dm, sc_on, sc_box, mask) in cases {
        opt.clear_color(cc);
        opt.clear_depth(cd);
        opt.color_mask(cm[0], cm[1], cm[2], cm[3]);
        opt.depth_mask(dm);
        opt.enable(SCISSOR_TEST, sc_on);
        opt.scissor(sc_box[0], sc_box[1], sc_box[2], sc_box[3]);
        opt.clear(mask);

        baseline::clear(w, h, &mut ref_color, &mut ref_depth, cc, cd, cm, dm, sc_on, sc_box, mask);
        assert_eq!(opt.color, ref_color, "color clear mismatch");
        assert_eq!(opt.depth, ref_depth, "depth clear mismatch");
    }
}

#[test]
fn parity_texture_convert_argb_mipmaps_and_sampling() {
    let mut ctx = Context::new(16, 16);
    let (w, h) = (32u32, 24u32);
    let raw_rgba: Vec<u8> = (0..(w * h * 4) as usize)
        .map(|i| ((i.wrapping_mul(53).wrapping_add(17)) & 0xFF) as u8)
        .collect();
    let raw_rgb: Vec<u8> = (0..(w * h * 3) as usize)
        .map(|i| ((i.wrapping_mul(31).wrapping_add(7)) & 0xFF) as u8)
        .collect();

    for align in [1i32, 4, 8] {
        for flip in [0i32, 1] {
            for premul in [0i32, 1] {
                ctx.pixel_store(UNPACK_ALIGNMENT, align);
                ctx.pixel_store(UNPACK_FLIP_Y_WEBGL, flip);
                ctx.pixel_store(UNPACK_PREMULTIPLY_ALPHA_WEBGL, premul);
                let got_rgba = ctx.convert(w, h, RGBA, UNSIGNED_BYTE, &raw_rgba);
                let want_rgba = baseline::convert(align as u32, flip != 0, premul != 0, w, h, RGBA, UNSIGNED_BYTE, &raw_rgba);
                assert_eq!(got_rgba, want_rgba, "RGBA convert mismatch align={align} flip={flip} premul={premul}");

                // RGB with 1-byte alignment (no row padding needed for 32*3=96 which is div by 8 too).
                let got_rgb = ctx.convert(w, h, RGB, UNSIGNED_BYTE, &raw_rgb);
                let want_rgb = baseline::convert(align as u32, flip != 0, premul != 0, w, h, RGB, UNSIGNED_BYTE, &raw_rgb);
                assert_eq!(got_rgb, want_rgb, "RGB convert mismatch align={align} flip={flip} premul={premul}");
            }
        }
    }

    // ARGB picture upload parity
    let argb: Vec<u32> = (0..(w * h) as usize)
        .map(|i| {
            let a = ((i * 11) & 0xFF) as u32;
            let r = ((i * 29) & 0xFF) as u32;
            let g = ((i * 47) & 0xFF) as u32;
            let b = ((i * 83) & 0xFF) as u32;
            (a << 24) | (r << 16) | (g << 8) | b
        })
        .collect();
    ctx.bind_texture(TEXTURE_2D, 7);
    for flip in [0i32, 1] {
        for premul in [0i32, 1] {
            ctx.pixel_store(UNPACK_FLIP_Y_WEBGL, flip);
            ctx.pixel_store(UNPACK_PREMULTIPLY_ALPHA_WEBGL, premul);
            ctx.tex_image_argb(TEXTURE_2D, w, h, &argb);
            let want = baseline::tex_image_argb(w, h, &argb, flip != 0, premul != 0);
            assert_eq!(ctx.textures[&7].faces[0].px, want, "ARGB upload mismatch flip={flip} premul={premul}");
        }
    }

    // Mipmap halving parity (Norm + Float, both PoT and non-PoT)
    ctx.pixel_store(UNPACK_FLIP_Y_WEBGL, 0);
    ctx.pixel_store(UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
    for (mw, mh) in [(64u32, 64u32), (37, 29)] {
        let data: Vec<u8> = (0..(mw * mh * 4) as usize)
            .map(|i| ((i.wrapping_mul(97) ^ (i >> 3)) & 0xFF) as u8)
            .collect();
        ctx.bind_texture(TEXTURE_2D, 9);
        ctx.tex_image(TEXTURE_2D, 0, mw, mh, RGBA, UNSIGNED_BYTE, Some(&data));
        ctx.generate_mipmap(TEXTURE_2D);
        let mut expected = ctx.textures[&9].faces[0].clone();
        for mip in &ctx.textures[&9].mips[0] {
            expected = baseline::halved(&expected);
            assert_eq!(mip.width, expected.width);
            assert_eq!(mip.height, expected.height);
            assert_eq!(mip.px, expected.px, "mipmap norm parity failed for {mw}x{mh}");
        }
    }

    // Sampling parity across wrap modes & PoT / non-PoT textures
    for (tw, th) in [(64u32, 64u32), (19, 13)] {
        let data: Vec<u8> = (0..(tw * th * 4) as usize)
            .map(|i| ((i.wrapping_mul(71) + 13) & 0xFF) as u8)
            .collect();
        ctx.bind_texture(TEXTURE_2D, 12);
        ctx.tex_image(TEXTURE_2D, 0, tw, th, RGBA, UNSIGNED_BYTE, Some(&data));
        for wrap in [REPEAT, CLAMP_TO_EDGE, MIRRORED_REPEAT] {
            for filt in [NEAREST, LINEAR] {
                ctx.tex_parameter(TEXTURE_2D, TEXTURE_WRAP_S, wrap);
                ctx.tex_parameter(TEXTURE_2D, TEXTURE_WRAP_T, wrap);
                ctx.tex_parameter(TEXTURE_2D, TEXTURE_MIN_FILTER, filt);
                ctx.tex_parameter(TEXTURE_2D, TEXTURE_MAG_FILTER, filt);
                let tex = &ctx.textures[&12];
                let lod = Lod { exact: Some(0.0), bias: 0.0, grad: None };
                for i in -12..=24 {
                    let s = i as f32 * 0.137;
                    let t = (12 - i) as f32 * 0.193;
                    let got = tex.sample([s, t, 0.0, 0.0], None, &lod);
                    let want = baseline::sample_2d(tex, s, t, filt);
                    for ch in 0..4 {
                        assert!(
                            (got[ch] - want[ch]).abs() <= 1e-6,
                            "sample mismatch ({tw}x{th} wrap={wrap:#x} filt={filt:#x} s={s} t={t}): got={got:?} want={want:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn parity_present_read_pixels_and_blit_framebuffer() {
    let mut ctx = Context::new(48, 32);
    for (i, p) in ctx.color.iter_mut().enumerate() {
        let r = (i * 7) as u32 & 0xFF;
        let g = (i * 13) as u32 & 0xFF;
        let b = (i * 23) as u32 & 0xFF;
        let a = match i % 4 {
            0 => 0,
            1 => 255,
            _ => ((i * 5) as u32 & 0xFF).max(1),
        };
        *p = r | (g << 8) | (b << 16) | (a << 24);
    }

    assert_eq!(ctx.present(false), baseline::present(48, 32, &ctx.color, false));
    assert_eq!(ctx.present(true), baseline::present(48, 32, &ctx.color, true));

    for (x, y, rw, rh) in [(0, 0, 48, 32), (-5, -3, 20, 15), (30, 20, 30, 25), (10, 5, 12, 8)] {
        assert_eq!(
            ctx.read_pixels(x, y, rw, rh),
            baseline::read_pixels(48, 32, &ctx.color, x, y, rw, rh),
            "read_pixels mismatch at ({x},{y},{rw},{rh})"
        );
    }

    // Blit parity: both 1:1 unscaled and scaled/flipped
    ctx.bind_texture(TEXTURE_2D, 50);
    ctx.tex_image(TEXTURE_2D, 0, 24, 16, RGBA, UNSIGNED_BYTE, None);
    ctx.bind_framebuffer(60);
    ctx.framebuffer_texture(COLOR_ATTACHMENT0, TEXTURE_2D, 50);
    for (i, p) in ctx.color.iter_mut().enumerate() {
        *p = 0xFF00_0000 | ((i as u32 * 17) & 0x00FF_FFFF);
    }
    let fb_pixels = ctx.color.clone();
    ctx.bind_framebuffer(0);

    let mut ref_dst = ctx.color.clone();
    for (src, dst) in [
        ([0, 0, 24, 16], [4, 4, 28, 20]),       // 1:1 unscaled
        ([2, 2, 22, 14], [10, 6, 46, 30]),      // scaled up
        ([0, 0, 24, 16], [40, 28, 16, 4]),      // flipped
        ([-4, -4, 28, 20], [-2, -2, 30, 22]),   // partially OOB 1:1
    ] {
        ctx.blit_framebuffer(60, 0, src, dst);
        baseline::blit(24, 16, &fb_pixels, 48, 32, &mut ref_dst, src, dst);
        assert_eq!(ctx.color, ref_dst, "blit mismatch src={src:?} dst={dst:?}");
    }
}

#[test]
fn parity_full_cube_and_instanced_draw_pipeline() {
    // 1. Multi-frame textured lit cube with uniform & draw_elements parity
    let (mut opt, [_, lmv_o, ln_o, _, _]) = setup_cube_ctx(128, 96);
    let (mut base, [_, lmv_b, ln_b, _, _]) = setup_cube_ctx(128, 96);
    for frame in 0..4 {
        let (mv, nm) = cube_mv(0.4 + frame as f32 * 0.35);
        opt.uniform(lmv_o, Some(&mv), None);
        opt.uniform(ln_o, Some(&nm), None);
        opt.clear_color([0.08, 0.12, 0.18, 1.0]);
        opt.clear(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT);
        opt.draw_elements(gl::TRIANGLES, 36, UNSIGNED_SHORT, 0);

        baseline::uniform_set(&mut base, lmv_b, Some(&mv), None);
        baseline::uniform_set(&mut base, ln_b, Some(&nm), None);
        baseline::clear(
            128, 96, &mut base.color, &mut base.depth,
            [0.08, 0.12, 0.18, 1.0], 1.0, [true; 4], true, false, [0, 0, 128, 96],
            COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT,
        );
        baseline::draw_elements_instanced(&mut base, gl::TRIANGLES, 36, UNSIGNED_SHORT, 0, 1);

        assert_eq!(opt.get_error(), NO_ERROR);
        assert_eq!(opt.color, base.color, "cube frame {frame} color mismatch");
        assert_eq!(opt.depth, base.depth, "cube frame {frame} depth mismatch");
    }

    // 2. Instanced matrix + per-instance tint draw_arrays_instanced parity
    let setup_inst = || {
        let mut ctx = Context::new(64, 64);
        compile_and_link(&mut ctx, 5, INST_VS, INST_FS);
        let attrs = ctx.program(5).unwrap().attributes.clone();
        let loc = |n: &str| attrs.iter().find(|a| a.0 == n).unwrap().1;
        let (lp, lm, lt) = (loc("aPos"), loc("aModel"), loc("aTint"));

        ctx.bind_buffer(ARRAY_BUFFER, 1);
        ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&[-1., -1., 1., -1., -1., 1., 1., 1.]));
        ctx.enable_attrib(lp, true);
        ctx.attrib_pointer(lp, 2, FLOAT, false, 8, 0);

        let mut mats = Vec::new();
        let mut tints = Vec::new();
        for inst in 0..8 {
            let col = (inst % 4) as f32;
            let row = (inst / 4) as f32;
            let tx = -0.75 + col * 0.5;
            let ty = -0.5 + row * 1.0;
            mats.extend_from_slice(&[
                0.22, 0., 0., 0.,
                0., 0.42, 0., 0.,
                0., 0., 1., 0.,
                tx, ty, 0., 1.,
            ]);
            tints.extend_from_slice(&[(col + 1.0) / 4.0, (row + 1.0) / 2.0, 0.75, 1.0]);
        }
        ctx.bind_buffer(ARRAY_BUFFER, 2);
        ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&mats));
        for c in 0..4 {
            ctx.enable_attrib(lm + c, true);
            ctx.attrib_pointer(lm + c, 4, FLOAT, false, 64, 16 * c);
            ctx.attrib_divisor(lm + c, 1);
        }
        ctx.bind_buffer(ARRAY_BUFFER, 3);
        ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&tints));
        ctx.enable_attrib(lt, true);
        ctx.attrib_pointer(lt, 4, FLOAT, false, 16, 0);
        ctx.attrib_divisor(lt, 1);
        ctx.clear_color([0.0, 0.0, 0.0, 1.0]);
        ctx.clear(COLOR_BUFFER_BIT);
        ctx
    };

    let mut inst_opt = setup_inst();
    let mut inst_base = setup_inst();
    inst_opt.draw_arrays_instanced(gl::TRIANGLE_STRIP, 0, 4, 8);
    baseline::draw_arrays_instanced(&mut inst_base, gl::TRIANGLE_STRIP, 0, 4, 8);
    assert_eq!(inst_opt.get_error(), NO_ERROR);
    assert_eq!(inst_opt.color, inst_base.color, "instanced draw mismatch");
}

// ============================================================================
// 2. EDGE-CASE & ADVERSARIAL HARDENING TESTS
// ============================================================================

#[test]
fn adversarial_invalid_and_deleted_handles_never_panic() {
    let mut ctx = Context::new(32, 32);

    // Drawing with no program bound -> INVALID_OPERATION, no panic
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_eq!(ctx.get_error(), INVALID_OPERATION);

    // Drawing with deleted/unlinked program
    ctx.create_program(99);
    ctx.use_program(99);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_eq!(ctx.get_error(), INVALID_OPERATION);
    ctx.delete_program(99);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_eq!(ctx.get_error(), INVALID_OPERATION);

    // Uniform queries / sets on invalid program or location
    assert!(ctx.uniform_location(999, "nope").is_none());
    ctx.uniform(123, Some(&[1.0, 2.0]), None);
    assert_eq!(ctx.get_error(), INVALID_OPERATION);

    // Deleted VBO referenced by enabled VAO attribute
    compile_and_link(
        &mut ctx,
        10,
        "attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }",
        "precision mediump float; void main(){ gl_FragColor = vec4(1.0); }",
    );
    ctx.bind_vertex_array(5);
    ctx.bind_buffer(ARRAY_BUFFER, 20);
    ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&[-1., -1., 1., -1., 0., 1.]));
    ctx.enable_attrib(0, true);
    ctx.attrib_pointer(0, 2, FLOAT, false, 8, 0);
    ctx.delete_buffer(20);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_eq!(ctx.get_error(), NO_ERROR);

    // Deleted VAO falls back cleanly to default VAO
    ctx.delete_vertex_array(5);
    assert_eq!(ctx.vao, 0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_eq!(ctx.get_error(), NO_ERROR);

    // Deleted EBO
    ctx.bind_buffer(ELEMENT_ARRAY_BUFFER, 21);
    ctx.buffer_data(ELEMENT_ARRAY_BUFFER, &u16_bytes(&[0, 1, 2]));
    ctx.delete_buffer(21);
    ctx.draw_elements(gl::TRIANGLES, 3, UNSIGNED_SHORT, 0);
    assert_eq!(ctx.get_error(), INVALID_OPERATION);

    // Deleted FBO while bound restores canvas safely
    ctx.bind_framebuffer(77);
    ctx.delete_framebuffer(77);
    assert_eq!(ctx.fb, 0);
    assert_eq!((ctx.width, ctx.height), (32, 32));

    // Re-linking active program invalidates uniform & machine caches cleanly
    let _ = ctx.uniform_location(10, "missing");
    compile_and_link(
        &mut ctx,
        10,
        "attribute vec2 p; uniform vec4 uC; varying vec4 vC; void main(){ vC = uC; gl_Position = vec4(p, 0.0, 1.0); }",
        "precision mediump float; varying vec4 vC; void main(){ gl_FragColor = vC; }",
    );
    let lc = ctx.uniform_location(10, "uC").expect("uC must be found after relink");
    ctx.uniform(lc, Some(&[0.0, 1.0, 0.0, 1.0]), None);
    ctx.bind_buffer(ARRAY_BUFFER, 22);
    ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&[-1., -1., 3., -1., -1., 3.]));
    ctx.enable_attrib(0, true);
    ctx.attrib_pointer(0, 2, FLOAT, false, 8, 0);
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    assert_eq!(ctx.get_error(), NO_ERROR);
    assert_eq!(ctx.color[16 * 32 + 16].to_le_bytes(), [0, 255, 0, 255]);
}

#[test]
fn adversarial_oob_indices_overflows_and_sparse_index_spans() {
    let mut ctx = Context::new(16, 16);
    compile_and_link(
        &mut ctx,
        1,
        "attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }",
        "precision mediump float; void main(){ gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }",
    );

    // Overflow in draw_arrays_instanced (first + count > i32::MAX, negative counts)
    ctx.draw_arrays_instanced(gl::TRIANGLES, -1, 3, 1);
    assert_eq!(ctx.get_error(), INVALID_VALUE);
    ctx.draw_arrays_instanced(gl::TRIANGLES, 0, -5, 1);
    assert_eq!(ctx.get_error(), INVALID_VALUE);
    ctx.draw_arrays_instanced(gl::TRIANGLES, 0, 3, -1);
    assert_eq!(ctx.get_error(), INVALID_VALUE);
    // first = i32::MAX, count = 3 must not overflow-panic; VBO missing so vertex fetch yields zeros cleanly
    ctx.draw_arrays_instanced(gl::TRIANGLES, i32::MAX, 3, 1);
    assert_eq!(ctx.get_error(), NO_ERROR);

    // OOB buffer_sub_data overflow
    ctx.bind_buffer(ARRAY_BUFFER, 1);
    ctx.buffer_data(ARRAY_BUFFER, &[1, 2, 3, 4]);
    ctx.buffer_sub_data(ARRAY_BUFFER, usize::MAX, &[9]);
    assert_eq!(ctx.get_error(), INVALID_VALUE);

    // OOB draw_elements: offset overflow, count * size overflow, short EBO
    ctx.bind_buffer(ELEMENT_ARRAY_BUFFER, 2);
    ctx.buffer_data(ELEMENT_ARRAY_BUFFER, &u32_bytes(&[0, 1, 2]));
    ctx.draw_elements(gl::TRIANGLES, 3, UNSIGNED_INT, u32::MAX);
    assert_eq!(ctx.get_error(), INVALID_OPERATION);
    ctx.draw_elements(gl::TRIANGLES, 4, UNSIGNED_INT, 0);
    assert_eq!(ctx.get_error(), INVALID_OPERATION);
    ctx.draw_elements(gl::TRIANGLES, 3, 0xDEAD, 0);
    assert_eq!(ctx.get_error(), INVALID_ENUM);

    // Sparse index span within 2^24: [0, 5_000_000, 5_000_001] must NOT allocate 40+ MiB!
    ctx.buffer_data(ELEMENT_ARRAY_BUFFER, &u32_bytes(&[0, 5_000_000, 5_000_001]));
    ctx.enable_attrib(0, true);
    ctx.attrib_pointer(0, 2, FLOAT, false, 8, 0);
    ctx.draw_elements(gl::TRIANGLES, 3, UNSIGNED_INT, 0);
    assert_eq!(ctx.get_error(), NO_ERROR);

    // Index span > 2^24 must cleanly report INVALID_OPERATION
    ctx.buffer_data(ELEMENT_ARRAY_BUFFER, &u32_bytes(&[0, (1 << 24) + 10, 1]));
    ctx.draw_elements(gl::TRIANGLES, 3, UNSIGNED_INT, 0);
    assert_eq!(ctx.get_error(), INVALID_OPERATION);
}

#[test]
fn adversarial_zero_sizes_extreme_rects_and_nan_inputs() {
    // 0x0 viewport, 0x0 scissor, overflowing scissor, 0x0 renderbuffer/texture FBO
    let mut ctx = Context::new(0, 0);
    assert_eq!((ctx.width, ctx.height), (1, 1));
    ctx.viewport(0, 0, 0, 0);
    ctx.enable(SCISSOR_TEST, true);
    ctx.scissor(i32::MAX, i32::MAX, 100, 100);
    ctx.clear(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT);
    ctx.scissor(0, 0, 0, 0);
    ctx.clear(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT);
    assert_eq!(ctx.get_error(), NO_ERROR);

    // 0x0 texture and 0x0 renderbuffer attached to FBO
    ctx.bind_texture(TEXTURE_2D, 3);
    ctx.tex_image(TEXTURE_2D, 0, 0, 0, RGBA, UNSIGNED_BYTE, None);
    ctx.bind_framebuffer(4);
    ctx.framebuffer_texture(COLOR_ATTACHMENT0, TEXTURE_2D, 3);
    ctx.clear(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT);
    ctx.bind_renderbuffer(5);
    ctx.renderbuffer_storage(0, 0);
    ctx.framebuffer_renderbuffer(COLOR_ATTACHMENT0, 5);
    ctx.clear(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT);
    ctx.bind_framebuffer(0);
    assert_eq!(ctx.get_error(), NO_ERROR);

    // read_pixels overflow & negative coords & 0x0
    assert!(ctx.read_pixels(0, 0, 0, 0).is_empty());
    assert!(ctx.read_pixels(i32::MAX, i32::MAX, 4, 4).iter().all(|&b| b == 0));
    assert!(ctx.read_pixels(i32::MIN, i32::MIN, 4, 4).iter().all(|&b| b == 0));

    // tex_image_argb short slice must error cleanly, never panic
    ctx.bind_texture(TEXTURE_2D, 6);
    ctx.tex_image_argb(TEXTURE_2D, 8, 8, &[0u32; 4]);
    assert_eq!(ctx.get_error(), INVALID_OPERATION);

    // blit_framebuffer with extreme/degenerate rectangles
    ctx.blit_framebuffer(0, 0, [i32::MIN, i32::MIN, i32::MAX, i32::MAX], [0, 0, 0, 0]);
    ctx.blit_framebuffer(0, 0, [0, 0, 1, 1], [i32::MAX - 2, 0, i32::MAX, 1]);

    // NaN vertices, NaN matrices, NaN point sizes, NaN texture coords across TRIANGLES, LINES, POINTS
    let mut ctx = Context::new(16, 16);
    compile_and_link(
        &mut ctx,
        2,
        "attribute vec4 p; uniform mat4 m; void main(){ gl_PointSize = p.w; gl_Position = m * vec4(p.xyz, 1.0); }",
        "precision mediump float; uniform sampler2D t; uniform vec2 uUv; void main(){ gl_FragColor = texture2D(t, uUv); }",
    );
    ctx.bind_texture(TEXTURE_2D, 8);
    ctx.tex_image(TEXTURE_2D, 0, 4, 4, RGBA, UNSIGNED_BYTE, Some(&[255u8; 64]));
    ctx.tex_parameter(TEXTURE_2D, TEXTURE_MIN_FILTER, LINEAR);
    ctx.tex_parameter(TEXTURE_2D, TEXTURE_MAG_FILTER, LINEAR);
    let lm = ctx.uniform_location(2, "m").unwrap();
    let luv = ctx.uniform_location(2, "uUv").unwrap();
    ctx.uniform(lm, Some(&[f32::NAN; 16]), None);
    ctx.uniform(luv, Some(&[f32::NAN, f32::INFINITY]), None);
    // Also exercise direct NaN/Inf sampling on Texture directly.
    let nan_sample = ctx.textures[&8].sample([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0], None, &Lod { exact: Some(f32::NAN), bias: f32::NAN, grad: None });
    assert!(nan_sample.iter().all(|c| c.is_finite()), "NaN texture sample must yield finite texel: {nan_sample:?}");

    let nan_verts = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, 0.0, 0.0, f32::NAN, 1.0, 1.0, 0.0, 4.0];
    ctx.bind_buffer(ARRAY_BUFFER, 9);
    ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&nan_verts));
    ctx.enable_attrib(0, true);
    ctx.attrib_pointer(0, 4, FLOAT, false, 16, 0);

    ctx.clear_color([0.0, 0.0, 0.0, 1.0]);
    ctx.clear(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT);
    let clear_snapshot = ctx.color.clone();
    ctx.draw_arrays(gl::TRIANGLES, 0, 3);
    ctx.draw_arrays(gl::LINES, 0, 2);
    ctx.draw_arrays(gl::POINTS, 0, 3);
    assert_eq!(ctx.get_error(), NO_ERROR);
    // NaN geometry must not corrupt pixel (0, 0) or panic.
    assert_eq!(ctx.color, clear_snapshot, "NaN vertices must not draw garbage");
}

// ============================================================================
// 3. PAIRED WALL-CLOCK MICROBENCHMARKS (baseline vs optimized, median of trials)
// ============================================================================

fn median_us(trials: usize, mut f: impl FnMut()) -> f64 {
    // Warmup
    f();
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

#[test]
fn bench_gl_core_state_and_draw_pipeline() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 3 } else { 7 };

    // --- Bench 1: State-churn + many small draw calls + uniform & uniform_location churn ---
    let draw_calls = if is_debug { 25 } else { 400 };
    let setup_small_draws = || {
        let mut ctx = Context::new(64, 64);
        compile_and_link(
            &mut ctx,
            1,
            "attribute vec2 p; uniform vec4 uOff; uniform vec4 uCol; varying vec4 vC; void main(){ vC = uCol; gl_Position = vec4(p * 0.1 + uOff.xy, 0.0, 1.0); }",
            "precision mediump float; varying vec4 vC; void main(){ gl_FragColor = vC; }",
        );
        ctx.bind_buffer(ARRAY_BUFFER, 1);
        ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&[-1., -1., 1., -1., 0., 1.]));
        ctx.enable_attrib(0, true);
        ctx.attrib_pointer(0, 2, FLOAT, false, 8, 0);
        ctx
    };
    let mut ctx_b = setup_small_draws();
    let mut ctx_o = setup_small_draws();
    let b1 = median_us(trials, || {
        for i in 0..draw_calls {
            let lo = baseline::uniform_location(&mut ctx_b, 1, "uOff").unwrap();
            let lc = baseline::uniform_location(&mut ctx_b, 1, "uCol").unwrap();
            let f = (i % 16) as f32 * 0.05 - 0.4;
            baseline::uniform_set(&mut ctx_b, lo, Some(&[f, -f, 0.0, 0.0]), None);
            baseline::uniform_set(&mut ctx_b, lc, Some(&[0.2, 0.6, 0.9, 1.0]), None);
            baseline::draw_arrays_instanced(&mut ctx_b, gl::TRIANGLES, 0, 3, 1);
        }
        black_box(ctx_b.color[0]);
    });
    let o1 = median_us(trials, || {
        for i in 0..draw_calls {
            let lo = ctx_o.uniform_location(1, "uOff").unwrap();
            let lc = ctx_o.uniform_location(1, "uCol").unwrap();
            let f = (i % 16) as f32 * 0.05 - 0.4;
            ctx_o.uniform(lo, Some(&[f, -f, 0.0, 0.0]), None);
            ctx_o.uniform(lc, Some(&[0.2, 0.6, 0.9, 1.0]), None);
            ctx_o.draw_arrays(gl::TRIANGLES, 0, 3);
        }
        black_box(ctx_o.color[0]);
    });
    assert_eq!(ctx_o.color, ctx_b.color);

    // --- Bench 2: Instanced draw (64 instances of a 6-index quad with mat4 + vec4 attribs) ---
    let inst_count = if is_debug { 16 } else { 128 };
    let setup_inst_bench = || {
        let mut ctx = Context::new(64, 64);
        compile_and_link(&mut ctx, 5, INST_VS, INST_FS);
        let attrs = ctx.program(5).unwrap().attributes.clone();
        let loc = |n: &str| attrs.iter().find(|a| a.0 == n).unwrap().1;
        let (lp, lm, lt) = (loc("aPos"), loc("aModel"), loc("aTint"));
        ctx.bind_buffer(ARRAY_BUFFER, 1);
        ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&[-1., -1., 1., -1., 1., 1., -1., 1.]));
        ctx.bind_buffer(ELEMENT_ARRAY_BUFFER, 4);
        ctx.buffer_data(ELEMENT_ARRAY_BUFFER, &u16_bytes(&[0, 1, 2, 0, 2, 3]));
        ctx.enable_attrib(lp, true);
        ctx.attrib_pointer(lp, 2, FLOAT, false, 8, 0);
        let mut mats = Vec::with_capacity(inst_count * 16);
        let mut tints = Vec::with_capacity(inst_count * 4);
        for k in 0..inst_count {
            let x = ((k % 16) as f32 / 8.0) - 0.9;
            let y = ((k / 16) as f32 / 4.0) - 0.9;
            mats.extend_from_slice(&[0.05, 0., 0., 0., 0., 0.05, 0., 0., 0., 0., 1., 0., x, y, 0., 1.]);
            tints.extend_from_slice(&[0.8, 0.4, 0.2, 1.0]);
        }
        ctx.bind_buffer(ARRAY_BUFFER, 2);
        ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&mats));
        for c in 0..4 {
            ctx.enable_attrib(lm + c, true);
            ctx.attrib_pointer(lm + c, 4, FLOAT, false, 64, 16 * c);
            ctx.attrib_divisor(lm + c, 1);
        }
        ctx.bind_buffer(ARRAY_BUFFER, 3);
        ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&tints));
        ctx.enable_attrib(lt, true);
        ctx.attrib_pointer(lt, 4, FLOAT, false, 16, 0);
        ctx.attrib_divisor(lt, 1);
        ctx
    };
    let mut ib = setup_inst_bench();
    let mut io = setup_inst_bench();
    let b2 = median_us(trials, || {
        baseline::draw_elements_instanced(&mut ib, gl::TRIANGLES, 6, UNSIGNED_SHORT, 0, inst_count as i32);
        black_box(ib.color[0]);
    });
    let o2 = median_us(trials, || {
        io.draw_elements_instanced(gl::TRIANGLES, 6, UNSIGNED_SHORT, 0, inst_count as i32);
        black_box(io.color[0]);
    });
    assert_eq!(io.color, ib.color);

    // --- Bench 3: Vertex-heavy indexed mesh fetch (1024-vertex grid, offscreen/culled fast vs-heavy) ---
    let grid = if is_debug { 10 } else { 32 };
    let setup_mesh = || {
        let mut ctx = Context::new(64, 64);
        compile_and_link(&mut ctx, 3, CUBE_VS, CUBE_FS);
        let mut v = Vec::new();
        let mut idx = Vec::new();
        for y in 0..=grid {
            for x in 0..=grid {
                let fx = x as f32 / grid as f32 * 2.0 - 1.0;
                let fy = y as f32 / grid as f32 * 2.0 - 1.0;
                // Place at z = +2.0 (behind near plane / clipped) to isolate vertex fetch + VS + dedup cost.
                v.extend_from_slice(&[fx, fy, 2.0, 0.0, 0.0, 1.0, fx * 0.5 + 0.5, fy * 0.5 + 0.5]);
            }
        }
        let row = (grid + 1) as u16;
        for y in 0..grid as u16 {
            for x in 0..grid as u16 {
                let a = y * row + x;
                idx.extend_from_slice(&[a, a + 1, a + row + 1, a, a + row + 1, a + row]);
            }
        }
        // Populate realistic scene buffer table (64 VBOs) so BTreeMap handle lookup cost is representative.
    for extra in 100..164u32 {
        ctx.buffers.insert(extra, vec![0u8; 16]);
    }
    ctx.bind_buffer(ARRAY_BUFFER, 10);
        ctx.buffer_data(ARRAY_BUFFER, &f32_bytes(&v));
        ctx.bind_buffer(ELEMENT_ARRAY_BUFFER, 11);
        ctx.buffer_data(ELEMENT_ARRAY_BUFFER, &u16_bytes(&idx));
        let attrs = ctx.program(3).unwrap().attributes.clone();
        let loc = |n: &str| attrs.iter().find(|a| a.0 == n).unwrap().1;
        for (name, size, off) in [("aPos", 3, 0), ("aNormal", 3, 12), ("aUv", 2, 24)] {
            ctx.enable_attrib(loc(name), true);
            ctx.attrib_pointer(loc(name), size, FLOAT, false, 32, off);
        }
        let ident = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.];
        let nm = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        let lp = ctx.uniform_location(3, "uProj").unwrap();
        let lmv = ctx.uniform_location(3, "uModelView").unwrap();
        let ln = ctx.uniform_location(3, "uNormalMat").unwrap();
        ctx.uniform(lp, Some(&ident), None);
        ctx.uniform(lmv, Some(&ident), None);
        ctx.uniform(ln, Some(&nm), None);
        (ctx, idx.len() as i32)
    };
    let (mut mb, mcount) = setup_mesh();
    let (mut mo, _) = setup_mesh();
    let mesh_iters = if is_debug { 2 } else { 20 };
    let b3 = median_us(trials, || {
        for _ in 0..mesh_iters {
            baseline::draw_elements_instanced(&mut mb, gl::TRIANGLES, mcount, UNSIGNED_SHORT, 0, 1);
        }
        black_box(mb.color[0]);
    });
    let o3 = median_us(trials, || {
        for _ in 0..mesh_iters {
            mo.draw_elements(gl::TRIANGLES, mcount, UNSIGNED_SHORT, 0);
        }
        black_box(mo.color[0]);
    });

    // --- Bench 4a: Framebuffer clear (1280x720) & Bench 4b: present (1280x720) ---
    let (fw, fh) = if is_debug { (160u32, 90u32) } else { (1280u32, 720u32) };
    let mut cf_o = Context::new(fw, fh);
    let mut cf_b_color = vec![0u32; (fw * fh) as usize];
    let mut cf_b_depth = vec![1.0f32; (fw * fh) as usize];
    let b4a = median_us(trials, || {
        baseline::clear(
            fw, fh, &mut cf_b_color, &mut cf_b_depth,
            [0.1, 0.2, 0.3, 1.0], 1.0, [true; 4], true, false, [0, 0, fw as i32, fh as i32],
            COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT,
        );
        black_box(cf_b_color[0]);
    });
    let o4a = median_us(trials, || {
        cf_o.clear_color([0.1, 0.2, 0.3, 1.0]);
        cf_o.clear(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT);
        black_box(cf_o.color[0]);
    });
    assert_eq!(cf_o.color, cf_b_color);

    let b4b = median_us(trials, || {
        let img = baseline::present(fw as usize, fh as usize, &cf_b_color, false);
        black_box(img[0]);
    });
    let o4b = median_us(trials, || {
        let img = cf_o.present(false);
        black_box(img[0]);
    });

    // --- Bench 5: Texture upload (convert RGBA8) + generate_mipmap (halved) + PoT bilinear sampling ---
    let (tw, th) = if is_debug { (64u32, 64u32) } else { (256u32, 256u32) };
    let tex_bytes: Vec<u8> = (0..(tw * th * 4) as usize).map(|i| (i * 29) as u8).collect();
    let mut tctx = Context::new(16, 16);
    tctx.bind_texture(TEXTURE_2D, 1);
    let sample_iters = if is_debug { 2_000 } else { 100_000 };
    let b5 = median_us(trials, || {
        let px = baseline::convert(4, false, false, tw, th, RGBA, UNSIGNED_BYTE, &tex_bytes).unwrap();
        let lvl = Level { width: tw, height: th, px, ..Level::default() };
        let mut chain = Vec::new();
        while chain.len() + 1 < sex_gl::MAX_LEVELS {
            let src = chain.last().unwrap_or(&lvl);
            if src.width <= 1 && src.height <= 1 { break; }
            chain.push(baseline::halved(src));
        }
        let tex = Texture {
            target: TEXTURE_2D,
            faces: vec![lvl],
            mips: vec![chain],
            min_filter: LINEAR,
            mag_filter: LINEAR,
            wrap_s: REPEAT,
            wrap_t: REPEAT,
        };
        let mut acc = 0.0f32;
        for i in 0..sample_iters {
            let s = (i as f32) * 0.0137 - 1.5;
            let t = (i as f32) * 0.0293 - 0.7;
            acc += baseline::sample_2d(&tex, s, t, LINEAR)[0];
        }
        black_box(acc);
    });
    let o5 = median_us(trials, || {
        tctx.tex_image(TEXTURE_2D, 0, tw, th, RGBA, UNSIGNED_BYTE, Some(&tex_bytes));
        tctx.generate_mipmap(TEXTURE_2D);
        tctx.tex_parameter(TEXTURE_2D, TEXTURE_MIN_FILTER, LINEAR);
        tctx.tex_parameter(TEXTURE_2D, TEXTURE_MAG_FILTER, LINEAR);
        let tex = &tctx.textures[&1];
        let lod = Lod { exact: Some(0.0), bias: 0.0, grad: None };
        let mut acc = 0.0f32;
        for i in 0..sample_iters {
            let s = (i as f32) * 0.0137 - 1.5;
            let t = (i as f32) * 0.0293 - 0.7;
            acc += tex.sample([s, t, 0.0, 0.0], None, &lod)[0];
        }
        black_box(acc);
    });

    // --- Bench 6: End-to-end textured lit cube frame (clear + uniform + draw_elements + present) ---
    let (cw, ch) = if is_debug { (80u32, 60u32) } else { (410u32, 274u32) };
    let cube_frames = if is_debug { 1 } else { 5 };
    let (mut cb, [_, lmv_b, ln_b, _, _]) = setup_cube_ctx(cw, ch);
    let (mut co, [_, lmv_o, ln_o, _, _]) = setup_cube_ctx(cw, ch);
    let b6 = median_us(trials, || {
        for i in 0..cube_frames {
            let (mv, nm) = cube_mv(0.6 + i as f32 * 0.05);
            baseline::uniform_set(&mut cb, lmv_b, Some(&mv), None);
            baseline::uniform_set(&mut cb, ln_b, Some(&nm), None);
            baseline::clear(
                cw, ch, &mut cb.color, &mut cb.depth,
                [0.05, 0.05, 0.1, 1.0], 1.0, [true; 4], true, false, [0, 0, cw as i32, ch as i32],
                COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT,
            );
            baseline::draw_elements_instanced(&mut cb, gl::TRIANGLES, 36, UNSIGNED_SHORT, 0, 1);
            let frame = baseline::present(cw as usize, ch as usize, &cb.color, false);
            black_box(frame[0]);
        }
    });
    let o6 = median_us(trials, || {
        for i in 0..cube_frames {
            let (mv, nm) = cube_mv(0.6 + i as f32 * 0.05);
            co.uniform(lmv_o, Some(&mv), None);
            co.uniform(ln_o, Some(&nm), None);
            co.clear_color([0.05, 0.05, 0.1, 1.0]);
            co.clear(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT);
            co.draw_elements(gl::TRIANGLES, 36, UNSIGNED_SHORT, 0);
            let frame = co.present(false);
            black_box(frame[0]);
        }
    });
    assert_eq!(co.color, cb.color);

    println!("\n=== sex-gl Core State & Draw Pipeline Microbenchmarks ({}) ===", if is_debug { "debug" } else { "release" });
    println!("{:<42} {:>12} {:>12} {:>10}", "Workload", "Baseline us", "Optimized us", "Speedup");
    println!("{}", "-".repeat(80));
    for (name, b, o) in [
        ("1. Small draws + uniform/loc churn", b1, o1),
        ("2. Instanced draw_elements (mat4+tint)", b2, o2),
        ("3. Indexed mesh vertex fetch + dedup", b3, o3),
        ("4a. Full-frame clear (color+depth)", b4a, o4a),
        ("4b. Full-frame present (opaque RGBA->ARGB)", b4b, o4b),
        ("5. Tex upload + mipmap + PoT bilinear", b5, o5),
        ("6. E2E lit textured cube frame", b6, o6),
    ] {
        println!("{:<42} {:>12.1} {:>12.1} {:>9.2}x", name, b, o, b / o.max(0.001));
    }
}
