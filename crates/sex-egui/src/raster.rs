// SPDX-License-Identifier: GPL-3.0-only
//! A CPU rasterizer for egui's meshes, straight into a SexOS window's pixels.
//!
//! egui draws everything as textured triangles with premultiplied colours, and
//! anti-aliases by feathering edges with transparent vertices, so a rasterizer needs
//! no coverage sampling of its own: one sample at each pixel centre, the vertex colour
//! and texture interpolated across the triangle, then "source over" onto the window.
//! Triangles share edges, so the top-left rule decides which one owns a pixel on an
//! edge and no pixel is blended twice.
//!
//! Window pixels are `0x00RRGGBB` words. Blending happens in sRGB (gamma) space, as
//! egui's own software and web painters do.
use std::collections::HashMap;

use egui::epaint::{ClippedPrimitive, ImageDelta, Primitive, TextureId, Vertex};
use egui::{Color32, TextureFilter, TexturesDelta};

const INV_255: f32 = 1.0 / 255.0;

/// Exact division-free `round(x / 255)` for `x` in `0..=65535`.
#[inline(always)]
fn div255_round(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

/// Exact division-free `round(x / 65025)` for `x` in `0..=16_581_375` (`255 * 65025`).
/// Uses exact reciprocal `ceil(2^40 / 65025) = 16_909_061`.
#[inline(always)]
fn div65025_round(x: u32) -> u32 {
    (((x as u64 + 32_512) * 16_909_061) >> 40) as u32
}

/// Exact division-free 32-bit SWAR premultiplied source-over onto `0x00RRGGBB`
/// when `sr <= sa && sg <= sa && sb <= sa` (no channel can overflow 255).
#[inline(always)]
fn blend_over_solid_swar(dst: u32, s_rb: u32, s_g: u32, inv_a: u32) -> u32 {
    let rb = (dst & 0x00FF_00FF).wrapping_mul(inv_a).wrapping_add(0x0080_0080);
    let rb = ((rb.wrapping_add((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g = ((dst >> 8) & 0xFF).wrapping_mul(inv_a).wrapping_add(0x80);
    let g = g.wrapping_add(g >> 8) & 0xFF00;
    (rb + s_rb) | (g + s_g)
}

/// Saturating division-free 32-bit SWAR premultiplied source-over for additive /
/// overbright premultiplied colours (`sr > sa || sg > sa || sb > sa`).
#[inline(always)]
fn blend_over_solid_sat(dst: u32, sr: u32, sg: u32, sb: u32, inv_a: u32) -> u32 {
    let rb = (dst & 0x00FF_00FF).wrapping_mul(inv_a).wrapping_add(0x0080_0080);
    let rb = ((rb.wrapping_add((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g = ((dst >> 8) & 0xFF).wrapping_mul(inv_a).wrapping_add(0x80);
    let g = (g.wrapping_add(g >> 8)) >> 8;
    let r = ((rb >> 16) + sr).min(255);
    let g = (g + sg).min(255);
    let b = ((rb & 0xFF) + sb).min(255);
    (r << 16) | (g << 8) | b
}

/// Division-free premultiplied blend for a floating-point source pixel `[r, g, b, a]`.
#[inline(always)]
fn blend_over_f32(dst: u32, sr: f32, sg: f32, sb: f32, sa: f32) -> u32 {
    let keep = 1.0 - sa * INV_255;
    let r = (sr + ((dst >> 16) & 0xFF) as f32 * keep + 0.5).clamp(0.0, 255.0) as u32;
    let g = (sg + ((dst >> 8) & 0xFF) as f32 * keep + 0.5).clamp(0.0, 255.0) as u32;
    let b = (sb + (dst & 0xFF) as f32 * keep + 0.5).clamp(0.0, 255.0) as u32;
    (r << 16) | (g << 8) | b
}

/// Exact division-free SWAR blend of an integer texel `t = [tr, tg, tb, ta]` modulated
/// by an opaque vertex colour (`ca == 255`, `c = [cr, cg, cb]`) onto `dst`.
#[inline(always)]
fn blend_texel_opaque_color(dst: u32, cr: u32, cg: u32, cb: u32, c_rb: u32, c_word: u32, t: [u8; 4]) -> u32 {
    let tr = t[0] as u32;
    let tg = t[1] as u32;
    let tb = t[2] as u32;
    let ta = t[3] as u32;
    if tr == ta && tg == ta && tb == ta {
        // Monochrome white-alpha glyph texel (font atlas fast path).
        if ta == 255 {
            return c_word;
        }
        let inv_a = 255 - ta;
        let rb = c_rb
            .wrapping_mul(ta)
            .wrapping_add((dst & 0x00FF_00FF).wrapping_mul(inv_a))
            .wrapping_add(0x0080_0080);
        let rb = ((rb.wrapping_add((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
        let g = cg
            .wrapping_mul(ta)
            .wrapping_add(((dst >> 8) & 0xFF).wrapping_mul(inv_a))
            .wrapping_add(0x80);
        let g = g.wrapping_add(g >> 8) & 0xFF00;
        return rb | g;
    }
    if ta == 255 && c_word == 0x00FF_FFFF {
        return (tr << 16) | (tg << 8) | tb;
    }
    let inv_a = 255 - ta;
    let dr = (dst >> 16) & 0xFF;
    let dg = (dst >> 8) & 0xFF;
    let db = dst & 0xFF;
    if tr <= ta && tg <= ta && tb <= ta {
        let r = div255_round(cr * tr + dr * inv_a);
        let g = div255_round(cg * tg + dg * inv_a);
        let b = div255_round(cb * tb + db * inv_a);
        (r << 16) | (g << 8) | b
    } else {
        let r = div255_round(cr * tr + dr * inv_a).min(255);
        let g = div255_round(cg * tg + dg * inv_a).min(255);
        let b = div255_round(cb * tb + db * inv_a).min(255);
        (r << 16) | (g << 8) | b
    }
}

/// Exact division-free blend of an integer texel `t` modulated by a translucent vertex
/// colour `c = [cr, cg, cb, ca]` (`ca < 255`) onto `dst`.
#[inline(always)]
fn blend_texel_translucent_color(dst: u32, cr: u32, cg: u32, cb: u32, ca: u32, t: [u8; 4]) -> u32 {
    let tr = t[0] as u32;
    let tg = t[1] as u32;
    let tb = t[2] as u32;
    let ta = t[3] as u32;
    let keep = 65_025 - ca * ta;
    let dr = (dst >> 16) & 0xFF;
    let dg = (dst >> 8) & 0xFF;
    let db = dst & 0xFF;
    let r = div65025_round(cr * tr * 255 + dr * keep).min(255);
    let g = div65025_round(cg * tg * 255 + dg * keep).min(255);
    let b = div65025_round(cb * tb * 255 + db * keep).min(255);
    (r << 16) | (g << 8) | b
}

/// Fills or blends a contiguous pixel slice with a flat solid `Color32` (when the
/// texture texel is `[255, 255, 255, 255]` or already pre-evaluated to exact bytes).
#[inline(always)]
fn fill_solid_span(span: &mut [u32], sr: u32, sg: u32, sb: u32, sa: u32) {
    if sa == 255 {
        span.fill((sr << 16) | (sg << 8) | sb);
    } else if sr <= sa && sg <= sa && sb <= sa {
        let s_rb = (sr << 16) | sb;
        let s_g = sg << 8;
        let inv_a = 255 - sa;
        for p in span {
            *p = blend_over_solid_swar(*p, s_rb, s_g, inv_a);
        }
    } else {
        let inv_a = 255 - sa;
        for p in span {
            *p = blend_over_solid_sat(*p, sr, sg, sb, inv_a);
        }
    }
}

/// A texture egui uploaded: premultiplied RGBA texels.
pub struct Texture {
    pub width: usize,
    pub height: usize,
    pub texels: Vec<[u8; 4]>,
    pub linear: bool,
}

impl Texture {
    #[inline]
    fn is_valid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self
                .width
                .checked_mul(self.height)
                .is_some_and(|n| self.texels.len() >= n)
    }

    #[inline(always)]
    fn texel(&self, x: i32, y: i32) -> [u8; 4] {
        let x = x.clamp(0, self.width as i32 - 1) as usize;
        let y = y.clamp(0, self.height as i32 - 1) as usize;
        self.texels[y * self.width + x]
    }

    /// The texture at `u`, `v` (0..1), as premultiplied RGBA in 0..255.
    #[inline]
    fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        if !self.is_valid() || !u.is_finite() || !v.is_finite() {
            return [0.0; 4];
        }
        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        if !self.linear {
            let t = self.texel((fx + 0.5).floor() as i32, (fy + 0.5).floor() as i32);
            return [t[0] as f32, t[1] as f32, t[2] as f32, t[3] as f32];
        }
        let x0 = fx.floor();
        let y0 = fy.floor();
        let (ax, ay) = (fx - x0, fy - y0);
        let (x0, y0) = (x0 as i32, y0 as i32);
        let max_x = self.width as i32 - 1;
        let max_y = self.height as i32 - 1;
        let ix0 = x0.clamp(0, max_x) as usize;
        let ix1 = x0.saturating_add(1).clamp(0, max_x) as usize;
        let iy0 = y0.clamp(0, max_y) as usize * self.width;
        let iy1 = y0.saturating_add(1).clamp(0, max_y) as usize * self.width;
        let t00 = self.texels[iy0 + ix0];
        let t10 = self.texels[iy0 + ix1];
        let t01 = self.texels[iy1 + ix0];
        let t11 = self.texels[iy1 + ix1];
        let w00 = u32::from_ne_bytes(t00);
        let w10 = u32::from_ne_bytes(t10);
        let w01 = u32::from_ne_bytes(t01);
        let w11 = u32::from_ne_bytes(t11);
        if (w00 | w10 | w01 | w11) == 0 {
            return [0.0; 4];
        }
        if w00 == w10 && w00 == w01 && w00 == w11 {
            return [t00[0] as f32, t00[1] as f32, t00[2] as f32, t00[3] as f32];
        }
        let mut out = [0.0; 4];
        for i in 0..4 {
            let top = t00[i] as f32 + (t10[i] as f32 - t00[i] as f32) * ax;
            let bottom = t01[i] as f32 + (t11[i] as f32 - t01[i] as f32) * ax;
            out[i] = top + (bottom - top) * ay;
        }
        out
    }
}

/// Every texture egui has uploaded and not yet freed.
#[derive(Default)]
pub struct Textures {
    /// Inline fast slot for `TextureId::Managed(0)` (egui's font atlas) to avoid
    /// SipHash lookups on the 99% common case.
    managed0: Option<Texture>,
    map: HashMap<TextureId, Texture>,
}

impl Textures {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn get(&self, id: TextureId) -> Option<&Texture> {
        if id == TextureId::Managed(0) {
            self.managed0.as_ref().or_else(|| self.map.get(&id))
        } else {
            self.map.get(&id)
        }
    }

    #[inline]
    fn get_mut(&mut self, id: TextureId) -> Option<&mut Texture> {
        if id == TextureId::Managed(0) {
            if self.managed0.is_some() {
                return self.managed0.as_mut();
            }
            self.map.get_mut(&id)
        } else {
            self.map.get_mut(&id)
        }
    }

    /// New and changed textures, before painting a frame.
    pub fn set(&mut self, delta: &TexturesDelta) {
        for (id, deltas) in &delta.set {
            for d in deltas {
                self.apply(*id, d);
            }
        }
    }

    /// Textures egui no longer needs, after painting the frame. The delta is used up.
    pub fn free(&mut self, delta: &mut TexturesDelta) {
        for id in &delta.free {
            if *id == TextureId::Managed(0) {
                self.managed0 = None;
            }
            self.map.remove(id);
        }
        delta.clear();
    }

    fn apply(&mut self, id: TextureId, delta: &ImageDelta) {
        let egui::ImageData::Color(image) = &delta.image;
        let [w, h] = image.size;
        let linear = delta.options.magnification == TextureFilter::Linear;
        match delta.pos {
            None => {
                let n = w.saturating_mul(h).min(image.pixels.len());
                if let Some(t) = self.get_mut(id) {
                    t.width = w;
                    t.height = h;
                    t.linear = linear;
                    t.texels.clear();
                    t.texels.reserve(n);
                    t.texels.extend(image.pixels[..n].iter().map(|c: &Color32| c.to_array()));
                } else {
                    let mut texels = Vec::with_capacity(n);
                    texels.extend(image.pixels[..n].iter().map(|c: &Color32| c.to_array()));
                    let tex = Texture { width: w, height: h, texels, linear };
                    if id == TextureId::Managed(0) {
                        self.managed0 = Some(tex);
                    } else {
                        self.map.insert(id, tex);
                    }
                }
            }
            Some([px, py]) => {
                if w == 0 || h == 0 {
                    return;
                }
                let Some(t) = self.get_mut(id) else { return };
                if px >= t.width || py >= t.height || t.width == 0 || t.height == 0 {
                    return;
                }
                let copy_w = w.min(t.width - px);
                let copy_h = h.min(t.height - py);
                for row in 0..copy_h {
                    let src_start = row * w;
                    let src_end = src_start + copy_w;
                    let dst_start = (py + row) * t.width + px;
                    let dst_end = dst_start + copy_w;
                    if src_end > image.pixels.len() || dst_end > t.texels.len() {
                        break;
                    }
                    for (dst, src) in t.texels[dst_start..dst_end]
                        .iter_mut()
                        .zip(&image.pixels[src_start..src_end])
                    {
                        *dst = src.to_array();
                    }
                }
            }
        }
    }
}

/// A window's pixel buffer: `width` by `height` visible pixels, `stride` words a row.
pub struct Target<'a> {
    pub pixels: &'a mut [u32],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

impl Target<'_> {
    #[inline]
    fn effective_dims(&self) -> (usize, usize) {
        if self.width == 0 || self.height == 0 || self.stride == 0 || self.pixels.is_empty() {
            return (0, 0);
        }
        let eff_w = self.width.min(self.stride).min(self.pixels.len());
        let max_rows = if self.pixels.len() >= eff_w {
            1 + (self.pixels.len() - eff_w) / self.stride
        } else {
            0
        };
        (eff_w, self.height.min(max_rows))
    }

    pub fn clear(&mut self, color: Color32) {
        let (eff_w, eff_h) = self.effective_dims();
        if eff_w == 0 || eff_h == 0 {
            return;
        }
        let word = word(color);
        if eff_w == self.stride {
            let total = eff_h * eff_w;
            self.pixels[..total].fill(word);
        } else {
            for y in 0..eff_h {
                let start = y * self.stride;
                self.pixels[start..start + eff_w].fill(word);
            }
        }
    }
}

#[inline(always)]
fn word(c: Color32) -> u32 {
    (c.r() as u32) << 16 | (c.g() as u32) << 8 | c.b() as u32
}

/// Counts for one painted frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub meshes: usize,
    pub triangles: usize,
    pub pixels: usize,
}

/// Computes a safe integer clip rectangle in `[0..eff_w] x [0..eff_h]`, rejecting
/// `NaN` or inverted bounds (while allowing `Rect::EVERYTHING`'s `±inf` bounds).
#[inline]
fn compute_clip(rect: egui::Rect, ppp: f32, eff_w: usize, eff_h: usize) -> Option<Clip> {
    let min_x = rect.min.x;
    let min_y = rect.min.y;
    let max_x = rect.max.x;
    let max_y = rect.max.y;
    if min_x.is_nan() || min_y.is_nan() || max_x.is_nan() || max_y.is_nan() {
        return None;
    }
    if !(min_x < max_x && min_y < max_y) {
        return None;
    }
    let w_f = eff_w as f32;
    let h_f = eff_h as f32;
    let x0_f = (min_x * ppp).round().clamp(0.0, w_f);
    let y0_f = (min_y * ppp).round().clamp(0.0, h_f);
    let x1_f = (max_x * ppp).round().clamp(0.0, w_f);
    let y1_f = (max_y * ppp).round().clamp(0.0, h_f);
    let clip = Clip {
        x0: x0_f as i32,
        y0: y0_f as i32,
        x1: x1_f as i32,
        y1: y1_f as i32,
    };
    if clip.x0 >= clip.x1 || clip.y0 >= clip.y1 {
        return None;
    }
    Some(clip)
}

/// Paints egui's tessellated primitives, at `ppp` pixels per point, in order.
pub fn paint(target: &mut Target, primitives: &[ClippedPrimitive], textures: &Textures, ppp: f32) -> Stats {
    let mut stats = Stats::default();
    if !ppp.is_finite() || ppp <= 0.0 {
        return stats;
    }
    let (eff_w, eff_h) = target.effective_dims();
    if eff_w == 0 || eff_h == 0 {
        return stats;
    }

    let mut last_tex: Option<(TextureId, &Texture)> = None;
    for p in primitives {
        let Primitive::Mesh(mesh) = &p.primitive else { continue };
        let texture = match last_tex {
            Some((id, t)) if id == mesh.texture_id => t,
            _ => {
                let Some(t) = textures.get(mesh.texture_id) else { continue };
                last_tex = Some((mesh.texture_id, t));
                t
            }
        };
        if !texture.is_valid() {
            continue;
        }
        let Some(clip) = compute_clip(p.clip_rect, ppp, eff_w, eff_h) else { continue };
        stats.meshes += 1;

        let verts = &mesh.vertices;
        let vlen = verts.len();
        let indices = &mesh.indices;
        let ilen = indices.len();
        let mut idx = 0usize;
        while idx + 2 < ilen {
            if idx + 5 < ilen {
                let i0 = indices[idx] as usize;
                let i1 = indices[idx + 1] as usize;
                let i2 = indices[idx + 2] as usize;
                let i3 = indices[idx + 3] as usize;
                let i4 = indices[idx + 4] as usize;
                let i5 = indices[idx + 5] as usize;
                // Match both epaint's native quad layout [TL, TR, BL, BL, TR, BR]
                // and classic [TL, TR, BR, TL, BR, BL].
                let quad_verts = if i2 == i3 && i1 == i4 && i0 < vlen && i1 < vlen && i2 < vlen && i5 < vlen {
                    Some([&verts[i0], &verts[i1], &verts[i5], &verts[i2]])
                } else if i0 == i3 && i2 == i4 && i0 < vlen && i1 < vlen && i2 < vlen && i5 < vlen {
                    Some([&verts[i0], &verts[i1], &verts[i2], &verts[i5]])
                } else {
                    None
                };
                if let Some(qv) = quad_verts {
                    if let Some(touched) = try_axis_aligned_quad(target, &clip, texture, ppp, qv) {
                        stats.pixels += touched;
                        stats.triangles += 2;
                        idx += 6;
                        continue;
                    }
                }
            }
            let i0 = indices[idx] as usize;
            let i1 = indices[idx + 1] as usize;
            let i2 = indices[idx + 2] as usize;
            if i0 < vlen && i1 < vlen && i2 < vlen {
                stats.pixels += triangle(target, &clip, texture, ppp, [&verts[i0], &verts[i1], &verts[i2]]);
            }
            stats.triangles += 1;
            idx += 3;
        }
    }
    stats
}

#[derive(Clone, Copy)]
struct Clip {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

#[inline(always)]
fn rgba(c: Color32) -> [f32; 4] {
    [c.r() as f32, c.g() as f32, c.b() as f32, c.a() as f32]
}

/// Fast path for axis-aligned uniform-colour quads (`v0=TL, v1=TR, v2=BR, v3=BL`),
/// which represent almost all egui panels, buttons, borders, glyphs, and images.
/// Returns `Some(touched_pixels)` if handled, or `None` to fall back to triangle raster.
#[inline]
fn try_axis_aligned_quad(
    target: &mut Target,
    clip: &Clip,
    texture: &Texture,
    ppp: f32,
    v: [&Vertex; 4],
) -> Option<usize> {
    let color = v[0].color;
    if v[1].color != color || v[2].color != color || v[3].color != color {
        return None;
    }
    let p0 = v[0].pos * ppp;
    let p1 = v[1].pos * ppp;
    let p2 = v[2].pos * ppp;
    let p3 = v[3].pos * ppp;
    if !(p0.x.is_finite()
        && p0.y.is_finite()
        && p1.x.is_finite()
        && p1.y.is_finite()
        && p2.x.is_finite()
        && p2.y.is_finite()
        && p3.x.is_finite()
        && p3.y.is_finite())
    {
        return Some(0);
    }
    if !(p0.y == p1.y && p1.x == p2.x && p2.y == p3.y && p3.x == p0.x && p0.x < p1.x && p0.y < p2.y) {
        return None;
    }

    let (rx0, ry0, rx1, ry1) = (p0.x, p0.y, p1.x, p2.y);
    let w_px = rx1 - rx0;
    let h_px = ry1 - ry0;
    let area = w_px * h_px;
    if !(area.is_finite() && area >= 1e-6) {
        return Some(0);
    }

    // Exact pixel coverage matching the two-triangle top-left rule:
    // Left edge (da): h_px * (px - rx0) >= 1e-5
    // Right edge (bc): px <= rx1
    // Top edge (ab): py >= ry0
    // Bottom edge (cd): w_px * (ry1 - py) >= 1e-5
    let mut x0 = (rx0.floor() as i32).max(clip.x0);
    let mut x1 = (rx1.ceil() as i32).min(clip.x1);
    let mut y0 = (ry0.floor() as i32).max(clip.y0);
    let mut y1 = (ry1.ceil() as i32).min(clip.y1);
    while x0 < x1 && h_px * ((x0 as f32 + 0.5) - rx0) < 1e-5 {
        x0 += 1;
    }
    while x0 < x1 && (x1 as f32 - 0.5) > rx1 {
        x1 -= 1;
    }
    while y0 < y1 && (y0 as f32 + 0.5) < ry0 {
        y0 += 1;
    }
    while y0 < y1 && w_px * (ry1 - (y1 as f32 - 0.5)) < 1e-5 {
        y1 -= 1;
    }
    if x0 >= x1 || y0 >= y1 {
        return Some(0);
    }

    let (cr, cg, cb, ca) = (color.r() as u32, color.g() as u32, color.b() as u32, color.a() as u32);
    if (cr | cg | cb | ca) == 0 {
        return Some(0);
    }

    let uv0 = v[0].uv;
    let uv1 = v[1].uv;
    let uv2 = v[2].uv;
    let uv3 = v[3].uv;
    if !(uv0.x.is_finite()
        && uv0.y.is_finite()
        && uv1.x.is_finite()
        && uv1.y.is_finite()
        && uv2.x.is_finite()
        && uv2.y.is_finite()
        && uv3.x.is_finite()
        && uv3.y.is_finite())
    {
        return Some(0);
    }

    // Subcase 1: Solid-colour quad (all four corners share one UV, e.g. WHITE_UV).
    if uv0.x == uv1.x
        && uv0.y == uv1.y
        && uv1.x == uv2.x
        && uv1.y == uv2.y
        && uv2.x == uv3.x
        && uv2.y == uv3.y
    {
        let t = texture.sample(uv0.x, uv0.y);
        let span_w = (x1 - x0) as usize;
        let span_h = (y1 - y0) as usize;
        let stride = target.stride;
        let x0u = x0 as usize;
        if t[0] == 255.0 && t[1] == 255.0 && t[2] == 255.0 && t[3] == 255.0 {
            for y in y0 as usize..y1 as usize {
                let row = y * stride + x0u;
                fill_solid_span(&mut target.pixels[row..row + span_w], cr, cg, cb, ca);
            }
            return Some(span_w * span_h);
        }
        let src = [
            cr as f32 * t[0] * INV_255,
            cg as f32 * t[1] * INV_255,
            cb as f32 * t[2] * INV_255,
            ca as f32 * t[3] * INV_255,
        ];
        if src[3] <= 0.0 && src[0] <= 0.0 && src[1] <= 0.0 && src[2] <= 0.0 {
            return Some(0);
        }
        for y in y0 as usize..y1 as usize {
            let row = y * stride + x0u;
            for p in &mut target.pixels[row..row + span_w] {
                *p = blend_over_f32(*p, src[0], src[1], src[2], src[3]);
            }
        }
        return Some(span_w * span_h);
    }

    // Subcase 2: Axis-aligned textured quad (glyphs, icons, images).
    if !(uv0.y == uv1.y && uv2.y == uv3.y && uv0.x == uv3.x && uv1.x == uv2.x) {
        return None;
    }

    let u0 = uv0.x;
    let u1 = uv1.x;
    let v0_uv = uv0.y;
    let v1_uv = uv2.y;
    let tex_w = texture.width as f32;
    let tex_h = texture.height as f32;
    let du_dx = (u1 - u0) * tex_w / w_px;
    let dv_dy = (v1_uv - v0_uv) * tex_h / h_px;
    let fx_tex0 = (u0 + ((x0 as f32 + 0.5) - rx0) * (u1 - u0) / w_px) * tex_w;
    let fy_tex0 = (v0_uv + ((y0 as f32 + 0.5) - ry0) * (v1_uv - v0_uv) / h_px) * tex_h;
    let fx0 = fx_tex0 - 0.5;
    let fy0 = fy_tex0 - 0.5;

    let span_w = (x1 - x0) as usize;
    let span_h = (y1 - y0) as usize;
    let stride = target.stride;
    let x0u = x0 as usize;
    let tw = texture.width;
    let max_x = tw as i32 - 1;
    let max_y = texture.height as i32 - 1;
    let c_rb = (cr << 16) | cb;
    let c_word = (cr << 16) | (cg << 8) | cb;

    // 2a: 1:1 texel-aligned quad (native-scale glyphs and pixel-aligned images).
    let aligned_1to1 = (du_dx - 1.0).abs() * (span_w as f32) < 1e-4
        && (dv_dy - 1.0).abs() * (span_h as f32) < 1e-4
        && (fx0 - fx0.round()).abs() < 1e-4
        && (fy0 - fy0.round()).abs() < 1e-4;
    if aligned_1to1 {
        let tx_start = fx0.round() as i32;
        let ty_start = fy0.round() as i32;
        let mut touched = 0usize;
        let interior_x = tx_start >= 0 && (tx_start as usize).saturating_add(span_w) <= tw;
        for dy in 0..span_h {
            let ty = ty_start.saturating_add(dy as i32).clamp(0, max_y) as usize;
            let tex_row = &texture.texels[ty * tw..ty * tw + tw];
            let dst_start = (y0 as usize + dy) * stride + x0u;
            let dst_row = &mut target.pixels[dst_start..dst_start + span_w];
            if interior_x {
                let tx0 = tx_start as usize;
                let src_row = &tex_row[tx0..tx0 + span_w];
                if ca == 255 {
                    for (dst_px, &t) in dst_row.iter_mut().zip(src_row) {
                        if u32::from_ne_bytes(t) == 0 {
                            continue;
                        }
                        *dst_px = blend_texel_opaque_color(*dst_px, cr, cg, cb, c_rb, c_word, t);
                        touched += 1;
                    }
                } else {
                    for (dst_px, &t) in dst_row.iter_mut().zip(src_row) {
                        if u32::from_ne_bytes(t) == 0 {
                            continue;
                        }
                        *dst_px = blend_texel_translucent_color(*dst_px, cr, cg, cb, ca, t);
                        touched += 1;
                    }
                }
            } else if ca == 255 {
                for (dx, dst_px) in dst_row.iter_mut().enumerate() {
                    let tx = tx_start.saturating_add(dx as i32).clamp(0, max_x) as usize;
                    let t = tex_row[tx];
                    if u32::from_ne_bytes(t) == 0 {
                        continue;
                    }
                    *dst_px = blend_texel_opaque_color(*dst_px, cr, cg, cb, c_rb, c_word, t);
                    touched += 1;
                }
            } else {
                for (dx, dst_px) in dst_row.iter_mut().enumerate() {
                    let tx = tx_start.saturating_add(dx as i32).clamp(0, max_x) as usize;
                    let t = tex_row[tx];
                    if u32::from_ne_bytes(t) == 0 {
                        continue;
                    }
                    *dst_px = blend_texel_translucent_color(*dst_px, cr, cg, cb, ca, t);
                    touched += 1;
                }
            }
        }
        return Some(touched);
    }

    // 2b: Nearest-neighbour scaled quad.
    if !texture.linear {
        let mut touched = 0usize;
        for dy in 0..span_h {
            let ty = ((fy_tex0 + dv_dy * dy as f32).floor() as i32).clamp(0, max_y) as usize;
            let tex_row = &texture.texels[ty * tw..ty * tw + tw];
            let dst_start = (y0 as usize + dy) * stride + x0u;
            let dst_row = &mut target.pixels[dst_start..dst_start + span_w];
            if ca == 255 {
                for (dx, dst_px) in dst_row.iter_mut().enumerate() {
                    let tx = ((fx_tex0 + du_dx * dx as f32).floor() as i32).clamp(0, max_x) as usize;
                    let t = tex_row[tx];
                    if u32::from_ne_bytes(t) == 0 {
                        continue;
                    }
                    *dst_px = blend_texel_opaque_color(*dst_px, cr, cg, cb, c_rb, c_word, t);
                    touched += 1;
                }
            } else {
                for (dx, dst_px) in dst_row.iter_mut().enumerate() {
                    let tx = ((fx_tex0 + du_dx * dx as f32).floor() as i32).clamp(0, max_x) as usize;
                    let t = tex_row[tx];
                    if u32::from_ne_bytes(t) == 0 {
                        continue;
                    }
                    *dst_px = blend_texel_translucent_color(*dst_px, cr, cg, cb, ca, t);
                    touched += 1;
                }
            }
        }
        return Some(touched);
    }

    // 2c: Separable bilinear scaled / subpixel-shifted quad.
    let (crf, cgf, cbf, caf) = (
        cr as f32 * INV_255,
        cg as f32 * INV_255,
        cb as f32 * INV_255,
        ca as f32 * INV_255,
    );
    let mut touched = 0usize;
    for dy in 0..span_h {
        let fy = fy0 + dv_dy * dy as f32;
        let y0_f = fy.floor();
        let ay = fy - y0_f;
        let y0_i = y0_f as i32;
        let iy0 = y0_i.clamp(0, max_y) as usize * tw;
        let iy1 = y0_i.saturating_add(1).clamp(0, max_y) as usize * tw;
        let row0 = &texture.texels[iy0..iy0 + tw];
        let row1 = &texture.texels[iy1..iy1 + tw];
        let dst_start = (y0 as usize + dy) * stride + x0u;
        let dst_row = &mut target.pixels[dst_start..dst_start + span_w];
        for (dx, dst_px) in dst_row.iter_mut().enumerate() {
            let fx = fx0 + du_dx * dx as f32;
            let x0_f = fx.floor();
            let ax = fx - x0_f;
            let x0_i = x0_f as i32;
            let ix0 = x0_i.clamp(0, max_x) as usize;
            let ix1 = x0_i.saturating_add(1).clamp(0, max_x) as usize;
            let t00 = row0[ix0];
            let t10 = row0[ix1];
            let t01 = row1[ix0];
            let t11 = row1[ix1];
            let w00 = u32::from_ne_bytes(t00);
            let w10 = u32::from_ne_bytes(t10);
            let w01 = u32::from_ne_bytes(t01);
            let w11 = u32::from_ne_bytes(t11);
            if (w00 | w10 | w01 | w11) == 0 {
                continue;
            }
            if w00 == w10 && w00 == w01 && w00 == w11 {
                *dst_px = if ca == 255 {
                    blend_texel_opaque_color(*dst_px, cr, cg, cb, c_rb, c_word, t00)
                } else {
                    blend_texel_translucent_color(*dst_px, cr, cg, cb, ca, t00)
                };
                touched += 1;
                continue;
            }
            let bilerp = |i: usize| -> f32 {
                let top = t00[i] as f32 + (t10[i] as f32 - t00[i] as f32) * ax;
                let bot = t01[i] as f32 + (t11[i] as f32 - t01[i] as f32) * ax;
                top + (bot - top) * ay
            };
            let sr = crf * bilerp(0);
            let sg = cgf * bilerp(1);
            let sb = cbf * bilerp(2);
            let sa = caf * bilerp(3);
            if sa <= 0.0 && sr <= 0.0 && sg <= 0.0 && sb <= 0.0 {
                continue;
            }
            *dst_px = blend_over_f32(*dst_px, sr, sg, sb, sa);
            touched += 1;
        }
    }
    Some(touched)
}

/// Computes the exact covered horizontal pixel span `[sx0, sx1)` on scanline `py`
/// inside the triangle bounded by `edges` and `bias` within `[x0, x1)`.
#[inline(always)]
fn scanline_span(
    edges: [(f32, f32, f32); 3],
    bias: [f32; 3],
    x0: i32,
    x1: i32,
    py: f32,
) -> (i32, i32) {
    let mut sx0 = x0;
    let mut sx1 = x1;
    let px0 = x0 as f32 + 0.5;
    let max_span = (x1 - x0) as f32;
    for i in 0..3 {
        let ea = -edges[i].0;
        let val = -(edges[i].0 * px0 + edges[i].1 * py - edges[i].2) + bias[i];
        if ea > 0.0 {
            if val < 0.0 {
                let d = (-val / ea).floor();
                if d >= max_span {
                    return (0, 0);
                }
                if d > 0.0 {
                    sx0 = sx0.max(x0 + d as i32);
                }
            }
        } else if ea < 0.0 {
            if val < 0.0 {
                return (0, 0);
            }
            let d = (-val / ea).ceil() + 1.0;
            if d < max_span {
                sx1 = sx1.min(x0 + d.max(0.0) as i32);
            }
        } else if val < 0.0 {
            return (0, 0);
        }
        if sx0 >= sx1 {
            return (0, 0);
        }
    }
    // Exact boundary refinement using the identical edge expression.
    let inside = |x: i32| -> bool {
        let px = x as f32 + 0.5;
        let w0 = edges[0].0 * px + edges[0].1 * py - edges[0].2;
        let w1 = edges[1].0 * px + edges[1].1 * py - edges[1].2;
        let w2 = edges[2].0 * px + edges[2].1 * py - edges[2].2;
        -w0 + bias[0] >= 0.0 && -w1 + bias[1] >= 0.0 && -w2 + bias[2] >= 0.0
    };
    while sx0 < sx1 && !inside(sx0) {
        sx0 += 1;
    }
    while sx0 < sx1 && !inside(sx1 - 1) {
        sx1 -= 1;
    }
    (sx0, sx1)
}

/// Rasterizes one triangle; returns how many pixels it touched.
fn triangle(target: &mut Target, clip: &Clip, texture: &Texture, ppp: f32, v: [&Vertex; 3]) -> usize {
    let p = [v[0].pos * ppp, v[1].pos * ppp, v[2].pos * ppp];
    if !(p[0].x.is_finite()
        && p[0].y.is_finite()
        && p[1].x.is_finite()
        && p[1].y.is_finite()
        && p[2].x.is_finite()
        && p[2].y.is_finite())
    {
        return 0;
    }
    let mut area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x);
    if !(area.is_finite() && area.abs() >= 1e-6) {
        return 0;
    }
    // Wind every triangle the same way so the edge functions are positive inside.
    let order = if area < 0.0 {
        area = -area;
        [0, 2, 1]
    } else {
        [0, 1, 2]
    };
    let (a, b, c) = (p[order[0]], p[order[1]], p[order[2]]);
    let (va, vb, vc) = (v[order[0]], v[order[1]], v[order[2]]);

    let x0 = (a.x.min(b.x).min(c.x).floor() as i32).max(clip.x0);
    let x1 = (a.x.max(b.x).max(c.x).ceil() as i32).min(clip.x1);
    let y0 = (a.y.min(b.y).min(c.y).floor() as i32).max(clip.y0);
    let y1 = (a.y.max(b.y).max(c.y).ceil() as i32).min(clip.y1);
    if x0 >= x1 || y0 >= y1 {
        return 0;
    }

    // Edge i is opposite vertex i: w0 weights a, w1 weights b, w2 weights c.
    let edge = |p: egui::Pos2, q: egui::Pos2| (q.y - p.y, p.x - q.x, p.x * q.y - p.y * q.x);
    let edges = [edge(b, c), edge(c, a), edge(a, b)];
    // Top-left rule: a pixel exactly on an edge belongs to this triangle only if the
    // edge is a top edge or a left edge.
    let top_left = |(dy, dx, _): (f32, f32, f32)| (dy == 0.0 && dx < 0.0) || dy > 0.0;
    let bias: [f32; 3] = core::array::from_fn(|i| if top_left(edges[i]) { 0.0 } else { -1e-5 });

    if !(va.uv.x.is_finite()
        && va.uv.y.is_finite()
        && vb.uv.x.is_finite()
        && vb.uv.y.is_finite()
        && vc.uv.x.is_finite()
        && vc.uv.y.is_finite())
    {
        return 0;
    }

    let flat_uv = va.uv.x == vb.uv.x && va.uv.y == vb.uv.y && vb.uv.x == vc.uv.x && vb.uv.y == vc.uv.y;
    let flat_color = va.color == vb.color && vb.color == vc.color;
    let stride = target.stride;

    // Fast path 1: Flat colour + flat UV (solid interior fan triangles of rounded rects & circles).
    if flat_uv && flat_color {
        let t = texture.sample(va.uv.x, va.uv.y);
        let (cr, cg, cb, ca) = (va.color.r() as u32, va.color.g() as u32, va.color.b() as u32, va.color.a() as u32);
        if (cr | cg | cb | ca) == 0 {
            return 0;
        }
        let white_tex = t[0] == 255.0 && t[1] == 255.0 && t[2] == 255.0 && t[3] == 255.0;
        let src = [
            cr as f32 * t[0] * INV_255,
            cg as f32 * t[1] * INV_255,
            cb as f32 * t[2] * INV_255,
            ca as f32 * t[3] * INV_255,
        ];
        if !white_tex && src[3] <= 0.0 && src[0] <= 0.0 && src[1] <= 0.0 && src[2] <= 0.0 {
            return 0;
        }
        let mut touched = 0usize;
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            let (sx0, sx1) = scanline_span(edges, bias, x0, x1, py);
            if sx0 >= sx1 {
                continue;
            }
            let row = y as usize * stride;
            let span = &mut target.pixels[row + sx0 as usize..row + sx1 as usize];
            if white_tex {
                fill_solid_span(span, cr, cg, cb, ca);
            } else {
                for p in span {
                    *p = blend_over_f32(*p, src[0], src[1], src[2], src[3]);
                }
            }
            touched += (sx1 - sx0) as usize;
        }
        return touched;
    }

    let inv = 1.0 / area;
    let dl0_dx = -edges[0].0 * inv;
    let dl1_dx = -edges[1].0 * inv;
    let dl2_dx = -edges[2].0 * inv;
    let (ca, cb, cc) = (rgba(va.color), rgba(vb.color), rgba(vc.color));

    // Fast path 2: Flat UV + varying vertex colour (gradients & AA edge fringes).
    if flat_uv {
        let t = texture.sample(va.uv.x, va.uv.y);
        if t[0] == 0.0 && t[1] == 0.0 && t[2] == 0.0 && t[3] == 0.0 {
            return 0;
        }
        let tf = [t[0] * INV_255, t[1] * INV_255, t[2] * INV_255, t[3] * INV_255];
        let sa_v: [f32; 4] = core::array::from_fn(|i| ca[i] * tf[i]);
        let sb_v: [f32; 4] = core::array::from_fn(|i| cb[i] * tf[i]);
        let sc_v: [f32; 4] = core::array::from_fn(|i| cc[i] * tf[i]);
        let ds_dx: [f32; 4] = core::array::from_fn(|i| sa_v[i] * dl0_dx + sb_v[i] * dl1_dx + sc_v[i] * dl2_dx);

        let mut touched = 0usize;
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            let (sx0, sx1) = scanline_span(edges, bias, x0, x1, py);
            if sx0 >= sx1 {
                continue;
            }
            let px0 = sx0 as f32 + 0.5;
            let l0 = -(edges[0].0 * px0 + edges[0].1 * py - edges[0].2) * inv;
            let l1 = -(edges[1].0 * px0 + edges[1].1 * py - edges[1].2) * inv;
            let l2 = -(edges[2].0 * px0 + edges[2].1 * py - edges[2].2) * inv;
            let s0 = [
                sa_v[0] * l0 + sb_v[0] * l1 + sc_v[0] * l2,
                sa_v[1] * l0 + sb_v[1] * l1 + sc_v[1] * l2,
                sa_v[2] * l0 + sb_v[2] * l1 + sc_v[2] * l2,
                sa_v[3] * l0 + sb_v[3] * l1 + sc_v[3] * l2,
            ];
            let row = y as usize * stride;
            let span = &mut target.pixels[row + sx0 as usize..row + sx1 as usize];
            for (k, dst_px) in span.iter_mut().enumerate() {
                let dx = k as f32;
                let sr = s0[0] + ds_dx[0] * dx;
                let sg = s0[1] + ds_dx[1] * dx;
                let sb = s0[2] + ds_dx[2] * dx;
                let sa = s0[3] + ds_dx[3] * dx;
                if sa <= 0.0 && sr <= 0.0 && sg <= 0.0 && sb <= 0.0 {
                    continue;
                }
                *dst_px = blend_over_f32(*dst_px, sr, sg, sb, sa);
                touched += 1;
            }
        }
        return touched;
    }

    // General path: varying UV (rotated/skewed textured triangles).
    let du_dx = va.uv.x * dl0_dx + vb.uv.x * dl1_dx + vc.uv.x * dl2_dx;
    let dv_dx = va.uv.y * dl0_dx + vb.uv.y * dl1_dx + vc.uv.y * dl2_dx;
    let dc_dx: [f32; 4] = if flat_color {
        [0.0; 4]
    } else {
        core::array::from_fn(|i| ca[i] * dl0_dx + cb[i] * dl1_dx + cc[i] * dl2_dx)
    };
    let flat_cf = [ca[0] * INV_255, ca[1] * INV_255, ca[2] * INV_255, ca[3] * INV_255];

    let mut touched = 0usize;
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let (sx0, sx1) = scanline_span(edges, bias, x0, x1, py);
        if sx0 >= sx1 {
            continue;
        }
        let px0 = sx0 as f32 + 0.5;
        let l0 = -(edges[0].0 * px0 + edges[0].1 * py - edges[0].2) * inv;
        let l1 = -(edges[1].0 * px0 + edges[1].1 * py - edges[1].2) * inv;
        let l2 = -(edges[2].0 * px0 + edges[2].1 * py - edges[2].2) * inv;
        let u0 = va.uv.x * l0 + vb.uv.x * l1 + vc.uv.x * l2;
        let v0 = va.uv.y * l0 + vb.uv.y * l1 + vc.uv.y * l2;
        let c0 = if flat_color {
            ca
        } else {
            [
                ca[0] * l0 + cb[0] * l1 + cc[0] * l2,
                ca[1] * l0 + cb[1] * l1 + cc[1] * l2,
                ca[2] * l0 + cb[2] * l1 + cc[2] * l2,
                ca[3] * l0 + cb[3] * l1 + cc[3] * l2,
            ]
        };
        let row = y as usize * stride;
        let span = &mut target.pixels[row + sx0 as usize..row + sx1 as usize];
        for (k, dst_px) in span.iter_mut().enumerate() {
            let dx = k as f32;
            let t = texture.sample(u0 + du_dx * dx, v0 + dv_dx * dx);
            if t[0] == 0.0 && t[1] == 0.0 && t[2] == 0.0 && t[3] == 0.0 {
                continue;
            }
            let (sr, sg, sb, sa) = if flat_color {
                (flat_cf[0] * t[0], flat_cf[1] * t[1], flat_cf[2] * t[2], flat_cf[3] * t[3])
            } else {
                (
                    (c0[0] + dc_dx[0] * dx) * t[0] * INV_255,
                    (c0[1] + dc_dx[1] * dx) * t[1] * INV_255,
                    (c0[2] + dc_dx[2] * dx) * t[2] * INV_255,
                    (c0[3] + dc_dx[3] * dx) * t[3] * INV_255,
                )
            };
            if sa <= 0.0 && sr <= 0.0 && sg <= 0.0 && sb <= 0.0 {
                continue;
            }
            *dst_px = blend_over_f32(*dst_px, sr, sg, sb, sa);
            touched += 1;
        }
    }
    touched
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::epaint::{Mesh, WHITE_UV};
    use egui::{Pos2, Rect};

    fn white() -> Textures {
        let mut t = Textures::new();
        t.managed0 = Some(Texture { width: 1, height: 1, texels: vec![[255; 4]], linear: false });
        t
    }
    fn quad(rect: Rect, color: Color32) -> ClippedPrimitive {
        let mut mesh = Mesh::default();
        mesh.add_colored_rect(rect, color);
        ClippedPrimitive { clip_rect: Rect::EVERYTHING, primitive: Primitive::Mesh(mesh) }
    }

    #[test]
    fn an_opaque_rectangle_fills_exactly_its_pixels() {
        let mut px = vec![0u32; 16 * 16];
        let mut target = Target { pixels: &mut px, width: 16, height: 16, stride: 16 };
        let stats = paint(&mut target, &[quad(Rect::from_min_max(Pos2::new(2.0, 3.0), Pos2::new(10.0, 7.0)), Color32::RED)], &white(), 1.0);
        // Two triangles share the diagonal; the top-left rule blends no pixel twice.
        assert_eq!(stats.pixels, 8 * 4);
        assert_eq!(px[3 * 16 + 2], 0xFF0000);
        assert_eq!(px[6 * 16 + 9], 0xFF0000);
        assert_eq!(px[7 * 16 + 9], 0);
        assert_eq!(px[3 * 16 + 10], 0);
    }

    #[test]
    fn half_transparent_premultiplied_blends_over() {
        let mut px = vec![0x0000FFu32; 4 * 4];
        let mut target = Target { pixels: &mut px, width: 4, height: 4, stride: 4 };
        let half_red = Color32::from_rgba_premultiplied(128, 0, 0, 128);
        paint(&mut target, &[quad(Rect::from_min_max(Pos2::ZERO, Pos2::new(4.0, 4.0)), half_red)], &white(), 1.0);
        assert_eq!(px[5], 128 << 16 | 127);
    }

    #[test]
    fn clipping_and_scale_apply() {
        let mut px = vec![0u32; 20 * 20];
        let mut target = Target { pixels: &mut px, width: 20, height: 20, stride: 20 };
        let mut p = quad(Rect::from_min_max(Pos2::ZERO, Pos2::new(10.0, 10.0)), Color32::WHITE);
        p.clip_rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(5.0, 5.0));
        let stats = paint(&mut target, &[p], &white(), 2.0);
        assert_eq!(stats.pixels, 10 * 10);
        assert_eq!(px[9 * 20 + 9], 0xFFFFFF);
        assert_eq!(px[10 * 20 + 10], 0);
    }

    #[test]
    fn textures_are_sampled_and_updated_in_part() {
        let mut textures = Textures::new();
        let mut delta = TexturesDelta::default();
        let image = egui::ColorImage::new([2, 2], vec![Color32::RED, Color32::GREEN, Color32::BLUE, Color32::WHITE]);
        delta.set.insert(TextureId::Managed(7), [ImageDelta::full(image, egui::TextureOptions::NEAREST)].into_iter().collect());
        textures.set(&delta);
        textures.free(&mut delta);
        let t = textures.get(TextureId::Managed(7)).unwrap();
        assert_eq!(t.sample(0.25, 0.25), [255.0, 0.0, 0.0, 255.0]);
        assert_eq!(t.sample(0.75, 0.75), [255.0, 255.0, 255.0, 255.0]);
        let mut patch = TexturesDelta::default();
        let one = egui::ColorImage::new([1, 1], vec![Color32::BLACK]);
        patch.set.insert(TextureId::Managed(7), [ImageDelta::partial([1, 1], one, egui::TextureOptions::NEAREST)].into_iter().collect());
        textures.set(&patch);
        textures.free(&mut patch);
        assert_eq!(textures.get(TextureId::Managed(7)).unwrap().sample(0.75, 0.75), [0.0, 0.0, 0.0, 255.0]);
        let _ = WHITE_UV;
    }
}
