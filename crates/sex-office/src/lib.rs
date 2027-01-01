// SPDX-License-Identifier: GPL-3.0-only
//! What the office apps share until they move onto egui (workstream M11): a [`Canvas`]
//! over a window's 0x00RRGGBB pixels and a [`Pen`] that draws text with sex-font,
//! keeping every glyph it has drawn so a redraw of a full grid costs only copies.
//!
//! No heap beyond `alloc`, no floating point, no authority: it runs in std and no_std
//! programs and in host tests alike.
#![no_std]
extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use sex_font::Font;

pub mod chrome;
pub mod cow_arena;
pub mod dialog;
pub mod form;
pub mod preview;

/// The arrow and edit keys a dialog or menu moves with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nav { Left, Right, Up, Down, Home, End, Delete }

/// Which [`Nav`] key `key` is (the grey keys and the numpad's), as `sex_app::nav` reads them.
pub fn nav(key: sex_pdx::app_key::Key) -> Option<Nav> {
    Some(match key.code {
        0x4B | 0x69 => Nav::Left, 0x4D | 0x6A => Nav::Right, 0x48 | 0x67 => Nav::Up, 0x50 | 0x6C => Nav::Down,
        0x47 | 0x66 => Nav::Home, 0x4F | 0x6B => Nav::End, 0x53 => Nav::Delete,
        _ => return None,
    })
}

/// A rectangle of pixels, rows `stride` apart.
pub struct Canvas<'a> {
    pub px: &'a mut [u32],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

impl<'a> Canvas<'a> {
    pub fn new(px: &'a mut [u32], width: usize, height: usize) -> Self {
        let height = height.min(px.len() / width.max(1));
        Canvas { px, stride: width, width, height }
    }
    /// Fills the part of (`x`, `y`, `w`, `h`) inside the canvas.
    pub fn fill(&mut self, x: i32, y: i32, w: i32, h: i32, color: u32) {
        let (x0, y0) = (x.max(0) as usize, y.max(0) as usize);
        let x1 = (x.saturating_add(w).max(0) as usize).min(self.width);
        let y1 = (y.saturating_add(h).max(0) as usize).min(self.height);
        if x0 >= x1 { return; }
        for row in y0..y1 { self.px[row * self.stride + x0..row * self.stride + x1].fill(color); }
    }
    /// A one-pixel outline.
    pub fn frame(&mut self, x: i32, y: i32, w: i32, h: i32, color: u32) {
        self.fill(x, y, w, 1, color);
        self.fill(x, y.saturating_add(h).saturating_sub(1), w, 1, color);
        self.fill(x, y, 1, h, color);
        self.fill(x.saturating_add(w).saturating_sub(1), y, 1, h, color);
    }
    /// Mixes `color` over the part of (`x`, `y`, `w`, `h`) inside the canvas by `alpha`
    /// (0–255): a selection's tint.
    pub fn tint(&mut self, x: i32, y: i32, w: i32, h: i32, color: u32, alpha: u32) {
        let (x0, y0) = (x.max(0) as usize, y.max(0) as usize);
        let x1 = (x.saturating_add(w).max(0) as usize).min(self.width);
        let y1 = (y.saturating_add(h).max(0) as usize).min(self.height);
        if x0 >= x1 || y0 >= y1 { return; }
        let a = alpha.min(255);
        if a == 255 {
            let c = color & 0x00FF_FFFF;
            for row in y0..y1 {
                self.px[row * self.stride + x0..row * self.stride + x1].fill(c);
            }
            return;
        }
        if a == 0 {
            for row in y0..y1 {
                for p in &mut self.px[row * self.stride + x0..row * self.stride + x1] {
                    *p &= 0x00FF_FFFF;
                }
            }
            return;
        }
        let inv = 255 - a;
        let over_rb_a = (color & 0x00FF_00FF) * a + 0x0080_0080;
        let over_g_a = ((color >> 8) & 0xFF) * a + 128;
        for row in y0..y1 {
            let span = &mut self.px[row * self.stride + x0..row * self.stride + x1];
            let mut quads = span.chunks_exact_mut(4);
            for q in &mut quads {
                q[0] = mix_premul_rgb(q[0], over_rb_a, over_g_a, inv);
                q[1] = mix_premul_rgb(q[1], over_rb_a, over_g_a, inv);
                q[2] = mix_premul_rgb(q[2], over_rb_a, over_g_a, inv);
                q[3] = mix_premul_rgb(q[3], over_rb_a, over_g_a, inv);
            }
            for p in quads.into_remainder() {
                *p = mix_premul_rgb(*p, over_rb_a, over_g_a, inv);
            }
        }
    }
    /// Copies a `w`-wide picture to (`x`, `y`), only where it falls inside `clip`
    /// (x, y, w, h) and the canvas.
    pub fn blit(&mut self, x: i32, y: i32, picture: &[u32], w: usize, clip: (i32, i32, i32, i32)) {
        if w == 0 { return; }
        let h = picture.len() / w;
        let left = x.max(clip.0).max(0);
        let right = x.saturating_add(w.min(i32::MAX as usize) as i32).min(clip.0.saturating_add(clip.2)).min(self.width as i32);
        if left >= right { return; }
        let clip_top = i64::from(clip.1.max(0));
        let clip_bot = i64::from(clip.1.saturating_add(clip.3).min(self.height as i32));
        if clip_top >= clip_bot { return; }
        let y64 = i64::from(y);
        let h_i32 = (h as i32).max(0) as i64;
        let py_start = (clip_top - y64).max(0);
        let py_end = (clip_bot - y64).min(h_i32);
        if py_start >= py_end { return; }
        let src_x = (i64::from(left) - i64::from(x)) as usize;
        let n = (right - left) as usize;
        let left_u = left as usize;
        for py in py_start as usize..py_end as usize {
            let sy = (y64 + py as i64) as usize;
            let src = py * w + src_x;
            let dst = sy * self.stride + left_u;
            self.px[dst..dst + n].copy_from_slice(&picture[src..src + n]);
        }
    }
}

#[inline(always)]
pub(crate) fn mix_premul_rgb(under: u32, over_rb_a: u32, over_g_a: u32, inv: u32) -> u32 {
    let rb = over_rb_a + (under & 0x00FF_00FF) * inv;
    let rb = (rb + ((rb >> 8) & 0x00FF_00FF)) & 0xFF00_FF00;
    let g = over_g_a + ((under >> 8) & 0xFF) * inv;
    let g = (g + (g >> 8)) & 0xFF00;
    (rb >> 8) | g
}

#[inline(always)]
pub(crate) fn mix_rgb(under: u32, over_rb: u32, over_g: u32, alpha: u32) -> u32 {
    let inv = 255 - alpha;
    let rb = over_rb * alpha + (under & 0x00FF_00FF) * inv + 0x0080_0080;
    let rb = (rb + ((rb >> 8) & 0x00FF_00FF)) & 0xFF00_FF00;
    let g = over_g * alpha + ((under >> 8) & 0xFF) * inv + 128;
    let g = (g + (g >> 8)) & 0xFF00;
    (rb >> 8) | g
}

/// `over` on `under` by `alpha` out of 255, per channel.
/// Exact division-free SWAR: `((x + 128) + ((x + 128) >> 8)) >> 8 == (x + 127) / 255`
/// for all `x in 0..=65025` (0-LSB bit-exact).
#[inline]
pub fn mix(under: u32, over: u32, alpha: u32) -> u32 {
    let a = alpha.min(255);
    mix_rgb(under, over & 0x00FF_00FF, (over >> 8) & 0xFF, a)
}

/// One glyph's tight-cropped coverage, drawn once at a whole-pixel origin.
struct Glyph { left: i32, top: i32, w: usize, h: usize, advance: i32, cover: Vec<u8> }

/// Where text goes: which font, at which pixel size, with drawn glyphs kept.
pub struct Pen {
    font: Option<Font<'static>>,
    font_ptr: usize,
    font_len: usize,
    /// Pixel size of the em.
    pub size: u32,
    ascent: i32,
    ascii_adv_mask: [u64; 2],
    ascii_adv: [i32; 128],
    ascii_glyphs: Option<Box<[Option<Glyph>]>>,
    extra_adv: BTreeMap<char, i32>,
    glyphs: BTreeMap<char, Glyph>,
    acc: Vec<i32>,
    scratch_cover: Vec<u8>,
}

impl Pen {
    /// Geist Sans at `size` pixels per em.
    pub fn sans(size: u32) -> Self { Self::from_opt(sex_font::resolve_geist(false, sex_font::Weight::Regular, false), size) }
    /// Geist Mono at `size` pixels per em.
    pub fn mono(size: u32) -> Self { Self::from_opt(sex_font::resolve_geist(true, sex_font::Weight::Regular, false), size) }
    /// Geist Sans, or Geist Mono when `mono`, in bold, italic or both
    /// (`sex_font::Style`), at `size` pixels per em.
    pub fn styled(mono: bool, style: sex_font::Style, size: u32) -> Self { Self::from_opt(sex_font::resolve_geist_style(mono, style), size) }
    /// Geist Sans, or Geist Mono when `mono`, in [`sex_font::Weight`] and `italic`.
    pub fn weighted(mono: bool, weight: sex_font::Weight, italic: bool, size: u32) -> Self {
        Self::from_opt(sex_font::resolve_geist(mono, weight, italic), size)
    }
    pub fn new(data: &'static [u8], size: u32) -> Self {
        Self::from_opt(Some(data), size)
    }
    fn from_opt(data: Option<&'static [u8]>, size: u32) -> Self {
        let (font_ptr, font_len) = data.map_or((0, 0), |d| (d.as_ptr() as usize, d.len()));
        let font = data.and_then(Font::new);
        let ascent = font.as_ref().map_or((size as i32 * 4) / 5, |f| (f.ascender(size * 64) + 255) / 256);
        Pen {
            font,
            font_ptr,
            font_len,
            size,
            ascent,
            ascii_adv_mask: [0; 2],
            ascii_adv: [0; 128],
            ascii_glyphs: None,
            extra_adv: BTreeMap::new(),
            glyphs: BTreeMap::new(),
            acc: Vec::new(),
            scratch_cover: Vec::new(),
        }
    }
    #[inline]
    pub(crate) fn font_key(&self) -> (usize, usize, u32) {
        (self.font_ptr, self.font_len, self.size)
    }
    /// The height of a line of text, in pixels.
    pub fn line_height(&self) -> i32 { (self.size as i32 * 5 + 3) / 4 + 1 }

    fn lookup_advance(&self, c: char) -> i32 {
        let size = self.size * 64;
        self.font
            .as_ref()
            .and_then(|f| sex_font::stack::pick(f, c, false))
            .map_or(0, |(f, g, _)| f.advance(g, size))
    }

    #[cold]
    fn cache_ascii_advance(&mut self, b: u8) -> i32 {
        let adv = self.lookup_advance(b as char);
        let idx = b as usize;
        self.ascii_adv[idx] = adv;
        self.ascii_adv_mask[idx >> 6] |= 1u64 << (idx & 63);
        adv
    }

    #[inline]
    pub(crate) fn advance_of(&mut self, c: char) -> i32 {
        let u = c as u32;
        if u < 128 {
            let idx = u as usize;
            if (self.ascii_adv_mask[idx >> 6] >> (idx & 63)) & 1 != 0 {
                return self.ascii_adv[idx];
            }
            return self.cache_ascii_advance(u as u8);
        }
        if let Some(&adv) = self.extra_adv.get(&c) {
            return adv;
        }
        let adv = self.lookup_advance(c);
        self.extra_adv.insert(c, adv);
        adv
    }

    /// Exact 24.8 fixed-point width of `text` (divide by 256 for pixels).
    #[inline]
    pub(crate) fn measure_fp(&mut self, text: &str) -> i64 {
        let mut sum = 0i64;
        if text.is_ascii() {
            for &b in text.as_bytes() {
                let idx = b as usize;
                let adv = if (self.ascii_adv_mask[idx >> 6] >> (idx & 63)) & 1 != 0 {
                    self.ascii_adv[idx]
                } else {
                    self.cache_ascii_advance(b)
                };
                sum += i64::from(adv);
            }
        } else {
            for c in text.chars() {
                sum += i64::from(self.advance_of(c));
            }
        }
        sum
    }

    fn rasterize_glyph(&mut self, c: char) -> Glyph {
        let size = self.size * 64;
        // Characters the face lacks come from the shared stack (`sex_font::stack`).
        let picked = self.font.as_ref().and_then(|f| sex_font::stack::pick(f, c, false));
        let id = picked.map(|p| p.1);
        let advance = picked.map_or(0, |(f, g, _)| f.advance(g, size));
        // A box from one em above the baseline to half an em below, with a margin.
        let s = self.size as usize;
        let (w, h) = (s * 2 + 4, s * 2);
        let (left, top) = (-2, -(self.ascent + 2));
        if let Some(g) = id.filter(|_| !c.is_whitespace()) {
            let total = w * h;
            if self.scratch_cover.len() < total {
                self.scratch_cover.resize(total, 0);
            } else {
                self.scratch_cover[..total].fill(0);
            }
            let scratch_acc = sex_font::raster::scratch_len(w, h);
            if self.acc.len() < scratch_acc {
                self.acc.resize(scratch_acc, 0);
            }
            if let Some(f) = picked.map(|p| p.0).or(self.font.as_ref()) {
                f.draw(g, size, -left * 256, -top * 256, w, h, &mut self.acc, &mut self.scratch_cover[..total]);
            }
            // Crop to tight non-zero bounding box so empty border pixels cost zero memory & zero blend checks.
            let cov = &self.scratch_cover[..total];
            let mut min_x = w;
            let mut max_x = 0usize;
            let mut min_y = h;
            let mut max_y = 0usize;
            for gy in 0..h {
                let row = &cov[gy * w..gy * w + w];
                if let Some(first) = row.iter().position(|&b| b != 0) {
                    let last = row.iter().rposition(|&b| b != 0).unwrap();
                    if gy < min_y { min_y = gy; }
                    max_y = gy;
                    if first < min_x { min_x = first; }
                    if last > max_x { max_x = last; }
                }
            }
            if min_x <= max_x && min_y <= max_y {
                let tw = max_x - min_x + 1;
                let th = max_y - min_y + 1;
                let mut tight = Vec::with_capacity(tw * th);
                for gy in min_y..=max_y {
                    let row_off = gy * w;
                    tight.extend_from_slice(&cov[row_off + min_x..row_off + max_x + 1]);
                }
                return Glyph {
                    left: left + min_x as i32,
                    top: top + min_y as i32,
                    w: tw,
                    h: th,
                    advance,
                    cover: tight,
                };
            }
        }
        Glyph { left, top, w: 0, h: 0, advance, cover: Vec::new() }
    }

    #[inline]
    fn glyph(&mut self, c: char) -> &Glyph {
        let u = c as u32;
        if u < 128 {
            let idx = u as usize;
            if self.ascii_glyphs.is_none() {
                let mut v = Vec::with_capacity(128);
                v.resize_with(128, || None);
                self.ascii_glyphs = Some(v.into_boxed_slice());
            }
            if self.ascii_glyphs.as_ref().unwrap()[idx].is_none() {
                let g = self.rasterize_glyph(c);
                self.ascii_adv[idx] = g.advance;
                self.ascii_adv_mask[idx >> 6] |= 1u64 << (idx & 63);
                self.ascii_glyphs.as_mut().unwrap()[idx] = Some(g);
            }
            return self.ascii_glyphs.as_ref().unwrap()[idx].as_ref().unwrap();
        }
        if !self.glyphs.contains_key(&c) {
            let g = self.rasterize_glyph(c);
            self.extra_adv.insert(c, g.advance);
            self.glyphs.insert(c, g);
        }
        &self.glyphs[&c]
    }

    /// How wide `text` is, in pixels.
    pub fn measure(&mut self, text: &str) -> i32 {
        (self.measure_fp(text) / 256).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }

    /// Draws `text` with its top-left at (`x`, `y`), clipped to `clip` (x, width) when
    /// given. Returns the pen's end x.
    pub fn text(&mut self, canvas: &mut Canvas, x: i32, y: i32, text: &str, color: u32, clip: Option<(i32, i32)>) -> i32 {
        // Pen positions are 24.8 fixed point in i64 so far-off (scrolled or
        // hostile) coordinates cannot overflow; drawing clips to i32 pixels.
        let (cx0, cx1) = clip.map_or((i32::MIN, i32::MAX), |(cx, cw)| (cx, cx.saturating_add(cw)));
        let baseline = y.saturating_add(self.ascent);
        let mut pen = i64::from(x) * 256;
        let px_of = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;

        let c_w = canvas.width;
        let c_h = canvas.height;
        let eff_x0 = cx0.max(0);
        let eff_x1 = cx1.min(c_w.min(i32::MAX as usize) as i32);
        let y_min = i64::from(baseline) - i64::from(self.ascent + 2);
        let y_max = y_min + i64::from(self.size) * 2;
        let visible = c_h > 0 && y_min < c_h as i64 && y_max > 0 && eff_x0 < eff_x1;

        if !visible {
            if text.is_ascii() {
                for &b in text.as_bytes() {
                    let at = px_of(pen / 256);
                    if at >= cx1 { break; }
                    pen += i64::from(self.advance_of(b as char));
                }
            } else {
                for c in text.chars() {
                    let at = px_of(pen / 256);
                    if at >= cx1 { break; }
                    pen += i64::from(self.advance_of(c));
                }
            }
            return px_of(pen / 256);
        }

        let max_glyph_right = i64::from(self.size) * 2 + 2;
        let color_rgb = color & 0x00FF_FFFF;
        let color_rb = color & 0x00FF_00FF;
        let color_g = (color >> 8) & 0xFF;

        if text.is_ascii() {
            for &b in text.as_bytes() {
                let at = px_of(pen / 256);
                if at >= cx1 { break; }
                let c = b as char;
                if i64::from(at) + max_glyph_right <= i64::from(eff_x0) {
                    pen += i64::from(self.advance_of(c));
                    continue;
                }
                let g = self.glyph(c);
                let advance = g.advance;
                if g.w != 0 && g.h != 0 {
                    blit_glyph(canvas, g, at, baseline, eff_x0, eff_x1, color_rgb, color_rb, color_g);
                }
                pen += i64::from(advance);
            }
        } else {
            for c in text.chars() {
                let at = px_of(pen / 256);
                if at >= cx1 { break; }
                if i64::from(at) + max_glyph_right <= i64::from(eff_x0) {
                    pen += i64::from(self.advance_of(c));
                    continue;
                }
                let g = self.glyph(c);
                let advance = g.advance;
                if g.w != 0 && g.h != 0 {
                    blit_glyph(canvas, g, at, baseline, eff_x0, eff_x1, color_rgb, color_rb, color_g);
                }
                pen += i64::from(advance);
            }
        }
        px_of(pen / 256)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn blit_glyph(
    canvas: &mut Canvas,
    g: &Glyph,
    at: i32,
    baseline: i32,
    eff_x0: i32,
    eff_x1: i32,
    color_rgb: u32,
    color_rb: u32,
    color_g: u32,
) {
    let gx_origin = i64::from(at) + i64::from(g.left);
    let gy_origin = i64::from(baseline) + i64::from(g.top);
    let gx0 = (i64::from(eff_x0) - gx_origin).max(0).min(g.w as i64) as usize;
    let gx1 = (i64::from(eff_x1) - gx_origin).max(0).min(g.w as i64) as usize;
    if gx0 >= gx1 { return; }
    let gy0 = (0i64 - gy_origin).max(0).min(g.h as i64) as usize;
    let gy1 = (canvas.height as i64 - gy_origin).max(0).min(g.h as i64) as usize;
    if gy0 >= gy1 { return; }
    let stride = canvas.stride;
    let dst_x = (gx_origin + gx0 as i64) as usize;
    let span_w = gx1 - gx0;
    for gy in gy0..gy1 {
        let sy = (gy_origin + gy as i64) as usize;
        let dst_off = sy * stride + dst_x;
        let cov_off = gy * g.w + gx0;
        let dst_row = &mut canvas.px[dst_off..dst_off + span_w];
        let cov_row = &g.cover[cov_off..cov_off + span_w];
        for (d, &a) in dst_row.iter_mut().zip(cov_row.iter()) {
            if a == 0 {
                continue;
            }
            if a == 255 {
                *d = color_rgb;
            } else {
                *d = mix_rgb(*d, color_rb, color_g, u32::from(a));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Issue #281: far-off coordinates, wide clips and alpha > 255 must not panic.
    #[test]
    fn text_survives_huge_coordinates() {
        let mut px = vec![0u32; 20 * 20];
        let mut canvas = Canvas::new(&mut px, 20, 20);
        let mut pen = Pen::sans(12);
        // The fuzz reproducer: x = 10_000_000, y = 0, "overflow".
        let end = pen.text(&mut canvas, 10_000_000, 0, "overflow", 0xffffff, None);
        assert!(end > 10_000_000);
        pen.text(&mut canvas, i32::MAX, i32::MAX, "overflow", 0xffffff, Some((i32::MAX, i32::MAX)));
        pen.text(&mut canvas, i32::MIN, i32::MIN, "overflow", 0xffffff, Some((i32::MIN, i32::MAX)));
        let long = "W".repeat(200_000);
        assert!(pen.measure(&long) > 0);
        assert_eq!(pen.text(&mut canvas, i32::MAX - 4, 0, &long, 1, None), i32::MAX);
        assert_eq!(mix(0, 0xffffff, u32::MAX), 0xffffff);
        canvas.blit(i32::MAX, i32::MAX, &[1; 4], 2, (i32::MAX, i32::MAX, i32::MAX, i32::MAX));
        assert!(px.iter().all(|p| *p == 0));
    }

    #[test]
    fn text_leaves_ink_inside_its_clip_only() {
        let mut px = vec![0u32; 200 * 40];
        let mut canvas = Canvas::new(&mut px, 200, 40);
        let mut pen = Pen::sans(14);
        let w = pen.measure("Spreadeagle 42");
        assert!(w > 40 && w < 140, "width {w}");
        pen.text(&mut canvas, 10, 10, "Spreadeagle 42", 0xffffff, Some((10, 50)));
        let inked: Vec<usize> = (0..200).filter(|x| (0..40).any(|y| px[y * 200 + x] != 0)).collect();
        assert!(!inked.is_empty());
        assert!(inked.iter().all(|x| (10..60).contains(x)), "{inked:?}");
    }

    #[test]
    fn bold_pen_inks_more_than_regular() {
        let ink = |mut pen: Pen| {
            let mut px = vec![0u32; 200 * 40];
            let mut canvas = Canvas::new(&mut px, 200, 40);
            pen.text(&mut canvas, 4, 8, "Assuit", 0xffffff, None);
            px.iter().map(|p| p & 0xff).sum::<u32>()
        };
        let regular = ink(Pen::sans(16));
        assert!(ink(Pen::styled(false, sex_font::Style::BOLD, 16)) as f32 > regular as f32 * 1.3);
        assert!(ink(Pen::styled(true, sex_font::Style::BOLD_ITALIC, 16)) > 0);
    }

    #[test]
    fn fill_clips_to_the_canvas() {
        let mut px = vec![0u32; 10 * 10];
        let mut canvas = Canvas::new(&mut px, 10, 10);
        canvas.fill(-5, 8, 100, 100, 7);
        assert_eq!(px.iter().filter(|p| **p == 7).count(), 20);
    }

    #[test]
    fn tint_and_blit_stay_inside() {
        let mut px = vec![0u32; 10 * 10];
        let mut canvas = Canvas::new(&mut px, 10, 10);
        canvas.tint(-5, 8, 30, 30, 0x00ffffff, 255);
        canvas.blit(6, -2, &[0x0000ff00; 16], 4, (0, 0, 8, 8));
        assert_eq!(px.iter().filter(|p| **p == 0x00ffffff).count(), 20);
        assert_eq!(px.iter().filter(|p| **p == 0x0000ff00).count(), 4);
        assert_eq!(px[6], 0x0000ff00);
        assert_eq!(px[8], 0);
    }

    #[test]
    fn mix_ends() {
        assert_eq!(mix(0x000000, 0xffffff, 255), 0xffffff);
        assert_eq!(mix(0x123456, 0xffffff, 0), 0x123456);
    }
}
