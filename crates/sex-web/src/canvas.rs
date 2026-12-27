// SPDX-License-Identifier: GPL-3.0-only
//! Canvas 2D for pages: runs the command batches `sex-js` queues for each `<canvas>`
//! (fields split by U+001F, commands by U+001E) on a premultiplied surface with
//! tiny-skia (paths, fills, strokes, gradients) and Geist (text). The browser then
//! shows each surface as a picture named `canvas:<node>`.
mod pixels;
pub use pixels::PageCanvases;

use crate::{measure, text_run, Fonts, Image, Target};
use alloc::string::String;
use alloc::vec::Vec;
use sex_canvas::tiny_skia::{
    self as sk, BlendMode, FillRule, GradientStop, LineCap, LineJoin, LinearGradient, Paint, PathBuilder, PixmapMut, Point,
    RadialGradient, Shader, SpreadMode, Stroke, Transform,
};
use sex_html::layout::{FontKey, Host};

const fn build_recip_alpha() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut a = 1u32;
    while a < 256 {
        lut[a as usize] = ((255u32 << 16) + a - 1) / a;
        a += 1;
    }
    lut
}

/// Exact CEIL fixed-point reciprocal table for unpremultiplying 8-bit channels:
/// `RECIP_ALPHA[0] = 0`, `RECIP_ALPHA[a] = ((255 << 16) + a - 1) / a`.
pub const RECIP_ALPHA: [u32; 256] = build_recip_alpha();

/// Exact division-free rounding division by 255 for all `x <= 65025`:
/// bit-identical to `(x + 127) / 255`.
#[inline]
pub(crate) fn div255_round(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

/// Exact division-free premultiply `(c * a + 127) / 255` across all 65,536 `(c, a)` pairs.
#[inline]
pub fn premul_channel(c: u8, a: u8) -> u8 {
    div255_round(u32::from(c) * u32::from(a)) as u8
}

/// Exact division-free unpremultiply via CEIL [`RECIP_ALPHA`]:
/// bit-identical to `((c * 255 + a / 2) / a).min(255)` across all 65,536 `(c, a)` pairs.
/// Branchless: `RECIP_ALPHA[0] == 0` yields `0`, `RECIP_ALPHA[255] == 65536` yields `c`.
#[inline]
pub fn unpremul_channel(c: u8, a: u8) -> u8 {
    let inv = RECIP_ALPHA[a as usize];
    ((u32::from(c) * inv + 0x8000) >> 16).min(255) as u8
}

/// Unpremultiplies a premultiplied `0xAARRGGBB` pixel into straight alpha using [`RECIP_ALPHA`].
/// Branchless across all `alpha in 0..=255` and `c in 0..=255` (including `c > alpha` clamping).
#[inline]
pub fn unpremul_pixel(p: u32) -> u32 {
    let a = p >> 24;
    let inv = RECIP_ALPHA[a as usize];
    let r = ((((p >> 16) & 0xFF) * inv + 0x8000) >> 16).min(255);
    let g = ((((p >> 8) & 0xFF) * inv + 0x8000) >> 16).min(255);
    let b = (((p & 0xFF) * inv + 0x8000) >> 16).min(255);
    (p & 0xFF00_0000) | (r << 16) | (g << 8) | b
}

/// Unpremultiplies a contiguous span of premultiplied `0xAARRGGBB` pixels into `dst`.
/// Uses 4-pixel fast paths for all-opaque / all-transparent quads and a branchless 4-wide
/// [`RECIP_ALPHA`] loop so LLVM auto-vectorizes channel arithmetic cleanly.
#[inline]
fn unpremul_span(src: &[u32], dst: &mut [u32]) {
    let mut s_chunks = src.chunks_exact(4);
    let mut d_chunks = dst.chunks_exact_mut(4);
    for (s, d) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
        let p0 = s[0];
        let p1 = s[1];
        let p2 = s[2];
        let p3 = s[3];
        if (p0 & p1 & p2 & p3) >= 0xFF00_0000 {
            d[0] = p0;
            d[1] = p1;
            d[2] = p2;
            d[3] = p3;
        } else if (p0 | p1 | p2 | p3) < 0x0100_0000 {
            d[0] = 0;
            d[1] = 0;
            d[2] = 0;
            d[3] = 0;
        } else {
            let ps = [p0, p1, p2, p3];
            let inv = [
                RECIP_ALPHA[(p0 >> 24) as usize],
                RECIP_ALPHA[(p1 >> 24) as usize],
                RECIP_ALPHA[(p2 >> 24) as usize],
                RECIP_ALPHA[(p3 >> 24) as usize],
            ];
            let mut out = [0u32; 4];
            for i in 0..4 {
                let p = ps[i];
                let iv = inv[i];
                let r = ((((p >> 16) & 0xFF) * iv + 0x8000) >> 16).min(255);
                let g = ((((p >> 8) & 0xFF) * iv + 0x8000) >> 16).min(255);
                let b = (((p & 0xFF) * iv + 0x8000) >> 16).min(255);
                out[i] = (p & 0xFF00_0000) | (r << 16) | (g << 8) | b;
            }
            d[0] = out[0];
            d[1] = out[1];
            d[2] = out[2];
            d[3] = out[3];
        }
    }
    for (d, &p) in d_chunks.into_remainder().iter_mut().zip(s_chunks.remainder()) {
        *d = unpremul_pixel(p);
    }
}

/// Stack-formatted `"canvas:<node>"` key for zero-allocation image-table lookups.
pub(crate) struct CanvasKey {
    buf: [u8; 27],
    len: usize,
}

impl CanvasKey {
    #[inline]
    pub(crate) fn new(node: usize) -> Self {
        let mut buf = [0u8; 27];
        buf[..7].copy_from_slice(b"canvas:");
        let mut digits = [0u8; 20];
        let mut n = node;
        let mut i = digits.len();
        if n == 0 {
            i -= 1;
            digits[i] = b'0';
        } else {
            while n > 0 {
                i -= 1;
                digits[i] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        let dlen = digits.len() - i;
        buf[7..7 + dlen].copy_from_slice(&digits[i..]);
        Self { buf, len: 7 + dlen }
    }

    #[inline]
    pub(crate) fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

/// Largest canvas side and area this browser draws.
pub const MAX_SIDE: u32 = 4096;
pub const MAX_PIXELS: u32 = 8 << 20;

#[derive(Clone)]
enum Style {
    Color(u32),
    Linear { p: [f32; 4], stops: Vec<(f32, u32)> },
    Radial { p: [f32; 6], stops: Vec<(f32, u32)> },
}

#[derive(Clone)]
struct State {
    ctm: Transform,
    fill: Style,
    stroke: Style,
    line_width: f32,
    alpha: f32,
    cap: LineCap,
    join: LineJoin,
    font: FontKey,
    align: u8,
    baseline: u8,
    blend: BlendMode,
}

impl State {
    fn new() -> Self {
        Self {
            ctm: Transform::identity(), fill: Style::Color(0xFF00_0000), stroke: Style::Color(0xFF00_0000), line_width: 1.0,
            alpha: 1.0, cap: LineCap::Butt, join: LineJoin::Miter, font: FontKey { size: 10, bold: false, italic: false, mono: false, face: 0 },
            align: 0, baseline: 0, blend: BlendMode::SourceOver,
        }
    }
}

/// One canvas: its pixels (premultiplied 0xAARRGGBB) and drawing state.
pub struct Surface {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
    origin_clean: bool,
    state: State,
    stack: Vec<State>,
    path: PathBuilder,
    /// The current point, in device space.
    at: Option<(f32, f32)>,
    /// The subpath's start, for closePath.
    start: Option<(f32, f32)>,
    /// Pixels changed since the canvas was last shown: x0, y0, x1, y1 (exclusive).
    dirty: Option<[u32; 4]>,
}

/// Parses a CSS `font` shorthand as far as Geist can follow it.
pub fn parse_font(css: &str) -> FontKey {
    let mut key = FontKey { size: 10, bold: false, italic: false, mono: false, face: 0 };
    let lower = css.to_ascii_lowercase();
    for t in lower.split_ascii_whitespace() {
        let t = t.split('/').next().unwrap_or(t);
        if let Some(px) = t.strip_suffix("px") { if let Ok(v) = px.parse::<f32>() { key.size = (v + 0.5) as i32; } }
        else if let Some(pt) = t.strip_suffix("pt") { if let Ok(v) = pt.parse::<f32>() { key.size = (v * 4.0 / 3.0 + 0.5) as i32; } }
        else if let Some(em) = t.strip_suffix("em") { if let Ok(v) = em.parse::<f32>() { key.size = (v * 16.0 + 0.5) as i32; } }
        else if t == "bold" || t == "bolder" || t.parse::<u32>().map_or(false, |w| w >= 600) { key.bold = true; }
        else if t == "italic" || t == "oblique" { key.italic = true; }
    }
    key.mono = lower.contains("mono") || lower.contains("courier") || lower.contains("consolas");
    key.size = key.size.clamp(1, 400);
    key
}

/// `measureText` for sex-js: (CSS font, text) to pixels.
pub fn measure_css(font: &str, text: &str) -> i32 { measure(text, parse_font(font)) }

fn color_of(css: &str) -> Option<u32> { sex_html::style::parse_color(css) }

fn skia_color(c: u32, alpha: f32) -> sk::Color {
    let a = ((c >> 24) as f32 * alpha.clamp(0.0, 1.0) + 0.5) as u8;
    // Red and blue swap: tiny-skia writes R,G,B,A bytes, SexOS words are B,G,R,A in memory.
    sk::Color::from_rgba8(c as u8, (c >> 8) as u8, (c >> 16) as u8, a)
}

fn f(fields: &[&str], i: usize) -> Option<f32> {
    let v: f32 = fields.get(i)?.parse().ok()?;
    v.is_finite().then_some(v)
}

fn rem(v: f32, m: f32) -> f32 { let r = libm::fmodf(v, m); if r < 0.0 { r + m } else { r } }

fn as_bytes(words: &mut [u32]) -> &mut [u8] {
    // SAFETY: u32 has no padding and any byte pattern is a valid u8; the length is exact.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, words.len() * 4) }
}

impl Surface {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width, height, origin_clean: true, pixels: alloc::vec![0; (width * height) as usize], state: State::new(), stack: Vec::new(),
            path: PathBuilder::new(), at: None, start: None, dirty: Some([0, 0, width, height]),
        }
    }

    /// Current pending dirty rectangle `[x0, y0, x1, y1]` (exclusive), if any.
    pub fn dirty_rect(&self) -> Option<[u32; 4]> {
        self.dirty
    }

    /// Notes that pixels in x0..x1, y0..y1 changed.
    fn touch(&mut self, x0: u32, y0: u32, x1: u32, y1: u32) {
        let (x1, y1) = (x1.min(self.width), y1.min(self.height));
        if x0 >= x1 || y0 >= y1 { return; }
        self.dirty = Some(match self.dirty {
            Some([a, b, c, d]) => [a.min(x0), b.min(y0), c.max(x1), d.max(y1)],
            None => [x0, y0, x1, y1],
        });
    }
    fn touch_all(&mut self) { self.dirty = Some([0, 0, self.width, self.height]); }

    /// Marks the clamped device-space float rect dirty; returns `false` if completely off-canvas.
    fn touch_f32(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
        if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
            self.touch_all();
            return true;
        }
        let (wf, hf) = (self.width as f32, self.height as f32);
        if x1 <= 0.0 || y1 <= 0.0 || x0 >= wf || y0 >= hf || x0 >= x1 || y0 >= y1 {
            return false;
        }
        let ix0 = libm::floorf(x0.clamp(0.0, wf)) as u32;
        let iy0 = libm::floorf(y0.clamp(0.0, hf)) as u32;
        let ix1 = libm::ceilf(x1.clamp(0.0, wf)) as u32;
        let iy1 = libm::ceilf(y1.clamp(0.0, hf)) as u32;
        if ix0 >= ix1 || iy0 >= iy1 {
            return false;
        }
        self.touch(ix0, iy0, ix1, iy1);
        true
    }

    /// Marks the conservative bounding box of a device-space `path` expanded by `pad` pixels.
    fn touch_path(&mut self, path: &sk::Path, pad: f32) -> bool {
        let b = path.bounds();
        self.touch_f32(b.left() - pad, b.top() - pad, b.right() + pad, b.bottom() + pad)
    }

    /// Marks the axis-aligned bounding box of `(x0..x1, y0..y1)` transformed by `map`, expanded by `pad`.
    fn touch_mapped_rect(&mut self, map: Transform, x0: f32, y0: f32, x1: f32, y1: f32, pad: f32) -> bool {
        let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
        let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
        let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (cx, cy) in corners {
            let tx = map.sx * cx + map.kx * cy + map.tx;
            let ty = map.ky * cx + map.sy * cy + map.ty;
            if !(tx.is_finite() && ty.is_finite()) {
                self.touch_all();
                return true;
            }
            min_x = min_x.min(tx);
            min_y = min_y.min(ty);
            max_x = max_x.max(tx);
            max_y = max_y.max(ty);
        }
        self.touch_f32(min_x - pad, min_y - pad, max_x + pad, max_y + pad)
    }

    /// Conservative pixel expansion around a device-space path for stroking (caps, miters, AA).
    fn stroke_pad(stroke: &Stroke) -> f32 {
        if !stroke.width.is_finite() {
            return f32::INFINITY;
        }
        let half = (stroke.width * 0.5).max(1.0);
        let join_mul = match stroke.line_join {
            LineJoin::Miter => stroke.miter_limit.max(1.0),
            _ => 1.0,
        };
        let cap_mul = match stroke.line_cap {
            LineCap::Square => 1.5,
            _ => 1.0,
        };
        half * join_mul.max(cap_mul) + 2.0
    }

    fn map(&self, x: f32, y: f32) -> (f32, f32) {
        let t = &self.state.ctm;
        (t.sx * x + t.kx * y + t.tx, t.ky * x + t.sy * y + t.ty)
    }

    /// How much the transform scales lengths, for stroke widths and text sizes.
    fn scale(&self) -> f32 {
        let t = &self.state.ctm;
        libm::sqrtf((t.sx * t.sy - t.kx * t.ky).abs())
    }

    fn move_to(&mut self, x: f32, y: f32) {
        let (x, y) = self.map(x, y);
        self.path.move_to(x, y);
        self.at = Some((x, y));
        self.start = Some((x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let (x, y) = self.map(x, y);
        if self.at.is_none() { self.path.move_to(x, y); self.start = Some((x, y)); } else { self.path.line_to(x, y); }
        self.at = Some((x, y));
    }

    /// An elliptical arc as cubic Béziers of at most a quarter turn, transformed.
    fn ellipse(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, rot: f32, a0: f32, a1: f32, ccw: bool) {
        use core::f32::consts::PI;
        let tau = 2.0 * PI;
        let mut sweep = a1 - a0;
        if !ccw {
            if sweep >= tau { sweep = tau } else { sweep = rem(sweep, tau); if sweep == 0.0 && a1 != a0 { sweep = tau; } }
        } else if -sweep >= tau { sweep = -tau } else { sweep = -rem(-sweep, tau); if sweep == 0.0 && a1 != a0 { sweep = -tau; } }
        let (cr, sr) = (libm::cosf(rot), libm::sinf(rot));
        let point = |t: f32| { let (c, s) = (libm::cosf(t), libm::sinf(t)); (cx + rx * c * cr - ry * s * sr, cy + rx * c * sr + ry * s * cr) };
        let deriv = |t: f32| { let (c, s) = (libm::cosf(t), libm::sinf(t)); (-rx * s * cr - ry * c * sr, -rx * s * sr + ry * c * cr) };
        let (x0, y0) = point(a0);
        self.line_to(x0, y0);
        let n = libm::ceilf(sweep.abs() / (PI / 2.0)).max(1.0) as usize;
        let dt = sweep / n as f32;
        let k = 4.0 / 3.0 * libm::tanf(dt / 4.0);
        let mut t = a0;
        for _ in 0..n {
            let (p0, d0) = (point(t), deriv(t));
            let (p1, d1) = (point(t + dt), deriv(t + dt));
            let c1 = self.map(p0.0 + k * d0.0, p0.1 + k * d0.1);
            let c2 = self.map(p1.0 - k * d1.0, p1.1 - k * d1.1);
            let e = self.map(p1.0, p1.1);
            self.path.cubic_to(c1.0, c1.1, c2.0, c2.1, e.0, e.1);
            self.at = Some(e);
            t += dt;
        }
    }

    fn shader(&self, style: &Style) -> Shader<'static> {
        let stops = |s: &Vec<(f32, u32)>| s.iter().map(|(o, c)| GradientStop::new(o.clamp(0.0, 1.0), skia_color(*c, self.state.alpha))).collect::<Vec<_>>();
        let solid = |c: u32| Shader::SolidColor(skia_color(c, self.state.alpha));
        match style {
            Style::Color(c) => solid(*c),
            Style::Linear { p, stops: s } => {
                let first = s.first().map_or(0, |x| x.1);
                LinearGradient::new(Point::from_xy(p[0], p[1]), Point::from_xy(p[2], p[3]), stops(s), SpreadMode::Pad, self.state.ctm).unwrap_or(solid(first))
            }
            Style::Radial { p, stops: s } => {
                let first = s.first().map_or(0, |x| x.1);
                RadialGradient::new(Point::from_xy(p[0], p[1]), Point::from_xy(p[3], p[4]), p[5], stops(s), SpreadMode::Pad, self.state.ctm).unwrap_or(solid(first))
            }
        }
    }

    fn paint(&self, style: &Style) -> Paint<'static> {
        let mut paint = Paint::default();
        paint.shader = self.shader(style);
        paint.anti_alias = true;
        paint.blend_mode = self.state.blend;
        paint
    }

    /// Borrows the pixel buffer as a `tiny_skia::PixmapMut` without blanket dirtying;
    /// callers must mark their exact affected dirty rectangle via `touch*`.
    fn pixmap_raw(&mut self) -> Option<PixmapMut<'_>> {
        PixmapMut::from_bytes(as_bytes(&mut self.pixels), self.width, self.height)
    }

    fn fill(&mut self, rule: FillRule) {
        let Some(path) = self.path.clone().finish() else { return };
        let paint = self.paint(&self.state.fill);
        if !self.touch_path(&path, 1.0) { return; }
        if let Some(mut pm) = self.pixmap_raw() { pm.fill_path(&path, &paint, rule, Transform::identity(), None); }
    }

    fn stroke(&mut self) {
        let Some(path) = self.path.clone().finish() else { return };
        let paint = self.paint(&self.state.stroke);
        let stroke = Stroke { width: self.state.line_width * self.scale(), line_cap: self.state.cap, line_join: self.state.join, ..Stroke::default() };
        if stroke.width < 0.0 || !self.touch_path(&path, Self::stroke_pad(&stroke)) { return; }
        if let Some(mut pm) = self.pixmap_raw() { pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None); }
    }

    fn rect_path(&self, x: f32, y: f32, w: f32, h: f32) -> Option<sk::Path> {
        let mut pb = PathBuilder::new();
        let pts = [self.map(x, y), self.map(x + w, y), self.map(x + w, y + h), self.map(x, y + h)];
        pb.move_to(pts[0].0, pts[0].1);
        for p in &pts[1..] { pb.line_to(p.0, p.1); }
        pb.close();
        pb.finish()
    }

    fn style(fields: &[&str]) -> Option<Style> {
        let stops = |at: usize| -> Option<Vec<(f32, u32)>> {
            let n: usize = fields.get(at)?.parse().ok()?;
            (0..n.min(64)).map(|i| Some((f(fields, at + 1 + 2 * i)?, color_of(fields.get(at + 2 + 2 * i)?)?))).collect()
        };
        match *fields.first()? {
            "c" => color_of(fields.get(1)?).map(Style::Color),
            "l" => Some(Style::Linear { p: [f(fields, 1)?, f(fields, 2)?, f(fields, 3)?, f(fields, 4)?], stops: stops(5)? }),
            "r" => Some(Style::Radial { p: [f(fields, 1)?, f(fields, 2)?, f(fields, 3)?, f(fields, 4)?, f(fields, 5)?, f(fields, 6)?], stops: stops(7)? }),
            _ => None,
        }
    }

    fn text(&mut self, fonts: &mut Fonts, text: &str, x: f32, y: f32) {
        let t = self.state.ctm;
        // A plain translate and uniform scale draws glyphs straight onto the surface; any
        // other transform draws them into a scratch surface mapped through the full matrix.
        let plain = t.kx == 0.0 && t.ky == 0.0 && t.sx > 0.0 && t.sx == t.sy;
        let s = if plain { t.sx } else { libm::hypotf(t.sx, t.ky).max(libm::hypotf(t.kx, t.sy)) };
        let mut font = self.state.font;
        font.size = ((font.size as f32 * s) + 0.5) as i32;
        if font.size < 1 || font.size > 1024 { return; }
        let width = fonts.text_width(text, font);
        let (asc, desc) = fonts.metrics(font);
        let dx = match self.state.align { 1 => -width / 2, 2 => -width, _ => 0 };
        let dy = match self.state.baseline { 1 => asc, 2 => (asc - desc) / 2, 3 => -desc, _ => 0 };
        let color = match &self.state.fill { Style::Color(c) => *c, Style::Linear { stops, .. } | Style::Radial { stops, .. } => stops.first().map_or(0xFF00_0000, |s| s.1) };
        let a = ((color >> 24) as f32 * self.state.alpha) as u32;
        let color = (color & 0x00FF_FFFF) | a.min(255) << 24;
        if plain {
            if a == 0 || text.is_empty() { return; }
            let (px, py) = self.map(x, y);
            if !(px.is_finite() && py.is_finite()) { return; }
            let (w, h) = (self.width as i32, self.height as i32);
            let draw_x = libm::roundf(px) as i32 + dx;
            let draw_y = libm::roundf(py) as i32 + dy;
            // Tight conservative dirty bounds matching `text_run_measured` in `lib.rs`.
            let draw_size = font.size.clamp(1, 96);
            let pad = 2 + draw_size / 6;
            let (asc_d, desc_d) = if draw_size == font.size {
                (asc, desc)
            } else {
                fonts.metrics(FontKey { size: draw_size, ..font })
            };
            let bh = (asc_d + desc_d + 2 * pad).min(255);
            let smear = if font.bold { if font.size >= 28 { 2 } else { 1 } } else { 0 };
            let slant_pad = if font.italic { ((bh * 13) >> 6) + 2 } else { 0 };
            let x0 = draw_x.saturating_sub(pad + slant_pad + 1);
            let x1 = draw_x.saturating_add(width).saturating_add(pad + smear + slant_pad + 2);
            let y0 = draw_y.saturating_sub(asc_d + pad);
            let y1 = y0.saturating_add(bh);
            if x1 <= 0 || y1 <= 0 || x0 >= w || y0 >= h { return; }
            self.touch(x0.max(0) as u32, y0.max(0) as u32, x1.max(0) as u32, y1.max(0) as u32);
            let mut target = Target { pixels: &mut self.pixels, width: w, height: h, scroll: 0, top: 0, premul: true, clip: None, stride: w };
            text_run(&mut target, fonts, draw_x, draw_y, font, color, text);
            return;
        }
        if s <= 0.0 { return; }
        let pad = 2 + font.size / 4;
        let (tw, th) = ((width + 2 * pad).clamp(1, MAX_SIDE as i32) as u32, (asc + desc + 2 * pad).clamp(1, MAX_SIDE as i32) as u32);
        // Scratch pixel (u, v) sits at user point (x, y) + ((u - pad + dx) / s, (v - pad - asc + dy) / s).
        let map = t.pre_translate(x, y).pre_scale(1.0 / s, 1.0 / s).pre_translate((dx - pad) as f32, (dy - pad - asc) as f32);
        if !self.touch_mapped_rect(map, 0.0, 0.0, tw as f32, th as f32, 2.0) { return; }
        let mut scratch = alloc::vec![0u32; (tw * th) as usize];
        let mut target = Target { pixels: &mut scratch, width: tw as i32, height: th as i32, scroll: 0, top: 0, premul: true, clip: None, stride: tw as i32 };
        text_run(&mut target, fonts, pad, pad + asc, font, color, text);
        let Some(src) = sk::PixmapRef::from_bytes(as_bytes(&mut scratch), tw, th) else { return };
        let paint = sk::PixmapPaint { opacity: 1.0, blend_mode: self.state.blend, quality: sk::FilterQuality::Bilinear };
        if let Some(mut pm) = self.pixmap_raw() { pm.draw_pixmap(0, 0, src, &paint, map, None); }
    }

    /// Draws the part `sx, sy, sw, sh` of a picture into `dx, dy, dw, dh` (a negative source
    /// size means the whole picture, a zero target size the source size).
    fn draw_image(&mut self, img: Src, [sx, sy, sw, sh, dx, dy, dw, dh]: [f32; 8]) {
        let (iw, ih) = (img.width as f32, img.height as f32);
        let (sw, sh) = if sw < 0.0 || sh < 0.0 { (iw, ih) } else { (sw, sh) };
        let (dw, dh) = if dw == 0.0 && dh == 0.0 { (sw, sh) } else { (dw, dh) };
        // The part of the picture that exists, in whole pixels.
        let (x0, y0) = (libm::floorf(sx.max(0.0)), libm::floorf(sy.max(0.0)));
        let (x1, y1) = (libm::ceilf((sx + sw).min(iw)), libm::ceilf((sy + sh).min(ih)));
        if !(x1 > x0 && y1 > y0 && sw > 0.0 && sh > 0.0 && dw != 0.0 && dh != 0.0) { return; }
        let (cw, ch) = ((x1 - x0) as u32, (y1 - y0) as u32);
        if cw > MAX_SIDE || ch > MAX_SIDE { return; }
        let (kx, ky) = (dw / sw, dh / sh);
        let map = self.state.ctm.pre_translate(dx, dy).pre_scale(kx, ky).pre_translate(x0 - sx, y0 - sy);
        // A copy at the same size onto whole pixels is exact.
        let whole = |v: f32| (v - libm::roundf(v)).abs() < 1e-3;
        let exact = map.sx == 1.0 && map.sy == 1.0 && map.kx == 0.0 && map.ky == 0.0 && whole(map.tx) && whole(map.ty);
        // The common case, an opaque-or-not picture laid over the canvas: whole pixels, no
        // floating point, so games can copy rectangles every frame.
        if exact && self.state.blend == BlendMode::SourceOver && self.state.alpha >= 1.0 {
            let (tx, ty) = (libm::roundf(map.tx) as i32, libm::roundf(map.ty) as i32);
            let (w, h) = (self.width as i32, self.height as i32);
            self.touch(tx.max(0) as u32, ty.max(0) as u32, (tx + cw as i32).max(0) as u32, (ty + ch as i32).max(0) as u32);
            for y in 0..ch as i32 {
                let (py, sy) = (ty + y, y0 as usize + y as usize);
                if py < 0 || py >= h { continue; }
                for x in 0..cw as i32 {
                    let px = tx + x;
                    if px < 0 || px >= w { continue; }
                    let p = img.pixels[sy * img.width + x0 as usize + x as usize];
                    let a = p >> 24;
                    let d = &mut self.pixels[(py * w + px) as usize];
                    *d = match a {
                        0 => continue,
                        255 => p,
                        _ if img.premul => {
                            // Premultiplied: d = s + d * (1 - a).
                            let inv_a = 255 - a;
                            let mix = |s: u32| (((p >> s) & 0xFF) + div255_round(((*d >> s) & 0xFF) * inv_a)).min(255) << s;
                            mix(24) | mix(16) | mix(8) | mix(0)
                        }
                        _ => {
                            // Source over, premultiplied: d = s * a + d * (1 - a).
                            let inv_a = 255 - a;
                            let mix = |s: u32| { let sv = ((p >> s) & 0xFF) * a; let dv = ((*d >> s) & 0xFF) * inv_a; div255_round(sv + dv).min(255) << s };
                            let da = (*d >> 24) * inv_a / 255 + a;
                            da.min(255) << 24 | mix(16) | mix(8) | mix(0)
                        }
                    };
                }
            }
            return;
        }
        // Only the part of the source rectangle that lies on the picture shows.
        let clip = if exact {
            if !self.touch_mapped_rect(map, 0.0, 0.0, cw as f32, ch as f32, 2.0) { return; }
            None
        } else {
            let (cx0, cy0, cx1, cy1) = (sx.max(0.0), sy.max(0.0), (sx + sw).min(iw), (sy + sh).min(ih));
            let Some(clip) = self.rect_path(dx + (cx0 - sx) * kx, dy + (cy0 - sy) * ky, (cx1 - cx0) * kx, (cy1 - cy0) * ky) else { return };
            if !self.touch_path(&clip, 2.0) { return; }
            Some(clip)
        };
        let mut part = alloc::vec![0u32; (cw * ch) as usize];
        for y in 0..ch as usize {
            let row = &img.pixels[(y0 as usize + y) * img.width + x0 as usize..][..cw as usize];
            for (o, &p) in part[y * cw as usize..][..cw as usize].iter_mut().zip(row) {
                let a = p >> 24;
                *o = match a {
                    0 => 0,
                    255 => p,
                    _ if img.premul => p,
                    _ => { let m = |s: u32| div255_round(((p >> s) & 0xFF) * a); a << 24 | m(16) << 16 | m(8) << 8 | m(0) }
                };
            }
        }
        let quality = if exact { sk::FilterQuality::Nearest } else { sk::FilterQuality::Bilinear };
        let Some(src) = sk::PixmapRef::from_bytes(as_bytes(&mut part), cw, ch) else { return };
        let paint = sk::PixmapPaint { opacity: self.state.alpha.clamp(0.0, 1.0), blend_mode: self.state.blend, quality };
        let Some(mut pm) = self.pixmap_raw() else { return };
        if exact {
            pm.draw_pixmap(0, 0, src, &paint, map, None);
        } else if let Some(clip) = clip {
            let pat = sk::Pattern::new(src, sk::SpreadMode::Pad, quality, paint.opacity, map);
            let mut p = Paint::default();
            p.shader = pat; p.anti_alias = true; p.blend_mode = paint.blend_mode;
            pm.fill_path(&clip, &p, FillRule::Winding, Transform::identity(), None);
        }
    }

    /// Runs one command.
    fn command(&mut self, fonts: &mut Fonts, cmd: &str, others: &[(usize, Surface)], readable_images: &alloc::collections::BTreeSet<String>) -> Option<()> {
        let fields: Vec<&str> = cmd.split('\u{1f}').collect();
        let (name, a) = (fields[0], &fields[1..]);
        match name {
            "sv" => { if self.stack.len() < 512 { self.stack.push(self.state.clone()); } }
            "rs" => { if let Some(s) = self.stack.pop() { self.state = s; } }
            "re0" => { self.origin_clean = true; self.state = State::new(); self.stack.clear(); self.path = PathBuilder::new(); self.at = None; self.pixels.fill(0); self.touch_all(); }
            // Setting the canvas's width or height (even to the same value) clears it and its state.
            "sz" => {
                let (w, h) = ((f(a, 0)? as u32).clamp(1, MAX_SIDE), (f(a, 1)? as u32).clamp(1, MAX_SIDE));
                if w * h <= MAX_PIXELS { *self = Surface::new(w, h); }
            }
            "st" => self.state.ctm = Transform::from_row(f(a, 0)?, f(a, 1)?, f(a, 2)?, f(a, 3)?, f(a, 4)?, f(a, 5)?),
            "tf" => self.state.ctm = self.state.ctm.pre_concat(Transform::from_row(f(a, 0)?, f(a, 1)?, f(a, 2)?, f(a, 3)?, f(a, 4)?, f(a, 5)?)),
            "fs" => self.state.fill = Self::style(a)?,
            "ss" => self.state.stroke = Self::style(a)?,
            "lw" => self.state.line_width = f(a, 0)?,
            "ga" => self.state.alpha = f(a, 0)?,
            "lc" => self.state.cap = match *a.first()? { "round" => LineCap::Round, "square" => LineCap::Square, _ => LineCap::Butt },
            "lj" => self.state.join = match *a.first()? { "round" => LineJoin::Round, "bevel" => LineJoin::Bevel, _ => LineJoin::Miter },
            "fo" => self.state.font = parse_font(a.first()?),
            "ta" => self.state.align = match *a.first()? { "center" => 1, "right" | "end" => 2, _ => 0 },
            "tb" => self.state.baseline = match *a.first()? { "top" | "hanging" => 1, "middle" => 2, "bottom" | "ideographic" => 3, _ => 0 },
            "co" => self.state.blend = match *a.first()? {
                "copy" => BlendMode::Source, "destination-out" => BlendMode::DestinationOut, "destination-over" => BlendMode::DestinationOver,
                "source-in" => BlendMode::SourceIn, "source-atop" => BlendMode::SourceAtop, "destination-in" => BlendMode::DestinationIn,
                "lighter" => BlendMode::Plus, "xor" => BlendMode::Xor, "multiply" => BlendMode::Multiply, "screen" => BlendMode::Screen,
                "darken" => BlendMode::Darken, "lighten" => BlendMode::Lighten, "difference" => BlendMode::Difference,
                _ => BlendMode::SourceOver,
            },
            "bp" => { self.path = PathBuilder::new(); self.at = None; self.start = None; }
            "cp" => { if self.at.is_some() { self.path.close(); self.at = self.start; } }
            "mt" => self.move_to(f(a, 0)?, f(a, 1)?),
            "lt" => self.line_to(f(a, 0)?, f(a, 1)?),
            "qc" => {
                if self.at.is_none() { self.move_to(f(a, 0)?, f(a, 1)?); }
                let (c, e) = (self.map(f(a, 0)?, f(a, 1)?), self.map(f(a, 2)?, f(a, 3)?));
                self.path.quad_to(c.0, c.1, e.0, e.1);
                self.at = Some(e);
            }
            "bc" => {
                if self.at.is_none() { self.move_to(f(a, 0)?, f(a, 1)?); }
                let (c1, c2, e) = (self.map(f(a, 0)?, f(a, 1)?), self.map(f(a, 2)?, f(a, 3)?), self.map(f(a, 4)?, f(a, 5)?));
                self.path.cubic_to(c1.0, c1.1, c2.0, c2.1, e.0, e.1);
                self.at = Some(e);
            }
            "el" => self.ellipse(f(a, 0)?, f(a, 1)?, f(a, 2)?, f(a, 3)?, f(a, 4)?, f(a, 5)?, f(a, 6)?, a.get(7) == Some(&"1")),
            // arcTo approximated by a line to its first point.
            "at" => self.line_to(f(a, 0)?, f(a, 1)?),
            "rc" => {
                let (x, y, w, h) = (f(a, 0)?, f(a, 1)?, f(a, 2)?, f(a, 3)?);
                self.move_to(x, y); self.line_to(x + w, y); self.line_to(x + w, y + h); self.line_to(x, y + h);
                self.path.close();
                self.move_to(x, y);
            }
            "rr" => {
                let (x, y, w, h, r) = (f(a, 0)?, f(a, 1)?, f(a, 2)?, f(a, 3)?, f(a, 4)?);
                let r = r.min(w.abs() / 2.0).min(h.abs() / 2.0).max(0.0);
                use core::f32::consts::PI;
                self.move_to(x + r, y);
                self.ellipse(x + w - r, y + r, r, r, 0.0, -PI / 2.0, 0.0, false);
                self.ellipse(x + w - r, y + h - r, r, r, 0.0, 0.0, PI / 2.0, false);
                self.ellipse(x + r, y + h - r, r, r, 0.0, PI / 2.0, PI, false);
                self.ellipse(x + r, y + r, r, r, 0.0, PI, 1.5 * PI, false);
                self.path.close();
            }
            "fi" => self.fill(if a.first() == Some(&"evenodd") { FillRule::EvenOdd } else { FillRule::Winding }),
            "sk" => self.stroke(),
            "fr" | "sr" | "cr" => {
                let path = self.rect_path(f(a, 0)?, f(a, 1)?, f(a, 2)?, f(a, 3)?)?;
                match name {
                    "fr" => {
                        let p = self.paint(&self.state.fill);
                        if self.touch_path(&path, 1.0) {
                            self.pixmap_raw()?.fill_path(&path, &p, FillRule::Winding, Transform::identity(), None);
                        }
                    }
                    "sr" => {
                        let p = self.paint(&self.state.stroke);
                        let st = Stroke { width: self.state.line_width * self.scale(), line_join: self.state.join, ..Stroke::default() };
                        if st.width >= 0.0 && self.touch_path(&path, Self::stroke_pad(&st)) {
                            self.pixmap_raw()?.stroke_path(&path, &p, &st, Transform::identity(), None);
                        }
                    }
                    _ => {
                        let mut p = Paint::default();
                        p.blend_mode = BlendMode::Clear;
                        if self.touch_path(&path, 1.0) {
                            self.pixmap_raw()?.fill_path(&path, &p, FillRule::Winding, Transform::identity(), None);
                        }
                    }
                }
            }
            "ft" => self.text(fonts, a.first()?, f(a, 1)?, f(a, 2)?),
            "di" => {
                let name = *a.first()?;
                let rect = [f(a, 1)?, f(a, 2)?, f(a, 3)?, f(a, 4)?, f(a, 5)?, f(a, 6)?, f(a, 7)?, f(a, 8)?];
                // Another canvas: straight from its premultiplied pixels.
                let other = name.strip_prefix("canvas:").and_then(|n| n.parse::<usize>().ok()).and_then(|n| others.iter().find(|(o, _)| *o == n));
                if let Some((_, src)) = other {
                    self.origin_clean &= src.origin_clean;
                    self.draw_image(Src { pixels: &src.pixels, width: src.width as usize, height: src.height as usize, premul: true }, rect);
                } else {
                    let img = fonts.images.iter().find(|(s, _)| s == name).map(|(_, i)| i.clone())?;
                    self.origin_clean &= name.starts_with("data:") || readable_images.contains(name);
                    self.draw_image(Src { pixels: &img.pixels, width: img.width, height: img.height, premul: false }, rect);
                }
            }
            _ => {}
        }
        Some(())
    }

    /// The surface as a straight-alpha picture for painting.
    pub fn image(&self) -> Image {
        let mut img = Image { width: self.width as usize, height: self.height as usize, pixels: alloc::vec![0; (self.width * self.height) as usize] };
        self.unpremultiply(&mut img, [0, 0, self.width, self.height]);
        img
    }

    #[inline]
    fn straight(p: u32) -> u32 {
        unpremul_pixel(p)
    }

    /// Writes the part `x0, y0, x1, y1` of the surface into `img` (the same size), straight alpha.
    fn unpremultiply(&self, img: &mut Image, [x0, y0, x1, y1]: [u32; 4]) {
        let w = self.width as usize;
        let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        if x0 == 0 && x1 == w {
            let start = y0 * w;
            let end = y1 * w;
            unpremul_span(&self.pixels[start..end], &mut img.pixels[start..end]);
        } else {
            for y in y0..y1 {
                let start = y * w + x0;
                let end = y * w + x1;
                unpremul_span(&self.pixels[start..end], &mut img.pixels[start..end]);
            }
        }
    }
}

/// A picture to draw: straight alpha (pictures) or premultiplied (another canvas).
struct Src<'a> {
    pixels: &'a [u32],
    width: usize,
    height: usize,
    premul: bool,
}

/// All canvases of a page.
#[derive(Default)]
pub struct Canvases {
    pub surfaces: Vec<(usize, Surface)>,
    readable_images: alloc::collections::BTreeSet<String>,
    /// Canvases shown anew by the last `run_queue`.
    pub drew: Vec<usize>,
}

impl Canvases {
    pub fn new() -> Self { Self::default() }

    /// Runs `commands` on canvas `node`, `width` by `height` (a new size clears it), and
    /// refreshes its picture in `fonts`.
    pub fn run(&mut self, fonts: &mut Fonts, node: usize, width: u32, height: u32, commands: &str) {
        self.draw(fonts, node, width, height, commands);
        self.publish(fonts, node);
    }

    /// Runs `commands` on canvas `node` without refreshing its picture.
    fn draw(&mut self, fonts: &mut Fonts, node: usize, width: u32, height: u32, commands: &str) {
        let (width, height) = (width.clamp(1, MAX_SIDE), height.clamp(1, MAX_SIDE));
        if width * height > MAX_PIXELS { return; }
        let i = self.surface_index(node, width, height);
        // Out of the list while it draws, so it can read the other canvases.
        let (_, mut surface) = self.surfaces.swap_remove(i);
        for cmd in commands.split('\u{1e}') { let _ = surface.command(fonts, cmd, &self.surfaces, &self.readable_images); }
        self.surfaces.push((node, surface));
    }

    fn surface_index(&mut self, node: usize, width: u32, height: u32) -> usize {
        match self.surfaces.iter().position(|(n, _)| *n == node) {
            Some(i) => {
                if self.surfaces[i].1.width != width || self.surfaces[i].1.height != height { self.surfaces[i].1 = Surface::new(width, height); }
                i
            }
            None => { self.surfaces.push((node, Surface::new(width, height))); self.surfaces.len() - 1 }
        }
    }

    /// Shows canvas `node` as the picture `canvas:<node>`: only what changed since it was
    /// last shown is converted, into the same picture when nothing else holds it.
    fn publish(&mut self, fonts: &mut Fonts, node: usize) {
        let Some((_, surface)) = self.surfaces.iter_mut().find(|(n, _)| *n == node) else { return };
        let key = CanvasKey::new(node);
        let name = key.as_str();
        let slot = fonts.images.iter_mut().find(|(s, _)| s == name);
        let Some(dirty) = surface.dirty.take() else { if slot.is_some() { return } else { surface.touch_all(); return self.publish(fonts, node) } };
        match slot {
            Some((_, img)) if img.width == surface.width as usize && img.height == surface.height as usize => match alloc::rc::Rc::get_mut(img) {
                Some(img) => surface.unpremultiply(img, dirty),
                None => *img = alloc::rc::Rc::new(surface.image()),
            },
            Some((_, img)) => *img = alloc::rc::Rc::new(surface.image()),
            None => fonts.images.push((String::from(name), alloc::rc::Rc::new(surface.image()))),
        }
    }

    /// Runs a page's queued batches; sizes come from each canvas's attributes. Each canvas
    /// that drew is shown once, after all of them.
    pub fn run_queue(&mut self, fonts: &mut Fonts, dom: &sex_html::dom::Dom, queue: Vec<(usize, String)>) -> bool {
        let any = !queue.is_empty();
        let mut drew: Vec<usize> = Vec::new();
        for (node, batch) in queue {
            let (w, h) = canvas_size(dom, node);
            self.draw(fonts, node, w, h, &batch);
            if !drew.contains(&node) { drew.push(node); }
        }
        for &node in &drew { self.publish(fonts, node); }
        self.drew = drew;
        any
    }
}

/// Feeds WebGL canvases the pictures they wait for, and shows each canvas that drew a new
/// frame. True if any changed.
pub fn present_gl(fonts: &mut Fonts, gl: &mut sex_js::webgl::GlCanvases) -> bool { !present_gl_nodes(fonts, gl).is_empty() }

/// Like `present_gl`, giving the canvases shown anew.
pub fn present_gl_nodes(fonts: &mut Fonts, gl: &mut sex_js::webgl::GlCanvases) -> Vec<usize> {
    let mut shown = Vec::new();
    for (node, canvas) in gl.by_node.iter_mut() {
        for (target, tex, src, flip, premul) in core::mem::take(&mut canvas.pictures) {
            let Some((_, img)) = fonts.images.iter().find(|(s, _)| *s == src) else { continue };
            canvas.ctx.upload_picture(target, tex, img.width as u32, img.height as u32, &img.pixels, flip, premul);
        }
        if canvas.ctx.frame == canvas.shown { continue; }
        canvas.shown = canvas.ctx.frame;
        // The canvas's size, not that of a framebuffer the script left bound.
        let (width, height) = canvas.ctx.canvas_size();
        let image = Image { width: width as usize, height: height as usize, pixels: canvas.ctx.present(canvas.alpha) };
        let key = CanvasKey::new(*node);
        let name = key.as_str();
        match fonts.images.iter_mut().find(|(s, _)| s == name) {
            Some(slot) => slot.1 = alloc::rc::Rc::new(image),
            None => fonts.images.push((String::from(name), alloc::rc::Rc::new(image))),
        }
        shown.push(*node);
    }
    shown
}

/// A canvas element's drawing size: its `width` and `height` attributes, 300 by 150 by default.
pub fn canvas_size(dom: &sex_html::dom::Dom, node: usize) -> (u32, u32) {
    let get = |name, default| dom.attr(node, name).and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(default);
    (get("width", 300), get("height", 150))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::vec;

    const FS: char = '\u{1f}';
    const RS: char = '\u{1e}';

    fn dirty_area(r: Option<[u32; 4]>) -> u64 {
        match r {
            Some([x0, y0, x1, y1]) => u64::from(x1.saturating_sub(x0)) * u64::from(y1.saturating_sub(y0)),
            None => 0,
        }
    }

    #[test]
    fn tight_dirty_rects_for_all_incremental_commands() {
        let mut fonts = Fonts::new().unwrap();
        let sprite = alloc::rc::Rc::new(Image { width: 16, height: 16, pixels: vec![0x8040_2010; 256] });
        fonts.images.push((String::from("https://t.test/s.png"), sprite));

        let mut c = Canvases::new();
        let (w, h) = (1280u32, 720u32);
        c.run(&mut fonts, 1, w, h, &format!("fs{FS}c{FS}#102030{RS}fr{FS}0{FS}0{FS}{w}{FS}{h}"));
        assert_eq!(c.surfaces[0].1.dirty_rect(), None);

        let check_tight = |c: &mut Canvases, fonts: &mut Fonts, label: &str, cmd: &str, max_area: u64| {
            c.draw(fonts, 1, w, h, cmd);
            let rect = c.surfaces[0].1.dirty_rect();
            let area = dirty_area(rect);
            assert!(area > 0 && area <= max_area, "{label}: expected tight dirty area in 1..={max_area}, got {area} ({rect:?})");
            c.publish(fonts, 1);
            assert_eq!(c.surfaces[0].1.dirty_rect(), None);
            let published = &fonts.images.iter().find(|(k, _)| k == "canvas:1").unwrap().1;
            assert_eq!(published.pixels, c.surfaces[0].1.image().pixels, "{label}: bit-exact mismatch");
        };

        check_tight(&mut c, &mut fonts, "fillRect", &format!("fs{FS}c{FS}#ff4020{RS}fr{FS}100{FS}100{FS}24{FS}24"), 1_000);
        check_tight(&mut c, &mut fonts, "strokeRect", &format!("ss{FS}c{FS}#20ff80{RS}lw{FS}4{RS}sr{FS}200{FS}200{FS}24{FS}24"), 3_000);
        check_tight(&mut c, &mut fonts, "clearRect", &format!("cr{FS}104{FS}104{FS}16{FS}16"), 1_000);
        check_tight(&mut c, &mut fonts, "fill", &format!("bp{RS}mt{FS}300{FS}300{RS}lt{FS}330{FS}305{RS}lt{FS}310{FS}330{RS}cp{RS}fs{FS}c{FS}#4080ff{RS}fi"), 2_000);
        check_tight(&mut c, &mut fonts, "stroke", &format!("bp{RS}mt{FS}400{FS}300{RS}lt{FS}430{FS}310{RS}lt{FS}405{FS}325{RS}ss{FS}c{FS}#ffdd00{RS}lw{FS}5{RS}sk"), 6_000);
        check_tight(&mut c, &mut fonts, "fillText_plain", &format!("fo{FS}16px sans-serif{RS}fs{FS}c{FS}#ffffff{RS}ft{FS}FPS: 120{FS}500{FS}200"), 15_000);
        check_tight(&mut c, &mut fonts, "fillText_rot", &format!("sv{RS}tf{FS}0{FS}1{FS}-1{FS}0{FS}600{FS}200{RS}fo{FS}16px sans-serif{RS}fs{FS}c{FS}#00ffff{RS}ft{FS}HUD{FS}0{FS}0{RS}rs"), 20_000);
        check_tight(&mut c, &mut fonts, "drawImage_slow", &format!("sv{RS}ga{FS}0.7{RS}di{FS}https://t.test/s.png{FS}0{FS}0{FS}16{FS}16{FS}700{FS}300{FS}32{FS}32{RS}rs"), 3_000);

        // Off-screen commands must NOT dirty the surface at all.
        c.draw(&mut fonts, 1, w, h, &format!("fr{FS}-50{FS}-50{FS}10{FS}10{RS}ft{FS}off{FS}2000{FS}2000"));
        assert_eq!(c.surfaces[0].1.dirty_rect(), None);

        // Full reset must dirty the entire surface.
        c.draw(&mut fonts, 1, w, h, "re0");
        assert_eq!(c.surfaces[0].1.dirty_rect(), Some([0, 0, w, h]));
        c.publish(&mut fonts, 1);
        assert_eq!(c.surfaces[0].1.dirty_rect(), None);
        let published = &fonts.images.iter().find(|(k, _)| k == "canvas:1").unwrap().1;
        assert!(published.pixels.iter().all(|&p| p == 0));
    }
}
