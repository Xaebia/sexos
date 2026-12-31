// SPDX-License-Identifier: GPL-3.0-only
//! Fast `#![no_std]` + `alloc` Canvas2D 2D affine transform stack, gradient LUTs,
//! adaptive Bezier curve flattening, and anti-aliased scanline polygon fill.
//!
//! Designed for Kaleidoscope's Canvas2D hot path:
//! - [`TransformStack`] maintains Canvas2D `save`/`restore`/`translate`/`rotate`/`scale`
//!   semantics over 6-element column-major [`Affine2D`] matrices.
//! - [`GradientLut`], [`LinearGradientFast`], and [`RadialGradientFast`] pre-bake
//!   color stops into a 256-entry lookup table for O(1) per-pixel sampling.
//! - [`flatten_quadratic`], [`flatten_cubic`], and [`FastPath`] adaptively flatten
//!   quadratic and cubic Beziers to subpixel tolerance via bounded de Casteljau
//!   subdivision.
//! - [`fill_polygons`], [`fill_path`], and [`Canvas2DFast`] rasterize arbitrary
//!   polygons with 4x vertical supersampling + analytic horizontal subpixel coverage
//!   directly into SexOS premultiplied `0xAARRGGBB` pixel buffers.

use alloc::vec;
use alloc::vec::Vec;
use libm::{ceilf, cosf, fabsf, floorf, sinf, sqrtf};

use crate::Color;

/// Default number of entries in a pre-baked [`GradientLut`].
pub const DEFAULT_LUT_SIZE: usize = 256;

/// Default flatness tolerance in pixels for curve flattening (0.25 px gives
/// subpixel-accurate anti-aliased silhouettes).
pub const DEFAULT_FLATNESS_TOLERANCE: f32 = 0.25;

/// Maximum recursive subdivision depth for Bezier flattening (bounds worst-case
/// segment count to `2^12 = 4096` per curve in `#![no_std]` environments).
const MAX_SUBDIV_DEPTH: u8 = 12;

/// Number of vertical sub-scanlines per pixel row for anti-aliasing.
const AA_SUBSAMPLES: usize = 4;

/// Fixed-point coverage weight per full sub-scanline (`4 * 64 = 256`).
const SUBSAMPLE_WEIGHT: u16 = 64;

/// A 2D point in floating-point pixel coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

impl Point2D {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// 2D affine transformation matrix in standard Canvas2D column-major form:
///
/// ```text
/// | a  c  e |   | x |   | a*x + c*y + e |
/// | b  d  f | * | y | = | b*x + d*y + f |
/// | 0  0  1 |   | 1 |   |       1       |
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine2D {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub e: f32,
    pub f: f32,
}

impl Default for Affine2D {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl Affine2D {
    /// The identity transform.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        }
    }

    /// Construct from explicit Canvas2D matrix elements `(a, b, c, d, e, f)`.
    #[inline]
    pub const fn from_elements(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> Self {
        Self { a, b, c, d, e, f }
    }

    /// Pure translation by `(tx, ty)`.
    #[inline]
    pub const fn translation(tx: f32, ty: f32) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: tx,
            f: ty,
        }
    }

    /// Clockwise rotation by `radians` in screen coordinates (+Y down).
    #[inline]
    pub fn rotation(radians: f32) -> Self {
        let s = sinf(radians);
        let c = cosf(radians);
        Self {
            a: c,
            b: s,
            c: -s,
            d: c,
            e: 0.0,
            f: 0.0,
        }
    }

    /// Non-uniform scaling by `(sx, sy)`.
    #[inline]
    pub const fn scaling(sx: f32, sy: f32) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            e: 0.0,
            f: 0.0,
        }
    }

    /// Matrix multiplication `self * other` (Canvas2D post-multiplication).
    #[inline]
    pub fn concat(&self, other: &Self) -> Self {
        Self {
            a: self.a * other.a + self.c * other.b,
            b: self.b * other.a + self.d * other.b,
            c: self.a * other.c + self.c * other.d,
            d: self.b * other.c + self.d * other.d,
            e: self.a * other.e + self.c * other.f + self.e,
            f: self.b * other.e + self.d * other.f + self.f,
        }
    }

    /// Applies this affine transform to a 2D point.
    #[inline]
    pub fn transform_point(&self, p: Point2D) -> Point2D {
        Point2D {
            x: self.a * p.x + self.c * p.y + self.e,
            y: self.b * p.x + self.d * p.y + self.f,
        }
    }

    /// Determinant `a*d - b*c`.
    #[inline]
    pub fn determinant(&self) -> f32 {
        self.a * self.d - self.b * self.c
    }

    /// Computes the inverse transform, or `None` if singular.
    pub fn invert(&self) -> Option<Self> {
        let det = self.determinant();
        if !det.is_finite() || fabsf(det) <= 1.0e-12 {
            return None;
        }
        let inv = 1.0 / det;
        Some(Self {
            a: self.d * inv,
            b: -self.b * inv,
            c: -self.c * inv,
            d: self.a * inv,
            e: (self.c * self.f - self.d * self.e) * inv,
            f: (self.b * self.e - self.a * self.f) * inv,
        })
    }
}

/// Canvas2D affine transform stack supporting `save`, `restore`, `translate`,
/// `rotate`, and `scale`.
#[derive(Clone, Debug)]
pub struct TransformStack {
    current: Affine2D,
    saved: Vec<Affine2D>,
}

impl Default for TransformStack {
    fn default() -> Self {
        Self::new()
    }
}

impl TransformStack {
    /// Creates a new stack initialized to the identity transform.
    pub fn new() -> Self {
        Self {
            current: Affine2D::identity(),
            saved: Vec::new(),
        }
    }

    /// Returns the active current transformation matrix (CTM).
    #[inline]
    pub const fn current(&self) -> Affine2D {
        self.current
    }

    /// Number of saved states on the stack.
    #[inline]
    pub fn depth(&self) -> usize {
        self.saved.len()
    }

    /// Pushes a snapshot of the current transform onto the stack.
    pub fn save(&mut self) {
        self.saved.push(self.current);
    }

    /// Restores the most recently saved transform.
    ///
    /// Matches Canvas2D semantics: if the stack is empty, leaves the current
    /// transform unchanged and returns `false`.
    pub fn restore(&mut self) -> bool {
        if let Some(prev) = self.saved.pop() {
            self.current = prev;
            true
        } else {
            false
        }
    }

    /// Resets the current transform to identity (does not clear saved states).
    #[inline]
    pub fn reset_transform(&mut self) {
        self.current = Affine2D::identity();
    }

    /// Replaces the current transform with `m`.
    #[inline]
    pub fn set_transform(&mut self, m: Affine2D) {
        self.current = m;
    }

    /// Post-multiplies the current transform by `m`.
    #[inline]
    pub fn transform(&mut self, m: Affine2D) {
        self.current = self.current.concat(&m);
    }

    /// Post-multiplies a translation `(tx, ty)` onto the current transform.
    #[inline]
    pub fn translate(&mut self, tx: f32, ty: f32) {
        self.transform(Affine2D::translation(tx, ty));
    }

    /// Post-multiplies a rotation by `radians` onto the current transform.
    #[inline]
    pub fn rotate(&mut self, radians: f32) {
        self.transform(Affine2D::rotation(radians));
    }

    /// Post-multiplies a scale `(sx, sy)` onto the current transform.
    #[inline]
    pub fn scale(&mut self, sx: f32, sy: f32) {
        self.transform(Affine2D::scaling(sx, sy));
    }

    /// Transforms `(x, y)` through the current transform.
    #[inline]
    pub fn map_point(&self, x: f32, y: f32) -> Point2D {
        self.current.transform_point(Point2D::new(x, y))
    }
}

/// How gradient coordinates outside `[0.0, 1.0]` are handled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spread {
    /// Clamp to `[0.0, 1.0]` (Canvas2D default).
    Pad,
    /// Wrap modulo `1.0`.
    Repeat,
    /// Mirror every integer boundary.
    Reflect,
}

/// A color stop along a gradient in normalized `[0.0, 1.0]` space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientStopFast {
    pub offset: f32,
    pub color: Color,
}

impl GradientStopFast {
    #[inline]
    pub const fn new(offset: f32, color: Color) -> Self {
        Self { offset, color }
    }
}

#[inline]
fn clamp01(t: f32) -> f32 {
    if t <= 0.0 {
        0.0
    } else if t >= 1.0 {
        1.0
    } else {
        t
    }
}

#[inline]
fn apply_spread(t: f32, spread: Spread) -> f32 {
    if !t.is_finite() {
        return 0.0;
    }
    match spread {
        Spread::Pad => clamp01(t),
        Spread::Repeat => {
            let frac = t - floorf(t);
            clamp01(frac)
        }
        Spread::Reflect => {
            let period = t - 2.0 * floorf(t * 0.5);
            let mirrored = if period > 1.0 { 2.0 - period } else { period };
            clamp01(mirrored)
        }
    }
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let v = a as f32 + (b as f32 - a as f32) * t;
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        (v + 0.5) as u8
    }
}

#[inline]
fn lerp_color(c0: Color, c1: Color, t: f32) -> Color {
    Color::rgba(
        lerp_u8(c0.r(), c1.r(), t),
        lerp_u8(c0.g(), c1.g(), t),
        lerp_u8(c0.b(), c1.b(), t),
        lerp_u8(c0.a(), c1.a(), t),
    )
}

/// Pre-baked color lookup table for O(1) per-pixel gradient evaluation.
#[derive(Clone, Debug)]
pub struct GradientLut {
    straight: Vec<Color>,
    premul: Vec<u32>,
}

impl GradientLut {
    /// Bakes `stops` into a lookup table of `lut_size` entries (clamped to `>= 2`).
    pub fn from_stops(stops: &[GradientStopFast], lut_size: usize) -> Self {
        let size = lut_size.max(2);
        if stops.is_empty() {
            return Self {
                straight: vec![Color::TRANSPARENT; size],
                premul: vec![0; size],
            };
        }

        let mut sorted: Vec<GradientStopFast> = stops
            .iter()
            .map(|s| GradientStopFast {
                offset: clamp01(if s.offset.is_finite() { s.offset } else { 0.0 }),
                color: s.color,
            })
            .collect();
        sorted.sort_by(|a, b| a.offset.total_cmp(&b.offset));

        let mut straight = Vec::with_capacity(size);
        let mut premul = Vec::with_capacity(size);
        let denom = (size - 1) as f32;

        for i in 0..size {
            let t = i as f32 / denom;
            let c = eval_sorted_stops(&sorted, t);
            straight.push(c);
            premul.push(c.premultiplied());
        }

        Self { straight, premul }
    }

    /// Number of entries in the LUT.
    #[inline]
    pub fn len(&self) -> usize {
        self.straight.len()
    }

    /// Returns `true` if empty (never true for constructed LUTs).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.straight.is_empty()
    }

    #[inline]
    fn index_for(&self, t: f32, spread: Spread) -> usize {
        let u = apply_spread(t, spread);
        let max_idx = self.straight.len() - 1;
        let idx = (u * max_idx as f32 + 0.5) as usize;
        idx.min(max_idx)
    }

    /// Samples the straight-alpha [`Color`] at parameter `t`.
    #[inline]
    pub fn sample(&self, t: f32, spread: Spread) -> Color {
        self.straight[self.index_for(t, spread)]
    }

    /// Samples the premultiplied SexOS `0xAARRGGBB` word at parameter `t`.
    #[inline]
    pub fn sample_premul(&self, t: f32, spread: Spread) -> u32 {
        self.premul[self.index_for(t, spread)]
    }
}

fn eval_sorted_stops(stops: &[GradientStopFast], t: f32) -> Color {
    if stops.len() == 1 || t <= stops[0].offset {
        return stops[0].color;
    }
    let last = stops.len() - 1;
    if t >= stops[last].offset {
        return stops[last].color;
    }
    for w in stops.windows(2) {
        let a = w[0];
        let b = w[1];
        if t <= b.offset {
            let span = b.offset - a.offset;
            if span <= 1.0e-7 {
                return b.color;
            }
            return lerp_color(a.color, b.color, (t - a.offset) / span);
        }
    }
    stops[last].color
}

/// Fast LUT-backed linear gradient between `(x0, y0)` and `(x1, y1)`.
#[derive(Clone, Debug)]
pub struct LinearGradientFast {
    x0: f32,
    y0: f32,
    dx: f32,
    dy: f32,
    inv_len_sq: f32,
    spread: Spread,
    lut: GradientLut,
}

impl LinearGradientFast {
    /// Creates a linear gradient using the default 256-entry LUT.
    pub fn new(
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        stops: &[GradientStopFast],
        spread: Spread,
    ) -> Self {
        Self::with_lut_size(x0, y0, x1, y1, stops, spread, DEFAULT_LUT_SIZE)
    }

    /// Creates a linear gradient with a custom LUT resolution.
    pub fn with_lut_size(
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        stops: &[GradientStopFast],
        spread: Spread,
        lut_size: usize,
    ) -> Self {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = dx * dx + dy * dy;
        let inv_len_sq = if len_sq > 1.0e-12 { 1.0 / len_sq } else { 0.0 };
        Self {
            x0,
            y0,
            dx,
            dy,
            inv_len_sq,
            spread,
            lut: GradientLut::from_stops(stops, lut_size),
        }
    }

    /// Projects `(x, y)` onto the gradient axis, returning normalized `t`.
    #[inline]
    pub fn t_at(&self, x: f32, y: f32) -> f32 {
        ((x - self.x0) * self.dx + (y - self.y0) * self.dy) * self.inv_len_sq
    }

    /// Samples straight-alpha [`Color`] at `(x, y)`.
    #[inline]
    pub fn sample_at(&self, x: f32, y: f32) -> Color {
        self.lut.sample(self.t_at(x, y), self.spread)
    }

    /// Samples premultiplied SexOS `0xAARRGGBB` word at `(x, y)`.
    #[inline]
    pub fn sample_premul_at(&self, x: f32, y: f32) -> u32 {
        self.lut.sample_premul(self.t_at(x, y), self.spread)
    }

    /// Accesses the underlying pre-baked LUT.
    #[inline]
    pub fn lut(&self) -> &GradientLut {
        &self.lut
    }
}

/// Fast LUT-backed radial gradient supporting both simple `(cx, cy, r)` and
/// Canvas2D two-circle `(x0, y0, r0, x1, y1, r1)` gradients.
#[derive(Clone, Debug)]
pub struct RadialGradientFast {
    x0: f32,
    y0: f32,
    r0: f32,
    dx: f32,
    dy: f32,
    dr: f32,
    a_coeff: f32,
    concentric: bool,
    spread: Spread,
    lut: GradientLut,
}

impl RadialGradientFast {
    /// Creates a concentric radial gradient centered at `(cx, cy)` with radius `r`.
    pub fn simple(
        cx: f32,
        cy: f32,
        r: f32,
        stops: &[GradientStopFast],
        spread: Spread,
    ) -> Self {
        Self::with_lut_size(cx, cy, 0.0, cx, cy, r, stops, spread, DEFAULT_LUT_SIZE)
    }

    /// Creates a full Canvas2D two-circle radial gradient.
    pub fn two_circle(
        x0: f32,
        y0: f32,
        r0: f32,
        x1: f32,
        y1: f32,
        r1: f32,
        stops: &[GradientStopFast],
        spread: Spread,
    ) -> Self {
        Self::with_lut_size(x0, y0, r0, x1, y1, r1, stops, spread, DEFAULT_LUT_SIZE)
    }

    /// Creates a two-circle radial gradient with a custom LUT resolution.
    #[allow(clippy::too_many_arguments)]
    pub fn with_lut_size(
        x0: f32,
        y0: f32,
        r0: f32,
        x1: f32,
        y1: f32,
        r1: f32,
        stops: &[GradientStopFast],
        spread: Spread,
        lut_size: usize,
    ) -> Self {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let dr = r1 - r0;
        let concentric = fabsf(dx) <= 1.0e-6 && fabsf(dy) <= 1.0e-6;
        let a_coeff = dx * dx + dy * dy - dr * dr;
        Self {
            x0,
            y0,
            r0,
            dx,
            dy,
            dr,
            a_coeff,
            concentric,
            spread,
            lut: GradientLut::from_stops(stops, lut_size),
        }
    }

    /// Evaluates the radial gradient parameter `t` at `(x, y)`.
    ///
    /// Returns `None` if `(x, y)` lies outside the valid two-circle cone.
    pub fn t_at(&self, x: f32, y: f32) -> Option<f32> {
        let px = x - self.x0;
        let py = y - self.y0;
        if self.concentric {
            if fabsf(self.dr) <= 1.0e-7 {
                return Some(0.0);
            }
            let dist = sqrtf(px * px + py * py);
            return Some((dist - self.r0) / self.dr);
        }

        // Solve |(p - t*d)|^2 = (r0 + t*dr)^2:
        // (dx^2 + dy^2 - dr^2)*t^2 - 2*(px*dx + py*dy + r0*dr)*t + (px^2 + py^2 - r0^2) = 0
        let b = px * self.dx + py * self.dy + self.r0 * self.dr;
        let c = px * px + py * py - self.r0 * self.r0;

        if fabsf(self.a_coeff) <= 1.0e-7 {
            if fabsf(b) <= 1.0e-7 {
                return None;
            }
            let t = c / (2.0 * b);
            if self.r0 + t * self.dr >= 0.0 {
                return Some(t);
            }
            return None;
        }

        let disc = b * b - self.a_coeff * c;
        if disc < 0.0 {
            return None;
        }
        let s = sqrtf(disc);
        let t1 = (b + s) / self.a_coeff;
        let t2 = (b - s) / self.a_coeff;
        let (hi, lo) = if t1 >= t2 { (t1, t2) } else { (t2, t1) };
        if self.r0 + hi * self.dr >= 0.0 {
            Some(hi)
        } else if self.r0 + lo * self.dr >= 0.0 {
            Some(lo)
        } else {
            None
        }
    }

    /// Samples straight-alpha [`Color`] at `(x, y)` (transparent outside cone).
    #[inline]
    pub fn sample_at(&self, x: f32, y: f32) -> Color {
        match self.t_at(x, y) {
            Some(t) => self.lut.sample(t, self.spread),
            None => Color::TRANSPARENT,
        }
    }

    /// Samples premultiplied SexOS `0xAARRGGBB` word at `(x, y)`.
    #[inline]
    pub fn sample_premul_at(&self, x: f32, y: f32) -> u32 {
        match self.t_at(x, y) {
            Some(t) => self.lut.sample_premul(t, self.spread),
            None => 0,
        }
    }

    /// Accesses the underlying pre-baked LUT.
    #[inline]
    pub fn lut(&self) -> &GradientLut {
        &self.lut
    }
}

/// Adaptively flattens a quadratic Bezier curve `(p0, p1, p2)` into line
/// segment endpoints appended to `out` (does not push `p0`).
pub fn flatten_quadratic(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    tolerance: f32,
    out: &mut Vec<Point2D>,
) {
    let tol = if tolerance.is_finite() {
        tolerance.max(1.0e-3)
    } else {
        DEFAULT_FLATNESS_TOLERANCE
    };
    // Midpoint deviation of quadratic Bezier from its chord is |(p0 + p2)/2 - p1| / 2.
    // Checking |p0 - 2*p1 + p2|^2 <= (4 * tol)^2 avoids sqrt in the hot loop.
    let tol_sq = (4.0 * tol) * (4.0 * tol);
    flatten_quad_rec(p0, p1, p2, tol_sq, MAX_SUBDIV_DEPTH, out);
}

fn flatten_quad_rec(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    tol_sq: f32,
    depth: u8,
    out: &mut Vec<Point2D>,
) {
    let dx = p0.x - 2.0 * p1.x + p2.x;
    let dy = p0.y - 2.0 * p1.y + p2.y;
    let err_sq = dx * dx + dy * dy;
    if depth == 0 || !err_sq.is_finite() || err_sq <= tol_sq {
        out.push(p2);
        return;
    }
    let p01 = Point2D::new(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y));
    let p12 = Point2D::new(0.5 * (p1.x + p2.x), 0.5 * (p1.y + p2.y));
    let mid = Point2D::new(0.5 * (p01.x + p12.x), 0.5 * (p01.y + p12.y));
    flatten_quad_rec(p0, p01, mid, tol_sq, depth - 1, out);
    flatten_quad_rec(mid, p12, p2, tol_sq, depth - 1, out);
}

/// Adaptively flattens a cubic Bezier curve `(p0, p1, p2, p3)` into line
/// segment endpoints appended to `out` (does not push `p0`).
pub fn flatten_cubic(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    tolerance: f32,
    out: &mut Vec<Point2D>,
) {
    let tol = if tolerance.is_finite() {
        tolerance.max(1.0e-3)
    } else {
        DEFAULT_FLATNESS_TOLERANCE
    };
    // Standard cubic flatness bound: max(|3*p1 - 2*p0 - p3|^2, |3*p2 - p0 - 2*p3|^2) <= 16 * tol^2.
    let tol_sq = 16.0 * tol * tol;
    flatten_cubic_rec(p0, p1, p2, p3, tol_sq, MAX_SUBDIV_DEPTH, out);
}

fn flatten_cubic_rec(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    tol_sq: f32,
    depth: u8,
    out: &mut Vec<Point2D>,
) {
    let ux = 3.0 * p1.x - 2.0 * p0.x - p3.x;
    let uy = 3.0 * p1.y - 2.0 * p0.y - p3.y;
    let vx = 3.0 * p2.x - p0.x - 2.0 * p3.x;
    let vy = 3.0 * p2.y - p0.y - 2.0 * p3.y;
    let u_sq = ux * ux + uy * uy;
    let v_sq = vx * vx + vy * vy;
    if depth == 0 || !u_sq.is_finite() || !v_sq.is_finite() || u_sq.max(v_sq) <= tol_sq {
        out.push(p3);
        return;
    }

    let p01 = Point2D::new(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y));
    let p12 = Point2D::new(0.5 * (p1.x + p2.x), 0.5 * (p1.y + p2.y));
    let p23 = Point2D::new(0.5 * (p2.x + p3.x), 0.5 * (p2.y + p3.y));
    let p012 = Point2D::new(0.5 * (p01.x + p12.x), 0.5 * (p01.y + p12.y));
    let p123 = Point2D::new(0.5 * (p12.x + p23.x), 0.5 * (p12.y + p23.y));
    let mid = Point2D::new(0.5 * (p012.x + p123.x), 0.5 * (p012.y + p123.y));

    flatten_cubic_rec(p0, p01, p012, mid, tol_sq, depth - 1, out);
    flatten_cubic_rec(mid, p123, p23, p3, tol_sq, depth - 1, out);
}

/// Path command recorded by [`FastPath`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathVerb {
    MoveTo(Point2D),
    LineTo(Point2D),
    QuadTo(Point2D, Point2D),
    CubicTo(Point2D, Point2D, Point2D),
    Close,
}

/// Lightweight Canvas2D path builder supporting lines, quadratic and cubic
/// Beziers, rectangles, and multiple subpaths.
#[derive(Clone, Debug, Default)]
pub struct FastPath {
    verbs: Vec<PathVerb>,
}

impl FastPath {
    pub fn new() -> Self {
        Self { verbs: Vec::new() }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.verbs.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.verbs.is_empty()
    }

    #[inline]
    pub fn verbs(&self) -> &[PathVerb] {
        &self.verbs
    }

    pub fn move_to(&mut self, x: f32, y: f32) {
        self.verbs.push(PathVerb::MoveTo(Point2D::new(x, y)));
    }

    pub fn line_to(&mut self, x: f32, y: f32) {
        self.verbs.push(PathVerb::LineTo(Point2D::new(x, y)));
    }

    pub fn quadratic_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.verbs.push(PathVerb::QuadTo(
            Point2D::new(cx, cy),
            Point2D::new(x, y),
        ));
    }

    pub fn cubic_to(&mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32) {
        self.verbs.push(PathVerb::CubicTo(
            Point2D::new(c1x, c1y),
            Point2D::new(c2x, c2y),
            Point2D::new(x, y),
        ));
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.move_to(x, y);
        self.line_to(x + w, y);
        self.line_to(x + w, y + h);
        self.line_to(x, y + h);
        self.close_path();
    }

    pub fn close_path(&mut self) {
        self.verbs.push(PathVerb::Close);
    }

    /// Transforms all verbs by `transform` and adaptively flattens curves into
    /// polylines (one `Vec<Point2D>` per non-empty subpath).
    pub fn flatten(&self, transform: &Affine2D, tolerance: f32) -> Vec<Vec<Point2D>> {
        let mut polygons: Vec<Vec<Point2D>> = Vec::new();
        let mut current: Vec<Point2D> = Vec::new();
        let mut cursor = Point2D::default();
        let mut has_cursor = false;

        for &verb in &self.verbs {
            match verb {
                PathVerb::MoveTo(p) => {
                    if current.len() >= 2 {
                        polygons.push(core::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                    let tp = transform.transform_point(p);
                    current.push(tp);
                    cursor = tp;
                    has_cursor = true;
                }
                PathVerb::LineTo(p) => {
                    let tp = transform.transform_point(p);
                    if !has_cursor {
                        current.push(tp);
                        has_cursor = true;
                    } else {
                        current.push(tp);
                    }
                    cursor = tp;
                }
                PathVerb::QuadTo(c, p) => {
                    let tc = transform.transform_point(c);
                    let tp = transform.transform_point(p);
                    if !has_cursor {
                        current.push(tp);
                        has_cursor = true;
                    } else {
                        flatten_quadratic(cursor, tc, tp, tolerance, &mut current);
                    }
                    cursor = tp;
                }
                PathVerb::CubicTo(c1, c2, p) => {
                    let tc1 = transform.transform_point(c1);
                    let tc2 = transform.transform_point(c2);
                    let tp = transform.transform_point(p);
                    if !has_cursor {
                        current.push(tp);
                        has_cursor = true;
                    } else {
                        flatten_cubic(cursor, tc1, tc2, tp, tolerance, &mut current);
                    }
                    cursor = tp;
                }
                PathVerb::Close => {
                    if let Some(&first) = current.first() {
                        if current.len() >= 2 {
                            cursor = first;
                            polygons.push(core::mem::take(&mut current));
                        } else {
                            current.clear();
                        }
                    }
                    has_cursor = false;
                }
            }
        }

        if current.len() >= 2 {
            polygons.push(current);
        }

        polygons
    }
}

/// Polygon winding fill rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillMode {
    NonZero,
    EvenOdd,
}

/// Paint source for [`fill_polygons`] and [`fill_path`].
#[derive(Clone, Copy, Debug)]
pub enum PaintSource<'a> {
    Solid(Color),
    Linear(&'a LinearGradientFast),
    Radial(&'a RadialGradientFast),
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    y_min: f32,
    y_max: f32,
    x_at_ymin: f32,
    dx_dy: f32,
    dir: i32,
}

#[derive(Clone, Copy, Debug)]
struct ActiveEdge {
    x: f32,
    y_min: f32,
    y_max: f32,
    x_at_ymin: f32,
    dx_dy: f32,
    dir: i32,
}

/// Exact 2-lane SWAR `(lane * factor + 127) / 255` for two 8-bit lanes packed
/// in bits `0..8` and `16..24` (`0x00XX_00YY`), valid for all `factor <= 255`.
///
/// Proof: for `c <= 255, factor <= 255`, `t = c * factor + 127 <= 65152`, and
/// `t + 1 + (t >> 8) <= 65407 <= 0xFFFF` (no cross-lane carry), while
/// `(t + 1 + (t >> 8)) >> 8 == t / 255` holds exactly for all `t <= 65534`.
#[inline(always)]
const fn mul_div255_swar(lanes: u32, factor: u32) -> u32 {
    let t = lanes * factor + 0x007F_007F;
    ((t + 0x0001_0001 + ((t >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF
}

/// Saturates two 9-bit sums (`0..=510`) packed in bits `0..9` and `16..25` to `0..=255`.
#[inline(always)]
const fn sat_u8_swar(lanes: u32) -> u32 {
    let hi = lanes & 0x0100_0100;
    let mask = hi - (hi >> 8);
    (lanes | mask) & 0x00FF_00FF
}

/// Composites premultiplied `src` scaled by `cov` (`0..=255`) over
/// premultiplied `dst` (both SexOS `0xAARRGGBB`) without integer divisions.
#[inline]
pub(crate) fn blend_premul_over(dst: u32, src: u32, cov: u32) -> u32 {
    if cov == 0 || src == 0 {
        return dst;
    }
    let cov = cov.min(255);
    let (src_rb, src_ag, sa) = if cov == 255 {
        let sa = src >> 24;
        if sa == 255 {
            return src;
        }
        (src & 0x00FF_00FF, (src >> 8) & 0x00FF_00FF, sa)
    } else {
        let s_rb = mul_div255_swar(src & 0x00FF_00FF, cov);
        let s_ag = mul_div255_swar((src >> 8) & 0x00FF_00FF, cov);
        let sa = s_ag >> 16;
        if sa >= 255 {
            return (255u32 << 24) | ((s_ag & 0xFF) << 8) | s_rb;
        }
        (s_rb, s_ag, sa)
    };

    let inv_a = 255 - sa;
    let dst_rb = mul_div255_swar(dst & 0x00FF_00FF, inv_a);
    let dst_ag = mul_div255_swar((dst >> 8) & 0x00FF_00FF, inv_a);

    let out_rb = sat_u8_swar(src_rb + dst_rb);
    let out_ag = sat_u8_swar(src_ag + dst_ag);
    (out_ag << 8) | out_rb
}

/// Fast full-coverage (`cov == 255`) blend for a pre-unpacked semi-transparent source.
#[inline(always)]
const fn blend_premul_over_const(dst: u32, src_rb: u32, src_ag: u32, inv_a: u32) -> u32 {
    let dst_rb = mul_div255_swar(dst & 0x00FF_00FF, inv_a);
    let dst_ag = mul_div255_swar((dst >> 8) & 0x00FF_00FF, inv_a);
    let out_rb = sat_u8_swar(src_rb + dst_rb);
    let out_ag = sat_u8_swar(src_ag + dst_ag);
    (out_ag << 8) | out_rb
}

/// Adaptive insertion sort for nearly-sorted `(x, dir)` intersection pairs (8 bytes
/// per element), falling back to `sort_unstable_by` when heavily unsorted to
/// guarantee O(n log n) worst-case and O(n) fast-path for coherent scanlines.
#[inline]
fn sort_intersections(xs: &mut [(f32, i32)]) {
    let n = xs.len();
    if n < 2 {
        return;
    }
    let mut shifts = 0usize;
    let limit = n.saturating_mul(4);
    for i in 1..n {
        let key = xs[i];
        if xs[i - 1].0 <= key.0 {
            continue;
        }
        let mut j = i;
        while j > 0 && xs[j - 1].0 > key.0 {
            xs[j] = xs[j - 1];
            j -= 1;
            shifts += 1;
        }
        xs[j] = key;
        if shifts > limit {
            xs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            return;
        }
    }
}

/// Adaptive insertion sort for active edge table ordering once per scanline row.
#[inline]
fn sort_active_edges(active: &mut [ActiveEdge]) {
    let n = active.len();
    if n < 2 {
        return;
    }
    let mut shifts = 0usize;
    let limit = n.saturating_mul(4);
    for i in 1..n {
        let key = active[i];
        if active[i - 1].x <= key.x {
            continue;
        }
        let mut j = i;
        while j > 0 && active[j - 1].x > key.x {
            active[j] = active[j - 1];
            j -= 1;
            shifts += 1;
        }
        active[j] = key;
        if shifts > limit {
            active.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
            return;
        }
    }
}

/// Rasterizes flattened closed polygons into a SexOS premultiplied `0xAARRGGBB`
/// pixel buffer with Y-bucketed Active Edge Table (AET) anti-aliased scanline fill.
pub fn fill_polygons(
    buf: &mut [u32],
    width: usize,
    height: usize,
    polygons: &[Vec<Point2D>],
    mode: FillMode,
    paint: PaintSource<'_>,
) {
    let Some(len) = width.checked_mul(height) else {
        return;
    };
    if len == 0 || buf.len() < len {
        return;
    }
    if let PaintSource::Solid(c) = paint {
        if c.a() == 0 {
            return;
        }
    }

    let mut edges: Vec<Edge> = Vec::new();
    let mut global_y_min = height as f32;
    let mut global_y_max = 0.0f32;
    let height_f = height as f32;

    for poly in polygons {
        let n = poly.len();
        if n < 3 {
            continue;
        }
        let mut p0 = poly[n - 1];
        for &p1 in poly {
            if p0.x.is_finite() && p0.y.is_finite() && p1.x.is_finite() && p1.y.is_finite() {
                let dy = p1.y - p0.y;
                if fabsf(dy) > 1.0e-6 {
                    let dx_dy = (p1.x - p0.x) / dy;
                    if dx_dy.is_finite() {
                        let (y_min, y_max, x_at_ymin, dir) = if p1.y > p0.y {
                            (p0.y, p1.y, p0.x, 1)
                        } else {
                            (p1.y, p0.y, p1.x, -1)
                        };
                        if y_max > 0.0 && y_min < height_f {
                            if y_min < global_y_min {
                                global_y_min = y_min;
                            }
                            if y_max > global_y_max {
                                global_y_max = y_max;
                            }
                            edges.push(Edge {
                                y_min,
                                y_max,
                                x_at_ymin,
                                dx_dy,
                                dir,
                            });
                        }
                    }
                }
            }
            p0 = p1;
        }
    }

    if edges.is_empty() {
        return;
    }

    let row_start = (floorf(global_y_min).max(0.0) as usize).min(height);
    let row_end = (ceilf(global_y_max).max(0.0) as usize).min(height);
    if row_start >= row_end {
        return;
    }

    // Build flat intrusive Y-bucket table (zero per-row heap allocations).
    let num_rows = row_end - row_start;
    let mut bucket_head: Vec<u32> = vec![u32::MAX; num_rows];
    let mut edge_next: Vec<u32> = vec![u32::MAX; edges.len()];
    let min_active_y = row_start as f32 + 0.5 / AA_SUBSAMPLES as f32;

    for (idx, e) in edges.iter().enumerate() {
        if e.y_max <= min_active_y {
            continue;
        }
        let first_row = (floorf(e.y_min).max(0.0) as usize).max(row_start);
        if first_row >= row_end {
            continue;
        }
        let b = first_row - row_start;
        edge_next[idx] = bucket_head[b];
        bucket_head[b] = idx as u32;
    }

    let mut active: Vec<ActiveEdge> = Vec::with_capacity(edges.len().min(64));
    let mut intersections: Vec<(f32, i32)> = Vec::with_capacity(edges.len().min(64));
    // O(1)-per-span coverage buffer: `(interior_delta, edge_partial_cov)` per pixel.
    // Total coverage at `px` is `(prefix_sum(delta[0..=px]) + edge_partial_cov[px])`.
    let mut row_cov: Vec<(i16, u16)> = vec![(0, 0); width + 1];
    let max_x = width as f32;

    const SUB_OFFSETS: [f32; AA_SUBSAMPLES] = [0.125, 0.375, 0.625, 0.875];

    for py in row_start..row_end {
        let py_f = py as f32;
        let y_sub0 = py_f + SUB_OFFSETS[0];

        // 1. Retire finished edges in-place (preserving X order) & update X at y_sub0.
        let mut write = 0usize;
        let mut active_sorted = true;
        let mut prev_ax = f32::NEG_INFINITY;
        for read in 0..active.len() {
            let mut e = active[read];
            if e.y_max > y_sub0 {
                let nx = e.x_at_ymin + (y_sub0 - e.y_min) * e.dx_dy;
                e.x = nx;
                if nx < prev_ax {
                    active_sorted = false;
                }
                prev_ax = nx;
                active[write] = e;
                write += 1;
            }
        }
        active.truncate(write);

        // 2. Activate edges entering on this scanline.
        let mut head = bucket_head[py - row_start];
        while head != u32::MAX {
            let idx = head as usize;
            let e = edges[idx];
            if e.y_max > y_sub0 {
                let nx = e.x_at_ymin + (y_sub0 - e.y_min) * e.dx_dy;
                if nx < prev_ax {
                    active_sorted = false;
                }
                prev_ax = nx;
                active.push(ActiveEdge {
                    x: nx,
                    y_min: e.y_min,
                    y_max: e.y_max,
                    x_at_ymin: e.x_at_ymin,
                    dx_dy: e.dx_dy,
                    dir: e.dir,
                });
            }
            head = edge_next[idx];
        }

        if active.len() < 2 {
            continue;
        }
        if !active_sorted {
            sort_active_edges(&mut active);
        }

        let mut row_min_x = width;
        let mut row_max_x = 0usize;

        for s in 0..AA_SUBSAMPLES {
            let y_sub = py_f + SUB_OFFSETS[s];
            let mut winding: i32 = 0;

            if s == 0 {
                // `active` is already sorted by exact `e.x` at `y_sub0`: walk directly!
                let mut inside = false;
                let mut span_start = 0.0f32;
                for e in &active {
                    if y_sub0 >= e.y_min && y_sub0 < e.y_max {
                        winding += e.dir;
                        let now_inside = match mode {
                            FillMode::NonZero => winding != 0,
                            FillMode::EvenOdd => (winding & 1) != 0,
                        };
                        if !inside && now_inside {
                            span_start = e.x;
                            inside = true;
                        } else if inside && !now_inside {
                            accumulate_span_diff(
                                &mut row_cov,
                                width,
                                max_x,
                                span_start,
                                e.x,
                                &mut row_min_x,
                                &mut row_max_x,
                            );
                            inside = false;
                        }
                    }
                }
            } else {
                intersections.clear();
                let mut sorted = true;
                let mut prev_x = f32::NEG_INFINITY;
                let mut has_right = false;
                for e in &active {
                    if y_sub >= e.y_min && y_sub < e.y_max {
                        let nx = e.x_at_ymin + (y_sub - e.y_min) * e.dx_dy;
                        if nx <= 0.0 {
                            winding += e.dir;
                        } else if nx < max_x {
                            if nx < prev_x {
                                sorted = false;
                            }
                            prev_x = nx;
                            intersections.push((nx, e.dir));
                        } else {
                            has_right = true;
                        }
                    }
                }
                if !sorted {
                    sort_intersections(&mut intersections);
                }

                let mut inside = match mode {
                    FillMode::NonZero => winding != 0,
                    FillMode::EvenOdd => (winding & 1) != 0,
                };
                let mut span_start = 0.0f32;

                for &(x, dir) in &intersections {
                    winding += dir;
                    let now_inside = match mode {
                        FillMode::NonZero => winding != 0,
                        FillMode::EvenOdd => (winding & 1) != 0,
                    };
                    if !inside && now_inside {
                        span_start = x;
                        inside = true;
                    } else if inside && !now_inside {
                        accumulate_span_diff(
                            &mut row_cov,
                            width,
                            max_x,
                            span_start,
                            x,
                            &mut row_min_x,
                            &mut row_max_x,
                        );
                        inside = false;
                    }
                }
                if inside && has_right {
                    accumulate_span_diff(
                        &mut row_cov,
                        width,
                        max_x,
                        span_start,
                        max_x,
                        &mut row_min_x,
                        &mut row_max_x,
                    );
                }
            }
        }

        if row_min_x >= row_max_x {
            continue;
        }
        // Clear any trailing closing delta placed at `row_max_x`.
        row_cov[row_max_x].0 = 0;

        let row_offset = py * width;
        let dst_slice = &mut buf[row_offset + row_min_x..row_offset + row_max_x];
        let cov_slice = &mut row_cov[row_min_x..row_max_x];
        let n = dst_slice.len();
        let mut interior_cov: i32 = 0;

        match paint {
            PaintSource::Solid(c) => {
                let solid = c.premultiplied();
                let sa = solid >> 24;
                if sa == 255 {
                    let mut i = 0usize;
                    while i < n {
                        let (d, e) = cov_slice[i];
                        if d == 0 && e == 0 {
                            if interior_cov >= 256 {
                                let start = i;
                                i += 1;
                                while i < n && cov_slice[i] == (0, 0) {
                                    i += 1;
                                }
                                dst_slice[start..i].fill(solid);
                            } else if interior_cov <= 0 {
                                i += 1;
                                while i < n && cov_slice[i] == (0, 0) {
                                    i += 1;
                                }
                            } else {
                                let cov8 = ((interior_cov as u32 * 255) + 128) >> 8;
                                dst_slice[i] = blend_premul_over(dst_slice[i], solid, cov8);
                                i += 1;
                            }
                        } else {
                            interior_cov += d as i32;
                            cov_slice[i] = (0, 0);
                            let cov = (interior_cov.max(0) as u32).saturating_add(e as u32);
                            if cov >= 256 {
                                dst_slice[i] = solid;
                            } else if cov > 0 {
                                let cov8 = ((cov * 255) + 128) >> 8;
                                dst_slice[i] = blend_premul_over(dst_slice[i], solid, cov8);
                            }
                            i += 1;
                        }
                    }
                } else {
                    let src_rb = solid & 0x00FF_00FF;
                    let src_ag = (solid >> 8) & 0x00FF_00FF;
                    let inv_a = 255 - sa;
                    for (dst_px, slot) in dst_slice.iter_mut().zip(cov_slice.iter_mut()) {
                        let (d, e) = *slot;
                        if d != 0 || e != 0 {
                            interior_cov += d as i32;
                            *slot = (0, 0);
                        }
                        let cov = (interior_cov.max(0) as u32).saturating_add(e as u32);
                        if cov == 0 {
                            continue;
                        }
                        if cov >= 256 {
                            *dst_px = blend_premul_over_const(*dst_px, src_rb, src_ag, inv_a);
                        } else {
                            let cov8 = ((cov * 255) + 128) >> 8;
                            *dst_px = blend_premul_over(*dst_px, solid, cov8);
                        }
                    }
                }
            }
            PaintSource::Linear(g) => {
                let sample_y = py_f + 0.5;
                let y_term = (sample_y - g.y0) * g.dy;
                let lut_premul = g.lut.premul.as_slice();
                let max_idx = lut_premul.len() - 1;
                let max_idx_f = max_idx as f32;
                let spread = g.spread;
                let x0 = g.x0;
                let dx = g.dx;
                let inv_len_sq = g.inv_len_sq;

                if spread == Spread::Pad {
                    for (i, (dst_px, slot)) in
                        dst_slice.iter_mut().zip(cov_slice.iter_mut()).enumerate()
                    {
                        let (d, e) = *slot;
                        if d != 0 || e != 0 {
                            interior_cov += d as i32;
                            *slot = (0, 0);
                        }
                        let cov = (interior_cov.max(0) as u32).saturating_add(e as u32);
                        if cov == 0 {
                            continue;
                        }
                        let px = (row_min_x + i) as f32 + 0.5;
                        let t = ((px - x0) * dx + y_term) * inv_len_sq;
                        let u = t.max(0.0).min(1.0);
                        let lut_idx = ((u * max_idx_f + 0.5) as usize).min(max_idx);
                        let src = lut_premul[lut_idx];
                        if cov >= 256 && (src >> 24) == 255 {
                            *dst_px = src;
                        } else {
                            let cov8 = ((cov.min(256) * 255) + 128) >> 8;
                            *dst_px = blend_premul_over(*dst_px, src, cov8);
                        }
                    }
                } else {
                    for (i, (dst_px, slot)) in
                        dst_slice.iter_mut().zip(cov_slice.iter_mut()).enumerate()
                    {
                        let (d, e) = *slot;
                        if d != 0 || e != 0 {
                            interior_cov += d as i32;
                            *slot = (0, 0);
                        }
                        let cov = (interior_cov.max(0) as u32).saturating_add(e as u32);
                        if cov == 0 {
                            continue;
                        }
                        let px = (row_min_x + i) as f32 + 0.5;
                        let t = ((px - x0) * dx + y_term) * inv_len_sq;
                        let u = apply_spread(t, spread);
                        let lut_idx = ((u * max_idx_f + 0.5) as usize).min(max_idx);
                        let src = lut_premul[lut_idx];
                        if cov >= 256 && (src >> 24) == 255 {
                            *dst_px = src;
                        } else {
                            let cov8 = ((cov.min(256) * 255) + 128) >> 8;
                            *dst_px = blend_premul_over(*dst_px, src, cov8);
                        }
                    }
                }
            }
            PaintSource::Radial(g) => {
                let sample_y = py_f + 0.5;
                for (i, (dst_px, slot)) in
                    dst_slice.iter_mut().zip(cov_slice.iter_mut()).enumerate()
                {
                    let (d, e) = *slot;
                    if d != 0 || e != 0 {
                        interior_cov += d as i32;
                        *slot = (0, 0);
                    }
                    let cov = (interior_cov.max(0) as u32).saturating_add(e as u32);
                    if cov == 0 {
                        continue;
                    }
                    let src = g.sample_premul_at((row_min_x + i) as f32 + 0.5, sample_y);
                    if cov >= 256 && (src >> 24) == 255 {
                        *dst_px = src;
                    } else {
                        let cov8 = ((cov.min(256) * 255) + 128) >> 8;
                        *dst_px = blend_premul_over(*dst_px, src, cov8);
                    }
                }
            }
        }
    }
}

/// O(1) span coverage accumulation using a difference array for full interior pixels
/// plus direct partial coverage at the left/right boundary pixels.
#[inline]
fn accumulate_span_diff(
    row_cov: &mut [(i16, u16)],
    width: usize,
    max_x: f32,
    raw_x0: f32,
    raw_x1: f32,
    row_min_x: &mut usize,
    row_max_x: &mut usize,
) {
    let x0 = raw_x0.max(0.0).min(max_x);
    let x1 = raw_x1.max(0.0).min(max_x);
    if x1 <= x0 {
        return;
    }

    // Both x0 and x1 are in [0.0, max_x], so truncating cast equals floorf()
    // without calling software libm::floorf.
    let ix0 = x0 as usize;
    let ix1 = x1 as usize;

    if ix0 >= width {
        return;
    }

    if ix0 < *row_min_x {
        *row_min_x = ix0;
    }
    let span_end = (ix1 + 1).min(width);
    if span_end > *row_max_x {
        *row_max_x = span_end;
    }

    if ix0 == ix1 {
        let frac = ((x1 - x0) * SUBSAMPLE_WEIGHT as f32 + 0.5) as u16;
        row_cov[ix0].1 = row_cov[ix0].1.saturating_add(frac);
        return;
    }

    // Left partial pixel
    let left_frac = (((ix0 + 1) as f32 - x0) * SUBSAMPLE_WEIGHT as f32 + 0.5) as u16;
    row_cov[ix0].1 = row_cov[ix0].1.saturating_add(left_frac);

    // Full interior pixels: O(1) difference-array endpoints!
    let mid_start = ix0 + 1;
    let mid_end = ix1.min(width);
    if mid_start < mid_end {
        row_cov[mid_start].0 += SUBSAMPLE_WEIGHT as i16;
        row_cov[mid_end].0 -= SUBSAMPLE_WEIGHT as i16;
    }

    // Right partial pixel
    if ix1 < width {
        let right_frac = ((x1 - ix1 as f32) * SUBSAMPLE_WEIGHT as f32 + 0.5) as u16;
        if right_frac > 0 {
            row_cov[ix1].1 = row_cov[ix1].1.saturating_add(right_frac);
        }
    }
}

/// Flattens `path` under `transform` with `tolerance` and fills it into `buf`.
#[allow(clippy::too_many_arguments)]
pub fn fill_path(
    buf: &mut [u32],
    width: usize,
    height: usize,
    path: &FastPath,
    transform: &Affine2D,
    tolerance: f32,
    mode: FillMode,
    paint: PaintSource<'_>,
) {
    let polys = path.flatten(transform, tolerance);
    fill_polygons(buf, width, height, &polys, mode, paint);
}

/// Stateful Canvas2D fast-path drawing context combining a [`TransformStack`],
/// a [`FastPath`], and scanline rasterization over a caller-owned buffer.
pub struct Canvas2DFast<'a> {
    buf: &'a mut [u32],
    width: usize,
    height: usize,
    transforms: TransformStack,
    path: FastPath,
    tolerance: f32,
}

impl<'a> Canvas2DFast<'a> {
    /// Creates a new fast Canvas2D context over `buf` (`width * height` pixels).
    pub fn new(buf: &'a mut [u32], width: usize, height: usize) -> Option<Self> {
        if width == 0 || height == 0 || buf.len() < width.checked_mul(height)? {
            return None;
        }
        Some(Self {
            buf,
            width,
            height,
            transforms: TransformStack::new(),
            path: FastPath::new(),
            tolerance: DEFAULT_FLATNESS_TOLERANCE,
        })
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn tolerance(&self) -> f32 {
        self.tolerance
    }

    #[inline]
    pub fn set_tolerance(&mut self, tolerance: f32) {
        if tolerance.is_finite() {
            self.tolerance = tolerance.max(1.0e-3);
        }
    }

    #[inline]
    pub fn pixels(&self) -> &[u32] {
        &self.buf[..self.width * self.height]
    }

    #[inline]
    pub fn pixels_mut(&mut self) -> &mut [u32] {
        &mut self.buf[..self.width * self.height]
    }

    #[inline]
    pub fn transforms(&self) -> &TransformStack {
        &self.transforms
    }

    #[inline]
    pub fn clear(&mut self, color: Color) {
        let word = color.premultiplied();
        self.buf[..self.width * self.height].fill(word);
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> Option<u32> {
        if x < self.width && y < self.height {
            Some(self.buf[y * self.width + x])
        } else {
            None
        }
    }

    pub fn save(&mut self) {
        self.transforms.save();
    }

    pub fn restore(&mut self) -> bool {
        self.transforms.restore()
    }

    pub fn translate(&mut self, tx: f32, ty: f32) {
        self.transforms.translate(tx, ty);
    }

    pub fn rotate(&mut self, radians: f32) {
        self.transforms.rotate(radians);
    }

    pub fn scale(&mut self, sx: f32, sy: f32) {
        self.transforms.scale(sx, sy);
    }

    pub fn begin_path(&mut self) {
        self.path.clear();
    }

    pub fn move_to(&mut self, x: f32, y: f32) {
        self.path.move_to(x, y);
    }

    pub fn line_to(&mut self, x: f32, y: f32) {
        self.path.line_to(x, y);
    }

    pub fn quadratic_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.path.quadratic_to(cx, cy, x, y);
    }

    pub fn cubic_to(&mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32) {
        self.path.cubic_to(c1x, c1y, c2x, c2y, x, y);
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.path.rect(x, y, w, h);
    }

    pub fn close_path(&mut self) {
        self.path.close_path();
    }

    pub fn fill(&mut self, mode: FillMode, paint: PaintSource<'_>) {
        let ctm = self.transforms.current();
        fill_path(
            self.buf,
            self.width,
            self.height,
            &self.path,
            &ctm,
            self.tolerance,
            mode,
            paint,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::FRAC_PI_2;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        fabsf(a - b) <= eps
    }

    #[test]
    fn transform_stack_save_restore_translate_rotate_scale() {
        let mut stack = TransformStack::new();
        assert_eq!(stack.depth(), 0);
        assert!(!stack.restore());

        stack.translate(10.0, 20.0);
        stack.save();
        assert_eq!(stack.depth(), 1);

        stack.rotate(FRAC_PI_2);
        stack.scale(2.0, 3.0);
        // Point (1, 0) -> scale (2, 0) -> rotate +90deg (0, 2) -> translate (10, 22).
        let p = stack.map_point(1.0, 0.0);
        assert!(approx(p.x, 10.0, 1e-4) && approx(p.y, 22.0, 1e-4), "{p:?}");

        // Inverse maps back to (1, 0).
        let inv = stack.current().invert().expect("invertible");
        let back = inv.transform_point(p);
        assert!(approx(back.x, 1.0, 1e-4) && approx(back.y, 0.0, 1e-4), "{back:?}");

        // Restore pops back to pure translation (10, 20).
        assert!(stack.restore());
        assert_eq!(stack.depth(), 0);
        let p2 = stack.map_point(1.0, 0.0);
        assert!(approx(p2.x, 11.0, 1e-4) && approx(p2.y, 20.0, 1e-4), "{p2:?}");
    }

    #[test]
    fn linear_and_radial_gradient_luts_and_spread() {
        let stops = [
            GradientStopFast::new(0.0, Color::rgb(255, 0, 0)),
            GradientStopFast::new(1.0, Color::rgb(0, 0, 255)),
        ];

        let lin = LinearGradientFast::new(0.0, 0.0, 100.0, 0.0, &stops, Spread::Pad);
        assert_eq!(lin.lut().len(), DEFAULT_LUT_SIZE);
        assert_eq!(lin.sample_at(-10.0, 0.0), Color::rgb(255, 0, 0));
        assert_eq!(lin.sample_at(120.0, 0.0), Color::rgb(0, 0, 255));
        let mid = lin.sample_at(50.0, 0.0);
        assert!((126..=129).contains(&mid.r()) && (126..=129).contains(&mid.b()), "{mid:?}");

        // Repeat & Reflect spread modes
        let rep = LinearGradientFast::new(0.0, 0.0, 10.0, 0.0, &stops, Spread::Repeat);
        let r_sample = rep.sample_at(15.0, 0.0); // t = 1.5 -> 0.5
        assert!((126..=129).contains(&r_sample.r()), "{r_sample:?}");

        let refl = LinearGradientFast::new(0.0, 0.0, 10.0, 0.0, &stops, Spread::Reflect);
        let f_sample = refl.sample_at(12.5, 0.0); // t = 1.25 -> reflected 0.75
        assert!((62..=66).contains(&f_sample.r()) && (189..=193).contains(&f_sample.b()), "{f_sample:?}");

        // Concentric radial gradient
        let rad = RadialGradientFast::simple(50.0, 50.0, 50.0, &stops, Spread::Pad);
        assert_eq!(rad.sample_at(50.0, 50.0), Color::rgb(255, 0, 0));
        assert_eq!(rad.sample_at(100.0, 50.0), Color::rgb(0, 0, 255));
        let r_mid = rad.sample_at(75.0, 50.0);
        assert!((126..=129).contains(&r_mid.r()) && (126..=129).contains(&r_mid.b()), "{r_mid:?}");

        // Two-circle radial gradient
        let two = RadialGradientFast::two_circle(40.0, 50.0, 5.0, 50.0, 50.0, 40.0, &stops, Spread::Pad);
        assert_eq!(two.sample_at(40.0, 50.0), Color::rgb(255, 0, 0));
        assert_eq!(two.sample_at(90.0, 50.0), Color::rgb(0, 0, 255));
    }

    #[test]
    fn adaptive_bezier_flattening_respects_tolerance() {
        let p0 = Point2D::new(0.0, 0.0);
        let p1 = Point2D::new(50.0, 100.0);
        let p2 = Point2D::new(100.0, 0.0);

        let mut coarse = Vec::new();
        flatten_quadratic(p0, p1, p2, 2.0, &mut coarse);
        let mut fine = Vec::new();
        flatten_quadratic(p0, p1, p2, 0.1, &mut fine);

        assert!(fine.len() > coarse.len(), "finer tolerance must emit more segments");
        assert_eq!(*fine.last().unwrap(), p2);

        // Verify every emitted point lies on the quadratic curve y = 2*x*(100-x)/100
        // (since x(t) = 100t and y(t) = 200*t*(1-t)).
        for pt in &fine {
            let t = pt.x / 100.0;
            let expected_y = 200.0 * t * (1.0 - t);
            assert!(approx(pt.y, expected_y, 1e-3), "{pt:?} vs {expected_y}");
        }

        // Cubic S-curve
        let c0 = Point2D::new(0.0, 0.0);
        let c1 = Point2D::new(30.0, 100.0);
        let c2 = Point2D::new(70.0, -100.0);
        let c3 = Point2D::new(100.0, 0.0);
        let mut cubic_coarse = Vec::new();
        flatten_cubic(c0, c1, c2, c3, 2.0, &mut cubic_coarse);
        let mut cubic_fine = Vec::new();
        flatten_cubic(c0, c1, c2, c3, 0.1, &mut cubic_fine);
        assert!(cubic_fine.len() > cubic_coarse.len());
        assert_eq!(*cubic_fine.last().unwrap(), c3);
    }

    #[test]
    fn scanline_fill_anti_aliases_diagonal_and_curves() {
        let (w, h) = (64, 64);
        let mut buf = vec![0u32; w * h];
        let mut ctx = Canvas2DFast::new(&mut buf, w, h).unwrap();
        ctx.clear(Color::BLACK);

        // Draw a red triangle with a diagonal hypotenuse.
        ctx.begin_path();
        ctx.move_to(10.0, 10.0);
        ctx.line_to(54.0, 10.0);
        ctx.line_to(10.0, 54.0);
        ctx.close_path();
        ctx.fill(FillMode::NonZero, PaintSource::Solid(Color::rgb(255, 0, 0)));

        // Deep inside triangle: solid red.
        assert_eq!(ctx.pixel(15, 15).unwrap(), Color::rgb(255, 0, 0).0);
        // Far outside: untouched black.
        assert_eq!(ctx.pixel(50, 50).unwrap(), Color::BLACK.0);
        // Pixel (31, 32) spans [31,32]x[32,33] which is bisected by x + y = 64 (~half red).
        let diag = ctx.pixel(31, 32).unwrap();
        let red = (diag >> 16) & 0xFF;
        assert!((110..=145).contains(&red), "diagonal pixel should be anti-aliased, got red={red}");
    }

    #[test]
    fn scanline_even_odd_creates_hole_and_gradient_fills_curved_shape() {
        let (w, h) = (80, 80);
        let mut buf = vec![0u32; w * h];
        let mut ctx = Canvas2DFast::new(&mut buf, w, h).unwrap();
        ctx.clear(Color::BLACK);

        // Concentric outer + inner rect with EvenOdd -> hollow square.
        ctx.begin_path();
        ctx.rect(10.0, 10.0, 60.0, 60.0);
        ctx.rect(25.0, 25.0, 30.0, 30.0);

        let grad = LinearGradientFast::new(
            10.0,
            10.0,
            70.0,
            10.0,
            &[
                GradientStopFast::new(0.0, Color::rgb(255, 0, 0)),
                GradientStopFast::new(1.0, Color::rgb(0, 0, 255)),
            ],
            Spread::Pad,
        );
        ctx.fill(FillMode::EvenOdd, PaintSource::Linear(&grad));

        // Center hole stays black.
        assert_eq!(ctx.pixel(40, 40).unwrap(), Color::BLACK.0);
        // Left rim is mostly red, right rim is mostly blue.
        let left = ctx.pixel(14, 40).unwrap();
        let right = ctx.pixel(65, 40).unwrap();
        assert!(((left >> 16) & 0xFF) > 200 && (left & 0xFF) < 60, "{left:08x}");
        assert!((right & 0xFF) > 200 && ((right >> 16) & 0xFF) < 60, "{right:08x}");

        // Fill a cubic-Bezier leaf with a radial gradient under a translated transform.
        ctx.clear(Color::BLACK);
        ctx.save();
        ctx.translate(40.0, 40.0);
        ctx.begin_path();
        ctx.move_to(0.0, -25.0);
        ctx.cubic_to(25.0, -25.0, 25.0, 25.0, 0.0, 25.0);
        ctx.cubic_to(-25.0, 25.0, -25.0, -25.0, 0.0, -25.0);
        ctx.close_path();

        let rad = RadialGradientFast::simple(
            40.0,
            40.0,
            25.0,
            &[
                GradientStopFast::new(0.0, Color::rgb(255, 255, 255)),
                GradientStopFast::new(1.0, Color::rgb(0, 128, 255)),
            ],
            Spread::Pad,
        );
        ctx.fill(FillMode::NonZero, PaintSource::Radial(&rad));
        ctx.restore();

        // Center is bright white; corner outside curve stays black.
        let center = ctx.pixel(40, 40).unwrap();
        assert!(((center >> 16) & 0xFF) > 240 && ((center >> 8) & 0xFF) > 240, "{center:08x}");
        assert_eq!(ctx.pixel(5, 5).unwrap(), Color::BLACK.0);
    }

    #[test]
    fn swar_blend_premul_over_is_bit_exact_against_integer_division() {
        fn textbook(dst: u32, src: u32, cov: u32) -> u32 {
            if cov == 0 || src == 0 {
                return dst;
            }
            let sa = (((src >> 24) & 0xFF) * cov + 127) / 255;
            let sr = (((src >> 16) & 0xFF) * cov + 127) / 255;
            let sg = (((src >> 8) & 0xFF) * cov + 127) / 255;
            let sb = ((src & 0xFF) * cov + 127) / 255;
            if sa >= 255 {
                return (255u32 << 24) | (sr.min(255) << 16) | (sg.min(255) << 8) | sb.min(255);
            }
            let inv_a = 255 - sa;
            let oa = (sa + (((dst >> 24) & 0xFF) * inv_a + 127) / 255).min(255);
            let or = (sr + (((dst >> 16) & 0xFF) * inv_a + 127) / 255).min(255);
            let og = (sg + (((dst >> 8) & 0xFF) * inv_a + 127) / 255).min(255);
            let ob = (sb + ((dst & 0xFF) * inv_a + 127) / 255).min(255);
            (oa << 24) | (or << 16) | (og << 8) | ob
        }

        // Exhaustive check on extreme + malformed non-premultiplied pairs across all cov 0..=255.
        let samples = [
            0x0000_0000u32,
            0xFFFF_FFFF,
            0xFF00_0000,
            0x00FF_FFFF, // malformed (RGB > A)
            0x80FF_80FF, // malformed
            0x8040_2010,
            0xFEFD_FCFB,
            0x0101_0101,
            0x7F7F_7F7F,
            0xC080_4020,
        ];
        for &dst in &samples {
            for &src in &samples {
                for cov in 0..=255u32 {
                    assert_eq!(
                        blend_premul_over(dst, src, cov),
                        textbook(dst, src, cov),
                        "mismatch dst={dst:08x} src={src:08x} cov={cov}"
                    );
                }
            }
        }
    }
}
