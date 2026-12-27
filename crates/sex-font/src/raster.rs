// SPDX-License-Identifier: GPL-3.0-only
//! Anti-aliased scan conversion of glyph outlines in integer arithmetic only.
//!
//! Each edge adds the signed area it covers to an accumulation buffer, one cell per
//! pixel; a running sum along each row then gives every pixel's exact coverage
//! (the signed-area accumulation method of font-rs and FreeType's "smooth"
//! rasterizer, written here in fixed point). Coordinates are in 1/256 pixel.
//! There is no allocation: the caller lends the buffers, so the same code runs in
//! a server with no heap and in a host test, with bit-identical results.

/// Fixed-point units per pixel for outline coordinates.
pub const FX: i32 = 256;
/// Accumulated value of a fully covered pixel.
const ONE: i32 = 1 << 16;

/// Exact branchless unsigned division by a runtime positive divisor `d >= 1`
/// using a precomputed Granlund-Montgomery reciprocal `(mul, shift)`.
///
/// Exact for every `0 <= n < 2^63` and every `1 <= d <= u32::MAX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FastDiv {
    mul: u64,
    shift: u32,
}

impl FastDiv {
    #[inline]
    pub(crate) const fn new(d: u64) -> Self {
        debug_assert!(d >= 1 && d <= u32::MAX as u64);
        let k = 63 - d.leading_zeros();
        if d.is_power_of_two() {
            Self {
                mul: 1u64 << 63,
                shift: 63 + k,
            }
        } else {
            let shift = 64 + k;
            let mul = (((1u128 << shift) + (d as u128) - 1) / (d as u128)) as u64;
            Self { mul, shift }
        }
    }

    #[inline(always)]
    pub(crate) const fn div_u64(self, n: u64) -> u64 {
        ((n as u128 * self.mul as u128) >> self.shift) as u64
    }

    #[inline(always)]
    pub(crate) const fn div_i64(self, n: i64) -> i64 {
        if n < 0 {
            -(self.div_u64(n.unsigned_abs()) as i64)
        } else {
            self.div_u64(n as u64) as i64
        }
    }

    /// Exact equivalent of `div_round(n, d)` for `d > 0`, where `half = (d >> 1) as u64`.
    #[inline(always)]
    pub(crate) const fn div_round_i64(self, n: i64, half: u64) -> i64 {
        if n < 0 {
            -(self.div_u64(n.unsigned_abs() + half) as i64)
        } else {
            self.div_u64(n as u64 + half) as i64
        }
    }
}

const fn build_quad_divs() -> [FastDiv; 65] {
    let mut table = [FastDiv::new(1); 65];
    let mut n = 1usize;
    while n <= 64 {
        table[n] = FastDiv::new((n * n) as u64);
        n += 1;
    }
    table
}

const fn build_cubic_divs() -> [FastDiv; 65] {
    let mut table = [FastDiv::new(1); 65];
    let mut n = 1usize;
    while n <= 64 {
        table[n] = FastDiv::new((n * n * n) as u64);
        n += 1;
    }
    table
}

const fn build_k4() -> [i64; 64] {
    let mut table = [0i64; 64];
    let mut k = 0usize;
    while k < 64 {
        let v = k as i64;
        table[k] = v * v * v * v;
        k += 1;
    }
    table
}

static QUAD_DIV: [FastDiv; 65] = build_quad_divs();
static CUBIC_DIV: [FastDiv; 65] = build_cubic_divs();
static K4: [i64; 64] = build_k4();

/// Accumulation cells needed for a `w` x `h` bitmap.
pub const fn scratch_len(w: usize, h: usize) -> usize { (w + 2) * h }

pub struct Raster<'a> {
    w: usize,
    h: usize,
    acc: &'a mut [i32],
}

impl<'a> Raster<'a> {
    /// A cleared raster over `acc`, which must hold `scratch_len(w, h)` cells.
    pub fn new(w: usize, h: usize, acc: &'a mut [i32]) -> Option<Self> {
        let acc = acc.get_mut(..scratch_len(w, h))?;
        acc.fill(0);
        Some(Self { w, h, acc })
    }

    /// One straight edge, in 1/256 pixel, y downwards.
    pub fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        if y0 == y1 { return; }
        let (dir, x0, y0, x1, y1) = if y0 < y1 { (1, x0, y0, x1, y1) } else { (-1, x1, y1, x0, y0) };
        let (top, bottom) = (y0.max(0), y1.min(self.h as i32 * FX));
        if top >= bottom { return; }

        let first_row = top >> 8;
        let last_row = (bottom - 1) >> 8;

        // Fast path 1: strictly vertical edge (common in stems) — zero divisions.
        if x0 == x1 {
            let right_edge = self.w as i32 * FX;
            let xc = x0.clamp(0, right_edge);
            let col = (xc >> 8) as usize;
            let mid = xc & 255;
            let stride = self.w + 2;
            if first_row == last_row {
                let dh = dir * (bottom - top);
                let right = dh * mid;
                let idx = first_row as usize * stride + col;
                self.acc[idx] += (dh << 8) - right;
                self.acc[idx + 1] += right;
                return;
            }
            // First row
            let y_next = (first_row + 1) << 8;
            let dh0 = dir * (y_next - top);
            let r0 = dh0 * mid;
            let idx0 = first_row as usize * stride + col;
            self.acc[idx0] += (dh0 << 8) - r0;
            self.acc[idx0 + 1] += r0;
            // Full interior rows: constant deposit per row.
            let d_full = dir * ONE;
            let r_full = (dir * mid) << 8;
            let l_full = d_full - r_full;
            for row in (first_row + 1)..last_row {
                let idx = row as usize * stride + col;
                self.acc[idx] += l_full;
                self.acc[idx + 1] += r_full;
            }
            // Last row
            let dh_last = dir * (bottom - (last_row << 8));
            let r_last = dh_last * mid;
            let idx_last = last_row as usize * stride + col;
            self.acc[idx_last] += (dh_last << 8) - r_last;
            self.acc[idx_last + 1] += r_last;
            return;
        }

        // Fast path 2: edge wholly within a single pixel row (0 divisions when unclipped).
        if first_row == last_row {
            let dy_tot = y1 as i64 - y0 as i64;
            let dx_tot = x1 as i64 - x0 as i64;
            let xa = if top == y0 {
                x0
            } else {
                (x0 as i64 + dx_tot * (top as i64 - y0 as i64) / dy_tot) as i32
            };
            let xb = if bottom == y1 {
                x1
            } else {
                (x0 as i64 + dx_tot * (bottom as i64 - y0 as i64) / dy_tot) as i32
            };
            self.clipped_span(first_row as usize, xa, xb, bottom - top, dir);
            return;
        }

        // Multi-row exact integer quotient+remainder DDA:
        // Provably bit-identical to `(x0 as i64 + (x1 as i64 - x0 as i64) * (y as i64 - y0 as i64) / (y1 as i64 - y0 as i64)) as i32`
        // at every scanline boundary `y = row * FX`, overflow-free for all `i32::MIN..=i32::MAX`,
        // with at most 2 divisions for the whole edge.
        let dy_tot = y1 as i64 - y0 as i64;
        let dx_tot = x1 as i64 - x0 as i64;
        let adx = dx_tot.unsigned_abs();
        let udy = dy_tot as u64;
        let neg = dx_tot < 0;
        let x_from_q = |q: u64| -> i32 {
            if neg {
                (x0 as i64 - q as i64) as i32
            } else {
                (x0 as i64 + q as i64) as i32
            }
        };

        let mut xa = if top == y0 {
            x0
        } else {
            x_from_q(adx * (top as i64 - y0 as i64) as u64 / udy)
        };
        let y_first_end = (first_row + 1) << 8;
        let num1 = adx * (y_first_end as i64 - y0 as i64) as u64;
        let mut q = num1 / udy;
        let mut rem = num1 % udy;
        let mut xb = x_from_q(q);
        self.clipped_span(first_row as usize, xa, xb, y_first_end - top, dir);

        if first_row + 1 < last_row {
            let step_num = adx << 8;
            let step_q = step_num / udy;
            let step_r = step_num % udy;
            for row in (first_row + 1)..last_row {
                xa = xb;
                q += step_q;
                rem += step_r;
                if rem >= udy {
                    rem -= udy;
                    q += 1;
                }
                xb = x_from_q(q);
                self.clipped_span(row as usize, xa, xb, FX, dir);
            }
        }

        xa = xb;
        let y_last_start = last_row << 8;
        xb = if bottom == y1 {
            x1
        } else {
            x_from_q(adx * (bottom as i64 - y0 as i64) as u64 / udy)
        };
        self.clipped_span(last_row as usize, xa, xb, bottom - y_last_start, dir);
    }

    /// A row's piece of an edge, split where it crosses the bitmap's left or right
    /// side, so each part keeps its own height and clamping moves only parts lying
    /// wholly outside, whose horizontal position no longer matters.
    #[inline]
    fn clipped_span(&mut self, row: usize, xa: i32, xb: i32, dy: i32, dir: i32) {
        let right_edge = self.w as i32 * FX;
        if (xa | xb) >= 0 && xa <= right_edge && xb <= right_edge {
            self.span_clamped(row, xa, xb, dy, dir);
            return;
        }
        // Visit the sides in the order the piece meets them, from `xa` towards `xb`.
        let sides = if xa <= xb { [0, right_edge] } else { [right_edge, 0] };
        let (mut from, mut left) = (xa, dy);
        for side in sides {
            if (from < side && side < xb) || (xb < side && side < from) {
                // The height from `from` to where the piece meets `side`.
                let h = (left as i64 * (side as i64 - from as i64) / (xb as i64 - from as i64)) as i32;
                self.span(row, from, side, h, dir);
                (from, left) = (side, left - h);
            }
        }
        self.span(row, from, xb, left, dir);
    }

    /// The part of an edge inside one pixel row: `dy` of height, from `xa` to `xb`.
    #[inline]
    fn span(&mut self, row: usize, xa: i32, xb: i32, dy: i32, dir: i32) {
        let right_edge = self.w as i32 * FX;
        // Left of the bitmap counts as its first column, right of it as past the last:
        // only the horizontal position of an edge matters to the running sum.
        self.span_clamped(row, xa.clamp(0, right_edge), xb.clamp(0, right_edge), dy, dir);
    }

    /// Like [`Self::span`], with `0 <= xa, xb <= self.w * FX` already guaranteed.
    #[inline]
    fn span_clamped(&mut self, row: usize, xa: i32, xb: i32, dy: i32, dir: i32) {
        let (lo, hi) = if xa <= xb { (xa, xb) } else { (xb, xa) };
        let base = row * (self.w + 2);
        let first = lo >> 8;
        let last = if hi > lo { (hi - 1) >> 8 } else { first };
        let acc = &mut self.acc[base..];
        if first == last {
            // Exact algebraic cancellation: `d = dir * dy * (ONE / FX) = (dir * dy) << 8`,
            // so `right = d * mid / FX == (dir * dy) * mid` with zero divisions.
            let dh = dir * dy;
            let mid = ((lo + hi) >> 1) - (first << 8);
            let right = dh * mid;
            let c = first as usize;
            acc[c] += (dh << 8) - right;
            acc[c + 1] += right;
            return;
        }
        // Across columns, the height divides in proportion to the width in each; the
        // last piece takes the remainder, so every edge deposits exactly `dy`.
        let width = (hi - lo) as i64;
        // First column: `[lo, (first + 1) * FX]`.
        let first_r = (first + 1) << 8;
        let h0 = (dy as i64 * (first_r - lo) as i64 / width) as i32;
        let mut used = h0;
        {
            let dh = dir * h0;
            let mid = ((lo + first_r) >> 1) - (first << 8);
            let right = dh * mid;
            let c = first as usize;
            acc[c] += (dh << 8) - right;
            acc[c + 1] += right;
        }
        // Interior full columns: every interior column has width `FX` and `mid == 128`.
        if first + 1 < last {
            let h_mid = (((dy as i64) << 8) / width) as i32;
            let dh = dir * h_mid;
            let half = dh << 7; // `dh * 128 == (dh << 8) - (dh << 7)`
            used += h_mid * (last - first - 1);
            for col in (first + 1)..last {
                let c = col as usize;
                acc[c] += half;
                acc[c + 1] += half;
            }
        }
        // Last column: `[last * FX, hi]` takes the remaining height.
        {
            let h_last = dy - used;
            let dh = dir * h_last;
            let last_l = last << 8;
            let mid = ((last_l + hi) >> 1) - last_l;
            let right = dh * mid;
            let c = last as usize;
            acc[c] += (dh << 8) - right;
            acc[c + 1] += right;
        }
    }

    /// A quadratic Bézier, flattened into enough lines to stay within a fraction of a pixel.
    pub fn quad(&mut self, p0: (i32, i32), p1: (i32, i32), p2: (i32, i32)) {
        let dd = (
            p0.0 as i64 - 2 * p1.0 as i64 + p2.0 as i64,
            p0.1 as i64 - 2 * p1.1 as i64 + p2.1 as i64,
        );
        let n = segments(dd.0.saturating_mul(dd.0).saturating_add(dd.1.saturating_mul(dd.1)));
        if n == 1 {
            self.line(p0.0, p0.1, p2.0, p2.1);
            return;
        }
        if n == 2 {
            let mx = div_round_pow2(p0.0 as i64 + 2 * p1.0 as i64 + p2.0 as i64, 2) as i32;
            let my = div_round_pow2(p0.1 as i64 + 2 * p1.1 as i64 + p2.1 as i64, 2) as i32;
            self.line(p0.0, p0.1, mx, my);
            self.line(mx, my, p2.0, p2.1);
            return;
        }
        let fdiv = QUAD_DIV[n as usize];
        let half = ((n as u64) * (n as u64)) >> 1;
        let mut prev = p0;
        for i in 1..n {
            let (a, b) = ((n - i) as i64, i as i64);
            let aa = a * a;
            let ab2 = 2 * a * b;
            let bb = b * b;
            let nx = fdiv.div_round_i64(aa * p0.0 as i64 + ab2 * p1.0 as i64 + bb * p2.0 as i64, half) as i32;
            let ny = fdiv.div_round_i64(aa * p0.1 as i64 + ab2 * p1.1 as i64 + bb * p2.1 as i64, half) as i32;
            self.line(prev.0, prev.1, nx, ny);
            prev = (nx, ny);
        }
        self.line(prev.0, prev.1, p2.0, p2.1);
    }

    /// A cubic Bézier (CFF and variable outlines), flattened likewise.
    pub fn cubic(&mut self, p0: (i32, i32), p1: (i32, i32), p2: (i32, i32), p3: (i32, i32)) {
        let d = |a: (i32, i32), b: (i32, i32), c: (i32, i32)| {
            let x = a.0 as i64 - 2 * b.0 as i64 + c.0 as i64;
            let y = a.1 as i64 - 2 * b.1 as i64 + c.1 as i64;
            x.saturating_mul(x).saturating_add(y.saturating_mul(y))
        };
        // A cubic bends up to 3/2 as far as its control polygon's second differences.
        let n = segments((d(p0, p1, p2).max(d(p1, p2, p3)).saturating_mul(9)) >> 2);
        if n == 1 {
            self.line(p0.0, p0.1, p3.0, p3.1);
            return;
        }
        let fdiv = CUBIC_DIV[n as usize];
        let half = ((n as u64) * (n as u64) * (n as u64)) >> 1;
        let mut prev = p0;
        for i in 1..n {
            let (a, b) = ((n - i) as i64, i as i64);
            let a2 = a * a;
            let b2 = b * b;
            let c0 = a2 * a;
            let c1 = 3 * a2 * b;
            let c2 = 3 * a * b2;
            let c3 = b2 * b;
            let nx = fdiv.div_round_i64(
                c0 * p0.0 as i64 + c1 * p1.0 as i64 + c2 * p2.0 as i64 + c3 * p3.0 as i64,
                half,
            ) as i32;
            let ny = fdiv.div_round_i64(
                c0 * p0.1 as i64 + c1 * p1.1 as i64 + c2 * p2.1 as i64 + c3 * p3.1 as i64,
                half,
            ) as i32;
            self.line(prev.0, prev.1, nx, ny);
            prev = (nx, ny);
        }
        self.line(prev.0, prev.1, p3.0, p3.1);
    }

    /// Coverage, 0 to 255, for each of the `w * h` pixels, row by row.
    pub fn finish(&self, out: &mut [u8]) { self.finish_into(out, false) }

    /// [`Raster::finish`] keeping the larger of this coverage and what `out` holds:
    /// the union of two drawings of an outline a fraction of a pixel apart, exact
    /// along straight edges (stem darkening uses it).
    pub fn finish_max(&self, out: &mut [u8]) { self.finish_into(out, true) }

    fn finish_into(&self, out: &mut [u8], keep_max: bool) {
        let stride = self.w + 2;
        if keep_max {
            for y in 0..self.h {
                let mut sum = 0i32;
                let row = &self.acc[y * stride..y * stride + self.w];
                let out_row = &mut out[y * self.w..(y + 1) * self.w];
                for (o, &cell) in out_row.iter_mut().zip(row.iter()) {
                    sum += cell;
                    let cover = sum.unsigned_abs().min(ONE as u32);
                    let v = ((cover * 255 + (ONE as u32 / 2)) >> 16) as u8;
                    if v > *o { *o = v; }
                }
            }
        } else {
            for y in 0..self.h {
                let mut sum = 0i32;
                let row = &self.acc[y * stride..y * stride + self.w];
                let out_row = &mut out[y * self.w..(y + 1) * self.w];
                for (o, &cell) in out_row.iter_mut().zip(row.iter()) {
                    sum += cell;
                    let cover = sum.unsigned_abs().min(ONE as u32);
                    *o = ((cover * 255 + (ONE as u32 / 2)) >> 16) as u8;
                }
            }
        }
    }
}

#[inline(always)]
const fn div_round_pow2(n: i64, shift: u32) -> i64 {
    let half = 1i64 << (shift - 1);
    if n < 0 {
        -(((-n) + half) >> shift)
    } else {
        (n + half) >> shift
    }
}

/// Lines for a curve whose second difference has squared length `devsq` (1/256 px
/// units): the deviation from a chord falls with the square of the segment count,
/// so a quarter-power keeps the error near a tenth of a pixel.
///
/// Uses the exact identity `floor(isqrt(isqrt(v))) == max { k : k^4 <= v }` so
/// segment count selection executes with zero integer divisions.
#[inline]
fn segments(devsq: i64) -> i32 {
    if devsq <= 0 {
        return 1;
    }
    let v = 3 * (devsq >> 16);
    if v == 0 { return 1; }
    if v < 16 { return 2; }
    if v < 81 { return 3; }
    if v < 256 { return 4; }
    if v >= K4[63] { return 64; }
    // Binary search largest `k in 4..63` with `K4[k] <= v`.
    let mut lo = 4usize;
    let mut hi = 63usize;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if K4[mid] <= v {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (1 + lo) as i32
}

/// Division rounding half away from zero.
pub fn div_round(n: i64, d: i64) -> i64 {
    if (n < 0) != (d < 0) { (n - d / 2) / d } else { (n + d / 2) / d }
}

/// Exact division-free `((n + 127) / 255)` for all `0 <= n <= 65_025`.
#[inline(always)]
const fn div_255_round(n: u32) -> u32 {
    let t = n + 128;
    (t + (t >> 8)) >> 8
}

/// Exact division-free `((v * (255 - v) * s) + 32_512) / 65_025` for all
/// `v in 0..=255` and `s in 0..=255`.
#[inline(always)]
const fn div_65025_round(v: u32, s: u32) -> u32 {
    let t = v * (255 - v) * s + 32_512;
    ((t as u64 * 0x0102_0305u64) >> 40) as u32
}

/// Subtle Apple CoreText-style in-place coverage stem darkening for small UI glyphs.
///
/// Warms partially covered stem pixels (`0 < v < 255`) toward adjacent horizontal
/// stems by `strength / 255` (typically ~16..20 for ~6–8% weight gain at <=16 px)
/// while keeping zero exterior pixels strictly zero (no edge halo or width bloat).
pub fn stem_darken_coverage(w: usize, h: usize, out: &mut [u8], strength: u8) {
    if strength == 0 || w == 0 || h == 0 || out.len() < w * h {
        return;
    }
    let s = strength as u32;
    let last_x = w - 1;
    for y in 0..h {
        let row = &mut out[y * w..(y + 1) * w];
        let mut prev_left = 0u8;
        for x in 0..last_x {
            let v = row[x];
            if v > 0 && v < 255 {
                let right = row[x + 1];
                let max_h = prev_left.max(right);
                // Branchless: `saturating_sub` yields 0 when `max_h <= v`, and `div_255_round(0) == 0`.
                let edge_boost = div_255_round(max_h.saturating_sub(v) as u32 * s);
                // Subtle midtone stroke lift for 1px hairline stems.
                let core_boost = div_65025_round(v as u32, s);
                let boost = edge_boost.max(core_boost);
                row[x] = v.saturating_add(boost.min(255) as u8);
            }
            prev_left = v;
        }
        // Final column (`right == 0`).
        let v = row[last_x];
        if v > 0 && v < 255 {
            let edge_boost = div_255_round(prev_left.saturating_sub(v) as u32 * s);
            let core_boost = div_65025_round(v as u32, s);
            let boost = edge_boost.max(core_boost);
            row[last_x] = v.saturating_add(boost.min(255) as u8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x0: i32, y0: i32, x1: i32, y1: i32, w: usize, h: usize) -> [u8; 64] {
        let mut acc = [0; scratch_len(8, 8)];
        let mut r = Raster::new(w, h, &mut acc).unwrap();
        r.line(x0, y0, x1, y0); r.line(x1, y0, x1, y1); r.line(x1, y1, x0, y1); r.line(x0, y1, x0, y0);
        let mut out = [0; 64];
        r.finish(&mut out[..w * h]);
        out
    }

    #[test]
    fn whole_pixel_square_is_solid_and_nothing_else() {
        let out = square(2 * FX, 2 * FX, 5 * FX, 6 * FX, 8, 8);
        for y in 0..8 { for x in 0..8 {
            let inside = (2..5).contains(&x) && (2..6).contains(&y);
            assert_eq!(out[y * 8 + x], if inside { 255 } else { 0 }, "{x},{y}");
        }}
    }

    #[test]
    fn half_pixel_edges_are_half_covered() {
        let out = square(FX / 2, FX / 2, 3 * FX + FX / 2, 2 * FX, 8, 8);
        assert_eq!(out[0], 64); // a quarter of the corner pixel
        assert_eq!(out[1], 128); // top edge: half
        assert_eq!(out[8], 128); // left edge: half
        assert_eq!(out[9], 255);
        assert_eq!(out[3], 64); // top right corner
        assert_eq!(out[8 + 3], 128); // right edge
        assert_eq!(out[8 + 4], 0);
    }

    #[test]
    fn winding_direction_does_not_matter_and_clipping_is_safe() {
        let a = square(FX, FX, 4 * FX, 4 * FX, 8, 8);
        let b = square(4 * FX, 4 * FX, FX, FX, 8, 8);
        assert_eq!(a, b);
        // Far outside on every side: clamped, no panic, the visible part is solid.
        let c = square(-40 * FX, -40 * FX, 40 * FX, 40 * FX, 8, 8);
        assert!(c.iter().all(|v| *v == 255));
    }

    #[test]
    fn edges_crossing_the_sides_keep_their_area() {
        // (-1, 0), (1, 1), (1, 0) in pixels over a 1x1 bitmap: three quarters inside.
        let mut acc = [0; scratch_len(1, 1)];
        let mut r = Raster::new(1, 1, &mut acc).unwrap();
        r.line(-FX, 0, FX, FX); r.line(FX, FX, FX, 0); r.line(FX, 0, -FX, 0);
        let mut out = [0; 1];
        r.finish(&mut out);
        assert_eq!(out[0], 191);
        // Mirrored across the right side.
        let mut acc = [0; scratch_len(1, 1)];
        let mut r = Raster::new(1, 1, &mut acc).unwrap();
        r.line(2 * FX, 0, 0, FX); r.line(0, FX, 0, 0); r.line(0, 0, 2 * FX, 0);
        r.finish(&mut out);
        assert_eq!(out[0], 191);
    }

    #[test]
    fn diagonal_triangle_covers_half_the_box() {
        let mut acc = [0; scratch_len(8, 8)];
        let mut r = Raster::new(8, 8, &mut acc).unwrap();
        r.line(0, 0, 8 * FX, 8 * FX); r.line(8 * FX, 8 * FX, 0, 8 * FX); r.line(0, 8 * FX, 0, 0);
        let mut out = [0; 64];
        r.finish(&mut out);
        let total: u32 = out.iter().map(|v| *v as u32).sum();
        assert!((total as i32 - 32 * 255).abs() <= 8, "{total}");
        for i in 0..8 { assert_eq!(out[i * 8 + i], 128); }
    }

    #[test]
    fn stem_darken_coverage_warms_edges_without_zero_halo() {
        let mut out = [0, 96, 255, 96, 0, 0, 128, 128, 0, 0];
        let orig = out;
        stem_darken_coverage(5, 2, &mut out, 20);
        assert_eq!(out[0], 0);
        assert_eq!(out[4], 0);
        assert_eq!(out[2], 255);
        assert!(out[1] > orig[1]);
        assert!(out[3] > orig[3]);
        assert!(out[6] > orig[6]);
    }
}
