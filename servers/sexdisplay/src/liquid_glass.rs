// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Integer / Fixed-Point Liquid-Glass Blur & SDF Drop Shadows for SexDisplay
//! (`#![no_std]` + `alloc`, zero floating-point — `+soft-float` safe).
//!
//! Provides two core visual primitives for SexOS's desktop compositor:
//!
//! 1. **Dual-Kawase Frosted Liquid-Glass Blur**
//!    - [`dual_kawase_downsample`]: 5-tap integer downsample kernel (center weight 4,
//!      four diagonal taps weight 1, sum 8) with clamped borders.
//!    - [`dual_kawase_upsample`]: 8-tap integer upsample kernel (four cardinal taps
//!      at `2*offset` weight 1, four diagonal taps at `offset` weight 2, sum 12)
//!      with clamped borders.
//!    - [`apply_liquid_glass_panel`]: Multi-pass (`1..=4`) Kawase pyramid over a
//!      panel region with framebuffer-clamped halo, frosted tint alpha blend,
//!      optional rounded-rect SDF antialiasing, subtle specular rim, and
//!      deterministic integer spatial dither/grain.
//!
//! 2. **Signed Distance Field (SDF) Rounded-Rectangle Drop Shadow**
//!    - [`sdf_rounded_rect_q8`]: Exact Q8.8 fixed-point (`1 px = 256`) signed
//!      distance to a rounded rectangle using exact integer `isqrt_rounded_u64`
//!      for corner arcs (bit-exact 4-way mirror symmetry).
//!    - [`render_sdf_drop_shadow`]: Smooth Q16 cubic-Hermite (`smoothstep`)
//!      alpha ramp with exact corner radius, spread, blur radius, offset, and
//!      optional interior clipping.

use alloc::vec::Vec;

/// Fixed-point scale for SDF distances: `1.0 px = 256` (Q8.8).
pub const SDF_Q8_ONE: i32 = 256;
/// Half-pixel in Q8.8 fixed-point (`0.5 px = 128`).
pub const SDF_Q8_HALF: i32 = 128;
/// Minimum Dual-Kawase pyramid pass count.
pub const MIN_KAWASE_PASSES: u8 = 1;
/// Maximum Dual-Kawase pyramid pass count.
pub const MAX_KAWASE_PASSES: u8 = 4;

/// Axis-aligned panel rectangle in framebuffer pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlassPanelRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl GlassPanelRect {
    /// Constructs a new panel rectangle.
    #[inline]
    pub const fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns `true` if either dimension is zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Clips this rectangle to `[0, fb_w) x [0, fb_h)`, returning `(x0, y0, w, h)`
    /// or `None` if completely outside or empty.
    #[inline]
    pub fn clip_to(&self, fb_w: usize, fb_h: usize) -> Option<(usize, usize, usize, usize)> {
        if self.is_empty() || fb_w == 0 || fb_h == 0 {
            return None;
        }
        let x0 = self.x.max(0) as i64;
        let y0 = self.y.max(0) as i64;
        let x1 = ((self.x as i64) + (self.width as i64)).min(fb_w as i64);
        let y1 = ((self.y as i64) + (self.height as i64)).min(fb_h as i64);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some((
            x0 as usize,
            y0 as usize,
            (x1 - x0) as usize,
            (y1 - y0) as usize,
        ))
    }
}

/// Configuration for [`apply_liquid_glass_panel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiquidGlassConfig {
    /// Number of Dual-Kawase downsample/upsample passes (clamped to `1..=4`).
    pub passes: u8,
    /// Sampling tap offset in pixels (clamped to `1..=4`).
    pub offset: u8,
    /// Frosted tint color in `0xAARRGGBB`; top byte is tint blend alpha (`0..=255`).
    pub tint_argb: u32,
    /// Corner radius in pixels (`0` for sharp rectangle, `> 0` for SDF-antialiased corners).
    pub corner_radius: u32,
    /// Deterministic spatial dither/grain amplitude (`0..=12`, `0` disables grain).
    pub dither_strength: u8,
    /// Deterministic seed for integer spatial grain hash.
    pub dither_seed: u32,
    /// Subtle 1px inner specular rim highlight alpha (`0..=255`, `0` disables).
    pub specular_rim_alpha: u8,
}

impl LiquidGlassConfig {
    /// Standard dark frosted liquid-glass preset.
    #[inline]
    pub const fn frosted_dark(tint_argb: u32) -> Self {
        Self {
            passes: 2,
            offset: 1,
            tint_argb,
            corner_radius: 12,
            dither_strength: 3,
            dither_seed: 0x5E4D_1A55,
            specular_rim_alpha: 24,
        }
    }

    /// Standard light frosted liquid-glass preset.
    #[inline]
    pub const fn frosted_light(tint_argb: u32) -> Self {
        Self {
            passes: 2,
            offset: 1,
            tint_argb,
            corner_radius: 12,
            dither_strength: 2,
            dither_seed: 0x5E4D_1A55,
            specular_rim_alpha: 36,
        }
    }
}

/// Configuration for [`render_sdf_drop_shadow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DropShadowConfig {
    /// Exact corner radius of the shadow-casting rounded rectangle (in pixels).
    pub corner_radius: u32,
    /// Expansion (`> 0`) or contraction (`< 0`) of the shadow silhouette (in pixels).
    pub spread_px: i32,
    /// Softness / falloff radius in pixels (`0` = crisp 1px-AA shadow).
    pub blur_radius: u32,
    /// Horizontal offset from the panel in pixels.
    pub offset_x: i32,
    /// Vertical offset from the panel in pixels.
    pub offset_y: i32,
    /// Shadow color in `0x00RRGGBB` (typically `0x0000_0000`).
    pub color_rgb: u32,
    /// Peak shadow opacity (`0..=255`).
    pub max_alpha: u8,
    /// When `true`, skips shading pixels strictly inside the un-offset panel rect.
    pub clip_interior: bool,
}

impl DropShadowConfig {
    /// Elevated window/popover drop shadow preset.
    #[inline]
    pub const fn elevated_panel(corner_radius: u32) -> Self {
        Self {
            corner_radius,
            spread_px: 0,
            blur_radius: 16,
            offset_x: 0,
            offset_y: 8,
            color_rgb: 0x0000_0000,
            max_alpha: 112,
            clip_interior: false,
        }
    }
}

/// Reusable ping-pong scratch buffers for Dual-Kawase liquid-glass passes,
/// eliminating per-panel heap allocations across repeated frames and panels.
#[derive(Clone, Debug, Default)]
pub struct LiquidGlassScratch {
    buf_a: Vec<u32>,
    buf_b: Vec<u32>,
}

impl LiquidGlassScratch {
    /// Creates an empty scratch pair (zero initial heap allocation).
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf_a: Vec::new(),
            buf_b: Vec::new(),
        }
    }

    /// Creates a scratch pair pre-sized for a `max_w x max_h` region (including blur halo).
    pub fn with_capacity(max_w: usize, max_h: usize) -> Self {
        let cap_a = max_w.saturating_mul(max_h);
        let cap_b = max_w.div_ceil(2).saturating_mul(max_h.div_ceil(2));
        Self {
            buf_a: Vec::with_capacity(cap_a),
            buf_b: Vec::with_capacity(cap_b),
        }
    }

    /// Ensures `buf_a` has at least `len_a` elements and `buf_b` has at least `len_b` elements.
    #[inline]
    fn ensure_sizes(&mut self, len_a: usize, len_b: usize) {
        if self.buf_a.len() < len_a {
            self.buf_a.resize(len_a, 0);
        }
        if self.buf_b.len() < len_b {
            self.buf_b.resize(len_b, 0);
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-integer helpers
// ---------------------------------------------------------------------------

/// Straight-alpha integer blend of `fg_rgb` at opacity `alpha` over `bg_argb`.
/// Preserves destination alpha or sets `0xFF` if opaque.
///
/// Uses 2-lane SWAR (`RB` and `AG`) with bit-exact zero-division `div255`
/// (`(t + (t >> 8)) >> 8` for `t = v + 128`, exact for all `v in 0..=65_025`).
#[inline]
pub const fn blend_rgb_over(bg_argb: u32, fg_rgb: u32, alpha: u8) -> u32 {
    if alpha == 0 {
        return bg_argb;
    }
    if alpha == 255 {
        return 0xFF00_0000 | (fg_rgb & 0x00FF_FFFF);
    }
    let a = alpha as u32;
    let inv = 255 - a;
    let fg_rb_bias = (fg_rgb & 0x00FF_00FF) * a + 0x0080_0080;
    let fg_ag_bias = (0x00FF_0000 | ((fg_rgb >> 8) & 0xFF)) * a + 0x0080_0080;
    blend_rgb_over_pre(bg_argb, inv, fg_rb_bias, fg_ag_bias)
}

/// Pre-multiplied-foreground SWAR helper for constant `(fg_rgb, alpha)` spans (`alpha in 1..=254`).
#[inline(always)]
const fn blend_rgb_over_pre(bg_argb: u32, inv: u32, fg_rb_bias: u32, fg_ag_bias: u32) -> u32 {
    let t_rb = (bg_argb & 0x00FF_00FF) * inv + fg_rb_bias;
    let t_ag = ((bg_argb >> 8) & 0x00FF_00FF) * inv + fg_ag_bias;
    let out_rb = ((t_rb + ((t_rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let out_ag = (t_ag + ((t_ag >> 8) & 0x00FF_00FF)) & 0xFF00_FF00;
    out_ag | out_rb
}

/// Deterministic integer spatial hash (SplitMix32-style) returning a signed
/// dither offset in `[-strength, +strength]` with zero mean (branchless, zero division).
#[inline]
pub const fn deterministic_grain_delta(x: u32, y: u32, seed: u32, strength: u8) -> i32 {
    if strength == 0 {
        return 0;
    }
    let h = x
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(y.wrapping_mul(0x85EB_CA77))
        .wrapping_add(seed.wrapping_mul(0xC2B2_AE3D));
    grain_delta_from_mixed_hash(h, strength as u32)
}

/// Branchless SplitMix32 finalizer + exact truncating `/ 255` grain delta from
/// pre-accumulated coordinate hash `x*C1 + y*C2 + seed*C3`.
#[inline(always)]
const fn grain_delta_from_mixed_hash(mut h: u32, strength: u32) -> i32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    // Triangular-ish TPDF distribution from two 8-bit lanes; branchless sign-magnitude
    // exact truncating `/ 255` via `((|diff| * strength + 1) + ((...) >> 8)) >> 8`.
    let n1 = (h & 0xFF) as i32;
    let n2 = ((h >> 8) & 0xFF) as i32;
    let diff = n1 - n2;
    let sign = diff >> 31;
    let mag = ((diff ^ sign) - sign) as u32;
    let t = mag * strength + 1;
    let q = ((t + (t >> 8)) >> 8) as i32;
    (q ^ sign) - sign
}

/// Clamps an `i32` channel value into `0..=255` in `const fn`.
#[inline(always)]
const fn clamp_u8(v: i32) -> u32 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u32
    }
}

/// Applies a signed integer offset to each RGB channel of `argb`, clamping to `0..=255`
/// (branchless: avoids unpredictable ~30% `delta == 0` mispredictions).
#[inline(always)]
const fn apply_grain_to_argb(argb: u32, delta: i32) -> u32 {
    let a = argb & 0xFF00_0000;
    let r = clamp_u8(((argb >> 16) & 0xFF) as i32 + delta);
    let g = clamp_u8(((argb >> 8) & 0xFF) as i32 + delta);
    let b = clamp_u8((argb & 0xFF) as i32 + delta);
    a | (r << 16) | (g << 8) | b
}

/// Exact integer square root rounded to the nearest integer (`round(sqrt(n))`),
/// pure integer binary algorithm (zero floating-point).
#[inline]
pub const fn isqrt_rounded_u64(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    // Bit-by-bit exact floor(sqrt(n)).
    let mut x = n;
    let mut res = 0u64;
    let mut bit = 1u64 << 62;
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        if x >= res + bit {
            x -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    // Round to nearest: if remainder `x > res`, then `(res + 0.5)^2 = res^2 + res + 0.25 < n`.
    if x > res {
        res + 1
    } else {
        res
    }
}

// ---------------------------------------------------------------------------
// Dual-Kawase Frosted Blur (Pure Integer)
// ---------------------------------------------------------------------------

/// 2-channel SWAR Dual-Kawase 5-tap downsample pixel kernel `(4*c + tl + tr + bl + br + 4) >> 3`.
#[inline(always)]
const fn kawase_down_pixel(c: u32, tl: u32, tr: u32, bl: u32, br: u32) -> u32 {
    const MASK: u32 = 0x00FF_00FF;
    let rb = ((c & MASK) << 2)
        + (tl & MASK)
        + (tr & MASK)
        + (bl & MASK)
        + (br & MASK)
        + 0x0004_0004;
    let ag = (((c >> 8) & MASK) << 2)
        + ((tl >> 8) & MASK)
        + ((tr >> 8) & MASK)
        + ((bl >> 8) & MASK)
        + ((br >> 8) & MASK)
        + 0x0004_0004;
    ((rb >> 3) & MASK) | ((ag << 5) & 0xFF00_FF00)
}

/// 2-channel SWAR Dual-Kawase 8-tap upsample pixel kernel
/// `(l + r + t + b + 2*(tl + tr + bl + br) + 6) / 12` via exact reciprocal `* 5462 >> 16`.
///
/// Proof of 0-LSB exactness: max channel sum is `12 * 255 + 6 = 3066`. Writing `s = 12*q + r`
/// (`q <= 255, r <= 11`), `5462 * 12 = 65536 + 8` and `5462 * 11 + 8 * 255 = 62122 < 65536`,
/// so `(s * 5462) >> 16 == s / 12` for every `s in 0..=3066`.
#[inline(always)]
const fn kawase_up_pixel(
    l: u32,
    r_tap: u32,
    t: u32,
    b_tap: u32,
    tl: u32,
    tr: u32,
    bl: u32,
    br: u32,
) -> u32 {
    const MASK: u32 = 0x00FF_00FF;
    let rb_card = (l & MASK) + (r_tap & MASK) + (t & MASK) + (b_tap & MASK);
    let rb_diag = (tl & MASK) + (tr & MASK) + (bl & MASK) + (br & MASK);
    let rb = rb_card + (rb_diag << 1) + 0x0006_0006;

    let ag_card = ((l >> 8) & MASK)
        + ((r_tap >> 8) & MASK)
        + ((t >> 8) & MASK)
        + ((b_tap >> 8) & MASK);
    let ag_diag = ((tl >> 8) & MASK)
        + ((tr >> 8) & MASK)
        + ((bl >> 8) & MASK)
        + ((br >> 8) & MASK);
    let ag = ag_card + (ag_diag << 1) + 0x0006_0006;

    let r = ((rb >> 16) * 5462) & 0x00FF_0000;
    let b = ((rb & 0xFFFF) * 5462) >> 16;
    let a = (((ag >> 16) * 5462) << 8) & 0xFF00_0000;
    let g = (((ag & 0xFFFF) * 5462) >> 8) & 0x0000_FF00;
    a | r | g | b
}

/// Dual-Kawase 5-tap integer downsample pass with clamped borders.
///
/// Kernel weights (sum = 8):
/// - Center `(sx, sy)`: weight 4
/// - Four diagonal taps `(sx ± off, sy ± off)`: weight 1 each
///
/// Safe on zero-size and `1x1` buffers (no-op if any dimension is 0 or slice is
/// shorter than `w * h`).
pub fn dual_kawase_downsample(
    src: &[u32],
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_w: usize,
    dst_h: usize,
    offset: usize,
) {
    if src_w == 0
        || src_h == 0
        || dst_w == 0
        || dst_h == 0
        || src.len() < src_w.saturating_mul(src_h)
        || dst.len() < dst_w.saturating_mul(dst_h)
    {
        return;
    }
    let off = offset.max(1);
    let max_x = src_w - 1;
    let max_y = src_h - 1;
    let hi_x = src_w.saturating_sub(off);

    // Exact division-free vertical coordinate stepper: sy = (dy * src_h + src_h/2) / dst_h.
    let y_step_q = src_h / dst_h;
    let y_step_r = src_h % dst_h;
    let mut sy_q = (src_h / 2) / dst_h;
    let mut sy_r = (src_h / 2) % dst_h;

    // Pyramid 2x fast path: when `src_w == 2*dst_w` (`sx = 2*dx + 1`) or
    // `src_w == 2*dst_w - 1` (`sx = 2*dx`), horizontal stepping needs zero remainders.
    let is_2x_w = src_w == dst_w.saturating_mul(2) || src_w == dst_w.saturating_mul(2) - 1;
    let x_step_q = src_w / dst_w;
    let x_step_r = src_w % dst_w;
    let x_init_q = (src_w / 2) / dst_w;
    let x_init_r = (src_w / 2) % dst_w;

    for dy in 0..dst_h {
        let sy = sy_q.min(max_y);
        let sy_up = sy.saturating_sub(off);
        let sy_dn = (sy + off).min(max_y);
        let row_c = &src[sy * src_w..(sy + 1) * src_w];
        let row_up = &src[sy_up * src_w..(sy_up + 1) * src_w];
        let row_dn = &src[sy_dn * src_w..(sy_dn + 1) * src_w];
        let dst_row = &mut dst[dy * dst_w..(dy + 1) * dst_w];

        if is_2x_w {
            let sx0 = usize::from(src_w == dst_w.saturating_mul(2));
            let inner_dx0 = off.saturating_sub(sx0).div_ceil(2).min(dst_w);
            // Require `sx + off + 1 < src_w` so `chunks_exact(2)` over all 5 equal-length
            // tap slices stays strictly in bounds with zero per-pixel bounds checks.
            let inner_dx1 = if src_w > off + sx0 + 1 {
                ((src_w - off - sx0 - 1) / 2).min(dst_w)
            } else {
                0
            }
            .max(inner_dx0);

            for dx in 0..inner_dx0 {
                let sx = (sx0 + (dx << 1)).min(max_x);
                let lx = sx.saturating_sub(off);
                let rx = (sx + off).min(max_x);
                dst_row[dx] = kawase_down_pixel(
                    row_c[sx],
                    row_up[lx],
                    row_up[rx],
                    row_dn[lx],
                    row_dn[rx],
                );
            }
            if inner_dx0 < inner_dx1 {
                let n = inner_dx1 - inner_dx0;
                let s_start = sx0 + (inner_dx0 << 1);
                let span2 = n << 1;
                let s_c = &row_c[s_start..s_start + span2];
                let s_ul = &row_up[s_start - off..s_start - off + span2];
                let s_ur = &row_up[s_start + off..s_start + off + span2];
                let s_dl = &row_dn[s_start - off..s_start - off + span2];
                let s_dr = &row_dn[s_start + off..s_start + off + span2];
                let out = &mut dst_row[inner_dx0..inner_dx1];
                for i in 0..n {
                    let j = i << 1;
                    out[i] = kawase_down_pixel(s_c[j], s_ul[j], s_ur[j], s_dl[j], s_dr[j]);
                }
            }
            for dx in inner_dx1..dst_w {
                let sx = (sx0 + (dx << 1)).min(max_x);
                let lx = sx.saturating_sub(off);
                let rx = (sx + off).min(max_x);
                dst_row[dx] = kawase_down_pixel(
                    row_c[sx],
                    row_up[lx],
                    row_up[rx],
                    row_dn[lx],
                    row_dn[rx],
                );
            }
        } else {
            let mut sx_q = x_init_q;
            let mut sx_r = x_init_r;
            let mut dx = 0usize;
            while dx < dst_w && sx_q < off {
                let sx = sx_q.min(max_x);
                let lx = sx.saturating_sub(off);
                let rx = (sx + off).min(max_x);
                dst_row[dx] = kawase_down_pixel(
                    row_c[sx],
                    row_up[lx],
                    row_up[rx],
                    row_dn[lx],
                    row_dn[rx],
                );
                sx_q += x_step_q;
                sx_r += x_step_r;
                if sx_r >= dst_w {
                    sx_r -= dst_w;
                    sx_q += 1;
                }
                dx += 1;
            }
            while dx < dst_w && sx_q < hi_x {
                let sx = sx_q;
                dst_row[dx] = kawase_down_pixel(
                    row_c[sx],
                    row_up[sx - off],
                    row_up[sx + off],
                    row_dn[sx - off],
                    row_dn[sx + off],
                );
                sx_q += x_step_q;
                sx_r += x_step_r;
                if sx_r >= dst_w {
                    sx_r -= dst_w;
                    sx_q += 1;
                }
                dx += 1;
            }
            while dx < dst_w {
                let sx = sx_q.min(max_x);
                let lx = sx.saturating_sub(off);
                let rx = (sx + off).min(max_x);
                dst_row[dx] = kawase_down_pixel(
                    row_c[sx],
                    row_up[lx],
                    row_up[rx],
                    row_dn[lx],
                    row_dn[rx],
                );
                sx_q += x_step_q;
                sx_r += x_step_r;
                if sx_r >= dst_w {
                    sx_r -= dst_w;
                    sx_q += 1;
                }
                dx += 1;
            }
        }

        sy_q += y_step_q;
        sy_r += y_step_r;
        if sy_r >= dst_h {
            sy_r -= dst_h;
            sy_q += 1;
        }
    }
}

/// Dual-Kawase 8-tap integer upsample pass with clamped borders.
///
/// Kernel weights (sum = 12):
/// - Four cardinal taps at `(sx ± 2*off, sy)` and `(sx, sy ± 2*off)`: weight 1 each
/// - Four diagonal taps at `(sx ± off, sy ± off)`: weight 2 each
///
/// Safe on zero-size and `1x1` buffers.
pub fn dual_kawase_upsample(
    src: &[u32],
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_w: usize,
    dst_h: usize,
    offset: usize,
) {
    if src_w == 0
        || src_h == 0
        || dst_w == 0
        || dst_h == 0
        || src.len() < src_w.saturating_mul(src_h)
        || dst.len() < dst_w.saturating_mul(dst_h)
    {
        return;
    }
    let off = offset.max(1);
    let off2 = off * 2;
    let max_x = src_w - 1;
    let max_y = src_h - 1;
    let hi_x = src_w.saturating_sub(off2);

    // Exact division-free vertical coordinate stepper: sy = (dy * src_h) / dst_h.
    let y_step_q = src_h / dst_h;
    let y_step_r = src_h % dst_h;
    let mut sy_q = 0usize;
    let mut sy_r = 0usize;
    let mut prev_sy: Option<usize> = None;

    // Pyramid 2x fast path: for both `dst_w == 2*src_w` and `dst_w == 2*src_w - 1`,
    // `(dx * src_w) / dst_w == dx >> 1` for every `dx in 0..dst_w`, so each source
    // column is evaluated once and written to both `2*sx` and `2*sx + 1`.
    let is_2x_w = dst_w == src_w.saturating_mul(2) || dst_w == src_w.saturating_mul(2) - 1;
    let x_step_q = src_w / dst_w;
    let x_step_r = src_w % dst_w;

    for dy in 0..dst_h {
        let sy = sy_q.min(max_y);
        let row_out = dy * dst_w;

        // Adjacent destination rows that map to the same `sy` produce bit-identical pixels.
        if prev_sy == Some(sy) {
            let (prev_rows, cur_rows) = dst.split_at_mut(row_out);
            cur_rows[..dst_w].copy_from_slice(&prev_rows[row_out - dst_w..row_out]);
        } else {
            prev_sy = Some(sy);
            let row_c = &src[sy * src_w..(sy + 1) * src_w];
            let sy_t2 = sy.saturating_sub(off2);
            let sy_b2 = (sy + off2).min(max_y);
            let sy_t1 = sy.saturating_sub(off);
            let sy_b1 = (sy + off).min(max_y);
            let row_t2 = &src[sy_t2 * src_w..(sy_t2 + 1) * src_w];
            let row_b2 = &src[sy_b2 * src_w..(sy_b2 + 1) * src_w];
            let row_t1 = &src[sy_t1 * src_w..(sy_t1 + 1) * src_w];
            let row_b1 = &src[sy_b1 * src_w..(sy_b1 + 1) * src_w];
            let dst_row = &mut dst[row_out..row_out + dst_w];

            if is_2x_w {
                let left_end = off2.min(src_w);
                for sx in 0..left_end {
                    let px = kawase_up_pixel(
                        row_c[sx.saturating_sub(off2)],
                        row_c[(sx + off2).min(max_x)],
                        row_t2[sx],
                        row_b2[sx],
                        row_t1[sx.saturating_sub(off)],
                        row_t1[(sx + off).min(max_x)],
                        row_b1[sx.saturating_sub(off)],
                        row_b1[(sx + off).min(max_x)],
                    );
                    let dx = sx << 1;
                    dst_row[dx] = px;
                    if dx + 1 < dst_w {
                        dst_row[dx + 1] = px;
                    }
                }
                if hi_x > left_end {
                    let n = hi_x - left_end;
                    let s_l = &row_c[left_end - off2..hi_x - off2];
                    let s_r = &row_c[left_end + off2..hi_x + off2];
                    let s_t = &row_t2[left_end..hi_x];
                    let s_b = &row_b2[left_end..hi_x];
                    let s_tl = &row_t1[left_end - off..hi_x - off];
                    let s_tr = &row_t1[left_end + off..hi_x + off];
                    let s_bl = &row_b1[left_end - off..hi_x - off];
                    let s_br = &row_b1[left_end + off..hi_x + off];
                    let out_pairs = &mut dst_row[left_end << 1..hi_x << 1];
                    for (i, pair) in out_pairs.chunks_exact_mut(2).enumerate().take(n) {
                        let px = kawase_up_pixel(
                            s_l[i], s_r[i], s_t[i], s_b[i], s_tl[i], s_tr[i], s_bl[i], s_br[i],
                        );
                        pair[0] = px;
                        pair[1] = px;
                    }
                }
                let right_start = hi_x.max(left_end);
                for sx in right_start..src_w {
                    let px = kawase_up_pixel(
                        row_c[sx.saturating_sub(off2)],
                        row_c[(sx + off2).min(max_x)],
                        row_t2[sx],
                        row_b2[sx],
                        row_t1[sx.saturating_sub(off)],
                        row_t1[(sx + off).min(max_x)],
                        row_b1[sx.saturating_sub(off)],
                        row_b1[(sx + off).min(max_x)],
                    );
                    let dx = sx << 1;
                    dst_row[dx] = px;
                    if dx + 1 < dst_w {
                        dst_row[dx + 1] = px;
                    }
                }
            } else {
                let mut sx_q = 0usize;
                let mut sx_r = 0usize;
                let mut prev_sx = usize::MAX;
                let mut prev_px = 0u32;
                let mut dx = 0usize;

                while dx < dst_w && sx_q < off2 {
                    let sx = sx_q.min(max_x);
                    if sx != prev_sx {
                        prev_sx = sx;
                        prev_px = kawase_up_pixel(
                            row_c[sx.saturating_sub(off2)],
                            row_c[(sx + off2).min(max_x)],
                            row_t2[sx],
                            row_b2[sx],
                            row_t1[sx.saturating_sub(off)],
                            row_t1[(sx + off).min(max_x)],
                            row_b1[sx.saturating_sub(off)],
                            row_b1[(sx + off).min(max_x)],
                        );
                    }
                    dst_row[dx] = prev_px;
                    sx_q += x_step_q;
                    sx_r += x_step_r;
                    if sx_r >= dst_w {
                        sx_r -= dst_w;
                        sx_q += 1;
                    }
                    dx += 1;
                }
                while dx < dst_w && sx_q < hi_x {
                    let sx = sx_q;
                    if sx != prev_sx {
                        prev_sx = sx;
                        prev_px = kawase_up_pixel(
                            row_c[sx - off2],
                            row_c[sx + off2],
                            row_t2[sx],
                            row_b2[sx],
                            row_t1[sx - off],
                            row_t1[sx + off],
                            row_b1[sx - off],
                            row_b1[sx + off],
                        );
                    }
                    dst_row[dx] = prev_px;
                    sx_q += x_step_q;
                    sx_r += x_step_r;
                    if sx_r >= dst_w {
                        sx_r -= dst_w;
                        sx_q += 1;
                    }
                    dx += 1;
                }
                while dx < dst_w {
                    let sx = sx_q.min(max_x);
                    if sx != prev_sx {
                        prev_sx = sx;
                        prev_px = kawase_up_pixel(
                            row_c[sx.saturating_sub(off2)],
                            row_c[(sx + off2).min(max_x)],
                            row_t2[sx],
                            row_b2[sx],
                            row_t1[sx.saturating_sub(off)],
                            row_t1[(sx + off).min(max_x)],
                            row_b1[sx.saturating_sub(off)],
                            row_b1[(sx + off).min(max_x)],
                        );
                    }
                    dst_row[dx] = prev_px;
                    sx_q += x_step_q;
                    sx_r += x_step_r;
                    if sx_r >= dst_w {
                        sx_r -= dst_w;
                        sx_q += 1;
                    }
                    dx += 1;
                }
            }
        }

        sy_q += y_step_q;
        sy_r += y_step_r;
        if sy_r >= dst_h {
            sy_r -= dst_h;
            sy_q += 1;
        }
    }
}

/// Shades a single full-coverage (`cov == 255`) blurred glass pixel.
#[inline(always)]
const fn shade_glass_pixel(
    blurred: u32,
    fx: usize,
    fy: usize,
    tint_rgb: u32,
    tint_alpha: u8,
    grain: u8,
    dither_seed: u32,
    is_rim: bool,
    rim_alpha: u8,
) -> u32 {
    let mut glass = blend_rgb_over(blurred | 0xFF00_0000, tint_rgb, tint_alpha);
    if grain > 0 {
        let delta = deterministic_grain_delta(fx as u32, fy as u32, dither_seed, grain);
        glass = apply_grain_to_argb(glass, delta);
    }
    if is_rim {
        glass = blend_rgb_over(glass, 0x00FF_FFFF, rim_alpha);
    }
    glass
}

/// Tight inner loop for a full-coverage (`cov == 255`) horizontal glass span
/// with uniform `is_rim`, zero per-pixel SDF calls, and hoisted SWAR tint terms.
#[inline]
#[allow(clippy::too_many_arguments)]
fn shade_glass_full_cov_span(
    fb_row: &mut [u32],
    blur_row: &[u32],
    x0: usize,
    x1: usize,
    hx0: usize,
    fy: usize,
    tint_rgb: u32,
    tint_alpha: u8,
    grain: u8,
    dither_seed: u32,
    is_rim: bool,
    rim_alpha: u8,
) -> usize {
    if x0 >= x1 {
        return 0;
    }
    let count = x1 - x0;
    let dst = &mut fb_row[x0..x1];
    let src = &blur_row[x0 - hx0..x1 - hx0];

    if !is_rim {
        if grain == 0 {
            if tint_alpha == 0 {
                for (d, &b) in dst.iter_mut().zip(src.iter()) {
                    *d = b | 0xFF00_0000;
                }
            } else if tint_alpha == 255 {
                dst.fill(0xFF00_0000 | tint_rgb);
            } else {
                let a = tint_alpha as u32;
                let inv = 255 - a;
                let fg_rb_bias = (tint_rgb & 0x00FF_00FF) * a + 0x0080_0080;
                let fg_ag_bias = (0x00FF_0000 | ((tint_rgb >> 8) & 0xFF)) * a + 0x0080_0080;
                for (d, &b) in dst.iter_mut().zip(src.iter()) {
                    *d = blend_rgb_over_pre(b | 0xFF00_0000, inv, fg_rb_bias, fg_ag_bias);
                }
            }
            return count;
        }

        // Fast hoisted tint + incremental SplitMix32 grain path (zero per-pixel branches/divs).
        let grain_u32 = grain as u32;
        let row_hash = (fy as u32)
            .wrapping_mul(0x85EB_CA77)
            .wrapping_add(dither_seed.wrapping_mul(0xC2B2_AE3D));
        let mut h_acc = (x0 as u32)
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add(row_hash);

        if tint_alpha == 0 {
            for (d, &b) in dst.iter_mut().zip(src.iter()) {
                let delta = grain_delta_from_mixed_hash(h_acc, grain_u32);
                h_acc = h_acc.wrapping_add(0x9E37_79B1);
                *d = apply_grain_to_argb(b | 0xFF00_0000, delta);
            }
        } else if tint_alpha == 255 {
            let solid = 0xFF00_0000 | tint_rgb;
            for d in dst.iter_mut() {
                let delta = grain_delta_from_mixed_hash(h_acc, grain_u32);
                h_acc = h_acc.wrapping_add(0x9E37_79B1);
                *d = apply_grain_to_argb(solid, delta);
            }
        } else {
            let a = tint_alpha as u32;
            let inv = 255 - a;
            let fg_rb_bias = (tint_rgb & 0x00FF_00FF) * a + 0x0080_0080;
            let fg_ag_bias = (0x00FF_0000 | ((tint_rgb >> 8) & 0xFF)) * a + 0x0080_0080;
            for (d, &b) in dst.iter_mut().zip(src.iter()) {
                let glass = blend_rgb_over_pre(b | 0xFF00_0000, inv, fg_rb_bias, fg_ag_bias);
                let delta = grain_delta_from_mixed_hash(h_acc, grain_u32);
                h_acc = h_acc.wrapping_add(0x9E37_79B1);
                *d = apply_grain_to_argb(glass, delta);
            }
        }
        return count;
    }

    for i in 0..count {
        let fx = x0 + i;
        dst[i] = shade_glass_pixel(
            src[i],
            fx,
            fy,
            tint_rgb,
            tint_alpha,
            grain,
            dither_seed,
            is_rim,
            rim_alpha,
        );
    }
    count
}

/// Shades a corner-box horizontal span using exact Q8.8 rounded-rect SDF.
#[inline]
#[allow(clippy::too_many_arguments)]
fn shade_glass_sdf_span(
    fb_row: &mut [u32],
    blur_row: &[u32],
    x0: usize,
    x1: usize,
    hx0: usize,
    fy: usize,
    panel: GlassPanelRect,
    corner_radius: u32,
    tint_rgb: u32,
    tint_alpha: u8,
    grain: u8,
    dither_seed: u32,
    rim_alpha: u8,
) -> usize {
    let mut shaded = 0usize;
    for fx in x0..x1 {
        let d_q8 = sdf_rounded_rect_q8(fx as i32, fy as i32, panel, corner_radius);
        if d_q8 >= SDF_Q8_HALF {
            continue;
        }
        let cov = if d_q8 <= -SDF_Q8_HALF {
            255u8
        } else {
            (((SDF_Q8_HALF - d_q8) * 255 + 128) >> 8) as u8
        };
        if cov == 0 {
            continue;
        }
        let is_rim = rim_alpha > 0 && d_q8 > -SDF_Q8_ONE && d_q8 <= 0;
        let glass = shade_glass_pixel(
            blur_row[fx - hx0],
            fx,
            fy,
            tint_rgb,
            tint_alpha,
            grain,
            dither_seed,
            is_rim,
            rim_alpha,
        );
        if cov == 255 {
            fb_row[fx] = glass;
        } else {
            fb_row[fx] = blend_rgb_over(fb_row[fx], glass & 0x00FF_FFFF, cov);
        }
        shaded += 1;
    }
    shaded
}

/// Computes the exact pixel width (`corner_px`) of the 4 rounded-corner boxes
/// where `qx > 0 && qy > 0` for `sdf_rounded_rect_q8`.
#[inline]
pub(crate) const fn rounded_rect_corner_px(rect: GlassPanelRect, radius_px: u32) -> i64 {
    let hx_q8 = (rect.width as i64) * (SDF_Q8_HALF as i64);
    let hy_q8 = (rect.height as i64) * (SDF_Q8_HALF as i64);
    let max_r_q8 = if hx_q8 < hy_q8 { hx_q8 } else { hy_q8 };
    let rad_q8 = (radius_px as i64) * (SDF_Q8_ONE as i64);
    let r_q8 = if rad_q8 < max_r_q8 { rad_q8 } else { max_r_q8 };
    if r_q8 <= SDF_Q8_HALF as i64 {
        0
    } else {
        (r_q8 - (SDF_Q8_HALF as i64) + 255) >> 8
    }
}

/// Core clipped Dual-Kawase liquid-glass pass reusing `scratch` (two ping-pong buffers).
///
/// Only shades pixels inside `[clip_x0, clip_x1) x [clip_y0, clip_y1)` intersected with `panel`,
/// while evaluating rounded-corner SDF against the full `panel` geometry.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_liquid_glass_panel_clipped_with_scratch(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    fb_stride: usize,
    panel: GlassPanelRect,
    config: &LiquidGlassConfig,
    clip_x0: usize,
    clip_y0: usize,
    clip_x1: usize,
    clip_y1: usize,
    scratch: &mut LiquidGlassScratch,
) -> usize {
    if fb_w == 0 || fb_h == 0 || fb_stride < fb_w || fb.len() < fb_h.saturating_mul(fb_stride) {
        return 0;
    }
    let (px0, py0, pw, ph) = match panel.clip_to(fb_w, fb_h) {
        Some(r) => r,
        None => return 0,
    };
    let cx0 = px0.max(clip_x0);
    let cy0 = py0.max(clip_y0);
    let cx1 = (px0 + pw).min(clip_x1);
    let cy1 = (py0 + ph).min(clip_y1);
    if cx1 <= cx0 || cy1 <= cy0 {
        return 0;
    }

    let passes = config.passes.clamp(MIN_KAWASE_PASSES, MAX_KAWASE_PASSES) as usize;
    let offset = (config.offset.clamp(1, 4)) as usize;

    // Clamped halo margin around the clipped target region so blur taps near edges
    // sample real neighboring desktop pixels whenever available.
    let halo = ((1usize << passes) * offset).min(32);
    let hx0 = cx0.saturating_sub(halo);
    let hy0 = cy0.saturating_sub(halo);
    let hx1 = (cx1 + halo).min(fb_w);
    let hy1 = (cy1 + halo).min(fb_h);
    let hw = hx1 - hx0;
    let hh = hy1 - hy0;

    // Build pyramid level dimensions: level 0 is (hw, hh), level k is ceil(prev / 2).
    let mut dims: [(usize, usize); (MAX_KAWASE_PASSES as usize) + 1] = [(0, 0); 5];
    dims[0] = (hw, hh);
    for lvl in 1..=passes {
        let (prev_w, prev_h) = dims[lvl - 1];
        dims[lvl] = (prev_w.div_ceil(2).max(1), prev_h.div_ceil(2).max(1));
    }

    // Even pyramid levels (0, 2, 4) live in `buf_a`; odd levels (1, 3) live in `buf_b`.
    // Because level 0 is largest and level 1 is second largest, at most 2 buffers are ever needed
    // and the final upsampled level 0 always lands back in `buf_a[..hw * hh]`.
    let len_a = hw * hh;
    let len_b = dims[1].0 * dims[1].1;
    scratch.ensure_sizes(len_a, len_b);

    // Extract level 0 from framebuffer into `buf_a`.
    for row in 0..hh {
        let src_start = (hy0 + row) * fb_stride + hx0;
        let dst_start = row * hw;
        scratch.buf_a[dst_start..dst_start + hw]
            .copy_from_slice(&fb[src_start..src_start + hw]);
    }

    // Downsample chain: 0 -> 1 -> ... -> passes.
    for lvl in 0..passes {
        let (sw, sh) = dims[lvl];
        let (dw, dh) = dims[lvl + 1];
        if lvl & 1 == 0 {
            dual_kawase_downsample(
                &scratch.buf_a[..sw * sh],
                sw,
                sh,
                &mut scratch.buf_b[..dw * dh],
                dw,
                dh,
                offset,
            );
        } else {
            dual_kawase_downsample(
                &scratch.buf_b[..sw * sh],
                sw,
                sh,
                &mut scratch.buf_a[..dw * dh],
                dw,
                dh,
                offset,
            );
        }
    }

    // Upsample chain: passes -> ... -> 1 -> 0 (lvl == 0 writes final blurred image to `buf_a`).
    for lvl in (0..passes).rev() {
        let (sw, sh) = dims[lvl + 1];
        let (dw, dh) = dims[lvl];
        if lvl & 1 == 0 {
            dual_kawase_upsample(
                &scratch.buf_b[..sw * sh],
                sw,
                sh,
                &mut scratch.buf_a[..dw * dh],
                dw,
                dh,
                offset,
            );
        } else {
            dual_kawase_upsample(
                &scratch.buf_a[..sw * sh],
                sw,
                sh,
                &mut scratch.buf_b[..dw * dh],
                dw,
                dh,
                offset,
            );
        }
    }

    let blurred_buf = &scratch.buf_a[..len_a];
    let tint_alpha = ((config.tint_argb >> 24) & 0xFF) as u8;
    let tint_rgb = config.tint_argb & 0x00FF_FFFF;
    let grain = config.dither_strength.min(12);
    let rim_alpha = config.specular_rim_alpha;
    let use_sdf = config.corner_radius > 0;
    let mut shaded = 0usize;

    if !use_sdf {
        for fy in cy0..cy1 {
            let fb_row = &mut fb[fy * fb_stride..(fy + 1) * fb_stride];
            let blur_row = &blurred_buf[(fy - hy0) * hw..(fy - hy0 + 1) * hw];
            let is_rim = rim_alpha > 0 && fy as i32 == panel.y;
            shaded += shade_glass_full_cov_span(
                fb_row,
                blur_row,
                cx0,
                cx1,
                hx0,
                fy,
                tint_rgb,
                tint_alpha,
                grain,
                config.dither_seed,
                is_rim,
                rim_alpha,
            );
        }
        return shaded;
    }

    // Corner-only SDF decomposition: outside the 4 `corner_px x corner_px` corner boxes,
    // every pixel inside `panel` has `d_q8 == -min(edge_x, edge_y) <= -128` (guaranteed full
    // coverage `255`), and `is_rim` holds iff the pixel lies on one of the 4 outer 1px edges.
    let corner_px = rounded_rect_corner_px(panel, config.corner_radius);
    let panel_x0 = panel.x as i64;
    let panel_y0 = panel.y as i64;
    let panel_x1 = panel_x0 + panel.width as i64;
    let panel_y1 = panel_y0 + panel.height as i64;
    let top_corner_end = panel_y0 + corner_px;
    let bot_corner_start = panel_y1 - corner_px;
    let left_corner_end = (panel_x0 + corner_px).clamp(cx0 as i64, cx1 as i64) as usize;
    let right_corner_start =
        (panel_x1 - corner_px).clamp(left_corner_end as i64, cx1 as i64) as usize;

    for fy in cy0..cy1 {
        let fb_row = &mut fb[fy * fb_stride..(fy + 1) * fb_stride];
        let blur_row = &blurred_buf[(fy - hy0) * hw..(fy - hy0 + 1) * hw];
        let fy64 = fy as i64;
        let on_horiz_edge = fy64 == panel_y0 || fy64 == panel_y1 - 1;

        if fy64 < top_corner_end || fy64 >= bot_corner_start {
            // Left corner box
            if cx0 < left_corner_end {
                shaded += shade_glass_sdf_span(
                    fb_row,
                    blur_row,
                    cx0,
                    left_corner_end,
                    hx0,
                    fy,
                    panel,
                    config.corner_radius,
                    tint_rgb,
                    tint_alpha,
                    grain,
                    config.dither_seed,
                    rim_alpha,
                );
            }
            // Middle straight span between left & right corners
            if left_corner_end < right_corner_start {
                shaded += shade_glass_full_cov_span(
                    fb_row,
                    blur_row,
                    left_corner_end,
                    right_corner_start,
                    hx0,
                    fy,
                    tint_rgb,
                    tint_alpha,
                    grain,
                    config.dither_seed,
                    rim_alpha > 0 && on_horiz_edge,
                    rim_alpha,
                );
            }
            // Right corner box
            if right_corner_start < cx1 {
                shaded += shade_glass_sdf_span(
                    fb_row,
                    blur_row,
                    right_corner_start,
                    cx1,
                    hx0,
                    fy,
                    panel,
                    config.corner_radius,
                    tint_rgb,
                    tint_alpha,
                    grain,
                    config.dither_seed,
                    rim_alpha,
                );
            }
        } else if rim_alpha == 0 {
            shaded += shade_glass_full_cov_span(
                fb_row,
                blur_row,
                cx0,
                cx1,
                hx0,
                fy,
                tint_rgb,
                tint_alpha,
                grain,
                config.dither_seed,
                false,
                0,
            );
        } else if on_horiz_edge {
            shaded += shade_glass_full_cov_span(
                fb_row,
                blur_row,
                cx0,
                cx1,
                hx0,
                fy,
                tint_rgb,
                tint_alpha,
                grain,
                config.dither_seed,
                true,
                rim_alpha,
            );
        } else {
            let mut span_x0 = cx0;
            let mut span_x1 = cx1;
            if span_x0 < span_x1 && (span_x0 as i64) == panel_x0 {
                fb_row[span_x0] = shade_glass_pixel(
                    blur_row[span_x0 - hx0],
                    span_x0,
                    fy,
                    tint_rgb,
                    tint_alpha,
                    grain,
                    config.dither_seed,
                    true,
                    rim_alpha,
                );
                shaded += 1;
                span_x0 += 1;
            }
            if span_x0 < span_x1 && ((span_x1 - 1) as i64) == panel_x1 - 1 {
                let rx = span_x1 - 1;
                fb_row[rx] = shade_glass_pixel(
                    blur_row[rx - hx0],
                    rx,
                    fy,
                    tint_rgb,
                    tint_alpha,
                    grain,
                    config.dither_seed,
                    true,
                    rim_alpha,
                );
                shaded += 1;
                span_x1 -= 1;
            }
            if span_x0 < span_x1 {
                shaded += shade_glass_full_cov_span(
                    fb_row,
                    blur_row,
                    span_x0,
                    span_x1,
                    hx0,
                    fy,
                    tint_rgb,
                    tint_alpha,
                    grain,
                    config.dither_seed,
                    false,
                    rim_alpha,
                );
            }
        }
    }

    shaded
}

/// Applies a multi-pass (`1..=4`) Dual-Kawase frosted liquid-glass effect to a
/// panel region on the framebuffer `fb` (`0xAARRGGBB`, row stride `fb_stride`),
/// reusing caller-owned ping-pong buffers in `scratch` (zero steady-state allocs).
///
/// Returns the number of panel pixels shaded (`0` if empty or out of bounds).
pub fn apply_liquid_glass_panel_with_scratch(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    fb_stride: usize,
    panel: GlassPanelRect,
    config: &LiquidGlassConfig,
    scratch: &mut LiquidGlassScratch,
) -> usize {
    apply_liquid_glass_panel_clipped_with_scratch(
        fb, fb_w, fb_h, fb_stride, panel, config, 0, 0, fb_w, fb_h, scratch,
    )
}

/// Applies a multi-pass (`1..=4`) Dual-Kawase frosted liquid-glass effect to a
/// panel region on the framebuffer `fb` (`0xAARRGGBB`, row stride `fb_stride`).
///
/// Steps:
/// 1. Extracts the panel region plus a clamped halo margin from `fb`.
/// 2. Runs `passes` Dual-Kawase downsample passes followed by `passes` upsample passes
///    using a single ping-pong pair (at most 2 allocations regardless of pass count).
/// 3. Composites the frosted result back into `fb` with tint alpha blend,
///    deterministic integer dither/grain, optional specular rim, and optional
///    SDF-antialiased rounded corners.
///
/// Returns the number of panel pixels shaded (`0` if empty or out of bounds).
pub fn apply_liquid_glass_panel(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    fb_stride: usize,
    panel: GlassPanelRect,
    config: &LiquidGlassConfig,
) -> usize {
    let mut scratch = LiquidGlassScratch::new();
    apply_liquid_glass_panel_with_scratch(
        fb,
        fb_w,
        fb_h,
        fb_stride,
        panel,
        config,
        &mut scratch,
    )
}

// ---------------------------------------------------------------------------
// Pure-Integer SDF Rounded Rectangle & Drop Shadow
// ---------------------------------------------------------------------------

/// Evaluates the exact Q8.8 fixed-point (`1 px = 256`) signed distance from
/// pixel center `(px + 0.5, py + 0.5)` to a rounded rectangle `rect` with
/// corner radius `radius_px`.
///
/// - Negative values are strictly inside the rounded rectangle.
/// - `0` lies on the exact boundary.
/// - Positive values are strictly outside.
/// - Uses exact integer `isqrt_rounded_u64` (zero floating-point) and
///   pixel-center symmetry so left/right and top/bottom mirrors are bit-exact.
pub fn sdf_rounded_rect_q8(px: i32, py: i32, rect: GlassPanelRect, radius_px: u32) -> i32 {
    if rect.is_empty() {
        return i32::MAX / 2;
    }

    // Center and half-extents in Q8.8 fixed-point.
    let hx_q8 = (rect.width as i64) * (SDF_Q8_HALF as i64);
    let hy_q8 = (rect.height as i64) * (SDF_Q8_HALF as i64);
    let cx_q8 = (rect.x as i64) * (SDF_Q8_ONE as i64) + hx_q8;
    let cy_q8 = (rect.y as i64) * (SDF_Q8_ONE as i64) + hy_q8;

    let max_r_q8 = hx_q8.min(hy_q8);
    let r_q8 = ((radius_px as i64) * (SDF_Q8_ONE as i64)).min(max_r_q8);

    // Pixel center in Q8.8.
    let p_x_q8 = (px as i64) * (SDF_Q8_ONE as i64) + (SDF_Q8_HALF as i64);
    let p_y_q8 = (py as i64) * (SDF_Q8_ONE as i64) + (SDF_Q8_HALF as i64);

    // Mirror-symmetric offset from center.
    let dx = (p_x_q8 - cx_q8).abs();
    let dy = (p_y_q8 - cy_q8).abs();

    // Offset relative to inner rounded-box core.
    let qx = dx - (hx_q8 - r_q8);
    let qy = dy - (hy_q8 - r_q8);

    let ox = qx.max(0) as u64;
    let oy = qy.max(0) as u64;
    let outside = if ox == 0 {
        oy
    } else if oy == 0 {
        ox
    } else {
        isqrt_rounded_u64(ox.saturating_mul(ox).saturating_add(oy.saturating_mul(oy)))
    };

    let inside = qx.max(qy).min(0);
    let dist = (outside as i64) + inside - r_q8;
    dist.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// Evaluates the pure-integer smoothstep shadow alpha (`0..=max_alpha`) for a
/// Q8.8 signed distance `d_q8` (already adjusted for spread) and `blur_radius`
/// in pixels.
///
/// Monotonically non-increasing as `d_q8` increases.
#[inline]
pub const fn shadow_alpha_from_sdf_q8(d_q8: i32, blur_radius: u32, max_alpha: u8) -> u8 {
    if max_alpha == 0 {
        return 0;
    }
    if blur_radius == 0 {
        if d_q8 <= -SDF_Q8_HALF {
            return max_alpha;
        }
        if d_q8 >= SDF_Q8_HALF {
            return 0;
        }
        let num = ((SDF_Q8_HALF - d_q8) as u64) * (max_alpha as u64) + 128;
        return (num / (SDF_Q8_ONE as u64)) as u8;
    }

    let blur_q8 = (blur_radius as i64) * (SDF_Q8_ONE as i64);
    let d = d_q8 as i64;
    if d <= -blur_q8 {
        return max_alpha;
    }
    if d >= blur_q8 {
        return 0;
    }

    // Map d in [-blur_q8, +blur_q8] -> s in [65536, 0] (Q16).
    let span = (2 * blur_q8) as u64;
    let s = (((blur_q8 - d) as u64) * 65_536) / span; // 0..=65536
    // Smoothstep: s^2 * (3 - 2s) in Q16:
    // s <= 2^16, s*s <= 2^32, (3*65536 - 2*s) <= 3*2^16 => product <= 3*2^48 (fits u64).
    let smooth_q16 = (s * s * (3 * 65_536 - 2 * s)) >> 32;
    ((smooth_q16 * (max_alpha as u64) + 32_768) >> 16) as u8
}

/// Maximum blur radius backed by the zero-heap 1D stack shadow-alpha LUT (`256` bytes).
const SHADOW_STEP_LUT_MAX_BLUR: u32 = 128;

/// Fast reciprocal-based smoothstep shadow alpha evaluator (zero 64-bit division for
/// `blur_radius in 1..=4095`, 0-LSB bit-exact with [`shadow_alpha_from_sdf_q8`]).
#[inline(always)]
fn shadow_alpha_fast(
    d_q8: i32,
    blur_radius: u32,
    blur_q8: i64,
    blur_recip_q40: u64,
    max_alpha: u8,
) -> u8 {
    if blur_radius == 0 {
        if d_q8 <= -SDF_Q8_HALF {
            return max_alpha;
        }
        if d_q8 >= SDF_Q8_HALF {
            return 0;
        }
        let num = ((SDF_Q8_HALF - d_q8) as u64) * (max_alpha as u64) + 128;
        return (num >> 8) as u8;
    }
    let d = d_q8 as i64;
    if d <= -blur_q8 {
        return max_alpha;
    }
    if d >= blur_q8 {
        return 0;
    }
    let num = ((blur_q8 - d) as u64) << 7;
    let s = if blur_recip_q40 != 0 {
        (num * blur_recip_q40) >> 40
    } else {
        num / (blur_radius as u64)
    };
    let smooth_q16 = (s * s * (3 * 65_536 - 2 * s)) >> 32;
    ((smooth_q16 * (max_alpha as u64) + 32_768) >> 16) as u8
}

/// Blends a constant shadow `alpha` across `fb_row[x0..x1]` with hoisted SWAR constants.
#[inline]
fn shade_shadow_const_alpha_span(
    fb_row: &mut [u32],
    x0: usize,
    x1: usize,
    color_rgb: u32,
    alpha: u8,
) -> usize {
    if alpha == 0 || x0 >= x1 {
        return 0;
    }
    let dst = &mut fb_row[x0..x1];
    if alpha == 255 {
        dst.fill(0xFF00_0000 | (color_rgb & 0x00FF_FFFF));
    } else {
        let a = alpha as u32;
        let inv = 255 - a;
        let fg_rb_bias = (color_rgb & 0x00FF_00FF) * a + 0x0080_0080;
        let fg_ag_bias = (0x00FF_0000 | ((color_rgb >> 8) & 0xFF)) * a + 0x0080_0080;
        for px in dst.iter_mut() {
            *px = blend_rgb_over_pre(*px, inv, fg_rb_bias, fg_ag_bias);
        }
    }
    x1 - x0
}

/// Precomputed per-call shadow geometry and 1D pixel-step alpha LUT (zero heap).
struct ShadowContext {
    shifted: GlassPanelRect,
    hx_s: i64,
    hy_s: i64,
    cx_s: i64,
    cy_s: i64,
    r_s: i64,
    corner_px_s: i64,
    spread_px: i64,
    spread_q8: i64,
    blur_radius: u32,
    blur_q8: i64,
    blur_recip_q40: u64,
    color_rgb: u32,
    max_alpha: u8,
    outer_r_zero: bool,
    outer_r_sq: u64,
    has_inner_plateau: bool,
    inner_r_sq: u64,
    step_lut: [u8; (SHADOW_STEP_LUT_MAX_BLUR as usize) * 2],
}

impl ShadowContext {
    fn new(shifted: GlassPanelRect, shadow: &DropShadowConfig) -> Self {
        let hx_s = (shifted.width as i64) * (SDF_Q8_HALF as i64);
        let hy_s = (shifted.height as i64) * (SDF_Q8_HALF as i64);
        let cx_s = (shifted.x as i64) * (SDF_Q8_ONE as i64) + hx_s;
        let cy_s = (shifted.y as i64) * (SDF_Q8_ONE as i64) + hy_s;
        let r_s = ((shadow.corner_radius as i64) * (SDF_Q8_ONE as i64)).min(hx_s.min(hy_s));
        let corner_px_s = if r_s <= SDF_Q8_HALF as i64 {
            0
        } else {
            (r_s - (SDF_Q8_HALF as i64) + 255) >> 8
        };
        let blur_radius = shadow.blur_radius;
        let blur_q8 = (blur_radius as i64) * (SDF_Q8_ONE as i64);
        let blur_recip_q40 = if blur_radius >= 1 && blur_radius <= 4095 {
            (1u64 << 40).div_ceil(blur_radius as u64)
        } else {
            0
        };
        let spread_px = shadow.spread_px as i64;
        let spread_q8 = spread_px * (SDF_Q8_ONE as i64);
        let limit_q8 = if blur_radius == 0 {
            SDF_Q8_HALF as i64
        } else {
            blur_q8
        };

        // Corner-arc early-out thresholds (exact for `isqrt_rounded_u64`):
        // - `isqrt_rounded(n) >= R` iff `n > R * (R - 1)`
        // - `isqrt_rounded(n) <= R` iff `n <= R * (R + 1)`
        let outer_r = r_s + spread_q8 + limit_q8;
        let (outer_r_zero, outer_r_sq) = if outer_r <= 0 {
            (true, 0)
        } else if outer_r <= 3_000_000_000 {
            let r = outer_r as u64;
            (false, r * (r - 1))
        } else {
            (false, u64::MAX)
        };
        let inner_r = r_s + spread_q8 - limit_q8;
        let (has_inner_plateau, inner_r_sq) = if inner_r >= 0 && inner_r <= 3_000_000_000 {
            let r = inner_r as u64;
            (true, r * (r + 1))
        } else {
            (false, 0)
        };

        let mut step_lut = [0u8; (SHADOW_STEP_LUT_MAX_BLUR as usize) * 2];
        if blur_radius >= 1 && blur_radius <= SHADOW_STEP_LUT_MAX_BLUR {
            let br = blur_radius as i64;
            for idx in 0..((blur_radius as usize) * 2) {
                let adj_m = (idx as i64) - br;
                let adj_d = (adj_m * (SDF_Q8_ONE as i64) + (SDF_Q8_HALF as i64)) as i32;
                step_lut[idx] =
                    shadow_alpha_fast(adj_d, blur_radius, blur_q8, blur_recip_q40, shadow.max_alpha);
            }
        }

        Self {
            shifted,
            hx_s,
            hy_s,
            cx_s,
            cy_s,
            r_s,
            corner_px_s,
            spread_px,
            spread_q8,
            blur_radius,
            blur_q8,
            blur_recip_q40,
            color_rgb: shadow.color_rgb,
            max_alpha: shadow.max_alpha,
            outer_r_zero,
            outer_r_sq,
            has_inner_plateau,
            inner_r_sq,
            step_lut,
        }
    }

    /// O(1) exact shadow alpha for any straight-edge / non-corner pixel whose adjusted
    /// distance is `adj_m * 256 + 128`.
    #[inline(always)]
    fn step_alpha(&self, adj_m: i64) -> u8 {
        let br = self.blur_radius as i64;
        if br == 0 {
            return if adj_m < 0 { self.max_alpha } else { 0 };
        }
        if adj_m < -br {
            return self.max_alpha;
        }
        if adj_m >= br {
            return 0;
        }
        if self.blur_radius <= SHADOW_STEP_LUT_MAX_BLUR {
            self.step_lut[(adj_m + br) as usize]
        } else {
            let adj_d = (adj_m * (SDF_Q8_ONE as i64) + (SDF_Q8_HALF as i64))
                .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            shadow_alpha_fast(
                adj_d,
                self.blur_radius,
                self.blur_q8,
                self.blur_recip_q40,
                self.max_alpha,
            )
        }
    }

    /// Shades a corner-quadrant horizontal span (`qx_s > 0 && qy_s > 0`) on row `fy`.
    #[inline]
    fn shade_corner_span(
        &self,
        fb_row: &mut [u32],
        x0: usize,
        x1: usize,
        oy_sq: u64,
    ) -> usize {
        if x0 >= x1 || self.outer_r_zero {
            return 0;
        }
        let inner_hx = self.hx_s - self.r_s;
        let mut shaded = 0usize;
        for fx in x0..x1 {
            let p_x_q8 = (fx as i64) * (SDF_Q8_ONE as i64) + (SDF_Q8_HALF as i64);
            let ox = ((p_x_q8 - self.cx_s).abs() - inner_hx) as u64;
            let d2 = ox.saturating_mul(ox).saturating_add(oy_sq);
            if d2 > self.outer_r_sq {
                continue;
            }
            let alpha = if self.has_inner_plateau && d2 <= self.inner_r_sq {
                self.max_alpha
            } else {
                let raw_d = (isqrt_rounded_u64(d2) as i64) - self.r_s;
                let adj_d = (raw_d - self.spread_q8).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                shadow_alpha_fast(
                    adj_d,
                    self.blur_radius,
                    self.blur_q8,
                    self.blur_recip_q40,
                    self.max_alpha,
                )
            };
            if alpha == 0 {
                continue;
            }
            fb_row[fx] = blend_rgb_over(fb_row[fx], self.color_rgb, alpha);
            shaded += 1;
        }
        shaded
    }

    /// Shades an unclipped horizontal span `[sx0, sx1)` on row `fy` with precomputed row `dy_s`/`qy_s`.
    fn shade_span(&self, fb_row: &mut [u32], fy: usize, sx0: usize, sx1: usize, dy_s: i64, qy_s: i64) -> usize {
        if sx0 >= sx1 {
            return 0;
        }
        let sh_x0 = self.shifted.x as i64;
        let sh_x1 = sh_x0 + (self.shifted.width as i64);

        if qy_s <= 0 {
            // Vertical middle band of `shifted`: `oy_s == 0` for the entire row -> zero `isqrt`!
            let sh_y0 = self.shifted.y as i64;
            let sh_y1 = sh_y0 + (self.shifted.height as i64);
            let fy64 = fy as i64;
            let edge_y_px = (fy64 - sh_y0).min(sh_y1 - 1 - fy64);
            let raw_m_y = -1 - edge_y_px;
            let mut shaded = 0usize;

            // 1. Left outer straight strip (`fx < sh_x0`): `raw_m = sh_x0 - 1 - fx`.
            let left_out_end = sh_x0.clamp(sx0 as i64, sx1 as i64) as usize;
            for fx in sx0..left_out_end {
                let adj_m = (sh_x0 - 1 - fx as i64) - self.spread_px;
                let alpha = self.step_alpha(adj_m);
                if alpha != 0 {
                    fb_row[fx] = blend_rgb_over(fb_row[fx], self.color_rgb, alpha);
                    shaded += 1;
                }
            }

            // 2. Inside `shifted` (`sh_x0 <= fx < sh_x1`):
            //    split into left ramp (`edge_x < edge_y`), constant-alpha center plateau
            //    (`edge_x >= edge_y`, where `raw_m == raw_m_y`), and right ramp.
            let inside_start = left_out_end;
            let inside_end = sh_x1.clamp(inside_start as i64, sx1 as i64) as usize;
            if inside_start < inside_end {
                let mid_x0 = (sh_x0 + edge_y_px).clamp(inside_start as i64, inside_end as i64) as usize;
                let mid_x1 = (sh_x1 - edge_y_px).clamp(mid_x0 as i64, inside_end as i64) as usize;

                for fx in inside_start..mid_x0 {
                    let edge_x = (fx as i64 - sh_x0).min(sh_x1 - 1 - fx as i64);
                    let adj_m = (-1 - edge_x) - self.spread_px;
                    let alpha = self.step_alpha(adj_m);
                    if alpha != 0 {
                        fb_row[fx] = blend_rgb_over(fb_row[fx], self.color_rgb, alpha);
                        shaded += 1;
                    }
                }
                if mid_x0 < mid_x1 {
                    let alpha = self.step_alpha(raw_m_y - self.spread_px);
                    shaded += shade_shadow_const_alpha_span(fb_row, mid_x0, mid_x1, self.color_rgb, alpha);
                }
                for fx in mid_x1..inside_end {
                    let edge_x = (fx as i64 - sh_x0).min(sh_x1 - 1 - fx as i64);
                    let adj_m = (-1 - edge_x) - self.spread_px;
                    let alpha = self.step_alpha(adj_m);
                    if alpha != 0 {
                        fb_row[fx] = blend_rgb_over(fb_row[fx], self.color_rgb, alpha);
                        shaded += 1;
                    }
                }
            }

            // 3. Right outer straight strip (`fx >= sh_x1`): `raw_m = fx - sh_x1`.
            for fx in inside_end..sx1 {
                let adj_m = (fx as i64 - sh_x1) - self.spread_px;
                let alpha = self.step_alpha(adj_m);
                if alpha != 0 {
                    fb_row[fx] = blend_rgb_over(fb_row[fx], self.color_rgb, alpha);
                    shaded += 1;
                }
            }

            return shaded;
        }

        // Top/bottom bands (`qy_s > 0`): split into left corner, constant-alpha middle straight
        // span (`qx_s <= 0`), and right corner.
        let core_x0 = (sh_x0 + self.corner_px_s).clamp(sx0 as i64, sx1 as i64) as usize;
        let core_x1 = (sh_x1 - self.corner_px_s).clamp(core_x0 as i64, sx1 as i64) as usize;
        let oy = qy_s as u64;
        let oy_sq = oy.saturating_mul(oy);
        let mut shaded = 0usize;

        if sx0 < core_x0 {
            shaded += self.shade_corner_span(fb_row, sx0, core_x0, oy_sq);
        }
        if core_x0 < core_x1 {
            let raw_m_y = (dy_s - self.hy_s - (SDF_Q8_HALF as i64)) >> 8;
            let alpha = self.step_alpha(raw_m_y - self.spread_px);
            shaded += shade_shadow_const_alpha_span(fb_row, core_x0, core_x1, self.color_rgb, alpha);
        }
        if core_x1 < sx1 {
            shaded += self.shade_corner_span(fb_row, core_x1, sx1, oy_sq);
        }
        shaded
    }
}

/// Computes the exact horizontal skip interval `[skip_x0, skip_x1)` of pixels on row `fy`
/// satisfying `sdf_rounded_rect_q8(fx, fy, rect, corner_radius) < 0` in O(1) time.
#[inline]
fn clip_interior_skip_span(
    fy: usize,
    cx0: usize,
    cx1: usize,
    rect: GlassPanelRect,
    hx_r: i64,
    hy_r: i64,
    cx_r: i64,
    cy_r: i64,
    r_r: i64,
) -> (usize, usize) {
    let rect_y0 = rect.y as i64;
    let rect_y1 = rect_y0 + (rect.height as i64);
    let fy64 = fy as i64;
    if fy64 < rect_y0 || fy64 >= rect_y1 {
        return (cx0, cx0);
    }
    let rect_x0 = rect.x as i64;
    let rect_x1 = rect_x0 + (rect.width as i64);
    let p_y_q8 = fy64 * (SDF_Q8_ONE as i64) + (SDF_Q8_HALF as i64);
    let dy_r = (p_y_q8 - cy_r).abs();
    let qy_r = dy_r - (hy_r - r_r);

    if qy_r <= 0 {
        let s0 = rect_x0.clamp(cx0 as i64, cx1 as i64) as usize;
        let s1 = rect_x1.clamp(s0 as i64, cx1 as i64) as usize;
        return (s0, s1);
    }

    // Corner row (`qy_r > 0`): `inner_d < 0` iff `ox^2 + oy^2 <= r_r * (r_r - 1)`.
    if r_r <= 0 {
        return (cx0, cx0);
    }
    let oy = qy_r as u64;
    let oy_sq = oy.saturating_mul(oy);
    let r_u64 = r_r as u64;
    let r_thresh = r_u64.saturating_mul(r_u64 - 1);
    if oy_sq > r_thresh {
        let corner_px_r = if r_r <= SDF_Q8_HALF as i64 {
            0
        } else {
            (r_r - (SDF_Q8_HALF as i64) + 255) >> 8
        };
        let s0 = (rect_x0 + corner_px_r).clamp(cx0 as i64, cx1 as i64) as usize;
        let s1 = (rect_x1 - corner_px_r).clamp(s0 as i64, cx1 as i64) as usize;
        return (s0, s1);
    }

    let rem = r_thresh - oy_sq;
    let mut max_ox = isqrt_rounded_u64(rem);
    if max_ox.saturating_mul(max_ox) > rem {
        max_ox -= 1;
    }
    let half_span = (hx_r - r_r) + (max_ox as i64);
    let left_x = (cx_r - half_span - (SDF_Q8_HALF as i64) + 255).div_euclid(SDF_Q8_ONE as i64);
    let right_x = (cx_r + half_span - (SDF_Q8_HALF as i64)).div_euclid(SDF_Q8_ONE as i64) + 1;
    let s0 = left_x.max(rect_x0).clamp(cx0 as i64, cx1 as i64) as usize;
    let s1 = right_x.min(rect_x1).clamp(s0 as i64, cx1 as i64) as usize;
    (s0, s1)
}

/// Core clipped SDF rounded-rectangle drop shadow renderer shared by
/// [`render_sdf_drop_shadow`] and `glass_compositor_pass`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_sdf_drop_shadow_clipped(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    fb_stride: usize,
    rect: GlassPanelRect,
    shadow: &DropShadowConfig,
    clip_x0: usize,
    clip_y0: usize,
    clip_x1: usize,
    clip_y1: usize,
) -> usize {
    if rect.is_empty()
        || shadow.max_alpha == 0
        || fb_w == 0
        || fb_h == 0
        || fb_stride < fb_w
        || fb.len() < fb_h.saturating_mul(fb_stride)
    {
        return 0;
    }

    let shifted = GlassPanelRect::new(
        rect.x.saturating_add(shadow.offset_x),
        rect.y.saturating_add(shadow.offset_y),
        rect.width,
        rect.height,
    );

    // Conservative pixel bounding box of non-zero shadow alpha.
    let pad = (shadow.spread_px.max(0) as i64) + (shadow.blur_radius as i64) + 2;
    let bx0 = ((shifted.x as i64) - pad).max(0);
    let by0 = ((shifted.y as i64) - pad).max(0);
    let bx1 = ((shifted.x as i64) + (shifted.width as i64) + pad).min(fb_w as i64);
    let by1 = ((shifted.y as i64) + (shifted.height as i64) + pad).min(fb_h as i64);
    if bx1 <= bx0 || by1 <= by0 {
        return 0;
    }

    let cx0 = (bx0 as usize).max(clip_x0);
    let cy0 = (by0 as usize).max(clip_y0);
    let cx1 = (bx1 as usize).min(clip_x1);
    let cy1 = (by1 as usize).min(clip_y1);
    if cx1 <= cx0 || cy1 <= cy0 {
        return 0;
    }

    let ctx = ShadowContext::new(shifted, shadow);
    let hx_r = (rect.width as i64) * (SDF_Q8_HALF as i64);
    let hy_r = (rect.height as i64) * (SDF_Q8_HALF as i64);
    let cx_r = (rect.x as i64) * (SDF_Q8_ONE as i64) + hx_r;
    let cy_r = (rect.y as i64) * (SDF_Q8_ONE as i64) + hy_r;
    let r_r = ((shadow.corner_radius as i64) * (SDF_Q8_ONE as i64)).min(hx_r.min(hy_r));
    let mut shaded = 0usize;

    for fy in cy0..cy1 {
        let fb_row = &mut fb[fy * fb_stride..(fy + 1) * fb_stride];
        let p_y_q8 = (fy as i64) * (SDF_Q8_ONE as i64) + (SDF_Q8_HALF as i64);
        let dy_s = (p_y_q8 - ctx.cy_s).abs();
        let qy_s = dy_s - (ctx.hy_s - ctx.r_s);

        if shadow.clip_interior {
            let (skip_x0, skip_x1) =
                clip_interior_skip_span(fy, cx0, cx1, rect, hx_r, hy_r, cx_r, cy_r, r_r);
            if skip_x0 < skip_x1 {
                if cx0 < skip_x0 {
                    shaded += ctx.shade_span(fb_row, fy, cx0, skip_x0, dy_s, qy_s);
                }
                if skip_x1 < cx1 {
                    shaded += ctx.shade_span(fb_row, fy, skip_x1, cx1, dy_s, qy_s);
                }
                continue;
            }
        }

        shaded += ctx.shade_span(fb_row, fy, cx0, cx1, dy_s, qy_s);
    }

    shaded
}

/// Renders a pure-integer SDF rounded-rectangle drop shadow into framebuffer
/// `fb` (`0xAARRGGBB`, row stride `fb_stride`).
///
/// Returns the number of shadow pixels shaded (`0` if empty, zero alpha, or
/// completely clipped outside the framebuffer).
pub fn render_sdf_drop_shadow(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    fb_stride: usize,
    rect: GlassPanelRect,
    shadow: &DropShadowConfig,
) -> usize {
    render_sdf_drop_shadow_clipped(fb, fb_w, fb_h, fb_stride, rect, shadow, 0, 0, fb_w, fb_h)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn ch(px: u32, shift: u32) -> i32 {
        ((px >> shift) & 0xFF) as i32
    }

    #[test]
    fn kawase_constant_color_is_exact_with_clamped_borders() {
        let w = 16;
        let h = 16;
        let solid = 0xFF42_88C4u32;
        let src = vec![solid; w * h];
        let mut down = vec![0u32; (w / 2) * (h / 2)];
        let mut up = vec![0u32; w * h];

        dual_kawase_downsample(&src, w, h, &mut down, w / 2, h / 2, 1);
        assert!(
            down.iter().all(|&p| p == solid),
            "downsample must preserve constant color with zero border darkening"
        );

        dual_kawase_upsample(&down, w / 2, h / 2, &mut up, w, h, 1);
        assert!(
            up.iter().all(|&p| p == solid),
            "upsample must preserve constant color with zero border darkening"
        );
    }

    #[test]
    fn kawase_blur_converges_and_reduces_variance_with_passes() {
        let w = 32;
        let h = 32;
        // High-frequency checkerboard pattern.
        let mut base = vec![0u32; w * h];
        for y in 0..h {
            for x in 0..w {
                base[y * w + x] = if (x ^ y) & 1 == 0 {
                    0xFFFF_FFFF
                } else {
                    0xFF00_0000
                };
            }
        }

        let variance = |buf: &[u32]| -> u64 {
            let mean: u64 = buf.iter().map(|&p| (p & 0xFF) as u64).sum::<u64>() / (buf.len() as u64);
            buf.iter()
                .map(|&p| {
                    let d = (p & 0xFF) as i64 - mean as i64;
                    (d * d) as u64
                })
                .sum::<u64>()
                / (buf.len() as u64)
        };

        let var0 = variance(&base);
        let mut fb1 = base.clone();
        let mut fb3 = base.clone();

        let cfg1 = LiquidGlassConfig {
            passes: 1,
            offset: 1,
            tint_argb: 0x0000_0000, // pure blur, no tint
            corner_radius: 0,
            dither_strength: 0,
            dither_seed: 0,
            specular_rim_alpha: 0,
        };
        let cfg3 = LiquidGlassConfig { passes: 3, ..cfg1 };

        let rect = GlassPanelRect::new(0, 0, w as u32, h as u32);
        assert_eq!(apply_liquid_glass_panel(&mut fb1, w, h, w, rect, &cfg1), w * h);
        assert_eq!(apply_liquid_glass_panel(&mut fb3, w, h, w, rect, &cfg3), w * h);

        let var1 = variance(&fb1);
        let var3 = variance(&fb3);
        assert!(var1 < var0 / 2, "1 pass should significantly blur checkerboard: {var1} vs {var0}");
        assert!(var3 <= var1, "3 passes should converge further than 1 pass: {var3} vs {var1}");
    }

    #[test]
    fn kawase_and_glass_handle_zero_size_and_1x1_edge_cases() {
        let mut empty: Vec<u32> = Vec::new();
        let mut one = vec![0xFFAB_CD12u32];
        let mut dst_one = vec![0u32];

        // Zero-size: must not panic.
        dual_kawase_downsample(&[], 0, 0, &mut empty, 0, 0, 1);
        dual_kawase_upsample(&[], 0, 0, &mut empty, 0, 0, 1);
        assert_eq!(
            apply_liquid_glass_panel(
                &mut empty,
                0,
                0,
                0,
                GlassPanelRect::new(0, 0, 0, 0),
                &LiquidGlassConfig::frosted_dark(0x8010_2030),
            ),
            0
        );

        // 1x1: must preserve exact color and not panic.
        dual_kawase_downsample(&one, 1, 1, &mut dst_one, 1, 1, 2);
        assert_eq!(dst_one[0], 0xFFAB_CD12);
        dual_kawase_upsample(&dst_one, 1, 1, &mut one, 1, 1, 2);
        assert_eq!(one[0], 0xFFAB_CD12);

        // 1x1 glass panel with 4 passes and tint.
        let shaded = apply_liquid_glass_panel(
            &mut one,
            1,
            1,
            1,
            GlassPanelRect::new(0, 0, 1, 1),
            &LiquidGlassConfig {
                passes: 4,
                offset: 2,
                tint_argb: 0x8020_4060,
                corner_radius: 0,
                dither_strength: 0,
                dither_seed: 1,
                specular_rim_alpha: 0,
            },
        );
        assert_eq!(shaded, 1);
        // Should be ~50% blend of 0xABCD12 and 0x204060.
        assert!((ch(one[0], 16) - 0x65).abs() <= 2);
    }

    #[test]
    fn liquid_glass_dither_is_deterministic_and_bounded() {
        let w = 24;
        let h = 24;
        let mut fb_a = vec![0xFF80_8080u32; w * h];
        let mut fb_b = vec![0xFF80_8080u32; w * h];
        let cfg = LiquidGlassConfig {
            passes: 2,
            offset: 1,
            tint_argb: 0x0080_8080,
            corner_radius: 0,
            dither_strength: 4,
            dither_seed: 0xDEAD_BEEF,
            specular_rim_alpha: 0,
        };
        let rect = GlassPanelRect::new(0, 0, w as u32, h as u32);
        apply_liquid_glass_panel(&mut fb_a, w, h, w, rect, &cfg);
        apply_liquid_glass_panel(&mut fb_b, w, h, w, rect, &cfg);
        assert_eq!(fb_a, fb_b, "deterministic grain must produce bit-identical output");

        // Every pixel must remain within ±4 of 0x80 and not all identical.
        let mut distinct = false;
        for &p in &fb_a {
            let r = ch(p, 16);
            assert!((r - 0x80).abs() <= 4, "grain exceeded strength bound: {r}");
            if r != 0x80 {
                distinct = true;
            }
        }
        assert!(distinct, "grain should introduce subtle micro-variation");
    }

    #[test]
    fn sdf_rounded_rect_has_exact_four_way_symmetry_and_sign() {
        // Test both even and odd dimensions.
        for &(w, h, r) in &[(40u32, 30u32, 8u32), (41u32, 31u32, 9u32)] {
            let rect = GlassPanelRect::new(10, 20, w, h);
            let x_end = rect.x + w as i32 - 1;
            let y_end = rect.y + h as i32 - 1;

            // Center is strictly negative (inside).
            let cx = rect.x + (w as i32) / 2;
            let cy = rect.y + (h as i32) / 2;
            assert!(sdf_rounded_rect_q8(cx, cy, rect, r) < 0);

            // Far corner outside the rounded arc is positive.
            assert!(sdf_rounded_rect_q8(rect.x, rect.y, rect, r) > 0);

            // Bit-exact 4-way mirror symmetry across the entire bounding box + margin.
            for dy in -5..(h as i32 + 5) {
                for dx in -5..(w as i32 + 5) {
                    let x = rect.x + dx;
                    let y = rect.y + dy;
                    let mx = x_end - dx;
                    let my = y_end - dy;

                    let d_tl = sdf_rounded_rect_q8(x, y, rect, r);
                    let d_tr = sdf_rounded_rect_q8(mx, y, rect, r);
                    let d_bl = sdf_rounded_rect_q8(x, my, rect, r);
                    let d_br = sdf_rounded_rect_q8(mx, my, rect, r);
                    assert_eq!(d_tl, d_tr, "horizontal symmetry failed at ({dx},{dy})");
                    assert_eq!(d_tl, d_bl, "vertical symmetry failed at ({dx},{dy})");
                    assert_eq!(d_tl, d_br, "diagonal symmetry failed at ({dx},{dy})");
                }
            }
        }
    }

    #[test]
    fn sdf_drop_shadow_alpha_is_monotonically_decreasing_outward() {
        let blur = 12u32;
        let max_a = 180u8;
        let mut prev = max_a;
        // Sweep signed distance from -blur*256 to +blur*256.
        let limit = (blur as i32) * SDF_Q8_ONE + 128;
        for d in (-limit..=limit).step_by(16) {
            let a = shadow_alpha_from_sdf_q8(d, blur, max_a);
            assert!(
                a <= prev,
                "shadow alpha must be monotonically non-increasing: at d={d}, {a} > {prev}"
            );
            prev = a;
        }
        assert_eq!(shadow_alpha_from_sdf_q8(-limit, blur, max_a), max_a);
        assert_eq!(shadow_alpha_from_sdf_q8(limit, blur, max_a), 0);

        // Render into a white framebuffer and verify darkening decreases monotonically outward.
        let w = 80;
        let h = 80;
        let mut fb = vec![0xFFFF_FFFFu32; w * h];
        let rect = GlassPanelRect::new(20, 20, 40, 40);
        let cfg = DropShadowConfig {
            corner_radius: 8,
            spread_px: 2,
            blur_radius: 10,
            offset_x: 0,
            offset_y: 0,
            color_rgb: 0x0000_0000,
            max_alpha: 160,
            clip_interior: false,
        };
        let touched = render_sdf_drop_shadow(&mut fb, w, h, w, rect, &cfg);
        assert!(touched > 0);

        // Along the horizontal centerline moving right from center (40) to edge (79):
        // white background darkened by black shadow => red channel must be non-decreasing!
        let mut prev_r = 0i32;
        for x in 40..w {
            let r = ch(fb[40 * w + x], 16);
            assert!(
                r >= prev_r,
                "shadow brightness must be non-decreasing outward at x={x}: {r} < {prev_r}"
            );
            prev_r = r;
        }
        assert_eq!(ch(fb[40 * w + 79], 16), 255, "far outside shadow must be untouched white");
    }

    #[test]
    fn isqrt_rounded_matches_exact_boundaries() {
        assert_eq!(isqrt_rounded_u64(0), 0);
        assert_eq!(isqrt_rounded_u64(1), 1);
        assert_eq!(isqrt_rounded_u64(2), 1);
        assert_eq!(isqrt_rounded_u64(3), 2);
        assert_eq!(isqrt_rounded_u64(4), 2);
        assert_eq!(isqrt_rounded_u64(65_536), 256);
        // 256^2 + 256^2 = 131_072; sqrt = 362.038... -> 362.
        assert_eq!(isqrt_rounded_u64(131_072), 362);
    }
}
