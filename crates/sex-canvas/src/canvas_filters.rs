// SPDX-License-Identifier: GPL-3.0-only
//! HTML5 Canvas2D CSS filter chain parser and `#![no_std]` + `alloc` pixel
//! pipeline for SexOS premultiplied `0xAARRGGBB` buffers.
//!
//! Implements W3C Filter Effects Level 1 primitives:
//! - [`parse_css_filter_list`] parses whitespace-separated CSS filter functions
//!   (`blur`, `brightness`, `contrast`, `grayscale`, `saturate`, `sepia`,
//!   `hue-rotate`, `invert`, `opacity`, `drop-shadow`) and `"none"`.
//! - [`ColorMatrix`] fuses consecutive per-pixel color transforms
//!   (`Brightness`, `Contrast`, `Grayscale`, `Saturate`, `Sepia`, `HueRotate`,
//!   `Invert`, `Opacity`) into a single 3×3 matrix + RGB bias + alpha scale.
//! - [`gaussian_blur`] performs separable 1D Gaussian convolution (exact kernel
//!   for `sigma <= 16.0`, 3-pass separable box-blur approximation for larger
//!   radii) directly in premultiplied `0xAARRGGBB` space.
//! - [`apply_filter_chain`] executes an arbitrary slice of [`CanvasFilter`]s
//!   in-place, including offset blurred drop-shadow compositing.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::PI;
use libm::{ceilf, cosf, expf, floorf, sinf, sqrtf};

use crate::Color;

/// Maximum `sigma` that uses an exact separable Gaussian kernel before
/// switching to the O(1)-per-pixel 3-pass separable box blur approximation.
const EXACT_GAUSSIAN_MAX_SIGMA: f32 = 16.0;

/// Minimum `sigma` below which a Gaussian kernel is indistinguishable from an
/// identity delta on 8-bit channels (and `sigma * sigma` risks underflowing to
/// zero in `f32`).
const MIN_BLUR_SIGMA: f32 = 1.0e-3;

/// Upper bound on `sigma` for the 3-pass box blur approximation so huge finite
/// radii (e.g. `1e9`) cannot overflow `f32` squaring or `usize` diameter math.
const MAX_BLUR_SIGMA: f32 = 4096.0;

/// Maximum per-pass box-blur radius corresponding to [`MAX_BLUR_SIGMA`].
const MAX_BLUR_RADIUS: usize = 4096;

/// Errors returned by [`parse_css_filter_list`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterParseError {
    /// An unknown CSS filter function name was encountered.
    UnknownFunction { offset: usize },
    /// Expected `'('` after a filter function name.
    ExpectedOpenParen { offset: usize },
    /// Missing closing `')'` for a filter function call.
    UnclosedParen { offset: usize },
    /// An argument could not be parsed as a valid number, percentage, length,
    /// angle, or color.
    InvalidArgument { offset: usize },
    /// A filter received a negative value where only non-negative values are
    /// valid (e.g. `blur(-2px)`, `brightness(-1)`).
    NegativeValue { offset: usize },
    /// Unexpected trailing tokens inside a filter's argument list.
    TrailingTokens { offset: usize },
}

/// A single parsed HTML5 Canvas2D / CSS Filter Effects Level 1 filter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CanvasFilter {
    /// Gaussian blur with standard deviation in pixels (`blur(5px)`).
    Blur(f32),
    /// Linear brightness multiplier (`brightness(1.2)` / `brightness(120%)`).
    Brightness(f32),
    /// Linear contrast multiplier (`contrast(1.5)` / `contrast(150%)`).
    Contrast(f32),
    /// Grayscale amount in `[0.0, 1.0]` (`grayscale(100%)`).
    Grayscale(f32),
    /// Saturation multiplier (`saturate(200%)`).
    Saturate(f32),
    /// Sepia tone amount in `[0.0, 1.0]` (`sepia(80%)`).
    Sepia(f32),
    /// Hue rotation angle in degrees (`hue-rotate(90deg)`).
    HueRotate(f32),
    /// Inversion amount in `[0.0, 1.0]` (`invert(100%)`).
    Invert(f32),
    /// Alpha opacity multiplier in `[0.0, 1.0]` (`opacity(50%)`).
    Opacity(f32),
    /// Offset blurred drop shadow (`drop-shadow(dx dy blur color)`).
    DropShadow {
        offset_x: f32,
        offset_y: f32,
        blur_radius: f32,
        color: Color,
    },
}

/// Fused 3×3 RGB color matrix + additive bias + scalar alpha multiplier.
///
/// Operates on unpremultiplied `[0.0, 1.0]` RGB channels:
///
/// ```text
/// r' = m[0]*r + m[1]*g + m[2]*b + bias[0]
/// g' = m[3]*r + m[4]*g + m[5]*b + bias[1]
/// b' = m[6]*r + m[7]*g + m[8]*b + bias[2]
/// a' = a * alpha_scale
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorMatrix {
    /// Row-major 3×3 RGB transform matrix.
    pub m: [f32; 9],
    /// Additive RGB bias in `[0.0, 1.0]` normalized channel space.
    pub bias: [f32; 3],
    /// Scalar multiplier applied to the alpha channel.
    pub alpha_scale: f32,
}

impl Default for ColorMatrix {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl ColorMatrix {
    /// The identity color matrix (no-op).
    #[inline]
    pub const fn identity() -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            bias: [0.0, 0.0, 0.0],
            alpha_scale: 1.0,
        }
    }

    /// Returns `true` if this matrix is within `1e-5` of the identity.
    pub fn is_identity(&self) -> bool {
        const EPS: f32 = 1.0e-5;
        let id = Self::identity();
        for i in 0..9 {
            if !(libm::fabsf(self.m[i] - id.m[i]) <= EPS) {
                return false;
            }
        }
        for i in 0..3 {
            if !(libm::fabsf(self.bias[i]) <= EPS) {
                return false;
            }
        }
        libm::fabsf(self.alpha_scale - 1.0) <= EPS
    }

    /// True if this matrix maps every input in `[0, 1]` into `[0, 1]` on every channel,
    /// so the clamp after it never changes a value and fusing it with the next matrix
    /// gives the same result as applying both.
    pub fn never_clips(&self) -> bool {
        const EPS: f32 = 1e-6;
        let rows_ok = (0..3).all(|row| {
            let coeffs = &self.m[row * 3..row * 3 + 3];
            let lo: f32 = coeffs.iter().filter(|c| **c < 0.0).sum::<f32>() + self.bias[row];
            let hi: f32 = coeffs.iter().filter(|c| **c > 0.0).sum::<f32>() + self.bias[row];
            lo >= -EPS && hi <= 1.0 + EPS
        });
        rows_ok && self.alpha_scale >= 0.0 && self.alpha_scale <= 1.0 + EPS
    }

    /// Composes `self` followed by `next` (`next(self(rgb))`).
    pub fn compose(&self, next: &ColorMatrix) -> ColorMatrix {
        let a = &self.m;
        let b = &next.m;
        let mut m = [0.0f32; 9];
        for row in 0..3 {
            for col in 0..3 {
                m[row * 3 + col] = b[row * 3] * a[col]
                    + b[row * 3 + 1] * a[3 + col]
                    + b[row * 3 + 2] * a[6 + col];
            }
        }
        let bias = [
            b[0] * self.bias[0] + b[1] * self.bias[1] + b[2] * self.bias[2] + next.bias[0],
            b[3] * self.bias[0] + b[4] * self.bias[1] + b[5] * self.bias[2] + next.bias[1],
            b[6] * self.bias[0] + b[7] * self.bias[1] + b[8] * self.bias[2] + next.bias[2],
        ];
        ColorMatrix {
            m,
            bias,
            alpha_scale: self.alpha_scale * next.alpha_scale,
        }
    }

    /// Converts a per-pixel color [`CanvasFilter`] into its [`ColorMatrix`].
    /// Returns `None` for spatial filters (`Blur`, `DropShadow`).
    pub fn from_filter(filter: CanvasFilter) -> Option<Self> {
        match filter {
            CanvasFilter::Brightness(amount) => {
                if !amount.is_finite() {
                    return Some(Self::identity());
                }
                let s = amount.max(0.0);
                Some(Self {
                    m: [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s],
                    bias: [0.0, 0.0, 0.0],
                    alpha_scale: 1.0,
                })
            }
            CanvasFilter::Contrast(amount) => {
                if !amount.is_finite() {
                    return Some(Self::identity());
                }
                let c = amount.max(0.0);
                let b = 0.5 * (1.0 - c);
                Some(Self {
                    m: [c, 0.0, 0.0, 0.0, c, 0.0, 0.0, 0.0, c],
                    bias: [b, b, b],
                    alpha_scale: 1.0,
                })
            }
            CanvasFilter::Grayscale(amount) => {
                if !amount.is_finite() {
                    return Some(Self::identity());
                }
                let k = 1.0 - amount.clamp(0.0, 1.0);
                Some(Self {
                    m: [
                        0.2126 + 0.7874 * k,
                        0.7152 - 0.7152 * k,
                        0.0722 - 0.0722 * k,
                        0.2126 - 0.2126 * k,
                        0.7152 + 0.2848 * k,
                        0.0722 - 0.0722 * k,
                        0.2126 - 0.2126 * k,
                        0.7152 - 0.7152 * k,
                        0.0722 + 0.9278 * k,
                    ],
                    bias: [0.0, 0.0, 0.0],
                    alpha_scale: 1.0,
                })
            }
            CanvasFilter::Saturate(amount) => {
                if !amount.is_finite() {
                    return Some(Self::identity());
                }
                let s = amount.max(0.0);
                Some(Self {
                    m: [
                        0.213 + 0.787 * s,
                        0.715 - 0.715 * s,
                        0.072 - 0.072 * s,
                        0.213 - 0.213 * s,
                        0.715 + 0.285 * s,
                        0.072 - 0.072 * s,
                        0.213 - 0.213 * s,
                        0.715 - 0.715 * s,
                        0.072 + 0.928 * s,
                    ],
                    bias: [0.0, 0.0, 0.0],
                    alpha_scale: 1.0,
                })
            }
            CanvasFilter::Sepia(amount) => {
                if !amount.is_finite() {
                    return Some(Self::identity());
                }
                let k = 1.0 - amount.clamp(0.0, 1.0);
                Some(Self {
                    m: [
                        0.393 + 0.607 * k,
                        0.769 - 0.769 * k,
                        0.189 - 0.189 * k,
                        0.349 - 0.349 * k,
                        0.686 + 0.314 * k,
                        0.168 - 0.168 * k,
                        0.272 - 0.272 * k,
                        0.534 - 0.534 * k,
                        0.131 + 0.869 * k,
                    ],
                    bias: [0.0, 0.0, 0.0],
                    alpha_scale: 1.0,
                })
            }
            CanvasFilter::HueRotate(degrees) => {
                if !degrees.is_finite() {
                    return Some(Self::identity());
                }
                let rad = degrees * (PI / 180.0);
                let c = cosf(rad);
                let s = sinf(rad);
                Some(Self {
                    m: [
                        0.213 + c * 0.787 - s * 0.213,
                        0.715 - c * 0.715 - s * 0.715,
                        0.072 - c * 0.072 + s * 0.928,
                        0.213 - c * 0.213 + s * 0.143,
                        0.715 + c * 0.285 + s * 0.140,
                        0.072 - c * 0.072 - s * 0.283,
                        0.213 - c * 0.213 - s * 0.787,
                        0.715 - c * 0.715 + s * 0.715,
                        0.072 + c * 0.928 + s * 0.072,
                    ],
                    bias: [0.0, 0.0, 0.0],
                    alpha_scale: 1.0,
                })
            }
            CanvasFilter::Invert(amount) => {
                if !amount.is_finite() {
                    return Some(Self::identity());
                }
                let t = amount.clamp(0.0, 1.0);
                let scale = 1.0 - 2.0 * t;
                Some(Self {
                    m: [scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale],
                    bias: [t, t, t],
                    alpha_scale: 1.0,
                })
            }
            CanvasFilter::Opacity(amount) => {
                if !amount.is_finite() {
                    return Some(Self::identity());
                }
                Some(Self {
                    m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    bias: [0.0, 0.0, 0.0],
                    alpha_scale: amount.clamp(0.0, 1.0),
                })
            }
            CanvasFilter::Blur(_) | CanvasFilter::DropShadow { .. } => None,
        }
    }

    /// Applies this matrix to a single premultiplied `0xAARRGGBB` pixel.
    #[inline]
    pub fn apply_pixel(&self, px: u32) -> u32 {
        let a_u8 = (px >> 24) & 0xFF;
        if a_u8 == 0 {
            return 0;
        }
        const INV_255: f32 = 1.0 / 255.0;

        if a_u8 == 255 {
            let na = self.alpha_scale.clamp(0.0, 1.0);
            let oa = (na * 255.0 + 0.5) as u32;
            if oa == 0 {
                return 0;
            }
            let r = ((px >> 16) & 0xFF) as f32 * INV_255;
            let g = ((px >> 8) & 0xFF) as f32 * INV_255;
            let b = (px & 0xFF) as f32 * INV_255;

            let nr = (self.m[0] * r + self.m[1] * g + self.m[2] * b + self.bias[0]).clamp(0.0, 1.0);
            let ng = (self.m[3] * r + self.m[4] * g + self.m[5] * b + self.bias[1]).clamp(0.0, 1.0);
            let nb = (self.m[6] * r + self.m[7] * g + self.m[8] * b + self.bias[2]).clamp(0.0, 1.0);

            let or = (nr * na * 255.0 + 0.5) as u32;
            let og = (ng * na * 255.0 + 0.5) as u32;
            let ob = (nb * na * 255.0 + 0.5) as u32;
            return (oa.min(255) << 24) | (or.min(oa) << 16) | (og.min(oa) << 8) | ob.min(oa);
        }

        let a = a_u8 as f32 * INV_255;
        let inv_a = 1.0 / a;
        let r = (((px >> 16) & 0xFF) as f32 * INV_255 * inv_a).clamp(0.0, 1.0);
        let g = (((px >> 8) & 0xFF) as f32 * INV_255 * inv_a).clamp(0.0, 1.0);
        let b = ((px & 0xFF) as f32 * INV_255 * inv_a).clamp(0.0, 1.0);

        let nr = (self.m[0] * r + self.m[1] * g + self.m[2] * b + self.bias[0]).clamp(0.0, 1.0);
        let ng = (self.m[3] * r + self.m[4] * g + self.m[5] * b + self.bias[1]).clamp(0.0, 1.0);
        let nb = (self.m[6] * r + self.m[7] * g + self.m[8] * b + self.bias[2]).clamp(0.0, 1.0);
        let na = (a * self.alpha_scale).clamp(0.0, 1.0);

        let oa = (na * 255.0 + 0.5) as u32;
        if oa == 0 {
            return 0;
        }
        let or = (nr * na * 255.0 + 0.5) as u32;
        let og = (ng * na * 255.0 + 0.5) as u32;
        let ob = (nb * na * 255.0 + 0.5) as u32;
        (oa.min(255) << 24) | (or.min(oa) << 16) | (og.min(oa) << 8) | ob.min(oa)
    }

    /// Applies this matrix in-place to an entire premultiplied pixel buffer.
    pub fn apply_buffer(&self, buf: &mut [u32]) {
        if buf.is_empty() || self.is_identity() {
            return;
        }
        // Fall back to scalar `apply_pixel` if any caller constructed a non-finite matrix.
        let all_finite = self.m.iter().all(|v| v.is_finite())
            && self.bias.iter().all(|v| v.is_finite())
            && self.alpha_scale.is_finite();
        if !all_finite {
            for px in buf.iter_mut() {
                *px = self.apply_pixel(*px);
            }
            return;
        }

        const INV_255: f32 = 1.0 / 255.0;
        let na_opaque = clamp01(self.alpha_scale);
        let oa_opaque = (na_opaque * 255.0 + 0.5) as u32;
        if oa_opaque == 0 {
            buf.fill(0);
            return;
        }

        let m0 = self.m[0];
        let m1 = self.m[1];
        let m2 = self.m[2];
        let m3 = self.m[3];
        let m4 = self.m[4];
        let m5 = self.m[5];
        let m6 = self.m[6];
        let m7 = self.m[7];
        let m8 = self.m[8];
        let b0 = self.bias[0];
        let b1 = self.bias[1];
        let b2 = self.bias[2];
        let alpha_scale = self.alpha_scale;
        let oa_shift = oa_opaque.min(255) << 24;

        let is_diagonal =
            m1 == 0.0 && m2 == 0.0 && m3 == 0.0 && m5 == 0.0 && m6 == 0.0 && m7 == 0.0;
        let is_uniform_rows = !is_diagonal
            && m0 == m3
            && m0 == m6
            && m1 == m4
            && m1 == m7
            && m2 == m5
            && m2 == m8
            && b0 == b1
            && b0 == b2;

        // Fast path 1: Diagonal ColorMatrix (Brightness, Contrast, Invert, Opacity, and
        // any composition of them) -> 3 pre-shifted 256-entry LUTs for opaque blocks (0 float ops/px).
        if is_diagonal {
            let mut lut_r = [0u32; 256];
            let mut lut_g = [0u32; 256];
            let mut lut_b = [0u32; 256];
            for v in 0..256usize {
                let f = v as f32 * INV_255;
                let nr = clamp01(m0 * f + b0);
                let ng = clamp01(m4 * f + b1);
                let nb = clamp01(m8 * f + b2);
                let or = ((nr * na_opaque * 255.0 + 0.5) as u32).min(oa_opaque);
                let og = ((ng * na_opaque * 255.0 + 0.5) as u32).min(oa_opaque);
                let ob = ((nb * na_opaque * 255.0 + 0.5) as u32).min(oa_opaque);
                lut_r[v] = or << 16;
                lut_g[v] = og << 8;
                lut_b[v] = ob;
            }

            let mut chunks = buf.chunks_exact_mut(64);
            for block in &mut chunks {
                let mut and_all = u32::MAX;
                let mut or_all = 0u32;
                for &p in block.iter() {
                    and_all &= p;
                    or_all |= p;
                }
                if or_all == 0 {
                    continue;
                }
                if (or_all >> 24) == 0 {
                    block.fill(0);
                    continue;
                }
                if and_all >= 0xFF00_0000 {
                    // Unroll 4x to hide L1 LUT load latency.
                    let mut p4 = block.chunks_exact_mut(4);
                    for g in &mut p4 {
                        let p0 = g[0];
                        let p1 = g[1];
                        let p2 = g[2];
                        let p3 = g[3];
                        g[0] = oa_shift
                            | lut_r[((p0 >> 16) & 0xFF) as usize]
                            | lut_g[((p0 >> 8) & 0xFF) as usize]
                            | lut_b[(p0 & 0xFF) as usize];
                        g[1] = oa_shift
                            | lut_r[((p1 >> 16) & 0xFF) as usize]
                            | lut_g[((p1 >> 8) & 0xFF) as usize]
                            | lut_b[(p1 & 0xFF) as usize];
                        g[2] = oa_shift
                            | lut_r[((p2 >> 16) & 0xFF) as usize]
                            | lut_g[((p2 >> 8) & 0xFF) as usize]
                            | lut_b[(p2 & 0xFF) as usize];
                        g[3] = oa_shift
                            | lut_r[((p3 >> 16) & 0xFF) as usize]
                            | lut_g[((p3 >> 8) & 0xFF) as usize]
                            | lut_b[(p3 & 0xFF) as usize];
                    }
                } else if alpha_scale == 1.0 {
                    // Branchless NEON-vectorizable semi-transparent diagonal block
                    // (alpha_scale == 1.0 skips na/oa scaling, 0-ULP bit-exact).
                    for px in block.iter_mut() {
                        let p = *px;
                        let a_u8 = p >> 24;
                        let a = a_u8 as f32 * INV_255;
                        let safe_a = if a_u8 == 0 { 1.0 } else { a };
                        let inv_a = 1.0 / safe_a;
                        let r = clamp01(((p >> 16) & 0xFF) as f32 * INV_255 * inv_a);
                        let g = clamp01(((p >> 8) & 0xFF) as f32 * INV_255 * inv_a);
                        let b = clamp01((p & 0xFF) as f32 * INV_255 * inv_a);
                        let nr = clamp01(m0 * r + b0);
                        let ng = clamp01(m4 * g + b1);
                        let nb = clamp01(m8 * b + b2);
                        let or = ((nr * a * 255.0 + 0.5) as u32).min(a_u8);
                        let og = ((ng * a * 255.0 + 0.5) as u32).min(a_u8);
                        let ob = ((nb * a * 255.0 + 0.5) as u32).min(a_u8);
                        *px = (a_u8 << 24) | (or << 16) | (og << 8) | ob;
                    }
                } else {
                    // Branchless NEON-vectorizable semi-transparent diagonal block.
                    for px in block.iter_mut() {
                        let p = *px;
                        let a_u8 = p >> 24;
                        let a = a_u8 as f32 * INV_255;
                        let safe_a = if a_u8 == 0 { 1.0 } else { a };
                        let inv_a = 1.0 / safe_a;
                        let r = clamp01(((p >> 16) & 0xFF) as f32 * INV_255 * inv_a);
                        let g = clamp01(((p >> 8) & 0xFF) as f32 * INV_255 * inv_a);
                        let b = clamp01((p & 0xFF) as f32 * INV_255 * inv_a);
                        let nr = clamp01(m0 * r + b0);
                        let ng = clamp01(m4 * g + b1);
                        let nb = clamp01(m8 * b + b2);
                        let na = clamp01(a * alpha_scale);
                        let oa = (na * 255.0 + 0.5) as u32;
                        let or = ((nr * na * 255.0 + 0.5) as u32).min(oa);
                        let og = ((ng * na * 255.0 + 0.5) as u32).min(oa);
                        let ob = ((nb * na * 255.0 + 0.5) as u32).min(oa);
                        *px = (oa.min(255) << 24) | (or << 16) | (og << 8) | ob;
                    }
                }
            }
            for px in chunks.into_remainder() {
                let p = *px;
                if p >= 0xFF00_0000 {
                    *px = oa_shift
                        | lut_r[((p >> 16) & 0xFF) as usize]
                        | lut_g[((p >> 8) & 0xFF) as usize]
                        | lut_b[(p & 0xFF) as usize];
                } else {
                    *px = self.apply_pixel(p);
                }
            }
            return;
        }

        // General / uniform-row 3x3 ColorMatrix path.
        let opaque_unit_alpha = na_opaque == 1.0;
        let unit_alpha_scale = alpha_scale == 1.0;

        let mut chunks = buf.chunks_exact_mut(64);
        for block in &mut chunks {
            let mut and_all = u32::MAX;
            let mut or_all = 0u32;
            for &p in block.iter() {
                and_all &= p;
                or_all |= p;
            }
            if or_all == 0 {
                continue;
            }
            if (or_all >> 24) == 0 {
                block.fill(0);
                continue;
            }

            if and_all >= 0xFF00_0000 {
                if is_uniform_rows {
                    // Grayscale-style uniform 3-row matrix: 1 dot product instead of 3.
                    for px in block.iter_mut() {
                        let p = *px;
                        let r = ((p >> 16) & 0xFF) as f32 * INV_255;
                        let g = ((p >> 8) & 0xFF) as f32 * INV_255;
                        let b = (p & 0xFF) as f32 * INV_255;
                        let nv = clamp01(m0 * r + m1 * g + m2 * b + b0);
                        let ov = if opaque_unit_alpha {
                            (nv * 255.0 + 0.5) as u32
                        } else {
                            (nv * na_opaque * 255.0 + 0.5) as u32
                        };
                        *px = oa_shift | (ov * 0x0001_0101);
                    }
                } else if opaque_unit_alpha {
                    // 64-pixel unconditional opaque SIMD block with alpha_scale >= 1.0
                    // (saves 3 multiplies per pixel while remaining 0-ULP bit-exact).
                    for px in block.iter_mut() {
                        let p = *px;
                        let r = ((p >> 16) & 0xFF) as f32 * INV_255;
                        let g = ((p >> 8) & 0xFF) as f32 * INV_255;
                        let b = (p & 0xFF) as f32 * INV_255;
                        let nr = clamp01(m0 * r + m1 * g + m2 * b + b0);
                        let ng = clamp01(m3 * r + m4 * g + m5 * b + b1);
                        let nb = clamp01(m6 * r + m7 * g + m8 * b + b2);
                        let or = (nr * 255.0 + 0.5) as u32;
                        let og = (ng * 255.0 + 0.5) as u32;
                        let ob = (nb * 255.0 + 0.5) as u32;
                        *px = oa_shift | (or << 16) | (og << 8) | ob;
                    }
                } else {
                    for px in block.iter_mut() {
                        let p = *px;
                        let r = ((p >> 16) & 0xFF) as f32 * INV_255;
                        let g = ((p >> 8) & 0xFF) as f32 * INV_255;
                        let b = (p & 0xFF) as f32 * INV_255;
                        let nr = clamp01(m0 * r + m1 * g + m2 * b + b0);
                        let ng = clamp01(m3 * r + m4 * g + m5 * b + b1);
                        let nb = clamp01(m6 * r + m7 * g + m8 * b + b2);
                        let or = (nr * na_opaque * 255.0 + 0.5) as u32;
                        let og = (ng * na_opaque * 255.0 + 0.5) as u32;
                        let ob = (nb * na_opaque * 255.0 + 0.5) as u32;
                        *px = oa_shift | (or << 16) | (og << 8) | ob;
                    }
                }
            } else if is_uniform_rows && unit_alpha_scale {
                // Branchless NEON SIMD uniform-row (Grayscale) semi-transparent block.
                for px in block.iter_mut() {
                    let p = *px;
                    let a_u8 = p >> 24;
                    let a = a_u8 as f32 * INV_255;
                    let safe_a = if a_u8 == 0 { 1.0 } else { a };
                    let inv_a = 1.0 / safe_a;
                    let r = clamp01(((p >> 16) & 0xFF) as f32 * INV_255 * inv_a);
                    let g = clamp01(((p >> 8) & 0xFF) as f32 * INV_255 * inv_a);
                    let b = clamp01((p & 0xFF) as f32 * INV_255 * inv_a);
                    let nv = clamp01(m0 * r + m1 * g + m2 * b + b0);
                    let ov = ((nv * a * 255.0 + 0.5) as u32).min(a_u8);
                    *px = (a_u8 << 24) | (ov * 0x0001_0101);
                }
            } else if unit_alpha_scale {
                // Branchless NEON SIMD semi-transparent 3x3 block (alpha_scale == 1.0
                // skips na/oa multiply+clamp+round while staying 0-ULP bit-exact).
                for px in block.iter_mut() {
                    let p = *px;
                    let a_u8 = p >> 24;
                    let a = a_u8 as f32 * INV_255;
                    let safe_a = if a_u8 == 0 { 1.0 } else { a };
                    let inv_a = 1.0 / safe_a;
                    let r = clamp01(((p >> 16) & 0xFF) as f32 * INV_255 * inv_a);
                    let g = clamp01(((p >> 8) & 0xFF) as f32 * INV_255 * inv_a);
                    let b = clamp01((p & 0xFF) as f32 * INV_255 * inv_a);
                    let nr = clamp01(m0 * r + m1 * g + m2 * b + b0);
                    let ng = clamp01(m3 * r + m4 * g + m5 * b + b1);
                    let nb = clamp01(m6 * r + m7 * g + m8 * b + b2);
                    let or = ((nr * a * 255.0 + 0.5) as u32).min(a_u8);
                    let og = ((ng * a * 255.0 + 0.5) as u32).min(a_u8);
                    let ob = ((nb * a * 255.0 + 0.5) as u32).min(a_u8);
                    *px = (a_u8 << 24) | (or << 16) | (og << 8) | ob;
                }
            } else {
                // Branchless NEON SIMD semi-transparent 3x3 block (general alpha_scale).
                for px in block.iter_mut() {
                    let p = *px;
                    let a_u8 = p >> 24;
                    let a = a_u8 as f32 * INV_255;
                    let safe_a = if a_u8 == 0 { 1.0 } else { a };
                    let inv_a = 1.0 / safe_a;
                    let r = clamp01(((p >> 16) & 0xFF) as f32 * INV_255 * inv_a);
                    let g = clamp01(((p >> 8) & 0xFF) as f32 * INV_255 * inv_a);
                    let b = clamp01((p & 0xFF) as f32 * INV_255 * inv_a);
                    let nr = clamp01(m0 * r + m1 * g + m2 * b + b0);
                    let ng = clamp01(m3 * r + m4 * g + m5 * b + b1);
                    let nb = clamp01(m6 * r + m7 * g + m8 * b + b2);
                    let na = clamp01(a * alpha_scale);
                    let oa = (na * 255.0 + 0.5) as u32;
                    let or = ((nr * na * 255.0 + 0.5) as u32).min(oa);
                    let og = ((ng * na * 255.0 + 0.5) as u32).min(oa);
                    let ob = ((nb * na * 255.0 + 0.5) as u32).min(oa);
                    *px = (oa.min(255) << 24) | (or << 16) | (og << 8) | ob;
                }
            }
        }
        for px in chunks.into_remainder() {
            *px = self.apply_pixel(*px);
        }
    }
}

/// Branchless `[0.0, 1.0]` clamp for finite `f32` values (compiles to hardware
/// `fmaxnm` + `fminnm` without `f32::clamp`'s panic/NaN branch).
#[inline(always)]
fn clamp01(x: f32) -> f32 {
    x.max(0.0).min(1.0)
}

// ---------------------------------------------------------------------------
// CSS filter string parser
// ---------------------------------------------------------------------------

#[inline]
fn is_wsp(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C)
}

#[inline]
fn eq_ignore_ascii_case(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_wsp(&mut self) {
        while self.pos < self.bytes.len() && is_wsp(self.bytes[self.pos]) {
            self.pos += 1;
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn read_ident(&mut self) -> &'a str {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        &self.src[start..self.pos]
    }

    /// Reads the balanced content inside `(...)`, handling nested parens such
    /// as `drop-shadow(2px 4px 6px rgba(0, 0, 0, 0.5))`.
    fn read_paren_body(&mut self) -> Result<(&'a str, usize), FilterParseError> {
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'(' {
            return Err(FilterParseError::ExpectedOpenParen { offset: self.pos });
        }
        self.pos += 1;
        let body_start = self.pos;
        let mut depth: u32 = 1;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        let body = &self.src[body_start..self.pos];
                        self.pos += 1;
                        return Ok((body, body_start));
                    }
                }
                _ => {}
            }
            self.pos += 1;
        }
        Err(FilterParseError::UnclosedParen {
            offset: body_start.saturating_sub(1),
        })
    }
}

/// Parses a finite `f32` prefix and returns `(value, remainder_slice)`.
fn parse_f32_prefix(s: &str) -> Option<(f32, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let mut has_digit = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        has_digit = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digit = true;
            i += 1;
        }
    }
    if !has_digit {
        return None;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let exp_start = i;
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let mut exp_digits = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            exp_digits = true;
            i += 1;
        }
        if !exp_digits {
            i = exp_start;
        }
    }
    let val = s[..i].parse::<f32>().ok()?;
    if !val.is_finite() {
        return None;
    }
    Some((val, &s[i..]))
}

fn parse_number_or_percentage(
    body: &str,
    offset: usize,
    default_if_empty: f32,
) -> Result<f32, FilterParseError> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Ok(default_if_empty);
    }
    let (val, rest) = parse_f32_prefix(trimmed).ok_or(FilterParseError::InvalidArgument { offset })?;
    let unit = rest.trim();
    let result = if unit.is_empty() {
        val
    } else if unit == "%" {
        val * 0.01
    } else {
        return Err(FilterParseError::InvalidArgument { offset });
    };
    if result < 0.0 {
        return Err(FilterParseError::NegativeValue { offset });
    }
    Ok(result)
}

fn parse_length_px(token: &str, offset: usize) -> Result<f32, FilterParseError> {
    let (val, rest) = parse_f32_prefix(token).ok_or(FilterParseError::InvalidArgument { offset })?;
    if rest.is_empty() {
        if val == 0.0 {
            return Ok(0.0);
        }
        return Err(FilterParseError::InvalidArgument { offset });
    }
    if eq_ignore_ascii_case(rest, "px") {
        Ok(val)
    } else {
        Err(FilterParseError::InvalidArgument { offset })
    }
}

fn parse_angle_deg(body: &str, offset: usize) -> Result<f32, FilterParseError> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
    }
    let (val, rest) = parse_f32_prefix(trimmed).ok_or(FilterParseError::InvalidArgument { offset })?;
    let unit = rest.trim();
    if unit.is_empty() {
        if val == 0.0 {
            return Ok(0.0);
        }
        return Err(FilterParseError::InvalidArgument { offset });
    }
    if eq_ignore_ascii_case(unit, "deg") {
        Ok(val)
    } else if eq_ignore_ascii_case(unit, "rad") {
        Ok(val * (180.0 / PI))
    } else if eq_ignore_ascii_case(unit, "grad") {
        Ok(val * 0.9)
    } else if eq_ignore_ascii_case(unit, "turn") {
        Ok(val * 360.0)
    } else {
        Err(FilterParseError::InvalidArgument { offset })
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn hex_byte(hi: u8, lo: u8) -> Option<u8> {
    Some((hex_nibble(hi)? << 4) | hex_nibble(lo)?)
}

fn parse_css_color(token: &str) -> Option<Color> {
    let s = token.trim();
    if let Some(hex) = s.strip_prefix('#') {
        let b = hex.as_bytes();
        return match b.len() {
            3 => {
                let r = hex_nibble(b[0])? * 17;
                let g = hex_nibble(b[1])? * 17;
                let bl = hex_nibble(b[2])? * 17;
                Some(Color::rgb(r, g, bl))
            }
            4 => {
                let r = hex_nibble(b[0])? * 17;
                let g = hex_nibble(b[1])? * 17;
                let bl = hex_nibble(b[2])? * 17;
                let a = hex_nibble(b[3])? * 17;
                Some(Color::rgba(r, g, bl, a))
            }
            6 => Some(Color::rgb(
                hex_byte(b[0], b[1])?,
                hex_byte(b[2], b[3])?,
                hex_byte(b[4], b[5])?,
            )),
            8 => Some(Color::rgba(
                hex_byte(b[0], b[1])?,
                hex_byte(b[2], b[3])?,
                hex_byte(b[4], b[5])?,
                hex_byte(b[6], b[7])?,
            )),
            _ => None,
        };
    }

    if let Some(open) = s.find('(') {
        if !s.ends_with(')') {
            return None;
        }
        let func = s[..open].trim();
        let inner = &s[open + 1..s.len() - 1];
        if eq_ignore_ascii_case(func, "rgb") || eq_ignore_ascii_case(func, "rgba") {
            let mut parts = [""; 4];
            let mut part_len = 0usize;
            for chunk in inner.split(|c: char| c == ',' || c == '/' || c.is_ascii_whitespace()) {
                let t = chunk.trim();
                if !t.is_empty() {
                    if part_len >= 4 {
                        return None;
                    }
                    parts[part_len] = t;
                    part_len += 1;
                }
            }
            if part_len != 3 && part_len != 4 {
                return None;
            }
            let parse_chan = |tok: &str| -> Option<u8> {
                let (v, rest) = parse_f32_prefix(tok)?;
                let scaled = if rest == "%" {
                    v * 2.55
                } else if rest.is_empty() {
                    v
                } else {
                    return None;
                };
                Some((scaled.clamp(0.0, 255.0) + 0.5) as u8)
            };
            let r = parse_chan(parts[0])?;
            let g = parse_chan(parts[1])?;
            let b = parse_chan(parts[2])?;
            let a = if part_len == 4 {
                let (v, rest) = parse_f32_prefix(parts[3])?;
                let norm = if rest == "%" {
                    v * 0.01
                } else if rest.is_empty() {
                    v
                } else {
                    return None;
                };
                (norm.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            } else {
                255
            };
            return Some(Color::rgba(r, g, b, a));
        }
        return None;
    }

    if eq_ignore_ascii_case(s, "transparent") {
        Some(Color::TRANSPARENT)
    } else if eq_ignore_ascii_case(s, "black") {
        Some(Color::BLACK)
    } else if eq_ignore_ascii_case(s, "white") {
        Some(Color::WHITE)
    } else if eq_ignore_ascii_case(s, "red") {
        Some(Color::rgb(255, 0, 0))
    } else if eq_ignore_ascii_case(s, "green") {
        Some(Color::rgb(0, 128, 0))
    } else if eq_ignore_ascii_case(s, "lime") {
        Some(Color::rgb(0, 255, 0))
    } else if eq_ignore_ascii_case(s, "blue") {
        Some(Color::rgb(0, 0, 255))
    } else if eq_ignore_ascii_case(s, "yellow") {
        Some(Color::rgb(255, 255, 0))
    } else if eq_ignore_ascii_case(s, "cyan") || eq_ignore_ascii_case(s, "aqua") {
        Some(Color::rgb(0, 255, 255))
    } else if eq_ignore_ascii_case(s, "magenta") || eq_ignore_ascii_case(s, "fuchsia") {
        Some(Color::rgb(255, 0, 255))
    } else if eq_ignore_ascii_case(s, "gray") || eq_ignore_ascii_case(s, "grey") {
        Some(Color::rgb(128, 128, 128))
    } else if eq_ignore_ascii_case(s, "orange") {
        Some(Color::rgb(255, 165, 0))
    } else if eq_ignore_ascii_case(s, "purple") {
        Some(Color::rgb(128, 0, 128))
    } else {
        None
    }
}

/// Splits a `drop-shadow(...)` argument list into at most 4 top-level
/// whitespace-delimited tokens on the stack while keeping parenthesized color
/// functions (`rgba(...)`) intact. Returns `None` if more than 4 tokens exist.
fn split_drop_shadow_tokens(s: &str) -> Option<([&str; 4], usize)> {
    let mut tokens = [""; 4];
    let mut count = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && is_wsp(bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut depth: u32 = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'(' => depth += 1,
                b')' => depth = depth.saturating_sub(1),
                b if is_wsp(b) && depth == 0 => break,
                _ => {}
            }
            i += 1;
        }
        if count >= 4 {
            return None;
        }
        tokens[count] = &s[start..i];
        count += 1;
    }
    Some((tokens, count))
}

fn parse_drop_shadow(body: &str, offset: usize) -> Result<CanvasFilter, FilterParseError> {
    let Some((tokens, tok_len)) = split_drop_shadow_tokens(body) else {
        return Err(FilterParseError::InvalidArgument { offset });
    };
    if tok_len < 2 {
        return Err(FilterParseError::InvalidArgument { offset });
    }

    let mut lengths = [0.0f32; 3];
    let mut len_count = 0usize;
    let mut color: Option<Color> = None;

    for &tok in &tokens[..tok_len] {
        if let Ok(len) = parse_length_px(tok, offset) {
            if len_count >= 3 {
                return Err(FilterParseError::InvalidArgument { offset });
            }
            lengths[len_count] = len;
            len_count += 1;
        } else if color.is_none() {
            if let Some(c) = parse_css_color(tok) {
                color = Some(c);
            } else {
                return Err(FilterParseError::InvalidArgument { offset });
            }
        } else {
            return Err(FilterParseError::TrailingTokens { offset });
        }
    }

    if len_count < 2 {
        return Err(FilterParseError::InvalidArgument { offset });
    }
    let blur_radius = if len_count == 3 { lengths[2] } else { 0.0 };
    if blur_radius < 0.0 {
        return Err(FilterParseError::NegativeValue { offset });
    }

    Ok(CanvasFilter::DropShadow {
        offset_x: lengths[0],
        offset_y: lengths[1],
        blur_radius,
        color: color.unwrap_or(Color::BLACK),
    })
}

/// Parses an HTML5 Canvas2D CSS `ctx.filter` string into an ordered chain of
/// [`CanvasFilter`]s.
///
/// Returns an empty `Vec` for `"none"` or empty/whitespace-only input.
pub fn parse_css_filter_list(input: &str) -> Result<Vec<CanvasFilter>, FilterParseError> {
    let mut p = Parser::new(input);
    p.skip_wsp();
    if p.is_eof() {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    while !p.is_eof() {
        p.skip_wsp();
        if p.is_eof() {
            break;
        }
        let fn_offset = p.pos;
        let name = p.read_ident();
        if name.is_empty() {
            return Err(FilterParseError::UnknownFunction { offset: fn_offset });
        }
        if eq_ignore_ascii_case(name, "none") && out.is_empty() {
            p.skip_wsp();
            if p.is_eof() {
                return Ok(Vec::new());
            }
            return Err(FilterParseError::TrailingTokens { offset: p.pos });
        }

        let (body, body_offset) = p.read_paren_body()?;
        let filter = if eq_ignore_ascii_case(name, "blur") {
            let trimmed = body.trim();
            let sigma = if trimmed.is_empty() {
                0.0
            } else {
                parse_length_px(trimmed, body_offset)?
            };
            if sigma < 0.0 {
                return Err(FilterParseError::NegativeValue { offset: body_offset });
            }
            CanvasFilter::Blur(sigma)
        } else if eq_ignore_ascii_case(name, "brightness") {
            CanvasFilter::Brightness(parse_number_or_percentage(body, body_offset, 1.0)?)
        } else if eq_ignore_ascii_case(name, "contrast") {
            CanvasFilter::Contrast(parse_number_or_percentage(body, body_offset, 1.0)?)
        } else if eq_ignore_ascii_case(name, "grayscale") {
            CanvasFilter::Grayscale(parse_number_or_percentage(body, body_offset, 1.0)?.min(1.0))
        } else if eq_ignore_ascii_case(name, "saturate") {
            CanvasFilter::Saturate(parse_number_or_percentage(body, body_offset, 1.0)?)
        } else if eq_ignore_ascii_case(name, "sepia") {
            CanvasFilter::Sepia(parse_number_or_percentage(body, body_offset, 1.0)?.min(1.0))
        } else if eq_ignore_ascii_case(name, "hue-rotate") {
            CanvasFilter::HueRotate(parse_angle_deg(body, body_offset)?)
        } else if eq_ignore_ascii_case(name, "invert") {
            CanvasFilter::Invert(parse_number_or_percentage(body, body_offset, 1.0)?.min(1.0))
        } else if eq_ignore_ascii_case(name, "opacity") {
            CanvasFilter::Opacity(parse_number_or_percentage(body, body_offset, 1.0)?.min(1.0))
        } else if eq_ignore_ascii_case(name, "drop-shadow") {
            parse_drop_shadow(body, body_offset)?
        } else {
            return Err(FilterParseError::UnknownFunction { offset: fn_offset });
        };
        out.push(filter);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Separable Gaussian & 3-pass Box Blur
// ---------------------------------------------------------------------------

/// Q20 fixed-point shift for exact symmetric Gaussian convolution.
/// `255 * (1 << 20) = 267_386_880 << u32::MAX` (overflow-free, < 0.012 LSB max quantization error).
const GAUSS_SHIFT: u32 = 20;
const GAUSS_SCALE: u32 = 1 << GAUSS_SHIFT;
const GAUSS_HALF: u32 = 1 << (GAUSS_SHIFT - 1);

/// Maximum radius for `sigma <= EXACT_GAUSSIAN_MAX_SIGMA` (`ceil(3.0 * 16.0) == 48`).
const MAX_EXACT_RADIUS: usize = 48;

/// Row-strip width for L1-resident horizontal & vertical Gaussian passes.
/// `64` u32 accumulators (256 B = 16 NEON registers) minimize outer tap loop
/// overhead while remaining fully register-resident on 32-register SIMD ISAs.
const GAUSS_STRIP: usize = 64;

/// Builds a stack-allocated symmetric half-kernel `[w_center, w_1, ..., w_radius]`
/// in Q20 fixed-point whose full symmetric sum `w_center + 2 * sum(w_1..=w_radius)`
/// equals `GAUSS_SCALE` exactly (preserving solid colours bit-for-bit, zero heap allocs).
#[inline]
fn build_gaussian_half_kernel_q20(sigma: f32) -> ([u32; MAX_EXACT_RADIUS + 1], usize) {
    let radius = (ceilf(3.0 * sigma).max(1.0) as usize).min(MAX_EXACT_RADIUS);
    let inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma);
    let mut half_f = [0.0f32; MAX_EXACT_RADIUS + 1];
    half_f[0] = 1.0;
    let mut sum = 1.0f32;
    for d in 1..=radius {
        let x = d as f32;
        let w = expf(-(x * x) * inv_two_sigma2);
        half_f[d] = w;
        sum += 2.0 * w;
    }
    let inv_sum = (GAUSS_SCALE as f32) / sum;
    let mut half_q = [0u32; MAX_EXACT_RADIUS + 1];
    let mut side_sum = 0u32;
    for d in 1..=radius {
        let wq = (half_f[d] * inv_sum + 0.5) as u32;
        half_q[d] = wq;
        side_sum += wq;
    }
    half_q[0] = GAUSS_SCALE.saturating_sub(2 * side_sum);
    (half_q, radius)
}

#[derive(Clone, Copy)]
enum EdgeMode {
    Clamp,
    Zero,
}

/// Convolves a pre-padded single-channel row (`pad.len() >= width + 2 * radius`)
/// with symmetric Q20 half-kernel `hk` into `out[..width]` (2x tap-unrolled).
#[inline]
fn convolve_padded_row_q20(pad: &[u8], out: &mut [u8], hk: &[u32], radius: usize) {
    let width = out.len();
    let pad = &pad[..width + 2 * radius];
    let w0 = hk[0];
    let mut x0 = 0usize;

    while x0 + GAUSS_STRIP <= width {
        let mut acc = [GAUSS_HALF; GAUSS_STRIP];
        let base = x0 + radius;
        let center = &pad[base..base + GAUSS_STRIP];
        for i in 0..GAUSS_STRIP {
            acc[i] += center[i] as u32 * w0;
        }
        let mut d = 1usize;
        while d + 1 <= radius {
            let w1 = hk[d];
            let w2 = hk[d + 1];
            let l1 = &pad[base - d..base - d + GAUSS_STRIP];
            let r1 = &pad[base + d..base + d + GAUSS_STRIP];
            let l2 = &pad[base - (d + 1)..base - (d + 1) + GAUSS_STRIP];
            let r2 = &pad[base + (d + 1)..base + (d + 1) + GAUSS_STRIP];
            for i in 0..GAUSS_STRIP {
                acc[i] += (l1[i] as u32 + r1[i] as u32) * w1
                    + (l2[i] as u32 + r2[i] as u32) * w2;
            }
            d += 2;
        }
        if d <= radius {
            let w = hk[d];
            let left = &pad[base - d..base - d + GAUSS_STRIP];
            let right = &pad[base + d..base + d + GAUSS_STRIP];
            for i in 0..GAUSS_STRIP {
                acc[i] += (left[i] as u32 + right[i] as u32) * w;
            }
        }
        let dst = &mut out[x0..x0 + GAUSS_STRIP];
        for i in 0..GAUSS_STRIP {
            dst[i] = (acc[i] >> GAUSS_SHIFT).min(255) as u8;
        }
        x0 += GAUSS_STRIP;
    }

    let rem = width - x0;
    if rem > 0 {
        let mut acc = [GAUSS_HALF; GAUSS_STRIP];
        let base = x0 + radius;
        let center = &pad[base..base + rem];
        for i in 0..rem {
            acc[i] += center[i] as u32 * w0;
        }
        for d in 1..=radius {
            let w = hk[d];
            let left = &pad[base - d..base - d + rem];
            let right = &pad[base + d..base + d + rem];
            for i in 0..rem {
                acc[i] += (left[i] as u32 + right[i] as u32) * w;
            }
        }
        let dst = &mut out[x0..x0 + rem];
        for i in 0..rem {
            dst[i] = (acc[i] >> GAUSS_SHIFT).min(255) as u8;
        }
    }
}

/// Convolves an interleaved 4-byte-per-pixel RGBA padded row (`pad.len() >= (width + 2*radius)*4`)
/// with symmetric Q20 half-kernel `hk` into `out[..width*4]` in a single unified pass
/// (zero channel unpack/scatter overhead, 2x tap-unrolled 64-byte SIMD strips).
#[inline]
fn convolve_padded_row_rgba_q20(pad: &[u8], out: &mut [u8], hk: &[u32], radius: usize) {
    let row_bytes = out.len();
    let r4 = radius * 4;
    let pad = &pad[..row_bytes + 2 * r4];
    let w0 = hk[0];
    let mut b0 = 0usize;

    while b0 + GAUSS_STRIP <= row_bytes {
        let mut acc = [GAUSS_HALF; GAUSS_STRIP];
        let base = b0 + r4;
        let center = &pad[base..base + GAUSS_STRIP];
        for i in 0..GAUSS_STRIP {
            acc[i] += center[i] as u32 * w0;
        }
        let mut d = 1usize;
        while d + 1 <= radius {
            let w1 = hk[d];
            let w2 = hk[d + 1];
            let o1 = d * 4;
            let o2 = o1 + 4;
            let l1 = &pad[base - o1..base - o1 + GAUSS_STRIP];
            let r1 = &pad[base + o1..base + o1 + GAUSS_STRIP];
            let l2 = &pad[base - o2..base - o2 + GAUSS_STRIP];
            let r2 = &pad[base + o2..base + o2 + GAUSS_STRIP];
            for i in 0..GAUSS_STRIP {
                acc[i] += (l1[i] as u32 + r1[i] as u32) * w1
                    + (l2[i] as u32 + r2[i] as u32) * w2;
            }
            d += 2;
        }
        if d <= radius {
            let w = hk[d];
            let o = d * 4;
            let left = &pad[base - o..base - o + GAUSS_STRIP];
            let right = &pad[base + o..base + o + GAUSS_STRIP];
            for i in 0..GAUSS_STRIP {
                acc[i] += (left[i] as u32 + right[i] as u32) * w;
            }
        }
        let dst = &mut out[b0..b0 + GAUSS_STRIP];
        for i in 0..GAUSS_STRIP {
            dst[i] = (acc[i] >> GAUSS_SHIFT).min(255) as u8;
        }
        b0 += GAUSS_STRIP;
    }

    let rem = row_bytes - b0;
    if rem > 0 {
        let mut acc = [GAUSS_HALF; GAUSS_STRIP];
        let base = b0 + r4;
        let center = &pad[base..base + rem];
        for i in 0..rem {
            acc[i] += center[i] as u32 * w0;
        }
        for d in 1..=radius {
            let w = hk[d];
            let o = d * 4;
            let left = &pad[base - o..base - o + rem];
            let right = &pad[base + o..base + o + rem];
            for i in 0..rem {
                acc[i] += (left[i] as u32 + right[i] as u32) * w;
            }
        }
        let dst = &mut out[b0..b0 + rem];
        for i in 0..rem {
            dst[i] = (acc[i] >> GAUSS_SHIFT).min(255) as u8;
        }
    }
}

/// Branch-free interior vertical convolution for a full `GAUSS_STRIP` byte strip
/// (`y >= radius && y + radius < height`), works identically for planar or interleaved rows.
#[inline]
fn convolve_vert_interior_full_q20(
    plane: &[u8],
    row_stride: usize,
    y: usize,
    x0: usize,
    hk: &[u32],
    radius: usize,
    acc: &mut [u32; GAUSS_STRIP],
) {
    let w0 = hk[0];
    let center = &plane[y * row_stride + x0..y * row_stride + x0 + GAUSS_STRIP];
    for i in 0..GAUSS_STRIP {
        acc[i] = GAUSS_HALF + center[i] as u32 * w0;
    }
    let mut d = 1usize;
    while d + 1 <= radius {
        let w1 = hk[d];
        let w2 = hk[d + 1];
        let u1 = &plane[(y - d) * row_stride + x0..(y - d) * row_stride + x0 + GAUSS_STRIP];
        let d1 = &plane[(y + d) * row_stride + x0..(y + d) * row_stride + x0 + GAUSS_STRIP];
        let u2 = &plane[(y - d - 1) * row_stride + x0..(y - d - 1) * row_stride + x0 + GAUSS_STRIP];
        let d2 = &plane[(y + d + 1) * row_stride + x0..(y + d + 1) * row_stride + x0 + GAUSS_STRIP];
        for i in 0..GAUSS_STRIP {
            acc[i] += (u1[i] as u32 + d1[i] as u32) * w1
                + (u2[i] as u32 + d2[i] as u32) * w2;
        }
        d += 2;
    }
    if d <= radius {
        let w = hk[d];
        let up = &plane[(y - d) * row_stride + x0..(y - d) * row_stride + x0 + GAUSS_STRIP];
        let dn = &plane[(y + d) * row_stride + x0..(y + d) * row_stride + x0 + GAUSS_STRIP];
        for i in 0..GAUSS_STRIP {
            acc[i] += (up[i] as u32 + dn[i] as u32) * w;
        }
    }
}

/// Border/tail vertical convolution for any strip length `len <= GAUSS_STRIP`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn convolve_vert_any_q20(
    plane: &[u8],
    row_stride: usize,
    height: usize,
    y: usize,
    x0: usize,
    len: usize,
    hk: &[u32],
    radius: usize,
    edge: EdgeMode,
    acc: &mut [u32; GAUSS_STRIP],
) {
    let w0 = hk[0];
    let center = &plane[y * row_stride + x0..y * row_stride + x0 + len];
    for i in 0..len {
        acc[i] = GAUSS_HALF + center[i] as u32 * w0;
    }
    if y >= radius && y + radius < height {
        for d in 1..=radius {
            let w = hk[d];
            let up = &plane[(y - d) * row_stride + x0..(y - d) * row_stride + x0 + len];
            let dn = &plane[(y + d) * row_stride + x0..(y + d) * row_stride + x0 + len];
            for i in 0..len {
                acc[i] += (up[i] as u32 + dn[i] as u32) * w;
            }
        }
    } else {
        let max_y = height - 1;
        match edge {
            EdgeMode::Clamp => {
                for d in 1..=radius {
                    let w = hk[d];
                    let uy = y.saturating_sub(d);
                    let dy = (y + d).min(max_y);
                    let up = &plane[uy * row_stride + x0..uy * row_stride + x0 + len];
                    let dn = &plane[dy * row_stride + x0..dy * row_stride + x0 + len];
                    for i in 0..len {
                        acc[i] += (up[i] as u32 + dn[i] as u32) * w;
                    }
                }
            }
            EdgeMode::Zero => {
                for d in 1..=radius {
                    let w = hk[d];
                    let has_up = y >= d;
                    let has_dn = y + d < height;
                    match (has_up, has_dn) {
                        (true, true) => {
                            let up = &plane[(y - d) * row_stride + x0..(y - d) * row_stride + x0 + len];
                            let dn = &plane[(y + d) * row_stride + x0..(y + d) * row_stride + x0 + len];
                            for i in 0..len {
                                acc[i] += (up[i] as u32 + dn[i] as u32) * w;
                            }
                        }
                        (true, false) => {
                            let up = &plane[(y - d) * row_stride + x0..(y - d) * row_stride + x0 + len];
                            for i in 0..len {
                                acc[i] += up[i] as u32 * w;
                            }
                        }
                        (false, true) => {
                            let dn = &plane[(y + d) * row_stride + x0..(y + d) * row_stride + x0 + len];
                            for i in 0..len {
                                acc[i] += dn[i] as u32 * w;
                            }
                        }
                        (false, false) => {}
                    }
                }
            }
        }
    }
}

#[inline]
fn pad_row_edges(pad: &mut [u8], width: usize, radius: usize, edge: EdgeMode) {
    match edge {
        EdgeMode::Clamp => {
            let first = pad[radius];
            let last = pad[radius + width - 1];
            pad[..radius].fill(first);
            pad[radius + width..radius + width + radius].fill(last);
        }
        EdgeMode::Zero => {
            pad[..radius].fill(0);
            pad[radius + width..radius + width + radius].fill(0);
        }
    }
}

fn gaussian_blur_exact(
    buf: &mut [u32],
    width: usize,
    height: usize,
    sigma: f32,
    edge: EdgeMode,
) {
    let len = width * height;
    let mut and_a = u32::MAX;
    let mut or_a = 0u32;
    let mut bad_premul = 0u32;
    for &px in &buf[..len] {
        and_a &= px;
        or_a |= px;
        let a = px >> 24;
        let r = (px >> 16) & 0xFF;
        let g = (px >> 8) & 0xFF;
        let b = px & 0xFF;
        bad_premul |= ((r > a) as u32) | ((g > a) as u32) | ((b > a) as u32);
    }
    if (or_a >> 24) == 0 {
        if or_a != 0 {
            buf[..len].fill(0);
        }
        return;
    }

    let (hk, radius) = build_gaussian_half_kernel_q20(sigma);
    let skip_alpha = (and_a >= 0xFF00_0000) && matches!(edge, EdgeMode::Clamp);
    let top_end = radius.min(height);
    let bot_start = height.saturating_sub(radius).max(top_end);

    if skip_alpha {
        // Opaque + Clamp fast path: 3 planes instead of 4 (25% less memory & compute),
        // sequential-y writes to `buf`, 2x tap-unrolled 64-wide Q20 strips.
        let pad_len = width + 2 * radius;
        let mut scratch = vec![0u8; 3 * len + 3 * pad_len];
        let (planes, pads) = scratch.split_at_mut(3 * len);
        let (tmp_r, rest) = planes.split_at_mut(len);
        let (tmp_g, tmp_b) = rest.split_at_mut(len);
        let (pad_r, rest_p) = pads.split_at_mut(pad_len);
        let (pad_g, pad_b) = rest_p.split_at_mut(pad_len);

        for y in 0..height {
            let row = y * width;
            let src_row = &buf[row..row + width];
            for (x, &px) in src_row.iter().enumerate() {
                pad_r[radius + x] = (px >> 16) as u8;
                pad_g[radius + x] = (px >> 8) as u8;
                pad_b[radius + x] = px as u8;
            }
            pad_row_edges(pad_r, width, radius, EdgeMode::Clamp);
            pad_row_edges(pad_g, width, radius, EdgeMode::Clamp);
            pad_row_edges(pad_b, width, radius, EdgeMode::Clamp);

            convolve_padded_row_q20(pad_r, &mut tmp_r[row..row + width], &hk, radius);
            convolve_padded_row_q20(pad_g, &mut tmp_g[row..row + width], &hk, radius);
            convolve_padded_row_q20(pad_b, &mut tmp_b[row..row + width], &hk, radius);
        }

        let mut acc_r = [0u32; GAUSS_STRIP];
        let mut acc_g = [0u32; GAUSS_STRIP];
        let mut acc_b = [0u32; GAUSS_STRIP];

        for y in 0..height {
            let dst_row = &mut buf[y * width..(y + 1) * width];
            let is_interior = y >= top_end && y < bot_start;
            let mut x0 = 0usize;
            while x0 + GAUSS_STRIP <= width {
                if is_interior {
                    convolve_vert_interior_full_q20(tmp_r, width, y, x0, &hk, radius, &mut acc_r);
                    convolve_vert_interior_full_q20(tmp_g, width, y, x0, &hk, radius, &mut acc_g);
                    convolve_vert_interior_full_q20(tmp_b, width, y, x0, &hk, radius, &mut acc_b);
                } else {
                    convolve_vert_any_q20(tmp_r, width, height, y, x0, GAUSS_STRIP, &hk, radius, EdgeMode::Clamp, &mut acc_r);
                    convolve_vert_any_q20(tmp_g, width, height, y, x0, GAUSS_STRIP, &hk, radius, EdgeMode::Clamp, &mut acc_g);
                    convolve_vert_any_q20(tmp_b, width, height, y, x0, GAUSS_STRIP, &hk, radius, EdgeMode::Clamp, &mut acc_b);
                }
                let out = &mut dst_row[x0..x0 + GAUSS_STRIP];
                for i in 0..GAUSS_STRIP {
                    let or = (acc_r[i] >> GAUSS_SHIFT).min(255);
                    let og = (acc_g[i] >> GAUSS_SHIFT).min(255);
                    let ob = (acc_b[i] >> GAUSS_SHIFT).min(255);
                    out[i] = 0xFF00_0000 | (or << 16) | (og << 8) | ob;
                }
                x0 += GAUSS_STRIP;
            }
            let rem = width - x0;
            if rem > 0 {
                convolve_vert_any_q20(tmp_r, width, height, y, x0, rem, &hk, radius, EdgeMode::Clamp, &mut acc_r);
                convolve_vert_any_q20(tmp_g, width, height, y, x0, rem, &hk, radius, EdgeMode::Clamp, &mut acc_g);
                convolve_vert_any_q20(tmp_b, width, height, y, x0, rem, &hk, radius, EdgeMode::Clamp, &mut acc_b);
                let out = &mut dst_row[x0..x0 + rem];
                for i in 0..rem {
                    let or = (acc_r[i] >> GAUSS_SHIFT).min(255);
                    let og = (acc_g[i] >> GAUSS_SHIFT).min(255);
                    let ob = (acc_b[i] >> GAUSS_SHIFT).min(255);
                    out[i] = 0xFF00_0000 | (or << 16) | (og << 8) | ob;
                }
            }
        }
        return;
    }

    // 4-channel interleaved RGBA path: zero channel unpack/scatter, single scratch
    // allocation, unified 4-channel 64-byte SIMD horizontal & sequential-y vertical passes.
    let row_bytes = width * 4;
    let r4 = radius * 4;
    let pad_bytes = row_bytes + 2 * r4;
    let mut scratch = vec![0u8; len * 4 + pad_bytes];
    let (tmp_rgba, pad_rgba) = scratch.split_at_mut(len * 4);

    for y in 0..height {
        let src_row = &buf[y * width..(y + 1) * width];
        for (dst4, &px) in pad_rgba[r4..r4 + row_bytes]
            .chunks_exact_mut(4)
            .zip(src_row.iter())
        {
            dst4.copy_from_slice(&px.to_le_bytes());
        }
        match edge {
            EdgeMode::Clamp => {
                let first4 = src_row[0].to_le_bytes();
                let last4 = src_row[width - 1].to_le_bytes();
                for c in pad_rgba[..r4].chunks_exact_mut(4) {
                    c.copy_from_slice(&first4);
                }
                for c in pad_rgba[r4 + row_bytes..].chunks_exact_mut(4) {
                    c.copy_from_slice(&last4);
                }
            }
            EdgeMode::Zero => {
                pad_rgba[..r4].fill(0);
                pad_rgba[r4 + row_bytes..].fill(0);
            }
        }
        let out_row = &mut tmp_rgba[y * row_bytes..(y + 1) * row_bytes];
        convolve_padded_row_rgba_q20(pad_rgba, out_row, &hk, radius);

        if bad_premul != 0 {
            for px4 in out_row.chunks_exact_mut(4) {
                let a = px4[3];
                if px4[0] > a { px4[0] = a; }
                if px4[1] > a { px4[1] = a; }
                if px4[2] > a { px4[2] = a; }
            }
        }
    }

    let mut acc = [0u32; GAUSS_STRIP];
    for y in 0..height {
        let dst_row = &mut buf[y * width..(y + 1) * width];
        let is_interior = y >= top_end && y < bot_start;
        let mut b0 = 0usize;
        while b0 + GAUSS_STRIP <= row_bytes {
            if is_interior {
                convolve_vert_interior_full_q20(tmp_rgba, row_bytes, y, b0, &hk, radius, &mut acc);
            } else {
                convolve_vert_any_q20(tmp_rgba, row_bytes, height, y, b0, GAUSS_STRIP, &hk, radius, edge, &mut acc);
            }
            let px0 = b0 / 4;
            let out = &mut dst_row[px0..px0 + (GAUSS_STRIP / 4)];
            for p in 0..(GAUSS_STRIP / 4) {
                let oa = (acc[p * 4 + 3] >> GAUSS_SHIFT).min(255);
                let or = (acc[p * 4 + 2] >> GAUSS_SHIFT).min(oa);
                let og = (acc[p * 4 + 1] >> GAUSS_SHIFT).min(oa);
                let ob = (acc[p * 4] >> GAUSS_SHIFT).min(oa);
                out[p] = (oa << 24) | (or << 16) | (og << 8) | ob;
            }
            b0 += GAUSS_STRIP;
        }
        let rem_bytes = row_bytes - b0;
        if rem_bytes > 0 {
            convolve_vert_any_q20(tmp_rgba, row_bytes, height, y, b0, rem_bytes, &hk, radius, edge, &mut acc);
            let px0 = b0 / 4;
            let rem_px = rem_bytes / 4;
            let out = &mut dst_row[px0..px0 + rem_px];
            for p in 0..rem_px {
                let oa = (acc[p * 4 + 3] >> GAUSS_SHIFT).min(255);
                let or = (acc[p * 4 + 2] >> GAUSS_SHIFT).min(oa);
                let og = (acc[p * 4 + 1] >> GAUSS_SHIFT).min(oa);
                let ob = (acc[p * 4] >> GAUSS_SHIFT).min(oa);
                out[p] = (oa << 24) | (or << 16) | (og << 8) | ob;
            }
        }
    }
}

/// Bit-exact 48-bit Granlund-Montgomery reciprocal for `diam = 2 * radius + 1`.
///
/// Proof of bit-exact equality with `n / diam`:
/// For `radius <= MAX_BLUR_RADIUS (4096)`, `diam <= 8193` and
/// `n = sum + half <= 255 * diam + diam / 2 <= 2_093_311`.
/// Setting `recip = ceil(2^48 / diam) = (2^48 + diam - 1) / diam`,
/// `n * (diam - 1) <= 2_093_311 * 8192 = 17_148_403_712 < 2^48 (281_474_976_710_656)`
/// and `n * recip < 256 * (2^48 + diam) < 2^56 + 2^22 < u64::MAX`,
/// so `((n as u64 * recip) >> 48) as u32 == n / diam` holds for every valid input.
#[inline(always)]
const fn box_recip_48(diam: u32) -> u64 {
    ((1u64 << 48) + (diam as u64) - 1) / (diam as u64)
}

/// Bit-exact 32-bit Granlund-Montgomery reciprocal for `radius <= 2048` (`diam <= 4097`).
///
/// Proof: for `diam <= 4097`, `n <= 255 * 4097 + 2048 = 1_046_783`, and
/// `n * (diam - 1) <= 1_046_783 * 4096 = 4_287_623_168 < 2^32 (4_294_967_296)`.
/// Because `recip32 <= ceil(2^32 / 3) = 1_431_655_766 < u32::MAX`, `n as u64 * recip32 as u64`
/// uses 32×32->64 widening multiply (`umull`) which auto-vectorizes on ARM64 NEON.
#[inline(always)]
const fn box_recip_32(diam: u32) -> u32 {
    (((1u64 << 32) + (diam as u64) - 1) / (diam as u64)) as u32
}

#[inline(always)]
fn box_pack_rgba_32(sa_h: u32, sr_h: u32, sg_h: u32, sb_h: u32, recip32: u32) -> u32 {
    let r = recip32 as u64;
    let oa = (((sa_h as u64 * r) >> 32) as u32).min(255);
    let or = (((sr_h as u64 * r) >> 32) as u32).min(oa);
    let og = (((sg_h as u64 * r) >> 32) as u32).min(oa);
    let ob = (((sb_h as u64 * r) >> 32) as u32).min(oa);
    (oa << 24) | (or << 16) | (og << 8) | ob
}

#[inline(always)]
fn box_pack_rgba(sa_h: u32, sr_h: u32, sg_h: u32, sb_h: u32, recip32: u32, recip48: u64, use_32: bool) -> u32 {
    if use_32 {
        box_pack_rgba_32(sa_h, sr_h, sg_h, sb_h, recip32)
    } else {
        let oa = (((sa_h as u64 * recip48) >> 48) as u32).min(255);
        let or = (((sr_h as u64 * recip48) >> 48) as u32).min(oa);
        let og = (((sg_h as u64 * recip48) >> 48) as u32).min(oa);
        let ob = (((sb_h as u64 * recip48) >> 48) as u32).min(oa);
        (oa << 24) | (or << 16) | (og << 8) | ob
    }
}

fn box_blur_pass_inplace(
    buf: &mut [u32],
    tmp: &mut [u32],
    col_acc: &mut [[u32; 4]],
    width: usize,
    height: usize,
    radius: usize,
    edge: EdgeMode,
) {
    let radius = radius.clamp(1, MAX_BLUR_RADIUS);
    let diam = (radius as u32) * 2 + 1;
    let half = diam / 2;
    let use_32 = radius <= 2048;
    let recip32 = box_recip_32(diam);
    let recip48 = box_recip_48(diam);
    let r_u32 = radius as u32;

    // Horizontal sliding window (buf -> tmp): pre-biased by `half`, division-free recip.
    let h_inside_end = (radius + 1).min(width);
    let h_right_pad = (radius + 1).saturating_sub(width) as u32;
    let has_interior_h = width > 2 * radius + 1;
    let h_mid_end = if has_interior_h {
        width - radius - 1
    } else {
        0
    };

    for y in 0..height {
        let row_off = y * width;
        let src_row = &buf[row_off..row_off + width];
        let out_row = &mut tmp[row_off..row_off + width];
        let first_px = src_row[0];
        let last_px = src_row[width - 1];

        let (mut sa, mut sr, mut sg, mut sb) = match edge {
            EdgeMode::Clamp => (
                half + r_u32 * ((first_px >> 24) & 0xFF)
                    + h_right_pad * ((last_px >> 24) & 0xFF),
                half + r_u32 * ((first_px >> 16) & 0xFF)
                    + h_right_pad * ((last_px >> 16) & 0xFF),
                half + r_u32 * ((first_px >> 8) & 0xFF) + h_right_pad * ((last_px >> 8) & 0xFF),
                half + r_u32 * (first_px & 0xFF) + h_right_pad * (last_px & 0xFF),
            ),
            EdgeMode::Zero => (half, half, half, half),
        };

        for &px in &src_row[..h_inside_end] {
            sa += (px >> 24) & 0xFF;
            sr += (px >> 16) & 0xFF;
            sg += (px >> 8) & 0xFF;
            sb += px & 0xFF;
        }

        if has_interior_h {
            let edge_left_px = match edge {
                EdgeMode::Clamp => first_px,
                EdgeMode::Zero => 0,
            };
            let edge_right_px = match edge {
                EdgeMode::Clamp => last_px,
                EdgeMode::Zero => 0,
            };
            let el_a = (edge_left_px >> 24) & 0xFF;
            let el_r = (edge_left_px >> 16) & 0xFF;
            let el_g = (edge_left_px >> 8) & 0xFF;
            let el_b = edge_left_px & 0xFF;

            // Left border: x in 0..radius
            for x in 0..radius {
                out_row[x] = box_pack_rgba(sa, sr, sg, sb, recip32, recip48, use_32);
                let in_px = src_row[x + radius + 1];
                sa = sa + ((in_px >> 24) & 0xFF) - el_a;
                sr = sr + ((in_px >> 16) & 0xFF) - el_r;
                sg = sg + ((in_px >> 8) & 0xFF) - el_g;
                sb = sb + (in_px & 0xFF) - el_b;
            }

            // Branch-free, bounds-check-free interior: x in radius..h_mid_end
            let mid_len = h_mid_end - radius;
            let out_mid = &mut out_row[radius..h_mid_end];
            let sub_mid = &src_row[..mid_len];
            let add_mid = &src_row[2 * radius + 1..2 * radius + 1 + mid_len];
            if use_32 {
                for ((dst_px, &in_px), &out_px) in
                    out_mid.iter_mut().zip(add_mid.iter()).zip(sub_mid.iter())
                {
                    *dst_px = box_pack_rgba_32(sa, sr, sg, sb, recip32);
                    sa = sa + ((in_px >> 24) & 0xFF) - ((out_px >> 24) & 0xFF);
                    sr = sr + ((in_px >> 16) & 0xFF) - ((out_px >> 16) & 0xFF);
                    sg = sg + ((in_px >> 8) & 0xFF) - ((out_px >> 8) & 0xFF);
                    sb = sb + (in_px & 0xFF) - (out_px & 0xFF);
                }
            } else {
                for ((dst_px, &in_px), &out_px) in
                    out_mid.iter_mut().zip(add_mid.iter()).zip(sub_mid.iter())
                {
                    *dst_px = box_pack_rgba(sa, sr, sg, sb, recip32, recip48, false);
                    sa = sa + ((in_px >> 24) & 0xFF) - ((out_px >> 24) & 0xFF);
                    sr = sr + ((in_px >> 16) & 0xFF) - ((out_px >> 16) & 0xFF);
                    sg = sg + ((in_px >> 8) & 0xFF) - ((out_px >> 8) & 0xFF);
                    sb = sb + (in_px & 0xFF) - (out_px & 0xFF);
                }
            }

            // Right border: x in h_mid_end..width
            let er_a = (edge_right_px >> 24) & 0xFF;
            let er_r = (edge_right_px >> 16) & 0xFF;
            let er_g = (edge_right_px >> 8) & 0xFF;
            let er_b = edge_right_px & 0xFF;
            for x in h_mid_end..width {
                out_row[x] = box_pack_rgba(sa, sr, sg, sb, recip32, recip48, use_32);
                if x + 1 < width {
                    let out_px = src_row[x - radius];
                    sa = sa + er_a - ((out_px >> 24) & 0xFF);
                    sr = sr + er_r - ((out_px >> 16) & 0xFF);
                    sg = sg + er_g - ((out_px >> 8) & 0xFF);
                    sb = sb + er_b - (out_px & 0xFF);
                }
            }
        } else {
            for x in 0..width {
                out_row[x] = box_pack_rgba(sa, sr, sg, sb, recip32, recip48, use_32);
                if x + 1 < width {
                    let out_px = if x >= radius {
                        src_row[x - radius]
                    } else {
                        match edge {
                            EdgeMode::Clamp => first_px,
                            EdgeMode::Zero => 0,
                        }
                    };
                    let in_x = x.saturating_add(radius + 1);
                    let in_px = if in_x < width {
                        src_row[in_x]
                    } else {
                        match edge {
                            EdgeMode::Clamp => last_px,
                            EdgeMode::Zero => 0,
                        }
                    };
                    sa = sa + ((in_px >> 24) & 0xFF) - ((out_px >> 24) & 0xFF);
                    sr = sr + ((in_px >> 16) & 0xFF) - ((out_px >> 16) & 0xFF);
                    sg = sg + ((in_px >> 8) & 0xFF) - ((out_px >> 8) & 0xFF);
                    sb = sb + (in_px & 0xFF) - (out_px & 0xFF);
                }
            }
        }
    }

    // Fused row-major vertical sliding window (tmp -> buf) with u32 accumulators.
    let v_inside_end = (radius + 1).min(height);
    let v_bot_pad = (radius + 1).saturating_sub(height) as u32;
    let first_row = &tmp[..width];
    let last_row = &tmp[(height - 1) * width..height * width];

    match edge {
        EdgeMode::Clamp => {
            for x in 0..width {
                let fp = first_row[x];
                let lp = last_row[x];
                col_acc[x] = [
                    half + r_u32 * ((fp >> 24) & 0xFF) + v_bot_pad * ((lp >> 24) & 0xFF),
                    half + r_u32 * ((fp >> 16) & 0xFF) + v_bot_pad * ((lp >> 16) & 0xFF),
                    half + r_u32 * ((fp >> 8) & 0xFF) + v_bot_pad * ((lp >> 8) & 0xFF),
                    half + r_u32 * (fp & 0xFF) + v_bot_pad * (lp & 0xFF),
                ];
            }
        }
        EdgeMode::Zero => {
            for acc in col_acc.iter_mut() {
                *acc = [half, half, half, half];
            }
        }
    }

    for k in 0..v_inside_end {
        let src_row = &tmp[k * width..(k + 1) * width];
        for (acc, &px) in col_acc.iter_mut().zip(src_row.iter()) {
            acc[0] += (px >> 24) & 0xFF;
            acc[1] += (px >> 16) & 0xFF;
            acc[2] += (px >> 8) & 0xFF;
            acc[3] += px & 0xFF;
        }
    }

    for y in 0..height {
        let dst_row = &mut buf[y * width..(y + 1) * width];

        if y + 1 < height {
            let out_row = if y >= radius {
                Some(&tmp[(y - radius) * width..(y - radius + 1) * width])
            } else {
                match edge {
                    EdgeMode::Clamp => Some(first_row),
                    EdgeMode::Zero => None,
                }
            };
            let in_y = y.saturating_add(radius + 1);
            let in_row = if in_y < height {
                Some(&tmp[in_y * width..(in_y + 1) * width])
            } else {
                match edge {
                    EdgeMode::Clamp => Some(last_row),
                    EdgeMode::Zero => None,
                }
            };
            match (in_row, out_row) {
                (Some(ir), Some(or)) => {
                    if use_32 {
                        for (((dst_px, acc), &in_px), &out_px) in dst_row
                            .iter_mut()
                            .zip(col_acc.iter_mut())
                            .zip(ir.iter())
                            .zip(or.iter())
                        {
                            *dst_px = box_pack_rgba_32(acc[0], acc[1], acc[2], acc[3], recip32);
                            acc[0] = acc[0] + ((in_px >> 24) & 0xFF) - ((out_px >> 24) & 0xFF);
                            acc[1] = acc[1] + ((in_px >> 16) & 0xFF) - ((out_px >> 16) & 0xFF);
                            acc[2] = acc[2] + ((in_px >> 8) & 0xFF) - ((out_px >> 8) & 0xFF);
                            acc[3] = acc[3] + (in_px & 0xFF) - (out_px & 0xFF);
                        }
                    } else {
                        for (((dst_px, acc), &in_px), &out_px) in dst_row
                            .iter_mut()
                            .zip(col_acc.iter_mut())
                            .zip(ir.iter())
                            .zip(or.iter())
                        {
                            *dst_px =
                                box_pack_rgba(acc[0], acc[1], acc[2], acc[3], recip32, recip48, false);
                            acc[0] = acc[0] + ((in_px >> 24) & 0xFF) - ((out_px >> 24) & 0xFF);
                            acc[1] = acc[1] + ((in_px >> 16) & 0xFF) - ((out_px >> 16) & 0xFF);
                            acc[2] = acc[2] + ((in_px >> 8) & 0xFF) - ((out_px >> 8) & 0xFF);
                            acc[3] = acc[3] + (in_px & 0xFF) - (out_px & 0xFF);
                        }
                    }
                }
                (Some(ir), None) => {
                    for ((dst_px, acc), &in_px) in
                        dst_row.iter_mut().zip(col_acc.iter_mut()).zip(ir.iter())
                    {
                        *dst_px =
                            box_pack_rgba(acc[0], acc[1], acc[2], acc[3], recip32, recip48, use_32);
                        acc[0] += (in_px >> 24) & 0xFF;
                        acc[1] += (in_px >> 16) & 0xFF;
                        acc[2] += (in_px >> 8) & 0xFF;
                        acc[3] += in_px & 0xFF;
                    }
                }
                (None, Some(or)) => {
                    for ((dst_px, acc), &out_px) in
                        dst_row.iter_mut().zip(col_acc.iter_mut()).zip(or.iter())
                    {
                        *dst_px =
                            box_pack_rgba(acc[0], acc[1], acc[2], acc[3], recip32, recip48, use_32);
                        acc[0] -= (out_px >> 24) & 0xFF;
                        acc[1] -= (out_px >> 16) & 0xFF;
                        acc[2] -= (out_px >> 8) & 0xFF;
                        acc[3] -= out_px & 0xFF;
                    }
                }
                (None, None) => {
                    for (dst_px, acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                        *dst_px =
                            box_pack_rgba(acc[0], acc[1], acc[2], acc[3], recip32, recip48, use_32);
                    }
                }
            }
        } else {
            for (dst_px, acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                *dst_px = box_pack_rgba(acc[0], acc[1], acc[2], acc[3], recip32, recip48, use_32);
            }
        }
    }
}

fn gaussian_blur_box3(buf: &mut [u32], width: usize, height: usize, sigma: f32, edge: EdgeMode) {
    // 3-pass box blur radius approximating Gaussian std dev `sigma`:
    // W_ideal = sqrt(12 * sigma^2 / 3 + 1) = sqrt(4 * sigma^2 + 1).
    let clamped_sigma = sigma.clamp(EXACT_GAUSSIAN_MAX_SIGMA, MAX_BLUR_SIGMA);
    let w_ideal = sqrtf(4.0 * clamped_sigma * clamped_sigma + 1.0);
    let mut wl = floorf(w_ideal) as usize;
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1);
    }
    let radius = (wl / 2).clamp(1, MAX_BLUR_RADIUS);
    let len = width * height;

    // Scan once for empty / opaque / valid-premul invariants.
    let mut and_a = u32::MAX;
    let mut or_a = 0u32;
    let mut all_valid_premul = true;
    for &px in &buf[..len] {
        and_a &= px;
        or_a |= px;
        let a = px >> 24;
        let r = (px >> 16) & 0xFF;
        let g = (px >> 8) & 0xFF;
        let b = px & 0xFF;
        if r > a || g > a || b > a {
            all_valid_premul = false;
        }
    }
    if (or_a >> 24) == 0 {
        if or_a != 0 {
            buf[..len].fill(0);
        }
        return;
    }

    // Fallback for synthetic non-premultiplied inputs where RGB > A so per-pass
    // cross-channel clamping stays 100% bit-exact.
    if !all_valid_premul {
        let mut tmp = vec![0u32; len];
        let mut col_acc = vec![[0u32; 4]; width];
        box_blur_pass_inplace(buf, &mut tmp, &mut col_acc, width, height, radius, edge);
        box_blur_pass_inplace(buf, &mut tmp, &mut col_acc, width, height, radius, edge);
        box_blur_pass_inplace(buf, &mut tmp, &mut col_acc, width, height, radius, edge);
        return;
    }

    // Planar u8 3-pass box blur (0 LSB bit-exact with H1->V1->H2->V2->H3->V3,
    // 4-row-parallel SIMD horizontal pass + flat NEON vertical pass).
    let skip_alpha = (and_a >= 0xFF00_0000) && matches!(edge, EdgeMode::Clamp);
    let mut col_acc = vec![0u32; width];

    if skip_alpha {
        // 3 planes + 1 shared ping-pong tmp plane (exact same memory as Vec<u32>!).
        let mut scratch = vec![0u8; 4 * len];
        let (pr, rest) = scratch.split_at_mut(len);
        let (pg, rest) = rest.split_at_mut(len);
        let (pb, tmp) = rest.split_at_mut(len);
        for (i, &px) in buf[..len].iter().enumerate() {
            pr[i] = (px >> 16) as u8;
            pg[i] = (px >> 8) as u8;
            pb[i] = px as u8;
        }
        for _ in 0..3 {
            box_blur_alpha_pass_inplace(pr, tmp, &mut col_acc, width, height, radius, EdgeMode::Clamp);
        }
        for _ in 0..3 {
            box_blur_alpha_pass_inplace(pg, tmp, &mut col_acc, width, height, radius, EdgeMode::Clamp);
        }
        for _ in 0..3 {
            box_blur_alpha_pass_inplace(pb, tmp, &mut col_acc, width, height, radius, EdgeMode::Clamp);
        }
        for i in 0..len {
            buf[i] = 0xFF00_0000
                | ((pr[i] as u32) << 16)
                | ((pg[i] as u32) << 8)
                | (pb[i] as u32);
        }
    } else {
        // 4 planes + 1 shared ping-pong tmp plane.
        let mut scratch = vec![0u8; 5 * len];
        let (pa, rest) = scratch.split_at_mut(len);
        let (pr, rest) = rest.split_at_mut(len);
        let (pg, rest) = rest.split_at_mut(len);
        let (pb, tmp) = rest.split_at_mut(len);
        for (i, &px) in buf[..len].iter().enumerate() {
            pa[i] = (px >> 24) as u8;
            pr[i] = (px >> 16) as u8;
            pg[i] = (px >> 8) as u8;
            pb[i] = px as u8;
        }
        for _ in 0..3 {
            box_blur_alpha_pass_inplace(pa, tmp, &mut col_acc, width, height, radius, edge);
        }
        for _ in 0..3 {
            box_blur_alpha_pass_inplace(pr, tmp, &mut col_acc, width, height, radius, edge);
        }
        for _ in 0..3 {
            box_blur_alpha_pass_inplace(pg, tmp, &mut col_acc, width, height, radius, edge);
        }
        for _ in 0..3 {
            box_blur_alpha_pass_inplace(pb, tmp, &mut col_acc, width, height, radius, edge);
        }
        for i in 0..len {
            let oa = pa[i] as u32;
            let or = (pr[i] as u32).min(oa);
            let og = (pg[i] as u32).min(oa);
            let ob = (pb[i] as u32).min(oa);
            buf[i] = (oa << 24) | (or << 16) | (og << 8) | ob;
        }
    }
}

/// Single-channel alpha exact Gaussian blur (4× less work & memory for drop-shadow).
fn gaussian_blur_alpha_exact(
    alpha: &mut [u8],
    width: usize,
    height: usize,
    sigma: f32,
    edge: EdgeMode,
) {
    let (hk, radius) = build_gaussian_half_kernel_q20(sigma);
    let len = width * height;
    let pad_len = width + 2 * radius;
    let mut scratch = vec![0u8; len + pad_len];
    let (tmp, pad) = scratch.split_at_mut(len);

    for y in 0..height {
        let row = y * width;
        let src_row = &alpha[row..row + width];
        if matches!(edge, EdgeMode::Zero) && src_row.iter().all(|&b| b == 0) {
            continue;
        }
        pad[radius..radius + width].copy_from_slice(src_row);
        pad_row_edges(pad, width, radius, edge);
        convolve_padded_row_q20(pad, &mut tmp[row..row + width], &hk, radius);
    }

    let top_end = radius.min(height);
    let bot_start = height.saturating_sub(radius).max(top_end);
    let mut acc = [0u32; GAUSS_STRIP];
    for y in 0..height {
        let dst_row = &mut alpha[y * width..(y + 1) * width];
        let is_interior = y >= top_end && y < bot_start;
        let mut x0 = 0usize;
        while x0 + GAUSS_STRIP <= width {
            if is_interior {
                convolve_vert_interior_full_q20(tmp, width, y, x0, &hk, radius, &mut acc);
            } else {
                convolve_vert_any_q20(tmp, width, height, y, x0, GAUSS_STRIP, &hk, radius, edge, &mut acc);
            }
            let out = &mut dst_row[x0..x0 + GAUSS_STRIP];
            for i in 0..GAUSS_STRIP {
                out[i] = (acc[i] >> GAUSS_SHIFT).min(255) as u8;
            }
            x0 += GAUSS_STRIP;
        }
        let rem = width - x0;
        if rem > 0 {
            convolve_vert_any_q20(tmp, width, height, y, x0, rem, &hk, radius, edge, &mut acc);
            let out = &mut dst_row[x0..x0 + rem];
            for i in 0..rem {
                out[i] = (acc[i] >> GAUSS_SHIFT).min(255) as u8;
            }
        }
    }
}

/// Single-channel bit-exact box blur pass with 4-row-parallel horizontal sliding
/// window and 32-bit/48-bit reciprocal NEON-vectorizable vertical pass.
fn box_blur_alpha_pass_inplace(
    alpha: &mut [u8],
    tmp: &mut [u8],
    col_acc: &mut [u32],
    width: usize,
    height: usize,
    radius: usize,
    edge: EdgeMode,
) {
    let radius = radius.clamp(1, MAX_BLUR_RADIUS);
    let diam = (radius as u32) * 2 + 1;
    let half = diam / 2;
    let use_32 = radius <= 2048;
    let recip32 = box_recip_32(diam) as u64;
    let recip48 = box_recip_48(diam);
    let r_u32 = radius as u32;

    let h_inside_end = (radius + 1).min(width);
    let h_right_pad = (radius + 1).saturating_sub(width) as u32;
    let has_interior_h = width > 2 * radius + 1;
    let h_mid_end = if has_interior_h {
        width - radius - 1
    } else {
        0
    };

    // Horizontal pass: 4-row-parallel sliding window when interior exists.
    let mut y = 0usize;
    if has_interior_h && use_32 {
        let mid_len = h_mid_end - radius;
        let add_off = 2 * radius + 1;
        while y + 4 <= height {
            let base = y * width;
            let s0 = &alpha[base..base + width];
            let s1 = &alpha[base + width..base + 2 * width];
            let s2 = &alpha[base + 2 * width..base + 3 * width];
            let s3 = &alpha[base + 3 * width..base + 4 * width];

            let (o0, rest) = tmp[base..base + 4 * width].split_at_mut(width);
            let (o1, rest) = rest.split_at_mut(width);
            let (o2, o3) = rest.split_at_mut(width);

            let (el, er, mut sa) = match edge {
                EdgeMode::Clamp => {
                    let f = [s0[0] as u32, s1[0] as u32, s2[0] as u32, s3[0] as u32];
                    let l = [
                        s0[width - 1] as u32,
                        s1[width - 1] as u32,
                        s2[width - 1] as u32,
                        s3[width - 1] as u32,
                    ];
                    (
                        f,
                        l,
                        [
                            half + r_u32 * f[0],
                            half + r_u32 * f[1],
                            half + r_u32 * f[2],
                            half + r_u32 * f[3],
                        ],
                    )
                }
                EdgeMode::Zero => ([0u32; 4], [0u32; 4], [half; 4]),
            };

            for x in 0..h_inside_end {
                sa[0] += s0[x] as u32;
                sa[1] += s1[x] as u32;
                sa[2] += s2[x] as u32;
                sa[3] += s3[x] as u32;
            }

            // Left border: 0..radius
            for x in 0..radius {
                o0[x] = ((sa[0] as u64 * recip32) >> 32) as u8;
                o1[x] = ((sa[1] as u64 * recip32) >> 32) as u8;
                o2[x] = ((sa[2] as u64 * recip32) >> 32) as u8;
                o3[x] = ((sa[3] as u64 * recip32) >> 32) as u8;
                let ix = x + radius + 1;
                sa[0] = sa[0] + s0[ix] as u32 - el[0];
                sa[1] = sa[1] + s1[ix] as u32 - el[1];
                sa[2] = sa[2] + s2[ix] as u32 - el[2];
                sa[3] = sa[3] + s3[ix] as u32 - el[3];
            }

            // Interior: 4 independent sliding windows in parallel (SIMD-friendly).
            let d0 = &mut o0[radius..h_mid_end];
            let d1 = &mut o1[radius..h_mid_end];
            let d2 = &mut o2[radius..h_mid_end];
            let d3 = &mut o3[radius..h_mid_end];
            let a0 = &s0[add_off..add_off + mid_len];
            let a1 = &s1[add_off..add_off + mid_len];
            let a2 = &s2[add_off..add_off + mid_len];
            let a3 = &s3[add_off..add_off + mid_len];
            let b0 = &s0[..mid_len];
            let b1 = &s1[..mid_len];
            let b2 = &s2[..mid_len];
            let b3 = &s3[..mid_len];
            for i in 0..mid_len {
                d0[i] = ((sa[0] as u64 * recip32) >> 32) as u8;
                d1[i] = ((sa[1] as u64 * recip32) >> 32) as u8;
                d2[i] = ((sa[2] as u64 * recip32) >> 32) as u8;
                d3[i] = ((sa[3] as u64 * recip32) >> 32) as u8;
                sa[0] = sa[0] + a0[i] as u32 - b0[i] as u32;
                sa[1] = sa[1] + a1[i] as u32 - b1[i] as u32;
                sa[2] = sa[2] + a2[i] as u32 - b2[i] as u32;
                sa[3] = sa[3] + a3[i] as u32 - b3[i] as u32;
            }

            // Right border: h_mid_end..width
            for x in h_mid_end..width {
                o0[x] = ((sa[0] as u64 * recip32) >> 32) as u8;
                o1[x] = ((sa[1] as u64 * recip32) >> 32) as u8;
                o2[x] = ((sa[2] as u64 * recip32) >> 32) as u8;
                o3[x] = ((sa[3] as u64 * recip32) >> 32) as u8;
                if x + 1 < width {
                    let ox = x - radius;
                    sa[0] = sa[0] + er[0] - s0[ox] as u32;
                    sa[1] = sa[1] + er[1] - s1[ox] as u32;
                    sa[2] = sa[2] + er[2] - s2[ox] as u32;
                    sa[3] = sa[3] + er[3] - s3[ox] as u32;
                }
            }
            y += 4;
        }
    }

    // Remainder rows (or narrow images / radius > 2048).
    while y < height {
        let row_off = y * width;
        let src_row = &alpha[row_off..row_off + width];
        let out_row = &mut tmp[row_off..row_off + width];
        let first_a = src_row[0] as u32;
        let last_a = src_row[width - 1] as u32;

        let mut sa = match edge {
            EdgeMode::Clamp => half + r_u32 * first_a + h_right_pad * last_a,
            EdgeMode::Zero => half,
        };
        for &a in &src_row[..h_inside_end] {
            sa += a as u32;
        }

        if has_interior_h {
            let el = match edge {
                EdgeMode::Clamp => first_a,
                EdgeMode::Zero => 0,
            };
            let er = match edge {
                EdgeMode::Clamp => last_a,
                EdgeMode::Zero => 0,
            };
            if use_32 {
                for x in 0..radius {
                    out_row[x] = ((sa as u64 * recip32) >> 32) as u8;
                    sa = sa + src_row[x + radius + 1] as u32 - el;
                }
                let mid_len = h_mid_end - radius;
                for ((dst_a, &in_a), &out_a) in out_row[radius..h_mid_end]
                    .iter_mut()
                    .zip(src_row[2 * radius + 1..2 * radius + 1 + mid_len].iter())
                    .zip(src_row[..mid_len].iter())
                {
                    *dst_a = ((sa as u64 * recip32) >> 32) as u8;
                    sa = sa + in_a as u32 - out_a as u32;
                }
                for x in h_mid_end..width {
                    out_row[x] = ((sa as u64 * recip32) >> 32) as u8;
                    if x + 1 < width {
                        sa = sa + er - src_row[x - radius] as u32;
                    }
                }
            } else {
                for x in 0..radius {
                    out_row[x] = ((sa as u64 * recip48) >> 48) as u8;
                    sa = sa + src_row[x + radius + 1] as u32 - el;
                }
                let mid_len = h_mid_end - radius;
                for ((dst_a, &in_a), &out_a) in out_row[radius..h_mid_end]
                    .iter_mut()
                    .zip(src_row[2 * radius + 1..2 * radius + 1 + mid_len].iter())
                    .zip(src_row[..mid_len].iter())
                {
                    *dst_a = ((sa as u64 * recip48) >> 48) as u8;
                    sa = sa + in_a as u32 - out_a as u32;
                }
                for x in h_mid_end..width {
                    out_row[x] = ((sa as u64 * recip48) >> 48) as u8;
                    if x + 1 < width {
                        sa = sa + er - src_row[x - radius] as u32;
                    }
                }
            }
        } else {
            for x in 0..width {
                out_row[x] = if use_32 {
                    ((sa as u64 * recip32) >> 32) as u8
                } else {
                    ((sa as u64 * recip48) >> 48) as u8
                };
                if x + 1 < width {
                    let out_a = if x >= radius {
                        src_row[x - radius] as u32
                    } else {
                        match edge {
                            EdgeMode::Clamp => first_a,
                            EdgeMode::Zero => 0,
                        }
                    };
                    let in_x = x.saturating_add(radius + 1);
                    let in_a = if in_x < width {
                        src_row[in_x] as u32
                    } else {
                        match edge {
                            EdgeMode::Clamp => last_a,
                            EdgeMode::Zero => 0,
                        }
                    };
                    sa = sa + in_a - out_a;
                }
            }
        }
        y += 1;
    }

    // Vertical sliding window (tmp -> alpha) with flat u32 accumulators + recip32/48.
    let v_inside_end = (radius + 1).min(height);
    let v_bot_pad = (radius + 1).saturating_sub(height) as u32;
    let first_row = &tmp[..width];
    let last_row = &tmp[(height - 1) * width..height * width];

    match edge {
        EdgeMode::Clamp => {
            for x in 0..width {
                col_acc[x] =
                    half + r_u32 * (first_row[x] as u32) + v_bot_pad * (last_row[x] as u32);
            }
        }
        EdgeMode::Zero => {
            col_acc.fill(half);
        }
    }

    for k in 0..v_inside_end {
        let src_row = &tmp[k * width..(k + 1) * width];
        for (acc, &a) in col_acc.iter_mut().zip(src_row.iter()) {
            *acc += a as u32;
        }
    }

    for y in 0..height {
        let dst_row = &mut alpha[y * width..(y + 1) * width];
        if y + 1 < height {
            let out_row = if y >= radius {
                Some(&tmp[(y - radius) * width..(y - radius + 1) * width])
            } else {
                match edge {
                    EdgeMode::Clamp => Some(first_row),
                    EdgeMode::Zero => None,
                }
            };
            let in_y = y.saturating_add(radius + 1);
            let in_row = if in_y < height {
                Some(&tmp[in_y * width..(in_y + 1) * width])
            } else {
                match edge {
                    EdgeMode::Clamp => Some(last_row),
                    EdgeMode::Zero => None,
                }
            };
            match (in_row, out_row) {
                (Some(ir), Some(or)) => {
                    if use_32 {
                        for (((dst_a, acc), &in_a), &out_a) in dst_row
                            .iter_mut()
                            .zip(col_acc.iter_mut())
                            .zip(ir.iter())
                            .zip(or.iter())
                        {
                            *dst_a = ((*acc as u64 * recip32) >> 32) as u8;
                            *acc = *acc + in_a as u32 - out_a as u32;
                        }
                    } else {
                        for (((dst_a, acc), &in_a), &out_a) in dst_row
                            .iter_mut()
                            .zip(col_acc.iter_mut())
                            .zip(ir.iter())
                            .zip(or.iter())
                        {
                            *dst_a = ((*acc as u64 * recip48) >> 48) as u8;
                            *acc = *acc + in_a as u32 - out_a as u32;
                        }
                    }
                }
                (Some(ir), None) => {
                    if use_32 {
                        for ((dst_a, acc), &in_a) in
                            dst_row.iter_mut().zip(col_acc.iter_mut()).zip(ir.iter())
                        {
                            *dst_a = ((*acc as u64 * recip32) >> 32) as u8;
                            *acc += in_a as u32;
                        }
                    } else {
                        for ((dst_a, acc), &in_a) in
                            dst_row.iter_mut().zip(col_acc.iter_mut()).zip(ir.iter())
                        {
                            *dst_a = ((*acc as u64 * recip48) >> 48) as u8;
                            *acc += in_a as u32;
                        }
                    }
                }
                (None, Some(or)) => {
                    if use_32 {
                        for ((dst_a, acc), &out_a) in
                            dst_row.iter_mut().zip(col_acc.iter_mut()).zip(or.iter())
                        {
                            *dst_a = ((*acc as u64 * recip32) >> 32) as u8;
                            *acc -= out_a as u32;
                        }
                    } else {
                        for ((dst_a, acc), &out_a) in
                            dst_row.iter_mut().zip(col_acc.iter_mut()).zip(or.iter())
                        {
                            *dst_a = ((*acc as u64 * recip48) >> 48) as u8;
                            *acc -= out_a as u32;
                        }
                    }
                }
                (None, None) => {
                    if use_32 {
                        for (dst_a, &acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                            *dst_a = ((acc as u64 * recip32) >> 32) as u8;
                        }
                    } else {
                        for (dst_a, &acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                            *dst_a = ((acc as u64 * recip48) >> 48) as u8;
                        }
                    }
                }
            }
        } else if use_32 {
            for (dst_a, &acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                *dst_a = ((acc as u64 * recip32) >> 32) as u8;
            }
        } else {
            for (dst_a, &acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                *dst_a = ((acc as u64 * recip48) >> 48) as u8;
            }
        }
    }
}

fn gaussian_blur_alpha_with_edge(
    alpha: &mut [u8],
    width: usize,
    height: usize,
    sigma: f32,
    edge: EdgeMode,
) {
    let Some(len) = width.checked_mul(height) else {
        return;
    };
    if len == 0 || alpha.len() < len || !sigma.is_finite() || sigma < MIN_BLUR_SIGMA {
        return;
    }
    if sigma <= EXACT_GAUSSIAN_MAX_SIGMA {
        gaussian_blur_alpha_exact(alpha, width, height, sigma, edge);
    } else {
        let clamped_sigma = sigma.clamp(EXACT_GAUSSIAN_MAX_SIGMA, MAX_BLUR_SIGMA);
        let w_ideal = sqrtf(4.0 * clamped_sigma * clamped_sigma + 1.0);
        let mut wl = floorf(w_ideal) as usize;
        if wl % 2 == 0 {
            wl = wl.saturating_sub(1);
        }
        let radius = (wl / 2).clamp(1, MAX_BLUR_RADIUS);
        let mut tmp = vec![0u8; len];
        let mut col_acc = vec![0u32; width];
        box_blur_alpha_pass_inplace(alpha, &mut tmp, &mut col_acc, width, height, radius, edge);
        box_blur_alpha_pass_inplace(alpha, &mut tmp, &mut col_acc, width, height, radius, edge);
        box_blur_alpha_pass_inplace(alpha, &mut tmp, &mut col_acc, width, height, radius, edge);
    }
}

fn gaussian_blur_with_edge(
    buf: &mut [u32],
    width: usize,
    height: usize,
    sigma: f32,
    edge: EdgeMode,
) {
    let Some(len) = width.checked_mul(height) else {
        return;
    };
    if len == 0 || buf.len() < len || !sigma.is_finite() || sigma < MIN_BLUR_SIGMA {
        return;
    }
    if sigma <= EXACT_GAUSSIAN_MAX_SIGMA {
        gaussian_blur_exact(buf, width, height, sigma, edge);
    } else {
        gaussian_blur_box3(buf, width, height, sigma, edge);
    }
}

/// Applies a separable Gaussian blur with standard deviation `sigma` (pixels)
/// to a premultiplied `0xAARRGGBB` pixel buffer in-place.
pub fn gaussian_blur(buf: &mut [u32], width: usize, height: usize, sigma: f32) {
    gaussian_blur_with_edge(buf, width, height, sigma, EdgeMode::Clamp);
}

// ---------------------------------------------------------------------------
// Drop-shadow compositing
// ---------------------------------------------------------------------------

#[inline(always)]
const fn div255(t: u32) -> u32 {
    (t + 1 + (t >> 8)) >> 8
}

#[inline]
fn source_over_premul(src: u32, dst: u32) -> u32 {
    let sa = (src >> 24) & 0xFF;
    if sa == 255 {
        return src;
    }
    if sa == 0 {
        return dst;
    }
    let inv_a = 255 - sa;
    let oa = (sa + div255(((dst >> 24) & 0xFF) * inv_a + 127)).min(255);
    let or = (((src >> 16) & 0xFF) + div255(((dst >> 16) & 0xFF) * inv_a + 127)).min(oa);
    let og = (((src >> 8) & 0xFF) + div255(((dst >> 8) & 0xFF) * inv_a + 127)).min(oa);
    let ob = ((src & 0xFF) + div255((dst & 0xFF) * inv_a + 127)).min(oa);
    (oa << 24) | (or << 16) | (og << 8) | ob
}

fn apply_drop_shadow(
    buf: &mut [u32],
    width: usize,
    height: usize,
    offset_x: f32,
    offset_y: f32,
    blur_radius: f32,
    color: Color,
) {
    let Some(len) = width.checked_mul(height) else {
        return;
    };
    if len == 0
        || buf.len() < len
        || color.a() == 0
        || !offset_x.is_finite()
        || !offset_y.is_finite()
    {
        return;
    }
    let dx_f = floorf(offset_x + 0.5);
    let dy_f = floorf(offset_y + 0.5);
    if libm::fabsf(dx_f) >= width as f32 || libm::fabsf(dy_f) >= height as f32 {
        // Entire shadow is shifted outside the canvas buffer; no pixels change.
        return;
    }
    let dx = dx_f as i64;
    let dy = dy_f as i64;

    // 1. Offset source alpha into compact 1-channel shadow mask.
    let mut shadow = vec![0u8; len];
    let mut shadow_or = 0u8;
    let x_start = dx.max(0) as usize;
    let x_end = (width as i64 + dx).min(width as i64).max(0) as usize;
    let count = x_end.saturating_sub(x_start);
    if count > 0 {
        let sx_start = (x_start as i64 - dx) as usize;
        for y in 0..height {
            let sy = y as i64 - dy;
            if sy < 0 || sy >= height as i64 {
                continue;
            }
            let srow = sy as usize * width;
            let drow = y * width;
            let src_slice = &buf[srow + sx_start..srow + sx_start + count];
            let dst_slice = &mut shadow[drow + x_start..drow + x_start + count];
            for (dst_a, &px) in dst_slice.iter_mut().zip(src_slice.iter()) {
                let a = (px >> 24) as u8;
                *dst_a = a;
                shadow_or |= a;
            }
        }
    }
    if shadow_or == 0 {
        return;
    }

    // 2. Blur the 1-channel shadow alpha mask with zero-padding outside bounds.
    if blur_radius.is_finite() && blur_radius > 0.0 {
        gaussian_blur_alpha_with_edge(&mut shadow, width, height, blur_radius, EdgeMode::Zero);
    }

    // 3. Precompute 256-entry tint LUT and composite original image OVER shadow.
    let ca = color.a() as u32;
    let cr = color.r() as u32;
    let cg = color.g() as u32;
    let cb = color.b() as u32;
    let mut tint_lut = [0u32; 256];
    for mask_a in 1..256u32 {
        let sa = div255(mask_a * ca + 127);
        let sr = div255(cr * sa + 127);
        let sg = div255(cg * sa + 127);
        let sb = div255(cb * sa + 127);
        tint_lut[mask_a as usize] = (sa << 24) | (sr << 16) | (sg << 8) | sb;
    }

    for (dst_px, &mask_a) in buf[..len].iter_mut().zip(shadow.iter()) {
        let p = *dst_px;
        if p >= 0xFF00_0000 {
            continue;
        }
        if mask_a == 0 {
            if (p >> 24) == 0 {
                *dst_px = 0;
            }
            continue;
        }
        let sh_px = tint_lut[mask_a as usize];
        if (p >> 24) == 0 {
            *dst_px = sh_px;
        } else {
            *dst_px = source_over_premul(p, sh_px);
        }
    }
}

// ---------------------------------------------------------------------------
// Filter chain execution
// ---------------------------------------------------------------------------

/// Applies an ordered slice of [`CanvasFilter`]s in-place to a premultiplied
/// `0xAARRGGBB` pixel buffer of dimensions `width × height`.
///
/// Consecutive color-matrix filters (`Brightness`, `Contrast`, `Grayscale`,
/// `Saturate`, `Sepia`, `HueRotate`, `Invert`, `Opacity`) are automatically
/// fused into a single [`ColorMatrix`] pass.
pub fn apply_filter_chain(
    buf: &mut [u32],
    width: usize,
    height: usize,
    filters: &[CanvasFilter],
) {
    let Some(len) = width.checked_mul(height) else {
        return;
    };
    if len == 0 || buf.len() < len || filters.is_empty() {
        return;
    }
    let slice = &mut buf[..len];
    let mut pending: Option<ColorMatrix> = None;

    for &filter in filters {
        if let Some(mat) = ColorMatrix::from_filter(filter) {
            pending = Some(match pending {
                // Fusing would skip the clamp between the two passes, which changes the
                // result whenever the first one can leave `[0, 1]` (e.g. brightness(2)
                // then brightness(0.5)); apply it on its own in that case.
                Some(acc) if !acc.never_clips() => {
                    acc.apply_buffer(slice);
                    mat
                }
                Some(acc) => acc.compose(&mat),
                None => mat,
            });
        } else {
            if let Some(mat) = pending.take() {
                mat.apply_buffer(slice);
            }
            match filter {
                CanvasFilter::Blur(sigma) => {
                    if sigma > 0.0 {
                        gaussian_blur(slice, width, height, sigma);
                    }
                }
                CanvasFilter::DropShadow {
                    offset_x,
                    offset_y,
                    blur_radius,
                    color,
                } => {
                    apply_drop_shadow(slice, width, height, offset_x, offset_y, blur_radius, color);
                }
                _ => {}
            }
        }
    }

    if let Some(mat) = pending.take() {
        mat.apply_buffer(slice);
    }
}

/// Convenience helper: parses a CSS filter string and applies it in-place.
pub fn apply_css_filter(
    buf: &mut [u32],
    width: usize,
    height: usize,
    css: &str,
) -> Result<(), FilterParseError> {
    let filters = parse_css_filter_list(css)?;
    apply_filter_chain(buf, width, height, &filters);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_css_filter_list_handles_all_functions_and_units() {
        let parsed = parse_css_filter_list(
            "blur(4px) brightness(150%) contrast(0.8) grayscale(50%) saturate(2) \
             sepia(25%) hue-rotate(0.5turn) invert(100%) opacity(0.75) \
             drop-shadow(3px -2px 5px rgba(10, 20, 30, 0.5))",
        )
        .expect("valid filter list");

        assert_eq!(parsed.len(), 10);
        assert_eq!(parsed[0], CanvasFilter::Blur(4.0));
        assert_eq!(parsed[1], CanvasFilter::Brightness(1.5));
        assert_eq!(parsed[2], CanvasFilter::Contrast(0.8));
        assert_eq!(parsed[3], CanvasFilter::Grayscale(0.5));
        assert_eq!(parsed[4], CanvasFilter::Saturate(2.0));
        assert_eq!(parsed[5], CanvasFilter::Sepia(0.25));
        match parsed[6] {
            CanvasFilter::HueRotate(deg) => assert!((deg - 180.0).abs() < 1e-4),
            other => panic!("expected HueRotate, got {other:?}"),
        }
        assert_eq!(parsed[7], CanvasFilter::Invert(1.0));
        assert_eq!(parsed[8], CanvasFilter::Opacity(0.75));
        assert_eq!(
            parsed[9],
            CanvasFilter::DropShadow {
                offset_x: 3.0,
                offset_y: -2.0,
                blur_radius: 5.0,
                color: Color::rgba(10, 20, 30, 128),
            }
        );

        assert!(parse_css_filter_list("none").unwrap().is_empty());
        assert!(parse_css_filter_list("   ").unwrap().is_empty());
    }

    #[test]
    fn parse_css_filter_list_rejects_malformed_and_negative_inputs() {
        assert!(matches!(
            parse_css_filter_list("blur(-2px)"),
            Err(FilterParseError::NegativeValue { .. })
        ));
        assert!(matches!(
            parse_css_filter_list("brightness(-0.5)"),
            Err(FilterParseError::NegativeValue { .. })
        ));
        assert!(matches!(
            parse_css_filter_list("bogus(1px)"),
            Err(FilterParseError::UnknownFunction { .. })
        ));
        assert!(matches!(
            parse_css_filter_list("blur(2px"),
            Err(FilterParseError::UnclosedParen { .. })
        ));
        assert!(matches!(
            parse_css_filter_list("drop-shadow(1px 2px -3px #000)"),
            Err(FilterParseError::NegativeValue { .. })
        ));
    }

    #[test]
    fn color_matrix_identities_and_fusion() {
        let identities = [
            CanvasFilter::Brightness(1.0),
            CanvasFilter::Contrast(1.0),
            CanvasFilter::Grayscale(0.0),
            CanvasFilter::Saturate(1.0),
            CanvasFilter::Sepia(0.0),
            CanvasFilter::HueRotate(0.0),
            CanvasFilter::HueRotate(360.0),
            CanvasFilter::Invert(0.0),
            CanvasFilter::Opacity(1.0),
        ];
        for f in identities {
            let m = ColorMatrix::from_filter(f).unwrap();
            assert!(m.is_identity(), "expected identity for {f:?}, got {m:?}");
        }

        // Double invert(100%) fuses back to identity.
        let inv = ColorMatrix::from_filter(CanvasFilter::Invert(1.0)).unwrap();
        assert!(inv.compose(&inv).is_identity());

        // Hue-rotate 120deg three times approximates identity within W3C
        // 3-decimal-place matrix precision (~1.5e-3) and round-trips 8-bit RGB.
        let h120 = ColorMatrix::from_filter(CanvasFilter::HueRotate(120.0)).unwrap();
        let h360 = h120.compose(&h120).compose(&h120);
        let id = ColorMatrix::identity();
        for i in 0..9 {
            assert!(
                (h360.m[i] - id.m[i]).abs() < 2.0e-3,
                "3x120deg hue-rotate m[{i}] = {}",
                h360.m[i]
            );
        }
        let sample = Color::rgb(180, 90, 45).premultiplied();
        let roundtrip = h360.apply_pixel(sample);
        for shift in [0, 8, 16, 24] {
            let a = ((sample >> shift) & 0xFF) as u8;
            let b = ((roundtrip >> shift) & 0xFF) as u8;
            assert!(a.abs_diff(b) <= 1, "hue-rotate 3x120 roundtrip drift: {a} vs {b}");
        }

        // Brightness(2.0) + Brightness(0.5) fuses to identity.
        let b2 = ColorMatrix::from_filter(CanvasFilter::Brightness(2.0)).unwrap();
        let b05 = ColorMatrix::from_filter(CanvasFilter::Brightness(0.5)).unwrap();
        assert!(b2.compose(&b05).is_identity());

        // Grayscale(1.0) on pure red produces Rec.709 luma (~54) across R=G=B.
        let mut buf = [Color::rgb(255, 0, 0).premultiplied()];
        apply_filter_chain(&mut buf, 1, 1, &[CanvasFilter::Grayscale(1.0)]);
        let r = (buf[0] >> 16) & 0xFF;
        let g = (buf[0] >> 8) & 0xFF;
        let b = buf[0] & 0xFF;
        assert_eq!(r, g);
        assert_eq!(g, b);
        assert!((53..=55).contains(&r), "expected ~54 luma, got {r}");
    }

    #[test]
    fn gaussian_blur_smooths_step_edge_monotonically_and_preserves_solid() {
        // 1. Solid buffer remains identical under blur.
        let solid_px = Color::rgb(40, 120, 200).premultiplied();
        let mut solid = vec![solid_px; 16 * 16];
        apply_filter_chain(&mut solid, 16, 16, &[CanvasFilter::Blur(2.5)]);
        assert!(solid.iter().all(|&p| p == solid_px));

        // 2. Vertical step edge (left black, right white) blurs monotonically.
        let (w, h) = (32, 16);
        let mut img = vec![0xFF00_0000u32; w * h];
        for y in 0..h {
            for x in 16..w {
                img[y * w + x] = 0xFFFF_FFFF;
            }
        }
        apply_filter_chain(&mut img, w, h, &[CanvasFilter::Blur(3.0)]);
        let mid = 8 * w;
        for x in 1..w {
            let prev = img[mid + x - 1] & 0xFF;
            let curr = img[mid + x] & 0xFF;
            assert!(
                curr >= prev,
                "blur must be monotonic across step edge: x={x} prev={prev} curr={curr}"
            );
        }
        // Transition should be smooth (neither all-0 nor all-255 near x=16).
        let at_edge = img[mid + 15] & 0xFF;
        assert!((60..=180).contains(&at_edge), "unexpected edge value {at_edge}");

        // 3. Large-radius 3-pass separable box blur (sigma > 16) also preserves
        //    uniform color and stays monotonic across a step edge.
        let mut big = vec![0xFF00_0000u32; 64 * 8];
        for y in 0..8 {
            for x in 32..64 {
                big[y * 64 + x] = 0xFFFF_FFFF;
            }
        }
        apply_filter_chain(&mut big, 64, 8, &[CanvasFilter::Blur(20.0)]);
        for x in 1..64 {
            assert!(
                (big[4 * 64 + x] & 0xFF) >= (big[4 * 64 + x - 1] & 0xFF),
                "3-pass box blur must be monotonic at x={x}"
            );
        }
    }

    #[test]
    fn drop_shadow_offsets_blurs_and_keeps_foreground_on_top() {
        let (w, h) = (32, 32);
        let mut img = vec![0u32; w * h];
        let fg = Color::rgb(255, 0, 0).premultiplied();
        for y in 8..16 {
            for x in 8..16 {
                img[y * w + x] = fg;
            }
        }
        apply_css_filter(&mut img, w, h, "drop-shadow(4px 4px 2px #0000ff)").unwrap();

        // Foreground interior stays opaque red.
        assert_eq!(img[12 * w + 12], fg);
        // Offset shadow region (outside fg, e.g. x=17, y=17) has blue shadow alpha.
        let sh = img[17 * w + 17];
        assert!((sh >> 24) > 0, "expected shadow alpha at (17,17), got {sh:08x}");
        assert!((sh & 0xFF) > 0, "expected blue shadow channel, got {sh:08x}");
        assert_eq!((sh >> 16) & 0xFF, 0, "shadow should not contain red");
        // Far corner remains transparent.
        assert_eq!(img[0], 0);
    }

    #[test]
    fn chain_keeps_the_clamp_between_matrix_filters() {
        // brightness(2) saturates 200 to 255, then brightness(0.5) gives ~128, not 200.
        let mut buf = [0xFF_C8_40_10u32];
        apply_filter_chain(&mut buf, 1, 1, &[CanvasFilter::Brightness(2.0), CanvasFilter::Brightness(0.5)]);
        let r = (buf[0] >> 16) & 0xFF;
        assert!((126..=129).contains(&r), "r={r}");
        assert_eq!((buf[0] >> 8) & 0xFF, 0x40);
        // A chain whose first matrix stays in range is still fused with the same result.
        let mut fused = [0xFF_C8_40_10u32];
        let mut separate = fused;
        apply_filter_chain(&mut fused, 1, 1, &[CanvasFilter::Brightness(0.5), CanvasFilter::Brightness(1.5)]);
        apply_filter_chain(&mut separate, 1, 1, &[CanvasFilter::Brightness(0.5)]);
        apply_filter_chain(&mut separate, 1, 1, &[CanvasFilter::Brightness(1.5)]);
        for shift in [0, 8, 16, 24] {
            let (a, b) = ((fused[0] >> shift) & 0xFF, (separate[0] >> shift) & 0xFF);
            assert!(a.abs_diff(b) <= 1, "shift {shift}: {a} vs {b}");
        }
    }

    #[test]
    fn box_recip_32_and_48_are_bit_exact_for_all_valid_radii() {
        // Check every radius 1..=2048 for 32-bit reciprocal at critical worst-case remainders (q*d - 1).
        for radius in 1..=2048u32 {
            let d = radius * 2 + 1;
            let half = d / 2;
            let r32 = box_recip_32(d) as u64;
            let max_n = 255 * d + half;
            for q in 1..=255u32 {
                // Worst-case numerator for quotient q - 1 is q * d - 1 (remainder d - 1),
                // and exact boundary for quotient q is q * d.
                for n in [q * d - 1, q * d] {
                    let got = ((n as u64 * r32) >> 32) as u32;
                    assert_eq!(got, n / d, "recip32 mismatch radius={radius} d={d} n={n}");
                }
            }
            assert_eq!(((max_n as u64 * r32) >> 32) as u32, max_n / d);
        }

        // Check every radius 2049..=MAX_BLUR_RADIUS for 48-bit reciprocal.
        for radius in 2049..=(MAX_BLUR_RADIUS as u32) {
            let d = radius * 2 + 1;
            let half = d / 2;
            let r48 = box_recip_48(d);
            let max_n = 255 * d + half;
            for q in [1u32, 2, 127, 128, 254, 255] {
                for n in [q * d - 1, q * d] {
                    let got = ((n as u64 * r48) >> 48) as u32;
                    assert_eq!(got, n / d, "recip48 mismatch radius={radius} d={d} n={n}");
                }
            }
            assert_eq!(((max_n as u64 * r48) >> 48) as u32, max_n / d);
        }
    }
}
