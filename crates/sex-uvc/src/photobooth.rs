// SPDX-License-Identifier: GPL-3.0-only
//! Photo Booth Filters & Compositor for Flash.
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`.
//! Provides 9 live filters, 3x3 Live Effects Grid compositor,
//! and 2x2 Photo Booth Contact Sheet composition for burst shots.

extern crate alloc;

use alloc::vec::Vec;

/// The 9 classic Photo Booth live filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Normal,
    Sepia,
    Noir,
    Thermal,
    XRay,
    PopArt,
    Mirror,
    Bulge,
    Comic,
}

impl Filter {
    pub const ALL: [Filter; 9] = [
        Filter::Normal,
        Filter::Sepia,
        Filter::Noir,
        Filter::Thermal,
        Filter::XRay,
        Filter::PopArt,
        Filter::Mirror,
        Filter::Bulge,
        Filter::Comic,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Filter::Normal => "Normal",
            Filter::Sepia => "Sepia",
            Filter::Noir => "Noir",
            Filter::Thermal => "Thermal",
            Filter::XRay => "XRay",
            Filter::PopArt => "PopArt",
            Filter::Mirror => "Mirror",
            Filter::Bulge => "Bulge",
            Filter::Comic => "Comic",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let b = name.as_bytes();
        if eq_ignore_ascii(b, b"normal") {
            Some(Filter::Normal)
        } else if eq_ignore_ascii(b, b"sepia") {
            Some(Filter::Sepia)
        } else if eq_ignore_ascii(b, b"noir") {
            Some(Filter::Noir)
        } else if eq_ignore_ascii(b, b"thermal") {
            Some(Filter::Thermal)
        } else if eq_ignore_ascii(b, b"xray") || eq_ignore_ascii(b, b"x-ray") || eq_ignore_ascii(b, b"x_ray") {
            Some(Filter::XRay)
        } else if eq_ignore_ascii(b, b"popart") || eq_ignore_ascii(b, b"pop_art") || eq_ignore_ascii(b, b"pop-art") || eq_ignore_ascii(b, b"pop") {
            Some(Filter::PopArt)
        } else if eq_ignore_ascii(b, b"mirror") {
            Some(Filter::Mirror)
        } else if eq_ignore_ascii(b, b"bulge") || eq_ignore_ascii(b, b"fisheye") {
            Some(Filter::Bulge)
        } else if eq_ignore_ascii(b, b"comic") {
            Some(Filter::Comic)
        } else {
            None
        }
    }

    pub fn next(self) -> Self {
        let idx = match self {
            Filter::Normal => 0,
            Filter::Sepia => 1,
            Filter::Noir => 2,
            Filter::Thermal => 3,
            Filter::XRay => 4,
            Filter::PopArt => 5,
            Filter::Mirror => 6,
            Filter::Bulge => 7,
            Filter::Comic => 8,
        };
        Filter::ALL[(idx + 1) % Filter::ALL.len()]
    }
}

fn eq_ignore_ascii(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        if a[i].to_ascii_lowercase() != b[i].to_ascii_lowercase() {
            return false;
        }
    }
    true
}

/// Precomputed 256-entry false-color thermal heatmap LUT:
/// Blue (cold) -> Purple -> Red -> Yellow -> White (hot).
const fn make_thermal_lut() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let (r, g, b) = if i < 64 {
            let t = i;
            let r = (128 * t) / 63;
            let g = 0;
            let b = 128 + (72 * t) / 63;
            (r, g, b)
        } else if i < 128 {
            let t = i - 64;
            let r = 128 + (127 * t) / 63;
            let g = (64 * t) / 63;
            let b = 200 - (200 * t) / 63;
            (r, g, b)
        } else if i < 192 {
            let t = i - 128;
            let r = 255;
            let g = 64 + (166 * t) / 63;
            let b = 0;
            (r, g, b)
        } else {
            let t = i - 192;
            let r = 255;
            let g = 230 + (25 * t) / 63;
            let b = (255 * t) / 63;
            (r, g, b)
        };
        lut[i] = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        i += 1;
    }
    lut
}

pub static THERMAL_LUT: [u32; 256] = make_thermal_lut();

/// Precomputed S-curve contrast LUT for `Filter::Noir` (exact integer parity).
const fn make_noir_contrast_lut() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut lum = 0u32;
    while lum < 256 {
        lut[lum as usize] = if lum < 128 {
            (lum * lum) >> 7
        } else {
            255 - (((255 - lum) * (255 - lum)) >> 7)
        };
        lum += 1;
    }
    lut
}

static NOIR_CONTRAST_LUT: [u32; 256] = make_noir_contrast_lut();

/// Precomputed inverted blue-tint LUT for `Filter::XRay` (exact integer parity).
const fn make_xray_lut() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut lum = 0u32;
    while lum < 256 {
        let inv = 255 - lum;
        let nr = (inv * 180) >> 8;
        let ng = (inv * 240) >> 8;
        let nb = inv;
        lut[lum as usize] = (nr << 16) | (ng << 8) | nb;
        lum += 1;
    }
    lut
}

static XRAY_LUT: [u32; 256] = make_xray_lut();

#[inline(always)]
fn pixel_luma(p: u32) -> u32 {
    let r = (p >> 16) & 0xFF;
    let g = (p >> 8) & 0xFF;
    let b = p & 0xFF;
    (77 * r + 150 * g + 29 * b) >> 8
}

#[inline(always)]
fn apply_popart_span(src: &[u32], dst: &mut [u32], c0: u32, c1: u32, c2: u32) {
    for (&p, d) in src.iter().zip(dst.iter_mut()) {
        let lum = pixel_luma(p);
        *d = if lum < 85 {
            c0
        } else if lum < 170 {
            c1
        } else {
            c2
        };
    }
}

/// Exact nearest-neighbor downsampler using integer DDA stepping (zero per-pixel divisions).
fn downsample_nearest_dda(src: &[u32], src_w: usize, src_h: usize, dst: &mut [u32], dst_w: usize, dst_h: usize) {
    let y_step = src_h / dst_h;
    let y_rem = src_h % dst_h;
    let x_step = src_w / dst_w;
    let x_rem = src_w % dst_w;

    let mut sy = 0usize;
    let mut y_err = 0usize;

    for cy in 0..dst_h {
        let src_row = &src[sy * src_w..sy * src_w + src_w];
        let dst_row = &mut dst[cy * dst_w..cy * dst_w + dst_w];
        if dst_w == src_w {
            dst_row.copy_from_slice(src_row);
        } else if x_rem == 0 {
            let mut sx = 0usize;
            for d in dst_row.iter_mut() {
                *d = src_row[sx];
                sx += x_step;
            }
        } else {
            let mut sx = 0usize;
            let mut x_err = 0usize;
            for d in dst_row.iter_mut() {
                *d = src_row[sx];
                sx += x_step;
                x_err += x_rem;
                if x_err >= dst_w {
                    x_err -= dst_w;
                    sx += 1;
                }
            }
        }
        sy += y_step;
        y_err += y_rem;
        if y_err >= dst_h {
            y_err -= dst_h;
            sy += 1;
        }
    }
}

/// Overflow-proof 64-bit integer square root (deterministic, no floating point).
#[inline]
fn isqrt_u64(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut op = n;
    let mut res = 0u64;
    let shift = (63 - n.leading_zeros()) & !1;
    let mut one = 1u64 << shift;
    while one != 0 {
        let trial = res + one;
        if op >= trial {
            op -= trial;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    res
}

/// Integer square root (deterministic, no floating point).
pub fn isqrt(n: u32) -> u32 {
    isqrt_u64(n as u64) as u32
}

/// Applies one of the 9 Photo Booth filters to `src` writing into `dst`.
/// Both slices must have at least `width * height` elements.
pub fn apply_filter(filter: Filter, src: &[u32], dst: &mut [u32], width: usize, height: usize) {
    let Some(total) = width.checked_mul(height) else {
        return;
    };
    if total == 0 || src.len() < total || dst.len() < total {
        return;
    }

    match filter {
        Filter::Normal => {
            dst[..total].copy_from_slice(&src[..total]);
        }
        Filter::Sepia => {
            for (s, d) in src[..total].iter().zip(dst[..total].iter_mut()) {
                let p = *s;
                let r = (p >> 16) & 0xFF;
                let g = (p >> 8) & 0xFF;
                let b = p & 0xFF;
                let nr = ((402 * r + 787 * g + 194 * b) >> 10).min(255);
                let ng = ((357 * r + 702 * g + 172 * b) >> 10).min(255);
                let nb = ((279 * r + 547 * g + 134 * b) >> 10).min(255);
                *d = (nr << 16) | (ng << 8) | nb;
            }
        }
        Filter::Noir => {
            let cx_u = width / 2;
            let cy_u = height / 2;
            let cx = cx_u as i64;
            let cy = cy_u as i64;
            let max_dist_sq_u128 = ((cx as i128 * cx as i128) as u128)
                .saturating_add((cy as i128 * cy as i128) as u128)
                .max(1);

            if max_dist_sq_u128 >= 2 && max_dist_sq_u128 <= 438_000_000 {
                // Data-parallel exact reciprocal multiply (zero divisions, zero loop-carried deps,
                // zero LUT gathers -> auto-vectorizes across scanlines).
                // Proof: for n <= 96*d and d <= 438_000_000, n*(d-1) < 96*d^2 < 2^64, so
                // floor((n * ceil(2^64/d)) / 2^64) == floor(n / d) identically.
                let recip = (((1u128 << 64) + max_dist_sq_u128 - 1) / max_dist_sq_u128) as u64;
                for (y, (src_row, dst_row)) in src[..total]
                    .chunks_exact(width)
                    .zip(dst[..total].chunks_exact_mut(width))
                    .enumerate()
                {
                    let ady = y.abs_diff(cy_u) as u64;
                    let dy_sq = ady * ady;
                    for (x, (&p, d)) in src_row.iter().zip(dst_row.iter_mut()).enumerate() {
                        let lum = pixel_luma(p);
                        let delta = if lum < 128 { lum } else { 255 - lum };
                        let sq = (delta * delta) >> 7;
                        let contrast = if lum < 128 { sq } else { 255 - sq };

                        let adx = x.abs_diff(cx_u) as u64;
                        let dist_sq_96 = (dy_sq + adx * adx) * 96;
                        let falloff = (((dist_sq_96 as u128 * recip as u128) >> 64) as u32).min(96);
                        let vig = 256 - falloff;
                        let val = (contrast * vig) >> 8;
                        *d = val * 0x0001_0101;
                    }
                }
            } else {
                for y in 0..height {
                    let dy = y as i64 - cy;
                    let dy_sq = (dy as i128 * dy as i128) as u128;
                    let row = y * width;
                    for x in 0..width {
                        let contrast = NOIR_CONTRAST_LUT[pixel_luma(src[row + x]) as usize];
                        let dx = x as i64 - cx;
                        let dist_sq = ((dx as i128 * dx as i128) as u128).saturating_add(dy_sq);
                        let falloff = ((dist_sq.saturating_mul(96)) / max_dist_sq_u128).min(96) as u32;
                        let vig = 256 - falloff;
                        let val = ((contrast * vig) >> 8).min(255);
                        dst[row + x] = (val << 16) | (val << 8) | val;
                    }
                }
            }
        }
        Filter::Thermal => {
            for (&p, d) in src[..total].iter().zip(dst[..total].iter_mut()) {
                *d = THERMAL_LUT[pixel_luma(p) as usize];
            }
        }
        Filter::XRay => {
            for (&p, d) in src[..total].iter().zip(dst[..total].iter_mut()) {
                *d = XRAY_LUT[pixel_luma(p) as usize];
            }
        }
        Filter::PopArt => {
            let mid_x = width / 2;
            let mid_y = height / 2;

            for (y, (src_row, dst_row)) in src[..total]
                .chunks_exact(width)
                .zip(dst[..total].chunks_exact_mut(width))
                .enumerate()
            {
                if y < mid_y {
                    apply_popart_span(&src_row[..mid_x], &mut dst_row[..mid_x], 0x00E02070, 0x0000C8D8, 0x00FFF020);
                    apply_popart_span(&src_row[mid_x..], &mut dst_row[mid_x..], 0x00600070, 0x00FF007F, 0x00FFD700);
                } else {
                    apply_popart_span(&src_row[..mid_x], &mut dst_row[..mid_x], 0x00300860, 0x0032CD32, 0x00FF8C00);
                    apply_popart_span(&src_row[mid_x..], &mut dst_row[mid_x..], 0x000020A0, 0x00FF2040, 0x0040FFB0);
                }
            }
        }
        Filter::Mirror => {
            let mid_x = width / 2;
            let right_len = width - mid_x;
            for (src_row, dst_row) in src[..total]
                .chunks_exact(width)
                .zip(dst[..total].chunks_exact_mut(width))
            {
                dst_row[..mid_x].copy_from_slice(&src_row[..mid_x]);
                for (d, &s) in dst_row[mid_x..].iter_mut().zip(src_row[..right_len].iter().rev()) {
                    *d = s;
                }
            }
        }
        Filter::Bulge => {
            let cx_u = width / 2;
            let cy_u = height / 2;
            let cx = cx_u as i64;
            let cy = cy_u as i64;
            let max_r = cx.min(cy).max(1);
            let max_r_sq = (max_r as u128) * (max_r as u128);
            let max_x = (width - 1) as i64;
            let max_y = (height - 1) as i64;

            if max_r <= 46_340 && width <= i32::MAX as usize && height <= i32::MAX as usize {
                // Fast exact i32/u32 incremental-radius path (zero per-pixel isqrt, zero i128 div).
                let max_r_u32 = max_r as u32;
                let max_r_sq_u64 = (max_r as u64) * (max_r as u64);
                let cx_i32 = cx as i32;
                let cy_i32 = cy as i32;
                let max_x_i32 = max_x as i32;
                let max_y_i32 = max_y as i32;

                for (y, (src_row, dst_row)) in src[..total]
                    .chunks_exact(width)
                    .zip(dst[..total].chunks_exact_mut(width))
                    .enumerate()
                {
                    let dy_abs = y.abs_diff(cy_u) as u64;
                    if dy_abs >= max_r as u64 {
                        dst_row.copy_from_slice(src_row);
                        continue;
                    }
                    let dy_i32 = (y as i64 - cy) as i32;
                    let dy_sq_u64 = dy_abs * dy_abs;
                    let dy_sq_u32 = dy_sq_u64 as u32;

                    let x_span = isqrt_u64(max_r_sq_u64 - 1 - dy_sq_u64) as usize;
                    let x_lo = cx_u.saturating_sub(x_span);
                    let x_hi = (cx_u + x_span + 1).min(width);

                    if x_lo > 0 {
                        dst_row[..x_lo].copy_from_slice(&src_row[..x_lo]);
                    }
                    if x_hi < width {
                        dst_row[x_hi..].copy_from_slice(&src_row[x_hi..]);
                    }

                    // Left half inside circle: x in x_lo..cx_u (r monotonically decreases by 0 or 1)
                    if x_lo < cx_u {
                        let init_dx = (cx_u - x_lo) as u64;
                        let mut r = isqrt_u64(dy_sq_u64 + init_dx * init_dx).max(1) as u32;
                        let mut r_sq_lo = r * r;
                        let mut scale = r_sq_lo / max_r_u32;
                        let mut sy = (cy_i32 + (dy_i32 * scale as i32) / r as i32)
                            .clamp(0, max_y_i32) as usize;
                        let mut src_sy_row = &src[sy * width..sy * width + width];

                        for x in x_lo..cx_u {
                            let dx = x as i32 - cx_i32;
                            let r_sq = dy_sq_u32 + (dx * dx) as u32;
                            if r_sq < r_sq_lo {
                                r -= 1;
                                r_sq_lo = r * r;
                                scale = r_sq_lo / max_r_u32;
                                sy = (cy_i32 + (dy_i32 * scale as i32) / r as i32)
                                    .clamp(0, max_y_i32) as usize;
                                src_sy_row = &src[sy * width..sy * width + width];
                            }
                            let sx = (cx_i32 + (dx * scale as i32) / r as i32)
                                .clamp(0, max_x_i32) as usize;
                            dst_row[x] = src_sy_row[sx];
                        }
                    }

                    // Center pixel x == cx_u
                    if cx_u >= x_lo && cx_u < x_hi {
                        if dy_i32 == 0 {
                            dst_row[cx_u] = src_row[cx_u];
                        } else {
                            let r = dy_abs as u32;
                            let scale = (r * r) / max_r_u32;
                            let sy = (cy_i32 + (dy_i32 * scale as i32) / r as i32)
                                .clamp(0, max_y_i32) as usize;
                            dst_row[cx_u] = src[sy * width + cx_u];
                        }
                    }

                    // Right half inside circle: x in (cx_u + 1)..x_hi (r monotonically increases by 0 or 1)
                    let right_start = cx_u + 1;
                    if right_start < x_hi {
                        let mut r = isqrt_u64(dy_sq_u64 + 1).max(1) as u32;
                        let mut r_sq_hi = (r + 1) * (r + 1);
                        let mut scale = (r * r) / max_r_u32;
                        let mut sy = (cy_i32 + (dy_i32 * scale as i32) / r as i32)
                            .clamp(0, max_y_i32) as usize;
                        let mut src_sy_row = &src[sy * width..sy * width + width];

                        for x in right_start..x_hi {
                            let dx = x as i32 - cx_i32;
                            let r_sq = dy_sq_u32 + (dx * dx) as u32;
                            if r_sq >= r_sq_hi {
                                r += 1;
                                r_sq_hi = (r + 1) * (r + 1);
                                scale = (r * r) / max_r_u32;
                                sy = (cy_i32 + (dy_i32 * scale as i32) / r as i32)
                                    .clamp(0, max_y_i32) as usize;
                                src_sy_row = &src[sy * width..sy * width + width];
                            }
                            let sx = (cx_i32 + (dx * scale as i32) / r as i32)
                                .clamp(0, max_x_i32) as usize;
                            dst_row[x] = src_sy_row[sx];
                        }
                    }
                }
            } else {
                for y in 0..height {
                    let dy = y as i64 - cy;
                    let dy_sq = (dy as i128 * dy as i128) as u128;
                    let row = y * width;
                    for x in 0..width {
                        let dx = x as i64 - cx;
                        let r_sq = ((dx as i128 * dx as i128) as u128).saturating_add(dy_sq);
                        if r_sq < max_r_sq && r_sq > 0 {
                            let r = isqrt_u64(r_sq.min(u64::MAX as u128) as u64).max(1) as i64;
                            let scale = ((r as i128 * r as i128) / max_r as i128) as i64;
                            let sx = (cx + ((dx as i128 * scale as i128) / r as i128) as i64)
                                .clamp(0, max_x) as usize;
                            let sy = (cy + ((dy as i128 * scale as i128) / r as i128) as i64)
                                .clamp(0, max_y) as usize;
                            dst[row + x] = src[sy * width + sx];
                        } else {
                            dst[row + x] = src[row + x];
                        }
                    }
                }
            }
        }
        Filter::Comic => {
            let w = width;
            let h = height;

            // SWAR posterize: ((r & 0xC0) | 0x20) across all 3 RGB lanes in 2 bit ops.
            #[inline(always)]
            fn posterize(p: u32) -> u32 {
                (p & 0x00C0_C0C0) | 0x0020_2020
            }

            if w < 3 || h < 3 {
                for (&p, d) in src[..total].iter().zip(dst[..total].iter_mut()) {
                    *d = posterize(p);
                }
                return;
            }

            // 3-row sliding luminance cache computes each pixel's luma 1x instead of 8x.
            let mut luma_rows = Vec::new();
            let ring_len = w.checked_mul(3);
            let have_ring = ring_len
                .and_then(|n| luma_rows.try_reserve_exact(n).ok().map(|()| n))
                .is_some();

            if have_ring {
                let n = ring_len.unwrap();
                luma_rows.resize(n, 0u8);

                let fill_luma = |src_row: &[u32], out_row: &mut [u8]| {
                    for (&p, l) in src_row.iter().zip(out_row.iter_mut()) {
                        *l = pixel_luma(p) as u8;
                    }
                };

                // Top border row y = 0
                for (&p, d) in src[..w].iter().zip(dst[..w].iter_mut()) {
                    *d = posterize(p);
                }

                // Bottom border row y = h - 1
                let last_row = (h - 1) * w;
                for (&p, d) in src[last_row..last_row + w]
                    .iter()
                    .zip(dst[last_row..last_row + w].iter_mut())
                {
                    *d = posterize(p);
                }

                // Prime luma rows 0 and 1
                fill_luma(&src[..w], &mut luma_rows[..w]);
                fill_luma(&src[w..2 * w], &mut luma_rows[w..2 * w]);

                for y in 1..(h - 1) {
                    let prev_slot = (y - 1) % 3;
                    let cur_slot = y % 3;
                    let next_slot = (y + 1) % 3;

                    // Compute luma for row y + 1 once
                    let next_src = &src[(y + 1) * w..(y + 2) * w];
                    fill_luma(next_src, &mut luma_rows[next_slot * w..(next_slot + 1) * w]);

                    let prev = &luma_rows[prev_slot * w..(prev_slot + 1) * w];
                    let cur = &luma_rows[cur_slot * w..(cur_slot + 1) * w];
                    let next = &luma_rows[next_slot * w..(next_slot + 1) * w];

                    let src_row = &src[y * w..(y + 1) * w];
                    let dst_row = &mut dst[y * w..(y + 1) * w];

                    dst_row[0] = posterize(src_row[0]);
                    dst_row[w - 1] = posterize(src_row[w - 1]);

                    // Data-parallel 16-bit Sobel over interior span (zero bounds checks,
                    // zero loop-carried dependencies -> auto-vectorizes to 8-wide i16x8 SIMD).
                    let inner = w - 2;
                    let p0 = &prev[..inner];
                    let p1 = &prev[1..inner + 1];
                    let p2 = &prev[2..inner + 2];
                    let c0 = &cur[..inner];
                    let c2 = &cur[2..inner + 2];
                    let n0 = &next[..inner];
                    let n1 = &next[1..inner + 1];
                    let n2 = &next[2..inner + 2];
                    let s_in = &src_row[1..inner + 1];
                    let d_in = &mut dst_row[1..inner + 1];

                    for i in 0..inner {
                        let a0 = p0[i] as i16;
                        let a1 = p1[i] as i16;
                        let a2 = p2[i] as i16;
                        let b0 = c0[i] as i16;
                        let b2 = c2[i] as i16;
                        let e0 = n0[i] as i16;
                        let e1 = n1[i] as i16;
                        let e2 = n2[i] as i16;

                        let gx = (a2 - a0) + 2 * (b2 - b0) + (e2 - e0);
                        let gy = (e0 - a0) + 2 * (e1 - a1) + (e2 - a2);
                        let mag = gx.abs() + gy.abs();
                        d_in[i] = if mag > 110 {
                            0x00050810
                        } else {
                            posterize(s_in[i])
                        };
                    }
                }
            } else {
                // OOM fallback: zero-allocation exact Sobel
                for y in 0..h {
                    let row = y * w;
                    let is_edge_y = y == 0 || y == h - 1;
                    for x in 0..w {
                        let p = src[row + x];
                        if is_edge_y || x == 0 || x == w - 1 {
                            dst[row + x] = posterize(p);
                            continue;
                        }
                        let p00 = pixel_luma(src[(y - 1) * w + (x - 1)]) as i32;
                        let p01 = pixel_luma(src[(y - 1) * w + x]) as i32;
                        let p02 = pixel_luma(src[(y - 1) * w + (x + 1)]) as i32;
                        let p10 = pixel_luma(src[row + (x - 1)]) as i32;
                        let p12 = pixel_luma(src[row + (x + 1)]) as i32;
                        let p20 = pixel_luma(src[(y + 1) * w + (x - 1)]) as i32;
                        let p21 = pixel_luma(src[(y + 1) * w + x]) as i32;
                        let p22 = pixel_luma(src[(y + 1) * w + (x + 1)]) as i32;
                        let gx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;
                        let gy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;
                        dst[row + x] = if gx.abs() + gy.abs() > 110 {
                            0x00050810
                        } else {
                            posterize(p)
                        };
                    }
                }
            }
        }
    }
}

/// Compact 8x8 font table for ASCII characters 32..=126.
#[rustfmt::skip]
static FONT_8X8: [[u8; 8]; 95] = [
    // 32 ' '
    [0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00],
    // 33 '!'
    [0x18,0x3C,0x3C,0x18,0x18,0x00,0x18,0x00],
    // 34 '"'
    [0x66,0x66,0x24,0x00,0x00,0x00,0x00,0x00],
    // 35 '#'
    [0x6C,0xFE,0x6C,0x6C,0xFE,0x6C,0x00,0x00],
    // 36 '$'
    [0x18,0x7C,0x60,0x38,0x06,0x7C,0x18,0x00],
    // 37 '%'
    [0x62,0x66,0x0C,0x18,0x30,0x66,0x46,0x00],
    // 38 '&'
    [0x38,0x6C,0x38,0x76,0xDC,0xCC,0x76,0x00],
    // 39 '\''
    [0x18,0x18,0x30,0x00,0x00,0x00,0x00,0x00],
    // 40 '('
    [0x0C,0x18,0x30,0x30,0x30,0x18,0x0C,0x00],
    // 41 ')'
    [0x30,0x18,0x0C,0x0C,0x0C,0x18,0x30,0x00],
    // 42 '*'
    [0x00,0x66,0x3C,0xFF,0x3C,0x66,0x00,0x00],
    // 43 '+'
    [0x00,0x18,0x18,0x7E,0x18,0x18,0x00,0x00],
    // 44 ','
    [0x00,0x00,0x00,0x00,0x18,0x18,0x30,0x00],
    // 45 '-'
    [0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x00],
    // 46 '.'
    [0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00],
    // 47 '/'
    [0x06,0x0C,0x18,0x30,0x60,0xC0,0x80,0x00],
    // 48-57 '0'-'9'
    [0x3C,0x66,0x6E,0x76,0x66,0x66,0x3C,0x00], // 0
    [0x18,0x38,0x18,0x18,0x18,0x18,0x7E,0x00], // 1
    [0x3C,0x66,0x06,0x0C,0x18,0x30,0x7E,0x00], // 2
    [0x3C,0x66,0x06,0x1C,0x06,0x66,0x3C,0x00], // 3
    [0x0C,0x1C,0x3C,0x6C,0x7E,0x0C,0x0C,0x00], // 4
    [0x7E,0x60,0x7C,0x06,0x06,0x66,0x3C,0x00], // 5
    [0x1C,0x30,0x60,0x7C,0x66,0x66,0x3C,0x00], // 6
    [0x7E,0x06,0x0C,0x18,0x30,0x30,0x30,0x00], // 7
    [0x3C,0x66,0x66,0x3C,0x66,0x66,0x3C,0x00], // 8
    [0x3C,0x66,0x66,0x3E,0x06,0x0C,0x38,0x00], // 9
    // 58 ':'
    [0x00,0x18,0x18,0x00,0x18,0x18,0x00,0x00],
    // 59 ';'
    [0x00,0x18,0x18,0x00,0x18,0x18,0x30,0x00],
    // 60 '<'
    [0x0C,0x18,0x30,0x60,0x30,0x18,0x0C,0x00],
    // 61 '='
    [0x00,0x00,0x7E,0x00,0x7E,0x00,0x00,0x00],
    // 62 '>'
    [0x60,0x30,0x18,0x0C,0x18,0x30,0x60,0x00],
    // 63 '?'
    [0x3C,0x66,0x06,0x0C,0x18,0x00,0x18,0x00],
    // 64 '@'
    [0x3C,0x66,0x6E,0x6A,0x6E,0x60,0x3C,0x00],
    // 65-90 'A'-'Z'
    [0x18,0x3C,0x66,0x7E,0x66,0x66,0x66,0x00], // A
    [0x7C,0x66,0x66,0x7C,0x66,0x66,0x7C,0x00], // B
    [0x3C,0x66,0x60,0x60,0x60,0x66,0x3C,0x00], // C
    [0x78,0x6C,0x66,0x66,0x66,0x6C,0x78,0x00], // D
    [0x7E,0x60,0x60,0x7C,0x60,0x60,0x7E,0x00], // E
    [0x7E,0x60,0x60,0x7C,0x60,0x60,0x60,0x00], // F
    [0x3C,0x66,0x60,0x6E,0x66,0x66,0x3C,0x00], // G
    [0x66,0x66,0x66,0x7E,0x66,0x66,0x66,0x00], // H
    [0x3C,0x18,0x18,0x18,0x18,0x18,0x3C,0x00], // I
    [0x1E,0x0C,0x0C,0x0C,0x6C,0x6C,0x38,0x00], // J
    [0x66,0x6C,0x78,0x70,0x78,0x6C,0x66,0x00], // K
    [0x60,0x60,0x60,0x60,0x60,0x60,0x7E,0x00], // L
    [0xC6,0xEE,0xFE,0xD6,0xC6,0xC6,0xC6,0x00], // M
    [0x66,0x76,0x7E,0x6E,0x66,0x66,0x66,0x00], // N
    [0x3C,0x66,0x66,0x66,0x66,0x66,0x3C,0x00], // O
    [0x7C,0x66,0x66,0x7C,0x60,0x60,0x60,0x00], // P
    [0x3C,0x66,0x66,0x66,0x6A,0x6C,0x36,0x00], // Q
    [0x7C,0x66,0x66,0x7C,0x78,0x6C,0x66,0x00], // R
    [0x3C,0x66,0x60,0x3C,0x06,0x66,0x3C,0x00], // S
    [0x7E,0x18,0x18,0x18,0x18,0x18,0x18,0x00], // T
    [0x66,0x66,0x66,0x66,0x66,0x66,0x3C,0x00], // U
    [0x66,0x66,0x66,0x66,0x66,0x3C,0x18,0x00], // V
    [0xC6,0xC6,0xC6,0xD6,0xFE,0xEE,0xC6,0x00], // W
    [0x66,0x66,0x3C,0x18,0x3C,0x66,0x66,0x00], // X
    [0x66,0x66,0x66,0x3C,0x18,0x18,0x18,0x00], // Y
    [0x7E,0x06,0x0C,0x18,0x30,0x60,0x7E,0x00], // Z
    // 91 '['
    [0x3C,0x30,0x30,0x30,0x30,0x30,0x3C,0x00],
    // 92 '\\'
    [0x80,0xC0,0x60,0x30,0x18,0x0C,0x06,0x00],
    // 93 ']'
    [0x3C,0x0C,0x0C,0x0C,0x0C,0x0C,0x3C,0x00],
    // 94 '^'
    [0x18,0x3C,0x66,0x00,0x00,0x00,0x00,0x00],
    // 95 '_'
    [0x00,0x00,0x00,0x00,0x00,0x00,0xFF,0x00],
    // 96 '`'
    [0x30,0x18,0x0C,0x00,0x00,0x00,0x00,0x00],
    // 97-122 'a'-'z'
    [0x00,0x00,0x3C,0x06,0x3E,0x66,0x3E,0x00], // a
    [0x60,0x60,0x7C,0x66,0x66,0x66,0x7C,0x00], // b
    [0x00,0x00,0x3C,0x66,0x60,0x66,0x3C,0x00], // c
    [0x06,0x06,0x3E,0x66,0x66,0x66,0x3E,0x00], // d
    [0x00,0x00,0x3C,0x66,0x7E,0x60,0x3C,0x00], // e
    [0x1C,0x30,0x30,0x7C,0x30,0x30,0x30,0x00], // f
    [0x00,0x00,0x3E,0x66,0x66,0x3E,0x06,0x3C], // g
    [0x60,0x60,0x7C,0x66,0x66,0x66,0x66,0x00], // h
    [0x18,0x00,0x38,0x18,0x18,0x18,0x3C,0x00], // i
    [0x06,0x00,0x06,0x06,0x06,0x66,0x66,0x3C], // j
    [0x60,0x60,0x66,0x6C,0x78,0x6C,0x66,0x00], // k
    [0x38,0x18,0x18,0x18,0x18,0x18,0x3C,0x00], // l
    [0x00,0x00,0xCC,0xFE,0xD6,0xC6,0xC6,0x00], // m
    [0x00,0x00,0x7C,0x66,0x66,0x66,0x66,0x00], // n
    [0x00,0x00,0x3C,0x66,0x66,0x66,0x3C,0x00], // o
    [0x00,0x00,0x7C,0x66,0x66,0x7C,0x60,0x60], // p
    [0x00,0x00,0x3E,0x66,0x66,0x3E,0x06,0x06], // q
    [0x00,0x00,0x6C,0x76,0x60,0x60,0x60,0x00], // r
    [0x00,0x00,0x3C,0x60,0x3C,0x06,0x7C,0x00], // s
    [0x30,0x30,0x7E,0x30,0x30,0x36,0x1C,0x00], // t
    [0x00,0x00,0x66,0x66,0x66,0x66,0x3E,0x00], // u
    [0x00,0x00,0x66,0x66,0x66,0x3C,0x18,0x00], // v
    [0x00,0x00,0xC6,0xC6,0xD6,0xFE,0x6C,0x00], // w
    [0x00,0x00,0x66,0x3C,0x18,0x3C,0x66,0x00], // x
    [0x00,0x00,0x66,0x66,0x66,0x3E,0x06,0x3C], // y
    [0x00,0x00,0x7E,0x0C,0x18,0x30,0x7E,0x00], // z
    // 123-126 '{', '|', '}', '~'
    [0x0C,0x18,0x18,0x70,0x18,0x18,0x0C,0x00],
    [0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x00],
    [0x30,0x18,0x18,0x0E,0x18,0x18,0x30,0x00],
    [0x76,0xDC,0x00,0x00,0x00,0x00,0x00,0x00],
];

/// Draws text onto an ARGB pixel buffer with bounds checking.
pub fn draw_text_8x8(
    dst: &mut [u32],
    dst_w: usize,
    dst_h: usize,
    x: usize,
    y: usize,
    text: &[u8],
    fg: u32,
    bg: Option<u32>,
) {
    let Some(dst_total) = dst_w.checked_mul(dst_h) else {
        return;
    };
    if dst_total == 0 || dst.len() < dst_total {
        return;
    }
    let mut cx = x;
    for &b in text {
        if cx >= dst_w {
            break;
        }
        if b < 32 || b > 126 {
            let Some(next_cx) = cx.checked_add(8) else {
                break;
            };
            cx = next_cx;
            continue;
        }
        let glyph = &FONT_8X8[(b - 32) as usize];
        for row in 0..8usize {
            let Some(py) = y.checked_add(row) else {
                break;
            };
            if py >= dst_h {
                break;
            }
            let byte = glyph[row];
            let row_off = py * dst_w;
            for col in 0..8usize {
                let Some(px) = cx.checked_add(col) else {
                    break;
                };
                if px >= dst_w {
                    break;
                }
                let bit = (byte >> (7 - col)) & 1;
                let offset = row_off + px;
                if bit != 0 {
                    dst[offset] = fg;
                } else if let Some(b_col) = bg {
                    dst[offset] = b_col;
                }
            }
        }
        let Some(next_cx) = cx.checked_add(8) else {
            break;
        };
        cx = next_cx;
    }
}

/// Renders all 9 live filters in a 3x3 Photo Booth preview matrix with labels and borders.
pub fn render_effects_grid(
    src: &[u32],
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_w: usize,
    dst_h: usize,
) {
    if dst_w < 30 || dst_h < 30 || src_w == 0 || src_h == 0 {
        return;
    }
    let Some(src_total) = src_w.checked_mul(src_h) else {
        return;
    };
    let Some(dst_total) = dst_w.checked_mul(dst_h) else {
        return;
    };
    if src.len() < src_total || dst.len() < dst_total {
        return;
    }
    let cell_w = dst_w / 3;
    let cell_h = dst_h / 3;
    let max_cur_w = dst_w - 2 * cell_w;
    let max_cur_h = dst_h - 2 * cell_h;
    let Some(max_cell_pixels) = max_cur_w.checked_mul(max_cur_h) else {
        return;
    };

    let mut cell_buf = Vec::new();
    let mut filtered_cell = Vec::new();
    if cell_buf.try_reserve_exact(max_cell_pixels).is_err()
        || filtered_cell.try_reserve_exact(max_cell_pixels).is_err()
    {
        return;
    }
    cell_buf.resize(max_cell_pixels, 0u32);
    filtered_cell.resize(max_cell_pixels, 0u32);

    // Process tiles grouped by matching (cur_w, cur_h) so `cell_buf` is downsampled
    // at most 4 times instead of 9 (and only once when dst_w % 3 == 0 && dst_h % 3 == 0).
    const TILE_ORDER: [(usize, usize); 9] = [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (0, 2),
        (1, 2),
        (2, 0),
        (2, 1),
        (2, 2),
    ];
    let mut cached_dims = (0usize, 0usize);

    for &(row_idx, col_idx) in &TILE_ORDER {
        let filter_idx = row_idx * 3 + col_idx;
        let filter = Filter::ALL[filter_idx];

        let x0 = col_idx * cell_w;
        let y0 = row_idx * cell_h;
        let x1 = if col_idx == 2 { dst_w } else { (col_idx + 1) * cell_w };
        let y1 = if row_idx == 2 { dst_h } else { (row_idx + 1) * cell_h };
        let cur_w = x1 - x0;
        let cur_h = y1 - y0;

        if cur_w == 0 || cur_h == 0 {
            continue;
        }
        let cur_pixels = cur_w * cur_h;

        // Downsample src into cell_buf only when tile dimensions change.
        if cached_dims != (cur_w, cur_h) {
            downsample_nearest_dda(src, src_w, src_h, &mut cell_buf[..cur_pixels], cur_w, cur_h);
            cached_dims = (cur_w, cur_h);
        }

        // Apply filter to downsampled cell and copy to destination.
        let src_tile = if filter == Filter::Normal {
            &cell_buf[..cur_pixels]
        } else {
            apply_filter(
                filter,
                &cell_buf[..cur_pixels],
                &mut filtered_cell[..cur_pixels],
                cur_w,
                cur_h,
            );
            &filtered_cell[..cur_pixels]
        };

        for cy in 0..cur_h {
            let dst_off = (y0 + cy) * dst_w + x0;
            let cell_off = cy * cur_w;
            dst[dst_off..dst_off + cur_w]
                .copy_from_slice(&src_tile[cell_off..cell_off + cur_w]);
        }

        // Draw tile border (2px dark line)
        let border_col = 0x0010141C;
        for cy in 0..cur_h {
            dst[(y0 + cy) * dst_w + x0] = border_col;
            if x0 + 1 < dst_w {
                dst[(y0 + cy) * dst_w + x0 + 1] = border_col;
            }
            dst[(y0 + cy) * dst_w + x1 - 1] = border_col;
        }
        for cx in 0..cur_w {
            dst[y0 * dst_w + x0 + cx] = border_col;
            if y0 + 1 < dst_h {
                dst[(y0 + 1) * dst_w + x0 + cx] = border_col;
            }
            dst[(y1 - 1) * dst_w + x0 + cx] = border_col;
        }

        // Label pill badge at bottom center of tile
        let label: &[u8] = match filter {
            Filter::Normal => b"1 Normal",
            Filter::Sepia => b"2 Sepia",
            Filter::Noir => b"3 Noir",
            Filter::Thermal => b"4 Thermal",
            Filter::XRay => b"5 XRay",
            Filter::PopArt => b"6 PopArt",
            Filter::Mirror => b"7 Mirror",
            Filter::Bulge => b"8 Bulge",
            Filter::Comic => b"9 Comic",
        };
        let text_w = label.len() * 8;
        let badge_w = text_w + 12;
        let badge_h = 16usize;
        if cur_w > badge_w + 8 && cur_h > badge_h + 8 {
            let bx = x0 + (cur_w - badge_w) / 2;
            let by = y1 - badge_h - 6;
            // Translucent dark pill background (SWAR /4 across RGB channels)
            for py in by..by + badge_h {
                if py >= dst_h {
                    break;
                }
                let row_off = py * dst_w;
                let end_x = (bx + badge_w).min(dst_w);
                for px in &mut dst[row_off + bx..row_off + end_x] {
                    *px = (*px >> 2) & 0x003F_3F3F;
                }
            }
            // Text
            draw_text_8x8(dst, dst_w, dst_h, bx + 6, by + 4, label, 0x00FFFFFF, None);
        }
    }
}

/// Composes a classic 2x2 Photo Booth Contact Sheet from 4 burst frames.
/// Returns `(width, height, ARGB pixels)`, or `(0, 0, Vec::new())` if dimensions
/// or frame slices are invalid.
pub fn compose_burst_contact_sheet(
    frames: [&[u32]; 4],
    w: usize,
    h: usize,
) -> (usize, usize, Vec<u32>) {
    let Some(frame_pixels) = w.checked_mul(h) else {
        return (0, 0, Vec::new());
    };
    if w < 2 || h < 2 || frames.iter().any(|f| f.len() < frame_pixels) {
        return (0, 0, Vec::new());
    }

    let cell_w = w / 2;
    let cell_h = h / 2;

    let pad_x = 24usize;
    let pad_top = 24usize;
    let gap = 16usize;
    let pad_bottom = 60usize;

    let Some(out_w) = cell_w
        .checked_mul(2)
        .and_then(|v| v.checked_add(pad_x * 2 + gap))
    else {
        return (0, 0, Vec::new());
    };
    let Some(out_h) = cell_h
        .checked_mul(2)
        .and_then(|v| v.checked_add(pad_top + gap + pad_bottom))
    else {
        return (0, 0, Vec::new());
    };
    let Some(out_pixels) = out_w.checked_mul(out_h) else {
        return (0, 0, Vec::new());
    };

    // Background: classic photo paper white
    let paper_color = 0x00FBFBFC;
    let mut out = Vec::new();
    if out.try_reserve_exact(out_pixels).is_err() {
        return (0, 0, Vec::new());
    }
    out.resize(out_pixels, paper_color);

    let border_color = 0x00D0D2D8;

    let positions = [
        (pad_x, pad_top),
        (pad_x + cell_w + gap, pad_top),
        (pad_x, pad_top + cell_h + gap),
        (pad_x + cell_w + gap, pad_top + cell_h + gap),
    ];

    let y_step = h / cell_h;
    let y_rem = h % cell_h;
    let x_step = w / cell_w;
    let x_rem = w % cell_w;

    for (i, &(px, py)) in positions.iter().enumerate() {
        let frame = frames[i];
        // Downsample frame into cell using exact integer DDA (zero per-pixel divisions).
        let mut sy = 0usize;
        let mut y_err = 0usize;
        for cy in 0..cell_h {
            let src_row = &frame[sy * w..sy * w + w];
            let out_row = &mut out[(py + cy) * out_w + px..(py + cy) * out_w + px + cell_w];
            if x_rem == 0 {
                let mut sx = 0usize;
                for d in out_row.iter_mut() {
                    *d = src_row[sx];
                    sx += x_step;
                }
            } else {
                let mut sx = 0usize;
                let mut x_err = 0usize;
                for d in out_row.iter_mut() {
                    *d = src_row[sx];
                    sx += x_step;
                    x_err += x_rem;
                    if x_err >= cell_w {
                        x_err -= cell_w;
                        sx += 1;
                    }
                }
            }
            sy += y_step;
            y_err += y_rem;
            if y_err >= cell_h {
                y_err -= cell_h;
                sy += 1;
            }
        }

        // Draw 1px photo frame border around each shot
        for cx in 0..cell_w {
            if py > 0 {
                out[(py - 1) * out_w + px + cx] = border_color;
            }
            if py + cell_h < out_h {
                out[(py + cell_h) * out_w + px + cx] = border_color;
            }
        }
        for cy in 0..cell_h {
            if px > 0 {
                out[(py + cy) * out_w + px - 1] = border_color;
            }
            if px + cell_w < out_w {
                out[(py + cy) * out_w + px + cell_w] = border_color;
            }
        }
    }

    // Bottom strip title
    let title = b"FLASH PHOTO BOOTH";
    let title_x = out_w.saturating_sub(title.len() * 8) / 2;
    let title_y = out_h.saturating_sub(pad_bottom) + 16;
    draw_text_8x8(&mut out, out_w, out_h, title_x, title_y, title, 0x002B303A, None);

    let subtitle = b"SEXOS 4-SHOT BURST * PURE RUST UVC";
    let sub_x = out_w.saturating_sub(subtitle.len() * 8) / 2;
    let sub_y = title_y + 16;
    draw_text_8x8(&mut out, out_w, out_h, sub_x, sub_y, subtitle, 0x00788090, None);

    (out_w, out_h, out)
}
