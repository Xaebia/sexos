// SPDX-License-Identifier: GPL-3.0-only
//! Wave 10 Slice 2 (`sex-image`) 0-LSB bit-exact parity tests, decompression-bomb
//! & malformed-input security tests, and paired `--release` BEFORE->AFTER
//! `black_box` microbenchmarks.

use std::hint::black_box;
use std::time::Instant;

use sex_image::view::{clamp_pan, rotate_into, scaled, view_into};
use sex_image::{decode, decode_into, dimensions, Animation, Error, Image, Limits};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn make_opaque_image(w: usize, h: usize, seed: u64) -> Image {
    let mut rng = XorShift64::new(seed);
    let mut pixels = Vec::with_capacity(w * h);
    for _ in 0..w * h {
        pixels.push(0xFF00_0000 | (rng.next_u32() & 0x00FF_FFFF));
    }
    Image { width: w, height: h, pixels }
}

fn make_alpha_image(w: usize, h: usize, seed: u64) -> Image {
    let mut rng = XorShift64::new(seed);
    let mut pixels = Vec::with_capacity(w * h);
    for _ in 0..w * h {
        pixels.push(rng.next_u32());
    }
    Image { width: w, height: h, pixels }
}

fn make_mixed_image(w: usize, h: usize, seed: u64) -> Image {
    let mut rng = XorShift64::new(seed);
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let v = rng.next_u32();
            let p = match (y / 5 + x / 7) % 4 {
                0 => 0xFF00_0000 | (v & 0x00FF_FFFF),
                1 => v & 0x00FF_FFFF,
                2 => {
                    let a = match v & 3 {
                        0 => 0x01,
                        1 => 0x80,
                        2 => 0xFE,
                        _ => 0xFF,
                    };
                    (a << 24) | (v & 0x00FF_FFFF)
                }
                _ => v,
            };
            pixels.push(p);
        }
    }
    Image { width: w, height: h, pixels }
}

// ===========================================================================
// Verbatim BEFORE baselines (taken directly from origin/master HEAD af32778b1)
// ===========================================================================

mod before_baseline {
    use super::*;

    /// Exact original scalar `u64` reference formula for `Image::fit_within`.
    pub fn fit_within_u64_ref(src: &Image, max_width: usize, max_height: usize) -> Image {
        if src.width <= max_width && src.height <= max_height {
            return src.clone();
        }
        let (w, h) = if (src.width as u128) * (max_height as u128)
            >= (src.height as u128) * (max_width as u128)
        {
            (
                max_width,
                (((src.height as u128) * (max_width as u128) / (src.width as u128)) as usize).max(1),
            )
        } else {
            (
                (((src.width as u128) * (max_height as u128) / (src.height as u128)) as usize).max(1),
                max_height,
            )
        };
        let mut out = Vec::with_capacity(w * h);
        for oy in 0..h {
            let y0 = oy * src.height / h;
            let y1 = ((oy + 1) * src.height / h).max(y0 + 1);
            for ox in 0..w {
                let x0 = ox * src.width / w;
                let x1 = ((ox + 1) * src.width / w).max(x0 + 1);
                let (mut a, mut r, mut g, mut b, mut n) = (0u64, 0u64, 0u64, 0u64, 0u64);
                for y in y0..y1 {
                    let row = &src.pixels[y * src.width..(y + 1) * src.width];
                    for &p in &row[x0..x1] {
                        let pa = (p >> 24) as u64;
                        a += pa;
                        r += pa * ((p >> 16) & 0xff) as u64;
                        g += pa * ((p >> 8) & 0xff) as u64;
                        b += pa * (p & 0xff) as u64;
                        n += 1;
                    }
                }
                let pixel = if a == 0 {
                    0
                } else {
                    let ca = (a + n / 2) / n;
                    let cr = (r + a / 2) / a;
                    let cg = (g + a / 2) / a;
                    let cb = (b + a / 2) / a;
                    ((ca as u32) << 24) | ((cr as u32) << 16) | ((cg as u32) << 8) | cb as u32
                };
                out.push(pixel);
            }
        }
        Image { width: w, height: h, pixels: out }
    }

    const RECIP_SHIFT: u32 = 52;
    const MAX_RECIP_DENOM: u64 = 1 << 22;

    #[inline(always)]
    fn ceil_recip(d: u64) -> u64 {
        ((1u64 << RECIP_SHIFT) + d - 1) / d
    }

    /// Verbatim previous `fit_within` strip-accumulated implementation (PR #1794)
    /// prior to fused 4x4/2x2 SIMD + branchless `max_bw==2` + NEON `f32`/`f64` finalizers.
    pub fn fit_within_prev_strips(src: &Image, max_width: usize, max_height: usize) -> Image {
        if src.width <= max_width && src.height <= max_height {
            return src.clone();
        }
        let (w, h) = if src.width * max_height >= src.height * max_width {
            (max_width, (src.height * max_width / src.width).max(1))
        } else {
            ((src.width * max_height / src.height).max(1), max_height)
        };
        let mut out = vec![0u32; w * h];
        let src_w = src.width;
        let src_h = src.height;
        let mut x_bounds = Vec::with_capacity(w + 1);
        for ox in 0..=w {
            x_bounds.push(ox * src_w / w);
        }
        let q = src_w / w;
        let uniform_bw = src_w % w == 0;
        let max_bw = if uniform_bw { q } else { q + 1 };

        let mut strip_r = vec![0u32; w];
        let mut strip_g = vec![0u32; w];
        let mut strip_b = vec![0u32; w];
        let mut strip_a: Vec<u32> = Vec::new();
        let mut saw_alpha = false;

        for oy in 0..h {
            let y0 = oy * src_h / h;
            let y1 = ((oy + 1) * src_h / h).max(y0 + 1);
            let bh = (y1 - y0) as u64;
            let out_row = &mut out[oy * w..(oy + 1) * w];

            let mut try_opaque = true;
            if saw_alpha {
                for y in y0..y1 {
                    let row = &src.pixels[y * src_w..(y + 1) * src_w];
                    if row.iter().any(|&p| (p >> 24) != 0xFF) {
                        try_opaque = false;
                        break;
                    }
                }
            }

            if try_opaque {
                strip_r.fill(0);
                strip_g.fill(0);
                strip_b.fill(0);
                let mut all_a = 0xFF00_0000u32;
                for y in y0..y1 {
                    let row = &src.pixels[y * src_w..(y + 1) * src_w];
                    if uniform_bw && q == 4 {
                        for (ox, c) in row.chunks_exact(4).enumerate() {
                            all_a &= c[0] & c[1] & c[2] & c[3];
                            let rb = (c[0] & 0x00FF_00FF)
                                + (c[1] & 0x00FF_00FF)
                                + (c[2] & 0x00FF_00FF)
                                + (c[3] & 0x00FF_00FF);
                            let g = ((c[0] >> 8) & 0xFF)
                                + ((c[1] >> 8) & 0xFF)
                                + ((c[2] >> 8) & 0xFF)
                                + ((c[3] >> 8) & 0xFF);
                            strip_r[ox] += rb >> 16;
                            strip_g[ox] += g;
                            strip_b[ox] += rb & 0xFFFF;
                        }
                    } else if uniform_bw && q == 2 {
                        for (ox, c) in row.chunks_exact(2).enumerate() {
                            all_a &= c[0] & c[1];
                            let rb = (c[0] & 0x00FF_00FF) + (c[1] & 0x00FF_00FF);
                            let g = ((c[0] >> 8) & 0xFF) + ((c[1] >> 8) & 0xFF);
                            strip_r[ox] += rb >> 16;
                            strip_g[ox] += g;
                            strip_b[ox] += rb & 0xFFFF;
                        }
                    } else if max_bw == 2 {
                        for ox in 0..w {
                            let x0 = x_bounds[ox];
                            let x1 = x_bounds[ox + 1];
                            let p0 = row[x0];
                            let p1 = row[x1 - 1];
                            let mask = ((x1 - x0 - 1) as u32).wrapping_neg();
                            all_a &= p0 & (p1 | !mask);
                            let p1_m = p1 & mask;
                            let rb = (p0 & 0x00FF_00FF) + (p1_m & 0x00FF_00FF);
                            let g = ((p0 >> 8) & 0xFF) + ((p1_m >> 8) & 0xFF);
                            strip_r[ox] += rb >> 16;
                            strip_g[ox] += g;
                            strip_b[ox] += rb & 0xFFFF;
                        }
                    }
                    if (all_a >> 24) != 0xFF {
                        break;
                    }
                }
                if (all_a >> 24) == 0xFF {
                    if uniform_bw {
                        let n = bh * q as u64;
                        if n.is_power_of_two() {
                            let shift = n.trailing_zeros();
                            let half = (n >> 1) as u32;
                            for ox in 0..w {
                                let cr = (strip_r[ox] + half) >> shift;
                                let cg = (strip_g[ox] + half) >> shift;
                                let cb = (strip_b[ox] + half) >> shift;
                                out_row[ox] = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
                            }
                        } else {
                            let half = n >> 1;
                            let recip = ceil_recip(n);
                            for ox in 0..w {
                                let cr = (((strip_r[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
                                let cg = (((strip_g[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
                                let cb = (((strip_b[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
                                out_row[ox] = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
                            }
                        }
                    } else {
                        let n_lo = bh * q as u64;
                        let n_hi = bh * (q as u64 + 1);
                        let half_lo = n_lo >> 1;
                        let recip_lo = ceil_recip(n_lo);
                        let half_hi = n_hi >> 1;
                        let recip_hi = ceil_recip(n_hi);
                        for ox in 0..w {
                            let (half, recip) = if x_bounds[ox + 1] - x_bounds[ox] == q {
                                (half_lo, recip_lo)
                            } else {
                                (half_hi, recip_hi)
                            };
                            let cr = (((strip_r[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
                            let cg = (((strip_g[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
                            let cb = (((strip_b[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
                            out_row[ox] = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
                        }
                    }
                    continue;
                }
                saw_alpha = true;
            }

            if strip_a.is_empty() {
                strip_a = vec![0u32; w];
            } else {
                strip_a.fill(0);
            }
            strip_r.fill(0);
            strip_g.fill(0);
            strip_b.fill(0);
            for y in y0..y1 {
                let row = &src.pixels[y * src_w..(y + 1) * src_w];
                for ox in 0..w {
                    let x0 = x_bounds[ox];
                    let x1 = x_bounds[ox + 1];
                    let (mut sa, mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32, 0u32);
                    for &p in &row[x0..x1] {
                        let pa = p >> 24;
                        let rb_a = (p & 0x00FF_00FF) * pa;
                        sa += pa;
                        sr += rb_a >> 16;
                        sg += ((p >> 8) & 0xFF) * pa;
                        sb += rb_a & 0xFFFF;
                    }
                    strip_a[ox] += sa;
                    strip_r[ox] += sr;
                    strip_g[ox] += sg;
                    strip_b[ox] += sb;
                }
            }
            let n_lo = bh * q as u64;
            let half_lo = n_lo >> 1;
            let recip_lo = ceil_recip(n_lo);
            let n_hi = bh * (q as u64 + 1);
            let half_hi = n_hi >> 1;
            let recip_hi = if uniform_bw { recip_lo } else { ceil_recip(n_hi) };
            for ox in 0..w {
                let a = strip_a[ox] as u64;
                if a == 0 {
                    out_row[ox] = 0;
                    continue;
                }
                let (half_n, recip_n) = if uniform_bw || x_bounds[ox + 1] - x_bounds[ox] == q {
                    (half_lo, recip_lo)
                } else {
                    (half_hi, recip_hi)
                };
                let ca = (((a + half_n) * recip_n) >> RECIP_SHIFT) as u32;
                let half_a = a >> 1;
                let recip_a = if a <= MAX_RECIP_DENOM { ceil_recip(a) } else { 0 };
                let (cr, cg, cb) = if recip_a != 0 {
                    (
                        (((strip_r[ox] as u64 + half_a) * recip_a) >> RECIP_SHIFT) as u32,
                        (((strip_g[ox] as u64 + half_a) * recip_a) >> RECIP_SHIFT) as u32,
                        (((strip_b[ox] as u64 + half_a) * recip_a) >> RECIP_SHIFT) as u32,
                    )
                } else {
                    (
                        ((strip_r[ox] as u64 + half_a) / a) as u32,
                        ((strip_g[ox] as u64 + half_a) / a) as u32,
                        ((strip_b[ox] as u64 + half_a) / a) as u32,
                    )
                };
                out_row[ox] = (ca << 24) | (cr << 16) | (cg << 8) | cb;
            }
        }
        Image { width: w, height: h, pixels: out }
    }

    /// Verbatim previous `decode()` that parsed headers twice (`dimensions()` + `decode_into()`).
    pub fn decode_double_header(bytes: &[u8], limits: &Limits) -> Result<Image, Error> {
        if bytes.len() > limits.max_input_bytes {
            return Err(Error::InputTooLarge);
        }
        let (_, width, height) = dimensions(bytes)?;
        let mut pixels = vec![0u32; width * height];
        decode_into(bytes, limits, &mut pixels)?;
        Ok(Image { width, height, pixels })
    }

    /// Verbatim previous `rotate_into` (PR #1804: scalar 4x4 inside 32x32 tiles + `.rev()`).
    pub fn rotate_into_prev(
        src: &[u32],
        (w, h): (usize, usize),
        turns: u8,
        dst: &mut [u32],
    ) -> (usize, usize) {
        const ROTATE_TILE: usize = 32;
        let turns = turns % 4;
        let (ow, oh) = if turns % 2 == 1 { (h, w) } else { (w, h) };
        let n = w * h;
        if n == 0 {
            return (ow, oh);
        }
        let src = &src[..n];
        let dst = &mut dst[..n];
        match turns {
            0 => dst.copy_from_slice(src),
            2 => {
                for (d, &s) in dst.iter_mut().zip(src.iter().rev()) {
                    *d = s;
                }
            }
            1 => {
                let w4 = w & !3;
                let h4 = h & !3;
                let mut ty = 0;
                while ty < h4 {
                    let ty_end = (ty + ROTATE_TILE).min(h4);
                    let mut tx = 0;
                    while tx < w4 {
                        let tx_end = (tx + ROTATE_TILE).min(w4);
                        let tile_w = tx_end - tx;
                        let dst_band = &mut dst[tx * h..tx_end * h];
                        let mut y = ty;
                        while y < ty_end {
                            let dst_x = h - y - 4;
                            let r0_strip = &src[y * w + tx..y * w + tx_end];
                            let r1_strip = &src[(y + 1) * w + tx..(y + 1) * w + tx_end];
                            let r2_strip = &src[(y + 2) * w + tx..(y + 2) * w + tx_end];
                            let r3_strip = &src[(y + 3) * w + tx..(y + 3) * w + tx_end];
                            let mut x_off = 0;
                            while x_off < tile_w {
                                let r0 = &r0_strip[x_off..x_off + 4];
                                let r1 = &r1_strip[x_off..x_off + 4];
                                let r2 = &r2_strip[x_off..x_off + 4];
                                let r3 = &r3_strip[x_off..x_off + 4];
                                let d0 = x_off * h + dst_x;
                                dst_band[d0..d0 + 4].copy_from_slice(&[r3[0], r2[0], r1[0], r0[0]]);
                                dst_band[d0 + h..d0 + h + 4]
                                    .copy_from_slice(&[r3[1], r2[1], r1[1], r0[1]]);
                                dst_band[d0 + 2 * h..d0 + 2 * h + 4]
                                    .copy_from_slice(&[r3[2], r2[2], r1[2], r0[2]]);
                                dst_band[d0 + 3 * h..d0 + 3 * h + 4]
                                    .copy_from_slice(&[r3[3], r2[3], r1[3], r0[3]]);
                                x_off += 4;
                            }
                            y += 4;
                        }
                        tx = tx_end;
                    }
                    ty = ty_end;
                }
                for y in 0..h {
                    let nx = h - 1 - y;
                    for x in w4..w {
                        dst[x * h + nx] = src[y * w + x];
                    }
                }
                for y in h4..h {
                    let nx = h - 1 - y;
                    for (x, &px) in src[y * w..y * w + w4].iter().enumerate() {
                        dst[x * h + nx] = px;
                    }
                }
            }
            _ => {
                let w4 = w & !3;
                let h4 = h & !3;
                let mut ty = 0;
                while ty < h4 {
                    let ty_end = (ty + ROTATE_TILE).min(h4);
                    let mut tx = 0;
                    while tx < w4 {
                        let tx_end = (tx + ROTATE_TILE).min(w4);
                        let tile_w = tx_end - tx;
                        let dst_row_base = w - tx_end;
                        let dst_band = &mut dst[dst_row_base * h..(w - tx) * h];
                        let mut y = ty;
                        while y < ty_end {
                            let r0_strip = &src[y * w + tx..y * w + tx_end];
                            let r1_strip = &src[(y + 1) * w + tx..(y + 1) * w + tx_end];
                            let r2_strip = &src[(y + 2) * w + tx..(y + 2) * w + tx_end];
                            let r3_strip = &src[(y + 3) * w + tx..(y + 3) * w + tx_end];
                            let mut x_off = 0;
                            while x_off < tile_w {
                                let r0 = &r0_strip[x_off..x_off + 4];
                                let r1 = &r1_strip[x_off..x_off + 4];
                                let r2 = &r2_strip[x_off..x_off + 4];
                                let r3 = &r3_strip[x_off..x_off + 4];
                                let d0 = (tile_w - x_off - 4) * h + y;
                                dst_band[d0..d0 + 4].copy_from_slice(&[r0[3], r1[3], r2[3], r3[3]]);
                                dst_band[d0 + h..d0 + h + 4]
                                    .copy_from_slice(&[r0[2], r1[2], r2[2], r3[2]]);
                                dst_band[d0 + 2 * h..d0 + 2 * h + 4]
                                    .copy_from_slice(&[r0[1], r1[1], r2[1], r3[1]]);
                                dst_band[d0 + 3 * h..d0 + 3 * h + 4]
                                    .copy_from_slice(&[r0[0], r1[0], r2[0], r3[0]]);
                                x_off += 4;
                            }
                            y += 4;
                        }
                        tx = tx_end;
                    }
                    ty = ty_end;
                }
                for y in 0..h {
                    for x in w4..w {
                        dst[(w - 1 - x) * h + y] = src[y * w + x];
                    }
                }
                for y in h4..h {
                    for (x, &px) in src[y * w..y * w + w4].iter().enumerate() {
                        dst[(w - 1 - x) * h + y] = px;
                    }
                }
            }
        }
        (ow, oh)
    }

    /// Verbatim previous `view_into` (PR #1804: stack X-LUT gather).
    pub fn view_into_prev(
        src: &[u32],
        (w, h): (usize, usize),
        pct: u32,
        pan: (usize, usize),
        out: &mut [u32],
        (aw, ah): (usize, usize),
    ) -> (usize, usize) {
        let (sw, sh) = scaled((w, h), pct);
        let (ow, oh) = (sw.min(aw), sh.min(ah));
        if ow == 0 || oh == 0 {
            return (ow, oh);
        }
        let out = &mut out[..ow * oh];
        let max_x = w - 1;
        let max_y = h - 1;
        let mut x_lut = [0u16; 2048];
        let mut x0 = 0;
        while x0 < ow {
            let strip_w = (ow - x0).min(2048);
            let lut = &mut x_lut[..strip_w];
            let mut active_w = strip_w;
            for (i, slot) in lut.iter_mut().enumerate() {
                let sx = ((pan.0 + x0 + i) * w / sw).min(max_x);
                *slot = sx as u16;
                if sx == max_x && active_w == strip_w {
                    active_w = i;
                }
            }
            let active_lut = &lut[..active_w];
            let mut prev_sy = usize::MAX;
            for oy in 0..oh {
                let sy = ((pan.1 + oy) * h / sh).min(max_y);
                if oy > 0 && sy == prev_sy {
                    let (head, tail) = out.split_at_mut(oy * ow + x0);
                    let prev_start = (oy - 1) * ow + x0;
                    tail[..strip_w].copy_from_slice(&head[prev_start..prev_start + strip_w]);
                    continue;
                }
                prev_sy = sy;
                let row = &src[sy * w..sy * w + w];
                let dst_strip = &mut out[oy * ow + x0..oy * ow + x0 + strip_w];
                let (dst_active, dst_tail) = dst_strip.split_at_mut(active_w);
                let mut d_chunks = dst_active.chunks_exact_mut(4);
                let mut l_chunks = active_lut.chunks_exact(4);
                for (dc, lc) in (&mut d_chunks).zip(&mut l_chunks) {
                    dc[0] = row[(lc[0] as usize).min(max_x)];
                    dc[1] = row[(lc[1] as usize).min(max_x)];
                    dc[2] = row[(lc[2] as usize).min(max_x)];
                    dc[3] = row[(lc[3] as usize).min(max_x)];
                }
                for (d, &sx) in d_chunks.into_remainder().iter_mut().zip(l_chunks.remainder()) {
                    *d = row[(sx as usize).min(max_x)];
                }
                if !dst_tail.is_empty() {
                    dst_tail.fill(row[max_x]);
                }
            }
            x0 += strip_w;
        }
        (ow, oh)
    }

    /// Verbatim previous GIF LZW decoder (PR #1794: 3 separate arrays + 4 KiB stack + blitter).
    pub fn decode_gif_prev_lzw(b: &[u8]) -> Vec<u32> {
        let w = u16::from_le_bytes([b[6], b[7]]) as usize;
        let h = u16::from_le_bytes([b[8], b[9]]) as usize;
        let flags = b[10];
        let mut at = 13usize;
        let mut colours = [0u32; 256];
        if flags & 0x80 != 0 {
            let n = 2usize << (flags & 7);
            for (i, c) in colours.iter_mut().enumerate().take(n) {
                let p = at + 3 * i;
                *c = 0xFF00_0000 | (b[p] as u32) << 16 | (b[p + 1] as u32) << 8 | b[p + 2] as u32;
            }
            at += 3 * n;
        }
        // Skip extensions until first 0x2C image descriptor.
        while b[at] != 0x2C {
            if b[at] == 0x21 {
                at += 2;
                loop {
                    let n = b[at] as usize;
                    at += 1 + n;
                    if n == 0 {
                        break;
                    }
                }
            }
        }
        let f = b[at + 9];
        at += 10;
        if f & 0x80 != 0 {
            let n = 2usize << (f & 7);
            for (i, c) in colours.iter_mut().enumerate().take(n) {
                let p = at + 3 * i;
                *c = 0xFF00_0000 | (b[p] as u32) << 16 | (b[p + 1] as u32) << 8 | b[p + 2] as u32;
            }
            at += 3 * n;
        }
        let mut canvas = vec![0u32; w * h];
        let limit = w * h;
        let min = b[at] as u32;
        const MAX: usize = 4096;
        let mut prefix = [0u16; MAX];
        let mut suffix = [0u8; MAX];
        let mut first = [0u8; MAX];
        let mut stack = [0u8; MAX];
        let clear = 1u32 << min;
        let end = clear + 1;
        for i in 0..clear as usize {
            suffix[i] = i as u8;
            first[i] = i as u8;
        }
        let mut size = min + 1;
        let mut mask = (1u64 << size) - 1;
        let mut next = end + 1;
        let mut old: Option<u32> = None;
        let (mut acc, mut bits) = (0u64, 0u32);
        let mut out = 0usize;
        let mut pos = at + 1;
        let mut left = 0usize;
        loop {
            if bits < size {
                if left >= 8 && pos + 8 <= b.len() {
                    let k = ((63 - bits) >> 3) as usize;
                    let byte_mask = (1u64 << (k * 8)) - 1;
                    let chunk = u64::from_le_bytes([
                        b[pos],
                        b[pos + 1],
                        b[pos + 2],
                        b[pos + 3],
                        b[pos + 4],
                        b[pos + 5],
                        b[pos + 6],
                        b[pos + 7],
                    ]) & byte_mask;
                    acc |= chunk << bits;
                    pos += k;
                    left -= k;
                    bits += (k as u32) * 8;
                } else {
                    while bits < size {
                        if left == 0 {
                            left = match b.get(pos) {
                                Some(&n) => n as usize,
                                None => return canvas,
                            };
                            pos += 1;
                            if left == 0 {
                                return canvas;
                            }
                        }
                        acc |= (b[pos] as u64) << bits;
                        pos += 1;
                        left -= 1;
                        bits += 8;
                    }
                }
            }
            let code = (acc & mask) as u32;
            acc >>= size;
            bits -= size;
            if code == clear {
                size = min + 1;
                mask = (1u64 << size) - 1;
                next = end + 1;
                old = None;
                continue;
            }
            if code == end {
                return canvas;
            }
            let Some(prev) = old else {
                canvas[out] = colours[code as usize];
                out += 1;
                old = Some(code);
                continue;
            };
            let head = if code < clear {
                if out < limit {
                    canvas[out] = colours[code as usize];
                }
                out += 1;
                code as u8
            } else {
                let (mut c, mut sp) = (code, MAX);
                if code >= next {
                    sp -= 1;
                    stack[sp] = first[(prev as usize) & 0xFFF];
                    c = prev;
                }
                while c > end {
                    let ci = (c as usize) & 0xFFF;
                    sp -= 1;
                    stack[sp] = suffix[ci];
                    c = prefix[ci] as u32;
                }
                sp -= 1;
                stack[sp] = c as u8;
                let run = &stack[sp..MAX];
                let take = run.len().min(limit.saturating_sub(out));
                for (d, &idx) in canvas[out..out + take].iter_mut().zip(&run[..take]) {
                    *d = colours[idx as usize];
                }
                out += run.len();
                c as u8
            };
            if (next as usize) < MAX {
                let ni = (next as usize) & 0xFFF;
                prefix[ni] = prev as u16;
                suffix[ni] = head;
                first[ni] = first[(prev as usize) & 0xFFF];
                next += 1;
                if next == 1 << size && size < 12 {
                    size += 1;
                    mask = (1u64 << size) - 1;
                }
            }
            old = Some(code);
            if out >= limit {
                return canvas;
            }
        }
    }
}

// ===========================================================================
// 1. Mathematical & Exhaustive 0-LSB Bit-Exact Parity Tests
// ===========================================================================

#[test]
fn exhaustive_f32_and_f64_biased_reciprocal_exactness() {
    // Prove 0-LSB exactness for NEON `f32` biased reciprocal `(1 + 2^-22) / a`
    // across EVERY `a in 1..=4080` (full 4x4 box domain) and EVERY quotient boundary.
    let bias_f32 = f32::from_bits(0x3F80_0002);
    for a in 1u32..=4080 {
        let inv = bias_f32 / (a as f32);
        let max_num = 255 * a + (a / 2);
        for q in 0u32..=255 {
            let base = q * a;
            for rem in [0u32, 1, a / 2, a - 1] {
                let num = base + rem;
                if num > max_num {
                    continue;
                }
                let want = num / a;
                let got = ((num as f32) * inv) as u32;
                assert_eq!(
                    got, want,
                    "f32 recip mismatch: a={a}, num={num}, q={q}, rem={rem}"
                );
            }
        }
    }

    // Prove 0-LSB exactness for `f64` biased reciprocal `(1 + 2^-40) / a`
    // across representative and extreme values up to `MAX_ALPHA_U32_BOX * 255 = 16_711_680`.
    let bias_f64 = f64::from_bits(0x3FF0_0000_0000_1000);
    let test_as: Vec<u64> = (1..=4096)
        .chain(65_530..=65_540)
        .chain(1_048_570..=1_048_580)
        .chain(16_711_660..=16_711_680)
        .collect();
    for a in test_as {
        let inv = bias_f64 / (a as f64);
        let max_num = 255 * a + (a / 2);
        for q in [0u64, 1, 2, 127, 128, 254, 255] {
            let base = q * a;
            for rem in [0u64, 1, a / 2, a - 1] {
                let num = base + rem;
                if num > max_num {
                    continue;
                }
                let want = (num / a) as u32;
                let got = ((num as f64) * inv) as u32;
                assert_eq!(got, want, "f64 recip mismatch: a={a}, num={num}");
            }
        }
    }
}

#[test]
fn fit_within_zero_lsb_parity_all_paths() {
    let cases: &[(usize, usize, usize, usize)] = &[
        (4, 4, 1, 1),         // exact 4x4 (tail < 8)
        (8, 8, 2, 2),         // exact 4x4 (tail < 8)
        (28, 12, 7, 3),       // exact 4x4 (non-multiple of 4 & 8)
        (32, 16, 8, 4),       // exact 4x4 (exact NEON chunk)
        (68, 24, 17, 6),      // exact 4x4 (NEON + scalar tail)
        (2, 2, 1, 1),         // exact 2x2 (tail < 8)
        (14, 10, 7, 5),       // exact 2x2 (odd output width)
        (16, 8, 8, 4),        // exact 2x2 (exact NEON chunk)
        (38, 18, 19, 9),      // exact 2x2 (NEON + scalar tail)
        (120, 90, 80, 60),    // exact 1.5x (3:2 SIMD opaque & alpha)
        (6, 6, 4, 4),         // exact 1.5x tiny (< 8 tail only)
        (12, 9, 8, 6),        // exact 1.5x (exact 1 NEON chunk)
        (18, 15, 12, 10),     // exact 1.5x (NEON + scalar tail)
        (42, 30, 28, 20),     // exact 1.5x (multiple NEON + tail)
        (192, 108, 128, 72),  // 16:9 1.5x
        (137, 89, 91, 59),    // prime ratio in (1, 2)
        (120, 90, 40, 30),    // exact 3x3 (uniform non-pow2 -> finalize_alpha_uniform_u32)
        (125, 95, 25, 19),    // exact 5x5 (uniform non-pow2)
        (257, 193, 64, 48),   // non-uniform ~4x
        (311, 223, 1, 1),     // u64 strip fallback (n > 65536)
        (260, 4, 1, 2),       // bw > 256 carry guard
    ];

    for (idx, &(sw, sh, mw, mh)) in cases.iter().enumerate() {
        let seed = 0xCAFE_BABE_1234_5678u64 ^ ((idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for (kind, img) in [
            ("opaque", make_opaque_image(sw, sh, seed)),
            ("alpha", make_alpha_image(sw, sh, seed ^ 1)),
            ("mixed", make_mixed_image(sw, sh, seed ^ 2)),
            (
                "transparent",
                Image { width: sw, height: sh, pixels: vec![0x0012_3456; sw * sh] },
            ),
        ] {
            let expected = before_baseline::fit_within_u64_ref(&img, mw, mh);
            let actual = img.fit_within(mw, mh).unwrap();
            assert_eq!(
                actual, expected,
                "0-LSB mismatch for {kind} {sw}x{sh} -> {mw}x{mh}"
            );
        }
    }
}

#[test]
fn decode_single_pass_matches_decode_into_all_fixtures() {
    for name in [
        "gradient.png",
        "interlaced.png",
        "alpha.png",
        "palette.png",
        "gray.png",
        "gray16.png",
        "gradient_q95.jpg",
        "gradient_420.jpg",
        "gradient_progressive.jpg",
        "cmyk.jpg",
        "gray.jpg",
        "gradient_lossless.webp",
        "gradient_lossy.webp",
        "alpha.webp",
        "anim.webp",
        "still.gif",
        "interlaced.gif",
        "noise.gif",
        "anim.gif",
    ] {
        let bytes = fixture(name);
        let a = decode(&bytes, &Limits::PHOTO).unwrap();
        let b = before_baseline::decode_double_header(&bytes, &Limits::PHOTO).unwrap();
        assert_eq!(a, b, "single-pass decode mismatch on {name}");
    }
}

#[test]
fn rotate_and_view_zero_lsb_parity_all_fast_paths() {
    // Rotate: exercise all turns & SIMD + remainder paths.
    for &(w, h) in &[(1, 1), (3, 5), (15, 17), (32, 32), (33, 65), (128, 96)] {
        let img = make_alpha_image(w, h, (w as u64) * 31 + h as u64);
        for turns in 0u8..8 {
            let mut got = vec![0xDEAD_BEEFu32; w * h + 5];
            let mut want = vec![0xDEAD_BEEFu32; w * h + 5];
            let gd = rotate_into(&img.pixels, (w, h), turns, &mut got);
            let wd = before_baseline::rotate_into_prev(&img.pixels, (w, h), turns, &mut want);
            assert_eq!(gd, wd);
            assert_eq!(got, want, "rotate mismatch {w}x{h} turns={turns}");
        }
    }

    // View: exercise 25%, 50%, 75%, 100%, 150%, 200%, 400% streaming SIMD + odd alignments + unclamped pans.
    for &(w, h) in &[(16, 12), (48, 36), (120, 64), (256, 33)] {
        let img = make_alpha_image(w, h, (w as u64) * 17 + h as u64);
        for &pct in &[25u32, 50, 75, 100, 125, 150, 200, 300, 400] {
            let (sw, sh) = scaled((w, h), pct);
            for &(aw, ah) in &[(1, 1), (13, 7), (47, 29), (144, 48), (300, 50)] {
                for pan in [
                    (0, 0),
                    (1, 0),
                    (2, 1),
                    (3, 2),
                    (5, 3),
                    clamp_pan((sw as isize / 2, sh as isize / 2), (sw, sh), (aw, ah)),
                    (sw + 7, sh + 3),
                ] {
                    let (ow, oh) = (sw.min(aw), sh.min(ah));
                    let mut got = vec![0x1122_3344u32; ow * oh + 7];
                    let mut want = vec![0x1122_3344u32; ow * oh + 7];
                    let gd = view_into(&img.pixels, (w, h), pct, pan, &mut got, (aw, ah));
                    let wd =
                        before_baseline::view_into_prev(&img.pixels, (w, h), pct, pan, &mut want, (aw, ah));
                    assert_eq!(gd, wd);
                    assert_eq!(
                        got, want,
                        "view_into mismatch {w}x{h} pct={pct} area={aw}x{ah} pan={pan:?}"
                    );
                }
            }
        }
    }
}

// ===========================================================================
// 2. Security, Decompression Bomb & Malformed Input Tests
// ===========================================================================

/// Builds a minimal valid-header GIF with custom logical screen and frame dimensions.
fn craft_gif_bomb(screen_w: u16, screen_h: u16, frame_w: u16, frame_h: u16) -> Vec<u8> {
    let mut g = Vec::new();
    g.extend_from_slice(b"GIF89a");
    g.extend_from_slice(&screen_w.to_le_bytes());
    g.extend_from_slice(&screen_h.to_le_bytes());
    g.push(0x80); // Global color table flag, 2 entries
    g.push(0); // bg
    g.push(0); // aspect
    g.extend_from_slice(&[0, 0, 0, 255, 255, 255]); // 2-entry GCT
    // Image descriptor (0x2C)
    g.push(0x2C);
    g.extend_from_slice(&0u16.to_le_bytes()); // left
    g.extend_from_slice(&0u16.to_le_bytes()); // top
    g.extend_from_slice(&frame_w.to_le_bytes());
    g.extend_from_slice(&frame_h.to_le_bytes());
    g.push(0); // flags (non-interlaced, no LCT)
    g.push(2); // LZW min code size
    g.push(2); // sub-block length
    g.extend_from_slice(&[0x44, 0x01]); // valid tiny LZW stream (clear + 0 + end)
    g.push(0); // block terminator
    g.push(0x3B); // trailer
    g
}

#[test]
fn security_gif_frame_decompression_bomb_rejected() {
    // 1x1 logical screen hiding a 65535x65535 frame descriptor!
    let bomb = craft_gif_bomb(1, 1, u16::MAX, u16::MAX);
    assert_eq!(decode(&bomb, &Limits::SURFACE), Err(Error::TooLarge));
    assert_eq!(decode(&bomb, &Limits::PHOTO), Err(Error::TooLarge));
    assert!(Animation::open(&bomb, &Limits::PHOTO).is_err());

    // Oversized logical screen (65535x65535) rejected before allocation.
    let screen_bomb = craft_gif_bomb(u16::MAX, u16::MAX, 1, 1);
    assert_eq!(decode(&screen_bomb, &Limits::PHOTO), Err(Error::TooLarge));

    // Legitimate 1x1 GIF with 0x0 empty frame is still accepted without panic.
    let empty_frame = craft_gif_bomb(1, 1, 0, 0);
    let img = decode(&empty_frame, &Limits::SURFACE).unwrap();
    assert_eq!((img.width, img.height, img.pixels.len()), (1, 1, 1));
}

#[test]
fn security_png_and_limits_and_fit_within_overflow_guards() {
    // Crafted PNG header claiming 65535x65535 (IHDR only, zero pixel data).
    let mut png_bomb = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    png_bomb.extend_from_slice(&13u32.to_be_bytes());
    png_bomb.extend_from_slice(b"IHDR");
    png_bomb.extend_from_slice(&65535u32.to_be_bytes());
    png_bomb.extend_from_slice(&65535u32.to_be_bytes());
    png_bomb.extend_from_slice(&[8, 2, 0, 0, 0]);
    png_bomb.extend_from_slice(&[0u8; 4]); // dummy crc
    assert!(decode(&png_bomb, &Limits::PHOTO).is_err());

    // Input size limit checked first.
    let tiny = Limits { max_input_bytes: 10, ..Limits::PHOTO };
    assert_eq!(decode(&fixture("gradient.png"), &tiny), Err(Error::InputTooLarge));

    // fit_within overflow & malformed buffer guards (never panic).
    let img = make_opaque_image(100, 50, 42);
    assert_eq!(img.clone().fit_within(0, 10), Err(Error::TooLarge));
    assert_eq!(img.clone().fit_within(10, 0), Err(Error::TooLarge));
    // Extreme max_height = usize::MAX must NOT overflow `width * max_height`!
    let fitted = img.clone().fit_within(50, usize::MAX).unwrap();
    assert_eq!((fitted.width, fitted.height), (50, 25));
    let fitted2 = img.fit_within(usize::MAX, 25).unwrap();
    assert_eq!((fitted2.width, fitted2.height), (50, 25));
    // Truncated pixels vec rejected cleanly instead of panicking.
    let bad = Image { width: 100, height: 100, pixels: vec![0; 10] };
    assert_eq!(bad.fit_within(50, 50), Err(Error::TooLarge));

    // Zero-dimension images must be rejected cleanly (no div-by-zero in fit_within).
    let zero_w = Image { width: 0, height: 100, pixels: vec![] };
    assert_eq!(zero_w.fit_within(10, 10), Err(Error::TooLarge));
    let zero_h = Image { width: 100, height: 0, pixels: vec![] };
    assert_eq!(zero_h.fit_within(10, 10), Err(Error::TooLarge));

    // Overflowing pixel() coordinates never panic.
    let huge = Image { width: usize::MAX, height: usize::MAX, pixels: vec![] };
    assert_eq!(huge.pixel(0, 2), None);

    // view module zero-dim, extreme pan, and huge-dim overflow guards never panic.
    let mut out1 = [0u32; 4];
    assert_eq!(view_into(&[], (0, 0), 100, (0, 0), &mut out1, (4, 4)), (0, 0));
    assert_eq!(view_into(&[], (0, 10), 100, (0, 0), &mut out1, (4, 4)), (0, 0));
    assert_eq!(view_into(&[], (10, 0), 100, (0, 0), &mut out1, (4, 4)), (0, 0));
    assert_eq!(
        view_into(&[0xAABB_CCDD], (1, 1), 100, (usize::MAX, usize::MAX), &mut out1, (1, 1)),
        (1, 1)
    );
    assert_eq!(out1[0], 0xAABB_CCDD);
    assert_eq!(
        view_into(&[0x1122_3344], (1, 1), 400, (usize::MAX, usize::MAX), &mut out1, (4, 1)),
        (4, 1)
    );
    assert_eq!(out1, [0x1122_3344; 4]);
    let _ = clamp_pan((0, 0), (usize::MAX, usize::MAX), (0, 0));
    let _ = sex_image::view::fit_percent((1, 1), (usize::MAX, usize::MAX));
    let _ = scaled((usize::MAX, usize::MAX), 200);
    assert_eq!(rotate_into(&[], (usize::MAX, 2), 1, &mut []), (0, 0));
}

#[test]
fn security_malformed_gif_lzw_never_panics() {
    let base = craft_gif_bomb(4, 4, 4, 4);
    // Invalid min code size 0 and 12.
    for bad_min in [0u8, 12, 255] {
        let mut g = base.clone();
        let lzw_pos = g.len() - 5;
        g[lzw_pos] = bad_min;
        assert_eq!(decode(&g, &Limits::SURFACE), Err(Error::Gif));
    }
    // Truncated at every byte offset.
    for cut in 0..base.len() {
        let _ = decode(&base[..cut], &Limits::SURFACE);
    }
    // Corrupted LZW code > next inside sub-block.
    let mut g = base;
    let data_pos = g.len() - 3;
    g[data_pos] = 0xFF;
    g[data_pos + 1] = 0xFF;
    let _ = decode(&g, &Limits::SURFACE);
}

// ===========================================================================
// 3. Paired `--release` BEFORE -> AFTER Benchmarks (`black_box`)
// ===========================================================================

fn measure_us<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> (f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    (samples[0], samples[samples.len() / 2])
}

fn measure_us_with_setup<S, F: FnMut(S)>(
    warmup: usize,
    iters: usize,
    mut setup: impl FnMut() -> S,
    mut f: F,
) -> (f64, f64) {
    for _ in 0..warmup {
        let s = setup();
        f(s);
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let s = setup();
        let t0 = Instant::now();
        f(s);
        samples.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    (samples[0], samples[samples.len() / 2])
}

#[test]
fn bench_before_vs_after_all_hotpaths() {
    let (warmup, iters) = if cfg!(debug_assertions) { (1, 3) } else { (5, 25) };

    // --- 1. fit_within 2048x1536 -> 512x384 (4x4 opaque & alpha), 2x2 opaque, 1.5x opaque ---
    let opaque_2k = make_opaque_image(2048, 1536, 0xA11C_E001);
    let alpha_2k = make_alpha_image(2048, 1536, 0xA11C_E002);
    let opaque_1200 = make_opaque_image(1200, 900, 0xA11C_E003);

    // 4x4 opaque (apples-to-apples: clone happens in setup outside timer)
    let (bmin, bp50) = measure_us(warmup, iters, || {
        let out = before_baseline::fit_within_prev_strips(black_box(&opaque_2k), 512, 384);
        black_box(out.pixels[0]);
    });
    let (amin, ap50) = measure_us_with_setup(
        warmup,
        iters,
        || opaque_2k.clone(),
        |img| {
            let out = black_box(img).fit_within(512, 384).unwrap();
            black_box(out.pixels[0]);
        },
    );
    eprintln!(
        "[W10 BENCH] fit_within 2048x1536->512x384 OPAQUE (4x4): BEFORE min={bmin:.1}us p50={bp50:.1}us | AFTER min={amin:.1}us p50={ap50:.1}us -> {:.2}x (p50 {:.2}x)",
        bmin / amin,
        bp50 / ap50
    );

    // 4x4 alpha
    let (bmin_a, bp50_a) = measure_us(warmup, iters, || {
        let out = before_baseline::fit_within_prev_strips(black_box(&alpha_2k), 512, 384);
        black_box(out.pixels[0]);
    });
    let (amin_a, ap50_a) = measure_us_with_setup(
        warmup,
        iters,
        || alpha_2k.clone(),
        |img| {
            let out = black_box(img).fit_within(512, 384).unwrap();
            black_box(out.pixels[0]);
        },
    );
    eprintln!(
        "[W10 BENCH] fit_within 2048x1536->512x384 ALPHA  (4x4): BEFORE min={bmin_a:.1}us p50={bp50_a:.1}us | AFTER min={amin_a:.1}us p50={ap50_a:.1}us -> {:.2}x (p50 {:.2}x)",
        bmin_a / amin_a,
        bp50_a / ap50_a
    );

    // 2x2 opaque (2048x1536 -> 1024x768)
    let (bmin_2x, bp50_2x) = measure_us(warmup, iters, || {
        let out = before_baseline::fit_within_prev_strips(black_box(&opaque_2k), 1024, 768);
        black_box(out.pixels[0]);
    });
    let (amin_2x, ap50_2x) = measure_us_with_setup(
        warmup,
        iters,
        || opaque_2k.clone(),
        |img| {
            let out = black_box(img).fit_within(1024, 768).unwrap();
            black_box(out.pixels[0]);
        },
    );
    eprintln!(
        "[W10 BENCH] fit_within 2048x1536->1024x768 OPAQUE (2x2): BEFORE min={bmin_2x:.1}us p50={bp50_2x:.1}us | AFTER min={amin_2x:.1}us p50={ap50_2x:.1}us -> {:.2}x (p50 {:.2}x)",
        bmin_2x / amin_2x,
        bp50_2x / ap50_2x
    );

    // 1.5x opaque (1200x900 -> 800x600)
    let (bmin_15, bp50_15) = measure_us(warmup, iters, || {
        let out = before_baseline::fit_within_prev_strips(black_box(&opaque_1200), 800, 600);
        black_box(out.pixels[0]);
    });
    let (amin_15, ap50_15) = measure_us_with_setup(
        warmup,
        iters,
        || opaque_1200.clone(),
        |img| {
            let out = black_box(img).fit_within(800, 600).unwrap();
            black_box(out.pixels[0]);
        },
    );
    eprintln!(
        "[W10 BENCH] fit_within 1200x900->800x600 OPAQUE (1.5x): BEFORE min={bmin_15:.1}us p50={bp50_15:.1}us | AFTER min={amin_15:.1}us p50={ap50_15:.1}us -> {:.2}x (p50 {:.2}x)",
        bmin_15 / amin_15,
        bp50_15 / ap50_15
    );

    // 1.5x alpha (1200x900 -> 800x600)
    let alpha_1200 = make_alpha_image(1200, 900, 0xA11C_E004);
    let (bmin_15a, bp50_15a) = measure_us(warmup, iters, || {
        let out = before_baseline::fit_within_prev_strips(black_box(&alpha_1200), 800, 600);
        black_box(out.pixels[0]);
    });
    let (amin_15a, ap50_15a) = measure_us_with_setup(
        warmup,
        iters,
        || alpha_1200.clone(),
        |img| {
            let out = black_box(img).fit_within(800, 600).unwrap();
            black_box(out.pixels[0]);
        },
    );
    eprintln!(
        "[W14 BENCH] fit_within 1200x900->800x600 ALPHA  (1.5x): BEFORE min={bmin_15a:.1}us p50={bp50_15a:.1}us | AFTER min={amin_15a:.1}us p50={ap50_15a:.1}us -> {:.2}x (p50 {:.2}x)",
        bmin_15a / amin_15a,
        bp50_15a / ap50_15a
    );

    // --- 2. Single-pass decode() vs double-header decode() ---
    for name in ["gradient.png", "gradient_q95.jpg", "gradient_lossless.webp"] {
        let bytes = fixture(name);
        let reps = if cfg!(debug_assertions) { 5 } else { 200 };
        let (_, bp50_d) = measure_us(warmup, iters, || {
            for _ in 0..reps {
                let img = before_baseline::decode_double_header(black_box(&bytes), &Limits::PHOTO)
                    .unwrap();
                black_box(img.pixels[0]);
            }
        });
        let (_, ap50_d) = measure_us(warmup, iters, || {
            for _ in 0..reps {
                let img = decode(black_box(&bytes), &Limits::PHOTO).unwrap();
                black_box(img.pixels[0]);
            }
        });
        eprintln!(
            "[W10 BENCH] decode({name}) {reps}x: BEFORE p50={bp50_d:.1}us | AFTER p50={ap50_d:.1}us -> {:.2}x",
            bp50_d / ap50_d
        );
    }

    // --- 3. GIF LZW direct-to-canvas vs prev stack+blitter ---
    let noise_gif = fixture("noise.gif");
    let gif_reps = if cfg!(debug_assertions) { 5 } else { 200 };
    let (_, bp50_gif) = measure_us(warmup, iters, || {
        for _ in 0..gif_reps {
            let px = before_baseline::decode_gif_prev_lzw(black_box(&noise_gif));
            black_box(px[0]);
        }
    });
    let (_, ap50_gif) = measure_us(warmup, iters, || {
        for _ in 0..gif_reps {
            let img = decode(black_box(&noise_gif), &Limits::PHOTO).unwrap();
            black_box(img.pixels[0]);
        }
    });
    eprintln!(
        "[W10 BENCH] GIF noise.gif {gif_reps}x: BEFORE(prev LZW) p50={bp50_gif:.1}us | AFTER(direct LZW) p50={ap50_gif:.1}us -> {:.2}x",
        bp50_gif / ap50_gif
    );

    // --- 4. rotate_into 2048x1536 (90°, 180°, 270°) ---
    let mut dst_b = vec![0u32; 2048 * 1536];
    let mut dst_a = vec![0u32; 2048 * 1536];
    for (label, turns) in [("90deg", 1u8), ("180deg", 2u8), ("270deg", 3u8)] {
        let (_, bp50_r) = measure_us(warmup, iters, || {
            let d = before_baseline::rotate_into_prev(
                black_box(&opaque_2k.pixels),
                (2048, 1536),
                turns,
                black_box(&mut dst_b),
            );
            black_box(d);
            black_box(dst_b[0]);
        });
        let (_, ap50_r) = measure_us(warmup, iters, || {
            let d = rotate_into(
                black_box(&opaque_2k.pixels),
                (2048, 1536),
                turns,
                black_box(&mut dst_a),
            );
            black_box(d);
            black_box(dst_a[0]);
        });
        assert_eq!(dst_a, dst_b);
        eprintln!(
            "[W10 BENCH] rotate_into 2048x1536 {label}: BEFORE p50={bp50_r:.1}us | AFTER p50={ap50_r:.1}us -> {:.2}x",
            bp50_r / ap50_r
        );
    }

    // --- 5. view_into 4K->1080p (25%, 50%, 75%, 150%, 200%, 400%) ---
    let src_4k = make_opaque_image(3840, 2160, 0xFACE_B00C);
    let mut v_b = vec![0u32; 1920 * 1080];
    let mut v_a = vec![0u32; 1920 * 1080];
    for (pct, raw_pan) in [
        (25u32, (0isize, 0isize)),
        (50, (0, 0)),
        (75, (417, 233)),
        (150, (1337, 777)),
        (200, (1500, 900)),
        (400, (2000, 1200)),
    ] {
        let pan = clamp_pan(raw_pan, scaled((3840, 2160), pct), (1920, 1080));
        let (_, bp50_v) = measure_us(warmup, iters, || {
            let d = before_baseline::view_into_prev(
                black_box(&src_4k.pixels),
                (3840, 2160),
                pct,
                pan,
                black_box(&mut v_b),
                (1920, 1080),
            );
            black_box(d);
            black_box(v_b[0]);
        });
        let (_, ap50_v) = measure_us(warmup, iters, || {
            let d = view_into(
                black_box(&src_4k.pixels),
                (3840, 2160),
                pct,
                pan,
                black_box(&mut v_a),
                (1920, 1080),
            );
            black_box(d);
            black_box(v_a[0]);
        });
        assert_eq!(v_a, v_b);
        eprintln!(
            "[W10 BENCH] view_into 4K->1080p pct={pct}%: BEFORE p50={bp50_v:.1}us | AFTER p50={ap50_v:.1}us -> {:.2}x",
            bp50_v / ap50_v
        );
    }
    let _ = bmin;
}
