// SPDX-License-Identifier: GPL-3.0-only
//! PNG, JPEG, WebP and GIF decoding for confined SexOS programs.
//!
//! This crate wraps the pure Rust `zune-png` and `zune-jpeg` decoders
//! (MIT/Apache-2.0/Zlib) and `image-webp` (MIT/Apache-2.0, vendored no_std),
//! and has its own GIF decoder, with `no_std` + `alloc` and no SIMD, so it runs in
//! a SexOS program on the scalar soft-float target. Decoding is meant to
//! happen inside the program that asked for the picture, never in Display or
//! a server: a hostile file can at worst fault the program that opened it.
//!
//! Every decode is bounded by [`Limits`] before the pixel buffer is
//! allocated, and that allocation is fallible, so an oversized or lying
//! header returns an error instead of exhausting the program's heap.
//!
//! Pixels come out as unpremultiplied `0xAARRGGBB`, the same layout as
//! `sex_graphics::png` and `sex_graphics::qoi`.
//!
//! Animated GIF and WebP play through [`Animation`], which draws one frame at a
//! time onto a single canvas.

#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]

extern crate alloc;
#[cfg(test)]
extern crate std;

use alloc::vec::Vec;
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;

mod gif;
mod simd;
pub mod view;

/// Largest side any header may announce (the JPEG maximum).
const HEADER_MAX: usize = u16::MAX as usize;

/// The picture formats this crate recognises.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Format {
    Png,
    Jpeg,
    Webp,
    Gif,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// The bytes are neither PNG nor JPEG.
    UnknownFormat,
    /// The file is larger than `Limits::max_input_bytes`.
    InputTooLarge,
    /// The header announces a picture larger than the limits allow.
    TooLarge,
    /// The pixel buffer could not be allocated.
    OutOfMemory,
    /// The PNG decoder refused the file.
    Png,
    /// The JPEG decoder refused the file.
    Jpeg,
    /// The WebP decoder refused the file.
    Webp,
    /// The GIF decoder refused the file.
    Gif,
    /// The decoder produced a colour layout this crate does not convert.
    Unsupported,
}

/// Upper bounds checked before any pixel memory is reserved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    pub max_width: usize,
    pub max_height: usize,
    /// Width times height; bounds memory independently of the aspect ratio.
    pub max_pixels: usize,
    pub max_input_bytes: usize,
}

impl Limits {
    /// Enough for a 12 megapixel photo (48 MiB of pixels).
    pub const PHOTO: Limits = Limits {
        max_width: 8192,
        max_height: 8192,
        max_pixels: 12_000_000,
        max_input_bytes: 32 << 20,
    };

    /// A program's 800x600 pixel surface.
    pub const SURFACE: Limits = Limits {
        max_width: 800,
        max_height: 600,
        max_pixels: 800 * 600,
        max_input_bytes: 8 << 20,
    };

    pub(crate) fn admit(&self, width: usize, height: usize) -> Result<usize, Error> {
        if width == 0 || height == 0 {
            return Err(Error::TooLarge);
        }
        if width > self.max_width || height > self.max_height {
            return Err(Error::TooLarge);
        }
        let pixels = width.checked_mul(height).ok_or(Error::TooLarge)?;
        if pixels > self.max_pixels {
            return Err(Error::TooLarge);
        }
        Ok(pixels)
    }
}

/// A decoded picture: `pixels.len() == width * height`, rows top to bottom.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u32>,
}

impl Image {
    /// The pixel at (`x`, `y`), or `None` outside the picture.
    pub fn pixel(&self, x: usize, y: usize) -> Option<u32> {
        if x < self.width && y < self.height {
            let idx = y.checked_mul(self.width)?.checked_add(x)?;
            self.pixels.get(idx).copied()
        } else {
            None
        }
    }

    /// Shrinks the picture to fit inside `max_width` x `max_height`, keeping
    /// its aspect ratio, by averaging each source box (alpha weighted). A
    /// picture that already fits is returned unchanged.
    pub fn fit_within(self, max_width: usize, max_height: usize) -> Result<Image, Error> {
        if max_width == 0 || max_height == 0 || self.width == 0 || self.height == 0 {
            return Err(Error::TooLarge);
        }
        let src_pixels = self.width.checked_mul(self.height).ok_or(Error::TooLarge)?;
        if self.pixels.len() < src_pixels {
            return Err(Error::TooLarge);
        }
        if self.width <= max_width && self.height <= max_height {
            return Ok(self);
        }
        // Scale by the tighter of the two ratios, rounding to at least 1.
        // Use `u128` so extreme `max_width`/`max_height` values can never overflow.
        let (w, h) = if (self.width as u128) * (max_height as u128)
            >= (self.height as u128) * (max_width as u128)
        {
            let nh = ((self.height as u128) * (max_width as u128) / (self.width as u128)) as usize;
            (max_width, nh.max(1))
        } else {
            let nw = ((self.width as u128) * (max_height as u128) / (self.height as u128)) as usize;
            (nw.max(1), max_height)
        };
        let out_count = w.checked_mul(h).ok_or(Error::TooLarge)?;
        let mut out = reserve_pixels(out_count)?;
        let src_w = self.width;
        let src_h = self.height;

        let q = src_w / w;
        let uniform_bw = src_w % w == 0;
        let bh_q = src_h / h;
        let uniform_bh = src_h % h == 0;

        // Zero-scratch fused fast path for exact 4x4 downscales.
        if uniform_bw && q == 4 && uniform_bh && bh_q == 4 {
            let mut saw_alpha = false;
            for oy in 0..h {
                let y0 = oy * 4;
                let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                let r1 = &self.pixels[(y0 + 1) * src_w..(y0 + 2) * src_w];
                let r2 = &self.pixels[(y0 + 2) * src_w..(y0 + 3) * src_w];
                let r3 = &self.pixels[(y0 + 3) * src_w..(y0 + 4) * src_w];
                let out_row = &mut out[oy * w..(oy + 1) * w];
                let try_opaque = !saw_alpha
                    || (simd::row_is_opaque(r0)
                        && simd::row_is_opaque(r1)
                        && simd::row_is_opaque(r2)
                        && simd::row_is_opaque(r3));
                if try_opaque {
                    if simd::downsample_opaque_4x4(r0, r1, r2, r3, out_row) {
                        continue;
                    }
                    saw_alpha = true;
                }
                simd::downsample_alpha_4x4(r0, r1, r2, r3, out_row);
            }
            return Ok(Image { width: w, height: h, pixels: out });
        }

        // Zero-scratch fused fast path for exact 2x2 downscales.
        if uniform_bw && q == 2 && uniform_bh && bh_q == 2 {
            let mut saw_alpha = false;
            for oy in 0..h {
                let y0 = oy * 2;
                let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                let r1 = &self.pixels[(y0 + 1) * src_w..(y0 + 2) * src_w];
                let out_row = &mut out[oy * w..(oy + 1) * w];
                let try_opaque = !saw_alpha
                    || (simd::row_is_opaque(r0) && simd::row_is_opaque(r1));
                if try_opaque {
                    if simd::downsample_opaque_2x2(r0, r1, out_row) {
                        continue;
                    }
                    saw_alpha = true;
                }
                simd::downsample_alpha_2x2(r0, r1, out_row);
            }
            return Ok(Image { width: w, height: h, pixels: out });
        }

        // Zero-scratch fused fast path for exact 3:2 downscales (e.g. 1200x900->800x600,
        // 1920x1080->1280x720, 3840x2160->2560x1440).
        let is_3_to_2_w = src_w.checked_mul(2) == w.checked_mul(3);
        if is_3_to_2_w && src_h.checked_mul(2) == h.checked_mul(3) {
            let mut saw_alpha = false;
            let mut oy = 0usize;
            let mut sy = 0usize;
            while oy < h {
                // Even output row `oy = 2k`: `y0 = 3k, y1 = 3k + 1` (`bh == 1`).
                let r0 = &self.pixels[sy * src_w..(sy + 1) * src_w];
                let out_row0 = &mut out[oy * w..(oy + 1) * w];
                let try_op0 = !saw_alpha || simd::row_is_opaque(r0);
                if try_op0 {
                    if !simd::downsample_opaque_3_to_2_h1(r0, out_row0) {
                        saw_alpha = true;
                        simd::downsample_alpha_3_to_2_h1(r0, out_row0);
                    }
                } else {
                    simd::downsample_alpha_3_to_2_h1(r0, out_row0);
                }

                // Odd output row `oy + 1 = 2k + 1`: `y0 = 3k + 1, y1 = 3k + 3` (`bh == 2`).
                let r1 = &self.pixels[(sy + 1) * src_w..(sy + 2) * src_w];
                let r2 = &self.pixels[(sy + 2) * src_w..(sy + 3) * src_w];
                let out_row1 = &mut out[(oy + 1) * w..(oy + 2) * w];
                let try_op1 = !saw_alpha
                    || (simd::row_is_opaque(r1) && simd::row_is_opaque(r2));
                if try_op1 {
                    if !simd::downsample_opaque_3_to_2_h2(r1, r2, out_row1) {
                        saw_alpha = true;
                        simd::downsample_alpha_3_to_2_h2(r1, r2, out_row1);
                    }
                } else {
                    simd::downsample_alpha_3_to_2_h2(r1, r2, out_row1);
                }
                oy += 2;
                sy += 3;
            }
            return Ok(Image { width: w, height: h, pixels: out });
        }

        // Precompute horizontal span boundaries once (`w <= src_w`, so every span
        // `[x_bounds[ox]..x_bounds[ox + 1])` has width `q` or `q + 1`, with `q >= 1`).
        let mut x_bounds = Vec::new();
        x_bounds.try_reserve_exact(w + 1).map_err(|_| Error::OutOfMemory)?;
        for ox in 0..=w {
            x_bounds.push(((ox as u128) * (src_w as u128) / (w as u128)) as usize);
        }

        let max_bw = if uniform_bw { q } else { q + 1 };
        let max_bh = (src_h + h - 1) / h;
        let max_box_n = (max_bw as u64).saturating_mul(max_bh as u64);

        // Extreme downscales (> 16M pixels per output box) use `u64` strips so
        // accumulators can never overflow.
        if max_box_n > MAX_OPAQUE_U32_BOX {
            fit_within_u64_strips(&self.pixels, src_w, src_h, w, h, &x_bounds, &mut out)?;
            return Ok(Image { width: w, height: h, pixels: out });
        }

        // Lazily allocated so fused opaque/alpha strips perform zero scratch allocs.
        let mut strip_r: Vec<u32> = Vec::new();
        let mut strip_g: Vec<u32> = Vec::new();
        let mut strip_b: Vec<u32> = Vec::new();
        let mut strip_a: Vec<u32> = Vec::new();
        let mut strip64_a: Vec<u64> = Vec::new();
        let mut strip64_r: Vec<u64> = Vec::new();
        let mut strip64_g: Vec<u64> = Vec::new();
        let mut strip64_b: Vec<u64> = Vec::new();
        let mut saw_alpha = false;

        for oy in 0..h {
            let y0 = ((oy as u128) * (src_h as u128) / (h as u128)) as usize;
            let y1 = ((((oy + 1) as u128) * (src_h as u128) / (h as u128)) as usize).max(y0 + 1);
            let bh = (y1 - y0) as u64;
            let out_row = &mut out[oy * w..(oy + 1) * w];

            let mut try_opaque = true;
            if saw_alpha {
                // Once alpha has been seen, early-exit row scan skips wasted
                // opaque accumulation on transparent/alpha strips (~2 ns exit).
                for y in y0..y1 {
                    let row = &self.pixels[y * src_w..(y + 1) * src_w];
                    if !simd::row_is_opaque(row) {
                        try_opaque = false;
                        break;
                    }
                }
            }

            if try_opaque {
                if uniform_bw && q == 4 && bh == 4 {
                    let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                    let r1 = &self.pixels[(y0 + 1) * src_w..(y0 + 2) * src_w];
                    let r2 = &self.pixels[(y0 + 2) * src_w..(y0 + 3) * src_w];
                    let r3 = &self.pixels[(y0 + 3) * src_w..(y0 + 4) * src_w];
                    if simd::downsample_opaque_4x4(r0, r1, r2, r3, out_row) {
                        continue;
                    }
                    saw_alpha = true;
                } else if uniform_bw && q == 2 && bh == 2 {
                    let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                    let r1 = &self.pixels[(y0 + 1) * src_w..(y0 + 2) * src_w];
                    if simd::downsample_opaque_2x2(r0, r1, out_row) {
                        continue;
                    }
                    saw_alpha = true;
                } else if is_3_to_2_w && bh == 1 {
                    let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                    if simd::downsample_opaque_3_to_2_h1(r0, out_row) {
                        continue;
                    }
                    saw_alpha = true;
                } else if is_3_to_2_w && bh == 2 {
                    let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                    let r1 = &self.pixels[(y0 + 1) * src_w..(y0 + 2) * src_w];
                    if simd::downsample_opaque_3_to_2_h2(r0, r1, out_row) {
                        continue;
                    }
                    saw_alpha = true;
                } else if max_bw == 2 && bh == 1 {
                    let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                    if downsample_opaque_bw2_h1(r0, &x_bounds, out_row) {
                        continue;
                    }
                    saw_alpha = true;
                } else if max_bw == 2 && bh == 2 {
                    let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                    let r1 = &self.pixels[(y0 + 1) * src_w..(y0 + 2) * src_w];
                    if downsample_opaque_bw2_h2(r0, r1, &x_bounds, out_row) {
                        continue;
                    }
                    saw_alpha = true;
                } else {
                    if strip_r.is_empty() {
                        strip_r = reserve_pixels(w)?;
                        strip_g = reserve_pixels(w)?;
                        strip_b = reserve_pixels(w)?;
                    } else {
                        strip_r.fill(0);
                        strip_g.fill(0);
                        strip_b.fill(0);
                    }
                    let mut all_opaque = true;
                    for y in y0..y1 {
                        let row = &self.pixels[y * src_w..(y + 1) * src_w];
                        let row_ok = if uniform_bw && q == 4 {
                            simd::accum_opaque_row_x4(row, &mut strip_r, &mut strip_g, &mut strip_b)
                        } else if uniform_bw && q == 2 {
                            simd::accum_opaque_row_x2(row, &mut strip_r, &mut strip_g, &mut strip_b)
                        } else {
                            accum_opaque_row_spans(
                                row,
                                &x_bounds,
                                max_bw,
                                &mut strip_r,
                                &mut strip_g,
                                &mut strip_b,
                            )
                        };
                        if !row_ok {
                            all_opaque = false;
                            break;
                        }
                    }
                    if all_opaque {
                        finalize_opaque_row(
                            out_row,
                            &strip_r,
                            &strip_g,
                            &strip_b,
                            &x_bounds,
                            bh,
                            q as u64,
                            uniform_bw,
                        );
                        continue;
                    }
                    saw_alpha = true;
                }
            }

            // Alpha-weighted strip path.
            if uniform_bw && q == 4 && bh == 4 {
                let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                let r1 = &self.pixels[(y0 + 1) * src_w..(y0 + 2) * src_w];
                let r2 = &self.pixels[(y0 + 2) * src_w..(y0 + 3) * src_w];
                let r3 = &self.pixels[(y0 + 3) * src_w..(y0 + 4) * src_w];
                simd::downsample_alpha_4x4(r0, r1, r2, r3, out_row);
            } else if uniform_bw && q == 2 && bh == 2 {
                let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                let r1 = &self.pixels[(y0 + 1) * src_w..(y0 + 2) * src_w];
                simd::downsample_alpha_2x2(r0, r1, out_row);
            } else if is_3_to_2_w && bh == 1 {
                let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                simd::downsample_alpha_3_to_2_h1(r0, out_row);
            } else if is_3_to_2_w && bh == 2 {
                let r0 = &self.pixels[y0 * src_w..(y0 + 1) * src_w];
                let r1 = &self.pixels[(y0 + 1) * src_w..(y0 + 2) * src_w];
                simd::downsample_alpha_3_to_2_h2(r0, r1, out_row);
            } else if max_box_n <= MAX_ALPHA_U32_BOX {
                if strip_r.is_empty() {
                    strip_r = reserve_pixels(w)?;
                    strip_g = reserve_pixels(w)?;
                    strip_b = reserve_pixels(w)?;
                } else {
                    strip_r.fill(0);
                    strip_g.fill(0);
                    strip_b.fill(0);
                }
                if strip_a.is_empty() {
                    strip_a = reserve_pixels(w)?;
                } else {
                    strip_a.fill(0);
                }
                for y in y0..y1 {
                    let row = &self.pixels[y * src_w..(y + 1) * src_w];
                    if uniform_bw && q == 4 {
                        simd::accum_alpha_row_x4(
                            row,
                            &mut strip_a,
                            &mut strip_r,
                            &mut strip_g,
                            &mut strip_b,
                        );
                    } else if uniform_bw && q == 2 {
                        simd::accum_alpha_row_x2(
                            row,
                            &mut strip_a,
                            &mut strip_r,
                            &mut strip_g,
                            &mut strip_b,
                        );
                    } else {
                        accum_alpha_row_spans(
                            row,
                            &x_bounds,
                            max_bw,
                            &mut strip_a,
                            &mut strip_r,
                            &mut strip_g,
                            &mut strip_b,
                        );
                    }
                }
                finalize_alpha_row_u32(
                    out_row,
                    &strip_a,
                    &strip_r,
                    &strip_g,
                    &strip_b,
                    &x_bounds,
                    bh,
                    q as u64,
                    uniform_bw,
                );
            } else {
                if strip64_a.is_empty() {
                    strip64_a = reserve_u64s(w)?;
                    strip64_r = reserve_u64s(w)?;
                    strip64_g = reserve_u64s(w)?;
                    strip64_b = reserve_u64s(w)?;
                } else {
                    strip64_a.fill(0);
                    strip64_r.fill(0);
                    strip64_g.fill(0);
                    strip64_b.fill(0);
                }
                accum_alpha_strip_u64(
                    &self.pixels,
                    src_w,
                    y0,
                    y1,
                    &x_bounds,
                    &mut strip64_a,
                    &mut strip64_r,
                    &mut strip64_g,
                    &mut strip64_b,
                );
                finalize_alpha_row_u64(
                    out_row,
                    &strip64_a,
                    &strip64_r,
                    &strip64_g,
                    &strip64_b,
                    &x_bounds,
                    bh,
                );
            }
        }
        Ok(Image { width: w, height: h, pixels: out })
    }
}

/// Shift for ceiling-reciprocal fixed-point division: `ceil(2^52 / d)`.
/// Bit-exact for `((num * recip) >> 52) == num / d` whenever `1 <= d <= 2^22`
/// and `0 <= num <= 255 * d + d / 2`.
const RECIP_SHIFT: u32 = 52;
const MAX_RECIP_DENOM: u64 = 1 << 22;
/// Max pixels per box where opaque `u32` sums (`<= 255 * n`) cannot overflow.
const MAX_OPAQUE_U32_BOX: u64 = 16_000_000;
/// Max pixels per box where alpha-weighted `u32` sums (`<= 65025 * n`) cannot overflow.
const MAX_ALPHA_U32_BOX: u64 = 65_536;

#[inline(always)]
fn ceil_recip(d: u64) -> u64 {
    ((1u64 << RECIP_SHIFT) + d - 1) / d
}

fn reserve_u64s(count: usize) -> Result<Vec<u64>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| Error::OutOfMemory)?;
    v.resize(count, 0);
    Ok(v)
}

/// Fused branchless SWAR opaque downscale for `max_bw == 2, bh == 1`
/// (1- or 2-pixel horizontal spans on a single row, e.g. 1200->800, 1920->1280).
/// Uses the exact identity `(a + b + 1) >> 1 == (a | b) - (((a ^ b) & 0xFEFE_FEFE) >> 1)`
/// which reduces identically to `a` when `b == a` (width-1 spans).
#[inline]
fn downsample_opaque_bw2_h1(row: &[u32], x_bounds: &[usize], out_row: &mut [u32]) -> bool {
    let mut all_a = 0xFF00_0000u32;
    let mut x0 = x_bounds[0];
    for (out, &x_next) in out_row.iter_mut().zip(&x_bounds[1..]) {
        let p0 = row[x0];
        let p1 = row[x_next - 1];
        x0 = x_next;
        all_a &= p0 & p1;
        *out = (p0 | p1) - (((p0 ^ p1) & 0xFEFE_FEFE) >> 1);
    }
    (all_a >> 24) == 0xFF
}

/// Fused branchless SWAR opaque downscale for `max_bw == 2, bh == 2`
/// (1x2 and 2x2 boxes across two rows, e.g. 1200x900->800x600, 1920x1080->1280x720).
/// When a span has width 1 (`x1 == x0`), `(a + a + b + b + 2) >> 2 == (a + b + 1) >> 1`
/// identically, so both 1x2 and 2x2 boxes share one branchless SWAR kernel.
#[inline]
fn downsample_opaque_bw2_h2(
    r0: &[u32],
    r1: &[u32],
    x_bounds: &[usize],
    out_row: &mut [u32],
) -> bool {
    let mut all_a = 0xFF00_0000u32;
    let mut x0 = x_bounds[0];
    for (out, &x_next) in out_row.iter_mut().zip(&x_bounds[1..]) {
        let x1 = x_next - 1;
        let p00 = r0[x0];
        let p01 = r0[x1];
        let p10 = r1[x0];
        let p11 = r1[x1];
        x0 = x_next;
        all_a &= p00 & p01 & p10 & p11;
        let rb = (p00 & 0x00FF_00FF)
            + (p01 & 0x00FF_00FF)
            + (p10 & 0x00FF_00FF)
            + (p11 & 0x00FF_00FF)
            + 0x0002_0002;
        let g = (p00 & 0x0000_FF00)
            + (p01 & 0x0000_FF00)
            + (p10 & 0x0000_FF00)
            + (p11 & 0x0000_FF00)
            + 0x0000_0200;
        *out = 0xFF00_0000 | ((rb >> 2) & 0x00FF_00FF) | ((g >> 2) & 0x0000_FF00);
    }
    (all_a >> 24) == 0xFF
}

#[inline]
fn accum_opaque_row_spans(
    row: &[u32],
    x_bounds: &[usize],
    max_bw: usize,
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) -> bool {
    let mut all_a = 0xFF00_0000u32;
    let w = strip_r.len();
    if max_bw == 2 {
        // Every span has width 1 or 2 (`1 < src_w / w < 2`, e.g. 1200->800, 1920->1280).
        // Branchless 2nd-pixel mask eliminates inner loop & branch mispredictions.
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
    } else if max_bw <= 256 {
        // Max `256 * 255 = 65280 <= 65535`: B never carries into R inside `rb`.
        for ox in 0..w {
            let x0 = x_bounds[ox];
            let x1 = x_bounds[ox + 1];
            let (mut rb, mut g) = (0u32, 0u32);
            for &p in &row[x0..x1] {
                all_a &= p;
                rb += p & 0x00FF_00FF;
                g += (p >> 8) & 0xFF;
            }
            strip_r[ox] += rb >> 16;
            strip_g[ox] += g;
            strip_b[ox] += rb & 0xFFFF;
        }
    } else {
        for ox in 0..w {
            let x0 = x_bounds[ox];
            let x1 = x_bounds[ox + 1];
            let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
            for &p in &row[x0..x1] {
                all_a &= p;
                r += (p >> 16) & 0xFF;
                g += (p >> 8) & 0xFF;
                b += p & 0xFF;
            }
            strip_r[ox] += r;
            strip_g[ox] += g;
            strip_b[ox] += b;
        }
    }
    (all_a >> 24) == 0xFF
}

#[inline]
fn accum_alpha_row_spans(
    row: &[u32],
    x_bounds: &[usize],
    max_bw: usize,
    strip_a: &mut [u32],
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) {
    let w = strip_a.len();
    if max_bw == 2 {
        for ox in 0..w {
            let x0 = x_bounds[ox];
            let x1 = x_bounds[ox + 1];
            let p0 = row[x0];
            let a0 = p0 >> 24;
            let rb0 = (p0 & 0x00FF_00FF) * a0;
            let p1 = row[x1 - 1];
            let mask = ((x1 - x0 - 1) as u32).wrapping_neg();
            let a1 = (p1 >> 24) & mask;
            let rb1 = (p1 & 0x00FF_00FF) * a1;
            strip_a[ox] += a0 + a1;
            strip_r[ox] += (rb0 >> 16) + (rb1 >> 16);
            strip_g[ox] += ((p0 >> 8) & 0xFF) * a0 + ((p1 >> 8) & 0xFF) * a1;
            strip_b[ox] += (rb0 & 0xFFFF) + (rb1 & 0xFFFF);
        }
        return;
    }
    for ox in 0..w {
        let x0 = x_bounds[ox];
        let x1 = x_bounds[ox + 1];
        let (mut sa, mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32, 0u32);
        for &p in &row[x0..x1] {
            let pa = p >> 24;
            // `255 * 255 = 65025 <= 65535`, so R*A and B*A never collide.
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn finalize_opaque_row(
    out_row: &mut [u32],
    strip_r: &[u32],
    strip_g: &[u32],
    strip_b: &[u32],
    x_bounds: &[usize],
    bh: u64,
    q: u64,
    uniform_bw: bool,
) {
    let w = out_row.len();
    if uniform_bw {
        let n = bh * q;
        if n.is_power_of_two() {
            let shift = n.trailing_zeros();
            let half = (n >> 1) as u32;
            for ox in 0..w {
                let cr = (strip_r[ox] + half) >> shift;
                let cg = (strip_g[ox] + half) >> shift;
                let cb = (strip_b[ox] + half) >> shift;
                out_row[ox] = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
            }
        } else if n <= MAX_RECIP_DENOM {
            let half = n >> 1;
            let recip = ceil_recip(n);
            for ox in 0..w {
                let cr = (((strip_r[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
                let cg = (((strip_g[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
                let cb = (((strip_b[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
                out_row[ox] = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
            }
        } else {
            let half = n >> 1;
            for ox in 0..w {
                let cr = ((strip_r[ox] as u64 + half) / n) as u32;
                let cg = ((strip_g[ox] as u64 + half) / n) as u32;
                let cb = ((strip_b[ox] as u64 + half) / n) as u32;
                out_row[ox] = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
            }
        }
        return;
    }

    let n_lo = bh * q;
    let n_hi = bh * (q + 1);
    if n_hi <= MAX_RECIP_DENOM {
        let half_lo = n_lo >> 1;
        let recip_lo = ceil_recip(n_lo);
        let half_hi = n_hi >> 1;
        let recip_hi = ceil_recip(n_hi);
        let q_usize = q as usize;
        for ox in 0..w {
            let (half, recip) = if x_bounds[ox + 1] - x_bounds[ox] == q_usize {
                (half_lo, recip_lo)
            } else {
                (half_hi, recip_hi)
            };
            let cr = (((strip_r[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
            let cg = (((strip_g[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
            let cb = (((strip_b[ox] as u64 + half) * recip) >> RECIP_SHIFT) as u32;
            out_row[ox] = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
        }
    } else {
        for ox in 0..w {
            let n = bh * (x_bounds[ox + 1] - x_bounds[ox]) as u64;
            let half = n >> 1;
            let cr = ((strip_r[ox] as u64 + half) / n) as u32;
            let cg = ((strip_g[ox] as u64 + half) / n) as u32;
            let cb = ((strip_b[ox] as u64 + half) / n) as u32;
            out_row[ox] = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finalize_alpha_row_u32(
    out_row: &mut [u32],
    strip_a: &[u32],
    strip_r: &[u32],
    strip_g: &[u32],
    strip_b: &[u32],
    x_bounds: &[usize],
    bh: u64,
    q: u64,
    uniform_bw: bool,
) {
    let n_lo = bh * q;
    if uniform_bw && simd::finalize_alpha_uniform_u32(out_row, strip_a, strip_r, strip_g, strip_b, n_lo) {
        return;
    }

    let w = out_row.len();
    let half_lo = n_lo >> 1;
    let recip_lo = ceil_recip(n_lo);
    let a_full_lo = 255 * n_lo;
    let recip_full_lo = if a_full_lo <= MAX_RECIP_DENOM { ceil_recip(a_full_lo) } else { 0 };

    let n_hi = bh * (q + 1);
    let half_hi = n_hi >> 1;
    let recip_hi = if uniform_bw { recip_lo } else { ceil_recip(n_hi) };
    let a_full_hi = 255 * n_hi;
    let recip_full_hi = if !uniform_bw && a_full_hi <= MAX_RECIP_DENOM {
        ceil_recip(a_full_hi)
    } else {
        0
    };
    let q_usize = q as usize;
    let mut last_a = 0u64;
    let mut last_recip = 0u64;

    for ox in 0..w {
        let a = strip_a[ox] as u64;
        if a == 0 {
            out_row[ox] = 0;
            continue;
        }
        let (half_n, recip_n, a_full, recip_full) = if uniform_bw || x_bounds[ox + 1] - x_bounds[ox] == q_usize {
            (half_lo, recip_lo, a_full_lo, recip_full_lo)
        } else {
            (half_hi, recip_hi, a_full_hi, recip_full_hi)
        };
        let ca = (((a + half_n) * recip_n) >> RECIP_SHIFT) as u32;
        let half_a = a >> 1;
        let (cr, cg, cb) = if a == a_full && recip_full != 0 {
            (
                (((strip_r[ox] as u64 + half_a) * recip_full) >> RECIP_SHIFT) as u32,
                (((strip_g[ox] as u64 + half_a) * recip_full) >> RECIP_SHIFT) as u32,
                (((strip_b[ox] as u64 + half_a) * recip_full) >> RECIP_SHIFT) as u32,
            )
        } else if a <= MAX_RECIP_DENOM {
            let recip_a = if a == last_a {
                last_recip
            } else {
                let r = ceil_recip(a);
                last_a = a;
                last_recip = r;
                r
            };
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

#[allow(clippy::too_many_arguments)]
fn accum_alpha_strip_u64(
    pixels: &[u32],
    src_w: usize,
    y0: usize,
    y1: usize,
    x_bounds: &[usize],
    strip_a: &mut [u64],
    strip_r: &mut [u64],
    strip_g: &mut [u64],
    strip_b: &mut [u64],
) {
    let w = strip_a.len();
    for y in y0..y1 {
        let row = &pixels[y * src_w..(y + 1) * src_w];
        for ox in 0..w {
            let x0 = x_bounds[ox];
            let x1 = x_bounds[ox + 1];
            let (mut sa, mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64, 0u64);
            for &p in &row[x0..x1] {
                let pa = (p >> 24) as u64;
                sa += pa;
                sr += pa * ((p >> 16) & 0xff) as u64;
                sg += pa * ((p >> 8) & 0xff) as u64;
                sb += pa * (p & 0xff) as u64;
            }
            strip_a[ox] += sa;
            strip_r[ox] += sr;
            strip_g[ox] += sg;
            strip_b[ox] += sb;
        }
    }
}

fn finalize_alpha_row_u64(
    out_row: &mut [u32],
    strip_a: &[u64],
    strip_r: &[u64],
    strip_g: &[u64],
    strip_b: &[u64],
    x_bounds: &[usize],
    bh: u64,
) {
    for ox in 0..out_row.len() {
        let a = strip_a[ox];
        if a == 0 {
            out_row[ox] = 0;
        } else {
            let n = bh * (x_bounds[ox + 1] - x_bounds[ox]) as u64;
            let ca = ((a + n / 2) / n) as u32;
            let cr = ((strip_r[ox] + a / 2) / a) as u32;
            let cg = ((strip_g[ox] + a / 2) / a) as u32;
            let cb = ((strip_b[ox] + a / 2) / a) as u32;
            out_row[ox] = (ca << 24) | (cr << 16) | (cg << 8) | cb;
        }
    }
}

fn fit_within_u64_strips(
    pixels: &[u32],
    src_w: usize,
    src_h: usize,
    w: usize,
    h: usize,
    x_bounds: &[usize],
    out: &mut [u32],
) -> Result<(), Error> {
    let mut strip_a = reserve_u64s(w)?;
    let mut strip_r = reserve_u64s(w)?;
    let mut strip_g = reserve_u64s(w)?;
    let mut strip_b = reserve_u64s(w)?;
    for oy in 0..h {
        let y0 = oy * src_h / h;
        let y1 = ((oy + 1) * src_h / h).max(y0 + 1);
        strip_a.fill(0);
        strip_r.fill(0);
        strip_g.fill(0);
        strip_b.fill(0);
        accum_alpha_strip_u64(
            pixels,
            src_w,
            y0,
            y1,
            x_bounds,
            &mut strip_a,
            &mut strip_r,
            &mut strip_g,
            &mut strip_b,
        );
        finalize_alpha_row_u64(
            &mut out[oy * w..(oy + 1) * w],
            &strip_a,
            &strip_r,
            &strip_g,
            &strip_b,
            x_bounds,
            (y1 - y0) as u64,
        );
    }
    Ok(())
}

/// Recognises a file by its leading signature bytes.
pub fn sniff(bytes: &[u8]) -> Option<Format> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
        Some(Format::Png)
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some(Format::Jpeg)
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some(Format::Webp)
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some(Format::Gif)
    } else {
        None
    }
}

/// Reads only the header: the format and the picture's width and height.
pub fn dimensions(bytes: &[u8]) -> Result<(Format, usize, usize), Error> {
    match sniff(bytes).ok_or(Error::UnknownFormat)? {
        Format::Png => {
            let mut decoder = zune_png::PngDecoder::new_with_options(ZCursor::new(bytes), png_options());
            decoder.decode_headers().map_err(|_| Error::Png)?;
            let (w, h) = decoder.dimensions().ok_or(Error::Png)?;
            Ok((Format::Png, w, h))
        }
        Format::Jpeg => {
            let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), jpeg_options());
            decoder.decode_headers().map_err(|_| Error::Jpeg)?;
            let info = decoder.info().ok_or(Error::Jpeg)?;
            Ok((Format::Jpeg, info.width as usize, info.height as usize))
        }
        Format::Webp => {
            let decoder = webp_decoder(bytes)?;
            let (w, h) = decoder.dimensions();
            Ok((Format::Webp, w as usize, h as usize))
        }
        Format::Gif => {
            let (w, h) = gif::dimensions(bytes)?;
            Ok((Format::Gif, w, h))
        }
    }
}

/// Decodes a PNG, JPEG, WebP or GIF file, chosen by its signature, into a new
/// buffer. For an animation this is its first frame.
pub fn decode(bytes: &[u8], limits: &Limits) -> Result<Image, Error> {
    if bytes.len() > limits.max_input_bytes {
        return Err(Error::InputTooLarge);
    }
    match sniff(bytes).ok_or(Error::UnknownFormat)? {
        Format::Png => decode_png(bytes, limits),
        Format::Jpeg => decode_jpeg(bytes, limits),
        Format::Webp => decode_webp(bytes, limits),
        Format::Gif => decode_gif(bytes, limits),
    }
}

#[inline(never)]
fn decode_png(bytes: &[u8], limits: &Limits) -> Result<Image, Error> {
    let mut decoder = zune_png::PngDecoder::new_with_options(ZCursor::new(bytes), png_options());
    decoder.decode_headers().map_err(|_| Error::Png)?;
    let (width, height) = decoder.dimensions().ok_or(Error::Png)?;
    let count = limits.admit(width, height)?;
    let colorspace = decoder.colorspace().ok_or(Error::Png)?;
    let size = decoder.output_buffer_size().ok_or(Error::Png)?;
    if size > count.saturating_mul(4) {
        return Err(Error::Unsupported);
    }
    let mut pixels = reserve_pixels(count)?;
    let bytes_out = as_bytes(&mut pixels);
    decoder.decode_into(&mut bytes_out[..size]).map_err(|_| Error::Png)?;
    expand_in_place(bytes_out, count, colorspace)?;
    Ok(Image { width, height, pixels })
}

#[inline(never)]
fn decode_jpeg(bytes: &[u8], limits: &Limits) -> Result<Image, Error> {
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), jpeg_options());
    decoder.decode_headers().map_err(|_| Error::Jpeg)?;
    let info = decoder.info().ok_or(Error::Jpeg)?;
    let (width, height) = (info.width as usize, info.height as usize);
    let count = limits.admit(width, height)?;
    let colorspace = decoder.output_colorspace().ok_or(Error::Jpeg)?;
    let size = decoder.output_buffer_size().ok_or(Error::Jpeg)?;
    if size > count.saturating_mul(4) {
        return Err(Error::Unsupported);
    }
    let mut pixels = reserve_pixels(count)?;
    let bytes_out = as_bytes(&mut pixels);
    decoder.decode_into(&mut bytes_out[..size]).map_err(|_| Error::Jpeg)?;
    expand_in_place(bytes_out, count, colorspace)?;
    Ok(Image { width, height, pixels })
}

#[inline(never)]
fn decode_webp(bytes: &[u8], limits: &Limits) -> Result<Image, Error> {
    let mut decoder = webp_decoder(bytes)?;
    let (w, h) = decoder.dimensions();
    let (width, height) = (w as usize, h as usize);
    let count = limits.admit(width, height)?;
    let size = decoder.output_buffer_size().ok_or(Error::TooLarge)?;
    if size > count.saturating_mul(4) {
        return Err(Error::Unsupported);
    }
    let colorspace = if decoder.has_alpha() { ColorSpace::RGBA } else { ColorSpace::RGB };
    let mut pixels = reserve_pixels(count)?;
    let bytes_out = as_bytes(&mut pixels);
    if decoder.is_animated() {
        decoder.read_frame(&mut bytes_out[..size]).map_err(|_| Error::Webp)?;
    } else {
        decoder.read_image(&mut bytes_out[..size]).map_err(|_| Error::Webp)?;
    }
    expand_in_place(bytes_out, count, colorspace)?;
    Ok(Image { width, height, pixels })
}

#[inline(never)]
fn decode_gif(bytes: &[u8], limits: &Limits) -> Result<Image, Error> {
    let (width, height, pixels) = gif::decode_first(bytes, limits)?;
    Ok(Image { width, height, pixels })
}

/// Decodes into memory the caller already holds, such as a program's pixel
/// surface, and returns the picture's width and height. Rows are packed
/// (`width` pixels each) at the front of `out`; a picture with more pixels
/// than `out` holds is refused as `TooLarge`. The decoders still allocate
/// their own working memory from the heap.
pub fn decode_into(bytes: &[u8], limits: &Limits, out: &mut [u32]) -> Result<(usize, usize), Error> {
    if bytes.len() > limits.max_input_bytes {
        return Err(Error::InputTooLarge);
    }
    match sniff(bytes).ok_or(Error::UnknownFormat)? {
        Format::Png => png_into(bytes, limits, out),
        Format::Jpeg => jpeg_into(bytes, limits, out),
        Format::Webp | Format::Gif => {
            let mut animation = Animation::open(bytes, limits)?;
            let (w, h) = (animation.width, animation.height);
            let count = w * h;
            let canvas = out.get_mut(..count).ok_or(Error::TooLarge)?;
            animation.next_into(canvas)?;
            Ok((w, h))
        }
    }
}

fn webp_decoder<B: AsRef<[u8]>>(bytes: B) -> Result<image_webp::WebPDecoder<image_webp::Cursor<B>>, Error> {
    image_webp::WebPDecoder::new(image_webp::Cursor::new(bytes)).map_err(|_| Error::Webp)
}

enum Frames<B: AsRef<[u8]>> {
    Gif(gif::Gif, B),
    Webp { decoder: image_webp::WebPDecoder<image_webp::Cursor<B>>, alpha: bool, animated: bool, left: u32 },
    Still(B),
}

/// A picture that may move: GIF or WebP frames drawn one at a time onto the
/// caller's canvas, or a still PNG, JPEG, GIF or WebP as one frame. `B` holds
/// the file: borrowed (`&[u8]`) or owned (`Vec<u8>`, `Rc<[u8]>`) by the player.
pub struct Animation<B: AsRef<[u8]>> {
    pub width: usize,
    pub height: usize,
    frames: Frames<B>,
    limits: Limits,
}

impl<B: AsRef<[u8]>> Animation<B> {
    /// Reads the header and, for GIF, finds every frame. Refuses pictures the
    /// limits do not admit before any pixel memory is reserved.
    pub fn open(file: B, limits: &Limits) -> Result<Self, Error> {
        let bytes = file.as_ref();
        if bytes.len() > limits.max_input_bytes {
            return Err(Error::InputTooLarge);
        }
        let (frames, width, height) = match sniff(bytes).ok_or(Error::UnknownFormat)? {
            Format::Gif => {
                let g = gif::Gif::open(bytes, limits)?;
                let (w, h) = (g.width, g.height);
                (Frames::Gif(g, file), w, h)
            }
            Format::Webp => {
                let decoder = webp_decoder(file)?;
                let (w, h) = decoder.dimensions();
                limits.admit(w as usize, h as usize)?;
                let animated = decoder.is_animated();
                let left = if animated { decoder.num_frames() } else { 1 };
                (Frames::Webp { alpha: decoder.has_alpha(), decoder, animated, left }, w as usize, h as usize)
            }
            Format::Png | Format::Jpeg => {
                let (_, w, h) = dimensions(bytes)?;
                limits.admit(w, h)?;
                (Frames::Still(file), w, h)
            }
        };
        Ok(Animation { width, height, frames, limits: *limits })
    }

    /// How many frames one pass shows (1 for a still).
    pub fn frames(&self) -> usize {
        match &self.frames {
            Frames::Still(_) => 1,
            Frames::Gif(g, _) => g.frames(),
            Frames::Webp { decoder, animated, .. } => if *animated { decoder.num_frames() as usize } else { 1 },
        }
    }

    /// Times the animation repeats after the first pass; `None` is forever.
    pub fn loops(&self) -> Option<u32> {
        match &self.frames {
            Frames::Still(_) => Some(0),
            Frames::Gif(g, _) => match g.loops { Some(0) => None, Some(n) => Some(n), None => Some(0) },
            Frames::Webp { decoder, .. } => match decoder.loop_count() {
                image_webp::LoopCount::Forever => None,
                image_webp::LoopCount::Times(n) => Some(u16::from(n) as u32),
            },
        }
    }

    /// Draws the next frame onto `canvas` (exactly width * height pixels; keep
    /// it between calls, as frames draw over the ones before) and returns how
    /// long it shows in milliseconds, 0 for a still. After the last frame the
    /// first follows.
    pub fn next_into(&mut self, canvas: &mut [u32]) -> Result<u32, Error> {
        let count = self.width * self.height;
        if canvas.len() != count {
            return Err(Error::TooLarge);
        }
        match &mut self.frames {
            Frames::Still(bytes) => {
                let (w, h) = decode_into(bytes.as_ref(), &self.limits, canvas)?;
                if (w, h) == (self.width, self.height) { Ok(0) } else { Err(Error::Unsupported) }
            }
            Frames::Gif(g, bytes) => g.next(bytes.as_ref(), canvas),
            Frames::Webp { decoder, alpha, animated, left } => {
                let size = decoder.output_buffer_size().ok_or(Error::TooLarge)?;
                let colorspace = if *alpha { ColorSpace::RGBA } else { ColorSpace::RGB };
                let bytes = as_bytes(canvas);
                if size > bytes.len() {
                    return Err(Error::Unsupported);
                }
                let delay = if *animated {
                    if *left == 0 {
                        decoder.reset_animation();
                        *left = decoder.num_frames();
                    }
                    *left -= 1;
                    decoder.read_frame(&mut bytes[..size]).map_err(|_| Error::Webp)?
                } else {
                    decoder.read_image(&mut bytes[..size]).map_err(|_| Error::Webp)?;
                    0
                };
                expand_in_place(bytes, count, colorspace)?;
                Ok(delay)
            }
        }
    }
}

fn png_options() -> DecoderOptions {
    // zune's own size check reports a generic format error; let any header
    // through and apply `Limits::admit` right after it, before the pixel
    // buffer exists, so callers get `Error::TooLarge`.
    DecoderOptions::default()
        .set_max_width(HEADER_MAX)
        .set_max_height(HEADER_MAX)
        .png_set_strip_to_8bit(true)
        .png_set_confirm_crc(true)
}

fn jpeg_options() -> DecoderOptions {
    // zune's own size check reports a generic format error; let any header
    // through and apply `Limits::admit` right after it, before the pixel
    // buffer exists, so callers get `Error::TooLarge`.
    DecoderOptions::default()
        .set_max_width(HEADER_MAX)
        .set_max_height(HEADER_MAX)
        // JPEG carries no alpha. RGB rather than RGBA also avoids a zune-jpeg
        // 0.5 bug: its CMYK to RGBA path writes 3-byte strides into 4-byte
        // pixels. `expand_in_place` adds the opaque alpha.
        .jpeg_set_out_colorspace(ColorSpace::RGB)
}

/// Decodes a PNG (any colour type and depth, palette, tRNS, Adam7). For an
/// animated PNG this is the first frame.
fn png_into(bytes: &[u8], limits: &Limits, out: &mut [u32]) -> Result<(usize, usize), Error> {
    let mut decoder = zune_png::PngDecoder::new_with_options(ZCursor::new(bytes), png_options());
    decoder.decode_headers().map_err(|_| Error::Png)?;
    let (width, height) = decoder.dimensions().ok_or(Error::Png)?;
    let count = limits.admit(width, height)?;
    let colorspace = decoder.colorspace().ok_or(Error::Png)?;
    let size = decoder.output_buffer_size().ok_or(Error::Png)?;
    let bytes_out = target(out, count, size)?;
    decoder.decode_into(&mut bytes_out[..size]).map_err(|_| Error::Png)?;
    expand_in_place(bytes_out, count, colorspace)?;
    Ok((width, height))
}

/// Decodes a baseline or progressive JPEG (grayscale, YCbCr, CMYK, YCCK).
fn jpeg_into(bytes: &[u8], limits: &Limits, out: &mut [u32]) -> Result<(usize, usize), Error> {
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), jpeg_options());
    decoder.decode_headers().map_err(|_| Error::Jpeg)?;
    let info = decoder.info().ok_or(Error::Jpeg)?;
    let (width, height) = (info.width as usize, info.height as usize);
    let count = limits.admit(width, height)?;
    let colorspace = decoder.output_colorspace().ok_or(Error::Jpeg)?;
    let size = decoder.output_buffer_size().ok_or(Error::Jpeg)?;
    let bytes_out = target(out, count, size)?;
    decoder.decode_into(&mut bytes_out[..size]).map_err(|_| Error::Jpeg)?;
    expand_in_place(bytes_out, count, colorspace)?;
    Ok((width, height))
}

/// The first `count` pixels of `out` as bytes, if they fit and can hold the
/// decoder's `size` bytes of packed samples.
fn target(out: &mut [u32], count: usize, size: usize) -> Result<&mut [u8], Error> {
    let pixels = out.get_mut(..count).ok_or(Error::TooLarge)?;
    let bytes = as_bytes(pixels);
    if size > bytes.len() {
        return Err(Error::Unsupported);
    }
    Ok(bytes)
}

pub(crate) fn reserve_pixels(count: usize) -> Result<Vec<u32>, Error> {
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(count).map_err(|_| Error::OutOfMemory)?;
    pixels.resize(count, 0);
    Ok(pixels)
}

fn as_bytes(pixels: &mut [u32]) -> &mut [u8] {
    let len = core::mem::size_of_val(pixels);
    // SAFETY: u8 has alignment 1 and every byte pattern is a valid u32, so
    // viewing the initialised u32 buffer as bytes for its full length is sound.
    unsafe { core::slice::from_raw_parts_mut(pixels.as_mut_ptr().cast::<u8>(), len) }
}

/// Turns `count` packed samples of `colorspace` at the front of `buf` into
/// native-endian `0xAARRGGBB` words filling the whole buffer. Works from the
/// last pixel back, so a pixel's 4-byte destination never overlaps an
/// earlier pixel's still unread source bytes.
fn expand_in_place(buf: &mut [u8], count: usize, colorspace: ColorSpace) -> Result<(), Error> {
    simd::expand_in_place(buf, count, colorspace)
}
