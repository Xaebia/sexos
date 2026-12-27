// SPDX-License-Identifier: GPL-3.0-only
//! SIMD-accelerated in-place pixel format expansion (`Luma`, `LumaA`, `RGB`,
//! `RGBA` -> native-endian `0xAARRGGBB`) and row-strip downscale accumulation
//! helpers, with fast `u64` SWAR scalar fallbacks.
//!
//! Compile-time gated on `target_feature` (with runtime AVX2/SSSE3 dispatch
//! under `test` / `std`) so `no_std` soft-float targets (`x86_64-sex.json`,
//! `aarch64-sex.json`) emit zero SIMD instructions while hardware-SIMD targets
//! (`x86_64-sex-app.json`, `x86_64-sex-std.json`, host x86_64, host aarch64)
//! accelerate every PNG, JPEG, WebP decode and box downscale.

use zune_core::colorspace::ColorSpace;

use crate::Error;

/// Turns `count` packed samples of `colorspace` at the front of `buf` into
/// native-endian `0xAARRGGBB` words filling the first `count * 4` bytes.
///
/// Works from the last pixel back (or in-place for 4-channel RGBA), so a
/// pixel's 4-byte destination never overlaps an earlier pixel's still-unread
/// source bytes.
pub(crate) fn expand_in_place(
    buf: &mut [u8],
    count: usize,
    colorspace: ColorSpace,
) -> Result<(), Error> {
    if buf.len() < count.saturating_mul(4) {
        return Err(Error::Unsupported);
    }
    match colorspace {
        ColorSpace::Luma => {
            expand_luma_in_place(buf, count);
            Ok(())
        }
        ColorSpace::LumaA => {
            expand_lumaa_in_place(buf, count);
            Ok(())
        }
        ColorSpace::RGB => {
            expand_rgb_in_place(buf, count);
            Ok(())
        }
        ColorSpace::RGBA => {
            expand_rgba_in_place(buf, count);
            Ok(())
        }
        _ => Err(Error::Unsupported),
    }
}

// ---------------------------------------------------------------------------
// Scalar SWAR implementations (also used for tails & soft-float targets)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn expand_luma_scalar(buf: &mut [u8], count: usize) {
    #[cfg(target_endian = "little")]
    {
        let mut i = count;
        while i >= 2 {
            i -= 2;
            let y0 = buf[i] as u64;
            let y1 = buf[i + 1] as u64;
            let p0 = 0xFF00_0000u64 | (y0 * 0x0001_0101);
            let p1 = 0xFF00_0000u64 | (y1 * 0x0001_0101);
            let packed = p0 | (p1 << 32);
            buf[i * 4..i * 4 + 8].copy_from_slice(&packed.to_ne_bytes());
        }
        if i == 1 {
            let y = buf[0] as u32;
            let word = 0xFF00_0000u32 | (y * 0x0001_0101);
            buf[0..4].copy_from_slice(&word.to_ne_bytes());
        }
        return;
    }

    #[cfg(not(target_endian = "little"))]
    for i in (0..count).rev() {
        let y = buf[i];
        let word = u32::from_be_bytes([0xff, y, y, y]);
        buf[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
    }
}

#[inline]
pub(crate) fn expand_lumaa_scalar(buf: &mut [u8], count: usize) {
    #[cfg(target_endian = "little")]
    {
        let mut i = count;
        while i >= 2 {
            i -= 2;
            let s = i * 2;
            let y0 = buf[s] as u64;
            let a0 = buf[s + 1] as u64;
            let y1 = buf[s + 2] as u64;
            let a1 = buf[s + 3] as u64;
            let p0 = (a0 << 24) | (y0 * 0x0001_0101);
            let p1 = (a1 << 24) | (y1 * 0x0001_0101);
            let packed = p0 | (p1 << 32);
            buf[i * 4..i * 4 + 8].copy_from_slice(&packed.to_ne_bytes());
        }
        if i == 1 {
            let y = buf[0] as u32;
            let a = buf[1] as u32;
            let word = (a << 24) | (y * 0x0001_0101);
            buf[0..4].copy_from_slice(&word.to_ne_bytes());
        }
        return;
    }

    #[cfg(not(target_endian = "little"))]
    for i in (0..count).rev() {
        let y = buf[i * 2];
        let a = buf[i * 2 + 1];
        let word = u32::from_be_bytes([a, y, y, y]);
        buf[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
    }
}

#[inline]
pub(crate) fn expand_rgb_scalar(buf: &mut [u8], count: usize) {
    #[cfg(target_endian = "little")]
    {
        let buf = &mut buf[..count * 4];
        let mut s = count * 3;
        let mut d = count * 4;
        while d >= 8 {
            s -= 6;
            d -= 8;
            let src = &buf[s..s + 6];
            let p0 = 0xFF00_0000u64
                | ((src[0] as u64) << 16)
                | ((src[1] as u64) << 8)
                | (src[2] as u64);
            let p1 = 0xFF00_0000u64
                | ((src[3] as u64) << 16)
                | ((src[4] as u64) << 8)
                | (src[5] as u64);
            let packed = p0 | (p1 << 32);
            buf[d..d + 8].copy_from_slice(&packed.to_ne_bytes());
        }
        if d == 4 {
            let word = 0xFF00_0000u32
                | ((buf[0] as u32) << 16)
                | ((buf[1] as u32) << 8)
                | (buf[2] as u32);
            buf[0..4].copy_from_slice(&word.to_ne_bytes());
        }
        return;
    }

    #[cfg(not(target_endian = "little"))]
    for i in (0..count).rev() {
        let base = i * 3;
        let r = buf[base];
        let g = buf[base + 1];
        let b = buf[base + 2];
        let word = u32::from_be_bytes([0xff, r, g, b]);
        buf[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
    }
}

#[inline]
pub(crate) fn expand_rgba_scalar(buf: &mut [u8], count: usize) {
    #[cfg(target_endian = "little")]
    {
        let slice = &mut buf[..count * 4];
        let mut chunks16 = slice.chunks_exact_mut(16);
        for chunk in &mut chunks16 {
            let v0 = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let v1 = u64::from_ne_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]);
            let r0 = (v0 & 0xFF00_FF00_FF00_FF00)
                | ((v0 & 0x0000_00FF_0000_00FF) << 16)
                | ((v0 >> 16) & 0x0000_00FF_0000_00FF);
            let r1 = (v1 & 0xFF00_FF00_FF00_FF00)
                | ((v1 & 0x0000_00FF_0000_00FF) << 16)
                | ((v1 >> 16) & 0x0000_00FF_0000_00FF);
            chunk[0..8].copy_from_slice(&r0.to_ne_bytes());
            chunk[8..16].copy_from_slice(&r1.to_ne_bytes());
        }
        let mut chunks8 = chunks16.into_remainder().chunks_exact_mut(8);
        for chunk in &mut chunks8 {
            let v = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let r = (v & 0xFF00_FF00_FF00_FF00)
                | ((v & 0x0000_00FF_0000_00FF) << 16)
                | ((v >> 16) & 0x0000_00FF_0000_00FF);
            chunk.copy_from_slice(&r.to_ne_bytes());
        }
        let rem = chunks8.into_remainder();
        if rem.len() == 4 {
            let v = u32::from_ne_bytes([rem[0], rem[1], rem[2], rem[3]]);
            let bgra = (v & 0xFF00_FF00) | ((v & 0x0000_00FF) << 16) | ((v >> 16) & 0x0000_00FF);
            rem.copy_from_slice(&bgra.to_ne_bytes());
        }
        return;
    }

    #[cfg(not(target_endian = "little"))]
    for i in 0..count {
        let base = i * 4;
        let r = buf[base];
        let g = buf[base + 1];
        let b = buf[base + 2];
        let a = buf[base + 3];
        let word = u32::from_be_bytes([a, r, g, b]);
        buf[base..base + 4].copy_from_slice(&word.to_ne_bytes());
    }
}

// ---------------------------------------------------------------------------
// Row-strip downscale helpers (opacity scan + 2x/4x row accumulators)
// ---------------------------------------------------------------------------

/// Returns `true` iff every pixel in `row` has alpha == 0xFF.
#[inline]
pub(crate) fn row_is_opaque(row: &[u32]) -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature.
        return unsafe { neon::row_is_opaque(row) };
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature.
        return unsafe { x86::row_is_opaque_sse2(row) };
    }

    #[allow(unreachable_code)]
    row_is_opaque_scalar(row)
}

#[inline]
fn row_is_opaque_scalar(row: &[u32]) -> bool {
    let mut chunks = row.chunks_exact(16);
    for c in &mut chunks {
        let a0 = c[0] & c[1] & c[2] & c[3];
        let a1 = c[4] & c[5] & c[6] & c[7];
        let a2 = c[8] & c[9] & c[10] & c[11];
        let a3 = c[12] & c[13] & c[14] & c[15];
        if ((a0 & a1 & a2 & a3) >> 24) != 0xFF {
            return false;
        }
    }
    let mut all = 0xFF00_0000u32;
    for &p in chunks.remainder() {
        all &= p;
    }
    (all >> 24) == 0xFF
}

/// Accumulates an opaque input row (`row.len() == strip_r.len() * 4`) into
/// `strip_r`, `strip_g`, `strip_b`, returning `true` iff every pixel in `row`
/// had `alpha == 0xFF`.
#[inline]
pub(crate) fn accum_opaque_row_x4(
    row: &[u32],
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) -> bool {
    let w = strip_r.len();
    debug_assert_eq!(row.len(), w * 4);
    debug_assert_eq!(strip_g.len(), w);
    debug_assert_eq!(strip_b.len(), w);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and slice lengths match.
        return unsafe { neon::accum_opaque_row_x4(row, strip_r, strip_g, strip_b) };
    }

    #[allow(unreachable_code)]
    accum_opaque_row_x4_scalar(row, strip_r, strip_g, strip_b)
}

#[inline]
fn accum_opaque_row_x4_scalar(
    row: &[u32],
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) -> bool {
    let mut all_a = 0xFF00_0000u32;
    for (ox, c) in row.chunks_exact(4).enumerate() {
        let (p0, p1, p2, p3) = (c[0], c[1], c[2], c[3]);
        all_a &= p0 & p1 & p2 & p3;
        let rb = (p0 & 0x00FF_00FF)
            + (p1 & 0x00FF_00FF)
            + (p2 & 0x00FF_00FF)
            + (p3 & 0x00FF_00FF);
        let g = ((p0 >> 8) & 0xFF)
            + ((p1 >> 8) & 0xFF)
            + ((p2 >> 8) & 0xFF)
            + ((p3 >> 8) & 0xFF);
        strip_r[ox] += rb >> 16;
        strip_g[ox] += g;
        strip_b[ox] += rb & 0xFFFF;
    }
    (all_a >> 24) == 0xFF
}

/// Accumulates an opaque input row (`row.len() == strip_r.len() * 2`) into
/// `strip_r`, `strip_g`, `strip_b`, returning `true` iff every pixel in `row`
/// had `alpha == 0xFF`.
#[inline]
pub(crate) fn accum_opaque_row_x2(
    row: &[u32],
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) -> bool {
    let w = strip_r.len();
    debug_assert_eq!(row.len(), w * 2);
    debug_assert_eq!(strip_g.len(), w);
    debug_assert_eq!(strip_b.len(), w);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and slice lengths match.
        return unsafe { neon::accum_opaque_row_x2(row, strip_r, strip_g, strip_b) };
    }

    #[allow(unreachable_code)]
    accum_opaque_row_x2_scalar(row, strip_r, strip_g, strip_b)
}

#[inline]
fn accum_opaque_row_x2_scalar(
    row: &[u32],
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) -> bool {
    let mut all_a = 0xFF00_0000u32;
    for (ox, c) in row.chunks_exact(2).enumerate() {
        let (p0, p1) = (c[0], c[1]);
        all_a &= p0 & p1;
        let rb = (p0 & 0x00FF_00FF) + (p1 & 0x00FF_00FF);
        let g = ((p0 >> 8) & 0xFF) + ((p1 >> 8) & 0xFF);
        strip_r[ox] += rb >> 16;
        strip_g[ox] += g;
        strip_b[ox] += rb & 0xFFFF;
    }
    (all_a >> 24) == 0xFF
}

/// Accumulates an alpha-weighted input row (`row.len() == strip_a.len() * 4`)
/// into `strip_a/r/g/b` (caller guarantees `u32` sums cannot overflow).
#[inline]
pub(crate) fn accum_alpha_row_x4(
    row: &[u32],
    strip_a: &mut [u32],
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) {
    let w = strip_a.len();
    debug_assert_eq!(row.len(), w * 4);
    debug_assert_eq!(strip_r.len(), w);
    debug_assert_eq!(strip_g.len(), w);
    debug_assert_eq!(strip_b.len(), w);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and slice lengths match.
        unsafe { neon::accum_alpha_row_x4(row, strip_a, strip_r, strip_g, strip_b) };
        return;
    }

    #[allow(unreachable_code)]
    accum_alpha_row_x4_scalar(row, strip_a, strip_r, strip_g, strip_b);
}

#[inline]
fn accum_alpha_row_x4_scalar(
    row: &[u32],
    strip_a: &mut [u32],
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) {
    for (ox, c) in row.chunks_exact(4).enumerate() {
        let mut sa = 0u32;
        let mut sr = 0u32;
        let mut sg = 0u32;
        let mut sb = 0u32;
        for &p in c {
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

/// Accumulates an alpha-weighted input row (`row.len() == strip_a.len() * 2`)
/// into `strip_a/r/g/b` (caller guarantees `u32` sums cannot overflow).
#[inline]
pub(crate) fn accum_alpha_row_x2(
    row: &[u32],
    strip_a: &mut [u32],
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) {
    let w = strip_a.len();
    debug_assert_eq!(row.len(), w * 2);
    debug_assert_eq!(strip_r.len(), w);
    debug_assert_eq!(strip_g.len(), w);
    debug_assert_eq!(strip_b.len(), w);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and slice lengths match.
        unsafe { neon::accum_alpha_row_x2(row, strip_a, strip_r, strip_g, strip_b) };
        return;
    }

    #[allow(unreachable_code)]
    accum_alpha_row_x2_scalar(row, strip_a, strip_r, strip_g, strip_b);
}

#[inline]
fn accum_alpha_row_x2_scalar(
    row: &[u32],
    strip_a: &mut [u32],
    strip_r: &mut [u32],
    strip_g: &mut [u32],
    strip_b: &mut [u32],
) {
    for (ox, c) in row.chunks_exact(2).enumerate() {
        let p0 = c[0];
        let a0 = p0 >> 24;
        let rb0 = (p0 & 0x00FF_00FF) * a0;
        let p1 = c[1];
        let a1 = p1 >> 24;
        let rb1 = (p1 & 0x00FF_00FF) * a1;
        strip_a[ox] += a0 + a1;
        strip_r[ox] += (rb0 >> 16) + (rb1 >> 16);
        strip_g[ox] += ((p0 >> 8) & 0xFF) * a0 + ((p1 >> 8) & 0xFF) * a1;
        strip_b[ox] += (rb0 & 0xFFFF) + (rb1 & 0xFFFF);
    }
}

// ---------------------------------------------------------------------------
// Dispatch wrappers
// ---------------------------------------------------------------------------

#[inline]
fn expand_rgba_in_place(buf: &mut [u8], count: usize) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and `buf.len() >= count * 4`.
        unsafe { neon::expand_rgba(buf, count) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled by target_feature and `buf.len() >= count * 4`.
            unsafe { x86::expand_rgba_avx2(buf, count) };
            return;
        }
        #[cfg(all(not(target_feature = "avx2"), test))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime and `buf.len() >= count * 4`.
                unsafe { x86::expand_rgba_avx2(buf, count) };
                return;
            }
        }
        // SAFETY: SSE2 is enabled by target_feature and `buf.len() >= count * 4`.
        #[cfg(not(target_feature = "avx2"))]
        {
            unsafe { x86::expand_rgba_sse2(buf, count) };
            return;
        }
    }

    #[allow(unreachable_code)]
    expand_rgba_scalar(buf, count);
}

#[inline]
fn expand_rgb_in_place(buf: &mut [u8], count: usize) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and `buf.len() >= count * 4`.
        unsafe { neon::expand_rgb(buf, count) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        #[cfg(target_feature = "ssse3")]
        {
            // SAFETY: SSSE3 is enabled by target_feature and `buf.len() >= count * 4`.
            unsafe { x86::expand_rgb_ssse3(buf, count) };
            return;
        }
        #[cfg(all(not(target_feature = "ssse3"), test))]
        {
            if std::is_x86_feature_detected!("ssse3") {
                // SAFETY: SSSE3 verified at runtime and `buf.len() >= count * 4`.
                unsafe { x86::expand_rgb_ssse3(buf, count) };
                return;
            }
        }
        #[cfg(not(target_feature = "ssse3"))]
        {
            // SAFETY: SSE2 is enabled by target_feature and `buf.len() >= count * 4`.
            unsafe { x86::expand_rgb_sse2(buf, count) };
            return;
        }
    }

    #[allow(unreachable_code)]
    expand_rgb_scalar(buf, count);
}

#[inline]
fn expand_luma_in_place(buf: &mut [u8], count: usize) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and `buf.len() >= count * 4`.
        unsafe { neon::expand_luma(buf, count) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and `buf.len() >= count * 4`.
        unsafe { x86::expand_luma_sse2(buf, count) };
        return;
    }

    #[allow(unreachable_code)]
    expand_luma_scalar(buf, count);
}

#[inline]
fn expand_lumaa_in_place(buf: &mut [u8], count: usize) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and `buf.len() >= count * 4`.
        unsafe { neon::expand_lumaa(buf, count) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and `buf.len() >= count * 4`.
        unsafe { x86::expand_lumaa_sse2(buf, count) };
        return;
    }

    #[allow(unreachable_code)]
    expand_lumaa_scalar(buf, count);
}

// ---------------------------------------------------------------------------
// aarch64 NEON backend (`vqtbl1q_u8` 4x unrolled + pairwise row accumulators)
// ---------------------------------------------------------------------------

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod neon {
    use core::arch::aarch64::*;

    use super::{
        accum_alpha_row_x2_scalar, accum_alpha_row_x4_scalar, accum_opaque_row_x2_scalar,
        accum_opaque_row_x4_scalar, expand_luma_scalar, expand_lumaa_scalar, expand_rgb_scalar,
        expand_rgba_scalar,
    };

    const RGBA_TO_BGRA: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    const RGB_TO_BGRA0: [u8; 16] = [
        2, 1, 0, 0x80, 5, 4, 3, 0x80, 8, 7, 6, 0x80, 11, 10, 9, 0x80,
    ];
    const LUMA_0: [u8; 16] = [0, 0, 0, 0x80, 1, 1, 1, 0x80, 2, 2, 2, 0x80, 3, 3, 3, 0x80];
    const LUMA_1: [u8; 16] = [4, 4, 4, 0x80, 5, 5, 5, 0x80, 6, 6, 6, 0x80, 7, 7, 7, 0x80];
    const LUMA_2: [u8; 16] = [
        8, 8, 8, 0x80, 9, 9, 9, 0x80, 10, 10, 10, 0x80, 11, 11, 11, 0x80,
    ];
    const LUMA_3: [u8; 16] = [
        12, 12, 12, 0x80, 13, 13, 13, 0x80, 14, 14, 14, 0x80, 15, 15, 15, 0x80,
    ];
    const LUMAA_LO: [u8; 16] = [0, 0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 5, 6, 6, 6, 7];
    const LUMAA_HI: [u8; 16] = [8, 8, 8, 9, 10, 10, 10, 11, 12, 12, 12, 13, 14, 14, 14, 15];

    /// Swizzle 16 RGBA pixels per iteration (4x `vqtbl1q_u8`) into little-endian
    /// `0xAARRGGBB` (`[B, G, R, A]`), avoiding slow `vld4q`/`vst4q` deinterleave.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn expand_rgba(buf: &mut [u8], count: usize) {
        let ptr = buf.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `RGBA_TO_BGRA` is 16 bytes; all ptr offsets stay within `count * 4 <= buf.len()`.
        unsafe {
            let tbl = vld1q_u8(RGBA_TO_BGRA.as_ptr());
            while i + 16 <= count {
                let p = ptr.add(i * 4);
                let v0 = vld1q_u8(p);
                let v1 = vld1q_u8(p.add(16));
                let v2 = vld1q_u8(p.add(32));
                let v3 = vld1q_u8(p.add(48));
                vst1q_u8(p, vqtbl1q_u8(v0, tbl));
                vst1q_u8(p.add(16), vqtbl1q_u8(v1, tbl));
                vst1q_u8(p.add(32), vqtbl1q_u8(v2, tbl));
                vst1q_u8(p.add(48), vqtbl1q_u8(v3, tbl));
                i += 16;
            }
            while i + 4 <= count {
                let p = ptr.add(i * 4);
                let v = vld1q_u8(p);
                vst1q_u8(p, vqtbl1q_u8(v, tbl));
                i += 4;
            }
        }
        if i < count {
            expand_rgba_scalar(&mut buf[i * 4..], count - i);
        }
    }

    /// Expand 16 RGB pixels per iteration backwards (4x `vqtbl1q_u8`) into `[B, G, R, 0xFF]`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn expand_rgb(buf: &mut [u8], count: usize) {
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        // SAFETY:
        // - For `rem >= 16`: after `rem -= 16`, `rem <= count - 16`, so
        //   `rem * 3 + 52 <= 3 * count + 4 <= 4 * count <= buf.len()`, and
        //   `rem * 3 + 52 <= (rem + 16) * 4`, so all four 16-byte loads stay in
        //   bounds and never read bytes overwritten by earlier iterations.
        //   All four loads complete before any of the four stores execute.
        // - For `rem >= 4`: after `rem -= 4`, `rem * 3 + 16 <= 3 * count + 4 <= 4 * count`
        //   and `rem * 3 + 16 <= (rem + 4) * 4`.
        unsafe {
            let tbl = vld1q_u8(RGB_TO_BGRA0.as_ptr());
            let alpha = vreinterpretq_u8_u32(vdupq_n_u32(0xFF00_0000));
            while rem >= 16 {
                rem -= 16;
                let src = ptr.add(rem * 3);
                let dst = ptr.add(rem * 4);
                let v0 = vld1q_u8(src);
                let v1 = vld1q_u8(src.add(12));
                let v2 = vld1q_u8(src.add(24));
                let v3 = vld1q_u8(src.add(36));
                vst1q_u8(dst, vorrq_u8(vqtbl1q_u8(v0, tbl), alpha));
                vst1q_u8(dst.add(16), vorrq_u8(vqtbl1q_u8(v1, tbl), alpha));
                vst1q_u8(dst.add(32), vorrq_u8(vqtbl1q_u8(v2, tbl), alpha));
                vst1q_u8(dst.add(48), vorrq_u8(vqtbl1q_u8(v3, tbl), alpha));
            }
            while rem >= 4 {
                rem -= 4;
                let v = vld1q_u8(ptr.add(rem * 3));
                vst1q_u8(ptr.add(rem * 4), vorrq_u8(vqtbl1q_u8(v, tbl), alpha));
            }
        }
        if rem > 0 {
            expand_rgb_scalar(buf, rem);
        }
    }

    /// Expand 16 Luma pixels per iteration backwards into `[Y, Y, Y, 0xFF]`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn expand_luma(buf: &mut [u8], count: usize) {
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        // SAFETY: `rem * 4 + 64 <= count * 4 <= buf.len()` and `rem <= rem * 4`.
        unsafe {
            let t0 = vld1q_u8(LUMA_0.as_ptr());
            let t1 = vld1q_u8(LUMA_1.as_ptr());
            let t2 = vld1q_u8(LUMA_2.as_ptr());
            let t3 = vld1q_u8(LUMA_3.as_ptr());
            let alpha = vreinterpretq_u8_u32(vdupq_n_u32(0xFF00_0000));
            while rem >= 16 {
                rem -= 16;
                let y = vld1q_u8(ptr.add(rem));
                let dst = ptr.add(rem * 4);
                vst1q_u8(dst, vorrq_u8(vqtbl1q_u8(y, t0), alpha));
                vst1q_u8(dst.add(16), vorrq_u8(vqtbl1q_u8(y, t1), alpha));
                vst1q_u8(dst.add(32), vorrq_u8(vqtbl1q_u8(y, t2), alpha));
                vst1q_u8(dst.add(48), vorrq_u8(vqtbl1q_u8(y, t3), alpha));
            }
        }
        if rem > 0 {
            expand_luma_scalar(buf, rem);
        }
    }

    /// Expand 16 LumaA pixels per iteration backwards into `[Y, Y, Y, A]`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn expand_lumaa(buf: &mut [u8], count: usize) {
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        // SAFETY: `rem * 4 + 64 <= count * 4 <= buf.len()` and `rem * 2 <= rem * 4`.
        unsafe {
            let t_lo = vld1q_u8(LUMAA_LO.as_ptr());
            let t_hi = vld1q_u8(LUMAA_HI.as_ptr());
            while rem >= 16 {
                rem -= 16;
                let src = ptr.add(rem * 2);
                let dst = ptr.add(rem * 4);
                let v0 = vld1q_u8(src);
                let v1 = vld1q_u8(src.add(16));
                vst1q_u8(dst, vqtbl1q_u8(v0, t_lo));
                vst1q_u8(dst.add(16), vqtbl1q_u8(v0, t_hi));
                vst1q_u8(dst.add(32), vqtbl1q_u8(v1, t_lo));
                vst1q_u8(dst.add(48), vqtbl1q_u8(v1, t_hi));
            }
        }
        if rem > 0 {
            expand_lumaa_scalar(buf, rem);
        }
    }

    /// Fast early-exit row opacity check (16 pixels per iteration).
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn row_is_opaque(row: &[u32]) -> bool {
        let len = row.len();
        let ptr = row.as_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 16 <= len` guarantees 16 `u32` reads are in bounds.
        unsafe {
            while i + 16 <= len {
                let p = ptr.add(i);
                let v0 = vld1q_u32(p);
                let v1 = vld1q_u32(p.add(4));
                let v2 = vld1q_u32(p.add(8));
                let v3 = vld1q_u32(p.add(12));
                let a = vandq_u32(vandq_u32(v0, v1), vandq_u32(v2, v3));
                if (vminvq_u32(a) >> 24) != 0xFF {
                    return false;
                }
                i += 16;
            }
        }
        let mut all = 0xFF00_0000u32;
        while i < len {
            all &= row[i];
            i += 1;
        }
        (all >> 24) == 0xFF
    }

    /// Accumulate 16 input pixels -> 4 output columns per iteration for 4x horizontal opaque downscale.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn accum_opaque_row_x4(
        row: &[u32],
        strip_r: &mut [u32],
        strip_g: &mut [u32],
        strip_b: &mut [u32],
    ) -> bool {
        let w = strip_r.len();
        let chunks = w / 4;
        let src = row.as_ptr().cast::<u8>();
        let pr = strip_r.as_mut_ptr();
        let pg = strip_g.as_mut_ptr();
        let pb = strip_b.as_mut_ptr();
        let mut all_a = vdupq_n_u8(0xFF);

        // SAFETY: `c < w / 4` guarantees `c * 64 + 64 <= w * 16 == row.len() * 4`
        // and `c * 4 + 4 <= w == strip_{r,g,b}.len()`.
        unsafe {
            for c in 0..chunks {
                let v = vld4q_u8(src.add(c * 64));
                all_a = vandq_u8(all_a, v.3);
                let b32 = vpaddlq_u16(vpaddlq_u8(v.0));
                let g32 = vpaddlq_u16(vpaddlq_u8(v.1));
                let r32 = vpaddlq_u16(vpaddlq_u8(v.2));
                let off = c * 4;
                vst1q_u32(pb.add(off), vaddq_u32(vld1q_u32(pb.add(off)), b32));
                vst1q_u32(pg.add(off), vaddq_u32(vld1q_u32(pg.add(off)), g32));
                vst1q_u32(pr.add(off), vaddq_u32(vld1q_u32(pr.add(off)), r32));
            }
        }
        let mut opaque = vminvq_u8(all_a) == 0xFF;
        let done = chunks * 4;
        if done < w {
            opaque &= accum_opaque_row_x4_scalar(
                &row[done * 4..],
                &mut strip_r[done..],
                &mut strip_g[done..],
                &mut strip_b[done..],
            );
        }
        opaque
    }

    /// Accumulate 16 input pixels -> 8 output columns per iteration for 2x horizontal opaque downscale.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn accum_opaque_row_x2(
        row: &[u32],
        strip_r: &mut [u32],
        strip_g: &mut [u32],
        strip_b: &mut [u32],
    ) -> bool {
        let w = strip_r.len();
        let chunks = w / 8;
        let src = row.as_ptr().cast::<u8>();
        let pr = strip_r.as_mut_ptr();
        let pg = strip_g.as_mut_ptr();
        let pb = strip_b.as_mut_ptr();
        let mut all_a = vdupq_n_u8(0xFF);

        // SAFETY: `c < w / 8` guarantees `c * 64 + 64 <= w * 8 == row.len() * 4`
        // and `c * 8 + 8 <= w == strip_{r,g,b}.len()`.
        unsafe {
            for c in 0..chunks {
                let v = vld4q_u8(src.add(c * 64));
                all_a = vandq_u8(all_a, v.3);
                let b16 = vpaddlq_u8(v.0);
                let g16 = vpaddlq_u8(v.1);
                let r16 = vpaddlq_u8(v.2);
                let off = c * 8;
                vst1q_u32(pb.add(off), vaddw_u16(vld1q_u32(pb.add(off)), vget_low_u16(b16)));
                vst1q_u32(pb.add(off + 4), vaddw_high_u16(vld1q_u32(pb.add(off + 4)), b16));
                vst1q_u32(pg.add(off), vaddw_u16(vld1q_u32(pg.add(off)), vget_low_u16(g16)));
                vst1q_u32(pg.add(off + 4), vaddw_high_u16(vld1q_u32(pg.add(off + 4)), g16));
                vst1q_u32(pr.add(off), vaddw_u16(vld1q_u32(pr.add(off)), vget_low_u16(r16)));
                vst1q_u32(pr.add(off + 4), vaddw_high_u16(vld1q_u32(pr.add(off + 4)), r16));
            }
        }
        let mut opaque = vminvq_u8(all_a) == 0xFF;
        let done = chunks * 8;
        if done < w {
            opaque &= accum_opaque_row_x2_scalar(
                &row[done * 2..],
                &mut strip_r[done..],
                &mut strip_g[done..],
                &mut strip_b[done..],
            );
        }
        opaque
    }

    /// Accumulate 16 alpha-weighted input pixels -> 4 output columns per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn accum_alpha_row_x4(
        row: &[u32],
        strip_a: &mut [u32],
        strip_r: &mut [u32],
        strip_g: &mut [u32],
        strip_b: &mut [u32],
    ) {
        let w = strip_a.len();
        let chunks = w / 4;
        let src = row.as_ptr().cast::<u8>();
        let pa = strip_a.as_mut_ptr();
        let pr = strip_r.as_mut_ptr();
        let pg = strip_g.as_mut_ptr();
        let pb = strip_b.as_mut_ptr();

        // SAFETY: `c < w / 4` guarantees `c * 64 + 64 <= row.len() * 4` and `c * 4 + 4 <= w`.
        unsafe {
            for c in 0..chunks {
                let v = vld4q_u8(src.add(c * 64));
                let a_lo = vget_low_u8(v.3);
                let a_hi = vget_high_u8(v.3);

                let a32 = vpaddlq_u16(vpaddlq_u8(v.3));
                let b32 = vpaddq_u32(
                    vpaddlq_u16(vmull_u8(vget_low_u8(v.0), a_lo)),
                    vpaddlq_u16(vmull_u8(vget_high_u8(v.0), a_hi)),
                );
                let g32 = vpaddq_u32(
                    vpaddlq_u16(vmull_u8(vget_low_u8(v.1), a_lo)),
                    vpaddlq_u16(vmull_u8(vget_high_u8(v.1), a_hi)),
                );
                let r32 = vpaddq_u32(
                    vpaddlq_u16(vmull_u8(vget_low_u8(v.2), a_lo)),
                    vpaddlq_u16(vmull_u8(vget_high_u8(v.2), a_hi)),
                );

                let off = c * 4;
                vst1q_u32(pa.add(off), vaddq_u32(vld1q_u32(pa.add(off)), a32));
                vst1q_u32(pb.add(off), vaddq_u32(vld1q_u32(pb.add(off)), b32));
                vst1q_u32(pg.add(off), vaddq_u32(vld1q_u32(pg.add(off)), g32));
                vst1q_u32(pr.add(off), vaddq_u32(vld1q_u32(pr.add(off)), r32));
            }
        }
        let done = chunks * 4;
        if done < w {
            accum_alpha_row_x4_scalar(
                &row[done * 4..],
                &mut strip_a[done..],
                &mut strip_r[done..],
                &mut strip_g[done..],
                &mut strip_b[done..],
            );
        }
    }

    /// Accumulate 16 alpha-weighted input pixels -> 8 output columns per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn accum_alpha_row_x2(
        row: &[u32],
        strip_a: &mut [u32],
        strip_r: &mut [u32],
        strip_g: &mut [u32],
        strip_b: &mut [u32],
    ) {
        let w = strip_a.len();
        let chunks = w / 8;
        let src = row.as_ptr().cast::<u8>();
        let pa = strip_a.as_mut_ptr();
        let pr = strip_r.as_mut_ptr();
        let pg = strip_g.as_mut_ptr();
        let pb = strip_b.as_mut_ptr();

        // SAFETY: `c < w / 8` guarantees `c * 64 + 64 <= row.len() * 4` and `c * 8 + 8 <= w`.
        unsafe {
            for c in 0..chunks {
                let v = vld4q_u8(src.add(c * 64));
                let a_lo = vget_low_u8(v.3);
                let a_hi = vget_high_u8(v.3);
                let a16 = vpaddlq_u8(v.3);

                let b_lo = vpaddlq_u16(vmull_u8(vget_low_u8(v.0), a_lo));
                let b_hi = vpaddlq_u16(vmull_u8(vget_high_u8(v.0), a_hi));
                let g_lo = vpaddlq_u16(vmull_u8(vget_low_u8(v.1), a_lo));
                let g_hi = vpaddlq_u16(vmull_u8(vget_high_u8(v.1), a_hi));
                let r_lo = vpaddlq_u16(vmull_u8(vget_low_u8(v.2), a_lo));
                let r_hi = vpaddlq_u16(vmull_u8(vget_high_u8(v.2), a_hi));

                let off = c * 8;
                vst1q_u32(pa.add(off), vaddw_u16(vld1q_u32(pa.add(off)), vget_low_u16(a16)));
                vst1q_u32(pa.add(off + 4), vaddw_high_u16(vld1q_u32(pa.add(off + 4)), a16));
                vst1q_u32(pb.add(off), vaddq_u32(vld1q_u32(pb.add(off)), b_lo));
                vst1q_u32(pb.add(off + 4), vaddq_u32(vld1q_u32(pb.add(off + 4)), b_hi));
                vst1q_u32(pg.add(off), vaddq_u32(vld1q_u32(pg.add(off)), g_lo));
                vst1q_u32(pg.add(off + 4), vaddq_u32(vld1q_u32(pg.add(off + 4)), g_hi));
                vst1q_u32(pr.add(off), vaddq_u32(vld1q_u32(pr.add(off)), r_lo));
                vst1q_u32(pr.add(off + 4), vaddq_u32(vld1q_u32(pr.add(off + 4)), r_hi));
            }
        }
        let done = chunks * 8;
        if done < w {
            accum_alpha_row_x2_scalar(
                &row[done * 2..],
                &mut strip_a[done..],
                &mut strip_r[done..],
                &mut strip_g[done..],
                &mut strip_b[done..],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 / SSSE3 / SSE2 backend
// ---------------------------------------------------------------------------

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    target_endian = "little"
))]
mod x86 {
    use core::arch::x86_64::*;

    use super::{expand_luma_scalar, expand_lumaa_scalar, expand_rgb_scalar, expand_rgba_scalar};

    /// Fast early-exit row opacity check (16 pixels per iteration).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn row_is_opaque_sse2(row: &[u32]) -> bool {
        let len = row.len();
        let ptr = row.as_ptr();
        let alpha_mask = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let mut i = 0usize;
        // SAFETY: `i + 16 <= len` guarantees 16 `u32` reads are in bounds.
        unsafe {
            while i + 16 <= len {
                let p = ptr.add(i) as *const __m128i;
                let v0 = _mm_loadu_si128(p);
                let v1 = _mm_loadu_si128(p.add(1));
                let v2 = _mm_loadu_si128(p.add(2));
                let v3 = _mm_loadu_si128(p.add(3));
                let a = _mm_and_si128(_mm_and_si128(v0, v1), _mm_and_si128(v2, v3));
                let eq = _mm_cmpeq_epi32(_mm_and_si128(a, alpha_mask), alpha_mask);
                if _mm_movemask_epi8(eq) != 0xFFFF {
                    return false;
                }
                i += 16;
            }
        }
        let mut all = 0xFF00_0000u32;
        while i < len {
            all &= row[i];
            i += 1;
        }
        (all >> 24) == 0xFF
    }

    /// Swizzle 8 RGBA pixels per iteration with AVX2 `vpshufb`.
    #[cfg(any(target_feature = "avx2", test))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn expand_rgba_avx2(buf: &mut [u8], count: usize) {
        let mask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        );
        let chunks = count / 8;
        let ptr = buf.as_mut_ptr();
        for c in 0..chunks {
            let off = c * 32;
            // SAFETY: `off + 32 <= count * 4 <= buf.len()`.
            unsafe {
                let p = ptr.add(off) as *mut __m256i;
                let v = _mm256_loadu_si256(p);
                let bgra = _mm256_shuffle_epi8(v, mask);
                _mm256_storeu_si256(p, bgra);
            }
        }
        let done = chunks * 8;
        if done < count {
            // SAFETY: SSE2 is a subset of AVX2.
            unsafe { expand_rgba_sse2(&mut buf[done * 4..], count - done) };
        }
    }

    /// Swizzle 4 RGBA pixels per iteration with pure SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn expand_rgba_sse2(buf: &mut [u8], count: usize) {
        let mask_ag = _mm_set1_epi32(0xFF00_FF00u32 as i32);
        let mask_rb = _mm_set1_epi32(0x0000_00FFi32);
        let chunks = count / 4;
        let ptr = buf.as_mut_ptr();
        for c in 0..chunks {
            let off = c * 16;
            // SAFETY: `off + 16 <= count * 4 <= buf.len()`.
            unsafe {
                let p = ptr.add(off) as *mut __m128i;
                let v = _mm_loadu_si128(p);
                let ag = _mm_and_si128(v, mask_ag);
                let r_to_b = _mm_slli_epi32(_mm_and_si128(v, mask_rb), 16);
                let b_to_r = _mm_and_si128(_mm_srli_epi32(v, 16), mask_rb);
                let bgra = _mm_or_si128(ag, _mm_or_si128(r_to_b, b_to_r));
                _mm_storeu_si128(p, bgra);
            }
        }
        let done = chunks * 4;
        if done < count {
            expand_rgba_scalar(&mut buf[done * 4..], count - done);
        }
    }

    /// Expand 4 RGB pixels per iteration backwards with SSSE3 `pshufb`.
    #[cfg(any(target_feature = "ssse3", test))]
    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn expand_rgb_ssse3(buf: &mut [u8], count: usize) {
        let shuf = _mm_setr_epi8(
            2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1,
        );
        let alpha = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        while rem >= 4 {
            rem -= 4;
            // SAFETY: `rem * 3 + 16 <= count * 4 <= buf.len()` and `rem * 4 + 16 <= buf.len()`.
            unsafe {
                let v = _mm_loadu_si128(ptr.add(rem * 3) as *const __m128i);
                let bgra = _mm_or_si128(_mm_shuffle_epi8(v, shuf), alpha);
                _mm_storeu_si128(ptr.add(rem * 4) as *mut __m128i, bgra);
            }
        }
        if rem > 0 {
            expand_rgb_scalar(buf, rem);
        }
    }

    /// Expand 4 RGB pixels per iteration backwards with SSE2 store.
    #[cfg(not(target_feature = "ssse3"))]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn expand_rgb_sse2(buf: &mut [u8], count: usize) {
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        while rem >= 4 {
            rem -= 4;
            // SAFETY: `rem * 3 + 12 <= rem * 4 + 16 <= count * 4 <= buf.len()`.
            unsafe {
                let s = ptr.add(rem * 3);
                let p0 = (0xFFu32 << 24)
                    | ((*s.add(0) as u32) << 16)
                    | ((*s.add(1) as u32) << 8)
                    | (*s.add(2) as u32);
                let p1 = (0xFFu32 << 24)
                    | ((*s.add(3) as u32) << 16)
                    | ((*s.add(4) as u32) << 8)
                    | (*s.add(5) as u32);
                let p2 = (0xFFu32 << 24)
                    | ((*s.add(6) as u32) << 16)
                    | ((*s.add(7) as u32) << 8)
                    | (*s.add(8) as u32);
                let p3 = (0xFFu32 << 24)
                    | ((*s.add(9) as u32) << 16)
                    | ((*s.add(10) as u32) << 8)
                    | (*s.add(11) as u32);
                let vec = _mm_setr_epi32(p0 as i32, p1 as i32, p2 as i32, p3 as i32);
                _mm_storeu_si128(ptr.add(rem * 4) as *mut __m128i, vec);
            }
        }
        if rem > 0 {
            expand_rgb_scalar(buf, rem);
        }
    }

    /// Expand 4 Luma pixels per iteration backwards into `[Y, Y, Y, 0xFF]`.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn expand_luma_sse2(buf: &mut [u8], count: usize) {
        let ff = _mm_set1_epi8(-1i8);
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        while rem >= 4 {
            rem -= 4;
            // SAFETY: `rem + 4 <= rem * 4 + 16 <= count * 4 <= buf.len()`.
            unsafe {
                let y4 = (ptr.add(rem) as *const i32).read_unaligned();
                let y = _mm_cvtsi32_si128(y4);
                let yy = _mm_unpacklo_epi8(y, y);
                let yff = _mm_unpacklo_epi8(y, ff);
                let bgra = _mm_unpacklo_epi16(yy, yff);
                _mm_storeu_si128(ptr.add(rem * 4) as *mut __m128i, bgra);
            }
        }
        if rem > 0 {
            expand_luma_scalar(buf, rem);
        }
    }

    /// Expand 4 LumaA pixels per iteration backwards into `[Y, Y, Y, A]`.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn expand_lumaa_sse2(buf: &mut [u8], count: usize) {
        let mask_y = _mm_set1_epi16(0x00FFi16);
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        while rem >= 4 {
            rem -= 4;
            // SAFETY: `rem * 2 + 8 <= rem * 4 + 16 <= count * 4 <= buf.len()`.
            unsafe {
                let ya = _mm_loadl_epi64(ptr.add(rem * 2) as *const __m128i);
                let y16 = _mm_and_si128(ya, mask_y);
                let a16 = _mm_srli_epi16(ya, 8);
                let y = _mm_packus_epi16(y16, y16);
                let a = _mm_packus_epi16(a16, a16);
                let yy = _mm_unpacklo_epi8(y, y);
                let ya_lo = _mm_unpacklo_epi8(y, a);
                let bgra = _mm_unpacklo_epi16(yy, ya_lo);
                _mm_storeu_si128(ptr.add(rem * 4) as *mut __m128i, bgra);
            }
        }
        if rem > 0 {
            expand_lumaa_scalar(buf, rem);
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::hint::black_box;
    use std::time::Instant;

    use super::*;

    fn fill_pattern(len: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_add(0x9e37_79b9);
        let mut out = vec![0u8; len];
        for b in &mut out {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *b = (s >> 24) as u8;
        }
        out
    }

    fn expand_reference(buf: &mut [u8], count: usize, cs: ColorSpace) {
        match cs {
            ColorSpace::Luma => {
                for i in (0..count).rev() {
                    let y = buf[i];
                    let word = u32::from_be_bytes([0xff, y, y, y]);
                    buf[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
                }
            }
            ColorSpace::LumaA => {
                for i in (0..count).rev() {
                    let y = buf[i * 2];
                    let a = buf[i * 2 + 1];
                    let word = u32::from_be_bytes([a, y, y, y]);
                    buf[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
                }
            }
            ColorSpace::RGB => {
                for i in (0..count).rev() {
                    let base = i * 3;
                    let word = u32::from_be_bytes([0xff, buf[base], buf[base + 1], buf[base + 2]]);
                    buf[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
                }
            }
            ColorSpace::RGBA => {
                for i in 0..count {
                    let base = i * 4;
                    let word =
                        u32::from_be_bytes([buf[base + 3], buf[base], buf[base + 1], buf[base + 2]]);
                    buf[base..base + 4].copy_from_slice(&word.to_ne_bytes());
                }
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn simd_expand_in_place_matches_scalar_bit_exact() {
        let mut counts: Vec<usize> = (0..=67).collect();
        counts.extend_from_slice(&[127, 128, 129, 257, 1024]);
        let formats = [
            (ColorSpace::Luma, 1usize),
            (ColorSpace::LumaA, 2),
            (ColorSpace::RGB, 3),
            (ColorSpace::RGBA, 4),
        ];

        for &(cs, ch) in &formats {
            for &count in &counts {
                let mut ref_buf = vec![0xAAu8; count * 4 + 13];
                let src = fill_pattern(count * ch, (count as u32) ^ (ch as u32 * 0x1111));
                ref_buf[..count * ch].copy_from_slice(&src);
                let mut simd_buf = ref_buf.clone();
                let mut swar_buf = ref_buf.clone();

                expand_reference(&mut ref_buf, count, cs);
                expand_in_place(&mut simd_buf, count, cs).unwrap();
                match cs {
                    ColorSpace::Luma => expand_luma_scalar(&mut swar_buf, count),
                    ColorSpace::LumaA => expand_lumaa_scalar(&mut swar_buf, count),
                    ColorSpace::RGB => expand_rgb_scalar(&mut swar_buf, count),
                    ColorSpace::RGBA => expand_rgba_scalar(&mut swar_buf, count),
                    _ => unreachable!(),
                }

                assert_eq!(
                    simd_buf, ref_buf,
                    "SIMD bit-exact mismatch for {:?} count={}",
                    cs, count
                );
                assert_eq!(
                    swar_buf, ref_buf,
                    "SWAR scalar bit-exact mismatch for {:?} count={}",
                    cs, count
                );
            }
        }
    }

    #[test]
    fn microbench_expand_rgba_and_rgb() {
        // 1920x1080 = 2,073,600 pixels
        let count = 1920 * 1080;
        let src_rgba = fill_pattern(count * 4, 1);
        let src_rgb = fill_pattern(count * 3, 2);

        let mut buf_simd = src_rgba.clone();
        let mut buf_scalar = src_rgba.clone();

        // Warmup
        expand_in_place(&mut buf_simd, count, ColorSpace::RGBA).unwrap();
        buf_simd.copy_from_slice(&src_rgba);

        let t0 = Instant::now();
        for _ in 0..4 {
            expand_in_place(black_box(&mut buf_simd), black_box(count), ColorSpace::RGBA).unwrap();
        }
        let dt_rgba_simd = t0.elapsed();

        let t1 = Instant::now();
        for _ in 0..4 {
            expand_rgba_scalar(black_box(&mut buf_scalar), black_box(count));
        }
        let dt_rgba_scalar = t1.elapsed();
        assert_eq!(buf_simd, buf_scalar);

        let mut rgb_simd = vec![0u8; count * 4];
        let mut rgb_scalar = vec![0u8; count * 4];
        rgb_simd[..count * 3].copy_from_slice(&src_rgb);
        rgb_scalar[..count * 3].copy_from_slice(&src_rgb);

        let t2 = Instant::now();
        expand_in_place(black_box(&mut rgb_simd), black_box(count), ColorSpace::RGB).unwrap();
        let dt_rgb_simd = t2.elapsed();

        let t3 = Instant::now();
        expand_rgb_scalar(black_box(&mut rgb_scalar), black_box(count));
        let dt_rgb_scalar = t3.elapsed();
        assert_eq!(rgb_simd, rgb_scalar);

        std::eprintln!(
            "[sex-image microbench 1080p] RGBA 4x: simd={:?} scalar={:?} | RGB 1x: simd={:?} scalar={:?}",
            dt_rgba_simd, dt_rgba_scalar, dt_rgb_simd, dt_rgb_scalar
        );
    }
}
