// SPDX-License-Identifier: GPL-3.0-only
//! SIMD-accelerated in-place pixel format expansion (`Luma`, `LumaA`, `RGB`,
//! `RGBA` -> native-endian `0xAARRGGBB`) with deterministic scalar fallback.
//!
//! Compile-time gated on `target_feature` (with runtime AVX2 dispatch under
//! `test` / `std`) so `no_std` soft-float targets (`x86_64-sex.json`,
//! `aarch64-sex.json`) emit zero SIMD instructions while hardware-SIMD targets
//! (`x86_64-sex-app.json`, `x86_64-sex-std.json`, host x86_64, host aarch64)
//! accelerate every PNG, JPEG, and WebP decode.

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
// Scalar reference implementations (also used for tails & soft-float targets)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn expand_luma_scalar(buf: &mut [u8], count: usize) {
    for i in (0..count).rev() {
        let y = buf[i];
        let word = u32::from_be_bytes([0xff, y, y, y]);
        buf[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
    }
}

#[inline]
pub(crate) fn expand_lumaa_scalar(buf: &mut [u8], count: usize) {
    for i in (0..count).rev() {
        let y = buf[i * 2];
        let a = buf[i * 2 + 1];
        let word = u32::from_be_bytes([a, y, y, y]);
        buf[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
    }
}

#[inline]
pub(crate) fn expand_rgb_scalar(buf: &mut [u8], count: usize) {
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
// aarch64 NEON backend (16 pixels per iteration)
// ---------------------------------------------------------------------------

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod neon {
    use core::arch::aarch64::*;

    use super::{expand_luma_scalar, expand_lumaa_scalar, expand_rgb_scalar, expand_rgba_scalar};

    /// Swizzle 16 RGBA pixels per iteration into little-endian `0xAARRGGBB` (`[B, G, R, A]`).
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn expand_rgba(buf: &mut [u8], count: usize) {
        let chunks = count / 16;
        let ptr = buf.as_mut_ptr();
        for c in 0..chunks {
            let off = c * 64;
            // SAFETY: `off + 64 <= chunks * 64 <= count * 4 <= buf.len()`.
            unsafe {
                let p = ptr.add(off);
                let rgba = vld4q_u8(p);
                let bgra = uint8x16x4_t(rgba.2, rgba.1, rgba.0, rgba.3);
                vst4q_u8(p, bgra);
            }
        }
        let done = chunks * 16;
        if done < count {
            expand_rgba_scalar(&mut buf[done * 4..], count - done);
        }
    }

    /// Expand 16 RGB pixels per iteration backwards into `[B, G, R, 0xFF]`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn expand_rgb(buf: &mut [u8], count: usize) {
        let alpha = vdupq_n_u8(0xff);
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        while rem >= 16 {
            rem -= 16;
            // SAFETY: `rem * 4 + 64 <= count * 4 <= buf.len()` and
            // `rem * 3 + 48 <= rem * 4 + 64`. All pixels `< rem` reside in
            // `0..rem*3` which is `<= rem*4`, so dst never overlaps unread src.
            unsafe {
                let src = ptr.add(rem * 3);
                let dst = ptr.add(rem * 4);
                let rgb = vld3q_u8(src);
                let bgra = uint8x16x4_t(rgb.2, rgb.1, rgb.0, alpha);
                vst4q_u8(dst, bgra);
            }
        }
        if rem > 0 {
            expand_rgb_scalar(buf, rem);
        }
    }

    /// Expand 16 Luma pixels per iteration backwards into `[Y, Y, Y, 0xFF]`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn expand_luma(buf: &mut [u8], count: usize) {
        let alpha = vdupq_n_u8(0xff);
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        while rem >= 16 {
            rem -= 16;
            // SAFETY: `rem * 4 + 64 <= count * 4 <= buf.len()` and `rem <= rem * 4`.
            unsafe {
                let src = ptr.add(rem);
                let dst = ptr.add(rem * 4);
                let y = vld1q_u8(src);
                let bgra = uint8x16x4_t(y, y, y, alpha);
                vst4q_u8(dst, bgra);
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
        while rem >= 16 {
            rem -= 16;
            // SAFETY: `rem * 4 + 64 <= count * 4 <= buf.len()` and `rem * 2 <= rem * 4`.
            unsafe {
                let src = ptr.add(rem * 2);
                let dst = ptr.add(rem * 4);
                let ya = vld2q_u8(src);
                let bgra = uint8x16x4_t(ya.0, ya.0, ya.0, ya.1);
                vst4q_u8(dst, bgra);
            }
        }
        if rem > 0 {
            expand_lumaa_scalar(buf, rem);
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
        // Maps 12 bytes [R0,G0,B0, R1,G1,B1, R2,G2,B2, R3,G3,B3] ->
        // [B0,G0,R0,0, B1,G1,R1,0, B2,G2,R2,0, B3,G3,R3,0]
        let shuf = _mm_setr_epi8(
            2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1,
        );
        let alpha = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        // Ensure `rem * 3 + 16 <= buf.len()`: since `rem <= count - 4`,
        // `(count - 4) * 3 + 16 = 3*count + 4 <= 4*count` for all `count >= 4`.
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
                // Extract Y bytes into low 4 bytes and A bytes into low 4 bytes.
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

    #[test]
    fn simd_expand_in_place_matches_scalar_bit_exact() {
        let counts = [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 1024];
        let formats = [
            (ColorSpace::Luma, 1usize),
            (ColorSpace::LumaA, 2),
            (ColorSpace::RGB, 3),
            (ColorSpace::RGBA, 4),
        ];

        for &(cs, ch) in &formats {
            for &count in &counts {
                let mut simd_buf = vec![0xAAu8; count * 4 + 13];
                let src = fill_pattern(count * ch, (count as u32) ^ (ch as u32 * 0x1111));
                simd_buf[..count * ch].copy_from_slice(&src);
                let mut scalar_buf = simd_buf.clone();

                expand_in_place(&mut simd_buf, count, cs).unwrap();
                match cs {
                    ColorSpace::Luma => expand_luma_scalar(&mut scalar_buf, count),
                    ColorSpace::LumaA => expand_lumaa_scalar(&mut scalar_buf, count),
                    ColorSpace::RGB => expand_rgb_scalar(&mut scalar_buf, count),
                    ColorSpace::RGBA => expand_rgba_scalar(&mut scalar_buf, count),
                    _ => unreachable!(),
                }

                assert_eq!(
                    simd_buf, scalar_buf,
                    "bit-exact mismatch for {:?} count={}",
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

        let t0 = Instant::now();
        for _ in 0..4 {
            expand_in_place(&mut buf_simd, count, ColorSpace::RGBA).unwrap();
        }
        let dt_rgba_simd = t0.elapsed();

        let t1 = Instant::now();
        for _ in 0..4 {
            expand_rgba_scalar(&mut buf_scalar, count);
        }
        let dt_rgba_scalar = t1.elapsed();
        assert_eq!(buf_simd, buf_scalar);

        let mut rgb_simd = vec![0u8; count * 4];
        let mut rgb_scalar = vec![0u8; count * 4];
        rgb_simd[..count * 3].copy_from_slice(&src_rgb);
        rgb_scalar[..count * 3].copy_from_slice(&src_rgb);

        let t2 = Instant::now();
        expand_in_place(&mut rgb_simd, count, ColorSpace::RGB).unwrap();
        let dt_rgb_simd = t2.elapsed();

        let t3 = Instant::now();
        expand_rgb_scalar(&mut rgb_scalar, count);
        let dt_rgb_scalar = t3.elapsed();
        assert_eq!(rgb_simd, rgb_scalar);

        std::eprintln!(
            "[sex-image microbench 1080p] RGBA 4x: simd={:?} scalar={:?} | RGB 1x: simd={:?} scalar={:?}",
            dt_rgba_simd, dt_rgba_scalar, dt_rgb_simd, dt_rgb_scalar
        );
    }
}
