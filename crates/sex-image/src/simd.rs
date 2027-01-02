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
// Fused 2x2 / 4x4 downscale strip kernels (opaque & alpha-weighted)
// ---------------------------------------------------------------------------

/// Fused 4x4 opaque downscale across 4 consecutive source rows into `out_row`.
/// Returns `true` iff every input pixel in all 4 rows had `alpha == 0xFF`.
/// When `false` is returned, `out_row` contents are unspecified and the caller
/// must recompute the strip with the alpha-weighted path.
#[inline]
pub(crate) fn downsample_opaque_4x4(
    r0: &[u32],
    r1: &[u32],
    r2: &[u32],
    r3: &[u32],
    out_row: &mut [u32],
) -> bool {
    let w = out_row.len();
    debug_assert_eq!(r0.len(), w * 4);
    debug_assert_eq!(r1.len(), w * 4);
    debug_assert_eq!(r2.len(), w * 4);
    debug_assert_eq!(r3.len(), w * 4);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and slice lengths match `w * 4` / `w`.
        return unsafe { neon::downsample_opaque_4x4(r0, r1, r2, r3, out_row) };
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and slice lengths match `w * 4` / `w`.
        return unsafe { x86::downsample_opaque_4x4_sse2(r0, r1, r2, r3, out_row) };
    }

    #[allow(unreachable_code)]
    downsample_opaque_4x4_scalar(r0, r1, r2, r3, out_row)
}

#[inline]
pub(crate) fn downsample_opaque_4x4_scalar(
    r0: &[u32],
    r1: &[u32],
    r2: &[u32],
    r3: &[u32],
    out_row: &mut [u32],
) -> bool {
    let mut all_a = 0xFF00_0000u32;
    for (ox, out) in out_row.iter_mut().enumerate() {
        let base = ox * 4;
        let mut rb = 0x0008_0008u32;
        let mut g = 0x0000_0800u32;
        for row in [r0, r1, r2, r3] {
            let s = &row[base..base + 4];
            let (p0, p1, p2, p3) = (s[0], s[1], s[2], s[3]);
            all_a &= p0 & p1 & p2 & p3;
            rb += (p0 & 0x00FF_00FF)
                + (p1 & 0x00FF_00FF)
                + (p2 & 0x00FF_00FF)
                + (p3 & 0x00FF_00FF);
            g += (p0 & 0x0000_FF00)
                + (p1 & 0x0000_FF00)
                + (p2 & 0x0000_FF00)
                + (p3 & 0x0000_FF00);
        }
        *out = 0xFF00_0000 | ((rb >> 4) & 0x00FF_00FF) | ((g >> 4) & 0x0000_FF00);
    }
    (all_a >> 24) == 0xFF
}

/// Fused 2x2 opaque downscale across 2 consecutive source rows into `out_row`.
/// Returns `true` iff every input pixel in both rows had `alpha == 0xFF`.
#[inline]
pub(crate) fn downsample_opaque_2x2(r0: &[u32], r1: &[u32], out_row: &mut [u32]) -> bool {
    let w = out_row.len();
    debug_assert_eq!(r0.len(), w * 2);
    debug_assert_eq!(r1.len(), w * 2);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and slice lengths match `w * 2` / `w`.
        return unsafe { neon::downsample_opaque_2x2(r0, r1, out_row) };
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and slice lengths match `w * 2` / `w`.
        return unsafe { x86::downsample_opaque_2x2_sse2(r0, r1, out_row) };
    }

    #[allow(unreachable_code)]
    downsample_opaque_2x2_scalar(r0, r1, out_row)
}

#[inline]
pub(crate) fn downsample_opaque_2x2_scalar(r0: &[u32], r1: &[u32], out_row: &mut [u32]) -> bool {
    let mut all_a = 0xFF00_0000u32;
    for (ox, out) in out_row.iter_mut().enumerate() {
        let base = ox * 2;
        let p00 = r0[base];
        let p01 = r0[base + 1];
        let p10 = r1[base];
        let p11 = r1[base + 1];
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

/// Fused 4x4 alpha-weighted downscale across 4 consecutive source rows into `out_row`.
#[inline]
pub(crate) fn downsample_alpha_4x4(
    r0: &[u32],
    r1: &[u32],
    r2: &[u32],
    r3: &[u32],
    out_row: &mut [u32],
) {
    let w = out_row.len();
    debug_assert_eq!(r0.len(), w * 4);
    debug_assert_eq!(r1.len(), w * 4);
    debug_assert_eq!(r2.len(), w * 4);
    debug_assert_eq!(r3.len(), w * 4);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and slice lengths match `w * 4` / `w`.
        unsafe { neon::downsample_alpha_4x4(r0, r1, r2, r3, out_row) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and slice lengths match `w * 4` / `w`.
        unsafe { x86::downsample_alpha_4x4_sse2(r0, r1, r2, r3, out_row) };
        return;
    }

    #[allow(unreachable_code)]
    downsample_alpha_4x4_scalar(r0, r1, r2, r3, out_row);
}

#[inline]
pub(crate) fn downsample_alpha_4x4_scalar(
    r0: &[u32],
    r1: &[u32],
    r2: &[u32],
    r3: &[u32],
    out_row: &mut [u32],
) {
    let mut last_a = 0u64;
    let mut last_recip = 0u64;
    for (ox, out) in out_row.iter_mut().enumerate() {
        let base = ox * 4;
        let (mut sa, mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32, 0u32);
        for row in [r0, r1, r2, r3] {
            for &p in &row[base..base + 4] {
                let pa = p >> 24;
                let rb_a = (p & 0x00FF_00FF) * pa;
                sa += pa;
                sr += rb_a >> 16;
                sg += ((p >> 8) & 0xFF) * pa;
                sb += rb_a & 0xFFFF;
            }
        }
        if sa == 0 {
            *out = 0;
        } else {
            let ca = (sa + 8) >> 4;
            let a = sa as u64;
            let half_a = a >> 1;
            let recip = if a == last_a {
                last_recip
            } else {
                let r = ((1u64 << 52) + a - 1) / a;
                last_a = a;
                last_recip = r;
                r
            };
            let cr = (((sr as u64 + half_a) * recip) >> 52) as u32;
            let cg = (((sg as u64 + half_a) * recip) >> 52) as u32;
            let cb = (((sb as u64 + half_a) * recip) >> 52) as u32;
            *out = (ca << 24) | (cr << 16) | (cg << 8) | cb;
        }
    }
}

/// Fused 2x2 alpha-weighted downscale across 2 consecutive source rows into `out_row`.
#[inline]
pub(crate) fn downsample_alpha_2x2(r0: &[u32], r1: &[u32], out_row: &mut [u32]) {
    let w = out_row.len();
    debug_assert_eq!(r0.len(), w * 2);
    debug_assert_eq!(r1.len(), w * 2);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and slice lengths match `w * 2` / `w`.
        unsafe { neon::downsample_alpha_2x2(r0, r1, out_row) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and slice lengths match `w * 2` / `w`.
        unsafe { x86::downsample_alpha_2x2_sse2(r0, r1, out_row) };
        return;
    }

    #[allow(unreachable_code)]
    downsample_alpha_2x2_scalar(r0, r1, out_row);
}

#[inline]
pub(crate) fn downsample_alpha_2x2_scalar(r0: &[u32], r1: &[u32], out_row: &mut [u32]) {
    let mut last_a = 0u64;
    let mut last_recip = 0u64;
    for (ox, out) in out_row.iter_mut().enumerate() {
        let base = ox * 2;
        let (mut sa, mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32, 0u32);
        for p in [r0[base], r0[base + 1], r1[base], r1[base + 1]] {
            let pa = p >> 24;
            let rb_a = (p & 0x00FF_00FF) * pa;
            sa += pa;
            sr += rb_a >> 16;
            sg += ((p >> 8) & 0xFF) * pa;
            sb += rb_a & 0xFFFF;
        }
        if sa == 0 {
            *out = 0;
        } else {
            let ca = (sa + 2) >> 2;
            let a = sa as u64;
            let half_a = a >> 1;
            let recip = if a == last_a {
                last_recip
            } else {
                let r = ((1u64 << 52) + a - 1) / a;
                last_a = a;
                last_recip = r;
                r
            };
            let cr = (((sr as u64 + half_a) * recip) >> 52) as u32;
            let cg = (((sg as u64 + half_a) * recip) >> 52) as u32;
            let cb = (((sb as u64 + half_a) * recip) >> 52) as u32;
            *out = (ca << 24) | (cr << 16) | (cg << 8) | cb;
        }
    }
}

/// Fused 3:2 (`1.5x`) opaque downscale across 1 source row (`r0.len() == out_row.len() / 2 * 3`).
/// Maps each 3 source pixels `[p0, p1, p2]` to `[p0, avg(p1, p2)]`.
/// Returns `true` iff every input pixel in `r0` had `alpha == 0xFF`.
#[inline]
pub(crate) fn downsample_opaque_3_to_2_h1(r0: &[u32], out_row: &mut [u32]) -> bool {
    let w = out_row.len();
    debug_assert_eq!(w % 2, 0);
    debug_assert_eq!(r0.len(), (w / 2) * 3);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and lengths match 3:2.
        return unsafe { neon::downsample_opaque_3_to_2_h1(r0, out_row) };
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and lengths match 3:2.
        return unsafe { x86::downsample_opaque_3_to_2_h1_sse2(r0, out_row) };
    }

    #[allow(unreachable_code)]
    downsample_opaque_3_to_2_h1_scalar(r0, out_row)
}

#[inline]
pub(crate) fn downsample_opaque_3_to_2_h1_scalar(r0: &[u32], out_row: &mut [u32]) -> bool {
    let mut all_a = 0xFF00_0000u32;
    for (s, d) in r0.chunks_exact(3).zip(out_row.chunks_exact_mut(2)) {
        let (p0, p1, p2) = (s[0], s[1], s[2]);
        all_a &= p0 & p1 & p2;
        d[0] = p0;
        d[1] = (p1 | p2) - (((p1 ^ p2) & 0xFEFE_FEFE) >> 1);
    }
    (all_a >> 24) == 0xFF
}

/// Fused 3:2 (`1.5x`) opaque downscale across 2 source rows (`r0.len() == r1.len() == out_row.len() / 2 * 3`).
/// Maps each 3x2 source block to `[avg(r0[0], r1[0]), avg(r0[1], r0[2], r1[1], r1[2])]`.
/// Returns `true` iff every input pixel in both rows had `alpha == 0xFF`.
#[inline]
pub(crate) fn downsample_opaque_3_to_2_h2(r0: &[u32], r1: &[u32], out_row: &mut [u32]) -> bool {
    let w = out_row.len();
    debug_assert_eq!(w % 2, 0);
    debug_assert_eq!(r0.len(), (w / 2) * 3);
    debug_assert_eq!(r1.len(), (w / 2) * 3);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and lengths match 3:2.
        return unsafe { neon::downsample_opaque_3_to_2_h2(r0, r1, out_row) };
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and lengths match 3:2.
        return unsafe { x86::downsample_opaque_3_to_2_h2_sse2(r0, r1, out_row) };
    }

    #[allow(unreachable_code)]
    downsample_opaque_3_to_2_h2_scalar(r0, r1, out_row)
}

#[inline]
pub(crate) fn downsample_opaque_3_to_2_h2_scalar(
    r0: &[u32],
    r1: &[u32],
    out_row: &mut [u32],
) -> bool {
    let mut all_a = 0xFF00_0000u32;
    for ((s0, s1), d) in r0
        .chunks_exact(3)
        .zip(r1.chunks_exact(3))
        .zip(out_row.chunks_exact_mut(2))
    {
        let (a0, a1, a2) = (s0[0], s0[1], s0[2]);
        let (b0, b1, b2) = (s1[0], s1[1], s1[2]);
        all_a &= a0 & a1 & a2 & b0 & b1 & b2;
        d[0] = (a0 | b0) - (((a0 ^ b0) & 0xFEFE_FEFE) >> 1);
        let rb = (a1 & 0x00FF_00FF)
            + (a2 & 0x00FF_00FF)
            + (b1 & 0x00FF_00FF)
            + (b2 & 0x00FF_00FF)
            + 0x0002_0002;
        let g = (a1 & 0x0000_FF00)
            + (a2 & 0x0000_FF00)
            + (b1 & 0x0000_FF00)
            + (b2 & 0x0000_FF00)
            + 0x0000_0200;
        d[1] = 0xFF00_0000 | ((rb >> 2) & 0x00FF_00FF) | ((g >> 2) & 0x0000_FF00);
    }
    (all_a >> 24) == 0xFF
}

/// Fused 3:2 (`1.5x`) alpha-weighted downscale across 1 source row.
#[inline]
pub(crate) fn downsample_alpha_3_to_2_h1(r0: &[u32], out_row: &mut [u32]) {
    let w = out_row.len();
    debug_assert_eq!(w % 2, 0);
    debug_assert_eq!(r0.len(), (w / 2) * 3);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and lengths match 3:2.
        unsafe { neon::downsample_alpha_3_to_2_h1(r0, out_row) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and lengths match 3:2.
        unsafe { x86::downsample_alpha_3_to_2_h1_sse2(r0, out_row) };
        return;
    }

    #[allow(unreachable_code)]
    downsample_alpha_3_to_2_h1_scalar(r0, out_row);
}

#[inline]
pub(crate) fn downsample_alpha_3_to_2_h1_scalar(r0: &[u32], out_row: &mut [u32]) {
    for (s, d) in r0.chunks_exact(3).zip(out_row.chunks_exact_mut(2)) {
        let p0 = s[0];
        d[0] = if (p0 >> 24) == 0 { 0 } else { p0 };
        let (p1, p2) = (s[1], s[2]);
        let a1 = p1 >> 24;
        let a2 = p2 >> 24;
        let sa = a1 + a2;
        if sa == 0 {
            d[1] = 0;
        } else {
            let rb1 = (p1 & 0x00FF_00FF) * a1;
            let rb2 = (p2 & 0x00FF_00FF) * a2;
            let sr = (rb1 >> 16) + (rb2 >> 16);
            let sb = (rb1 & 0xFFFF) + (rb2 & 0xFFFF);
            let sg = ((p1 >> 8) & 0xFF) * a1 + ((p2 >> 8) & 0xFF) * a2;
            let ca = (sa + 1) >> 1;
            let a = sa as u64;
            let half_a = a >> 1;
            let recip = ((1u64 << 52) + a - 1) / a;
            let cr = (((sr as u64 + half_a) * recip) >> 52) as u32;
            let cg = (((sg as u64 + half_a) * recip) >> 52) as u32;
            let cb = (((sb as u64 + half_a) * recip) >> 52) as u32;
            d[1] = (ca << 24) | (cr << 16) | (cg << 8) | cb;
        }
    }
}

/// Fused 3:2 (`1.5x`) alpha-weighted downscale across 2 source rows.
#[inline]
pub(crate) fn downsample_alpha_3_to_2_h2(r0: &[u32], r1: &[u32], out_row: &mut [u32]) {
    let w = out_row.len();
    debug_assert_eq!(w % 2, 0);
    debug_assert_eq!(r0.len(), (w / 2) * 3);
    debug_assert_eq!(r1.len(), (w / 2) * 3);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and lengths match 3:2.
        unsafe { neon::downsample_alpha_3_to_2_h2(r0, r1, out_row) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and lengths match 3:2.
        unsafe { x86::downsample_alpha_3_to_2_h2_sse2(r0, r1, out_row) };
        return;
    }

    #[allow(unreachable_code)]
    downsample_alpha_3_to_2_h2_scalar(r0, r1, out_row);
}

#[inline]
pub(crate) fn downsample_alpha_3_to_2_h2_scalar(r0: &[u32], r1: &[u32], out_row: &mut [u32]) {
    for ((s0, s1), d) in r0
        .chunks_exact(3)
        .zip(r1.chunks_exact(3))
        .zip(out_row.chunks_exact_mut(2))
    {
        // 1x2 column 0
        let (p0, p1) = (s0[0], s1[0]);
        let (a0, a1) = (p0 >> 24, p1 >> 24);
        let sa0 = a0 + a1;
        if sa0 == 0 {
            d[0] = 0;
        } else {
            let rb0 = (p0 & 0x00FF_00FF) * a0;
            let rb1 = (p1 & 0x00FF_00FF) * a1;
            let sr = (rb0 >> 16) + (rb1 >> 16);
            let sb = (rb0 & 0xFFFF) + (rb1 & 0xFFFF);
            let sg = ((p0 >> 8) & 0xFF) * a0 + ((p1 >> 8) & 0xFF) * a1;
            let ca = (sa0 + 1) >> 1;
            let a = sa0 as u64;
            let half_a = a >> 1;
            let recip = ((1u64 << 52) + a - 1) / a;
            let cr = (((sr as u64 + half_a) * recip) >> 52) as u32;
            let cg = (((sg as u64 + half_a) * recip) >> 52) as u32;
            let cb = (((sb as u64 + half_a) * recip) >> 52) as u32;
            d[0] = (ca << 24) | (cr << 16) | (cg << 8) | cb;
        }

        // 2x2 columns 1..3
        let (mut sa, mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32, 0u32);
        for p in [s0[1], s0[2], s1[1], s1[2]] {
            let pa = p >> 24;
            let rb_a = (p & 0x00FF_00FF) * pa;
            sa += pa;
            sr += rb_a >> 16;
            sg += ((p >> 8) & 0xFF) * pa;
            sb += rb_a & 0xFFFF;
        }
        if sa == 0 {
            d[1] = 0;
        } else {
            let ca = (sa + 2) >> 2;
            let a = sa as u64;
            let half_a = a >> 1;
            let recip = ((1u64 << 52) + a - 1) / a;
            let cr = (((sr as u64 + half_a) * recip) >> 52) as u32;
            let cg = (((sg as u64 + half_a) * recip) >> 52) as u32;
            let cb = (((sb as u64 + half_a) * recip) >> 52) as u32;
            d[1] = (ca << 24) | (cr << 16) | (cg << 8) | cb;
        }
    }
}

/// SIMD-accelerated `u32` alpha-weighted strip finalizer for uniform `n = bh * q`.
/// Caller guarantees `1 <= n <= 65_536` and every `strip_a[ox] <= 255 * n`.
#[inline]
pub(crate) fn finalize_alpha_uniform_u32(
    out_row: &mut [u32],
    strip_a: &[u32],
    strip_r: &[u32],
    strip_g: &[u32],
    strip_b: &[u32],
    n: u64,
) -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and slices share length `out_row.len()`.
        unsafe { neon::finalize_alpha_uniform_u32(out_row, strip_a, strip_r, strip_g, strip_b, n) };
        return true;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and slices share length `out_row.len()`.
        unsafe { x86::finalize_alpha_uniform_u32_sse2(out_row, strip_a, strip_r, strip_g, strip_b, n) };
        return true;
    }

    #[allow(unreachable_code)]
    {
        let _ = (out_row, strip_a, strip_r, strip_g, strip_b, n);
        false
    }
}

// ---------------------------------------------------------------------------
// SIMD rotation & view resampling helpers
// ---------------------------------------------------------------------------

/// Reverses `src` into `dst` (180° rotation). Caller guarantees `src.len() == dst.len()`.
#[inline]
pub(crate) fn reverse_u32s(src: &[u32], dst: &mut [u32]) {
    debug_assert_eq!(src.len(), dst.len());

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and `src.len() == dst.len()`.
        unsafe { neon::reverse_u32s(src, dst) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and `src.len() == dst.len()`.
        unsafe { x86::reverse_u32s_sse2(src, dst) };
        return;
    }

    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src.iter().rev()) {
        *d = s;
    }
}

/// 8x4 block 90° CW transpose-and-rotate for a strip of `tile_w` (multiple of 4) pixels.
/// Emits 32-byte contiguous store pairs per destination row.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rotate_90_cw_strip8(
    r0: &[u32],
    r1: &[u32],
    r2: &[u32],
    r3: &[u32],
    r4: &[u32],
    r5: &[u32],
    r6: &[u32],
    r7: &[u32],
    dst_band: &mut [u32],
    h: usize,
    dst_x: usize,
) {
    let tile_w = r0.len();
    debug_assert_eq!(tile_w % 4, 0);
    debug_assert!(tile_w == 0 || (tile_w - 1) * h + dst_x + 8 <= dst_band.len());

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and bounds were checked by caller.
        unsafe { neon::rotate_90_cw_strip8(r0, r1, r2, r3, r4, r5, r6, r7, dst_band, h, dst_x) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and bounds were checked by caller.
        unsafe {
            x86::rotate_90_cw_strip8_sse2(r0, r1, r2, r3, r4, r5, r6, r7, dst_band, h, dst_x);
        }
        return;
    }

    #[allow(unreachable_code)]
    {
        rotate_90_cw_strip4(r0, r1, r2, r3, dst_band, h, dst_x + 4);
        rotate_90_cw_strip4(r4, r5, r6, r7, dst_band, h, dst_x);
    }
}

/// 8x4 block 270° CW transpose-and-rotate for a strip of `tile_w` (multiple of 4) pixels.
/// Emits 32-byte contiguous store pairs per destination row.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rotate_270_cw_strip8(
    r0: &[u32],
    r1: &[u32],
    r2: &[u32],
    r3: &[u32],
    r4: &[u32],
    r5: &[u32],
    r6: &[u32],
    r7: &[u32],
    dst_band: &mut [u32],
    h: usize,
    y: usize,
) {
    let tile_w = r0.len();
    debug_assert_eq!(tile_w % 4, 0);
    debug_assert!(tile_w == 0 || (tile_w - 1) * h + y + 8 <= dst_band.len());

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and bounds were checked by caller.
        unsafe { neon::rotate_270_cw_strip8(r0, r1, r2, r3, r4, r5, r6, r7, dst_band, h, y) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and bounds were checked by caller.
        unsafe {
            x86::rotate_270_cw_strip8_sse2(r0, r1, r2, r3, r4, r5, r6, r7, dst_band, h, y);
        }
        return;
    }

    #[allow(unreachable_code)]
    {
        rotate_270_cw_strip4(r0, r1, r2, r3, dst_band, h, y);
        rotate_270_cw_strip4(r4, r5, r6, r7, dst_band, h, y + 4);
    }
}

/// 4x4 block 90° CW transpose-and-rotate for a strip of `tile_w` (multiple of 4) pixels.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rotate_90_cw_strip4(
    r0: &[u32],
    r1: &[u32],
    r2: &[u32],
    r3: &[u32],
    dst_band: &mut [u32],
    h: usize,
    dst_x: usize,
) {
    let tile_w = r0.len();
    debug_assert_eq!(tile_w % 4, 0);
    debug_assert_eq!(r1.len(), tile_w);
    debug_assert_eq!(r2.len(), tile_w);
    debug_assert_eq!(r3.len(), tile_w);
    debug_assert!(tile_w == 0 || (tile_w - 1) * h + dst_x + 4 <= dst_band.len());

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and bounds were checked by caller.
        unsafe { neon::rotate_90_cw_strip4(r0, r1, r2, r3, dst_band, h, dst_x) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and bounds were checked by caller.
        unsafe { x86::rotate_90_cw_strip4_sse2(r0, r1, r2, r3, dst_band, h, dst_x) };
        return;
    }

    #[allow(unreachable_code)]
    {
        let mut x_off = 0;
        while x_off < tile_w {
            let s0 = &r0[x_off..x_off + 4];
            let s1 = &r1[x_off..x_off + 4];
            let s2 = &r2[x_off..x_off + 4];
            let s3 = &r3[x_off..x_off + 4];
            let d0 = x_off * h + dst_x;
            dst_band[d0..d0 + 4].copy_from_slice(&[s3[0], s2[0], s1[0], s0[0]]);
            dst_band[d0 + h..d0 + h + 4].copy_from_slice(&[s3[1], s2[1], s1[1], s0[1]]);
            dst_band[d0 + 2 * h..d0 + 2 * h + 4].copy_from_slice(&[s3[2], s2[2], s1[2], s0[2]]);
            dst_band[d0 + 3 * h..d0 + 3 * h + 4].copy_from_slice(&[s3[3], s2[3], s1[3], s0[3]]);
            x_off += 4;
        }
    }
}

/// 4x4 block 270° CW transpose-and-rotate for a strip of `tile_w` (multiple of 4) pixels.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rotate_270_cw_strip4(
    r0: &[u32],
    r1: &[u32],
    r2: &[u32],
    r3: &[u32],
    dst_band: &mut [u32],
    h: usize,
    y: usize,
) {
    let tile_w = r0.len();
    debug_assert_eq!(tile_w % 4, 0);
    debug_assert_eq!(r1.len(), tile_w);
    debug_assert_eq!(r2.len(), tile_w);
    debug_assert_eq!(r3.len(), tile_w);
    debug_assert!(tile_w == 0 || (tile_w - 1) * h + y + 4 <= dst_band.len());

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and bounds were checked by caller.
        unsafe { neon::rotate_270_cw_strip4(r0, r1, r2, r3, dst_band, h, y) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and bounds were checked by caller.
        unsafe { x86::rotate_270_cw_strip4_sse2(r0, r1, r2, r3, dst_band, h, y) };
        return;
    }

    #[allow(unreachable_code)]
    {
        let mut x_off = 0;
        while x_off < tile_w {
            let s0 = &r0[x_off..x_off + 4];
            let s1 = &r1[x_off..x_off + 4];
            let s2 = &r2[x_off..x_off + 4];
            let s3 = &r3[x_off..x_off + 4];
            let d0 = (tile_w - x_off - 4) * h + y;
            dst_band[d0..d0 + 4].copy_from_slice(&[s0[3], s1[3], s2[3], s3[3]]);
            dst_band[d0 + h..d0 + h + 4].copy_from_slice(&[s0[2], s1[2], s2[2], s3[2]]);
            dst_band[d0 + 2 * h..d0 + 2 * h + 4].copy_from_slice(&[s0[1], s1[1], s2[1], s3[1]]);
            dst_band[d0 + 3 * h..d0 + 3 * h + 4].copy_from_slice(&[s0[0], s1[0], s2[0], s3[0]]);
            x_off += 4;
        }
    }
}

/// Nearest-neighbour horizontal resample for exact `3/4` ratio (`pct == 75`, `sw * 4 == w * 3`):
/// writes `dst.len()` pixels (`dst.len() % 12 == 0`, `src.len() >= dst.len() / 3 * 4`)
/// taking `[0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]` out of every 16 source pixels.
#[inline]
pub(crate) fn resample_row_3_of_4(src: &[u32], dst: &mut [u32]) {
    let groups = dst.len() / 12;
    debug_assert_eq!(dst.len(), groups * 12);
    debug_assert!(src.len() >= groups * 16);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and lengths are verified above.
        unsafe { neon::resample_row_3_of_4(src, dst) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and lengths are verified above.
        unsafe { x86::resample_row_3_of_4_sse2(src, dst) };
        return;
    }

    #[allow(unreachable_code)]
    for g in 0..groups {
        let s = &src[g * 16..g * 16 + 16];
        let d = &mut dst[g * 12..g * 12 + 12];
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
        d[3] = s[4];
        d[4] = s[5];
        d[5] = s[6];
        d[6] = s[8];
        d[7] = s[9];
        d[8] = s[10];
        d[9] = s[12];
        d[10] = s[13];
        d[11] = s[14];
    }
}

/// Nearest-neighbour horizontal resample for exact `3/2` ratio (`pct == 150`, `sw * 2 == w * 3`):
/// writes `dst.len()` pixels (`dst.len() % 12 == 0`, `src.len() >= dst.len() / 3 * 2`)
/// mapping 8 source pixels to `[0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7]`.
#[inline]
pub(crate) fn resample_row_3_of_2(src: &[u32], dst: &mut [u32]) {
    let groups = dst.len() / 12;
    debug_assert_eq!(dst.len(), groups * 12);
    debug_assert!(src.len() >= groups * 8);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and lengths are verified above.
        unsafe { neon::resample_row_3_of_2(src, dst) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and lengths are verified above.
        unsafe { x86::resample_row_3_of_2_sse2(src, dst) };
        return;
    }

    #[allow(unreachable_code)]
    for g in 0..groups {
        let s = &src[g * 8..g * 8 + 8];
        let d = &mut dst[g * 12..g * 12 + 12];
        d[0] = s[0];
        d[1] = s[0];
        d[2] = s[1];
        d[3] = s[2];
        d[4] = s[2];
        d[5] = s[3];
        d[6] = s[4];
        d[7] = s[4];
        d[8] = s[5];
        d[9] = s[6];
        d[10] = s[6];
        d[11] = s[7];
    }
}

/// Nearest-neighbour horizontal resample for exact `2x` zoom (`sw == 2 * w`):
/// duplicates each pixel in `src` twice into `dst` (`dst.len() == src.len() * 2`).
#[inline]
pub(crate) fn resample_row_x2(src: &[u32], dst: &mut [u32]) {
    debug_assert_eq!(dst.len(), src.len() * 2);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and `dst.len() == src.len() * 2`.
        unsafe { neon::resample_row_x2(src, dst) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and `dst.len() == src.len() * 2`.
        unsafe { x86::resample_row_x2_sse2(src, dst) };
        return;
    }

    #[allow(unreachable_code)]
    for (d, &s) in dst.chunks_exact_mut(2).zip(src.iter()) {
        d[0] = s;
        d[1] = s;
    }
}

/// Nearest-neighbour horizontal resample for exact `4x` zoom (`sw == 4 * w`):
/// duplicates each pixel in `src` four times into `dst` (`dst.len() == src.len() * 4`).
#[inline]
pub(crate) fn resample_row_x4(src: &[u32], dst: &mut [u32]) {
    debug_assert_eq!(dst.len(), src.len() * 4);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and `dst.len() == src.len() * 4`.
        unsafe { neon::resample_row_x4(src, dst) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and `dst.len() == src.len() * 4`.
        unsafe { x86::resample_row_x4_sse2(src, dst) };
        return;
    }

    #[allow(unreachable_code)]
    for (d, &s) in dst.chunks_exact_mut(4).zip(src.iter()) {
        d[0] = s;
        d[1] = s;
        d[2] = s;
        d[3] = s;
    }
}

/// Nearest-neighbour horizontal resample for exact `0.5x` zoom (`sw * 2 == w`):
/// takes every even pixel from `src` into `dst` (`src.len() >= dst.len() * 2`).
#[inline]
pub(crate) fn resample_row_half(src: &[u32], dst: &mut [u32]) {
    debug_assert!(src.len() >= dst.len() * 2);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and `src.len() >= dst.len() * 2`.
        unsafe { neon::resample_row_half(src, dst) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and `src.len() >= dst.len() * 2`.
        unsafe { x86::resample_row_half_sse2(src, dst) };
        return;
    }

    #[allow(unreachable_code)]
    for (d, s) in dst.iter_mut().zip(src.chunks_exact(2)) {
        *d = s[0];
    }
}

/// Nearest-neighbour horizontal resample for exact `0.25x` zoom (`sw * 4 == w`):
/// takes every fourth pixel from `src` into `dst` (`src.len() >= dst.len() * 4`).
#[inline]
pub(crate) fn resample_row_quarter(src: &[u32], dst: &mut [u32]) {
    debug_assert!(src.len() >= dst.len() * 4);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is enabled by target_feature and `src.len() >= dst.len() * 4`.
        unsafe { neon::resample_row_quarter(src, dst) };
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and `src.len() >= dst.len() * 4`.
        unsafe { x86::resample_row_quarter_sse2(src, dst) };
        return;
    }

    #[allow(unreachable_code)]
    for (d, s) in dst.iter_mut().zip(src.chunks_exact(4)) {
        *d = s[0];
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

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and slice lengths match.
        return unsafe { x86::accum_opaque_row_x4_sse2(row, strip_r, strip_g, strip_b) };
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

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and slice lengths match.
        return unsafe { x86::accum_opaque_row_x2_sse2(row, strip_r, strip_g, strip_b) };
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

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and slice lengths match.
        unsafe { x86::accum_alpha_row_x4_sse2(row, strip_a, strip_r, strip_g, strip_b) };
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

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    {
        // SAFETY: SSE2 is enabled by target_feature and slice lengths match.
        unsafe { x86::accum_alpha_row_x2_sse2(row, strip_a, strip_r, strip_g, strip_b) };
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
        accum_opaque_row_x4_scalar, downsample_alpha_2x2_scalar, downsample_alpha_3_to_2_h1_scalar,
        downsample_alpha_3_to_2_h2_scalar, downsample_alpha_4x4_scalar,
        downsample_opaque_2x2_scalar, downsample_opaque_3_to_2_h1_scalar,
        downsample_opaque_3_to_2_h2_scalar, downsample_opaque_4x4_scalar, expand_luma_scalar,
        expand_lumaa_scalar, expand_rgb_scalar, expand_rgba_scalar,
    };

    const RGBA_TO_BGRA: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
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

    /// Expand 16 RGB pixels per iteration backwards using non-overlapping
    /// `vld3q_u8` + `vst4q_u8` into `[B, G, R, 0xFF]`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn expand_rgb(buf: &mut [u8], count: usize) {
        let ptr = buf.as_mut_ptr();
        let mut rem = count;
        // SAFETY:
        // - For `rem >= 16`: after `rem -= 16`, `rem * 3 + 48 <= (rem + 16) * 4 <= count * 4 <= buf.len()`.
        //   `vld3q_u8` loads all 48 source bytes into registers before `vst4q_u8` stores 64 bytes.
        // - For `rem >= 8`: `rem * 3 + 24 <= (rem + 8) * 4 <= count * 4 <= buf.len()`.
        unsafe {
            let ff16 = vdupq_n_u8(0xFF);
            while rem >= 16 {
                rem -= 16;
                let rgb = vld3q_u8(ptr.add(rem * 3));
                vst4q_u8(ptr.add(rem * 4), uint8x16x4_t(rgb.2, rgb.1, rgb.0, ff16));
            }
            if rem >= 8 {
                rem -= 8;
                let rgb = vld3_u8(ptr.add(rem * 3));
                vst4_u8(
                    ptr.add(rem * 4),
                    uint8x8x4_t(rgb.2, rgb.1, rgb.0, vdup_n_u8(0xFF)),
                );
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

    /// Fused 4x4 opaque downscale: 8 output pixels (128 input pixels) per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn downsample_opaque_4x4(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        out_row: &mut [u32],
    ) -> bool {
        let w = out_row.len();
        let chunks = w / 8;
        let p0 = r0.as_ptr().cast::<u8>();
        let p1 = r1.as_ptr().cast::<u8>();
        let p2 = r2.as_ptr().cast::<u8>();
        let p3 = r3.as_ptr().cast::<u8>();
        let out_ptr = out_row.as_mut_ptr().cast::<u8>();

        // SAFETY: NEON is enabled by target_feature; `c < w / 8` guarantees
        // `c * 128 + 128 <= w * 16 == r{0..3}.len() * 4` and `c * 32 + 32 <= w * 4`.
        let mut opaque = unsafe {
            let mut all_a = vdupq_n_u8(0xFF);
            let ff8 = vdup_n_u8(0xFF);
            for c in 0..chunks {
                let off = c * 128;
                let a0 = vld4q_u8(p0.add(off));
                let a1 = vld4q_u8(p1.add(off));
                let a2 = vld4q_u8(p2.add(off));
                let a3 = vld4q_u8(p3.add(off));
                let b0 = vld4q_u8(p0.add(off + 64));
                let b1 = vld4q_u8(p1.add(off + 64));
                let b2 = vld4q_u8(p2.add(off + 64));
                let b3 = vld4q_u8(p3.add(off + 64));

                let alpha_l = vandq_u8(vandq_u8(a0.3, a1.3), vandq_u8(a2.3, a3.3));
                let alpha_r = vandq_u8(vandq_u8(b0.3, b1.3), vandq_u8(b2.3, b3.3));
                all_a = vandq_u8(all_a, vandq_u8(alpha_l, alpha_r));

                let bl = vaddq_u16(
                    vpadalq_u8(vpaddlq_u8(a0.0), a1.0),
                    vpadalq_u8(vpaddlq_u8(a2.0), a3.0),
                );
                let br = vaddq_u16(
                    vpadalq_u8(vpaddlq_u8(b0.0), b1.0),
                    vpadalq_u8(vpaddlq_u8(b2.0), b3.0),
                );
                let b8 = vrshrn_n_u16(vpaddq_u16(bl, br), 4);

                let gl = vaddq_u16(
                    vpadalq_u8(vpaddlq_u8(a0.1), a1.1),
                    vpadalq_u8(vpaddlq_u8(a2.1), a3.1),
                );
                let gr = vaddq_u16(
                    vpadalq_u8(vpaddlq_u8(b0.1), b1.1),
                    vpadalq_u8(vpaddlq_u8(b2.1), b3.1),
                );
                let g8 = vrshrn_n_u16(vpaddq_u16(gl, gr), 4);

                let rl = vaddq_u16(
                    vpadalq_u8(vpaddlq_u8(a0.2), a1.2),
                    vpadalq_u8(vpaddlq_u8(a2.2), a3.2),
                );
                let rr = vaddq_u16(
                    vpadalq_u8(vpaddlq_u8(b0.2), b1.2),
                    vpadalq_u8(vpaddlq_u8(b2.2), b3.2),
                );
                let r8 = vrshrn_n_u16(vpaddq_u16(rl, rr), 4);

                vst4_u8(out_ptr.add(c * 32), uint8x8x4_t(b8, g8, r8, ff8));
            }
            vminvq_u8(all_a) == 0xFF
        };
        let done = chunks * 8;
        if done < w {
            opaque &= downsample_opaque_4x4_scalar(
                &r0[done * 4..],
                &r1[done * 4..],
                &r2[done * 4..],
                &r3[done * 4..],
                &mut out_row[done..],
            );
        }
        opaque
    }

    /// Fused 2x2 opaque downscale: 8 output pixels (32 input pixels) per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn downsample_opaque_2x2(
        r0: &[u32],
        r1: &[u32],
        out_row: &mut [u32],
    ) -> bool {
        let w = out_row.len();
        let chunks = w / 8;
        let p0 = r0.as_ptr().cast::<u8>();
        let p1 = r1.as_ptr().cast::<u8>();
        let out_ptr = out_row.as_mut_ptr().cast::<u8>();

        // SAFETY: NEON is enabled by target_feature; `c < w / 8` guarantees
        // `c * 64 + 64 <= w * 8 == r{0,1}.len() * 4` and `c * 32 + 32 <= w * 4`.
        let mut opaque = unsafe {
            let mut all_a = vdupq_n_u8(0xFF);
            let ff8 = vdup_n_u8(0xFF);
            for c in 0..chunks {
                let off = c * 64;
                let v0 = vld4q_u8(p0.add(off));
                let v1 = vld4q_u8(p1.add(off));
                all_a = vandq_u8(all_a, vandq_u8(v0.3, v1.3));
                let b8 = vrshrn_n_u16(vpadalq_u8(vpaddlq_u8(v0.0), v1.0), 2);
                let g8 = vrshrn_n_u16(vpadalq_u8(vpaddlq_u8(v0.1), v1.1), 2);
                let r8 = vrshrn_n_u16(vpadalq_u8(vpaddlq_u8(v0.2), v1.2), 2);
                vst4_u8(out_ptr.add(c * 32), uint8x8x4_t(b8, g8, r8, ff8));
            }
            vminvq_u8(all_a) == 0xFF
        };
        let done = chunks * 8;
        if done < w {
            opaque &= downsample_opaque_2x2_scalar(
                &r0[done * 2..],
                &r1[done * 2..],
                &mut out_row[done..],
            );
        }
        opaque
    }

    /// Pack 4 alpha-weighted pixels with `a32 <= 4080` (`n = 4` or `16`) using
    /// exact IEEE-754 `f32` biased reciprocal `(1 + 2^-22) / a` (bit-exact for
    /// all `1 <= a <= 4080` and `0 <= ch <= 255 * a`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pack_alpha4_f32<const SHIFT: i32>(
        a32: uint32x4_t,
        r32: uint32x4_t,
        g32: uint32x4_t,
        b32: uint32x4_t,
        half_n: uint32x4_t,
        zero: uint32x4_t,
        one_u32: uint32x4_t,
        recip_num: float32x4_t,
    ) -> uint32x4_t {
        // SAFETY: NEON is enabled by target_feature.
        unsafe {
            let ca = vshrq_n_u32::<SHIFT>(vaddq_u32(a32, half_n));
            let half_a = vshrq_n_u32::<1>(a32);
            let nonzero = vcgtq_u32(a32, zero);
            let a_safe = vbslq_u32(nonzero, a32, one_u32);
            let inv_a = vdivq_f32(recip_num, vcvtq_f32_u32(a_safe));

            let cr = vcvtq_u32_f32(vmulq_f32(vcvtq_f32_u32(vaddq_u32(r32, half_a)), inv_a));
            let cg = vcvtq_u32_f32(vmulq_f32(vcvtq_f32_u32(vaddq_u32(g32, half_a)), inv_a));
            let cb = vcvtq_u32_f32(vmulq_f32(vcvtq_f32_u32(vaddq_u32(b32, half_a)), inv_a));

            let argb = vorrq_u32(
                vorrq_u32(vshlq_n_u32::<24>(ca), vshlq_n_u32::<16>(cr)),
                vorrq_u32(vshlq_n_u32::<8>(cg), cb),
            );
            vandq_u32(argb, nonzero)
        }
    }

    /// Fused 4x4 alpha-weighted downscale: 4 output pixels (64 input pixels) per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn downsample_alpha_4x4(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        out_row: &mut [u32],
    ) {
        let w = out_row.len();
        let chunks = w / 4;
        let p0 = r0.as_ptr().cast::<u8>();
        let p1 = r1.as_ptr().cast::<u8>();
        let p2 = r2.as_ptr().cast::<u8>();
        let p3 = r3.as_ptr().cast::<u8>();
        let out_ptr = out_row.as_mut_ptr();

        // SAFETY: NEON is enabled; `c < w / 4` guarantees `c * 64 + 64 <= w * 16` and `c * 4 + 4 <= w`.
        unsafe {
            let half_n = vdupq_n_u32(8);
            let zero = vdupq_n_u32(0);
            let one_u32 = vdupq_n_u32(1);
            // `1.0 + 2^-22`: exact across all `1 <= a <= 4080`, `0 <= num <= 255*a + a/2`.
            let recip_num = vdupq_n_f32(f32::from_bits(0x3F80_0002));
            for c in 0..chunks {
                let off = c * 64;
                let v0 = vld4q_u8(p0.add(off));
                let v1 = vld4q_u8(p1.add(off));
                let v2 = vld4q_u8(p2.add(off));
                let v3 = vld4q_u8(p3.add(off));

                let a01 = vpadalq_u8(vpaddlq_u8(v0.3), v1.3);
                let a23 = vpadalq_u8(vpaddlq_u8(v2.3), v3.3);
                let a32 = vpaddlq_u16(vaddq_u16(a01, a23));

                let a0_lo = vget_low_u8(v0.3);
                let a0_hi = vget_high_u8(v0.3);
                let a1_lo = vget_low_u8(v1.3);
                let a1_hi = vget_high_u8(v1.3);
                let a2_lo = vget_low_u8(v2.3);
                let a2_hi = vget_high_u8(v2.3);
                let a3_lo = vget_low_u8(v3.3);
                let a3_hi = vget_high_u8(v3.3);

                let b_lo = vpadalq_u16(
                    vpadalq_u16(
                        vpadalq_u16(
                            vpaddlq_u16(vmull_u8(vget_low_u8(v0.0), a0_lo)),
                            vmull_u8(vget_low_u8(v1.0), a1_lo),
                        ),
                        vmull_u8(vget_low_u8(v2.0), a2_lo),
                    ),
                    vmull_u8(vget_low_u8(v3.0), a3_lo),
                );
                let b_hi = vpadalq_u16(
                    vpadalq_u16(
                        vpadalq_u16(
                            vpaddlq_u16(vmull_u8(vget_high_u8(v0.0), a0_hi)),
                            vmull_u8(vget_high_u8(v1.0), a1_hi),
                        ),
                        vmull_u8(vget_high_u8(v2.0), a2_hi),
                    ),
                    vmull_u8(vget_high_u8(v3.0), a3_hi),
                );
                let b32 = vpaddq_u32(b_lo, b_hi);

                let g_lo = vpadalq_u16(
                    vpadalq_u16(
                        vpadalq_u16(
                            vpaddlq_u16(vmull_u8(vget_low_u8(v0.1), a0_lo)),
                            vmull_u8(vget_low_u8(v1.1), a1_lo),
                        ),
                        vmull_u8(vget_low_u8(v2.1), a2_lo),
                    ),
                    vmull_u8(vget_low_u8(v3.1), a3_lo),
                );
                let g_hi = vpadalq_u16(
                    vpadalq_u16(
                        vpadalq_u16(
                            vpaddlq_u16(vmull_u8(vget_high_u8(v0.1), a0_hi)),
                            vmull_u8(vget_high_u8(v1.1), a1_hi),
                        ),
                        vmull_u8(vget_high_u8(v2.1), a2_hi),
                    ),
                    vmull_u8(vget_high_u8(v3.1), a3_hi),
                );
                let g32 = vpaddq_u32(g_lo, g_hi);

                let r_lo = vpadalq_u16(
                    vpadalq_u16(
                        vpadalq_u16(
                            vpaddlq_u16(vmull_u8(vget_low_u8(v0.2), a0_lo)),
                            vmull_u8(vget_low_u8(v1.2), a1_lo),
                        ),
                        vmull_u8(vget_low_u8(v2.2), a2_lo),
                    ),
                    vmull_u8(vget_low_u8(v3.2), a3_lo),
                );
                let r_hi = vpadalq_u16(
                    vpadalq_u16(
                        vpadalq_u16(
                            vpaddlq_u16(vmull_u8(vget_high_u8(v0.2), a0_hi)),
                            vmull_u8(vget_high_u8(v1.2), a1_hi),
                        ),
                        vmull_u8(vget_high_u8(v2.2), a2_hi),
                    ),
                    vmull_u8(vget_high_u8(v3.2), a3_hi),
                );
                let r32 = vpaddq_u32(r_lo, r_hi);

                let px = pack_alpha4_f32::<4>(a32, r32, g32, b32, half_n, zero, one_u32, recip_num);
                vst1q_u32(out_ptr.add(c * 4), px);
            }
        }
        let done = chunks * 4;
        if done < w {
            downsample_alpha_4x4_scalar(
                &r0[done * 4..],
                &r1[done * 4..],
                &r2[done * 4..],
                &r3[done * 4..],
                &mut out_row[done..],
            );
        }
    }

    /// Fused 2x2 alpha-weighted downscale: 8 output pixels (32 input pixels) per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn downsample_alpha_2x2(r0: &[u32], r1: &[u32], out_row: &mut [u32]) {
        let w = out_row.len();
        let chunks = w / 8;
        let p0 = r0.as_ptr().cast::<u8>();
        let p1 = r1.as_ptr().cast::<u8>();
        let out_ptr = out_row.as_mut_ptr();

        // SAFETY: NEON is enabled; `c < w / 8` guarantees `c * 64 + 64 <= w * 8` and `c * 8 + 8 <= w`.
        unsafe {
            let half_n = vdupq_n_u32(2);
            let zero = vdupq_n_u32(0);
            let one_u32 = vdupq_n_u32(1);
            let recip_num = vdupq_n_f32(f32::from_bits(0x3F80_0002));
            for c in 0..chunks {
                let off = c * 64;
                let v0 = vld4q_u8(p0.add(off));
                let v1 = vld4q_u8(p1.add(off));

                let a16 = vpadalq_u8(vpaddlq_u8(v0.3), v1.3);
                let a_lo32 = vmovl_u16(vget_low_u16(a16));
                let a_hi32 = vmovl_high_u16(a16);

                let a0_lo = vget_low_u8(v0.3);
                let a0_hi = vget_high_u8(v0.3);
                let a1_lo = vget_low_u8(v1.3);
                let a1_hi = vget_high_u8(v1.3);

                let b_lo = vpadalq_u16(
                    vpaddlq_u16(vmull_u8(vget_low_u8(v0.0), a0_lo)),
                    vmull_u8(vget_low_u8(v1.0), a1_lo),
                );
                let b_hi = vpadalq_u16(
                    vpaddlq_u16(vmull_u8(vget_high_u8(v0.0), a0_hi)),
                    vmull_u8(vget_high_u8(v1.0), a1_hi),
                );
                let g_lo = vpadalq_u16(
                    vpaddlq_u16(vmull_u8(vget_low_u8(v0.1), a0_lo)),
                    vmull_u8(vget_low_u8(v1.1), a1_lo),
                );
                let g_hi = vpadalq_u16(
                    vpaddlq_u16(vmull_u8(vget_high_u8(v0.1), a0_hi)),
                    vmull_u8(vget_high_u8(v1.1), a1_hi),
                );
                let r_lo = vpadalq_u16(
                    vpaddlq_u16(vmull_u8(vget_low_u8(v0.2), a0_lo)),
                    vmull_u8(vget_low_u8(v1.2), a1_lo),
                );
                let r_hi = vpadalq_u16(
                    vpaddlq_u16(vmull_u8(vget_high_u8(v0.2), a0_hi)),
                    vmull_u8(vget_high_u8(v1.2), a1_hi),
                );

                let px0 = pack_alpha4_f32::<2>(
                    a_lo32, r_lo, g_lo, b_lo, half_n, zero, one_u32, recip_num,
                );
                let px1 = pack_alpha4_f32::<2>(
                    a_hi32, r_hi, g_hi, b_hi, half_n, zero, one_u32, recip_num,
                );
                vst1q_u32(out_ptr.add(c * 8), px0);
                vst1q_u32(out_ptr.add(c * 8 + 4), px1);
            }
        }
        let done = chunks * 8;
        if done < w {
            downsample_alpha_2x2_scalar(&r0[done * 2..], &r1[done * 2..], &mut out_row[done..]);
        }
    }

    const D32_A_LO: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19];
    const D32_B_LO: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23];
    const D32_A_HI: [u8; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27];
    const D32_B_HI: [u8; 16] = [8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23, 28, 29, 30, 31];

    /// Fused 3:2 opaque downscale on 1 row: 12 src -> 8 dst pixels per iter using `vrhaddq_u8`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn downsample_opaque_3_to_2_h1(r0: &[u32], out_row: &mut [u32]) -> bool {
        let w = out_row.len();
        let chunks = w / 8;
        let sp = r0.as_ptr().cast::<u8>();
        let dp = out_row.as_mut_ptr().cast::<u8>();

        // SAFETY: `c < w / 8` guarantees `c * 48 + 48 <= r0.len() * 4` and `c * 32 + 32 <= w * 4`.
        let mut opaque = unsafe {
            let ta_lo = vld1q_u8(D32_A_LO.as_ptr());
            let tb_lo = vld1q_u8(D32_B_LO.as_ptr());
            let ta_hi = vld1q_u8(D32_A_HI.as_ptr());
            let tb_hi = vld1q_u8(D32_B_HI.as_ptr());
            let mut all_a = vdupq_n_u32(0xFF00_0000);
            for c in 0..chunks {
                let s = sp.add(c * 48);
                let d = dp.add(c * 32);
                let v0 = vld1q_u8(s);
                let v1 = vld1q_u8(s.add(16));
                let v2 = vld1q_u8(s.add(32));
                all_a = vandq_u32(
                    all_a,
                    vandq_u32(
                        vandq_u32(vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1)),
                        vreinterpretq_u32_u8(v2),
                    ),
                );
                let a0 = vqtbl2q_u8(uint8x16x2_t(v0, v1), ta_lo);
                let b0 = vqtbl2q_u8(uint8x16x2_t(v0, v1), tb_lo);
                let a1 = vqtbl2q_u8(uint8x16x2_t(v1, v2), ta_hi);
                let b1 = vqtbl2q_u8(uint8x16x2_t(v1, v2), tb_hi);
                vst1q_u8(d, vrhaddq_u8(a0, b0));
                vst1q_u8(d.add(16), vrhaddq_u8(a1, b1));
            }
            (vminvq_u32(all_a) >> 24) == 0xFF
        };
        let done = chunks * 8;
        if done < w {
            opaque &= downsample_opaque_3_to_2_h1_scalar(&r0[(done / 2) * 3..], &mut out_row[done..]);
        }
        opaque
    }

    /// Fused 3:2 opaque downscale on 2 rows: 12x2 src -> 8 dst pixels per iter.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn downsample_opaque_3_to_2_h2(
        r0: &[u32],
        r1: &[u32],
        out_row: &mut [u32],
    ) -> bool {
        let w = out_row.len();
        let chunks = w / 8;
        let sp0 = r0.as_ptr().cast::<u8>();
        let sp1 = r1.as_ptr().cast::<u8>();
        let dp = out_row.as_mut_ptr().cast::<u8>();

        // SAFETY: `c < w / 8` guarantees `c * 48 + 48 <= r{0,1}.len() * 4` and `c * 32 + 32 <= w * 4`.
        let mut opaque = unsafe {
            let ta_lo = vld1q_u8(D32_A_LO.as_ptr());
            let tb_lo = vld1q_u8(D32_B_LO.as_ptr());
            let ta_hi = vld1q_u8(D32_A_HI.as_ptr());
            let tb_hi = vld1q_u8(D32_B_HI.as_ptr());
            let mut all_a = vdupq_n_u32(0xFF00_0000);
            for c in 0..chunks {
                let s0 = sp0.add(c * 48);
                let s1 = sp1.add(c * 48);
                let d = dp.add(c * 32);
                let p00 = vld1q_u8(s0);
                let p01 = vld1q_u8(s0.add(16));
                let p02 = vld1q_u8(s0.add(32));
                let p10 = vld1q_u8(s1);
                let p11 = vld1q_u8(s1.add(16));
                let p12 = vld1q_u8(s1.add(32));
                let m0 = vandq_u32(
                    vandq_u32(vreinterpretq_u32_u8(p00), vreinterpretq_u32_u8(p01)),
                    vreinterpretq_u32_u8(p02),
                );
                let m1 = vandq_u32(
                    vandq_u32(vreinterpretq_u32_u8(p10), vreinterpretq_u32_u8(p11)),
                    vreinterpretq_u32_u8(p12),
                );
                all_a = vandq_u32(all_a, vandq_u32(m0, m1));

                let a0_lo = vqtbl2q_u8(uint8x16x2_t(p00, p01), ta_lo);
                let b0_lo = vqtbl2q_u8(uint8x16x2_t(p00, p01), tb_lo);
                let a1_lo = vqtbl2q_u8(uint8x16x2_t(p10, p11), ta_lo);
                let b1_lo = vqtbl2q_u8(uint8x16x2_t(p10, p11), tb_lo);
                let sum0_lo = vaddq_u16(
                    vaddl_u8(vget_low_u8(a0_lo), vget_low_u8(b0_lo)),
                    vaddl_u8(vget_low_u8(a1_lo), vget_low_u8(b1_lo)),
                );
                let sum0_hi = vaddq_u16(vaddl_high_u8(a0_lo, b0_lo), vaddl_high_u8(a1_lo, b1_lo));
                vst1q_u8(
                    d,
                    vcombine_u8(vrshrn_n_u16::<2>(sum0_lo), vrshrn_n_u16::<2>(sum0_hi)),
                );

                let a0_hi = vqtbl2q_u8(uint8x16x2_t(p01, p02), ta_hi);
                let b0_hi = vqtbl2q_u8(uint8x16x2_t(p01, p02), tb_hi);
                let a1_hi = vqtbl2q_u8(uint8x16x2_t(p11, p12), ta_hi);
                let b1_hi = vqtbl2q_u8(uint8x16x2_t(p11, p12), tb_hi);
                let sum1_lo = vaddq_u16(
                    vaddl_u8(vget_low_u8(a0_hi), vget_low_u8(b0_hi)),
                    vaddl_u8(vget_low_u8(a1_hi), vget_low_u8(b1_hi)),
                );
                let sum1_hi = vaddq_u16(vaddl_high_u8(a0_hi, b0_hi), vaddl_high_u8(a1_hi, b1_hi));
                vst1q_u8(
                    d.add(16),
                    vcombine_u8(vrshrn_n_u16::<2>(sum1_lo), vrshrn_n_u16::<2>(sum1_hi)),
                );
            }
            (vminvq_u32(all_a) >> 24) == 0xFF
        };
        let done = chunks * 8;
        if done < w {
            opaque &= downsample_opaque_3_to_2_h2_scalar(
                &r0[(done / 2) * 3..],
                &r1[(done / 2) * 3..],
                &mut out_row[done..],
            );
        }
        opaque
    }

    #[inline(always)]
    unsafe fn accum_px4_pair(
        a_bytes: uint8x16_t,
        b_bytes: uint8x16_t,
        mask_ff: uint32x4_t,
    ) -> (uint32x4_t, uint32x4_t, uint32x4_t, uint32x4_t) {
        // SAFETY: NEON is enabled by target_feature.
        unsafe {
            let va = vreinterpretq_u32_u8(a_bytes);
            let vb = vreinterpretq_u32_u8(b_bytes);
            let aa = vshrq_n_u32::<24>(va);
            let ab = vshrq_n_u32::<24>(vb);
            let ra = vandq_u32(vshrq_n_u32::<16>(va), mask_ff);
            let rb = vandq_u32(vshrq_n_u32::<16>(vb), mask_ff);
            let ga = vandq_u32(vshrq_n_u32::<8>(va), mask_ff);
            let gb = vandq_u32(vshrq_n_u32::<8>(vb), mask_ff);
            let ba = vandq_u32(va, mask_ff);
            let bb = vandq_u32(vb, mask_ff);
            (
                vaddq_u32(aa, ab),
                vmlaq_u32(vmulq_u32(ra, aa), rb, ab),
                vmlaq_u32(vmulq_u32(ga, aa), gb, ab),
                vmlaq_u32(vmulq_u32(ba, aa), bb, ab),
            )
        }
    }

    /// Fused 3:2 alpha-weighted downscale on 1 row: 12 src -> 8 dst pixels per iter.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn downsample_alpha_3_to_2_h1(r0: &[u32], out_row: &mut [u32]) {
        let w = out_row.len();
        let chunks = w / 8;
        let sp = r0.as_ptr().cast::<u8>();
        let dp = out_row.as_mut_ptr();

        // SAFETY: `c < w / 8` guarantees `c * 48 + 48 <= r0.len() * 4` and `c * 8 + 8 <= w`.
        unsafe {
            let ta_lo = vld1q_u8(D32_A_LO.as_ptr());
            let tb_lo = vld1q_u8(D32_B_LO.as_ptr());
            let ta_hi = vld1q_u8(D32_A_HI.as_ptr());
            let tb_hi = vld1q_u8(D32_B_HI.as_ptr());
            let mask_ff = vdupq_n_u32(0xFF);
            let half_n = vdupq_n_u32(1);
            let zero = vdupq_n_u32(0);
            let one_u32 = vdupq_n_u32(1);
            let recip_num = vdupq_n_f32(f32::from_bits(0x3F80_0002));
            for c in 0..chunks {
                let s = sp.add(c * 48);
                let v0 = vld1q_u8(s);
                let v1 = vld1q_u8(s.add(16));
                let v2 = vld1q_u8(s.add(32));

                let (sa0, sr0, sg0, sb0) = accum_px4_pair(
                    vqtbl2q_u8(uint8x16x2_t(v0, v1), ta_lo),
                    vqtbl2q_u8(uint8x16x2_t(v0, v1), tb_lo),
                    mask_ff,
                );
                let (sa1, sr1, sg1, sb1) = accum_px4_pair(
                    vqtbl2q_u8(uint8x16x2_t(v1, v2), ta_hi),
                    vqtbl2q_u8(uint8x16x2_t(v1, v2), tb_hi),
                    mask_ff,
                );
                let px0 = pack_alpha4_f32::<1>(sa0, sr0, sg0, sb0, half_n, zero, one_u32, recip_num);
                let px1 = pack_alpha4_f32::<1>(sa1, sr1, sg1, sb1, half_n, zero, one_u32, recip_num);
                vst1q_u32(dp.add(c * 8), px0);
                vst1q_u32(dp.add(c * 8 + 4), px1);
            }
        }
        let done = chunks * 8;
        if done < w {
            downsample_alpha_3_to_2_h1_scalar(&r0[(done / 2) * 3..], &mut out_row[done..]);
        }
    }

    /// Fused 3:2 alpha-weighted downscale on 2 rows: 12x2 src -> 8 dst pixels per iter.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn downsample_alpha_3_to_2_h2(
        r0: &[u32],
        r1: &[u32],
        out_row: &mut [u32],
    ) {
        let w = out_row.len();
        let chunks = w / 8;
        let sp0 = r0.as_ptr().cast::<u8>();
        let sp1 = r1.as_ptr().cast::<u8>();
        let dp = out_row.as_mut_ptr();

        // SAFETY: `c < w / 8` guarantees `c * 48 + 48 <= r{0,1}.len() * 4` and `c * 8 + 8 <= w`.
        unsafe {
            let ta_lo = vld1q_u8(D32_A_LO.as_ptr());
            let tb_lo = vld1q_u8(D32_B_LO.as_ptr());
            let ta_hi = vld1q_u8(D32_A_HI.as_ptr());
            let tb_hi = vld1q_u8(D32_B_HI.as_ptr());
            let mask_ff = vdupq_n_u32(0xFF);
            let half_n = vdupq_n_u32(2);
            let zero = vdupq_n_u32(0);
            let one_u32 = vdupq_n_u32(1);
            let recip_num = vdupq_n_f32(f32::from_bits(0x3F80_0002));
            for c in 0..chunks {
                let s0 = sp0.add(c * 48);
                let s1 = sp1.add(c * 48);
                let p00 = vld1q_u8(s0);
                let p01 = vld1q_u8(s0.add(16));
                let p02 = vld1q_u8(s0.add(32));
                let p10 = vld1q_u8(s1);
                let p11 = vld1q_u8(s1.add(16));
                let p12 = vld1q_u8(s1.add(32));

                let (a00, r00, g00, b00) = accum_px4_pair(
                    vqtbl2q_u8(uint8x16x2_t(p00, p01), ta_lo),
                    vqtbl2q_u8(uint8x16x2_t(p00, p01), tb_lo),
                    mask_ff,
                );
                let (a10, r10, g10, b10) = accum_px4_pair(
                    vqtbl2q_u8(uint8x16x2_t(p10, p11), ta_lo),
                    vqtbl2q_u8(uint8x16x2_t(p10, p11), tb_lo),
                    mask_ff,
                );
                let px0 = pack_alpha4_f32::<2>(
                    vaddq_u32(a00, a10),
                    vaddq_u32(r00, r10),
                    vaddq_u32(g00, g10),
                    vaddq_u32(b00, b10),
                    half_n,
                    zero,
                    one_u32,
                    recip_num,
                );

                let (a01, r01, g01, b01) = accum_px4_pair(
                    vqtbl2q_u8(uint8x16x2_t(p01, p02), ta_hi),
                    vqtbl2q_u8(uint8x16x2_t(p01, p02), tb_hi),
                    mask_ff,
                );
                let (a11, r11, g11, b11) = accum_px4_pair(
                    vqtbl2q_u8(uint8x16x2_t(p11, p12), ta_hi),
                    vqtbl2q_u8(uint8x16x2_t(p11, p12), tb_hi),
                    mask_ff,
                );
                let px1 = pack_alpha4_f32::<2>(
                    vaddq_u32(a01, a11),
                    vaddq_u32(r01, r11),
                    vaddq_u32(g01, g11),
                    vaddq_u32(b01, b11),
                    half_n,
                    zero,
                    one_u32,
                    recip_num,
                );
                vst1q_u32(dp.add(c * 8), px0);
                vst1q_u32(dp.add(c * 8 + 4), px1);
            }
        }
        let done = chunks * 8;
        if done < w {
            downsample_alpha_3_to_2_h2_scalar(
                &r0[(done / 2) * 3..],
                &r1[(done / 2) * 3..],
                &mut out_row[done..],
            );
        }
    }

    /// Vectorized `f64` alpha-weighted strip finalizer (2 pixels/iter), exact
    /// for all `1 <= n <= 65_536` and `0 <= a <= 255 * n < 2^24`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn finalize_alpha_uniform_u32(
        out_row: &mut [u32],
        strip_a: &[u32],
        strip_r: &[u32],
        strip_g: &[u32],
        strip_b: &[u32],
        n: u64,
    ) {
        let w = out_row.len();
        let pa = strip_a.as_ptr();
        let pr = strip_r.as_ptr();
        let pg = strip_g.as_ptr();
        let pb = strip_b.as_ptr();
        let out_ptr = out_row.as_mut_ptr();
        // `1.0 + 2^-40`: 20+ bits of margin on both sides across all `a < 2^24`.
        let bias = f64::from_bits(0x3FF0_0000_0000_1000);
        let mut i = 0usize;

        // SAFETY: NEON is enabled; `i + 2 <= w` keeps all 2-element loads/stores within slice bounds.
        unsafe {
            let one_bias = vdupq_n_f64(bias);
            let inv_n = vdupq_n_f64(bias / (n as f64));
            let half_n = vdupq_n_u64(n >> 1);
            let zero64 = vdupq_n_u64(0);
            let one64 = vdupq_n_u64(1);
            while i + 2 <= w {
                let a64 = vmovl_u32(vld1_u32(pa.add(i)));
                let r64 = vmovl_u32(vld1_u32(pr.add(i)));
                let g64 = vmovl_u32(vld1_u32(pg.add(i)));
                let b64 = vmovl_u32(vld1_u32(pb.add(i)));

                let nonzero = vcgtq_u64(a64, zero64);
                let a_safe = vbslq_u64(nonzero, a64, one64);
                let inv_a = vdivq_f64(one_bias, vcvtq_f64_u64(a_safe));
                let half_a = vshrq_n_u64::<1>(a64);

                let ca = vcvtq_u64_f64(vmulq_f64(vcvtq_f64_u64(vaddq_u64(a64, half_n)), inv_n));
                let cr = vcvtq_u64_f64(vmulq_f64(vcvtq_f64_u64(vaddq_u64(r64, half_a)), inv_a));
                let cg = vcvtq_u64_f64(vmulq_f64(vcvtq_f64_u64(vaddq_u64(g64, half_a)), inv_a));
                let cb = vcvtq_u64_f64(vmulq_f64(vcvtq_f64_u64(vaddq_u64(b64, half_a)), inv_a));

                let px64 = vandq_u64(
                    vorrq_u64(
                        vorrq_u64(vshlq_n_u64::<24>(ca), vshlq_n_u64::<16>(cr)),
                        vorrq_u64(vshlq_n_u64::<8>(cg), cb),
                    ),
                    nonzero,
                );
                vst1_u32(out_ptr.add(i), vmovn_u64(px64));
                i += 2;
            }
        }
        if i < w {
            let a = strip_a[i] as u64;
            if a == 0 {
                out_row[i] = 0;
            } else {
                let ca = ((a + (n >> 1)) / n) as u32;
                let half_a = a >> 1;
                let cr = ((strip_r[i] as u64 + half_a) / a) as u32;
                let cg = ((strip_g[i] as u64 + half_a) / a) as u32;
                let cb = ((strip_b[i] as u64 + half_a) / a) as u32;
                out_row[i] = (ca << 24) | (cr << 16) | (cg << 8) | cb;
            }
        }
    }

    /// Reverses `src` into `dst` (16 pixels per iteration).
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn reverse_u32s(src: &[u32], dst: &mut [u32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 16 <= n` guarantees `n - i - 16 >= 0` and all 16-element reads/writes are in bounds.
        unsafe {
            while i + 16 <= n {
                let s = sp.add(n - i - 16);
                let d = dp.add(i);
                let v0 = vld1q_u32(s);
                let v1 = vld1q_u32(s.add(4));
                let v2 = vld1q_u32(s.add(8));
                let v3 = vld1q_u32(s.add(12));
                let r3 = vrev64q_u32(v3);
                let r2 = vrev64q_u32(v2);
                let r1 = vrev64q_u32(v1);
                let r0 = vrev64q_u32(v0);
                vst1q_u32(d, vextq_u32::<2>(r3, r3));
                vst1q_u32(d.add(4), vextq_u32::<2>(r2, r2));
                vst1q_u32(d.add(8), vextq_u32::<2>(r1, r1));
                vst1q_u32(d.add(12), vextq_u32::<2>(r0, r0));
                i += 16;
            }
            while i + 4 <= n {
                let v = vld1q_u32(sp.add(n - i - 4));
                let r = vrev64q_u32(v);
                vst1q_u32(dp.add(i), vextq_u32::<2>(r, r));
                i += 4;
            }
        }
        while i < n {
            dst[i] = src[n - 1 - i];
            i += 1;
        }
    }

    /// 8x4 in-register NEON 90° CW transpose writing 32-byte store pairs per dst row.
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rotate_90_cw_strip8(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        r4: &[u32],
        r5: &[u32],
        r6: &[u32],
        r7: &[u32],
        dst_band: &mut [u32],
        h: usize,
        dst_x: usize,
    ) {
        let tile_w = r0.len();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let p4 = r4.as_ptr();
        let p5 = r5.as_ptr();
        let p6 = r6.as_ptr();
        let p7 = r7.as_ptr();
        let dp = dst_band.as_mut_ptr();
        let mut x_off = 0usize;
        // SAFETY: caller guarantees `tile_w % 4 == 0` and `(tile_w - 1) * h + dst_x + 8 <= dst_band.len()`.
        unsafe {
            while x_off < tile_w {
                let v0 = vld1q_u32(p0.add(x_off));
                let v1 = vld1q_u32(p1.add(x_off));
                let v2 = vld1q_u32(p2.add(x_off));
                let v3 = vld1q_u32(p3.add(x_off));
                let v4 = vld1q_u32(p4.add(x_off));
                let v5 = vld1q_u32(p5.add(x_off));
                let v6 = vld1q_u32(p6.add(x_off));
                let v7 = vld1q_u32(p7.add(x_off));

                let a0 = vreinterpretq_u64_u32(vtrn1q_u32(v7, v6));
                let a1 = vreinterpretq_u64_u32(vtrn2q_u32(v7, v6));
                let a2 = vreinterpretq_u64_u32(vtrn1q_u32(v5, v4));
                let a3 = vreinterpretq_u64_u32(vtrn2q_u32(v5, v4));

                let b0 = vreinterpretq_u64_u32(vtrn1q_u32(v3, v2));
                let b1 = vreinterpretq_u64_u32(vtrn2q_u32(v3, v2));
                let b2 = vreinterpretq_u64_u32(vtrn1q_u32(v1, v0));
                let b3 = vreinterpretq_u64_u32(vtrn2q_u32(v1, v0));

                let d0 = dp.add(x_off * h + dst_x);
                vst1q_u32(d0, vreinterpretq_u32_u64(vtrn1q_u64(a0, a2)));
                vst1q_u32(d0.add(4), vreinterpretq_u32_u64(vtrn1q_u64(b0, b2)));

                let d1 = d0.add(h);
                vst1q_u32(d1, vreinterpretq_u32_u64(vtrn1q_u64(a1, a3)));
                vst1q_u32(d1.add(4), vreinterpretq_u32_u64(vtrn1q_u64(b1, b3)));

                let d2 = d0.add(2 * h);
                vst1q_u32(d2, vreinterpretq_u32_u64(vtrn2q_u64(a0, a2)));
                vst1q_u32(d2.add(4), vreinterpretq_u32_u64(vtrn2q_u64(b0, b2)));

                let d3 = d0.add(3 * h);
                vst1q_u32(d3, vreinterpretq_u32_u64(vtrn2q_u64(a1, a3)));
                vst1q_u32(d3.add(4), vreinterpretq_u32_u64(vtrn2q_u64(b1, b3)));

                x_off += 4;
            }
        }
    }

    /// 8x4 in-register NEON 270° CW transpose writing 32-byte store pairs per dst row.
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rotate_270_cw_strip8(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        r4: &[u32],
        r5: &[u32],
        r6: &[u32],
        r7: &[u32],
        dst_band: &mut [u32],
        h: usize,
        y: usize,
    ) {
        let tile_w = r0.len();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let p4 = r4.as_ptr();
        let p5 = r5.as_ptr();
        let p6 = r6.as_ptr();
        let p7 = r7.as_ptr();
        let dp = dst_band.as_mut_ptr();
        let mut x_off = 0usize;
        // SAFETY: caller guarantees `tile_w % 4 == 0` and `(tile_w - 1) * h + y + 8 <= dst_band.len()`.
        unsafe {
            while x_off < tile_w {
                let v0 = vld1q_u32(p0.add(x_off));
                let v1 = vld1q_u32(p1.add(x_off));
                let v2 = vld1q_u32(p2.add(x_off));
                let v3 = vld1q_u32(p3.add(x_off));
                let v4 = vld1q_u32(p4.add(x_off));
                let v5 = vld1q_u32(p5.add(x_off));
                let v6 = vld1q_u32(p6.add(x_off));
                let v7 = vld1q_u32(p7.add(x_off));

                let a0 = vreinterpretq_u64_u32(vtrn1q_u32(v0, v1));
                let a1 = vreinterpretq_u64_u32(vtrn2q_u32(v0, v1));
                let a2 = vreinterpretq_u64_u32(vtrn1q_u32(v2, v3));
                let a3 = vreinterpretq_u64_u32(vtrn2q_u32(v2, v3));

                let b0 = vreinterpretq_u64_u32(vtrn1q_u32(v4, v5));
                let b1 = vreinterpretq_u64_u32(vtrn2q_u32(v4, v5));
                let b2 = vreinterpretq_u64_u32(vtrn1q_u32(v6, v7));
                let b3 = vreinterpretq_u64_u32(vtrn2q_u32(v6, v7));

                let d0 = dp.add((tile_w - x_off - 4) * h + y);
                vst1q_u32(d0, vreinterpretq_u32_u64(vtrn2q_u64(a1, a3)));
                vst1q_u32(d0.add(4), vreinterpretq_u32_u64(vtrn2q_u64(b1, b3)));

                let d1 = d0.add(h);
                vst1q_u32(d1, vreinterpretq_u32_u64(vtrn2q_u64(a0, a2)));
                vst1q_u32(d1.add(4), vreinterpretq_u32_u64(vtrn2q_u64(b0, b2)));

                let d2 = d0.add(2 * h);
                vst1q_u32(d2, vreinterpretq_u32_u64(vtrn1q_u64(a1, a3)));
                vst1q_u32(d2.add(4), vreinterpretq_u32_u64(vtrn1q_u64(b1, b3)));

                let d3 = d0.add(3 * h);
                vst1q_u32(d3, vreinterpretq_u32_u64(vtrn1q_u64(a0, a2)));
                vst1q_u32(d3.add(4), vreinterpretq_u32_u64(vtrn1q_u64(b0, b2)));

                x_off += 4;
            }
        }
    }

    /// 4x4 in-register NEON 90° CW transpose across a `tile_w`-wide strip.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn rotate_90_cw_strip4(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        dst_band: &mut [u32],
        h: usize,
        dst_x: usize,
    ) {
        let tile_w = r0.len();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let dp = dst_band.as_mut_ptr();
        let mut x_off = 0usize;
        // SAFETY: caller guarantees `tile_w % 4 == 0` and `(tile_w - 1) * h + dst_x + 4 <= dst_band.len()`.
        unsafe {
            while x_off < tile_w {
                let v0 = vld1q_u32(p0.add(x_off));
                let v1 = vld1q_u32(p1.add(x_off));
                let v2 = vld1q_u32(p2.add(x_off));
                let v3 = vld1q_u32(p3.add(x_off));

                let t0 = vreinterpretq_u64_u32(vtrn1q_u32(v3, v2));
                let t1 = vreinterpretq_u64_u32(vtrn2q_u32(v3, v2));
                let t2 = vreinterpretq_u64_u32(vtrn1q_u32(v1, v0));
                let t3 = vreinterpretq_u64_u32(vtrn2q_u32(v1, v0));

                let o0 = vreinterpretq_u32_u64(vtrn1q_u64(t0, t2));
                let o1 = vreinterpretq_u32_u64(vtrn1q_u64(t1, t3));
                let o2 = vreinterpretq_u32_u64(vtrn2q_u64(t0, t2));
                let o3 = vreinterpretq_u32_u64(vtrn2q_u64(t1, t3));

                let d0 = dp.add(x_off * h + dst_x);
                vst1q_u32(d0, o0);
                vst1q_u32(d0.add(h), o1);
                vst1q_u32(d0.add(2 * h), o2);
                vst1q_u32(d0.add(3 * h), o3);
                x_off += 4;
            }
        }
    }

    /// 4x4 in-register NEON 270° CW transpose across a `tile_w`-wide strip.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn rotate_270_cw_strip4(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        dst_band: &mut [u32],
        h: usize,
        y: usize,
    ) {
        let tile_w = r0.len();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let dp = dst_band.as_mut_ptr();
        let mut x_off = 0usize;
        // SAFETY: caller guarantees `tile_w % 4 == 0` and `(tile_w - 1) * h + y + 4 <= dst_band.len()`.
        unsafe {
            while x_off < tile_w {
                let v0 = vld1q_u32(p0.add(x_off));
                let v1 = vld1q_u32(p1.add(x_off));
                let v2 = vld1q_u32(p2.add(x_off));
                let v3 = vld1q_u32(p3.add(x_off));

                let t0 = vreinterpretq_u64_u32(vtrn1q_u32(v0, v1));
                let t1 = vreinterpretq_u64_u32(vtrn2q_u32(v0, v1));
                let t2 = vreinterpretq_u64_u32(vtrn1q_u32(v2, v3));
                let t3 = vreinterpretq_u64_u32(vtrn2q_u32(v2, v3));

                let o0 = vreinterpretq_u32_u64(vtrn2q_u64(t1, t3));
                let o1 = vreinterpretq_u32_u64(vtrn2q_u64(t0, t2));
                let o2 = vreinterpretq_u32_u64(vtrn1q_u64(t1, t3));
                let o3 = vreinterpretq_u32_u64(vtrn1q_u64(t0, t2));

                let d0 = dp.add((tile_w - x_off - 4) * h + y);
                vst1q_u32(d0, o0);
                vst1q_u32(d0.add(h), o1);
                vst1q_u32(d0.add(2 * h), o2);
                vst1q_u32(d0.add(3 * h), o3);
                x_off += 4;
            }
        }
    }

    const RESAMPLE_3_OF_4_T0: [u8; 16] =
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19];
    const RESAMPLE_3_OF_4_T1: [u8; 16] =
        [4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23];
    const RESAMPLE_3_OF_4_T2: [u8; 16] =
        [8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27];

    /// Streaming NEON 3/4 horizontal nearest resample: 16 src -> 12 dst pixels per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn resample_row_3_of_4(src: &[u32], dst: &mut [u32]) {
        let groups = dst.len() / 12;
        let sp = src.as_ptr().cast::<u8>();
        let dp = dst.as_mut_ptr().cast::<u8>();
        // SAFETY: `g < groups` guarantees `g * 64 + 64 <= src.len() * 4` and `g * 48 + 48 <= dst.len() * 4`.
        unsafe {
            let t0 = vld1q_u8(RESAMPLE_3_OF_4_T0.as_ptr());
            let t1 = vld1q_u8(RESAMPLE_3_OF_4_T1.as_ptr());
            let t2 = vld1q_u8(RESAMPLE_3_OF_4_T2.as_ptr());
            for g in 0..groups {
                let s = sp.add(g * 64);
                let d = dp.add(g * 48);
                let v0 = vld1q_u8(s);
                let v1 = vld1q_u8(s.add(16));
                let v2 = vld1q_u8(s.add(32));
                let v3 = vld1q_u8(s.add(48));
                vst1q_u8(d, vqtbl2q_u8(uint8x16x2_t(v0, v1), t0));
                vst1q_u8(d.add(16), vqtbl2q_u8(uint8x16x2_t(v1, v2), t1));
                vst1q_u8(d.add(32), vqtbl2q_u8(uint8x16x2_t(v2, v3), t2));
            }
        }
    }

    const RESAMPLE_3_OF_2_T0: [u8; 16] =
        [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const RESAMPLE_3_OF_2_T1: [u8; 16] =
        [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 16, 17, 18, 19];
    const RESAMPLE_3_OF_2_T2: [u8; 16] =
        [4, 5, 6, 7, 8, 9, 10, 11, 8, 9, 10, 11, 12, 13, 14, 15];

    /// Streaming NEON 3/2 horizontal nearest resample: 8 src -> 12 dst pixels per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn resample_row_3_of_2(src: &[u32], dst: &mut [u32]) {
        let groups = dst.len() / 12;
        let sp = src.as_ptr().cast::<u8>();
        let dp = dst.as_mut_ptr().cast::<u8>();
        // SAFETY: `g < groups` guarantees `g * 32 + 32 <= src.len() * 4` and `g * 48 + 48 <= dst.len() * 4`.
        unsafe {
            let t0 = vld1q_u8(RESAMPLE_3_OF_2_T0.as_ptr());
            let t1 = vld1q_u8(RESAMPLE_3_OF_2_T1.as_ptr());
            let t2 = vld1q_u8(RESAMPLE_3_OF_2_T2.as_ptr());
            for g in 0..groups {
                let s = sp.add(g * 32);
                let d = dp.add(g * 48);
                let v0 = vld1q_u8(s);
                let v1 = vld1q_u8(s.add(16));
                vst1q_u8(d, vqtbl1q_u8(v0, t0));
                vst1q_u8(d.add(16), vqtbl2q_u8(uint8x16x2_t(v0, v1), t1));
                vst1q_u8(d.add(32), vqtbl1q_u8(v1, t2));
            }
        }
    }

    /// Streaming NEON 2x horizontal duplicate: 8 src -> 16 dst pixels per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn resample_row_x2(src: &[u32], dst: &mut [u32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 8 <= n` guarantees `2 * i + 16 <= dst.len()`.
        unsafe {
            while i + 8 <= n {
                let v0 = vld1q_u32(sp.add(i));
                let v1 = vld1q_u32(sp.add(i + 4));
                let d = dp.add(i * 2);
                vst1q_u32(d, vzip1q_u32(v0, v0));
                vst1q_u32(d.add(4), vzip2q_u32(v0, v0));
                vst1q_u32(d.add(8), vzip1q_u32(v1, v1));
                vst1q_u32(d.add(12), vzip2q_u32(v1, v1));
                i += 8;
            }
            while i + 4 <= n {
                let v = vld1q_u32(sp.add(i));
                let d = dp.add(i * 2);
                vst1q_u32(d, vzip1q_u32(v, v));
                vst1q_u32(d.add(4), vzip2q_u32(v, v));
                i += 4;
            }
        }
        while i < n {
            let p = src[i];
            dst[i * 2] = p;
            dst[i * 2 + 1] = p;
            i += 1;
        }
    }

    /// Streaming NEON 4x horizontal duplicate: 4 src -> 16 dst pixels per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn resample_row_x4(src: &[u32], dst: &mut [u32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 4 <= n` guarantees `i * 4 + 16 <= dst.len()`.
        unsafe {
            while i + 4 <= n {
                let d = dp.add(i * 4);
                vst1q_u32(d, vdupq_n_u32(*sp.add(i)));
                vst1q_u32(d.add(4), vdupq_n_u32(*sp.add(i + 1)));
                vst1q_u32(d.add(8), vdupq_n_u32(*sp.add(i + 2)));
                vst1q_u32(d.add(12), vdupq_n_u32(*sp.add(i + 3)));
                i += 4;
            }
            while i < n {
                vst1q_u32(dp.add(i * 4), vdupq_n_u32(*sp.add(i)));
                i += 1;
            }
        }
    }

    /// Streaming NEON 0.5x horizontal decimate: 16 src -> 8 dst pixels per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn resample_row_half(src: &[u32], dst: &mut [u32]) {
        let n = dst.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 8 <= n` guarantees `2 * i + 16 <= src.len()`.
        unsafe {
            while i + 8 <= n {
                let s = sp.add(i * 2);
                let v0 = vld1q_u32(s);
                let v1 = vld1q_u32(s.add(4));
                let v2 = vld1q_u32(s.add(8));
                let v3 = vld1q_u32(s.add(12));
                vst1q_u32(dp.add(i), vuzp1q_u32(v0, v1));
                vst1q_u32(dp.add(i + 4), vuzp1q_u32(v2, v3));
                i += 8;
            }
            while i + 4 <= n {
                let s = sp.add(i * 2);
                let v0 = vld1q_u32(s);
                let v1 = vld1q_u32(s.add(4));
                vst1q_u32(dp.add(i), vuzp1q_u32(v0, v1));
                i += 4;
            }
        }
        while i < n {
            dst[i] = src[i * 2];
            i += 1;
        }
    }

    /// Streaming NEON 0.25x horizontal decimate: 16 src -> 4 dst pixels per iteration.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn resample_row_quarter(src: &[u32], dst: &mut [u32]) {
        let n = dst.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 4 <= n` guarantees `4 * i + 16 <= src.len()`.
        unsafe {
            while i + 4 <= n {
                let q = vld4q_u32(sp.add(i * 4));
                vst1q_u32(dp.add(i), q.0);
                i += 4;
            }
        }
        while i < n {
            dst[i] = src[i * 4];
            i += 1;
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

    use super::{
        accum_alpha_row_x2_scalar, accum_alpha_row_x4_scalar, accum_opaque_row_x2_scalar,
        accum_opaque_row_x4_scalar, downsample_alpha_2x2_scalar, downsample_alpha_3_to_2_h1_scalar,
        downsample_alpha_3_to_2_h2_scalar, downsample_alpha_4x4_scalar,
        downsample_opaque_2x2_scalar, downsample_opaque_3_to_2_h1_scalar,
        downsample_opaque_3_to_2_h2_scalar, expand_luma_scalar, expand_lumaa_scalar,
        expand_rgb_scalar, expand_rgba_scalar,
    };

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

    /// Accumulate 4x opaque downscale row on x86_64 SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn accum_opaque_row_x4_sse2(
        row: &[u32],
        strip_r: &mut [u32],
        strip_g: &mut [u32],
        strip_b: &mut [u32],
    ) -> bool {
        accum_opaque_row_x4_scalar(row, strip_r, strip_g, strip_b)
    }

    /// Accumulate 2x opaque downscale row on x86_64 SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn accum_opaque_row_x2_sse2(
        row: &[u32],
        strip_r: &mut [u32],
        strip_g: &mut [u32],
        strip_b: &mut [u32],
    ) -> bool {
        accum_opaque_row_x2_scalar(row, strip_r, strip_g, strip_b)
    }

    /// Accumulate 4x alpha-weighted downscale row on x86_64 SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn accum_alpha_row_x4_sse2(
        row: &[u32],
        strip_a: &mut [u32],
        strip_r: &mut [u32],
        strip_g: &mut [u32],
        strip_b: &mut [u32],
    ) {
        accum_alpha_row_x4_scalar(row, strip_a, strip_r, strip_g, strip_b);
    }

    /// Accumulate 2x alpha-weighted downscale row on x86_64 SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn accum_alpha_row_x2_sse2(
        row: &[u32],
        strip_a: &mut [u32],
        strip_r: &mut [u32],
        strip_g: &mut [u32],
        strip_b: &mut [u32],
    ) {
        accum_alpha_row_x2_scalar(row, strip_a, strip_r, strip_g, strip_b);
    }

    /// Fused 4x4 opaque downscale on x86_64 SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn downsample_opaque_4x4_sse2(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        out_row: &mut [u32],
    ) -> bool {
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();

        // SAFETY: SSE2 is enabled; `ox < out_row.len()` guarantees `ox * 4 + 4 <= r{0..3}.len()`.
        unsafe {
            let zero = _mm_setzero_si128();
            let mask_a = _mm_set1_epi32(0xFF00_0000u32 as i32);
            let round8 = _mm_set1_epi16(8);
            let mut all_a = mask_a;

            for (ox, out) in out_row.iter_mut().enumerate() {
                let off = ox * 4;
                let v0 = _mm_loadu_si128(p0.add(off) as *const __m128i);
                let v1 = _mm_loadu_si128(p1.add(off) as *const __m128i);
                let v2 = _mm_loadu_si128(p2.add(off) as *const __m128i);
                let v3 = _mm_loadu_si128(p3.add(off) as *const __m128i);
                all_a = _mm_and_si128(
                    all_a,
                    _mm_and_si128(_mm_and_si128(v0, v1), _mm_and_si128(v2, v3)),
                );

                let s0 = _mm_add_epi16(_mm_unpacklo_epi8(v0, zero), _mm_unpackhi_epi8(v0, zero));
                let s1 = _mm_add_epi16(_mm_unpacklo_epi8(v1, zero), _mm_unpackhi_epi8(v1, zero));
                let s2 = _mm_add_epi16(_mm_unpacklo_epi8(v2, zero), _mm_unpackhi_epi8(v2, zero));
                let s3 = _mm_add_epi16(_mm_unpacklo_epi8(v3, zero), _mm_unpackhi_epi8(v3, zero));
                let sum2 = _mm_add_epi16(_mm_add_epi16(s0, s1), _mm_add_epi16(s2, s3));
                let sum1 = _mm_add_epi16(sum2, _mm_srli_si128::<8>(sum2));
                let avg = _mm_srli_epi16::<4>(_mm_add_epi16(sum1, round8));
                let packed = _mm_packus_epi16(avg, zero);
                *out = (_mm_cvtsi128_si32(packed) as u32) | 0xFF00_0000;
            }
            let eq = _mm_cmpeq_epi32(_mm_and_si128(all_a, mask_a), mask_a);
            _mm_movemask_epi8(eq) == 0xFFFF
        }
    }

    /// Fused 2x2 opaque downscale on x86_64 SSE2 (2 output pixels per iteration).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn downsample_opaque_2x2_sse2(
        r0: &[u32],
        r1: &[u32],
        out_row: &mut [u32],
    ) -> bool {
        let w = out_row.len();
        let chunks = w / 2;
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();

        // SAFETY: SSE2 is enabled; `c < w / 2` guarantees `c * 4 + 4 <= r{0,1}.len()` and `c * 2 + 2 <= w`.
        let mut opaque = unsafe {
            let zero = _mm_setzero_si128();
            let mask_a = _mm_set1_epi32(0xFF00_0000u32 as i32);
            let round2 = _mm_set1_epi16(2);
            let mut all_a = mask_a;

            for c in 0..chunks {
                let off = c * 4;
                let v0 = _mm_loadu_si128(p0.add(off) as *const __m128i);
                let v1 = _mm_loadu_si128(p1.add(off) as *const __m128i);
                all_a = _mm_and_si128(all_a, _mm_and_si128(v0, v1));

                let lo = _mm_add_epi16(_mm_unpacklo_epi8(v0, zero), _mm_unpacklo_epi8(v1, zero));
                let hi = _mm_add_epi16(_mm_unpackhi_epi8(v0, zero), _mm_unpackhi_epi8(v1, zero));
                let pair_lo = _mm_add_epi16(lo, _mm_srli_si128::<8>(lo));
                let pair_hi = _mm_add_epi16(hi, _mm_srli_si128::<8>(hi));
                let combined = _mm_unpacklo_epi64(pair_lo, pair_hi);
                let avg = _mm_srli_epi16::<2>(_mm_add_epi16(combined, round2));
                let packed = _mm_or_si128(_mm_packus_epi16(avg, zero), mask_a);
                let out_ptr = out_row.as_mut_ptr().add(c * 2) as *mut __m128i;
                _mm_storel_epi64(out_ptr, packed);
            }
            let eq = _mm_cmpeq_epi32(_mm_and_si128(all_a, mask_a), mask_a);
            _mm_movemask_epi8(eq) == 0xFFFF
        };
        let done = chunks * 2;
        if done < w {
            opaque &= downsample_opaque_2x2_scalar(&r0[done * 2..], &r1[done * 2..], &mut out_row[done..]);
        }
        opaque
    }

    /// Fused 4x4 alpha-weighted downscale on x86_64 SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn downsample_alpha_4x4_sse2(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        out_row: &mut [u32],
    ) {
        downsample_alpha_4x4_scalar(r0, r1, r2, r3, out_row);
    }

    /// Fused 2x2 alpha-weighted downscale on x86_64 SSE2.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn downsample_alpha_2x2_sse2(r0: &[u32], r1: &[u32], out_row: &mut [u32]) {
        downsample_alpha_2x2_scalar(r0, r1, out_row);
    }

    /// SSE2 `f64` alpha-weighted strip finalizer (exact for `1 <= n <= 65_536`).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn finalize_alpha_uniform_u32_sse2(
        out_row: &mut [u32],
        strip_a: &[u32],
        strip_r: &[u32],
        strip_g: &[u32],
        strip_b: &[u32],
        n: u64,
    ) {
        let bias = f64::from_bits(0x3FF0_0000_0000_1000);
        let inv_n = bias / (n as f64);
        let half_n = n >> 1;
        for ox in 0..out_row.len() {
            let a = strip_a[ox] as u64;
            if a == 0 {
                out_row[ox] = 0;
                continue;
            }
            let ca = (((a + half_n) as f64) * inv_n) as u32;
            let inv_a = bias / (a as f64);
            let half_a = a >> 1;
            let cr = (((strip_r[ox] as u64 + half_a) as f64) * inv_a) as u32;
            let cg = (((strip_g[ox] as u64 + half_a) as f64) * inv_a) as u32;
            let cb = (((strip_b[ox] as u64 + half_a) as f64) * inv_a) as u32;
            out_row[ox] = (ca << 24) | (cr << 16) | (cg << 8) | cb;
        }
    }

    /// Fused 3:2 opaque downscale on 1 row (x86_64 SSE2): 6 src -> 4 dst pixels per iter using `_mm_avg_epu8`.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn downsample_opaque_3_to_2_h1_sse2(r0: &[u32], out_row: &mut [u32]) -> bool {
        let w = out_row.len();
        let chunks = w / 4;
        let sp = r0.as_ptr();
        let dp = out_row.as_mut_ptr();
        // SAFETY: `c < w / 4` guarantees `c * 6 + 6 <= r0.len()` and `c * 4 + 4 <= w`.
        let mut opaque = unsafe {
            let mask_a = _mm_set1_epi32(0xFF00_0000u32 as i32);
            let mut all_a = mask_a;
            for c in 0..chunks {
                let s = sp.add(c * 6);
                let p0 = *s as i32;
                let p1 = *s.add(1) as i32;
                let p2 = *s.add(2) as i32;
                let p3 = *s.add(3) as i32;
                let p4 = *s.add(4) as i32;
                let p5 = *s.add(5) as i32;
                let va = _mm_setr_epi32(p0, p1, p3, p4);
                let vb = _mm_setr_epi32(p0, p2, p3, p5);
                all_a = _mm_and_si128(all_a, _mm_and_si128(va, vb));
                _mm_storeu_si128(dp.add(c * 4) as *mut __m128i, _mm_avg_epu8(va, vb));
            }
            let eq = _mm_cmpeq_epi32(_mm_and_si128(all_a, mask_a), mask_a);
            _mm_movemask_epi8(eq) == 0xFFFF
        };
        let done = chunks * 4;
        if done < w {
            opaque &= downsample_opaque_3_to_2_h1_scalar(&r0[(done / 2) * 3..], &mut out_row[done..]);
        }
        opaque
    }

    /// Fused 3:2 opaque downscale on 2 rows (x86_64 SSE2): 6x2 src -> 4 dst pixels per iter.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn downsample_opaque_3_to_2_h2_sse2(
        r0: &[u32],
        r1: &[u32],
        out_row: &mut [u32],
    ) -> bool {
        let w = out_row.len();
        let chunks = w / 4;
        let sp0 = r0.as_ptr();
        let sp1 = r1.as_ptr();
        let dp = out_row.as_mut_ptr();
        // SAFETY: `c < w / 4` guarantees `c * 6 + 6 <= r{0,1}.len()` and `c * 4 + 4 <= w`.
        let mut opaque = unsafe {
            let zero = _mm_setzero_si128();
            let mask_a = _mm_set1_epi32(0xFF00_0000u32 as i32);
            let round2 = _mm_set1_epi16(2);
            let mut all_a = mask_a;
            for c in 0..chunks {
                let s0 = sp0.add(c * 6);
                let s1 = sp1.add(c * 6);
                let a0 = _mm_setr_epi32(*s0 as i32, *s0.add(1) as i32, *s0.add(3) as i32, *s0.add(4) as i32);
                let b0 = _mm_setr_epi32(*s0 as i32, *s0.add(2) as i32, *s0.add(3) as i32, *s0.add(5) as i32);
                let a1 = _mm_setr_epi32(*s1 as i32, *s1.add(1) as i32, *s1.add(3) as i32, *s1.add(4) as i32);
                let b1 = _mm_setr_epi32(*s1 as i32, *s1.add(2) as i32, *s1.add(3) as i32, *s1.add(5) as i32);
                all_a = _mm_and_si128(
                    all_a,
                    _mm_and_si128(_mm_and_si128(a0, b0), _mm_and_si128(a1, b1)),
                );
                let lo = _mm_add_epi16(
                    _mm_add_epi16(_mm_unpacklo_epi8(a0, zero), _mm_unpacklo_epi8(b0, zero)),
                    _mm_add_epi16(_mm_unpacklo_epi8(a1, zero), _mm_unpacklo_epi8(b1, zero)),
                );
                let hi = _mm_add_epi16(
                    _mm_add_epi16(_mm_unpackhi_epi8(a0, zero), _mm_unpackhi_epi8(b0, zero)),
                    _mm_add_epi16(_mm_unpackhi_epi8(a1, zero), _mm_unpackhi_epi8(b1, zero)),
                );
                let avg_lo = _mm_srli_epi16::<2>(_mm_add_epi16(lo, round2));
                let avg_hi = _mm_srli_epi16::<2>(_mm_add_epi16(hi, round2));
                _mm_storeu_si128(dp.add(c * 4) as *mut __m128i, _mm_packus_epi16(avg_lo, avg_hi));
            }
            let eq = _mm_cmpeq_epi32(_mm_and_si128(all_a, mask_a), mask_a);
            _mm_movemask_epi8(eq) == 0xFFFF
        };
        let done = chunks * 4;
        if done < w {
            opaque &= downsample_opaque_3_to_2_h2_scalar(
                &r0[(done / 2) * 3..],
                &r1[(done / 2) * 3..],
                &mut out_row[done..],
            );
        }
        opaque
    }

    /// Fused 3:2 alpha-weighted downscale on 1 row (x86_64 SSE2).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn downsample_alpha_3_to_2_h1_sse2(r0: &[u32], out_row: &mut [u32]) {
        downsample_alpha_3_to_2_h1_scalar(r0, out_row);
    }

    /// Fused 3:2 alpha-weighted downscale on 2 rows (x86_64 SSE2).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn downsample_alpha_3_to_2_h2_sse2(
        r0: &[u32],
        r1: &[u32],
        out_row: &mut [u32],
    ) {
        downsample_alpha_3_to_2_h2_scalar(r0, r1, out_row);
    }

    /// Streaming SSE2 3/4 horizontal nearest resample: 16 src -> 12 dst pixels per iteration.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn resample_row_3_of_4_sse2(src: &[u32], dst: &mut [u32]) {
        let groups = dst.len() / 12;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `g < groups` guarantees `g * 16 + 16 <= src.len()` and `g * 12 + 12 <= dst.len()`.
        unsafe {
            for g in 0..groups {
                let s = sp.add(g * 16);
                let d = dp.add(g * 12);
                let o0 = _mm_setr_epi32(
                    *s as i32,
                    *s.add(1) as i32,
                    *s.add(2) as i32,
                    *s.add(4) as i32,
                );
                let o1 = _mm_setr_epi32(
                    *s.add(5) as i32,
                    *s.add(6) as i32,
                    *s.add(8) as i32,
                    *s.add(9) as i32,
                );
                let o2 = _mm_setr_epi32(
                    *s.add(10) as i32,
                    *s.add(12) as i32,
                    *s.add(13) as i32,
                    *s.add(14) as i32,
                );
                _mm_storeu_si128(d as *mut __m128i, o0);
                _mm_storeu_si128(d.add(4) as *mut __m128i, o1);
                _mm_storeu_si128(d.add(8) as *mut __m128i, o2);
            }
        }
    }

    /// Streaming SSE2 3/2 horizontal nearest resample: 8 src -> 12 dst pixels per iteration.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn resample_row_3_of_2_sse2(src: &[u32], dst: &mut [u32]) {
        let groups = dst.len() / 12;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `g < groups` guarantees `g * 8 + 8 <= src.len()` and `g * 12 + 12 <= dst.len()`.
        unsafe {
            for g in 0..groups {
                let s = sp.add(g * 8);
                let d = dp.add(g * 12);
                let v0 = _mm_loadu_si128(s as *const __m128i);
                let v1 = _mm_loadu_si128(s.add(4) as *const __m128i);
                // o0 = [s0, s0, s1, s2], o2 = [s5, s6, s6, s7]
                let o0 = _mm_shuffle_epi32::<0x90>(v0);
                let o2 = _mm_shuffle_epi32::<0xE9>(v1);
                // o1 = [s2, s3, s4, s4]
                let hi0 = _mm_srli_si128::<8>(v0);
                let lo1 = _mm_shuffle_epi32::<0x00>(v1);
                let o1 = _mm_unpacklo_epi64(hi0, lo1);
                _mm_storeu_si128(d as *mut __m128i, o0);
                _mm_storeu_si128(d.add(4) as *mut __m128i, o1);
                _mm_storeu_si128(d.add(8) as *mut __m128i, o2);
            }
        }
    }

    /// Streaming SSE2 2x horizontal duplicate: 4 src -> 8 dst pixels per iteration.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn resample_row_x2_sse2(src: &[u32], dst: &mut [u32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 4 <= n` guarantees `2 * i + 8 <= dst.len()`.
        unsafe {
            while i + 4 <= n {
                let v = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let d = dp.add(i * 2);
                _mm_storeu_si128(d as *mut __m128i, _mm_unpacklo_epi32(v, v));
                _mm_storeu_si128(d.add(4) as *mut __m128i, _mm_unpackhi_epi32(v, v));
                i += 4;
            }
        }
        while i < n {
            let p = src[i];
            dst[i * 2] = p;
            dst[i * 2 + 1] = p;
            i += 1;
        }
    }

    /// Streaming SSE2 4x horizontal duplicate: 1 src -> 4 dst pixels per iteration.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn resample_row_x4_sse2(src: &[u32], dst: &mut [u32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i < n` guarantees `i * 4 + 4 <= dst.len()`.
        unsafe {
            while i < n {
                _mm_storeu_si128(dp.add(i * 4) as *mut __m128i, _mm_set1_epi32(*sp.add(i) as i32));
                i += 1;
            }
        }
    }

    /// Streaming SSE2 0.5x horizontal decimate: 8 src -> 4 dst pixels per iteration.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn resample_row_half_sse2(src: &[u32], dst: &mut [u32]) {
        let n = dst.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 4 <= n` guarantees `2 * i + 8 <= src.len()`.
        unsafe {
            while i + 4 <= n {
                let s = sp.add(i * 2);
                let v0 = _mm_castsi128_ps(_mm_loadu_si128(s as *const __m128i));
                let v1 = _mm_castsi128_ps(_mm_loadu_si128(s.add(4) as *const __m128i));
                let out = _mm_castps_si128(_mm_shuffle_ps::<0x88>(v0, v1));
                _mm_storeu_si128(dp.add(i) as *mut __m128i, out);
                i += 4;
            }
        }
        while i < n {
            dst[i] = src[i * 2];
            i += 1;
        }
    }

    /// Streaming SSE2 0.25x horizontal decimate: 16 src -> 4 dst pixels per iteration.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn resample_row_quarter_sse2(src: &[u32], dst: &mut [u32]) {
        let n = dst.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 4 <= n` guarantees `4 * i + 16 <= src.len()`.
        unsafe {
            while i + 4 <= n {
                let s = sp.add(i * 4);
                let v = _mm_setr_epi32(
                    *s as i32,
                    *s.add(4) as i32,
                    *s.add(8) as i32,
                    *s.add(12) as i32,
                );
                _mm_storeu_si128(dp.add(i) as *mut __m128i, v);
                i += 4;
            }
        }
        while i < n {
            dst[i] = src[i * 4];
            i += 1;
        }
    }

    /// Reverses `src` into `dst` (4 pixels per iteration with SSE2 `pshufd`).
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn reverse_u32s_sse2(src: &[u32], dst: &mut [u32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 4 <= n` keeps loads and stores inside `src` and `dst`.
        unsafe {
            while i + 4 <= n {
                let v = _mm_loadu_si128(sp.add(n - i - 4) as *const __m128i);
                let r = _mm_shuffle_epi32::<0x1B>(v);
                _mm_storeu_si128(dp.add(i) as *mut __m128i, r);
                i += 4;
            }
        }
        while i < n {
            dst[i] = src[n - 1 - i];
            i += 1;
        }
    }

    /// 8x4 in-register SSE2 90° CW transpose writing 32-byte contiguous pairs per dst row.
    #[target_feature(enable = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rotate_90_cw_strip8_sse2(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        r4: &[u32],
        r5: &[u32],
        r6: &[u32],
        r7: &[u32],
        dst_band: &mut [u32],
        h: usize,
        dst_x: usize,
    ) {
        let tile_w = r0.len();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let p4 = r4.as_ptr();
        let p5 = r5.as_ptr();
        let p6 = r6.as_ptr();
        let p7 = r7.as_ptr();
        let dp = dst_band.as_mut_ptr();
        let mut x_off = 0usize;
        // SAFETY: caller guarantees `tile_w % 4 == 0` and `(tile_w - 1) * h + dst_x + 8 <= dst_band.len()`.
        unsafe {
            while x_off < tile_w {
                let v0 = _mm_loadu_si128(p0.add(x_off) as *const __m128i);
                let v1 = _mm_loadu_si128(p1.add(x_off) as *const __m128i);
                let v2 = _mm_loadu_si128(p2.add(x_off) as *const __m128i);
                let v3 = _mm_loadu_si128(p3.add(x_off) as *const __m128i);
                let v4 = _mm_loadu_si128(p4.add(x_off) as *const __m128i);
                let v5 = _mm_loadu_si128(p5.add(x_off) as *const __m128i);
                let v6 = _mm_loadu_si128(p6.add(x_off) as *const __m128i);
                let v7 = _mm_loadu_si128(p7.add(x_off) as *const __m128i);

                let a0 = _mm_unpacklo_epi32(v7, v6);
                let a1 = _mm_unpackhi_epi32(v7, v6);
                let a2 = _mm_unpacklo_epi32(v5, v4);
                let a3 = _mm_unpackhi_epi32(v5, v4);

                let b0 = _mm_unpacklo_epi32(v3, v2);
                let b1 = _mm_unpackhi_epi32(v3, v2);
                let b2 = _mm_unpacklo_epi32(v1, v0);
                let b3 = _mm_unpackhi_epi32(v1, v0);

                let d0 = dp.add(x_off * h + dst_x);
                _mm_storeu_si128(d0 as *mut __m128i, _mm_unpacklo_epi64(a0, a2));
                _mm_storeu_si128(d0.add(4) as *mut __m128i, _mm_unpacklo_epi64(b0, b2));

                let d1 = d0.add(h);
                _mm_storeu_si128(d1 as *mut __m128i, _mm_unpackhi_epi64(a0, a2));
                _mm_storeu_si128(d1.add(4) as *mut __m128i, _mm_unpackhi_epi64(b0, b2));

                let d2 = d0.add(2 * h);
                _mm_storeu_si128(d2 as *mut __m128i, _mm_unpacklo_epi64(a1, a3));
                _mm_storeu_si128(d2.add(4) as *mut __m128i, _mm_unpacklo_epi64(b1, b3));

                let d3 = d0.add(3 * h);
                _mm_storeu_si128(d3 as *mut __m128i, _mm_unpackhi_epi64(a1, a3));
                _mm_storeu_si128(d3.add(4) as *mut __m128i, _mm_unpackhi_epi64(b1, b3));
                x_off += 4;
            }
        }
    }

    /// 8x4 in-register SSE2 270° CW transpose writing 32-byte contiguous pairs per dst row.
    #[target_feature(enable = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rotate_270_cw_strip8_sse2(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        r4: &[u32],
        r5: &[u32],
        r6: &[u32],
        r7: &[u32],
        dst_band: &mut [u32],
        h: usize,
        y: usize,
    ) {
        let tile_w = r0.len();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let p4 = r4.as_ptr();
        let p5 = r5.as_ptr();
        let p6 = r6.as_ptr();
        let p7 = r7.as_ptr();
        let dp = dst_band.as_mut_ptr();
        let mut x_off = 0usize;
        // SAFETY: caller guarantees `tile_w % 4 == 0` and `(tile_w - 1) * h + y + 8 <= dst_band.len()`.
        unsafe {
            while x_off < tile_w {
                let v0 = _mm_loadu_si128(p0.add(x_off) as *const __m128i);
                let v1 = _mm_loadu_si128(p1.add(x_off) as *const __m128i);
                let v2 = _mm_loadu_si128(p2.add(x_off) as *const __m128i);
                let v3 = _mm_loadu_si128(p3.add(x_off) as *const __m128i);
                let v4 = _mm_loadu_si128(p4.add(x_off) as *const __m128i);
                let v5 = _mm_loadu_si128(p5.add(x_off) as *const __m128i);
                let v6 = _mm_loadu_si128(p6.add(x_off) as *const __m128i);
                let v7 = _mm_loadu_si128(p7.add(x_off) as *const __m128i);

                let a0 = _mm_unpacklo_epi32(v0, v1);
                let a1 = _mm_unpackhi_epi32(v0, v1);
                let a2 = _mm_unpacklo_epi32(v2, v3);
                let a3 = _mm_unpackhi_epi32(v2, v3);

                let b0 = _mm_unpacklo_epi32(v4, v5);
                let b1 = _mm_unpackhi_epi32(v4, v5);
                let b2 = _mm_unpacklo_epi32(v6, v7);
                let b3 = _mm_unpackhi_epi32(v6, v7);

                let d0 = dp.add((tile_w - x_off - 4) * h + y);
                _mm_storeu_si128(d0 as *mut __m128i, _mm_unpackhi_epi64(a1, a3));
                _mm_storeu_si128(d0.add(4) as *mut __m128i, _mm_unpackhi_epi64(b1, b3));

                let d1 = d0.add(h);
                _mm_storeu_si128(d1 as *mut __m128i, _mm_unpacklo_epi64(a1, a3));
                _mm_storeu_si128(d1.add(4) as *mut __m128i, _mm_unpacklo_epi64(b1, b3));

                let d2 = d0.add(2 * h);
                _mm_storeu_si128(d2 as *mut __m128i, _mm_unpackhi_epi64(a0, a2));
                _mm_storeu_si128(d2.add(4) as *mut __m128i, _mm_unpackhi_epi64(b0, b2));

                let d3 = d0.add(3 * h);
                _mm_storeu_si128(d3 as *mut __m128i, _mm_unpacklo_epi64(a0, a2));
                _mm_storeu_si128(d3.add(4) as *mut __m128i, _mm_unpacklo_epi64(b0, b2));
                x_off += 4;
            }
        }
    }

    /// 4x4 in-register SSE2 90° CW transpose across a `tile_w`-wide strip.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn rotate_90_cw_strip4_sse2(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        dst_band: &mut [u32],
        h: usize,
        dst_x: usize,
    ) {
        let tile_w = r0.len();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let dp = dst_band.as_mut_ptr();
        let mut x_off = 0usize;
        // SAFETY: caller guarantees `tile_w % 4 == 0` and `(tile_w - 1) * h + dst_x + 4 <= dst_band.len()`.
        unsafe {
            while x_off < tile_w {
                let v0 = _mm_loadu_si128(p0.add(x_off) as *const __m128i);
                let v1 = _mm_loadu_si128(p1.add(x_off) as *const __m128i);
                let v2 = _mm_loadu_si128(p2.add(x_off) as *const __m128i);
                let v3 = _mm_loadu_si128(p3.add(x_off) as *const __m128i);

                let t0 = _mm_unpacklo_epi32(v3, v2);
                let t1 = _mm_unpackhi_epi32(v3, v2);
                let t2 = _mm_unpacklo_epi32(v1, v0);
                let t3 = _mm_unpackhi_epi32(v1, v0);

                let o0 = _mm_unpacklo_epi64(t0, t2);
                let o1 = _mm_unpackhi_epi64(t0, t2);
                let o2 = _mm_unpacklo_epi64(t1, t3);
                let o3 = _mm_unpackhi_epi64(t1, t3);

                let d0 = dp.add(x_off * h + dst_x);
                _mm_storeu_si128(d0 as *mut __m128i, o0);
                _mm_storeu_si128(d0.add(h) as *mut __m128i, o1);
                _mm_storeu_si128(d0.add(2 * h) as *mut __m128i, o2);
                _mm_storeu_si128(d0.add(3 * h) as *mut __m128i, o3);
                x_off += 4;
            }
        }
    }

    /// 4x4 in-register SSE2 270° CW transpose across a `tile_w`-wide strip.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn rotate_270_cw_strip4_sse2(
        r0: &[u32],
        r1: &[u32],
        r2: &[u32],
        r3: &[u32],
        dst_band: &mut [u32],
        h: usize,
        y: usize,
    ) {
        let tile_w = r0.len();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let dp = dst_band.as_mut_ptr();
        let mut x_off = 0usize;
        // SAFETY: caller guarantees `tile_w % 4 == 0` and `(tile_w - 1) * h + y + 4 <= dst_band.len()`.
        unsafe {
            while x_off < tile_w {
                let v0 = _mm_loadu_si128(p0.add(x_off) as *const __m128i);
                let v1 = _mm_loadu_si128(p1.add(x_off) as *const __m128i);
                let v2 = _mm_loadu_si128(p2.add(x_off) as *const __m128i);
                let v3 = _mm_loadu_si128(p3.add(x_off) as *const __m128i);

                let t0 = _mm_unpacklo_epi32(v0, v1);
                let t1 = _mm_unpackhi_epi32(v0, v1);
                let t2 = _mm_unpacklo_epi32(v2, v3);
                let t3 = _mm_unpackhi_epi32(v2, v3);

                let o0 = _mm_unpackhi_epi64(t1, t3);
                let o1 = _mm_unpacklo_epi64(t1, t3);
                let o2 = _mm_unpackhi_epi64(t0, t2);
                let o3 = _mm_unpacklo_epi64(t0, t2);

                let d0 = dp.add((tile_w - x_off - 4) * h + y);
                _mm_storeu_si128(d0 as *mut __m128i, o0);
                _mm_storeu_si128(d0.add(h) as *mut __m128i, o1);
                _mm_storeu_si128(d0.add(2 * h) as *mut __m128i, o2);
                _mm_storeu_si128(d0.add(3 * h) as *mut __m128i, o3);
                x_off += 4;
            }
        }
    }
}

#[cfg(test)]
mod tests {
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
