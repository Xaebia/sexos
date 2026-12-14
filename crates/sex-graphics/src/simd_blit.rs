// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Runtime-dispatched SIMD blitting, alpha-blending, glyph masking, and
//! separable frosted-glass box blur for `sex-graphics`.
//!
//! Provides safe-wrapped fast paths with runtime CPUID feature detection:
//! - **x86_64 AVX2** (`#[target_feature(enable = "avx2")]`, 8 pixels/iter):
//!   only enabled when CPUID reports SSE2 + OSXSAVE + AVX + AVX2 **and**
//!   `XGETBV(0)` confirms OS support for both XMM and YMM state (`XCR0[2:1] == 0b11`).
//! - **x86_64 SSE2** (`#[target_feature(enable = "sse2")]`, 4 pixels/iter):
//!   baseline x86_64 SIMD path on non-AVX2 hosts / QEMU.
//! - **AArch64 NEON** (4–8 pixels/iter) when compiled for `aarch64` with NEON.
//! - **Scalar fallback**: always available, and selected automatically on
//!   soft-float Ring 0 targets (such as `x86_64-sex.json` with `-sse,-sse2`)
//!   so vector instructions are never emitted or executed where FPU/SIMD state
//!   is unavailable.
//!
//! All five kernels are **bit-exact** (0 LSB difference) between scalar, SSE2,
//! AVX2, and NEON across all inputs and lengths.

use core::sync::atomic::{AtomicU8, Ordering};

/// Detected SIMD execution tier cached at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SimdLevel {
    Scalar = 1,
    Sse2 = 2,
    Avx2 = 3,
    Neon = 4,
}

static SIMD_LEVEL: AtomicU8 = AtomicU8::new(0);

/// Detect and cache the highest safe SIMD tier on the current CPU/OS.
#[inline]
pub fn simd_level() -> SimdLevel {
    let cached = SIMD_LEVEL.load(Ordering::Relaxed);
    if cached != 0 {
        return match cached {
            2 => SimdLevel::Sse2,
            3 => SimdLevel::Avx2,
            4 => SimdLevel::Neon,
            _ => SimdLevel::Scalar,
        };
    }
    let detected = detect_simd_level();
    SIMD_LEVEL.store(detected as u8, Ordering::Relaxed);
    detected
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn detect_simd_level() -> SimdLevel {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    let l1 = __cpuid(1);
    // EDX bit 26: SSE2
    if (l1.edx & (1 << 26)) == 0 {
        return SimdLevel::Scalar;
    }
    // ECX bit 27: OSXSAVE (OS enabled XSAVE/XGETBV), ECX bit 28: AVX
    if (l1.ecx & (1 << 27)) != 0 && (l1.ecx & (1 << 28)) != 0 {
        let lo: u32;
        let _hi: u32;
        unsafe {
            core::arch::asm!(
                "xgetbv",
                in("ecx") 0u32,
                out("eax") lo,
                out("edx") _hi,
                options(nomem, nostack, preserves_flags),
            );
        }
        // XCR0[1] (XMM) and XCR0[2] (YMM) must both be set by the OS.
        if (lo & 0b110) == 0b110 {
            let max_leaf = __cpuid(0).eax;
            // Leaf 7, subleaf 0, EBX bit 5: AVX2
            if max_leaf >= 7 && (__cpuid_count(7, 0).ebx & (1 << 5)) != 0 {
                return SimdLevel::Avx2;
            }
        }
    }
    SimdLevel::Sse2
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn detect_simd_level() -> SimdLevel {
    SimdLevel::Neon
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon"),
)))]
fn detect_simd_level() -> SimdLevel {
    SimdLevel::Scalar
}

// ── Shared exact integer arithmetic ──────────────────────────────────────────

/// Exact rounded division by 255 for all `x in 0..=65025`:
/// `((x + 128) + ((x + 128) >> 8)) >> 8 == (x + 127) / 255`.
///
/// Crucially, `t = x + 128 <= 65153` and `t + (t >> 8) <= 65407 <= u16::MAX`,
/// so 16-bit SIMD lanes evaluate this identically without overflow.
#[inline(always)]
const fn div255_round(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

/// Ceiling 24-bit fixed-point reciprocal for `win = 2 * radius + 1`.
/// Guarantees `((k * win * inv) >> 24) == k` for every solid channel `k in 0..=255`
/// whenever `radius <= MAX_SIMD_BLUR_RADIUS`.
#[inline(always)]
const fn blur_inv_q24(win: usize) -> u32 {
    (((1u64 << 24) + (win as u64) - 1) / (win as u64)) as u32
}

const MAX_SIMD_BLUR_RADIUS: usize = 16_384;

// ── Public runtime-dispatched API ────────────────────────────────────────────

/// Fill `dst` with `color` (8 pixels/iter AVX2, 4 pixels/iter SSE2/NEON).
#[inline]
pub fn fill_u32_fast(dst: &mut [u32], color: u32) {
    if dst.is_empty() {
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe { avx2::fill_u32(dst, color) },
            SimdLevel::Sse2 => unsafe { sse2::fill_u32(dst, color) },
            _ => fill_u32_scalar(dst, color),
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::fill_u32(dst, color) };
        return;
    }
    #[allow(unreachable_code)]
    fill_u32_scalar(dst, color);
}

/// Straight-alpha ARGB8888 (`0xAARRGGBB`) source-over blend:
/// `dst[i] = src[i] over dst[i]` for `i in 0..dst.len().min(src.len())`.
///
/// Each RGB channel computes `div255_round(src_c * a + dst_c * (255 - a))`,
/// and alpha computes `div255_round(255 * a + dst_a * (255 - a))`.
#[inline]
pub fn blend_argb_over_row(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    if n == 0 {
        return;
    }
    let dst = &mut dst[..n];
    let src = &src[..n];
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe { avx2::blend_argb_over_row(dst, src) },
            SimdLevel::Sse2 => unsafe { sse2::blend_argb_over_row(dst, src) },
            _ => blend_argb_over_row_scalar(dst, src),
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::blend_argb_over_row(dst, src) };
        return;
    }
    #[allow(unreachable_code)]
    blend_argb_over_row_scalar(dst, src);
}

/// Premultiplied-alpha ARGB8888 (`0xAARRGGBB`) source-over blend:
/// `dst[i] = min(255, src[i] + div255_round(dst[i] * (255 - src_a)))`.
#[inline]
pub fn blend_argb_premul_over_row(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    if n == 0 {
        return;
    }
    let dst = &mut dst[..n];
    let src = &src[..n];
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe { avx2::blend_argb_premul_over_row(dst, src) },
            SimdLevel::Sse2 => unsafe { sse2::blend_argb_premul_over_row(dst, src) },
            _ => blend_argb_premul_over_row_scalar(dst, src),
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::blend_argb_premul_over_row(dst, src) };
        return;
    }
    #[allow(unreachable_code)]
    blend_argb_premul_over_row_scalar(dst, src);
}

/// Blend a solid RGB `color` with uniform `alpha` over every pixel in `dst`
/// (translucent panels, frosted-glass tints, selection highlights).
#[inline]
pub fn blend_solid_alpha_row(dst: &mut [u32], color: u32, alpha: u8) {
    if dst.is_empty() || alpha == 0 {
        return;
    }
    if alpha == 255 {
        fill_u32_fast(dst, (color & 0x00FF_FFFF) | 0xFF00_0000);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe { avx2::blend_solid_alpha_row(dst, color, alpha) },
            SimdLevel::Sse2 => unsafe { sse2::blend_solid_alpha_row(dst, color, alpha) },
            _ => blend_solid_alpha_row_scalar(dst, color, alpha),
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::blend_solid_alpha_row(dst, color, alpha) };
        return;
    }
    #[allow(unreachable_code)]
    blend_solid_alpha_row_scalar(dst, color, alpha);
}

/// Blend an 8-bit anti-aliased glyph coverage `mask` with foreground `fg_rgb`
/// over `dst` (`sex-font` / `sex-app` text rendering).
#[inline]
pub fn blit_glyph_mask_row(dst: &mut [u32], mask: &[u8], fg_rgb: u32) {
    let n = dst.len().min(mask.len());
    if n == 0 {
        return;
    }
    let dst = &mut dst[..n];
    let mask = &mask[..n];
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe { avx2::blit_glyph_mask_row(dst, mask, fg_rgb) },
            SimdLevel::Sse2 => unsafe { sse2::blit_glyph_mask_row(dst, mask, fg_rgb) },
            _ => blit_glyph_mask_row_scalar(dst, mask, fg_rgb),
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::blit_glyph_mask_row(dst, mask, fg_rgb) };
        return;
    }
    #[allow(unreachable_code)]
    blit_glyph_mask_row_scalar(dst, mask, fg_rgb);
}

/// O(1)-per-pixel separable horizontal sliding-window box blur over a row of
/// ARGB8888 pixels with edge-clamped boundary extension.
#[inline]
pub fn box_blur_row_u32(src: &[u32], dst: &mut [u32], radius: usize) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    let src = &src[..n];
    let dst = &mut dst[..n];
    if radius == 0 {
        dst.copy_from_slice(src);
        return;
    }
    if radius > MAX_SIMD_BLUR_RADIUS {
        box_blur_row_u32_scalar(src, dst, radius);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe { avx2::box_blur_row_u32(src, dst, radius) },
            SimdLevel::Sse2 => unsafe { sse2::box_blur_row_u32(src, dst, radius) },
            _ => box_blur_row_u32_scalar(src, dst, radius),
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::box_blur_row_u32(src, dst, radius) };
        return;
    }
    #[allow(unreachable_code)]
    box_blur_row_u32_scalar(src, dst, radius);
}

/// Separable 2D box blur over a `width × height` region of a strided ARGB8888
/// buffer (`buf`), using `scratch` (must have length `>= width * height`).
///
/// Pass 1 runs `box_blur_row_u32` horizontally into `scratch`.
/// Pass 2 runs an O(1)-per-pixel vertical sliding-window blur from `scratch`
/// back into `buf`.
pub fn box_blur_2d_u32(
    buf: &mut [u32],
    width: usize,
    height: usize,
    stride: usize,
    radius: usize,
    scratch: &mut [u32],
) {
    if width == 0 || height == 0 || radius == 0 || stride < width {
        return;
    }
    let needed = match width.checked_mul(height) {
        Some(v) => v,
        None => return,
    };
    if scratch.len() < needed || buf.len() < (height - 1) * stride + width {
        return;
    }

    // Pass 1: Horizontal SIMD blur from `buf` -> `scratch` (tightly packed).
    for y in 0..height {
        let src_row = &buf[y * stride..y * stride + width];
        let dst_row = &mut scratch[y * width..(y + 1) * width];
        box_blur_row_u32(src_row, dst_row, radius);
    }

    // Pass 2: Vertical O(1)-per-pixel sliding window from `scratch` -> `buf`.
    let win = 2 * radius + 1;
    let inv = blur_inv_q24(win) as u64;
    let r_isize = radius as isize;
    let max_y = (height - 1) as isize;

    for x in 0..width {
        let mut sb: u32 = 0;
        let mut sg: u32 = 0;
        let mut sr: u32 = 0;
        let mut sa: u32 = 0;

        for dy in -r_isize..=r_isize {
            let sy = dy.clamp(0, max_y) as usize;
            let px = scratch[sy * width + x];
            sb += px & 0xFF;
            sg += (px >> 8) & 0xFF;
            sr += (px >> 16) & 0xFF;
            sa += px >> 24;
        }

        for y in 0..height {
            let ob = (((sb as u64 * inv) >> 24) as u32).min(255);
            let og = (((sg as u64 * inv) >> 24) as u32).min(255);
            let or = (((sr as u64 * inv) >> 24) as u32).min(255);
            let oa = (((sa as u64 * inv) >> 24) as u32).min(255);
            buf[y * stride + x] = (oa << 24) | (or << 16) | (og << 8) | ob;

            if y + 1 < height {
                let y_i = y as isize;
                let rem_y = (y_i - r_isize).clamp(0, max_y) as usize;
                let add_y = (y_i + r_isize + 1).clamp(0, max_y) as usize;
                let p_rem = scratch[rem_y * width + x];
                let p_add = scratch[add_y * width + x];
                sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
                sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                sa = sa + (p_add >> 24) - (p_rem >> 24);
            }
        }
    }
}

// ── Scalar reference implementations ─────────────────────────────────────────

#[inline]
pub fn fill_u32_scalar(dst: &mut [u32], color: u32) {
    dst.fill(color);
}

#[inline(always)]
pub fn blend_argb_over_pixel(dst: u32, src: u32) -> u32 {
    let a = src >> 24;
    if a == 0 {
        return dst;
    }
    if a == 255 {
        return src;
    }
    let inv = 255 - a;
    let b = div255_round((src & 0xFF) * a + (dst & 0xFF) * inv);
    let g = div255_round(((src >> 8) & 0xFF) * a + ((dst >> 8) & 0xFF) * inv);
    let r = div255_round(((src >> 16) & 0xFF) * a + ((dst >> 16) & 0xFF) * inv);
    let oa = div255_round(255 * a + (dst >> 24) * inv);
    (oa << 24) | (r << 16) | (g << 8) | b
}

pub fn blend_argb_over_row_scalar(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    for i in 0..n {
        dst[i] = blend_argb_over_pixel(dst[i], src[i]);
    }
}

#[inline(always)]
pub fn blend_argb_premul_over_pixel(dst: u32, src: u32) -> u32 {
    let a = src >> 24;
    if a == 255 {
        return src;
    }
    let inv = 255 - a;
    let b = ((src & 0xFF) + div255_round((dst & 0xFF) * inv)).min(255);
    let g = (((src >> 8) & 0xFF) + div255_round(((dst >> 8) & 0xFF) * inv)).min(255);
    let r = (((src >> 16) & 0xFF) + div255_round(((dst >> 16) & 0xFF) * inv)).min(255);
    let oa = (a + div255_round((dst >> 24) * inv)).min(255);
    (oa << 24) | (r << 16) | (g << 8) | b
}

pub fn blend_argb_premul_over_row_scalar(dst: &mut [u32], src: &[u32]) {
    let n = dst.len().min(src.len());
    for i in 0..n {
        dst[i] = blend_argb_premul_over_pixel(dst[i], src[i]);
    }
}

pub fn blend_solid_alpha_row_scalar(dst: &mut [u32], color: u32, alpha: u8) {
    if alpha == 0 {
        return;
    }
    if alpha == 255 {
        dst.fill((color & 0x00FF_FFFF) | 0xFF00_0000);
        return;
    }
    let a = alpha as u32;
    let inv = 255 - a;
    let sb = (color & 0xFF) * a;
    let sg = ((color >> 8) & 0xFF) * a;
    let sr = ((color >> 16) & 0xFF) * a;
    let sa = 255 * a;
    for px in dst.iter_mut() {
        let d = *px;
        let b = div255_round(sb + (d & 0xFF) * inv);
        let g = div255_round(sg + ((d >> 8) & 0xFF) * inv);
        let r = div255_round(sr + ((d >> 16) & 0xFF) * inv);
        let oa = div255_round(sa + (d >> 24) * inv);
        *px = (oa << 24) | (r << 16) | (g << 8) | b;
    }
}

pub fn blit_glyph_mask_row_scalar(dst: &mut [u32], mask: &[u8], fg_rgb: u32) {
    let n = dst.len().min(mask.len());
    let fg_b = fg_rgb & 0xFF;
    let fg_g = (fg_rgb >> 8) & 0xFF;
    let fg_r = (fg_rgb >> 16) & 0xFF;
    let fg_opaque = (fg_rgb & 0x00FF_FFFF) | 0xFF00_0000;
    for i in 0..n {
        let a = mask[i] as u32;
        if a == 0 {
            continue;
        }
        if a == 255 {
            dst[i] = fg_opaque;
            continue;
        }
        let inv = 255 - a;
        let d = dst[i];
        let b = div255_round(fg_b * a + (d & 0xFF) * inv);
        let g = div255_round(fg_g * a + ((d >> 8) & 0xFF) * inv);
        let r = div255_round(fg_r * a + ((d >> 16) & 0xFF) * inv);
        let oa = div255_round(255 * a + (d >> 24) * inv);
        dst[i] = (oa << 24) | (r << 16) | (g << 8) | b;
    }
}

pub fn box_blur_row_u32_scalar(src: &[u32], dst: &mut [u32], radius: usize) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    if radius == 0 {
        dst[..n].copy_from_slice(&src[..n]);
        return;
    }

    let win = 2 * radius + 1;
    let inv = blur_inv_q24(win) as u64;
    let r_isize = radius as isize;
    let max_x = (n - 1) as isize;

    let mut sb: u32 = 0;
    let mut sg: u32 = 0;
    let mut sr: u32 = 0;
    let mut sa: u32 = 0;

    for dx in -r_isize..=r_isize {
        let sx = dx.clamp(0, max_x) as usize;
        let px = src[sx];
        sb += px & 0xFF;
        sg += (px >> 8) & 0xFF;
        sr += (px >> 16) & 0xFF;
        sa += px >> 24;
    }

    for x in 0..n {
        let ob = (((sb as u64 * inv) >> 24) as u32).min(255);
        let og = (((sg as u64 * inv) >> 24) as u32).min(255);
        let or = (((sr as u64 * inv) >> 24) as u32).min(255);
        let oa = (((sa as u64 * inv) >> 24) as u32).min(255);
        dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;

        if x + 1 < n {
            let x_i = x as isize;
            let rem_x = (x_i - r_isize).clamp(0, max_x) as usize;
            let add_x = (x_i + r_isize + 1).clamp(0, max_x) as usize;
            let p_rem = src[rem_x];
            let p_add = src[add_x];
            sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
            sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
            sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
            sa = sa + (p_add >> 24) - (p_rem >> 24);
        }
    }
}

// ── x86_64 SSE2 fast paths (4 pixels/iter) ───────────────────────────────────

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub mod sse2 {
    use super::*;
    use core::arch::x86_64::*;

    /// Exact rounded `/255` on 8 unsigned 16-bit lanes (`0..=65025`).
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn div255_epu16(v: __m128i) -> __m128i {
        let bias = _mm_set1_epi16(128);
        let t = _mm_add_epi16(v, bias);
        _mm_srli_epi16::<8>(_mm_add_epi16(t, _mm_srli_epi16::<8>(t)))
    }

    /// Replicate lane 3 (`a0`) across lanes 0..3 and lane 7 (`a1`) across lanes 4..7.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn splat_alpha_2px(src16: __m128i) -> __m128i {
        _mm_shufflehi_epi16::<0xFF>(_mm_shufflelo_epi16::<0xFF>(src16))
    }

    /// Multiply 4 `u32` sums by `inv_q24` and shift right by 24 -> 4 `u32` channels in `0..=255`.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn blur_div_4px(sums: __m128i, inv_v: __m128i) -> __m128i {
        let even = _mm_srli_epi64::<24>(_mm_mul_epu32(sums, inv_v));
        let odd = _mm_srli_epi64::<24>(_mm_mul_epu32(_mm_srli_epi64::<32>(sums), inv_v));
        _mm_or_si128(even, _mm_slli_epi64::<32>(odd))
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn fill_u32(dst: &mut [u32], color: u32) {
        let v = _mm_set1_epi32(color as i32);
        let mut ptr = dst.as_mut_ptr();
        let mut rem = dst.len();
        while rem >= 8 {
            _mm_storeu_si128(ptr as *mut __m128i, v);
            _mm_storeu_si128(ptr.add(4) as *mut __m128i, v);
            ptr = ptr.add(8);
            rem -= 8;
        }
        while rem >= 4 {
            _mm_storeu_si128(ptr as *mut __m128i, v);
            ptr = ptr.add(4);
            rem -= 4;
        }
        for i in 0..rem {
            *ptr.add(i) = color;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn blend_argb_over_row(dst: &mut [u32], src: &[u32]) {
        let n = dst.len().min(src.len());
        let zero = _mm_setzero_si128();
        let v255 = _mm_set1_epi16(255);
        // Set alpha lane of unpacked `src` to 255 so alpha computes `255*a + dst_a*(255-a)`.
        let alpha_255_mask = _mm_setr_epi16(0, 0, 0, 255, 0, 0, 0, 255);

        let mut i = 0;
        while i + 4 <= n {
            let s = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let d = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);

            let s_lo = _mm_unpacklo_epi8(s, zero);
            let s_hi = _mm_unpackhi_epi8(s, zero);
            let d_lo = _mm_unpacklo_epi8(d, zero);
            let d_hi = _mm_unpackhi_epi8(d, zero);

            let a_lo = splat_alpha_2px(s_lo);
            let a_hi = splat_alpha_2px(s_hi);
            let inv_lo = _mm_sub_epi16(v255, a_lo);
            let inv_hi = _mm_sub_epi16(v255, a_hi);

            let s_lo_adj = _mm_or_si128(s_lo, alpha_255_mask);
            let s_hi_adj = _mm_or_si128(s_hi, alpha_255_mask);

            let out_lo = div255_epu16(_mm_add_epi16(
                _mm_mullo_epi16(s_lo_adj, a_lo),
                _mm_mullo_epi16(d_lo, inv_lo),
            ));
            let out_hi = div255_epu16(_mm_add_epi16(
                _mm_mullo_epi16(s_hi_adj, a_hi),
                _mm_mullo_epi16(d_hi, inv_hi),
            ));

            let packed = _mm_packus_epi16(out_lo, out_hi);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, packed);
            i += 4;
        }
        if i < n {
            blend_argb_over_row_scalar(&mut dst[i..n], &src[i..n]);
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn blend_argb_premul_over_row(dst: &mut [u32], src: &[u32]) {
        let n = dst.len().min(src.len());
        let zero = _mm_setzero_si128();
        let v255 = _mm_set1_epi16(255);

        let mut i = 0;
        while i + 4 <= n {
            let s = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let d = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);

            let s_lo = _mm_unpacklo_epi8(s, zero);
            let s_hi = _mm_unpackhi_epi8(s, zero);
            let d_lo = _mm_unpacklo_epi8(d, zero);
            let d_hi = _mm_unpackhi_epi8(d, zero);

            let inv_lo = _mm_sub_epi16(v255, splat_alpha_2px(s_lo));
            let inv_hi = _mm_sub_epi16(v255, splat_alpha_2px(s_hi));

            let scaled_lo = div255_epu16(_mm_mullo_epi16(d_lo, inv_lo));
            let scaled_hi = div255_epu16(_mm_mullo_epi16(d_hi, inv_hi));

            let out = _mm_adds_epu8(s, _mm_packus_epi16(scaled_lo, scaled_hi));
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, out);
            i += 4;
        }
        if i < n {
            blend_argb_premul_over_row_scalar(&mut dst[i..n], &src[i..n]);
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn blend_solid_alpha_row(dst: &mut [u32], color: u32, alpha: u8) {
        let n = dst.len();
        let a = alpha as i16;
        let inv = _mm_set1_epi16(255 - a);
        let zero = _mm_setzero_si128();

        let sb = ((color & 0xFF) as i16) * a;
        let sg = (((color >> 8) & 0xFF) as i16) * a;
        let sr = (((color >> 16) & 0xFF) as i16) * a;
        let sa = 255 * a;
        let src_premul = _mm_setr_epi16(sb, sg, sr, sa, sb, sg, sr, sa);

        let mut i = 0;
        while i + 4 <= n {
            let d = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);
            let d_lo = _mm_unpacklo_epi8(d, zero);
            let d_hi = _mm_unpackhi_epi8(d, zero);

            let out_lo = div255_epu16(_mm_add_epi16(src_premul, _mm_mullo_epi16(d_lo, inv)));
            let out_hi = div255_epu16(_mm_add_epi16(src_premul, _mm_mullo_epi16(d_hi, inv)));

            let packed = _mm_packus_epi16(out_lo, out_hi);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, packed);
            i += 4;
        }
        if i < n {
            blend_solid_alpha_row_scalar(&mut dst[i..n], color, alpha);
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn blit_glyph_mask_row(dst: &mut [u32], mask: &[u8], fg_rgb: u32) {
        let n = dst.len().min(mask.len());
        let zero = _mm_setzero_si128();
        let v255 = _mm_set1_epi16(255);
        let fg_b = (fg_rgb & 0xFF) as i16;
        let fg_g = ((fg_rgb >> 8) & 0xFF) as i16;
        let fg_r = ((fg_rgb >> 16) & 0xFF) as i16;
        let fg_vec = _mm_setr_epi16(fg_b, fg_g, fg_r, 255, fg_b, fg_g, fg_r, 255);

        let mut i = 0;
        while i + 4 <= n {
            let m4 = core::ptr::read_unaligned(mask.as_ptr().add(i) as *const u32);
            if m4 == 0 {
                i += 4;
                continue;
            }
            let m_u8 = _mm_cvtsi32_si128(m4 as i32);
            let m_u16 = _mm_unpacklo_epi8(m_u8, zero); // [m0, m1, m2, m3, 0, 0, 0, 0]
            let dup2 = _mm_unpacklo_epi16(m_u16, m_u16); // [m0, m0, m1, m1, m2, m2, m3, m3]
            let a_lo = _mm_unpacklo_epi32(dup2, dup2); // [m0, m0, m0, m0, m1, m1, m1, m1]
            let a_hi = _mm_unpackhi_epi32(dup2, dup2); // [m2, m2, m2, m2, m3, m3, m3, m3]

            let inv_lo = _mm_sub_epi16(v255, a_lo);
            let inv_hi = _mm_sub_epi16(v255, a_hi);

            let d = _mm_loadu_si128(dst.as_ptr().add(i) as *const __m128i);
            let d_lo = _mm_unpacklo_epi8(d, zero);
            let d_hi = _mm_unpackhi_epi8(d, zero);

            let out_lo = div255_epu16(_mm_add_epi16(
                _mm_mullo_epi16(fg_vec, a_lo),
                _mm_mullo_epi16(d_lo, inv_lo),
            ));
            let out_hi = div255_epu16(_mm_add_epi16(
                _mm_mullo_epi16(fg_vec, a_hi),
                _mm_mullo_epi16(d_hi, inv_hi),
            ));

            let packed = _mm_packus_epi16(out_lo, out_hi);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, packed);
            i += 4;
        }
        if i < n {
            blit_glyph_mask_row_scalar(&mut dst[i..n], &mask[i..n], fg_rgb);
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn box_blur_row_u32(src: &[u32], dst: &mut [u32], radius: usize) {
        let n = src.len().min(dst.len());
        if n <= 2 * radius + 5 {
            box_blur_row_u32_scalar(src, dst, radius);
            return;
        }

        let win = 2 * radius + 1;
        let inv = blur_inv_q24(win);
        let inv_u64 = inv as u64;
        let r_isize = radius as isize;
        let max_x = (n - 1) as isize;

        let mut sb: u32 = 0;
        let mut sg: u32 = 0;
        let mut sr: u32 = 0;
        let mut sa: u32 = 0;

        for dx in -r_isize..=r_isize {
            let sx = dx.clamp(0, max_x) as usize;
            let px = src[sx];
            sb += px & 0xFF;
            sg += (px >> 8) & 0xFF;
            sr += (px >> 16) & 0xFF;
            sa += px >> 24;
        }

        // Left border `0..=radius`: leaves `(sb, sg, sr, sa)` at window sum for `x = radius`.
        for x in 0..=radius {
            let ob = ((sb as u64 * inv_u64) >> 24) as u32;
            let og = ((sg as u64 * inv_u64) >> 24) as u32;
            let or = ((sr as u64 * inv_u64) >> 24) as u32;
            let oa = ((sa as u64 * inv_u64) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;

            if x < radius {
                let x_i = x as isize;
                let rem_x = (x_i - r_isize).clamp(0, max_x) as usize;
                let add_x = (x_i + r_isize + 1).clamp(0, max_x) as usize;
                let p_rem = src[rem_x];
                let p_add = src[add_x];
                sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
                sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                sa = sa + (p_add >> 24) - (p_rem >> 24);
            }
        }

        // Interior 4-pixel-per-step SSE2 prefix-sum sliding window.
        let mask_ff = _mm_set1_epi32(0xFF);
        let inv_v = _mm_set1_epi32(inv as i32);
        let mut base_b = _mm_set1_epi32(sb as i32);
        let mut base_g = _mm_set1_epi32(sg as i32);
        let mut base_r = _mm_set1_epi32(sr as i32);
        let mut base_a = _mm_set1_epi32(sa as i32);

        let mut x = radius + 1;
        while x + radius + 4 <= n {
            let rem_v = _mm_loadu_si128(src.as_ptr().add(x - radius - 1) as *const __m128i);
            let add_v = _mm_loadu_si128(src.as_ptr().add(x + radius) as *const __m128i);

            let db = _mm_sub_epi32(_mm_and_si128(add_v, mask_ff), _mm_and_si128(rem_v, mask_ff));
            let dg = _mm_sub_epi32(
                _mm_and_si128(_mm_srli_epi32::<8>(add_v), mask_ff),
                _mm_and_si128(_mm_srli_epi32::<8>(rem_v), mask_ff),
            );
            let dr = _mm_sub_epi32(
                _mm_and_si128(_mm_srli_epi32::<16>(add_v), mask_ff),
                _mm_and_si128(_mm_srli_epi32::<16>(rem_v), mask_ff),
            );
            let da = _mm_sub_epi32(_mm_srli_epi32::<24>(add_v), _mm_srli_epi32::<24>(rem_v));

            // 4-lane intra-register inclusive prefix sum.
            let pb = _mm_add_epi32(db, _mm_slli_si128::<4>(db));
            let pb = _mm_add_epi32(pb, _mm_slli_si128::<8>(pb));
            let pg = _mm_add_epi32(dg, _mm_slli_si128::<4>(dg));
            let pg = _mm_add_epi32(pg, _mm_slli_si128::<8>(pg));
            let pr = _mm_add_epi32(dr, _mm_slli_si128::<4>(dr));
            let pr = _mm_add_epi32(pr, _mm_slli_si128::<8>(pr));
            let pa = _mm_add_epi32(da, _mm_slli_si128::<4>(da));
            let pa = _mm_add_epi32(pa, _mm_slli_si128::<8>(pa));

            let sums_b = _mm_add_epi32(base_b, pb);
            let sums_g = _mm_add_epi32(base_g, pg);
            let sums_r = _mm_add_epi32(base_r, pr);
            let sums_a = _mm_add_epi32(base_a, pa);

            let ob = blur_div_4px(sums_b, inv_v);
            let og = _mm_slli_epi32::<8>(blur_div_4px(sums_g, inv_v));
            let or = _mm_slli_epi32::<16>(blur_div_4px(sums_r, inv_v));
            let oa = _mm_slli_epi32::<24>(blur_div_4px(sums_a, inv_v));

            let out = _mm_or_si128(_mm_or_si128(ob, og), _mm_or_si128(or, oa));
            _mm_storeu_si128(dst.as_mut_ptr().add(x) as *mut __m128i, out);

            base_b = _mm_shuffle_epi32::<0xFF>(sums_b);
            base_g = _mm_shuffle_epi32::<0xFF>(sums_g);
            base_r = _mm_shuffle_epi32::<0xFF>(sums_r);
            base_a = _mm_shuffle_epi32::<0xFF>(sums_a);
            x += 4;
        }

        // Extract scalar sums for `x - 1` and finish right border.
        sb = _mm_cvtsi128_si32(base_b) as u32;
        sg = _mm_cvtsi128_si32(base_g) as u32;
        sr = _mm_cvtsi128_si32(base_r) as u32;
        sa = _mm_cvtsi128_si32(base_a) as u32;

        while x < n {
            let x_i = x as isize;
            let rem_x = (x_i - 1 - r_isize).clamp(0, max_x) as usize;
            let add_x = (x_i + r_isize).clamp(0, max_x) as usize;
            let p_rem = src[rem_x];
            let p_add = src[add_x];
            sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
            sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
            sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
            sa = sa + (p_add >> 24) - (p_rem >> 24);

            let ob = ((sb as u64 * inv_u64) >> 24) as u32;
            let og = ((sg as u64 * inv_u64) >> 24) as u32;
            let or = ((sr as u64 * inv_u64) >> 24) as u32;
            let oa = ((sa as u64 * inv_u64) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;
            x += 1;
        }
    }
}

// ── x86_64 AVX2 fast paths (8 pixels/iter) ───────────────────────────────────

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    /// Exact rounded `/255` on 16 unsigned 16-bit lanes (`0..=65025`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn div255_epu16_256(v: __m256i) -> __m256i {
        let bias = _mm256_set1_epi16(128);
        let t = _mm256_add_epi16(v, bias);
        _mm256_srli_epi16::<8>(_mm256_add_epi16(t, _mm256_srli_epi16::<8>(t)))
    }

    /// Replicate each pixel's alpha lane (lane 3, 7, 11, 15) across its 4 channels.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn splat_alpha_4px(src16: __m256i) -> __m256i {
        _mm256_shufflehi_epi16::<0xFF>(_mm256_shufflelo_epi16::<0xFF>(src16))
    }

    /// 8-lane inclusive prefix sum on `i32` vector.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn prefix_sum_8xi32(d: __m256i) -> __m256i {
        let s1 = _mm256_add_epi32(d, _mm256_slli_si256::<4>(d));
        let s2 = _mm256_add_epi32(s1, _mm256_slli_si256::<8>(s1));
        // Carry lane 3 of low 128-bit half into all 4 lanes of high 128-bit half.
        let carry_lo = _mm256_permute2x128_si256::<0x08>(s2, s2);
        let carry = _mm256_shuffle_epi32::<0xFF>(carry_lo);
        _mm256_add_epi32(s2, carry)
    }

    /// Broadcast lane 7 of an 8-lane `i32` vector to all 8 lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn broadcast_lane7_i32(v: __m256i) -> __m256i {
        let hi = _mm256_permute2x128_si256::<0x11>(v, v);
        _mm256_shuffle_epi32::<0xFF>(hi)
    }

    /// Multiply 8 `u32` sums by `inv_q24` and shift right by 24 -> 8 `u32` channels in `0..=255`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn blur_div_8px(sums: __m256i, inv_v: __m256i) -> __m256i {
        let even = _mm256_srli_epi64::<24>(_mm256_mul_epu32(sums, inv_v));
        let odd = _mm256_srli_epi64::<24>(_mm256_mul_epu32(_mm256_srli_epi64::<32>(sums), inv_v));
        _mm256_or_si256(even, _mm256_slli_epi64::<32>(odd))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn fill_u32(dst: &mut [u32], color: u32) {
        let v = _mm256_set1_epi32(color as i32);
        let mut ptr = dst.as_mut_ptr();
        let mut rem = dst.len();
        while rem >= 16 {
            _mm256_storeu_si256(ptr as *mut __m256i, v);
            _mm256_storeu_si256(ptr.add(8) as *mut __m256i, v);
            ptr = ptr.add(16);
            rem -= 16;
        }
        while rem >= 8 {
            _mm256_storeu_si256(ptr as *mut __m256i, v);
            ptr = ptr.add(8);
            rem -= 8;
        }
        if rem >= 4 {
            _mm_storeu_si128(ptr as *mut __m128i, _mm256_castsi256_si128(v));
            ptr = ptr.add(4);
            rem -= 4;
        }
        for i in 0..rem {
            *ptr.add(i) = color;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn blend_argb_over_row(dst: &mut [u32], src: &[u32]) {
        let n = dst.len().min(src.len());
        let zero = _mm256_setzero_si256();
        let v255 = _mm256_set1_epi16(255);
        let alpha_255_mask =
            _mm256_setr_epi16(0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255);

        let mut i = 0;
        while i + 8 <= n {
            let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);

            let s_lo = _mm256_unpacklo_epi8(s, zero);
            let s_hi = _mm256_unpackhi_epi8(s, zero);
            let d_lo = _mm256_unpacklo_epi8(d, zero);
            let d_hi = _mm256_unpackhi_epi8(d, zero);

            let a_lo = splat_alpha_4px(s_lo);
            let a_hi = splat_alpha_4px(s_hi);
            let inv_lo = _mm256_sub_epi16(v255, a_lo);
            let inv_hi = _mm256_sub_epi16(v255, a_hi);

            let s_lo_adj = _mm256_or_si256(s_lo, alpha_255_mask);
            let s_hi_adj = _mm256_or_si256(s_hi, alpha_255_mask);

            let out_lo = div255_epu16_256(_mm256_add_epi16(
                _mm256_mullo_epi16(s_lo_adj, a_lo),
                _mm256_mullo_epi16(d_lo, inv_lo),
            ));
            let out_hi = div255_epu16_256(_mm256_add_epi16(
                _mm256_mullo_epi16(s_hi_adj, a_hi),
                _mm256_mullo_epi16(d_hi, inv_hi),
            ));

            let packed = _mm256_packus_epi16(out_lo, out_hi);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, packed);
            i += 8;
        }
        if i < n {
            sse2::blend_argb_over_row(&mut dst[i..n], &src[i..n]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn blend_argb_premul_over_row(dst: &mut [u32], src: &[u32]) {
        let n = dst.len().min(src.len());
        let zero = _mm256_setzero_si256();
        let v255 = _mm256_set1_epi16(255);

        let mut i = 0;
        while i + 8 <= n {
            let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);

            let s_lo = _mm256_unpacklo_epi8(s, zero);
            let s_hi = _mm256_unpackhi_epi8(s, zero);
            let d_lo = _mm256_unpacklo_epi8(d, zero);
            let d_hi = _mm256_unpackhi_epi8(d, zero);

            let inv_lo = _mm256_sub_epi16(v255, splat_alpha_4px(s_lo));
            let inv_hi = _mm256_sub_epi16(v255, splat_alpha_4px(s_hi));

            let scaled_lo = div255_epu16_256(_mm256_mullo_epi16(d_lo, inv_lo));
            let scaled_hi = div255_epu16_256(_mm256_mullo_epi16(d_hi, inv_hi));

            let out = _mm256_adds_epu8(s, _mm256_packus_epi16(scaled_lo, scaled_hi));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out);
            i += 8;
        }
        if i < n {
            sse2::blend_argb_premul_over_row(&mut dst[i..n], &src[i..n]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn blend_solid_alpha_row(dst: &mut [u32], color: u32, alpha: u8) {
        let n = dst.len();
        let a = alpha as i16;
        let inv = _mm256_set1_epi16(255 - a);
        let zero = _mm256_setzero_si256();

        let sb = ((color & 0xFF) as i16) * a;
        let sg = (((color >> 8) & 0xFF) as i16) * a;
        let sr = (((color >> 16) & 0xFF) as i16) * a;
        let sa = 255 * a;
        let src_premul = _mm256_setr_epi16(
            sb, sg, sr, sa, sb, sg, sr, sa, sb, sg, sr, sa, sb, sg, sr, sa,
        );

        let mut i = 0;
        while i + 8 <= n {
            let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            let d_lo = _mm256_unpacklo_epi8(d, zero);
            let d_hi = _mm256_unpackhi_epi8(d, zero);

            let out_lo =
                div255_epu16_256(_mm256_add_epi16(src_premul, _mm256_mullo_epi16(d_lo, inv)));
            let out_hi =
                div255_epu16_256(_mm256_add_epi16(src_premul, _mm256_mullo_epi16(d_hi, inv)));

            let packed = _mm256_packus_epi16(out_lo, out_hi);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, packed);
            i += 8;
        }
        if i < n {
            sse2::blend_solid_alpha_row(&mut dst[i..n], color, alpha);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn blit_glyph_mask_row(dst: &mut [u32], mask: &[u8], fg_rgb: u32) {
        let n = dst.len().min(mask.len());
        let zero256 = _mm256_setzero_si256();
        let zero128 = _mm_setzero_si128();
        let v255 = _mm256_set1_epi16(255);
        let fg_b = (fg_rgb & 0xFF) as i16;
        let fg_g = ((fg_rgb >> 8) & 0xFF) as i16;
        let fg_r = ((fg_rgb >> 16) & 0xFF) as i16;
        let fg_vec = _mm256_setr_epi16(
            fg_b, fg_g, fg_r, 255, fg_b, fg_g, fg_r, 255, fg_b, fg_g, fg_r, 255, fg_b, fg_g, fg_r,
            255,
        );

        let mut i = 0;
        while i + 8 <= n {
            let m8 = core::ptr::read_unaligned(mask.as_ptr().add(i) as *const u64);
            if m8 == 0 {
                i += 8;
                continue;
            }
            let lo4 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(m8 as u32 as i32), zero128);
            let hi4 = _mm_unpacklo_epi8(_mm_cvtsi32_si128((m8 >> 32) as u32 as i32), zero128);
            let m16 = _mm256_set_m128i(hi4, lo4);
            let dup2 = _mm256_unpacklo_epi16(m16, m16);
            let a_lo = _mm256_unpacklo_epi32(dup2, dup2);
            let a_hi = _mm256_unpackhi_epi32(dup2, dup2);

            let inv_lo = _mm256_sub_epi16(v255, a_lo);
            let inv_hi = _mm256_sub_epi16(v255, a_hi);

            let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            let d_lo = _mm256_unpacklo_epi8(d, zero256);
            let d_hi = _mm256_unpackhi_epi8(d, zero256);

            let out_lo = div255_epu16_256(_mm256_add_epi16(
                _mm256_mullo_epi16(fg_vec, a_lo),
                _mm256_mullo_epi16(d_lo, inv_lo),
            ));
            let out_hi = div255_epu16_256(_mm256_add_epi16(
                _mm256_mullo_epi16(fg_vec, a_hi),
                _mm256_mullo_epi16(d_hi, inv_hi),
            ));

            let packed = _mm256_packus_epi16(out_lo, out_hi);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, packed);
            i += 8;
        }
        if i < n {
            sse2::blit_glyph_mask_row(&mut dst[i..n], &mask[i..n], fg_rgb);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn box_blur_row_u32(src: &[u32], dst: &mut [u32], radius: usize) {
        let n = src.len().min(dst.len());
        if n <= 2 * radius + 9 {
            sse2::box_blur_row_u32(src, dst, radius);
            return;
        }

        let win = 2 * radius + 1;
        let inv = blur_inv_q24(win);
        let inv_u64 = inv as u64;
        let r_isize = radius as isize;
        let max_x = (n - 1) as isize;

        let mut sb: u32 = 0;
        let mut sg: u32 = 0;
        let mut sr: u32 = 0;
        let mut sa: u32 = 0;

        for dx in -r_isize..=r_isize {
            let sx = dx.clamp(0, max_x) as usize;
            let px = src[sx];
            sb += px & 0xFF;
            sg += (px >> 8) & 0xFF;
            sr += (px >> 16) & 0xFF;
            sa += px >> 24;
        }

        // Left border `0..=radius`: leaves `(sb, sg, sr, sa)` at window sum for `x = radius`.
        for x in 0..=radius {
            let ob = ((sb as u64 * inv_u64) >> 24) as u32;
            let og = ((sg as u64 * inv_u64) >> 24) as u32;
            let or = ((sr as u64 * inv_u64) >> 24) as u32;
            let oa = ((sa as u64 * inv_u64) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;

            if x < radius {
                let x_i = x as isize;
                let rem_x = (x_i - r_isize).clamp(0, max_x) as usize;
                let add_x = (x_i + r_isize + 1).clamp(0, max_x) as usize;
                let p_rem = src[rem_x];
                let p_add = src[add_x];
                sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
                sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                sa = sa + (p_add >> 24) - (p_rem >> 24);
            }
        }

        // Interior 8-pixel-per-step AVX2 prefix-sum sliding window.
        let mask_ff = _mm256_set1_epi32(0xFF);
        let inv_v = _mm256_set1_epi32(inv as i32);
        let mut base_b = _mm256_set1_epi32(sb as i32);
        let mut base_g = _mm256_set1_epi32(sg as i32);
        let mut base_r = _mm256_set1_epi32(sr as i32);
        let mut base_a = _mm256_set1_epi32(sa as i32);

        let mut x = radius + 1;
        while x + radius + 8 <= n {
            let rem_v = _mm256_loadu_si256(src.as_ptr().add(x - radius - 1) as *const __m256i);
            let add_v = _mm256_loadu_si256(src.as_ptr().add(x + radius) as *const __m256i);

            let db = _mm256_sub_epi32(
                _mm256_and_si256(add_v, mask_ff),
                _mm256_and_si256(rem_v, mask_ff),
            );
            let dg = _mm256_sub_epi32(
                _mm256_and_si256(_mm256_srli_epi32::<8>(add_v), mask_ff),
                _mm256_and_si256(_mm256_srli_epi32::<8>(rem_v), mask_ff),
            );
            let dr = _mm256_sub_epi32(
                _mm256_and_si256(_mm256_srli_epi32::<16>(add_v), mask_ff),
                _mm256_and_si256(_mm256_srli_epi32::<16>(rem_v), mask_ff),
            );
            let da = _mm256_sub_epi32(
                _mm256_srli_epi32::<24>(add_v),
                _mm256_srli_epi32::<24>(rem_v),
            );

            let sums_b = _mm256_add_epi32(base_b, prefix_sum_8xi32(db));
            let sums_g = _mm256_add_epi32(base_g, prefix_sum_8xi32(dg));
            let sums_r = _mm256_add_epi32(base_r, prefix_sum_8xi32(dr));
            let sums_a = _mm256_add_epi32(base_a, prefix_sum_8xi32(da));

            let ob = blur_div_8px(sums_b, inv_v);
            let og = _mm256_slli_epi32::<8>(blur_div_8px(sums_g, inv_v));
            let or = _mm256_slli_epi32::<16>(blur_div_8px(sums_r, inv_v));
            let oa = _mm256_slli_epi32::<24>(blur_div_8px(sums_a, inv_v));

            let out = _mm256_or_si256(_mm256_or_si256(ob, og), _mm256_or_si256(or, oa));
            _mm256_storeu_si256(dst.as_mut_ptr().add(x) as *mut __m256i, out);

            base_b = broadcast_lane7_i32(sums_b);
            base_g = broadcast_lane7_i32(sums_g);
            base_r = broadcast_lane7_i32(sums_r);
            base_a = broadcast_lane7_i32(sums_a);
            x += 8;
        }

        // Extract scalar sums for `x - 1` and finish right border.
        sb = _mm_cvtsi128_si32(_mm256_castsi256_si128(base_b)) as u32;
        sg = _mm_cvtsi128_si32(_mm256_castsi256_si128(base_g)) as u32;
        sr = _mm_cvtsi128_si32(_mm256_castsi256_si128(base_r)) as u32;
        sa = _mm_cvtsi128_si32(_mm256_castsi256_si128(base_a)) as u32;

        while x < n {
            let x_i = x as isize;
            let rem_x = (x_i - 1 - r_isize).clamp(0, max_x) as usize;
            let add_x = (x_i + r_isize).clamp(0, max_x) as usize;
            let p_rem = src[rem_x];
            let p_add = src[add_x];
            sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
            sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
            sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
            sa = sa + (p_add >> 24) - (p_rem >> 24);

            let ob = ((sb as u64 * inv_u64) >> 24) as u32;
            let og = ((sg as u64 * inv_u64) >> 24) as u32;
            let or = ((sr as u64 * inv_u64) >> 24) as u32;
            let oa = ((sa as u64 * inv_u64) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;
            x += 1;
        }
    }
}

// ── AArch64 NEON fast paths (4–8 pixels/iter) ────────────────────────────────

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub mod neon {
    use super::*;
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn div255_u16x8(v: uint16x8_t) -> uint8x8_t {
        let t = vaddq_u16(v, vdupq_n_u16(128));
        vmovn_u16(vshrq_n_u16::<8>(vaddq_u16(t, vshrq_n_u16::<8>(t))))
    }

    #[inline(always)]
    unsafe fn prefix_sum_4xi32(d: int32x4_t) -> int32x4_t {
        let zero = vdupq_n_s32(0);
        let s1 = vaddq_s32(d, vextq_s32::<3>(zero, d));
        vaddq_s32(s1, vextq_s32::<2>(zero, s1))
    }

    #[inline(always)]
    unsafe fn blur_div_4px(sums: uint32x4_t, inv_v: uint32x2_t) -> uint32x4_t {
        let lo = vshrq_n_u64::<24>(vmull_u32(vget_low_u32(sums), inv_v));
        let hi = vshrq_n_u64::<24>(vmull_u32(vget_high_u32(sums), inv_v));
        vcombine_u32(vmovn_u64(lo), vmovn_u64(hi))
    }

    pub unsafe fn fill_u32(dst: &mut [u32], color: u32) {
        let v = vdupq_n_u32(color);
        let mut ptr = dst.as_mut_ptr();
        let mut rem = dst.len();
        while rem >= 8 {
            vst1q_u32(ptr, v);
            vst1q_u32(ptr.add(4), v);
            ptr = ptr.add(8);
            rem -= 8;
        }
        while rem >= 4 {
            vst1q_u32(ptr, v);
            ptr = ptr.add(4);
            rem -= 4;
        }
        for i in 0..rem {
            *ptr.add(i) = color;
        }
    }

    pub unsafe fn blend_argb_over_row(dst: &mut [u32], src: &[u32]) {
        let n = dst.len().min(src.len());
        let v255 = vdup_n_u8(255);
        let mut i = 0;
        while i + 8 <= n {
            // Deinterleave 8 ARGB pixels into 4 × uint8x8_t (B, G, R, A).
            let s = vld4_u8(src.as_ptr().add(i) as *const u8);
            let d = vld4_u8(dst.as_ptr().add(i) as *const u8);
            let a = s.3;
            let inv = vsub_u8(v255, a);

            let ob = div255_u16x8(vmlal_u8(vmull_u8(s.0, a), d.0, inv));
            let og = div255_u16x8(vmlal_u8(vmull_u8(s.1, a), d.1, inv));
            let or = div255_u16x8(vmlal_u8(vmull_u8(s.2, a), d.2, inv));
            let oa = div255_u16x8(vmlal_u8(vmull_u8(v255, a), d.3, inv));

            vst4_u8(dst.as_mut_ptr().add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));
            i += 8;
        }
        if i < n {
            blend_argb_over_row_scalar(&mut dst[i..n], &src[i..n]);
        }
    }

    pub unsafe fn blend_argb_premul_over_row(dst: &mut [u32], src: &[u32]) {
        let n = dst.len().min(src.len());
        let v255 = vdup_n_u8(255);
        let mut i = 0;
        while i + 8 <= n {
            let s = vld4_u8(src.as_ptr().add(i) as *const u8);
            let d = vld4_u8(dst.as_ptr().add(i) as *const u8);
            let inv = vsub_u8(v255, s.3);

            let ob = vqadd_u8(s.0, div255_u16x8(vmull_u8(d.0, inv)));
            let og = vqadd_u8(s.1, div255_u16x8(vmull_u8(d.1, inv)));
            let or = vqadd_u8(s.2, div255_u16x8(vmull_u8(d.2, inv)));
            let oa = vqadd_u8(s.3, div255_u16x8(vmull_u8(d.3, inv)));

            vst4_u8(dst.as_mut_ptr().add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));
            i += 8;
        }
        if i < n {
            blend_argb_premul_over_row_scalar(&mut dst[i..n], &src[i..n]);
        }
    }

    pub unsafe fn blend_solid_alpha_row(dst: &mut [u32], color: u32, alpha: u8) {
        let n = dst.len();
        let a = alpha as u16;
        let inv = vdup_n_u8(255 - alpha);
        let sb = vdupq_n_u16(((color & 0xFF) as u16) * a);
        let sg = vdupq_n_u16((((color >> 8) & 0xFF) as u16) * a);
        let sr = vdupq_n_u16((((color >> 16) & 0xFF) as u16) * a);
        let sa = vdupq_n_u16(255 * a);

        let mut i = 0;
        while i + 8 <= n {
            let d = vld4_u8(dst.as_ptr().add(i) as *const u8);
            let ob = div255_u16x8(vmlal_u8(sb, d.0, inv));
            let og = div255_u16x8(vmlal_u8(sg, d.1, inv));
            let or = div255_u16x8(vmlal_u8(sr, d.2, inv));
            let oa = div255_u16x8(vmlal_u8(sa, d.3, inv));
            vst4_u8(dst.as_mut_ptr().add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));
            i += 8;
        }
        if i < n {
            blend_solid_alpha_row_scalar(&mut dst[i..n], color, alpha);
        }
    }

    pub unsafe fn blit_glyph_mask_row(dst: &mut [u32], mask: &[u8], fg_rgb: u32) {
        let n = dst.len().min(mask.len());
        let v255 = vdup_n_u8(255);
        let fg_b = vdup_n_u8((fg_rgb & 0xFF) as u8);
        let fg_g = vdup_n_u8(((fg_rgb >> 8) & 0xFF) as u8);
        let fg_r = vdup_n_u8(((fg_rgb >> 16) & 0xFF) as u8);

        let mut i = 0;
        while i + 8 <= n {
            let m8 = core::ptr::read_unaligned(mask.as_ptr().add(i) as *const u64);
            if m8 == 0 {
                i += 8;
                continue;
            }
            let a = vld1_u8(mask.as_ptr().add(i));
            let inv = vsub_u8(v255, a);
            let d = vld4_u8(dst.as_ptr().add(i) as *const u8);

            let ob = div255_u16x8(vmlal_u8(vmull_u8(fg_b, a), d.0, inv));
            let og = div255_u16x8(vmlal_u8(vmull_u8(fg_g, a), d.1, inv));
            let or = div255_u16x8(vmlal_u8(vmull_u8(fg_r, a), d.2, inv));
            let oa = div255_u16x8(vmlal_u8(vmull_u8(v255, a), d.3, inv));

            vst4_u8(dst.as_mut_ptr().add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));
            i += 8;
        }
        if i < n {
            blit_glyph_mask_row_scalar(&mut dst[i..n], &mask[i..n], fg_rgb);
        }
    }

    pub unsafe fn box_blur_row_u32(src: &[u32], dst: &mut [u32], radius: usize) {
        let n = src.len().min(dst.len());
        if n <= 2 * radius + 5 {
            box_blur_row_u32_scalar(src, dst, radius);
            return;
        }

        let win = 2 * radius + 1;
        let inv = blur_inv_q24(win);
        let inv_u64 = inv as u64;
        let r_isize = radius as isize;
        let max_x = (n - 1) as isize;

        let mut sb: u32 = 0;
        let mut sg: u32 = 0;
        let mut sr: u32 = 0;
        let mut sa: u32 = 0;

        for dx in -r_isize..=r_isize {
            let sx = dx.clamp(0, max_x) as usize;
            let px = src[sx];
            sb += px & 0xFF;
            sg += (px >> 8) & 0xFF;
            sr += (px >> 16) & 0xFF;
            sa += px >> 24;
        }

        for x in 0..=radius {
            let ob = ((sb as u64 * inv_u64) >> 24) as u32;
            let og = ((sg as u64 * inv_u64) >> 24) as u32;
            let or = ((sr as u64 * inv_u64) >> 24) as u32;
            let oa = ((sa as u64 * inv_u64) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;

            if x < radius {
                let x_i = x as isize;
                let rem_x = (x_i - r_isize).clamp(0, max_x) as usize;
                let add_x = (x_i + r_isize + 1).clamp(0, max_x) as usize;
                let p_rem = src[rem_x];
                let p_add = src[add_x];
                sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
                sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                sa = sa + (p_add >> 24) - (p_rem >> 24);
            }
        }

        let mask_ff = vdupq_n_u32(0xFF);
        let inv_v = vdup_n_u32(inv);
        let mut base_b = vdupq_n_s32(sb as i32);
        let mut base_g = vdupq_n_s32(sg as i32);
        let mut base_r = vdupq_n_s32(sr as i32);
        let mut base_a = vdupq_n_s32(sa as i32);

        let mut x = radius + 1;
        while x + radius + 4 <= n {
            let rem_v = vld1q_u32(src.as_ptr().add(x - radius - 1));
            let add_v = vld1q_u32(src.as_ptr().add(x + radius));

            let db = vsubq_s32(
                vreinterpretq_s32_u32(vandq_u32(add_v, mask_ff)),
                vreinterpretq_s32_u32(vandq_u32(rem_v, mask_ff)),
            );
            let dg = vsubq_s32(
                vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32::<8>(add_v), mask_ff)),
                vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32::<8>(rem_v), mask_ff)),
            );
            let dr = vsubq_s32(
                vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32::<16>(add_v), mask_ff)),
                vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32::<16>(rem_v), mask_ff)),
            );
            let da = vsubq_s32(
                vreinterpretq_s32_u32(vshrq_n_u32::<24>(add_v)),
                vreinterpretq_s32_u32(vshrq_n_u32::<24>(rem_v)),
            );

            let sums_b = vaddq_s32(base_b, prefix_sum_4xi32(db));
            let sums_g = vaddq_s32(base_g, prefix_sum_4xi32(dg));
            let sums_r = vaddq_s32(base_r, prefix_sum_4xi32(dr));
            let sums_a = vaddq_s32(base_a, prefix_sum_4xi32(da));

            let ob = blur_div_4px(vreinterpretq_u32_s32(sums_b), inv_v);
            let og = vshlq_n_u32::<8>(blur_div_4px(vreinterpretq_u32_s32(sums_g), inv_v));
            let or = vshlq_n_u32::<16>(blur_div_4px(vreinterpretq_u32_s32(sums_r), inv_v));
            let oa = vshlq_n_u32::<24>(blur_div_4px(vreinterpretq_u32_s32(sums_a), inv_v));

            let out = vorrq_u32(vorrq_u32(ob, og), vorrq_u32(or, oa));
            vst1q_u32(dst.as_mut_ptr().add(x), out);

            base_b = vdupq_laneq_s32::<3>(sums_b);
            base_g = vdupq_laneq_s32::<3>(sums_g);
            base_r = vdupq_laneq_s32::<3>(sums_r);
            base_a = vdupq_laneq_s32::<3>(sums_a);
            x += 4;
        }

        sb = vgetq_lane_s32::<0>(base_b) as u32;
        sg = vgetq_lane_s32::<0>(base_g) as u32;
        sr = vgetq_lane_s32::<0>(base_r) as u32;
        sa = vgetq_lane_s32::<0>(base_a) as u32;

        while x < n {
            let x_i = x as isize;
            let rem_x = (x_i - 1 - r_isize).clamp(0, max_x) as usize;
            let add_x = (x_i + r_isize).clamp(0, max_x) as usize;
            let p_rem = src[rem_x];
            let p_add = src[add_x];
            sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
            sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
            sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
            sa = sa + (p_add >> 24) - (p_rem >> 24);

            let ob = ((sb as u64 * inv_u64) >> 24) as u32;
            let og = ((sg as u64 * inv_u64) >> 24) as u32;
            let or = ((sr as u64 * inv_u64) >> 24) as u32;
            let oa = ((sa as u64 * inv_u64) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;
            x += 1;
        }
    }
}

// ── Host unit tests & 1920×1080 microbenchmark ───────────────────────────────

#[cfg(test)]
mod tests {
    extern crate std;
    use std::vec;
    use std::vec::Vec;
    use super::*;

    const LENGTHS: &[usize] = &[0, 1, 3, 7, 8, 15, 16, 31, 63, 1920];

    fn gen_pixels(len: usize, seed: u64) -> Vec<u32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut px = (s >> 32) as u32;
            // Ensure edge alphas (0 and 255) appear regularly.
            if i % 11 == 0 {
                px &= 0x00FF_FFFF;
            } else if i % 13 == 0 {
                px |= 0xFF00_0000;
            }
            out.push(px);
        }
        out
    }

    fn gen_premul_pixels(len: usize, seed: u64) -> Vec<u32> {
        gen_pixels(len, seed)
            .into_iter()
            .map(|px| {
                let a = px >> 24;
                let r = div255_round(((px >> 16) & 0xFF) * a);
                let g = div255_round(((px >> 8) & 0xFF) * a);
                let b = div255_round((px & 0xFF) * a);
                (a << 24) | (r << 16) | (g << 8) | b
            })
            .collect()
    }

    fn gen_mask(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed ^ 0xD1B5_4A32_D192_ED03;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let m = match i % 19 {
                0..=5 => 0,
                6 => 255,
                _ => (s >> 56) as u8,
            };
            out.push(m);
        }
        out
    }

    #[test]
    fn div255_round_is_exact_over_full_range() {
        for x in 0..=65025u32 {
            assert_eq!(div255_round(x), (x + 127) / 255, "mismatch at x={x}");
        }
    }

    #[test]
    fn fill_u32_parity_all_lengths_and_unaligned() {
        for &len in LENGTHS {
            let color = 0xDEADBEEF;
            let mut expected = vec![0x11223344u32; len + 3];
            fill_u32_scalar(&mut expected[1..1 + len], color);

            let mut actual = vec![0x11223344u32; len + 3];
            fill_u32_fast(&mut actual[1..1 + len], color);
            assert_eq!(actual, expected, "dispatch fill_u32 mismatch len={len}");

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                let mut sse = vec![0x11223344u32; len + 3];
                unsafe { sse2::fill_u32(&mut sse[1..1 + len], color) };
                assert_eq!(sse, expected, "sse2 fill_u32 mismatch len={len}");
                if simd_level() == SimdLevel::Avx2 {
                    let mut avx = vec![0x11223344u32; len + 3];
                    unsafe { avx2::fill_u32(&mut avx[1..1 + len], color) };
                    assert_eq!(avx, expected, "avx2 fill_u32 mismatch len={len}");
                }
            }
        }
    }

    #[test]
    fn blend_argb_over_parity_all_lengths_and_unaligned() {
        for &len in LENGTHS {
            let base = gen_pixels(len + 3, 1);
            let src = gen_pixels(len + 3, 2);

            let mut expected = base.clone();
            blend_argb_over_row_scalar(&mut expected[1..1 + len], &src[2..2 + len]);

            let mut actual = base.clone();
            blend_argb_over_row(&mut actual[1..1 + len], &src[2..2 + len]);
            assert_eq!(actual, expected, "dispatch blend_argb_over mismatch len={len}");

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                let mut sse = base.clone();
                unsafe { sse2::blend_argb_over_row(&mut sse[1..1 + len], &src[2..2 + len]) };
                assert_eq!(sse, expected, "sse2 blend_argb_over mismatch len={len}");
                if simd_level() == SimdLevel::Avx2 {
                    let mut avx = base.clone();
                    unsafe { avx2::blend_argb_over_row(&mut avx[1..1 + len], &src[2..2 + len]) };
                    assert_eq!(avx, expected, "avx2 blend_argb_over mismatch len={len}");
                }
            }
        }
    }

    #[test]
    fn blend_argb_premul_over_parity_all_lengths() {
        for &len in LENGTHS {
            let base = gen_pixels(len + 3, 10);
            let src = gen_premul_pixels(len + 3, 20);

            let mut expected = base.clone();
            blend_argb_premul_over_row_scalar(&mut expected[1..1 + len], &src[1..1 + len]);

            let mut actual = base.clone();
            blend_argb_premul_over_row(&mut actual[1..1 + len], &src[1..1 + len]);
            assert_eq!(actual, expected, "dispatch premul mismatch len={len}");

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                let mut sse = base.clone();
                unsafe { sse2::blend_argb_premul_over_row(&mut sse[1..1 + len], &src[1..1 + len]) };
                assert_eq!(sse, expected, "sse2 premul mismatch len={len}");
                if simd_level() == SimdLevel::Avx2 {
                    let mut avx = base.clone();
                    unsafe {
                        avx2::blend_argb_premul_over_row(&mut avx[1..1 + len], &src[1..1 + len])
                    };
                    assert_eq!(avx, expected, "avx2 premul mismatch len={len}");
                }
            }
        }
    }

    #[test]
    fn blend_solid_alpha_parity_all_lengths_and_alphas() {
        let color = 0xFF3A7BD5;
        for &alpha in &[0u8, 1, 64, 128, 200, 254, 255] {
            for &len in LENGTHS {
                let base = gen_pixels(len + 3, 30 + alpha as u64);

                let mut expected = base.clone();
                blend_solid_alpha_row_scalar(&mut expected[1..1 + len], color, alpha);

                let mut actual = base.clone();
                blend_solid_alpha_row(&mut actual[1..1 + len], color, alpha);
                assert_eq!(
                    actual, expected,
                    "dispatch blend_solid_alpha mismatch len={len} alpha={alpha}"
                );

                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                if alpha > 0 && alpha < 255 {
                    let mut sse = base.clone();
                    unsafe { sse2::blend_solid_alpha_row(&mut sse[1..1 + len], color, alpha) };
                    assert_eq!(sse, expected, "sse2 solid_alpha mismatch len={len} alpha={alpha}");
                    if simd_level() == SimdLevel::Avx2 {
                        let mut avx = base.clone();
                        unsafe { avx2::blend_solid_alpha_row(&mut avx[1..1 + len], color, alpha) };
                        assert_eq!(
                            avx, expected,
                            "avx2 solid_alpha mismatch len={len} alpha={alpha}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn blit_glyph_mask_parity_all_lengths_and_unaligned() {
        let fg = 0x00F5_E0DC;
        for &len in LENGTHS {
            let base = gen_pixels(len + 3, 40);
            let mask = gen_mask(len + 5, 41);

            let mut expected = base.clone();
            blit_glyph_mask_row_scalar(&mut expected[1..1 + len], &mask[3..3 + len], fg);

            let mut actual = base.clone();
            blit_glyph_mask_row(&mut actual[1..1 + len], &mask[3..3 + len], fg);
            assert_eq!(actual, expected, "dispatch blit_glyph_mask mismatch len={len}");

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                let mut sse = base.clone();
                unsafe { sse2::blit_glyph_mask_row(&mut sse[1..1 + len], &mask[3..3 + len], fg) };
                assert_eq!(sse, expected, "sse2 blit_glyph_mask mismatch len={len}");
                if simd_level() == SimdLevel::Avx2 {
                    let mut avx = base.clone();
                    unsafe {
                        avx2::blit_glyph_mask_row(&mut avx[1..1 + len], &mask[3..3 + len], fg)
                    };
                    assert_eq!(avx, expected, "avx2 blit_glyph_mask mismatch len={len}");
                }
            }
        }
    }

    #[test]
    fn box_blur_row_parity_all_lengths_and_radii() {
        for &radius in &[0usize, 1, 2, 5, 12, 32] {
            for &len in LENGTHS {
                let src = gen_pixels(len + 3, 50 + radius as u64);

                let mut expected = vec![0xAAAA_AAAAu32; len + 3];
                box_blur_row_u32_scalar(&src[1..1 + len], &mut expected[2..2 + len], radius);

                let mut actual = vec![0xAAAA_AAAAu32; len + 3];
                box_blur_row_u32(&src[1..1 + len], &mut actual[2..2 + len], radius);
                assert_eq!(
                    actual, expected,
                    "dispatch box_blur_row mismatch len={len} radius={radius}"
                );

                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                if radius > 0 {
                    let mut sse = vec![0xAAAA_AAAAu32; len + 3];
                    unsafe {
                        sse2::box_blur_row_u32(&src[1..1 + len], &mut sse[2..2 + len], radius)
                    };
                    assert_eq!(sse, expected, "sse2 box_blur_row mismatch len={len} r={radius}");
                    if simd_level() == SimdLevel::Avx2 {
                        let mut avx = vec![0xAAAA_AAAAu32; len + 3];
                        unsafe {
                            avx2::box_blur_row_u32(&src[1..1 + len], &mut avx[2..2 + len], radius)
                        };
                        assert_eq!(
                            avx, expected,
                            "avx2 box_blur_row mismatch len={len} r={radius}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn box_blur_preserves_solid_colors_exactly() {
        for &c in &[0x0000_0000u32, 0xFFFF_FFFF, 0x8012_3456, 0xFFFE_7F01] {
            let src = vec![c; 128];
            let mut dst = vec![0u32; 128];
            for &r in &[1usize, 3, 8, 16, 40] {
                box_blur_row_u32(&src, &mut dst, r);
                assert!(dst.iter().all(|&p| p == c), "solid color {c:#010X} drifted at r={r}");
            }
        }
    }

    #[test]
    fn bench_1080p_throughput() {
        use std::hint::black_box;
        use std::time::Instant;

        const W: usize = 1920;
        const H: usize = 1080;
        const PIXELS: usize = W * H;
        const BYTES_PER_FRAME: f64 = (PIXELS * 4) as f64;
        const ITERS: usize = 20;

        let src = gen_pixels(PIXELS, 100);
        let mask = gen_mask(PIXELS, 101);
        let mut dst = gen_pixels(PIXELS, 102);
        let mut blur_out = vec![0u32; PIXELS];

        let run = |name: &str, f: &mut dyn FnMut()| {
            // Warmup
            f();
            let t0 = Instant::now();
            for _ in 0..ITERS {
                f();
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let us_per_frame = (elapsed / ITERS as f64) * 1e6;
            let mb_per_s = (BYTES_PER_FRAME * ITERS as f64) / (1024.0 * 1024.0) / elapsed;
            std::eprintln!(
                "[simd_blit 1920x1080 {:?}] {:<28} {:>8.1} us/frame  {:>9.1} MB/s",
                simd_level(),
                name,
                us_per_frame,
                mb_per_s
            );
        };

        run("fill_u32_scalar", &mut || {
            fill_u32_scalar(black_box(&mut dst), 0xFF1E_1E2E);
        });
        run("fill_u32_fast (SIMD)", &mut || {
            fill_u32_fast(black_box(&mut dst), 0xFF1E_1E2E);
        });

        run("blend_argb_over_scalar", &mut || {
            blend_argb_over_row_scalar(black_box(&mut dst), black_box(&src));
        });
        run("blend_argb_over (SIMD)", &mut || {
            blend_argb_over_row(black_box(&mut dst), black_box(&src));
        });

        run("blend_solid_alpha_scalar", &mut || {
            blend_solid_alpha_row_scalar(black_box(&mut dst), 0xFF3A7BD5, 160);
        });
        run("blend_solid_alpha (SIMD)", &mut || {
            blend_solid_alpha_row(black_box(&mut dst), 0xFF3A7BD5, 160);
        });

        run("blit_glyph_mask_scalar", &mut || {
            blit_glyph_mask_row_scalar(black_box(&mut dst), black_box(&mask), 0x00F5_E0DC);
        });
        run("blit_glyph_mask (SIMD)", &mut || {
            blit_glyph_mask_row(black_box(&mut dst), black_box(&mask), 0x00F5_E0DC);
        });

        run("box_blur_row_scalar (r=8)", &mut || {
            for y in 0..H {
                let o = y * W;
                box_blur_row_u32_scalar(
                    black_box(&src[o..o + W]),
                    black_box(&mut blur_out[o..o + W]),
                    8,
                );
            }
        });
        run("box_blur_row (SIMD, r=8)", &mut || {
            for y in 0..H {
                let o = y * W;
                box_blur_row_u32(
                    black_box(&src[o..o + W]),
                    black_box(&mut blur_out[o..o + W]),
                    8,
                );
            }
        });
    }
}
