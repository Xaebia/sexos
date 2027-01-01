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
/// When `radius <= 127` and `height >= 2 * radius + 4` (every realistic UI/frame
/// blur), fuses Pass 1 (horizontal SIMD blur) and Pass 2 (vertical row-major
/// SIMD blur) over a compact `(2 * radius + 2)`-row ring buffer + whole-row
/// `u16` accumulators inside `scratch`, eliminating 8+ MiB intermediate DRAM
/// traffic and multi-strip stride jumps. For tiny heights or large radii, falls
/// back to the 2-pass L1-tiled row-major path. Bit-exact (0 LSB diff) across
/// scalar, SSE2, AVX2, and NEON.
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
    let buf_needed = match (height - 1).checked_mul(stride).and_then(|v| v.checked_add(width)) {
        Some(v) => v,
        None => return,
    };
    if scratch.len() < needed || buf.len() < buf_needed {
        return;
    }

    // Fused single-pass streaming ring-buffer path when `scratch` fits
    // `(2 * radius + 2)` horizontal rows + 2 rows of packed `u16` accumulators.
    if radius <= 127 && height >= 2 * radius + 4 {
        box_blur_2d_fused_u16(buf, width, height, stride, radius, scratch);
        return;
    }

    // Pass 1: Horizontal SIMD blur from `buf` -> `scratch` (tightly packed).
    for y in 0..height {
        let src_row = &buf[y * stride..y * stride + width];
        let dst_row = &mut scratch[y * width..(y + 1) * width];
        box_blur_row_u32(src_row, dst_row, radius);
    }

    // Pass 2: Row-major L1-tiled vertical sliding-window blur from `scratch` -> `buf`.
    if radius > MAX_SIMD_BLUR_RADIUS {
        box_blur_2d_pass2_scalar(buf, scratch, width, height, stride, radius);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe {
                avx2::box_blur_2d_pass2(buf, scratch, width, height, stride, radius)
            },
            SimdLevel::Sse2 => unsafe {
                sse2::box_blur_2d_pass2(buf, scratch, width, height, stride, radius)
            },
            _ => box_blur_2d_pass2_scalar(buf, scratch, width, height, stride, radius),
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::box_blur_2d_pass2(buf, scratch, width, height, stride, radius) };
        return;
    }
    #[allow(unreachable_code)]
    box_blur_2d_pass2_scalar(buf, scratch, width, height, stride, radius);
}

/// Fused streaming 2D box blur for `radius <= 127` and `height >= 2 * radius + 4`.
/// Partitions caller's `scratch` into:
/// - `ring`: `(2 * radius + 2) * width` `u32`s (stays L2-resident: ~200 KiB at 1080p r=12)
/// - `acc`: `2 * width` `u32`s = one contiguous interleaved `[u16; 4 * width]` channel-sum
///   stream (`[b0,g0,r0,a0, b1,g1,r1,a1, ...]`, L1-resident: 15 KiB, only 4 total memory streams
///   and zero `vld4`/`vst4` deinterleave/interleave permutes!).
/// Reads each row of `buf` once and writes each output row of `buf` strictly sequentially.
fn box_blur_2d_fused_u16(
    buf: &mut [u32],
    width: usize,
    height: usize,
    stride: usize,
    radius: usize,
    scratch: &mut [u32],
) {
    let ring_rows = 2 * radius + 2;
    let ring_len = ring_rows * width;
    let (ring, acc_u32) = scratch[..ring_len + 2 * width].split_at_mut(ring_len);
    // SAFETY: `acc_u32` has length `2 * width` `u32`s (= `4 * width` `u16`s),
    // `align_of::<u32>() == 4 >= align_of::<u16>() == 2`, and `acc_u32` is exclusively borrowed.
    let acc = unsafe { core::slice::from_raw_parts_mut(acc_u32.as_mut_ptr() as *mut u16, 4 * width) };

    // Horizontally blur initial rows `0..=radius` into `ring[0..=radius]`.
    for y in 0..=radius {
        let src_row = &buf[y * stride..y * stride + width];
        let dst_row = &mut ring[y * width..(y + 1) * width];
        box_blur_row_u32(src_row, dst_row, radius);
    }

    let win = 2 * radius + 1;
    let inv = blur_inv_q24(win);
    let top_mul = (radius + 1) as u16;
    let max_y = height - 1;

    // Seed vertical sums at y = 0: row 0 scaled by (radius + 1), plus rows 1..=radius.
    vblur_seed_u16_interleaved(acc, &ring[..width], top_mul);
    for sy in 1..=radius {
        vblur_add_u16_interleaved(acc, &ring[sy * width..(sy + 1) * width]);
    }

    // Stream y = 0..height sequentially: blur row `y + radius + 1` just-in-time into ring,
    // then emit `buf[y]` and slide interleaved vertical sums in one linear SIMD sweep.
    for y in 0..height {
        if y + 1 < height {
            let add_y = (y + radius + 1).min(max_y);
            let add_slot = add_y % ring_rows;
            if y + radius + 1 < height {
                let src_row = &buf[add_y * stride..add_y * stride + width];
                let ring_row = &mut ring[add_slot * width..(add_slot + 1) * width];
                box_blur_row_u32(src_row, ring_row, radius);
            }
            let rem_y = y.saturating_sub(radius);
            let rem_slot = rem_y % ring_rows;
            let dst_row = &mut buf[y * stride..y * stride + width];
            let rem_row = &ring[rem_slot * width..(rem_slot + 1) * width];
            let add_row = &ring[add_slot * width..(add_slot + 1) * width];
            vblur_emit_and_slide_u16_interleaved(dst_row, acc, add_row, rem_row, inv);
        } else {
            let dst_row = &mut buf[y * stride..y * stride + width];
            vblur_emit_u16_interleaved(dst_row, acc, inv);
        }
    }
}

#[inline]
fn vblur_seed_u16_interleaved(acc: &mut [u16], row0: &[u32], mul: u16) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::vblur_seed_u16_interleaved(acc, row0, mul) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe { avx2::vblur_seed_u16_interleaved(acc, row0, mul) },
            SimdLevel::Sse2 => unsafe { sse2::vblur_seed_u16_interleaved(acc, row0, mul) },
            _ => vblur_seed_u16_interleaved_scalar(acc, row0, mul),
        }
        return;
    }
    #[allow(unreachable_code)]
    vblur_seed_u16_interleaved_scalar(acc, row0, mul);
}

#[inline]
fn vblur_seed_u16_interleaved_scalar(acc: &mut [u16], row0: &[u32], mul: u16) {
    for (i, &px) in row0.iter().enumerate() {
        let o = i * 4;
        acc[o] = (px & 0xFF) as u16 * mul;
        acc[o + 1] = ((px >> 8) & 0xFF) as u16 * mul;
        acc[o + 2] = ((px >> 16) & 0xFF) as u16 * mul;
        acc[o + 3] = (px >> 24) as u16 * mul;
    }
}

#[inline]
fn vblur_add_u16_interleaved(acc: &mut [u16], row: &[u32]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::vblur_add_u16_interleaved(acc, row) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe { avx2::vblur_add_u16_interleaved(acc, row) },
            SimdLevel::Sse2 => unsafe { sse2::vblur_add_u16_interleaved(acc, row) },
            _ => vblur_add_u16_interleaved_scalar(acc, row),
        }
        return;
    }
    #[allow(unreachable_code)]
    vblur_add_u16_interleaved_scalar(acc, row);
}

#[inline]
fn vblur_add_u16_interleaved_scalar(acc: &mut [u16], row: &[u32]) {
    for (i, &px) in row.iter().enumerate() {
        let o = i * 4;
        acc[o] += (px & 0xFF) as u16;
        acc[o + 1] += ((px >> 8) & 0xFF) as u16;
        acc[o + 2] += ((px >> 16) & 0xFF) as u16;
        acc[o + 3] += (px >> 24) as u16;
    }
}

#[inline]
fn vblur_emit_and_slide_u16_interleaved(
    dst: &mut [u32],
    acc: &mut [u16],
    add_row: &[u32],
    rem_row: &[u32],
    inv: u32,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::vblur_emit_and_slide_u16_interleaved(dst, acc, add_row, rem_row, inv) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe {
                avx2::vblur_emit_and_slide_u16_interleaved(dst, acc, add_row, rem_row, inv)
            },
            SimdLevel::Sse2 => unsafe {
                sse2::vblur_emit_and_slide_u16_interleaved(dst, acc, add_row, rem_row, inv)
            },
            _ => vblur_emit_and_slide_u16_interleaved_scalar(dst, acc, add_row, rem_row, inv),
        }
        return;
    }
    #[allow(unreachable_code)]
    vblur_emit_and_slide_u16_interleaved_scalar(dst, acc, add_row, rem_row, inv);
}

#[inline]
fn vblur_emit_and_slide_u16_interleaved_scalar(
    dst: &mut [u32],
    acc: &mut [u16],
    add_row: &[u32],
    rem_row: &[u32],
    inv: u32,
) {
    let inv_u64 = inv as u64;
    for i in 0..dst.len() {
        let o = i * 4;
        let ob = ((acc[o] as u64 * inv_u64) >> 24) as u32;
        let og = ((acc[o + 1] as u64 * inv_u64) >> 24) as u32;
        let or = ((acc[o + 2] as u64 * inv_u64) >> 24) as u32;
        let oa = ((acc[o + 3] as u64 * inv_u64) >> 24) as u32;
        dst[i] = (oa << 24) | (or << 16) | (og << 8) | ob;

        let p_add = add_row[i];
        let p_rem = rem_row[i];
        acc[o] = acc[o] + (p_add & 0xFF) as u16 - (p_rem & 0xFF) as u16;
        acc[o + 1] = acc[o + 1] + ((p_add >> 8) & 0xFF) as u16 - ((p_rem >> 8) & 0xFF) as u16;
        acc[o + 2] = acc[o + 2] + ((p_add >> 16) & 0xFF) as u16 - ((p_rem >> 16) & 0xFF) as u16;
        acc[o + 3] = acc[o + 3] + (p_add >> 24) as u16 - (p_rem >> 24) as u16;
    }
}

#[inline]
fn vblur_emit_u16_interleaved(dst: &mut [u32], acc: &[u16], inv: u32) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::vblur_emit_u16_interleaved(dst, acc, inv) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        match simd_level() {
            SimdLevel::Avx2 => unsafe { avx2::vblur_emit_u16_interleaved(dst, acc, inv) },
            SimdLevel::Sse2 => unsafe { sse2::vblur_emit_u16_interleaved(dst, acc, inv) },
            _ => vblur_emit_u16_interleaved_scalar(dst, acc, inv),
        }
        return;
    }
    #[allow(unreachable_code)]
    vblur_emit_u16_interleaved_scalar(dst, acc, inv);
}

#[inline]
fn vblur_emit_u16_interleaved_scalar(dst: &mut [u32], acc: &[u16], inv: u32) {
    let inv_u64 = inv as u64;
    for i in 0..dst.len() {
        let o = i * 4;
        let ob = ((acc[o] as u64 * inv_u64) >> 24) as u32;
        let og = ((acc[o + 1] as u64 * inv_u64) >> 24) as u32;
        let or = ((acc[o + 2] as u64 * inv_u64) >> 24) as u32;
        let oa = ((acc[o + 3] as u64 * inv_u64) >> 24) as u32;
        dst[i] = (oa << 24) | (or << 16) | (og << 8) | ob;
    }
}

#[inline]
#[cfg_attr(not(all(target_arch = "x86_64", target_feature = "sse2")), allow(dead_code))]
fn vblur_emit_and_slide_u16_scalar(
    dst: &mut [u32],
    sb: &mut [u16],
    sg: &mut [u16],
    sr: &mut [u16],
    sa: &mut [u16],
    add_row: &[u32],
    rem_row: &[u32],
    inv: u32,
) {
    let inv_u64 = inv as u64;
    for i in 0..dst.len() {
        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
        dst[i] = (oa << 24) | (or << 16) | (og << 8) | ob;

        let p_add = add_row[i];
        let p_rem = rem_row[i];
        sb[i] = sb[i] + (p_add & 0xFF) as u16 - (p_rem & 0xFF) as u16;
        sg[i] = sg[i] + ((p_add >> 8) & 0xFF) as u16 - ((p_rem >> 8) & 0xFF) as u16;
        sr[i] = sr[i] + ((p_add >> 16) & 0xFF) as u16 - ((p_rem >> 16) & 0xFF) as u16;
        sa[i] = sa[i] + (p_add >> 24) as u16 - (p_rem >> 24) as u16;
    }
}

const VERTICAL_BLUR_STRIP: usize = 64;

/// Row-major L1-tiled scalar vertical sliding-window pass (0-LSB bit-exact with column-major).
fn box_blur_2d_pass2_scalar(
    buf: &mut [u32],
    scratch: &[u32],
    width: usize,
    height: usize,
    stride: usize,
    radius: usize,
) {
    let win = 2 * radius + 1;
    let inv = blur_inv_q24(win) as u64;
    let max_y = height - 1;
    let top_mul = (radius + 1) as u32;
    let bot_extra = radius.saturating_sub(max_y) as u32;
    let init_end = radius.min(max_y);

    let mut sb = [0u32; VERTICAL_BLUR_STRIP];
    let mut sg = [0u32; VERTICAL_BLUR_STRIP];
    let mut sr = [0u32; VERTICAL_BLUR_STRIP];
    let mut sa = [0u32; VERTICAL_BLUR_STRIP];

    let mut x0 = 0;
    while x0 < width {
        let len = (width - x0).min(VERTICAL_BLUR_STRIP);
        // Seed window at y = 0: row 0 repeated (radius + 1) times.
        let row0 = &scratch[x0..x0 + len];
        for i in 0..len {
            let px = row0[i];
            sb[i] = (px & 0xFF) * top_mul;
            sg[i] = ((px >> 8) & 0xFF) * top_mul;
            sr[i] = ((px >> 16) & 0xFF) * top_mul;
            sa[i] = (px >> 24) * top_mul;
        }
        for sy in 1..=init_end {
            let row = &scratch[sy * width + x0..sy * width + x0 + len];
            for i in 0..len {
                let px = row[i];
                sb[i] += px & 0xFF;
                sg[i] += (px >> 8) & 0xFF;
                sr[i] += (px >> 16) & 0xFF;
                sa[i] += px >> 24;
            }
        }
        if bot_extra > 0 {
            let row_bot = &scratch[max_y * width + x0..max_y * width + x0 + len];
            for i in 0..len {
                let px = row_bot[i];
                sb[i] += (px & 0xFF) * bot_extra;
                sg[i] += ((px >> 8) & 0xFF) * bot_extra;
                sr[i] += ((px >> 16) & 0xFF) * bot_extra;
                sa[i] += (px >> 24) * bot_extra;
            }
        }

        for y in 0..height {
            let dst = &mut buf[y * stride + x0..y * stride + x0 + len];
            if y + 1 < height {
                let rem_y = y.saturating_sub(radius);
                let add_y = (y + radius + 1).min(max_y);
                let rem_row = &scratch[rem_y * width + x0..rem_y * width + x0 + len];
                let add_row = &scratch[add_y * width + x0..add_y * width + x0 + len];
                for i in 0..len {
                    let ob = (((sb[i] as u64 * inv) >> 24) as u32).min(255);
                    let og = (((sg[i] as u64 * inv) >> 24) as u32).min(255);
                    let or = (((sr[i] as u64 * inv) >> 24) as u32).min(255);
                    let oa = (((sa[i] as u64 * inv) >> 24) as u32).min(255);
                    dst[i] = (oa << 24) | (or << 16) | (og << 8) | ob;

                    let p_rem = rem_row[i];
                    let p_add = add_row[i];
                    sb[i] = sb[i] + (p_add & 0xFF) - (p_rem & 0xFF);
                    sg[i] = sg[i] + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                    sr[i] = sr[i] + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                    sa[i] = sa[i] + (p_add >> 24) - (p_rem >> 24);
                }
            } else {
                for i in 0..len {
                    let ob = (((sb[i] as u64 * inv) >> 24) as u32).min(255);
                    let og = (((sg[i] as u64 * inv) >> 24) as u32).min(255);
                    let or = (((sr[i] as u64 * inv) >> 24) as u32).min(255);
                    let oa = (((sa[i] as u64 * inv) >> 24) as u32).min(255);
                    dst[i] = (oa << 24) | (or << 16) | (og << 8) | ob;
                }
            }
        }
        x0 += len;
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
    if src == 0 {
        return dst;
    }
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
    let max_x = n - 1;

    let p0 = src[0];
    let mut sb = (p0 & 0xFF) * (radius as u32 + 1);
    let mut sg = ((p0 >> 8) & 0xFF) * (radius as u32 + 1);
    let mut sr = ((p0 >> 16) & 0xFF) * (radius as u32 + 1);
    let mut sa = (p0 >> 24) * (radius as u32 + 1);

    for dx in 1..=radius {
        let px = src[dx.min(max_x)];
        sb += px & 0xFF;
        sg += (px >> 8) & 0xFF;
        sr += (px >> 16) & 0xFF;
        sa += px >> 24;
    }

    // For `radius <= MAX_SIMD_BLUR_RADIUS`, `win <= 32_769` and
    // `255 * win * inv < 255 * 2^24 + 255 * 32_769 < 256 * 2^24`, so `(s * inv) >> 24 <= 255`
    // holds without per-channel `.min(255)` clamping. Larger radii fall through to the
    // `.min(255)`-clamped loop below so channel packing never overflows.
    if radius <= MAX_SIMD_BLUR_RADIUS && n > 2 * radius + 2 {
        let p0_b = p0 & 0xFF;
        let p0_g = (p0 >> 8) & 0xFF;
        let p0_r = (p0 >> 16) & 0xFF;
        let p0_a = p0 >> 24;
        // Left border: rem_x is always 0, add_x = x + radius + 1 < n.
        for x in 0..radius {
            let ob = ((sb as u64 * inv) >> 24) as u32;
            let og = ((sg as u64 * inv) >> 24) as u32;
            let or = ((sr as u64 * inv) >> 24) as u32;
            let oa = ((sa as u64 * inv) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;

            let p_add = src[x + radius + 1];
            sb = sb + (p_add & 0xFF) - p0_b;
            sg = sg + ((p_add >> 8) & 0xFF) - p0_g;
            sr = sr + ((p_add >> 16) & 0xFF) - p0_r;
            sa = sa + (p_add >> 24) - p0_a;
        }
        // Unclamped interior: x in radius .. n - radius - 1.
        let inner_end = n - radius - 1;
        for x in radius..inner_end {
            let ob = ((sb as u64 * inv) >> 24) as u32;
            let og = ((sg as u64 * inv) >> 24) as u32;
            let or = ((sr as u64 * inv) >> 24) as u32;
            let oa = ((sa as u64 * inv) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;

            let p_rem = src[x - radius];
            let p_add = src[x + radius + 1];
            sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
            sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
            sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
            sa = sa + (p_add >> 24) - (p_rem >> 24);
        }
        // Right border: add_x is always max_x.
        let pn = src[max_x];
        let pn_b = pn & 0xFF;
        let pn_g = (pn >> 8) & 0xFF;
        let pn_r = (pn >> 16) & 0xFF;
        let pn_a = pn >> 24;
        for x in inner_end..n {
            let ob = ((sb as u64 * inv) >> 24) as u32;
            let og = ((sg as u64 * inv) >> 24) as u32;
            let or = ((sr as u64 * inv) >> 24) as u32;
            let oa = ((sa as u64 * inv) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;

            if x + 1 < n {
                let p_rem = src[x - radius];
                sb = sb + pn_b - (p_rem & 0xFF);
                sg = sg + pn_g - ((p_rem >> 8) & 0xFF);
                sr = sr + pn_r - ((p_rem >> 16) & 0xFF);
                sa = sa + pn_a - (p_rem >> 24);
            }
        }
        return;
    }

    for x in 0..n {
        let ob = (((sb as u64 * inv) >> 24) as u32).min(255);
        let og = (((sg as u64 * inv) >> 24) as u32).min(255);
        let or = (((sr as u64 * inv) >> 24) as u32).min(255);
        let oa = (((sa as u64 * inv) >> 24) as u32).min(255);
        dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;

        if x + 1 < n {
            let p_rem = src[x.saturating_sub(radius)];
            let p_add = src[(x + radius + 1).min(max_x)];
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
        while rem >= 16 {
            _mm_storeu_si128(ptr as *mut __m128i, v);
            _mm_storeu_si128(ptr.add(4) as *mut __m128i, v);
            _mm_storeu_si128(ptr.add(8) as *mut __m128i, v);
            _mm_storeu_si128(ptr.add(12) as *mut __m128i, v);
            ptr = ptr.add(16);
            rem -= 16;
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
        let vff = _mm_set1_epi8(-1);
        let v255 = _mm_set1_epi16(255);
        // Set alpha lane of unpacked `src` to 255 so alpha computes `255*a + dst_a*(255-a)`.
        let alpha_255_mask = _mm_setr_epi16(0, 0, 0, 255, 0, 0, 0, 255);

        let mut i = 0;
        while i + 4 <= n {
            let s = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            // Fast-path skip all-transparent or direct-copy all-opaque 4-pixel chunks.
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(s, zero)) & 0x8888) == 0x8888 {
                i += 4;
                continue;
            }
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(s, vff)) & 0x8888) == 0x8888 {
                _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, s);
                i += 4;
                continue;
            }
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
        let vff = _mm_set1_epi8(-1);
        let v255 = _mm_set1_epi16(255);

        let mut i = 0;
        while i + 4 <= n {
            let s = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            // Premul skip requires all 16 bytes == 0 (preserves additive a==0, rgb!=0).
            if _mm_movemask_epi8(_mm_cmpeq_epi8(s, zero)) == 0xFFFF {
                i += 4;
                continue;
            }
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(s, vff)) & 0x8888) == 0x8888 {
                _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, s);
                i += 4;
                continue;
            }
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

        let fg_opaque_v = _mm_set1_epi32(((fg_rgb & 0x00FF_FFFF) | 0xFF00_0000) as i32);

        let mut i = 0;
        while i + 4 <= n {
            let m4 = core::ptr::read_unaligned(mask.as_ptr().add(i) as *const u32);
            if m4 == 0 {
                i += 4;
                continue;
            }
            if m4 == u32::MAX {
                _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, fg_opaque_v);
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

    #[target_feature(enable = "sse2")]
    pub unsafe fn box_blur_2d_pass2(
        buf: &mut [u32],
        scratch: &[u32],
        width: usize,
        height: usize,
        stride: usize,
        radius: usize,
    ) {
        let win = 2 * radius + 1;
        let inv = blur_inv_q24(win);
        let inv_u64 = inv as u64;
        let inv_v = _mm_set1_epi32(inv as i32);
        let mask_ff = _mm_set1_epi32(0xFF);
        let max_y = height - 1;
        let top_mul = (radius + 1) as u32;
        let bot_extra = radius.saturating_sub(max_y) as u32;
        let init_end = radius.min(max_y);

        let mut sb = [0u32; VERTICAL_BLUR_STRIP];
        let mut sg = [0u32; VERTICAL_BLUR_STRIP];
        let mut sr = [0u32; VERTICAL_BLUR_STRIP];
        let mut sa = [0u32; VERTICAL_BLUR_STRIP];

        let mut x0 = 0;
        while x0 < width {
            let len = (width - x0).min(VERTICAL_BLUR_STRIP);
            let row0 = &scratch[x0..x0 + len];
            for i in 0..len {
                let px = row0[i];
                sb[i] = (px & 0xFF) * top_mul;
                sg[i] = ((px >> 8) & 0xFF) * top_mul;
                sr[i] = ((px >> 16) & 0xFF) * top_mul;
                sa[i] = (px >> 24) * top_mul;
            }
            for sy in 1..=init_end {
                let row = &scratch[sy * width + x0..sy * width + x0 + len];
                let mut i = 0;
                while i + 4 <= len {
                    let px = _mm_loadu_si128(row.as_ptr().add(i) as *const __m128i);
                    let vb = _mm_add_epi32(
                        _mm_loadu_si128(sb.as_ptr().add(i) as *const __m128i),
                        _mm_and_si128(px, mask_ff),
                    );
                    let vg = _mm_add_epi32(
                        _mm_loadu_si128(sg.as_ptr().add(i) as *const __m128i),
                        _mm_and_si128(_mm_srli_epi32::<8>(px), mask_ff),
                    );
                    let vr = _mm_add_epi32(
                        _mm_loadu_si128(sr.as_ptr().add(i) as *const __m128i),
                        _mm_and_si128(_mm_srli_epi32::<16>(px), mask_ff),
                    );
                    let va = _mm_add_epi32(
                        _mm_loadu_si128(sa.as_ptr().add(i) as *const __m128i),
                        _mm_srli_epi32::<24>(px),
                    );
                    _mm_storeu_si128(sb.as_mut_ptr().add(i) as *mut __m128i, vb);
                    _mm_storeu_si128(sg.as_mut_ptr().add(i) as *mut __m128i, vg);
                    _mm_storeu_si128(sr.as_mut_ptr().add(i) as *mut __m128i, vr);
                    _mm_storeu_si128(sa.as_mut_ptr().add(i) as *mut __m128i, va);
                    i += 4;
                }
                while i < len {
                    let px = row[i];
                    sb[i] += px & 0xFF;
                    sg[i] += (px >> 8) & 0xFF;
                    sr[i] += (px >> 16) & 0xFF;
                    sa[i] += px >> 24;
                    i += 1;
                }
            }
            if bot_extra > 0 {
                let row_bot = &scratch[max_y * width + x0..max_y * width + x0 + len];
                for i in 0..len {
                    let px = row_bot[i];
                    sb[i] += (px & 0xFF) * bot_extra;
                    sg[i] += ((px >> 8) & 0xFF) * bot_extra;
                    sr[i] += ((px >> 16) & 0xFF) * bot_extra;
                    sa[i] += (px >> 24) * bot_extra;
                }
            }

            for y in 0..height {
                let dst = buf.as_mut_ptr().add(y * stride + x0);
                if y + 1 < height {
                    let rem_y = y.saturating_sub(radius);
                    let add_y = (y + radius + 1).min(max_y);
                    let rem_ptr = scratch.as_ptr().add(rem_y * width + x0);
                    let add_ptr = scratch.as_ptr().add(add_y * width + x0);
                    let mut i = 0;
                    while i + 4 <= len {
                        let vb = _mm_loadu_si128(sb.as_ptr().add(i) as *const __m128i);
                        let vg = _mm_loadu_si128(sg.as_ptr().add(i) as *const __m128i);
                        let vr = _mm_loadu_si128(sr.as_ptr().add(i) as *const __m128i);
                        let va = _mm_loadu_si128(sa.as_ptr().add(i) as *const __m128i);

                        let ob = blur_div_4px(vb, inv_v);
                        let og = _mm_slli_epi32::<8>(blur_div_4px(vg, inv_v));
                        let or = _mm_slli_epi32::<16>(blur_div_4px(vr, inv_v));
                        let oa = _mm_slli_epi32::<24>(blur_div_4px(va, inv_v));
                        let out = _mm_or_si128(_mm_or_si128(ob, og), _mm_or_si128(or, oa));
                        _mm_storeu_si128(dst.add(i) as *mut __m128i, out);

                        let rem_v = _mm_loadu_si128(rem_ptr.add(i) as *const __m128i);
                        let add_v = _mm_loadu_si128(add_ptr.add(i) as *const __m128i);
                        let nb = _mm_add_epi32(
                            vb,
                            _mm_sub_epi32(
                                _mm_and_si128(add_v, mask_ff),
                                _mm_and_si128(rem_v, mask_ff),
                            ),
                        );
                        let ng = _mm_add_epi32(
                            vg,
                            _mm_sub_epi32(
                                _mm_and_si128(_mm_srli_epi32::<8>(add_v), mask_ff),
                                _mm_and_si128(_mm_srli_epi32::<8>(rem_v), mask_ff),
                            ),
                        );
                        let nr = _mm_add_epi32(
                            vr,
                            _mm_sub_epi32(
                                _mm_and_si128(_mm_srli_epi32::<16>(add_v), mask_ff),
                                _mm_and_si128(_mm_srli_epi32::<16>(rem_v), mask_ff),
                            ),
                        );
                        let na = _mm_add_epi32(
                            va,
                            _mm_sub_epi32(
                                _mm_srli_epi32::<24>(add_v),
                                _mm_srli_epi32::<24>(rem_v),
                            ),
                        );
                        _mm_storeu_si128(sb.as_mut_ptr().add(i) as *mut __m128i, nb);
                        _mm_storeu_si128(sg.as_mut_ptr().add(i) as *mut __m128i, ng);
                        _mm_storeu_si128(sr.as_mut_ptr().add(i) as *mut __m128i, nr);
                        _mm_storeu_si128(sa.as_mut_ptr().add(i) as *mut __m128i, na);
                        i += 4;
                    }
                    while i < len {
                        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
                        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
                        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
                        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
                        *dst.add(i) = (oa << 24) | (or << 16) | (og << 8) | ob;

                        let p_rem = *rem_ptr.add(i);
                        let p_add = *add_ptr.add(i);
                        sb[i] = sb[i] + (p_add & 0xFF) - (p_rem & 0xFF);
                        sg[i] = sg[i] + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                        sr[i] = sr[i] + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                        sa[i] = sa[i] + (p_add >> 24) - (p_rem >> 24);
                        i += 1;
                    }
                } else {
                    let mut i = 0;
                    while i + 4 <= len {
                        let vb = _mm_loadu_si128(sb.as_ptr().add(i) as *const __m128i);
                        let vg = _mm_loadu_si128(sg.as_ptr().add(i) as *const __m128i);
                        let vr = _mm_loadu_si128(sr.as_ptr().add(i) as *const __m128i);
                        let va = _mm_loadu_si128(sa.as_ptr().add(i) as *const __m128i);

                        let ob = blur_div_4px(vb, inv_v);
                        let og = _mm_slli_epi32::<8>(blur_div_4px(vg, inv_v));
                        let or = _mm_slli_epi32::<16>(blur_div_4px(vr, inv_v));
                        let oa = _mm_slli_epi32::<24>(blur_div_4px(va, inv_v));
                        let out = _mm_or_si128(_mm_or_si128(ob, og), _mm_or_si128(or, oa));
                        _mm_storeu_si128(dst.add(i) as *mut __m128i, out);
                        i += 4;
                    }
                    while i < len {
                        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
                        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
                        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
                        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
                        *dst.add(i) = (oa << 24) | (or << 16) | (og << 8) | ob;
                        i += 1;
                    }
                }
            }
            x0 += len;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn vblur_emit_and_slide_u16(
        dst: &mut [u32],
        sb: &mut [u16],
        sg: &mut [u16],
        sr: &mut [u16],
        sa: &mut [u16],
        add_row: &[u32],
        rem_row: &[u32],
        inv: u32,
    ) {
        let n = dst.len();
        let inv_v = _mm_set1_epi32(inv as i32);
        let mask_ff = _mm_set1_epi32(0xFF);
        let zero = _mm_setzero_si128();
        let mut i = 0;
        while i + 4 <= n {
            let vb = _mm_unpacklo_epi16(_mm_loadl_epi64(sb.as_ptr().add(i) as *const __m128i), zero);
            let vg = _mm_unpacklo_epi16(_mm_loadl_epi64(sg.as_ptr().add(i) as *const __m128i), zero);
            let vr = _mm_unpacklo_epi16(_mm_loadl_epi64(sr.as_ptr().add(i) as *const __m128i), zero);
            let va = _mm_unpacklo_epi16(_mm_loadl_epi64(sa.as_ptr().add(i) as *const __m128i), zero);

            let ob = blur_div_4px(vb, inv_v);
            let og = _mm_slli_epi32::<8>(blur_div_4px(vg, inv_v));
            let or = _mm_slli_epi32::<16>(blur_div_4px(vr, inv_v));
            let oa = _mm_slli_epi32::<24>(blur_div_4px(va, inv_v));
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i) as *mut __m128i,
                _mm_or_si128(_mm_or_si128(ob, og), _mm_or_si128(or, oa)),
            );

            let rem_v = _mm_loadu_si128(rem_row.as_ptr().add(i) as *const __m128i);
            let add_v = _mm_loadu_si128(add_row.as_ptr().add(i) as *const __m128i);
            let nb = _mm_add_epi32(vb, _mm_sub_epi32(_mm_and_si128(add_v, mask_ff), _mm_and_si128(rem_v, mask_ff)));
            let ng = _mm_add_epi32(vg, _mm_sub_epi32(_mm_and_si128(_mm_srli_epi32::<8>(add_v), mask_ff), _mm_and_si128(_mm_srli_epi32::<8>(rem_v), mask_ff)));
            let nr = _mm_add_epi32(vr, _mm_sub_epi32(_mm_and_si128(_mm_srli_epi32::<16>(add_v), mask_ff), _mm_and_si128(_mm_srli_epi32::<16>(rem_v), mask_ff)));
            let na = _mm_add_epi32(va, _mm_sub_epi32(_mm_srli_epi32::<24>(add_v), _mm_srli_epi32::<24>(rem_v)));

            // Pack low 16 bits of each 32-bit lane (`0..=65025`) back into 4 `u16`s.
            let pack4_u16 = |v: __m128i| -> __m128i {
                let lo = _mm_shufflelo_epi16::<0x88>(v);
                let hi = _mm_shufflehi_epi16::<0x88>(lo);
                _mm_shuffle_epi32::<0x08>(hi)
            };
            _mm_storel_epi64(sb.as_mut_ptr().add(i) as *mut __m128i, pack4_u16(nb));
            _mm_storel_epi64(sg.as_mut_ptr().add(i) as *mut __m128i, pack4_u16(ng));
            _mm_storel_epi64(sr.as_mut_ptr().add(i) as *mut __m128i, pack4_u16(nr));
            _mm_storel_epi64(sa.as_mut_ptr().add(i) as *mut __m128i, pack4_u16(na));
            i += 4;
        }
        if i < n {
            vblur_emit_and_slide_u16_scalar(
                &mut dst[i..],
                &mut sb[i..],
                &mut sg[i..],
                &mut sr[i..],
                &mut sa[i..],
                &add_row[i..],
                &rem_row[i..],
                inv,
            );
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vblur_seed_u16_interleaved(acc: &mut [u16], row0: &[u32], mul: u16) {
        let n = row0.len();
        let zero = _mm_setzero_si128();
        let mul_v = _mm_set1_epi16(mul as i16);
        let mut i = 0;
        while i + 4 <= n {
            let p = _mm_loadu_si128(row0.as_ptr().add(i) as *const __m128i);
            let lo = _mm_mullo_epi16(_mm_unpacklo_epi8(p, zero), mul_v);
            let hi = _mm_mullo_epi16(_mm_unpackhi_epi8(p, zero), mul_v);
            _mm_storeu_si128(acc.as_mut_ptr().add(i * 4) as *mut __m128i, lo);
            _mm_storeu_si128(acc.as_mut_ptr().add(i * 4 + 8) as *mut __m128i, hi);
            i += 4;
        }
        if i < n {
            vblur_seed_u16_interleaved_scalar(&mut acc[i * 4..], &row0[i..], mul);
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vblur_add_u16_interleaved(acc: &mut [u16], row: &[u32]) {
        let n = row.len();
        let zero = _mm_setzero_si128();
        let mut i = 0;
        while i + 4 <= n {
            let p = _mm_loadu_si128(row.as_ptr().add(i) as *const __m128i);
            let lo = _mm_add_epi16(
                _mm_loadu_si128(acc.as_ptr().add(i * 4) as *const __m128i),
                _mm_unpacklo_epi8(p, zero),
            );
            let hi = _mm_add_epi16(
                _mm_loadu_si128(acc.as_ptr().add(i * 4 + 8) as *const __m128i),
                _mm_unpackhi_epi8(p, zero),
            );
            _mm_storeu_si128(acc.as_mut_ptr().add(i * 4) as *mut __m128i, lo);
            _mm_storeu_si128(acc.as_mut_ptr().add(i * 4 + 8) as *mut __m128i, hi);
            i += 4;
        }
        if i < n {
            vblur_add_u16_interleaved_scalar(&mut acc[i * 4..], &row[i..]);
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vblur_emit_and_slide_u16_interleaved(
        dst: &mut [u32],
        acc: &mut [u16],
        add_row: &[u32],
        rem_row: &[u32],
        inv: u32,
    ) {
        let n = dst.len();
        let inv_v = _mm_set1_epi32(inv as i32);
        let zero = _mm_setzero_si128();
        let mut i = 0;
        while i + 4 <= n {
            let a0 = _mm_loadu_si128(acc.as_ptr().add(i * 4) as *const __m128i);
            let a1 = _mm_loadu_si128(acc.as_ptr().add(i * 4 + 8) as *const __m128i);

            let q0 = blur_div_4px(_mm_unpacklo_epi16(a0, zero), inv_v);
            let q1 = blur_div_4px(_mm_unpackhi_epi16(a0, zero), inv_v);
            let q2 = blur_div_4px(_mm_unpacklo_epi16(a1, zero), inv_v);
            let q3 = blur_div_4px(_mm_unpackhi_epi16(a1, zero), inv_v);
            let out = _mm_packus_epi16(_mm_packs_epi32(q0, q1), _mm_packs_epi32(q2, q3));
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, out);

            let p_add = _mm_loadu_si128(add_row.as_ptr().add(i) as *const __m128i);
            let p_rem = _mm_loadu_si128(rem_row.as_ptr().add(i) as *const __m128i);
            let n0 = _mm_sub_epi16(
                _mm_add_epi16(a0, _mm_unpacklo_epi8(p_add, zero)),
                _mm_unpacklo_epi8(p_rem, zero),
            );
            let n1 = _mm_sub_epi16(
                _mm_add_epi16(a1, _mm_unpackhi_epi8(p_add, zero)),
                _mm_unpackhi_epi8(p_rem, zero),
            );
            _mm_storeu_si128(acc.as_mut_ptr().add(i * 4) as *mut __m128i, n0);
            _mm_storeu_si128(acc.as_mut_ptr().add(i * 4 + 8) as *mut __m128i, n1);
            i += 4;
        }
        if i < n {
            vblur_emit_and_slide_u16_interleaved_scalar(
                &mut dst[i..],
                &mut acc[i * 4..],
                &add_row[i..],
                &rem_row[i..],
                inv,
            );
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn vblur_emit_u16_interleaved(dst: &mut [u32], acc: &[u16], inv: u32) {
        let n = dst.len();
        let inv_v = _mm_set1_epi32(inv as i32);
        let zero = _mm_setzero_si128();
        let mut i = 0;
        while i + 4 <= n {
            let a0 = _mm_loadu_si128(acc.as_ptr().add(i * 4) as *const __m128i);
            let a1 = _mm_loadu_si128(acc.as_ptr().add(i * 4 + 8) as *const __m128i);
            let q0 = blur_div_4px(_mm_unpacklo_epi16(a0, zero), inv_v);
            let q1 = blur_div_4px(_mm_unpackhi_epi16(a0, zero), inv_v);
            let q2 = blur_div_4px(_mm_unpacklo_epi16(a1, zero), inv_v);
            let q3 = blur_div_4px(_mm_unpackhi_epi16(a1, zero), inv_v);
            let out = _mm_packus_epi16(_mm_packs_epi32(q0, q1), _mm_packs_epi32(q2, q3));
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, out);
            i += 4;
        }
        if i < n {
            vblur_emit_u16_interleaved_scalar(&mut dst[i..], &acc[i * 4..], inv);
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
        while rem >= 32 {
            _mm256_storeu_si256(ptr as *mut __m256i, v);
            _mm256_storeu_si256(ptr.add(8) as *mut __m256i, v);
            _mm256_storeu_si256(ptr.add(16) as *mut __m256i, v);
            _mm256_storeu_si256(ptr.add(24) as *mut __m256i, v);
            ptr = ptr.add(32);
            rem -= 32;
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
        let alpha_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);
        let alpha_255_mask =
            _mm256_setr_epi16(0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255);

        let mut i = 0;
        while i + 8 <= n {
            let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            // Single-instruction vptest fast paths for transparent/opaque 8-pixel spans.
            if _mm256_testz_si256(s, alpha_mask) != 0 {
                i += 8;
                continue;
            }
            if _mm256_testc_si256(s, alpha_mask) != 0 {
                _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, s);
                i += 8;
                continue;
            }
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
        let alpha_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);

        let mut i = 0;
        while i + 8 <= n {
            let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            if _mm256_testz_si256(s, s) != 0 {
                i += 8;
                continue;
            }
            if _mm256_testc_si256(s, alpha_mask) != 0 {
                _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, s);
                i += 8;
                continue;
            }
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
        let fg_opaque_v = _mm256_set1_epi32(((fg_rgb & 0x00FF_FFFF) | 0xFF00_0000) as i32);

        let mut i = 0;
        while i + 8 <= n {
            let m8 = core::ptr::read_unaligned(mask.as_ptr().add(i) as *const u64);
            if m8 == 0 {
                i += 8;
                continue;
            }
            if m8 == u64::MAX {
                _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, fg_opaque_v);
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

    #[target_feature(enable = "avx2")]
    pub unsafe fn box_blur_2d_pass2(
        buf: &mut [u32],
        scratch: &[u32],
        width: usize,
        height: usize,
        stride: usize,
        radius: usize,
    ) {
        let win = 2 * radius + 1;
        let inv = blur_inv_q24(win);
        let inv_u64 = inv as u64;
        let inv_v = _mm256_set1_epi32(inv as i32);
        let mask_ff = _mm256_set1_epi32(0xFF);
        let max_y = height - 1;
        let top_mul = (radius + 1) as u32;
        let bot_extra = radius.saturating_sub(max_y) as u32;
        let init_end = radius.min(max_y);

        let mut sb = [0u32; VERTICAL_BLUR_STRIP];
        let mut sg = [0u32; VERTICAL_BLUR_STRIP];
        let mut sr = [0u32; VERTICAL_BLUR_STRIP];
        let mut sa = [0u32; VERTICAL_BLUR_STRIP];

        let mut x0 = 0;
        while x0 < width {
            let len = (width - x0).min(VERTICAL_BLUR_STRIP);
            let row0 = &scratch[x0..x0 + len];
            for i in 0..len {
                let px = row0[i];
                sb[i] = (px & 0xFF) * top_mul;
                sg[i] = ((px >> 8) & 0xFF) * top_mul;
                sr[i] = ((px >> 16) & 0xFF) * top_mul;
                sa[i] = (px >> 24) * top_mul;
            }
            for sy in 1..=init_end {
                let row = &scratch[sy * width + x0..sy * width + x0 + len];
                let mut i = 0;
                while i + 8 <= len {
                    let px = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
                    let vb = _mm256_add_epi32(
                        _mm256_loadu_si256(sb.as_ptr().add(i) as *const __m256i),
                        _mm256_and_si256(px, mask_ff),
                    );
                    let vg = _mm256_add_epi32(
                        _mm256_loadu_si256(sg.as_ptr().add(i) as *const __m256i),
                        _mm256_and_si256(_mm256_srli_epi32::<8>(px), mask_ff),
                    );
                    let vr = _mm256_add_epi32(
                        _mm256_loadu_si256(sr.as_ptr().add(i) as *const __m256i),
                        _mm256_and_si256(_mm256_srli_epi32::<16>(px), mask_ff),
                    );
                    let va = _mm256_add_epi32(
                        _mm256_loadu_si256(sa.as_ptr().add(i) as *const __m256i),
                        _mm256_srli_epi32::<24>(px),
                    );
                    _mm256_storeu_si256(sb.as_mut_ptr().add(i) as *mut __m256i, vb);
                    _mm256_storeu_si256(sg.as_mut_ptr().add(i) as *mut __m256i, vg);
                    _mm256_storeu_si256(sr.as_mut_ptr().add(i) as *mut __m256i, vr);
                    _mm256_storeu_si256(sa.as_mut_ptr().add(i) as *mut __m256i, va);
                    i += 8;
                }
                while i < len {
                    let px = row[i];
                    sb[i] += px & 0xFF;
                    sg[i] += (px >> 8) & 0xFF;
                    sr[i] += (px >> 16) & 0xFF;
                    sa[i] += px >> 24;
                    i += 1;
                }
            }
            if bot_extra > 0 {
                let row_bot = &scratch[max_y * width + x0..max_y * width + x0 + len];
                for i in 0..len {
                    let px = row_bot[i];
                    sb[i] += (px & 0xFF) * bot_extra;
                    sg[i] += ((px >> 8) & 0xFF) * bot_extra;
                    sr[i] += ((px >> 16) & 0xFF) * bot_extra;
                    sa[i] += (px >> 24) * bot_extra;
                }
            }

            for y in 0..height {
                let dst = buf.as_mut_ptr().add(y * stride + x0);
                if y + 1 < height {
                    let rem_y = y.saturating_sub(radius);
                    let add_y = (y + radius + 1).min(max_y);
                    let rem_ptr = scratch.as_ptr().add(rem_y * width + x0);
                    let add_ptr = scratch.as_ptr().add(add_y * width + x0);
                    let mut i = 0;
                    while i + 8 <= len {
                        let vb = _mm256_loadu_si256(sb.as_ptr().add(i) as *const __m256i);
                        let vg = _mm256_loadu_si256(sg.as_ptr().add(i) as *const __m256i);
                        let vr = _mm256_loadu_si256(sr.as_ptr().add(i) as *const __m256i);
                        let va = _mm256_loadu_si256(sa.as_ptr().add(i) as *const __m256i);

                        let ob = blur_div_8px(vb, inv_v);
                        let og = _mm256_slli_epi32::<8>(blur_div_8px(vg, inv_v));
                        let or = _mm256_slli_epi32::<16>(blur_div_8px(vr, inv_v));
                        let oa = _mm256_slli_epi32::<24>(blur_div_8px(va, inv_v));
                        let out = _mm256_or_si256(_mm256_or_si256(ob, og), _mm256_or_si256(or, oa));
                        _mm256_storeu_si256(dst.add(i) as *mut __m256i, out);

                        let rem_v = _mm256_loadu_si256(rem_ptr.add(i) as *const __m256i);
                        let add_v = _mm256_loadu_si256(add_ptr.add(i) as *const __m256i);
                        let nb = _mm256_add_epi32(
                            vb,
                            _mm256_sub_epi32(
                                _mm256_and_si256(add_v, mask_ff),
                                _mm256_and_si256(rem_v, mask_ff),
                            ),
                        );
                        let ng = _mm256_add_epi32(
                            vg,
                            _mm256_sub_epi32(
                                _mm256_and_si256(_mm256_srli_epi32::<8>(add_v), mask_ff),
                                _mm256_and_si256(_mm256_srli_epi32::<8>(rem_v), mask_ff),
                            ),
                        );
                        let nr = _mm256_add_epi32(
                            vr,
                            _mm256_sub_epi32(
                                _mm256_and_si256(_mm256_srli_epi32::<16>(add_v), mask_ff),
                                _mm256_and_si256(_mm256_srli_epi32::<16>(rem_v), mask_ff),
                            ),
                        );
                        let na = _mm256_add_epi32(
                            va,
                            _mm256_sub_epi32(
                                _mm256_srli_epi32::<24>(add_v),
                                _mm256_srli_epi32::<24>(rem_v),
                            ),
                        );
                        _mm256_storeu_si256(sb.as_mut_ptr().add(i) as *mut __m256i, nb);
                        _mm256_storeu_si256(sg.as_mut_ptr().add(i) as *mut __m256i, ng);
                        _mm256_storeu_si256(sr.as_mut_ptr().add(i) as *mut __m256i, nr);
                        _mm256_storeu_si256(sa.as_mut_ptr().add(i) as *mut __m256i, na);
                        i += 8;
                    }
                    while i < len {
                        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
                        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
                        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
                        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
                        *dst.add(i) = (oa << 24) | (or << 16) | (og << 8) | ob;

                        let p_rem = *rem_ptr.add(i);
                        let p_add = *add_ptr.add(i);
                        sb[i] = sb[i] + (p_add & 0xFF) - (p_rem & 0xFF);
                        sg[i] = sg[i] + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                        sr[i] = sr[i] + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                        sa[i] = sa[i] + (p_add >> 24) - (p_rem >> 24);
                        i += 1;
                    }
                } else {
                    let mut i = 0;
                    while i + 8 <= len {
                        let vb = _mm256_loadu_si256(sb.as_ptr().add(i) as *const __m256i);
                        let vg = _mm256_loadu_si256(sg.as_ptr().add(i) as *const __m256i);
                        let vr = _mm256_loadu_si256(sr.as_ptr().add(i) as *const __m256i);
                        let va = _mm256_loadu_si256(sa.as_ptr().add(i) as *const __m256i);

                        let ob = blur_div_8px(vb, inv_v);
                        let og = _mm256_slli_epi32::<8>(blur_div_8px(vg, inv_v));
                        let or = _mm256_slli_epi32::<16>(blur_div_8px(vr, inv_v));
                        let oa = _mm256_slli_epi32::<24>(blur_div_8px(va, inv_v));
                        let out = _mm256_or_si256(_mm256_or_si256(ob, og), _mm256_or_si256(or, oa));
                        _mm256_storeu_si256(dst.add(i) as *mut __m256i, out);
                        i += 8;
                    }
                    while i < len {
                        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
                        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
                        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
                        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
                        *dst.add(i) = (oa << 24) | (or << 16) | (og << 8) | ob;
                        i += 1;
                    }
                }
            }
            x0 += len;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn vblur_emit_and_slide_u16(
        dst: &mut [u32],
        sb: &mut [u16],
        sg: &mut [u16],
        sr: &mut [u16],
        sa: &mut [u16],
        add_row: &[u32],
        rem_row: &[u32],
        inv: u32,
    ) {
        let n = dst.len();
        let inv_v = _mm256_set1_epi32(inv as i32);
        let mask_ff = _mm256_set1_epi32(0xFF);
        let mut i = 0;
        while i + 8 <= n {
            let vb = _mm256_cvtepu16_epi32(_mm_loadu_si128(sb.as_ptr().add(i) as *const __m128i));
            let vg = _mm256_cvtepu16_epi32(_mm_loadu_si128(sg.as_ptr().add(i) as *const __m128i));
            let vr = _mm256_cvtepu16_epi32(_mm_loadu_si128(sr.as_ptr().add(i) as *const __m128i));
            let va = _mm256_cvtepu16_epi32(_mm_loadu_si128(sa.as_ptr().add(i) as *const __m128i));

            let ob = blur_div_8px(vb, inv_v);
            let og = _mm256_slli_epi32::<8>(blur_div_8px(vg, inv_v));
            let or = _mm256_slli_epi32::<16>(blur_div_8px(vr, inv_v));
            let oa = _mm256_slli_epi32::<24>(blur_div_8px(va, inv_v));
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i) as *mut __m256i,
                _mm256_or_si256(_mm256_or_si256(ob, og), _mm256_or_si256(or, oa)),
            );

            let rem_v = _mm256_loadu_si256(rem_row.as_ptr().add(i) as *const __m256i);
            let add_v = _mm256_loadu_si256(add_row.as_ptr().add(i) as *const __m256i);
            let nb = _mm256_add_epi32(vb, _mm256_sub_epi32(_mm256_and_si256(add_v, mask_ff), _mm256_and_si256(rem_v, mask_ff)));
            let ng = _mm256_add_epi32(vg, _mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32::<8>(add_v), mask_ff), _mm256_and_si256(_mm256_srli_epi32::<8>(rem_v), mask_ff)));
            let nr = _mm256_add_epi32(vr, _mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32::<16>(add_v), mask_ff), _mm256_and_si256(_mm256_srli_epi32::<16>(rem_v), mask_ff)));
            let na = _mm256_add_epi32(va, _mm256_sub_epi32(_mm256_srli_epi32::<24>(add_v), _mm256_srli_epi32::<24>(rem_v)));

            let pack8_u16 = |v: __m256i| -> __m128i {
                let lo = _mm256_castsi256_si128(v);
                let hi = _mm256_extracti128_si256::<1>(v);
                _mm_packus_epi32(lo, hi)
            };
            _mm_storeu_si128(sb.as_mut_ptr().add(i) as *mut __m128i, pack8_u16(nb));
            _mm_storeu_si128(sg.as_mut_ptr().add(i) as *mut __m128i, pack8_u16(ng));
            _mm_storeu_si128(sr.as_mut_ptr().add(i) as *mut __m128i, pack8_u16(nr));
            _mm_storeu_si128(sa.as_mut_ptr().add(i) as *mut __m128i, pack8_u16(na));
            i += 8;
        }
        if i < n {
            sse2::vblur_emit_and_slide_u16(
                &mut dst[i..],
                &mut sb[i..],
                &mut sg[i..],
                &mut sr[i..],
                &mut sa[i..],
                &add_row[i..],
                &rem_row[i..],
                inv,
            );
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vblur_seed_u16_interleaved(acc: &mut [u16], row0: &[u32], mul: u16) {
        let n = row0.len();
        let mul_v = _mm256_set1_epi16(mul as i16);
        let mut i = 0;
        while i + 4 <= n {
            let p16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(row0.as_ptr().add(i) as *const __m128i));
            _mm256_storeu_si256(acc.as_mut_ptr().add(i * 4) as *mut __m256i, _mm256_mullo_epi16(p16, mul_v));
            i += 4;
        }
        if i < n {
            vblur_seed_u16_interleaved_scalar(&mut acc[i * 4..], &row0[i..], mul);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vblur_add_u16_interleaved(acc: &mut [u16], row: &[u32]) {
        let n = row.len();
        let mut i = 0;
        while i + 4 <= n {
            let a = _mm256_loadu_si256(acc.as_ptr().add(i * 4) as *const __m256i);
            let p16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(row.as_ptr().add(i) as *const __m128i));
            _mm256_storeu_si256(acc.as_mut_ptr().add(i * 4) as *mut __m256i, _mm256_add_epi16(a, p16));
            i += 4;
        }
        if i < n {
            vblur_add_u16_interleaved_scalar(&mut acc[i * 4..], &row[i..]);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn emit_4px_interleaved(acc256: __m256i, inv_v: __m256i) -> __m128i {
        let lo32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc256));
        let hi32 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(acc256));
        let q_lo = blur_div_8px(lo32, inv_v);
        let q_hi = blur_div_8px(hi32, inv_v);
        let p16_lo = _mm_packus_epi32(
            _mm256_castsi256_si128(q_lo),
            _mm256_extracti128_si256::<1>(q_lo),
        );
        let p16_hi = _mm_packus_epi32(
            _mm256_castsi256_si128(q_hi),
            _mm256_extracti128_si256::<1>(q_hi),
        );
        _mm_packus_epi16(p16_lo, p16_hi)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vblur_emit_and_slide_u16_interleaved(
        dst: &mut [u32],
        acc: &mut [u16],
        add_row: &[u32],
        rem_row: &[u32],
        inv: u32,
    ) {
        let n = dst.len();
        let inv_v = _mm256_set1_epi32(inv as i32);
        let mut i = 0;
        while i + 4 <= n {
            let a = _mm256_loadu_si256(acc.as_ptr().add(i * 4) as *const __m256i);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, emit_4px_interleaved(a, inv_v));

            let add16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(add_row.as_ptr().add(i) as *const __m128i));
            let rem16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(rem_row.as_ptr().add(i) as *const __m128i));
            let next = _mm256_sub_epi16(_mm256_add_epi16(a, add16), rem16);
            _mm256_storeu_si256(acc.as_mut_ptr().add(i * 4) as *mut __m256i, next);
            i += 4;
        }
        if i < n {
            vblur_emit_and_slide_u16_interleaved_scalar(
                &mut dst[i..],
                &mut acc[i * 4..],
                &add_row[i..],
                &rem_row[i..],
                inv,
            );
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vblur_emit_u16_interleaved(dst: &mut [u32], acc: &[u16], inv: u32) {
        let n = dst.len();
        let inv_v = _mm256_set1_epi32(inv as i32);
        let mut i = 0;
        while i + 4 <= n {
            let a = _mm256_loadu_si256(acc.as_ptr().add(i * 4) as *const __m256i);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, emit_4px_interleaved(a, inv_v));
            i += 4;
        }
        if i < n {
            vblur_emit_u16_interleaved_scalar(&mut dst[i..], &acc[i * 4..], inv);
        }
    }
}

// ── AArch64 NEON fast paths (4–8 pixels/iter) ────────────────────────────────

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub mod neon {
    use super::*;
    use core::arch::aarch64::*;

    /// Exact 2-instruction rounded `/255` on 8 unsigned 16-bit lanes (`0..=65025`):
    /// `vrshrq_n_u16::<8>(v)` = `(v + 128) >> 8`, and
    /// `vraddhn_u16(v, (v + 128) >> 8)` = `((v + 128) + ((v + 128) >> 8)) >> 8`.
    /// Max sum is `65407 <= u16::MAX` (zero overflow, 0 LSB diff, zero constant register).
    #[inline(always)]
    unsafe fn div255_u16x8(v: uint16x8_t) -> uint8x8_t {
        vraddhn_u16(v, vrshrq_n_u16::<8>(v))
    }

    /// Exact 4-instruction rounded `/255` on 16 unsigned 16-bit lanes, narrowing directly
    /// into a full `uint8x16_t` via `raddhn` + `raddhn2`.
    #[inline(always)]
    unsafe fn div255_u16x16(lo: uint16x8_t, hi: uint16x8_t) -> uint8x16_t {
        let r_lo = vraddhn_u16(lo, vrshrq_n_u16::<8>(lo));
        vraddhn_high_u16(r_lo, hi, vrshrq_n_u16::<8>(hi))
    }

    /// Exact 24-bit reciprocal multiply-shift via single-instruction `sqdmulh.4s`:
    /// for `radius in 1..=MAX_SIMD_BLUR_RADIUS`, `inv_q31 = (blur_inv_q24(win) << 7) as i32`
    /// satisfies `((2 * sums * inv_q31) >> 32) == ((sums * inv_q24) >> 24)` bit-for-bit.
    #[inline(always)]
    unsafe fn blur_div_8px_s32_to_u8(
        lo: int32x4_t,
        hi: int32x4_t,
        inv_q31_v: int32x4_t,
    ) -> uint8x8_t {
        let q_lo = vreinterpretq_u32_s32(vqdmulhq_s32(lo, inv_q31_v));
        let q_hi = vreinterpretq_u32_s32(vqdmulhq_s32(hi, inv_q31_v));
        vmovn_u16(vmovn_high_u32(vmovn_u32(q_lo), q_hi))
    }

    /// Exact 16-pixel `u16` Q24 reciprocal multiply-shift directly into `uint8x16_t` via `xtn`/`xtn2`.
    #[inline(always)]
    unsafe fn blur_div_16px_u16_to_u8(
        lo: uint16x8_t,
        hi: uint16x8_t,
        inv_q31_v: int32x4_t,
    ) -> uint8x16_t {
        let q0 = vreinterpretq_u32_s32(vqdmulhq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))),
            inv_q31_v,
        ));
        let q1 = vreinterpretq_u32_s32(vqdmulhq_s32(
            vreinterpretq_s32_u32(vmovl_high_u16(lo)),
            inv_q31_v,
        ));
        let q2 = vreinterpretq_u32_s32(vqdmulhq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))),
            inv_q31_v,
        ));
        let q3 = vreinterpretq_u32_s32(vqdmulhq_s32(
            vreinterpretq_s32_u32(vmovl_high_u16(hi)),
            inv_q31_v,
        ));
        let u16_lo = vmovn_high_u32(vmovn_u32(q0), q1);
        let u16_hi = vmovn_high_u32(vmovn_u32(q2), q3);
        vmovn_high_u16(vmovn_u16(u16_lo), u16_hi)
    }

    #[inline(always)]
    unsafe fn prefix_sum_8xi16(d: int16x8_t) -> int16x8_t {
        let zero = vdupq_n_s16(0);
        let s1 = vaddq_s16(d, vextq_s16::<7>(zero, d));
        let s2 = vaddq_s16(s1, vextq_s16::<6>(zero, s1));
        vaddq_s16(s2, vextq_s16::<4>(zero, s2))
    }

    pub unsafe fn fill_u32(dst: &mut [u32], color: u32) {
        let v = vdupq_n_u32(color);
        let mut ptr = dst.as_mut_ptr();
        let mut rem = dst.len();
        // 32 pixels = 128 bytes/iter (4 × stp q, q: saturates Apple M-series 128B cache lines).
        while rem >= 32 {
            vst1q_u32(ptr, v);
            vst1q_u32(ptr.add(4), v);
            vst1q_u32(ptr.add(8), v);
            vst1q_u32(ptr.add(12), v);
            vst1q_u32(ptr.add(16), v);
            vst1q_u32(ptr.add(20), v);
            vst1q_u32(ptr.add(24), v);
            vst1q_u32(ptr.add(28), v);
            ptr = ptr.add(32);
            rem -= 32;
        }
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
        // 8 pixels/iter via `vld4_u8` + 2-instruction `div255_u16x8` (`urshr` + `raddhn`)
        // and single-register `fmov` transparent/opaque span fast paths (zero `umaxv` stalls).
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= src.len().min(dst.len())`.
            let s = vld4_u8(src.as_ptr().add(i) as *const u8);
            let a = s.3;
            let a_bits = vget_lane_u64(vreinterpret_u64_u8(a), 0);
            if a_bits == 0 {
                i += 8;
                continue;
            }
            if a_bits == u64::MAX {
                vst4_u8(dst.as_mut_ptr().add(i) as *mut u8, s);
                i += 8;
                continue;
            }
            let d = vld4_u8(dst.as_ptr().add(i) as *const u8);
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

    #[inline(always)]
    unsafe fn blend_premul_4px(
        dp: *mut u8,
        s: uint8x16_t,
        v255q: uint8x16_t,
        alpha_splat_idx: uint8x16_t,
    ) {
        let a = vqtbl1q_u8(s, alpha_splat_idx);
        let inv = vsubq_u8(v255q, a);
        let d = vld1q_u8(dp);
        let scaled = div255_u16x16(
            vmull_u8(vget_low_u8(d), vget_low_u8(inv)),
            vmull_high_u8(d, inv),
        );
        vst1q_u8(dp, vqaddq_u8(s, scaled));
    }

    pub unsafe fn blend_argb_premul_over_row(dst: &mut [u32], src: &[u32]) {
        let n = dst.len().min(src.len());
        let v255q = vdupq_n_u8(255);
        const SPLAT_IDX: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
        let alpha_splat_idx = vld1q_u8(SPLAT_IDX.as_ptr());
        let mut i = 0;
        while i + 16 <= n {
            let sp = src.as_ptr().add(i) as *const u8;
            let dp = dst.as_mut_ptr().add(i) as *mut u8;
            let s0 = vld1q_u8(sp);
            let s1 = vld1q_u8(sp.add(16));
            let s2 = vld1q_u8(sp.add(32));
            let s3 = vld1q_u8(sp.add(48));

            // Skip only when all 64 bytes == 0 (preserves additive premul a==0, rgb!=0).
            let or_all = vorrq_u32(
                vorrq_u32(vreinterpretq_u32_u8(s0), vreinterpretq_u32_u8(s1)),
                vorrq_u32(vreinterpretq_u32_u8(s2), vreinterpretq_u32_u8(s3)),
            );
            let or64 = vget_lane_u64(
                vreinterpret_u64_u32(vorr_u32(vget_low_u32(or_all), vget_high_u32(or_all))),
                0,
            );
            if or64 == 0 {
                i += 16;
                continue;
            }
            let and_all = vandq_u32(
                vandq_u32(vreinterpretq_u32_u8(s0), vreinterpretq_u32_u8(s1)),
                vandq_u32(vreinterpretq_u32_u8(s2), vreinterpretq_u32_u8(s3)),
            );
            let and64 = vget_lane_u64(
                vreinterpret_u64_u32(vand_u32(vget_low_u32(and_all), vget_high_u32(and_all))),
                0,
            );
            if (and64 & 0xFF00_0000_FF00_0000) == 0xFF00_0000_FF00_0000 {
                vst1q_u8(dp, s0);
                vst1q_u8(dp.add(16), s1);
                vst1q_u8(dp.add(32), s2);
                vst1q_u8(dp.add(48), s3);
                i += 16;
                continue;
            }

            blend_premul_4px(dp, s0, v255q, alpha_splat_idx);
            blend_premul_4px(dp.add(16), s1, v255q, alpha_splat_idx);
            blend_premul_4px(dp.add(32), s2, v255q, alpha_splat_idx);
            blend_premul_4px(dp.add(48), s3, v255q, alpha_splat_idx);
            i += 16;
        }
        while i + 4 <= n {
            let s = vld1q_u8(src.as_ptr().add(i) as *const u8);
            let dp = dst.as_mut_ptr().add(i) as *mut u8;
            blend_premul_4px(dp, s, v255q, alpha_splat_idx);
            i += 4;
        }
        if i < n {
            blend_argb_premul_over_row_scalar(&mut dst[i..n], &src[i..n]);
        }
    }

    pub unsafe fn blend_solid_alpha_row(dst: &mut [u32], color: u32, alpha: u8) {
        let n = dst.len();
        let a = alpha as u16;
        let invq = vdupq_n_u8(255 - alpha);
        let inv = vget_low_u8(invq);
        let sb = ((color & 0xFF) as u16) * a;
        let sg = (((color >> 8) & 0xFF) as u16) * a;
        let sr = (((color >> 16) & 0xFF) as u16) * a;
        let sa = 255 * a;
        let premul_arr: [u16; 8] = [sb, sg, sr, sa, sb, sg, sr, sa];
        let src_premul = vld1q_u16(premul_arr.as_ptr());

        let mut i = 0;
        // 16 pixels/iter = 64B (4 × `vld1q_u8` + `vst1q_u8`, ZERO `vld4`/`vst4`, full 4-wide ILP!).
        while i + 16 <= n {
            let dp = dst.as_mut_ptr().add(i) as *mut u8;
            let d0 = vld1q_u8(dp);
            let d1 = vld1q_u8(dp.add(16));
            let d2 = vld1q_u8(dp.add(32));
            let d3 = vld1q_u8(dp.add(48));

            let o0 = div255_u16x16(
                vmlal_u8(src_premul, vget_low_u8(d0), inv),
                vmlal_high_u8(src_premul, d0, invq),
            );
            let o1 = div255_u16x16(
                vmlal_u8(src_premul, vget_low_u8(d1), inv),
                vmlal_high_u8(src_premul, d1, invq),
            );
            let o2 = div255_u16x16(
                vmlal_u8(src_premul, vget_low_u8(d2), inv),
                vmlal_high_u8(src_premul, d2, invq),
            );
            let o3 = div255_u16x16(
                vmlal_u8(src_premul, vget_low_u8(d3), inv),
                vmlal_high_u8(src_premul, d3, invq),
            );

            vst1q_u8(dp, o0);
            vst1q_u8(dp.add(16), o1);
            vst1q_u8(dp.add(32), o2);
            vst1q_u8(dp.add(48), o3);
            i += 16;
        }
        while i + 4 <= n {
            let dp = dst.as_mut_ptr().add(i) as *mut u8;
            let d = vld1q_u8(dp);
            let o = div255_u16x16(
                vmlal_u8(src_premul, vget_low_u8(d), inv),
                vmlal_high_u8(src_premul, d, invq),
            );
            vst1q_u8(dp, o);
            i += 4;
        }
        if i < n {
            blend_solid_alpha_row_scalar(&mut dst[i..n], color, alpha);
        }
    }

    #[inline(always)]
    unsafe fn blit_glyph_4px(
        dp: *mut u8,
        a: uint8x16_t,
        fg_v: uint8x16_t,
        fg_lo: uint8x8_t,
        v255q: uint8x16_t,
    ) {
        let inv = vsubq_u8(v255q, a);
        let d = vld1q_u8(dp);
        let lo = vmlal_u8(vmull_u8(fg_lo, vget_low_u8(a)), vget_low_u8(d), vget_low_u8(inv));
        let hi = vmlal_high_u8(vmull_high_u8(fg_v, a), d, inv);
        vst1q_u8(dp, div255_u16x16(lo, hi));
    }

    pub unsafe fn blit_glyph_mask_row(dst: &mut [u32], mask: &[u8], fg_rgb: u32) {
        let n = dst.len().min(mask.len());
        let v255q = vdupq_n_u8(255);
        let fg_opaque = (fg_rgb & 0x00FF_FFFF) | 0xFF00_0000;
        let fg_v = vreinterpretq_u8_u32(vdupq_n_u32(fg_opaque));
        let fg_lo = vget_low_u8(fg_v);
        const IDX0: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
        const IDX1: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
        const IDX2: [u8; 16] = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11];
        const IDX3: [u8; 16] = [12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15];
        let idx0 = vld1q_u8(IDX0.as_ptr());
        let idx1 = vld1q_u8(IDX1.as_ptr());
        let idx2 = vld1q_u8(IDX2.as_ptr());
        let idx3 = vld1q_u8(IDX3.as_ptr());

        let mut i = 0;
        while i + 16 <= n {
            let mp = mask.as_ptr().add(i);
            let m_lo = core::ptr::read_unaligned(mp as *const u64);
            let m_hi = core::ptr::read_unaligned(mp.add(8) as *const u64);
            if (m_lo | m_hi) == 0 {
                i += 16;
                continue;
            }
            let dp = dst.as_mut_ptr().add(i) as *mut u8;
            if (m_lo & m_hi) == u64::MAX {
                vst1q_u8(dp, fg_v);
                vst1q_u8(dp.add(16), fg_v);
                vst1q_u8(dp.add(32), fg_v);
                vst1q_u8(dp.add(48), fg_v);
                i += 16;
                continue;
            }
            let m = vld1q_u8(mp);
            if m_lo != 0 {
                if m_lo == u64::MAX {
                    vst1q_u8(dp, fg_v);
                    vst1q_u8(dp.add(16), fg_v);
                } else {
                    blit_glyph_4px(dp, vqtbl1q_u8(m, idx0), fg_v, fg_lo, v255q);
                    blit_glyph_4px(dp.add(16), vqtbl1q_u8(m, idx1), fg_v, fg_lo, v255q);
                }
            }
            if m_hi != 0 {
                if m_hi == u64::MAX {
                    vst1q_u8(dp.add(32), fg_v);
                    vst1q_u8(dp.add(48), fg_v);
                } else {
                    blit_glyph_4px(dp.add(32), vqtbl1q_u8(m, idx2), fg_v, fg_lo, v255q);
                    blit_glyph_4px(dp.add(48), vqtbl1q_u8(m, idx3), fg_v, fg_lo, v255q);
                }
            }
            i += 16;
        }
        while i + 4 <= n {
            let m4 = core::ptr::read_unaligned(mask.as_ptr().add(i) as *const u32);
            if m4 == 0 {
                i += 4;
                continue;
            }
            let dp = dst.as_mut_ptr().add(i) as *mut u8;
            if m4 == u32::MAX {
                vst1q_u8(dp, fg_v);
                i += 4;
                continue;
            }
            let mv = vreinterpretq_u8_u32(vdupq_n_u32(m4));
            blit_glyph_4px(dp, vqtbl1q_u8(mv, idx0), fg_v, fg_lo, v255q);
            i += 4;
        }
        if i < n {
            blit_glyph_mask_row_scalar(&mut dst[i..n], &mask[i..n], fg_rgb);
        }
    }

    pub unsafe fn box_blur_row_u32(src: &[u32], dst: &mut [u32], radius: usize) {
        let n = src.len().min(dst.len());
        if n <= 2 * radius + 9 {
            box_blur_row_u32_scalar(src, dst, radius);
            return;
        }

        let win = 2 * radius + 1;
        let inv = blur_inv_q24(win);
        let inv_u64 = inv as u64;
        let inv_q31_v = vdupq_n_s32((inv << 7) as i32);
        let max_x = n - 1;

        let p0 = src[0];
        let mut sb = (p0 & 0xFF) * (radius as u32 + 1);
        let mut sg = ((p0 >> 8) & 0xFF) * (radius as u32 + 1);
        let mut sr = ((p0 >> 16) & 0xFF) * (radius as u32 + 1);
        let mut sa = (p0 >> 24) * (radius as u32 + 1);
        for dx in 1..=radius {
            let px = src[dx];
            sb += px & 0xFF;
            sg += (px >> 8) & 0xFF;
            sr += (px >> 16) & 0xFF;
            sa += px >> 24;
        }

        let p0_b = p0 & 0xFF;
        let p0_g = (p0 >> 8) & 0xFF;
        let p0_r = (p0 >> 16) & 0xFF;
        let p0_a = p0 >> 24;
        for x in 0..=radius {
            let ob = ((sb as u64 * inv_u64) >> 24) as u32;
            let og = ((sg as u64 * inv_u64) >> 24) as u32;
            let or = ((sr as u64 * inv_u64) >> 24) as u32;
            let oa = ((sa as u64 * inv_u64) >> 24) as u32;
            dst[x] = (oa << 24) | (or << 16) | (og << 8) | ob;

            if x < radius {
                let p_add = src[x + radius + 1];
                sb = sb + (p_add & 0xFF) - p0_b;
                sg = sg + ((p_add >> 8) & 0xFF) - p0_g;
                sr = sr + ((p_add >> 16) & 0xFF) - p0_r;
                sa = sa + (p_add >> 24) - p0_a;
            }
        }

        let mut x = radius + 1;
        if radius <= 127 {
            // 8-pixel `uint16x8_t` prefix-sum sliding window: for `radius <= 127`, every sum is
            // in `0..=65025 <= u16::MAX`, so modular `vaddq_u16` + `vdupq_laneq_u16::<7>` breaks
            // the loop-carried dependency BEFORE widening to `i32` for `sqdmulh.4s`.
            let mut base_b = vdupq_n_u16(sb as u16);
            let mut base_g = vdupq_n_u16(sg as u16);
            let mut base_r = vdupq_n_u16(sr as u16);
            let mut base_a = vdupq_n_u16(sa as u16);

            while x + radius + 8 <= n {
                let rem_v = vld4_u8(src.as_ptr().add(x - radius - 1) as *const u8);
                let add_v = vld4_u8(src.as_ptr().add(x + radius) as *const u8);

                let sb0 = vaddq_u16(base_b, vreinterpretq_u16_s16(prefix_sum_8xi16(vreinterpretq_s16_u16(vsubl_u8(add_v.0, rem_v.0)))));
                base_b = vdupq_laneq_u16::<7>(sb0);
                let sg0 = vaddq_u16(base_g, vreinterpretq_u16_s16(prefix_sum_8xi16(vreinterpretq_s16_u16(vsubl_u8(add_v.1, rem_v.1)))));
                base_g = vdupq_laneq_u16::<7>(sg0);
                let sr0 = vaddq_u16(base_r, vreinterpretq_u16_s16(prefix_sum_8xi16(vreinterpretq_s16_u16(vsubl_u8(add_v.2, rem_v.2)))));
                base_r = vdupq_laneq_u16::<7>(sr0);
                let sa0 = vaddq_u16(base_a, vreinterpretq_u16_s16(prefix_sum_8xi16(vreinterpretq_s16_u16(vsubl_u8(add_v.3, rem_v.3)))));
                base_a = vdupq_laneq_u16::<7>(sa0);

                let ob = blur_div_8px_u16_to_u8(sb0, inv_q31_v);
                let og = blur_div_8px_u16_to_u8(sg0, inv_q31_v);
                let or = blur_div_8px_u16_to_u8(sr0, inv_q31_v);
                let oa = blur_div_8px_u16_to_u8(sa0, inv_q31_v);
                vst4_u8(dst.as_mut_ptr().add(x) as *mut u8, uint8x8x4_t(ob, og, or, oa));
                x += 8;
            }
            sb = vgetq_lane_u16::<0>(base_b) as u32;
            sg = vgetq_lane_u16::<0>(base_g) as u32;
            sr = vgetq_lane_u16::<0>(base_r) as u32;
            sa = vgetq_lane_u16::<0>(base_a) as u32;
        } else {
            let mut base_b = vdupq_n_s32(sb as i32);
            let mut base_g = vdupq_n_s32(sg as i32);
            let mut base_r = vdupq_n_s32(sr as i32);
            let mut base_a = vdupq_n_s32(sa as i32);

            while x + radius + 8 <= n {
                let rem_v = vld4_u8(src.as_ptr().add(x - radius - 1) as *const u8);
                let add_v = vld4_u8(src.as_ptr().add(x + radius) as *const u8);

                let pb = prefix_sum_8xi16(vreinterpretq_s16_u16(vsubl_u8(add_v.0, rem_v.0)));
                let pg = prefix_sum_8xi16(vreinterpretq_s16_u16(vsubl_u8(add_v.1, rem_v.1)));
                let pr = prefix_sum_8xi16(vreinterpretq_s16_u16(vsubl_u8(add_v.2, rem_v.2)));
                let pa = prefix_sum_8xi16(vreinterpretq_s16_u16(vsubl_u8(add_v.3, rem_v.3)));

                let sb0 = vaddq_s32(base_b, vmovl_s16(vget_low_s16(pb)));
                let sb1 = vaddq_s32(base_b, vmovl_high_s16(pb));
                let sg0 = vaddq_s32(base_g, vmovl_s16(vget_low_s16(pg)));
                let sg1 = vaddq_s32(base_g, vmovl_high_s16(pg));
                let sr0 = vaddq_s32(base_r, vmovl_s16(vget_low_s16(pr)));
                let sr1 = vaddq_s32(base_r, vmovl_high_s16(pr));
                let sa0 = vaddq_s32(base_a, vmovl_s16(vget_low_s16(pa)));
                let sa1 = vaddq_s32(base_a, vmovl_high_s16(pa));

                let ob = blur_div_8px_s32_to_u8(sb0, sb1, inv_q31_v);
                let og = blur_div_8px_s32_to_u8(sg0, sg1, inv_q31_v);
                let or = blur_div_8px_s32_to_u8(sr0, sr1, inv_q31_v);
                let oa = blur_div_8px_s32_to_u8(sa0, sa1, inv_q31_v);
                vst4_u8(dst.as_mut_ptr().add(x) as *mut u8, uint8x8x4_t(ob, og, or, oa));

                base_b = vdupq_laneq_s32::<3>(sb1);
                base_g = vdupq_laneq_s32::<3>(sg1);
                base_r = vdupq_laneq_s32::<3>(sr1);
                base_a = vdupq_laneq_s32::<3>(sa1);
                x += 8;
            }
            sb = vgetq_lane_s32::<0>(base_b) as u32;
            sg = vgetq_lane_s32::<0>(base_g) as u32;
            sr = vgetq_lane_s32::<0>(base_r) as u32;
            sa = vgetq_lane_s32::<0>(base_a) as u32;
        }

        while x < n {
            let p_rem = src[x - 1 - radius];
            let p_add = src[(x + radius).min(max_x)];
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

    #[inline]
    pub(super) unsafe fn vblur_seed_u16_interleaved(acc: &mut [u16], row0: &[u32], mul: u16) {
        let n = row0.len();
        let mul_v = vdupq_n_u16(mul);
        let mut i = 0;
        while i + 4 <= n {
            let p = vld1q_u8(row0.as_ptr().add(i) as *const u8);
            vst1q_u16(acc.as_mut_ptr().add(i * 4), vmulq_u16(vmovl_u8(vget_low_u8(p)), mul_v));
            vst1q_u16(acc.as_mut_ptr().add(i * 4 + 8), vmulq_u16(vmovl_high_u8(p), mul_v));
            i += 4;
        }
        if i < n {
            vblur_seed_u16_interleaved_scalar(&mut acc[i * 4..], &row0[i..], mul);
        }
    }

    #[inline]
    pub(super) unsafe fn vblur_add_u16_interleaved(acc: &mut [u16], row: &[u32]) {
        let n = row.len();
        let mut i = 0;
        while i + 4 <= n {
            let p = vld1q_u8(row.as_ptr().add(i) as *const u8);
            let ap = acc.as_mut_ptr().add(i * 4);
            vst1q_u16(ap, vaddw_u8(vld1q_u16(ap), vget_low_u8(p)));
            vst1q_u16(ap.add(8), vaddw_high_u8(vld1q_u16(ap.add(8)), p));
            i += 4;
        }
        if i < n {
            vblur_add_u16_interleaved_scalar(&mut acc[i * 4..], &row[i..]);
        }
    }

    #[inline]
    pub(super) unsafe fn vblur_emit_and_slide_u16_interleaved(
        dst: &mut [u32],
        acc: &mut [u16],
        add_row: &[u32],
        rem_row: &[u32],
        inv: u32,
    ) {
        let n = dst.len();
        let inv_q31_v = vdupq_n_s32((inv << 7) as i32);
        let mut i = 0;
        // 8 pixels/iter (2 × 4px unrolled, ZERO `vld4`/`vst4`, only 4 memory streams!).
        while i + 8 <= n {
            let ap = acc.as_mut_ptr().add(i * 4);
            let dp = dst.as_mut_ptr().add(i) as *mut u8;
            let addp = add_row.as_ptr().add(i) as *const u8;
            let remp = rem_row.as_ptr().add(i) as *const u8;

            let a0 = vld1q_u16(ap);
            let a1 = vld1q_u16(ap.add(8));
            let a2 = vld1q_u16(ap.add(16));
            let a3 = vld1q_u16(ap.add(24));

            vst1q_u8(dp, blur_div_16px_u16_to_u8(a0, a1, inv_q31_v));
            vst1q_u8(dp.add(16), blur_div_16px_u16_to_u8(a2, a3, inv_q31_v));

            let p_add0 = vld1q_u8(addp);
            let p_rem0 = vld1q_u8(remp);
            let p_add1 = vld1q_u8(addp.add(16));
            let p_rem1 = vld1q_u8(remp.add(16));

            vst1q_u16(ap, vsubw_u8(vaddw_u8(a0, vget_low_u8(p_add0)), vget_low_u8(p_rem0)));
            vst1q_u16(ap.add(8), vsubw_high_u8(vaddw_high_u8(a1, p_add0), p_rem0));
            vst1q_u16(ap.add(16), vsubw_u8(vaddw_u8(a2, vget_low_u8(p_add1)), vget_low_u8(p_rem1)));
            vst1q_u16(ap.add(24), vsubw_high_u8(vaddw_high_u8(a3, p_add1), p_rem1));
            i += 8;
        }
        while i + 4 <= n {
            let ap = acc.as_mut_ptr().add(i * 4);
            let a0 = vld1q_u16(ap);
            let a1 = vld1q_u16(ap.add(8));
            vst1q_u8(dst.as_mut_ptr().add(i) as *mut u8, blur_div_16px_u16_to_u8(a0, a1, inv_q31_v));

            let p_add = vld1q_u8(add_row.as_ptr().add(i) as *const u8);
            let p_rem = vld1q_u8(rem_row.as_ptr().add(i) as *const u8);
            vst1q_u16(ap, vsubw_u8(vaddw_u8(a0, vget_low_u8(p_add)), vget_low_u8(p_rem)));
            vst1q_u16(ap.add(8), vsubw_high_u8(vaddw_high_u8(a1, p_add), p_rem));
            i += 4;
        }
        if i < n {
            vblur_emit_and_slide_u16_interleaved_scalar(
                &mut dst[i..],
                &mut acc[i * 4..],
                &add_row[i..],
                &rem_row[i..],
                inv,
            );
        }
    }

    #[inline]
    pub(super) unsafe fn vblur_emit_u16_interleaved(dst: &mut [u32], acc: &[u16], inv: u32) {
        let n = dst.len();
        let inv_q31_v = vdupq_n_s32((inv << 7) as i32);
        let mut i = 0;
        while i + 4 <= n {
            let ap = acc.as_ptr().add(i * 4);
            let a0 = vld1q_u16(ap);
            let a1 = vld1q_u16(ap.add(8));
            vst1q_u8(dst.as_mut_ptr().add(i) as *mut u8, blur_div_16px_u16_to_u8(a0, a1, inv_q31_v));
            i += 4;
        }
        if i < n {
            vblur_emit_u16_interleaved_scalar(&mut dst[i..], &acc[i * 4..], inv);
        }
    }

    #[inline(always)]
    unsafe fn blur_div_8px_u16_to_u8(acc: uint16x8_t, inv_q31_v: int32x4_t) -> uint8x8_t {
        let lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(acc)));
        let hi = vreinterpretq_s32_u32(vmovl_high_u16(acc));
        blur_div_8px_s32_to_u8(lo, hi, inv_q31_v)
    }

    #[inline]
    pub unsafe fn vblur_emit_and_slide_u16(
        dst: &mut [u32],
        sb: &mut [u16],
        sg: &mut [u16],
        sr: &mut [u16],
        sa: &mut [u16],
        add_row: &[u32],
        rem_row: &[u32],
        inv: u32,
    ) {
        let n = dst.len();
        let inv_q31_v = vdupq_n_s32((inv << 7) as i32);
        let inv_u64 = inv as u64;
        let mut i = 0;
        while i + 8 <= n {
            let vb = vld1q_u16(sb.as_ptr().add(i));
            let vg = vld1q_u16(sg.as_ptr().add(i));
            let vr = vld1q_u16(sr.as_ptr().add(i));
            let va = vld1q_u16(sa.as_ptr().add(i));

            let ob = blur_div_8px_u16_to_u8(vb, inv_q31_v);
            let og = blur_div_8px_u16_to_u8(vg, inv_q31_v);
            let or = blur_div_8px_u16_to_u8(vr, inv_q31_v);
            let oa = blur_div_8px_u16_to_u8(va, inv_q31_v);
            vst4_u8(dst.as_mut_ptr().add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));

            let p_add = vld4_u8(add_row.as_ptr().add(i) as *const u8);
            let p_rem = vld4_u8(rem_row.as_ptr().add(i) as *const u8);
            vst1q_u16(sb.as_mut_ptr().add(i), vsubw_u8(vaddw_u8(vb, p_add.0), p_rem.0));
            vst1q_u16(sg.as_mut_ptr().add(i), vsubw_u8(vaddw_u8(vg, p_add.1), p_rem.1));
            vst1q_u16(sr.as_mut_ptr().add(i), vsubw_u8(vaddw_u8(vr, p_add.2), p_rem.2));
            vst1q_u16(sa.as_mut_ptr().add(i), vsubw_u8(vaddw_u8(va, p_add.3), p_rem.3));
            i += 8;
        }
        while i < n {
            let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
            let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
            let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
            let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
            dst[i] = (oa << 24) | (or << 16) | (og << 8) | ob;

            let p_add = add_row[i];
            let p_rem = rem_row[i];
            sb[i] = sb[i] + (p_add & 0xFF) as u16 - (p_rem & 0xFF) as u16;
            sg[i] = sg[i] + ((p_add >> 8) & 0xFF) as u16 - ((p_rem >> 8) & 0xFF) as u16;
            sr[i] = sr[i] + ((p_add >> 16) & 0xFF) as u16 - ((p_rem >> 16) & 0xFF) as u16;
            sa[i] = sa[i] + (p_add >> 24) as u16 - (p_rem >> 24) as u16;
            i += 1;
        }
    }

    #[inline]
    pub unsafe fn vblur_emit_u16(
        dst: &mut [u32],
        sb: &[u16],
        sg: &[u16],
        sr: &[u16],
        sa: &[u16],
        inv: u32,
    ) {
        let n = dst.len();
        let inv_q31_v = vdupq_n_s32((inv << 7) as i32);
        let inv_u64 = inv as u64;
        let mut i = 0;
        while i + 16 <= n {
            let ob = blur_div_16px_u16_to_u8(vld1q_u16(sb.as_ptr().add(i)), vld1q_u16(sb.as_ptr().add(i + 8)), inv_q31_v);
            let og = blur_div_16px_u16_to_u8(vld1q_u16(sg.as_ptr().add(i)), vld1q_u16(sg.as_ptr().add(i + 8)), inv_q31_v);
            let or = blur_div_16px_u16_to_u8(vld1q_u16(sr.as_ptr().add(i)), vld1q_u16(sr.as_ptr().add(i + 8)), inv_q31_v);
            let oa = blur_div_16px_u16_to_u8(vld1q_u16(sa.as_ptr().add(i)), vld1q_u16(sa.as_ptr().add(i + 8)), inv_q31_v);
            vst4q_u8(dst.as_mut_ptr().add(i) as *mut u8, uint8x16x4_t(ob, og, or, oa));
            i += 16;
        }
        while i + 8 <= n {
            let ob = blur_div_8px_u16_to_u8(vld1q_u16(sb.as_ptr().add(i)), inv_q31_v);
            let og = blur_div_8px_u16_to_u8(vld1q_u16(sg.as_ptr().add(i)), inv_q31_v);
            let or = blur_div_8px_u16_to_u8(vld1q_u16(sr.as_ptr().add(i)), inv_q31_v);
            let oa = blur_div_8px_u16_to_u8(vld1q_u16(sa.as_ptr().add(i)), inv_q31_v);
            vst4_u8(dst.as_mut_ptr().add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));
            i += 8;
        }
        while i < n {
            let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
            let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
            let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
            let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
            dst[i] = (oa << 24) | (or << 16) | (og << 8) | ob;
            i += 1;
        }
    }

    /// Fast `u16`-accumulator row-major vertical blur for `radius <= 127`:
    /// `win <= 255`, `max_sum + 255 <= 65280 <= u16::MAX`, so `uaddw`/`usubw`
    /// never overflow while `sqdmulh.4s` preserves exact 24-bit Q24 parity (0 LSB diff).
    unsafe fn box_blur_2d_pass2_u16(
        buf: &mut [u32],
        scratch: &[u32],
        width: usize,
        height: usize,
        stride: usize,
        radius: usize,
    ) {
        const STRIP16: usize = 128; // 4 × 128 × 2B = 1 KiB stack; 512 B/row = 4 M-series cache lines
        let win = 2 * radius + 1;
        let inv = blur_inv_q24(win);
        let inv_u64 = inv as u64;
        let inv_q31_v = vdupq_n_s32((inv << 7) as i32);
        let max_y = height - 1;
        let top_mul = (radius + 1) as u16;
        let top_mul_v = vdupq_n_u16(top_mul);
        let bot_extra = radius.saturating_sub(max_y) as u16;
        let init_end = radius.min(max_y);

        let mut sb = [0u16; STRIP16];
        let mut sg = [0u16; STRIP16];
        let mut sr = [0u16; STRIP16];
        let mut sa = [0u16; STRIP16];

        let mut x0 = 0;
        while x0 < width {
            let len = (width - x0).min(STRIP16);

            // Seed window at y = 0: row 0 scaled by (radius + 1).
            {
                let row0 = scratch.as_ptr().add(x0);
                let mut i = 0;
                while i + 8 <= len {
                    let p = vld4_u8(row0.add(i) as *const u8);
                    vst1q_u16(sb.as_mut_ptr().add(i), vmulq_u16(vmovl_u8(p.0), top_mul_v));
                    vst1q_u16(sg.as_mut_ptr().add(i), vmulq_u16(vmovl_u8(p.1), top_mul_v));
                    vst1q_u16(sr.as_mut_ptr().add(i), vmulq_u16(vmovl_u8(p.2), top_mul_v));
                    vst1q_u16(sa.as_mut_ptr().add(i), vmulq_u16(vmovl_u8(p.3), top_mul_v));
                    i += 8;
                }
                while i < len {
                    let px = *row0.add(i);
                    sb[i] = (px & 0xFF) as u16 * top_mul;
                    sg[i] = ((px >> 8) & 0xFF) as u16 * top_mul;
                    sr[i] = ((px >> 16) & 0xFF) as u16 * top_mul;
                    sa[i] = (px >> 24) as u16 * top_mul;
                    i += 1;
                }
            }

            // Accumulate rows 1..=min(radius, max_y).
            for sy in 1..=init_end {
                let row = scratch.as_ptr().add(sy * width + x0);
                let mut i = 0;
                while i + 8 <= len {
                    let p = vld4_u8(row.add(i) as *const u8);
                    vst1q_u16(sb.as_mut_ptr().add(i), vaddw_u8(vld1q_u16(sb.as_ptr().add(i)), p.0));
                    vst1q_u16(sg.as_mut_ptr().add(i), vaddw_u8(vld1q_u16(sg.as_ptr().add(i)), p.1));
                    vst1q_u16(sr.as_mut_ptr().add(i), vaddw_u8(vld1q_u16(sr.as_ptr().add(i)), p.2));
                    vst1q_u16(sa.as_mut_ptr().add(i), vaddw_u8(vld1q_u16(sa.as_ptr().add(i)), p.3));
                    i += 8;
                }
                while i < len {
                    let px = *row.add(i);
                    sb[i] += (px & 0xFF) as u16;
                    sg[i] += ((px >> 8) & 0xFF) as u16;
                    sr[i] += ((px >> 16) & 0xFF) as u16;
                    sa[i] += (px >> 24) as u16;
                    i += 1;
                }
            }

            if bot_extra > 0 {
                let row_bot = scratch.as_ptr().add(max_y * width + x0);
                for i in 0..len {
                    let px = *row_bot.add(i);
                    sb[i] += (px & 0xFF) as u16 * bot_extra;
                    sg[i] += ((px >> 8) & 0xFF) as u16 * bot_extra;
                    sr[i] += ((px >> 16) & 0xFF) as u16 * bot_extra;
                    sa[i] += (px >> 24) as u16 * bot_extra;
                }
            }

            for y in 0..height {
                let dst = buf.as_mut_ptr().add(y * stride + x0);
                if y + 1 < height {
                    let rem_y = y.saturating_sub(radius);
                    let add_y = (y + radius + 1).min(max_y);
                    let rem_ptr = scratch.as_ptr().add(rem_y * width + x0);
                    let add_ptr = scratch.as_ptr().add(add_y * width + x0);
                    let mut i = 0;
                    while i + 8 <= len {
                        let vb = vld1q_u16(sb.as_ptr().add(i));
                        let vg = vld1q_u16(sg.as_ptr().add(i));
                        let vr = vld1q_u16(sr.as_ptr().add(i));
                        let va = vld1q_u16(sa.as_ptr().add(i));

                        let ob = blur_div_8px_u16_to_u8(vb, inv_q31_v);
                        let og = blur_div_8px_u16_to_u8(vg, inv_q31_v);
                        let or = blur_div_8px_u16_to_u8(vr, inv_q31_v);
                        let oa = blur_div_8px_u16_to_u8(va, inv_q31_v);
                        vst4_u8(dst.add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));

                        let p_add = vld4_u8(add_ptr.add(i) as *const u8);
                        let p_rem = vld4_u8(rem_ptr.add(i) as *const u8);
                        vst1q_u16(sb.as_mut_ptr().add(i), vsubw_u8(vaddw_u8(vb, p_add.0), p_rem.0));
                        vst1q_u16(sg.as_mut_ptr().add(i), vsubw_u8(vaddw_u8(vg, p_add.1), p_rem.1));
                        vst1q_u16(sr.as_mut_ptr().add(i), vsubw_u8(vaddw_u8(vr, p_add.2), p_rem.2));
                        vst1q_u16(sa.as_mut_ptr().add(i), vsubw_u8(vaddw_u8(va, p_add.3), p_rem.3));
                        i += 8;
                    }
                    while i < len {
                        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
                        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
                        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
                        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
                        *dst.add(i) = (oa << 24) | (or << 16) | (og << 8) | ob;

                        let p_rem = *rem_ptr.add(i);
                        let p_add = *add_ptr.add(i);
                        sb[i] = sb[i] + (p_add & 0xFF) as u16 - (p_rem & 0xFF) as u16;
                        sg[i] = sg[i] + ((p_add >> 8) & 0xFF) as u16 - ((p_rem >> 8) & 0xFF) as u16;
                        sr[i] = sr[i] + ((p_add >> 16) & 0xFF) as u16 - ((p_rem >> 16) & 0xFF) as u16;
                        sa[i] = sa[i] + (p_add >> 24) as u16 - (p_rem >> 24) as u16;
                        i += 1;
                    }
                } else {
                    let mut i = 0;
                    while i + 8 <= len {
                        let ob = blur_div_8px_u16_to_u8(vld1q_u16(sb.as_ptr().add(i)), inv_q31_v);
                        let og = blur_div_8px_u16_to_u8(vld1q_u16(sg.as_ptr().add(i)), inv_q31_v);
                        let or = blur_div_8px_u16_to_u8(vld1q_u16(sr.as_ptr().add(i)), inv_q31_v);
                        let oa = blur_div_8px_u16_to_u8(vld1q_u16(sa.as_ptr().add(i)), inv_q31_v);
                        vst4_u8(dst.add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));
                        i += 8;
                    }
                    while i < len {
                        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
                        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
                        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
                        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
                        *dst.add(i) = (oa << 24) | (or << 16) | (og << 8) | ob;
                        i += 1;
                    }
                }
            }
            x0 += len;
        }
    }

    #[inline(always)]
    unsafe fn add_diff_8px(
        acc_ptr: *mut u32,
        lo: int32x4_t,
        hi: int32x4_t,
        add_c: uint8x8_t,
        rem_c: uint8x8_t,
    ) {
        let d16 = vreinterpretq_s16_u16(vsubl_u8(add_c, rem_c));
        let n_lo = vreinterpretq_u32_s32(vaddq_s32(lo, vmovl_s16(vget_low_s16(d16))));
        let n_hi = vreinterpretq_u32_s32(vaddq_s32(hi, vmovl_high_s16(d16)));
        vst1q_u32(acc_ptr, n_lo);
        vst1q_u32(acc_ptr.add(4), n_hi);
    }

    pub unsafe fn box_blur_2d_pass2(
        buf: &mut [u32],
        scratch: &[u32],
        width: usize,
        height: usize,
        stride: usize,
        radius: usize,
    ) {
        if radius <= 127 {
            box_blur_2d_pass2_u16(buf, scratch, width, height, stride, radius);
            return;
        }
        let win = 2 * radius + 1;
        let inv = blur_inv_q24(win);
        let inv_u64 = inv as u64;
        let inv_q31_v = vdupq_n_s32((inv << 7) as i32);
        let max_y = height - 1;
        let top_mul = (radius + 1) as u32;
        let top_mul_v = vdupq_n_u32(top_mul);
        let bot_extra = radius.saturating_sub(max_y) as u32;
        let init_end = radius.min(max_y);

        let mut sb = [0u32; VERTICAL_BLUR_STRIP];
        let mut sg = [0u32; VERTICAL_BLUR_STRIP];
        let mut sr = [0u32; VERTICAL_BLUR_STRIP];
        let mut sa = [0u32; VERTICAL_BLUR_STRIP];

        let mut x0 = 0;
        while x0 < width {
            let len = (width - x0).min(VERTICAL_BLUR_STRIP);

            {
                let row0 = scratch.as_ptr().add(x0);
                let mut i = 0;
                while i + 8 <= len {
                    let p = vld4_u8(row0.add(i) as *const u8);
                    let b16 = vmovl_u8(p.0);
                    let g16 = vmovl_u8(p.1);
                    let r16 = vmovl_u8(p.2);
                    let a16 = vmovl_u8(p.3);
                    vst1q_u32(sb.as_mut_ptr().add(i), vmulq_u32(vmovl_u16(vget_low_u16(b16)), top_mul_v));
                    vst1q_u32(sb.as_mut_ptr().add(i + 4), vmulq_u32(vmovl_high_u16(b16), top_mul_v));
                    vst1q_u32(sg.as_mut_ptr().add(i), vmulq_u32(vmovl_u16(vget_low_u16(g16)), top_mul_v));
                    vst1q_u32(sg.as_mut_ptr().add(i + 4), vmulq_u32(vmovl_high_u16(g16), top_mul_v));
                    vst1q_u32(sr.as_mut_ptr().add(i), vmulq_u32(vmovl_u16(vget_low_u16(r16)), top_mul_v));
                    vst1q_u32(sr.as_mut_ptr().add(i + 4), vmulq_u32(vmovl_high_u16(r16), top_mul_v));
                    vst1q_u32(sa.as_mut_ptr().add(i), vmulq_u32(vmovl_u16(vget_low_u16(a16)), top_mul_v));
                    vst1q_u32(sa.as_mut_ptr().add(i + 4), vmulq_u32(vmovl_high_u16(a16), top_mul_v));
                    i += 8;
                }
                while i < len {
                    let px = *row0.add(i);
                    sb[i] = (px & 0xFF) * top_mul;
                    sg[i] = ((px >> 8) & 0xFF) * top_mul;
                    sr[i] = ((px >> 16) & 0xFF) * top_mul;
                    sa[i] = (px >> 24) * top_mul;
                    i += 1;
                }
            }

            for sy in 1..=init_end {
                let row = scratch.as_ptr().add(sy * width + x0);
                let mut i = 0;
                while i + 8 <= len {
                    let p = vld4_u8(row.add(i) as *const u8);
                    let b16 = vmovl_u8(p.0);
                    let g16 = vmovl_u8(p.1);
                    let r16 = vmovl_u8(p.2);
                    let a16 = vmovl_u8(p.3);
                    vst1q_u32(sb.as_mut_ptr().add(i), vaddq_u32(vld1q_u32(sb.as_ptr().add(i)), vmovl_u16(vget_low_u16(b16))));
                    vst1q_u32(sb.as_mut_ptr().add(i + 4), vaddq_u32(vld1q_u32(sb.as_ptr().add(i + 4)), vmovl_high_u16(b16)));
                    vst1q_u32(sg.as_mut_ptr().add(i), vaddq_u32(vld1q_u32(sg.as_ptr().add(i)), vmovl_u16(vget_low_u16(g16))));
                    vst1q_u32(sg.as_mut_ptr().add(i + 4), vaddq_u32(vld1q_u32(sg.as_ptr().add(i + 4)), vmovl_high_u16(g16)));
                    vst1q_u32(sr.as_mut_ptr().add(i), vaddq_u32(vld1q_u32(sr.as_ptr().add(i)), vmovl_u16(vget_low_u16(r16))));
                    vst1q_u32(sr.as_mut_ptr().add(i + 4), vaddq_u32(vld1q_u32(sr.as_ptr().add(i + 4)), vmovl_high_u16(r16)));
                    vst1q_u32(sa.as_mut_ptr().add(i), vaddq_u32(vld1q_u32(sa.as_ptr().add(i)), vmovl_u16(vget_low_u16(a16))));
                    vst1q_u32(sa.as_mut_ptr().add(i + 4), vaddq_u32(vld1q_u32(sa.as_ptr().add(i + 4)), vmovl_high_u16(a16)));
                    i += 8;
                }
                while i < len {
                    let px = *row.add(i);
                    sb[i] += px & 0xFF;
                    sg[i] += (px >> 8) & 0xFF;
                    sr[i] += (px >> 16) & 0xFF;
                    sa[i] += px >> 24;
                    i += 1;
                }
            }

            if bot_extra > 0 {
                let row_bot = scratch.as_ptr().add(max_y * width + x0);
                for i in 0..len {
                    let px = *row_bot.add(i);
                    sb[i] += (px & 0xFF) * bot_extra;
                    sg[i] += ((px >> 8) & 0xFF) * bot_extra;
                    sr[i] += ((px >> 16) & 0xFF) * bot_extra;
                    sa[i] += (px >> 24) * bot_extra;
                }
            }

            for y in 0..height {
                let dst = buf.as_mut_ptr().add(y * stride + x0);
                if y + 1 < height {
                    let rem_y = y.saturating_sub(radius);
                    let add_y = (y + radius + 1).min(max_y);
                    let rem_ptr = scratch.as_ptr().add(rem_y * width + x0);
                    let add_ptr = scratch.as_ptr().add(add_y * width + x0);
                    let mut i = 0;
                    while i + 8 <= len {
                        let sb0 = vreinterpretq_s32_u32(vld1q_u32(sb.as_ptr().add(i)));
                        let sb1 = vreinterpretq_s32_u32(vld1q_u32(sb.as_ptr().add(i + 4)));
                        let sg0 = vreinterpretq_s32_u32(vld1q_u32(sg.as_ptr().add(i)));
                        let sg1 = vreinterpretq_s32_u32(vld1q_u32(sg.as_ptr().add(i + 4)));
                        let sr0 = vreinterpretq_s32_u32(vld1q_u32(sr.as_ptr().add(i)));
                        let sr1 = vreinterpretq_s32_u32(vld1q_u32(sr.as_ptr().add(i + 4)));
                        let sa0 = vreinterpretq_s32_u32(vld1q_u32(sa.as_ptr().add(i)));
                        let sa1 = vreinterpretq_s32_u32(vld1q_u32(sa.as_ptr().add(i + 4)));

                        let ob = blur_div_8px_s32_to_u8(sb0, sb1, inv_q31_v);
                        let og = blur_div_8px_s32_to_u8(sg0, sg1, inv_q31_v);
                        let or = blur_div_8px_s32_to_u8(sr0, sr1, inv_q31_v);
                        let oa = blur_div_8px_s32_to_u8(sa0, sa1, inv_q31_v);
                        vst4_u8(dst.add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));

                        let p_add = vld4_u8(add_ptr.add(i) as *const u8);
                        let p_rem = vld4_u8(rem_ptr.add(i) as *const u8);
                        add_diff_8px(sb.as_mut_ptr().add(i), sb0, sb1, p_add.0, p_rem.0);
                        add_diff_8px(sg.as_mut_ptr().add(i), sg0, sg1, p_add.1, p_rem.1);
                        add_diff_8px(sr.as_mut_ptr().add(i), sr0, sr1, p_add.2, p_rem.2);
                        add_diff_8px(sa.as_mut_ptr().add(i), sa0, sa1, p_add.3, p_rem.3);
                        i += 8;
                    }
                    while i < len {
                        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
                        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
                        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
                        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
                        *dst.add(i) = (oa << 24) | (or << 16) | (og << 8) | ob;

                        let p_rem = *rem_ptr.add(i);
                        let p_add = *add_ptr.add(i);
                        sb[i] = sb[i] + (p_add & 0xFF) - (p_rem & 0xFF);
                        sg[i] = sg[i] + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                        sr[i] = sr[i] + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                        sa[i] = sa[i] + (p_add >> 24) - (p_rem >> 24);
                        i += 1;
                    }
                } else {
                    let mut i = 0;
                    while i + 8 <= len {
                        let ob = blur_div_8px_s32_to_u8(
                            vreinterpretq_s32_u32(vld1q_u32(sb.as_ptr().add(i))),
                            vreinterpretq_s32_u32(vld1q_u32(sb.as_ptr().add(i + 4))),
                            inv_q31_v,
                        );
                        let og = blur_div_8px_s32_to_u8(
                            vreinterpretq_s32_u32(vld1q_u32(sg.as_ptr().add(i))),
                            vreinterpretq_s32_u32(vld1q_u32(sg.as_ptr().add(i + 4))),
                            inv_q31_v,
                        );
                        let or = blur_div_8px_s32_to_u8(
                            vreinterpretq_s32_u32(vld1q_u32(sr.as_ptr().add(i))),
                            vreinterpretq_s32_u32(vld1q_u32(sr.as_ptr().add(i + 4))),
                            inv_q31_v,
                        );
                        let oa = blur_div_8px_s32_to_u8(
                            vreinterpretq_s32_u32(vld1q_u32(sa.as_ptr().add(i))),
                            vreinterpretq_s32_u32(vld1q_u32(sa.as_ptr().add(i + 4))),
                            inv_q31_v,
                        );
                        vst4_u8(dst.add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));
                        i += 8;
                    }
                    while i < len {
                        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
                        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
                        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
                        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
                        *dst.add(i) = (oa << 24) | (or << 16) | (og << 8) | ob;
                        i += 1;
                    }
                }
            }
            x0 += len;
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
