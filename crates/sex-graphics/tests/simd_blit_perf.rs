// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Bit-exact pixel parity suite and paired `--release` microbenchmarks for
//! `sex_graphics::simd_blit` against embedded verbatim `origin/master` baselines.

use core::hint::black_box;
use sex_graphics::simd_blit::{
    blend_argb_over_pixel, blend_argb_over_row, blend_argb_over_row_scalar,
    blend_argb_premul_over_pixel, blend_argb_premul_over_row, blend_argb_premul_over_row_scalar,
    blend_solid_alpha_row, blend_solid_alpha_row_scalar, blit_glyph_mask_row,
    blit_glyph_mask_row_scalar, box_blur_2d_u32, box_blur_row_u32, box_blur_row_u32_scalar,
    fill_u32_fast, fill_u32_scalar, simd_level,
};
use sex_graphics::WindowBuffer;
use sex_pdx::Rect;
use std::time::Instant;

// ── Embedded verbatim `origin/master` scalar & NEON baselines ────────────────

mod baseline {
    #[inline(always)]
    pub const fn div255_round(x: u32) -> u32 {
        let t = x + 128;
        (t + (t >> 8)) >> 8
    }

    #[inline(always)]
    pub const fn blur_inv_q24(win: usize) -> u32 {
        (((1u64 << 24) + (win as u64) - 1) / (win as u64)) as u32
    }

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
        let (mut sb, mut sg, mut sr, mut sa) = (0u32, 0u32, 0u32, 0u32);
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

    pub fn box_blur_2d_u32_scalar(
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
        for y in 0..height {
            box_blur_row_u32_scalar(
                &buf[y * stride..y * stride + width],
                &mut scratch[y * width..(y + 1) * width],
                radius,
            );
        }
        let win = 2 * radius + 1;
        let inv = blur_inv_q24(win) as u64;
        let r_isize = radius as isize;
        let max_y = (height - 1) as isize;
        for x in 0..width {
            let (mut sb, mut sg, mut sr, mut sa) = (0u32, 0u32, 0u32, 0u32);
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

    /// Embedded verbatim `origin/master` AArch64 NEON kernels for paired A/B benchmarking.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub mod orig_neon {
        use super::*;
        use core::arch::aarch64::*;

        #[inline(always)]
        unsafe fn div255_u16x8(v: uint16x8_t) -> uint8x8_t {
            let t = vaddq_u16(v, vdupq_n_u16(128));
            vmovn_u16(vshrq_n_u16::<8>(vaddq_u16(t, vshrq_n_u16::<8>(t))))
        }

        #[inline(always)]
        unsafe fn blur_div_8px_s32_to_u8(
            lo: int32x4_t,
            hi: int32x4_t,
            inv_q31_v: int32x4_t,
        ) -> uint8x8_t {
            let q_lo = vreinterpretq_u32_s32(vqdmulhq_s32(lo, inv_q31_v));
            let q_hi = vreinterpretq_u32_s32(vqdmulhq_s32(hi, inv_q31_v));
            vmovn_u16(vcombine_u16(vmovn_u32(q_lo), vmovn_u32(q_hi)))
        }

        #[inline(always)]
        unsafe fn blur_div_8px_u16_to_u8(acc: uint16x8_t, inv_q31_v: int32x4_t) -> uint8x8_t {
            let lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(acc)));
            let hi = vreinterpretq_s32_u32(vmovl_high_u16(acc));
            blur_div_8px_s32_to_u8(lo, hi, inv_q31_v)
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
            if n <= 2 * radius + 9 {
                box_blur_row_u32_scalar(src, dst, radius);
                return;
            }
            let win = 2 * radius + 1;
            let inv = blur_inv_q24(win);
            let inv_u64 = inv as u64;
            let inv_q31_v = vdupq_n_s32((inv << 7) as i32);
            let r_isize = radius as isize;
            let max_x = (n - 1) as isize;
            let (mut sb, mut sg, mut sr, mut sa) = (0u32, 0u32, 0u32, 0u32);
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
                    let p_rem = src[(x_i - r_isize).clamp(0, max_x) as usize];
                    let p_add = src[(x_i + r_isize + 1).clamp(0, max_x) as usize];
                    sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
                    sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                    sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                    sa = sa + (p_add >> 24) - (p_rem >> 24);
                }
            }
            let mut base_b = vdupq_n_s32(sb as i32);
            let mut base_g = vdupq_n_s32(sg as i32);
            let mut base_r = vdupq_n_s32(sr as i32);
            let mut base_a = vdupq_n_s32(sa as i32);
            let mut x = radius + 1;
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
            while x < n {
                let x_i = x as isize;
                let p_rem = src[(x_i - 1 - r_isize).clamp(0, max_x) as usize];
                let p_add = src[(x_i + r_isize).clamp(0, max_x) as usize];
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

        pub unsafe fn box_blur_2d_fused_interleaved(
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
            let acc_u16 = core::slice::from_raw_parts_mut(acc_u32.as_mut_ptr() as *mut u16, 4 * width);
            let (sb, rest) = acc_u16.split_at_mut(width);
            let (sg, rest) = rest.split_at_mut(width);
            let (sr, sa) = rest.split_at_mut(width);

            for y in 0..=radius {
                box_blur_row_u32(
                    &buf[y * stride..y * stride + width],
                    &mut ring[y * width..(y + 1) * width],
                    radius,
                );
            }
            let win = 2 * radius + 1;
            let inv = blur_inv_q24(win);
            let inv_q31_v = vdupq_n_s32((inv << 7) as i32);
            let inv_u64 = inv as u64;
            let top_mul = (radius + 1) as u16;
            let mul_v = vdupq_n_u16(top_mul);
            let max_y = height - 1;

            let row0 = &ring[..width];
            let mut i = 0;
            while i + 8 <= width {
                let p = vld4_u8(row0.as_ptr().add(i) as *const u8);
                vst1q_u16(sb.as_mut_ptr().add(i), vmulq_u16(vmovl_u8(p.0), mul_v));
                vst1q_u16(sg.as_mut_ptr().add(i), vmulq_u16(vmovl_u8(p.1), mul_v));
                vst1q_u16(sr.as_mut_ptr().add(i), vmulq_u16(vmovl_u8(p.2), mul_v));
                vst1q_u16(sa.as_mut_ptr().add(i), vmulq_u16(vmovl_u8(p.3), mul_v));
                i += 8;
            }
            while i < width {
                let px = row0[i];
                sb[i] = (px & 0xFF) as u16 * top_mul;
                sg[i] = ((px >> 8) & 0xFF) as u16 * top_mul;
                sr[i] = ((px >> 16) & 0xFF) as u16 * top_mul;
                sa[i] = (px >> 24) as u16 * top_mul;
                i += 1;
            }
            for sy in 1..=radius {
                let row = &ring[sy * width..(sy + 1) * width];
                let mut i = 0;
                while i + 8 <= width {
                    let p = vld4_u8(row.as_ptr().add(i) as *const u8);
                    vst1q_u16(sb.as_mut_ptr().add(i), vaddw_u8(vld1q_u16(sb.as_ptr().add(i)), p.0));
                    vst1q_u16(sg.as_mut_ptr().add(i), vaddw_u8(vld1q_u16(sg.as_ptr().add(i)), p.1));
                    vst1q_u16(sr.as_mut_ptr().add(i), vaddw_u8(vld1q_u16(sr.as_ptr().add(i)), p.2));
                    vst1q_u16(sa.as_mut_ptr().add(i), vaddw_u8(vld1q_u16(sa.as_ptr().add(i)), p.3));
                    i += 8;
                }
                while i < width {
                    let px = row[i];
                    sb[i] += (px & 0xFF) as u16;
                    sg[i] += ((px >> 8) & 0xFF) as u16;
                    sr[i] += ((px >> 16) & 0xFF) as u16;
                    sa[i] += (px >> 24) as u16;
                    i += 1;
                }
            }
            for y in 0..height {
                if y + 1 < height {
                    let add_y = (y + radius + 1).min(max_y);
                    let add_slot = add_y % ring_rows;
                    if y + radius + 1 < height {
                        box_blur_row_u32(
                            &buf[add_y * stride..add_y * stride + width],
                            &mut ring[add_slot * width..(add_slot + 1) * width],
                            radius,
                        );
                    }
                    let rem_y = y.saturating_sub(radius);
                    let rem_slot = rem_y % ring_rows;
                    let dst = &mut buf[y * stride..y * stride + width];
                    let rem_row = &ring[rem_slot * width..(rem_slot + 1) * width];
                    let add_row = &ring[add_slot * width..(add_slot + 1) * width];
                    let mut i = 0;
                    while i + 8 <= width {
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
                    while i < width {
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
                } else {
                    let dst = &mut buf[y * stride..y * stride + width];
                    let mut i = 0;
                    while i + 8 <= width {
                        let ob = blur_div_8px_u16_to_u8(vld1q_u16(sb.as_ptr().add(i)), inv_q31_v);
                        let og = blur_div_8px_u16_to_u8(vld1q_u16(sg.as_ptr().add(i)), inv_q31_v);
                        let or = blur_div_8px_u16_to_u8(vld1q_u16(sr.as_ptr().add(i)), inv_q31_v);
                        let oa = blur_div_8px_u16_to_u8(vld1q_u16(sa.as_ptr().add(i)), inv_q31_v);
                        vst4_u8(dst.as_mut_ptr().add(i) as *mut u8, uint8x8x4_t(ob, og, or, oa));
                        i += 8;
                    }
                    while i < width {
                        let ob = ((sb[i] as u64 * inv_u64) >> 24) as u32;
                        let og = ((sg[i] as u64 * inv_u64) >> 24) as u32;
                        let or = ((sr[i] as u64 * inv_u64) >> 24) as u32;
                        let oa = ((sa[i] as u64 * inv_u64) >> 24) as u32;
                        dst[i] = (oa << 24) | (or << 16) | (og << 8) | ob;
                        i += 1;
                    }
                }
            }
        }
    }
}

// ── Deterministic generators ─────────────────────────────────────────────────

const WIDTHS: &[usize] = &[
    0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1920,
];

fn gen_pixels(len: usize, seed: u64) -> Vec<u32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut px = (s >> 32) as u32;
        if i % 11 == 0 {
            px &= 0x00FF_FFFF;
        } else if i % 13 == 0 {
            px |= 0xFF00_0000;
        }
        out.push(px);
    }
    out
}

/// Realistic desktop compositor scanline: long runs of transparent (margin/shadow),
/// opaque (window interior), and semi-transparent (rounded corners, glass, AA edges).
fn gen_desktop_compositor_pixels(len: usize, seed: u64) -> Vec<u32> {
    let mut s = seed ^ 0xA24B_AED4_963E_E407;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let rgb = ((s >> 32) as u32) & 0x00FF_FFFF;
        let phase = (i / 64) % 10;
        let px = match phase {
            0..=3 => rgb,               // 40% fully transparent spans (a == 0)
            4..=7 => rgb | 0xFF00_0000, // 40% fully opaque spans (a == 255)
            _ => {
                // 20% semi-transparent AA/glass edges
                let a = (((s >> 24) as u32) & 0xFE).max(1);
                (a << 24) | rgb
            }
        };
        out.push(px);
    }
    out
}

fn gen_premul_pixels(len: usize, seed: u64) -> Vec<u32> {
    gen_pixels(len, seed)
        .into_iter()
        .enumerate()
        .map(|(i, px)| {
            // Include additive premul pixels (a == 0, non-zero RGB) and exact zeros!
            if i % 29 == 0 {
                return 0x0000_0000;
            }
            if i % 37 == 0 {
                return px & 0x00FF_FFFF; // additive glow (a == 0, rgb != 0)
            }
            let a = px >> 24;
            let r = baseline::div255_round(((px >> 16) & 0xFF) * a);
            let g = baseline::div255_round(((px >> 8) & 0xFF) * a);
            let b = baseline::div255_round((px & 0xFF) * a);
            (a << 24) | (r << 16) | (g << 8) | b
        })
        .collect()
}

fn gen_desktop_premul_pixels(len: usize, seed: u64) -> Vec<u32> {
    gen_desktop_compositor_pixels(len, seed)
        .into_iter()
        .map(|px| {
            let a = px >> 24;
            if a == 0 {
                return 0;
            }
            if a == 255 {
                return px;
            }
            let r = baseline::div255_round(((px >> 16) & 0xFF) * a);
            let g = baseline::div255_round(((px >> 8) & 0xFF) * a);
            let b = baseline::div255_round((px & 0xFF) * a);
            (a << 24) | (r << 16) | (g << 8) | b
        })
        .collect()
}

fn gen_glyph_mask_realistic(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let phase = (i / 32) % 8;
        let m = match phase {
            0..=3 => 0u8,   // 50% whitespace spans
            4..=5 => 255u8, // 25% solid glyph stems/fills
            _ => (s >> 56) as u8,
        };
        out.push(m);
    }
    out
}

// ── Exhaustive bit-exact parity tests ────────────────────────────────────────

#[test]
fn parity_swar_and_dispatch_all_widths_and_offsets() {
    for &w in WIDTHS {
        for off in 0..4usize {
            let pad = off + 4;
            let base_dst = gen_pixels(w + pad, 1000 + w as u64 + off as u64);
            let src_rand = gen_pixels(w + pad, 2000 + w as u64 + off as u64);
            let src_comp = gen_desktop_compositor_pixels(w + pad, 3000 + w as u64 + off as u64);
            let src_premul = gen_premul_pixels(w + pad, 4000 + w as u64 + off as u64);
            let src_premul_comp = gen_desktop_premul_pixels(w + pad, 5000 + w as u64 + off as u64);
            let mask = gen_glyph_mask_realistic(w + pad, 6000 + w as u64 + off as u64);

            // 1. fill_u32
            let mut exp = base_dst.clone();
            baseline::fill_u32_scalar(&mut exp[off..off + w], 0xCAFE_BABE);
            let mut got_sc = base_dst.clone();
            fill_u32_scalar(&mut got_sc[off..off + w], 0xCAFE_BABE);
            let mut got_fast = base_dst.clone();
            fill_u32_fast(&mut got_fast[off..off + w], 0xCAFE_BABE);
            assert_eq!(got_sc, exp, "fill_u32_scalar mismatch w={w} off={off}");
            assert_eq!(got_fast, exp, "fill_u32_fast mismatch w={w} off={off}");

            // 2. blend_argb_over (random + realistic opaque/transparent spans + all-0 + all-255)
            for (tag, src) in [
                ("rand", &src_rand),
                ("comp", &src_comp),
                ("all_trans", &vec![0x0012_3456u32; w + pad]),
                ("all_opaque", &vec![0xFFAB_CDEFu32; w + pad]),
            ] {
                let mut exp = base_dst.clone();
                baseline::blend_argb_over_row_scalar(&mut exp[off..off + w], &src[off..off + w]);
                let mut got_sc = base_dst.clone();
                blend_argb_over_row_scalar(&mut got_sc[off..off + w], &src[off..off + w]);
                let mut got_fast = base_dst.clone();
                blend_argb_over_row(&mut got_fast[off..off + w], &src[off..off + w]);
                assert_eq!(got_sc, exp, "blend_argb_over_scalar({tag}) w={w} off={off}");
                assert_eq!(got_fast, exp, "blend_argb_over({tag}) w={w} off={off}");
            }

            // 3. blend_argb_premul_over (includes additive a==0,rgb!=0 + all-zero + all-opaque)
            for (tag, src) in [
                ("rand_additive", &src_premul),
                ("comp", &src_premul_comp),
                ("all_zero", &vec![0u32; w + pad]),
                ("all_additive", &vec![0x007F_80FFu32; w + pad]),
                ("all_opaque", &vec![0xFF33_6699u32; w + pad]),
            ] {
                let mut exp = base_dst.clone();
                baseline::blend_argb_premul_over_row_scalar(
                    &mut exp[off..off + w],
                    &src[off..off + w],
                );
                let mut got_sc = base_dst.clone();
                blend_argb_premul_over_row_scalar(&mut got_sc[off..off + w], &src[off..off + w]);
                let mut got_fast = base_dst.clone();
                blend_argb_premul_over_row(&mut got_fast[off..off + w], &src[off..off + w]);
                assert_eq!(got_sc, exp, "premul_scalar({tag}) w={w} off={off}");
                assert_eq!(got_fast, exp, "premul({tag}) w={w} off={off}");
            }

            // 4. blend_solid_alpha_row across alpha spectrum
            for &alpha in &[0u8, 1, 63, 127, 128, 192, 254, 255] {
                let mut exp = base_dst.clone();
                baseline::blend_solid_alpha_row_scalar(&mut exp[off..off + w], 0xFF3A_7BD5, alpha);
                let mut got_sc = base_dst.clone();
                blend_solid_alpha_row_scalar(&mut got_sc[off..off + w], 0xFF3A_7BD5, alpha);
                let mut got_fast = base_dst.clone();
                blend_solid_alpha_row(&mut got_fast[off..off + w], 0xFF3A_7BD5, alpha);
                assert_eq!(got_sc, exp, "solid_alpha_scalar w={w} off={off} a={alpha}");
                assert_eq!(got_fast, exp, "solid_alpha w={w} off={off} a={alpha}");
            }

            // 5. blit_glyph_mask_row (realistic + all-0 + all-255)
            for (tag, m) in [
                ("realistic", &mask),
                ("all_0", &vec![0u8; w + pad]),
                ("all_255", &vec![255u8; w + pad]),
            ] {
                let mut exp = base_dst.clone();
                baseline::blit_glyph_mask_row_scalar(
                    &mut exp[off..off + w],
                    &m[off..off + w],
                    0x00F5_E0DC,
                );
                let mut got_sc = base_dst.clone();
                blit_glyph_mask_row_scalar(
                    &mut got_sc[off..off + w],
                    &m[off..off + w],
                    0x00F5_E0DC,
                );
                let mut got_fast = base_dst.clone();
                blit_glyph_mask_row(&mut got_fast[off..off + w], &m[off..off + w], 0x00F5_E0DC);
                assert_eq!(got_sc, exp, "glyph_mask_scalar({tag}) w={w} off={off}");
                assert_eq!(got_fast, exp, "glyph_mask({tag}) w={w} off={off}");
            }
        }
    }
}

#[test]
fn parity_pixel_swar_extremes() {
    let vals = [0u32, 1, 2, 127, 128, 254, 255];
    for &a in &vals {
        for &sc in &vals {
            for &dc in &vals {
                let src = (a << 24) | (sc << 16) | ((255 - sc) << 8) | ((sc ^ dc) & 0xFF);
                let dst = ((255 - a) << 24) | (dc << 16) | ((255 - dc) << 8) | sc;
                assert_eq!(
                    blend_argb_over_pixel(dst, src),
                    baseline::blend_argb_over_pixel(dst, src),
                    "over_pixel mismatch a={a} sc={sc} dc={dc}"
                );
                assert_eq!(
                    blend_argb_premul_over_pixel(dst, src),
                    baseline::blend_argb_premul_over_pixel(dst, src),
                    "premul_pixel mismatch a={a} sc={sc} dc={dc}"
                );
            }
        }
    }
}

#[test]
fn parity_box_blur_1d_and_2d_odd_strides_and_radii() {
    // 1D blur across all widths and radii including > 127 (exercises both u16 and s32 paths).
    for &r in &[0usize, 1, 2, 3, 7, 8, 12, 16, 32, 127, 130] {
        for &w in &[0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 280] {
            let src = gen_pixels(w + 5, 7000 + w as u64 + r as u64);
            let mut exp = vec![0x55AA_55AAu32; w + 5];
            baseline::box_blur_row_u32_scalar(&src[1..1 + w], &mut exp[2..2 + w], r);

            let mut got_sc = vec![0x55AA_55AAu32; w + 5];
            box_blur_row_u32_scalar(&src[1..1 + w], &mut got_sc[2..2 + w], r);
            assert_eq!(got_sc, exp, "box_blur_row_scalar mismatch w={w} r={r}");

            let mut got = vec![0x55AA_55AAu32; w + 5];
            box_blur_row_u32(&src[1..1 + w], &mut got[2..2 + w], r);
            assert_eq!(got, exp, "box_blur_row mismatch w={w} r={r}");
        }
    }

    // 2D blur with odd strides, fused planar ring (`r <= 127 && h >= 2*r + 4`) AND non-fused fallback.
    let cases: &[(usize, usize, usize, usize)] = &[
        (0, 10, 10, 3),
        (10, 0, 10, 3),
        (1, 1, 1, 1),
        (1, 20, 4, 3),
        (7, 15, 10, 3),   // fused planar ring, narrow odd width & odd stride
        (16, 20, 19, 4),  // fused planar ring, exact 16-px width, odd stride
        (17, 25, 24, 5),  // fused planar ring, 16+1 width, odd stride
        (33, 30, 37, 8),  // fused planar ring, 32+1 width, odd stride
        (65, 40, 71, 12), // fused planar ring, 64+1 width, odd stride
        (65, 10, 71, 12), // non-fused 2-pass fallback (h < 2*r + 4), odd stride
        (35, 18, 41, 128), // non-fused 2-pass fallback (r > 127), odd stride
    ];
    for &(w, h, stride, r) in cases {
        let len = if h == 0 { 0 } else { (h - 1) * stride + w + 7 };
        let initial = gen_pixels(len, 9000 + (w * 31 + h * 17 + r) as u64);
        let mut exp = initial.clone();
        let mut got = initial.clone();
        let mut scratch_exp = vec![0xDEAD_BEEFu32; w * h + 13];
        let mut scratch_got = vec![0xDEAD_BEEFu32; w * h + 13];

        baseline::box_blur_2d_u32_scalar(&mut exp, w, h, stride, r, &mut scratch_exp);
        box_blur_2d_u32(&mut got, w, h, stride, r, &mut scratch_got);
        assert_eq!(got, exp, "box_blur_2d mismatch w={w} h={h} stride={stride} r={r}");
    }

    // Regression: large radius (> MAX_SIMD_BLUR_RADIUS) where `blur_inv_q24(win)` ceiling
    // produces `(255 * win * inv) >> 24 == 256` must clamp to 255 without channel overflow.
    {
        let r = 33_156usize;
        let n = 66_315usize;
        let src = vec![0xFFFF_FFFFu32; n];
        let mut dst_sc = vec![0u32; n];
        let mut dst_pub = vec![0u32; n];
        box_blur_row_u32_scalar(&src, &mut dst_sc, r);
        box_blur_row_u32(&src, &mut dst_pub, r);
        assert!(dst_sc.iter().all(|&p| p == 0xFFFF_FFFF), "scalar large-radius channel overflow");
        assert!(dst_pub.iter().all(|&p| p == 0xFFFF_FFFF), "dispatch large-radius channel overflow");
    }

    // Overflow / bounds hardening: must cleanly no-op instead of panicking or OOB.
    let mut small = vec![0x1122_3344u32; 16];
    let mut scratch = vec![0u32; 16];
    box_blur_2d_u32(&mut small, 4, 4, usize::MAX, 2, &mut scratch);
    box_blur_2d_u32(&mut small, usize::MAX, 4, usize::MAX, 2, &mut scratch);
    box_blur_2d_u32(&mut small, 4, 4, 4, 2, &mut scratch[..15]);
    assert!(small.iter().all(|&p| p == 0x1122_3344));
}

#[test]
fn parity_window_buffer_clipped_rects() {
    let w = 67u32;
    let h = 43u32;
    let stride = 73u32; // odd stride > width
    let initial = gen_pixels((h * stride) as usize, 12345);
    let src = gen_desktop_compositor_pixels(40 * 30, 54321);
    let mask = gen_glyph_mask_realistic(35 * 25, 67890);

    let mut buf_a = initial.clone();
    let mut buf_b = initial.clone();

    unsafe {
        let mut wb = WindowBuffer::new(buf_a.as_mut_ptr() as u64, w, h, stride);
        // Clipping on right/bottom edges, negative i32 blit origins, out-of-bounds, and interior
        wb.draw_rect(Rect { x: 3, y: 2, width: 20, height: 12 }, 0xFF22_4466);
        wb.fill_rect_alpha(Rect { x: 50, y: 30, width: 30, height: 25 }, 0xFFAA_BBCC, 140);
        wb.blit_argb_over(-7, 10, &src, 40, 30, 40);
        wb.blit_glyph_alpha8(40, -4, &mask, 35, 25, 35, 0x00EE_FF11);
        wb.draw_rect(Rect { x: 200, y: 200, width: 10, height: 10 }, 0xFFFF_FFFF);
        let mut scratch = vec![0u32; (w * h) as usize];
        wb.box_blur_rect(Rect { x: 4, y: 5, width: 41, height: 35 }, 4, &mut scratch);
    }

    // Reference computation using baseline scalar helpers
    for row in 2..14usize {
        baseline::fill_u32_scalar(&mut buf_b[row * stride as usize + 3..row * stride as usize + 23], 0xFF22_4466);
    }
    for row in 30..43usize {
        baseline::blend_solid_alpha_row_scalar(
            &mut buf_b[row * stride as usize + 50..row * stride as usize + 67],
            0xFFAA_BBCC,
            140,
        );
    }
    for r in 0..30usize {
        let dy = 10 + r;
        if dy < h as usize {
            baseline::blend_argb_over_row_scalar(
                &mut buf_b[dy * stride as usize..dy * stride as usize + 33],
                &src[r * 40 + 7..r * 40 + 40],
            );
        }
    }
    for r in 0..21usize {
        let dy = r;
        baseline::blit_glyph_mask_row_scalar(
            &mut buf_b[dy * stride as usize + 40..dy * stride as usize + 67],
            &mask[(r + 4) * 35..(r + 4) * 35 + 27],
            0x00EE_FF11,
        );
    }
    let mut ref_scratch = vec![0u32; 41 * 35];
    baseline::box_blur_2d_u32_scalar(
        &mut buf_b[5 * stride as usize + 4..],
        41,
        35,
        stride as usize,
        4,
        &mut ref_scratch,
    );

    assert_eq!(buf_a, buf_b, "WindowBuffer clipped operations diverged from baseline");
}

// ── Paired release microbenchmarks (median of trials, zero brittle asserts) ──

fn median_us(trials: usize, iters_per_trial: usize, mut f: impl FnMut()) -> f64 {
    f(); // warmup
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        for _ in 0..iters_per_trial {
            f();
        }
        samples.push(t0.elapsed().as_secs_f64() * 1e6 / iters_per_trial as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

#[test]
fn paired_benchmark_simd_blit_1080p() {
    let is_debug = cfg!(debug_assertions);
    let (w, h, trials, iters) = if is_debug {
        (64usize, 32usize, 1usize, 1usize)
    } else {
        (1920usize, 1080usize, 9usize, 8usize)
    };
    let pixels = w * h;
    let bytes = (pixels * 4) as f64;

    let base_dst = gen_pixels(pixels, 101);
    let src_rand = gen_pixels(pixels, 102);
    let src_comp = gen_desktop_compositor_pixels(pixels, 103);
    let src_premul_rand = gen_premul_pixels(pixels, 104);
    let src_premul_comp = gen_desktop_premul_pixels(pixels, 105);
    let mask_real = gen_glyph_mask_realistic(pixels, 106);

    let mut dst_base = base_dst.clone();
    let mut dst_opt = base_dst.clone();
    let mut blur_base = vec![0u32; pixels];
    let mut blur_opt = vec![0u32; pixels];
    let mut scratch_base = vec![0u32; pixels];
    let mut scratch_opt = vec![0u32; pixels];

    let report = |name: &str, base_us: f64, opt_us: f64| {
        if !is_debug {
            let speedup = base_us / opt_us.max(1e-9);
            let opt_gbs = (bytes / (1024.0 * 1024.0 * 1024.0)) / (opt_us * 1e-6);
            eprintln!(
                "[simd_blit_perf {:?} {}x{}] {:<34} base={:>8.1}us  opt={:>8.1}us  {:>5.2}x  ({:>5.1} GB/s)",
                simd_level(),
                w,
                h,
                name,
                base_us,
                opt_us,
                speedup,
                opt_gbs
            );
        }
    };

    // 1. fill_u32
    let base_us = median_us(trials, iters, || {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe { baseline::orig_neon::fill_u32(black_box(&mut dst_base), 0xFF1E_1E2E) };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        baseline::fill_u32_scalar(black_box(&mut dst_base), 0xFF1E_1E2E);
    });
    let opt_us = median_us(trials, iters, || {
        fill_u32_fast(black_box(&mut dst_opt), 0xFF1E_1E2E);
    });
    assert_eq!(dst_opt, dst_base);
    report("fill_u32_fast", base_us, opt_us);

    // 2. blend_argb_over (random semi-transparent)
    dst_base.copy_from_slice(&base_dst);
    dst_opt.copy_from_slice(&base_dst);
    let base_us = median_us(trials, iters, || {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe { baseline::orig_neon::blend_argb_over_row(black_box(&mut dst_base), black_box(&src_rand)) };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        baseline::blend_argb_over_row_scalar(black_box(&mut dst_base), black_box(&src_rand));
    });
    let opt_us = median_us(trials, iters, || {
        blend_argb_over_row(black_box(&mut dst_opt), black_box(&src_rand));
    });
    assert_eq!(dst_opt, dst_base);
    report("blend_argb_over (random alpha)", base_us, opt_us);

    // 3. blend_argb_over (desktop compositor mixed opaque/transparent/AA spans)
    dst_base.copy_from_slice(&base_dst);
    dst_opt.copy_from_slice(&base_dst);
    let base_us = median_us(trials, iters, || {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe { baseline::orig_neon::blend_argb_over_row(black_box(&mut dst_base), black_box(&src_comp)) };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        baseline::blend_argb_over_row_scalar(black_box(&mut dst_base), black_box(&src_comp));
    });
    let opt_us = median_us(trials, iters, || {
        blend_argb_over_row(black_box(&mut dst_opt), black_box(&src_comp));
    });
    assert_eq!(dst_opt, dst_base);
    report("blend_argb_over (desktop spans)", base_us, opt_us);

    // 4. blend_argb_premul_over (random + desktop spans)
    dst_base.copy_from_slice(&base_dst);
    dst_opt.copy_from_slice(&base_dst);
    let base_us = median_us(trials, iters, || {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe { baseline::orig_neon::blend_argb_premul_over_row(black_box(&mut dst_base), black_box(&src_premul_rand)) };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        baseline::blend_argb_premul_over_row_scalar(black_box(&mut dst_base), black_box(&src_premul_rand));
    });
    let opt_us = median_us(trials, iters, || {
        blend_argb_premul_over_row(black_box(&mut dst_opt), black_box(&src_premul_rand));
    });
    assert_eq!(dst_opt, dst_base);
    report("blend_premul_over (random)", base_us, opt_us);

    dst_base.copy_from_slice(&base_dst);
    dst_opt.copy_from_slice(&base_dst);
    let base_us = median_us(trials, iters, || {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe { baseline::orig_neon::blend_argb_premul_over_row(black_box(&mut dst_base), black_box(&src_premul_comp)) };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        baseline::blend_argb_premul_over_row_scalar(black_box(&mut dst_base), black_box(&src_premul_comp));
    });
    let opt_us = median_us(trials, iters, || {
        blend_argb_premul_over_row(black_box(&mut dst_opt), black_box(&src_premul_comp));
    });
    assert_eq!(dst_opt, dst_base);
    report("blend_premul_over (desktop spans)", base_us, opt_us);

    // 5. blend_solid_alpha
    dst_base.copy_from_slice(&base_dst);
    dst_opt.copy_from_slice(&base_dst);
    let base_us = median_us(trials, iters, || {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe { baseline::orig_neon::blend_solid_alpha_row(black_box(&mut dst_base), 0xFF3A_7BD5, 160) };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        baseline::blend_solid_alpha_row_scalar(black_box(&mut dst_base), 0xFF3A_7BD5, 160);
    });
    let opt_us = median_us(trials, iters, || {
        blend_solid_alpha_row(black_box(&mut dst_opt), 0xFF3A_7BD5, 160);
    });
    assert_eq!(dst_opt, dst_base);
    report("blend_solid_alpha (a=160)", base_us, opt_us);

    // 6. blit_glyph_mask (realistic text coverage)
    dst_base.copy_from_slice(&base_dst);
    dst_opt.copy_from_slice(&base_dst);
    let base_us = median_us(trials, iters, || {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe { baseline::orig_neon::blit_glyph_mask_row(black_box(&mut dst_base), black_box(&mask_real), 0x00F5_E0DC) };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        baseline::blit_glyph_mask_row_scalar(black_box(&mut dst_base), black_box(&mask_real), 0x00F5_E0DC);
    });
    let opt_us = median_us(trials, iters, || {
        blit_glyph_mask_row(black_box(&mut dst_opt), black_box(&mask_real), 0x00F5_E0DC);
    });
    assert_eq!(dst_opt, dst_base);
    report("blit_glyph_mask (realistic text)", base_us, opt_us);

    // 7. box_blur_row (r=12)
    let base_us = median_us(trials, iters, || {
        for y in 0..h {
            let o = y * w;
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            unsafe {
                baseline::orig_neon::box_blur_row_u32(
                    black_box(&src_rand[o..o + w]),
                    black_box(&mut blur_base[o..o + w]),
                    12,
                );
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            baseline::box_blur_row_u32_scalar(
                black_box(&src_rand[o..o + w]),
                black_box(&mut blur_base[o..o + w]),
                12,
            );
        }
    });
    let opt_us = median_us(trials, iters, || {
        for y in 0..h {
            let o = y * w;
            box_blur_row_u32(
                black_box(&src_rand[o..o + w]),
                black_box(&mut blur_opt[o..o + w]),
                12,
            );
        }
    });
    assert_eq!(blur_opt, blur_base);
    report("box_blur_row (r=12)", base_us, opt_us);

    // 8. box_blur_2d_u32 (r=12 fused planar ring vs interleaved ring)
    dst_base.copy_from_slice(&src_rand);
    dst_opt.copy_from_slice(&src_rand);
    let base_us = median_us(trials, iters, || {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            baseline::orig_neon::box_blur_2d_fused_interleaved(
                black_box(&mut dst_base),
                w,
                h,
                w,
                12,
                black_box(&mut scratch_base),
            );
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        baseline::box_blur_2d_u32_scalar(
            black_box(&mut dst_base),
            w,
            h,
            w,
            12,
            black_box(&mut scratch_base),
        );
    });
    let opt_us = median_us(trials, iters, || {
        box_blur_2d_u32(
            black_box(&mut dst_opt),
            w,
            h,
            w,
            12,
            black_box(&mut scratch_opt),
        );
    });
    assert_eq!(dst_opt, dst_base);
    report("box_blur_2d_u32 (r=12)", base_us, opt_us);

    // 9. Scalar box_blur_row (unclamped interior vs original clamped scalar)
    let base_us = median_us(trials, iters, || {
        for y in 0..h {
            let o = y * w;
            baseline::box_blur_row_u32_scalar(
                black_box(&src_rand[o..o + w]),
                black_box(&mut blur_base[o..o + w]),
                12,
            );
        }
    });
    let opt_us = median_us(trials, iters, || {
        for y in 0..h {
            let o = y * w;
            box_blur_row_u32_scalar(
                black_box(&src_rand[o..o + w]),
                black_box(&mut blur_opt[o..o + w]),
                12,
            );
        }
    });
    assert_eq!(blur_opt, blur_base);
    report("scalar box_blur_row (r=12)", base_us, opt_us);
}
