// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive 0-LSB bit-exact parity tests and `--release` microbenchmarks for
//! `servers/sexdisplay/src/{liquid_glass,glass_compositor_pass,subpixel_text,hdr_gamut}.rs`.
//!
//! Compiles and runs directly with:
//! `rustc --edition=2021 --test -O -D warnings -D dangerous_implicit_autorefs tests/sexdisplay_glass_subpixel_parity.rs`

extern crate alloc;

#[path = "../servers/sexdisplay/src/damage_regions.rs"]
pub mod damage_regions;
#[path = "../servers/sexdisplay/src/glass_compositor_pass.rs"]
pub mod glass_compositor_pass;
#[path = "../servers/sexdisplay/src/hdr_gamut.rs"]
pub mod hdr_gamut;
#[path = "../servers/sexdisplay/src/liquid_glass.rs"]
pub mod liquid_glass;
#[path = "../servers/sexdisplay/src/subpixel_text.rs"]
pub mod subpixel_text;
#[path = "../servers/sexdisplay/src/wallpaper_accent.rs"]
pub mod wallpaper_accent;

#[cfg(test)]
mod parity_and_bench {
    use std::hint::black_box;
    use std::time::Instant;

    use crate::damage_regions::DamageRect;
    use crate::glass_compositor_pass::{
        GlassCompositorPass, GlassQualityMode, GlassWindowSpec,
    };
    use crate::hdr_gamut::{self, HdrTransfer, ToneMapConfig, ToneMapLut10, ToneMapLut12};
    use crate::liquid_glass::{
        self, DropShadowConfig, GlassPanelRect, LiquidGlassConfig, LiquidGlassScratch,
        MAX_KAWASE_PASSES, MIN_KAWASE_PASSES, SDF_Q8_HALF, SDF_Q8_ONE,
    };
    use crate::subpixel_text::{self, Rgba32, SubpixelOrder};
    use crate::wallpaper_accent::ThemeMode;

    // -----------------------------------------------------------------------
    // Deterministic PRNG for test fixtures (SplitMix64)
    // -----------------------------------------------------------------------

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }

        fn make_fb(&mut self, len: usize) -> Vec<u32> {
            (0..len).map(|_| self.next_u32()).collect()
        }
    }

    // -----------------------------------------------------------------------
    // Verbatim Reference Implementations (Pre-Optimization Baseline)
    // -----------------------------------------------------------------------

    const REF_SRGB_TO_LINEAR_Q16: [u32; 256] = [
            0,    20,    40,    60,    80,    99,   119,   139,   159,   179,   199,   219,   241,   264,   288,   313,
          340,   367,   396,   427,   458,   491,   526,   562,   599,   637,   677,   718,   761,   805,   851,   898,
          947,   997,  1048,  1101,  1156,  1212,  1270,  1330,  1391,  1453,  1517,  1583,  1651,  1720,  1791,  1863,
         1937,  2013,  2090,  2170,  2250,  2333,  2418,  2504,  2592,  2681,  2773,  2866,  2961,  3058,  3157,  3258,
         3360,  3464,  3570,  3678,  3788,  3900,  4014,  4129,  4247,  4366,  4488,  4611,  4736,  4864,  4993,  5124,
         5257,  5392,  5530,  5669,  5810,  5953,  6099,  6246,  6395,  6547,  6701,  6856,  7014,  7174,  7336,  7500,
         7666,  7834,  8004,  8177,  8352,  8529,  8708,  8889,  9072,  9258,  9446,  9636,  9828, 10022, 10219, 10418,
        10619, 10822, 11028, 11236, 11446, 11658, 11873, 12090, 12309, 12531, 12754, 12981, 13209, 13440, 13673, 13909,
        14147, 14387, 14629, 14874, 15122, 15372, 15624, 15878, 16135, 16394, 16656, 16920, 17187, 17456, 17727, 18001,
        18278, 18556, 18838, 19121, 19408, 19696, 19988, 20281, 20578, 20876, 21178, 21481, 21788, 22096, 22408, 22722,
        23038, 23357, 23679, 24003, 24329, 24659, 24991, 25325, 25662, 26002, 26344, 26689, 27036, 27387, 27739, 28095,
        28453, 28813, 29177, 29543, 29911, 30283, 30657, 31033, 31413, 31795, 32180, 32567, 32957, 33350, 33746, 34144,
        34545, 34949, 35355, 35765, 36177, 36591, 37009, 37429, 37852, 38278, 38707, 39138, 39572, 40009, 40449, 40892,
        41337, 41786, 42237, 42691, 43147, 43607, 44069, 44534, 45003, 45474, 45947, 46424, 46904, 47386, 47871, 48360,
        48851, 49345, 49842, 50342, 50844, 51350, 51859, 52370, 52884, 53402, 53922, 54445, 54972, 55501, 56033, 56568,
        57106, 57647, 58191, 58738, 59288, 59841, 60397, 60956, 61518, 62083, 62651, 63222, 63796, 64373, 64953, 65536,
    ];

    fn ref_linear_to_srgb_u8(linear_q16: u32) -> u8 {
        if linear_q16 == 0 {
            return 0;
        }
        if linear_q16 >= (1 << 16) {
            return 255;
        }
        let mut lo: usize = 0;
        let mut hi: usize = 255;
        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            if REF_SRGB_TO_LINEAR_Q16[mid] <= linear_q16 {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        if lo < 255 {
            let d_lo = linear_q16 - REF_SRGB_TO_LINEAR_Q16[lo];
            let d_hi = REF_SRGB_TO_LINEAR_Q16[lo + 1] - linear_q16;
            if d_hi < d_lo {
                lo += 1;
            }
        }
        lo as u8
    }

    fn ref_blend_channel_gamma_aware(dst_srgb: u8, fg_srgb: u8, cov: u8) -> u8 {
        if cov == 0 {
            return dst_srgb;
        }
        if cov == 255 {
            return fg_srgb;
        }
        let dst_lin = REF_SRGB_TO_LINEAR_Q16[dst_srgb as usize] as i64;
        let fg_lin = REF_SRGB_TO_LINEAR_Q16[fg_srgb as usize] as i64;
        let delta = fg_lin - dst_lin;
        let blended = if delta >= 0 {
            dst_lin + (delta * (cov as i64) + 127) / 255
        } else {
            dst_lin - ((-delta) * (cov as i64) + 127) / 255
        };
        ref_linear_to_srgb_u8(blended.clamp(0, 65_536) as u32)
    }

    fn ref_blend_pixel_subpixel(
        dst: Rgba32,
        fg: Rgba32,
        sub_cov: [u8; 3],
        order: SubpixelOrder,
    ) -> Rgba32 {
        if (sub_cov[0] | sub_cov[1] | sub_cov[2]) == 0 || fg.a() == 0 {
            return dst;
        }
        let (raw_r, raw_g, raw_b) = match order {
            SubpixelOrder::Rgb => (sub_cov[0], sub_cov[1], sub_cov[2]),
            SubpixelOrder::Bgr => (sub_cov[2], sub_cov[1], sub_cov[0]),
        };
        let alpha = fg.a() as u32;
        let (cov_r, cov_g, cov_b) = if alpha == 255 {
            (raw_r, raw_g, raw_b)
        } else {
            (
                ((raw_r as u32 * alpha + 127) / 255) as u8,
                ((raw_g as u32 * alpha + 127) / 255) as u8,
                ((raw_b as u32 * alpha + 127) / 255) as u8,
            )
        };
        Rgba32::from_rgba(
            ref_blend_channel_gamma_aware(dst.r(), fg.r(), cov_r),
            ref_blend_channel_gamma_aware(dst.g(), fg.g(), cov_g),
            ref_blend_channel_gamma_aware(dst.b(), fg.b(), cov_b),
            dst.a(),
        )
    }

    fn ref_blend_subpixel_scanline_u32(
        dst: &mut [u32],
        subpixel_coverage_3x: &[u8],
        fg: Rgba32,
        order: SubpixelOrder,
    ) -> usize {
        if fg.a() == 0 {
            return 0;
        }
        let pixel_count = dst.len().min(subpixel_coverage_3x.len() / 3);
        let mut x = 0;
        while x < pixel_count {
            let base = x * 3;
            let c0 = subpixel_text::fir_5tap_sample(subpixel_coverage_3x, base);
            let c1 = subpixel_text::fir_5tap_sample(subpixel_coverage_3x, base + 1);
            let c2 = subpixel_text::fir_5tap_sample(subpixel_coverage_3x, base + 2);
            if (c0 | c1 | c2) != 0 {
                dst[x] = ref_blend_pixel_subpixel(Rgba32(dst[x]), fg, [c0, c1, c2], order).as_u32();
            }
            x += 1;
        }
        pixel_count
    }

    fn ref_apply_p3_to_srgb_span(pixels: &mut [u32]) {
        for px in pixels.iter_mut() {
            let p = *px;
            let alpha = p & 0xFF00_0000;
            let r = ((p >> 16) & 0xFF) as u8;
            let g = ((p >> 8) & 0xFF) as u8;
            let b = (p & 0xFF) as u8;
            let (lr, lg, lb) = hdr_gamut::p3_linear_to_srgb_linear(
                REF_SRGB_TO_LINEAR_Q16[r as usize],
                REF_SRGB_TO_LINEAR_Q16[g as usize],
                REF_SRGB_TO_LINEAR_Q16[b as usize],
            );
            let or = ref_linear_to_srgb_u8(lr);
            let og = ref_linear_to_srgb_u8(lg);
            let ob = ref_linear_to_srgb_u8(lb);
            *px = alpha | ((or as u32) << 16) | ((og as u32) << 8) | (ob as u32);
        }
    }

    fn ref_sample_clamped(buf: &[u32], w: usize, h: usize, x: isize, y: isize) -> u32 {
        let cx = x.clamp(0, (w - 1) as isize) as usize;
        let cy = y.clamp(0, (h - 1) as isize) as usize;
        buf[cy * w + cx]
    }

    fn ref_blend_rgb_over(bg_argb: u32, fg_rgb: u32, alpha: u8) -> u32 {
        if alpha == 0 {
            return bg_argb;
        }
        if alpha == 255 {
            return 0xFF00_0000 | (fg_rgb & 0x00FF_FFFF);
        }
        let a = alpha as u32;
        let inv = 255 - a;
        let br = (bg_argb >> 16) & 0xFF;
        let bg = (bg_argb >> 8) & 0xFF;
        let bb = bg_argb & 0xFF;
        let fr = (fg_rgb >> 16) & 0xFF;
        let fg = (fg_rgb >> 8) & 0xFF;
        let fb = fg_rgb & 0xFF;

        let r = (br * inv + fr * a + 127) / 255;
        let g = (bg * inv + fg * a + 127) / 255;
        let b = (bb * inv + fb * a + 127) / 255;
        let ba = (bg_argb >> 24) & 0xFF;
        let out_a = ba + ((255 - ba) * a + 127) / 255;
        (out_a << 24) | (r << 16) | (g << 8) | b
    }

    fn ref_deterministic_grain_delta(x: u32, y: u32, seed: u32, strength: u8) -> i32 {
        if strength == 0 {
            return 0;
        }
        let mut h = x
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add(y.wrapping_mul(0x85EB_CA77))
            .wrapping_add(seed.wrapping_mul(0xC2B2_AE3D));
        h ^= h >> 16;
        h = h.wrapping_mul(0x7FEB_352D);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846C_A68B);
        h ^= h >> 16;
        let n1 = (h & 0xFF) as i32;
        let n2 = ((h >> 8) & 0xFF) as i32;
        let tri = n1 - n2;
        (tri * (strength as i32)) / 255
    }

    fn ref_apply_grain_to_argb(argb: u32, delta: i32) -> u32 {
        if delta == 0 {
            return argb;
        }
        let a = argb & 0xFF00_0000;
        let r = (((argb >> 16) & 0xFF) as i32 + delta).clamp(0, 255) as u32;
        let g = (((argb >> 8) & 0xFF) as i32 + delta).clamp(0, 255) as u32;
        let b = ((argb & 0xFF) as i32 + delta).clamp(0, 255) as u32;
        a | (r << 16) | (g << 8) | b
    }

    fn ref_dual_kawase_downsample(
        src: &[u32],
        src_w: usize,
        src_h: usize,
        dst: &mut [u32],
        dst_w: usize,
        dst_h: usize,
        offset: usize,
    ) {
        if src_w == 0
            || src_h == 0
            || dst_w == 0
            || dst_h == 0
            || src.len() < src_w.saturating_mul(src_h)
            || dst.len() < dst_w.saturating_mul(dst_h)
        {
            return;
        }
        let off = offset.max(1) as isize;
        for dy in 0..dst_h {
            let sy = ((dy * src_h + (src_h / 2)) / dst_h).min(src_h - 1) as isize;
            let row_out = dy * dst_w;
            for dx in 0..dst_w {
                let sx = ((dx * src_w + (src_w / 2)) / dst_w).min(src_w - 1) as isize;
                let c = ref_sample_clamped(src, src_w, src_h, sx, sy);
                let tl = ref_sample_clamped(src, src_w, src_h, sx - off, sy - off);
                let tr = ref_sample_clamped(src, src_w, src_h, sx + off, sy - off);
                let bl = ref_sample_clamped(src, src_w, src_h, sx - off, sy + off);
                let br = ref_sample_clamped(src, src_w, src_h, sx + off, sy + off);

                let a = (4 * ((c >> 24) & 0xFF)
                    + ((tl >> 24) & 0xFF)
                    + ((tr >> 24) & 0xFF)
                    + ((bl >> 24) & 0xFF)
                    + ((br >> 24) & 0xFF)
                    + 4)
                    >> 3;
                let r = (4 * ((c >> 16) & 0xFF)
                    + ((tl >> 16) & 0xFF)
                    + ((tr >> 16) & 0xFF)
                    + ((bl >> 16) & 0xFF)
                    + ((br >> 16) & 0xFF)
                    + 4)
                    >> 3;
                let g = (4 * ((c >> 8) & 0xFF)
                    + ((tl >> 8) & 0xFF)
                    + ((tr >> 8) & 0xFF)
                    + ((bl >> 8) & 0xFF)
                    + ((br >> 8) & 0xFF)
                    + 4)
                    >> 3;
                let b = (4 * (c & 0xFF)
                    + (tl & 0xFF)
                    + (tr & 0xFF)
                    + (bl & 0xFF)
                    + (br & 0xFF)
                    + 4)
                    >> 3;
                dst[row_out + dx] = (a << 24) | (r << 16) | (g << 8) | b;
            }
        }
    }

    fn ref_dual_kawase_upsample(
        src: &[u32],
        src_w: usize,
        src_h: usize,
        dst: &mut [u32],
        dst_w: usize,
        dst_h: usize,
        offset: usize,
    ) {
        if src_w == 0
            || src_h == 0
            || dst_w == 0
            || dst_h == 0
            || src.len() < src_w.saturating_mul(src_h)
            || dst.len() < dst_w.saturating_mul(dst_h)
        {
            return;
        }
        let off = offset.max(1) as isize;
        let off2 = off * 2;
        for dy in 0..dst_h {
            let sy = ((dy * src_h) / dst_h).min(src_h - 1) as isize;
            let row_out = dy * dst_w;
            for dx in 0..dst_w {
                let sx = ((dx * src_w) / dst_w).min(src_w - 1) as isize;
                let l = ref_sample_clamped(src, src_w, src_h, sx - off2, sy);
                let r_tap = ref_sample_clamped(src, src_w, src_h, sx + off2, sy);
                let t = ref_sample_clamped(src, src_w, src_h, sx, sy - off2);
                let b_tap = ref_sample_clamped(src, src_w, src_h, sx, sy + off2);
                let tl = ref_sample_clamped(src, src_w, src_h, sx - off, sy - off);
                let tr = ref_sample_clamped(src, src_w, src_h, sx + off, sy - off);
                let bl = ref_sample_clamped(src, src_w, src_h, sx - off, sy + off);
                let br = ref_sample_clamped(src, src_w, src_h, sx + off, sy + off);

                let a = (((l >> 24) & 0xFF)
                    + ((r_tap >> 24) & 0xFF)
                    + ((t >> 24) & 0xFF)
                    + ((b_tap >> 24) & 0xFF)
                    + 2 * (((tl >> 24) & 0xFF)
                        + ((tr >> 24) & 0xFF)
                        + ((bl >> 24) & 0xFF)
                        + ((br >> 24) & 0xFF))
                    + 6)
                    / 12;
                let r = (((l >> 16) & 0xFF)
                    + ((r_tap >> 16) & 0xFF)
                    + ((t >> 16) & 0xFF)
                    + ((b_tap >> 16) & 0xFF)
                    + 2 * (((tl >> 16) & 0xFF)
                        + ((tr >> 16) & 0xFF)
                        + ((bl >> 16) & 0xFF)
                        + ((br >> 16) & 0xFF))
                    + 6)
                    / 12;
                let g = (((l >> 8) & 0xFF)
                    + ((r_tap >> 8) & 0xFF)
                    + ((t >> 8) & 0xFF)
                    + ((b_tap >> 8) & 0xFF)
                    + 2 * (((tl >> 8) & 0xFF)
                        + ((tr >> 8) & 0xFF)
                        + ((bl >> 8) & 0xFF)
                        + ((br >> 8) & 0xFF))
                    + 6)
                    / 12;
                let b = ((l & 0xFF)
                    + (r_tap & 0xFF)
                    + (t & 0xFF)
                    + (b_tap & 0xFF)
                    + 2 * ((tl & 0xFF) + (tr & 0xFF) + (bl & 0xFF) + (br & 0xFF))
                    + 6)
                    / 12;
                dst[row_out + dx] = (a << 24) | (r << 16) | (g << 8) | b;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_apply_liquid_glass_panel_clipped(
        fb: &mut [u32],
        fb_w: usize,
        fb_h: usize,
        fb_stride: usize,
        panel: GlassPanelRect,
        config: &LiquidGlassConfig,
        clip_x0: usize,
        clip_y0: usize,
        clip_x1: usize,
        clip_y1: usize,
    ) -> usize {
        if fb_w == 0 || fb_h == 0 || fb_stride < fb_w || fb.len() < fb_h.saturating_mul(fb_stride) {
            return 0;
        }
        let (px0, py0, pw, ph) = match panel.clip_to(fb_w, fb_h) {
            Some(r) => r,
            None => return 0,
        };
        let cx0 = px0.max(clip_x0);
        let cy0 = py0.max(clip_y0);
        let cx1 = (px0 + pw).min(clip_x1);
        let cy1 = (py0 + ph).min(clip_y1);
        if cx1 <= cx0 || cy1 <= cy0 {
            return 0;
        }
        let passes = config.passes.clamp(MIN_KAWASE_PASSES, MAX_KAWASE_PASSES) as usize;
        let offset = config.offset.clamp(1, 4) as usize;

        let halo = ((1usize << passes) * offset).min(32);
        let hx0 = cx0.saturating_sub(halo);
        let hy0 = cy0.saturating_sub(halo);
        let hx1 = (cx1 + halo).min(fb_w);
        let hy1 = (cy1 + halo).min(fb_h);
        let hw = hx1 - hx0;
        let hh = hy1 - hy0;

        let mut dims: [(usize, usize); (MAX_KAWASE_PASSES as usize) + 1] = [(0, 0); 5];
        dims[0] = (hw, hh);
        for lvl in 1..=passes {
            let (prev_w, prev_h) = dims[lvl - 1];
            dims[lvl] = (prev_w.div_ceil(2).max(1), prev_h.div_ceil(2).max(1));
        }

        let mut cur: Vec<u32> = vec![0u32; hw * hh];
        for row in 0..hh {
            let src_start = (hy0 + row) * fb_stride + hx0;
            let dst_start = row * hw;
            cur[dst_start..dst_start + hw].copy_from_slice(&fb[src_start..src_start + hw]);
        }
        for lvl in 0..passes {
            let (sw, sh) = dims[lvl];
            let (dw, dh) = dims[lvl + 1];
            let mut next = vec![0u32; dw * dh];
            ref_dual_kawase_downsample(&cur, sw, sh, &mut next, dw, dh, offset);
            cur = next;
        }
        for lvl in (0..passes).rev() {
            let (sw, sh) = dims[lvl + 1];
            let (dw, dh) = dims[lvl];
            let mut next = vec![0u32; dw * dh];
            ref_dual_kawase_upsample(&cur, sw, sh, &mut next, dw, dh, offset);
            cur = next;
        }

        let tint_alpha = ((config.tint_argb >> 24) & 0xFF) as u8;
        let tint_rgb = config.tint_argb & 0x00FF_FFFF;
        let grain = config.dither_strength.min(12);
        let rim_alpha = config.specular_rim_alpha;
        let use_sdf = config.corner_radius > 0;
        let mut shaded = 0usize;

        for fy in cy0..cy1 {
            let by = fy - hy0;
            let fb_row = fy * fb_stride;
            let blur_row = by * hw;
            for fx in cx0..cx1 {
                let bx = fx - hx0;
                let (cov, is_rim) = if use_sdf {
                    let d_q8 = liquid_glass::sdf_rounded_rect_q8(
                        fx as i32,
                        fy as i32,
                        panel,
                        config.corner_radius,
                    );
                    if d_q8 >= SDF_Q8_HALF {
                        continue;
                    }
                    let cov = if d_q8 <= -SDF_Q8_HALF {
                        255u8
                    } else {
                        (((SDF_Q8_HALF - d_q8) * 255 + 128) / SDF_Q8_ONE) as u8
                    };
                    let rim = rim_alpha > 0 && d_q8 > -SDF_Q8_ONE && d_q8 <= 0;
                    (cov, rim)
                } else {
                    let rim = rim_alpha > 0 && fy as i32 == panel.y;
                    (255u8, rim)
                };
                if cov == 0 {
                    continue;
                }
                let blurred = cur[blur_row + bx];
                let mut glass = ref_blend_rgb_over(blurred | 0xFF00_0000, tint_rgb, tint_alpha);
                if grain > 0 {
                    let delta = ref_deterministic_grain_delta(
                        fx as u32,
                        fy as u32,
                        config.dither_seed,
                        grain,
                    );
                    glass = ref_apply_grain_to_argb(glass, delta);
                }
                if is_rim {
                    glass = ref_blend_rgb_over(glass, 0x00FF_FFFF, rim_alpha);
                }
                let dst_idx = fb_row + fx;
                if cov == 255 {
                    fb[dst_idx] = glass;
                } else {
                    fb[dst_idx] = ref_blend_rgb_over(fb[dst_idx], glass & 0x00FF_FFFF, cov);
                }
                shaded += 1;
            }
        }
        shaded
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_render_fast_tint_panel_clipped(
        fb: &mut [u32],
        fb_w: usize,
        fb_h: usize,
        fb_stride: usize,
        panel: GlassPanelRect,
        config: &LiquidGlassConfig,
        clip_x0: usize,
        clip_y0: usize,
        clip_x1: usize,
        clip_y1: usize,
    ) -> usize {
        let (px0, py0, pw, ph) = match panel.clip_to(fb_w, fb_h) {
            Some(r) => r,
            None => return 0,
        };
        let cx0 = px0.max(clip_x0);
        let cy0 = py0.max(clip_y0);
        let cx1 = (px0 + pw).min(clip_x1);
        let cy1 = (py0 + ph).min(clip_y1);
        if cx1 <= cx0 || cy1 <= cy0 {
            return 0;
        }
        let base_alpha = ((config.tint_argb >> 24) & 0xFF) as u8;
        let tint_alpha = if base_alpha == 0 {
            0u8
        } else {
            base_alpha.saturating_add((255 - base_alpha) >> 2)
        };
        let tint_rgb = config.tint_argb & 0x00FF_FFFF;
        let rim_alpha = config.specular_rim_alpha;
        let use_sdf = config.corner_radius > 0;
        let mut shaded = 0usize;

        for fy in cy0..cy1 {
            let fb_row = fy * fb_stride;
            for fx in cx0..cx1 {
                let (cov, is_rim) = if use_sdf {
                    let d_q8 = liquid_glass::sdf_rounded_rect_q8(
                        fx as i32,
                        fy as i32,
                        panel,
                        config.corner_radius,
                    );
                    if d_q8 >= SDF_Q8_HALF {
                        continue;
                    }
                    let cov = if d_q8 <= -SDF_Q8_HALF {
                        255u8
                    } else {
                        (((SDF_Q8_HALF - d_q8) * 255 + 128) / SDF_Q8_ONE) as u8
                    };
                    let rim = rim_alpha > 0 && d_q8 > -SDF_Q8_ONE && d_q8 <= 0;
                    (cov, rim)
                } else {
                    let rim = rim_alpha > 0 && fy as i32 == panel.y;
                    (255u8, rim)
                };
                if cov == 0 {
                    continue;
                }
                let idx = fb_row + fx;
                let bg = fb[idx];
                let mut out = ref_blend_rgb_over(bg | 0xFF00_0000, tint_rgb, tint_alpha);
                if is_rim {
                    out = ref_blend_rgb_over(out, 0x00FF_FFFF, rim_alpha);
                }
                if cov == 255 {
                    fb[idx] = out;
                } else {
                    fb[idx] = ref_blend_rgb_over(bg, out & 0x00FF_FFFF, cov);
                }
                shaded += 1;
            }
        }
        shaded
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_render_sdf_drop_shadow_clipped(
        fb: &mut [u32],
        fb_w: usize,
        fb_h: usize,
        fb_stride: usize,
        rect: GlassPanelRect,
        shadow: &DropShadowConfig,
        clip_x0: usize,
        clip_y0: usize,
        clip_x1: usize,
        clip_y1: usize,
    ) -> usize {
        if rect.is_empty()
            || shadow.max_alpha == 0
            || fb_w == 0
            || fb_h == 0
            || fb_stride < fb_w
            || fb.len() < fb_h.saturating_mul(fb_stride)
        {
            return 0;
        }
        let shifted = GlassPanelRect::new(
            rect.x.saturating_add(shadow.offset_x),
            rect.y.saturating_add(shadow.offset_y),
            rect.width,
            rect.height,
        );
        let pad = (shadow.spread_px.max(0) as i64) + (shadow.blur_radius as i64) + 2;
        let bx0 = ((shifted.x as i64) - pad).max(0);
        let by0 = ((shifted.y as i64) - pad).max(0);
        let bx1 = ((shifted.x as i64) + (shifted.width as i64) + pad).min(fb_w as i64);
        let by1 = ((shifted.y as i64) + (shifted.height as i64) + pad).min(fb_h as i64);
        if bx1 <= bx0 || by1 <= by0 {
            return 0;
        }
        let cx0 = (bx0 as usize).max(clip_x0);
        let cy0 = (by0 as usize).max(clip_y0);
        let cx1 = (bx1 as usize).min(clip_x1);
        let cy1 = (by1 as usize).min(clip_y1);
        if cx1 <= cx0 || cy1 <= cy0 {
            return 0;
        }

        let spread_q8 = (shadow.spread_px as i64) * (SDF_Q8_ONE as i64);
        let mut shaded = 0usize;
        for fy in cy0..cy1 {
            let fb_row = fy * fb_stride;
            for fx in cx0..cx1 {
                if shadow.clip_interior {
                    let inner_d = liquid_glass::sdf_rounded_rect_q8(
                        fx as i32,
                        fy as i32,
                        rect,
                        shadow.corner_radius,
                    );
                    if inner_d < 0 {
                        continue;
                    }
                }
                let raw_d = liquid_glass::sdf_rounded_rect_q8(
                    fx as i32,
                    fy as i32,
                    shifted,
                    shadow.corner_radius,
                );
                let adj_d =
                    ((raw_d as i64) - spread_q8).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                let alpha = liquid_glass::shadow_alpha_from_sdf_q8(
                    adj_d,
                    shadow.blur_radius,
                    shadow.max_alpha,
                );
                if alpha == 0 {
                    continue;
                }
                let idx = fb_row + fx;
                fb[idx] = ref_blend_rgb_over(fb[idx], shadow.color_rgb, alpha);
                shaded += 1;
            }
        }
        shaded
    }

    // -----------------------------------------------------------------------
    // 1. Exhaustive 0-LSB Scalar / LUT / Reciprocal Parity Proofs
    // -----------------------------------------------------------------------

    #[test]
    fn exhaustive_linear_to_srgb_u8_0lsb_parity() {
        for x in 0u32..=65_536 {
            let expected = ref_linear_to_srgb_u8(x);
            let actual = hdr_gamut::linear_to_srgb_u8(x);
            assert_eq!(
                actual, expected,
                "hdr_gamut::linear_to_srgb_u8 mismatch at {x}: got {actual}, expected {expected}"
            );
        }
        for x in [65_537u32, 70_000, 1_000_000, u32::MAX] {
            assert_eq!(hdr_gamut::linear_to_srgb_u8(x), ref_linear_to_srgb_u8(x));
        }
    }

    #[test]
    fn exhaustive_div255_and_kawase_div12_0lsb_parity() {
        // Kawase upsample / 12 exact reciprocal for every possible channel sum 0..=12*255 + 6.
        for s in 0u32..=3_071 {
            let fast = (s * 5462) >> 16;
            let exact = s / 12;
            assert_eq!(fast, exact, "kawase / 12 mismatch at s={s}");
        }

        // Exact (v + 127) / 255 for all 8x8 products 0..=65_025.
        for v in 0u32..=65_025 {
            let t = v + 128;
            let fast = (t + (t >> 8)) >> 8;
            let exact = (v + 127) / 255;
            assert_eq!(fast, exact, "div255_u16_round mismatch at v={v}");
        }

        // Exact (v + 127) / 255 for all Q16x8 products 0..=16_711_680.
        for v in 0u32..=16_711_680 {
            let fast = (((v as u64) + 127) * 0x0101_0102u64 >> 32) as u32;
            let exact = (v + 127) / 255;
            assert_eq!(fast, exact, "div255_u24_round mismatch at v={v}");
        }

        // Exhaustive blend_rgb_over across all 256*256*256 (bg_c, fg_c, alpha) tuples
        // exercising R, G, B, and A lanes simultaneously.
        for alpha in 0u8..=255 {
            for bg_c in 0u8..=255 {
                let bg = ((bg_c as u32) << 24)
                    | ((bg_c as u32) << 16)
                    | (((255 - bg_c) as u32) << 8)
                    | (bg_c.wrapping_mul(3) as u32);
                for fg_c in 0u8..=255 {
                    let fg = ((fg_c as u32) << 16)
                        | (((255 - fg_c) as u32) << 8)
                        | (fg_c.wrapping_mul(7) as u32);
                    assert_eq!(
                        liquid_glass::blend_rgb_over(bg, fg, alpha),
                        ref_blend_rgb_over(bg, fg, alpha),
                        "blend_rgb_over mismatch for bg={bg:#010x} fg={fg:#010x} a={alpha}"
                    );
                }
            }
        }

        // Exhaustive deterministic_grain_delta parity across 100k coordinates & all strengths.
        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
        for _ in 0..100_000 {
            let x = rng.next_u32();
            let y = rng.next_u32();
            let seed = rng.next_u32();
            let strength = (rng.next_u32() & 0xFF) as u8;
            assert_eq!(
                liquid_glass::deterministic_grain_delta(x, y, seed, strength),
                ref_deterministic_grain_delta(x, y, seed, strength)
            );
        }
    }

    #[test]
    fn exhaustive_blend_channel_gamma_aware_0lsb_parity() {
        // Every single (dst_srgb, fg_srgb, cov) triple: 256^3 = 16,777,216 exhaustive checks!
        for cov in 0u8..=255 {
            for dst in 0u8..=255 {
                for fg in 0u8..=255 {
                    let actual = subpixel_text::blend_channel_gamma_aware(dst, fg, cov);
                    let expected = ref_blend_channel_gamma_aware(dst, fg, cov);
                    assert_eq!(
                        actual, expected,
                        "blend_channel_gamma_aware mismatch at dst={dst} fg={fg} cov={cov}"
                    );
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Subpixel Text & HDR/P3 Gamut Scanline 0-LSB Parity
    // -----------------------------------------------------------------------

    #[test]
    fn subpixel_scanline_and_fir_0lsb_parity() {
        let mut rng = SplitMix64::new(0xCAFE_BABE_DEAD_BEEF);

        for len in 0..=48 {
            let src: Vec<u8> = (0..len).map(|_| rng.next_u32() as u8).collect();
            let mut fast = vec![0u8; len];
            let mut ref_out = vec![0u8; len];
            subpixel_text::filter_subpixel_row(&src, &mut fast);
            for i in 0..len {
                ref_out[i] = subpixel_text::fir_5tap_sample(&src, i);
            }
            assert_eq!(fast, ref_out, "filter_subpixel_row mismatch for len={len}");
        }

        for &px_count in &[0usize, 1, 2, 3, 4, 7, 16, 63, 256] {
            for &extra_cov in &[0usize, 1, 2, 5] {
                for &order in &[SubpixelOrder::Rgb, SubpixelOrder::Bgr] {
                    for &fg_a in &[0u8, 1, 128, 220, 255] {
                        let cov_len = px_count * 3 + extra_cov;
                        let mut cov = vec![0u8; cov_len];
                        for (i, c) in cov.iter_mut().enumerate() {
                            // Mix dense stems and sparse zero gaps.
                            *c = if (i / 6) % 3 == 0 {
                                0
                            } else {
                                (rng.next_u32() & 0xFF) as u8
                            };
                        }
                        let base = rng.make_fb(px_count);
                        let fg = Rgba32::from_rgba(
                            (rng.next_u32() & 0xFF) as u8,
                            (rng.next_u32() & 0xFF) as u8,
                            (rng.next_u32() & 0xFF) as u8,
                            fg_a,
                        );

                        let mut dst_fast = base.clone();
                        let mut dst_ref = base.clone();
                        let w_fast =
                            subpixel_text::blend_subpixel_scanline_u32(&mut dst_fast, &cov, fg, order);
                        let w_ref =
                            ref_blend_subpixel_scanline_u32(&mut dst_ref, &cov, fg, order);
                        assert_eq!(w_fast, w_ref);
                        assert_eq!(
                            dst_fast, dst_ref,
                            "scanline_u32 mismatch px={px_count} extra={extra_cov} order={order:?} a={fg_a}"
                        );

                        let mut rgba_fast: Vec<Rgba32> = base.iter().copied().map(Rgba32).collect();
                        let w_rgba =
                            subpixel_text::blend_subpixel_scanline(&mut rgba_fast, &cov, fg, order);
                        assert_eq!(w_rgba, w_ref);
                        let rgba_u32: Vec<u32> = rgba_fast.iter().map(|p| p.as_u32()).collect();
                        assert_eq!(rgba_u32, dst_ref);
                    }
                }
            }
        }
    }

    #[test]
    fn hdr_gamut_p3_and_tonemap_0lsb_parity() {
        let mut rng = SplitMix64::new(0xF00D_FACE_1337_C0DE);
        let mut buf_fast = rng.make_fb(8192);
        // Include extreme out-of-gamut P3 primaries and neutral grays.
        buf_fast[0] = 0xFF_FF0000;
        buf_fast[1] = 0xAA_00FF00;
        buf_fast[2] = 0x55_0000FF;
        buf_fast[3] = 0x00_FFFF00;
        buf_fast[4] = 0xFF_808080;
        buf_fast[5] = 0xFF_000000;
        buf_fast[6] = 0xFF_FFFFFF;
        let mut buf_ref = buf_fast.clone();

        hdr_gamut::apply_p3_to_srgb_span(&mut buf_fast);
        ref_apply_p3_to_srgb_span(&mut buf_ref);
        assert_eq!(buf_fast, buf_ref, "apply_p3_to_srgb_span 0-LSB mismatch");

        // Verify ToneMapLut10 and ToneMapLut12 against reference linear_to_srgb_u8.
        for &(peak, transfer) in &[
            (250u16, HdrTransfer::Pq),
            (1000, HdrTransfer::Pq),
            (4000, HdrTransfer::Pq),
            (1000, HdrTransfer::Hlg),
        ] {
            let cfg = ToneMapConfig::new(peak, 203, transfer);
            let lut10 = ToneMapLut10::new(cfg);
            for c in 0u16..1024 {
                let nits_q8 = match transfer {
                    HdrTransfer::Pq => hdr_gamut::pq_eotf_nits_q8(c, 10),
                    HdrTransfer::Hlg => {
                        let lin = hdr_gamut::hlg_inv_oetf_q16(c, 10) as u64;
                        let peak_q8 = (cfg.peak_nits as u64) << 8;
                        ((lin * peak_q8 + 32_768) >> 16) as u32
                    }
                };
                let lin = hdr_gamut::tone_map_nits_q8_to_linear_q16(nits_q8, cfg);
                assert_eq!(lut10.map(c), ref_linear_to_srgb_u8(lin));
            }
            let lut12 = ToneMapLut12::new(cfg);
            for c in 0u16..4096 {
                let nits_q8 = match transfer {
                    HdrTransfer::Pq => hdr_gamut::pq_eotf_nits_q8(c, 12),
                    HdrTransfer::Hlg => {
                        let lin = hdr_gamut::hlg_inv_oetf_q16(c, 12) as u64;
                        let peak_q8 = (cfg.peak_nits as u64) << 8;
                        ((lin * peak_q8 + 32_768) >> 16) as u32
                    }
                };
                let lin = hdr_gamut::tone_map_nits_q8_to_linear_q16(nits_q8, cfg);
                assert_eq!(lut12.map(c), ref_linear_to_srgb_u8(lin));
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Dual-Kawase Downsample & Upsample 0-LSB Parity
    // -----------------------------------------------------------------------

    #[test]
    fn dual_kawase_downsample_and_upsample_0lsb_parity() {
        let mut rng = SplitMix64::new(0xA5A5_5A5A_1122_3344);
        let pairs = [
            // Exact pyramid 2x even & odd sizes
            (1, 1, 1, 1),
            (2, 2, 1, 1),
            (3, 3, 2, 2),
            (4, 5, 2, 3),
            (5, 7, 3, 4),
            (16, 16, 8, 8),
            (17, 19, 9, 10),
            (32, 32, 16, 16),
            (33, 31, 17, 16),
            (64, 48, 32, 24),
            (97, 63, 49, 32),
            (128, 96, 64, 48),
            // Arbitrary non-2x ratios (downsample & upsample)
            (37, 29, 13, 11),
            (13, 11, 37, 29),
            (20, 20, 7, 13),
            (7, 13, 25, 19),
            (19, 1, 10, 1),
            (1, 19, 1, 10),
        ];

        for &(sw, sh, dw, dh) in &pairs {
            let src = rng.make_fb(sw * sh);
            for &off in &[0usize, 1, 2, 3, 4, 8] {
                let mut dst_fast = vec![0xDEAD_BEEFu32; dw * dh];
                let mut dst_ref = vec![0xDEAD_BEEFu32; dw * dh];
                liquid_glass::dual_kawase_downsample(&src, sw, sh, &mut dst_fast, dw, dh, off);
                ref_dual_kawase_downsample(&src, sw, sh, &mut dst_ref, dw, dh, off);
                assert_eq!(
                    dst_fast, dst_ref,
                    "downsample 0-LSB mismatch ({sw}x{sh} -> {dw}x{dh}, off={off})"
                );

                // Upsample in reverse (dw x dh -> sw x sh) and forward (sw x sh -> dw x dh).
                let mut up_fast = vec![0xDEAD_BEEFu32; sw * sh];
                let mut up_ref = vec![0xDEAD_BEEFu32; sw * sh];
                liquid_glass::dual_kawase_upsample(&dst_ref, dw, dh, &mut up_fast, sw, sh, off);
                ref_dual_kawase_upsample(&dst_ref, dw, dh, &mut up_ref, sw, sh, off);
                assert_eq!(
                    up_fast, up_ref,
                    "upsample 0-LSB mismatch ({dw}x{dh} -> {sw}x{sh}, off={off})"
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. Liquid-Glass Panel & Reusable Scratch 0-LSB Parity
    // -----------------------------------------------------------------------

    #[test]
    fn liquid_glass_panel_and_scratch_0lsb_parity() {
        let mut rng = SplitMix64::new(0x0123_4567_89AB_CDEF);
        let fb_w = 131usize;
        let fb_h = 97usize;
        let fb_stride = 144usize; // non-contiguous stride
        let base_fb = rng.make_fb(fb_h * fb_stride);

        let panels = [
            GlassPanelRect::new(0, 0, 1, 1),
            GlassPanelRect::new(5, 5, 1, 20),
            GlassPanelRect::new(5, 5, 20, 1),
            GlassPanelRect::new(10, 10, 3, 5),
            GlassPanelRect::new(10, 10, 4, 4),
            GlassPanelRect::new(-7, -5, 35, 29),
            GlassPanelRect::new(110, 75, 40, 40),
            GlassPanelRect::new(12, 9, 89, 71),
            GlassPanelRect::new(0, 0, fb_w as u32, fb_h as u32),
        ];

        let configs = [
            LiquidGlassConfig {
                passes: 1,
                offset: 1,
                tint_argb: 0x0010_2030,
                corner_radius: 0,
                dither_strength: 0,
                dither_seed: 1,
                specular_rim_alpha: 0,
            },
            LiquidGlassConfig {
                passes: 2,
                offset: 1,
                tint_argb: 0x6818_2840,
                corner_radius: 12,
                dither_strength: 3,
                dither_seed: 0x5E4D_1A55,
                specular_rim_alpha: 24,
            },
            LiquidGlassConfig {
                passes: 3,
                offset: 2,
                tint_argb: 0xFF30_4050,
                corner_radius: 1,
                dither_strength: 0,
                dither_seed: 0,
                specular_rim_alpha: 48,
            },
            LiquidGlassConfig {
                passes: 4,
                offset: 4,
                tint_argb: 0x80F0_E0D0,
                corner_radius: 100, // full pill / circle clamp
                dither_strength: 12,
                dither_seed: 0xDEAD_BEEF,
                specular_rim_alpha: 255,
            },
            LiquidGlassConfig {
                passes: 2,
                offset: 2,
                tint_argb: 0x7022_3344,
                corner_radius: 7,
                dither_strength: 0,
                dither_seed: 0,
                specular_rim_alpha: 0,
            },
            LiquidGlassConfig {
                passes: 2,
                offset: 1,
                tint_argb: 0x5010_2030,
                corner_radius: 0,
                dither_strength: 2,
                dither_seed: 77,
                specular_rim_alpha: 32,
            },
        ];

        let mut reusable_scratch = LiquidGlassScratch::new();
        for &panel in &panels {
            for &cfg in &configs {
                let mut fb_oneshot = base_fb.clone();
                let mut fb_scratch = base_fb.clone();
                let mut fb_ref = base_fb.clone();

                let s_oneshot = liquid_glass::apply_liquid_glass_panel(
                    &mut fb_oneshot,
                    fb_w,
                    fb_h,
                    fb_stride,
                    panel,
                    &cfg,
                );
                let s_scratch = liquid_glass::apply_liquid_glass_panel_with_scratch(
                    &mut fb_scratch,
                    fb_w,
                    fb_h,
                    fb_stride,
                    panel,
                    &cfg,
                    &mut reusable_scratch,
                );
                let s_ref = ref_apply_liquid_glass_panel_clipped(
                    &mut fb_ref,
                    fb_w,
                    fb_h,
                    fb_stride,
                    panel,
                    &cfg,
                    0,
                    0,
                    fb_w,
                    fb_h,
                );

                assert_eq!(s_oneshot, s_ref, "oneshot count mismatch panel={panel:?} cfg={cfg:?}");
                assert_eq!(s_scratch, s_ref, "scratch count mismatch panel={panel:?} cfg={cfg:?}");
                assert_eq!(
                    fb_oneshot, fb_ref,
                    "apply_liquid_glass_panel 0-LSB mismatch panel={panel:?} cfg={cfg:?}"
                );
                assert_eq!(
                    fb_scratch, fb_ref,
                    "apply_liquid_glass_panel_with_scratch 0-LSB mismatch panel={panel:?} cfg={cfg:?}"
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. SDF Drop Shadow (clip_interior = false & true) 0-LSB Parity
    // -----------------------------------------------------------------------

    #[test]
    fn sdf_drop_shadow_0lsb_parity() {
        let mut rng = SplitMix64::new(0x7777_8888_9999_AAAA);
        let fb_w = 120usize;
        let fb_h = 100usize;
        let fb_stride = 128usize;
        let base_fb = rng.make_fb(fb_h * fb_stride);

        let rects = [
            GlassPanelRect::new(20, 20, 1, 1),
            GlassPanelRect::new(20, 20, 3, 5),
            GlassPanelRect::new(20, 20, 4, 4),
            GlassPanelRect::new(24, 18, 45, 37),
            GlassPanelRect::new(24, 18, 46, 38),
            GlassPanelRect::new(-6, -4, 30, 25),
            GlassPanelRect::new(100, 82, 30, 30),
        ];

        let shadows = [
            // Standard elevated shadow (clip_interior = false & true)
            DropShadowConfig {
                corner_radius: 12,
                spread_px: 0,
                blur_radius: 16,
                offset_x: 0,
                offset_y: 8,
                color_rgb: 0x0000_0000,
                max_alpha: 112,
                clip_interior: false,
            },
            DropShadowConfig {
                corner_radius: 12,
                spread_px: 0,
                blur_radius: 16,
                offset_x: 0,
                offset_y: 8,
                color_rgb: 0x0000_0000,
                max_alpha: 112,
                clip_interior: true,
            },
            // Sharp crisp 0-blur shadow
            DropShadowConfig {
                corner_radius: 8,
                spread_px: 3,
                blur_radius: 0,
                offset_x: 4,
                offset_y: -3,
                color_rgb: 0x0010_2030,
                max_alpha: 200,
                clip_interior: false,
            },
            DropShadowConfig {
                corner_radius: 8,
                spread_px: 3,
                blur_radius: 0,
                offset_x: 4,
                offset_y: -3,
                color_rgb: 0x0010_2030,
                max_alpha: 200,
                clip_interior: true,
            },
            // Negative spread + odd radius + max_alpha 255
            DropShadowConfig {
                corner_radius: 9,
                spread_px: -5,
                blur_radius: 10,
                offset_x: -6,
                offset_y: 5,
                color_rgb: 0x0022_1100,
                max_alpha: 255,
                clip_interior: true,
            },
            // Zero corner radius
            DropShadowConfig {
                corner_radius: 0,
                spread_px: 2,
                blur_radius: 8,
                offset_x: 0,
                offset_y: 0,
                color_rgb: 0x0005_0A0F,
                max_alpha: 140,
                clip_interior: true,
            },
            // Full pill radius (> min(w,h)/2)
            DropShadowConfig {
                corner_radius: 80,
                spread_px: 1,
                blur_radius: 6,
                offset_x: 3,
                offset_y: 4,
                color_rgb: 0x0000_0000,
                max_alpha: 180,
                clip_interior: true,
            },
            // Large blur > 128 (exercises fallback path outside stack LUT)
            DropShadowConfig {
                corner_radius: 10,
                spread_px: 0,
                blur_radius: 132,
                offset_x: 2,
                offset_y: 2,
                color_rgb: 0x0000_0000,
                max_alpha: 90,
                clip_interior: true,
            },
        ];

        for &rect in &rects {
            for &sh in &shadows {
                let mut fb_fast = base_fb.clone();
                let mut fb_ref = base_fb.clone();

                let c_fast = liquid_glass::render_sdf_drop_shadow(
                    &mut fb_fast,
                    fb_w,
                    fb_h,
                    fb_stride,
                    rect,
                    &sh,
                );
                let c_ref = ref_render_sdf_drop_shadow_clipped(
                    &mut fb_ref,
                    fb_w,
                    fb_h,
                    fb_stride,
                    rect,
                    &sh,
                    0,
                    0,
                    fb_w,
                    fb_h,
                );
                assert_eq!(c_fast, c_ref, "shadow count mismatch rect={rect:?} sh={sh:?}");
                assert_eq!(fb_fast, fb_ref, "shadow 0-LSB mismatch rect={rect:?} sh={sh:?}");
            }
        }
    }

    // -----------------------------------------------------------------------
    // 6. GlassCompositorPass (Full, ReducedMotion, LowPower, Partial Damage) 0-LSB Parity
    // -----------------------------------------------------------------------

    #[test]
    fn glass_compositor_pass_clipped_and_modes_0lsb_parity() {
        let mut rng = SplitMix64::new(0x5555_AAAA_3333_CCCC);
        let fb_w = 128usize;
        let fb_h = 96usize;
        let fb_stride = 144usize;
        let base_fb = rng.make_fb(fb_h * fb_stride);

        let windows = [
            GlassWindowSpec::new(
                1,
                0,
                GlassPanelRect::new(12, 10, 64, 52),
                LiquidGlassConfig::frosted_dark(0x7018_2438),
            )
            .with_shadow(DropShadowConfig {
                clip_interior: true,
                ..DropShadowConfig::elevated_panel(12)
            }),
            GlassWindowSpec::new(
                2,
                5,
                GlassPanelRect::new(40, 28, 70, 54),
                LiquidGlassConfig {
                    passes: 3,
                    offset: 2,
                    tint_argb: 0x6020_3040,
                    corner_radius: 14,
                    dither_strength: 2,
                    dither_seed: 0x9988_7766,
                    specular_rim_alpha: 32,
                },
            )
            .with_shadow(DropShadowConfig::elevated_panel(14)),
            GlassWindowSpec::new(
                3,
                -2,
                GlassPanelRect::new(-4, 60, 42, 40),
                LiquidGlassConfig {
                    passes: 1,
                    offset: 1,
                    tint_argb: 0x9040_2010,
                    corner_radius: 0,
                    dither_strength: 0,
                    dither_seed: 0,
                    specular_rim_alpha: 20,
                },
            ),
        ];

        let damage_sets: [&[DamageRect]; 3] = [
            &[DamageRect::new(0, 0, fb_w as u32, fb_h as u32)],
            &[
                DamageRect::new(8, 8, 28, 24),
                DamageRect::new(50, 35, 36, 30),
                DamageRect::new(0, 62, 20, 20),
            ],
            &[DamageRect::new(38, 26, 18, 18)],
        ];

        let mut pass = GlassCompositorPass::new(ThemeMode::Dark);

        for &mode in &[
            GlassQualityMode::Full,
            GlassQualityMode::ReducedMotion,
            GlassQualityMode::LowPower,
        ] {
            pass.set_quality_mode(mode);
            for &dmgs in &damage_sets {
                let mut fb_fast = base_fb.clone();
                let mut fb_ref = base_fb.clone();

                let stats = pass.execute_pass(&mut fb_fast, fb_w, fb_h, fb_stride, &windows, dmgs);

                // Compute verbatim reference pass in identical z-order.
                let mut order: Vec<usize> = (0..windows.len()).collect();
                order.sort_unstable_by(|&a, &b| {
                    windows[a].z_order.cmp(&windows[b].z_order).then(a.cmp(&b))
                });
                let mut ref_glass_px = 0u64;
                let mut ref_shadow_px = 0u64;
                for &idx in &order {
                    let win = &windows[idx];
                    for &d in dmgs {
                        let cx0 = (d.x0.max(0) as usize).min(fb_w);
                        let cy0 = (d.y0.max(0) as usize).min(fb_h);
                        let cx1 = (d.x1.max(0) as usize).min(fb_w);
                        let cy1 = (d.y1.max(0) as usize).min(fb_h);
                        if cx1 <= cx0 || cy1 <= cy0 {
                            continue;
                        }
                        if !mode.skips_drop_shadows() {
                            if let Some(ref sh) = win.shadow {
                                ref_shadow_px += ref_render_sdf_drop_shadow_clipped(
                                    &mut fb_ref, fb_w, fb_h, fb_stride, win.rect, sh, cx0, cy0,
                                    cx1, cy1,
                                ) as u64;
                            }
                        }
                        if mode.uses_fast_tint_fallback() {
                            ref_glass_px += ref_render_fast_tint_panel_clipped(
                                &mut fb_ref, fb_w, fb_h, fb_stride, win.rect, &win.glass, cx0, cy0,
                                cx1, cy1,
                            ) as u64;
                        } else {
                            ref_glass_px += ref_apply_liquid_glass_panel_clipped(
                                &mut fb_ref, fb_w, fb_h, fb_stride, win.rect, &win.glass, cx0, cy0,
                                cx1, cy1,
                            ) as u64;
                        }
                    }
                }

                assert_eq!(stats.glass_pixels_shaded, ref_glass_px, "mode={mode:?}");
                assert_eq!(stats.shadow_pixels_shaded, ref_shadow_px, "mode={mode:?}");
                assert_eq!(fb_fast, fb_ref, "GlassCompositorPass 0-LSB mismatch mode={mode:?}");
            }
        }
    }

    // -----------------------------------------------------------------------
    // 7. Release black_box Speedup Benchmarks
    // -----------------------------------------------------------------------

    #[test]
    fn release_black_box_speedup_benchmarks() {
        let mut rng = SplitMix64::new(0xBEEF_CAFE_0001_0002);

        // 7a. Dual-Kawase downsample + upsample (640x480 <-> 320x240)
        let kw = 640usize;
        let kh = 480usize;
        let dw = kw / 2;
        let dh = kh / 2;
        let src = rng.make_fb(kw * kh);
        let mut down_ref = vec![0u32; dw * dh];
        let mut down_opt = vec![0u32; dw * dh];
        let mut up_ref = vec![0u32; kw * kh];
        let mut up_opt = vec![0u32; kw * kh];

        let iters_k = 40;
        let t0 = Instant::now();
        for _ in 0..iters_k {
            ref_dual_kawase_downsample(
                black_box(&src),
                black_box(kw),
                black_box(kh),
                &mut down_ref,
                black_box(dw),
                black_box(dh),
                black_box(1),
            );
            ref_dual_kawase_upsample(
                black_box(&down_ref),
                black_box(dw),
                black_box(dh),
                &mut up_ref,
                black_box(kw),
                black_box(kh),
                black_box(1),
            );
        }
        let d_kawase_ref = t0.elapsed();

        let t1 = Instant::now();
        for _ in 0..iters_k {
            liquid_glass::dual_kawase_downsample(
                black_box(&src),
                black_box(kw),
                black_box(kh),
                &mut down_opt,
                black_box(dw),
                black_box(dh),
                black_box(1),
            );
            liquid_glass::dual_kawase_upsample(
                black_box(&down_opt),
                black_box(dw),
                black_box(dh),
                &mut up_opt,
                black_box(kw),
                black_box(kh),
                black_box(1),
            );
        }
        let d_kawase_opt = t1.elapsed();
        assert_eq!(up_opt, up_ref);

        // 7b. Full 2-pass Liquid-Glass Panel (640x480 in 1280x720 fb) with reusable scratch
        let fb_w = 1280usize;
        let fb_h = 720usize;
        let base_fb = rng.make_fb(fb_w * fb_h);
        let panel = GlassPanelRect::new(200, 100, 640, 480);
        let glass_cfg = LiquidGlassConfig::frosted_dark(0x6818_2438);
        let iters_g = 20;

        let mut fb_ref = base_fb.clone();
        let t0 = Instant::now();
        for _ in 0..iters_g {
            black_box(ref_apply_liquid_glass_panel_clipped(
                &mut fb_ref,
                fb_w,
                fb_h,
                fb_w,
                black_box(panel),
                black_box(&glass_cfg),
                0,
                0,
                fb_w,
                fb_h,
            ));
        }
        let d_glass_ref = t0.elapsed();

        let mut fb_opt = base_fb.clone();
        let mut scratch = LiquidGlassScratch::with_capacity(704, 544);
        let t1 = Instant::now();
        for _ in 0..iters_g {
            black_box(liquid_glass::apply_liquid_glass_panel_with_scratch(
                &mut fb_opt,
                fb_w,
                fb_h,
                fb_w,
                black_box(panel),
                black_box(&glass_cfg),
                &mut scratch,
            ));
        }
        let d_glass_opt = t1.elapsed();
        assert_eq!(fb_opt, fb_ref);

        // 7c. SDF Drop Shadow (640x480 window, blur=16, clip_interior=true & false)
        let sh_clip = DropShadowConfig {
            corner_radius: 12,
            spread_px: 0,
            blur_radius: 16,
            offset_x: 0,
            offset_y: 8,
            color_rgb: 0x0000_0000,
            max_alpha: 112,
            clip_interior: true,
        };
        let sh_full = DropShadowConfig {
            clip_interior: false,
            ..sh_clip
        };
        let iters_s = 25;

        let mut sfb_ref = base_fb.clone();
        let t0 = Instant::now();
        for _ in 0..iters_s {
            black_box(ref_render_sdf_drop_shadow_clipped(
                &mut sfb_ref, fb_w, fb_h, fb_w, black_box(panel), black_box(&sh_clip), 0, 0, fb_w,
                fb_h,
            ));
        }
        let d_sh_clip_ref = t0.elapsed();

        let mut sfb_opt = base_fb.clone();
        let t1 = Instant::now();
        for _ in 0..iters_s {
            black_box(liquid_glass::render_sdf_drop_shadow(
                &mut sfb_opt, fb_w, fb_h, fb_w, black_box(panel), black_box(&sh_clip),
            ));
        }
        let d_sh_clip_opt = t1.elapsed();
        assert_eq!(sfb_opt, sfb_ref);

        let mut sfb2_ref = base_fb.clone();
        let t0 = Instant::now();
        for _ in 0..iters_s {
            black_box(ref_render_sdf_drop_shadow_clipped(
                &mut sfb2_ref, fb_w, fb_h, fb_w, black_box(panel), black_box(&sh_full), 0, 0, fb_w,
                fb_h,
            ));
        }
        let d_sh_full_ref = t0.elapsed();

        let mut sfb2_opt = base_fb.clone();
        let t1 = Instant::now();
        for _ in 0..iters_s {
            black_box(liquid_glass::render_sdf_drop_shadow(
                &mut sfb2_opt, fb_w, fb_h, fb_w, black_box(panel), black_box(&sh_full),
            ));
        }
        let d_sh_full_opt = t1.elapsed();
        assert_eq!(sfb2_opt, sfb2_ref);

        // 7d. Subpixel Text Scanline (1920px scanline, realistic glyph coverage)
        let line_w = 1920usize;
        let line_base = rng.make_fb(line_w);
        let mut cov3x = vec![0u8; line_w * 3];
        for (i, c) in cov3x.iter_mut().enumerate() {
            // ~50% active glyph stems
            *c = if (i / 9) & 1 == 0 {
                (rng.next_u32() & 0xFF) as u8
            } else {
                0
            };
        }
        let fg = Rgba32::from_rgba(240, 244, 248, 255);
        let iters_t = 4000;

        let mut txt_ref = line_base.clone();
        let t0 = Instant::now();
        for _ in 0..iters_t {
            black_box(ref_blend_subpixel_scanline_u32(
                &mut txt_ref,
                black_box(&cov3x),
                black_box(fg),
                SubpixelOrder::Rgb,
            ));
        }
        let d_txt_ref = t0.elapsed();

        let mut txt_opt = line_base.clone();
        let t1 = Instant::now();
        for _ in 0..iters_t {
            black_box(subpixel_text::blend_subpixel_scanline_u32(
                &mut txt_opt,
                black_box(&cov3x),
                black_box(fg),
                SubpixelOrder::Rgb,
            ));
        }
        let d_txt_opt = t1.elapsed();
        assert_eq!(txt_opt, txt_ref);

        // 7e. HDR Gamut P3 -> sRGB span (65,536 pixels)
        let span_base = rng.make_fb(65_536);
        let iters_p3 = 40;
        let mut p3_ref = span_base.clone();
        let t0 = Instant::now();
        for _ in 0..iters_p3 {
            p3_ref.copy_from_slice(&span_base);
            ref_apply_p3_to_srgb_span(black_box(&mut p3_ref));
        }
        let d_p3_ref = t0.elapsed();

        let mut p3_opt = span_base.clone();
        let t1 = Instant::now();
        for _ in 0..iters_p3 {
            p3_opt.copy_from_slice(&span_base);
            hdr_gamut::apply_p3_to_srgb_span(black_box(&mut p3_opt));
        }
        let d_p3_opt = t1.elapsed();
        assert_eq!(p3_opt, p3_ref);

        // 7f. linear_to_srgb_u8 full-domain sweep (65,537 values x 200)
        let iters_lut = 200;
        let t0 = Instant::now();
        let mut acc_ref = 0u64;
        for _ in 0..iters_lut {
            for x in 0u32..=65_536 {
                acc_ref += ref_linear_to_srgb_u8(black_box(x)) as u64;
            }
        }
        let d_lut_ref = t0.elapsed();

        let t1 = Instant::now();
        let mut acc_opt = 0u64;
        for _ in 0..iters_lut {
            for x in 0u32..=65_536 {
                acc_opt += hdr_gamut::linear_to_srgb_u8(black_box(x)) as u64;
            }
        }
        let d_lut_opt = t1.elapsed();
        assert_eq!(black_box(acc_opt), black_box(acc_ref));

        println!(
            "BENCH kawase_down+up:      ref={:.2}ms opt={:.2}ms speedup={:.2}x",
            d_kawase_ref.as_secs_f64() * 1e3,
            d_kawase_opt.as_secs_f64() * 1e3,
            d_kawase_ref.as_secs_f64() / d_kawase_opt.as_secs_f64().max(1e-9),
        );
        println!(
            "BENCH glass_panel_scratch: ref={:.2}ms opt={:.2}ms speedup={:.2}x",
            d_glass_ref.as_secs_f64() * 1e3,
            d_glass_opt.as_secs_f64() * 1e3,
            d_glass_ref.as_secs_f64() / d_glass_opt.as_secs_f64().max(1e-9),
        );
        println!(
            "BENCH sdf_shadow_clip_in:  ref={:.2}ms opt={:.2}ms speedup={:.2}x",
            d_sh_clip_ref.as_secs_f64() * 1e3,
            d_sh_clip_opt.as_secs_f64() * 1e3,
            d_sh_clip_ref.as_secs_f64() / d_sh_clip_opt.as_secs_f64().max(1e-9),
        );
        println!(
            "BENCH sdf_shadow_full:     ref={:.2}ms opt={:.2}ms speedup={:.2}x",
            d_sh_full_ref.as_secs_f64() * 1e3,
            d_sh_full_opt.as_secs_f64() * 1e3,
            d_sh_full_ref.as_secs_f64() / d_sh_full_opt.as_secs_f64().max(1e-9),
        );
        println!(
            "BENCH subpixel_scanline:   ref={:.2}ms opt={:.2}ms speedup={:.2}x",
            d_txt_ref.as_secs_f64() * 1e3,
            d_txt_opt.as_secs_f64() * 1e3,
            d_txt_ref.as_secs_f64() / d_txt_opt.as_secs_f64().max(1e-9),
        );
        println!(
            "BENCH p3_to_srgb_span:     ref={:.2}ms opt={:.2}ms speedup={:.2}x",
            d_p3_ref.as_secs_f64() * 1e3,
            d_p3_opt.as_secs_f64() * 1e3,
            d_p3_ref.as_secs_f64() / d_p3_opt.as_secs_f64().max(1e-9),
        );
        println!(
            "BENCH linear_to_srgb_u8:   ref={:.2}ms opt={:.2}ms speedup={:.2}x",
            d_lut_ref.as_secs_f64() * 1e3,
            d_lut_opt.as_secs_f64() * 1e3,
            d_lut_ref.as_secs_f64() / d_lut_opt.as_secs_f64().max(1e-9),
        );
    }
}
