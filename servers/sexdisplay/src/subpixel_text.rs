// SPDX-License-Identifier: GPL-3.0-only
//! LCD RGB/BGR 3x subpixel coverage glyph blender (`#![no_std]`, zero heap,
//! zero floating-point).
//!
//! Features:
//! - 5-tap Gibson / FreeType-style intra-pixel FIR color-fringe filter
//!   `[1, 4, 6, 4, 1] / 16` that eliminates chromatic fringing while strictly
//!   conserving total subpixel energy.
//! - RGB and BGR LCD subpixel stripe ordering (`SubpixelOrder::Rgb | Bgr`).
//! - Gamma-aware linear-light per-subpixel alpha blending using exact
//!   IEC 61966-2-1 integer LUTs (`sRGB <-> linear Q16.16`) so dark-on-light
//!   and light-on-dark stems retain uniform perceptual weight.
//! - Zero-allocation streaming [`Rgba32`] scanline writer supporting arbitrary
//!   framebuffer widths.

/// 5-tap symmetric Gibson / FreeType intra-pixel FIR filter kernel.
pub const FIR_WEIGHTS: [u32; 5] = [1, 4, 6, 4, 1];

/// Sum of [`FIR_WEIGHTS`] (`1 + 4 + 6 + 4 + 1 = 16`, exact shift by 4).
pub const FIR_SUM: u32 = 16;

/// Exact 256-entry IEC 61966-2-1 sRGB EOTF table (`u8 -> Q16.16` linear).
const SRGB_TO_LINEAR_Q16: [u32; 256] = [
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

/// Physical LCD subpixel stripe geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum SubpixelOrder {
    /// Standard horizontal Red-Green-Blue stripe order.
    #[default]
    Rgb = 0,
    /// Horizontal Blue-Green-Red stripe order.
    Bgr = 1,
}

/// Packed `0xAARRGGBB` pixel matching SexDisplay's XRGB/ARGB framebuffer layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct Rgba32(pub u32);

impl Rgba32 {
    /// Constructs a pixel from `(r, g, b, a)` channels.
    #[inline]
    pub const fn from_rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self(((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32))
    }

    /// Constructs an opaque pixel (`a = 0xFF`).
    #[inline]
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self::from_rgba(r, g, b, 0xFF)
    }

    #[inline]
    pub const fn r(self) -> u8 {
        ((self.0 >> 16) & 0xFF) as u8
    }

    #[inline]
    pub const fn g(self) -> u8 {
        ((self.0 >> 8) & 0xFF) as u8
    }

    #[inline]
    pub const fn b(self) -> u8 {
        (self.0 & 0xFF) as u8
    }

    #[inline]
    pub const fn a(self) -> u8 {
        ((self.0 >> 24) & 0xFF) as u8
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Exact round-up threshold in Q16.16 for each sRGB codepoint `v < 255`:
/// a linear Q16.16 value rounds to `v + 1` iff `linear_q16 >= SRGB_ROUND_THRESH_Q16[v]`.
/// Entry `255` is `u32::MAX` so `linear_to_srgb_u8` is completely branchless.
const SRGB_ROUND_THRESH_Q16: [u32; 256] = {
    let mut t = [u32::MAX; 256];
    let mut i = 0usize;
    while i < 255 {
        t[i] = ((SRGB_TO_LINEAR_Q16[i] + SRGB_TO_LINEAR_Q16[i + 1]) >> 1) + 1;
        i += 1;
    }
    t
};

/// 4097-entry base LUT indexed by `linear_q16.min(65536) >> 4` (bucket width 16,
/// entry `4096` handles exact `65536 -> 255`).
///
/// Since `min(SRGB_TO_LINEAR_Q16[i + 1] - SRGB_TO_LINEAR_Q16[i]) == 19 > 15`,
/// every 16-wide bucket contains at most one rounding threshold, so one
/// branchless compare against [`SRGB_ROUND_THRESH_Q16`] gives 0-LSB exact parity
/// with binary search across the entire `0..=65536` domain.
const LINEAR_TO_SRGB_LUT_4097: [u8; 4097] = {
    let mut lut = [0u8; 4097];
    let mut v = 0usize;
    let mut b = 0usize;
    while b < 4097 {
        let x = (b as u32) << 4;
        while v < 255 && x >= SRGB_ROUND_THRESH_Q16[v] {
            v += 1;
        }
        lut[b] = v as u8;
        b += 1;
    }
    lut
};

/// Exact `(v + 127) / 255` for `v in 0..=65_025` (`255 * 255`), zero division.
#[inline(always)]
const fn div255_u16_round(v: u32) -> u32 {
    let t = v + 128;
    (t + (t >> 8)) >> 8
}

/// Exact `(v + 127) / 255` for `v in 0..=16_711_680` (`65536 * 255`), zero division.
///
/// Proof: `255 * 0x0101_0102 = 2^32 + 254`, so for all `n = v + 127 < 16_909_320`,
/// `floor((n * 0x0101_0102) / 2^32) == floor(n / 255)` with 0-LSB error.
#[inline(always)]
const fn div255_u24_round(v: u32) -> u32 {
    (((v as u64) + 127) * 0x0101_0102u64 >> 32) as u32
}

/// Converts an 8-bit sRGB channel to linear Q16.16 (`0..=65536`).
#[inline(always)]
const fn srgb_to_linear_q16(srgb: u8) -> u32 {
    SRGB_TO_LINEAR_Q16[srgb as usize]
}

/// Converts linear Q16.16 (`0..=65536`) to 8-bit sRGB in O(1) via 4097-entry
/// bucket LUT + single branchless exact threshold correction (0-LSB exact).
#[inline(always)]
const fn linear_to_srgb_u8(linear_q16: u32) -> u8 {
    let v = LINEAR_TO_SRGB_LUT_4097[(linear_q16 >> 4) as usize];
    v + (linear_q16 >= SRGB_ROUND_THRESH_Q16[v as usize]) as u8
}

/// Evaluates the unrounded 5-tap FIR numerator (`* 16`) at signed subpixel index `idx`
/// with zero-extension outside `0..src.len()`.
#[inline]
pub fn fir_5tap_x16(src: &[u8], idx: isize) -> u32 {
    let len = src.len() as isize;
    let mut acc = 0u32;
    let mut k: isize = -2;
    while k <= 2 {
        let pos = idx + k;
        if pos >= 0 && pos < len {
            acc += (src[pos as usize] as u32) * FIR_WEIGHTS[(k + 2) as usize];
        }
        k += 1;
    }
    acc
}

/// Evaluates the rounded 5-tap Gibson/FreeType FIR filter (`[1, 4, 6, 4, 1] / 16`)
/// at subpixel index `idx`, returning filtered coverage in `0..=255`.
#[inline]
pub fn fir_5tap_sample(src: &[u8], idx: usize) -> u8 {
    let acc = fir_5tap_x16(src, idx as isize);
    ((acc + (FIR_SUM >> 1)) >> 4).min(255) as u8
}

/// Applies the 5-tap intra-pixel FIR color-fringe filter across a 3x subpixel row.
///
/// Writes `min(src.len(), dst.len())` filtered subpixel coverage samples into `dst`.
pub fn filter_subpixel_row(src: &[u8], dst: &mut [u8]) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    let lead = n.min(2);
    let mut i = 0usize;
    while i < lead {
        dst[i] = fir_5tap_sample(src, i);
        i += 1;
    }
    // Interior samples where `i >= 2` and `i + 2 < src.len()` need zero border checks.
    let inner_end = src.len().saturating_sub(2).min(n);
    while i < inner_end {
        let s0 = src[i - 2] as u32;
        let s1 = src[i - 1] as u32;
        let s2 = src[i] as u32;
        let s3 = src[i + 1] as u32;
        let s4 = src[i + 2] as u32;
        dst[i] = ((s0 + (s1 << 2) + s2 * 6 + (s3 << 2) + s4 + 8) >> 4) as u8;
        i += 1;
    }
    while i < n {
        dst[i] = fir_5tap_sample(src, i);
        i += 1;
    }
}

/// Branchless gamma-aware linear-light blend of a single sRGB channel with pre-fetched
/// linear foreground value `fg_lin` and coverage `cov` (`0..=255`).
///
/// Endpoints (`cov == 0` -> `dst_srgb`, `cov == 255` -> `fg_srgb`) are 0-LSB exact
/// without branches because `div255_u24_round(0) == 0`, `div255_u24_round(diff * 255) == diff`,
/// and `linear_to_srgb_u8(srgb_to_linear_q16(v)) == v` for all `v in 0..=255`.
#[inline(always)]
const fn blend_channel_gamma_aware_lin(dst_srgb: u8, fg_lin: i32, cov: u8) -> u8 {
    let dst_lin = srgb_to_linear_q16(dst_srgb) as i32;
    let delta = fg_lin - dst_lin;
    let sign = delta >> 31;
    let abs_delta = ((delta ^ sign) - sign) as u32;
    let step = div255_u24_round(abs_delta * (cov as u32)) as i32;
    let blended = (dst_lin + ((step ^ sign) - sign)) as u32;
    linear_to_srgb_u8(blended)
}

/// Gamma-aware linear-light blend of a single sRGB channel with coverage `cov` (`0..=255`).
#[inline]
pub fn blend_channel_gamma_aware(dst_srgb: u8, fg_srgb: u8, cov: u8) -> u8 {
    blend_channel_gamma_aware_lin(dst_srgb, srgb_to_linear_q16(fg_srgb) as i32, cov)
}

/// Blends one [`Rgba32`] destination pixel with pre-fetched foreground linear values
/// and already-ordered `(cov_r, cov_g, cov_b)` coverages (branchless).
#[inline(always)]
const fn blend_pixel_rgb_covs(
    dst: Rgba32,
    fg_r_lin: i32,
    fg_g_lin: i32,
    fg_b_lin: i32,
    cov_r: u8,
    cov_g: u8,
    cov_b: u8,
) -> Rgba32 {
    let out_r = blend_channel_gamma_aware_lin(dst.r(), fg_r_lin, cov_r);
    let out_g = blend_channel_gamma_aware_lin(dst.g(), fg_g_lin, cov_g);
    let out_b = blend_channel_gamma_aware_lin(dst.b(), fg_b_lin, cov_b);
    Rgba32::from_rgba(out_r, out_g, out_b, dst.a())
}

/// Blends one [`Rgba32`] destination pixel with pre-fetched foreground linear values.
#[inline(always)]
const fn blend_pixel_subpixel_pre(
    dst: Rgba32,
    fg_a: u32,
    fg_r_lin: i32,
    fg_g_lin: i32,
    fg_b_lin: i32,
    sub_cov: [u8; 3],
    order: SubpixelOrder,
) -> Rgba32 {
    let (raw_r, raw_g, raw_b) = match order {
        SubpixelOrder::Rgb => (sub_cov[0], sub_cov[1], sub_cov[2]),
        SubpixelOrder::Bgr => (sub_cov[2], sub_cov[1], sub_cov[0]),
    };
    let (cov_r, cov_g, cov_b) = if fg_a == 255 {
        (raw_r, raw_g, raw_b)
    } else {
        (
            div255_u16_round((raw_r as u32) * fg_a) as u8,
            div255_u16_round((raw_g as u32) * fg_a) as u8,
            div255_u16_round((raw_b as u32) * fg_a) as u8,
        )
    };
    blend_pixel_rgb_covs(dst, fg_r_lin, fg_g_lin, fg_b_lin, cov_r, cov_g, cov_b)
}

/// Blends one [`Rgba32`] destination pixel with a foreground color and 3 filtered
/// subpixel coverages `(c0, c1, c2)` according to `order` (RGB or BGR).
///
/// Preserves the destination alpha byte (`dst.a()`).
#[inline]
pub fn blend_pixel_subpixel(
    dst: Rgba32,
    fg: Rgba32,
    sub_cov: [u8; 3],
    order: SubpixelOrder,
) -> Rgba32 {
    let fg_a = fg.a() as u32;
    if (sub_cov[0] | sub_cov[1] | sub_cov[2]) == 0 || fg_a == 0 {
        return dst;
    }
    blend_pixel_subpixel_pre(
        dst,
        fg_a,
        srgb_to_linear_q16(fg.r()) as i32,
        srgb_to_linear_q16(fg.g()) as i32,
        srgb_to_linear_q16(fg.b()) as i32,
        sub_cov,
        order,
    )
}

/// Streams a 3x oversampled subpixel glyph coverage row through the 5-tap FIR
/// fringe filter and gamma-aware blender directly into an [`Rgba32`] scanline.
///
/// Zero heap allocation and zero scratch buffer: `pixels_written = min(dst.len(), subpixel_coverage_3x.len() / 3)`.
pub fn blend_subpixel_scanline(
    dst: &mut [Rgba32],
    subpixel_coverage_3x: &[u8],
    fg: Rgba32,
    order: SubpixelOrder,
) -> usize {
    let fg_a = fg.a() as u32;
    if fg_a == 0 {
        return 0;
    }
    let pixel_count = dst.len().min(subpixel_coverage_3x.len() / 3);
    if pixel_count == 0 {
        return 0;
    }

    let fg_r_lin = srgb_to_linear_q16(fg.r()) as i32;
    let fg_g_lin = srgb_to_linear_q16(fg.g()) as i32;
    let fg_b_lin = srgb_to_linear_q16(fg.b()) as i32;

    {
        let c0 = fir_5tap_sample(subpixel_coverage_3x, 0);
        let c1 = fir_5tap_sample(subpixel_coverage_3x, 1);
        let c2 = fir_5tap_sample(subpixel_coverage_3x, 2);
        if (c0 | c1 | c2) != 0 {
            dst[0] = blend_pixel_subpixel_pre(
                dst[0], fg_a, fg_r_lin, fg_g_lin, fg_b_lin, [c0, c1, c2], order,
            );
        }
    }

    let inner_end = if subpixel_coverage_3x.len() >= 5 {
        ((subpixel_coverage_3x.len() - 5) / 3 + 1).min(pixel_count)
    } else {
        1
    };

    if fg_a == 255 {
        let is_bgr = matches!(order, SubpixelOrder::Bgr);
        let mut x = 1usize;
        while x < inner_end {
            let base = x * 3;
            let w = &subpixel_coverage_3x[base - 2..base + 5];
            if (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6]) != 0 {
                let s0 = w[0] as u32;
                let s1 = w[1] as u32;
                let s2 = w[2] as u32;
                let s3 = w[3] as u32;
                let s4 = w[4] as u32;
                let s5 = w[5] as u32;
                let s6 = w[6] as u32;
                let c0 = ((s0 + (s1 << 2) + s2 * 6 + (s3 << 2) + s4 + 8) >> 4) as u8;
                let c1 = ((s1 + (s2 << 2) + s3 * 6 + (s4 << 2) + s5 + 8) >> 4) as u8;
                let c2 = ((s2 + (s3 << 2) + s4 * 6 + (s5 << 2) + s6 + 8) >> 4) as u8;
                let (cr, cb) = if is_bgr { (c2, c0) } else { (c0, c2) };
                dst[x] = blend_pixel_rgb_covs(dst[x], fg_r_lin, fg_g_lin, fg_b_lin, cr, c1, cb);
            }
            x += 1;
        }
    } else {
        let mut x = 1usize;
        while x < inner_end {
            let base = x * 3;
            let w = &subpixel_coverage_3x[base - 2..base + 5];
            if (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6]) != 0 {
                let s0 = w[0] as u32;
                let s1 = w[1] as u32;
                let s2 = w[2] as u32;
                let s3 = w[3] as u32;
                let s4 = w[4] as u32;
                let s5 = w[5] as u32;
                let s6 = w[6] as u32;
                let c0 = ((s0 + (s1 << 2) + s2 * 6 + (s3 << 2) + s4 + 8) >> 4) as u8;
                let c1 = ((s1 + (s2 << 2) + s3 * 6 + (s4 << 2) + s5 + 8) >> 4) as u8;
                let c2 = ((s2 + (s3 << 2) + s4 * 6 + (s5 << 2) + s6 + 8) >> 4) as u8;
                dst[x] = blend_pixel_subpixel_pre(
                    dst[x], fg_a, fg_r_lin, fg_g_lin, fg_b_lin, [c0, c1, c2], order,
                );
            }
            x += 1;
        }
    }

    let mut x = inner_end.max(1);
    while x < pixel_count {
        let base = x * 3;
        let c0 = fir_5tap_sample(subpixel_coverage_3x, base);
        let c1 = fir_5tap_sample(subpixel_coverage_3x, base + 1);
        let c2 = fir_5tap_sample(subpixel_coverage_3x, base + 2);
        if (c0 | c1 | c2) != 0 {
            dst[x] = blend_pixel_subpixel_pre(
                dst[x], fg_a, fg_r_lin, fg_g_lin, fg_b_lin, [c0, c1, c2], order,
            );
        }
        x += 1;
    }

    pixel_count
}

/// Raw `u32` framebuffer convenience wrapper around [`blend_subpixel_scanline`].
pub fn blend_subpixel_scanline_u32(
    dst: &mut [u32],
    subpixel_coverage_3x: &[u8],
    fg: Rgba32,
    order: SubpixelOrder,
) -> usize {
    let fg_a = fg.a() as u32;
    if fg_a == 0 {
        return 0;
    }
    let pixel_count = dst.len().min(subpixel_coverage_3x.len() / 3);
    if pixel_count == 0 {
        return 0;
    }

    let fg_r_lin = srgb_to_linear_q16(fg.r()) as i32;
    let fg_g_lin = srgb_to_linear_q16(fg.g()) as i32;
    let fg_b_lin = srgb_to_linear_q16(fg.b()) as i32;

    {
        let c0 = fir_5tap_sample(subpixel_coverage_3x, 0);
        let c1 = fir_5tap_sample(subpixel_coverage_3x, 1);
        let c2 = fir_5tap_sample(subpixel_coverage_3x, 2);
        if (c0 | c1 | c2) != 0 {
            dst[0] = blend_pixel_subpixel_pre(
                Rgba32(dst[0]), fg_a, fg_r_lin, fg_g_lin, fg_b_lin, [c0, c1, c2], order,
            )
            .as_u32();
        }
    }

    let inner_end = if subpixel_coverage_3x.len() >= 5 {
        ((subpixel_coverage_3x.len() - 5) / 3 + 1).min(pixel_count)
    } else {
        1
    };

    if fg_a == 255 {
        let is_bgr = matches!(order, SubpixelOrder::Bgr);
        let mut x = 1usize;
        while x < inner_end {
            let base = x * 3;
            let w = &subpixel_coverage_3x[base - 2..base + 5];
            if (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6]) != 0 {
                let s0 = w[0] as u32;
                let s1 = w[1] as u32;
                let s2 = w[2] as u32;
                let s3 = w[3] as u32;
                let s4 = w[4] as u32;
                let s5 = w[5] as u32;
                let s6 = w[6] as u32;
                let c0 = ((s0 + (s1 << 2) + s2 * 6 + (s3 << 2) + s4 + 8) >> 4) as u8;
                let c1 = ((s1 + (s2 << 2) + s3 * 6 + (s4 << 2) + s5 + 8) >> 4) as u8;
                let c2 = ((s2 + (s3 << 2) + s4 * 6 + (s5 << 2) + s6 + 8) >> 4) as u8;
                let (cr, cb) = if is_bgr { (c2, c0) } else { (c0, c2) };
                dst[x] = blend_pixel_rgb_covs(
                    Rgba32(dst[x]), fg_r_lin, fg_g_lin, fg_b_lin, cr, c1, cb,
                )
                .as_u32();
            }
            x += 1;
        }
    } else {
        let mut x = 1usize;
        while x < inner_end {
            let base = x * 3;
            let w = &subpixel_coverage_3x[base - 2..base + 5];
            if (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6]) != 0 {
                let s0 = w[0] as u32;
                let s1 = w[1] as u32;
                let s2 = w[2] as u32;
                let s3 = w[3] as u32;
                let s4 = w[4] as u32;
                let s5 = w[5] as u32;
                let s6 = w[6] as u32;
                let c0 = ((s0 + (s1 << 2) + s2 * 6 + (s3 << 2) + s4 + 8) >> 4) as u8;
                let c1 = ((s1 + (s2 << 2) + s3 * 6 + (s4 << 2) + s5 + 8) >> 4) as u8;
                let c2 = ((s2 + (s3 << 2) + s4 * 6 + (s5 << 2) + s6 + 8) >> 4) as u8;
                dst[x] = blend_pixel_subpixel_pre(
                    Rgba32(dst[x]), fg_a, fg_r_lin, fg_g_lin, fg_b_lin, [c0, c1, c2], order,
                )
                .as_u32();
            }
            x += 1;
        }
    }

    let mut x = inner_end.max(1);
    while x < pixel_count {
        let base = x * 3;
        let c0 = fir_5tap_sample(subpixel_coverage_3x, base);
        let c1 = fir_5tap_sample(subpixel_coverage_3x, base + 1);
        let c2 = fir_5tap_sample(subpixel_coverage_3x, base + 2);
        if (c0 | c1 | c2) != 0 {
            dst[x] = blend_pixel_subpixel_pre(
                Rgba32(dst[x]), fg_a, fg_r_lin, fg_g_lin, fg_b_lin, [c0, c1, c2], order,
            )
            .as_u32();
        }
        x += 1;
    }

    pixel_count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fir_5tap_kernel_weights_sum_to_16_and_conserve_energy_exactly() {
        let weight_sum: u32 = FIR_WEIGHTS.iter().sum();
        assert_eq!(weight_sum, FIR_SUM);

        // Single subpixel impulse padded by >= 2 zeros on each side.
        let impulse = [0u8, 0, 0, 240, 0, 0, 0];
        let mut filtered = [0u8; 7];
        filter_subpixel_row(&impulse, &mut filtered);
        // Expected: [0, 15, 60, 90, 60, 15, 0] -> sum == 240 exactly!
        assert_eq!(filtered, [0, 15, 60, 90, 60, 15, 0]);
        let in_energy: u32 = impulse.iter().map(|&v| v as u32).sum();
        let out_energy: u32 = filtered.iter().map(|&v| v as u32).sum();
        assert_eq!(out_energy, in_energy);

        // Arbitrary asymmetric glyph stem: exact unrounded x16 energy must be conserved identically.
        let glyph = [0u8, 0, 37, 255, 255, 193, 42, 0, 0];
        let raw_energy_x16: u32 = glyph.iter().map(|&v| (v as u32) * FIR_SUM).sum();
        let mut fir_energy_x16 = 0u32;
        for i in 0..glyph.len() {
            fir_energy_x16 += fir_5tap_x16(&glyph, i as isize);
        }
        assert_eq!(fir_energy_x16, raw_energy_x16);
    }

    #[test]
    fn fir_5tap_preserves_constant_full_coverage_interior() {
        let solid = [255u8; 9];
        let mut out = [0u8; 9];
        filter_subpixel_row(&solid, &mut out);
        // Interior taps [2..7] see all 255s and must remain exact 255.
        for &v in &out[2..7] {
            assert_eq!(v, 255);
        }
    }

    #[test]
    fn rgb_and_bgr_subpixel_orders_are_mirror_symmetric() {
        let bg = Rgba32::from_rgb(0, 0, 0);
        let fg = Rgba32::from_rgb(255, 255, 255);
        let cov = [255, 128, 0];

        let rgb_px = blend_pixel_subpixel(bg, fg, cov, SubpixelOrder::Rgb);
        let bgr_px = blend_pixel_subpixel(bg, fg, cov, SubpixelOrder::Bgr);

        assert_eq!(rgb_px.r(), bgr_px.b());
        assert_eq!(rgb_px.g(), bgr_px.g());
        assert_eq!(rgb_px.b(), bgr_px.r());
        assert_eq!(rgb_px.r(), 255);
        assert_eq!(rgb_px.b(), 0);
        assert_eq!(bgr_px.r(), 0);
        assert_eq!(bgr_px.b(), 255);
    }

    #[test]
    fn gamma_aware_blending_is_physically_accurate() {
        // Endpoints must be exact.
        assert_eq!(blend_channel_gamma_aware(10, 240, 0), 10);
        assert_eq!(blend_channel_gamma_aware(10, 240, 255), 240);

        // 50% physical coverage of white (255) over black (0) in linear light is
        // 0.5^(1/2.2) ~= 0.73 -> sRGB ~187 (significantly brighter than naive 128).
        let mid = blend_channel_gamma_aware(0, 255, 128);
        assert!(mid >= 184 && mid <= 190, "expected ~187, got {}", mid);

        // Symmetric: 50% coverage of black (0) over white (255) must also land near 187.
        let inv_mid = blend_channel_gamma_aware(255, 0, 128);
        assert!(inv_mid >= 184 && inv_mid <= 190, "expected ~187, got {}", inv_mid);
    }

    #[test]
    fn scanline_writer_blends_crisp_stem_and_preserves_alpha() {
        let mut scanline = [Rgba32::from_rgba(255, 255, 255, 0xCC); 4];
        // 12 subpixels = 4 pixels; solid 1-pixel stem at pixel 1 (subpixels 3, 4, 5).
        let cov = [0u8, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0];
        let written = blend_subpixel_scanline(
            &mut scanline,
            &cov,
            Rgba32::from_rgb(0, 0, 0),
            SubpixelOrder::Rgb,
        );
        assert_eq!(written, 4);
        // Alpha preserved on every pixel.
        for px in scanline {
            assert_eq!(px.a(), 0xCC);
        }
        // Pixel 1 center green sees [0, 255, 255, 255, 0] -> 14/16 coverage (12.5% linear white -> sRGB ~99),
        // darker than its R/B flanks (11/16 coverage); pixel 3 (far from stem) stays untouched white.
        assert!(scanline[1].g() >= 90 && scanline[1].g() <= 108, "got g={}", scanline[1].g());
        assert!(scanline[1].g() < scanline[1].r());
        assert_eq!(scanline[1].r(), scanline[1].b());
        assert_eq!(scanline[3], Rgba32::from_rgba(255, 255, 255, 0xCC));
    }
}
