// SPDX-License-Identifier: GPL-3.0-only
//! Non-destructive adjustments, tone curves, and color correction filters.

use alloc::vec;
use alloc::vec::Vec;
use crate::blend::{pack_argb, split_argb};
use crate::selection::SelectionMask;

const INV_510: f32 = 1.0 / 510.0;
const INV_60: f32 = 1.0 / 60.0;

/// Precomputed `1.0 / i` for `i in 1..=255` (`INV_U8[0] = 0.0`).
const INV_U8: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 1usize;
    while i < 256 {
        t[i] = 1.0 / (i as f32);
        i += 1;
    }
    t
};

/// Bit-exact SWAR RGB lerp preserving original alpha (`orig` and `adj` share alpha).
#[inline(always)]
fn lerp_argb_preserve_alpha(orig: u32, adj: u32, weight: u8) -> u32 {
    let w = weight as u32;
    let inv_w = 255 - w;
    let rb = (orig & 0x00FF_00FF) * inv_w + (adj & 0x00FF_00FF) * w + 0x0080_0080;
    let rb_out = ((rb + ((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g = ((orig >> 8) & 0xFF) * inv_w + ((adj >> 8) & 0xFF) * w + 128;
    let g_out = (g + (g >> 8)) & 0xFF00;
    (orig & 0xFF00_0000) | rb_out | g_out
}

#[inline(always)]
fn round_clamp_u8(v: f32) -> u8 {
    (v + 0.5).clamp(0.0, 255.0) as u8
}

#[inline(always)]
fn fabs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline(always)]
fn sepia_rgb(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let ru = r as u32;
    let gu = g as u32;
    let bu = b as u32;
    let nr = ((393 * ru + 769 * gu + 189 * bu + 500) / 1000).min(255) as u8;
    let ng = ((349 * ru + 686 * gu + 168 * bu + 500) / 1000).min(255) as u8;
    let nb = ((272 * ru + 534 * gu + 131 * bu + 500) / 1000).min(255) as u8;
    (nr, ng, nb)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    pub in_black: u8,
    pub in_white: u8,
    pub gamma_fp: f32,
    pub out_black: u8,
    pub out_white: u8,
}

impl Default for Levels {
    fn default() -> Self {
        Self {
            in_black: 0,
            in_white: 255,
            gamma_fp: 1.0,
            out_black: 0,
            out_white: 255,
        }
    }
}

impl Levels {
    pub fn build_lut(&self) -> [u8; 256] {
        let mut lut = [0u8; 256];
        let in_min = self.in_black.min(self.in_white);
        let in_max = self.in_black.max(self.in_white);
        let in_range = (in_max - in_min).max(1) as f32;
        let out_min = self.out_black as f32;
        let out_span = self.out_white as f32 - out_min;
        let gamma = if self.gamma_fp.is_finite() && self.gamma_fp > 0.01 {
            self.gamma_fp
        } else {
            1.0
        };
        let unit_gamma = gamma == 1.0;
        let gamma_inv = 1.0 / gamma;

        for i in 0..=255 {
            let val = (i as u8).clamp(in_min, in_max);
            let normalized = (val - in_min) as f32 / in_range;
            let corrected = if unit_gamma {
                normalized
            } else {
                libm::powf(normalized, gamma_inv)
            };
            let result = out_min + corrected * out_span;
            lut[i] = libm::roundf(result).clamp(0.0, 255.0) as u8;
        }
        lut
    }

    #[inline]
    fn apply_pixel_direct(&self, pixel: u32) -> u32 {
        let (a, r, g, b) = split_argb(pixel);
        if a == 0 {
            return pixel;
        }
        let in_min = self.in_black.min(self.in_white);
        let in_max = self.in_black.max(self.in_white);
        let in_range = (in_max - in_min).max(1) as f32;
        let out_min = self.out_black as f32;
        let out_span = self.out_white as f32 - out_min;
        let gamma = if self.gamma_fp.is_finite() && self.gamma_fp > 0.01 {
            self.gamma_fp
        } else {
            1.0
        };
        let unit_gamma = gamma == 1.0;
        let gamma_inv = 1.0 / gamma;

        let map = |c: u8| -> u8 {
            let val = c.clamp(in_min, in_max);
            let normalized = (val - in_min) as f32 / in_range;
            let corrected = if unit_gamma {
                normalized
            } else {
                libm::powf(normalized, gamma_inv)
            };
            let result = out_min + corrected * out_span;
            libm::roundf(result).clamp(0.0, 255.0) as u8
        };

        let nr = map(r);
        let ng = if g == r { nr } else { map(g) };
        let nb = if b == r {
            nr
        } else if b == g {
            ng
        } else {
            map(b)
        };
        pack_argb(a, nr, ng, nb)
    }
}

/// Named presets for tone curves adjustments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvesPreset {
    Linear,
    SCurveContrast,
    LiftShadows,
    Solarize,
    WarmVintage,
    CoolCinema,
}

impl CurvesPreset {
    pub fn to_curves(self) -> CurvesAdjustment {
        match self {
            CurvesPreset::Linear => CurvesAdjustment::linear(),
            CurvesPreset::SCurveContrast => CurvesAdjustment::s_curve_contrast(),
            CurvesPreset::LiftShadows => CurvesAdjustment::lift_shadows(),
            CurvesPreset::Solarize => CurvesAdjustment::solarize(),
            CurvesPreset::WarmVintage => CurvesAdjustment::warm_vintage(),
            CurvesPreset::CoolCinema => CurvesAdjustment::cool_cinema(),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CurvesPreset::Linear => "Linear",
            CurvesPreset::SCurveContrast => "S-Curve Contrast",
            CurvesPreset::LiftShadows => "Lift Shadows",
            CurvesPreset::Solarize => "Solarize",
            CurvesPreset::WarmVintage => "Warm Vintage",
            CurvesPreset::CoolCinema => "Cool Cinema",
        }
    }
}

/// Channel and master curves adjustment with smooth monotone cubic interpolation.
#[derive(Clone, Debug, PartialEq)]
pub struct CurvesAdjustment {
    pub master: Vec<(u8, u8)>,
    pub red: Vec<(u8, u8)>,
    pub green: Vec<(u8, u8)>,
    pub blue: Vec<(u8, u8)>,
}

pub type Curves = CurvesAdjustment;

impl Default for CurvesAdjustment {
    fn default() -> Self {
        Self::linear()
    }
}

impl CurvesAdjustment {
    pub fn linear() -> Self {
        Self {
            master: vec![(0, 0), (255, 255)],
            red: vec![(0, 0), (255, 255)],
            green: vec![(0, 0), (255, 255)],
            blue: vec![(0, 0), (255, 255)],
        }
    }

    pub fn s_curve_contrast() -> Self {
        Self {
            master: vec![(0, 0), (64, 48), (128, 128), (192, 208), (255, 255)],
            red: vec![(0, 0), (255, 255)],
            green: vec![(0, 0), (255, 255)],
            blue: vec![(0, 0), (255, 255)],
        }
    }

    pub fn lift_shadows() -> Self {
        Self {
            master: vec![(0, 48), (128, 140), (255, 255)],
            red: vec![(0, 0), (255, 255)],
            green: vec![(0, 0), (255, 255)],
            blue: vec![(0, 0), (255, 255)],
        }
    }

    pub fn solarize() -> Self {
        Self {
            master: vec![(0, 0), (128, 255), (255, 0)],
            red: vec![(0, 0), (255, 255)],
            green: vec![(0, 0), (255, 255)],
            blue: vec![(0, 0), (255, 255)],
        }
    }

    pub fn warm_vintage() -> Self {
        Self {
            master: vec![(0, 10), (128, 128), (255, 250)],
            red: vec![(0, 20), (128, 145), (255, 255)],
            green: vec![(0, 5), (128, 130), (255, 250)],
            blue: vec![(0, 0), (128, 110), (255, 235)],
        }
    }

    pub fn cool_cinema() -> Self {
        Self {
            master: vec![(0, 0), (64, 52), (192, 204), (255, 255)],
            red: vec![(0, 0), (128, 120), (255, 245)],
            green: vec![(0, 5), (128, 130), (255, 250)],
            blue: vec![(0, 30), (128, 140), (255, 255)],
        }
    }

    pub fn from_preset(preset: CurvesPreset) -> Self {
        preset.to_curves()
    }

    pub fn build_lut(points: &[(u8, u8)]) -> [u8; 256] {
        Self::build_curves_lut(points)
    }

    fn eval_spline_lut(dedup_pts: &[(u8, u8)], deltas: &mut [f32], d: &mut [f32]) -> [u8; 256] {
        let mut lut = [0u8; 256];
        let n = dedup_pts.len();

        // Monotone cubic Hermite spline interpolation (Fritsch & Carlson)
        for k in 0..n - 1 {
            let dx = (dedup_pts[k + 1].0 as f32 - dedup_pts[k].0 as f32).max(1.0);
            let dy = dedup_pts[k + 1].1 as f32 - dedup_pts[k].1 as f32;
            deltas[k] = dy / dx;
        }

        d[0] = deltas[0];
        d[n - 1] = deltas[n - 2];
        for k in 1..n - 1 {
            d[k] = (deltas[k - 1] + deltas[k]) * 0.5;
        }

        for k in 0..n - 1 {
            if fabs_f32(deltas[k]) < 1e-6 {
                d[k] = 0.0;
                d[k + 1] = 0.0;
            } else {
                let alpha = d[k] / deltas[k];
                let beta = d[k + 1] / deltas[k];
                if alpha < 0.0 {
                    d[k] = 0.0;
                }
                if beta < 0.0 {
                    d[k + 1] = 0.0;
                }
                let hyp_sq = alpha * alpha + beta * beta;
                if hyp_sq > 9.0 {
                    let tau = 3.0 / libm::sqrtf(hyp_sq);
                    d[k] = tau * alpha * deltas[k];
                    d[k + 1] = tau * beta * deltas[k];
                }
            }
        }

        let first_x = dedup_pts[0].0;
        let first_y = dedup_pts[0].1;
        let last_x = dedup_pts[n - 1].0;
        let last_y = dedup_pts[n - 1].1;

        let mut k = 0usize;
        for i in 0..=255 {
            let x = i as u8;
            if x <= first_x {
                lut[i] = first_y;
            } else if x >= last_x {
                lut[i] = last_y;
            } else {
                while k + 1 < n - 1 && x > dedup_pts[k + 1].0 {
                    k += 1;
                }
                let x0 = dedup_pts[k].0;
                let x1 = dedup_pts[k + 1].0;
                let h = (x1 as f32 - x0 as f32).max(1.0);
                let t = (x as f32 - x0 as f32) / h;
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                let y = h00 * (dedup_pts[k].1 as f32)
                    + h10 * h * d[k]
                    + h01 * (dedup_pts[k + 1].1 as f32)
                    + h11 * h * d[k + 1];
                lut[i] = libm::roundf(y).clamp(0.0, 255.0) as u8;
            }
        }

        lut
    }

    fn eval_two_point_lut(p0: (u8, u8), p1: (u8, u8)) -> [u8; 256] {
        let mut lut = [0u8; 256];
        let (x0, y0) = (p0.0 as f32, p0.1 as f32);
        let (x1, y1) = (p1.0 as f32, p1.1 as f32);
        let span = (x1 - x0).max(1.0);
        let dy = y1 - y0;
        for i in 0..=255 {
            let x = i as f32;
            if x <= x0 {
                lut[i] = p0.1;
            } else if x >= x1 {
                lut[i] = p1.1;
            } else {
                let t = (x - x0) / span;
                let y = y0 + t * dy;
                lut[i] = libm::roundf(y).clamp(0.0, 255.0) as u8;
            }
        }
        lut
    }

    /// Evaluates control points to a 256-entry `u8` LUT using smooth monotone cubic Hermite interpolation.
    pub fn build_curves_lut(points: &[(u8, u8)]) -> [u8; 256] {
        if points.is_empty() {
            let mut lut = [0u8; 256];
            for i in 0..=255 {
                lut[i] = i as u8;
            }
            return lut;
        }

        // Stack-allocated zero-heap fast path for <= 32 control points (covers all presets).
        if points.len() <= 32 {
            let mut pts = [(0u8, 0u8); 32];
            let len = points.len();
            pts[..len].copy_from_slice(points);
            pts[..len].sort_by_key(|p| p.0);

            let mut dedup = [(0u8, 0u8); 32];
            let mut n = 0usize;
            for &p in &pts[..len] {
                if n > 0 && dedup[n - 1].0 == p.0 {
                    dedup[n - 1] = p;
                } else {
                    dedup[n] = p;
                    n += 1;
                }
            }

            if n == 1 {
                return [dedup[0].1; 256];
            }
            if n == 2 {
                return Self::eval_two_point_lut(dedup[0], dedup[1]);
            }
            let mut deltas = [0.0f32; 32];
            let mut d = [0.0f32; 32];
            return Self::eval_spline_lut(&dedup[..n], &mut deltas[..n - 1], &mut d[..n]);
        }

        let mut pts = points.to_vec();
        pts.sort_by_key(|p| p.0);

        let mut dedup_pts: Vec<(u8, u8)> = Vec::with_capacity(pts.len());
        for p in pts {
            if let Some(last) = dedup_pts.last_mut() {
                if last.0 == p.0 {
                    *last = p;
                    continue;
                }
            }
            dedup_pts.push(p);
        }

        let n = dedup_pts.len();
        if n == 1 {
            return [dedup_pts[0].1; 256];
        }
        if n == 2 {
            return Self::eval_two_point_lut(dedup_pts[0], dedup_pts[1]);
        }

        let mut deltas = alloc::vec![0.0f32; n - 1];
        let mut d = alloc::vec![0.0f32; n];
        Self::eval_spline_lut(&dedup_pts, &mut deltas, &mut d)
    }

    pub fn build_all_luts(&self) -> ([u8; 256], [u8; 256], [u8; 256], [u8; 256]) {
        let lut_m = Self::build_curves_lut(&self.master);
        let lut_r = Self::build_curves_lut(&self.red);
        let lut_g = if self.green == self.red {
            lut_r
        } else {
            Self::build_curves_lut(&self.green)
        };
        let lut_b = if self.blue == self.red {
            lut_r
        } else if self.blue == self.green {
            lut_g
        } else {
            Self::build_curves_lut(&self.blue)
        };
        (lut_m, lut_r, lut_g, lut_b)
    }

    #[inline]
    fn build_composed_luts(&self) -> ([u8; 256], [u8; 256], [u8; 256]) {
        let (lut_m, mut lut_r, mut lut_g, mut lut_b) = self.build_all_luts();
        for i in 0..256 {
            lut_r[i] = lut_m[lut_r[i] as usize];
            lut_g[i] = lut_m[lut_g[i] as usize];
            lut_b[i] = lut_m[lut_b[i] as usize];
        }
        (lut_r, lut_g, lut_b)
    }

    #[inline]
    pub fn apply_with_luts(
        pixel: u32,
        lut_m: &[u8; 256],
        lut_r: &[u8; 256],
        lut_g: &[u8; 256],
        lut_b: &[u8; 256],
    ) -> u32 {
        let (a, r, g, b) = split_argb(pixel);
        if a == 0 {
            return pixel;
        }

        let out_r = lut_m[lut_r[r as usize] as usize];
        let out_g = lut_m[lut_g[g as usize] as usize];
        let out_b = lut_m[lut_b[b as usize] as usize];

        pack_argb(a, out_r, out_g, out_b)
    }

    /// Evaluates pixel color through red, green, blue channel curves, then through master curve.
    pub fn apply_pixel(&self, pixel: u32) -> u32 {
        if (pixel >> 24) == 0 {
            return pixel;
        }
        let (lut_m, lut_r, lut_g, lut_b) = self.build_all_luts();
        Self::apply_with_luts(pixel, &lut_m, &lut_r, &lut_g, &lut_b)
    }
}

/// Hue, Saturation, and Lightness non-destructive color adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HueSatAdjustment {
    pub hue_deg: i16,
    pub saturation_pct: i16,
    pub lightness_pct: i16,
    pub colorize: bool,
}

impl Default for HueSatAdjustment {
    fn default() -> Self {
        Self {
            hue_deg: 0,
            saturation_pct: 0,
            lightness_pct: 0,
            colorize: false,
        }
    }
}

impl HueSatAdjustment {
    pub fn new(hue_deg: i16, saturation_pct: i16, lightness_pct: i16) -> Self {
        Self {
            hue_deg: hue_deg.clamp(-180, 180),
            saturation_pct: saturation_pct.clamp(-100, 100),
            lightness_pct: lightness_pct.clamp(-100, 100),
            colorize: false,
        }
    }

    pub fn colorize(hue_deg: i16, saturation_pct: i16, lightness_pct: i16) -> Self {
        Self {
            hue_deg: hue_deg.clamp(-180, 180),
            saturation_pct: saturation_pct.clamp(-100, 100),
            lightness_pct: lightness_pct.clamp(-100, 100),
            colorize: true,
        }
    }

    #[inline(always)]
    fn normalized_hue_offset(deg: f32) -> f32 {
        let mut h = deg % 360.0;
        if h < 0.0 {
            h += 360.0;
        }
        if h >= 360.0 {
            h = 0.0;
        }
        h
    }

    pub fn apply_pixel(&self, pixel: u32) -> u32 {
        let (a, r, g, b) = split_argb(pixel);
        if a == 0 {
            return pixel;
        }

        if self.colorize {
            let max = r.max(g).max(b);
            let min = r.min(g).min(b);
            let l = ((max as u32 + min as u32) as f32) * INV_510;
            let h_out = Self::normalized_hue_offset(self.hue_deg as f32);
            let s_out = (self.saturation_pct.max(0) as f32 * 0.01).clamp(0.0, 1.0);
            let l_adj = (l + (self.lightness_pct as f32 * 0.01)).clamp(0.0, 1.0);
            let (out_r, out_g, out_b) = hsl_to_rgb_unit_h(h_out, s_out, l_adj);
            return pack_argb(a, out_r, out_g, out_b);
        }

        if self.hue_deg == 0 && self.saturation_pct == 0 && self.lightness_pct == 0 {
            return pixel;
        }

        let (h, s, l) = rgb_to_hsl(r, g, b);
        let h_off = Self::normalized_hue_offset(self.hue_deg as f32);
        let mut h_out = h + h_off;
        if h_out >= 360.0 {
            h_out -= 360.0;
        }
        let s_out = if self.saturation_pct >= 0 {
            (s + (1.0 - s) * (self.saturation_pct as f32 * 0.01)).clamp(0.0, 1.0)
        } else {
            (s * (1.0 + self.saturation_pct as f32 * 0.01)).clamp(0.0, 1.0)
        };
        let l_out = if self.lightness_pct >= 0 {
            (l + (1.0 - l) * (self.lightness_pct as f32 * 0.01)).clamp(0.0, 1.0)
        } else {
            (l * (1.0 + self.lightness_pct as f32 * 0.01)).clamp(0.0, 1.0)
        };

        let (out_r, out_g, out_b) = hsl_to_rgb_unit_h(h_out, s_out, l_out);
        pack_argb(a, out_r, out_g, out_b)
    }

    fn build_colorize_lut511(&self) -> [u32; 511] {
        let h_out = Self::normalized_hue_offset(self.hue_deg as f32);
        let s_out = (self.saturation_pct.max(0) as f32 * 0.01).clamp(0.0, 1.0);
        let l_shift = self.lightness_pct as f32 * 0.01;
        let mut lut = [0u32; 511];
        for sum in 0..=510usize {
            let l = (sum as f32) * INV_510;
            let l_adj = (l + l_shift).clamp(0.0, 1.0);
            let (r, g, b) = hsl_to_rgb_unit_h(h_out, s_out, l_adj);
            lut[sum] = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        }
        lut
    }

    fn build_desaturated_lut511(&self) -> [u32; 511] {
        let l_pct = self.lightness_pct;
        let l_f = l_pct as f32 * 0.01;
        let mut lut = [0u32; 511];
        for sum in 0..=510usize {
            let l = (sum as f32) * INV_510;
            let l_out = if l_pct >= 0 {
                (l + (1.0 - l) * l_f).clamp(0.0, 1.0)
            } else {
                (l * (1.0 + l_f)).clamp(0.0, 1.0)
            };
            let v = round_clamp_u8(l_out * 255.0) as u32;
            lut[sum] = (v << 16) | (v << 8) | v;
        }
        lut
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum AdjustmentKind {
    Curves(CurvesAdjustment),
    HueSaturation(HueSatAdjustment),
    HueSaturationLightness { hue: f32, saturation: f32, lightness: f32 },
    Levels(Levels),
    BrightnessContrast { brightness: f32, contrast: f32 },
    Invert,
    Posterize { levels: u8 },
    Threshold { cutoff: u8 },
    Desaturate,
    Sepia,
}

pub type Adjustment = AdjustmentKind;

#[inline(always)]
fn apply_slice_op<F>(pixels: &mut [u32], width: usize, mask: Option<&SelectionMask>, op: F)
where
    F: Fn(u32) -> u32,
{
    match mask {
        Some(m) if m.active => {
            if m.width == 0 || m.height == 0 {
                return;
            }
            let row_copy_w = width.min(m.width);
            let max_rows = m.height;
            for (y, row) in pixels.chunks_mut(width).take(max_rows).enumerate() {
                let m_start = y * m.width;
                let Some(mask_row) = m.mask.get(m_start..m_start + row_copy_w) else {
                    break;
                };
                let len = row.len().min(row_copy_w);
                for (p, &w) in row[..len].iter_mut().zip(mask_row[..len].iter()) {
                    if w == 0 {
                        continue;
                    }
                    let orig = *p;
                    if (orig >> 24) == 0 {
                        continue;
                    }
                    let adj = op(orig);
                    *p = if w == 255 {
                        adj
                    } else {
                        lerp_argb_preserve_alpha(orig, adj, w)
                    };
                }
            }
        }
        _ => {
            for p in pixels.iter_mut() {
                let orig = *p;
                if (orig >> 24) != 0 {
                    *p = op(orig);
                }
            }
        }
    }
}

#[inline]
fn build_brightness_contrast_lut(brightness: f32, contrast: f32) -> [u8; 256] {
    let factor = if contrast.is_finite() {
        (1.0 + contrast).max(0.0)
    } else {
        1.0
    };
    let b_val = if brightness.is_finite() {
        brightness
    } else {
        0.0
    };
    let offset = 127.5 * (1.0 - factor) + b_val * 255.0;
    let mut lut = [0u8; 256];
    for i in 0..256 {
        lut[i] = round_clamp_u8((i as f32) * factor + offset);
    }
    lut
}

#[inline]
fn build_posterize_lut(levels: u8) -> [u8; 256] {
    let nm1 = (levels.max(2) - 1) as f32;
    let step = 255.0 / nm1;
    let inv_step = nm1 / 255.0;
    let mut lut = [0u8; 256];
    for i in 0..256 {
        let bucket = ((i as f32 * inv_step) + 0.5) as u32 as f32;
        lut[i] = round_clamp_u8(bucket * step);
    }
    lut
}

impl AdjustmentKind {
    pub fn apply_pixel(&self, pixel: u32) -> u32 {
        let (a, r, g, b) = split_argb(pixel);
        if a == 0 {
            return pixel;
        }

        match self {
            AdjustmentKind::Curves(curves) => curves.apply_pixel(pixel),
            AdjustmentKind::HueSaturation(hs) => hs.apply_pixel(pixel),
            AdjustmentKind::Levels(levels) => levels.apply_pixel_direct(pixel),
            AdjustmentKind::BrightnessContrast { brightness, contrast } => {
                let factor = if contrast.is_finite() {
                    (1.0 + contrast).max(0.0)
                } else {
                    1.0
                };
                let b_val = if brightness.is_finite() {
                    *brightness
                } else {
                    0.0
                };
                let offset = 127.5 * (1.0 - factor) + b_val * 255.0;
                let nr = round_clamp_u8(r as f32 * factor + offset);
                let ng = round_clamp_u8(g as f32 * factor + offset);
                let nb = round_clamp_u8(b as f32 * factor + offset);
                pack_argb(a, nr, ng, nb)
            }
            AdjustmentKind::HueSaturationLightness { hue, saturation, lightness } => {
                let h_offset = if hue.is_finite() { *hue } else { 0.0 };
                let s_factor = if saturation.is_finite() { *saturation } else { 0.0 };
                let l_offset = if lightness.is_finite() { *lightness } else { 0.0 };
                let (h, s, l) = rgb_to_hsl(r, g, b);
                let h_off = HueSatAdjustment::normalized_hue_offset(h_offset);
                let mut new_h = h + h_off;
                if new_h >= 360.0 {
                    new_h -= 360.0;
                }
                let new_s = (s * (1.0 + s_factor)).clamp(0.0, 1.0);
                let new_l = (l + l_offset).clamp(0.0, 1.0);
                let (out_r, out_g, out_b) = hsl_to_rgb_unit_h(new_h, new_s, new_l);
                pack_argb(a, out_r, out_g, out_b)
            }
            AdjustmentKind::Invert => pixel ^ 0x00FF_FFFF,
            AdjustmentKind::Posterize { levels } => {
                let nm1 = ((*levels).max(2) - 1) as f32;
                let step = 255.0 / nm1;
                let inv_step = nm1 / 255.0;
                let map = |c: u8| -> u8 {
                    let bucket = ((c as f32 * inv_step) + 0.5) as u32 as f32;
                    round_clamp_u8(bucket * step)
                };
                pack_argb(a, map(r), map(g), map(b))
            }
            AdjustmentKind::Threshold { cutoff } => {
                let lum = ((r as u32 * 77 + g as u32 * 150 + b as u32 * 29) >> 8) as u8;
                let val = if lum >= *cutoff { 255 } else { 0 };
                pack_argb(a, val, val, val)
            }
            AdjustmentKind::Desaturate => {
                let lum = ((r as u32 * 77 + g as u32 * 150 + b as u32 * 29) >> 8) as u8;
                pack_argb(a, lum, lum, lum)
            }
            AdjustmentKind::Sepia => {
                let (nr, ng, nb) = sepia_rgb(r, g, b);
                pack_argb(a, nr, ng, nb)
            }
        }
    }

    /// Automatically computes an optimal Levels adjustment from image pixels.
    pub fn auto_levels(pixels: &[u32]) -> Levels {
        let mut min_c = 255u8;
        let mut max_c = 0u8;
        for &p in pixels {
            if (p >> 24) != 0 {
                let r = ((p >> 16) & 0xFF) as u8;
                let g = ((p >> 8) & 0xFF) as u8;
                let b = (p & 0xFF) as u8;
                let lo = r.min(g).min(b);
                let hi = r.max(g).max(b);
                if lo < min_c {
                    min_c = lo;
                }
                if hi > max_c {
                    max_c = hi;
                }
                if min_c == 0 && max_c == 255 {
                    break;
                }
            }
        }
        Levels {
            in_black: min_c,
            in_white: if max_c > min_c { max_c } else { 255 },
            gamma_fp: 1.0,
            out_black: 0,
            out_white: 255,
        }
    }

    pub fn apply_to_slice(&self, pixels: &mut [u32], width: usize, mask: Option<&SelectionMask>) {
        if width == 0 || pixels.is_empty() {
            return;
        }

        match self {
            AdjustmentKind::Curves(curves) => {
                let (lut_r, lut_g, lut_b) = curves.build_composed_luts();
                apply_slice_op(pixels, width, mask, |p| {
                    (p & 0xFF00_0000)
                        | ((lut_r[((p >> 16) & 0xFF) as usize] as u32) << 16)
                        | ((lut_g[((p >> 8) & 0xFF) as usize] as u32) << 8)
                        | (lut_b[(p & 0xFF) as usize] as u32)
                });
            }
            AdjustmentKind::Levels(levels) => {
                let lut = levels.build_lut();
                apply_slice_op(pixels, width, mask, |p| {
                    (p & 0xFF00_0000)
                        | ((lut[((p >> 16) & 0xFF) as usize] as u32) << 16)
                        | ((lut[((p >> 8) & 0xFF) as usize] as u32) << 8)
                        | (lut[(p & 0xFF) as usize] as u32)
                });
            }
            AdjustmentKind::BrightnessContrast { brightness, contrast } => {
                let lut = build_brightness_contrast_lut(*brightness, *contrast);
                apply_slice_op(pixels, width, mask, |p| {
                    (p & 0xFF00_0000)
                        | ((lut[((p >> 16) & 0xFF) as usize] as u32) << 16)
                        | ((lut[((p >> 8) & 0xFF) as usize] as u32) << 8)
                        | (lut[(p & 0xFF) as usize] as u32)
                });
            }
            AdjustmentKind::Posterize { levels } => {
                let lut = build_posterize_lut(*levels);
                apply_slice_op(pixels, width, mask, |p| {
                    (p & 0xFF00_0000)
                        | ((lut[((p >> 16) & 0xFF) as usize] as u32) << 16)
                        | ((lut[((p >> 8) & 0xFF) as usize] as u32) << 8)
                        | (lut[(p & 0xFF) as usize] as u32)
                });
            }
            AdjustmentKind::Invert => {
                apply_slice_op(pixels, width, mask, |p| p ^ 0x00FF_FFFF);
            }
            AdjustmentKind::Threshold { cutoff } => {
                let cutoff_u32 = *cutoff as u32;
                apply_slice_op(pixels, width, mask, |p| {
                    let r = (p >> 16) & 0xFF;
                    let g = (p >> 8) & 0xFF;
                    let b = p & 0xFF;
                    let lum = (r * 77 + g * 150 + b * 29) >> 8;
                    let rgb = if lum >= cutoff_u32 { 0x00FF_FFFF } else { 0 };
                    (p & 0xFF00_0000) | rgb
                });
            }
            AdjustmentKind::Desaturate => {
                apply_slice_op(pixels, width, mask, |p| {
                    let r = (p >> 16) & 0xFF;
                    let g = (p >> 8) & 0xFF;
                    let b = p & 0xFF;
                    let lum = (r * 77 + g * 150 + b * 29) >> 8;
                    (p & 0xFF00_0000) | (lum * 0x01_0101)
                });
            }
            AdjustmentKind::Sepia => {
                apply_slice_op(pixels, width, mask, |p| {
                    let r = ((p >> 16) & 0xFF) as u8;
                    let g = ((p >> 8) & 0xFF) as u8;
                    let b = (p & 0xFF) as u8;
                    let (nr, ng, nb) = sepia_rgb(r, g, b);
                    (p & 0xFF00_0000) | ((nr as u32) << 16) | ((ng as u32) << 8) | (nb as u32)
                });
            }
            AdjustmentKind::HueSaturation(hs) => {
                if hs.colorize {
                    let lut = hs.build_colorize_lut511();
                    apply_slice_op(pixels, width, mask, |p| {
                        let r = ((p >> 16) & 0xFF) as u8;
                        let g = ((p >> 8) & 0xFF) as u8;
                        let b = (p & 0xFF) as u8;
                        let sum = (r.max(g).max(b) as usize) + (r.min(g).min(b) as usize);
                        (p & 0xFF00_0000) | lut[sum]
                    });
                } else if hs.hue_deg == 0 && hs.saturation_pct == 0 && hs.lightness_pct == 0 {
                    return;
                } else if hs.saturation_pct <= -100 {
                    let lut = hs.build_desaturated_lut511();
                    apply_slice_op(pixels, width, mask, |p| {
                        let r = ((p >> 16) & 0xFF) as u8;
                        let g = ((p >> 8) & 0xFF) as u8;
                        let b = (p & 0xFF) as u8;
                        let sum = (r.max(g).max(b) as usize) + (r.min(g).min(b) as usize);
                        (p & 0xFF00_0000) | lut[sum]
                    });
                } else {
                    let h_off = HueSatAdjustment::normalized_hue_offset(hs.hue_deg as f32);
                    let sat_pos = hs.saturation_pct >= 0;
                    let sat_f = hs.saturation_pct as f32 * 0.01;
                    let sat_scale = 1.0 + sat_f;
                    let light_pos = hs.lightness_pct >= 0;
                    let light_f = hs.lightness_pct as f32 * 0.01;
                    let light_scale = 1.0 + light_f;

                    apply_slice_op(pixels, width, mask, |p| {
                        let r = ((p >> 16) & 0xFF) as u8;
                        let g = ((p >> 8) & 0xFF) as u8;
                        let b = (p & 0xFF) as u8;
                        let (h, s, l) = rgb_to_hsl(r, g, b);
                        let mut h_out = h + h_off;
                        if h_out >= 360.0 {
                            h_out -= 360.0;
                        }
                        let s_out = if sat_pos {
                            (s + (1.0 - s) * sat_f).clamp(0.0, 1.0)
                        } else {
                            (s * sat_scale).clamp(0.0, 1.0)
                        };
                        let l_out = if light_pos {
                            (l + (1.0 - l) * light_f).clamp(0.0, 1.0)
                        } else {
                            (l * light_scale).clamp(0.0, 1.0)
                        };
                        let (nr, ng, nb) = hsl_to_rgb_unit_h(h_out, s_out, l_out);
                        (p & 0xFF00_0000) | ((nr as u32) << 16) | ((ng as u32) << 8) | (nb as u32)
                    });
                }
            }
            AdjustmentKind::HueSaturationLightness { hue, saturation, lightness } => {
                let h_offset = if hue.is_finite() { *hue } else { 0.0 };
                let s_factor = if saturation.is_finite() { *saturation } else { 0.0 };
                let l_offset = if lightness.is_finite() { *lightness } else { 0.0 };
                if h_offset == 0.0 && s_factor == 0.0 && l_offset == 0.0 {
                    return;
                }
                let s_mul = 1.0 + s_factor;
                if s_mul <= 0.0 {
                    let mut lut = [0u32; 511];
                    for sum in 0..=510usize {
                        let l = ((sum as f32) * INV_510 + l_offset).clamp(0.0, 1.0);
                        let v = round_clamp_u8(l * 255.0) as u32;
                        lut[sum] = (v << 16) | (v << 8) | v;
                    }
                    apply_slice_op(pixels, width, mask, |p| {
                        let r = ((p >> 16) & 0xFF) as u8;
                        let g = ((p >> 8) & 0xFF) as u8;
                        let b = (p & 0xFF) as u8;
                        let sum = (r.max(g).max(b) as usize) + (r.min(g).min(b) as usize);
                        (p & 0xFF00_0000) | lut[sum]
                    });
                } else {
                    let h_off = HueSatAdjustment::normalized_hue_offset(h_offset);
                    apply_slice_op(pixels, width, mask, |p| {
                        let r = ((p >> 16) & 0xFF) as u8;
                        let g = ((p >> 8) & 0xFF) as u8;
                        let b = (p & 0xFF) as u8;
                        let (h, s, l) = rgb_to_hsl(r, g, b);
                        let mut new_h = h + h_off;
                        if new_h >= 360.0 {
                            new_h -= 360.0;
                        }
                        let new_s = (s * s_mul).clamp(0.0, 1.0);
                        let new_l = (l + l_offset).clamp(0.0, 1.0);
                        let (nr, ng, nb) = hsl_to_rgb_unit_h(new_h, new_s, new_l);
                        (p & 0xFF00_0000) | ((nr as u32) << 16) | ((ng as u32) << 8) | (nb as u32)
                    });
                }
            }
        }
    }
}

/// Automatically computes an optimal Levels adjustment from image pixels.
pub fn auto_levels(pixels: &[u32]) -> Levels {
    AdjustmentKind::auto_levels(pixels)
}

#[inline]
pub fn rgb_to_hsl(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let sum = (max as u32) + (min as u32);
    let l = (sum as f32) * INV_510;
    let delta = max - min;
    if delta == 0 {
        return (0.0, 0.0, l);
    }

    let df = delta as f32;
    let denom = if sum < 255 { sum } else { 510 - sum };
    let s = df * INV_U8[denom as usize];

    let inv_d = INV_U8[delta as usize];
    let mut h = if max == r {
        (g as i32 - b as i32) as f32 * inv_d
    } else if max == g {
        2.0 + (b as i32 - r as i32) as f32 * inv_d
    } else {
        4.0 + (r as i32 - g as i32) as f32 * inv_d
    };

    h *= 60.0;
    if h < 0.0 {
        h += 360.0;
    }

    (h, s, l)
}

#[inline(always)]
fn hsl_to_rgb_unit_h(h: f32, s: f32, l: f32) -> (u8, u8, u8) {
    if s == 0.0 {
        let val = round_clamp_u8(l * 255.0);
        return (val, val, val);
    }

    let c = (1.0 - fabs_f32(2.0 * l - 1.0)) * s;
    let h_prime = h * INV_60;
    let sector = h_prime as u32;
    let frac = h_prime - (sector as f32);
    let x = if (sector & 1) == 0 {
        c * frac
    } else {
        c * (1.0 - frac)
    };
    let m = l - c * 0.5;

    let (r1, g1, b1) = match sector {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };

    (
        round_clamp_u8((r1 + m) * 255.0),
        round_clamp_u8((g1 + m) * 255.0),
        round_clamp_u8((b1 + m) * 255.0),
    )
}

#[inline]
pub fn hsl_to_rgb(h: f32, s: f32, l: f32) -> (u8, u8, u8) {
    if (0.0..360.0).contains(&h) {
        return hsl_to_rgb_unit_h(h, s, l);
    }

    if s == 0.0 {
        let val = libm::roundf(l * 255.0).clamp(0.0, 255.0) as u8;
        return (val, val, val);
    }

    let c = (1.0 - fabs_f32(2.0 * l - 1.0)) * s;
    let h_prime = h * INV_60;
    let x = c * (1.0 - fabs_f32((h_prime % 2.0) - 1.0));
    let m = l - c * 0.5;

    let (r1, g1, b1) = if (0.0..1.0).contains(&h_prime) {
        (c, x, 0.0)
    } else if (1.0..2.0).contains(&h_prime) {
        (x, c, 0.0)
    } else if (2.0..3.0).contains(&h_prime) {
        (0.0, c, x)
    } else if (3.0..4.0).contains(&h_prime) {
        (0.0, x, c)
    } else if (4.0..5.0).contains(&h_prime) {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };

    (
        round_clamp_u8((r1 + m) * 255.0),
        round_clamp_u8((g1 + m) * 255.0),
        round_clamp_u8((b1 + m) * 255.0),
    )
}
