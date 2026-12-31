// SPDX-License-Identifier: GPL-3.0-only
//! Colour management: scene-linear [`Image`] to display sRGB bytes through a
//! view transform (Blender's list), a look, exposure and gamma.
use crate::scene::Image;

/// How scene-linear colour is mapped to the display (Blender's "View Transform").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewTransform {
    /// Plain sRGB transfer, clipping at 1.
    #[default]
    Standard,
    /// Per-channel log encoding with a filmic S-curve (an approximation of
    /// Blender's Filmic: 16.5 stops around middle grey).
    Filmic,
    /// AgX-style log encoding plus a sigmoid: highlights roll off and
    /// desaturate gracefully instead of clipping.
    AgX,
    /// The Khronos PBR Neutral tone mapper (keeps base colours exact up to 0.8).
    KhronosPbrNeutral,
    /// Exposure bands in false colours, for judging lighting.
    FalseColor,
    /// No transform at all: linear values written as they are.
    Raw,
}

impl ViewTransform {
    pub const ALL: [ViewTransform; 6] = [ViewTransform::Standard, ViewTransform::KhronosPbrNeutral, ViewTransform::AgX, ViewTransform::Filmic, ViewTransform::FalseColor, ViewTransform::Raw];
    pub fn label(self) -> &'static str {
        match self {
            ViewTransform::Standard => "Standard",
            ViewTransform::Filmic => "Filmic",
            ViewTransform::AgX => "AgX",
            ViewTransform::KhronosPbrNeutral => "Khronos PBR Neutral",
            ViewTransform::FalseColor => "False Color",
            ViewTransform::Raw => "Raw",
        }
    }
    pub fn from_label(s: &str) -> Option<ViewTransform> {
        ViewTransform::ALL.into_iter().find(|v| v.label() == s)
    }
}

/// Looks (Blender's AgX and Filmic look list), applied with the view transform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Look {
    #[default]
    None,
    Punchy,
    Greyscale,
    VeryHighContrast,
    HighContrast,
    MediumHighContrast,
    BaseContrast,
    MediumLowContrast,
    LowContrast,
    VeryLowContrast,
}

impl Look {
    pub const ALL: [Look; 10] = [
        Look::None,
        Look::Punchy,
        Look::Greyscale,
        Look::VeryHighContrast,
        Look::HighContrast,
        Look::MediumHighContrast,
        Look::BaseContrast,
        Look::MediumLowContrast,
        Look::LowContrast,
        Look::VeryLowContrast,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Look::None => "None",
            Look::Punchy => "Punchy",
            Look::Greyscale => "Greyscale",
            Look::VeryHighContrast => "Very High Contrast",
            Look::HighContrast => "High Contrast",
            Look::MediumHighContrast => "Medium High Contrast",
            Look::BaseContrast => "Base Contrast",
            Look::MediumLowContrast => "Medium Low Contrast",
            Look::LowContrast => "Low Contrast",
            Look::VeryLowContrast => "Very Low Contrast",
        }
    }
    pub fn from_label(s: &str) -> Option<Look> {
        Look::ALL.into_iter().find(|v| v.label() == s)
    }
    /// Contrast scale around middle grey in log space.
    fn contrast(self) -> f32 {
        match self {
            Look::VeryHighContrast => 1.57,
            Look::HighContrast => 1.4,
            Look::MediumHighContrast => 1.2,
            Look::MediumLowContrast => 0.9,
            Look::LowContrast => 0.8,
            Look::VeryLowContrast => 0.7,
            _ => 1.0,
        }
    }
}

/// Blender's Color Management panel (display device sRGB).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorManagement {
    pub view: ViewTransform,
    pub look: Look,
    /// Stops.
    pub exposure: f32,
    pub gamma: f32,
}

impl Default for ColorManagement {
    fn default() -> Self {
        ColorManagement { view: ViewTransform::AgX, look: Look::None, exposure: 0.0, gamma: 1.0 }
    }
}

use std::sync::OnceLock;

/// Degree-6 minimax polynomial for `m^(5/12)` (`1/2.4`) on `m in [1, 2)`,
/// evaluated in `t = m - 1` via Estrin's scheme (depth 3). Max abs error < 3.1e-7.
#[inline]
fn poly_pow_inv24_mant(m: f32) -> f32 {
    let t = m - 1.0;
    let t2 = t * t;
    let t4 = t2 * t2;
    let p01 = 4.166_465_4e-1_f32 * t + 1.000_000_2;
    let p23 = 6.172_410_4e-2_f32 * t - 1.211_721_8e-1;
    let p45 = 1.363_336_6e-2_f32 * t - 3.319_370_7e-2;
    let p0123 = p23 * t2 + p01;
    let p456 = -2.798_654_6e-3_f32 * t2 + p45;
    p456 * t4 + p0123
}

/// Degree-6 minimax polynomial for `m^(2/5)` (`0.4`) on `m in [1, 2)`,
/// evaluated in `t = m - 1` via Estrin's scheme (depth 3). Max abs error < 3.1e-7.
#[inline]
fn poly_pow_2_5_mant(m: f32) -> f32 {
    let t = m - 1.0;
    let t2 = t * t;
    let t4 = t2 * t2;
    let p01 = 3.999_796_8e-1_f32 * t + 1.000_000_2;
    let p23 = 6.155_867_1e-2_f32 * t - 1.196_407_4e-1;
    let p45 = 1.370_554_8e-2_f32 * t - 3.327_810_0e-2;
    let p0123 = p23 * t2 + p01;
    let p456 = -2.817_535_1e-3_f32 * t2 + p45;
    p456 * t4 + p0123
}

/// `2^((e - 127) * 5/12)` for exponents `e = 118..=127` (covers `(0.0031308, 1.0]`).
const SRGB_ENC_EXP: [f32; 10] = [
    7.432_544_5e-2, 9.921_256_6e-2, 1.324_328_9e-1, 1.767_767_0e-1, 2.359_685_8e-1,
    3.149_802_6e-1, 4.204_482_1e-1, 5.612_310_2e-1, 7.491_535_4e-1, 1.0,
];

/// `2^((e - 127) * 2.4)` for exponents `e = 123..=127` (covers `(0.09047, 1.0]`).
const SRGB_DEC_EXP: [f32; 5] = [1.288_581_9e-3, 6.801_176_3e-3, 3.589_682_4e-2, 1.894_645_7e-1, 1.0];

/// Exact packed lookup table for `(srgb_encode(c).clamp(0, 1) * 255 + 0.5) as u8`
/// over IEEE-754 exponent+top-mantissa buckets `hi = bits >> 16` in `0x3b50..0x3f7f`.
/// Each bucket contains at most one rounding threshold (`thr_lo` in bits `8..32`,
/// `base` in bits `0..8`; `0x1_0000 << 8` marks threshold-free buckets).
const SRGB_U8_MIN_HI: u32 = 0x3b50;
const SRGB_U8_MAX_HI: u32 = 0x3f7f;
const SRGB_U8_LEN: usize = (SRGB_U8_MAX_HI - SRGB_U8_MIN_HI) as usize;

fn srgb_u8_lut() -> &'static [u32; SRGB_U8_LEN] {
    static LUT: OnceLock<[u32; SRGB_U8_LEN]> = OnceLock::new();
    LUT.get_or_init(|| {
        let ref_byte = |c: f32| {
            let v = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
            (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        };
        let mut thr = [0u32; 256];
        let max_b = 1.0f32.to_bits();
        for k in 1..=255usize {
            let mut lo = thr[k - 1];
            let mut hi = max_b;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if ref_byte(f32::from_bits(mid)) >= k as u8 {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            thr[k] = lo;
        }
        let mut k = 11usize;
        let mut lut = [0u32; SRGB_U8_LEN];
        for hi in SRGB_U8_MIN_HI..SRGB_U8_MAX_HI {
            let base = (k - 1) as u32;
            let thr_lo = if k <= 255 && (thr[k] >> 16) == hi {
                let lo = thr[k] & 0xffff;
                k += 1;
                lo
            } else {
                0x1_0000
            };
            lut[(hi - SRGB_U8_MIN_HI) as usize] = base | (thr_lo << 8);
        }
        lut
    })
}

/// Exact `linear -> sRGB8` for a pre-sanitized value where non-finite maps to `0`.
#[inline]
fn linear_to_srgb8_display(lut: &[u32; SRGB_U8_LEN], c: f32) -> u8 {
    let bits = c.to_bits();
    let hi = bits >> 16;
    if hi >= SRGB_U8_MIN_HI && hi < SRGB_U8_MAX_HI {
        let e = lut[(hi - SRGB_U8_MIN_HI) as usize];
        return (e as u8) + u8::from((bits & 0xffff) >= (e >> 8));
    }
    if !c.is_finite() {
        0
    } else if c >= f32::from_bits(SRGB_U8_MAX_HI << 16) {
        255
    } else if c > 0.003_130_8 {
        10
    } else if c > 0.0 {
        (c * 12.92 * 255.0 + 0.5) as u8
    } else {
        0
    }
}

/// Exact `linear -> sRGB8` where `+inf` (e.g. from `finite * gain` overflow) clamps to `255`.
#[inline]
fn linear_to_srgb8_clamped(lut: &[u32; SRGB_U8_LEN], c: f32) -> u8 {
    let bits = c.to_bits();
    let hi = bits >> 16;
    if hi >= SRGB_U8_MIN_HI && hi < SRGB_U8_MAX_HI {
        let e = lut[(hi - SRGB_U8_MIN_HI) as usize];
        return (e as u8) + u8::from((bits & 0xffff) >= (e >> 8));
    }
    if c >= f32::from_bits(SRGB_U8_MAX_HI << 16) {
        255
    } else if c > 0.003_130_8 {
        10
    } else if c > 0.0 {
        (c * 12.92 * 255.0 + 0.5) as u8
    } else {
        0
    }
}

/// sRGB transfer function (linear 0..1 to encoded 0..1).
#[inline]
pub fn srgb_encode(c: f32) -> f32 {
    if c.is_nan() {
        return c;
    }
    if c <= 0.003_130_8 {
        return if c <= 0.0 { 0.0 } else { c * 12.92 };
    }
    if c >= 1.0 {
        return 1.0;
    }
    let bits = c.to_bits();
    let e = ((bits >> 23) & 0xff) as usize;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    1.055 * (poly_pow_inv24_mant(m) * SRGB_ENC_EXP[e.wrapping_sub(118).min(9)]) - 0.055
}

/// Inverse sRGB transfer function.
#[inline]
pub fn srgb_decode(c: f32) -> f32 {
    if c.is_nan() {
        return c;
    }
    if c <= 0.040_45 {
        return if c <= 0.0 { 0.0 } else { c * (1.0 / 12.92) };
    }
    if c >= 1.0 {
        return 1.0;
    }
    let x = (c + 0.055) * (1.0 / 1.055);
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as usize;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    (m * m) * poly_pow_2_5_mant(m) * SRGB_DEC_EXP[e.wrapping_sub(123).min(4)]
}

/// RGBA8 with the Standard view transform.
pub fn to_srgb8(img: &Image) -> Vec<u8> {
    to_srgb8_with(img, ViewTransform::Standard, 0.0)
}

/// RGBA8 with a view transform and an exposure in stops. Alpha is kept linear.
pub fn to_srgb8_with(img: &Image, view: ViewTransform, exposure: f32) -> Vec<u8> {
    to_display8(img, &ColorManagement { view, look: Look::None, exposure, gamma: 1.0 })
}

#[inline]
fn to_byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// RGBA8 through the full colour management. Alpha is kept linear.
pub fn to_display8(img: &Image, cm: &ColorManagement) -> Vec<u8> {
    let mut out = vec![0u8; img.pixels.len() * 4];
    // Every pixel is independent (log curves and matrices): split the image
    // over the cores, as the progressive views tone-map every sample.
    const CHUNK: usize = 16 * 1024;
    let threads = if img.pixels.len() >= 2 * CHUNK { super::resolve_threads(0) } else { 1 };
    let exp_finite = cm.exposure.is_finite();
    let gain = if exp_finite { cm.exposure.exp2() } else { 1.0 };
    let plain = cm.look == Look::None && cm.gamma == 1.0;
    let pairs = out.chunks_mut(CHUNK * 4).zip(img.pixels.chunks(CHUNK));

    if plain {
        match cm.view {
            ViewTransform::Standard => {
                let lut = srgb_u8_lut();
                if gain == 1.0 {
                    super::parallel_for_each(pairs, threads, |(o, px)| {
                        for (q, p) in o.chunks_exact_mut(4).zip(px) {
                            q[0] = linear_to_srgb8_display(lut, p[0]);
                            q[1] = linear_to_srgb8_display(lut, p[1]);
                            q[2] = linear_to_srgb8_display(lut, p[2]);
                            q[3] = to_byte(p[3]);
                        }
                    });
                } else {
                    super::parallel_for_each(pairs, threads, |(o, px)| {
                        for (q, p) in o.chunks_exact_mut(4).zip(px) {
                            q[0] = if p[0].is_finite() { linear_to_srgb8_clamped(lut, p[0] * gain) } else { 0 };
                            q[1] = if p[1].is_finite() { linear_to_srgb8_clamped(lut, p[1] * gain) } else { 0 };
                            q[2] = if p[2].is_finite() { linear_to_srgb8_clamped(lut, p[2] * gain) } else { 0 };
                            q[3] = to_byte(p[3]);
                        }
                    });
                }
                return out;
            }
            ViewTransform::KhronosPbrNeutral => {
                let lut = srgb_u8_lut();
                super::parallel_for_each(pairs, threads, |(o, px)| {
                    for (q, p) in o.chunks_exact_mut(4).zip(px) {
                        let rgb = [
                            if p[0].is_finite() { (p[0] * gain).max(0.0) } else { 0.0 },
                            if p[1].is_finite() { (p[1] * gain).max(0.0) } else { 0.0 },
                            if p[2].is_finite() { (p[2] * gain).max(0.0) } else { 0.0 },
                        ];
                        let n = pbr_neutral(rgb);
                        q[0] = linear_to_srgb8_clamped(lut, n[0]);
                        q[1] = linear_to_srgb8_clamped(lut, n[1]);
                        q[2] = linear_to_srgb8_clamped(lut, n[2]);
                        q[3] = to_byte(p[3]);
                    }
                });
                return out;
            }
            ViewTransform::AgX if exp_finite => {
                super::parallel_for_each(pairs, threads, |(o, px)| {
                    for (q, p) in o.chunks_exact_mut(4).zip(px) {
                        let rgb = [
                            if p[0].is_finite() { (p[0] * gain).max(0.0) } else { 0.0 },
                            if p[1].is_finite() { (p[1] * gain).max(0.0) } else { 0.0 },
                            if p[2].is_finite() { (p[2] * gain).max(0.0) } else { 0.0 },
                        ];
                        let v = mul(&AGX_IN, rgb);
                        let d = mul(&AGX_OUT, [curve_fast(v[0]), curve_fast(v[1]), curve_fast(v[2])]);
                        q[0] = to_byte(d[0]);
                        q[1] = to_byte(d[1]);
                        q[2] = to_byte(d[2]);
                        q[3] = to_byte(p[3]);
                    }
                });
                return out;
            }
            ViewTransform::Filmic if exp_finite => {
                super::parallel_for_each(pairs, threads, |(o, px)| {
                    for (q, p) in o.chunks_exact_mut(4).zip(px) {
                        let r = if p[0].is_finite() { (p[0] * gain).max(0.0) } else { 0.0 };
                        let g = if p[1].is_finite() { (p[1] * gain).max(0.0) } else { 0.0 };
                        let b = if p[2].is_finite() { (p[2] * gain).max(0.0) } else { 0.0 };
                        q[0] = to_byte(curve_fast(r));
                        q[1] = to_byte(curve_fast(g));
                        q[2] = to_byte(curve_fast(b));
                        q[3] = to_byte(p[3]);
                    }
                });
                return out;
            }
            ViewTransform::Raw => {
                super::parallel_for_each(pairs, threads, |(o, px)| {
                    for (q, p) in o.chunks_exact_mut(4).zip(px) {
                        let r = if p[0].is_finite() { (p[0] * gain).max(0.0) } else { 0.0 };
                        let g = if p[1].is_finite() { (p[1] * gain).max(0.0) } else { 0.0 };
                        let b = if p[2].is_finite() { (p[2] * gain).max(0.0) } else { 0.0 };
                        q[0] = to_byte(r);
                        q[1] = to_byte(g);
                        q[2] = to_byte(b);
                        q[3] = to_byte(p[3]);
                    }
                });
                return out;
            }
            ViewTransform::FalseColor => {
                super::parallel_for_each(pairs, threads, |(o, px)| {
                    for (q, p) in o.chunks_exact_mut(4).zip(px) {
                        let rgb = [
                            if p[0].is_finite() { (p[0] * gain).max(0.0) } else { 0.0 },
                            if p[1].is_finite() { (p[1] * gain).max(0.0) } else { 0.0 },
                            if p[2].is_finite() { (p[2] * gain).max(0.0) } else { 0.0 },
                        ];
                        let d = false_color(lum(rgb));
                        q[0] = to_byte(d[0]);
                        q[1] = to_byte(d[1]);
                        q[2] = to_byte(d[2]);
                        q[3] = to_byte(p[3]);
                    }
                });
                return out;
            }
            _ => {}
        }
    }

    let contrast_k = cm.look.contrast();
    let inv_gamma = if cm.gamma.is_finite() && cm.gamma > 0.0 && cm.gamma != 1.0 { Some(1.0 / cm.gamma) } else { None };
    super::parallel_for_each(pairs, threads, |(o, px)| {
        for (q, p) in o.chunks_exact_mut(4).zip(px) {
            let d = display_hoisted(cm, gain, contrast_k, inv_gamma, [p[0], p[1], p[2]]);
            q[0] = to_byte(d[0]);
            q[1] = to_byte(d[1]);
            q[2] = to_byte(d[2]);
            q[3] = to_byte(p[3]);
        }
    });
    out
}

#[inline]
fn curve_fast(c: f32) -> f32 {
    const MIN_EV: f32 = -12.473_93;
    const MAX_EV: f32 = 4.026_069;
    sigmoid(((fast_log2_pos(c.max(1e-10)) - MIN_EV) / (MAX_EV - MIN_EV)).clamp(0.0, 1.0))
}

/// [`display`] for 8-bit output: the common AgX and Filmic views (no look,
/// no gamma) use a fast log2 that is exact to well under a code value.
#[cfg(test)]
#[inline]
fn display8(cm: &ColorManagement, rgb: [f32; 3]) -> [f32; 3] {
    let plain = cm.look == Look::None && cm.gamma == 1.0 && cm.exposure.is_finite();
    if !plain || !matches!(cm.view, ViewTransform::AgX | ViewTransform::Filmic) {
        return display(cm, rgb);
    }
    let gain = cm.exposure.exp2();
    let rgb = rgb.map(|c| if c.is_finite() { (c * gain).max(0.0) } else { 0.0 });
    if cm.view == ViewTransform::Filmic {
        return rgb.map(curve_fast);
    }
    let v = mul(&AGX_IN, rgb);
    mul(&AGX_OUT, v.map(curve_fast))
}

/// log2 of a positive, finite, normal `x` to about 1e-6: the exponent from
/// the bits and an odd series in s = (m - 1) / (m + 1) for the mantissa.
#[inline]
fn fast_log2_pos(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as i32;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let series = s * (2.0 + s2 * (2.0 / 3.0 + s2 * (2.0 / 5.0 + s2 * (2.0 / 7.0 + s2 * (2.0 / 9.0)))));
    (e - 127) as f32 + series * core::f32::consts::LOG2_E
}

#[cfg(test)]
#[inline]
fn fast_log2(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as i32;
    if e == 0 || e == 0xff {
        return x.log2();
    }
    fast_log2_pos(x)
}

fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// One scene-linear colour to display-encoded 0..1.
pub fn display(cm: &ColorManagement, rgb: [f32; 3]) -> [f32; 3] {
    let gain = if cm.exposure.is_finite() { cm.exposure.exp2() } else { 1.0 };
    let contrast_k = cm.look.contrast();
    let inv_gamma = if cm.gamma.is_finite() && cm.gamma > 0.0 && cm.gamma != 1.0 { Some(1.0 / cm.gamma) } else { None };
    display_hoisted(cm, gain, contrast_k, inv_gamma, rgb)
}

#[inline]
fn display_hoisted(cm: &ColorManagement, gain: f32, k: f32, inv_gamma: Option<f32>, rgb: [f32; 3]) -> [f32; 3] {
    let mut rgb = rgb.map(|c| if c.is_finite() { (c * gain).max(0.0) } else { 0.0 });
    // Contrast looks: scale log exposure around middle grey.
    if k != 1.0 && cm.view != ViewTransform::Raw && cm.view != ViewTransform::FalseColor {
        rgb = rgb.map(|c| if c > 0.0 { 0.18 * (c / 0.18).powf(k) } else { 0.0 });
    }
    let mut d = match cm.view {
        ViewTransform::Standard => rgb.map(srgb_encode),
        ViewTransform::Filmic => rgb.map(|c| sigmoid(log_encode(c))),
        ViewTransform::AgX => agx(rgb),
        ViewTransform::KhronosPbrNeutral => pbr_neutral(rgb).map(srgb_encode),
        ViewTransform::FalseColor => false_color(lum(rgb)),
        ViewTransform::Raw => rgb,
    };
    match cm.look {
        Look::Punchy if cm.view != ViewTransform::Raw => {
            // ASC CDL power 1.35, saturation 1.4 (Blender's AgX Punchy).
            d = d.map(|c| c.clamp(0.0, 1.0).powf(1.35));
            let l = lum(d);
            d = d.map(|c| l + (c - l) * 1.4);
        }
        Look::Greyscale => {
            let l = lum(d);
            d = [l; 3];
        }
        _ => {}
    }
    if let Some(ig) = inv_gamma {
        d = d.map(|c| c.clamp(0.0, 1.0).powf(ig));
    }
    d
}

/// Log2 encoding over [-12.47, 4.03] EV (16.5 stops, middle grey at 0.606).
fn log_encode(c: f32) -> f32 {
    const MIN_EV: f32 = -12.473_93;
    const MAX_EV: f32 = 4.026_069;
    ((c.max(1e-10).log2() - MIN_EV) / (MAX_EV - MIN_EV)).clamp(0.0, 1.0)
}

/// The AgX base contrast sigmoid (output display-encoded).
fn sigmoid(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.002_32
}

/// Columns of the AgX inset matrix and its outset inverse (Rec. 709).
const AGX_IN: [[f32; 3]; 3] = [[0.842_479_06, 0.042_328_24, 0.042_375_655], [0.078_433_6, 0.878_468_64, 0.078_433_6], [0.079_223_745, 0.079_166_13, 0.879_142_97]];
const AGX_OUT: [[f32; 3]; 3] = [[1.196_879, -0.052_896_85, -0.052_971_635], [-0.098_020_88, 1.151_903_1, -0.098_043_45], [-0.099_029_74, -0.098_961_18, 1.151_073_7]];

fn mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    let mut o = [0.0; 3];
    for (c, col) in m.iter().enumerate() {
        for r in 0..3 {
            o[r] += col[r] * v[c];
        }
    }
    o
}

/// AgX: inset, log2 encode, sigmoid, outset. The sigmoid output is already
/// display-encoded.
fn agx(rgb: [f32; 3]) -> [f32; 3] {
    let v = mul(&AGX_IN, rgb.map(|c| if c.is_finite() { c.max(0.0) } else { 0.0 }));
    mul(&AGX_OUT, v.map(|c| sigmoid(log_encode(c))))
}

/// Khronos PBR Neutral (linear in, linear out).
fn pbr_neutral(c: [f32; 3]) -> [f32; 3] {
    const START: f32 = 0.8 - 0.04;
    const DESAT: f32 = 0.15;
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let c = c.map(|v| v - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < START {
        return c;
    }
    let d = 1.0 - START;
    let new_peak = 1.0 - d * d / (peak + d - START);
    let c = c.map(|v| v * new_peak / peak);
    let g = 1.0 - 1.0 / (DESAT * (peak - new_peak) + 1.0);
    c.map(|v| v * (1.0 - g) + new_peak * g)
}

/// Exposure bands relative to middle grey (0.18), as display colours.
fn false_color(l: f32) -> [f32; 3] {
    let ev = if l > 0.0 { (l / 0.18).log2() } else { f32::NEG_INFINITY };
    const BANDS: [(f32, [f32; 3]); 9] = [
        (-10.0, [0.0, 0.0, 0.0]),
        (-7.0, [0.25, 0.0, 0.4]),
        (-4.0, [0.0, 0.0, 0.9]),
        (-2.0, [0.0, 0.6, 0.9]),
        (-0.5, [0.0, 0.7, 0.2]),
        (0.5, [0.5, 0.5, 0.5]),
        (2.0, [0.8, 0.85, 0.0]),
        (4.0, [1.0, 0.5, 0.0]),
        (6.5, [1.0, 0.0, 0.0]),
    ];
    for (top, col) in BANDS {
        if ev < top {
            return col;
        }
    }
    [1.0, 1.0, 1.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_round_trips_and_agx_is_monotone() {
        for i in 0..=10 {
            let c = i as f32 / 10.0;
            assert!((srgb_decode(srgb_encode(c)) - c).abs() < 1e-5);
        }
        let mut last = -1.0;
        for i in 0..40 {
            let v = agx([0.001 * 1.4f32.powi(i); 3])[1];
            assert!(v >= last - 1e-6);
            last = v;
        }
        assert!(agx([0.0; 3])[0] < 0.01 && agx([100.0; 3])[0] > 0.95);
    }

    #[test]
    fn view_transforms_behave() {
        let cm = |view| ColorManagement { view, look: Look::None, exposure: 0.0, gamma: 1.0 };
        // Raw passes linear values through.
        assert_eq!(display(&cm(ViewTransform::Raw), [0.25, 0.5, 2.0]), [0.25, 0.5, 2.0]);
        // PBR Neutral keeps mid colours (offset aside) and compresses highlights below 1.
        let n = pbr_neutral([0.5, 0.3, 0.2]);
        assert!((n[0] - 0.46).abs() < 1e-4);
        let hi = pbr_neutral([20.0, 20.0, 20.0]);
        assert!(hi[0] < 1.0 && hi[0] > 0.95);
        // Filmic and AgX map middle grey near the middle of the display range.
        for v in [ViewTransform::Filmic, ViewTransform::AgX] {
            let g = display(&cm(v), [0.18; 3])[1];
            assert!((0.35..0.65).contains(&g), "{v:?}: {g}");
            assert!(display(&cm(v), [1000.0; 3])[1] > 0.95);
        }
        // False colour: middle grey is grey, overexposure is white.
        assert_eq!(display(&cm(ViewTransform::FalseColor), [0.18; 3]), [0.5, 0.5, 0.5]);
        assert_eq!(display(&cm(ViewTransform::FalseColor), [1e4; 3]), [1.0, 1.0, 1.0]);
        // Exposure +1 doubles before the transform; gamma brightens.
        let a = display(&ColorManagement { exposure: 1.0, ..cm(ViewTransform::Raw) }, [0.25; 3]);
        assert_eq!(a, [0.5; 3]);
        let g = display(&ColorManagement { gamma: 2.0, ..cm(ViewTransform::Standard) }, [0.2; 3])[0];
        assert!(g > srgb_encode(0.2));
        // Looks: more contrast darkens shadows; greyscale has no chroma.
        let base = display(&cm(ViewTransform::AgX), [0.05; 3])[0];
        let hc = display(&ColorManagement { look: Look::HighContrast, ..cm(ViewTransform::AgX) }, [0.05; 3])[0];
        assert!(hc < base);
        let gr = display(&ColorManagement { look: Look::Greyscale, ..cm(ViewTransform::Standard) }, [0.8, 0.1, 0.1]);
        assert!((gr[0] - gr[1]).abs() < 1e-6 && (gr[1] - gr[2]).abs() < 1e-6);
    }
}

#[cfg(test)]
mod display8_tests {
    use super::*;

    #[test]
    fn fast_display_matches_display_to_a_code_value() {
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as i32;
        for view in [ViewTransform::AgX, ViewTransform::Filmic] {
            let cm = ColorManagement { view, ..ColorManagement::default() };
            let mut seed = 12345u32;
            let mut next = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / (1u32 << 24) as f32
            };
            for _ in 0..20000 {
                let rgb = [next() * next() * 20.0, next() * 3.0, next().powi(4) * 0.01];
                let (a, b) = (display(&cm, rgb), display8(&cm, rgb));
                for k in 0..3 {
                    assert!((byte(a[k]) - byte(b[k])).abs() <= 1, "{view:?} {rgb:?}: {a:?} vs {b:?}");
                }
            }
        }
        assert!((fast_log2(0.18) - 0.18f32.log2()).abs() < 1e-5);
    }
}
