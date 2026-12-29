// SPDX-License-Identifier: GPL-3.0-only
//! Gamma-correct blending of glyph coverage.
//!
//! Coverage says how much of a pixel the ink covers, which is a fraction of light,
//! not of sRGB code value. Mixing the sRGB bytes directly (what a plain alpha blend
//! does) makes dark text on a light background too thin and light text on a dark
//! background too heavy, and the weight changes with the theme. [`blend`] mixes in
//! linear light instead and then gives the coverage a little extra contrast,
//! more for dark ink than for light ink, the same correction DirectWrite and Skia
//! apply, so a word has one weight in both themes.
//!
//! Integer only, through the tables in `gamma_tables.rs`.
use crate::gamma_tables::{LINEAR_TO_SRGB, SRGB_TO_LINEAR};

/// Extra contrast for the darkest ink, in 1/256 (DirectWrite's "enhanced contrast").
pub const DARK_CONTRAST: i32 = 160;
/// Contrast for white ink: negative, because mixing in linear light already makes
/// light strokes on a dark ground heavier, and this takes that back.
pub const LIGHT_CONTRAST: i32 = -112;
/// Apple CoreText-style subtle stem-preserving lift for light ink on macOS Noir
/// dark backgrounds, in 1/256 (~7-9% positive coverage warmth instead of thinning).
pub const NOIR_LIGHT_CONTRAST: i32 = 20;

/// sRGB byte to linear light, 0..=4095.
#[inline]
pub fn to_linear(c: u8) -> u32 { SRGB_TO_LINEAR[c as usize] as u32 }

/// Linear light 0..=4095 to an sRGB byte.
#[inline]
pub fn to_srgb(v: u32) -> u8 { LINEAR_TO_SRGB[v.min(4095) as usize] }

/// Exact division-free `n / 255` for all `0 <= n <= 1_044_479` (covers `4095 * 255 + 127 = 1_044_352`;
/// in fact exact up to `16_843_008`).
#[inline(always)]
const fn div_255(n: u32) -> u32 {
    (((n as u64) * 0x0101_0102u64) >> 32) as u32
}

/// Exact division-free `n / 10_000` for all `0 <= n <= 40_950_000` (covers max Rec. 709 sum `4095 * 10_000`).
#[inline(always)]
const fn div_10000(n: u32) -> u32 {
    (((n as u64) * 0x01A3_6E2Fu64) >> 38) as u32
}

/// Exact division-free `n / 4095` for all `0 <= n <= 16_769_025` (covers `272 * 4095 = 1_113_840`
/// and every `0..=4095 * 4095` contrast product).
#[inline(always)]
const fn div_4095(n: u32) -> u32 {
    (((n as u64) * 0x0080_0801u64) >> 35) as u32
}

/// Relative luminance of `0xRRGGBB` in linear light, 0..=4095 (Rec. 709 weights).
#[inline]
pub fn luminance(rgb: u32) -> u32 {
    let ch = |s: u32| to_linear((rgb >> s) as u8);
    div_10000(ch(16) * 2126 + ch(8) * 7152 + ch(0) * 722)
}

/// The contrast for ink of `rgb`, in 1/256: dark ink is made heavier, light ink lighter.
#[inline]
pub fn contrast_for(rgb: u32) -> i32 {
    let lum = luminance(rgb);
    DARK_CONTRAST - div_4095((DARK_CONTRAST - LIGHT_CONTRAST) as u32 * lum) as i32
}

/// `coverage` with `k`/256 enhanced contrast: `a (1 + k) / (1 + k a)`. Keeps 0 and
/// 255; `k` above 0 raises partial coverage, below 0 lowers it (`k` > -256).
#[inline]
pub fn enhance(coverage: u8, k: i32) -> u8 {
    if k == 0 || coverage == 0 || coverage == 255 {
        return coverage;
    }
    let (a, k) = (coverage as i64, k.max(-255) as i64);
    (a * (256 + k) * 255 / (256 * 255 + k * a)).clamp(0, 255) as u8
}

/// Precomputed coverage-enhancement table for a constant contrast `k` (one per text run).
/// Callers blending runs with [`blend_with_lut`] trade the per-pixel 64-bit signed divide
/// for a single L1 byte load.
#[inline]
pub const fn enhance_lut(k: i32) -> [u8; 256] {
    let mut lut = [0u8; 256];
    if k == 0 {
        let mut i = 0usize;
        while i < 256 {
            lut[i] = i as u8;
            i += 1;
        }
        return lut;
    }
    let kc = if k < -255 { -255 } else { k } as i64;
    let num_k = (256 + kc) * 255;
    let mut i = 1usize;
    while i < 255 {
        let a = i as i64;
        let v = a * num_k / (256 * 255 + kc * a);
        lut[i] = if v < 0 { 0 } else if v > 255 { 255 } else { v } as u8;
        i += 1;
    }
    lut[255] = 255;
    lut
}

#[inline(always)]
fn mix_linear(fg: u32, bg: u32, a: u32) -> u32 {
    let inv = 255 - a;
    let mix = |s: u32| {
        let (f, b) = (to_linear((fg >> s) as u8), to_linear((bg >> s) as u8));
        (to_srgb(div_255(f * a + b * inv + 127)) as u32) << s
    };
    (fg & 0xFF00_0000) | mix(16) | mix(8) | mix(0)
}

/// `fg` ink over `bg` at `coverage`, mixed in linear light. Both are `0x..RRGGBB`;
/// the top byte of `fg` is kept, as the plain blends in Display and Weft keep it.
pub fn blend(fg: u32, bg: u32, coverage: u8) -> u32 {
    blend_with(fg, bg, coverage, contrast_for(fg))
}

/// [`blend`] with the contrast boost already worked out (one per run of text).
#[inline]
pub fn blend_with(fg: u32, bg: u32, coverage: u8, k: i32) -> u32 {
    if coverage == 255 { return fg; }
    if coverage == 0 { return (fg & 0xFF00_0000) | (bg & 0xFF_FFFF); }
    mix_linear(fg, bg, enhance(coverage, k) as u32)
}

/// [`blend_with`] using a precomputed [`enhance_lut`] table (1 L1 load, 0 divisions per pixel).
#[inline]
pub fn blend_with_lut(fg: u32, bg: u32, coverage: u8, lut: &[u8; 256]) -> u32 {
    if coverage == 255 { return fg; }
    if coverage == 0 { return (fg & 0xFF00_0000) | (bg & 0xFF_FFFF); }
    mix_linear(fg, bg, lut[coverage as usize] as u32)
}

/// CoreText-style contrast boost for humanized UI text (`fg` over `bg`):
/// dark ink on light backgrounds receives full `DARK_CONTRAST`; light ink on
/// dark Noir backgrounds receives a gentle positive lift (`NOIR_LIGHT_CONTRAST..36`)
/// instead of negative thinning so small stems keep warm, natural weight.
#[inline]
pub fn contrast_for_humanized(fg: u32, bg: u32) -> i32 {
    let lf = luminance(fg);
    let lb = luminance(bg);
    if lf <= lb {
        DARK_CONTRAST - div_4095((DARK_CONTRAST - NOIR_LIGHT_CONTRAST) as u32 * lf) as i32
    } else {
        NOIR_LIGHT_CONTRAST + div_4095((4095 - lb) * 16) as i32
    }
}

/// `fg` ink over `bg` at `coverage` in linear light with Apple CoreText-style
/// stem-preserving contrast (`contrast_for_humanized`).
pub fn blend_humanized(fg: u32, bg: u32, coverage: u8) -> u32 {
    blend_with(fg, bg, coverage, contrast_for_humanized(fg, bg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ends_are_exact_and_tables_round_trip() {
        assert_eq!(blend(0x00_102030, 0x00_f0e0d0, 255), 0x00_102030);
        assert_eq!(blend(0xff_102030, 0x00_f0e0d0, 0), 0xff_f0e0d0);
        for c in 0..=255u8 { assert_eq!(to_srgb(to_linear(c)), c); }
    }

    #[test]
    fn half_coverage_is_half_the_light_not_half_the_code() {
        // White over black at half coverage, no contrast: linear 0.5 is sRGB 188, not 128.
        assert_eq!(blend_with(0xffffff, 0x000000, 128, 0) & 0xff, 188);
        // Contrast makes dark ink on white heavier than the plain linear mix.
        let plain = blend_with(0x000000, 0xffffff, 128, 0) & 0xff;
        let tuned = blend(0x000000, 0xffffff, 128) & 0xff;
        assert!(tuned < plain, "{tuned} {plain}");
    }

    #[test]
    fn enhance_is_monotonic() {
        let mut last = 0;
        for a in 0..=255u8 { let e = enhance(a, DARK_CONTRAST); assert!(e >= last); assert!(e >= a); last = e; }
        assert_eq!(enhance(255, DARK_CONTRAST), 255);
    }

    #[test]
    fn noir_humanized_blend_preserves_light_stems_on_obsidian() {
        let k = contrast_for_humanized(0xF1_F5F9, 0x0B_0D12);
        assert!(k >= NOIR_LIGHT_CONTRAST && k > 0);
        assert_eq!(blend_humanized(0xF1_F5F9, 0x0B_0D12, 0), 0x0B_0D12);
        assert_eq!(blend_humanized(0xF1_F5F9, 0x0B_0D12, 255), 0xF1_F5F9);
        let legacy = blend(0xF1_F5F9, 0x0B_0D12, 128) & 0xFF;
        let noir = blend_humanized(0xF1_F5F9, 0x0B_0D12, 128) & 0xFF;
        assert!(noir > legacy, "noir {noir} should preserve more midtone weight than legacy {legacy}");
    }
}
