// SPDX-License-Identifier: GPL-3.0-only
//! macOS Noir Obsidian Glass UI primitives & typography helpers for pixel-buffer apps.
//!
//! Pure integer `#![no_std]` zero-alloc helpers operating on `0x00RRGGBB` pixel buffers.
//! Exports canonical [`NoirPalette`] (`CandyPalette` alias), `draw_noir_*` aliases for
//! [`crate::candy_ui`], plus higher-level macOS Noir widgets (soft drop shadows,
//! elevated glass cards, segmented controls, pill toggles, sidebar rows, search bars,
//! and Geist Medium / SemiBold linear-light text drawers when the `font` feature is on).

use crate::candy_ui::{
    blend_const_rgb_span, clip_rect, draw_candy_button, draw_candy_selection_row,
    draw_candy_surface,
};
pub use crate::candy_ui::{
    button_text_color, fill_rounded_rect, mix_rgb, rgb, ButtonState, ButtonStyle, CandyPalette,
    CandyPalette as NoirPalette,
};
use crate::{Mode, NoirAccent};

pub use crate::candy_ui::draw_candy_badge as draw_noir_badge;
pub use crate::candy_ui::draw_candy_button as draw_noir_button;
pub use crate::candy_ui::draw_candy_panel as draw_noir_panel;
pub use crate::candy_ui::draw_candy_selection_row as draw_noir_selection_row;
pub use crate::candy_ui::draw_candy_swatch as draw_noir_swatch;
pub use crate::candy_ui::draw_candy_tab as draw_noir_tab;
pub use crate::candy_ui::draw_candy_toggle as draw_noir_toggle;
pub use crate::candy_ui::draw_candy_toolbar as draw_noir_toolbar;

/// Pure integer floor square root (`#![no_std]`, zero `libm` dependency).
///
/// Seeds Newton-Raphson from `leading_zeros` (`1 << ((32 - lz + 1) / 2) >= isqrt(n)`),
/// converging in 1-3 iterations for every `u32` without overflow.
#[inline]
pub(crate) const fn isqrt_u32(n: u32) -> u32 {
    if n < 2 {
        return n;
    }
    let mut x = 1u32 << ((32 - n.leading_zeros() + 1) >> 1);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Pure integer floor square root for `u64` (seeded via `leading_zeros`, zero `libm`).
#[inline]
pub(crate) const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros() + 1) >> 1);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Pure integer floor square root for `u128` (seeded via `leading_zeros`, O(log log N), zero `libm`).
#[inline]
const fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) >> 1);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Draws a soft rounded macOS Noir drop shadow beneath rectangle `(x, y, w, h)`.
/// `spread` controls shadow blur radius in pixels, and `strength` (0..=255) sets peak opacity.
#[allow(clippy::too_many_arguments)]
pub fn draw_noir_shadow(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    spread: i32,
    strength: u8,
) {
    const SHADOW_COL: u32 = 0x0002_0305;
    const LUT_LEN: usize = 128;

    if w <= 0
        || h <= 0
        || spread <= 0
        || strength == 0
        || stride == 0
        || buf_h == 0
        || !stride.checked_mul(buf_h).is_some_and(|n| buf.len() >= n)
    {
        return;
    }
    let x64 = x as i64;
    let y64 = y as i64;
    let w64 = w as i64;
    let h64 = h as i64;
    let spread64 = spread as i64;
    let sy64 = y64 + (spread64 / 4).clamp(1, 3);
    let max_x = stride.min(i32::MAX as usize) as i64;
    let max_y = buf_h.min(i32::MAX as usize) as i64;
    let x0_64 = (x64 - spread64).max(0);
    let y0_64 = (sy64 - spread64).max(0);
    let x1_64 = (x64 + w64 + spread64).clamp(0, max_x);
    let y1_64 = (sy64 + h64 + spread64).clamp(0, max_y);
    if x0_64 >= x1_64 || y0_64 >= y1_64 {
        return;
    }
    let (y0, y1) = (y0_64 as i32, y1_64 as i32);

    let r = radius.clamp(0, w.min(h) / 2) as i64;
    let r2 = r * 2;
    let max_d = (spread64 * 2).max(1) as u64;
    let max_d_sq = max_d as u128 * max_d as u128;
    let str_u128 = strength as u128;

    // Precompute quadratic falloff LUT (eliminating per-pixel division for all typical spreads).
    let mut lut = [0u8; LUT_LEN];
    lut[0] = strength;
    let lut_fill = (max_d as usize).min(LUT_LEN);
    let mut d = 1usize;
    while d < lut_fill {
        let fall = (max_d - d as u64) as u128;
        let q = (fall * fall * str_u128) / max_d_sq;
        lut[d] = q.min(255) as u8;
        d += 1;
    }

    // Tighten effective outer distance when the entire falloff fits in the LUT, skipping
    // zero-alpha outer shadow pixels while preserving 0-LSB bit-exact output.
    let fits_lut = max_d <= LUT_LEN as u64;
    let eff_max_d = if fits_lut {
        let mut eff = max_d as usize;
        while eff > 1 && lut[eff - 1] == 0 {
            eff -= 1;
        }
        eff as u64
    } else {
        max_d
    };

    let falloff = |dist: i64| -> u8 {
        if dist <= 0 {
            strength
        } else if (dist as u64) < LUT_LEN as u64 {
            lut[dist as usize]
        } else if (dist as u64) < max_d {
            let fall = (max_d - dist as u64) as u128;
            ((fall * fall * str_u128) / max_d_sq).min(255) as u8
        } else {
            0
        }
    };

    let inner_x0 = (x64 + r).clamp(x0_64, x1_64) as i32;
    let inner_x1 = (x64 + w64 - r).clamp(inner_x0 as i64, x1_64) as i32;
    let inner_y0 = (sy64 + r).clamp(y0_64, y1_64) as i32;
    let inner_y1 = (sy64 + h64 - r).clamp(inner_y0 as i64, y1_64) as i32;

    let lim = (r2 as u64).saturating_add(eff_max_d);
    let lim_sq = (lim as u128) * (lim as u128);
    let solid = (r2 as u64).saturating_add(1);
    let solid_sq = (solid as u128) * (solid as u128);

    // 3x3 band decomposition: top & bottom bands blend straight center spans at constant
    // row alpha and restrict `isqrt` strictly to the curved corner rings.
    let draw_tb_row = |buf: &mut [u32], py: i32, dy: i64| {
        let dy_u64 = dy as u64;
        if dy_u64 >= lim {
            return;
        }
        let dy2_u128 = (dy_u64 as u128) * (dy_u64 as u128);
        let outer_rem = lim_sq - 1 - dy2_u128;
        let outer_s = if outer_rem <= u64::MAX as u128 {
            isqrt_u64(outer_rem as u64) as i64
        } else {
            isqrt_u128(outer_rem) as i64
        };
        let outer_half = (outer_s + 1) / 2;
        let inner_half = if dy2_u128 < solid_sq {
            let inner_rem = solid_sq - 1 - dy2_u128;
            let inner_s = if inner_rem <= u64::MAX as u128 {
                isqrt_u64(inner_rem as u64) as i64
            } else {
                isqrt_u128(inner_rem) as i64
            };
            (inner_s + 1) / 2
        } else {
            0
        };
        let lx_outer = (x64 + r - outer_half).clamp(x0_64, inner_x0 as i64) as i32;
        let lx_solid = (x64 + r - inner_half).clamp(lx_outer as i64, inner_x0 as i64) as i32;
        let rx_solid = (x64 + w64 - r + inner_half).clamp(inner_x1 as i64, x1_64) as i32;
        let rx_outer = (x64 + w64 - r + outer_half).clamp(rx_solid as i64, x1_64) as i32;
        let row = py as usize * stride;

        // Left corner curved shadow ring: incremental monotonic isqrt + zero-mul d2 update.
        if lx_outer < lx_solid {
            let slice = &mut buf[row + lx_outer as usize..row + lx_solid as usize];
            if fits_lut {
                let dy2_u64 = dy_u64 * dy_u64;
                let mut dx = (2 * (x64 + r - lx_outer as i64) - 1) as u64;
                let mut d2 = dx * dx + dy2_u64;
                let mut s = isqrt_u64(d2);
                let mut s_sq = s * s;
                for px in slice {
                    while s_sq > d2 {
                        s_sq -= 2 * s - 1;
                        s -= 1;
                    }
                    let dist = (s as i64 - r2) as usize;
                    let a = if dist < LUT_LEN { lut[dist] } else { 0 };
                    if a > 0 {
                        *px = mix_rgb(*px, SHADOW_COL, a);
                    }
                    if dx >= 2 {
                        d2 -= 4 * dx - 4;
                        dx -= 2;
                    }
                }
            } else {
                let mut dx = (2 * (x64 + r - lx_outer as i64) - 1) as u128;
                let mut d2 = dx * dx + dy2_u128;
                let mut s = isqrt_u128(d2);
                let mut s_sq = s * s;
                for px in slice {
                    while s_sq > d2 {
                        s_sq -= 2 * s - 1;
                        s -= 1;
                    }
                    let a = falloff(s as i64 - r2);
                    if a > 0 {
                        *px = mix_rgb(*px, SHADOW_COL, a);
                    }
                    if dx >= 2 {
                        d2 -= 4 * dx - 4;
                        dx -= 2;
                    }
                }
            }
        }

        // Solid interior (merged across corner solid + center when `dy <= r2`) or straight
        // horizontal edge shadow span (constant alpha across the whole span).
        if dy2_u128 < solid_sq {
            if lx_solid < rx_solid {
                blend_const_rgb_span(
                    &mut buf[row + lx_solid as usize..row + rx_solid as usize],
                    SHADOW_COL,
                    strength,
                );
            }
        } else if inner_x0 < inner_x1 {
            let a = falloff(dy - r2);
            if a > 0 {
                blend_const_rgb_span(
                    &mut buf[row + inner_x0 as usize..row + inner_x1 as usize],
                    SHADOW_COL,
                    a,
                );
            }
        }

        // Right corner curved shadow ring: incremental monotonic isqrt + zero-mul d2 update.
        if rx_solid < rx_outer {
            let slice = &mut buf[row + rx_solid as usize..row + rx_outer as usize];
            if fits_lut {
                let dy2_u64 = dy_u64 * dy_u64;
                let mut dx = (2 * (rx_solid as i64 - (x64 + w64 - r)) + 1) as u64;
                let mut d2 = dx * dx + dy2_u64;
                let mut s = isqrt_u64(d2);
                let mut next_sq = (s + 1) * (s + 1);
                for px in slice {
                    while next_sq <= d2 {
                        s += 1;
                        next_sq += 2 * s + 1;
                    }
                    let dist = (s as i64 - r2) as usize;
                    let a = if dist < LUT_LEN { lut[dist] } else { 0 };
                    if a > 0 {
                        *px = mix_rgb(*px, SHADOW_COL, a);
                    }
                    d2 += 4 * dx + 4;
                    dx += 2;
                }
            } else {
                let mut dx = (2 * (rx_solid as i64 - (x64 + w64 - r)) + 1) as u128;
                let mut d2 = dx * dx + dy2_u128;
                let mut s = isqrt_u128(d2);
                let mut next_sq = (s + 1) * (s + 1);
                for px in slice {
                    while next_sq <= d2 {
                        s += 1;
                        next_sq += 2 * s + 1;
                    }
                    let a = falloff(s as i64 - r2);
                    if a > 0 {
                        *px = mix_rgb(*px, SHADOW_COL, a);
                    }
                    d2 += 4 * dx + 4;
                    dx += 2;
                }
            }
        }
    };

    // Top band (`dy > 0`).
    for py in y0..inner_y0 {
        let dy = 2 * (sy64 + r - py as i64) - 1;
        draw_tb_row(buf, py, dy);
    }

    // Middle band (`dy == 0`): zero `isqrt`, pre-sliced 1D fringes on left/right, constant SWAR fill inside.
    let mid_half = (eff_max_d / 2) as i64;
    let x_solid_l = x64.clamp(x0_64, inner_x0 as i64) as i32;
    let x_solid_r = (x64 + w64).clamp(inner_x1 as i64, x1_64) as i32;
    let lx_mid = (x64 - mid_half).clamp(x0_64, x_solid_l as i64) as i32;
    let rx_mid = (x64 + w64 + mid_half).clamp(x_solid_r as i64, x1_64) as i32;

    // Precompute left & right middle-band alpha ramps once across all middle rows when they fit.
    let l_len = (x_solid_l - lx_mid) as usize;
    let r_len = (rx_mid - x_solid_r) as usize;
    let mut l_alphas = [0u8; LUT_LEN / 2];
    let mut r_alphas = [0u8; LUT_LEN / 2];
    let use_ramp_l = l_len > 0 && l_len <= l_alphas.len();
    let use_ramp_r = r_len > 0 && r_len <= r_alphas.len();
    if use_ramp_l {
        let mut dist = 2 * (x64 - lx_mid as i64) - 1;
        for a in &mut l_alphas[..l_len] {
            *a = falloff(dist);
            dist -= 2;
        }
    }
    if use_ramp_r {
        let mut dist = 2 * (x_solid_r as i64 - (x64 + w64)) + 1;
        for a in &mut r_alphas[..r_len] {
            *a = falloff(dist);
            dist += 2;
        }
    }

    for py in inner_y0..inner_y1 {
        let row = py as usize * stride;
        if use_ramp_l {
            for (px, &a) in buf[row + lx_mid as usize..row + x_solid_l as usize]
                .iter_mut()
                .zip(&l_alphas[..l_len])
            {
                if a > 0 {
                    *px = mix_rgb(*px, SHADOW_COL, a);
                }
            }
        } else if lx_mid < x_solid_l {
            let mut dist = 2 * (x64 - lx_mid as i64) - 1;
            for px in &mut buf[row + lx_mid as usize..row + x_solid_l as usize] {
                let a = falloff(dist);
                if a > 0 {
                    *px = mix_rgb(*px, SHADOW_COL, a);
                }
                dist -= 2;
            }
        }
        if x_solid_l < x_solid_r {
            blend_const_rgb_span(
                &mut buf[row + x_solid_l as usize..row + x_solid_r as usize],
                SHADOW_COL,
                strength,
            );
        }
        if use_ramp_r {
            for (px, &a) in buf[row + x_solid_r as usize..row + rx_mid as usize]
                .iter_mut()
                .zip(&r_alphas[..r_len])
            {
                if a > 0 {
                    *px = mix_rgb(*px, SHADOW_COL, a);
                }
            }
        } else if x_solid_r < rx_mid {
            let mut dist = 2 * (x_solid_r as i64 - (x64 + w64)) + 1;
            for px in &mut buf[row + x_solid_r as usize..row + rx_mid as usize] {
                let a = falloff(dist);
                if a > 0 {
                    *px = mix_rgb(*px, SHADOW_COL, a);
                }
                dist += 2;
            }
        }
    }

    // Bottom band (`dy > 0`).
    for py in inner_y1..y1 {
        let dy = 2 * (py as i64 - (sy64 + h64 - r)) + 1;
        draw_tb_row(buf, py, dy);
    }
}

/// Draws a frosted macOS Noir Obsidian card with an optional soft drop shadow, subtle
/// top specular highlight, and `1px` `#2A3142`-style obsidian rim border.
#[allow(clippy::too_many_arguments)]
pub fn draw_noir_card(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    elevated: bool,
    pal: &NoirPalette,
) {
    if pal.mode != Mode::HighContrast {
        draw_noir_shadow(
            buf,
            stride,
            buf_h,
            x,
            y,
            w,
            h,
            radius,
            if elevated { 8 } else { 5 },
            if pal.mode == Mode::Dark {
                if elevated { 96 } else { 64 }
            } else if elevated {
                40
            } else {
                24
            },
        );
    }
    let fill = if elevated {
        mix_rgb(pal.card, pal.control, if pal.mode == Mode::Dark { 108 } else { 40 })
    } else {
        pal.card
    };
    draw_candy_surface(
        buf,
        stride,
        buf_h,
        x,
        y,
        w,
        h,
        radius,
        fill,
        pal.rim,
        pal.specular,
        pal.mode == Mode::HighContrast,
        if pal.mode == Mode::Light { 128 } else if elevated { 48 } else { 36 },
        if pal.mode == Mode::Light { 116 } else { 196 },
    );
}

/// Draws a sleek macOS Noir pill toggle switch with accent track, subtle rim sheen,
/// and elevated circular knob.
#[allow(clippy::too_many_arguments)]
pub fn draw_noir_pill_toggle(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    on: bool,
    state: ButtonState,
    pal: &NoirPalette,
) {
    draw_noir_toggle(buf, stride, buf_h, x, y, w, h, on, state, pal);
}

/// Computes `(seg_x, seg_w)` for segment `idx` inside a horizontal segmented control `(x, w)`.
#[inline]
pub const fn segment_rect(x: i32, w: i32, segments: usize, idx: usize) -> (i32, i32) {
    if segments == 0 || w <= 0 || idx >= segments {
        return (x, 0);
    }
    let pad = 2i64;
    let inner_w = (w as i64) - pad * 2;
    if inner_w <= 0 {
        return (x, 0);
    }
    let n = segments as i128;
    let i = idx as i128;
    let sx = (x as i64) + pad + ((inner_w as i128 * i) / n) as i64;
    let ex = (x as i64) + pad + ((inner_w as i128 * (i + 1)) / n) as i64;
    (sx as i32, (ex - sx) as i32)
}

/// Draws a macOS Dark Mode segmented control (`segments` segments, `active_idx` selected,
/// optional `hovered_idx`). Use [`segment_rect`] to place segment labels.
#[allow(clippy::too_many_arguments)]
pub fn draw_noir_segmented_control(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    segments: usize,
    active_idx: usize,
    hovered_idx: Option<usize>,
    pal: &NoirPalette,
) {
    if segments == 0 || w <= 4 || h <= 4 {
        return;
    }
    let track_r = (h / 2).clamp(4, 10);
    draw_candy_surface(
        buf,
        stride,
        buf_h,
        x,
        y,
        w,
        h,
        track_r,
        pal.well,
        pal.rim,
        pal.specular,
        pal.mode == Mode::HighContrast,
        24,
        150,
    );

    let thumb_r = (track_r - 2).max(3);
    if let Some(hidx) = hovered_idx {
        if hidx < segments && hidx != active_idx {
            let (hx, hw) = segment_rect(x, w, segments, hidx);
            if hw > 2 && h > 6 {
                fill_rounded_rect(buf, stride, buf_h, hx + 1, y + 3, hw - 2, h - 6, thumb_r, pal.control);
            }
        }
    }

    if active_idx < segments {
        let (ax, aw) = segment_rect(x, w, segments, active_idx);
        if aw > 4 && h > 4 {
            draw_candy_button(
                buf,
                stride,
                buf_h,
                ax + 1,
                y + 2,
                aw - 2,
                h - 4,
                thumb_r,
                ButtonStyle::Normal,
                ButtonState::Hover,
                pal,
            );
        }
    }
}

/// Draws a macOS Noir sidebar navigation pill row and returns the readable label ink color.
#[allow(clippy::too_many_arguments)]
pub fn draw_noir_sidebar_row(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    selected: bool,
    hovered: bool,
    pal: &NoirPalette,
) -> u32 {
    if selected {
        draw_candy_selection_row(buf, stride, buf_h, x, y, w, h, radius, pal);
        pal.text
    } else if hovered {
        fill_rounded_rect(buf, stride, buf_h, x, y, w, h, radius, pal.control);
        pal.text
    } else {
        pal.text_dim
    }
}

/// Draws a sunken macOS Noir obsidian search input bar with accent focus rim when `focused`.
#[allow(clippy::too_many_arguments)]
pub fn draw_noir_search_bar(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    focused: bool,
    pal: &NoirPalette,
) {
    let r = (h / 2).clamp(6, 12);
    let rim = if focused { pal.rim_accent } else { pal.rim };
    let rim_a = if focused { 210 } else { 150 };
    draw_candy_surface(
        buf,
        stride,
        buf_h,
        x,
        y,
        w,
        h,
        r,
        pal.well,
        rim,
        pal.specular,
        pal.mode == Mode::HighContrast,
        if focused { 48 } else { 20 },
        rim_a,
    );
}

/// Draws a horizontal 1px macOS Noir hairline divider.
pub fn draw_noir_divider(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    pal: &NoirPalette,
) {
    let Some((x0, y0, x1, _)) = clip_rect(x, y, w, 1, stride, buf_h) else {
        return;
    };
    if !stride.checked_mul(buf_h).is_some_and(|n| buf.len() >= n) {
        return;
    }
    let row = y0 as usize * stride;
    buf[row + x0 as usize..row + x1 as usize].fill(pal.hairline);
}

/// Alpha-blends a glyph coverage bitmap (`gw * gh` bytes, `0..=255`) onto a `0x00RRGGBB`
/// pixel buffer at `(dst_x, dst_y)` with ink `fg`.
#[allow(clippy::too_many_arguments)]
pub fn blit_glyph_coverage(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    dst_x: i32,
    dst_y: i32,
    gw: usize,
    gh: usize,
    cov: &[u8],
    fg: u32,
) {
    if gw == 0
        || gh == 0
        || stride == 0
        || buf_h == 0
        || !gw.checked_mul(gh).is_some_and(|n| cov.len() >= n)
        || !stride.checked_mul(buf_h).is_some_and(|n| buf.len() >= n)
    {
        return;
    }
    let fg = rgb(fg);
    let dx64 = dst_x as i64;
    let dy64 = dst_y as i64;
    let bh64 = buf_h.min(i64::MAX as usize) as i64;
    let st64 = stride.min(i64::MAX as usize) as i64;
    let gh64 = gh.min(i64::MAX as usize) as i64;
    let gw64 = gw.min(i64::MAX as usize) as i64;

    let gy0 = (-dy64).clamp(0, gh64) as usize;
    let gy1 = (bh64 - dy64).clamp(0, gh64) as usize;
    let gx0 = (-dx64).clamp(0, gw64) as usize;
    let gx1 = (st64 - dx64).clamp(0, gw64) as usize;
    if gy0 >= gy1 || gx0 >= gx1 {
        return;
    }
    let fg_rb = fg & 0x00FF_00FF;
    let fg_g = (fg >> 8) & 0xFF;
    let dst_x0 = (dx64 + gx0 as i64) as usize;
    let span_w = gx1 - gx0;
    for gy in gy0..gy1 {
        let row = (dy64 + gy as i64) as usize * stride + dst_x0;
        let grow = gy * gw + gx0;
        let dst_row = &mut buf[row..row + span_w];
        let cov_row = &cov[grow..grow + span_w];
        for (px, &a) in dst_row.iter_mut().zip(cov_row) {
            if a == 0 {
                continue;
            }
            let t = a as u32;
            let inv = 255 - t;
            let cur = *px;
            let rb = (cur & 0x00FF_00FF) * inv + fg_rb * t + 0x0080_0080;
            let rb = ((rb + ((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
            let g = ((cur >> 8) & 0xFF) * inv + fg_g * t + 128;
            let g = (g + (g >> 8)) & 0x0000_FF00;
            *px = rb | g;
        }
    }
}

/// Convenience helper returning `(NoirPalette::noir_tint(tint), tint.primary())`.
pub const fn noir_theme_pair(idx: u8) -> (NoirPalette, u32) {
    let tint = NoirAccent::from_index(idx);
    (NoirPalette::noir_tint(tint), rgb(tint.primary()))
}

#[cfg(feature = "font")]
const MAX_TEXT_BOX: usize = 40;
#[cfg(feature = "font")]
const TEXT_ACC_LEN: usize = sex_font::raster::scratch_len(MAX_TEXT_BOX, MAX_TEXT_BOX);

/// Measures the integer pixel width of `text` in `Geist` (`weight`) at `px_size` pixels.
#[cfg(feature = "font")]
pub fn measure_noir_text(px_size: u16, weight: sex_font::Weight, text: &str) -> i32 {
    let Some(font) = sex_font::resolve_font(false, weight, false) else {
        return 0;
    };
    let size = (px_size as u32).clamp(6, 28) * 64;
    let mut pen: i32 = 0;
    let mut prev = None;
    let bold = weight.number() >= 600;
    for ch in text.chars() {
        // Characters Geist lacks come from the shared stack (`sex_font::stack`).
        let Some((f, gid, n)) = sex_font::stack::pick(&font, ch, bold) else {
            continue;
        };
        if let Some((pn, p)) = prev {
            if pn == n { pen = pen.saturating_add(f.kerning(p, gid, size)); }
        }
        pen = pen.saturating_add(f.advance(gid, size));
        prev = Some((n, gid));
    }
    pen.saturating_add(255) >> 8
}

/// Draws `text` with `Geist` at `weight` using Apple CoreText-style stem darkening
/// and linear-light contrast preservation at `(x, top_y)`. Returns advance width in pixels.
#[cfg(feature = "font")]
#[allow(clippy::too_many_arguments)]
pub fn draw_noir_text_weight(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    top_y: i32,
    px_size: u16,
    weight: sex_font::Weight,
    fg: u32,
    text: &str,
) -> i32 {
    if stride == 0 || buf_h == 0 || !stride.checked_mul(buf_h).is_some_and(|n| buf.len() >= n) {
        return 0;
    }
    let Some(font) = sex_font::resolve_font(false, weight, false) else {
        return 0;
    };
    let px = (px_size as usize).clamp(6, 28);
    let size = px as u32 * 64;
    let box_w = (px + 10).min(MAX_TEXT_BOX);
    let box_h = (px + 12).min(MAX_TEXT_BOX);
    let ascender = font.ascender(size);
    let baseline = ascender.max(px as i32 * 192);
    let fg_rgb = rgb(fg);
    let st64 = stride.min(i64::MAX as usize) as i64;
    let bh64 = buf_h.min(i64::MAX as usize) as i64;
    let top_y64 = top_y as i64;
    let ry0 = (-top_y64).clamp(0, box_h as i64) as usize;
    let ry1 = (bh64 - top_y64).clamp(0, box_h as i64) as usize;

    let mut acc = [0i32; TEXT_ACC_LEN];
    let mut cov = [0u8; MAX_TEXT_BOX * MAX_TEXT_BOX];
    let mut pen: i32 = 0;
    let mut prev = None;

    let bold = weight.number() >= 600;
    for ch in text.chars() {
        let Some((f, gid, n)) = sex_font::stack::pick(&font, ch, bold) else {
            continue;
        };
        if let Some((pn, p)) = prev {
            if pn == n { pen = pen.saturating_add(f.kerning(p, gid, size)); }
        }
        let gx_px = pen >> 8;
        let frac_x = pen & 0xFF;
        let dst_x0 = (x as i64) + (gx_px as i64) - 1;
        let rx0 = (-dst_x0).clamp(0, box_w as i64) as usize;
        let rx1 = (st64 - dst_x0).clamp(0, box_w as i64) as usize;
        if ry0 < ry1 && rx0 < rx1 {
            let out_slice = &mut cov[..box_w * box_h];
            if f.draw_humanized(
                gid,
                size,
                frac_x + 256,
                baseline,
                box_w,
                box_h,
                &mut acc,
                out_slice,
                sex_font::Synthetic::NONE,
                32 * 64,
            ) {
                let px_start = (dst_x0 + rx0 as i64) as usize;
                let span_w = rx1 - rx0;
                for ry in ry0..ry1 {
                    let row = (top_y64 + ry as i64) as usize * stride + px_start;
                    let grow = ry * box_w + rx0;
                    for (dst, &c) in buf[row..row + span_w].iter_mut().zip(&out_slice[grow..grow + span_w]) {
                        if c == 0 {
                            continue;
                        }
                        *dst = sex_font::gamma::blend_humanized(fg_rgb, *dst, c);
                    }
                }
            }
        }
        pen = pen.saturating_add(f.advance(gid, size));
        prev = Some((n, gid));
    }
    pen.saturating_add(255) >> 8
}

/// Draws standard body/label UI text with `Geist-Medium` (500) + subtle CoreText-style
/// stem darkening.
#[cfg(feature = "font")]
#[allow(clippy::too_many_arguments)]
pub fn draw_noir_text_medium(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    top_y: i32,
    px_size: u16,
    fg: u32,
    text: &str,
) -> i32 {
    draw_noir_text_weight(buf, stride, buf_h, x, top_y, px_size, sex_font::Weight::Medium, fg, text)
}

/// Draws UI chrome/heading/button text with `Geist-SemiBold` (600 "thinner bold") + subtle
/// CoreText-style stem darkening.
#[cfg(feature = "font")]
#[allow(clippy::too_many_arguments)]
pub fn draw_noir_text_semibold(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    top_y: i32,
    px_size: u16,
    fg: u32,
    text: &str,
) -> i32 {
    draw_noir_text_weight(buf, stride, buf_h, x, top_y, px_size, sex_font::Weight::SemiBold, fg, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noir_widgets_render_cleanly_without_panics() {
        let (pal, _accent) = noir_theme_pair(0);
        let mut buf = [pal.bg; 200 * 120];
        draw_noir_card(&mut buf, 200, 120, 12, 12, 176, 96, 12, true, &pal);
        draw_noir_search_bar(&mut buf, 200, 120, 20, 20, 160, 24, true, &pal);
        draw_noir_segmented_control(&mut buf, 200, 120, 20, 52, 120, 22, 3, 1, Some(2), &pal);
        let row_ink = draw_noir_sidebar_row(&mut buf, 200, 120, 20, 80, 120, 18, 6, true, false, &pal);
        assert_eq!(row_ink, pal.text);
        draw_noir_pill_toggle(&mut buf, 200, 120, 148, 52, 32, 18, true, ButtonState::Rest, &pal);
        draw_noir_divider(&mut buf, 200, 120, 20, 48, 160, &pal);
        // Center of active segmented control thumb was drawn over background.
        let (sx, sw) = segment_rect(20, 120, 3, 1);
        assert!(sw > 20);
        assert_ne!(buf[63 * 200 + (sx + sw / 2) as usize], pal.bg);
        // Drop shadow outside card top-left slightly darkens background.
        assert_ne!(buf[18 * 200 + 8], pal.bg);
    }

    #[test]
    fn isqrt_u32_and_u64_match_exact_floor_sqrt() {
        let ref_u32 = |n: u32| -> u32 {
            if n < 2 {
                return n;
            }
            let mut x = n;
            let mut y = (x + 1) / 2;
            while y < x {
                x = y;
                y = (x + n / x) / 2;
            }
            x
        };
        for n in 0..=65_536u32 {
            assert_eq!(isqrt_u32(n), ref_u32(n), "isqrt_u32({n})");
            assert_eq!(isqrt_u64(n as u64), ref_u32(n) as u64, "isqrt_u64({n})");
        }
        // Every exact square transition across the entire u32 range: k^2 - 1, k^2, k^2 + 1.
        for k in 1..=65_535u32 {
            let sq = k * k;
            assert_eq!(isqrt_u32(sq - 1), k - 1);
            assert_eq!(isqrt_u32(sq), k);
            if sq < u32::MAX {
                assert_eq!(isqrt_u32(sq + 1), k);
            }
            assert_eq!(isqrt_u64((sq - 1) as u64), (k - 1) as u64);
            assert_eq!(isqrt_u64(sq as u64), k as u64);
        }
        assert_eq!(isqrt_u32(u32::MAX), 65_535);
        assert_eq!(isqrt_u64(u32::MAX as u64), 65_535);
        assert_eq!(isqrt_u64(u64::MAX), 4_294_967_295);
        assert_eq!(isqrt_u64(1u64 << 62), 1u64 << 31);
        assert_eq!(isqrt_u64((1u64 << 62) - 1), (1u64 << 31) - 1);
        // u128 exact transitions across u64 boundary and full 128-bit range.
        assert_eq!(isqrt_u128(0), 0);
        assert_eq!(isqrt_u128(1), 1);
        assert_eq!(isqrt_u128(u64::MAX as u128), 4_294_967_295);
        assert_eq!(isqrt_u128((u64::MAX as u128) + 1), 4_294_967_296);
        assert_eq!(isqrt_u128(1u128 << 126), 1u128 << 63);
        assert_eq!(isqrt_u128((1u128 << 126) - 1), (1u128 << 63) - 1);
        assert_eq!(isqrt_u128(u128::MAX), u64::MAX as u128);
    }

    #[test]
    fn segment_rect_partitions_track_cleanly() {
        let mut total = 0;
        for i in 0..4 {
            let (sx, sw) = segment_rect(10, 100, 4, i);
            assert!(sx >= 12);
            total += sw;
        }
        assert_eq!(total, 96);
        assert_eq!(segment_rect(10, 100, 4, 9).1, 0);
    }

    #[cfg(feature = "font")]
    #[test]
    fn noir_font_text_helpers_render_medium_and_semibold() {
        let pal = NoirPalette::noir();
        let mut buf = [pal.card; 160 * 48];
        let w_med = draw_noir_text_medium(&mut buf, 160, 48, 8, 6, 13, pal.text, "Body Medium");
        let w_semi = draw_noir_text_semibold(&mut buf, 160, 48, 8, 24, 13, pal.text, "Chrome Title");
        assert!(w_med > 40);
        assert!(w_semi > 40);
        let ink_pixels = buf.iter().filter(|&&px| px != pal.card).count();
        assert!(ink_pixels > 80);
    }
}
