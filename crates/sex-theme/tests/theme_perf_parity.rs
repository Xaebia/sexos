// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive 0-LSB bit-exact parity tests and `--release` micro-benchmarks for
//! `sex-theme` (`mix_rgb`, `draw_noir_shadow`, `fill_rounded_rect`, `draw_candy_button`,
//! `draw_candy_panel` / `draw_candy_surface`, `luminance`, and `noir_chrome` when enabled).

use std::hint::black_box;
use std::time::Instant;

use sex_theme::candy_ui::{
    draw_candy_button, draw_candy_panel, draw_candy_swatch, draw_candy_toggle, draw_candy_toolbar,
    fill_rounded_rect, mix_rgb, rgb, ButtonState, ButtonStyle, CandyPalette,
};
use sex_theme::noir_ui::{
    blit_glyph_coverage, draw_noir_card, draw_noir_divider, draw_noir_shadow, segment_rect,
};
use sex_theme::{
    app_accent, app_accents, blend_over_argb, contrast, div255_round, luminance, mix,
    parse_hex_color, premultiply_argb, Mode,
};

// ---- Scalar reference oracles (pre-optimization formulas) ------------------

fn ref_mix_rgb(a: u32, b: u32, alpha: u8) -> u32 {
    let t = alpha as u32;
    let inv = 255 - t;
    let r = (((a >> 16) & 0xFF) * inv + ((b >> 16) & 0xFF) * t + 127) / 255;
    let g = (((a >> 8) & 0xFF) * inv + ((b >> 8) & 0xFF) * t + 127) / 255;
    let bl = ((a & 0xFF) * inv + (b & 0xFF) * t + 127) / 255;
    (r << 16) | (g << 8) | bl
}

fn ref_isqrt_u32(n: u32) -> u32 {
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
}

fn ref_clip_rect(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    stride: usize,
    buf_h: usize,
) -> Option<(i32, i32, i32, i32)> {
    if w <= 0 || h <= 0 || stride == 0 || buf_h == 0 {
        return None;
    }
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = x.saturating_add(w).min(stride as i32);
    let y1 = y.saturating_add(h).min(buf_h as i32);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    Some((x0, y0, x1, y1))
}

fn ref_rounded_rect_sample(
    px: i32,
    py: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    r: i32,
) -> (u8, bool, bool) {
    let on_top_edge = py == y;
    let on_box_rim = px == x || px == x + w - 1 || py == y || py == y + h - 1;
    if r <= 0 {
        return (255, on_box_rim, on_top_edge);
    }

    let r2 = r * 2;
    let px2 = (px - x) * 2 + 1;
    let py2 = (py - y) * 2 + 1;
    let cx_l = r2;
    let cx_r = w * 2 - r2;
    let cy_t = r2;
    let cy_b = h * 2 - r2;

    let dx = if px2 < cx_l {
        cx_l - px2
    } else if px2 > cx_r {
        px2 - cx_r
    } else {
        0
    };
    let dy = if py2 < cy_t {
        cy_t - py2
    } else if py2 > cy_b {
        py2 - cy_b
    } else {
        0
    };

    if dx == 0 && dy == 0 {
        return (255, on_box_rim, on_top_edge);
    }

    let d2 = dx * dx + dy * dy;
    let outer = r2 * r2;
    if d2 >= outer {
        return (0, false, false);
    }

    let aa = (r2 - 2).max(0);
    let inner_aa = aa * aa;
    let cov = if d2 <= inner_aa {
        255
    } else {
        let num = (outer - d2) as u32;
        let den = (outer - inner_aa).max(1) as u32;
        ((num * 255) / den).min(255) as u8
    };

    let rim_in = (r2 - 3).max(0);
    let on_rim = on_box_rim || d2 >= rim_in * rim_in;
    let top_rim = on_top_edge || (py2 < cy_t && on_rim && dy >= dx);
    (cov, on_rim, top_rim)
}

#[allow(clippy::too_many_arguments)]
fn ref_draw_noir_shadow(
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
    if w <= 0 || h <= 0 || spread <= 0 || strength == 0 || buf.len() < stride.saturating_mul(buf_h) {
        return;
    }
    let sy = y + (spread / 4).clamp(1, 3);
    let Some((x0, y0, x1, y1)) = ref_clip_rect(
        x - spread,
        sy - spread,
        w + spread * 2,
        h + spread * 2,
        stride,
        buf_h,
    ) else {
        return;
    };
    let r = radius.clamp(0, w.min(h) / 2);
    let r2 = r * 2;
    let max_d = (spread * 2).max(1);
    for py in y0..y1 {
        let row = py as usize * stride;
        let py2 = (py - sy) * 2 + 1;
        let dy = if py2 < r2 {
            r2 - py2
        } else if py2 > h * 2 - r2 {
            py2 - (h * 2 - r2)
        } else {
            0
        };
        for px in x0..x1 {
            let px2 = (px - x) * 2 + 1;
            let dx = if px2 < r2 {
                r2 - px2
            } else if px2 > w * 2 - r2 {
                px2 - (w * 2 - r2)
            } else {
                0
            };
            let dist = if dx == 0 && dy == 0 {
                0
            } else {
                ref_isqrt_u32((dx * dx + dy * dy) as u32) as i32 - r2
            };
            if dist >= max_d {
                continue;
            }
            let a = if dist <= 0 {
                strength
            } else {
                let fall = max_d - dist;
                let q = (fall * fall * strength as i32) / (max_d * max_d);
                q.clamp(0, 255) as u8
            };
            if a > 0 {
                let idx = row + px as usize;
                buf[idx] = ref_mix_rgb(buf[idx], 0x0002_0305, a);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_fill_rounded_rect(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    color: u32,
) {
    let Some((x0, y0, x1, y1)) = ref_clip_rect(x, y, w, h, stride, buf_h) else {
        return;
    };
    if buf.len() < stride.saturating_mul(buf_h) {
        return;
    }
    let r = radius.clamp(0, w.min(h) / 2);
    let col = rgb(color);
    for py in y0..y1 {
        let row = py as usize * stride;
        for px in x0..x1 {
            let (cov, _, _) = ref_rounded_rect_sample(px, py, x, y, w, h, r);
            if cov == 0 {
                continue;
            }
            let idx = row + px as usize;
            buf[idx] = if cov == 255 {
                col
            } else {
                ref_mix_rgb(buf[idx], col, cov)
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_draw_candy_surface(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    fill_col: u32,
    rim_col: u32,
    spec_col: u32,
    high_contrast: bool,
    spec_a: u8,
    rim_a: u8,
) {
    let Some((x0, y0, x1, y1)) = ref_clip_rect(x, y, w, h, stride, buf_h) else {
        return;
    };
    if buf.len() < stride.saturating_mul(buf_h) {
        return;
    }
    let r = radius.clamp(0, w.min(h) / 2);
    let denom = (h - 1).max(1);
    let top_col = if high_contrast {
        fill_col
    } else {
        ref_mix_rgb(fill_col, spec_col, 16)
    };
    for py in y0..y1 {
        let t = (((py - y) * 255) / denom).clamp(0, 255) as u8;
        let base = ref_mix_rgb(top_col, fill_col, t);
        let row = py as usize * stride;
        for px in x0..x1 {
            let (cov, on_rim, on_top) = ref_rounded_rect_sample(px, py, x, y, w, h, r);
            if cov == 0 {
                continue;
            }
            let pixel = if on_rim {
                if high_contrast {
                    rim_col
                } else if on_top {
                    ref_mix_rgb(base, spec_col, spec_a)
                } else {
                    ref_mix_rgb(base, rim_col, rim_a)
                }
            } else {
                base
            };
            let idx = row + px as usize;
            buf[idx] = if cov == 255 {
                pixel
            } else {
                ref_mix_rgb(buf[idx], pixel, cov)
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_draw_candy_button(
    buf: &mut [u32],
    stride: usize,
    buf_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    style: ButtonStyle,
    state: ButtonState,
    pal: &CandyPalette,
) {
    let (base, rim_col, spec_a, rim_a, top_boost) = match style {
        ButtonStyle::Primary => {
            let fill = match state {
                ButtonState::Rest => pal.accent,
                ButtonState::Hover => pal.accent_hover,
                ButtonState::Pressed => pal.accent_pressed,
            };
            (fill, pal.rim_accent, 96u8, 120u8, 34u8)
        }
        ButtonStyle::Active => {
            let active_base = ref_mix_rgb(pal.control, pal.accent, 64);
            let fill = match state {
                ButtonState::Rest => active_base,
                ButtonState::Hover => ref_mix_rgb(active_base, pal.specular, 32),
                ButtonState::Pressed => ref_mix_rgb(active_base, pal.bg, 44),
            };
            (fill, pal.rim_accent, 110u8, 140u8, 30u8)
        }
        ButtonStyle::Danger => {
            let fill = match state {
                ButtonState::Rest => pal.danger,
                ButtonState::Hover => pal.danger_hover,
                ButtonState::Pressed => pal.danger_pressed,
            };
            (fill, ref_mix_rgb(pal.danger, pal.specular, 128), 96u8, 110u8, 32u8)
        }
        ButtonStyle::Subtle => {
            let fill = match state {
                ButtonState::Rest => ref_mix_rgb(pal.panel, pal.control, 90),
                ButtonState::Hover => pal.control_hover,
                ButtonState::Pressed => pal.control_pressed,
            };
            let ra = match state {
                ButtonState::Rest => 48u8,
                ButtonState::Hover => 104u8,
                ButtonState::Pressed => 88u8,
            };
            (fill, pal.rim, 56u8, ra, 18u8)
        }
        ButtonStyle::Disabled => {
            let fill = ref_mix_rgb(pal.panel, pal.control, 70);
            (fill, pal.hairline, 24u8, 52u8, 8u8)
        }
        ButtonStyle::Normal => {
            let fill = match state {
                ButtonState::Rest => pal.control,
                ButtonState::Hover => pal.control_hover,
                ButtonState::Pressed => pal.control_pressed,
            };
            let ra = match state {
                ButtonState::Rest => 84u8,
                ButtonState::Hover => 136u8,
                ButtonState::Pressed => 100u8,
            };
            (fill, pal.rim, 80u8, ra, 24u8)
        }
    };
    let Some((x0, y0, x1, y1)) = ref_clip_rect(x, y, w, h, stride, buf_h) else {
        return;
    };
    if buf.len() < stride.saturating_mul(buf_h) {
        return;
    }
    let r = radius.clamp(0, w.min(h) / 2);
    let denom = (h - 1).max(1);
    let hc = pal.mode == Mode::HighContrast;
    let (top_col, bot_col) = if hc {
        (base, base)
    } else if state == ButtonState::Pressed {
        (ref_mix_rgb(base, pal.bg, 26), ref_mix_rgb(base, pal.specular, 12))
    } else {
        (ref_mix_rgb(base, pal.specular, top_boost), base)
    };
    for py in y0..y1 {
        let local_t = (((py - y) * 255) / denom).clamp(0, 255) as u8;
        let fill = ref_mix_rgb(top_col, bot_col, local_t);
        let row = py as usize * stride;
        for px in x0..x1 {
            let (cov, on_rim, on_top) = ref_rounded_rect_sample(px, py, x, y, w, h, r);
            if cov == 0 {
                continue;
            }
            let pixel = if on_rim {
                if hc {
                    rim_col
                } else if on_top && state != ButtonState::Pressed {
                    ref_mix_rgb(fill, pal.specular, spec_a)
                } else {
                    ref_mix_rgb(fill, rim_col, rim_a)
                }
            } else {
                fill
            };
            let idx = row + px as usize;
            buf[idx] = if cov == 255 {
                pixel
            } else {
                ref_mix_rgb(buf[idx], pixel, cov)
            };
        }
    }
}

fn fill_pattern(buf: &mut [u32], seed: u32) {
    let mut s = seed;
    for p in buf.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *p = s & 0x00FF_FFFF;
    }
}

// ---- Exhaustive 0-LSB / 0-ULP Parity Tests ---------------------------------

#[test]
fn mix_rgb_exhaustive_bit_exact_all_16m_triples() {
    for alpha in 0..=255u8 {
        for a_ch in 0..=255u32 {
            for b_ch in 0..=255u32 {
                // Distinct channel patterns + non-zero top alpha bytes verify zero cross-lane bleed.
                let a = 0xAA00_0000
                    | (a_ch << 16)
                    | (((a_ch ^ 0x5A) & 0xFF) << 8)
                    | ((255 - a_ch) & 0xFF);
                let b = 0x5500_0000
                    | (b_ch << 16)
                    | (((b_ch ^ 0xA5) & 0xFF) << 8)
                    | ((255 - b_ch) & 0xFF);
                assert_eq!(
                    mix_rgb(a, b, alpha),
                    ref_mix_rgb(a, b, alpha),
                    "mix_rgb mismatch a={a:#x} b={b:#x} alpha={alpha}"
                );
            }
        }
    }
}

#[test]
fn luminance_lut_matches_wcag_formula_all_256_levels() {
    let ref_lin = |v: u32| -> f32 {
        let v = (v & 0xFF) as f32 / 255.0;
        if v <= 0.03928 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let ref_lum = |c: u32| -> f32 {
        0.2126 * ref_lin(c >> 16) + 0.7152 * ref_lin(c >> 8) + 0.0722 * ref_lin(c)
    };
    assert_eq!(luminance(0x0000_0000), 0.0);
    assert_eq!(luminance(0x00FF_FFFF), 1.0);
    let mut prev = -1.0f32;
    for v in 0..=255u32 {
        let gray = (v << 16) | (v << 8) | v;
        let l = luminance(gray);
        assert!(l >= prev, "luminance not monotonic at {v}");
        prev = l;
        for shift in [0, 8, 16] {
            let c = v << shift;
            let got = luminance(c);
            let want = ref_lum(c);
            let diff = (got - want).abs();
            assert!(diff < 1e-7, "luminance diff at c={c:#x}: got={got} want={want} diff={diff}");
        }
    }
}

#[test]
fn draw_noir_shadow_bit_exact_grid() {
    let mut ref_buf = vec![0u32; 80 * 80];
    let mut got_buf = vec![0u32; 80 * 80];
    let mut cases = 0u32;
    for &(w, h) in &[(1, 1), (2, 2), (3, 5), (8, 8), (15, 9), (44, 32), (100, 100)] {
        for &r in &[0, 1, 2, 3, 6, 12, 30] {
            for &spread in &[0, 1, 2, 5, 8, 14, 18, 70] {
                for &strength in &[0u8, 1, 24, 96, 200, 255] {
                    for &(x, y) in &[(14, 14), (-5, -7), (60, 56), (0, 0)] {
                        fill_pattern(&mut ref_buf, 0xCAFE ^ cases);
                        got_buf.copy_from_slice(&ref_buf);
                        ref_draw_noir_shadow(&mut ref_buf, 80, 80, x, y, w, h, r, spread, strength);
                        draw_noir_shadow(&mut got_buf, 80, 80, x, y, w, h, r, spread, strength);
                        assert_eq!(
                            got_buf, ref_buf,
                            "draw_noir_shadow mismatch x={x} y={y} w={w} h={h} r={r} spread={spread} str={strength}"
                        );
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases > 9_000);
}

#[test]
fn fill_rounded_rect_bit_exact_grid() {
    let mut ref_buf = vec![0u32; 80 * 80];
    let mut got_buf = vec![0u32; 80 * 80];
    let mut cases = 0u32;
    for &(w, h) in &[(0, 0), (1, 1), (1, 7), (7, 1), (2, 2), (3, 3), (4, 4), (5, 9), (16, 16), (48, 32), (100, 100)] {
        for &r in &[-2, 0, 1, 2, 3, 4, 8, 16, 50] {
            for &(x, y) in &[(10, 12), (-4, -3), (66, 62), (0, 0), (-15, 20)] {
                fill_pattern(&mut ref_buf, 0xBEEF ^ cases);
                got_buf.copy_from_slice(&ref_buf);
                let col = 0xAA00_0000 | (cases.wrapping_mul(0x010307) & 0x00FF_FFFF);
                ref_fill_rounded_rect(&mut ref_buf, 80, 80, x, y, w, h, r, col);
                fill_rounded_rect(&mut got_buf, 80, 80, x, y, w, h, r, col);
                assert_eq!(
                    got_buf, ref_buf,
                    "fill_rounded_rect mismatch x={x} y={y} w={w} h={h} r={r}"
                );
                cases += 1;
            }
        }
    }
    assert!(cases >= 495);
}

#[test]
fn draw_candy_button_surface_and_card_bit_exact_grid() {
    let mut ref_buf = vec![0u32; 80 * 80];
    let mut got_buf = vec![0u32; 80 * 80];
    let styles = [
        ButtonStyle::Normal,
        ButtonStyle::Primary,
        ButtonStyle::Active,
        ButtonStyle::Danger,
        ButtonStyle::Subtle,
        ButtonStyle::Disabled,
    ];
    let states = [ButtonState::Rest, ButtonState::Hover, ButtonState::Pressed];
    let mut cases = 0u32;

    for mode in [Mode::Light, Mode::Dark, Mode::HighContrast] {
        let pal = CandyPalette::for_mode(mode);
        for &(w, h) in &[(0, 0), (1, 1), (1, 8), (8, 1), (2, 2), (3, 3), (4, 4), (5, 7), (18, 12), (52, 28), (100, 100)] {
            for &r in &[-1, 0, 1, 2, 3, 6, 14, 40] {
                for &(x, y) in &[(8, 8), (-4, -3), (64, 66), (0, 0)] {
                    // draw_candy_panel -> draw_candy_surface
                    fill_pattern(&mut ref_buf, 0x1111 ^ cases);
                    got_buf.copy_from_slice(&ref_buf);
                    ref_draw_candy_surface(
                        &mut ref_buf,
                        80,
                        80,
                        x,
                        y,
                        w,
                        h,
                        r,
                        pal.card,
                        pal.rim,
                        pal.specular,
                        pal.mode == Mode::HighContrast,
                        if pal.mode == Mode::Light { 120 } else { 36 },
                        if pal.mode == Mode::Light { 110 } else { 180 },
                    );
                    draw_candy_panel(&mut got_buf, 80, 80, x, y, w, h, r, &pal);
                    assert_eq!(
                        got_buf, ref_buf,
                        "draw_candy_panel mismatch mode={mode:?} x={x} y={y} w={w} h={h} r={r}"
                    );

                    // draw_candy_button
                    let style = styles[cases as usize % styles.len()];
                    let state = states[(cases as usize / styles.len()) % states.len()];
                    fill_pattern(&mut ref_buf, 0x2222 ^ cases);
                    got_buf.copy_from_slice(&ref_buf);
                    ref_draw_candy_button(&mut ref_buf, 80, 80, x, y, w, h, r, style, state, &pal);
                    draw_candy_button(&mut got_buf, 80, 80, x, y, w, h, r, style, state, &pal);
                    assert_eq!(
                        got_buf, ref_buf,
                        "draw_candy_button mismatch mode={mode:?} style={style:?} state={state:?} x={x} y={y} w={w} h={h} r={r}"
                    );

                    cases += 1;
                }
            }
        }
        // Composite draw_noir_card 0-LSB parity (shadow + elevated/flat surface).
        for elevated in [false, true] {
            fill_pattern(&mut ref_buf, 0x3333 ^ elevated as u32);
            got_buf.copy_from_slice(&ref_buf);
            if pal.mode != Mode::HighContrast {
                ref_draw_noir_shadow(
                    &mut ref_buf,
                    80,
                    80,
                    10,
                    10,
                    60,
                    40,
                    10,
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
                ref_mix_rgb(pal.card, pal.control, if pal.mode == Mode::Dark { 108 } else { 40 })
            } else {
                pal.card
            };
            ref_draw_candy_surface(
                &mut ref_buf,
                80,
                80,
                10,
                10,
                60,
                40,
                10,
                fill,
                pal.rim,
                pal.specular,
                pal.mode == Mode::HighContrast,
                if pal.mode == Mode::Light { 128 } else if elevated { 48 } else { 36 },
                if pal.mode == Mode::Light { 116 } else { 196 },
            );
            draw_noir_card(&mut got_buf, 80, 80, 10, 10, 60, 40, 10, elevated, &pal);
            assert_eq!(got_buf, ref_buf, "draw_noir_card mismatch mode={mode:?} elevated={elevated}");
        }
    }
    assert!(cases >= 1_056);
}

#[cfg(feature = "chrome")]
#[test]
fn noir_chrome_text_fit_and_field_bit_exact() {
    use sex_theme::noir_chrome::{text_field, Canvas, Face, Ink, Rect};

    fn ref_text_fit(
        ink: &mut Ink,
        c: &mut Canvas,
        x: i32,
        y: i32,
        max_w: i32,
        px: i32,
        face: Face,
        color: u32,
        text: &str,
    ) -> i32 {
        if ink.measure(face, px, text) <= max_w {
            return ink.text(c, x, y, max_w, px, face, color, text);
        }
        let ell = ink.measure(face, px, "…");
        let mut end = text.len();
        while end > 0 {
            end = text[..end].char_indices().last().map_or(0, |(i, _)| i);
            if ink.measure(face, px, &text[..end]) + ell <= max_w {
                break;
            }
        }
        let e = ink.text(c, x, y, max_w, px, face, color, &text[..end]);
        ink.text(c, e, y, max_w - (e - x), px, face, color, "…")
    }

    let mut ink = Ink::new();
    let pal = CandyPalette::dark();
    let mut ref_px = vec![pal.bg; 200 * 40];
    let mut got_px = vec![pal.bg; 200 * 40];

    let samples = [
        "",
        "a",
        "AV",
        "Hello, world!",
        "AVATAR To Wave Typography — kerning stress — 0123456789",
        "日本語・Ελληνικά・café résumé naïve — multi-byte UTF-8 overflow!",
        "…",
    ];
    for s in samples {
        for &max_w in &[-5, 0, 2, 10, 32, 84, 160] {
            for face in [Face::Regular, Face::Medium, Face::SemiBold, Face::Mono] {
                ref_px.fill(pal.bg);
                got_px.fill(pal.bg);
                let mut cr = Canvas::new(&mut ref_px, 200, 40).unwrap();
                let mut cg = Canvas::new(&mut got_px, 200, 40).unwrap();
                let r_end = ref_text_fit(&mut ink, &mut cr, 8, 8, max_w, 13, face, pal.text, s);
                let g_end = ink.text_fit(&mut cg, 8, 8, max_w, 13, face, pal.text, s);
                assert_eq!(g_end, r_end, "text_fit end mismatch s={s:?} max_w={max_w} face={face:?}");
                assert_eq!(got_px, ref_px, "text_fit px mismatch s={s:?} max_w={max_w} face={face:?}");
            }
        }
    }
    // Negative-width tint must not panic.
    let mut cg = Canvas::new(&mut got_px, 200, 40).unwrap();
    cg.tint(Rect::new(20, 10, -10, 12), pal.accent, 64);
    text_field(&mut cg, &mut ink, &pal, Rect::new(4, 4, 160, 28), None, samples[4], "p", Some(samples[4].len()));
}

fn measure_ns<F: FnMut() -> u64>(iters: u64, mut f: F) -> f64 {
    let t0 = Instant::now();
    let mut s = 0u64;
    for _ in 0..iters {
        s = s.wrapping_add(f());
    }
    black_box(s);
    t0.elapsed().as_nanos() as f64 / iters as f64
}

#[test]
fn release_black_box_micro_bench_comparison() {
    let pal = CandyPalette::dark();
    let mut buf_ref = vec![0x0013_161Fu32; 320 * 240];
    let mut buf_opt = buf_ref.clone();

    let iters = if cfg!(debug_assertions) { 5u64 } else { 150u64 };

    let sh_ref = measure_ns(iters, || {
        ref_draw_noir_shadow(black_box(&mut buf_ref), 320, 240, 40, 40, 240, 160, 12, 12, 110);
        buf_ref[50 * 320 + 50] as u64
    });
    let sh_opt = measure_ns(iters, || {
        draw_noir_shadow(black_box(&mut buf_opt), 320, 240, 40, 40, 240, 160, 12, 12, 110);
        buf_opt[50 * 320 + 50] as u64
    });
    assert_eq!(buf_ref, buf_opt);

    let fr_ref = measure_ns(iters, || {
        ref_fill_rounded_rect(black_box(&mut buf_ref), 320, 240, 40, 40, 240, 160, 12, 0x00E1_1D48);
        buf_ref[80 * 320 + 120] as u64
    });
    let fr_opt = measure_ns(iters, || {
        fill_rounded_rect(black_box(&mut buf_opt), 320, 240, 40, 40, 240, 160, 12, 0x00E1_1D48);
        buf_opt[80 * 320 + 120] as u64
    });
    assert_eq!(buf_ref, buf_opt);

    let bt_ref = measure_ns(iters, || {
        ref_draw_candy_button(
            black_box(&mut buf_ref),
            320,
            240,
            40,
            40,
            180,
            36,
            8,
            ButtonStyle::Primary,
            ButtonState::Hover,
            &pal,
        );
        buf_ref[55 * 320 + 100] as u64
    });
    let bt_opt = measure_ns(iters, || {
        draw_candy_button(
            black_box(&mut buf_opt),
            320,
            240,
            40,
            40,
            180,
            36,
            8,
            ButtonStyle::Primary,
            ButtonState::Hover,
            &pal,
        );
        buf_opt[55 * 320 + 100] as u64
    });
    assert_eq!(buf_ref, buf_opt);

    let sf_ref = measure_ns(iters, || {
        ref_draw_candy_surface(
            black_box(&mut buf_ref),
            320,
            240,
            40,
            40,
            240,
            160,
            12,
            pal.card,
            pal.rim,
            pal.specular,
            false,
            36,
            180,
        );
        buf_ref[80 * 320 + 120] as u64
    });
    let sf_opt = measure_ns(iters, || {
        draw_candy_panel(black_box(&mut buf_opt), 320, 240, 40, 40, 240, 160, 12, &pal);
        buf_opt[80 * 320 + 120] as u64
    });
    assert_eq!(buf_ref, buf_opt);

    eprintln!(
        "bench (iters={iters}): shadow {:.1}->{:.1}ns ({:.1}x) | fill_rr {:.1}->{:.1}ns ({:.1}x) | button {:.1}->{:.1}ns ({:.1}x) | surface {:.1}->{:.1}ns ({:.1}x)",
        sh_ref, sh_opt, sh_ref / sh_opt,
        fr_ref, fr_opt, fr_ref / fr_opt,
        bt_ref, bt_opt, bt_ref / bt_opt,
        sf_ref, sf_opt, sf_ref / sf_opt,
    );

    // Additional color, lookup, and glyph-blit BEFORE->AFTER micro-benchmarks:
    // 1. app_accent: runtime 65 KiB icons.txt scan vs compile-time O(1) hash table
    const ICONS_REF: &str = include_str!("../../../assets/icons/icons.txt");
    let ref_app_accent = |name: &str| -> Option<u32> {
        ICONS_REF.lines().find_map(|l| {
            let mut w = l.split_whitespace();
            if w.next()? != "tint" || w.next()? != name { return None; }
            u32::from_str_radix(w.next()?, 16).ok().filter(|c| *c <= 0xFF_FFFF)
        })
    };
    let names = ["spindle", "valentine", "splicy", "nonesuch", "vegavis", "dreamroot"];
    let aa_iters = if cfg!(debug_assertions) { 5u64 } else { 500u64 };
    let aa_ref = measure_ns(aa_iters, || {
        let mut s = 0u64;
        for &n in &names {
            s = s.wrapping_add(ref_app_accent(black_box(n)).unwrap_or(0) as u64);
        }
        s
    });
    let aa_opt = measure_ns(aa_iters * 200, || {
        let mut s = 0u64;
        for &n in &names {
            s = s.wrapping_add(app_accent(black_box(n)).unwrap_or(0) as u64);
        }
        s
    });

    // 2. premultiply_argb: 3x hardware div/255 vs division-free SWAR
    let ref_premul = |c: u32| -> u32 {
        let a = c >> 24;
        if a == 255 { return c; }
        if a == 0 { return 0; }
        let r = (((c >> 16) & 0xFF) * a + 127) / 255;
        let g = (((c >> 8) & 0xFF) * a + 127) / 255;
        let b = ((c & 0xFF) * a + 127) / 255;
        (a << 24) | (r << 16) | (g << 8) | b
    };
    let mut pixels = vec![0u32; 4096];
    for (i, p) in pixels.iter_mut().enumerate() {
        *p = ((i as u32).wrapping_mul(0x9E37_79B9)) | (((i & 0xFE) as u32) << 24);
    }
    let pm_iters = if cfg!(debug_assertions) { 5u64 } else { 500u64 };
    let pm_ref = measure_ns(pm_iters, || {
        let mut acc = 0u64;
        for &p in black_box(&pixels) {
            acc = acc.wrapping_add(ref_premul(p) as u64);
        }
        acc
    });
    let pm_opt = measure_ns(pm_iters, || {
        let mut acc = 0u64;
        for &p in black_box(&pixels) {
            acc = acc.wrapping_add(premultiply_argb(p) as u64);
        }
        acc
    });

    // 3. luminance: libm/f32 powf vs 256-entry exact LUT
    let ref_lum = |c: u32| -> f32 {
        let lin = |v: u32| {
            let v = (v & 0xFF) as f32 / 255.0;
            if v <= 0.03928 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * lin(c >> 16) + 0.7152 * lin(c >> 8) + 0.0722 * lin(c)
    };
    let lum_iters = if cfg!(debug_assertions) { 5u64 } else { 200u64 };
    let lum_ref = measure_ns(lum_iters, || {
        let mut acc = 0.0f32;
        for &p in black_box(&pixels) {
            acc += ref_lum(p);
        }
        acc.to_bits() as u64
    });
    let lum_opt = measure_ns(lum_iters, || {
        let mut acc = 0.0f32;
        for &p in black_box(&pixels) {
            acc += luminance(p);
        }
        acc.to_bits() as u64
    });

    // 4. blit_glyph_coverage: per-pixel bounds-checked scalar vs slice-zipped hoisted
    let ref_blit = |buf: &mut [u32], stride: usize, buf_h: usize, dx: i32, dy: i32, gw: usize, gh: usize, cov: &[u8], fg: u32| {
        let fg = rgb(fg);
        for gy in 0..gh {
            let py = dy + gy as i32;
            if py < 0 || py >= buf_h as i32 { continue; }
            let row = py as usize * stride;
            let grow = gy * gw;
            for gx in 0..gw {
                let px = dx + gx as i32;
                if px < 0 || px >= stride as i32 { continue; }
                let a = cov[grow + gx];
                if a == 0 { continue; }
                let idx = row + px as usize;
                buf[idx] = if a == 255 { fg } else { ref_mix_rgb(buf[idx], fg, a) };
            }
        }
    };
    let cov: Vec<u8> = (0..(24 * 32)).map(|i| ((i * 37) & 0xFF) as u8).collect();
    let bl_iters = if cfg!(debug_assertions) { 10u64 } else { 1000u64 };
    buf_ref.fill(0x0013_161F);
    buf_opt.fill(0x0013_161F);
    let bl_ref = measure_ns(bl_iters, || {
        ref_blit(black_box(&mut buf_ref), 320, 240, 20, 20, 24, 32, black_box(&cov), 0x00F1_F5F9);
        buf_ref[30 * 320 + 30] as u64
    });
    let bl_opt = measure_ns(bl_iters, || {
        blit_glyph_coverage(black_box(&mut buf_opt), 320, 240, 20, 20, 24, 32, black_box(&cov), 0x00F1_F5F9);
        buf_opt[30 * 320 + 30] as u64
    });
    assert_eq!(buf_ref, buf_opt);

    eprintln!(
        "bench_extra: app_accent(6x) {:.1}->{:.1}ns ({:.1}x) | premul(4k) {:.1}->{:.1}ns ({:.1}x) | luminance(4k) {:.1}->{:.1}ns ({:.1}x) | blit_glyph {:.1}->{:.1}ns ({:.1}x)",
        aa_ref, aa_opt, aa_ref / aa_opt,
        pm_ref, pm_opt, pm_ref / pm_opt,
        lum_ref, lum_opt, lum_ref / lum_opt,
        bl_ref, bl_opt, bl_ref / bl_opt,
    );
}

// ---- Exhaustive Color Math Parity & Adversarial Edge Tests -----------------

#[test]
fn div255_round_exhaustive_all_65026_inputs_and_extremes() {
    for x in 0..=65_025u32 {
        assert_eq!(div255_round(x), (x + 127) / 255, "div255_round({x})");
    }
    // Extreme u32 values must never overflow even under -C overflow-checks=on.
    for &x in &[65_026u32, 1_000_000, u32::MAX - 128, u32::MAX - 1, u32::MAX] {
        let _ = div255_round(x);
    }
}

#[test]
fn premultiply_and_blend_over_argb_exact_parity() {
    // Exhaustive premultiply across all 256 alpha * 256 channel values with distinct R/G/B lanes.
    for a in 0..=255u32 {
        for v in 0..=255u32 {
            let r = v;
            let g = (v ^ 0x5A) & 0xFF;
            let b = 255 - v;
            let c = (a << 24) | (r << 16) | (g << 8) | b;
            let want = if a == 0 {
                0
            } else {
                let pr = (r * a + 127) / 255;
                let pg = (g * a + 127) / 255;
                let pb = (b * a + 127) / 255;
                (a << 24) | (pr << 16) | (pg << 8) | pb
            };
            assert_eq!(premultiply_argb(c), want, "premultiply_argb({c:#010x})");
        }
    }

    // Source-over parity across opaque dst, translucent dst, and edge alphas.
    let ref_over = |dst: u32, src: u32| -> u32 {
        let sa = src >> 24;
        if sa == 255 { return src; }
        if sa == 0 { return dst; }
        let da = dst >> 24;
        if da == 0 { return src; }
        let inv_sa = 255 - sa;
        let da_term = da * inv_sa;
        let denom = sa * 255 + da_term;
        let out_a = (denom + 127) / 255;
        let half = denom / 2;
        let sa255 = sa * 255;
        let ch = |shift: u32| {
            let sc = (src >> shift) & 0xFF;
            let dc = (dst >> shift) & 0xFF;
            (sc * sa255 + dc * da_term + half) / denom
        };
        (out_a << 24) | (ch(16) << 16) | (ch(8) << 8) | ch(0)
    };
    let alphas = [0u32, 1, 17, 64, 127, 128, 200, 254, 255];
    let colors = [0x00_0000u32, 0xFF_FFFF, 0xD6_336C, 0x0B_0D12, 0x38_BDF8, 0xA7_8BFA];
    for &da in &alphas {
        for &sa in &alphas {
            for &dc in &colors {
                for &sc in &colors {
                    let dst = (da << 24) | dc;
                    let src = (sa << 24) | sc;
                    let got = blend_over_argb(dst, src);
                    let want = ref_over(dst, src);
                    if da == 255 {
                        assert_eq!(got, 0xFF00_0000 | ref_mix_rgb(dst, src, sa as u8));
                    } else {
                        assert_eq!(got, want, "blend_over_argb({dst:#010x}, {src:#010x})");
                    }
                }
            }
        }
    }
}

#[test]
fn parse_hex_color_valid_and_adversarial_c1_inputs() {
    assert_eq!(parse_hex_color("#f0a"), Some(0xFFFF_00AA));
    assert_eq!(parse_hex_color("#F0A8"), Some(0x88FF_00AA));
    assert_eq!(parse_hex_color("#D6336C"), Some(0xFFD6_336C));
    assert_eq!(parse_hex_color("#d6336c80"), Some(0x80D6_336C));
    assert_eq!(parse_hex_color("0xD6336C"), Some(0xFFD6_336C));
    assert_eq!(parse_hex_color("0X80D6336C"), Some(0x80D6_336C));
    assert_eq!(parse_hex_color("5c3b26"), Some(0xFF5C_3B26));

    // Reject empty, wrong lengths, whitespace, controls, DEL (0x7F), C1 (>= 0x80), and non-hex.
    for bad in [
        "",
        "#",
        "#12",
        "#12345",
        "#1234567",
        "#123456789",
        " #ffffff",
        "#ffffff ",
        "#fff\n",
        "#ff\0ff",
        "#ff\x7fff",
        "#ff\u{0080}ff",
        "#ff\u{009f}ff",
        "#日本語",
        "0x12345",
        "0x1234567",
        "0x123456789",
        "12345",
        "1234567",
        "zzzzzz",
        "#gggggg",
        "rgb(0,0,0)",
    ] {
        assert_eq!(parse_hex_color(bad), None, "expected None for {bad:?}");
    }
}

#[test]
fn mix_parity_and_nan_inf_out_of_range_hardening() {
    let ref_mix_valid = |a: u32, b: u32, t: f32| -> u32 {
        let m = |s: u32| {
            let (x, y) = ((a >> s) & 0xFF, (b >> s) & 0xFF);
            ((x as f32 + (y as f32 - x as f32) * t + 0.5) as u32) << s
        };
        m(24) | m(16) | m(8) | m(0)
    };
    let pairs = [
        (0x0000_0000u32, 0xFFFF_FFFFu32),
        (0xFF0B_0D12, 0x80F4_3F5E),
        (0x1234_5678, 0xFEDC_BA98),
        (0xFFD6_336C, 0xFFD6_336C),
    ];
    for &(a, b) in &pairs {
        for step in 0..=100 {
            let t = step as f32 / 100.0;
            assert_eq!(mix(a, b, t), ref_mix_valid(a, b, t), "mix({a:#x}, {b:#x}, {t})");
        }
        // NaN, -Inf, negative -> a; +Inf, >1.0 -> b (never channel bleed!)
        assert_eq!(mix(a, b, f32::NAN), a);
        assert_eq!(mix(a, b, f32::NEG_INFINITY), a);
        assert_eq!(mix(a, b, -0.0), a);
        assert_eq!(mix(a, b, -0.5), a);
        assert_eq!(mix(a, b, -1e30), a);
        assert_eq!(mix(a, b, f32::INFINITY), b);
        assert_eq!(mix(a, b, 1.5), b);
        assert_eq!(mix(a, b, 1e30), b);
    }
    // Contrast bounds & finiteness across arbitrary colors.
    let c = contrast(0x0000_0000, 0xFFFF_FFFF);
    assert!((c - 21.0).abs() < 1e-4);
    assert_eq!(contrast(0x1234_5678, 0x1234_5678), 1.0);
}

#[test]
fn app_accent_and_app_accents_exact_parity_with_icons_txt() {
    const ICONS_REF: &str = include_str!("../../../assets/icons/icons.txt");
    let ref_all: Vec<(&str, u32)> = ICONS_REF
        .lines()
        .filter_map(|l| {
            let mut w = l.split_whitespace();
            if w.next()? != "tint" { return None; }
            let name = w.next()?;
            Some((name, u32::from_str_radix(w.next()?, 16).ok()?))
        })
        .collect();
    let got_all: Vec<(&str, u32)> = app_accents().collect();
    assert_eq!(got_all, ref_all);
    assert!(got_all.len() >= 25);
    for &(name, col) in &ref_all {
        assert_eq!(app_accent(name), (col <= 0xFF_FFFF).then_some(col), "app_accent({name:?})");
    }
    // Adversarial lookups (empty, C1, huge string, whitespace, NUL)
    let huge = "a".repeat(16_384);
    for bad in ["", " ", " spindle", "spindle ", "spindle\0", "\x7f", "\u{0080}", "\u{009f}", "nonesuch", &huge] {
        assert_eq!(app_accent(bad), None, "expected None for {bad:?}");
    }
}

#[test]
fn adversarial_oob_overflow_zero_size_hardening() {
    let pal = CandyPalette::dark();
    let mut buf = vec![0x0011_2233u32; 32 * 32];
    let mut empty: [u32; 0] = [];

    // Zero-size & undersized buffers
    fill_rounded_rect(&mut empty, 0, 0, 0, 0, 10, 10, 4, 0x00FF_00FF);
    fill_rounded_rect(&mut buf, usize::MAX, 2, 0, 0, 10, 10, 4, 0x00FF_00FF);
    draw_noir_shadow(&mut empty, 0, 0, 0, 0, 10, 10, 4, 8, 128);
    draw_noir_shadow(&mut buf, usize::MAX, 2, 0, 0, 10, 10, 4, 8, 128);
    draw_noir_divider(&mut buf, usize::MAX, 2, 0, 0, 10, &pal);
    blit_glyph_coverage(&mut buf, 32, 32, 0, 0, usize::MAX, 2, &[255; 16], 0x00FF_FFFF);

    // Extreme i32 coordinates, huge widths/heights/radii/spreads under -C overflow-checks=on
    fill_rounded_rect(&mut buf, 32, 32, -100_000, -100_000, 200_000, 200_000, 50_000, 0x00AA_BBCC);
    fill_rounded_rect(&mut buf, 32, 32, i32::MIN, i32::MIN, i32::MAX, i32::MAX, i32::MAX, 0x00AA_BBCC);
    draw_candy_button(&mut buf, 32, 32, -100_000, -100_000, 200_000, 200_000, 50_000, ButtonStyle::Primary, ButtonState::Hover, &pal);
    draw_candy_panel(&mut buf, 32, 32, i32::MIN / 2, i32::MIN / 2, i32::MAX, i32::MAX, 40_000, &pal);
    draw_candy_toolbar(&mut buf, 32, 32, -10_000_000, -10_000_000, 20_000_000, 20_000_000, &pal);
    draw_candy_toggle(&mut buf, 32, 32, i32::MAX - 2, i32::MAX - 2, 20, 12, true, ButtonState::Rest, &pal);
    draw_candy_swatch(&mut buf, 32, 32, i32::MIN, i32::MIN, i32::MAX, 0x00FF_00FF, true, true, &pal);
    draw_noir_shadow(&mut buf, 32, 32, -10, -10, 50_000, 50_000, 20_000, 5_000, 128);
    draw_noir_shadow(&mut buf, 32, 32, i32::MIN, i32::MIN, 100, 100, 10, 50, 128);
    // Regression tests for extreme billion-pixel spread/radius corners (must complete instantly
    // in u128 arithmetic with zero saturation hang or linear sqrt scan).
    draw_noir_shadow(&mut buf, 32, 32, -1_900_000_000, -1_900_000_000, 600_000_000, 600_000_000, 300_000_000, 2_000_000_000, 128);
    draw_noir_shadow(&mut buf, 32, 32, -500_000_000, -500_000_000, 2_000_000_000, 2_000_000_000, 1_000_000_000, 2_000_000_000, 128);
    // Left-corner extreme spread/radius variant (mirror of right-corner repro).
    draw_noir_shadow(&mut buf, 32, 32, 1_300_000_000, -1_900_000_000, 600_000_000, 600_000_000, 300_000_000, 2_000_000_000, 128);
    draw_noir_card(&mut buf, 32, 32, -5, -5, 40, 40, 10, true, &pal);

    // segment_rect huge segment counts
    let (sx, sw) = segment_rect(0, 1_000_000, 500_000, 499_999);
    assert!(sx > 0 && sw > 0);
    assert_eq!(segment_rect(0, 100, 0, 0), (0, 0));

    // blit_glyph_coverage extreme coordinates
    let cov = [128u8; 8 * 8];
    blit_glyph_coverage(&mut buf, 32, 32, i32::MIN, i32::MIN, 8, 8, &cov, 0x00FF_FFFF);
    blit_glyph_coverage(&mut buf, 32, 32, i32::MAX, i32::MAX, 8, 8, &cov, 0x00FF_FFFF);
    blit_glyph_coverage(&mut buf, 32, 32, -4, -4, 8, 8, &cov, 0x00FF_FFFF);
}

#[cfg(feature = "chrome")]
#[test]
fn noir_chrome_adversarial_hardening_and_icon_size_collision() {
    use sex_theme::noir_chrome::{scrollbar, text_field, Canvas, Face, Ink, Rect};

    let pal = CandyPalette::dark();
    let mut px = vec![pal.bg; 64 * 64];
    // Canvas::new overflow guard
    assert!(Canvas::new(&mut px, usize::MAX, 2).is_none());
    assert!(Canvas::new(&mut px, 65, 65).is_none());

    // Rect overflow guards
    let big = Rect::new(i32::MAX - 5, i32::MAX - 5, 100, 100);
    assert_eq!(big.right(), i32::MAX);
    assert_eq!(big.bottom(), i32::MAX);
    assert!(big.contains(i32::MAX - 1, i32::MAX - 1));
    assert_eq!(big.inset(i32::MAX, i32::MAX).w, 0);

    let mut c = Canvas::new(&mut px, 64, 64).unwrap();
    let mut ink = Ink::new();

    // Non-char-boundary caret inside multi-byte UTF-8 text must NOT panic!
    let utf8_text = "日本語テスト";
    for caret in 0..=utf8_text.len() + 3 {
        text_field(&mut c, &mut ink, &pal, Rect::new(2, 2, 60, 24), None, utf8_text, "ph", Some(caret));
    }

    // Extreme coords in Ink::text and Ink::icon
    ink.text(&mut c, i32::MIN, i32::MIN, 100, 13, Face::Regular, pal.text, "hello");
    assert!(!ink.icon(&mut c, sex_icons::Kind::Line, "close", 0, 0, 0, pal.text));
    assert!(!ink.icon(&mut c, sex_icons::Kind::Line, "close", 0, 0, usize::MAX, pal.text));

    // Cache-key regression test: side=16 followed by side=272 (16 + 256) previously collided
    // because of `side as u8`, causing an OOB panic!
    let mut big_px = vec![pal.bg; 280 * 280];
    let mut big_c = Canvas::new(&mut big_px, 280, 280).unwrap();
    assert!(ink.icon(&mut big_c, sex_icons::Kind::Line, "close", 4, 4, 16, pal.text));
    assert!(ink.icon(&mut big_c, sex_icons::Kind::Line, "close", 4, 4, 272, pal.text));

    // Scrollbar with extreme total count must not overflow i64
    let thumb = scrollbar(&mut c, &pal, Rect::new(0, 0, 10, 60), usize::MAX, 10, usize::MAX / 2, true);
    assert!(!thumb.is_empty());
}
