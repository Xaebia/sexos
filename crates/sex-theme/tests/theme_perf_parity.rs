// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive 0-LSB bit-exact parity tests and `--release` micro-benchmarks for
//! `sex-theme` (`mix_rgb`, `draw_noir_shadow`, `fill_rounded_rect`, `draw_candy_button`,
//! `draw_candy_panel` / `draw_candy_surface`, `luminance`, and `noir_chrome` when enabled).

use std::hint::black_box;
use std::time::Instant;

use sex_theme::candy_ui::{
    draw_candy_button, draw_candy_panel, fill_rounded_rect, mix_rgb, rgb, ButtonState, ButtonStyle,
    CandyPalette,
};
use sex_theme::noir_ui::{draw_noir_card, draw_noir_shadow};
use sex_theme::{luminance, Mode};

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
}
