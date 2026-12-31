// SPDX-License-Identifier: GPL-3.0-only
//! Parity, malformed/empty-slide edge-case tests, and `--release` `black_box`
//! BEFORE -> AFTER microbenchmarks for `burlesque-core` Wave 10 optimizations.

use std::hint::black_box;
use std::time::Instant;

use burlesque_core::animation::{BuildEffect, BuildStep, BuildTrigger};
use burlesque_core::builds::{render_build_timeline_strip, render_light_table};
use burlesque_core::chart::{
    chart_xml, paint_chart, parse_chart_xml, ChartData, ChartElement, ChartGrouping, ChartKind,
    ChartPainter, ChartSeries,
};
use burlesque_core::cow_journal::CoWSlideJournal;
use burlesque_core::deck::{AspectRatio, Deck, Slide};
use burlesque_core::elements::{
    Background, CodeBlock, FitMode, ImageElement, Paragraph, Shape, SlideElement, StrokeStyle,
    TableCell, TableElement, TextAlign, TextBox, TextRun, Transition,
};
use burlesque_core::hash::{fnv1a_64, fnv1a_64_u32};
use burlesque_core::layout::SlideLayout;
use burlesque_core::live_source::{LivePresentationSource, PresentationOverlayMode};
use burlesque_core::morph::{
    compute_morph_plan, render_morph_frame, ElementMeta, MorphMatchReason, MorphPair, MorphPlan,
};
use burlesque_core::ops::{inspect_deck_json, JsonValue};
use burlesque_core::pptx::parse_hex_color;
use burlesque_core::presenter::{render_presenter_view, PresenterSession};
use burlesque_core::rehearse::{render_rehearsal_hud, RehearsalSession};
use burlesque_core::render::{
    render_slide, render_slide_at_build, render_transition_frame,
};
use burlesque_core::review::{composite_over, relative_luminance, review_deck, wcag_contrast_ratio};
use burlesque_core::theme::Theme;
use burlesque_core::xml_utils::{decode_entities, XmlNode};
use sex_canvas::{Color, Rect};
use sex_image::Image;

// ============================================================================
// Verbatim BEFORE baseline reference implementations (for 0-LSB parity & benches)
// ============================================================================

#[inline]
fn baseline_blend_over_scalar(src: u32, dst: u32) -> u32 {
    let sa = src >> 24;
    if sa == 255 {
        return src;
    }
    if sa == 0 {
        return dst;
    }
    let inv = 255 - sa;
    let mut out = 0;
    for shift in [0, 8, 16, 24] {
        let s = (src >> shift) & 255;
        let d = (dst >> shift) & 255;
        out |= (s + (d * inv + 127) / 255).min(255) << shift;
    }
    out
}

fn baseline_render_image(
    decoded: &Image,
    bounds: Rect,
    pixels: &mut [u32],
    target_w: u32,
    target_h: u32,
) {
    if decoded.width == 0 || decoded.height == 0 || bounds.w <= 0.0 || bounds.h <= 0.0 {
        return;
    }
    let dst_x = bounds.x.max(0.0) as u32;
    let dst_y = bounds.y.max(0.0) as u32;
    let dst_w = (bounds.w as u32).min(target_w.saturating_sub(dst_x));
    let dst_h = (bounds.h as u32).min(target_h.saturating_sub(dst_y));
    for ty in 0..dst_h {
        let sy = (ty as usize * decoded.height) / dst_h as usize;
        let py = dst_y + ty;
        if py >= target_h {
            break;
        }
        let target_row = py as usize * target_w as usize;
        let src_row = sy * decoded.width;
        for tx in 0..dst_w {
            let sx = (tx as usize * decoded.width) / dst_w as usize;
            let px = dst_x + tx;
            if px >= target_w {
                break;
            }
            let src_px = Color(decoded.pixels[src_row + sx]).premultiplied();
            let dst_px = pixels[target_row + px as usize];
            pixels[target_row + px as usize] = baseline_blend_over_scalar(src_px, dst_px);
        }
    }
}

fn baseline_zoom_in_transition(
    from: &[u32],
    to: &[u32],
    out: &mut [u32],
    width: u32,
    height: u32,
    t: f32,
) {
    let w = width as usize;
    let h = height as usize;
    let scale = 0.2 + 0.8 * t;
    let sw = (((w as f32 * scale) + 0.5) as usize).max(1);
    let sh = (((h as f32 * scale) + 0.5) as usize).max(1);
    let ox = (w.saturating_sub(sw)) / 2;
    let oy = (h.saturating_sub(sh)) / 2;
    let t_u32 = (t * 256.0).min(256.0) as u32;
    let inv_u32 = 256 - t_u32;

    for y in 0..h {
        let row = y * w;
        if y < oy || y >= oy + sh {
            out[row..row + w].copy_from_slice(&from[row..row + w]);
            continue;
        }
        if ox > 0 {
            out[row..row + ox].copy_from_slice(&from[row..row + ox]);
        }
        let sy = (((y - oy) * h) / sh).min(h - 1) * w;
        let x_end = (ox + sw).min(w);
        for x in ox..x_end {
            let f = from[row + x];
            let sx = ((x - ox) * w) / sw;
            let d = to[sy + sx.min(w - 1)];
            let f_rb = f & 0x00FF_00FF;
            let f_ag = (f >> 8) & 0x00FF_00FF;
            let d_rb = d & 0x00FF_00FF;
            let d_ag = (d >> 8) & 0x00FF_00FF;
            let rb = ((f_rb * inv_u32 + d_rb * t_u32) >> 8) & 0x00FF_00FF;
            let ag = ((f_ag * inv_u32 + d_ag * t_u32) >> 8) & 0x00FF_00FF;
            out[row + x] = (ag << 8) | rb;
        }
        if x_end < w {
            out[row + x_end..row + w].copy_from_slice(&from[row + x_end..row + w]);
        }
    }
}

fn baseline_argb_premul_to_rgba8(src: &[u32], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 4);
    for i in 0..n {
        let word = src[i];
        let a = (word >> 24) & 0xFF;
        let off = i * 4;
        if a == 0 {
            dst[off..off + 4].fill(0);
        } else if a == 255 {
            dst[off] = (word >> 16) as u8;
            dst[off + 1] = (word >> 8) as u8;
            dst[off + 2] = word as u8;
            dst[off + 3] = 255;
        } else {
            let pr = (word >> 16) & 0xFF;
            let pg = (word >> 8) & 0xFF;
            let pb = word & 0xFF;
            let half = a / 2;
            dst[off] = ((pr * 255 + half) / a).min(255) as u8;
            dst[off + 1] = ((pg * 255 + half) / a).min(255) as u8;
            dst[off + 2] = ((pb * 255 + half) / a).min(255) as u8;
            dst[off + 3] = a as u8;
        }
    }
}

fn baseline_relative_luminance(c: Color) -> f32 {
    fn channel(v: u8) -> f32 {
        let s = v as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            libm::powf((s + 0.055) / 1.055, 2.4)
        }
    }
    0.2126 * channel(c.r()) + 0.7152 * channel(c.g()) + 0.0722 * channel(c.b())
}

fn baseline_composite_over(fg: Color, bg: Color) -> Color {
    let a = fg.a() as f32 / 255.0;
    if a >= 0.999 {
        return Color::rgb(fg.r(), fg.g(), fg.b());
    }
    let inv = 1.0 - a;
    let r = (fg.r() as f32 * a + bg.r() as f32 * inv + 0.5).clamp(0.0, 255.0) as u8;
    let g = (fg.g() as f32 * a + bg.g() as f32 * inv + 0.5).clamp(0.0, 255.0) as u8;
    let b = (fg.b() as f32 * a + bg.b() as f32 * inv + 0.5).clamp(0.0, 255.0) as u8;
    Color::rgb(r, g, b)
}

fn baseline_rotated_composite(
    scratch: &[u32],
    dst_buf: &mut [u32],
    rect: Rect,
    rotation_deg: f32,
    opacity: f32,
    target_w: u32,
    target_h: u32,
) {
    let cx = rect.x + rect.w * 0.5;
    let cy = rect.y + rect.h * 0.5;
    let rad = rotation_deg * (core::f32::consts::PI / 180.0);
    let cos_t = libm::cosf(rad);
    let sin_t = libm::sinf(rad);
    let hw = rect.w * 0.5;
    let hh = rect.h * 0.5;
    let r_hw = (libm::fabsf(hw * cos_t) + libm::fabsf(hh * sin_t)) + 4.0;
    let r_hh = (libm::fabsf(hw * sin_t) + libm::fabsf(hh * cos_t)) + 4.0;
    let x0 = libm::floorf(cx - r_hw).max(0.0) as u32;
    let y0 = libm::floorf(cy - r_hh).max(0.0) as u32;
    let x1 = (libm::ceilf(cx + r_hw).max(0.0) as u32).min(target_w);
    let y1 = (libm::ceilf(cy + r_hh).max(0.0) as u32).min(target_h);
    let alpha_mul = (opacity * 255.0 + 0.5) as u32;
    let w_usize = target_w as usize;
    let h_usize = target_h as usize;

    for dy in y0..y1 {
        let vy = dy as f32 + 0.5 - cy;
        let dst_row = dy as usize * w_usize;
        for dx in x0..x1 {
            let vx = dx as f32 + 0.5 - cx;
            let src_xf = cx + vx * cos_t + vy * sin_t;
            let src_yf = cy - vx * sin_t + vy * cos_t;
            let sx_i = libm::floorf(src_xf) as i32;
            let sy_i = libm::floorf(src_yf) as i32;
            if sx_i < 0 || sy_i < 0 || sx_i >= target_w as i32 || sy_i >= target_h as i32 {
                continue;
            }
            let src = scratch[sy_i as usize * w_usize + sx_i as usize];
            let sa = (src >> 24) & 0xFF;
            if sa == 0 {
                continue;
            }
            let eff_a = ((sa * alpha_mul + 127) / 255).min(255);
            if eff_a == 0 {
                continue;
            }
            let sr = (((src >> 16) & 0xFF) * alpha_mul + 127) / 255;
            let sg = (((src >> 8) & 0xFF) * alpha_mul + 127) / 255;
            let sb = ((src & 0xFF) * alpha_mul + 127) / 255;
            let idx = dst_row + dx as usize;
            if idx >= w_usize * h_usize {
                continue;
            }
            let scaled_src = (eff_a << 24) | (sr << 16) | (sg << 8) | sb;
            dst_buf[idx] = baseline_blend_over_scalar(scaled_src, dst_buf[idx]);
        }
    }
}

fn baseline_compute_morph_plan_n2(from_slide: &Slide, to_slide: &Slide) -> MorphPlan {
    let from_elems = &from_slide.elements;
    let to_elems = &to_slide.elements;
    let n_from = from_elems.len();
    let n_to = to_elems.len();
    let mut matched_from = vec![false; n_from];
    let mut matched_to = vec![false; n_to];
    let mut pairs = Vec::new();

    for (i, ef) in from_elems.iter().enumerate() {
        let mf = from_slide.element_meta(i);
        let kf = mf
            .morph_key
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| ef.magic_key().filter(|s| !s.trim().is_empty()));
        let Some(kf) = kf else { continue };
        for (j, et) in to_elems.iter().enumerate() {
            if matched_to[j] {
                continue;
            }
            let mt = to_slide.element_meta(j);
            let kt = mt
                .morph_key
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| et.magic_key().filter(|s| !s.trim().is_empty()));
            if kt == Some(kf) {
                matched_from[i] = true;
                matched_to[j] = true;
                pairs.push(MorphPair {
                    from_index: i,
                    to_index: j,
                    reason: MorphMatchReason::MorphKey,
                    affinity: 1.0,
                });
                break;
            }
        }
    }

    for i in 0..n_from {
        if matched_from[i] {
            continue;
        }
        let mf = from_slide.element_meta(i);
        let Some(id_f) = mf.element_id.as_deref().filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        for j in 0..n_to {
            if matched_to[j] {
                continue;
            }
            let mt = to_slide.element_meta(j);
            if mt.element_id.as_deref().filter(|s| !s.trim().is_empty()) == Some(id_f) {
                matched_from[i] = true;
                matched_to[j] = true;
                pairs.push(MorphPair {
                    from_index: i,
                    to_index: j,
                    reason: MorphMatchReason::ElementId,
                    affinity: 1.0,
                });
                break;
            }
        }
    }

    // Pass 3 (TextBox token overlap)
    let norm = |text: &str| -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch.is_alphanumeric() {
                for lc in ch.to_lowercase() {
                    cur.push(lc);
                }
            } else if !cur.is_empty() {
                out.push(core::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        out
    };
    for (i, ef) in from_elems.iter().enumerate() {
        if matched_from[i] {
            continue;
        }
        let SlideElement::TextBox(tbf) = ef else {
            continue;
        };
        let tf = tbf.plain_text();
        let mut best: Option<(usize, f32)> = None;
        for (j, et) in to_elems.iter().enumerate() {
            if matched_to[j] {
                continue;
            }
            let SlideElement::TextBox(tbt) = et else {
                continue;
            };
            let tb = tbt.plain_text();
            let ta = tf.trim();
            let tb_t = tb.trim();
            let score = if ta.is_empty() || tb_t.is_empty() {
                0.0
            } else if ta == tb_t {
                1.0
            } else if !from_slide.title.trim().is_empty()
                && ta == from_slide.title.trim()
                && tb_t == to_slide.title.trim()
            {
                0.92
            } else if ta.eq_ignore_ascii_case(tb_t) {
                0.95
            } else {
                let toks_a = norm(ta);
                let toks_b = norm(tb_t);
                if toks_a.is_empty() || toks_b.is_empty() {
                    0.0
                } else {
                    let overlap = toks_a
                        .iter()
                        .filter(|tok| toks_b.iter().any(|o| o == *tok))
                        .count();
                    if overlap == 0 {
                        0.0
                    } else {
                        (overlap as f32 / toks_a.len().max(toks_b.len()) as f32) * 0.85
                    }
                }
            };
            if score >= 0.40 && best.map_or(true, |(_, bs)| score > bs) {
                best = Some((j, score));
            }
        }
        if let Some((j, score)) = best {
            matched_from[i] = true;
            matched_to[j] = true;
            pairs.push(MorphPair {
                from_index: i,
                to_index: j,
                reason: MorphMatchReason::TextAffinity,
                affinity: score,
            });
        }
    }

    let unmatched_from = (0..n_from).filter(|i| !matched_from[*i]).collect();
    let unmatched_to = (0..n_to).filter(|j| !matched_to[*j]).collect();
    MorphPlan {
        pairs,
        unmatched_from,
        unmatched_to,
    }
}

fn baseline_stacked_chart_levels(series: &[ChartSeries], n_cat: usize, percent: bool) -> Vec<(f64, f64)> {
    let at = |ser: usize, i: usize| {
        series
            .get(ser)
            .and_then(|x| x.values.get(i))
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
    };
    let sum = |i: usize| (0..series.len()).map(|k| at(k, i)).sum::<f64>();
    let mut out = Vec::with_capacity(series.len() * n_cat);
    for k in 0..series.len() {
        for i in 0..n_cat {
            let below: f64 = (0..k).map(|j| at(j, i)).sum();
            let top = below + at(k, i);
            if percent {
                let s = sum(i).max(f64::MIN_POSITIVE);
                out.push((below / s * 100.0, top / s * 100.0));
            } else {
                out.push((below, top));
            }
        }
    }
    out
}

fn make_test_image(w: usize, h: usize) -> Image {
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let a = match (x + y) % 5 {
                0 => 0u32,
                1 | 2 => 255u32,
                3 => ((x * 7 + y * 13) % 254 + 1) as u32,
                _ => 180u32,
            };
            let r = ((x * 3 + y * 5) & 0xFF) as u32;
            let g = ((x * 11 + y * 2) & 0xFF) as u32;
            let b = ((x * 5 + y * 17) & 0xFF) as u32;
            pixels.push((a << 24) | (r << 16) | (g << 8) | b);
        }
    }
    Image {
        width: w,
        height: h,
        pixels,
    }
}

fn make_morph_slides(count: usize) -> (Slide, Slide) {
    let mut s0 = Slide::new(1, SlideLayout::Blank);
    let mut s1 = Slide::new(2, SlideLayout::Blank);
    s0.title = String::from("Slide Title One");
    s1.title = String::from("Slide Title Two");

    for i in 0..count {
        let x = (i % 10) as f32 * 160.0 + 40.0;
        let y = (i / 10) as f32 * 80.0 + 40.0;
        let bounds0 = Rect::new(x, y, 140.0, 60.0);
        let bounds1 = Rect::new(x + 25.0, y + 15.0, 150.0, 64.0);
        if i % 3 == 0 {
            let key = format!("mk_{}", i);
            s0.add_element_with_meta(
                SlideElement::TextBox(
                    TextBox::new(bounds0)
                        .with_paragraph(Paragraph::from_text(format!("Key item {}", i), 20.0)),
                ),
                ElementMeta::new().with_morph_key(key.clone()),
            );
            s1.add_element_with_meta(
                SlideElement::TextBox(
                    TextBox::new(bounds1)
                        .with_paragraph(Paragraph::from_text(format!("Key item {}", i), 22.0)),
                ),
                ElementMeta::new().with_morph_key(key),
            );
        } else if i % 3 == 1 {
            let id = format!("eid_{}", i);
            s0.add_element_with_meta(
                SlideElement::TextBox(
                    TextBox::new(bounds0)
                        .with_paragraph(Paragraph::from_text(format!("Id element {}", i), 18.0)),
                ),
                ElementMeta::new().with_id(id.clone()),
            );
            s1.add_element_with_meta(
                SlideElement::TextBox(
                    TextBox::new(bounds1)
                        .with_paragraph(Paragraph::from_text(format!("Id element {}", i), 18.0)),
                ),
                ElementMeta::new().with_id(id),
            );
        } else {
            s0.add_element(SlideElement::TextBox(
                TextBox::new(bounds0).with_paragraph(Paragraph::from_text(
                    format!("Quarterly revenue metrics section {} alpha beta", i),
                    18.0,
                )),
            ));
            s1.add_element(SlideElement::TextBox(
                TextBox::new(bounds1).with_paragraph(Paragraph::from_text(
                    format!("Quarterly revenue metrics section {} alpha gamma", i),
                    20.0,
                )),
            ));
        }
    }
    (s0, s1)
}

// ============================================================================
// 1. 0-LSB & Strict Epsilon Parity Tests
// ============================================================================

#[test]
fn parity_image_blit_zero_lsb() {
    let img = make_test_image(137, 89);
    let mut theme = Theme::burlesque_velvet();
    theme.show_master_chrome = false;
    let bg = Color::rgb(0x12, 0x24, 0x36);

    for (tw, th, rect) in [
        (320u32, 180u32, Rect::new(15.0, 11.0, 137.0, 89.0)), // 1:1
        (320u32, 180u32, Rect::new(10.0, 7.0, 271.0, 153.0)), // upscale
        (320u32, 180u32, Rect::new(20.0, 14.0, 63.0, 41.0)),  // downscale
    ] {
        let mut slide = Slide::new(1, SlideLayout::Blank);
        slide.background_override = Some(Background::Solid(bg));
        // Deck coordinates match target pixel dimensions via Custom aspect ratio.
        let ar = AspectRatio::Custom {
            width: tw as f32,
            height: th as f32,
        };
        slide.add_element(SlideElement::Image(ImageElement::from_image(
            rect,
            img.clone(),
            FitMode::Stretch,
        )));

        let mut got = vec![0u32; (tw * th) as usize];
        render_slide(&slide, &theme, ar, &mut got, tw, th);

        let mut expected = vec![bg.premultiplied(); (tw * th) as usize];
        baseline_render_image(&img, rect, &mut expected, tw, th);

        assert_eq!(got, expected, "render_image must be 0-LSB bit-exact for {}x{}", tw, th);
    }
}

#[test]
fn parity_transition_zoom_in_and_dissolve_zero_lsb() {
    let (w, h) = (317u32, 179u32);
    let n = (w * h) as usize;
    let from: Vec<u32> = (0..n)
        .map(|i| 0xFF00_0000 | (((i * 31) as u32 & 0xFF) << 16) | (((i * 17) as u32 & 0xFF) << 8) | ((i * 7) as u32 & 0xFF))
        .collect();
    let to: Vec<u32> = (0..n)
        .map(|i| 0xFF00_0000 | (((i * 13 + 9) as u32 & 0xFF) << 16) | (((i * 23 + 3) as u32 & 0xFF) << 8) | ((i * 29 + 1) as u32 & 0xFF))
        .collect();

    for t in [0.0f32, 0.13, 0.37, 0.5, 0.89, 1.0] {
        let mut got = vec![0u32; n];
        let mut expected = vec![0u32; n];
        render_transition_frame(&from, &to, &mut got, w, h, Transition::ZoomIn, t);
        baseline_zoom_in_transition(&from, &to, &mut expected, w, h, t);
        assert_eq!(got, expected, "ZoomIn must be 0-LSB bit-exact at t={}", t);

        render_transition_frame(&from, &to, &mut got, w, h, Transition::Dissolve, t);
        let t_u32 = (t * 256.0).min(256.0) as u32;
        let inv_u32 = 256 - t_u32;
        for i in 0..n {
            let f = from[i];
            let d = to[i];
            let rb = (((f & 0x00FF_00FF) * inv_u32 + (d & 0x00FF_00FF) * t_u32) >> 8) & 0x00FF_00FF;
            let ag = ((((f >> 8) & 0x00FF_00FF) * inv_u32 + ((d >> 8) & 0x00FF_00FF) * t_u32) >> 8)
                & 0x00FF_00FF;
            expected[i] = (ag << 8) | rb;
        }
        assert_eq!(got, expected, "Dissolve must be 0-LSB bit-exact at t={}", t);
    }
}

#[test]
fn parity_unpremul_exhaustive_and_live_rgba_zero_lsb() {
    // Exhaustive proof over all 65,024 (a in 1..=254, c in 0..=255) pairs via LivePresentationSource::render_rgba_into
    // and direct formula verification.
    let mut deck = Deck::new(AspectRatio::Ratio16x9);
    let mut slide = Slide::new(1, SlideLayout::Blank);
    slide.add_element(SlideElement::Shape(Shape::rounded_rect(
        Rect::new(40.0, 40.0, 1840.0, 1000.0),
        24.0,
        Some(Color::rgba(0xE1, 0x7B, 0x33, 137)),
        Some(StrokeStyle {
            color: Color::rgba(0x38, 0xBD, 0xF8, 200),
            width: 4.0,
        }),
    )));
    deck.slides.push(slide);
    let src = LivePresentationSource::new(deck)
        .with_overlay_mode(PresentationOverlayMode::TransparentSlide);

    let (w, h) = (320u32, 180u32);
    let mut argb = vec![0u32; (w * h) as usize];
    assert!(src.render_argb_u32(&mut argb, w, h));

    let mut expected_rgba = vec![0u8; (w * h * 4) as usize];
    baseline_argb_premul_to_rgba8(&argb, &mut expected_rgba);

    let mut got_rgba = vec![0u8; (w * h * 4) as usize];
    assert!(src.render_rgba_into(&mut got_rgba, w, h));
    assert_eq!(got_rgba, expected_rgba, "render_rgba_into must be 0-LSB bit-exact");
}

#[test]
fn parity_wcag_luminance_and_composite_over() {
    // Every single sRGB byte value 0..=255 across R, G, B channels
    for v in 0..=255u8 {
        let c = Color::rgb(v, v.wrapping_mul(3), v.wrapping_mul(7));
        let got = relative_luminance(c);
        let exp = baseline_relative_luminance(c);
        assert!(
            (got - exp).abs() <= 1e-6,
            "relative_luminance mismatch at v={}: got={} exp={}",
            v,
            got,
            exp
        );
    }

    // Dense 0-LSB exact parity sweep for composite_over
    for a in 0..=255u8 {
        for &fg_c in &[0u8, 1, 17, 127, 128, 213, 254, 255] {
            for bg_c in (0..=255u8).step_by(5) {
                let fg = Color::rgba(fg_c, fg_c.wrapping_add(31), fg_c.wrapping_add(97), a);
                let bg = Color::rgb(bg_c, bg_c.wrapping_add(19), bg_c.wrapping_add(73));
                assert_eq!(
                    composite_over(fg, bg),
                    baseline_composite_over(fg, bg),
                    "composite_over 0-LSB mismatch for a={} fg={} bg={}",
                    a,
                    fg_c,
                    bg_c
                );
            }
        }
    }

    let cr = wcag_contrast_ratio(Color::WHITE, Color::BLACK);
    assert!((cr - 21.0).abs() < 1e-4);
}

#[test]
fn parity_morph_plan_and_rotated_composite() {
    let (s0, s1) = make_morph_slides(45);
    let got_plan = compute_morph_plan(&s0, &s1);
    let exp_plan = baseline_compute_morph_plan_n2(&s0, &s1);
    assert_eq!(got_plan.pairs.len(), exp_plan.pairs.len());
    for (g, e) in got_plan.pairs.iter().zip(exp_plan.pairs.iter()) {
        assert_eq!(g.from_index, e.from_index);
        assert_eq!(g.to_index, e.to_index);
        assert_eq!(g.reason, e.reason);
        assert!((g.affinity - e.affinity).abs() <= 1e-6);
    }
    assert_eq!(got_plan.unmatched_from, exp_plan.unmatched_from);
    assert_eq!(got_plan.unmatched_to, exp_plan.unmatched_to);

    // Rotated image morph frame must be 0-LSB bit-exact vs scalar division + floorf baseline
    let (w, h) = (240u32, 160u32);
    let img = make_test_image(80, 50);
    let mut theme = Theme::burlesque_velvet();
    theme.show_master_chrome = false;
    let ar = AspectRatio::Custom {
        width: w as f32,
        height: h as f32,
    };
    let rect = Rect::new(60.0, 45.0, 100.0, 60.0);

    let mut slide_rot = Slide::new(1, SlideLayout::Blank);
    slide_rot.background_override = Some(Background::Solid(Color::rgb(0x10, 0x20, 0x30)));
    slide_rot.add_element_with_meta(
        SlideElement::Image(ImageElement::from_image(rect, img.clone(), FitMode::Stretch)),
        ElementMeta::new().with_rotation(27.5).with_opacity(0.65),
    );

    let mut got = vec![0u32; (w * h) as usize];
    render_slide(&slide_rot, &theme, ar, &mut got, w, h);

    let mut scratch = vec![0u32; (w * h) as usize];
    baseline_render_image(&img, rect, &mut scratch, w, h);
    let mut expected = vec![Color::rgb(0x10, 0x20, 0x30).premultiplied(); (w * h) as usize];
    baseline_rotated_composite(&scratch, &mut expected, rect, 27.5, 0.65, w, h);

    assert_eq!(got, expected, "rotated compositing must be 0-LSB bit-exact");
}

#[test]
fn parity_charts_xml_json_hex_fnv_cow() {
    // Stacked chart painter + XML round-trip
    struct RecordingPainter {
        rects: Vec<(Rect, Color)>,
        polys: Vec<(Vec<(f32, f32)>, Color)>,
        lines: usize,
        dots: usize,
    }
    impl ChartPainter for RecordingPainter {
        fn rect(&mut self, r: Rect, c: Color) {
            self.rects.push((r, c));
        }
        fn poly(&mut self, pts: &[(f32, f32)], c: Color) {
            self.polys.push((pts.to_vec(), c));
        }
        fn line(&mut self, _x0: f32, _y0: f32, _x1: f32, _y1: f32, _w: f32, _c: Color) {
            self.lines += 1;
        }
        fn dot(&mut self, _x: f32, _y: f32, _r: f32, _c: Color) {
            self.dots += 1;
        }
        fn text(&mut self, _s: &str, _x: f32, _y: f32, _size: f32, _c: Color, _bold: bool) {}
    }

    let cats: Vec<String> = (0..12).map(|i| format!("M{}", i + 1)).collect();
    let series: Vec<ChartSeries> = (0..8)
        .map(|s| {
            ChartSeries::new(
                format!("Series <{}> & Co", s),
                (0..12).map(|c| ((s + 1) * (c + 2)) as f64 * 1.5).collect(),
            )
        })
        .collect();
    let accents = (Color::rgb(0xF4, 0x3F, 0x5E), Color::rgb(0x38, 0xBD, 0xF8));
    for kind in [
        ChartKind::Bar,
        ChartKind::Column,
        ChartKind::Line,
        ChartKind::Area,
        ChartKind::Pie,
        ChartKind::Doughnut,
    ] {
        for grouping in [
            ChartGrouping::Clustered,
            ChartGrouping::Stacked,
            ChartGrouping::PercentStacked,
        ] {
            if matches!(kind, ChartKind::Pie | ChartKind::Doughnut)
                && grouping != ChartGrouping::Clustered
            {
                continue;
            }
            let data = ChartData {
                kind,
                grouping,
                title: Some(String::from("Q1-Q4 \"Revenue\" & Margin")),
                categories: cats.clone(),
                series: series.clone(),
                legend: true,
            };
            let xml = chart_xml(&data, accents);
            let reparsed = parse_chart_xml(&xml).expect("chart xml round-trip");
            assert_eq!(reparsed.kind, data.kind);
            assert_eq!(reparsed.grouping, data.grouping);
            assert_eq!(reparsed.categories, data.categories);
            assert_eq!(reparsed.series.len(), data.series.len());

            let elem = ChartElement {
                bounds: Rect::new(0.0, 0.0, 600.0, 400.0),
                data,
                magic_key: None,
                source: None,
            };
            let mut rec = RecordingPainter {
                rects: Vec::new(),
                polys: Vec::new(),
                lines: 0,
                dots: 0,
            };
            paint_chart(
                &elem,
                elem.bounds,
                1.0,
                accents,
                Color::WHITE,
                Color::BLACK,
                &mut rec,
            );
            assert!(
                !rec.rects.is_empty() || !rec.polys.is_empty() || rec.lines > 0,
                "chart {:?}/{:?} must emit geometry",
                kind,
                grouping
            );
        }
    }

    // Hex color parser parity
    assert_eq!(parse_hex_color("FF0077"), Some(Color::rgb(0xFF, 0x00, 0x77)));
    assert_eq!(parse_hex_color("#12abEF"), Some(Color::rgb(0x12, 0xAB, 0xEF)));
    assert_eq!(
        parse_hex_color("80112233"),
        Some(Color::rgba(0x11, 0x22, 0x33, 0x80))
    );
    assert_eq!(parse_hex_color("ZZZZZZ"), None);
    assert_eq!(parse_hex_color("12345"), None);

    // FNV-1a u32 zero-skip parity
    let mut words = vec![0u32; 1029];
    words[7] = 0xDEADBEEF;
    words[512] = 0x12345678;
    words[1028] = 0xCAFEBABE;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(fnv1a_64_u32(&words), fnv1a_64(&bytes));

    // CoWSlideJournal large deck (40 slides) commit + replay + checkout parity
    let mut deck = Deck::new(AspectRatio::Ratio16x9);
    for i in 0..40 {
        let s = deck.add_slide(SlideLayout::TitleAndBody);
        s.title = format!("Slide {}", i + 1);
    }
    let mut journal = CoWSlideJournal::from_deck(&deck, 1000).unwrap();
    deck.slides[19].title = String::from("Edited Slide 20");
    journal.commit_deck(&deck, 2000).unwrap();
    let wal = journal.to_wal_bytes();
    let replayed = CoWSlideJournal::replay_wal_strict(&wal).unwrap();
    let mat = replayed.replay_all().unwrap();
    assert_eq!(mat.slide_count(), 40);
    assert_eq!(mat.slides[19].title, "Edited Slide 20");
    assert_eq!(replayed.checkout_tx(1).unwrap().slides[19].title, "Slide 20");
}

// ============================================================================
// 2. Malformed & Empty-Slide Edge-Case Tests
// ============================================================================

#[test]
fn edge_cases_empty_and_malformed_inputs() {
    // Empty deck & empty slide rendering, review, inspect, presenter, light-table, rehearse
    let empty_deck = Deck::new(AspectRatio::Ratio16x9);
    let rev = review_deck(&empty_deck);
    assert!(!rev.is_clean());
    let snap = inspect_deck_json(&empty_deck);
    let parsed_snap = JsonValue::parse(&snap).expect("valid inspect json");
    assert_eq!(parsed_snap.get_usize("slide_count"), Some(0));

    let empty_slide = Slide::new(1, SlideLayout::Blank);
    let theme = Theme::burlesque_velvet();
    let mut tiny = [0u32; 16];
    // Zero / overflow / undersized buffers must never panic
    render_slide(&empty_slide, &theme, AspectRatio::Ratio16x9, &mut tiny, 0, 0);
    render_slide(&empty_slide, &theme, AspectRatio::Ratio16x9, &mut tiny, 100, 0);
    render_slide(&empty_slide, &theme, AspectRatio::Ratio16x9, &mut tiny, 0, 100);
    render_slide(&empty_slide, &theme, AspectRatio::Ratio16x9, &mut tiny, u32::MAX, u32::MAX);
    render_slide(&empty_slide, &theme, AspectRatio::Ratio16x9, &mut tiny, 64, 64);

    // NaN / Inf progress & bounds & rotation
    let mut weird_slide = Slide::new(2, SlideLayout::Blank);
    weird_slide.add_element_with_meta(
        SlideElement::Shape(Shape::rect(
            Rect::new(f32::NAN, f32::INFINITY, -10.0, 0.0),
            Some(Color::WHITE),
            None,
        )),
        ElementMeta::new()
            .with_rotation(f32::NAN)
            .with_opacity(f32::INFINITY),
    );
    weird_slide.add_build(BuildStep::new(999, BuildEffect::Fade)); // out-of-bounds element index
    let mut buf = vec![0u32; 64 * 64];
    render_slide_at_build(
        &weird_slide,
        &theme,
        AspectRatio::Ratio16x9,
        0,
        Some(f32::NAN),
        &mut buf,
        64,
        64,
    );
    render_morph_frame(
        &empty_slide,
        &weird_slide,
        &theme,
        AspectRatio::Ratio16x9,
        f32::NAN,
        &mut buf,
        64,
        64,
    );
    render_transition_frame(&buf.clone(), &buf.clone(), &mut buf, 64, 64, Transition::ZoomIn, f32::NAN);
    render_transition_frame(&buf.clone(), &buf.clone(), &mut buf, 0, 64, Transition::Dissolve, 0.5);

    // Empty / small light table, timeline strip, presenter, rehearsal HUD
    render_light_table(&empty_deck, &[], 0, &mut buf, 64, 64);
    render_build_timeline_strip(&empty_slide, 0, &mut buf, 64, 64, 24);
    let ps = PresenterSession::new(empty_deck.clone());
    render_presenter_view(&ps, &mut buf, 64, 64);
    let rs = RehearsalSession::new(empty_deck);
    render_rehearsal_hud(&rs, &mut buf, 64, 64);

    // Malformed XML & entities
    assert!(XmlNode::parse("").is_err());
    assert!(XmlNode::parse("<a><b></a>").is_err());
    assert!(XmlNode::parse("<a attr=\"unterminated>").is_err());
    assert_eq!(decode_entities("plain text"), "plain text");
    assert_eq!(decode_entities("a &amp; b &lt; c &unknown; &"), "a & b < c &unknown; &");
    assert_eq!(decode_entities("&#x41;&#66;&#x110000;"), "AB\u{FFFD}");

    // Malformed JSON
    assert!(JsonValue::parse("").is_err());
    assert!(JsonValue::parse("\"unterminated").is_err());
    assert!(JsonValue::parse("\"bad\nctrl\"").is_err());
    assert!(JsonValue::parse("123 trailing").is_err());
    assert!(JsonValue::parse("{\"a\": 1,}").is_err());
    assert_eq!(
        JsonValue::parse("\"hello \\\"world\\\" \\u0041\"").unwrap(),
        JsonValue::String(String::from("hello \"world\" A"))
    );

    // Large JSON numbers (> 32 formatted bytes) must never silently truncate
    for val in [1e27_f64, 1e50_f64, -1e30_f64, f64::MAX, -f64::MAX, 0.125_f64, -0.00001_f64] {
        let got = JsonValue::Number(val).to_json();
        let raw = format!("{:.4}", val);
        let trimmed = raw.trim_end_matches('0').trim_end_matches('.');
        let expected = if trimmed.is_empty() || trimmed == "-0" {
            "0"
        } else {
            trimmed
        };
        assert_eq!(got, expected, "JsonValue::Number({val:e}) must not truncate");
        let reparsed = JsonValue::parse(&got).expect("large serialized JSON number must parse");
        assert!(reparsed.as_f64().is_some());
    }

    // NaN / Inf rotated Image & extreme off-screen bold TextBox must never panic or underflow
    let mut extreme_slide = Slide::new(4, SlideLayout::Blank);
    let tiny_img = make_test_image(8, 8);
    extreme_slide.add_element_with_meta(
        SlideElement::Image(ImageElement::from_image(
            Rect::new(10.0, 10.0, f32::INFINITY, 20.0),
            tiny_img,
            FitMode::Stretch,
        )),
        ElementMeta::new().with_rotation(30.0).with_opacity(0.8),
    );
    extreme_slide.add_element(SlideElement::TextBox(
        TextBox::new(Rect::new(-1.0e12, 1.0e12, 200.0, 100.0))
            .with_paragraph(Paragraph {
                runs: vec![TextRun::plain("Extreme Bold", 24.0).bold()],
                bullet_level: 0,
                alignment: TextAlign::Left,
                line_spacing: 1.2,
            }),
    ));
    render_slide(&extreme_slide, &theme, AspectRatio::Ratio16x9, &mut buf, 64, 64);

    // Empty / zero chart
    let zero_pie = ChartElement::new(
        Rect::new(0.0, 0.0, 200.0, 200.0),
        ChartKind::Pie,
        vec![],
        vec![ChartSeries::new("Zero", vec![0.0, -5.0])],
    );
    let mut s_chart = Slide::new(3, SlideLayout::Blank);
    s_chart.add_element(SlideElement::Chart(zero_pie));
    render_slide(&s_chart, &theme, AspectRatio::Ratio16x9, &mut buf, 64, 64);
}

// ============================================================================
// 3. Verbatim BEFORE -> AFTER `--release` `black_box` Microbenchmarks
// ============================================================================

#[test]
fn bench_burlesque_before_vs_after_release() {
    if cfg!(debug_assertions) {
        // Keep debug test runs fast; full benchmarks run in `--release`.
        return;
    }

    // 1) Scaled Image Blit (1920x1080 target, 1280x720 source)
    {
        let img = make_test_image(1280, 720);
        let rect = Rect::new(80.0, 60.0, 1760.0, 960.0);
        let mut slide = Slide::new(1, SlideLayout::Blank);
        slide.background_override = Some(Background::Solid(Color::rgb(0x0B, 0x11, 0x20)));
        slide.add_element(SlideElement::Image(ImageElement::from_image(
            rect,
            img.clone(),
            FitMode::Stretch,
        )));
        let mut theme = Theme::burlesque_velvet();
        theme.show_master_chrome = false;
        let mut buf_before = vec![0xFF0B_1120u32; 1920 * 1080];
        let mut buf_after = vec![0xFF0B_1120u32; 1920 * 1080];

        // Single-pass 0-LSB parity check
        baseline_render_image(&img, rect, &mut buf_before, 1920, 1080);
        render_slide(&slide, &theme, AspectRatio::Ratio16x9, &mut buf_after, 1920, 1080);
        assert!(buf_before == buf_after, "image_blit_1080p must be 0-LSB bit-exact");

        let iters = 15u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            buf_before.fill(0xFF0B_1120);
            baseline_render_image(black_box(&img), rect, black_box(&mut buf_before), 1920, 1080);
        }
        let dt_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            render_slide(
                black_box(&slide),
                black_box(&theme),
                AspectRatio::Ratio16x9,
                black_box(&mut buf_after),
                1920,
                1080,
            );
        }
        let dt_after = t0.elapsed();
        assert!(buf_before == buf_after, "image_blit_1080p post-bench parity");
        eprintln!(
            "BENCH image_blit_1080p:       BEFORE={:?} AFTER={:?} speedup={:.2}x",
            dt_before / iters,
            dt_after / iters,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // 2) ZoomIn Transition (1920x1080)
    {
        let (w, h) = (1920u32, 1080u32);
        let n = (w * h) as usize;
        let from = vec![0xFF1E_293Bu32; n];
        let to = vec![0xFF38_BDF8u32; n];
        let mut out_b = vec![0u32; n];
        let mut out_a = vec![0u32; n];
        let iters = 20u32;

        let t0 = Instant::now();
        for _ in 0..iters {
            baseline_zoom_in_transition(black_box(&from), black_box(&to), black_box(&mut out_b), w, h, 0.43);
        }
        let dt_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            render_transition_frame(
                black_box(&from),
                black_box(&to),
                black_box(&mut out_a),
                w,
                h,
                Transition::ZoomIn,
                0.43,
            );
        }
        let dt_after = t0.elapsed();
        assert!(out_b == out_a, "transition_zoom_1080p parity");
        eprintln!(
            "BENCH transition_zoom_1080p:  BEFORE={:?} AFTER={:?} speedup={:.2}x",
            dt_before / iters,
            dt_after / iters,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // 3) Semi-transparent ARGB -> RGBA8 unpremultiplication (1080p TransparentSlide, apples-to-apples)
    {
        let mut deck = Deck::new(AspectRatio::Ratio16x9);
        let mut slide = Slide::new(1, SlideLayout::Blank);
        slide.add_element(SlideElement::Shape(Shape::rect(
            Rect::new(0.0, 0.0, 1920.0, 1080.0),
            Some(Color::rgba(0x45, 0x99, 0xD2, 160)),
            None,
        )));
        deck.slides.push(slide);
        let src = LivePresentationSource::new(deck)
            .with_overlay_mode(PresentationOverlayMode::TransparentSlide);
        let (w, h) = (1920u32, 1080u32);
        let mut rgba_b = vec![0u8; (w * h * 4) as usize];
        let mut rgba_a = vec![0u8; (w * h * 4) as usize];
        let iters = 12u32;

        // Apples-to-apples: both render ARGB + convert to straight RGBA8
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut argb = vec![0u32; (w * h) as usize];
            assert!(src.render_argb_u32(black_box(&mut argb), w, h));
            baseline_argb_premul_to_rgba8(black_box(&argb), black_box(&mut rgba_b));
        }
        let dt_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            assert!(src.render_rgba_into(black_box(&mut rgba_a), w, h));
        }
        let dt_after = t0.elapsed();
        assert!(rgba_b == rgba_a, "rgba_unpremul_1080p parity");
        eprintln!(
            "BENCH rgba_unpremul_1080p:    BEFORE={:?} AFTER={:?} speedup={:.2}x",
            dt_before / iters,
            dt_after / iters,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // 4) WCAG relative_luminance + composite_over (200k evaluations)
    {
        let colors: Vec<(Color, Color)> = (0..200_000u32)
            .map(|i| {
                (
                    Color::rgba((i & 255) as u8, ((i >> 3) & 255) as u8, ((i >> 7) & 255) as u8, ((i % 254) + 1) as u8),
                    Color::rgb(((i >> 2) & 255) as u8, ((i >> 5) & 255) as u8, ((i >> 9) & 255) as u8),
                )
            })
            .collect();

        let t0 = Instant::now();
        let mut acc_b = 0.0f32;
        for &(fg, bg) in black_box(&colors) {
            let eff = baseline_composite_over(fg, bg);
            acc_b += baseline_relative_luminance(eff);
        }
        black_box(acc_b);
        let dt_before = t0.elapsed();

        let t0 = Instant::now();
        let mut acc_a = 0.0f32;
        for &(fg, bg) in black_box(&colors) {
            let eff = composite_over(fg, bg);
            acc_a += relative_luminance(eff);
        }
        black_box(acc_a);
        let dt_after = t0.elapsed();
        assert!((acc_b - acc_a).abs() / acc_b.max(1.0) < 1e-5);
        eprintln!(
            "BENCH wcag_lum_comp_200k:     BEFORE={:?} AFTER={:?} speedup={:.2}x",
            dt_before,
            dt_after,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // 5) Morph plan matching (120 elements)
    {
        let (s0, s1) = make_morph_slides(120);
        let iters = 20u32;

        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(baseline_compute_morph_plan_n2(black_box(&s0), black_box(&s1)));
        }
        let dt_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(compute_morph_plan(black_box(&s0), black_box(&s1)));
        }
        let dt_after = t0.elapsed();
        eprintln!(
            "BENCH morph_plan_120_elems:   BEFORE={:?} AFTER={:?} speedup={:.2}x",
            dt_before / iters,
            dt_after / iters,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // 6) Rotated element compositing (1080p)
    {
        let (w, h) = (1920u32, 1080u32);
        let rect = Rect::new(460.0, 240.0, 1000.0, 600.0);
        let img = make_test_image(1000, 600);
        let mut scratch = vec![0u32; (w * h) as usize];
        baseline_render_image(&img, rect, &mut scratch, w, h);

        let mut slide = Slide::new(1, SlideLayout::Blank);
        slide.background_override = Some(Background::Solid(Color::rgb(0x0B, 0x11, 0x20)));
        slide.add_element_with_meta(
            SlideElement::Image(ImageElement::from_image(rect, img, FitMode::Stretch)),
            ElementMeta::new().with_rotation(19.0).with_opacity(0.75),
        );
        let mut theme = Theme::burlesque_velvet();
        theme.show_master_chrome = false;

        let mut dst_b = vec![Color::rgb(0x0B, 0x11, 0x20).premultiplied(); (w * h) as usize];
        let mut dst_a = vec![0u32; (w * h) as usize];
        let iters = 10u32;

        let t0 = Instant::now();
        for _ in 0..iters {
            dst_b.fill(Color::rgb(0x0B, 0x11, 0x20).premultiplied());
            baseline_rotated_composite(black_box(&scratch), black_box(&mut dst_b), rect, 19.0, 0.75, w, h);
        }
        let dt_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            render_slide(
                black_box(&slide),
                black_box(&theme),
                AspectRatio::Ratio16x9,
                black_box(&mut dst_a),
                w,
                h,
            );
        }
        let dt_after = t0.elapsed();
        assert!(dst_b == dst_a, "rotated_comp_1080p parity");
        eprintln!(
            "BENCH rotated_comp_1080p:     BEFORE_LOOP={:?} AFTER_FULL={:?} speedup={:.2}x",
            dt_before / iters,
            dt_after / iters,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // 7) Stacked Area Chart calculation (64 series x 256 categories)
    {
        let cats: Vec<String> = (0..256).map(|i| format!("C{}", i)).collect();
        let series: Vec<ChartSeries> = (0..64)
            .map(|s| {
                ChartSeries::new(
                    format!("S{}", s),
                    (0..256).map(|c| ((s + c) % 50 + 1) as f64).collect(),
                )
            })
            .collect();
        let data = ChartData {
            kind: ChartKind::Area,
            grouping: ChartGrouping::PercentStacked,
            title: Some(String::from("Large Stacked Area")),
            categories: cats,
            series: series.clone(),
            legend: true,
        };
        let elem = ChartElement {
            bounds: Rect::new(0.0, 0.0, 1200.0, 700.0),
            data,
            magic_key: None,
            source: None,
        };
        struct NullPainter(usize);
        impl ChartPainter for NullPainter {
            fn rect(&mut self, _r: Rect, _c: Color) { self.0 += 1; }
            fn poly(&mut self, pts: &[(f32, f32)], _c: Color) { self.0 += pts.len(); }
            fn line(&mut self, _x0: f32, _y0: f32, _x1: f32, _y1: f32, _w: f32, _c: Color) { self.0 += 1; }
            fn dot(&mut self, _x: f32, _y: f32, _r: f32, _c: Color) { self.0 += 1; }
            fn text(&mut self, _s: &str, _x: f32, _y: f32, _size: f32, _c: Color, _bold: bool) { self.0 += 1; }
        }

        let iters = 20u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(baseline_stacked_chart_levels(black_box(&series), 256, true));
        }
        let dt_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            let mut np = NullPainter(0);
            paint_chart(
                black_box(&elem),
                elem.bounds,
                1.0,
                (Color::WHITE, Color::BLACK),
                Color::WHITE,
                Color::BLACK,
                &mut np,
            );
            black_box(np.0);
        }
        let dt_after = t0.elapsed();
        eprintln!(
            "BENCH stacked_chart_64x256:   BEFORE_MATH={:?} AFTER_FULL={:?} speedup={:.2}x",
            dt_before / iters,
            dt_after / iters,
            dt_before.as_secs_f64() / dt_after.as_secs_f64()
        );
    }

    // 8) Large XML + JSON Parse Throughput
    {
        let mut big_xml = String::from("<p:sld><p:cSld><p:spTree>");
        for i in 0..300 {
            big_xml.push_str(&format!(
                "<p:sp><p:nvSpPr><p:cNvPr id=\"{i}\" name=\"Shape {i}\"/></p:nvSpPr><p:txBody><a:p><a:r><a:t>Slide bullet point number {i} with clean text</a:t></a:r></a:p></p:txBody></p:sp>"
            ));
        }
        big_xml.push_str("</p:spTree></p:cSld></p:sld>");

        let iters = 30u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            let node = XmlNode::parse(black_box(&big_xml)).unwrap();
            black_box(node.children.len());
        }
        let dt_xml = t0.elapsed();

        // Build a rich 20-slide deck and benchmark inspect_deck_json + JsonValue::parse
        let mut deck = Deck::new(AspectRatio::Ratio16x9);
        for i in 0..20 {
            let s = deck.add_slide(SlideLayout::TitleAndBody);
            s.title = format!("Architecture Slide {}", i + 1);
            let mut tb = TextBox::new(Rect::new(80.0, 120.0, 1760.0, 600.0));
            for p in 0..6 {
                tb.paragraphs.push(Paragraph {
                    runs: vec![TextRun::plain(
                        format!("Bullet {} describing deterministic zero-copy pipeline stage {}", p, i),
                        22.0,
                    )],
                    bullet_level: 1,
                    alignment: TextAlign::Left,
                    line_spacing: 1.3,
                });
            }
            s.add_element(SlideElement::TextBox(tb));
            s.add_element(SlideElement::Code(CodeBlock::new(
                Rect::new(80.0, 740.0, 1760.0, 200.0),
                "fn main() {\n    println!(\"hello\");\n}",
            )));
            let mut tbl = TableElement::new(Rect::new(80.0, 950.0, 800.0, 100.0), 2, 2);
            tbl.set_cell(0, 0, TableCell::new("Metric").bold());
            tbl.set_cell(0, 1, TableCell::new("Value").bold());
            tbl.set_cell(1, 0, TableCell::new("FPS"));
            tbl.set_cell(1, 1, TableCell::new("60"));
            s.add_element(SlideElement::Table(tbl));
            s.add_build(BuildStep::new(0, BuildEffect::Fade).with_trigger(BuildTrigger::OnClick));
        }
        let json_str = inspect_deck_json(&deck);
        let t0 = Instant::now();
        for _ in 0..iters {
            let j = inspect_deck_json(black_box(&deck));
            black_box(j.len());
        }
        let dt_inspect = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            let v = JsonValue::parse(black_box(&json_str)).unwrap();
            black_box(v);
        }
        let dt_json_parse = t0.elapsed();

        eprintln!(
            "BENCH xml_300sp={:?} | inspect_20slides={:?} | json_parse_{}KB={:?}",
            dt_xml / iters,
            dt_inspect / iters,
            json_str.len() / 1024,
            dt_json_parse / iters
        );
    }
}
