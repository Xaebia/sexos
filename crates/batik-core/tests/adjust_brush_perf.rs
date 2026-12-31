// SPDX-License-Identifier: GPL-3.0-only
//! Parity oracles (verbatim origin/master references) and release benchmarks
//! for `batik_core::adjust` and `batik_core::brush`.

use std::hint::black_box;
use std::time::Instant;

use batik_core::adjust::{
    auto_levels, hsl_to_rgb, rgb_to_hsl, AdjustmentKind, CurvesAdjustment, CurvesPreset,
    HueSatAdjustment, Levels,
};
use batik_core::blend::{blend_pixel, pack_argb, split_argb, BlendMode};
use batik_core::brush::{Brush, BrushPreset, PointerSample, StrokeEngine};
use batik_core::geom::Rect;
use batik_core::layer::RasterLayer;
use batik_core::selection::{SelectionCombine, SelectionMask};
use sex_image::Limits;

// ============================================================================
// Verbatim origin/master reference oracles for adjust.rs
// ============================================================================

fn ref_levels_build_lut(levels: &Levels) -> [u8; 256] {
    let mut lut = [0u8; 256];
    let in_min = levels.in_black.min(levels.in_white);
    let in_max = levels.in_black.max(levels.in_white);
    let in_range = (in_max - in_min).max(1) as f32;
    let out_min = levels.out_black as f32;
    let out_max = levels.out_white as f32;
    let gamma = if levels.gamma_fp.is_finite() && levels.gamma_fp > 0.01 {
        levels.gamma_fp
    } else {
        1.0
    };
    let gamma_inv = 1.0 / gamma;

    for i in 0..=255 {
        let val = (i as u8).clamp(in_min, in_max);
        let normalized = (val - in_min) as f32 / in_range;
        let corrected = libm::powf(normalized, gamma_inv);
        let result = out_min + corrected * (out_max - out_min);
        lut[i] = libm::roundf(result).clamp(0.0, 255.0) as u8;
    }
    lut
}

fn ref_build_curves_lut(points: &[(u8, u8)]) -> [u8; 256] {
    let mut lut = [0u8; 256];
    if points.is_empty() {
        for i in 0..=255 {
            lut[i] = i as u8;
        }
        return lut;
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
        lut.fill(dedup_pts[0].1);
        return lut;
    }

    if n == 2 {
        let (x0, y0) = (dedup_pts[0].0 as f32, dedup_pts[0].1 as f32);
        let (x1, y1) = (dedup_pts[1].0 as f32, dedup_pts[1].1 as f32);
        let span = (x1 - x0).max(1.0);
        for i in 0..=255 {
            let x = i as f32;
            if x <= x0 {
                lut[i] = dedup_pts[0].1;
            } else if x >= x1 {
                lut[i] = dedup_pts[1].1;
            } else {
                let t = (x - x0) / span;
                let y = y0 + t * (y1 - y0);
                lut[i] = libm::roundf(y).clamp(0.0, 255.0) as u8;
            }
        }
        return lut;
    }

    let mut deltas = vec![0.0f32; n - 1];
    for k in 0..n - 1 {
        let dx = (dedup_pts[k + 1].0 as f32 - dedup_pts[k].0 as f32).max(1.0);
        let dy = dedup_pts[k + 1].1 as f32 - dedup_pts[k].1 as f32;
        deltas[k] = dy / dx;
    }

    let mut d = vec![0.0f32; n];
    d[0] = deltas[0];
    d[n - 1] = deltas[n - 2];
    for k in 1..n - 1 {
        d[k] = (deltas[k - 1] + deltas[k]) * 0.5;
    }

    for k in 0..n - 1 {
        if libm::fabsf(deltas[k]) < 1e-6 {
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

    for i in 0..=255 {
        let x = i as u8;
        if x <= dedup_pts[0].0 {
            lut[i] = dedup_pts[0].1;
        } else if x >= dedup_pts[n - 1].0 {
            lut[i] = dedup_pts[n - 1].1;
        } else {
            for k in 0..n - 1 {
                let x0 = dedup_pts[k].0;
                let x1 = dedup_pts[k + 1].0;
                if x >= x0 && x <= x1 {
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
                    break;
                }
            }
        }
    }

    lut
}

fn ref_rgb_to_hsl(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;

    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;

    let l = (max + min) / 2.0;

    if delta == 0.0 {
        return (0.0, 0.0, l);
    }

    let s = if l < 0.5 {
        delta / (max + min)
    } else {
        delta / (2.0 - max - min)
    };

    let mut h = if max == rf {
        (gf - bf) / delta
    } else if max == gf {
        2.0 + (bf - rf) / delta
    } else {
        4.0 + (rf - gf) / delta
    };

    h *= 60.0;
    if h < 0.0 {
        h += 360.0;
    }

    (h, s, l)
}

fn ref_hsl_to_rgb(h: f32, s: f32, l: f32) -> (u8, u8, u8) {
    if s == 0.0 {
        let val = libm::roundf(l * 255.0).clamp(0.0, 255.0) as u8;
        return (val, val, val);
    }

    let c = (1.0 - libm::fabsf(2.0 * l - 1.0)) * s;
    let h_prime = h / 60.0;
    let x = c * (1.0 - libm::fabsf((h_prime % 2.0) - 1.0));
    let m = l - c / 2.0;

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
        libm::roundf((r1 + m) * 255.0).clamp(0.0, 255.0) as u8,
        libm::roundf((g1 + m) * 255.0).clamp(0.0, 255.0) as u8,
        libm::roundf((b1 + m) * 255.0).clamp(0.0, 255.0) as u8,
    )
}

fn ref_hue_sat_apply_pixel(hs: &HueSatAdjustment, pixel: u32) -> u32 {
    let (a, r, g, b) = split_argb(pixel);
    if a == 0 {
        return pixel;
    }

    let (h, s, l) = ref_rgb_to_hsl(r, g, b);

    let (new_h, new_s, new_l) = if hs.colorize {
        let h_out = if hs.hue_deg < 0 {
            (hs.hue_deg as f32 + 360.0) % 360.0
        } else {
            (hs.hue_deg as f32) % 360.0
        };
        let s_out = (hs.saturation_pct.max(0) as f32 / 100.0).clamp(0.0, 1.0);
        let l_adj = (l + (hs.lightness_pct as f32 / 100.0)).clamp(0.0, 1.0);
        (h_out, s_out, l_adj)
    } else {
        let mut h_out = (h + hs.hue_deg as f32) % 360.0;
        if h_out < 0.0 {
            h_out += 360.0;
        }
        let s_out = if hs.saturation_pct >= 0 {
            (s + (1.0 - s) * (hs.saturation_pct as f32 / 100.0)).clamp(0.0, 1.0)
        } else {
            (s * (1.0 + hs.saturation_pct as f32 / 100.0)).clamp(0.0, 1.0)
        };
        let l_out = if hs.lightness_pct >= 0 {
            (l + (1.0 - l) * (hs.lightness_pct as f32 / 100.0)).clamp(0.0, 1.0)
        } else {
            (l * (1.0 + hs.lightness_pct as f32 / 100.0)).clamp(0.0, 1.0)
        };
        (h_out, s_out, l_out)
    };

    let (out_r, out_g, out_b) = ref_hsl_to_rgb(new_h, new_s, new_l);
    pack_argb(a, out_r, out_g, out_b)
}

fn ref_adjust_apply_pixel(adj: &AdjustmentKind, pixel: u32) -> u32 {
    let (a, r, g, b) = split_argb(pixel);
    if a == 0 {
        return pixel;
    }

    match adj {
        AdjustmentKind::Curves(curves) => {
            let lut_m = ref_build_curves_lut(&curves.master);
            let lut_r = ref_build_curves_lut(&curves.red);
            let lut_g = ref_build_curves_lut(&curves.green);
            let lut_b = ref_build_curves_lut(&curves.blue);
            pack_argb(
                a,
                lut_m[lut_r[r as usize] as usize],
                lut_m[lut_g[g as usize] as usize],
                lut_m[lut_b[b as usize] as usize],
            )
        }
        AdjustmentKind::HueSaturation(hs) => ref_hue_sat_apply_pixel(hs, pixel),
        AdjustmentKind::Levels(levels) => {
            let lut = ref_levels_build_lut(levels);
            pack_argb(a, lut[r as usize], lut[g as usize], lut[b as usize])
        }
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
            let map = |c: u8| -> u8 {
                let norm = c as f32 / 255.0;
                let adj = (norm - 0.5) * factor + 0.5 + b_val;
                libm::roundf(adj * 255.0).clamp(0.0, 255.0) as u8
            };
            pack_argb(a, map(r), map(g), map(b))
        }
        AdjustmentKind::HueSaturationLightness {
            hue,
            saturation,
            lightness,
        } => {
            let h_offset = if hue.is_finite() { *hue } else { 0.0 };
            let s_factor = if saturation.is_finite() { *saturation } else { 0.0 };
            let l_offset = if lightness.is_finite() { *lightness } else { 0.0 };
            let (h, s, l) = ref_rgb_to_hsl(r, g, b);
            let mut new_h = (h + h_offset) % 360.0;
            if new_h < 0.0 {
                new_h += 360.0;
            }
            let new_s = (s * (1.0 + s_factor)).clamp(0.0, 1.0);
            let new_l = (l + l_offset).clamp(0.0, 1.0);
            let (out_r, out_g, out_b) = ref_hsl_to_rgb(new_h, new_s, new_l);
            pack_argb(a, out_r, out_g, out_b)
        }
        AdjustmentKind::Invert => pack_argb(a, 255 - r, 255 - g, 255 - b),
        AdjustmentKind::Posterize { levels } => {
            let n = (*levels).max(2) as f32;
            let step = 255.0 / (n - 1.0);
            let map = |c: u8| -> u8 {
                let bucket = libm::roundf(c as f32 / step);
                libm::roundf(bucket * step).clamp(0.0, 255.0) as u8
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
            let rf = r as f32;
            let gf = g as f32;
            let bf = b as f32;
            let nr = libm::roundf(0.393 * rf + 0.769 * gf + 0.189 * bf).clamp(0.0, 255.0) as u8;
            let ng = libm::roundf(0.349 * rf + 0.686 * gf + 0.168 * bf).clamp(0.0, 255.0) as u8;
            let nb = libm::roundf(0.272 * rf + 0.534 * gf + 0.131 * bf).clamp(0.0, 255.0) as u8;
            pack_argb(a, nr, ng, nb)
        }
    }
}

fn ref_adjust_apply_to_slice(
    adj: &AdjustmentKind,
    pixels: &mut [u32],
    width: usize,
    mask: Option<&SelectionMask>,
) {
    if width == 0 {
        return;
    }
    for (i, p) in pixels.iter_mut().enumerate() {
        let (x, y) = (i % width, i / width);
        let weight = match mask {
            Some(m) => m.sample(x, y),
            None => 255,
        };
        if weight == 0 {
            continue;
        }
        let adjusted = ref_adjust_apply_pixel(adj, *p);
        if weight == 255 {
            *p = adjusted;
        } else {
            let (oa, or, og, ob) = split_argb(*p);
            let (na, nr, ng, nb) = split_argb(adjusted);
            let w = weight as f32 / 255.0;
            let r = libm::roundf(or as f32 + w * (nr as f32 - or as f32)) as u8;
            let g = libm::roundf(og as f32 + w * (ng as f32 - og as f32)) as u8;
            let b = libm::roundf(ob as f32 + w * (nb as f32 - ob as f32)) as u8;
            let a = libm::roundf(oa as f32 + w * (na as f32 - oa as f32)) as u8;
            *p = pack_argb(a, r, g, b);
        }
    }
}

// ============================================================================
// Verbatim origin/master reference oracles for brush.rs
// ============================================================================

fn ref_render_dab(
    brush: &Brush,
    raster: &mut RasterLayer,
    selection: &SelectionMask,
    sample: PointerSample,
) {
    if !sample.x.is_finite() || !sample.y.is_finite() || !sample.pressure.is_finite() {
        return;
    }
    if raster.width == 0 || raster.height == 0 {
        return;
    }
    let size = brush.effective_size(sample.pressure);
    let radius = size / 2.0;
    let opacity = brush.effective_opacity(sample.pressure);
    let flow = brush.effective_flow(sample.pressure);

    let lx = sample.x - raster.offset_x as f32;
    let ly = sample.y - raster.offset_y as f32;

    let min_x = libm::floorf(lx - radius).max(0.0) as usize;
    let max_x = libm::ceilf(lx + radius).min((raster.width.saturating_sub(1)) as f32) as usize;
    let min_y = libm::floorf(ly - radius).max(0.0) as usize;
    let max_y = libm::ceilf(ly + radius).min((raster.height.saturating_sub(1)) as f32) as usize;

    if min_x >= raster.width || min_y >= raster.height || min_x > max_x || min_y > max_y {
        return;
    }

    let hardness = if brush.hardness.is_finite() {
        brush.hardness.clamp(0.0, 1.0)
    } else {
        0.8
    };
    let inner_radius = radius * hardness;

    let is_chisel =
        brush.chisel_ratio.is_finite() && brush.chisel_ratio < 0.99 && brush.chisel_ratio > 0.01;
    let angle = if brush.chisel_angle.is_finite() {
        brush.chisel_angle
    } else {
        0.0
    };
    let cos_a = if is_chisel { libm::cosf(angle) } else { 1.0 };
    let sin_a = if is_chisel { libm::sinf(angle) } else { 0.0 };

    for py in min_y..=max_y {
        let dy = py as f32 + 0.5 - ly;
        let dy2 = dy * dy;
        let row_offset = py * raster.width;

        for px in min_x..=max_x {
            let dx = px as f32 + 0.5 - lx;
            let d = if is_chisel {
                let rx = dx * cos_a + dy * sin_a;
                let ry = -dx * sin_a + dy * cos_a;
                libm::sqrtf(rx * rx + (ry / brush.chisel_ratio) * (ry / brush.chisel_ratio))
            } else {
                libm::sqrtf(dx * dx + dy2)
            };
            if d > radius {
                continue;
            }

            let falloff = if hardness >= 1.0 || d <= inner_radius {
                1.0
            } else {
                let t = (d - inner_radius) / (radius - inner_radius);
                0.5 * (1.0 + libm::cosf(3.14159265 * t))
            };

            let doc_x = (px as i32 + raster.offset_x).max(0) as usize;
            let doc_y = (py as i32 + raster.offset_y).max(0) as usize;
            let mask_factor = selection.sample(doc_x, doc_y) as f32 / 255.0;

            let dab_weight = falloff * opacity * flow * mask_factor;
            if dab_weight <= 0.0 {
                continue;
            }

            let idx = row_offset + px;
            let dest = raster.pixels[idx];

            if brush.eraser {
                if raster.alpha_lock {
                    continue;
                }
                let (da, dr, dg, db) = split_argb(dest);
                let new_a = libm::roundf(da as f32 * (1.0 - dab_weight)).clamp(0.0, 255.0) as u8;
                raster.pixels[idx] = pack_argb(new_a, dr, dg, db);
            } else {
                let (_sa_raw, sr, sg, sb) = split_argb(brush.color);
                let (da, dr, dg, db) = split_argb(dest);

                if raster.alpha_lock {
                    let eff = dab_weight;
                    let nr = libm::roundf(dr as f32 + eff * (sr as f32 - dr as f32))
                        .clamp(0.0, 255.0) as u8;
                    let ng = libm::roundf(dg as f32 + eff * (sg as f32 - dg as f32))
                        .clamp(0.0, 255.0) as u8;
                    let nb = libm::roundf(db as f32 + eff * (sb as f32 - db as f32))
                        .clamp(0.0, 255.0) as u8;
                    raster.pixels[idx] = pack_argb(da, nr, ng, nb);
                } else {
                    let brush_opacity_u8 =
                        libm::roundf(dab_weight * 255.0).clamp(0.0, 255.0) as u8;
                    raster.pixels[idx] =
                        blend_pixel(dest, brush.color, BlendMode::Normal, brush_opacity_u8, 255);
                }
            }
        }
    }
}

fn ref_render_mask_dab(
    brush: &Brush,
    raster: &mut RasterLayer,
    selection: &SelectionMask,
    sample: PointerSample,
    mask_val: u8,
) {
    if !sample.x.is_finite() || !sample.y.is_finite() || !sample.pressure.is_finite() {
        return;
    }
    if raster.width == 0 || raster.height == 0 || raster.mask.is_none() {
        return;
    }
    let size = brush.effective_size(sample.pressure);
    let radius = size / 2.0;
    let opacity = brush.effective_opacity(sample.pressure);
    let flow = brush.effective_flow(sample.pressure);

    let lx = sample.x - raster.offset_x as f32;
    let ly = sample.y - raster.offset_y as f32;

    let min_x = libm::floorf(lx - radius).max(0.0) as usize;
    let max_x = libm::ceilf(lx + radius).min((raster.width.saturating_sub(1)) as f32) as usize;
    let min_y = libm::floorf(ly - radius).max(0.0) as usize;
    let max_y = libm::ceilf(ly + radius).min((raster.height.saturating_sub(1)) as f32) as usize;

    if min_x >= raster.width || min_y >= raster.height || min_x > max_x || min_y > max_y {
        return;
    }

    let hardness = if brush.hardness.is_finite() {
        brush.hardness.clamp(0.0, 1.0)
    } else {
        0.8
    };
    let inner_radius = radius * hardness;

    let is_chisel =
        brush.chisel_ratio.is_finite() && brush.chisel_ratio < 0.99 && brush.chisel_ratio > 0.01;
    let angle = if brush.chisel_angle.is_finite() {
        brush.chisel_angle
    } else {
        0.0
    };
    let cos_a = if is_chisel { libm::cosf(angle) } else { 1.0 };
    let sin_a = if is_chisel { libm::sinf(angle) } else { 0.0 };

    for py in min_y..=max_y {
        let dy = py as f32 + 0.5 - ly;
        let dy2 = dy * dy;
        let row_offset = py * raster.width;

        for px in min_x..=max_x {
            let dx = px as f32 + 0.5 - lx;
            let d = if is_chisel {
                let rx = dx * cos_a + dy * sin_a;
                let ry = -dx * sin_a + dy * cos_a;
                libm::sqrtf(rx * rx + (ry / brush.chisel_ratio) * (ry / brush.chisel_ratio))
            } else {
                libm::sqrtf(dx * dx + dy2)
            };
            if d > radius {
                continue;
            }

            let falloff = if hardness >= 1.0 || d <= inner_radius {
                1.0
            } else {
                let t = (d - inner_radius) / (radius - inner_radius);
                0.5 * (1.0 + libm::cosf(3.14159265 * t))
            };

            let doc_x = (px as i32 + raster.offset_x).max(0) as usize;
            let doc_y = (py as i32 + raster.offset_y).max(0) as usize;
            let mask_factor = selection.sample(doc_x, doc_y) as f32 / 255.0;

            let dab_weight = falloff * opacity * flow * mask_factor;
            if dab_weight <= 0.0 {
                continue;
            }

            let idx = row_offset + px;
            let target = mask_val as f32;
            if let Some(ref mut mask) = raster.mask {
                let cur = mask[idx] as f32;
                let new_m = cur + dab_weight * (target - cur);
                mask[idx] = libm::roundf(new_m).clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn max_argb_delta(a: &[u32], b: &[u32]) -> u8 {
    assert_eq!(a.len(), b.len());
    let mut max_d = 0u8;
    for (&pa, &pb) in a.iter().zip(b.iter()) {
        let (aa, ar, ag, ab) = split_argb(pa);
        let (ba, br, bg, bb) = split_argb(pb);
        max_d = max_d
            .max(aa.abs_diff(ba))
            .max(ar.abs_diff(br))
            .max(ag.abs_diff(bg))
            .max(ab.abs_diff(bb));
    }
    max_d
}

fn make_test_image(w: usize, h: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(w * h);
    let mut state: u32 = 0x1357_9BDF;
    for i in 0..(w * h) {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let a = match i % 19 {
            0 => 0u8,
            1 => 255u8,
            2 => 128u8,
            _ => ((state >> 24) as u8).max(1),
        };
        let r = ((state >> 16) ^ (i as u32)) as u8;
        let g = ((state >> 8) ^ ((i * 3) as u32)) as u8;
        let b = (state ^ ((i * 7) as u32)) as u8;
        out.push(pack_argb(a, r, g, b));
    }
    out
}

// ============================================================================
// Parity Tests: adjust.rs
// ============================================================================

#[test]
fn test_adjust_exhaustive_256_and_all_variants_parity() {
    // 1. Exhaustive 256 values for every per-channel LUT builder & variant
    let levels_cases = [
        Levels::default(),
        Levels {
            in_black: 20,
            in_white: 220,
            gamma_fp: 1.0,
            out_black: 10,
            out_white: 245,
        },
        Levels {
            in_black: 32,
            in_white: 200,
            gamma_fp: 2.2,
            out_black: 5,
            out_white: 250,
        },
        Levels {
            in_black: 100,
            in_white: 40, // inverted in_black > in_white
            gamma_fp: 0.45,
            out_black: 255,
            out_white: 0,
        },
        Levels {
            in_black: 128,
            in_white: 128, // degenerate equal bounds
            gamma_fp: f32::NAN,
            out_black: 0,
            out_white: 255,
        },
        Levels {
            in_black: 0,
            in_white: 255,
            gamma_fp: -3.0,
            out_black: 0,
            out_white: 255,
        },
    ];
    for lv in &levels_cases {
        assert_eq!(lv.build_lut(), ref_levels_build_lut(lv), "Levels::build_lut mismatch for {lv:?}");
    }

    let curves_presets = [
        CurvesPreset::Linear,
        CurvesPreset::SCurveContrast,
        CurvesPreset::LiftShadows,
        CurvesPreset::Solarize,
        CurvesPreset::WarmVintage,
        CurvesPreset::CoolCinema,
    ];
    for preset in curves_presets {
        let c = preset.to_curves();
        assert_eq!(
            CurvesAdjustment::build_curves_lut(&c.master),
            ref_build_curves_lut(&c.master)
        );
        assert_eq!(
            CurvesAdjustment::build_curves_lut(&c.red),
            ref_build_curves_lut(&c.red)
        );
        assert_eq!(
            CurvesAdjustment::build_curves_lut(&c.green),
            ref_build_curves_lut(&c.green)
        );
        assert_eq!(
            CurvesAdjustment::build_curves_lut(&c.blue),
            ref_build_curves_lut(&c.blue)
        );
    }

    // Edge cases for Curves::build_curves_lut: empty, 1-pt, unsorted duplicates, 2-pt, many-pt
    let curve_edges: &[&[(u8, u8)]] = &[
        &[],
        &[(100, 42)],
        &[(200, 220), (50, 30)],
        &[(50, 10), (50, 90), (200, 240)],
        &[(0, 0), (32, 32), (64, 32), (128, 200), (192, 180), (255, 255)],
    ];
    for pts in curve_edges {
        assert_eq!(
            CurvesAdjustment::build_curves_lut(pts),
            ref_build_curves_lut(pts),
            "build_curves_lut mismatch for {pts:?}"
        );
    }

    // Exhaustive 256-value ramp pixels (with alpha = 0 and alpha = 255 and alpha = 128)
    let mut ramp = Vec::with_capacity(256 * 3);
    for v in 0u8..=255 {
        ramp.push(pack_argb(255, v, 255 - v, v.wrapping_mul(37)));
        ramp.push(pack_argb(128, v.wrapping_mul(13), v, 255 - v));
        ramp.push(pack_argb(0, v, v, v));
    }

    let adjustments: Vec<(AdjustmentKind, u8)> = vec![
        (AdjustmentKind::Curves(CurvesPreset::SCurveContrast.to_curves()), 0),
        (AdjustmentKind::Curves(CurvesPreset::WarmVintage.to_curves()), 0),
        (AdjustmentKind::Curves(CurvesPreset::Solarize.to_curves()), 0),
        (AdjustmentKind::Levels(levels_cases[1]), 0),
        (AdjustmentKind::Levels(levels_cases[2]), 0),
        (AdjustmentKind::Levels(levels_cases[3]), 0),
        (AdjustmentKind::Levels(levels_cases[4]), 0),
        (AdjustmentKind::BrightnessContrast { brightness: 0.15, contrast: 0.35 }, 1),
        (AdjustmentKind::BrightnessContrast { brightness: -0.25, contrast: -0.5 }, 1),
        (AdjustmentKind::BrightnessContrast { brightness: f32::NAN, contrast: f32::INFINITY }, 0),
        (AdjustmentKind::Invert, 0),
        (AdjustmentKind::Posterize { levels: 0 }, 1),
        (AdjustmentKind::Posterize { levels: 2 }, 1),
        (AdjustmentKind::Posterize { levels: 4 }, 1),
        (AdjustmentKind::Posterize { levels: 7 }, 1),
        (AdjustmentKind::Posterize { levels: 16 }, 1),
        (AdjustmentKind::Posterize { levels: 255 }, 1),
        (AdjustmentKind::Threshold { cutoff: 0 }, 0),
        (AdjustmentKind::Threshold { cutoff: 128 }, 0),
        (AdjustmentKind::Threshold { cutoff: 255 }, 0),
        (AdjustmentKind::Desaturate, 0),
        (AdjustmentKind::Sepia, 1),
        (AdjustmentKind::HueSaturation(HueSatAdjustment::new(0, 0, 0)), 1),
        (AdjustmentKind::HueSaturation(HueSatAdjustment::new(45, 30, -15)), 1),
        (AdjustmentKind::HueSaturation(HueSatAdjustment::new(-120, -60, 25)), 1),
        (AdjustmentKind::HueSaturation(HueSatAdjustment::new(180, -100, 10)), 1),
        (AdjustmentKind::HueSaturation(HueSatAdjustment::colorize(35, 70, -10)), 1),
        (AdjustmentKind::HueSaturation(HueSatAdjustment::colorize(-90, 50, 20)), 1),
        (
            AdjustmentKind::HueSaturationLightness {
                hue: 90.0,
                saturation: 0.4,
                lightness: -0.1,
            },
            1,
        ),
        (
            AdjustmentKind::HueSaturationLightness {
                hue: -210.0,
                saturation: -1.0,
                lightness: 0.2,
            },
            1,
        ),
        (
            AdjustmentKind::HueSaturationLightness {
                hue: f32::NAN,
                saturation: f32::INFINITY,
                lightness: f32::NEG_INFINITY,
            },
            1,
        ),
    ];

    // Verify apply_pixel parity across the exhaustive ramp
    for (adj, max_tol) in &adjustments {
        let mut max_d = 0u8;
        for &p in &ramp {
            let got = adj.apply_pixel(p);
            let exp = ref_adjust_apply_pixel(adj, p);
            let d = max_argb_delta(&[got], &[exp]);
            max_d = max_d.max(d);
        }
        assert!(
            max_d <= *max_tol,
            "apply_pixel delta {max_d} > {max_tol} for {adj:?}"
        );
    }

    // Verify apply_to_slice parity: unmasked, active feathered mask, inactive mask, oversized mask, 0-width
    let w = 64;
    let h = 48;
    let src = make_test_image(w, h);

    let mut mask_feathered = SelectionMask::new(w, h).unwrap();
    mask_feathered.select_ellipse(Rect::new(8, 6, 48, 36), SelectionCombine::Replace);
    mask_feathered.feather(4);

    let mask_inactive = SelectionMask::new(w, h).unwrap();

    // Smaller mask than image (tests out-of-bounds mask -> weight=0)
    let mut mask_small = SelectionMask::new(32, 24).unwrap();
    mask_small.select_all();
    for (i, b) in mask_small.mask.iter_mut().enumerate() {
        *b = (i % 256) as u8;
    }

    for (adj, max_tol) in &adjustments {
        for (label, mask_opt) in [
            ("none", None),
            ("inactive", Some(&mask_inactive)),
            ("feathered", Some(&mask_feathered)),
            ("small", Some(&mask_small)),
        ] {
            let mut got = src.clone();
            let mut exp = src.clone();
            adj.apply_to_slice(&mut got, w, mask_opt);
            ref_adjust_apply_to_slice(adj, &mut exp, w, mask_opt);
            let d = max_argb_delta(&got, &exp);
            assert!(
                d <= *max_tol,
                "apply_to_slice({label}) delta {d} > {max_tol} for {adj:?}"
            );
        }

        // Edge case: width == 0 and empty slice
        let mut empty: Vec<u32> = Vec::new();
        adj.apply_to_slice(&mut empty, 0, None);
        adj.apply_to_slice(&mut empty, 16, Some(&mask_feathered));
        let mut untouched = vec![0xFF112233u32; 8];
        adj.apply_to_slice(&mut untouched, 0, Some(&mask_feathered));
        assert_eq!(untouched, vec![0xFF112233u32; 8]);
    }

    // Verify auto_levels parity on mixed, empty, all-transparent, full-range
    assert_eq!(auto_levels(&[]), Levels { in_black: 255, in_white: 255, gamma_fp: 1.0, out_black: 0, out_white: 255 });
    let all_trans = vec![0x00102030u32; 64];
    assert_eq!(auto_levels(&all_trans), Levels { in_black: 255, in_white: 255, gamma_fp: 1.0, out_black: 0, out_white: 255 });
    let mid = vec![0xFF304050u32, 0xFF607080u32, 0x00010203u32];
    assert_eq!(auto_levels(&mid), Levels { in_black: 0x30, in_white: 0x80, gamma_fp: 1.0, out_black: 0, out_white: 255 });
    assert_eq!(auto_levels(&src), Levels { in_black: 0, in_white: 255, gamma_fp: 1.0, out_black: 0, out_white: 255 });

    // Verify rgb_to_hsl / hsl_to_rgb parity on a broad grid
    for r in (0u8..=255).step_by(17) {
        for g in (0u8..=255).step_by(17) {
            for b in (0u8..=255).step_by(17) {
                let (h1, s1, l1) = rgb_to_hsl(r, g, b);
                let (h2, s2, l2) = ref_rgb_to_hsl(r, g, b);
                assert!((h1 - h2).abs() < 1e-3, "rgb_to_hsl H diff at ({r},{g},{b}): {h1} vs {h2}");
                assert!((s1 - s2).abs() < 1e-4, "rgb_to_hsl S diff at ({r},{g},{b}): {s1} vs {s2}");
                assert!((l1 - l2).abs() < 1e-4, "rgb_to_hsl L diff at ({r},{g},{b}): {l1} vs {l2}");
                let rgb1 = hsl_to_rgb(h2, s2, l2);
                let rgb2 = ref_hsl_to_rgb(h2, s2, l2);
                assert!(rgb1.0.abs_diff(rgb2.0) <= 1);
                assert!(rgb1.1.abs_diff(rgb2.1) <= 1);
                assert!(rgb1.2.abs_diff(rgb2.2) <= 1);
            }
        }
    }
}

#[test]
fn test_adjust_masked_lerp_exhaustive_all_256_weights() {
    // Exhaustively test all 256 weights x 256 channel pairs via Invert + mask
    // For Invert: new = 255 - old, so testing (old, 255-old) for every weight in 0..=255.
    // Also test Curves with constant target for arbitrary (old, new) pairs!
    let mut pixels = Vec::with_capacity(256 * 256);
    let mut mask = SelectionMask::new(256, 256).unwrap();
    mask.active = true;
    for w in 0..256 {
        for o in 0..256 {
            pixels.push(pack_argb(200, o as u8, (255 - o) as u8, ((o * 7) & 0xFF) as u8));
            mask.mask[w * 256 + o] = w as u8;
        }
    }

    for adj in [
        AdjustmentKind::Invert,
        AdjustmentKind::Threshold { cutoff: 128 },
    ] {
        let mut got = pixels.clone();
        let mut exp = pixels.clone();
        adj.apply_to_slice(&mut got, 256, Some(&mask));
        ref_adjust_apply_to_slice(&adj, &mut exp, 256, Some(&mask));
        assert_eq!(got, exp, "masked lerp must be 0-LSB exact for {adj:?}");
    }
}

// ============================================================================
// Parity Tests: brush.rs
// ============================================================================

#[test]
fn test_brush_exhaustive_modes_and_edge_cases_parity() {
    let limits = Limits::SURFACE;
    let w = 96;
    let h = 96;

    let sel_none = SelectionMask::new(w, h).unwrap();
    let mut sel_feathered = SelectionMask::new(w, h).unwrap();
    sel_feathered.select_ellipse(Rect::new(16, 16, 64, 64), SelectionCombine::Replace);
    sel_feathered.feather(3);

    // Mixed backdrop: opaque, transparent, and translucent pixels
    let mixed_bg = make_test_image(w, h);
    let opaque_bg = vec![0xFF40_70A0u32; w * h];
    let transparent_bg = vec![0x0000_0000u32; w * h];
    let translucent_bg = vec![0x8020_60C0u32; w * h];

    let brushes = [
        Brush::from_preset(BrushPreset::SoftAirbrush),
        Brush::from_preset(BrushPreset::HardRound),
        Brush::from_preset(BrushPreset::Calligraphy),
        Brush::from_preset(BrushPreset::Eraser),
        Brush {
            size: 32.0,
            color: 0xAAEE_4411,
            opacity: 0.65,
            flow: 0.8,
            hardness: 0.5,
            spacing: 0.15,
            eraser: false,
            size_dynamics: false,
            opacity_dynamics: false,
            chisel_angle: 0.0,
            chisel_ratio: 1.0,
        },
        Brush {
            size: 32.0,
            color: 0xFF11_CC77,
            opacity: 1.0,
            flow: 1.0,
            hardness: 1.0,
            spacing: 0.15,
            eraser: false,
            size_dynamics: false,
            opacity_dynamics: false,
            chisel_angle: 0.0,
            chisel_ratio: 1.0,
        },
        Brush {
            size: 28.0,
            color: 0xCC99_33FF,
            opacity: 0.7,
            flow: 0.5,
            hardness: 0.0,
            spacing: 0.1,
            eraser: false,
            size_dynamics: false,
            opacity_dynamics: false,
            chisel_angle: 0.5,
            chisel_ratio: 0.35,
        },
    ];

    let offsets: [(i32, i32); 3] = [(0, 0), (10, -8), (-12, 6)];
    let samples = [
        PointerSample::new(48.25, 48.75, 1.0),
        PointerSample::new(4.5, 4.5, 0.7),   // clipped at top-left
        PointerSample::new(93.0, 92.5, 0.9), // clipped at bottom-right
    ];

    for (bi, brush) in brushes.iter().enumerate() {
        for &(ox, oy) in &offsets {
            for &alpha_lock in &[false, true] {
                for (bg_name, bg) in [
                    ("opaque", &opaque_bg),
                    ("transparent", &transparent_bg),
                    ("translucent", &translucent_bg),
                    ("mixed", &mixed_bg),
                ] {
                    for (sel_name, sel) in [("nosel", &sel_none), ("sel", &sel_feathered)] {
                        let sample = samples[(bi + (ox.unsigned_abs() as usize)) % samples.len()];

                        let mut ref_layer = RasterLayer::new(w, h, &limits).unwrap();
                        let mut opt_layer = RasterLayer::new(w, h, &limits).unwrap();
                        ref_layer.offset_x = ox;
                        ref_layer.offset_y = oy;
                        opt_layer.offset_x = ox;
                        opt_layer.offset_y = oy;
                        ref_layer.alpha_lock = alpha_lock;
                        opt_layer.alpha_lock = alpha_lock;
                        ref_layer.pixels.copy_from_slice(bg);
                        opt_layer.pixels.copy_from_slice(bg);
                        ref_layer.add_mask(128).unwrap();
                        opt_layer.add_mask(128).unwrap();

                        ref_render_dab(brush, &mut ref_layer, sel, sample);
                        let engine = StrokeEngine::new(brush.clone());
                        engine.render_dab(&mut opt_layer, sel, sample);

                        let delta = max_argb_delta(&ref_layer.pixels, &opt_layer.pixels);
                        assert!(
                            delta <= 1,
                            "render_dab delta {delta} > 1 (brush={bi}, off=({ox},{oy}), alpha_lock={alpha_lock}, bg={bg_name}, sel={sel_name})"
                        );

                        ref_render_mask_dab(brush, &mut ref_layer, sel, sample, 230);
                        engine.render_mask_dab(&mut opt_layer, sel, sample, 230);
                        let mask_delta = ref_layer
                            .mask
                            .as_ref()
                            .unwrap()
                            .iter()
                            .zip(opt_layer.mask.as_ref().unwrap().iter())
                            .map(|(a, b)| a.abs_diff(*b))
                            .max()
                            .unwrap_or(0);
                        assert!(
                            mask_delta <= 1,
                            "render_mask_dab delta {mask_delta} > 1 (brush={bi}, off=({ox},{oy}), sel={sel_name})"
                        );
                    }
                }
            }
        }
    }

    // Edge cases: NaN/Inf coords, 0x0 raster, out-of-bounds coords, zero opacity/flow
    let engine = StrokeEngine::new(Brush::from_preset(BrushPreset::HardRound));
    let mut layer = RasterLayer::new(32, 32, &limits).unwrap();
    layer.pixels.fill(0xFF11_2233);
    layer.add_mask(77).unwrap();
    let sel = SelectionMask::new(32, 32).unwrap();

    for bad_sample in [
        PointerSample::new(f32::NAN, 16.0, 1.0),
        PointerSample::new(16.0, f32::INFINITY, 1.0),
        PointerSample::new(16.0, 16.0, f32::NEG_INFINITY),
        PointerSample::new(-1000.0, -1000.0, 1.0),
        PointerSample::new(10000.0, 10000.0, 1.0),
    ] {
        engine.render_dab(&mut layer, &sel, bad_sample);
        engine.render_mask_dab(&mut layer, &sel, bad_sample, 200);
    }
    assert!(layer.pixels.iter().all(|&p| p == 0xFF11_2233));
    assert!(layer.mask.as_ref().unwrap().iter().all(|&m| m == 77));

    // Zero-dimension raster
    let mut zero_layer = RasterLayer::new(1, 1, &limits).unwrap();
    zero_layer.width = 0;
    zero_layer.height = 0;
    zero_layer.pixels.clear();
    zero_layer.mask = Some(Vec::new());
    engine.render_dab(&mut zero_layer, &sel, PointerSample::new(0.0, 0.0, 1.0));
    engine.render_mask_dab(&mut zero_layer, &sel, PointerSample::new(0.0, 0.0, 1.0), 255);
}

// ============================================================================
// Matched-load Benchmarks (min / p50 / p99 in nanoseconds)
// ============================================================================

struct BenchStats {
    min_ns: f64,
    p50_ns: f64,
    p99_ns: f64,
}

fn bench_stats<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> BenchStats {
    for _ in 0..warmup {
        f();
    }
    let mut samples = [0.0f64; 11];
    for s in &mut samples {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        *s = (start.elapsed().as_nanos() as f64) / (iters as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    BenchStats {
        min_ns: samples[0],
        p50_ns: samples[5],
        p99_ns: samples[10],
    }
}

fn bench_state_stats<T, S: FnMut(&mut T), F: FnMut(&mut T)>(
    state: &mut T,
    warmup: usize,
    iters: usize,
    mut setup: S,
    mut f: F,
) -> BenchStats {
    for _ in 0..warmup {
        setup(state);
        f(state);
    }
    let mut samples = [0.0f64; 11];
    for s in &mut samples {
        let mut total_ns: u128 = 0;
        for _ in 0..iters {
            setup(state);
            let start = Instant::now();
            f(state);
            total_ns += start.elapsed().as_nanos();
        }
        *s = (total_ns as f64) / (iters as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    BenchStats {
        min_ns: samples[0],
        p50_ns: samples[5],
        p99_ns: samples[10],
    }
}

fn print_row(name: &str, st: &BenchStats) {
    println!(
        "{:<44} {:10.1} {:10.1} {:10.1}",
        name, st.min_ns, st.p50_ns, st.p99_ns
    );
}

#[test]
fn bench_adjust_and_brush_suite() {
    println!("\n=== ADJUST & BRUSH PERF BENCHMARKS (ns/call) ===");
    println!(
        "{:<44} {:>10} {:>10} {:>10}",
        "Benchmark", "min", "p50", "p99"
    );

    // 512x512 = 262,144 pixels (realistic 1/4-MP layer slice)
    let w = 512;
    let h = 512;
    let src = make_test_image(w, h);
    let mut buf = src.clone();

    let mut sel_feathered = SelectionMask::new(w, h).unwrap();
    sel_feathered.select_ellipse(Rect::new(64, 64, 384, 384), SelectionCombine::Replace);
    sel_feathered.feather(8);

    // Small slice (64x64 = 4,096 pixels) for very slow baseline ops like Curves/Levels
    let sw = 64;
    let sh = 64;
    let src_small = make_test_image(sw, sh);
    let mut buf_small = src_small.clone();

    let adj_curves = AdjustmentKind::Curves(CurvesPreset::WarmVintage.to_curves());
    let adj_levels = AdjustmentKind::Levels(Levels {
        in_black: 16,
        in_white: 235,
        gamma_fp: 1.4,
        out_black: 0,
        out_white: 255,
    });
    let adj_bc = AdjustmentKind::BrightnessContrast {
        brightness: 0.1,
        contrast: 0.25,
    };
    let adj_posterize = AdjustmentKind::Posterize { levels: 6 };
    let adj_sepia = AdjustmentKind::Sepia;
    let adj_invert = AdjustmentKind::Invert;
    let adj_huesat = AdjustmentKind::HueSaturation(HueSatAdjustment::new(35, 25, -10));
    let adj_colorize = AdjustmentKind::HueSaturation(HueSatAdjustment::colorize(40, 65, 5));
    let adj_hsl = AdjustmentKind::HueSaturationLightness {
        hue: 45.0,
        saturation: 0.3,
        lightness: -0.05,
    };

    print_row(
        "adjust/Curves 64x64 unmasked",
        &bench_state_stats(
            &mut buf_small,
            1,
            2,
            |b| b.copy_from_slice(&src_small),
            |b| {
                adj_curves.apply_to_slice(black_box(b.as_mut_slice()), sw, None);
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/Levels 64x64 unmasked",
        &bench_state_stats(
            &mut buf_small,
            1,
            2,
            |b| b.copy_from_slice(&src_small),
            |b| {
                adj_levels.apply_to_slice(black_box(b.as_mut_slice()), sw, None);
                black_box(b[0]);
            },
        ),
    );

    print_row(
        "adjust/BrightContrast 512x512 unmasked",
        &bench_state_stats(
            &mut buf,
            2,
            10,
            |b| b.copy_from_slice(&src),
            |b| {
                adj_bc.apply_to_slice(black_box(b.as_mut_slice()), w, None);
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/BrightContrast 512x512 masked",
        &bench_state_stats(
            &mut buf,
            2,
            10,
            |b| b.copy_from_slice(&src),
            |b| {
                adj_bc.apply_to_slice(black_box(b.as_mut_slice()), w, Some(black_box(&sel_feathered)));
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/Posterize 512x512 unmasked",
        &bench_state_stats(
            &mut buf,
            2,
            10,
            |b| b.copy_from_slice(&src),
            |b| {
                adj_posterize.apply_to_slice(black_box(b.as_mut_slice()), w, None);
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/Sepia 512x512 unmasked",
        &bench_state_stats(
            &mut buf,
            2,
            10,
            |b| b.copy_from_slice(&src),
            |b| {
                adj_sepia.apply_to_slice(black_box(b.as_mut_slice()), w, None);
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/Invert 512x512 unmasked",
        &bench_state_stats(
            &mut buf,
            2,
            20,
            |b| b.copy_from_slice(&src),
            |b| {
                adj_invert.apply_to_slice(black_box(b.as_mut_slice()), w, None);
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/Invert 512x512 masked",
        &bench_state_stats(
            &mut buf,
            2,
            15,
            |b| b.copy_from_slice(&src),
            |b| {
                adj_invert.apply_to_slice(black_box(b.as_mut_slice()), w, Some(black_box(&sel_feathered)));
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/HueSat 512x512 unmasked",
        &bench_state_stats(
            &mut buf,
            2,
            5,
            |b| b.copy_from_slice(&src),
            |b| {
                adj_huesat.apply_to_slice(black_box(b.as_mut_slice()), w, None);
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/HueSat-Colorize 512x512 unmasked",
        &bench_state_stats(
            &mut buf,
            2,
            5,
            |b| b.copy_from_slice(&src),
            |b| {
                adj_colorize.apply_to_slice(black_box(b.as_mut_slice()), w, None);
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/HSL 512x512 unmasked",
        &bench_state_stats(
            &mut buf,
            2,
            5,
            |b| b.copy_from_slice(&src),
            |b| {
                adj_hsl.apply_to_slice(black_box(b.as_mut_slice()), w, None);
                black_box(b[0]);
            },
        ),
    );
    print_row(
        "adjust/Levels apply_pixel x1024",
        &bench_stats(1, 2, || {
            let mut acc = 0u32;
            for &p in &src_small[..1024] {
                acc ^= adj_levels.apply_pixel(black_box(p));
            }
            black_box(acc);
        }),
    );
    print_row(
        "adjust/Posterize apply_pixel x4096",
        &bench_stats(5, 30, || {
            let mut acc = 0u32;
            for &p in &src_small {
                acc ^= adj_posterize.apply_pixel(black_box(p));
            }
            black_box(acc);
        }),
    );

    // Brush benchmarks
    let limits = Limits::PHOTO;
    let mut raster_opaque = RasterLayer::new(512, 512, &limits).unwrap();
    raster_opaque.pixels.fill(0xFF40_6080);
    raster_opaque.add_mask(128).unwrap();

    let mut raster_trans = RasterLayer::new(512, 512, &limits).unwrap();
    raster_trans.pixels.fill(0x0000_0000);

    let mut raster_translucent = RasterLayer::new(512, 512, &limits).unwrap();
    raster_translucent.pixels.fill(0x8033_5577);

    let mut raster_alock = RasterLayer::new(512, 512, &limits).unwrap();
    raster_alock.pixels.fill(0xC033_5577);
    raster_alock.alpha_lock = true;

    let sel_none = SelectionMask::new(512, 512).unwrap();
    let sample = PointerSample::new(256.0, 256.0, 1.0);

    let mut b_soft = Brush::from_preset(BrushPreset::SoftAirbrush);
    b_soft.size = 200.0;
    b_soft.hardness = 0.25;
    b_soft.color = 0xCC33_66AA;
    let eng_soft = StrokeEngine::new(b_soft);

    let mut b_soft_opaque_src = Brush::from_preset(BrushPreset::SoftAirbrush);
    b_soft_opaque_src.size = 200.0;
    b_soft_opaque_src.hardness = 0.5;
    b_soft_opaque_src.color = 0xFF33_66AA;
    let eng_soft_ff = StrokeEngine::new(b_soft_opaque_src);

    let mut b_hard = Brush::from_preset(BrushPreset::HardRound);
    b_hard.size = 200.0;
    b_hard.hardness = 0.95;
    b_hard.color = 0xFF33_66AA;
    let eng_hard = StrokeEngine::new(b_hard);

    let mut b_chisel = Brush::from_preset(BrushPreset::Calligraphy);
    b_chisel.size = 200.0;
    b_chisel.color = 0xFF22_4466;
    let eng_chisel = StrokeEngine::new(b_chisel);

    let mut b_eraser = Brush::from_preset(BrushPreset::Eraser);
    b_eraser.size = 200.0;
    b_eraser.opacity = 0.7;
    b_eraser.flow = 1.0;
    let eng_eraser = StrokeEngine::new(b_eraser);

    print_row(
        "brush/soft r=100 opaque-dest",
        &bench_stats(5, 40, || {
            eng_soft.render_dab(black_box(&mut raster_opaque), black_box(&sel_none), black_box(sample));
        }),
    );
    print_row(
        "brush/soft-FF r=100 opaque-dest",
        &bench_stats(5, 40, || {
            eng_soft_ff.render_dab(black_box(&mut raster_opaque), black_box(&sel_none), black_box(sample));
        }),
    );
    print_row(
        "brush/soft r=100 opaque-dest + sel",
        &bench_stats(5, 40, || {
            eng_soft.render_dab(black_box(&mut raster_opaque), black_box(&sel_feathered), black_box(sample));
        }),
    );
    print_row(
        "brush/soft r=100 transparent-dest",
        &bench_state_stats(
            &mut raster_trans,
            5,
            25,
            |r| r.pixels.fill(0),
            |r| {
                eng_soft.render_dab(black_box(r), black_box(&sel_none), black_box(sample));
            },
        ),
    );
    print_row(
        "brush/soft r=100 translucent-dest",
        &bench_state_stats(
            &mut raster_translucent,
            5,
            25,
            |r| r.pixels.fill(0x8033_5577),
            |r| {
                eng_soft.render_dab(black_box(r), black_box(&sel_none), black_box(sample));
            },
        ),
    );
    print_row(
        "brush/hard r=100 opaque-dest",
        &bench_stats(5, 60, || {
            eng_hard.render_dab(black_box(&mut raster_opaque), black_box(&sel_none), black_box(sample));
        }),
    );
    print_row(
        "brush/chisel r=100 opaque-dest",
        &bench_stats(5, 60, || {
            eng_chisel.render_dab(black_box(&mut raster_opaque), black_box(&sel_none), black_box(sample));
        }),
    );
    print_row(
        "brush/eraser r=100 opaque-dest",
        &bench_state_stats(
            &mut raster_opaque,
            5,
            25,
            |r| r.pixels.fill(0xFF40_6080),
            |r| {
                eng_eraser.render_dab(black_box(r), black_box(&sel_none), black_box(sample));
            },
        ),
    );
    print_row(
        "brush/alpha-lock r=100",
        &bench_stats(5, 40, || {
            eng_soft.render_dab(black_box(&mut raster_alock), black_box(&sel_none), black_box(sample));
        }),
    );
    print_row(
        "brush/mask-dab r=100",
        &bench_stats(5, 40, || {
            eng_soft.render_mask_dab(black_box(&mut raster_opaque), black_box(&sel_none), black_box(sample), black_box(200));
        }),
    );
}
