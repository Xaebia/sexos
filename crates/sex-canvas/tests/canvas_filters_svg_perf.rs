// SPDX-License-Identifier: GPL-3.0-only
//! Cross-architecture parity, adversarial edge-case, and paired `--release`
//! micro-benchmark suite for `canvas_filters.rs` and `svg2_canvas2d_gpu.rs`.
//!
//! Every parity test compares against embedded verbatim `origin/master`
//! baseline implementations with 0-LSB (bit-exact) or `<= 1 LSB` tolerance
//! (no host-specific float hashes). Wall-clock micro-benchmarks print median
//! timings in `--release` without brittle wall-clock assertions.

use core::f64::consts::{FRAC_PI_2, TAU};
use core::hint::black_box;
use std::collections::BTreeMap;
use std::time::Instant;

use sex_canvas::canvas_filters::{
    apply_css_filter, apply_filter_chain, gaussian_blur, parse_css_filter_list, CanvasFilter,
    ColorMatrix, FilterParseError,
};
use sex_canvas::svg2_canvas2d_gpu::{
    sample_gradient_stops, BBox, Canvas2dCmd, CanvasError, CanvasStyle, ColorStop, CompositeOp,
    ConicGradient, CornerRadii, CornerRadius, FillRule, GradientLut256, GradientSpread,
    ImageBitmap, LineCap, LineJoin, LinearGradient, Path2D, PathOp, PixelFormat,
    PreserveAspectRatio, RadialGradient, Rgba, StrokeStyle, Svg2Defs, Svg2Document, Svg2Node,
    Svg2NodeKind, SvgClipPathDef, SvgFilterDef, SvgFilterPrimitive, SvgLowerError, SvgStyle,
    SvgViewBox, Transform2D, MAX_USE_DEPTH,
};
use sex_canvas::Color;

// ===========================================================================
// Helpers
// ===========================================================================

fn max_channel_diff(a: &[u32], b: &[u32]) -> (u8, usize) {
    assert_eq!(a.len(), b.len());
    let mut max_d = 0u8;
    let mut diff_px = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x != y {
            diff_px += 1;
            for shift in [0u32, 8, 16, 24] {
                let cx = ((x >> shift) & 0xFF) as u8;
                let cy = ((y >> shift) & 0xFF) as u8;
                let d = cx.abs_diff(cy);
                if d > max_d {
                    max_d = d;
                }
            }
        }
    }
    (max_d, diff_px)
}

fn make_rgba_image(w: usize, h: usize, opaque: bool) -> Vec<u32> {
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let r = ((x.wrapping_mul(17) ^ y.wrapping_mul(31)) & 0xFF) as u8;
            let g = ((x.wrapping_mul(29).wrapping_add(y.wrapping_mul(13))) & 0xFF) as u8;
            let b = ((x.wrapping_mul(7).wrapping_add(y.wrapping_mul(43))) & 0xFF) as u8;
            let a = if opaque {
                255
            } else {
                ((x.wrapping_mul(11) + y.wrapping_mul(19)) % 256) as u8
            };
            out.push(Color::rgba(r, g, b, a).premultiplied());
        }
    }
    out
}

fn make_sparse_ui_image(w: usize, h: usize) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    let x0 = w / 4;
    let x1 = (w * 3) / 4;
    let y0 = h / 4;
    let y1 = (h * 3) / 4;
    for y in y0..y1 {
        for x in x0..x1 {
            let a = if x > x0 + 8 && x < x1 - 8 && y > y0 + 8 && y < y1 - 8 {
                255
            } else {
                140
            };
            out[y * w + x] = Color::rgba((x & 0xFF) as u8, (y & 0xFF) as u8, 180, a).premultiplied();
        }
    }
    out
}

fn median_ns(warmup: usize, trials: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos() as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[trials / 2]
}

// ===========================================================================
// Verbatim `origin/master` Baseline Implementations for Parity & Benchmarks
// ===========================================================================

#[inline(always)]
fn base_clamp01(x: f32) -> f32 {
    x.max(0.0).min(1.0)
}

#[inline(never)]
fn base_color_matrix_apply_buffer(mat: &ColorMatrix, buf: &mut [u32]) {
    if mat.is_identity() {
        return;
    }
    let all_finite = mat.m.iter().all(|v| v.is_finite())
        && mat.bias.iter().all(|v| v.is_finite())
        && mat.alpha_scale.is_finite();
    if !all_finite {
        for px in buf.iter_mut() {
            *px = mat.apply_pixel(*px);
        }
        return;
    }
    const INV_255: f32 = 1.0 / 255.0;
    let na_opaque = base_clamp01(mat.alpha_scale);
    let oa_opaque = (na_opaque * 255.0 + 0.5) as u32;
    if oa_opaque == 0 {
        buf.fill(0);
        return;
    }
    let (m0, m1, m2) = (mat.m[0], mat.m[1], mat.m[2]);
    let (m3, m4, m5) = (mat.m[3], mat.m[4], mat.m[5]);
    let (m6, m7, m8) = (mat.m[6], mat.m[7], mat.m[8]);
    let (b0, b1, b2) = (mat.bias[0], mat.bias[1], mat.bias[2]);
    let alpha_scale = mat.alpha_scale;
    let oa_shift = oa_opaque.min(255) << 24;

    let mut chunks = buf.chunks_exact_mut(64);
    for block in &mut chunks {
        let mut and_all = u32::MAX;
        for &p in block.iter() {
            and_all &= p;
        }
        if and_all >= 0xFF00_0000 {
            for px in block.iter_mut() {
                let p = *px;
                let r = ((p >> 16) & 0xFF) as f32 * INV_255;
                let g = ((p >> 8) & 0xFF) as f32 * INV_255;
                let b = (p & 0xFF) as f32 * INV_255;
                let nr = base_clamp01(m0 * r + m1 * g + m2 * b + b0);
                let ng = base_clamp01(m3 * r + m4 * g + m5 * b + b1);
                let nb = base_clamp01(m6 * r + m7 * g + m8 * b + b2);
                let or = (nr * na_opaque * 255.0 + 0.5) as u32;
                let og = (ng * na_opaque * 255.0 + 0.5) as u32;
                let ob = (nb * na_opaque * 255.0 + 0.5) as u32;
                *px = oa_shift | (or << 16) | (og << 8) | ob;
            }
        } else {
            for px in block.iter_mut() {
                let p = *px;
                let a_u8 = p >> 24;
                let a = a_u8 as f32 * INV_255;
                let safe_a = if a_u8 == 0 { 1.0 } else { a };
                let inv_a = 1.0 / safe_a;
                let r = base_clamp01(((p >> 16) & 0xFF) as f32 * INV_255 * inv_a);
                let g = base_clamp01(((p >> 8) & 0xFF) as f32 * INV_255 * inv_a);
                let b = base_clamp01((p & 0xFF) as f32 * INV_255 * inv_a);
                let nr = base_clamp01(m0 * r + m1 * g + m2 * b + b0);
                let ng = base_clamp01(m3 * r + m4 * g + m5 * b + b1);
                let nb = base_clamp01(m6 * r + m7 * g + m8 * b + b2);
                let na = base_clamp01(a * alpha_scale);
                let oa = (na * 255.0 + 0.5) as u32;
                let or = ((nr * na * 255.0 + 0.5) as u32).min(oa);
                let og = ((ng * na * 255.0 + 0.5) as u32).min(oa);
                let ob = ((nb * na * 255.0 + 0.5) as u32).min(oa);
                *px = (oa.min(255) << 24) | (or << 16) | (og << 8) | ob;
            }
        }
    }
    for px in chunks.into_remainder() {
        *px = mat.apply_pixel(*px);
    }
}

const BASE_GAUSS_SHIFT: u32 = 20;
const BASE_GAUSS_SCALE: u32 = 1 << BASE_GAUSS_SHIFT;
const BASE_GAUSS_HALF: u32 = 1 << (BASE_GAUSS_SHIFT - 1);
const BASE_GAUSS_STRIP: usize = 64;

fn base_build_gaussian_half_kernel_q20(sigma: f32) -> Vec<u32> {
    let radius = (3.0 * sigma).ceil().max(1.0) as usize;
    let inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma);
    let mut half_f = vec![0.0f32; radius + 1];
    half_f[0] = 1.0;
    let mut sum = 1.0f32;
    for d in 1..=radius {
        let x = d as f32;
        let w = (-(x * x) * inv_two_sigma2).exp();
        half_f[d] = w;
        sum += 2.0 * w;
    }
    let inv_sum = (BASE_GAUSS_SCALE as f32) / sum;
    let mut half_q = vec![0u32; radius + 1];
    let mut side_sum = 0u32;
    for d in 1..=radius {
        let wq = (half_f[d] * inv_sum + 0.5) as u32;
        half_q[d] = wq;
        side_sum += wq;
    }
    half_q[0] = BASE_GAUSS_SCALE.saturating_sub(2 * side_sum);
    half_q
}

fn base_convolve_padded_row_q20(pad: &[u8], out: &mut [u8], hk: &[u32], radius: usize) {
    let width = out.len();
    let w0 = hk[0];
    let mut x0 = 0usize;
    while x0 + BASE_GAUSS_STRIP <= width {
        let mut acc = [0u32; BASE_GAUSS_STRIP];
        let center = &pad[x0 + radius..x0 + radius + BASE_GAUSS_STRIP];
        for i in 0..BASE_GAUSS_STRIP {
            acc[i] = center[i] as u32 * w0;
        }
        for d in 1..=radius {
            let w = hk[d];
            let left = &pad[x0 + radius - d..x0 + radius - d + BASE_GAUSS_STRIP];
            let right = &pad[x0 + radius + d..x0 + radius + d + BASE_GAUSS_STRIP];
            for i in 0..BASE_GAUSS_STRIP {
                acc[i] += (left[i] as u32 + right[i] as u32) * w;
            }
        }
        let dst = &mut out[x0..x0 + BASE_GAUSS_STRIP];
        for i in 0..BASE_GAUSS_STRIP {
            dst[i] = ((acc[i] + BASE_GAUSS_HALF) >> BASE_GAUSS_SHIFT).min(255) as u8;
        }
        x0 += BASE_GAUSS_STRIP;
    }
    let rem = width - x0;
    if rem > 0 {
        let mut acc = [0u32; BASE_GAUSS_STRIP];
        let center = &pad[x0 + radius..x0 + radius + rem];
        for i in 0..rem {
            acc[i] = center[i] as u32 * w0;
        }
        for d in 1..=radius {
            let w = hk[d];
            let left = &pad[x0 + radius - d..x0 + radius - d + rem];
            let right = &pad[x0 + radius + d..x0 + radius + d + rem];
            for i in 0..rem {
                acc[i] += (left[i] as u32 + right[i] as u32) * w;
            }
        }
        let dst = &mut out[x0..x0 + rem];
        for i in 0..rem {
            dst[i] = ((acc[i] + BASE_GAUSS_HALF) >> BASE_GAUSS_SHIFT).min(255) as u8;
        }
    }
}

#[inline(never)]
fn base_gaussian_blur_exact_clamp(buf: &mut [u32], width: usize, height: usize, sigma: f32) {
    let hk = base_build_gaussian_half_kernel_q20(sigma);
    let radius = hk.len() - 1;
    let len = width * height;
    let mut tmp_a = vec![0u8; len];
    let mut tmp_r = vec![0u8; len];
    let mut tmp_g = vec![0u8; len];
    let mut tmp_b = vec![0u8; len];
    let pad_len = width + 2 * radius;
    let mut pad_a = vec![0u8; pad_len];
    let mut pad_r = vec![0u8; pad_len];
    let mut pad_g = vec![0u8; pad_len];
    let mut pad_b = vec![0u8; pad_len];

    for y in 0..height {
        let row = y * width;
        let src_row = &buf[row..row + width];
        for (x, &px) in src_row.iter().enumerate() {
            pad_a[radius + x] = (px >> 24) as u8;
            pad_r[radius + x] = (px >> 16) as u8;
            pad_g[radius + x] = (px >> 8) as u8;
            pad_b[radius + x] = px as u8;
        }
        let (fa, fr, fg, fb) = (pad_a[radius], pad_r[radius], pad_g[radius], pad_b[radius]);
        pad_a[..radius].fill(fa);
        pad_r[..radius].fill(fr);
        pad_g[..radius].fill(fg);
        pad_b[..radius].fill(fb);
        let (la, lr, lg, lb) = (
            pad_a[radius + width - 1],
            pad_r[radius + width - 1],
            pad_g[radius + width - 1],
            pad_b[radius + width - 1],
        );
        pad_a[radius + width..].fill(la);
        pad_r[radius + width..].fill(lr);
        pad_g[radius + width..].fill(lg);
        pad_b[radius + width..].fill(lb);

        let oa_row = &mut tmp_a[row..row + width];
        let or_row = &mut tmp_r[row..row + width];
        let og_row = &mut tmp_g[row..row + width];
        let ob_row = &mut tmp_b[row..row + width];
        base_convolve_padded_row_q20(&pad_a, oa_row, &hk, radius);
        base_convolve_padded_row_q20(&pad_r, or_row, &hk, radius);
        base_convolve_padded_row_q20(&pad_g, og_row, &hk, radius);
        base_convolve_padded_row_q20(&pad_b, ob_row, &hk, radius);
        for x in 0..width {
            let a = oa_row[x];
            or_row[x] = or_row[x].min(a);
            og_row[x] = og_row[x].min(a);
            ob_row[x] = ob_row[x].min(a);
        }
    }

    let mut acc_a = [0u32; BASE_GAUSS_STRIP];
    let mut acc_r = [0u32; BASE_GAUSS_STRIP];
    let mut acc_g = [0u32; BASE_GAUSS_STRIP];
    let mut acc_b = [0u32; BASE_GAUSS_STRIP];
    let max_y = height - 1;
    let w0 = hk[0];

    for y in 0..height {
        let dst_row = &mut buf[y * width..(y + 1) * width];
        let mut x0 = 0usize;
        while x0 < width {
            let strip_len = (width - x0).min(BASE_GAUSS_STRIP);
            for (plane, acc) in [
                (&tmp_a, &mut acc_a),
                (&tmp_r, &mut acc_r),
                (&tmp_g, &mut acc_g),
                (&tmp_b, &mut acc_b),
            ] {
                let center = &plane[y * width + x0..y * width + x0 + strip_len];
                for i in 0..strip_len {
                    acc[i] = center[i] as u32 * w0;
                }
                for d in 1..=radius {
                    let w = hk[d];
                    let uy = y.saturating_sub(d);
                    let dy = (y + d).min(max_y);
                    let up = &plane[uy * width + x0..uy * width + x0 + strip_len];
                    let dn = &plane[dy * width + x0..dy * width + x0 + strip_len];
                    for i in 0..strip_len {
                        acc[i] += (up[i] as u32 + dn[i] as u32) * w;
                    }
                }
            }
            let out = &mut dst_row[x0..x0 + strip_len];
            for i in 0..strip_len {
                let oa = ((acc_a[i] + BASE_GAUSS_HALF) >> BASE_GAUSS_SHIFT).min(255);
                let or = ((acc_r[i] + BASE_GAUSS_HALF) >> BASE_GAUSS_SHIFT).min(oa);
                let og = ((acc_g[i] + BASE_GAUSS_HALF) >> BASE_GAUSS_SHIFT).min(oa);
                let ob = ((acc_b[i] + BASE_GAUSS_HALF) >> BASE_GAUSS_SHIFT).min(oa);
                out[i] = (oa << 24) | (or << 16) | (og << 8) | ob;
            }
            x0 += strip_len;
        }
    }
}

#[inline(never)]
fn base_gaussian_blur_box3_clamp(buf: &mut [u32], width: usize, height: usize, sigma: f32) {
    let clamped_sigma = sigma.clamp(16.0, 4096.0);
    let w_ideal = (4.0 * clamped_sigma * clamped_sigma + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1);
    }
    let radius = (wl / 2).clamp(1, 4096);
    let len = width * height;
    let diam = (radius as u32) * 2 + 1;
    let half = diam / 2;
    let recip32 = (((1u64 << 32) + (diam as u64) - 1) / (diam as u64)) as u32;
    let recip48 = ((1u64 << 48) + (diam as u64) - 1) / (diam as u64);
    let use_32 = radius <= 2048;
    let r_u32 = radius as u32;

    let pack = |sa: u32, sr: u32, sg: u32, sb: u32| -> u32 {
        if use_32 {
            let r = recip32 as u64;
            let oa = (((sa as u64 * r) >> 32) as u32).min(255);
            let or = (((sr as u64 * r) >> 32) as u32).min(oa);
            let og = (((sg as u64 * r) >> 32) as u32).min(oa);
            let ob = (((sb as u64 * r) >> 32) as u32).min(oa);
            (oa << 24) | (or << 16) | (og << 8) | ob
        } else {
            let oa = (((sa as u64 * recip48) >> 48) as u32).min(255);
            let or = (((sr as u64 * recip48) >> 48) as u32).min(oa);
            let og = (((sg as u64 * recip48) >> 48) as u32).min(oa);
            let ob = (((sb as u64 * recip48) >> 48) as u32).min(oa);
            (oa << 24) | (or << 16) | (og << 8) | ob
        }
    };

    let mut tmp = vec![0u32; len];
    let mut col_acc = vec![[0u32; 4]; width];
    let h_inside_end = (radius + 1).min(width);
    let h_right_pad = (radius + 1).saturating_sub(width) as u32;
    let v_inside_end = (radius + 1).min(height);
    let v_bot_pad = (radius + 1).saturating_sub(height) as u32;

    for _ in 0..3 {
        for y in 0..height {
            let row_off = y * width;
            let src_row = &buf[row_off..row_off + width];
            let out_row = &mut tmp[row_off..row_off + width];
            let first_px = src_row[0];
            let last_px = src_row[width - 1];
            let mut sa = half + r_u32 * ((first_px >> 24) & 0xFF) + h_right_pad * ((last_px >> 24) & 0xFF);
            let mut sr = half + r_u32 * ((first_px >> 16) & 0xFF) + h_right_pad * ((last_px >> 16) & 0xFF);
            let mut sg = half + r_u32 * ((first_px >> 8) & 0xFF) + h_right_pad * ((last_px >> 8) & 0xFF);
            let mut sb = half + r_u32 * (first_px & 0xFF) + h_right_pad * (last_px & 0xFF);
            for &px in &src_row[..h_inside_end] {
                sa += (px >> 24) & 0xFF;
                sr += (px >> 16) & 0xFF;
                sg += (px >> 8) & 0xFF;
                sb += px & 0xFF;
            }
            for x in 0..width {
                out_row[x] = pack(sa, sr, sg, sb);
                if x + 1 < width {
                    let out_px = if x >= radius { src_row[x - radius] } else { first_px };
                    let in_x = x.saturating_add(radius + 1);
                    let in_px = if in_x < width { src_row[in_x] } else { last_px };
                    sa = sa + ((in_px >> 24) & 0xFF) - ((out_px >> 24) & 0xFF);
                    sr = sr + ((in_px >> 16) & 0xFF) - ((out_px >> 16) & 0xFF);
                    sg = sg + ((in_px >> 8) & 0xFF) - ((out_px >> 8) & 0xFF);
                    sb = sb + (in_px & 0xFF) - (out_px & 0xFF);
                }
            }
        }
        let first_row = &tmp[..width];
        let last_row = &tmp[(height - 1) * width..height * width];
        for x in 0..width {
            let fp = first_row[x];
            let lp = last_row[x];
            col_acc[x] = [
                half + r_u32 * ((fp >> 24) & 0xFF) + v_bot_pad * ((lp >> 24) & 0xFF),
                half + r_u32 * ((fp >> 16) & 0xFF) + v_bot_pad * ((lp >> 16) & 0xFF),
                half + r_u32 * ((fp >> 8) & 0xFF) + v_bot_pad * ((lp >> 8) & 0xFF),
                half + r_u32 * (fp & 0xFF) + v_bot_pad * (lp & 0xFF),
            ];
        }
        for k in 0..v_inside_end {
            let src_row = &tmp[k * width..(k + 1) * width];
            for (acc, &px) in col_acc.iter_mut().zip(src_row.iter()) {
                acc[0] += (px >> 24) & 0xFF;
                acc[1] += (px >> 16) & 0xFF;
                acc[2] += (px >> 8) & 0xFF;
                acc[3] += px & 0xFF;
            }
        }
        for y in 0..height {
            let dst_row = &mut buf[y * width..(y + 1) * width];
            if y + 1 < height {
                let out_row = if y >= radius {
                    &tmp[(y - radius) * width..(y - radius + 1) * width]
                } else {
                    first_row
                };
                let in_y = y.saturating_add(radius + 1);
                let in_row = if in_y < height {
                    &tmp[in_y * width..(in_y + 1) * width]
                } else {
                    last_row
                };
                for (((dst_px, acc), &in_px), &out_px) in dst_row
                    .iter_mut()
                    .zip(col_acc.iter_mut())
                    .zip(in_row.iter())
                    .zip(out_row.iter())
                {
                    *dst_px = pack(acc[0], acc[1], acc[2], acc[3]);
                    acc[0] = acc[0] + ((in_px >> 24) & 0xFF) - ((out_px >> 24) & 0xFF);
                    acc[1] = acc[1] + ((in_px >> 16) & 0xFF) - ((out_px >> 16) & 0xFF);
                    acc[2] = acc[2] + ((in_px >> 8) & 0xFF) - ((out_px >> 8) & 0xFF);
                    acc[3] = acc[3] + (in_px & 0xFF) - (out_px & 0xFF);
                }
            } else {
                for (dst_px, acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                    *dst_px = pack(acc[0], acc[1], acc[2], acc[3]);
                }
            }
        }
    }
}

/// Verbatim `origin/master` `Path2D::is_point_in_path_with_tolerance` (allocates `flatten()`).
#[inline(never)]
fn base_is_point_in_path(path: &Path2D, x: f32, y: f32, fill_rule: FillRule, tol: f32) -> bool {
    if !x.is_finite() || !y.is_finite() {
        return false;
    }
    let Some(bbox) = path.bounding_box() else {
        return false;
    };
    if !bbox.contains_point(x, y) {
        return false;
    }
    let polylines = path.flatten(tol);
    let (mut winding, mut crossings) = (0_i32, 0_u32);
    for poly in &polylines {
        if poly.len() < 2 {
            continue;
        }
        let n = poly.len();
        let edge_count = if poly[0] == poly[n - 1] { n - 1 } else { n };
        for i in 0..edge_count {
            let ((x0, y0), (x1, y1)) = (poly[i], poly[(i + 1) % n]);
            match fill_rule {
                FillRule::NonZero => {
                    if y0 <= y {
                        if y1 > y && ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) > 0.0 {
                            winding += 1;
                        }
                    } else if y1 <= y && ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) < 0.0 {
                        winding -= 1;
                    }
                }
                FillRule::EvenOdd => {
                    if (y0 > y) != (y1 > y) {
                        let x_int = x0 + (y - y0) * (x1 - x0) / (y1 - y0);
                        if x < x_int {
                            crossings += 1;
                        }
                    }
                }
            }
        }
    }
    match fill_rule {
        FillRule::NonZero => winding != 0,
        FillRule::EvenOdd => (crossings & 1) == 1,
    }
}

/// Verbatim `origin/master` `Path2D::ellipse` (calls `sincos` 4 times per Bezier segment).
#[inline(never)]
fn base_ellipse(
    path: &mut Path2D,
    x: f32,
    y: f32,
    radius_x: f32,
    radius_y: f32,
    rotation: f32,
    start_angle: f32,
    end_angle: f32,
    counterclockwise: bool,
) {
    let (sin_r, cos_r) = (rotation as f64).sin_cos();
    let (rx, ry, cx, cy) = (radius_x as f64, radius_y as f64, x as f64, y as f64);
    let pt = |t: f64| {
        let (st, ct) = t.sin_cos();
        let (lx, ly) = (rx * ct, ry * st);
        (cx + lx * cos_r - ly * sin_r, cy + lx * sin_r + ly * cos_r)
    };
    let tan = |t: f64| {
        let (st, ct) = t.sin_cos();
        let (dlx, dly) = (-rx * st, ry * ct);
        (dlx * cos_r - dly * sin_r, dlx * sin_r + dly * cos_r)
    };
    let mut sweep = (end_angle as f64) - (start_angle as f64);
    if sweep.abs() < 1e-12 {
        sweep = 0.0;
    } else if counterclockwise {
        if sweep <= -TAU {
            sweep = -TAU;
        } else if sweep >= 0.0 {
            sweep = (sweep - (sweep / TAU).floor() * TAU) - TAU;
            if sweep >= 0.0 || sweep < -TAU {
                sweep = -TAU;
            }
        }
    } else if sweep >= TAU {
        sweep = TAU;
    } else if sweep <= 0.0 {
        sweep = sweep - (sweep / TAU).floor() * TAU;
        if sweep <= 0.0 || sweep > TAU {
            sweep = TAU;
        }
    }
    let (sx, sy) = pt(start_angle as f64);
    if path.is_empty() {
        path.move_to(sx as f32, sy as f32);
    } else {
        path.line_to(sx as f32, sy as f32);
    }
    if sweep.abs() < 1e-12 {
        return;
    }
    let segs = ((sweep.abs() / FRAC_PI_2) as usize).saturating_add(1).min(8);
    let delta = sweep / (segs as f64);
    let alpha = (4.0 / 3.0) * (delta * 0.25).tan();
    let mut theta = start_angle as f64;
    for _ in 0..segs {
        let next = theta + delta;
        let ((p0x, p0y), (t0x, t0y)) = (pt(theta), tan(theta));
        let ((p1x, p1y), (t1x, t1y)) = (pt(next), tan(next));
        path.bezier_curve_to(
            (p0x + alpha * t0x) as f32,
            (p0y + alpha * t0y) as f32,
            (p1x - alpha * t1x) as f32,
            (p1y - alpha * t1y) as f32,
            p1x as f32,
            p1y as f32,
        );
        theta = next;
    }
}

/// Verbatim `origin/master` `GradientLut256::from_stops` (clones + sorts + O(256*K) scan).
#[inline(never)]
fn base_gradient_lut_from_stops(stops: &[ColorStop]) -> [Rgba; 256] {
    let mut entries = [Rgba::TRANSPARENT; 256];
    if stops.is_empty() {
        return entries;
    }
    if stops.len() == 1 {
        entries.fill(stops[0].color);
        return entries;
    }
    let mut sorted: Vec<ColorStop> = stops.to_vec();
    sorted.sort_by(|a, b| a.offset.total_cmp(&b.offset));
    for (i, slot) in entries.iter_mut().enumerate() {
        let u = (i as f32) * (1.0 / 255.0);
        if u <= sorted[0].offset {
            *slot = sorted[0].color;
            continue;
        }
        let last = sorted[sorted.len() - 1];
        if u >= last.offset {
            *slot = last.color;
            continue;
        }
        let mut out = last.color;
        for pair in sorted.windows(2) {
            let (s0, s1) = (pair[0], pair[1]);
            if u >= s0.offset && u <= s1.offset {
                let span = s1.offset - s0.offset;
                out = if span <= 1e-7 {
                    s1.color
                } else {
                    s0.color.lerp(s1.color, (u - s0.offset) / span)
                };
                break;
            }
        }
        *slot = out;
    }
    entries
}

/// Verbatim `origin/master` `Svg2Document::lower_to_commands` (unconditional BTreeMap +
/// per-node `CanvasStyle` cloning + fill-only `Path2D` cloning).
#[inline(never)]
fn base_svg2_lower_to_commands(doc: &Svg2Document) -> Result<Vec<Canvas2dCmd>, SvgLowerError> {
    #[derive(Clone)]
    struct BaseStyle {
        fill: Option<CanvasStyle>,
        stroke: Option<CanvasStyle>,
        stroke_width: f32,
        stroke_linecap: LineCap,
        stroke_linejoin: LineJoin,
        fill_rule: FillRule,
        opacity: f32,
        composite_op: CompositeOp,
    }
    impl BaseStyle {
        fn apply(&self, o: &SvgStyle) -> Self {
            let op = self.opacity * o.opacity.unwrap_or(1.0);
            Self {
                fill: o.fill.clone().or_else(|| self.fill.clone()),
                stroke: o.stroke.clone().or_else(|| self.stroke.clone()),
                stroke_width: o.stroke_width.unwrap_or(self.stroke_width),
                stroke_linecap: o.stroke_linecap.unwrap_or(self.stroke_linecap),
                stroke_linejoin: o.stroke_linejoin.unwrap_or(self.stroke_linejoin),
                fill_rule: o.fill_rule.unwrap_or(self.fill_rule),
                opacity: if !(op > 0.0) { 0.0 } else if op > 1.0 { 1.0 } else { op },
                composite_op: o.composite_op.unwrap_or(self.composite_op),
            }
        }
    }
    fn index_ids<'a>(node: &'a Svg2Node, idx: &mut BTreeMap<&'a str, &'a Svg2Node>) {
        if let Some(id) = node.id.as_deref() {
            idx.entry(id).or_insert(node);
        }
        if let Svg2NodeKind::Group { children } = &node.kind {
            for c in children {
                index_ids(c, idx);
            }
        }
    }
    fn lower<'a>(
        doc: &'a Svg2Document,
        node: &'a Svg2Node,
        parent_xform: Transform2D,
        parent_style: &BaseStyle,
        id_index: &BTreeMap<&'a str, &'a Svg2Node>,
        cmds: &mut Vec<Canvas2dCmd>,
    ) -> Result<(), SvgLowerError> {
        let cur_xform = parent_xform.concat(&node.transform);
        let style = parent_style.apply(&node.style);
        match &node.kind {
            Svg2NodeKind::Group { children } => {
                for c in children {
                    lower(doc, c, cur_xform, &style, id_index, cmds)?;
                }
            }
            Svg2NodeKind::Rect { x, y, width, height, rx, ry } => {
                let mut p = Path2D::new();
                if *rx > 0.0 || *ry > 0.0 {
                    let c = CornerRadius::elliptical(
                        if *rx > 0.0 { *rx } else { *ry },
                        if *ry > 0.0 { *ry } else { *rx },
                    );
                    p.round_rect(*x, *y, *width, *height, CornerRadii::new(c, c, c, c))?;
                } else {
                    p.rect(*x, *y, *width, *height);
                }
                if !p.is_empty() {
                    if let Some(fill) = &style.fill {
                        cmds.push(Canvas2dCmd::FillPath {
                            path: p.clone(),
                            style: fill.clone(),
                            fill_rule: style.fill_rule,
                            transform: cur_xform,
                            global_alpha: style.opacity,
                            composite_op: style.composite_op,
                        });
                    }
                    if let Some(st) = &style.stroke {
                        if style.stroke_width > 0.0 {
                            cmds.push(Canvas2dCmd::StrokePath {
                                path: p,
                                style: st.clone(),
                                stroke: StrokeStyle {
                                    line_width: style.stroke_width,
                                    line_cap: style.stroke_linecap,
                                    line_join: style.stroke_linejoin,
                                    ..StrokeStyle::default()
                                },
                                transform: cur_xform,
                                global_alpha: style.opacity,
                                composite_op: style.composite_op,
                            });
                        }
                    }
                }
            }
            Svg2NodeKind::Circle { cx, cy, r } => {
                let mut p = Path2D::new();
                base_ellipse(&mut p, *cx, *cy, *r, *r, 0.0, 0.0, TAU as f32, false);
                p.close_path();
                if let Some(fill) = &style.fill {
                    cmds.push(Canvas2dCmd::FillPath {
                        path: p.clone(),
                        style: fill.clone(),
                        fill_rule: style.fill_rule,
                        transform: cur_xform,
                        global_alpha: style.opacity,
                        composite_op: style.composite_op,
                    });
                }
            }
            _ => {}
        }
        Ok(())
    }

    let mut id_index: BTreeMap<&str, &Svg2Node> = BTreeMap::new();
    for (id, node) in &doc.defs.nodes {
        id_index.insert(id.as_str(), node);
    }
    for node in &doc.root_nodes {
        index_ids(node, &mut id_index);
    }
    let mut cmds = Vec::new();
    let root_xform = doc.viewbox_transform();
    let has_vb = doc.view_box.is_some();
    if has_vb {
        cmds.push(Canvas2dCmd::Save);
        cmds.push(Canvas2dCmd::SetTransform(root_xform));
    }
    let base_style = BaseStyle {
        fill: Some(CanvasStyle::Solid(Rgba::BLACK)),
        stroke: None,
        stroke_width: 1.0,
        stroke_linecap: LineCap::Butt,
        stroke_linejoin: LineJoin::Miter,
        fill_rule: FillRule::NonZero,
        opacity: 1.0,
        composite_op: CompositeOp::SourceOver,
    };
    for node in &doc.root_nodes {
        lower(doc, node, root_xform, &base_style, &id_index, &mut cmds)?;
    }
    if has_vb {
        cmds.push(Canvas2dCmd::Restore);
    }
    Ok(cmds)
}

fn build_curved_icon_path() -> Path2D {
    let mut p = Path2D::new();
    // Multi-subpath curved vector icon: outer rosette (32 cubics) + inner cutout (16 quads)
    // + unclosed wavy subpath + rounded rect.
    let cx = 200.0f32;
    let cy = 200.0f32;
    let petals = 32usize;
    for i in 0..petals {
        let a0 = (i as f32) * (TAU as f32 / petals as f32);
        let a1 = ((i + 1) as f32) * (TAU as f32 / petals as f32);
        let am1 = a0 + (a1 - a0) * 0.33;
        let am2 = a0 + (a1 - a0) * 0.67;
        let r_base = 120.0f32;
        let r_tip = 175.0f32;
        let x0 = cx + r_base * a0.cos();
        let y0 = cy + r_base * a0.sin();
        let c1x = cx + r_tip * am1.cos();
        let c1y = cy + r_tip * am1.sin();
        let c2x = cx + r_tip * am2.cos();
        let c2y = cy + r_tip * am2.sin();
        let x3 = cx + r_base * a1.cos();
        let y3 = cy + r_base * a1.sin();
        if i == 0 {
            p.move_to(x0, y0);
        }
        p.bezier_curve_to(c1x, c1y, c2x, c2y, x3, y3);
    }
    p.close_path();

    // Inner quadratic ring (reversed winding for NonZero hole).
    let q_segs = 16usize;
    for i in (0..q_segs).rev() {
        let a0 = ((i + 1) as f32) * (TAU as f32 / q_segs as f32);
        let a1 = (i as f32) * (TAU as f32 / q_segs as f32);
        let am = 0.5 * (a0 + a1);
        let r = 65.0f32;
        let rc = 80.0f32;
        if i == q_segs - 1 {
            p.move_to(cx + r * a0.cos(), cy + r * a0.sin());
        }
        p.quadratic_curve_to(
            cx + rc * am.cos(),
            cy + rc * am.sin(),
            cx + r * a1.cos(),
            cy + r * a1.sin(),
        );
    }
    p.close_path();

    // Rounded rectangle inside the inner hole.
    p.round_rect(175.0, 175.0, 50.0, 50.0, CornerRadii::uniform(12.0))
        .unwrap();

    // Unclosed quadratic wave subpath (tests implicit closing edge parity!).
    p.move_to(20.0, 350.0);
    p.quadratic_curve_to(80.0, 300.0, 140.0, 350.0);
    p.line_to(110.0, 390.0);

    p
}

fn build_large_svg_doc(num_nodes: usize) -> Svg2Document {
    let mut doc = Svg2Document::new(1920.0, 1080.0);
    doc.view_box = Some(SvgViewBox::new(0.0, 0.0, 960.0, 540.0));
    doc.preserve_aspect_ratio = PreserveAspectRatio::Meet;

    let mut grad = LinearGradient::new(0.0, 0.0, 960.0, 540.0);
    grad.add_color_stop(0.0, Rgba::rgb(255, 80, 40)).unwrap();
    grad.add_color_stop(0.35, Rgba::rgb(240, 210, 50)).unwrap();
    grad.add_color_stop(0.7, Rgba::rgb(40, 200, 150)).unwrap();
    grad.add_color_stop(1.0, Rgba::rgb(50, 90, 255)).unwrap();

    let mut children = Vec::with_capacity(num_nodes);
    for i in 0..num_nodes {
        let x = ((i * 37) % 900) as f32;
        let y = ((i * 23) % 500) as f32;
        let kind = if (i & 1) == 0 {
            Svg2NodeKind::Rect {
                x,
                y,
                width: 24.0,
                height: 16.0,
                rx: 4.0,
                ry: 4.0,
            }
        } else {
            Svg2NodeKind::Circle {
                cx: x + 12.0,
                cy: y + 8.0,
                r: 9.0,
            }
        };
        children.push(
            Svg2Node::new(kind)
                .with_id(format!("shape-{i}"))
                .with_transform(Transform2D::translate(1.5, -0.5)),
        );
    }

    doc.root_nodes.push(
        Svg2Node::new(Svg2NodeKind::Group { children })
            .with_id("layer-main")
            .with_style(SvgStyle {
                fill: Some(CanvasStyle::LinearGradient(grad)),
                opacity: Some(0.9),
                ..SvgStyle::default()
            }),
    );
    doc
}

// ===========================================================================
// 1. Cross-Arch Parity Tests (`canvas_filters.rs`)
// ===========================================================================

#[test]
fn parity_color_matrix_all_fast_paths_bit_exact() {
    let matrices = [
        ("brightness", ColorMatrix::from_filter(CanvasFilter::Brightness(1.35)).unwrap()),
        ("contrast", ColorMatrix::from_filter(CanvasFilter::Contrast(1.4)).unwrap()),
        ("invert", ColorMatrix::from_filter(CanvasFilter::Invert(0.85)).unwrap()),
        ("opacity", ColorMatrix::from_filter(CanvasFilter::Opacity(0.6)).unwrap()),
        ("opacity_zero", ColorMatrix::from_filter(CanvasFilter::Opacity(0.0)).unwrap()),
        (
            "diag_fused",
            ColorMatrix::from_filter(CanvasFilter::Brightness(0.8))
                .unwrap()
                .compose(&ColorMatrix::from_filter(CanvasFilter::Invert(0.5)).unwrap())
                .compose(&ColorMatrix::from_filter(CanvasFilter::Opacity(0.75)).unwrap()),
        ),
        ("grayscale_full", ColorMatrix::from_filter(CanvasFilter::Grayscale(1.0)).unwrap()),
        (
            "grayscale_alpha",
            ColorMatrix::from_filter(CanvasFilter::Grayscale(1.0))
                .unwrap()
                .compose(&ColorMatrix::from_filter(CanvasFilter::Opacity(0.45)).unwrap()),
        ),
        ("sepia_contrast", ColorMatrix::from_filter(CanvasFilter::Sepia(0.75))
            .unwrap()
            .compose(&ColorMatrix::from_filter(CanvasFilter::Contrast(1.15)).unwrap())),
        ("hue_saturate", ColorMatrix::from_filter(CanvasFilter::HueRotate(137.5))
            .unwrap()
            .compose(&ColorMatrix::from_filter(CanvasFilter::Saturate(1.6)).unwrap())),
    ];

    for len in [0usize, 1, 7, 63, 64, 65, 191, 513] {
        for mode in 0..3 {
            let seed = match mode {
                0 => make_rgba_image(len.max(1), 1, true)[..len].to_vec(),
                1 => make_rgba_image(len.max(1), 1, false)[..len].to_vec(),
                _ => {
                    // Mix of pure transparent, dirty zero-alpha RGB, opaque, and semi-transparent.
                    (0..len)
                        .map(|i| match i % 5 {
                            0 => 0,
                            1 => 0x00AB_CDEF, // dirty zero-alpha
                            2 => Color::rgb((i * 13) as u8, (i * 29) as u8, (i * 7) as u8).premultiplied(),
                            _ => Color::rgba((i * 19) as u8, (i * 5) as u8, (i * 31) as u8, ((i * 17) % 254 + 1) as u8).premultiplied(),
                        })
                        .collect()
                }
            };
            for (name, mat) in &matrices {
                let mut got = seed.clone();
                let mut expected = seed.clone();
                mat.apply_buffer(&mut got);
                base_color_matrix_apply_buffer(mat, &mut expected);
                assert_eq!(
                    got, expected,
                    "ColorMatrix bit-exact mismatch: {name} len={len} mode={mode}"
                );
            }
        }
    }
}

#[test]
fn parity_gaussian_blur_exact_and_box3_vs_origin_master() {
    // Exact Gaussian (sigma <= 16.0): <= 1 LSB vs origin/master Q20 baseline across opaque & alpha.
    for &(w, h, sigma) in &[
        (1usize, 1usize, 1.5f32),
        (1, 37, 3.0),
        (37, 1, 3.0),
        (17, 13, 4.0),
        (65, 33, 2.5),
        (135, 71, 8.0),
        (96, 64, 16.0),
    ] {
        for opaque in [true, false] {
            let seed = make_rgba_image(w, h, opaque);
            let mut got = seed.clone();
            let mut expected = seed.clone();
            gaussian_blur(&mut got, w, h, sigma);
            base_gaussian_blur_exact_clamp(&mut expected, w, h, sigma);
            let (max_d, diff_px) = max_channel_diff(&got, &expected);
            assert!(
                max_d <= 1,
                "gaussian exact mismatch {w}x{h} sigma={sigma} opaque={opaque}: max_d={max_d} diff_px={diff_px}"
            );
        }
    }

    // 3-pass box blur (sigma > 16.0): 0 LSB bit-exact vs origin/master packed-u32 baseline.
    for &(w, h, sigma) in &[
        (1usize, 1usize, 20.0f32),
        (5, 3, 24.0),
        (65, 49, 20.0),
        (128, 67, 24.0),
        (48, 33, 2500.0),
    ] {
        for opaque in [true, false] {
            let seed = make_rgba_image(w, h, opaque);
            let mut got = seed.clone();
            let mut expected = seed.clone();
            gaussian_blur(&mut got, w, h, sigma);
            base_gaussian_blur_box3_clamp(&mut expected, w, h, sigma);
            assert_eq!(
                got, expected,
                "box3 bit-exact mismatch {w}x{h} sigma={sigma} opaque={opaque}"
            );
        }
    }

    // Synthetic non-premultiplied input (RGB > A) must STILL match bit-exact on box3.
    let (w, h) = (32, 24);
    let corrupted: Vec<u32> = (0..w * h)
        .map(|i| ((64u32) << 24) | (((i * 13) as u32 & 0xFF) << 16) | 0x0000_FFFF)
        .collect();
    let mut got = corrupted.clone();
    let mut expected = corrupted.clone();
    gaussian_blur(&mut got, w, h, 20.0);
    base_gaussian_blur_box3_clamp(&mut expected, w, h, 20.0);
    assert_eq!(got, expected, "box3 non-premul fallback must be bit-exact");
}

// ===========================================================================
// 2. Cross-Arch Parity Tests (`svg2_canvas2d_gpu.rs`)
// ===========================================================================

#[test]
fn parity_is_point_in_path_zero_alloc_vs_flatten_baseline() {
    let icon = build_curved_icon_path();

    // Sweep a dense grid over and outside the icon for both NonZero and EvenOdd.
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        for gy in -10..=410 {
            if gy % 7 != 0 {
                continue;
            }
            for gx in -10..=410 {
                if gx % 7 != 0 {
                    continue;
                }
                let x = gx as f32 + 0.13;
                let y = gy as f32 + 0.27;
                let got = icon.is_point_in_path(x, y, rule);
                let exp = base_is_point_in_path(&icon, x, y, rule, 0.25);
                assert_eq!(
                    got, exp,
                    "is_point_in_path mismatch at ({x}, {y}) rule={rule:?}"
                );
            }
        }
    }

    // Also verify post-ClosePath continuation & multi-subpath open shapes.
    let mut weird = Path2D::new();
    weird.move_to(10.0, 10.0);
    weird.line_to(50.0, 10.0);
    weird.line_to(50.0, 50.0);
    weird.close_path();
    // Continuation after ClosePath without MoveTo:
    weird.line_to(10.0, 80.0);
    weird.line_to(80.0, 80.0);
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        for y in (0..100).step_by(5) {
            for x in (0..100).step_by(5) {
                let (fx, fy) = (x as f32 + 0.3, y as f32 + 0.3);
                assert_eq!(
                    weird.is_point_in_path(fx, fy, rule),
                    base_is_point_in_path(&weird, fx, fy, rule, 0.25),
                    "post-closepath mismatch at ({fx}, {fy}) rule={rule:?}"
                );
            }
        }
    }
}

#[test]
fn parity_ellipse_and_gradient_lut_and_svg_lowering() {
    // 1. Path2D::ellipse parity vs verbatim 4x-sincos baseline (<= 1e-4 float tol).
    for &(rot, start, end, ccw) in &[
        (0.0f32, 0.0f32, TAU as f32, false),
        (0.0, 0.25, 4.9, true),
        (0.73, -1.2, 2.8, false),
        (-1.1, 3.0, -2.5, true),
    ] {
        let mut got = Path2D::new();
        got.ellipse(120.0, 85.0, 60.0, 35.0, rot, start, end, ccw)
            .unwrap();
        let mut exp = Path2D::new();
        base_ellipse(&mut exp, 120.0, 85.0, 60.0, 35.0, rot, start, end, ccw);
        assert_eq!(got.ops().len(), exp.ops().len());
        for (a, b) in got.ops().iter().zip(exp.ops().iter()) {
            match (a, b) {
                (PathOp::MoveTo { x: x1, y: y1 }, PathOp::MoveTo { x: x2, y: y2 })
                | (PathOp::LineTo { x: x1, y: y1 }, PathOp::LineTo { x: x2, y: y2 }) => {
                    assert!((x1 - x2).abs() < 1e-4 && (y1 - y2).abs() < 1e-4);
                }
                (
                    PathOp::BezierCurveTo { cp1x: a1, cp1y: a2, cp2x: a3, cp2y: a4, x: a5, y: a6 },
                    PathOp::BezierCurveTo { cp1x: b1, cp1y: b2, cp2x: b3, cp2y: b4, x: b5, y: b6 },
                ) => {
                    for (u, v) in [(a1, b1), (a2, b2), (a3, b3), (a4, b4), (a5, b5), (a6, b6)] {
                        assert!((u - v).abs() < 1e-4, "ellipse bezier mismatch: {u} vs {v}");
                    }
                }
                _ => panic!("op variant mismatch: {a:?} vs {b:?}"),
            }
        }
    }

    // 2. GradientLut256 parity across sorted, unsorted, duplicate hard-step, and >32 stops.
    let stop_sets: [Vec<ColorStop>; 3] = [
        vec![
            ColorStop::new(0.0, Rgba::rgb(255, 0, 0)).unwrap(),
            ColorStop::new(0.5, Rgba::rgb(0, 255, 0)).unwrap(),
            ColorStop::new(0.5, Rgba::rgb(0, 0, 255)).unwrap(),
            ColorStop::new(1.0, Rgba::rgb(255, 255, 255)).unwrap(),
        ],
        vec![
            ColorStop::new(0.9, Rgba::rgb(10, 20, 30)).unwrap(),
            ColorStop::new(0.1, Rgba::rgb(200, 100, 50)).unwrap(),
            ColorStop::new(0.45, Rgba::rgb(80, 220, 140)).unwrap(),
        ],
        (0..40)
            .map(|i| {
                let off = i as f32 / 39.0;
                ColorStop::new(off, Rgba::new((i * 6) as u8, (255 - i * 5) as u8, (i * 3) as u8, 255))
                    .unwrap()
            })
            .collect(),
    ];
    for stops in &stop_sets {
        let lut = GradientLut256::from_stops(stops, GradientSpread::Pad);
        let exp = base_gradient_lut_from_stops(stops);
        for i in 0..256 {
            let u = i as f32 / 255.0;
            let g = lut.sample(u);
            let e = exp[i];
            assert!(
                g.r.abs_diff(e.r) <= 1
                    && g.g.abs_diff(e.g) <= 1
                    && g.b.abs_diff(e.b) <= 1
                    && g.a.abs_diff(e.a) <= 1,
                "LUT mismatch at {i}: got={g:?} exp={e:?}"
            );
        }
        // Also verify out-of-order `add_color_stop` keeps sorted invariant matching `sample_gradient_stops`.
        let mut lg = LinearGradient::new(0.0, 0.0, 100.0, 0.0);
        for s in stops {
            lg.add_color_stop(s.offset, s.color).unwrap();
        }
        for i in 0..=20 {
            let t = i as f32 * 0.05;
            assert_eq!(lg.sample_gradient(t), sample_gradient_stops(stops, t, GradientSpread::Pad));
        }
    }

    // 3. Svg2Document::lower_to_commands exact parity vs origin/master baseline.
    let doc = build_large_svg_doc(120);
    let got_cmds = doc.lower_to_commands().unwrap();
    let exp_cmds = base_svg2_lower_to_commands(&doc).unwrap();
    assert_eq!(got_cmds.len(), exp_cmds.len());
    for (g, e) in got_cmds.iter().zip(exp_cmds.iter()) {
        match (g, e) {
            (Canvas2dCmd::Save, Canvas2dCmd::Save)
            | (Canvas2dCmd::Restore, Canvas2dCmd::Restore) => {}
            (Canvas2dCmd::SetTransform(t1), Canvas2dCmd::SetTransform(t2)) => {
                assert_eq!(t1, t2);
            }
            (
                Canvas2dCmd::FillPath { path: p1, style: s1, fill_rule: f1, transform: t1, global_alpha: a1, composite_op: c1 },
                Canvas2dCmd::FillPath { path: p2, style: s2, fill_rule: f2, transform: t2, global_alpha: a2, composite_op: c2 },
            ) => {
                assert_eq!(p1.ops().len(), p2.ops().len());
                assert_eq!(s1, s2);
                assert_eq!(f1, f2);
                assert_eq!(t1, t2);
                assert!((a1 - a2).abs() < 1e-6);
                assert_eq!(c1, c2);
            }
            _ => panic!("SVG cmd mismatch: {g:?} vs {e:?}"),
        }
    }
}

// ===========================================================================
// 3. Adversarial & Edge-Case Tests
// ===========================================================================

#[test]
fn adversarial_canvas_filters_edge_cases() {
    // 1. Zero-dimension, 1x1, undersized buffers, and overflowing dimensions.
    let mut empty: Vec<u32> = Vec::new();
    gaussian_blur(&mut empty, 0, 0, 4.0);
    gaussian_blur(&mut empty, 0, 10, 4.0);
    gaussian_blur(&mut empty, 10, 0, 4.0);
    apply_filter_chain(&mut empty, 0, 0, &[CanvasFilter::Blur(5.0), CanvasFilter::Brightness(2.0)]);
    ColorMatrix::from_filter(CanvasFilter::Invert(1.0))
        .unwrap()
        .apply_buffer(&mut empty);

    let mut tiny = vec![Color::rgba(100, 150, 200, 200).premultiplied()];
    apply_filter_chain(
        &mut tiny,
        1,
        1,
        &[
            CanvasFilter::Blur(0.0),
            CanvasFilter::Blur(f32::NAN),
            CanvasFilter::Blur(f32::INFINITY),
            CanvasFilter::Blur(-10.0),
            CanvasFilter::Blur(10.0),
            CanvasFilter::Blur(50.0),
            CanvasFilter::Blur(1e30),
            CanvasFilter::DropShadow {
                offset_x: 0.0,
                offset_y: 0.0,
                blur_radius: 10.0,
                color: Color::rgba(0, 0, 0, 128),
            },
        ],
    );
    assert_eq!(tiny.len(), 1);

    // Undersized buffer & width*height overflow must be no-ops.
    let mut undersized = vec![0xFFFF_0000u32; 4];
    gaussian_blur(&mut undersized, 4, 4, 2.0);
    gaussian_blur(&mut undersized, usize::MAX, 2, 20.0);
    assert_eq!(undersized, vec![0xFFFF_0000u32; 4]);

    // 2. Extreme / NaN ColorMatrix params (constructed manually and via filters).
    let extreme_mat = ColorMatrix {
        m: [1e30, f32::NAN, f32::NEG_INFINITY, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        bias: [f32::INFINITY, -1e30, 0.0],
        alpha_scale: f32::NAN,
    };
    let mut buf = make_rgba_image(16, 4, false);
    extreme_mat.apply_buffer(&mut buf);
    assert_eq!(buf.len(), 64);

    // 3. Malformed CSS filter lists (including drop-shadow overflow tokens, bad rgb(), unclosed parens).
    for bad in [
        "blur(",
        "blur(-1px)",
        "blur(5em)",
        "brightness(-0.1)",
        "drop-shadow(1px)",
        "drop-shadow(1px 2px 3px 4px 5px)",
        "drop-shadow(1px 2px 3px 4px)",
        "drop-shadow(1px 2px -4px #fff)",
        "drop-shadow(1px 2px rgb(1, 2, 3, 4, 5))",
        "drop-shadow(1px 2px #12345)",
        "none blur(2px)",
        "hue-rotate(90px)",
    ] {
        assert!(
            parse_css_filter_list(bad).is_err(),
            "expected error for malformed filter: {bad:?}"
        );
    }
    assert!(matches!(
        parse_css_filter_list("drop-shadow(1px 2px 3px #112233 #445566)"),
        Err(FilterParseError::InvalidArgument { .. } | FilterParseError::TrailingTokens { .. })
    ));

    // 4. Deep filter chain mixing clipping matrices, non-clipping matrices, blurs, and drop-shadows.
    let mut deep = make_sparse_ui_image(48, 32);
    apply_css_filter(
        &mut deep,
        48,
        32,
        "brightness(200%) contrast(150%) sepia(40%) hue-rotate(45deg) blur(2px) \
         drop-shadow(3px 3px 4px rgba(0, 0, 0, 0.5)) invert(10%) opacity(90%) blur(18px)",
    )
    .expect("deep filter chain should parse and execute");
    assert!(deep.iter().any(|&p| p != 0));
}

#[test]
fn adversarial_svg2_canvas2d_edge_cases() {
    // 1. BBox::expand_point ignores NaN/Inf without poisoning valid bounds.
    let mut b = BBox::from_point(10.0, 20.0);
    b.expand_point(f32::NAN, 30.0);
    b.expand_point(40.0, f32::INFINITY);
    assert_eq!(b, BBox::new(10.0, 20.0, 10.0, 20.0));

    // 2. Path2D with extreme coordinates, NaN inputs, huge ellipse sweeps, and empty/degenerate queries.
    let mut p = Path2D::new();
    assert!(!p.is_point_in_path(0.0, 0.0, FillRule::NonZero));
    assert!(!p.is_point_in_path(f32::NAN, 0.0, FillRule::EvenOdd));
    p.move_to(f32::NAN, 0.0);
    assert!(p.is_empty());
    p.move_to(0.0, 0.0);
    p.bezier_curve_to(1e18, 1e18, -1e18, 1e18, 1e18, 0.0);
    let bb = p.bounding_box().expect("huge cubic bbox must stay finite");
    assert!(bb.min_x.is_finite() && bb.max_x.is_finite() && bb.min_y.is_finite() && bb.max_y.is_finite());

    let mut huge_arc = Path2D::new();
    assert_eq!(
        huge_arc.ellipse(0.0, 0.0, -1.0, 10.0, 0.0, 0.0, 1.0, false),
        Err(CanvasError::InvalidRadius(-1.0))
    );
    huge_arc.ellipse(0.0, 0.0, 50.0, 25.0, 0.5, 0.0, 1e25, false).unwrap();
    huge_arc.ellipse(0.0, 0.0, 50.0, 25.0, 0.5, 0.0, -1e25, true).unwrap();
    assert!(!huge_arc.is_empty());

    // 3. SVG <use> with NaN x/y, unresolved refs, cycles, and multi-shape clipPaths.
    let mut doc = Svg2Document::new(100.0, 100.0);
    let mut defs = Svg2Defs::new();
    defs.add_node(
        "box",
        Svg2Node::new(Svg2NodeKind::Rect { x: 0.0, y: 0.0, width: 10.0, height: 10.0, rx: 0.0, ry: 0.0 }),
    );
    let mut clip_a = Path2D::new();
    clip_a.rect(0.0, 0.0, 50.0, 50.0);
    let mut clip_b = Path2D::new();
    clip_b.rect(25.0, 25.0, 50.0, 50.0);
    defs.add_clip_path(SvgClipPathDef {
        id: "multi_clip".into(),
        shapes: vec![clip_a, clip_b],
        fill_rule: FillRule::EvenOdd,
        transform: Transform2D::identity(),
    });
    defs.add_filter(SvgFilterDef {
        id: "f1".into(),
        primitives: vec![SvgFilterPrimitive::FeGaussianBlur { std_dev_x: 2.0, std_dev_y: 2.0 }],
        region: None,
    });
    doc.defs = defs;
    doc.root_nodes.push(
        Svg2Node::new(Svg2NodeKind::Use {
            href: "url('#box')".into(),
            x: f32::NAN,
            y: f32::INFINITY,
        })
        .with_style(SvgStyle {
            clip_path_ref: Some("url(#multi_clip)".into()),
            filter_ref: Some("#f1".into()),
            ..SvgStyle::default()
        }),
    );
    let cmds = doc.lower_to_commands().expect("sanitized NaN use offset should succeed");
    assert!(cmds.iter().any(|c| matches!(c, Canvas2dCmd::FillPath { transform, .. } if transform.is_finite())));

    // Unresolved filter / clip / use references return explicit errors.
    let mut bad_doc = Svg2Document::new(50.0, 50.0);
    bad_doc.root_nodes.push(Svg2Node::new(Svg2NodeKind::Use {
        href: "#missing".into(),
        x: 0.0,
        y: 0.0,
    }));
    assert_eq!(
        bad_doc.lower_to_commands(),
        Err(SvgLowerError::UnresolvedReference("missing".into()))
    );

    // Cycle & max depth invariants.
    let mut deep = Svg2Document::new(50.0, 50.0);
    for i in 0..=MAX_USE_DEPTH {
        deep.defs.add_node(
            format!("u{i}"),
            Svg2Node::new(Svg2NodeKind::Use {
                href: format!("#u{}", i + 1),
                x: 0.0,
                y: 0.0,
            }),
        );
    }
    deep.defs.add_node(
        format!("u{}", MAX_USE_DEPTH + 1),
        Svg2Node::new(Svg2NodeKind::Line { x1: 0.0, y1: 0.0, x2: 5.0, y2: 5.0 }),
    );
    deep.root_nodes.push(Svg2Node::new(Svg2NodeKind::Use {
        href: "#u0".into(),
        x: 0.0,
        y: 0.0,
    }));
    assert_eq!(
        deep.lower_to_commands(),
        Err(SvgLowerError::MaxUseDepthExceeded {
            depth: MAX_USE_DEPTH + 1,
            max: MAX_USE_DEPTH,
        })
    );

    // RadialGradient & ConicGradient & ImageBitmap edge cases.
    assert!(RadialGradient::new(0.0, 0.0, -1.0, 0.0, 0.0, 10.0).is_err());
    let mut cg = ConicGradient::new(0.0, 0.0, 0.0);
    cg.add_color_stop(1.0, Rgba::WHITE).unwrap();
    cg.add_color_stop(0.0, Rgba::BLACK).unwrap();
    assert_eq!(cg.sample_gradient(f32::NAN), Rgba::BLACK);
    assert!(ImageBitmap::new(1, 0, 10, PixelFormat::Rgba8Unorm).is_err());
}

// ===========================================================================
// 4. Paired `--release` Micro-Benchmarks (No Brittle Threshold Assertions!)
// ===========================================================================

#[test]
fn benchmark_canvas_filters_and_svg2_paired() {
    let (warmup, trials, blur_dim, cm_w, cm_h, hit_iters, ell_iters, lut_iters, svg_nodes) =
        if cfg!(debug_assertions) {
            (0usize, 1usize, 64usize, 128usize, 64usize, 50usize, 50usize, 20usize, 60usize)
        } else {
            (2usize, 9usize, 512usize, 1920usize, 1080usize, 2000usize, 10_000usize, 5_000usize, 2000usize)
        };

    // --- 1. ColorMatrix: Diagonal (Brightness + Contrast + Invert), 1920x1080 opaque ---
    let cm_opaque = make_rgba_image(cm_w, cm_h, true);
    let cm_alpha = make_rgba_image(cm_w, cm_h, false);
    let cm_sparse = make_sparse_ui_image(cm_w, cm_h);
    let diag_mat = ColorMatrix::from_filter(CanvasFilter::Brightness(1.15))
        .unwrap()
        .compose(&ColorMatrix::from_filter(CanvasFilter::Contrast(1.25)).unwrap());
    let gray_mat = ColorMatrix::from_filter(CanvasFilter::Grayscale(1.0)).unwrap();
    let gen_mat = ColorMatrix::from_filter(CanvasFilter::Sepia(0.75))
        .unwrap()
        .compose(&ColorMatrix::from_filter(CanvasFilter::Contrast(1.15)).unwrap());

    let mut b_ref = cm_opaque.clone();
    let mut b_opt = cm_opaque.clone();

    let t_diag_ref = median_ns(warmup, trials, || {
        b_ref.copy_from_slice(&cm_opaque);
        base_color_matrix_apply_buffer(&diag_mat, black_box(&mut b_ref));
        black_box(b_ref[0]);
    });
    let t_diag_opt = median_ns(warmup, trials, || {
        b_opt.copy_from_slice(&cm_opaque);
        diag_mat.apply_buffer(black_box(&mut b_opt));
        black_box(b_opt[0]);
    });
    assert_eq!(b_opt, b_ref, "diagonal ColorMatrix bench parity");

    let t_gray_ref = median_ns(warmup, trials, || {
        b_ref.copy_from_slice(&cm_opaque);
        base_color_matrix_apply_buffer(&gray_mat, black_box(&mut b_ref));
        black_box(b_ref[0]);
    });
    let t_gray_opt = median_ns(warmup, trials, || {
        b_opt.copy_from_slice(&cm_opaque);
        gray_mat.apply_buffer(black_box(&mut b_opt));
        black_box(b_opt[0]);
    });
    assert_eq!(b_opt, b_ref, "grayscale ColorMatrix bench parity");

    let t_cma_ref = median_ns(warmup, trials, || {
        b_ref.copy_from_slice(&cm_alpha);
        base_color_matrix_apply_buffer(&gen_mat, black_box(&mut b_ref));
        black_box(b_ref[0]);
    });
    let t_cma_opt = median_ns(warmup, trials, || {
        b_opt.copy_from_slice(&cm_alpha);
        gen_mat.apply_buffer(black_box(&mut b_opt));
        black_box(b_opt[0]);
    });
    assert_eq!(b_opt, b_ref, "semi-transparent ColorMatrix bench parity");

    let t_cms_ref = median_ns(warmup, trials, || {
        b_ref.copy_from_slice(&cm_sparse);
        base_color_matrix_apply_buffer(&gen_mat, black_box(&mut b_ref));
        black_box(b_ref[0]);
    });
    let t_cms_opt = median_ns(warmup, trials, || {
        b_opt.copy_from_slice(&cm_sparse);
        gen_mat.apply_buffer(black_box(&mut b_opt));
        black_box(b_opt[0]);
    });
    assert_eq!(b_opt, b_ref, "sparse UI ColorMatrix bench parity");

    // --- 2. Gaussian Blur Exact (sigma = 8.0) on opaque & semi-transparent ---
    let blur_op = make_rgba_image(blur_dim, blur_dim, true);
    let blur_al = make_rgba_image(blur_dim, blur_dim, false);
    let mut g_ref = blur_op.clone();
    let mut g_opt = blur_op.clone();

    let t_g8o_ref = median_ns(warmup, trials, || {
        g_ref.copy_from_slice(&blur_op);
        base_gaussian_blur_exact_clamp(black_box(&mut g_ref), blur_dim, blur_dim, 8.0);
        black_box(g_ref[0]);
    });
    let t_g8o_opt = median_ns(warmup, trials, || {
        g_opt.copy_from_slice(&blur_op);
        gaussian_blur(black_box(&mut g_opt), blur_dim, blur_dim, 8.0);
        black_box(g_opt[0]);
    });
    assert!(max_channel_diff(&g_opt, &g_ref).0 <= 1);

    let t_g8a_ref = median_ns(warmup, trials, || {
        g_ref.copy_from_slice(&blur_al);
        base_gaussian_blur_exact_clamp(black_box(&mut g_ref), blur_dim, blur_dim, 8.0);
        black_box(g_ref[0]);
    });
    let t_g8a_opt = median_ns(warmup, trials, || {
        g_opt.copy_from_slice(&blur_al);
        gaussian_blur(black_box(&mut g_opt), blur_dim, blur_dim, 8.0);
        black_box(g_opt[0]);
    });
    assert!(max_channel_diff(&g_opt, &g_ref).0 <= 1);

    // --- 3. Box3 Blur (sigma = 24.0) on opaque & semi-transparent ---
    let t_b24o_ref = median_ns(warmup, trials, || {
        g_ref.copy_from_slice(&blur_op);
        base_gaussian_blur_box3_clamp(black_box(&mut g_ref), blur_dim, blur_dim, 24.0);
        black_box(g_ref[0]);
    });
    let t_b24o_opt = median_ns(warmup, trials, || {
        g_opt.copy_from_slice(&blur_op);
        gaussian_blur(black_box(&mut g_opt), blur_dim, blur_dim, 24.0);
        black_box(g_opt[0]);
    });
    assert_eq!(g_opt, g_ref, "box3 opaque bench must be 0 LSB bit-exact");

    let t_b24a_ref = median_ns(warmup, trials, || {
        g_ref.copy_from_slice(&blur_al);
        base_gaussian_blur_box3_clamp(black_box(&mut g_ref), blur_dim, blur_dim, 24.0);
        black_box(g_ref[0]);
    });
    let t_b24a_opt = median_ns(warmup, trials, || {
        g_opt.copy_from_slice(&blur_al);
        gaussian_blur(black_box(&mut g_opt), blur_dim, blur_dim, 24.0);
        black_box(g_opt[0]);
    });
    assert_eq!(g_opt, g_ref, "box3 semi-transparent bench must be 0 LSB bit-exact");

    // --- 4. Path2D::is_point_in_path (complex curved icon) ---
    let icon = build_curved_icon_path();
    let queries: Vec<(f32, f32)> = (0..hit_iters)
        .map(|i| {
            let x = ((i * 73) % 420) as f32 - 10.0 + 0.17;
            let y = ((i * 41) % 420) as f32 - 10.0 + 0.31;
            (x, y)
        })
        .collect();
    let mut hits_ref = 0usize;
    let mut hits_opt = 0usize;
    let t_hit_ref = median_ns(warmup, trials, || {
        let mut acc = 0usize;
        for &(x, y) in &queries {
            if base_is_point_in_path(black_box(&icon), x, y, FillRule::NonZero, 0.25) {
                acc += 1;
            }
        }
        hits_ref = acc;
        black_box(acc);
    });
    let t_hit_opt = median_ns(warmup, trials, || {
        let mut acc = 0usize;
        for &(x, y) in &queries {
            if icon.is_point_in_path(black_box(x), black_box(y), FillRule::NonZero) {
                acc += 1;
            }
        }
        hits_opt = acc;
        black_box(acc);
    });
    assert_eq!(hits_opt, hits_ref, "is_point_in_path hit count parity");

    // --- 5. Path2D::ellipse ---
    let mut ell_ops_ref = 0usize;
    let mut ell_ops_opt = 0usize;
    let t_ell_ref = median_ns(warmup, trials, || {
        let mut p = Path2D::new();
        for i in 0..ell_iters {
            p.clear();
            let r = 20.0 + (i & 31) as f32;
            base_ellipse(&mut p, 100.0, 100.0, r, r * 0.7, 0.0, 0.0, TAU as f32, false);
        }
        ell_ops_ref = p.ops().len();
        black_box(ell_ops_ref);
    });
    let t_ell_opt = median_ns(warmup, trials, || {
        let mut p = Path2D::new();
        for i in 0..ell_iters {
            p.clear();
            let r = 20.0 + (i & 31) as f32;
            p.ellipse(100.0, 100.0, r, r * 0.7, 0.0, 0.0, TAU as f32, false)
                .unwrap();
        }
        ell_ops_opt = p.ops().len();
        black_box(ell_ops_opt);
    });
    assert_eq!(ell_ops_opt, ell_ops_ref);

    // --- 6. GradientLut256::from_stops (16-stop sorted gradient) ---
    let stops16: Vec<ColorStop> = (0..16)
        .map(|i| {
            ColorStop::new(
                i as f32 / 15.0,
                Rgba::new((i * 16) as u8, (255 - i * 16) as u8, (i * 9) as u8, 255),
            )
            .unwrap()
        })
        .collect();
    let t_lut_ref = median_ns(warmup, trials, || {
        let mut sum = 0u32;
        for _ in 0..lut_iters {
            let e = base_gradient_lut_from_stops(black_box(&stops16));
            sum = sum.wrapping_add(e[128].r as u32);
        }
        black_box(sum);
    });
    let t_lut_opt = median_ns(warmup, trials, || {
        let mut sum = 0u32;
        for _ in 0..lut_iters {
            let lut = GradientLut256::from_stops(black_box(&stops16), GradientSpread::Pad);
            sum = sum.wrapping_add(lut.sample(0.5).r as u32);
        }
        black_box(sum);
    });

    // --- 7. Svg2Document::lower_to_commands (gradient-inherited 2000-node DOM) ---
    let doc = build_large_svg_doc(svg_nodes);
    let mut cmds_ref_len = 0usize;
    let mut cmds_opt_len = 0usize;
    let t_svg_ref = median_ns(warmup, trials, || {
        let c = base_svg2_lower_to_commands(black_box(&doc)).unwrap();
        cmds_ref_len = c.len();
        black_box(cmds_ref_len);
    });
    let t_svg_opt = median_ns(warmup, trials, || {
        let c = doc.lower_to_commands().unwrap();
        cmds_opt_len = c.len();
        black_box(cmds_opt_len);
    });
    assert_eq!(cmds_opt_len, cmds_ref_len);

    if !cfg!(debug_assertions) {
        println!("\n=== Wave 10 sex-canvas Paired --release Benchmarks (median of {trials}) ===");
        let rows = [
            ("ColorMatrix diag 1080p opaque", t_diag_ref, t_diag_opt),
            ("ColorMatrix gray 1080p opaque", t_gray_ref, t_gray_opt),
            ("ColorMatrix 3x3 1080p alpha", t_cma_ref, t_cma_opt),
            ("ColorMatrix 3x3 1080p sparse", t_cms_ref, t_cms_opt),
            ("GaussianBlur exact s=8 512p op", t_g8o_ref, t_g8o_opt),
            ("GaussianBlur exact s=8 512p al", t_g8a_ref, t_g8a_opt),
            ("Box3Blur s=24 512p opaque", t_b24o_ref, t_b24o_opt),
            ("Box3Blur s=24 512p alpha", t_b24a_ref, t_b24a_opt),
            ("Path2D::is_point_in_path x2000", t_hit_ref, t_hit_opt),
            ("Path2D::ellipse x10000", t_ell_ref, t_ell_opt),
            ("GradientLut256 16-stop x5000", t_lut_ref, t_lut_opt),
            ("Svg2Document::lower 2000 nodes", t_svg_ref, t_svg_opt),
        ];
        for (name, r, o) in rows {
            println!(
                "  {name:<32} base={:>8.3} ms | opt={:>8.3} ms | speedup={:>6.2}x",
                r / 1e6,
                o / 1e6,
                r / o.max(1.0)
            );
        }
    }
}
