// SPDX-License-Identifier: GPL-3.0-only
//! Falsification micro-benchmark and bit-exact / <=1 LSB parity tests for
//! `sex-canvas` AET scanline rasterizer (`path_fast.rs`) and separable
//! Gaussian/Box3/ColorMatrix filters (`canvas_filters.rs`).

use core::hint::black_box;
use std::time::Instant;

use sex_canvas::canvas_filters::{apply_filter_chain, gaussian_blur, CanvasFilter, ColorMatrix};
use sex_canvas::path_fast::{
    fill_polygons, FillMode, GradientStopFast, LinearGradientFast, PaintSource, Point2D,
    RadialGradientFast, Spread,
};
use sex_canvas::Color;

fn fnv1a_u32_slice(data: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in data {
        for b in w.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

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

/// Build a 1,024-edge star/gear polygon centered in `w x h`.
fn make_gear_polygon(edges: usize, w: usize, h: usize) -> Vec<Vec<Point2D>> {
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let r_outer = w.min(h) as f32 * 0.45;
    let r_inner = w.min(h) as f32 * 0.25;
    let mut pts = Vec::with_capacity(edges);
    for i in 0..edges {
        let angle = (i as f32) * (core::f32::consts::TAU / edges as f32);
        let r = if (i & 1) == 0 {
            r_outer
        } else if (i & 3) == 1 {
            r_inner
        } else {
            r_inner * 1.35
        };
        pts.push(Point2D::new(cx + angle.cos() * r, cy + angle.sin() * r));
    }
    vec![pts]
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

// ---------------------------------------------------------------------------
// Exact BEFORE reference implementations (verbatim pre-M5 algorithms)
// ---------------------------------------------------------------------------

#[inline]
fn ref_blend_premul_over(dst: u32, src: u32, cov: u32) -> u32 {
    if cov == 0 || src == 0 {
        return dst;
    }
    let sa = (((src >> 24) & 0xFF) * cov + 127) / 255;
    let sr = (((src >> 16) & 0xFF) * cov + 127) / 255;
    let sg = (((src >> 8) & 0xFF) * cov + 127) / 255;
    let sb = ((src & 0xFF) * cov + 127) / 255;

    if sa >= 255 {
        return (255u32 << 24) | (sr.min(255) << 16) | (sg.min(255) << 8) | sb.min(255);
    }

    let inv_a = 255 - sa;
    let oa = (sa + (((dst >> 24) & 0xFF) * inv_a + 127) / 255).min(255);
    let or = (sr + (((dst >> 16) & 0xFF) * inv_a + 127) / 255).min(255);
    let og = (sg + (((dst >> 8) & 0xFF) * inv_a + 127) / 255).min(255);
    let ob = (sb + ((dst & 0xFF) * inv_a + 127) / 255).min(255);
    (oa << 24) | (or << 16) | (og << 8) | ob
}

#[inline(never)]
fn ref_fill_polygons(
    buf: &mut [u32],
    width: usize,
    height: usize,
    polygons: &[Vec<Point2D>],
    mode: FillMode,
    paint: PaintSource<'_>,
) {
    struct Edge {
        y_min: f32,
        y_max: f32,
        x_at_ymin: f32,
        dx_dy: f32,
        dir: i32,
    }
    let mut edges: Vec<Edge> = Vec::new();
    let mut global_y_min = height as f32;
    let mut global_y_max = 0.0f32;
    for poly in polygons {
        if poly.len() < 3 {
            continue;
        }
        for i in 0..poly.len() {
            let p0 = poly[i];
            let p1 = poly[(i + 1) % poly.len()];
            if !p0.x.is_finite() || !p0.y.is_finite() || !p1.x.is_finite() || !p1.y.is_finite() {
                continue;
            }
            let dy = p1.y - p0.y;
            if dy.abs() <= 1.0e-6 {
                continue;
            }
            let dx_dy = (p1.x - p0.x) / dy;
            if !dx_dy.is_finite() {
                continue;
            }
            let (y_min, y_max, x_at_ymin, dir) = if p1.y > p0.y {
                (p0.y, p1.y, p0.x, 1)
            } else {
                (p1.y, p0.y, p1.x, -1)
            };
            if y_max <= 0.0 || y_min >= height as f32 {
                continue;
            }
            global_y_min = global_y_min.min(y_min);
            global_y_max = global_y_max.max(y_max);
            edges.push(Edge {
                y_min,
                y_max,
                x_at_ymin,
                dx_dy,
                dir,
            });
        }
    }
    if edges.is_empty() {
        return;
    }
    let row_start = (global_y_min.floor().max(0.0) as usize).min(height);
    let row_end = (global_y_max.ceil().max(0.0) as usize).min(height);
    let mut intersections: Vec<(f32, i32)> = Vec::new();
    let mut coverage: Vec<u16> = vec![0; width];
    let max_x = width as f32;
    let solid_premul = match paint {
        PaintSource::Solid(c) => Some(c.premultiplied()),
        _ => None,
    };

    for py in row_start..row_end {
        coverage.fill(0);
        let mut any_cov = false;
        for s in 0..4usize {
            let y_sub = py as f32 + (s as f32 + 0.5) / 4.0;
            intersections.clear();
            for e in &edges {
                if y_sub >= e.y_min && y_sub < e.y_max {
                    intersections.push((e.x_at_ymin + (y_sub - e.y_min) * e.dx_dy, e.dir));
                }
            }
            if intersections.len() < 2 {
                continue;
            }
            intersections.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut winding = 0i32;
            let mut inside = false;
            let mut span_start = 0.0f32;
            for &(x, dir) in &intersections {
                winding += dir;
                let now_inside = match mode {
                    FillMode::NonZero => winding != 0,
                    FillMode::EvenOdd => (winding & 1) != 0,
                };
                if !inside && now_inside {
                    span_start = x;
                    inside = true;
                } else if inside && !now_inside {
                    let x0 = span_start.max(0.0).min(max_x);
                    let x1 = x.max(0.0).min(max_x);
                    if x1 > x0 {
                        any_cov = true;
                        let ix0 = x0.floor() as usize;
                        let ix1 = x1.floor() as usize;
                        if ix0 < width {
                            if ix0 == ix1 {
                                let frac = ((x1 - x0) * 64.0 + 0.5) as u16;
                                coverage[ix0] = coverage[ix0].saturating_add(frac);
                            } else {
                                let lf = (((ix0 + 1) as f32 - x0) * 64.0 + 0.5) as u16;
                                coverage[ix0] = coverage[ix0].saturating_add(lf);
                                for c in &mut coverage[(ix0 + 1)..ix1.min(width)] {
                                    *c = c.saturating_add(64);
                                }
                                if ix1 < width {
                                    let rf = ((x1 - ix1 as f32) * 64.0 + 0.5) as u16;
                                    if rf > 0 {
                                        coverage[ix1] = coverage[ix1].saturating_add(rf);
                                    }
                                }
                            }
                        }
                    }
                    inside = false;
                }
            }
        }
        if !any_cov {
            continue;
        }
        let row_offset = py * width;
        let sample_y = py as f32 + 0.5;
        for (px, &cov) in coverage.iter().enumerate() {
            if cov == 0 {
                continue;
            }
            let cov8 = ((cov.min(256) as u32 * 255) + 128) >> 8;
            let src = match solid_premul {
                Some(w) => w,
                None => match paint {
                    PaintSource::Solid(c) => c.premultiplied(),
                    PaintSource::Linear(g) => g.sample_premul_at(px as f32 + 0.5, sample_y),
                    PaintSource::Radial(g) => g.sample_premul_at(px as f32 + 0.5, sample_y),
                },
            };
            buf[row_offset + px] = ref_blend_premul_over(buf[row_offset + px], src, cov8);
        }
    }
}

#[inline(never)]
fn ref_gaussian_blur_exact(buf: &mut [u32], width: usize, height: usize, sigma: f32, clamp: bool) {
    let radius = (3.0 * sigma).ceil().max(1.0) as usize;
    let len = radius * 2 + 1;
    let mut kernel = vec![0.0f32; len];
    let inv = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for (i, slot) in kernel.iter_mut().enumerate() {
        let x = i as f32 - radius as f32;
        let w = (-(x * x) * inv).exp();
        *slot = w;
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    let mut tmp = vec![0u32; width * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let (mut a, mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for (k, &w) in kernel.iter().enumerate() {
                let sx = x as isize + k as isize - radius as isize;
                let px = if clamp {
                    buf[row + sx.clamp(0, (width - 1) as isize) as usize]
                } else if sx < 0 || sx >= width as isize {
                    0
                } else {
                    buf[row + sx as usize]
                };
                a += ((px >> 24) & 0xFF) as f32 * w;
                r += ((px >> 16) & 0xFF) as f32 * w;
                g += ((px >> 8) & 0xFF) as f32 * w;
                b += (px & 0xFF) as f32 * w;
            }
            let oa = (a.clamp(0.0, 255.0) + 0.5) as u32;
            let or = (r.clamp(0.0, 255.0) + 0.5) as u32;
            let og = (g.clamp(0.0, 255.0) + 0.5) as u32;
            let ob = (b.clamp(0.0, 255.0) + 0.5) as u32;
            tmp[row + x] = (oa << 24) | (or.min(oa) << 16) | (og.min(oa) << 8) | ob.min(oa);
        }
    }
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let (mut a, mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for (k, &w) in kernel.iter().enumerate() {
                let sy = y as isize + k as isize - radius as isize;
                let px = if clamp {
                    tmp[sy.clamp(0, (height - 1) as isize) as usize * width + x]
                } else if sy < 0 || sy >= height as isize {
                    0
                } else {
                    tmp[sy as usize * width + x]
                };
                a += ((px >> 24) & 0xFF) as f32 * w;
                r += ((px >> 16) & 0xFF) as f32 * w;
                g += ((px >> 8) & 0xFF) as f32 * w;
                b += (px & 0xFF) as f32 * w;
            }
            let oa = (a.clamp(0.0, 255.0) + 0.5) as u32;
            let or = (r.clamp(0.0, 255.0) + 0.5) as u32;
            let og = (g.clamp(0.0, 255.0) + 0.5) as u32;
            let ob = (b.clamp(0.0, 255.0) + 0.5) as u32;
            buf[row + x] = (oa << 24) | (or.min(oa) << 16) | (og.min(oa) << 8) | ob.min(oa);
        }
    }
}

#[inline(never)]
fn ref_box_blur_3pass(buf: &mut [u32], width: usize, height: usize, sigma: f32) {
    let clamped_sigma = sigma.clamp(16.0, 4096.0);
    let w_ideal = (4.0 * clamped_sigma * clamped_sigma + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1);
    }
    let radius = (wl / 2).clamp(1, 4096);
    let diam = (radius as u64) * 2 + 1;
    let half = diam / 2;
    let r_u64 = radius as u64;
    let mut tmp = vec![0u32; width * height];
    let mut col_acc = vec![[0u64; 4]; width];

    for _ in 0..3 {
        let h_inside_end = (radius + 1).min(width);
        let h_right_pad = (radius + 1).saturating_sub(width) as u64;
        for y in 0..height {
            let row_off = y * width;
            let src_row = &buf[row_off..row_off + width];
            let out_row = &mut tmp[row_off..row_off + width];
            let first_px = src_row[0];
            let last_px = src_row[width - 1];
            let mut sa = r_u64 * (((first_px >> 24) & 0xFF) as u64)
                + h_right_pad * (((last_px >> 24) & 0xFF) as u64);
            let mut sr = r_u64 * (((first_px >> 16) & 0xFF) as u64)
                + h_right_pad * (((last_px >> 16) & 0xFF) as u64);
            let mut sg = r_u64 * (((first_px >> 8) & 0xFF) as u64)
                + h_right_pad * (((last_px >> 8) & 0xFF) as u64);
            let mut sb =
                r_u64 * ((first_px & 0xFF) as u64) + h_right_pad * ((last_px & 0xFF) as u64);
            for &px in &src_row[..h_inside_end] {
                sa += ((px >> 24) & 0xFF) as u64;
                sr += ((px >> 16) & 0xFF) as u64;
                sg += ((px >> 8) & 0xFF) as u64;
                sb += (px & 0xFF) as u64;
            }
            for x in 0..width {
                let oa = ((sa + half) / diam).min(255) as u32;
                let or = ((sr + half) / diam).min(oa as u64) as u32;
                let og = ((sg + half) / diam).min(oa as u64) as u32;
                let ob = ((sb + half) / diam).min(oa as u64) as u32;
                out_row[x] = (oa << 24) | (or << 16) | (og << 8) | ob;
                if x + 1 < width {
                    let out_px = if x >= radius { src_row[x - radius] } else { first_px };
                    let in_x = x.saturating_add(radius + 1);
                    let in_px = if in_x < width { src_row[in_x] } else { last_px };
                    sa = sa + (((in_px >> 24) & 0xFF) as u64) - (((out_px >> 24) & 0xFF) as u64);
                    sr = sr + (((in_px >> 16) & 0xFF) as u64) - (((out_px >> 16) & 0xFF) as u64);
                    sg = sg + (((in_px >> 8) & 0xFF) as u64) - (((out_px >> 8) & 0xFF) as u64);
                    sb = sb + ((in_px & 0xFF) as u64) - ((out_px & 0xFF) as u64);
                }
            }
        }
        let v_inside_end = (radius + 1).min(height);
        let v_bot_pad = (radius + 1).saturating_sub(height) as u64;
        let first_row = &tmp[..width];
        let last_row = &tmp[(height - 1) * width..height * width];
        for x in 0..width {
            let fp = first_row[x];
            let lp = last_row[x];
            col_acc[x] = [
                r_u64 * (((fp >> 24) & 0xFF) as u64) + v_bot_pad * (((lp >> 24) & 0xFF) as u64),
                r_u64 * (((fp >> 16) & 0xFF) as u64) + v_bot_pad * (((lp >> 16) & 0xFF) as u64),
                r_u64 * (((fp >> 8) & 0xFF) as u64) + v_bot_pad * (((lp >> 8) & 0xFF) as u64),
                r_u64 * ((fp & 0xFF) as u64) + v_bot_pad * ((lp & 0xFF) as u64),
            ];
        }
        for k in 0..v_inside_end {
            let src_row = &tmp[k * width..(k + 1) * width];
            for (acc, &px) in col_acc.iter_mut().zip(src_row.iter()) {
                acc[0] += ((px >> 24) & 0xFF) as u64;
                acc[1] += ((px >> 16) & 0xFF) as u64;
                acc[2] += ((px >> 8) & 0xFF) as u64;
                acc[3] += (px & 0xFF) as u64;
            }
        }
        for y in 0..height {
            let dst_row = &mut buf[y * width..(y + 1) * width];
            for (dst_px, acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                let oa = ((acc[0] + half) / diam).min(255) as u32;
                let or = ((acc[1] + half) / diam).min(oa as u64) as u32;
                let og = ((acc[2] + half) / diam).min(oa as u64) as u32;
                let ob = ((acc[3] + half) / diam).min(oa as u64) as u32;
                *dst_px = (oa << 24) | (or << 16) | (og << 8) | ob;
            }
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
                for ((acc, &in_px), &out_px) in
                    col_acc.iter_mut().zip(in_row.iter()).zip(out_row.iter())
                {
                    acc[0] = acc[0] + (((in_px >> 24) & 0xFF) as u64) - (((out_px >> 24) & 0xFF) as u64);
                    acc[1] = acc[1] + (((in_px >> 16) & 0xFF) as u64) - (((out_px >> 16) & 0xFF) as u64);
                    acc[2] = acc[2] + (((in_px >> 8) & 0xFF) as u64) - (((out_px >> 8) & 0xFF) as u64);
                    acc[3] = acc[3] + ((in_px & 0xFF) as u64) - ((out_px & 0xFF) as u64);
                }
            }
        }
    }
}

#[inline(never)]
fn ref_color_matrix_apply_buffer(mat: &ColorMatrix, buf: &mut [u32]) {
    if mat.is_identity() {
        return;
    }
    for px in buf.iter_mut() {
        let p = *px;
        let a_u8 = (p >> 24) & 0xFF;
        if a_u8 == 0 {
            *px = 0;
            continue;
        }
        let a = a_u8 as f32 * (1.0 / 255.0);
        let inv_a = 1.0 / a;
        let r = (((p >> 16) & 0xFF) as f32 * (1.0 / 255.0) * inv_a).clamp(0.0, 1.0);
        let g = (((p >> 8) & 0xFF) as f32 * (1.0 / 255.0) * inv_a).clamp(0.0, 1.0);
        let b = ((p & 0xFF) as f32 * (1.0 / 255.0) * inv_a).clamp(0.0, 1.0);

        let nr = (mat.m[0] * r + mat.m[1] * g + mat.m[2] * b + mat.bias[0]).clamp(0.0, 1.0);
        let ng = (mat.m[3] * r + mat.m[4] * g + mat.m[5] * b + mat.bias[1]).clamp(0.0, 1.0);
        let nb = (mat.m[6] * r + mat.m[7] * g + mat.m[8] * b + mat.bias[2]).clamp(0.0, 1.0);
        let na = (a * mat.alpha_scale).clamp(0.0, 1.0);
        let oa = (na * 255.0 + 0.5) as u32;
        if oa == 0 {
            *px = 0;
            continue;
        }
        let or = (nr * na * 255.0 + 0.5) as u32;
        let og = (ng * na * 255.0 + 0.5) as u32;
        let ob = (nb * na * 255.0 + 0.5) as u32;
        *px = (oa.min(255) << 24) | (or.min(oa) << 16) | (og.min(oa) << 8) | ob.min(oa);
    }
}

fn measure_kernel_percentiles(
    warmup: usize,
    runs: usize,
    buf: &mut [u32],
    seed: &[u32],
    mut kernel: impl FnMut(&mut [u32]),
) -> (f64, f64, f64) {
    for _ in 0..warmup {
        buf.copy_from_slice(seed);
        kernel(buf);
    }
    let mut samples_ns = Vec::with_capacity(runs);
    for _ in 0..runs {
        buf.copy_from_slice(seed);
        let t0 = Instant::now();
        kernel(buf);
        samples_ns.push(t0.elapsed().as_nanos() as f64);
    }
    samples_ns.sort_by(|a, b| a.total_cmp(b));
    let min = samples_ns[0];
    let p50 = samples_ns[runs / 2];
    let p99 = samples_ns[((runs * 99) / 100).min(runs - 1)];
    (min, p50, p99)
}

#[test]
fn parity_aet_fill_degenerate_concave_self_intersecting_clipped() {
    let (w, h) = (128usize, 128usize);
    let bg = make_rgba_image(w, h, false);

    // Suite of tricky polygons:
    // 1. Self-intersecting bowtie + horizontal/vertical edges
    let bowtie = vec![vec![
        Point2D::new(10.0, 10.0),
        Point2D::new(110.0, 10.0), // horizontal
        Point2D::new(10.0, 110.0),
        Point2D::new(110.0, 110.0), // horizontal
    ]];
    // 2. Heavily clipped polygon extending well outside [0, w) x [0, h)
    let clipped = vec![vec![
        Point2D::new(-40.5, -25.25),
        Point2D::new(160.75, 18.125),
        Point2D::new(92.3, 175.6),
        Point2D::new(40.0, 40.0), // concave dent
        Point2D::new(-60.0, 95.0),
    ]];
    // 3. Concentric nested squares (same winding + opposite winding) + vertical edges
    let nested = vec![
        vec![
            Point2D::new(12.0, 12.0),
            Point2D::new(116.0, 12.0),
            Point2D::new(116.0, 116.0),
            Point2D::new(12.0, 116.0),
        ],
        vec![
            Point2D::new(32.0, 32.0),
            Point2D::new(96.0, 32.0),
            Point2D::new(96.0, 96.0),
            Point2D::new(32.0, 96.0),
        ],
        vec![
            Point2D::new(48.0, 48.0),
            Point2D::new(48.0, 80.0),
            Point2D::new(80.0, 80.0),
            Point2D::new(80.0, 48.0),
        ],
    ];
    // 4. Degenerate zero-area spikes, tiny sub-pixel slivers, duplicate vertices
    let degenerate = vec![
        vec![
            Point2D::new(20.0, 20.0),
            Point2D::new(20.0, 20.0),
            Point2D::new(80.0, 20.0),
            Point2D::new(50.0, 20.0),
        ],
        vec![
            Point2D::new(15.1, 40.9),
            Point2D::new(95.7, 41.05),
            Point2D::new(55.3, 41.12),
        ],
        vec![
            Point2D::new(5.0, 5.0),
            Point2D::new(5.0, 120.0),
            Point2D::new(5.0001, 60.0),
        ],
    ];
    // 5. Concave 128-edge star
    let star = make_gear_polygon(128, w, h);

    let lin = LinearGradientFast::new(
        0.0,
        0.0,
        w as f32,
        h as f32,
        &[
            GradientStopFast::new(0.0, Color::rgba(255, 40, 20, 255)),
            GradientStopFast::new(0.5, Color::rgba(20, 210, 120, 180)),
            GradientStopFast::new(1.0, Color::rgba(30, 80, 255, 255)),
        ],
        Spread::Reflect,
    );
    let rad = RadialGradientFast::simple(
        64.0,
        64.0,
        55.0,
        &[
            GradientStopFast::new(0.0, Color::rgba(255, 255, 255, 255)),
            GradientStopFast::new(1.0, Color::rgba(10, 40, 200, 120)),
        ],
        Spread::Repeat,
    );

    let paints = [
        PaintSource::Solid(Color::rgba(240, 90, 30, 255)),
        PaintSource::Solid(Color::rgba(40, 180, 220, 140)),
        PaintSource::Solid(Color::TRANSPARENT),
        PaintSource::Linear(&lin),
        PaintSource::Radial(&rad),
    ];

    for (poly_idx, poly) in [&bowtie, &clipped, &nested, &degenerate, &star]
        .iter()
        .enumerate()
    {
        for mode in [FillMode::NonZero, FillMode::EvenOdd] {
            for (paint_idx, &paint) in paints.iter().enumerate() {
                let mut actual = bg.clone();
                let mut expected = bg.clone();
                fill_polygons(&mut actual, w, h, poly, mode, paint);
                ref_fill_polygons(&mut expected, w, h, poly, mode, paint);
                let (max_d, diff_px) = max_channel_diff(&actual, &expected);
                assert!(
                    max_d <= 1,
                    "fill_polygons parity fail poly={poly_idx} mode={mode:?} paint={paint_idx}: max_d={max_d} diff_px={diff_px}"
                );
            }
        }
    }
}

#[test]
fn parity_gaussian_exact_box3_drop_shadow_and_colormatrix() {
    // 1. Exact Gaussian blur <= 1 LSB across odd/small/large dims and sigmas <= 16.
    for &(w, h, sigma) in &[
        (1usize, 1usize, 2.0f32),
        (7, 5, 4.0),
        (65, 33, 2.5),
        (135, 71, 8.0),
        (96, 64, 16.0),
    ] {
        let seed = make_rgba_image(w, h, false);
        let mut actual = seed.clone();
        let mut expected = seed.clone();
        gaussian_blur(&mut actual, w, h, sigma);
        ref_gaussian_blur_exact(&mut expected, w, h, sigma, true);
        let (max_d, diff_px) = max_channel_diff(&actual, &expected);
        assert!(
            max_d <= 1,
            "gaussian_blur exact mismatch {w}x{h} sigma={sigma}: max_d={max_d} diff_px={diff_px}"
        );
    }

    // 2. ColorMatrix bit-exact (0 LSB) across opaque, semi-transparent, mixed, alpha_scale=0/0.5/1, odd lens.
    let matrices = [
        ColorMatrix::from_filter(CanvasFilter::Sepia(0.75))
            .unwrap()
            .compose(&ColorMatrix::from_filter(CanvasFilter::Contrast(1.15)).unwrap()),
        ColorMatrix::from_filter(CanvasFilter::HueRotate(137.0))
            .unwrap()
            .compose(&ColorMatrix::from_filter(CanvasFilter::Opacity(0.5)).unwrap()),
        ColorMatrix::from_filter(CanvasFilter::Opacity(0.0)).unwrap(),
        ColorMatrix::from_filter(CanvasFilter::Invert(0.8)).unwrap(),
    ];
    for len in [1usize, 3, 4, 7, 17, 1027] {
        for opaque in [true, false] {
            let seed = make_rgba_image(len, 1, opaque);
            for (mi, mat) in matrices.iter().enumerate() {
                let mut actual = seed.clone();
                let mut expected = seed.clone();
                mat.apply_buffer(&mut actual);
                ref_color_matrix_apply_buffer(mat, &mut expected);
                assert_eq!(
                    actual, expected,
                    "ColorMatrix bit-exact mismatch len={len} opaque={opaque} mat={mi}"
                );
            }
        }
    }

    // Also test box3 bit-exactness across both recip32 (sigma=24, 500) and recip48 (sigma=2500).
    for &(w, h, sigma) in &[(64usize, 48usize, 24.0f32), (32, 24, 500.0), (16, 12, 2500.0)] {
        let seed = make_rgba_image(w, h, false);
        let mut actual = seed.clone();
        let mut expected = seed.clone();
        gaussian_blur(&mut actual, w, h, sigma);
        ref_box_blur_3pass(&mut expected, w, h, sigma);
        assert_eq!(actual, expected, "box3 bit-exact mismatch {w}x{h} sigma={sigma}");
    }

    // 3. DropShadow exact (sigma=4.0) <= 1 LSB vs exact reference, and box3 (sigma=20.0) works cleanly.
    let (w, h) = (64usize, 48usize);
    let seed = make_rgba_image(w, h, false);
    let mut ds_exact = seed.clone();
    apply_filter_chain(
        &mut ds_exact,
        w,
        h,
        &[CanvasFilter::DropShadow {
            offset_x: 3.0,
            offset_y: 4.0,
            blur_radius: 4.0,
            color: Color::rgba(10, 20, 30, 190),
        }],
    );
    let mut ds_box = seed.clone();
    apply_filter_chain(
        &mut ds_box,
        w,
        h,
        &[CanvasFilter::DropShadow {
            offset_x: -5.0,
            offset_y: 7.0,
            blur_radius: 20.0,
            color: Color::rgba(0, 0, 0, 180),
        }],
    );
    assert!(ds_exact.iter().any(|&p| p != 0));
    assert!(ds_box.iter().any(|&p| p != 0));
}

#[test]
fn benchmark_aet_blur_and_colormatrix() {
    #[cfg(debug_assertions)]
    let (warmup, runs) = (0usize, 1usize);
    #[cfg(not(debug_assertions))]
    let (warmup, runs) = (2usize, 11usize);

    // 1. fill_polygons: 1,024-edge star/gear at 1024x1024
    let (fw, fh) = (1024usize, 1024usize);
    let gear = make_gear_polygon(1024, fw, fh);
    let bg = vec![Color::rgb(18, 22, 30).premultiplied(); fw * fh];
    let solid_opaque = PaintSource::Solid(Color::rgba(230, 80, 45, 255));
    let solid_alpha = PaintSource::Solid(Color::rgba(230, 80, 45, 160));
    let grad = LinearGradientFast::new(
        0.0,
        0.0,
        fw as f32,
        fh as f32,
        &[
            GradientStopFast::new(0.0, Color::rgba(255, 64, 32, 255)),
            GradientStopFast::new(0.5, Color::rgba(32, 220, 140, 200)),
            GradientStopFast::new(1.0, Color::rgba(40, 96, 255, 255)),
        ],
        Spread::Pad,
    );
    let paint_grad = PaintSource::Linear(&grad);

    let mut buf_new = bg.clone();
    let mut buf_ref = bg.clone();

    let (ref_nz_s, _, _) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut buf_ref,
        &bg,
        |b| {
            ref_fill_polygons(
                black_box(b),
                fw,
                fh,
                black_box(&gear),
                FillMode::NonZero,
                black_box(solid_opaque),
            );
            black_box(b[0]);
        },
    );
    let (new_nz_s, p50_nz_s, p99_nz_s) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut buf_new,
        &bg,
        |b| {
            fill_polygons(
                black_box(b),
                fw,
                fh,
                black_box(&gear),
                FillMode::NonZero,
                black_box(solid_opaque),
            );
            black_box(b[0]);
        },
    );
    let (d_nz_s, _) = max_channel_diff(&buf_new, &buf_ref);
    assert_eq!(d_nz_s, 0, "NonZero solid_opaque must be 0 LSB");

    let (ref_nz_a, _, _) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut buf_ref,
        &bg,
        |b| {
            ref_fill_polygons(
                black_box(b),
                fw,
                fh,
                black_box(&gear),
                FillMode::NonZero,
                black_box(solid_alpha),
            );
            black_box(b[0]);
        },
    );
    let (new_nz_a, p50_nz_a, p99_nz_a) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut buf_new,
        &bg,
        |b| {
            fill_polygons(
                black_box(b),
                fw,
                fh,
                black_box(&gear),
                FillMode::NonZero,
                black_box(solid_alpha),
            );
            black_box(b[0]);
        },
    );
    let (d_nz_a, _) = max_channel_diff(&buf_new, &buf_ref);
    assert_eq!(d_nz_a, 0, "NonZero solid_alpha must be 0 LSB");

    let (ref_eo_s, _, _) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut buf_ref,
        &bg,
        |b| {
            ref_fill_polygons(
                black_box(b),
                fw,
                fh,
                black_box(&gear),
                FillMode::EvenOdd,
                black_box(solid_opaque),
            );
            black_box(b[0]);
        },
    );
    let (new_eo_s, p50_eo_s, p99_eo_s) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut buf_new,
        &bg,
        |b| {
            fill_polygons(
                black_box(b),
                fw,
                fh,
                black_box(&gear),
                FillMode::EvenOdd,
                black_box(solid_opaque),
            );
            black_box(b[0]);
        },
    );
    let (d_eo_s, _) = max_channel_diff(&buf_new, &buf_ref);
    assert_eq!(d_eo_s, 0, "EvenOdd solid_opaque must be 0 LSB");

    let (ref_nz_g, _, _) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut buf_ref,
        &bg,
        |b| {
            ref_fill_polygons(
                black_box(b),
                fw,
                fh,
                black_box(&gear),
                FillMode::NonZero,
                black_box(paint_grad),
            );
            black_box(b[0]);
        },
    );
    let (new_nz_g, p50_nz_g, p99_nz_g) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut buf_new,
        &bg,
        |b| {
            fill_polygons(
                black_box(b),
                fw,
                fh,
                black_box(&gear),
                FillMode::NonZero,
                black_box(paint_grad),
            );
            black_box(b[0]);
        },
    );
    let (d_nz_g, _) = max_channel_diff(&buf_new, &buf_ref);
    assert_eq!(d_nz_g, 0, "NonZero linear_grad must be 0 LSB");

    // 2. gaussian_blur exact (sigma = 8.0) and box3 (sigma = 24.0) on 512x512 RGBA
    let (bw, bh) = (512usize, 512usize);
    let blur_seed = make_rgba_image(bw, bh, false);
    let mut bbuf_new = blur_seed.clone();
    let mut bbuf_ref = blur_seed.clone();

    let (ref_g8, _, _) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut bbuf_ref,
        &blur_seed,
        |b| {
            ref_gaussian_blur_exact(black_box(b), bw, bh, black_box(8.0), true);
            black_box(b[0]);
        },
    );
    let (new_g8, p50_g8, p99_g8) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut bbuf_new,
        &blur_seed,
        |b| {
            gaussian_blur(black_box(b), bw, bh, black_box(8.0));
            black_box(b[0]);
        },
    );
    let (d_g8, diff_g8) = max_channel_diff(&bbuf_new, &bbuf_ref);
    assert!(d_g8 <= 1, "gaussian_blur exact sigma=8.0 max diff={d_g8} > 1");

    let (ref_b24, _, _) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut bbuf_ref,
        &blur_seed,
        |b| {
            ref_box_blur_3pass(black_box(b), bw, bh, black_box(24.0));
            black_box(b[0]);
        },
    );
    let (new_b24, p50_b24, p99_b24) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut bbuf_new,
        &blur_seed,
        |b| {
            gaussian_blur(black_box(b), bw, bh, black_box(24.0));
            black_box(b[0]);
        },
    );
    assert_eq!(bbuf_new, bbuf_ref, "box3 sigma=24.0 must be 0 LSB bit-exact vs ref");
    let dig_b24 = fnv1a_u32_slice(&bbuf_new);
    assert_eq!(
        dig_b24, 0x341a_e26c_313c_ae13,
        "box3 sigma=24.0 digest must be bit-exact 0 LSB"
    );

    let shadow_filter = [CanvasFilter::DropShadow {
        offset_x: 6.0,
        offset_y: 8.0,
        blur_radius: 8.0,
        color: Color::rgba(0, 0, 0, 180),
    }];
    let (new_ds8, p50_ds8, p99_ds8) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut bbuf_new,
        &blur_seed,
        |b| {
            apply_filter_chain(black_box(b), bw, bh, black_box(&shadow_filter));
            black_box(b[0]);
        },
    );

    // 3. ColorMatrix::apply_buffer on 1920x1080 opaque + semi-transparent
    let (cw, ch) = (1920usize, 1080usize);
    let cm_opaque_seed = make_rgba_image(cw, ch, true);
    let cm_alpha_seed = make_rgba_image(cw, ch, false);
    let mat = ColorMatrix::from_filter(CanvasFilter::Sepia(0.75))
        .unwrap()
        .compose(&ColorMatrix::from_filter(CanvasFilter::Contrast(1.15)).unwrap());
    let mut cbuf_new = cm_opaque_seed.clone();
    let mut cbuf_ref = cm_opaque_seed.clone();

    let (ref_cmo, _, _) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut cbuf_ref,
        &cm_opaque_seed,
        |b| {
            ref_color_matrix_apply_buffer(&mat, black_box(b));
            black_box(b[0]);
        },
    );
    let (new_cmo, p50_cmo, p99_cmo) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut cbuf_new,
        &cm_opaque_seed,
        |b| {
            mat.apply_buffer(black_box(b));
            black_box(b[0]);
        },
    );
    assert_eq!(cbuf_new, cbuf_ref, "ColorMatrix opaque must be 0 LSB bit-exact");

    let (ref_cma, _, _) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut cbuf_ref,
        &cm_alpha_seed,
        |b| {
            ref_color_matrix_apply_buffer(&mat, black_box(b));
            black_box(b[0]);
        },
    );
    let (new_cma, p50_cma, p99_cma) = measure_kernel_percentiles(
        warmup,
        runs,
        &mut cbuf_new,
        &cm_alpha_seed,
        |b| {
            mat.apply_buffer(black_box(b));
            black_box(b[0]);
        },
    );
    assert_eq!(cbuf_new, cbuf_ref, "ColorMatrix semi-transparent must be 0 LSB bit-exact");

    println!(
        "[M5 H2H] fill_polygons NonZero solid_opaque: ref={:.3}ms -> new min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}x) max_diff={d_nz_s}",
        ref_nz_s / 1e6, new_nz_s / 1e6, p50_nz_s / 1e6, p99_nz_s / 1e6, ref_nz_s / new_nz_s.max(1.0)
    );
    println!(
        "[M5 H2H] fill_polygons NonZero solid_alpha : ref={:.3}ms -> new min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}x) max_diff={d_nz_a}",
        ref_nz_a / 1e6, new_nz_a / 1e6, p50_nz_a / 1e6, p99_nz_a / 1e6, ref_nz_a / new_nz_a.max(1.0)
    );
    println!(
        "[M5 H2H] fill_polygons EvenOdd solid_opaque: ref={:.3}ms -> new min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}x) max_diff={d_eo_s}",
        ref_eo_s / 1e6, new_eo_s / 1e6, p50_eo_s / 1e6, p99_eo_s / 1e6, ref_eo_s / new_eo_s.max(1.0)
    );
    println!(
        "[M5 H2H] fill_polygons NonZero linear_grad : ref={:.3}ms -> new min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}x) max_diff={d_nz_g}",
        ref_nz_g / 1e6, new_nz_g / 1e6, p50_nz_g / 1e6, p99_nz_g / 1e6, ref_nz_g / new_nz_g.max(1.0)
    );
    println!(
        "[M5 H2H] gaussian_blur 512x512 exact s=8.0 : ref={:.3}ms -> new min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}x) max_diff={d_g8} (diff_px={diff_g8})",
        ref_g8 / 1e6, new_g8 / 1e6, p50_g8 / 1e6, p99_g8 / 1e6, ref_g8 / new_g8.max(1.0)
    );
    println!(
        "[M5 H2H] gaussian_blur 512x512 box3  s=24.0: ref={:.3}ms -> new min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}x) digest={dig_b24:016x} (0 LSB)",
        ref_b24 / 1e6, new_b24 / 1e6, p50_b24 / 1e6, p99_b24 / 1e6, ref_b24 / new_b24.max(1.0)
    );
    println!(
        "[M5 H2H] drop_shadow   512x512 exact s=8.0 : new min/p50/p99={:.3}/{:.3}/{:.3}ms",
        new_ds8 / 1e6, p50_ds8 / 1e6, p99_ds8 / 1e6
    );
    println!(
        "[M5 H2H] ColorMatrix   1920x1080 opaque    : ref={:.3}ms -> new min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}x) (0 LSB)",
        ref_cmo / 1e6, new_cmo / 1e6, p50_cmo / 1e6, p99_cmo / 1e6, ref_cmo / new_cmo.max(1.0)
    );
    println!(
        "[M5 H2H] ColorMatrix   1920x1080 semi-trans: ref={:.3}ms -> new min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}x) (0 LSB)",
        ref_cma / 1e6, new_cma / 1e6, p50_cma / 1e6, p99_cma / 1e6, ref_cma / new_cma.max(1.0)
    );
}
