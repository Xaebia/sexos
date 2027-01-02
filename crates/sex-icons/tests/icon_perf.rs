// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests and `--release` micro-benchmarks for `sex-icons` rasterization
//! and blending against the unmodified `origin/master` reference algorithms.

use core::hint::black_box;
use sex_font::raster::{Raster, FX};
use sex_icons::*;
use std::time::Instant;

// ---- Unmodified reference oracle (from origin/master) ----------------------

fn luminance_ref(c: u32) -> f32 {
    let lin = |v: u32| {
        let v = (v & 0xFF) as f32 / 255.0;
        if v <= 0.03928 {
            v / 12.92
        } else {
            libm::powf((v + 0.055) / 1.055, 2.4)
        }
    };
    0.2126 * lin(c >> 16) + 0.7152 * lin(c >> 8) + 0.0722 * lin(c)
}

fn lerp_ref(a: u32, b: u32, t: u32) -> u32 {
    let ch = |s: u32| {
        let (x, y) = ((a >> s) & 0xff, (b >> s) & 0xff);
        ((x * (256 - t) + y * t) >> 8) << s
    };
    ch(16) | ch(8) | ch(0)
}

fn sweep_ref(stops: [u32; 3], t: i32) -> u32 {
    let t = t.clamp(0, 256) as u32;
    if t < 128 {
        lerp_ref(stops[0], stops[1], t * 2)
    } else {
        lerp_ref(stops[1], stops[2], (t - 128) * 2)
    }
}

fn over_ref(dst: u32, color: u32, alpha: u32) -> u32 {
    if alpha == 0 {
        return dst;
    }
    let da = dst >> 24;
    let oa = alpha + da * (255 - alpha) / 255;
    if oa == 0 {
        return 0;
    }
    let ch = |s: u32| {
        let (c, d) = ((color >> s) & 0xff, (dst >> s) & 0xff);
        ((c * alpha * 255 + d * da * (255 - alpha)) / (oa * 255)).min(255) << s
    };
    oa << 24 | ch(16) | ch(8) | ch(0)
}

const MAX_POINTS_REF: usize = 400;

const CIRCLE_REF: [(f32, f32); 32] = {
    const C: [f32; 9] = [
        1.0,
        0.980_785_3,
        0.923_879_5,
        0.831_469_6,
        0.707_106_8,
        0.555_570_2,
        0.382_683_4,
        0.195_090_3,
        0.0,
    ];
    let mut out = [(0.0, 0.0); 32];
    let mut k = 0;
    while k < 32 {
        let q = k / 8;
        let j = k % 8;
        let (c, s) = (C[j], C[8 - j]);
        out[k] = match q {
            0 => (c, s),
            1 => (-s, c),
            2 => (-c, -s),
            _ => (s, -c),
        };
        k += 1;
    }
    out
};

struct StrokerRef<'r, 'a> {
    raster: &'r mut Raster<'a>,
    place: Place,
    half: f32,
    pts: [(f32, f32); MAX_POINTS_REF],
    n: usize,
    fill: bool,
    closed: bool,
}

impl StrokerRef<'_, '_> {
    fn dev(&self, (x, y): (f32, f32)) -> (i32, i32) {
        let f = |v: f32| {
            let v = v * FX as f32;
            (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i32
        };
        (
            f(self.place.x + x * self.place.scale),
            f(self.place.y + y * self.place.scale),
        )
    }

    fn polygon(&mut self, pts: &[(f32, f32)]) {
        if pts.len() < 3 {
            return;
        }
        let mut area = 0.0;
        for i in 0..pts.len() {
            let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
            area += a.0 * b.1 - b.0 * a.1;
        }
        let n = pts.len();
        let at = |i: usize| if area >= 0.0 { pts[i] } else { pts[n - 1 - i] };
        for i in 0..n {
            let (a, b) = (self.dev(at(i)), self.dev(at((i + 1) % n)));
            self.raster.line(a.0, a.1, b.0, b.1);
        }
    }

    fn disc(&mut self, (cx, cy): (f32, f32), r: f32) {
        let mut p = [(0.0, 0.0); 32];
        for (o, (c, s)) in p.iter_mut().zip(CIRCLE_REF) {
            *o = (cx + c * r, cy + s * r);
        }
        self.polygon(&p);
    }

    fn push(&mut self, p: (f32, f32)) {
        if self.n > 0 && self.pts[self.n - 1] == p {
            return;
        }
        if self.n < MAX_POINTS_REF {
            self.pts[self.n] = p;
            self.n += 1;
        }
    }

    fn flush(&mut self) {
        let n = core::mem::take(&mut self.n);
        if n == 0 {
            return;
        }
        let pts = self.pts;
        if self.fill {
            self.polygon(&pts[..n]);
            return;
        }
        let half = self.half;
        let segs = if self.closed { n } else { n - 1 };
        for i in 0..segs {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len = libm::sqrtf(dx * dx + dy * dy);
            if len < 1e-4 {
                continue;
            }
            let (nx, ny) = (-dy / len * half, dx / len * half);
            self.polygon(&[
                (a.0 + nx, a.1 + ny),
                (b.0 + nx, b.1 + ny),
                (b.0 - nx, b.1 - ny),
                (a.0 - nx, a.1 - ny),
            ]);
        }
        for p in &pts[..n] {
            self.disc(*p, half);
        }
    }

    fn last(&self) -> (f32, f32) {
        if self.n > 0 {
            self.pts[self.n - 1]
        } else {
            (0.0, 0.0)
        }
    }

    fn steps(&self, len: f32) -> usize {
        ((len * self.place.scale / 1.5) as usize).clamp(4, 32)
    }
}

impl Sink for StrokerRef<'_, '_> {
    fn begin(&mut self, x: f32, y: f32, fill: bool) {
        self.flush();
        self.fill = fill;
        self.closed = false;
        self.push((x, y));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.push((x, y));
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let p0 = self.last();
        let len = (libm::fabsf(x1 - p0.0)
            + libm::fabsf(y1 - p0.1)
            + libm::fabsf(x - x1)
            + libm::fabsf(y - y1))
        .max(1.0);
        let n = self.steps(len);
        for i in 1..=n {
            let t = i as f32 / n as f32;
            let u = 1.0 - t;
            self.push((
                u * u * p0.0 + 2.0 * u * t * x1 + t * t * x,
                u * u * p0.1 + 2.0 * u * t * y1 + t * t * y,
            ));
        }
    }
    fn cubic_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p0 = self.last();
        let len = (libm::fabsf(x1 - p0.0)
            + libm::fabsf(y1 - p0.1)
            + libm::fabsf(x2 - x1)
            + libm::fabsf(y2 - y1)
            + libm::fabsf(x - x2)
            + libm::fabsf(y - y2))
        .max(1.0);
        let n = self.steps(len);
        for i in 1..=n {
            let t = i as f32 / n as f32;
            let u = 1.0 - t;
            let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            self.push((
                a * p0.0 + b * x1 + c * x2 + d * x,
                a * p0.1 + b * y1 + c * y2 + d * y,
            ));
        }
    }
    fn close(&mut self) {
        if self.n > 1 && self.pts[0] == self.pts[self.n - 1] {
            self.n -= 1;
        }
        self.closed = true;
        self.flush();
    }
    fn circle(&mut self, cx: f32, cy: f32, r: f32, filled: bool) {
        self.flush();
        if filled {
            self.disc((cx, cy), r);
            return;
        }
        self.fill = false;
        self.closed = true;
        for (c, s) in CIRCLE_REF {
            self.push((cx + c * r, cy + s * r));
        }
        self.flush();
    }
}

fn coverage_ref(
    data: &str,
    place: Place,
    width: f32,
    w: usize,
    h: usize,
    acc: &mut [i32],
    out: &mut [u8],
) -> bool {
    if out.len() < w * h {
        return false;
    }
    let Some(mut raster) = Raster::new(w, h, acc) else {
        return false;
    };
    let mut s = StrokerRef {
        raster: &mut raster,
        place,
        half: width / 2.0,
        pts: [(0.0, 0.0); MAX_POINTS_REF],
        n: 0,
        fill: false,
        closed: false,
    };
    let ok = walk(data, &mut s);
    s.flush();
    raster.finish(&mut out[..w * h]);
    ok
}

enum FillRef {
    Solid(u32, u32),
    Vertical(u32, u32, f32, f32),
    Sweep([u32; 3], f32, f32),
}

#[allow(clippy::too_many_arguments)]
fn layer_ref(
    data: &str,
    place: Place,
    width: f32,
    side: usize,
    fill: FillRef,
    acc: &mut [i32],
    mask: &mut [u8],
    out: &mut [u32],
) -> bool {
    if !coverage_ref(data, place, width, side, side, acc, mask) {
        return false;
    }
    for y in 0..side {
        for x in 0..side {
            let a = mask[y * side + x] as u32;
            if a == 0 {
                continue;
            }
            let gx = (x as f32 + 0.5 - place.x) / place.scale;
            let gy = (y as f32 + 0.5 - place.y) / place.scale;
            let (c, alpha) = match fill {
                FillRef::Solid(c, al) => (c, al),
                FillRef::Vertical(top, bottom, y0, y1) => (
                    lerp_ref(
                        top,
                        bottom,
                        (((gy - y0) / (y1 - y0)).clamp(0.0, 1.0) * 256.0) as u32,
                    ),
                    255,
                ),
                FillRef::Sweep(stops, x0, x1) => (
                    sweep_ref(stops, ((gx - x0) / (x1 - x0) * 256.0) as i32),
                    255,
                ),
            };
            out[y * side + x] = over_ref(out[y * side + x], c, a * alpha / 255);
        }
    }
    true
}

fn tone_ref(t: &str, palette: &Palette) -> Option<(u32, u32)> {
    Some(match t {
        "light" => (palette.art[0], 255),
        "shade" => (palette.art[1], 255),
        "deep" => (palette.art[2], 255),
        "cut" => (palette.art[3], 255),
        "ink" => (
            if palette.badge_top == CHARCOAL_TOP {
                GLYPH_IVORY
            } else {
                ART_INK
            },
            255,
        ),
        "paper" => (
            if palette.badge_top == CHARCOAL_TOP {
                CHARCOAL_CUT
            } else {
                GLYPH_IVORY
            },
            255,
        ),
        hex if hex.len() == 6 => (u32::from_str_radix(hex, 16).ok()?, 255),
        hex if hex.len() == 8 => {
            let v = u32::from_str_radix(hex, 16).ok()?;
            (v >> 8, v & 0xff)
        }
        _ => return None,
    })
}

fn draw_ref(
    kind: Kind,
    name: &str,
    side: usize,
    palette: &Palette,
    acc: &mut [i32],
    mask: &mut [u8],
    out: &mut [u32],
) -> bool {
    const BADGE: &str = "F M6.5 1 H17.5 C20.54 1 23 3.46 23 6.5 V17.5 C23 20.54 20.54 23 17.5 23 H6.5 C3.46 23 1 20.54 1 17.5 V6.5 C1 3.46 3.46 1 6.5 1 Z";
    const BADGE_RIM: &str = "M6.5 1.25 H17.5 C20.4 1.25 22.75 3.6 22.75 6.5 V17.5 C22.75 20.4 20.4 22.75 17.5 22.75 H6.5 C3.6 22.75 1.25 20.4 1.25 17.5 V6.5 C1.25 3.6 3.6 1.25 6.5 1.25 Z";
    const FOLDER: &str = "F M2 6 Q2 4 4 4 H9.5 L11.5 6 H20 Q22 6 22 8 V18 Q22 20 20 20 H4 Q2 20 2 18 Z";
    const SHEET: &str = "F M5 2 H15 L20 7 V22 H5 Z";
    const SHEET_EDGE: &str = "M5 2 H15 L20 7 V22 H5 Z";
    const SHEET_FOLD: &str = "M15 2 V7 H20";

    let Some(data) = find(kind, name) else {
        return false;
    };
    if out.len() < side * side || mask.len() < side * side {
        return false;
    }
    out[..side * side].fill(0);
    let place = Place::square(side);
    let stroke = |units: f32, p: Place| (units * p.scale).max(1.3) / p.scale;
    match kind {
        Kind::Line => layer_ref(
            data,
            place,
            stroke(2.0, place),
            side,
            FillRef::Solid(palette.ink, 255),
            acc,
            mask,
            out,
        ),
        Kind::App => {
            let glyph = place.inner(APP_GLYPH_SCALE);
            layer_ref(
                BADGE,
                place,
                0.0,
                side,
                FillRef::Vertical(palette.badge_top, palette.badge_bottom, 1.0, 23.0),
                acc,
                mask,
                out,
            ) && layer_ref(
                BADGE_RIM,
                place,
                stroke(0.5, place).min(1.0 / place.scale),
                side,
                FillRef::Solid(palette.rim, 56),
                acc,
                mask,
                out,
            ) && if has_art(name) {
                let mut ok = true;
                for (t, w, d) in art(name) {
                    let Some((c, alpha)) = tone_ref(t, palette) else {
                        return false;
                    };
                    if w > 0.0 {
                        if !layer_ref(d, place, w, side, FillRef::Solid(c, alpha), acc, mask, out) {
                            ok = false;
                            break;
                        }
                    } else {
                        if !maya::coverage(d, place, side, side, acc, mask) {
                            ok = false;
                            break;
                        }
                        for (o, &a) in out[..side * side].iter_mut().zip(&mask[..side * side]) {
                            *o = over_ref(*o, c, a as u32 * alpha / 255);
                        }
                    }
                }
                ok
            } else {
                match data
                    .strip_prefix("@maya ")
                    .and_then(|n| n.trim().parse::<u8>().ok())
                {
                    Some(seal) => {
                        let Some((back, ink)) = maya::sign(seal) else {
                            return false;
                        };
                        let mp = place.inner(MAYA_GLYPH_SCALE);
                        let mut ok = true;
                        for (d, c) in [(back, palette.art[0]), (ink, palette.art[3])] {
                            if !maya::coverage(d, mp, side, side, acc, mask) {
                                ok = false;
                                break;
                            }
                            for (o, &a) in out[..side * side].iter_mut().zip(&mask[..side * side]) {
                                *o = over_ref(*o, c, a as u32);
                            }
                        }
                        ok
                    }
                    None => layer_ref(
                        data,
                        glyph,
                        stroke(2.0, glyph),
                        side,
                        FillRef::Sweep(palette.glyph, 2.0, 22.0),
                        acc,
                        mask,
                        out,
                    ),
                }
            }
        }
        Kind::File if name == "folder" => {
            layer_ref(
                FOLDER,
                place,
                0.0,
                side,
                FillRef::Sweep(palette.folder, 3.0, 21.0),
                acc,
                mask,
                out,
            ) && layer_ref(
                "M2 9.5 H22",
                place,
                1.0,
                side,
                FillRef::Solid(palette.badge_bottom, 90),
                acc,
                mask,
                out,
            )
        }
        Kind::File => {
            layer_ref(
                SHEET,
                place,
                0.0,
                side,
                FillRef::Vertical(palette.sheet_top, palette.sheet_bottom, 3.0, 21.0),
                acc,
                mask,
                out,
            ) && layer_ref(
                SHEET_EDGE,
                place,
                stroke(0.6, place).min(1.0 / place.scale),
                side,
                FillRef::Solid(palette.rim, 77),
                acc,
                mask,
                out,
            ) && layer_ref(
                SHEET_FOLD,
                place,
                stroke(0.6, place).min(1.0 / place.scale),
                side,
                FillRef::Solid(palette.rim, 128),
                acc,
                mask,
                out,
            ) && layer_ref(
                data,
                place,
                stroke(1.6, place),
                side,
                FillRef::Sweep(palette.glyph, 2.0, 22.0),
                acc,
                mask,
                out,
            )
        }
    }
}

fn max_channel_diff(a: u32, b: u32) -> u32 {
    let d0 = (a & 0xff).abs_diff(b & 0xff);
    let d1 = ((a >> 8) & 0xff).abs_diff((b >> 8) & 0xff);
    let d2 = ((a >> 16) & 0xff).abs_diff((b >> 16) & 0xff);
    let d3 = ((a >> 24) & 0xff).abs_diff((b >> 24) & 0xff);
    d0.max(d1).max(d2).max(d3)
}

fn bench_pair<S>(
    label: &str,
    warmup: usize,
    iters: usize,
    state: &mut S,
    mut f_ref: impl FnMut(&mut S) -> u64,
    mut f_opt: impl FnMut(&mut S) -> u64,
) {
    let mut sink = 0u64;
    for _ in 0..warmup {
        sink ^= black_box(f_ref(state));
        sink ^= black_box(f_opt(state));
    }
    let mut sr = Vec::with_capacity(iters);
    let mut so = Vec::with_capacity(iters);
    for i in 0..iters {
        if i % 2 == 0 {
            let t0 = Instant::now();
            sink ^= black_box(f_ref(state));
            sr.push(t0.elapsed().as_nanos() as f64 / 1000.0);
            let t1 = Instant::now();
            sink ^= black_box(f_opt(state));
            so.push(t1.elapsed().as_nanos() as f64 / 1000.0);
        } else {
            let t1 = Instant::now();
            sink ^= black_box(f_opt(state));
            so.push(t1.elapsed().as_nanos() as f64 / 1000.0);
            let t0 = Instant::now();
            sink ^= black_box(f_ref(state));
            sr.push(t0.elapsed().as_nanos() as f64 / 1000.0);
        }
    }
    black_box(sink);
    sr.sort_by(|a, b| a.total_cmp(b));
    so.sort_by(|a, b| a.total_cmp(b));
    let (r_min, r_p50, r_p99) = (sr[0], sr[iters / 2], sr[(iters * 99) / 100]);
    let (o_min, o_p50, o_p99) = (so[0], so[iters / 2], so[(iters * 99) / 100]);
    eprintln!(
        "  {label:<26} ref min={r_min:8.2} p50={r_p50:8.2} p99={r_p99:8.2} us | opt min={o_min:8.2} p50={o_p50:8.2} p99={o_p99:8.2} us | {:.2}x p50 ({:.2}x min)",
        r_p50 / o_p50,
        r_min / o_min
    );
}

#[test]
fn bench_icons_release() {
    let icons: Vec<_> = all().collect();
    let line_circle_icons: Vec<_> = icons
        .iter()
        .copied()
        .filter(|&(k, _, d)| k == Kind::Line && (d.contains('O') || d.contains('C') || d.contains('Q')))
        .collect();
    eprintln!(
        "=== sex-icons interleaved micro-bench ({} icons, {} curve/circle line icons) ===",
        icons.len(),
        line_circle_icons.len()
    );

    // 1. All built-in icons full coverage + draw at 24px and 96px.
    for side in [24usize, 96] {
        let (a, m) = scratch(side);
        let mut bufs = (vec![0i32; a], vec![0u8; m], vec![0u32; side * side]);
        let place = Place::square(side);
        let width = (2.0 * place.scale).max(1.3) / place.scale;
        let pals: Vec<_> = icons
            .iter()
            .map(|&(k, n, _)| Palette::for_icon(k, n))
            .collect();

        eprintln!("-- side={side}px --");
        bench_pair(
            &format!("coverage all@{side}"),
            4,
            24,
            &mut bufs,
            |(acc, mask, _)| {
                let mut sum = 0u64;
                for &(_, _, data) in &icons {
                    if !data.starts_with("@maya ") {
                        coverage_ref(black_box(data), place, width, side, side, acc, mask);
                        sum = sum.wrapping_add(mask[side * side / 2] as u64);
                    }
                }
                sum
            },
            |(acc, mask, _)| {
                let mut sum = 0u64;
                for &(_, _, data) in &icons {
                    if !data.starts_with("@maya ") {
                        coverage(black_box(data), place, width, side, side, acc, mask);
                        sum = sum.wrapping_add(mask[side * side / 2] as u64);
                    }
                }
                sum
            },
        );
        bench_pair(
            &format!("coverage O/C/Q@{side}"),
            4,
            24,
            &mut bufs,
            |(acc, mask, _)| {
                let mut sum = 0u64;
                for &(_, _, data) in &line_circle_icons {
                    coverage_ref(black_box(data), place, width, side, side, acc, mask);
                    sum = sum.wrapping_add(mask[side * side / 2] as u64);
                }
                sum
            },
            |(acc, mask, _)| {
                let mut sum = 0u64;
                for &(_, _, data) in &line_circle_icons {
                    coverage(black_box(data), place, width, side, side, acc, mask);
                    sum = sum.wrapping_add(mask[side * side / 2] as u64);
                }
                sum
            },
        );
        bench_pair(
            &format!("draw all@{side}"),
            3,
            16,
            &mut bufs,
            |(acc, mask, out)| {
                let mut sum = 0u64;
                for (&(k, n, _), p) in icons.iter().zip(&pals) {
                    draw_ref(k, n, side, p, acc, mask, out);
                    sum = sum.wrapping_add(out[side * side / 2] as u64);
                }
                sum
            },
            |(acc, mask, out)| {
                let mut sum = 0u64;
                for (&(k, n, _), p) in icons.iter().zip(&pals) {
                    draw(k, n, side, p, acc, mask, out);
                    sum = sum.wrapping_add(out[side * side / 2] as u64);
                }
                sum
            },
        );
    }

    // 2. Circle-heavy icon focus (24px and 96px).
    let circles = "O12 12 9 O12 12 5 D12 12 1.8";
    for side in [24usize, 96] {
        let (a, m) = scratch(side);
        let mut bufs = (vec![0i32; a], vec![0u8; m]);
        let place = Place::square(side);
        let width = (2.0 * place.scale).max(1.3) / place.scale;
        bench_pair(
            &format!("circles@{side} x50"),
            5,
            30,
            &mut bufs,
            |(acc, mask)| {
                let mut sum = 0u64;
                for _ in 0..50 {
                    coverage_ref(black_box(circles), place, width, side, side, acc, mask);
                    sum = sum.wrapping_add(mask[0] as u64);
                }
                sum
            },
            |(acc, mask)| {
                let mut sum = 0u64;
                for _ in 0..50 {
                    coverage(black_box(circles), place, width, side, side, acc, mask);
                    sum = sum.wrapping_add(mask[0] as u64);
                }
                sum
            },
        );
    }

    // 3. Luminance bench (reference powf vs crate 256-entry sRGB LUT).
    eprintln!("-- luminance (16384 colors) --");
    let mut unit = ();
    bench_pair(
        "luminance x16384",
        5,
        40,
        &mut unit,
        |()| {
            let mut sum = 0f32;
            for i in 0..16384u32 {
                let c = black_box(i.wrapping_mul(0x0103_75) & 0xFF_FFFF);
                sum += luminance_ref(c);
            }
            sum.to_bits() as u64
        },
        |()| {
            let mut sum = 0f32;
            for i in 0..16384u32 {
                let c = black_box(i.wrapping_mul(0x0103_75) & 0xFF_FFFF);
                sum += luminance(c);
            }
            sum.to_bits() as u64
        },
    );
}

#[test]
fn parity_all_builtin_icons_all_sizes() {
    let icons: Vec<_> = all().collect();
    assert!(icons.len() >= 100);
    let mut global_cov_max = 0u8;
    let mut global_cov_diff_px = 0usize;
    let mut global_cov_total_px = 0usize;
    let mut global_draw_max = 0u32;
    let mut global_draw_diff_px = 0usize;
    let mut global_draw_total_px = 0usize;
    let mut worst_cov = (String::new(), 0usize, 0u8);
    let mut worst_draw = (String::new(), 0usize, 0u32);

    for side in [16usize, 24, 48, 96] {
        let (a, m) = scratch(side);
        let (mut acc0, mut acc1) = (vec![0i32; a], vec![0i32; a]);
        let (mut mask0, mut mask1) = (vec![0u8; m], vec![0u8; m]);
        let (mut px0, mut px1) = (vec![0u32; side * side], vec![0u32; side * side]);
        let place = Place::square(side);
        let width = (2.0 * place.scale).max(1.3) / place.scale;

        for &(kind, name, data) in &icons {
            if !data.starts_with("@maya ") {
                let ok0 = coverage_ref(data, place, width, side, side, &mut acc0, &mut mask0);
                let ok1 = coverage(data, place, width, side, side, &mut acc1, &mut mask1);
                assert_eq!(ok0, ok1, "coverage ok mismatch for {name}@{side}");
                assert!(ok1, "coverage failed for {name}@{side}");
                let mut icon_max = 0u8;
                let mut icon_diff = 0usize;
                for i in 0..m {
                    let d = mask0[i].abs_diff(mask1[i]);
                    if d > 0 {
                        icon_diff += 1;
                    }
                    if d > icon_max {
                        icon_max = d;
                    }
                }
                global_cov_diff_px += icon_diff;
                global_cov_total_px += m;
                if icon_max > global_cov_max {
                    global_cov_max = icon_max;
                    worst_cov = (name.to_string(), side, icon_max);
                }
                assert!(
                    icon_max <= 1,
                    "coverage diff {icon_max} > 1 LSB for {kind:?} {name}@{side} ({icon_diff} px)"
                );
            }

            let palettes = if kind == Kind::App {
                [
                    Palette::app_in(name, Style::Tile),
                    Palette::app_in(name, Style::Charcoal),
                ]
            } else {
                [Palette::BRAND, Palette::BRAND]
            };
            let pcount = if kind == Kind::App { 2 } else { 1 };
            for pal in &palettes[..pcount] {
                let ok0 = draw_ref(kind, name, side, pal, &mut acc0, &mut mask0, &mut px0);
                let ok1 = draw(kind, name, side, pal, &mut acc1, &mut mask1, &mut px1);
                assert_eq!(ok0, ok1, "draw ok mismatch for {name}@{side}");
                assert!(ok1, "draw failed for {name}@{side}");
                let mut icon_max = 0u32;
                let mut icon_diff = 0usize;
                for i in 0..side * side {
                    let d = max_channel_diff(px0[i], px1[i]);
                    if d > 0 {
                        icon_diff += 1;
                    }
                    if d > icon_max {
                        icon_max = d;
                    }
                }
                global_draw_diff_px += icon_diff;
                global_draw_total_px += side * side;
                if icon_max > global_draw_max {
                    global_draw_max = icon_max;
                    worst_draw = (name.to_string(), side, icon_max);
                }
                assert!(
                    icon_max <= 1,
                    "draw diff {icon_max} > 1 LSB for {kind:?} {name}@{side} ({icon_diff} px)"
                );
            }
        }
    }
    eprintln!(
        "PARITY: coverage max={global_cov_max} LSB (worst={}@{}) diff_px={global_cov_diff_px}/{global_cov_total_px} | draw max={global_draw_max} LSB (worst={}@{}) diff_px={global_draw_diff_px}/{global_draw_total_px}",
        worst_cov.0, worst_cov.1, worst_draw.0, worst_draw.1
    );
}

#[test]
fn parity_edge_cases() {
    let side = 48;
    let (a, m) = scratch(side);
    let (mut acc0, mut acc1) = (vec![0i32; a], vec![0i32; a]);
    let (mut mask0, mut mask1) = (vec![0u8; m], vec![0u8; m]);
    let place = Place::square(side);
    let cases = [
        "",
        "M12 12",
        "M12 12 L12 12",
        "M2 12 L12 12 L22 12",
        "M2 2 L22 2 L22 22 L2 22 Z",
        "M2 2 H22 V22 H2 Z",
        "M4 12 C4 4 20 4 20 12 C20 20 4 20 4 12 Z",
        "M2 20 Q12 2 22 20",
        "O12 12 8 D12 12 3",
        "O12 12 0.5",
        "O12 12 0",
        "F M4 4 H20 V20 H4 Z",
    ];
    for data in cases {
        let ok0 = coverage_ref(data, place, 2.0, side, side, &mut acc0, &mut mask0);
        let ok1 = coverage(data, place, 2.0, side, side, &mut acc1, &mut mask1);
        assert_eq!(ok0, ok1, "edge case ok mismatch: {data:?}");
        for i in 0..m {
            let d = mask0[i].abs_diff(mask1[i]);
            assert!(d <= 1, "edge case {data:?} px {i}: ref={} got={}", mask0[i], mask1[i]);
        }
    }
    // Too-small output buffer refused cleanly.
    assert!(!coverage("M2 2 L22 22", place, 2.0, 24, 24, &mut acc1, &mut mask1[..10]));
}

#[test]
fn parity_luminance_sampled_full_rgb() {
    // Every single channel value 0..=255 in R, G, B and grayscale.
    for v in 0..=255u32 {
        for c in [v << 16, v << 8, v, (v << 16) | (v << 8) | v] {
            assert_eq!(
                luminance(c).to_bits(),
                luminance_ref(c).to_bits(),
                "luminance mismatch at 0x{c:06x}"
            );
        }
    }
    // Dense strided sample across 0x000000..=0xFFFFFF (~262k colors) plus boundaries.
    let mut c = 0u32;
    while c <= 0xFF_FFFF {
        assert_eq!(
            luminance(c).to_bits(),
            luminance_ref(c).to_bits(),
            "luminance mismatch at 0x{c:06x}"
        );
        c += 64;
    }
    for c in [0x00_0000u32, 0xFF_FFFF, 0x0a_0a0a, 0x0b_0b0b, 0x80_8080, 0xde_adbe, 0x12_3456] {
        assert_eq!(luminance(c).to_bits(), luminance_ref(c).to_bits());
    }
}
