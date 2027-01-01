// SPDX-License-Identifier: GPL-3.0-only
//! Neighbourhood nodes: blurs, Defocus, Denoise, Despeckle, Dilate/Erode,
//! the 3x3 Filter kernels, Inpaint, Pixelate, Sun Beams, Kuwahara,
//! Anti-Aliasing, Keying, Double Edge Mask, Normalize, Levels, Tonemap and
//! the Bokeh Image generator. Images are sampled clamped to their edges
//! unless noted (Blender's `texture_load`).
use super::ops::{luminance, pb, pe, pf, pi};
use super::{gen, par_rows, Buf, Context, Px, Val};
use crate::nodes::Node;
use std::f32::consts::PI;

fn f1(v: f32) -> Px {
    [v, v, v, 1.0]
}

/// Blender's `RE_filter_value` for the blur filter types, `x` in 0..1 of
/// the radius.
pub(super) fn filter_value(kind: &str, x: f32) -> f32 {
    const GAUSSFAC: f32 = 1.6;
    let x = x.abs();
    match kind {
        "FLAT" => {
            if x > 1.0 {
                0.0
            } else {
                1.0
            }
        }
        "TENT" => (1.0 - x).max(0.0),
        "QUAD" => {
            let x = x * GAUSSFAC;
            if x < 0.5 {
                0.75 - x * x
            } else if x < 1.5 {
                0.5 * (x - 1.5) * (x - 1.5)
            } else {
                0.0
            }
        }
        "CUBIC" => {
            let x = x * GAUSSFAC;
            if x < 1.0 {
                0.5 * x * x * x - x * x + 2.0 / 3.0
            } else if x < 2.0 {
                (2.0 - x).powi(3) / 6.0
            } else {
                0.0
            }
        }
        "CATROM" => {
            let x = x * GAUSSFAC;
            if x < 1.0 {
                1.5 * x * x * x - 2.5 * x * x + 1.0
            } else if x < 2.0 {
                -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
            } else {
                0.0
            }
        }
        "MITCH" => {
            let x = x * GAUSSFAC;
            let (b, c) = (1.0 / 3.0, 1.0 / 3.0);
            let (p0, p2, p3) = ((6.0 - 2.0 * b) / 6.0, (-18.0 + 12.0 * b + 6.0 * c) / 6.0, (12.0 - 9.0 * b - 6.0 * c) / 6.0);
            let (q0, q1, q2, q3) = ((8.0 * b + 24.0 * c) / 6.0, (-12.0 * b - 48.0 * c) / 6.0, (6.0 * b + 30.0 * c) / 6.0, (-b - 6.0 * c) / 6.0);
            if x < 1.0 {
                p0 + x * x * (p2 + x * p3)
            } else if x < 2.0 {
                q0 + x * (q1 + x * (q2 + x * q3))
            } else {
                0.0
            }
        }
        _ => {
            if x > 1.0 {
                return 0.0;
            }
            let x = x * 3.0 * GAUSSFAC;
            (-x * x / (2.0 * GAUSSFAC * GAUSSFAC)).exp()
        }
    }
}

/// Normalized symmetric kernel of `radius` pixels (index 0 = offset -r).
fn kernel(kind: &str, radius: f32) -> Vec<f32> {
    if !radius.is_finite() || radius <= 0.0 {
        return vec![1.0];
    }
    let r = radius.ceil() as isize;
    if r <= 0 {
        return vec![1.0];
    }
    let mut k: Vec<f32> = (-r..=r).map(|i| filter_value(kind, i as f32 / radius)).collect();
    let s: f32 = k.iter().sum();
    if s > 0.0 {
        for v in &mut k {
            *v /= s;
        }
    }
    k
}

#[inline]
fn is_symmetric_kernel(k: &[f32]) -> bool {
    let n = k.len();
    if n % 2 == 0 {
        return false;
    }
    let half = n / 2;
    (0..half).all(|i| k[i] == k[n - 1 - i])
}

/// Separable convolution, edges clamped.
pub(super) fn convolve(b: &Buf, kx: &[f32], ky: &[f32], threads: usize) -> Buf {
    let (w, h) = (b.w, b.h);
    if w == 0 || h == 0 {
        return Buf::new(w, h, [0.0; 4]);
    }
    let horiz_id = kx.len() == 1 && kx[0] == 1.0;
    let vert_id = ky.len() == 1 && ky[0] == 1.0;
    if horiz_id && vert_id {
        return b.clone();
    }
    let tmp_buf;
    let vsrc: &Buf = if horiz_id {
        b
    } else {
        let rx_u = kx.len() / 2;
        let rx = rx_u as isize;
        let klen = kx.len();
        let sym_x = is_symmetric_kernel(kx);
        let w_max = (w - 1) as isize;
        let right_extra = klen.saturating_sub(1 + rx_u);
        let interior_start = rx_u.min(w);
        let interior_end = w.saturating_sub(right_extra).max(interior_start);
        let mut tmp = Buf::new(w, h, [0.0; 4]);
        par_rows(&mut tmp.px, w, threads, |y, row| {
            let src_row = &b.px[y * w..(y + 1) * w];
            for x in 0..interior_start {
                let mut s = [0.0f32; 4];
                let xi = x as isize - rx;
                for (i, &k) in kx.iter().enumerate() {
                    let sx = (xi + i as isize).clamp(0, w_max) as usize;
                    let p = src_row[sx];
                    s[0] += p[0] * k;
                    s[1] += p[1] * k;
                    s[2] += p[2] * k;
                    s[3] += p[3] * k;
                }
                row[x] = s;
            }
            if sym_x {
                let k0 = kx[rx_u];
                for x in interior_start..interior_end {
                    let p0 = src_row[x];
                    let mut s = [p0[0] * k0, p0[1] * k0, p0[2] * k0, p0[3] * k0];
                    for d in 1..=rx_u {
                        let k = kx[rx_u - d];
                        if k == 0.0 {
                            continue;
                        }
                        let pa = src_row[x - d];
                        let pb = src_row[x + d];
                        s[0] += (pa[0] + pb[0]) * k;
                        s[1] += (pa[1] + pb[1]) * k;
                        s[2] += (pa[2] + pb[2]) * k;
                        s[3] += (pa[3] + pb[3]) * k;
                    }
                    row[x] = s;
                }
            } else {
                for x in interior_start..interior_end {
                    let mut s = [0.0f32; 4];
                    let win = &src_row[x - rx_u..x - rx_u + klen];
                    for (p, &k) in win.iter().zip(kx) {
                        s[0] += p[0] * k;
                        s[1] += p[1] * k;
                        s[2] += p[2] * k;
                        s[3] += p[3] * k;
                    }
                    row[x] = s;
                }
            }
            for x in interior_end..w {
                let mut s = [0.0f32; 4];
                let xi = x as isize - rx;
                for (i, &k) in kx.iter().enumerate() {
                    let sx = (xi + i as isize).clamp(0, w_max) as usize;
                    let p = src_row[sx];
                    s[0] += p[0] * k;
                    s[1] += p[1] * k;
                    s[2] += p[2] * k;
                    s[3] += p[3] * k;
                }
                row[x] = s;
            }
        });
        if vert_id {
            return tmp;
        }
        tmp_buf = tmp;
        &tmp_buf
    };
    let ry_u = ky.len() / 2;
    let ry = ry_u as isize;
    let sym_y = is_symmetric_kernel(ky);
    let h_max = (h - 1) as isize;
    let mut out = Buf::new(w, h, [0.0; 4]);
    // Tap-outer, x-inner accumulation with symmetric row-pair folding: halves RMW & muls.
    par_rows(&mut out.px, w, threads, |y, row| {
        if sym_y {
            let k0 = ky[ry_u];
            let c_row = &vsrc.px[y * w..(y + 1) * w];
            for (o, s) in row.iter_mut().zip(c_row) {
                o[0] = s[0] * k0;
                o[1] = s[1] * k0;
                o[2] = s[2] * k0;
                o[3] = s[3] * k0;
            }
            let yi = y as isize;
            for d in 1..=ry_u {
                let k = ky[ry_u - d];
                if k == 0.0 {
                    continue;
                }
                let sya = (yi - d as isize).clamp(0, h_max) as usize;
                let syb = (yi + d as isize).clamp(0, h_max) as usize;
                let row_a = &vsrc.px[sya * w..(sya + 1) * w];
                let row_b = &vsrc.px[syb * w..(syb + 1) * w];
                for ((o, sa), sb) in row.iter_mut().zip(row_a).zip(row_b) {
                    o[0] += (sa[0] + sb[0]) * k;
                    o[1] += (sa[1] + sb[1]) * k;
                    o[2] += (sa[2] + sb[2]) * k;
                    o[3] += (sa[3] + sb[3]) * k;
                }
            }
        } else {
            let yi = y as isize - ry;
            for (i, &k) in ky.iter().enumerate() {
                if k == 0.0 {
                    continue;
                }
                let sy = (yi + i as isize).clamp(0, h_max) as usize;
                let src_row = &vsrc.px[sy * w..(sy + 1) * w];
                for (o, s) in row.iter_mut().zip(src_row) {
                    o[0] += s[0] * k;
                    o[1] += s[1] * k;
                    o[2] += s[2] * k;
                    o[3] += s[3] * k;
                }
            }
        }
    });
    out
}

/// Gaussian blur of `radius` pixels (used by Glare, Keying, ...).
pub(super) fn gaussian(b: &Buf, radius: f32, threads: usize) -> Buf {
    let k = kernel("GAUSS", radius);
    convolve(b, &k, &k, threads)
}

fn pad(b: &Buf, px: usize, py: usize) -> Buf {
    let (w, h) = (b.w + 2 * px, b.h + 2 * py);
    let mut o = Buf::new(w, h, [0.0; 4]);
    for y in 0..b.h {
        o.px[(y + py) * w + px..(y + py) * w + px + b.w].copy_from_slice(&b.px[y * b.w..(y + 1) * b.w]);
    }
    o
}

/// Blur: filter types, relative size, aspect correction, extended bounds,
/// gamma correction, bokeh (elliptic) kernel and variable size.
pub(super) fn blur(n: &Node, ins: &[Val], t: usize) -> Val {
    let Some(src) = ins[0].image() else { return ins[0].clone() };
    if src.w == 0 || src.h == 0 {
        return ins[0].clone();
    }
    let (w, h) = (src.w as f32, src.h as f32);
    let (mut sx, mut sy) = if pb(n, "use_relative") {
        let (fx, fy) = (pf(n, "factor_x", 0.0) / 100.0, pf(n, "factor_y", 0.0) / 100.0);
        match pe(n, "aspect_correction") {
            "Y" => (fx * w, fy * w),
            "X" => (fx * h, fy * h),
            _ => (fx * w, fy * h),
        }
    } else {
        (pi(n, "size_x", 0) as f32, pi(n, "size_y", 0) as f32)
    };
    let variable = pb(n, "use_variable_size") && ins[1].image().is_some();
    if !variable {
        let s = ins[1].as_single()[0];
        sx *= s;
        sy *= s;
    }
    if !sx.is_finite() {
        sx = 0.0;
    }
    if !sy.is_finite() {
        sy = 0.0;
    }
    if sx <= 0.0 && sy <= 0.0 {
        return ins[0].clone();
    }
    let ext_bounds = pb(n, "use_extended_bounds");
    let gamma = pb(n, "use_gamma_correction");
    let owned_buf;
    let b: &Buf = if ext_bounds || gamma {
        let mut tmp = if ext_bounds {
            pad(src, sx.max(0.0).ceil() as usize, sy.max(0.0).ceil() as usize)
        } else {
            src.clone()
        };
        if gamma {
            for p in &mut tmp.px {
                for c in 0..3 {
                    p[c] = p[c].max(0.0).sqrt();
                }
            }
        }
        owned_buf = tmp;
        &owned_buf
    } else {
        src
    };
    let kind = pe(n, "filter_type");
    let mut out = if variable || pb(n, "use_bokeh") {
        let size = if variable { Some(ins[1].realize(b.w, b.h)) } else { None };
        let bokeh = pb(n, "use_bokeh");
        let (rx_max, ry_max) = (sx.max(0.0).ceil() as isize, sy.max(0.0).ceil() as isize);
        let (bw, bh) = (b.w, b.h);
        let (w_max, h_max) = ((bw - 1) as isize, (bh - 1) as isize);
        // Constant-radius bokeh: precompute compact disk offsets once.
        if !variable && bokeh {
            let mut offsets: Vec<(isize, isize)> = Vec::new();
            let inv_ex = if sx > 0.0 { 1.0 / sx } else { 1e9 };
            let inv_ey = if sy > 0.0 { 1.0 / sy } else { 1e9 };
            for dy in -ry_max..=ry_max {
                let v = dy as f32 * inv_ey;
                let v2 = v * v;
                for dx in -rx_max..=rx_max {
                    let u = dx as f32 * inv_ex;
                    if u * u + v2 <= 1.0 {
                        offsets.push((dx, dy));
                    }
                }
            }
            if offsets.is_empty() {
                b.clone()
            } else {
                let inv_n = 1.0 / offsets.len() as f32;
                gen(bw, bh, t, |x, y| {
                    let mut s = [0.0f32; 4];
                    for &(dx, dy) in &offsets {
                        let qx = (x as isize + dx).clamp(0, w_max) as usize;
                        let qy = (y as isize + dy).clamp(0, h_max) as usize;
                        let p = b.px[qy * bw + qx];
                        s[0] += p[0];
                        s[1] += p[1];
                        s[2] += p[2];
                        s[3] += p[3];
                    }
                    [s[0] * inv_n, s[1] * inv_n, s[2] * inv_n, s[3] * inv_n]
                })
            }
        } else {
            gen(bw, bh, t, |x, y| {
                let f = size.as_ref().map_or(1.0, |s| {
                    let v = s.px[y * bw + x][0];
                    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
                });
                let (ex, ey) = (sx * f, sy * f);
                if ex < 0.5 && ey < 0.5 {
                    return b.px[y * bw + x];
                }
                let rx = (ex.ceil() as isize).min(rx_max).max(0);
                let ry = (ey.ceil() as isize).min(ry_max).max(0);
                let inv_ex = if ex > 0.0 { 1.0 / ex } else { 1e9 };
                let inv_ey = if ey > 0.0 { 1.0 / ey } else { 1e9 };
                let mut s = [0.0f32; 4];
                let mut wsum = 0.0f32;
                for dy in -ry..=ry {
                    let v = dy as f32 * inv_ey;
                    let kv = if bokeh { 1.0 } else { filter_value(kind, v) };
                    if !bokeh && kv <= 0.0 {
                        continue;
                    }
                    let qy = (y as isize + dy).clamp(0, h_max) as usize;
                    let row = &b.px[qy * bw..(qy + 1) * bw];
                    let v2 = v * v;
                    for dx in -rx..=rx {
                        let u = dx as f32 * inv_ex;
                        let k = if bokeh {
                            if u * u + v2 <= 1.0 { 1.0 } else { 0.0 }
                        } else {
                            filter_value(kind, u) * kv
                        };
                        if k <= 0.0 {
                            continue;
                        }
                        let qx = (x as isize + dx).clamp(0, w_max) as usize;
                        let p = row[qx];
                        s[0] += p[0] * k;
                        s[1] += p[1] * k;
                        s[2] += p[2] * k;
                        s[3] += p[3] * k;
                        wsum += k;
                    }
                }
                if wsum > 0.0 {
                    let inv = 1.0 / wsum;
                    [s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv]
                } else {
                    b.px[y * bw + x]
                }
            })
        }
    } else {
        convolve(b, &kernel(kind, sx), &kernel(kind, sy), t)
    };
    if gamma {
        for p in &mut out.px {
            for c in 0..3 {
                p[c] *= p[c].max(0.0);
            }
        }
    }
    Val::img(out)
}

pub(super) fn bilateral(n: &Node, ins: &[Val], t: usize) -> Val {
    let Some(src) = ins[0].image() else { return ins[0].clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return ins[0].clone();
    }
    let det = ins[1].realize(w, h);
    let iters = pi(n, "iterations", 1).max(1) as f32;
    let raw_sc = pf(n, "sigma_color", 0.3);
    let raw_ss = pf(n, "sigma_space", 5.0);
    let sc = if raw_sc.is_finite() { raw_sc.max(1e-4) } else { 0.3 };
    let ss = if raw_ss.is_finite() { raw_ss.max(1e-4) } else { 5.0 };
    let r = (ss + iters).ceil() as isize;
    let side = (2 * r + 1) as usize;
    let inv_2ss2 = -0.5 / (ss * ss);
    let inv_2sc2 = -0.5 / (sc * sc);
    // Precompute 2D spatial Gaussian weights once (eliminates half of all exp() calls).
    let mut spatial = Vec::with_capacity(side * side);
    for dy in -r..=r {
        for dx in -r..=r {
            spatial.push((((dx * dx + dy * dy) as f32) * inv_2ss2).exp());
        }
    }
    let ru = r as usize;
    let w_max = (w - 1) as isize;
    let h_max = (h - 1) as isize;
    let interior_start = ru.min(w);
    let interior_end = w.saturating_sub(ru).max(interior_start);
    let mut out = Buf::new(w, h, [0.0; 4]);
    par_rows(&mut out.px, w, t, |y, row| {
        let det_y = &det.px[y * w..(y + 1) * w];
        for x in 0..w {
            let c0 = det_y[x];
            let mut s = [0.0f32; 4];
            let mut ws = 0.0f32;
            let interior = x >= interior_start && x < interior_end;
            for dy_i in 0..side {
                let dy = dy_i as isize - r;
                let sy = (y as isize + dy).clamp(0, h_max) as usize;
                let det_row = &det.px[sy * w..(sy + 1) * w];
                let src_row = &src.px[sy * w..(sy + 1) * w];
                let sp_row = &spatial[dy_i * side..(dy_i + 1) * side];
                if interior {
                    let x0 = x - ru;
                    for dx_i in 0..side {
                        let sx = x0 + dx_i;
                        let d = det_row[sx];
                        let dr = d[0] - c0[0];
                        let dg = d[1] - c0[1];
                        let db = d[2] - c0[2];
                        let cd2 = dr * dr + dg * dg + db * db;
                        let k = sp_row[dx_i] * (cd2 * inv_2sc2).exp();
                        if !k.is_finite() {
                            continue;
                        }
                        let p = src_row[sx];
                        s[0] += p[0] * k;
                        s[1] += p[1] * k;
                        s[2] += p[2] * k;
                        s[3] += p[3] * k;
                        ws += k;
                    }
                } else {
                    let xi = x as isize - r;
                    for dx_i in 0..side {
                        let sx = (xi + dx_i as isize).clamp(0, w_max) as usize;
                        let d = det_row[sx];
                        let dr = d[0] - c0[0];
                        let dg = d[1] - c0[1];
                        let db = d[2] - c0[2];
                        let cd2 = dr * dr + dg * dg + db * db;
                        let k = sp_row[dx_i] * (cd2 * inv_2sc2).exp();
                        if !k.is_finite() {
                            continue;
                        }
                        let p = src_row[sx];
                        s[0] += p[0] * k;
                        s[1] += p[1] * k;
                        s[2] += p[2] * k;
                        s[3] += p[3] * k;
                        ws += k;
                    }
                }
            }
            let inv = 1.0 / ws.max(1e-12);
            row[x] = [s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv];
        }
    });
    Val::img(out)
}

/// Bokeh Image: a polygon (flaps, angle, rounding) with a catadioptric hole
/// and lens shift dispersing red and blue, size x size pixels.
pub(super) fn bokeh_image(n: &Node, size: usize) -> Buf {
    if size == 0 {
        return Buf::new(0, 0, [0.0; 4]);
    }
    let flaps = pi(n, "flaps", 5).max(3) as f32;
    let angle = pf(n, "angle", 0.0);
    let rounding = pf(n, "rounding", 0.0).clamp(0.0, 1.0);
    let cata = pf(n, "catadioptric", 0.0).clamp(0.0, 1.0);
    let shift = pf(n, "shift", 0.0).clamp(-1.0, 1.0);
    let ext = 2.0 * PI / flaps;
    let cos_half = (ext / 2.0).cos();
    let inv_px = 0.5 * size as f32;
    let inv_size = 1.0 / size as f32;
    let rad_r = 1.0 - shift.max(0.0);
    let rad_g = 1.0 - shift.abs() * 0.5;
    let rad_b = 1.0 + shift.min(0.0);
    gen(size, size, 1, |x, y| {
        let u = (x as f32 + 0.5) * inv_size * 2.0 - 1.0;
        let v = 1.0 - (y as f32 + 0.5) * inv_size * 2.0;
        let d = (u * u + v * v).sqrt();
        let a = (v.atan2(u) - angle - PI * 0.5).rem_euclid(ext) - ext * 0.5;
        let edge = cos_half / a.cos();
        let edge = edge + (1.0 - edge) * rounding;
        let eval_ch = |radius: f32| -> f32 {
            let outer = ((radius * edge - d) * inv_px + 0.5).clamp(0.0, 1.0);
            if cata > 0.0 {
                let inner = ((d - radius * cata) * inv_px + 0.5).clamp(0.0, 1.0);
                outer * inner
            } else {
                outer
            }
        };
        [eval_ch(rad_r), eval_ch(rad_g), eval_ch(rad_b), 1.0]
    })
}

pub(super) fn bokeh_blur(n: &Node, ins: &[Val], t: usize) -> Val {
    let Some(src) = ins[0].image() else { return ins[0].clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return ins[0].clone();
    }
    let max_dim = w.max(h) as f32;
    let bokeh_owned;
    let bokeh: &Buf = match ins[1].image() {
        Some(b) => b,
        None => {
            bokeh_owned = Buf::new(1, 1, ins[1].as_single());
            &bokeh_owned
        }
    };
    if bokeh.w == 0 || bokeh.h == 0 {
        return ins[0].clone();
    }
    let variable = pb(n, "use_variable_size") && ins[2].image().is_some();
    let size_img = if variable { Some(ins[2].realize(w, h)) } else { None };
    let raw_blur_max = pf(n, "blur_max", 16.0);
    let blur_max = if raw_blur_max.is_finite() { raw_blur_max.max(0.0) } else { 16.0 };
    let raw_base = ins[2].as_single()[0];
    let base = if raw_base.is_finite() { raw_base.max(0.0) } else { 0.0 };
    let maxr = if variable { blur_max } else { base * max_dim / 100.0 };
    let rr = maxr.ceil() as isize;
    if rr < 1 {
        return ins[0].clone();
    }
    let bbox_img = if ins[3].image().is_some() { Some(ins[3].realize(w, h)) } else { None };
    let bbox_single = ins[3].single().map(|p| p[0]).unwrap_or(1.0);
    if bbox_img.is_none() && bbox_single <= 0.0 {
        return ins[0].clone();
    }
    let (w_max, h_max) = ((w - 1) as isize, (h - 1) as isize);
    if !variable {
        let r = base * max_dim / 100.0;
        if r < 0.5 {
            return ins[0].clone();
        }
        let ri = r.ceil() as isize;
        let inv_2r = 0.5 / r;
        let bw = bokeh.w as f32;
        let bh = bokeh.h as f32;
        let mut kern: Vec<(isize, isize, [f32; 4])> = Vec::new();
        let mut ws = [0.0f32; 4];
        for dy in -ri..=ri {
            let v = (0.5 - dy as f32 * inv_2r) * bh;
            if !(0.0..bh).contains(&v) {
                continue;
            }
            for dx in -ri..=ri {
                let u = (dx as f32 * inv_2r + 0.5) * bw;
                if !(0.0..bw).contains(&u) {
                    continue;
                }
                let k = bokeh.bilinear_clamped(u, v);
                let ka = (k[0] + k[1] + k[2]) / 3.0;
                let kc = [k[0], k[1], k[2], ka];
                for c in 0..4 {
                    ws[c] += kc[c];
                }
                if kc[0] != 0.0 || kc[1] != 0.0 || kc[2] != 0.0 || kc[3] != 0.0 {
                    kern.push((dx, dy, kc));
                }
            }
        }
        let inv_ws = [
            if ws[0] > 0.0 { 1.0 / ws[0] } else { 0.0 },
            if ws[1] > 0.0 { 1.0 / ws[1] } else { 0.0 },
            if ws[2] > 0.0 { 1.0 / ws[2] } else { 0.0 },
            if ws[3] > 0.0 { 1.0 / ws[3] } else { 0.0 },
        ];
        return Val::img(gen(w, h, t, |x, y| {
            if let Some(bb) = &bbox_img {
                if bb.px[y * w + x][0] <= 0.0 {
                    return src.px[y * w + x];
                }
            }
            let mut s = [0.0f32; 4];
            for &(dx, dy, kc) in &kern {
                let qx = (x as isize + dx).clamp(0, w_max) as usize;
                let qy = (y as isize + dy).clamp(0, h_max) as usize;
                let p = src.px[qy * w + qx];
                s[0] += p[0] * kc[0];
                s[1] += p[1] * kc[1];
                s[2] += p[2] * kc[2];
                s[3] += p[3] * kc[3];
            }
            let fallback = src.px[y * w + x];
            let mut o = [0.0f32; 4];
            for c in 0..4 {
                o[c] = if ws[c] > 0.0 { s[c] * inv_ws[c] } else { fallback[c] };
            }
            o
        }));
    }
    let bw = bokeh.w as f32;
    let bh = bokeh.h as f32;
    Val::img(gen(w, h, t, |x, y| {
        if let Some(bb) = &bbox_img {
            if bb.px[y * w + x][0] <= 0.0 {
                return src.px[y * w + x];
            }
        }
        let raw_s = size_img.as_ref().unwrap().px[y * w + x][0];
        let r = if raw_s.is_finite() { (raw_s * max_dim / 100.0).min(blur_max) } else { 0.0 };
        if r < 0.5 {
            return src.px[y * w + x];
        }
        let ri = r.ceil() as isize;
        let inv_2r = 0.5 / r;
        let mut s = [0.0f32; 4];
        let mut ws = [0.0f32; 4];
        for dy in -ri..=ri {
            let v = (0.5 - dy as f32 * inv_2r) * bh;
            if !(0.0..bh).contains(&v) {
                continue;
            }
            let qy = (y as isize + dy).clamp(0, h_max) as usize;
            let row = &src.px[qy * w..(qy + 1) * w];
            for dx in -ri..=ri {
                let u = (dx as f32 * inv_2r + 0.5) * bw;
                if !(0.0..bw).contains(&u) {
                    continue;
                }
                let k = bokeh.bilinear_clamped(u, v);
                let qx = (x as isize + dx).clamp(0, w_max) as usize;
                let p = row[qx];
                let ka = (k[0] + k[1] + k[2]) / 3.0;
                s[0] += p[0] * k[0];
                ws[0] += k[0];
                s[1] += p[1] * k[1];
                ws[1] += k[1];
                s[2] += p[2] * k[2];
                ws[2] += k[2];
                s[3] += p[3] * ka;
                ws[3] += ka;
            }
        }
        let fallback = src.px[y * w + x];
        let mut o = [0.0f32; 4];
        for c in 0..4 {
            o[c] = if ws[c] > 0.0 { s[c] / ws[c] } else { fallback[c] };
        }
        o
    }))
}

/// Defocus: per-pixel circle of confusion from the Z input (a depth with
/// "Use Z-Buffer", else a blur amount), gathered from neighbours whose
/// bokeh covers the pixel.
pub(super) fn defocus(ctx: &Context, n: &Node, ins: &[Val], t: usize) -> Val {
    let Some(src) = ins[0].image() else { return ins[0].clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return ins[0].clone();
    }
    let z = ins[1].realize(w, h);
    let raw_bm = pf(n, "blur_max", 16.0);
    let blur_max = if raw_bm.is_finite() { raw_bm.max(0.0) } else { 16.0 };
    let fstop = pf(n, "f_stop", 128.0).max(0.5);
    let zscale = pf(n, "z_scale", 1.0);
    let sides: u32 = match pe(n, "bokeh") {
        "OCTAGON" => 8,
        "HEPTAGON" => 7,
        "HEXAGON" => 6,
        "PENTAGON" => 5,
        "SQUARE" => 4,
        "TRIANGLE" => 3,
        _ => 0,
    };
    let rot = pf(n, "angle", 0.0);
    let cam = ctx.camera.unwrap_or(super::CameraInfo { focal_mm: 50.0, sensor_mm: 36.0, focus_m: 10.0 });
    let use_z = pb(n, "use_zbuffer");
    let mut max_r = 0.0f32;
    let mut r_eff = Vec::with_capacity(w * h);
    let mut inv_r2 = Vec::with_capacity(w * h);
    let f_m = cam.focal_mm / 1000.0;
    let s_m = cam.focus_m.max(f_m * 1.001);
    let coc_scale = (f_m / fstop) * f_m / ((s_m - f_m) * (cam.sensor_mm / 1000.0)) * (w as f32 * 0.5);
    for p in &z.px {
        let raw = if use_z {
            let d = if p[0].is_finite() { p[0].max(1e-4) } else { s_m };
            (coc_scale * (d - s_m) / d).abs()
        } else if p[0].is_finite() {
            p[0] * zscale
        } else {
            0.0
        };
        let r = raw.clamp(0.0, blur_max).max(0.5);
        max_r = max_r.max(r);
        r_eff.push(r);
        inv_r2.push(1.0 / (r * r));
    }
    let rr = max_r.ceil().min(blur_max.ceil()) as isize;
    let side = (2 * rr + 1) as usize;
    // Precompute effective polygon radius per (dx, dy) offset once:
    // eliminates sqrt, atan2, rem_euclid, and 2x cos from the inner O(W*H*rr^2) loop!
    let shape_req: Vec<f32> = if sides < 3 {
        let mut v = Vec::with_capacity(side * side);
        for dy in -rr..=rr {
            for dx in -rr..=rr {
                v.push((dx * dx + dy * dy) as f32);
            }
        }
        v
    } else {
        let ext = 2.0 * PI / sides as f32;
        let inv_cos_half = 1.0 / (ext * 0.5).cos();
        let mut v = Vec::with_capacity(side * side);
        for dy in -rr..=rr {
            for dx in -rr..=rr {
                let d = ((dx * dx + dy * dy) as f32).sqrt();
                let a = ((-dy as f32).atan2(dx as f32) - rot).rem_euclid(ext) - ext * 0.5;
                v.push(d * a.cos() * inv_cos_half);
            }
        }
        v
    };
    let is_circle = sides < 3;
    let r_eff_sq: Vec<f32> = if is_circle { r_eff.iter().map(|&r| r * r).collect() } else { Vec::new() };
    Val::img(gen(w, h, t, |x, y| {
        let xi = x as isize;
        let yi = y as isize;
        let dy0 = (-rr).max(-yi);
        let dy1 = rr.min(h as isize - 1 - yi);
        let dx0 = (-rr).max(-xi);
        let dx1 = rr.min(w as isize - 1 - xi);
        let mut s = [0.0f32; 4];
        let mut ws = 0.0f32;
        if is_circle {
            for dy in dy0..=dy1 {
                let row_off = (yi + dy) as usize * w;
                let sh_row = (dy + rr) as usize * side;
                for dx in dx0..=dx1 {
                    let qi = row_off + (xi + dx) as usize;
                    if shape_req[sh_row + (dx + rr) as usize] > r_eff_sq[qi] {
                        continue;
                    }
                    let k = inv_r2[qi];
                    let p = src.px[qi];
                    s[0] += p[0] * k;
                    s[1] += p[1] * k;
                    s[2] += p[2] * k;
                    s[3] += p[3] * k;
                    ws += k;
                }
            }
        } else {
            for dy in dy0..=dy1 {
                let row_off = (yi + dy) as usize * w;
                let sh_row = (dy + rr) as usize * side;
                for dx in dx0..=dx1 {
                    let qi = row_off + (xi + dx) as usize;
                    if shape_req[sh_row + (dx + rr) as usize] > r_eff[qi] {
                        continue;
                    }
                    let k = inv_r2[qi];
                    let p = src.px[qi];
                    s[0] += p[0] * k;
                    s[1] += p[1] * k;
                    s[2] += p[2] * k;
                    s[3] += p[3] * k;
                    ws += k;
                }
            }
        }
        if ws > 0.0 {
            let inv = 1.0 / ws;
            [s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv]
        } else {
            src.px[y * w + x]
        }
    }))
}

pub(super) fn denoise(_n: &Node, ins: &[Val], t: usize) -> Val {
    let Some(src) = ins[0].image() else { return ins[0].clone() };
    let (w, h) = (src.w, src.h);
    let normal = ins[1].realize(w, h).to_image("Normal");
    let albedo = if ins[2].image().is_some() { ins[2].realize(w, h).to_image("Albedo") } else { Buf::new(w, h, [1.0; 4]).to_image("Albedo") };
    let settings = crate::render::DenoiseSettings { threads: t, ..Default::default() };
    let out = crate::render::denoise_images(&src.to_image("Image"), &albedo, &normal, None, &settings);
    Val::img(Buf::from_image(&out))
}

pub(super) fn despeckle(n: &Node, ins: &[Val], t: usize) -> Val {
    let Some(src) = ins[1].image() else { return ins[1].clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return ins[1].clone();
    }
    let fac_img = if ins[0].image().is_some() { Some(ins[0].realize(w, h)) } else { None };
    let fac_single = ins[0].single().map(|p| p[0]).unwrap_or(1.0);
    let th = pf(n, "threshold", 0.5);
    let thn = pf(n, "threshold_neighbor", 0.5);
    let diff = |a: Px, b: Px| (a[0] - b[0]).abs() > th || (a[1] - b[1]).abs() > th || (a[2] - b[2]).abs() > th;
    let cnr = std::f32::consts::FRAC_1_SQRT_2;
    let wtot = 4.0 + 4.0 * cnr;
    let inv_wtot = 1.0 / wtot;
    let mut out = Buf::new(w, h, [0.0; 4]);
    par_rows(&mut out.px, w, t, |y, row| {
        let r0 = &src.px[y.saturating_sub(1) * w..(y.saturating_sub(1) + 1) * w];
        let r1 = &src.px[y * w..(y + 1) * w];
        let r2 = &src.px[(y + 1).min(h - 1) * w..((y + 1).min(h - 1) + 1) * w];
        let fac_row = fac_img.as_ref().map(|fi| &fi.px[y * w..(y + 1) * w]);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let org = r1[x];
            let nbrs = [
                (r0[xm], cnr), (r0[x], 1.0), (r0[xp], cnr),
                (r1[xm], 1.0),               (r1[xp], 1.0),
                (r2[xm], cnr), (r2[x], 1.0), (r2[xp], cnr),
            ];
            let mut mid = [0.0f32; 4];
            let mut ok = [0.0f32; 4];
            let mut wt = 0.0f32;
            for (p, f) in nbrs {
                mid[0] += p[0] * f;
                mid[1] += p[1] * f;
                mid[2] += p[2] * f;
                mid[3] += p[3] * f;
                if diff(p, org) {
                    wt += f;
                    ok[0] += p[0] * f;
                    ok[1] += p[1] * f;
                    ok[2] += p[2] * f;
                    ok[3] += p[3] * f;
                }
            }
            let mid = [mid[0] * inv_wtot, mid[1] * inv_wtot, mid[2] * inv_wtot, mid[3] * inv_wtot];
            row[x] = if wt != 0.0 && wt * inv_wtot > thn && diff(mid, org) {
                let inv_wt = 1.0 / wt;
                let f = fac_row.map_or(fac_single, |fr| fr[x][0]);
                [
                    org[0] + (ok[0] * inv_wt - org[0]) * f,
                    org[1] + (ok[1] * inv_wt - org[1]) * f,
                    org[2] + (ok[2] * inv_wt - org[2]) * f,
                    org[3] + (ok[3] * inv_wt - org[3]) * f,
                ]
            } else {
                org
            };
        }
    });
    Val::img(out)
}

/// Squared Euclidean distance transform (Felzenszwalb) to the nearest seed,
/// with the index of that seed.
pub(super) fn edt(seeds: &[bool], w: usize, h: usize) -> (Vec<f32>, Vec<usize>) {
    if w == 0 || h == 0 {
        return (Vec::new(), Vec::new());
    }
    const INF: f32 = 1e20;
    fn pass(f: &[f32], d: &mut [f32], arg: &mut [usize], v: &mut [usize], z: &mut [f32]) {
        let n = f.len();
        if n == 0 {
            return;
        }
        let mut k = 0usize;
        v[0] = 0;
        z[0] = -INF;
        z[1] = INF;
        for q in 1..n {
            loop {
                let p = v[k];
                let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
                if s <= z[k] && k > 0 {
                    k -= 1;
                    continue;
                }
                if s <= z[k] {
                    v[0] = q;
                    z[0] = -INF;
                    z[1] = INF;
                    break;
                }
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = INF;
                break;
            }
        }
        k = 0;
        for q in 0..n {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let p = v[k];
            let dq = q as f32 - p as f32;
            d[q] = dq * dq + f[p];
            arg[q] = p;
        }
    }
    let max_n = w.max(h);
    let mut v = vec![0usize; max_n];
    let mut z = vec![0f32; max_n + 1];
    let mut col_d = vec![INF; w * h];
    let mut col_arg = vec![0usize; w * h];
    let mut f = vec![0f32; h];
    let mut d = vec![0f32; h];
    let mut a = vec![0usize; h];
    for x in 0..w {
        for y in 0..h {
            f[y] = if seeds[y * w + x] { 0.0 } else { INF };
        }
        pass(&f, &mut d, &mut a, &mut v[..h], &mut z[..=h]);
        for y in 0..h {
            col_d[y * w + x] = d[y];
            col_arg[y * w + x] = a[y];
        }
    }
    let mut out_d = vec![INF; w * h];
    let mut out_i = vec![0usize; w * h];
    let mut d = vec![0f32; w];
    let mut a = vec![0usize; w];
    for y in 0..h {
        pass(&col_d[y * w..(y + 1) * w], &mut d, &mut a, &mut v[..w], &mut z[..=w]);
        let row_base = y * w;
        out_d[row_base..row_base + w].copy_from_slice(&d);
        for x in 0..w {
            let px = a[x];
            out_i[row_base + x] = col_arg[row_base + px] * w + px;
        }
    }
    (out_d, out_i)
}

/// 1D clamped max/min with radius `r` in O(n) via van Herk / Gil-Werman
/// (3 comparisons per sample, independent of `r`).
fn van_herk_1d(inp: &[f32], out: &mut [f32], r: usize, dilate: bool, pad: &mut Vec<f32>, pref: &mut Vec<f32>, suff: &mut Vec<f32>) {
    let n = inp.len();
    if n == 0 {
        return;
    }
    if r == 0 {
        out.copy_from_slice(inp);
        return;
    }
    if r >= n - 1 {
        let m = if dilate {
            inp.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        } else {
            inp.iter().copied().fold(f32::INFINITY, f32::min)
        };
        out.fill(m);
        return;
    }
    let k = 2 * r + 1;
    let m = n + 2 * r;
    pad.resize(m, 0.0);
    pref.resize(m, 0.0);
    suff.resize(m, 0.0);
    pad[..r].fill(inp[0]);
    pad[r..r + n].copy_from_slice(inp);
    pad[r + n..m].fill(inp[n - 1]);
    if dilate {
        for j in 0..m {
            pref[j] = if j % k == 0 { pad[j] } else { pref[j - 1].max(pad[j]) };
        }
        for j in (0..m).rev() {
            suff[j] = if j + 1 == m || (j + 1) % k == 0 { pad[j] } else { suff[j + 1].max(pad[j]) };
        }
        for i in 0..n {
            out[i] = suff[i].max(pref[i + k - 1]);
        }
    } else {
        for j in 0..m {
            pref[j] = if j % k == 0 { pad[j] } else { pref[j - 1].min(pad[j]) };
        }
        for j in (0..m).rev() {
            suff[j] = if j + 1 == m || (j + 1) % k == 0 { pad[j] } else { suff[j + 1].min(pad[j]) };
        }
        for i in 0..n {
            out[i] = suff[i].min(pref[i + k - 1]);
        }
    }
}

fn falloff(kind: &str, x: f32) -> f32 {
    let t = (1.0 - x).clamp(0.0, 1.0);
    match kind {
        "SPHERE" => (1.0 - x * x).max(0.0).sqrt(),
        "ROOT" => t.sqrt(),
        "INVERSE_SQUARE" => t * (2.0 - t),
        "SHARP" => t * t,
        "LINEAR" => t,
        _ => t * t * (3.0 - 2.0 * t),
    }
}

pub(super) fn dilate_erode(n: &Node, v: &Val, t: usize) -> Val {
    let Some(src) = v.image() else { return v.clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return v.clone();
    }
    let d = pi(n, "distance", 0);
    if d == 0 {
        return v.clone();
    }
    let ru = d.unsigned_abs() as usize;
    let r = ru as isize;
    let dilate = d > 0;
    match pe(n, "mode") {
        "STEP" => {
            // Square structuring element: O(W * H) van Herk separable max/min.
            let mut h_out = vec![0.0f32; w * h];
            par_rows(&mut h_out, w, t, |y, row| {
                let mut inp = Vec::with_capacity(w);
                for p in &src.px[y * w..(y + 1) * w] {
                    inp.push(p[0]);
                }
                let (mut pad, mut pref, mut suff) = (Vec::new(), Vec::new(), Vec::new());
                van_herk_1d(&inp, row, ru, dilate, &mut pad, &mut pref, &mut suff);
            });
            // Transpose h_out (h x w) -> (w x h) in cache-friendly tiles, run van Herk, write out.
            let mut trans = vec![0.0f32; w * h];
            const TILE: usize = 32;
            for by in (0..h).step_by(TILE) {
                let ye = (by + TILE).min(h);
                for bx in (0..w).step_by(TILE) {
                    let xe = (bx + TILE).min(w);
                    for y in by..ye {
                        let rb = y * w;
                        for x in bx..xe {
                            trans[x * h + y] = h_out[rb + x];
                        }
                    }
                }
            }
            let mut trans_out = vec![0.0f32; w * h];
            par_rows(&mut trans_out, h, t, |x, col_out| {
                let col_in = &trans[x * h..(x + 1) * h];
                let (mut pad, mut pref, mut suff) = (Vec::new(), Vec::new(), Vec::new());
                van_herk_1d(col_in, col_out, ru, dilate, &mut pad, &mut pref, &mut suff);
            });
            let mut out = Buf::new(w, h, [0.0; 4]);
            par_rows(&mut out.px, w, t, |y, row| {
                for (x, p) in row.iter_mut().enumerate() {
                    *p = f1(trans_out[x * h + y]);
                }
            });
            Val::img(out)
        }
        "FEATHER" => {
            let kind = pe(n, "falloff");
            let rf = r as f32;
            // Precompute circular falloff kernel once (zero sqrt/falloff per pixel).
            let mut kern: Vec<(isize, isize, f32)> = Vec::new();
            for dy in -r..=r {
                for dx in -r..=r {
                    let dist = ((dx * dx + dy * dy) as f32).sqrt();
                    if dist <= rf {
                        kern.push((dx, dy, falloff(kind, dist / rf)));
                    }
                }
            }
            let (w_max, h_max) = ((w - 1) as isize, (h - 1) as isize);
            Val::img(gen(w, h, t, |x, y| {
                let mut m = if dilate { 0.0f32 } else { 1.0f32 };
                for &(dx, dy, fo) in &kern {
                    let qx = (x as isize + dx).clamp(0, w_max) as usize;
                    let qy = (y as isize + dy).clamp(0, h_max) as usize;
                    let s = src.px[qy * w + qx][0];
                    if dilate {
                        m = m.max(s * fo);
                    } else {
                        m = m.min(1.0 - (1.0 - s) * fo);
                    }
                }
                f1(m)
            }))
        }
        mode => {
            let edge = if mode == "THRESHOLD" { pf(n, "edge", 0.0) } else { 0.0 };
            let inside: Vec<bool> = src.px.iter().map(|p| p[0] > 0.5).collect();
            let seeds: Vec<bool> = if dilate { inside } else { inside.iter().map(|b| !b).collect() };
            let (dist, _) = edt(&seeds, w, h);
            let rf = r as f32;
            Val::img(Buf {
                w,
                h,
                px: dist
                    .iter()
                    .map(|d2| {
                        let d = d2.sqrt();
                        let v = if edge > 0.0 { ((rf - d) / edge + 0.5).clamp(0.0, 1.0) } else if d <= rf { 1.0 } else { 0.0 };
                        f1(if dilate { v } else { 1.0 - v })
                    })
                    .collect(),
            })
        }
    }
}

pub(super) fn directional_blur(n: &Node, v: &Val, t: usize) -> Val {
    let Some(src) = v.image() else { return v.clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return v.clone();
    }
    let iters = pi(n, "iterations", 1).clamp(1, 32);
    let steps = 1usize << iters.min(16);
    let itsc = 1.0 / steps as f32;
    let diag = ((w * w + h * h) as f32).sqrt();
    let dist = pf(n, "distance", 0.0) * diag;
    let a = pf(n, "angle", 0.0);
    let (cx, cy) = (pf(n, "center_x", 0.5) * w as f32, (1.0 - pf(n, "center_y", 0.5)) * h as f32);
    let tx = itsc * dist * a.cos();
    let ty = itsc * dist * a.sin();
    let sc = itsc * pf(n, "zoom", 0.0);
    let rot = itsc * pf(n, "spin", 0.0);
    if !dist.is_finite() || !sc.is_finite() || !rot.is_finite() || (dist == 0.0 && sc == 0.0 && rot == 0.0) {
        return v.clone();
    }
    // Hoist per-step trig, inverse scale, and affine offsets out of the pixel loop.
    let step_params: Vec<[f32; 6]> = (0..steps)
        .map(|i| {
            let fi = i as f32;
            let (ss, cs) = (fi * rot).sin_cos();
            let isc = 1.0 / (1.0 + fi * sc);
            let a00 = cs * isc;
            let a01 = ss * isc;
            let bx = -fi * tx;
            let by = fi * ty;
            let ox = cx + cs * bx + ss * by;
            let oy = cy + cs * by - ss * bx;
            [a00, a01, ox, oy, -a01, a00]
        })
        .collect();
    let inv_steps = 1.0 / steps as f32;
    Val::img(gen(w, h, t, |x, y| {
        let dx = x as f32 + 0.5 - cx;
        let dy = y as f32 + 0.5 - cy;
        let mut s = [0.0f32; 4];
        for m in &step_params {
            let sx = m[0] * dx + m[1] * dy + m[2];
            let sy = m[4] * dx + m[5] * dy + m[3];
            let p = src.bilinear_clamped(sx, sy);
            s[0] += p[0];
            s[1] += p[1];
            s[2] += p[2];
            s[3] += p[3];
        }
        [s[0] * inv_steps, s[1] * inv_steps, s[2] * inv_steps, s[3] * inv_steps]
    }))
}

/// The Filter node's 3x3 kernels; edge filters return the gradient
/// magnitude.
pub(super) fn filter3x3(kind: &str, fac: &Val, v: &Val, t: usize) -> Val {
    let Some(src) = v.image() else { return v.clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return v.clone();
    }
    let fac_img = if fac.image().is_some() { Some(fac.realize(w, h)) } else { None };
    let fac_single = fac.single().map(|p| p[0]).unwrap_or(1.0);
    let k: [f32; 9] = match kind {
        "SHARPEN" => [-1.0, -1.0, -1.0, -1.0, 9.0, -1.0, -1.0, -1.0, -1.0],
        "SHARPEN_DIAMOND" => [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0],
        "LAPLACE" => [-0.125, -0.125, -0.125, -0.125, 1.0, -0.125, -0.125, -0.125, -0.125],
        "SOBEL" => [1.0, 2.0, 1.0, 0.0, 0.0, 0.0, -1.0, -2.0, -1.0],
        "PREWITT" => [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0],
        "KIRSCH" => [5.0, 5.0, 5.0, -3.0, 0.0, -3.0, -3.0, -3.0, -3.0],
        "SHADOW" => [1.0, 2.0, 1.0, 0.0, 1.0, 0.0, -1.0, -2.0, -1.0],
        _ => [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0, 2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
    };
    let edge = matches!(kind, "SOBEL" | "PREWITT" | "KIRSCH");
    let mut out = Buf::new(w, h, [0.0; 4]);
    par_rows(&mut out.px, w, t, |y, row| {
        let r0 = &src.px[y.saturating_sub(1) * w..(y.saturating_sub(1) + 1) * w];
        let r1 = &src.px[y * w..(y + 1) * w];
        let r2 = &src.px[(y + 1).min(h - 1) * w..((y + 1).min(h - 1) + 1) * w];
        let fac_row = fac_img.as_ref().map(|fi| &fi.px[y * w..(y + 1) * w]);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let p00 = r0[xm];
            let p01 = r0[x];
            let p02 = r0[xp];
            let p10 = r1[xm];
            let p11 = r1[x];
            let p12 = r1[xp];
            let p20 = r2[xm];
            let p21 = r2[x];
            let p22 = r2[xp];
            let mut a = [0.0f32; 3];
            for c in 0..3 {
                a[c] = p00[c] * k[0] + p01[c] * k[1] + p02[c] * k[2]
                    + p10[c] * k[3] + p11[c] * k[4] + p12[c] * k[5]
                    + p20[c] * k[6] + p21[c] * k[7] + p22[c] * k[8];
            }
            let r = if edge {
                let mut b = [0.0f32; 3];
                for c in 0..3 {
                    b[c] = p00[c] * k[0] + p01[c] * k[3] + p02[c] * k[6]
                        + p10[c] * k[1] + p11[c] * k[4] + p12[c] * k[7]
                        + p20[c] * k[2] + p21[c] * k[5] + p22[c] * k[8];
                }
                [
                    (a[0] * a[0] + b[0] * b[0]).sqrt(),
                    (a[1] * a[1] + b[1] * b[1]).sqrt(),
                    (a[2] * a[2] + b[2] * b[2]).sqrt(),
                ]
            } else {
                a
            };
            let f = fac_row.map_or(fac_single, |fr| fr[x][0]);
            row[x] = [
                p11[0] + (r[0] - p11[0]) * f,
                p11[1] + (r[1] - p11[1]) * f,
                p11[2] + (r[2] - p11[2]) * f,
                p11[3],
            ];
        }
    });
    Val::img(out)
}

/// Inpaint: fill transparent pixels within `distance` of opaque ones with
/// the nearest opaque colour (premultiplied over).
pub(super) fn inpaint(distance: i32, v: &Val) -> Val {
    let Some(src) = v.image() else { return v.clone() };
    if distance <= 0 || src.w == 0 || src.h == 0 {
        return v.clone();
    }
    let (w, h) = (src.w, src.h);
    let seeds: Vec<bool> = src.px.iter().map(|p| p[3] >= 1.0).collect();
    if !seeds.iter().any(|&b| b) {
        return v.clone();
    }
    let (d, near) = edt(&seeds, w, h);
    let lim = (distance as f32).powi(2);
    let px = src
        .px
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if p[3] >= 1.0 || d[i] > lim {
                *p
            } else {
                let q = src.px[near[i]];
                let m = 1.0 - p[3];
                [p[0] + q[0] * m, p[1] + q[1] * m, p[2] + q[2] * m, p[3] + q[3] * m]
            }
        })
        .collect();
    Val::img(Buf { w, h, px })
}

pub(super) fn pixelate(size: usize, v: &Val) -> Val {
    let Some(src) = v.image() else { return v.clone() };
    if size <= 1 || src.w == 0 || src.h == 0 {
        return v.clone();
    }
    let (w, h) = (src.w, src.h);
    let mut out = Buf::new(w, h, [0.0; 4]);
    for by in (0..h).step_by(size) {
        let ye = (by + size).min(h);
        for bx in (0..w).step_by(size) {
            let xe = (bx + size).min(w);
            let mut s = [0.0f32; 4];
            let inv_n = 1.0 / ((ye - by) * (xe - bx)) as f32;
            for y in by..ye {
                for p in &src.px[y * w + bx..y * w + xe] {
                    s[0] += p[0];
                    s[1] += p[1];
                    s[2] += p[2];
                    s[3] += p[3];
                }
            }
            let fill = [s[0] * inv_n, s[1] * inv_n, s[2] * inv_n, s[3] * inv_n];
            for y in by..ye {
                out.px[y * w + bx..y * w + xe].fill(fill);
            }
        }
    }
    Val::img(out)
}

pub(super) fn sun_beams(n: &Node, v: &Val, t: usize) -> Val {
    let Some(src) = v.image() else { return v.clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return v.clone();
    }
    let source = match n.prop("source") {
        Some(crate::nodes::Prop::Vector(s)) => [s[0], s[1]],
        _ => [0.5, 0.5],
    };
    let ray = pf(n, "ray_length", 0.0);
    if !ray.is_finite() || ray <= 0.0 {
        return v.clone();
    }
    let max_dim = w.max(h) as f32;
    let wf = w as f32;
    let hf = h as f32;
    let inv_w = 1.0 / wf;
    let inv_h = 1.0 / hf;
    let inv_ray = 1.0 / ray;
    Val::img(gen(w, h, t, |x, y| {
        let px0 = x as f32 + 0.5;
        let py0 = y as f32 + 0.5;
        let cx = px0 * inv_w;
        let cy = 1.0 - py0 * inv_h;
        let to_x = source[0] - cx;
        let to_y = source[1] - cy;
        let dist = (to_x * to_x + to_y * to_y).sqrt();
        if dist < 1e-6 {
            return src.px[y * w + x];
        }
        let len = dist.min(ray);
        let steps = ((len * max_dim) as usize).max(1);
        let inv_steps = 1.0 / steps as f32;
        let scale = (len / dist) * inv_steps;
        let step_px = to_x * scale * wf;
        let step_py = -to_y * scale * hf;
        let step_k = len * inv_ray * inv_steps;
        let mut px = px0;
        let mut py = py0;
        let mut k = 1.0f32;
        let mut s = [0.0f32; 4];
        for _ in 0..steps {
            let q = src.bilinear_clamped(px, py);
            s[0] += q[0] * k;
            s[1] += q[1] * k;
            s[2] += q[2] * k;
            s[3] += q[3] * k;
            px += step_px;
            py += step_py;
            k -= step_k;
        }
        [s[0] * inv_steps, s[1] * inv_steps, s[2] * inv_steps, s[3] * inv_steps]
    }))
}

/// Classic Kuwahara: the mean of the quadrant with the lowest luminance
/// variance (the anisotropic variant uses the same).
/// Uses O(W * H) 2D summed-area tables (radius-independent) on finite images.
pub(super) fn kuwahara(_n: &Node, ins: &[Val], t: usize) -> Val {
    let Some(src) = ins[0].image() else { return ins[0].clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return ins[0].clone();
    }
    let raw_r = ins[1].as_single()[0];
    let r = if raw_r.is_finite() { raw_r.clamp(0.0, 1e6) as isize } else { 0 };
    if r < 1 {
        return ins[0].clone();
    }
    let all_finite = src.px.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[3].is_finite());
    if !all_finite {
        let r_cap = r.min(w.max(h) as isize);
        return Val::img(gen(w, h, t, |x, y| {
            let mut best = (f32::MAX, src.px[y * w + x]);
            for (qx, qy) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                let mut s = [0.0f32; 4];
                let mut l2 = 0.0f32;
                let mut l1 = 0.0f32;
                let mut n = 0.0f32;
                for j in 0..=r_cap {
                    for i in 0..=r_cap {
                        let p = src.clamped(x as isize + i * qx, y as isize + j * qy);
                        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[3].is_finite()) {
                            continue;
                        }
                        let l = luminance([p[0], p[1], p[2]]);
                        for c in 0..4 {
                            s[c] += p[c];
                        }
                        l1 += l;
                        l2 += l * l;
                        n += 1.0;
                    }
                }
                if n > 0.0 {
                    let var = l2 / n - (l1 / n).powi(2);
                    if var < best.0 {
                        best = (var, s.map(|v| v / n));
                    }
                }
            }
            best.1
        }));
    }
    // Build 6-channel f64 summed-area table: [R, G, B, A, L, L^2].
    let sw = w + 1;
    let mut sat = vec![[0.0f64; 6]; sw * (h + 1)];
    for y in 0..h {
        let mut row_acc = [0.0f64; 6];
        let src_row = &src.px[y * w..(y + 1) * w];
        let prev_sat = y * sw;
        let cur_sat = (y + 1) * sw;
        for x in 0..w {
            let p = src_row[x];
            let l = luminance([p[0], p[1], p[2]]) as f64;
            row_acc[0] += p[0] as f64;
            row_acc[1] += p[1] as f64;
            row_acc[2] += p[2] as f64;
            row_acc[3] += p[3] as f64;
            row_acc[4] += l;
            row_acc[5] += l * l;
            let above = sat[prev_sat + x + 1];
            sat[cur_sat + x + 1] = [
                above[0] + row_acc[0],
                above[1] + row_acc[1],
                above[2] + row_acc[2],
                above[3] + row_acc[3],
                above[4] + row_acc[4],
                above[5] + row_acc[5],
            ];
        }
    }
    let rect = |x0: usize, y0: usize, x1: usize, y1: usize| -> [f64; 6] {
        let a = sat[(y1 + 1) * sw + (x1 + 1)];
        let b = sat[y0 * sw + (x1 + 1)];
        let c = sat[(y1 + 1) * sw + x0];
        let d = sat[y0 * sw + x0];
        [
            a[0] - b[0] - c[0] + d[0],
            a[1] - b[1] - c[1] + d[1],
            a[2] - b[2] - c[2] + d[2],
            a[3] - b[3] - c[3] + d[3],
            a[4] - b[4] - c[4] + d[4],
            a[5] - b[5] - c[5] + d[5],
        ]
    };
    let pix6 = |x: usize, y: usize| -> [f64; 6] {
        let p = src.px[y * w + x];
        let l = luminance([p[0], p[1], p[2]]) as f64;
        [p[0] as f64, p[1] as f64, p[2] as f64, p[3] as f64, l, l * l]
    };
    let (c00, c10, c01, c11) = (pix6(0, 0), pix6(w - 1, 0), pix6(0, h - 1), pix6(w - 1, h - 1));
    let wm = (w - 1) as isize;
    let hm = (h - 1) as isize;
    let n_quad = ((r + 1) as f64) * ((r + 1) as f64);
    let inv_n = 1.0 / n_quad;
    let add_scaled = |acc: &mut [f64; 6], v: [f64; 6], s: f64| {
        for k in 0..6 {
            acc[k] += v[k] * s;
        }
    };
    let box_sum = |x0: isize, y0: isize, x1: isize, y1: isize| -> [f64; 6] {
        if x0 >= 0 && x1 <= wm && y0 >= 0 && y1 <= hm {
            return rect(x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        }
        let cx0 = x0.max(0) as usize;
        let cx1 = x1.min(wm) as usize;
        let cy0 = y0.max(0) as usize;
        let cy1 = y1.min(hm) as usize;
        let lx = (-x0).max(0) as f64;
        let rx = (x1 - wm).max(0) as f64;
        let ty = (-y0).max(0) as f64;
        let by = (y1 - hm).max(0) as f64;
        let mut s = rect(cx0, cy0, cx1, cy1);
        if lx > 0.0 {
            add_scaled(&mut s, rect(0, cy0, 0, cy1), lx);
        }
        if rx > 0.0 {
            add_scaled(&mut s, rect(w - 1, cy0, w - 1, cy1), rx);
        }
        if ty > 0.0 {
            add_scaled(&mut s, rect(cx0, 0, cx1, 0), ty);
        }
        if by > 0.0 {
            add_scaled(&mut s, rect(cx0, h - 1, cx1, h - 1), by);
        }
        if lx > 0.0 && ty > 0.0 {
            add_scaled(&mut s, c00, lx * ty);
        }
        if rx > 0.0 && ty > 0.0 {
            add_scaled(&mut s, c10, rx * ty);
        }
        if lx > 0.0 && by > 0.0 {
            add_scaled(&mut s, c01, lx * by);
        }
        if rx > 0.0 && by > 0.0 {
            add_scaled(&mut s, c11, rx * by);
        }
        s
    };
    Val::img(gen(w, h, t, |x, y| {
        let xi = x as isize;
        let yi = y as isize;
        let quads = [
            (xi - r, yi - r, xi, yi),
            (xi, yi - r, xi + r, yi),
            (xi - r, yi, xi, yi + r),
            (xi, yi, xi + r, yi + r),
        ];
        let mut best_var = f64::MAX;
        let mut best_px = [0.0f32; 4];
        for (x0, y0, x1, y1) in quads {
            let s = box_sum(x0, y0, x1, y1);
            let mean_l = s[4] * inv_n;
            let var = s[5] * inv_n - mean_l * mean_l;
            if var < best_var {
                best_var = var;
                best_px = [
                    (s[0] * inv_n) as f32,
                    (s[1] * inv_n) as f32,
                    (s[2] * inv_n) as f32,
                    (s[3] * inv_n) as f32,
                ];
            }
        }
        best_px
    }))
}

/// Edge anti-aliasing: pixels whose 3x3 luminance contrast exceeds
/// `threshold` blend toward their neighbourhood average.
pub(super) fn antialias(v: &Val, threshold: f32, t: usize) -> Val {
    let Some(src) = v.image() else { return v.clone() };
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 {
        return v.clone();
    }
    let th = if threshold.is_finite() { threshold.max(1e-4) } else { 1e-4 };
    let inv_th = 1.0 / th;
    let mut out = Buf::new(w, h, [0.0; 4]);
    par_rows(&mut out.px, w, t, |y, row| {
        let r0 = &src.px[y.saturating_sub(1) * w..(y.saturating_sub(1) + 1) * w];
        let r1 = &src.px[y * w..(y + 1) * w];
        let r2 = &src.px[(y + 1).min(h - 1) * w..((y + 1).min(h - 1) + 1) * w];
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let c = r1[x];
            let nbrs = [
                (r0[xm], 1.0 / 16.0), (r0[x], 2.0 / 16.0), (r0[xp], 1.0 / 16.0),
                (r1[xm], 2.0 / 16.0), (c,     4.0 / 16.0), (r1[xp], 2.0 / 16.0),
                (r2[xm], 1.0 / 16.0), (r2[x], 2.0 / 16.0), (r2[xp], 1.0 / 16.0),
            ];
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            let mut avg = [0.0f32; 4];
            for (p, k) in nbrs {
                let l = luminance([p[0], p[1], p[2]]).max(p[3] * 0.5);
                lo = lo.min(l);
                hi = hi.max(l);
                avg[0] += p[0] * k;
                avg[1] += p[1] * k;
                avg[2] += p[2] * k;
                avg[3] += p[3] * k;
            }
            let contrast = hi - lo;
            if contrast < th || !contrast.is_finite() {
                row[x] = c;
            } else {
                let f = (contrast * inv_th).min(1.0) * 0.75;
                row[x] = [
                    c[0] + (avg[0] - c[0]) * f,
                    c[1] + (avg[1] - c[1]) * f,
                    c[2] + (avg[2] - c[2]) * f,
                    c[3] + (avg[3] - c[3]) * f,
                ];
            }
        }
    });
    Val::img(out)
}

pub(super) fn normalize(v: &Val) -> Val {
    let Some(src) = v.image() else { return v.clone() };
    if src.w == 0 || src.h == 0 {
        return v.clone();
    }
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for p in &src.px {
        if p[0].abs() <= 10000.0 {
            lo = lo.min(p[0]);
            hi = hi.max(p[0]);
        }
    }
    let range = hi - lo;
    let inv_range = if range != 0.0 && lo <= hi { 1.0 / range } else { 0.0 };
    Val::img(Buf {
        w: src.w,
        h: src.h,
        px: src
            .px
            .iter()
            .map(|p| f1(if inv_range != 0.0 { (p[0] - lo) * inv_range } else { p[0] }))
            .collect(),
    })
}

pub(super) fn levels(n: &Node, v: &Val) -> Vec<Val> {
    let ch = pe(n, "channel");
    let get = |p: &Px| match ch {
        "RED" => p[0],
        "GREEN" => p[1],
        "BLUE" => p[2],
        "LUMINANCE" => luminance([p[0], p[1], p[2]]),
        _ => (p[0] + p[1] + p[2]) / 3.0,
    };
    let single;
    let px: &[Px] = match v {
        Val::Single(p) => {
            single = [*p];
            &single
        }
        Val::Image(b) => &b.px,
    };
    let nn = px.len().max(1) as f32;
    let mean = px.iter().map(get).sum::<f32>() / nn;
    let var = px.iter().map(|p| (get(p) - mean).powi(2)).sum::<f32>() / nn;
    vec![Val::float(mean), Val::float(var.sqrt())]
}

/// Tonemap: Reinhard simple (key/offset/gamma) and R/D Photoreceptor.
pub(super) fn tonemap(n: &Node, v: &Val, t: usize) -> Val {
    let single;
    let px: &[Px] = match v {
        Val::Single(p) => {
            single = [*p];
            &single
        }
        Val::Image(b) => {
            if b.w == 0 || b.h == 0 {
                return v.clone();
            }
            &b.px
        }
    };
    let np = px.len().max(1) as f32;
    if pe(n, "tonemap_type") == "RH_SIMPLE" {
        let mut lsum = 0.0f32;
        for p in px {
            let l = luminance([p[0], p[1], p[2]]);
            let lv = if l.is_finite() { l.max(0.0) } else { 0.0 };
            lsum += (lv + 1e-5).ln();
        }
        let geo = (lsum / np).exp();
        let key = pf(n, "key", 0.18);
        let scale = if geo != 0.0 { key / geo } else { 0.0 };
        let off = pf(n, "offset", 1.0);
        let ig = 1.0 / pf(n, "gamma", 1.0).max(1e-6);
        let apply = |p: Px| -> Px {
            let mut o = p;
            for c in 0..3 {
                let s = p[c] * scale;
                let d = s + off;
                let val = if d != 0.0 { s / d } else { 0.0 };
                o[c] = if val > 0.0 { val.powf(ig) } else { val };
            }
            o
        };
        match v {
            Val::Single(p) => Val::Single(apply(*p)),
            Val::Image(b) => {
                let mut o = Buf::new(b.w, b.h, [0.0; 4]);
                par_rows(&mut o.px, b.w, t, |y, row| {
                    for (dst, &src_p) in row.iter_mut().zip(&b.px[y * b.w..(y + 1) * b.w]) {
                        *dst = apply(src_p);
                    }
                });
                Val::img(o)
            }
        }
    } else {
        let (mut lsum, mut lav, mut maxl, mut minl) = (0.0f32, 0.0f32, f32::MIN, f32::MAX);
        let mut cav = [0.0f32; 3];
        for p in px {
            let p0 = if p[0].is_finite() { p[0] } else { 0.0 };
            let p1 = if p[1].is_finite() { p[1] } else { 0.0 };
            let p2 = if p[2].is_finite() { p[2] } else { 0.0 };
            let l = luminance([p0, p1, p2]);
            lav += l;
            cav[0] += p0;
            cav[1] += p1;
            cav[2] += p2;
            let ll = (l.max(0.0) + 1e-5).ln();
            lsum += ll;
            maxl = maxl.max(ll);
            minl = minl.min(ll);
        }
        lav /= np;
        let cav = [cav[0] / np, cav[1] / np, cav[2] / np];
        let avl = lsum / np;
        let auto_key = if maxl > minl { (maxl - avl) / (maxl - minl) } else { 1.0 };
        let f = (-pf(n, "intensity", 0.0)).exp();
        let m = {
            let m = pf(n, "contrast", 0.0);
            if m > 0.0 {
                m
            } else {
                0.3 + 0.7 * auto_key.powf(1.4)
            }
        };
        let ic = 1.0 - pf(n, "correction", 0.0);
        let ia = 1.0 - pf(n, "adaptation", 1.0);
        let ig = [
            cav[0] + ic * (lav - cav[0]),
            cav[1] + ic * (lav - cav[1]),
            cav[2] + ic * (lav - cav[2]),
        ];
        let apply = |p: Px| -> Px {
            let l = luminance([p[0], p[1], p[2]]);
            let mut o = p;
            for c in 0..3 {
                let il = p[c] + ic * (l - p[c]);
                let ia_ = il + ia * (ig[c] - il);
                let d = p[c] + (f * ia_).max(0.0).powf(m);
                o[c] = if d != 0.0 { p[c] / d } else { 0.0 };
            }
            o
        };
        match v {
            Val::Single(p) => Val::Single(apply(*p)),
            Val::Image(b) => {
                let mut o = Buf::new(b.w, b.h, [0.0; 4]);
                par_rows(&mut o.px, b.w, t, |y, row| {
                    for (dst, &src_p) in row.iter_mut().zip(&b.px[y * b.w..(y + 1) * b.w]) {
                        *dst = apply(src_p);
                    }
                });
                Val::img(o)
            }
        }
    }
}

#[inline]
fn argmax3(c: Px) -> [usize; 3] {
    let mut i = [0usize, 1, 2];
    if c[i[0]].total_cmp(&c[i[1]]).is_lt() {
        i.swap(0, 1);
    }
    if c[i[1]].total_cmp(&c[i[2]]).is_lt() {
        i.swap(1, 2);
    }
    if c[i[0]].total_cmp(&c[i[1]]).is_lt() {
        i.swap(0, 1);
    }
    i
}

/// Keying: screen-colour matte with pre-blur, clipping (except on edges),
/// garbage/core mattes, despill and post-blur; outputs Image, Matte, Edges.
pub(super) fn keying(n: &Node, ins: &[Val], t: usize) -> Vec<Val> {
    let Some((w, h)) = super::domain(ins, &[0]) else {
        return vec![ins[0].clone(), Val::float(1.0), Val::float(0.0)];
    };
    if w == 0 || h == 0 {
        return vec![Val::img(Buf::new(w, h, [0.0; 4])), Val::img(Buf::new(w, h, [1.0; 4])), Val::img(Buf::new(w, h, [0.0; 4]))];
    }
    let mut img = (*ins[0].realize(w, h)).clone();
    let key_img = if ins[1].image().is_some() { Some(ins[1].realize(w, h)) } else { None };
    let key_single = ins[1].single().unwrap_or([0.0; 4]);
    let garbage_img = if ins[2].image().is_some() { Some(ins[2].realize(w, h)) } else { None };
    let garbage_single = ins[2].single().map(|p| p[0]).unwrap_or(0.0);
    let core_img = if ins[3].image().is_some() { Some(ins[3].realize(w, h)) } else { None };
    let core_single = ins[3].single().map(|p| p[0]).unwrap_or(0.0);
    let screen_balance = pf(n, "screen_balance", 0.5);
    let blur_pre = pi(n, "blur_pre", 0);
    let saturation = |c: Px, am: [usize; 3], bal: f32| {
        let wa = c[am[1]] * bal + c[am[2]] * (1.0 - bal);
        (c[am[0]] - wa) * (1.0 - wa).abs()
    };
    let blurred_pre;
    let chroma_src: &Buf = if blur_pre > 0 {
        blurred_pre = gaussian(&img, blur_pre as f32, t);
        &blurred_pre
    } else {
        &img
    };
    let mut matte = vec![0.0f32; w * h];
    if let Some(kimg) = &key_img {
        par_rows(&mut matte, w, t, |y, row| {
            let base = y * w;
            for x in 0..w {
                let k = kimg.px[base + x];
                let am = argmax3(k);
                let ks = saturation(k, am, screen_balance);
                let cs = saturation(chroma_src.px[base + x], am, screen_balance);
                row[x] = if ks.abs() < 1e-9 { 1.0 } else { 1.0 - (cs / ks).clamp(0.0, 1.0) };
            }
        });
    } else {
        let am = argmax3(key_single);
        let ks = saturation(key_single, am, screen_balance);
        let inv_ks = if ks.abs() < 1e-9 { 0.0 } else { 1.0 / ks };
        par_rows(&mut matte, w, t, |y, row| {
            let src_row = &chroma_src.px[y * w..(y + 1) * w];
            if inv_ks == 0.0 {
                row.fill(1.0);
            } else {
                for (m, &p) in row.iter_mut().zip(src_row) {
                    let cs = saturation(p, am, screen_balance);
                    *m = 1.0 - (cs * inv_ks).clamp(0.0, 1.0);
                }
            }
        });
    }
    let radius = pi(n, "edge_kernel_radius", 3).max(0) as isize;
    let tol = pf(n, "edge_kernel_tolerance", 0.1);
    let (black, white) = (pf(n, "clip_black", 0.0), pf(n, "clip_white", 1.0));
    let mut edges = vec![0.0f32; w * h];
    let tot = (2 * radius + 1) * (2 * radius + 1);
    let thresh_cnt = (0.1 * tot as f32).ceil() as isize;
    let (w_max, h_max) = ((w - 1) as isize, (h - 1) as isize);
    let ru = radius as usize;
    let interior_start = ru.min(w);
    let interior_end = w.saturating_sub(ru).max(interior_start);
    par_rows(&mut edges, w, t, |y, row| {
        for x in 0..w {
            let m = matte[y * w + x];
            let mut cnt = 0isize;
            let interior = x >= interior_start && x < interior_end;
            'outer: for dy in -radius..=radius {
                let qy = (y as isize + dy).clamp(0, h_max) as usize;
                let mrow = &matte[qy * w..(qy + 1) * w];
                if interior {
                    for &mv in &mrow[x - ru..=x + ru] {
                        if (mv - m).abs() > tol {
                            cnt += 1;
                            if cnt >= thresh_cnt {
                                break 'outer;
                            }
                        }
                    }
                } else {
                    for dx in -radius..=radius {
                        let qx = (x as isize + dx).clamp(0, w_max) as usize;
                        if (mrow[qx] - m).abs() > tol {
                            cnt += 1;
                            if cnt >= thresh_cnt {
                                break 'outer;
                            }
                        }
                    }
                }
            }
            row[x] = if cnt >= thresh_cnt { 1.0 } else { 0.0 };
        }
    });
    let do_clip = black > 0.0 || white < 1.0;
    let inv_bw = if white > black { 1.0 / (white - black) } else { 0.0 };
    for i in 0..w * h {
        if edges[i] == 0.0 && do_clip {
            matte[i] = if white > black { ((matte[i] - black) * inv_bw).clamp(0.0, 1.0) } else { (matte[i] > black) as i32 as f32 };
        }
        let g = garbage_img.as_ref().map_or(garbage_single, |gi| gi.px[i][0]);
        let co = core_img.as_ref().map_or(core_single, |ci| ci.px[i][0]);
        matte[i] *= 1.0 - g;
        matte[i] = matte[i].max(co);
    }
    let dilate = pi(n, "dilate_distance", 0);
    if dilate != 0 {
        let mut dn = n.clone();
        dn.set_prop("mode", crate::nodes::Prop::Enum("STEP".into()));
        dn.set_prop("distance", crate::nodes::Prop::Int(dilate));
        if let Some(b) = dilate_erode(&dn, &Val::img(Buf { w, h, px: matte.iter().map(|v| f1(*v)).collect() }), t).image() {
            matte = b.px.iter().map(|p| p[0]).collect();
        }
    }
    let blur_post = pi(n, "blur_post", 0);
    if blur_post > 0 {
        let b = gaussian(&Buf { w, h, px: matte.iter().map(|v| f1(*v)).collect() }, blur_post as f32, t);
        matte = b.px.iter().map(|p| p[0]).collect();
    }
    let despill = pf(n, "despill_factor", 1.0);
    let dbal = pf(n, "despill_balance", 0.5);
    let am_single = argmax3(key_single);
    par_rows(&mut img.px, w, t, |y, row| {
        let base = y * w;
        for (x, p) in row.iter_mut().enumerate() {
            let i = base + x;
            let am = key_img.as_ref().map_or(am_single, |ki| argmax3(ki.px[i]));
            let wa = p[am[1]] * dbal + p[am[2]] * (1.0 - dbal);
            let amount = (p[am[0]] - wa) * despill;
            if amount > 0.0 {
                p[am[0]] -= amount;
            }
            let m = matte[i];
            p[0] *= m;
            p[1] *= m;
            p[2] *= m;
            p[3] *= m;
        }
    });
    vec![Val::img(img), Val::img(Buf { w, h, px: matte.iter().map(|v| f1(*v)).collect() }), Val::img(Buf { w, h, px: edges.iter().map(|v| f1(*v)).collect() })]
}

/// Double Edge Mask: a gradient from the inner mask's edge (1) to the
/// outer mask's edge (0).
pub(super) fn double_edge_mask(n: &Node, ins: &[Val]) -> Val {
    let Some((w, h)) = super::domain(ins, &[]) else {
        return Val::float(if ins[0].as_single()[0] > 0.0 { 1.0 } else { 0.0 });
    };
    if w == 0 || h == 0 {
        return Val::img(Buf::new(w, h, [0.0; 4]));
    }
    let inner = ins[0].realize(w, h);
    let outer = ins[1].realize(w, h);
    let adjacent_only = pe(n, "inner_mode") == "ADJACENT_ONLY";
    let keep_in = pe(n, "edge_mode") == "KEEP_IN";
    let mut inner_edge = vec![false; w * h];
    let mut outer_edge = vec![false; w * h];
    let mut has_inner = false;
    let mut has_outer = false;
    for y in 0..h {
        let rb = y * w;
        let border_y = y == 0 || y + 1 == h;
        for x in 0..w {
            let i = rb + x;
            let in_here = inner.px[i][0] > 0.0;
            if in_here {
                let mut edge = false;
                if x > 0 && inner.px[i - 1][0] <= 0.0 && (!adjacent_only || outer.px[i - 1][0] > 0.0) {
                    edge = true;
                } else if x + 1 < w && inner.px[i + 1][0] <= 0.0 && (!adjacent_only || outer.px[i + 1][0] > 0.0) {
                    edge = true;
                } else if y > 0 && inner.px[i - w][0] <= 0.0 && (!adjacent_only || outer.px[i - w][0] > 0.0) {
                    edge = true;
                } else if y + 1 < h && inner.px[i + w][0] <= 0.0 && (!adjacent_only || outer.px[i + w][0] > 0.0) {
                    edge = true;
                }
                inner_edge[i] = edge;
                has_inner |= edge;
            } else if outer.px[i][0] > 0.0 {
                let border = border_y || x == 0 || x + 1 == w;
                let edge = (keep_in && border)
                    || (x > 0 && outer.px[i - 1][0] <= 0.0)
                    || (x + 1 < w && outer.px[i + 1][0] <= 0.0)
                    || (y > 0 && outer.px[i - w][0] <= 0.0)
                    || (y + 1 < h && outer.px[i + w][0] <= 0.0);
                outer_edge[i] = edge;
                has_outer |= edge;
            }
        }
    }
    let (di, _) = edt(&inner_edge, w, h);
    let (dout, _) = edt(&outer_edge, w, h);
    let px = (0..w * h)
        .map(|i| {
            let v = if inner.px[i][0] > 0.0 {
                1.0
            } else if outer.px[i][0] > 0.0 && has_inner {
                if !has_outer {
                    1.0
                } else {
                    let (a, b) = (di[i].sqrt(), dout[i].sqrt());
                    if a + b > 0.0 { b / (a + b) } else { 0.0 }
                }
            } else {
                0.0
            };
            f1(v)
        })
        .collect();
    Val::img(Buf { w, h, px })
}
