// SPDX-License-Identifier: GPL-3.0-only
//! Spatial image filters: blur, unsharp mask, and pixelate.

use alloc::vec;
use alloc::vec::Vec;
use crate::blend::{pack_argb, split_argb};
use crate::selection::SelectionMask;

/// Largest `radius` where `255 * (2 * radius + 1)` fits in `u32`.
const MAX_U32_BOX_RADIUS: usize = (u32::MAX as usize / 255 - 1) / 2;

/// Maximum kernel radius matching the historical `gaussian_blur` bound.
const MAX_GAUSS_RADIUS: usize = 256;

/// Crossover `sigma` above which `gaussian_blur` uses 3-pass rounded box blur.
const GAUSS_BOX_SIGMA_THRESHOLD: f32 = 4.0;

/// Largest kernel radius produced on the small-sigma Q16 path (`ceil(4.0 * 3.0)`).
const MAX_SMALL_GAUSS_RADIUS: usize = 12;

/// Computes exact `ceil(2^64 / window_size)` for `window_size >= 2`.
///
/// For any `window_size` in `2..=16_843_009` and `sum` in `0..=256 * window_size`,
/// `sum * recip = q * 2^64 + (rem * 2^64 + sum * e) / window_size` with `0 <= e < window_size`.
/// Since `256 * window_size * (window_size - 1) < 2^64`, `((sum * recip) >> 64) == sum / window_size`.
#[inline(always)]
fn box_recip(window_size: u32) -> u64 {
    debug_assert!(window_size >= 2);
    (((1u128 << 64) + (window_size as u128 - 1)) / (window_size as u128)) as u64
}

#[inline(always)]
fn div_window(sum: u32, recip: u64) -> u8 {
    (((sum as u64) as u128 * (recip as u128)) >> 64) as u8
}

fn box_blur_horiz<const ROUND: bool>(
    src: &[u32],
    dst: &mut [u32],
    width: usize,
    height: usize,
    radius: usize,
    window_size: u32,
    recip: u64,
) {
    let bias = if ROUND { window_size / 2 } else { 0 };
    let left_count = (radius + 1) as u32;
    let right_count = (radius + 1).saturating_sub(width) as u32;
    let mid_end = width.min(radius + 1);
    let win_usize = window_size as usize;

    for y in 0..height {
        let row_offset = y * width;
        let row = &src[row_offset..row_offset + width];
        let dst_row = &mut dst[row_offset..row_offset + width];

        let (fa, fr, fg, fb) = split_argb(row[0]);
        let mut sa = bias + fa as u32 * left_count;
        let mut sr = bias + fr as u32 * left_count;
        let mut sg = bias + fg as u32 * left_count;
        let mut sb = bias + fb as u32 * left_count;

        for &p in &row[1..mid_end] {
            let (a, r, g, b) = split_argb(p);
            sa += a as u32;
            sr += r as u32;
            sg += g as u32;
            sb += b as u32;
        }
        let (la_end, lr_end, lg_end, lb_end) = split_argb(row[width - 1]);
        if right_count > 0 {
            sa += la_end as u32 * right_count;
            sr += lr_end as u32 * right_count;
            sg += lg_end as u32 * right_count;
            sb += lb_end as u32 * right_count;
        }

        if width > win_usize {
            // Left edge: left tap clamped to row[0], right tap in-bounds.
            for (out_p, &rp) in dst_row[..radius].iter_mut().zip(&row[radius + 1..win_usize]) {
                *out_p = pack_argb(
                    div_window(sa, recip),
                    div_window(sr, recip),
                    div_window(sg, recip),
                    div_window(sb, recip),
                );
                let (ra, rr, rg, rb) = split_argb(rp);
                sa = sa - fa as u32 + ra as u32;
                sr = sr - fr as u32 + rr as u32;
                sg = sg - fg as u32 + rg as u32;
                sb = sb - fb as u32 + rb as u32;
            }

            // Interior: neither tap clamped, zero bounds checks.
            let interior_len = width - win_usize;
            for ((out_p, &lp), &rp) in dst_row[radius..radius + interior_len]
                .iter_mut()
                .zip(&row[..interior_len])
                .zip(&row[win_usize..width])
            {
                *out_p = pack_argb(
                    div_window(sa, recip),
                    div_window(sr, recip),
                    div_window(sg, recip),
                    div_window(sb, recip),
                );
                let (la, lr, lg, lb) = split_argb(lp);
                let (ra, rr, rg, rb) = split_argb(rp);
                sa = sa - la as u32 + ra as u32;
                sr = sr - lr as u32 + rr as u32;
                sg = sg - lg as u32 + rg as u32;
                sb = sb - lb as u32 + rb as u32;
            }

            // Right edge: left tap in-bounds, right tap clamped to row[width - 1].
            for (out_p, &lp) in dst_row[width - radius - 1..width - 1]
                .iter_mut()
                .zip(&row[interior_len..width - radius - 1])
            {
                *out_p = pack_argb(
                    div_window(sa, recip),
                    div_window(sr, recip),
                    div_window(sg, recip),
                    div_window(sb, recip),
                );
                let (la, lr, lg, lb) = split_argb(lp);
                sa = sa - la as u32 + la_end as u32;
                sr = sr - lr as u32 + lr_end as u32;
                sg = sg - lg as u32 + lg_end as u32;
                sb = sb - lb as u32 + lb_end as u32;
            }

            dst_row[width - 1] = pack_argb(
                div_window(sa, recip),
                div_window(sr, recip),
                div_window(sg, recip),
                div_window(sb, recip),
            );
        } else {
            for x in 0..width {
                dst_row[x] = pack_argb(
                    div_window(sa, recip),
                    div_window(sr, recip),
                    div_window(sg, recip),
                    div_window(sb, recip),
                );
                if x + 1 == width {
                    break;
                }
                let left_x = x.saturating_sub(radius);
                let right_x = x.saturating_add(radius).saturating_add(1).min(width - 1);
                let (la, lr, lg, lb) = split_argb(row[left_x]);
                let (ra, rr, rg, rb) = split_argb(row[right_x]);
                sa = sa - la as u32 + ra as u32;
                sr = sr - lr as u32 + rr as u32;
                sg = sg - lg as u32 + rg as u32;
                sb = sb - lb as u32 + rb as u32;
            }
        }
    }
}

fn box_blur_vert<const ROUND: bool>(
    src: &[u32],
    dst: &mut [u32],
    col_acc: &mut [[u32; 4]],
    width: usize,
    height: usize,
    radius: usize,
    window_size: u32,
    recip: u64,
) {
    let bias = if ROUND { window_size / 2 } else { 0 };
    let top_count = (radius + 1) as u32;
    let first_row = &src[..width];

    for (acc, &p) in col_acc.iter_mut().zip(first_row.iter()) {
        let (a, r, g, b) = split_argb(p);
        acc[0] = bias + a as u32 * top_count;
        acc[1] = bias + r as u32 * top_count;
        acc[2] = bias + g as u32 * top_count;
        acc[3] = bias + b as u32 * top_count;
    }

    let mid_end = height.min(radius + 1);
    for y in 1..mid_end {
        let row = &src[y * width..(y + 1) * width];
        for (acc, &p) in col_acc.iter_mut().zip(row.iter()) {
            let (a, r, g, b) = split_argb(p);
            acc[0] += a as u32;
            acc[1] += r as u32;
            acc[2] += g as u32;
            acc[3] += b as u32;
        }
    }

    if radius + 1 > height {
        let tail_count = (radius + 1 - height) as u32;
        let last_row = &src[(height - 1) * width..height * width];
        for (acc, &p) in col_acc.iter_mut().zip(last_row.iter()) {
            let (a, r, g, b) = split_argb(p);
            acc[0] += a as u32 * tail_count;
            acc[1] += r as u32 * tail_count;
            acc[2] += g as u32 * tail_count;
            acc[3] += b as u32 * tail_count;
        }
    }

    for y in 0..height {
        let dst_row = &mut dst[y * width..(y + 1) * width];
        if y + 1 == height {
            for (out_p, acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                *out_p = pack_argb(
                    div_window(acc[0], recip),
                    div_window(acc[1], recip),
                    div_window(acc[2], recip),
                    div_window(acc[3], recip),
                );
            }
            break;
        }

        let top_y = y.saturating_sub(radius);
        let bot_y = y.saturating_add(radius).saturating_add(1).min(height - 1);
        let top_row = &src[top_y * width..(top_y + 1) * width];
        let bot_row = &src[bot_y * width..(bot_y + 1) * width];

        for (((out_p, acc), &tp), &bp) in dst_row
            .iter_mut()
            .zip(col_acc.iter_mut())
            .zip(top_row.iter())
            .zip(bot_row.iter())
        {
            *out_p = pack_argb(
                div_window(acc[0], recip),
                div_window(acc[1], recip),
                div_window(acc[2], recip),
                div_window(acc[3], recip),
            );
            let (ta, tr, tg, tb) = split_argb(tp);
            let (ba, br, bg, bb) = split_argb(bp);
            acc[0] = acc[0] - ta as u32 + ba as u32;
            acc[1] = acc[1] - tr as u32 + br as u32;
            acc[2] = acc[2] - tg as u32 + bg as u32;
            acc[3] = acc[3] - tb as u32 + bb as u32;
        }
    }
}

/// Overflow-proof fallback for pathological radii exceeding `MAX_U32_BOX_RADIUS`.
#[cold]
fn box_blur_u128(pixels: &[u32], width: usize, height: usize, radius: usize) -> Vec<u32> {
    let len = width * height;
    let mut temp = vec![0u32; len];
    let mut out = vec![0u32; len];
    let mut col_acc = vec![[0u128; 4]; width];
    let window_size = (radius as u128) * 2 + 1;
    let left_count = radius as u128 + 1;
    let right_count_h = left_count.saturating_sub(width as u128);
    let mid_end_h = width.min(radius.saturating_add(1));

    for y in 0..height {
        let row_offset = y * width;
        let row = &pixels[row_offset..row_offset + width];
        let dst_row = &mut temp[row_offset..row_offset + width];
        let (fa, fr, fg, fb) = split_argb(row[0]);
        let mut sa = fa as u128 * left_count;
        let mut sr = fr as u128 * left_count;
        let mut sg = fg as u128 * left_count;
        let mut sb = fb as u128 * left_count;
        for &p in &row[1..mid_end_h] {
            let (a, r, g, b) = split_argb(p);
            sa += a as u128;
            sr += r as u128;
            sg += g as u128;
            sb += b as u128;
        }
        if right_count_h > 0 {
            let (ea, er, eg, eb) = split_argb(row[width - 1]);
            sa += ea as u128 * right_count_h;
            sr += er as u128 * right_count_h;
            sg += eg as u128 * right_count_h;
            sb += eb as u128 * right_count_h;
        }
        for x in 0..width {
            dst_row[x] = pack_argb(
                (sa / window_size) as u8,
                (sr / window_size) as u8,
                (sg / window_size) as u8,
                (sb / window_size) as u8,
            );
            if x + 1 == width {
                break;
            }
            let (la, lr, lg, lb) = split_argb(row[x.saturating_sub(radius)]);
            let (ra, rr, rg, rb) = split_argb(row[x.saturating_add(radius).saturating_add(1).min(width - 1)]);
            sa = sa - la as u128 + ra as u128;
            sr = sr - lr as u128 + rr as u128;
            sg = sg - lg as u128 + rg as u128;
            sb = sb - lb as u128 + rb as u128;
        }
    }

    let first_row = &temp[..width];
    for (acc, &p) in col_acc.iter_mut().zip(first_row.iter()) {
        let (a, r, g, b) = split_argb(p);
        acc[0] = a as u128 * left_count;
        acc[1] = r as u128 * left_count;
        acc[2] = g as u128 * left_count;
        acc[3] = b as u128 * left_count;
    }
    let mid_end_v = height.min(radius.saturating_add(1));
    for y in 1..mid_end_v {
        let row = &temp[y * width..(y + 1) * width];
        for (acc, &p) in col_acc.iter_mut().zip(row.iter()) {
            let (a, r, g, b) = split_argb(p);
            acc[0] += a as u128;
            acc[1] += r as u128;
            acc[2] += g as u128;
            acc[3] += b as u128;
        }
    }
    let right_count_v = left_count.saturating_sub(height as u128);
    if right_count_v > 0 {
        let last_row = &temp[(height - 1) * width..height * width];
        for (acc, &p) in col_acc.iter_mut().zip(last_row.iter()) {
            let (a, r, g, b) = split_argb(p);
            acc[0] += a as u128 * right_count_v;
            acc[1] += r as u128 * right_count_v;
            acc[2] += g as u128 * right_count_v;
            acc[3] += b as u128 * right_count_v;
        }
    }
    for y in 0..height {
        let dst_row = &mut out[y * width..(y + 1) * width];
        if y + 1 == height {
            for (out_p, acc) in dst_row.iter_mut().zip(col_acc.iter()) {
                *out_p = pack_argb(
                    (acc[0] / window_size) as u8,
                    (acc[1] / window_size) as u8,
                    (acc[2] / window_size) as u8,
                    (acc[3] / window_size) as u8,
                );
            }
            break;
        }
        let top_row = &temp[y.saturating_sub(radius) * width..][..width];
        let bot_row = &temp[y.saturating_add(radius).saturating_add(1).min(height - 1) * width..][..width];
        for (((out_p, acc), &tp), &bp) in dst_row
            .iter_mut()
            .zip(col_acc.iter_mut())
            .zip(top_row.iter())
            .zip(bot_row.iter())
        {
            *out_p = pack_argb(
                (acc[0] / window_size) as u8,
                (acc[1] / window_size) as u8,
                (acc[2] / window_size) as u8,
                (acc[3] / window_size) as u8,
            );
            let (ta, tr, tg, tb) = split_argb(tp);
            let (ba, br, bg, bb) = split_argb(bp);
            acc[0] = acc[0] - ta as u128 + ba as u128;
            acc[1] = acc[1] - tr as u128 + br as u128;
            acc[2] = acc[2] - tg as u128 + bg as u128;
            acc[3] = acc[3] - tb as u128 + bb as u128;
        }
    }

    out
}

/// Applies a 2-pass separable box blur.
pub fn box_blur(pixels: &[u32], width: usize, height: usize, radius: usize) -> Vec<u32> {
    let Some(len) = width.checked_mul(height) else {
        return pixels.to_vec();
    };
    if radius == 0 || width == 0 || height == 0 || pixels.len() < len {
        return pixels.to_vec();
    }
    if radius > MAX_U32_BOX_RADIUS {
        return box_blur_u128(pixels, width, height, radius);
    }

    let window_size = (2 * radius + 1) as u32;
    let recip = box_recip(window_size);
    let mut temp = vec![0u32; len];
    let mut out = vec![0u32; len];
    let mut col_acc = vec![[0u32; 4]; width];

    box_blur_horiz::<false>(pixels, &mut temp, width, height, radius, window_size, recip);
    box_blur_vert::<false>(&temp, &mut out, &mut col_acc, width, height, radius, window_size, recip);

    out
}

/// Computes optimal 3-pass box blur radii approximating a Gaussian with `sigma`.
fn kovesi_box_radii(sigma: f32, max_radius: usize) -> [usize; 3] {
    let s_cap = (sigma as f64).min(max_radius as f64 * 1.5);
    let w_ideal = libm::sqrt(4.0 * s_cap * s_cap + 1.0);
    let mut wl = libm::floor(w_ideal) as usize;
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1);
    }
    if wl < 1 {
        wl = 1;
    }
    let wu = wl + 2;
    let wl_f = wl as f64;
    let m_ideal =
        (12.0 * s_cap * s_cap - 3.0 * wl_f * wl_f - 12.0 * wl_f - 9.0) / (-4.0 * wl_f - 4.0);
    let m = (libm::round(m_ideal) as isize).clamp(0, 3) as usize;
    let rl = (wl / 2).clamp(1, max_radius);
    let ru = (wu / 2).clamp(1, max_radius);
    [
        if m > 0 { rl } else { ru },
        if m > 1 { rl } else { ru },
        if m > 2 { rl } else { ru },
    ]
}

/// Applies a separable Q16 symmetric Gaussian blur for small `sigma <= 4.0`.
fn gaussian_blur_q16(pixels: &[u32], width: usize, height: usize, sigma: f32) -> Vec<u32> {
    let len = width * height;
    let max_radius = width.max(height).min(MAX_GAUSS_RADIUS);
    let mut radius = (libm::ceilf(sigma * 3.0) as usize).clamp(1, max_radius.min(MAX_SMALL_GAUSS_RADIUS));

    let two_sigma_sq = 2.0 * sigma * sigma;
    let mut weights_f = [0.0f32; MAX_SMALL_GAUSS_RADIUS + 1];
    weights_f[0] = 1.0;
    let mut sum = 1.0f32;
    for k in 1..=radius {
        let kf = k as f32;
        let w = libm::expf(-(kf * kf) / two_sigma_sq);
        weights_f[k] = w;
        sum += 2.0 * w;
    }

    let mut q = [0u32; MAX_SMALL_GAUSS_RADIUS + 1];
    let scale = 65536.0 / sum;
    let mut side_sum = 0u32;
    for k in 1..=radius {
        let wq = libm::roundf(weights_f[k] * scale) as u32;
        q[k] = wq;
        side_sum += wq;
    }
    while radius > 0 && q[radius] == 0 {
        radius -= 1;
    }
    if radius == 0 {
        return pixels.to_vec();
    }
    // Absorb the tiny rounding residual into the center tap so sum(kernel) == 65536 exactly.
    let q0 = 65536u32 - 2 * side_sum;
    let half = 32768u32;

    let mut temp = vec![0u32; len];
    let mut out = vec![0u32; len];
    let mut row_acc = vec![[0u32; 4]; width];
    let side_q = &q[1..=radius];

    // Row-major horizontal pass: unit-stride k-outer loops keep `row` and `row_acc` in L1D
    // and let LLVM auto-vectorize the folded symmetric interior adds/muls.
    for y in 0..height {
        let row_offset = y * width;
        let row = &pixels[row_offset..row_offset + width];
        let dst_row = &mut temp[row_offset..row_offset + width];

        for (acc, &p) in row_acc.iter_mut().zip(row.iter()) {
            let (a, r, g, b) = split_argb(p);
            acc[0] = half + a as u32 * q0;
            acc[1] = half + r as u32 * q0;
            acc[2] = half + g as u32 * q0;
            acc[3] = half + b as u32 * q0;
        }
        for (i, &wk) in side_q.iter().enumerate() {
            let k = i + 1;
            if width > 2 * k {
                let interior_len = width - 2 * k;
                for x in 0..k {
                    let (la, lr, lg, lb) = split_argb(row[0]);
                    let (ra, rr, rg, rb) = split_argb(row[x + k]);
                    let acc = &mut row_acc[x];
                    acc[0] += (la as u32 + ra as u32) * wk;
                    acc[1] += (lr as u32 + rr as u32) * wk;
                    acc[2] += (lg as u32 + rg as u32) * wk;
                    acc[3] += (lb as u32 + rb as u32) * wk;
                }
                for ((acc, &lp), &rp) in row_acc[k..k + interior_len]
                    .iter_mut()
                    .zip(&row[..interior_len])
                    .zip(&row[2 * k..width])
                {
                    let (la, lr, lg, lb) = split_argb(lp);
                    let (ra, rr, rg, rb) = split_argb(rp);
                    acc[0] += (la as u32 + ra as u32) * wk;
                    acc[1] += (lr as u32 + rr as u32) * wk;
                    acc[2] += (lg as u32 + rg as u32) * wk;
                    acc[3] += (lb as u32 + rb as u32) * wk;
                }
                for x in k + interior_len..width {
                    let (la, lr, lg, lb) = split_argb(row[x - k]);
                    let (ra, rr, rg, rb) = split_argb(row[width - 1]);
                    let acc = &mut row_acc[x];
                    acc[0] += (la as u32 + ra as u32) * wk;
                    acc[1] += (lr as u32 + rr as u32) * wk;
                    acc[2] += (lg as u32 + rg as u32) * wk;
                    acc[3] += (lb as u32 + rb as u32) * wk;
                }
            } else {
                for x in 0..width {
                    let (la, lr, lg, lb) = split_argb(row[x.saturating_sub(k)]);
                    let (ra, rr, rg, rb) = split_argb(row[(x + k).min(width - 1)]);
                    let acc = &mut row_acc[x];
                    acc[0] += (la as u32 + ra as u32) * wk;
                    acc[1] += (lr as u32 + rr as u32) * wk;
                    acc[2] += (lg as u32 + rg as u32) * wk;
                    acc[3] += (lb as u32 + rb as u32) * wk;
                }
            }
        }
        for (out_p, acc) in dst_row.iter_mut().zip(row_acc.iter()) {
            *out_p = pack_argb(
                (acc[0] >> 16) as u8,
                (acc[1] >> 16) as u8,
                (acc[2] >> 16) as u8,
                (acc[3] >> 16) as u8,
            );
        }
    }

    // Row-major vertical pass with folded symmetric rows.
    for y in 0..height {
        let center_row = &temp[y * width..(y + 1) * width];
        for (acc, &p) in row_acc.iter_mut().zip(center_row.iter()) {
            let (a, r, g, b) = split_argb(p);
            acc[0] = half + a as u32 * q0;
            acc[1] = half + r as u32 * q0;
            acc[2] = half + g as u32 * q0;
            acc[3] = half + b as u32 * q0;
        }
        for (i, &wk) in side_q.iter().enumerate() {
            let k = i + 1;
            let top_y = y.saturating_sub(k);
            let bot_y = (y + k).min(height - 1);
            let top_row = &temp[top_y * width..(top_y + 1) * width];
            let bot_row = &temp[bot_y * width..(bot_y + 1) * width];
            for ((acc, &tp), &bp) in row_acc.iter_mut().zip(top_row.iter()).zip(bot_row.iter()) {
                let (ta, tr, tg, tb) = split_argb(tp);
                let (ba, br, bg, bb) = split_argb(bp);
                acc[0] += (ta as u32 + ba as u32) * wk;
                acc[1] += (tr as u32 + br as u32) * wk;
                acc[2] += (tg as u32 + bg as u32) * wk;
                acc[3] += (tb as u32 + bb as u32) * wk;
            }
        }
        let dst_row = &mut out[y * width..(y + 1) * width];
        for (out_p, acc) in dst_row.iter_mut().zip(row_acc.iter()) {
            *out_p = pack_argb(
                (acc[0] >> 16) as u8,
                (acc[1] >> 16) as u8,
                (acc[2] >> 16) as u8,
                (acc[3] >> 16) as u8,
            );
        }
    }

    out
}

/// Applies a 2-pass separable Gaussian blur with standard deviation `sigma`.
///
/// Uses an exact Q16 symmetric row-major kernel for `sigma <= 4.0` and an
/// O(W*H) 3-pass rounded sliding box blur (Kovesi/Wells widths) for larger `sigma`.
pub fn gaussian_blur(pixels: &[u32], width: usize, height: usize, sigma: f32) -> Vec<u32> {
    let Some(len) = width.checked_mul(height) else {
        return pixels.to_vec();
    };
    if !sigma.is_finite() || sigma <= 0.1 || width == 0 || height == 0 || pixels.len() < len {
        return pixels.to_vec();
    }

    if sigma <= GAUSS_BOX_SIGMA_THRESHOLD {
        return gaussian_blur_q16(pixels, width, height, sigma);
    }

    let max_radius = width.max(height).min(MAX_GAUSS_RADIUS);
    let radii = kovesi_box_radii(sigma, max_radius);
    let mut buf_a = vec![0u32; len];
    let mut buf_b = vec![0u32; len];
    let mut col_acc = vec![[0u32; 4]; width];

    for (pass, &r) in radii.iter().enumerate() {
        let window_size = (2 * r + 1) as u32;
        let recip = box_recip(window_size);
        let src: &[u32] = if pass == 0 { pixels } else { &buf_a };
        box_blur_horiz::<true>(src, &mut buf_b, width, height, r, window_size, recip);
        box_blur_vert::<true>(&buf_b, &mut buf_a, &mut col_acc, width, height, r, window_size, recip);
    }

    buf_a
}

/// Applies unsharp mask sharpening: original + amount * (original - blurred).
pub fn unsharp_mask(
    pixels: &[u32],
    width: usize,
    height: usize,
    sigma: f32,
    amount: f32,
    threshold: u8,
) -> Vec<u32> {
    if !sigma.is_finite() || !amount.is_finite() || width == 0 || height == 0 || pixels.len() < width * height {
        return pixels.to_vec();
    }
    let blurred = gaussian_blur(pixels, width, height, sigma);
    let mut out = vec![0u32; pixels.len()];

    for i in 0..pixels.len() {
        let (oa, or, og, ob) = split_argb(pixels[i]);
        let (_ba, br, bg, bb) = split_argb(blurred[i]);

        let sharpen = |orig: u8, blur: u8| -> u8 {
            let diff = orig as f32 - blur as f32;
            if libm::fabsf(diff) >= threshold as f32 {
                libm::roundf(orig as f32 + amount * diff).clamp(0.0, 255.0) as u8
            } else {
                orig
            }
        };

        out[i] = pack_argb(oa, sharpen(or, br), sharpen(og, bg), sharpen(ob, bb));
    }
    out
}

/// Downsamples the image in blocks of `block_size` x `block_size` filled with average color.
pub fn pixelate(pixels: &[u32], width: usize, height: usize, block_size: usize) -> Vec<u32> {
    if block_size <= 1 || width == 0 || height == 0 || pixels.len() < width * height {
        return pixels.to_vec();
    }

    let mut out = vec![0u32; width * height];
    let bs = block_size;

    for by in (0..height).step_by(bs) {
        let ey = (by + bs).min(height);
        for bx in (0..width).step_by(bs) {
            let ex = (bx + bs).min(width);

            let mut sa: u32 = 0;
            let mut sr: u32 = 0;
            let mut sg: u32 = 0;
            let mut sb: u32 = 0;
            let mut count: u32 = 0;

            for y in by..ey {
                let row_offset = y * width;
                for x in bx..ex {
                    let (a, r, g, b) = split_argb(pixels[row_offset + x]);
                    sa += a as u32;
                    sr += r as u32;
                    sg += g as u32;
                    sb += b as u32;
                    count += 1;
                }
            }

            if count > 0 {
                let avg = pack_argb(
                    (sa / count) as u8,
                    (sr / count) as u8,
                    (sg / count) as u8,
                    (sb / count) as u8,
                );
                for y in by..ey {
                    let row_offset = y * width;
                    for x in bx..ex {
                        out[row_offset + x] = avg;
                    }
                }
            }
        }
    }

    out
}

/// Blends filtered pixels back into destination based on optional selection mask.
pub fn blend_with_mask(
    original: &[u32],
    filtered: &[u32],
    out: &mut [u32],
    width: usize,
    mask: Option<&SelectionMask>,
) {
    if width == 0 {
        return;
    }
    for (i, (&orig, &filt)) in original.iter().zip(filtered.iter()).enumerate() {
        let (x, y) = (i % width, i / width);
        let weight = match mask {
            Some(m) => m.sample(x, y),
            None => 255,
        };

        if weight == 0 {
            out[i] = orig;
        } else if weight == 255 {
            out[i] = filt;
        } else {
            let (oa, or, og, ob) = split_argb(orig);
            let (fa, fr, fg, fb) = split_argb(filt);
            let w = weight as f32 / 255.0;
            out[i] = pack_argb(
                libm::roundf(oa as f32 + w * (fa as f32 - oa as f32)) as u8,
                libm::roundf(or as f32 + w * (fr as f32 - or as f32)) as u8,
                libm::roundf(og as f32 + w * (fg as f32 - og as f32)) as u8,
                libm::roundf(ob as f32 + w * (fb as f32 - ob as f32)) as u8,
            );
        }
    }
}

/// 3x3 Sharpen filter.
pub fn sharpen(pixels: &[u32], width: usize, height: usize) -> Vec<u32> {
    if width == 0 || height == 0 || pixels.len() < width * height {
        return pixels.to_vec();
    }
    let mut out = pixels.to_vec();
    for y in 0..height {
        let row_offset = y * width;
        let y_prev = y.saturating_sub(1);
        let y_next = (y + 1).min(height - 1);
        for x in 0..width {
            let x_prev = x.saturating_sub(1);
            let x_next = (x + 1).min(width - 1);

            let (ca, cr, cg, cb) = split_argb(pixels[row_offset + x]);
            let (_, tr, tg, tb) = split_argb(pixels[y_prev * width + x]);
            let (_, br, bg, bb) = split_argb(pixels[y_next * width + x]);
            let (_, lr, lg, lb) = split_argb(pixels[row_offset + x_prev]);
            let (_, rr, rg, rb) = split_argb(pixels[row_offset + x_next]);

            let calc = |c: u8, t: u8, b: u8, l: u8, r: u8| -> u8 {
                let v = 5 * (c as i32) - (t as i32) - (b as i32) - (l as i32) - (r as i32);
                v.clamp(0, 255) as u8
            };

            out[row_offset + x] = pack_argb(
                ca,
                calc(cr, tr, br, lr, rr),
                calc(cg, tg, bg, lg, rg),
                calc(cb, tb, bb, lb, rb),
            );
        }
    }
    out
}

/// 3x3 Emboss filter with 128 neutral bias.
pub fn emboss(pixels: &[u32], width: usize, height: usize) -> Vec<u32> {
    if width == 0 || height == 0 || pixels.len() < width * height {
        return pixels.to_vec();
    }
    let mut out = pixels.to_vec();
    for y in 0..height {
        let row_offset = y * width;
        let y_prev = y.saturating_sub(1);
        let y_next = (y + 1).min(height - 1);
        for x in 0..width {
            let x_prev = x.saturating_sub(1);
            let x_next = (x + 1).min(width - 1);

            let (ca, _, _, _) = split_argb(pixels[row_offset + x]);
            let (_, tr, tg, tb) = split_argb(pixels[y_prev * width + x_prev]);
            let (_, br, bg, bb) = split_argb(pixels[y_next * width + x_next]);

            let calc = |tl: u8, br: u8| -> u8 {
                let v = (tl as i32) - (br as i32) + 128;
                v.clamp(0, 255) as u8
            };

            out[row_offset + x] = pack_argb(ca, calc(tr, br), calc(tg, bg), calc(tb, bb));
        }
    }
    out
}

/// 3x3 Edge detect (Laplacian filter).
pub fn edge_detect(pixels: &[u32], width: usize, height: usize) -> Vec<u32> {
    if width == 0 || height == 0 || pixels.len() < width * height {
        return pixels.to_vec();
    }
    let mut out = pixels.to_vec();
    for y in 0..height {
        let row_offset = y * width;
        let y_prev = y.saturating_sub(1);
        let y_next = (y + 1).min(height - 1);
        for x in 0..width {
            let x_prev = x.saturating_sub(1);
            let x_next = (x + 1).min(width - 1);

            let (ca, cr, cg, cb) = split_argb(pixels[row_offset + x]);
            let (_, tr, tg, tb) = split_argb(pixels[y_prev * width + x]);
            let (_, br, bg, bb) = split_argb(pixels[y_next * width + x]);
            let (_, lr, lg, lb) = split_argb(pixels[row_offset + x_prev]);
            let (_, rr, rg, rb) = split_argb(pixels[row_offset + x_next]);
            let (_, tlr, tlg, tlb) = split_argb(pixels[y_prev * width + x_prev]);
            let (_, trr, trg, trb) = split_argb(pixels[y_prev * width + x_next]);
            let (_, blr, blg, blb) = split_argb(pixels[y_next * width + x_prev]);
            let (_, brr, brg, brb) = split_argb(pixels[y_next * width + x_next]);

            let calc = |c: u8, t: u8, b: u8, l: u8, r: u8, tl: u8, tr: u8, bl: u8, br_val: u8| -> u8 {
                let sum = 8 * (c as i32)
                    - (t as i32)
                    - (b as i32)
                    - (l as i32)
                    - (r as i32)
                    - (tl as i32)
                    - (tr as i32)
                    - (bl as i32)
                    - (br_val as i32);
                sum.clamp(0, 255) as u8
            };

            out[row_offset + x] = pack_argb(
                ca,
                calc(cr, tr, br, lr, rr, tlr, trr, blr, brr),
                calc(cg, tg, bg, lg, rg, tlg, trg, blg, brg),
                calc(cb, tb, bb, lb, rb, tlb, trb, blb, brb),
            );
        }
    }
    out
}

/// Non-destructive filter specification for layer filter stacks.
#[derive(Clone, Debug, PartialEq)]
pub enum FilterSpec {
    BoxBlur { radius: u8 },
    GaussianBlur { radius: u8 },
    Sharpen { amount_pct: u8 },
    Emboss,
    EdgeDetect,
    Posterize { levels: u8 },
    Sepia { intensity_pct: u8 },
    Invert,
    HueSaturation { hue_deg: i16, saturation_pct: i16, lightness_pct: i16 },
    Curves(crate::adjust::CurvesAdjustment),
}

impl FilterSpec {
    pub fn name(&self) -> &'static str {
        match self {
            FilterSpec::BoxBlur { .. } => "Box Blur",
            FilterSpec::GaussianBlur { .. } => "Gaussian Blur",
            FilterSpec::Sharpen { .. } => "Sharpen",
            FilterSpec::Emboss => "Emboss",
            FilterSpec::EdgeDetect => "Edge Detect",
            FilterSpec::Posterize { .. } => "Posterize",
            FilterSpec::Sepia { .. } => "Sepia",
            FilterSpec::Invert => "Invert",
            FilterSpec::HueSaturation { .. } => "Hue/Saturation",
            FilterSpec::Curves(..) => "Curves",
        }
    }

    pub fn apply(&self, pixels: &mut [u32], width: usize, height: usize) {
        if width == 0 || height == 0 || pixels.len() < width * height {
            return;
        }

        match self {
            FilterSpec::BoxBlur { radius } => {
                if *radius > 0 {
                    let res = box_blur(pixels, width, height, *radius as usize);
                    pixels.copy_from_slice(&res);
                }
            }
            FilterSpec::GaussianBlur { radius } => {
                if *radius > 0 {
                    let sigma = (*radius as f32 * 0.8).max(0.5);
                    let res = gaussian_blur(pixels, width, height, sigma);
                    pixels.copy_from_slice(&res);
                }
            }
            FilterSpec::Sharpen { amount_pct } => {
                if *amount_pct > 0 {
                    let res = sharpen(pixels, width, height);
                    if *amount_pct >= 100 {
                        pixels.copy_from_slice(&res);
                    } else {
                        let w = *amount_pct as f32 / 100.0;
                        for i in 0..pixels.len() {
                            let (oa, or, og, ob) = split_argb(pixels[i]);
                            let (_, sr, sg, sb) = split_argb(res[i]);
                            let nr = (or as f32 + w * (sr as f32 - or as f32)).clamp(0.0, 255.0) as u8;
                            let ng = (og as f32 + w * (sg as f32 - og as f32)).clamp(0.0, 255.0) as u8;
                            let nb = (ob as f32 + w * (sb as f32 - ob as f32)).clamp(0.0, 255.0) as u8;
                            pixels[i] = pack_argb(oa, nr, ng, nb);
                        }
                    }
                }
            }
            FilterSpec::Emboss => {
                let res = emboss(pixels, width, height);
                pixels.copy_from_slice(&res);
            }
            FilterSpec::EdgeDetect => {
                let res = edge_detect(pixels, width, height);
                pixels.copy_from_slice(&res);
            }
            FilterSpec::Posterize { levels } => {
                let adj = crate::adjust::AdjustmentKind::Posterize { levels: *levels };
                for p in pixels.iter_mut() {
                    *p = adj.apply_pixel(*p);
                }
            }
            FilterSpec::Sepia { intensity_pct } => {
                let adj = crate::adjust::AdjustmentKind::Sepia;
                if *intensity_pct >= 100 {
                    for p in pixels.iter_mut() {
                        *p = adj.apply_pixel(*p);
                    }
                } else {
                    let w = *intensity_pct as f32 / 100.0;
                    for p in pixels.iter_mut() {
                        let (oa, or, og, ob) = split_argb(*p);
                        let (_, sr, sg, sb) = split_argb(adj.apply_pixel(*p));
                        let nr = (or as f32 + w * (sr as f32 - or as f32)).clamp(0.0, 255.0) as u8;
                        let ng = (og as f32 + w * (sg as f32 - og as f32)).clamp(0.0, 255.0) as u8;
                        let nb = (ob as f32 + w * (sb as f32 - ob as f32)).clamp(0.0, 255.0) as u8;
                        *p = pack_argb(oa, nr, ng, nb);
                    }
                }
            }
            FilterSpec::Invert => {
                let adj = crate::adjust::AdjustmentKind::Invert;
                for p in pixels.iter_mut() {
                    *p = adj.apply_pixel(*p);
                }
            }
            FilterSpec::HueSaturation { hue_deg, saturation_pct, lightness_pct } => {
                let hs = crate::adjust::HueSatAdjustment::new(*hue_deg, *saturation_pct, *lightness_pct);
                for p in pixels.iter_mut() {
                    *p = hs.apply_pixel(*p);
                }
            }
            FilterSpec::Curves(curves) => {
                let (lut_m, lut_r, lut_g, lut_b) = curves.build_all_luts();
                for p in pixels.iter_mut() {
                    *p = crate::adjust::CurvesAdjustment::apply_with_luts(
                        *p, &lut_m, &lut_r, &lut_g, &lut_b,
                    );
                }
            }
        }
    }
}

/// Individual node in a layer's non-destructive filter stack.
#[derive(Clone, Debug, PartialEq)]
pub struct FilterNode {
    pub enabled: bool,
    pub spec: FilterSpec,
}

impl FilterNode {
    pub fn new(spec: FilterSpec) -> Self {
        Self { enabled: true, spec }
    }
}

pub type FilterStack = Vec<FilterNode>;

/// Evaluates all enabled filter nodes in a filter stack sequentially on an image buffer.
pub fn apply_filter_stack(stack: &[FilterNode], pixels: &mut [u32], width: usize, height: usize) {
    for node in stack {
        if node.enabled {
            node.spec.apply(pixels, width, height);
        }
    }
}

