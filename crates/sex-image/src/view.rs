// SPDX-License-Identifier: GPL-3.0-only
//! Looking at a decoded picture: quarter turns, zoom steps and a panned window onto a
//! picture larger than the screen, plus which file names are pictures at all.
//!
//! Pure functions over `0xAARRGGBB` pixel slices, with no allocation the caller does
//! not hand in, so a viewer can reuse one scratch buffer for every frame of an
//! animation and the host tests can check each pixel's destination.

/// Macro-tile edge length (pixels, multiple of 4) for 90°/270° rotation.
/// Each `32 × 32` macro-tile fits cleanly in L1d (128-byte cache lines on both
/// source and destination), while `4 × 4` in-register micro-blocks turn every
/// load and store into contiguous 16-byte operations with zero stack scratch.
const ROTATE_TILE: usize = 32;

/// Stack-allocated X-LUT strip width for `view_into`: `2048 × 2 B = 4 KiB`,
/// covering 1080p (`1920 px`) in a single pass with zero heap allocation.
const VIEW_LUT_U16: usize = 2048;

/// Fallback stack strip width when `w > 65536`: `512 × 8 B = 4 KiB`.
const VIEW_LUT_USIZE: usize = 512;

/// Writes `src` (`w` by `h`) turned clockwise by `turns` quarter turns into `dst`, and
/// returns the new width and height. `dst` must hold `w * h` pixels.
pub fn rotate_into(src: &[u32], (w, h): (usize, usize), turns: u8, dst: &mut [u32]) -> (usize, usize) {
    let turns = turns % 4;
    let (ow, oh) = if turns % 2 == 1 { (h, w) } else { (w, h) };
    let Some(n) = w.checked_mul(h) else {
        return (0, 0);
    };
    if n == 0 {
        return (ow, oh);
    }
    let src = &src[..n];
    let dst = &mut dst[..n];
    match turns {
        0 => dst.copy_from_slice(src),
        1 => rotate_90_cw(src, w, h, dst),
        2 => crate::simd::reverse_u32s(src, dst),
        _ => rotate_270_cw(src, w, h, dst),
    }
    (ow, oh)
}

/// 90° clockwise: `(x, y) -> (h - 1 - y, x)` with `ow = h`, `oh = w`.
fn rotate_90_cw(src: &[u32], w: usize, h: usize, dst: &mut [u32]) {
    let w4 = w & !3;
    let h4 = h & !3;

    // Cache-tiled 32×32 macro-blocks composed of 8×4 in-register transposes
    // (32-byte contiguous store pairs per destination row, zero stack scratch).
    // Iterating `ty` outer streams `src` horizontally (avoiding power-of-2
    // column-stride L1 set conflicts on widths like 2048).
    let mut ty = 0;
    while ty < h4 {
        let ty_end = (ty + ROTATE_TILE).min(h4);
        let mut tx = 0;
        while tx < w4 {
            let tx_end = (tx + ROTATE_TILE).min(w4);
            let dst_band = &mut dst[tx * h..tx_end * h];
            let mut y = ty;
            while y + 8 <= ty_end {
                let dst_x = h - y - 8;
                crate::simd::rotate_90_cw_strip8(
                    &src[y * w + tx..y * w + tx_end],
                    &src[(y + 1) * w + tx..(y + 1) * w + tx_end],
                    &src[(y + 2) * w + tx..(y + 2) * w + tx_end],
                    &src[(y + 3) * w + tx..(y + 3) * w + tx_end],
                    &src[(y + 4) * w + tx..(y + 4) * w + tx_end],
                    &src[(y + 5) * w + tx..(y + 5) * w + tx_end],
                    &src[(y + 6) * w + tx..(y + 6) * w + tx_end],
                    &src[(y + 7) * w + tx..(y + 7) * w + tx_end],
                    dst_band,
                    h,
                    dst_x,
                );
                y += 8;
            }
            while y < ty_end {
                let dst_x = h - y - 4;
                crate::simd::rotate_90_cw_strip4(
                    &src[y * w + tx..y * w + tx_end],
                    &src[(y + 1) * w + tx..(y + 1) * w + tx_end],
                    &src[(y + 2) * w + tx..(y + 2) * w + tx_end],
                    &src[(y + 3) * w + tx..(y + 3) * w + tx_end],
                    dst_band,
                    h,
                    dst_x,
                );
                y += 4;
            }
            tx = tx_end;
        }
        ty = ty_end;
    }

    // Remainder right columns (`w4..w`, all `0..h`).
    for y in 0..h {
        let nx = h - 1 - y;
        for x in w4..w {
            dst[x * h + nx] = src[y * w + x];
        }
    }
    // Remainder bottom rows (`h4..h`, columns `0..w4`).
    for y in h4..h {
        let nx = h - 1 - y;
        let srow = &src[y * w..y * w + w4];
        for (x, &px) in srow.iter().enumerate() {
            dst[x * h + nx] = px;
        }
    }
}

/// 270° clockwise (90° counter-clockwise): `(x, y) -> (y, w - 1 - x)` with `ow = h`, `oh = w`.
fn rotate_270_cw(src: &[u32], w: usize, h: usize, dst: &mut [u32]) {
    let w4 = w & !3;
    let h4 = h & !3;

    // Cache-tiled 32×32 macro-blocks composed of 8×4 in-register transposes
    // (32-byte contiguous store pairs per destination row, zero stack scratch).
    // Iterating `ty` outer streams `src` horizontally (avoiding power-of-2
    // column-stride L1 set conflicts on widths like 2048).
    let mut ty = 0;
    while ty < h4 {
        let ty_end = (ty + ROTATE_TILE).min(h4);
        let mut tx = 0;
        while tx < w4 {
            let tx_end = (tx + ROTATE_TILE).min(w4);
            let dst_row_base = w - tx_end;
            let dst_band = &mut dst[dst_row_base * h..(w - tx) * h];
            let mut y = ty;
            while y + 8 <= ty_end {
                crate::simd::rotate_270_cw_strip8(
                    &src[y * w + tx..y * w + tx_end],
                    &src[(y + 1) * w + tx..(y + 1) * w + tx_end],
                    &src[(y + 2) * w + tx..(y + 2) * w + tx_end],
                    &src[(y + 3) * w + tx..(y + 3) * w + tx_end],
                    &src[(y + 4) * w + tx..(y + 4) * w + tx_end],
                    &src[(y + 5) * w + tx..(y + 5) * w + tx_end],
                    &src[(y + 6) * w + tx..(y + 6) * w + tx_end],
                    &src[(y + 7) * w + tx..(y + 7) * w + tx_end],
                    dst_band,
                    h,
                    y,
                );
                y += 8;
            }
            while y < ty_end {
                crate::simd::rotate_270_cw_strip4(
                    &src[y * w + tx..y * w + tx_end],
                    &src[(y + 1) * w + tx..(y + 1) * w + tx_end],
                    &src[(y + 2) * w + tx..(y + 2) * w + tx_end],
                    &src[(y + 3) * w + tx..(y + 3) * w + tx_end],
                    dst_band,
                    h,
                    y,
                );
                y += 4;
            }
            tx = tx_end;
        }
        ty = ty_end;
    }

    // Remainder right columns (`w4..w`, all `0..h`).
    for y in 0..h {
        for x in w4..w {
            dst[(w - 1 - x) * h + y] = src[y * w + x];
        }
    }
    // Remainder bottom rows (`h4..h`, columns `0..w4`).
    for y in h4..h {
        let srow = &src[y * w..y * w + w4];
        for (x, &px) in srow.iter().enumerate() {
            dst[(w - 1 - x) * h + y] = px;
        }
    }
}

/// The steps + and - walk, in percent.
const LADDER: [u32; 14] = [10, 25, 33, 50, 67, 75, 100, 125, 150, 200, 300, 400, 600, 800];

/// The percentage at which a `w` by `h` picture fits an `aw` by `ah` area: 100 when it
/// already fits (pictures are never enlarged to fit), otherwise the tighter ratio.
pub fn fit_percent((w, h): (usize, usize), (aw, ah): (usize, usize)) -> u32 {
    if w <= aw && h <= ah { return 100; }
    let by_w = (aw as u128) * 100 / (w.max(1) as u128);
    let by_h = (ah as u128) * 100 / (h.max(1) as u128);
    by_w.min(by_h).clamp(1, u32::MAX as u128) as u32
}

/// The next zoom step above `pct`.
pub fn zoom_in(pct: u32) -> u32 { LADDER.iter().copied().find(|p| *p > pct).unwrap_or(LADDER[LADDER.len() - 1]) }

/// The next zoom step below `pct`.
pub fn zoom_out(pct: u32) -> u32 { LADDER.iter().rev().copied().find(|p| *p < pct).unwrap_or(LADDER[0]) }

/// The picture's size at `pct` percent, at least one pixel each way.
pub fn scaled((w, h): (usize, usize), pct: u32) -> (usize, usize) {
    let sw = ((w as u128) * (pct as u128) / 100).clamp(1, usize::MAX as u128) as usize;
    let sh = ((h as u128) * (pct as u128) / 100).clamp(1, usize::MAX as u128) as usize;
    (sw, sh)
}

/// Keeps a pan offset (the scaled picture's pixel at the area's top left) inside the
/// picture: no further than its far edge less the area, and none on an axis that fits.
pub fn clamp_pan(pan: (isize, isize), (sw, sh): (usize, usize), (aw, ah): (usize, usize)) -> (usize, usize) {
    let most = |s: usize, a: usize| s.saturating_sub(a).min(isize::MAX as usize) as isize;
    (pan.0.clamp(0, most(sw, aw)) as usize, pan.1.clamp(0, most(sh, ah)) as usize)
}

#[inline(always)]
fn sample_coord(pos: usize, src_dim: usize, scaled_dim: usize, max_coord: usize) -> usize {
    if pos >= scaled_dim {
        max_coord
    } else {
        (((pos as u128) * (src_dim as u128)) / (scaled_dim as u128)).min(max_coord as u128) as usize
    }
}

/// Draws the part of `src` (`w` by `h`) at `pct` percent that an `aw` by `ah` area
/// shows from `pan` (from [`clamp_pan`]) into `out`, nearest pixel, rows `ow` wide.
/// Returns the size drawn (`ow`, `oh`): the area, or less where the picture is smaller.
pub fn view_into(src: &[u32], (w, h): (usize, usize), pct: u32, pan: (usize, usize), out: &mut [u32], (aw, ah): (usize, usize)) -> (usize, usize) {
    if w == 0 || h == 0 {
        return (0, 0);
    }
    let (sw, sh) = scaled((w, h), pct);
    let (ow, oh) = (sw.min(aw), sh.min(ah));
    if ow == 0 || oh == 0 {
        return (ow, oh);
    }
    let out = &mut out[..ow * oh];
    let max_x = w - 1;
    let max_y = h - 1;

    // 1:1 horizontal scale fast path: direct row slice copies (plus clamped tail if unclamped pan).
    if sw == w {
        let copy_w = w.saturating_sub(pan.0).min(ow);
        let mut prev_sy = usize::MAX;
        for oy in 0..oh {
            let sy = sample_coord(pan.1.saturating_add(oy), h, sh, max_y);
            if oy > 0 && sy == prev_sy {
                let (head, tail) = out.split_at_mut(oy * ow);
                tail[..ow].copy_from_slice(&head[(oy - 1) * ow..oy * ow]);
                continue;
            }
            prev_sy = sy;
            let row = &src[sy * w..sy * w + w];
            let dst_row = &mut out[oy * ow..oy * ow + ow];
            if copy_w > 0 {
                dst_row[..copy_w].copy_from_slice(&row[pan.0..pan.0 + copy_w]);
            }
            if copy_w < ow {
                dst_row[copy_w..].fill(row[max_x]);
            }
        }
        return (ow, oh);
    }

    // Exact 3/4 horizontal scale (`pct == 75`, `sw * 4 == w * 3`): streaming 16->12 SIMD shuffle.
    if sw.checked_mul(4) == w.checked_mul(3) {
        let lead = ((3 - (pan.0 % 3)) % 3).min(ow);
        let s0 = (pan.0.saturating_add(lead) / 3).saturating_mul(4);
        let groups = ((ow - lead) / 12).min(w.saturating_sub(s0) / 16);
        let body_end = lead + groups * 12;
        let mut prev_sy = usize::MAX;
        for oy in 0..oh {
            let sy = sample_coord(pan.1.saturating_add(oy), h, sh, max_y);
            if oy > 0 && sy == prev_sy {
                let (head, tail) = out.split_at_mut(oy * ow);
                tail[..ow].copy_from_slice(&head[(oy - 1) * ow..oy * ow]);
                continue;
            }
            prev_sy = sy;
            let row = &src[sy * w..sy * w + w];
            let dst_row = &mut out[oy * ow..oy * ow + ow];
            for ox in 0..lead {
                dst_row[ox] = row[sample_coord(pan.0.saturating_add(ox), w, sw, max_x)];
            }
            if groups > 0 {
                crate::simd::resample_row_3_of_4(
                    &row[s0..s0 + groups * 16],
                    &mut dst_row[lead..body_end],
                );
            }
            for ox in body_end..ow {
                dst_row[ox] = row[sample_coord(pan.0.saturating_add(ox), w, sw, max_x)];
            }
        }
        return (ow, oh);
    }

    // Exact 3/2 horizontal scale (`pct == 150`, `sw * 2 == w * 3`): streaming 8->12 SIMD shuffle.
    if sw.checked_mul(2) == w.checked_mul(3) {
        let lead = ((3 - (pan.0 % 3)) % 3).min(ow);
        let s0 = (pan.0.saturating_add(lead) / 3).saturating_mul(2);
        let groups = ((ow - lead) / 12).min(w.saturating_sub(s0) / 8);
        let body_end = lead + groups * 12;
        let mut prev_sy = usize::MAX;
        for oy in 0..oh {
            let sy = sample_coord(pan.1.saturating_add(oy), h, sh, max_y);
            if oy > 0 && sy == prev_sy {
                let (head, tail) = out.split_at_mut(oy * ow);
                tail[..ow].copy_from_slice(&head[(oy - 1) * ow..oy * ow]);
                continue;
            }
            prev_sy = sy;
            let row = &src[sy * w..sy * w + w];
            let dst_row = &mut out[oy * ow..oy * ow + ow];
            for ox in 0..lead {
                dst_row[ox] = row[sample_coord(pan.0.saturating_add(ox), w, sw, max_x)];
            }
            if groups > 0 {
                crate::simd::resample_row_3_of_2(
                    &row[s0..s0 + groups * 8],
                    &mut dst_row[lead..body_end],
                );
            }
            for ox in body_end..ow {
                dst_row[ox] = row[sample_coord(pan.0.saturating_add(ox), w, sw, max_x)];
            }
        }
        return (ow, oh);
    }

    // Exact 2x horizontal scale (`pct == 200`, `sw == 2 * w`): streaming pixel duplicate.
    if sw == w.saturating_mul(2) {
        let lead = (pan.0 & 1).min(ow);
        let s0 = pan.0.saturating_add(lead) / 2;
        let pairs = ((ow - lead) / 2).min(w.saturating_sub(s0));
        let body_end = lead + pairs * 2;
        let mut prev_sy = usize::MAX;
        for oy in 0..oh {
            let sy = sample_coord(pan.1.saturating_add(oy), h, sh, max_y);
            if oy > 0 && sy == prev_sy {
                let (head, tail) = out.split_at_mut(oy * ow);
                tail[..ow].copy_from_slice(&head[(oy - 1) * ow..oy * ow]);
                continue;
            }
            prev_sy = sy;
            let row = &src[sy * w..sy * w + w];
            let dst_row = &mut out[oy * ow..oy * ow + ow];
            if lead == 1 {
                dst_row[0] = row[(pan.0 / 2).min(max_x)];
            }
            if pairs > 0 {
                crate::simd::resample_row_x2(&row[s0..s0 + pairs], &mut dst_row[lead..body_end]);
            }
            for ox in body_end..ow {
                dst_row[ox] = row[(pan.0.saturating_add(ox) / 2).min(max_x)];
            }
        }
        return (ow, oh);
    }

    // Exact 4x horizontal scale (`pct == 400`, `sw == 4 * w`): streaming 4x pixel duplicate.
    if sw == w.saturating_mul(4) {
        let lead = ((4 - (pan.0 & 3)) & 3).min(ow);
        let s0 = pan.0.saturating_add(lead) / 4;
        let quads = ((ow - lead) / 4).min(w.saturating_sub(s0));
        let body_end = lead + quads * 4;
        let mut prev_sy = usize::MAX;
        for oy in 0..oh {
            let sy = sample_coord(pan.1.saturating_add(oy), h, sh, max_y);
            if oy > 0 && sy == prev_sy {
                let (head, tail) = out.split_at_mut(oy * ow);
                tail[..ow].copy_from_slice(&head[(oy - 1) * ow..oy * ow]);
                continue;
            }
            prev_sy = sy;
            let row = &src[sy * w..sy * w + w];
            let dst_row = &mut out[oy * ow..oy * ow + ow];
            for ox in 0..lead {
                dst_row[ox] = row[(pan.0.saturating_add(ox) / 4).min(max_x)];
            }
            if quads > 0 {
                crate::simd::resample_row_x4(&row[s0..s0 + quads], &mut dst_row[lead..body_end]);
            }
            for ox in body_end..ow {
                dst_row[ox] = row[(pan.0.saturating_add(ox) / 4).min(max_x)];
            }
        }
        return (ow, oh);
    }

    // Exact 0.5x horizontal scale (`pct == 50`, `sw * 2 == w`): streaming even-pixel decimation.
    if sw.checked_mul(2) == Some(w) {
        let s0 = pan.0.saturating_mul(2);
        let count = ow.min(w.saturating_sub(s0) / 2);
        let mut prev_sy = usize::MAX;
        for oy in 0..oh {
            let sy = sample_coord(pan.1.saturating_add(oy), h, sh, max_y);
            if oy > 0 && sy == prev_sy {
                let (head, tail) = out.split_at_mut(oy * ow);
                tail[..ow].copy_from_slice(&head[(oy - 1) * ow..oy * ow]);
                continue;
            }
            prev_sy = sy;
            let row = &src[sy * w..sy * w + w];
            let dst_row = &mut out[oy * ow..oy * ow + ow];
            if count > 0 {
                crate::simd::resample_row_half(&row[s0..s0 + count * 2], &mut dst_row[..count]);
            }
            if count < ow {
                dst_row[count..].fill(row[max_x]);
            }
        }
        return (ow, oh);
    }

    // Exact 0.25x horizontal scale (`pct == 25`, `sw * 4 == w`): streaming 4:1 decimation.
    if sw.checked_mul(4) == Some(w) {
        let s0 = pan.0.saturating_mul(4);
        let count = ow.min(w.saturating_sub(s0) / 4);
        let mut prev_sy = usize::MAX;
        for oy in 0..oh {
            let sy = sample_coord(pan.1.saturating_add(oy), h, sh, max_y);
            if oy > 0 && sy == prev_sy {
                let (head, tail) = out.split_at_mut(oy * ow);
                tail[..ow].copy_from_slice(&head[(oy - 1) * ow..oy * ow]);
                continue;
            }
            prev_sy = sy;
            let row = &src[sy * w..sy * w + w];
            let dst_row = &mut out[oy * ow..oy * ow + ow];
            if count > 0 {
                crate::simd::resample_row_quarter(&row[s0..s0 + count * 4], &mut dst_row[..count]);
            }
            if count < ow {
                dst_row[count..].fill(row[max_x]);
            }
        }
        return (ow, oh);
    }

    if w <= u16::MAX as usize + 1 {
        let mut x_lut = [0u16; VIEW_LUT_U16];
        view_into_with_lut(src, (w, h), (sw, sh), pan, out, (ow, oh), &mut x_lut, |sx| sx as u16, |v| v as usize);
    } else {
        let mut x_lut = [0usize; VIEW_LUT_USIZE];
        view_into_with_lut(src, (w, h), (sw, sh), pan, out, (ow, oh), &mut x_lut, |sx| sx, |v| v);
    }
    (ow, oh)
}

#[inline]
fn view_into_with_lut<T: Copy>(
    src: &[u32],
    (w, h): (usize, usize),
    (sw, sh): (usize, usize),
    pan: (usize, usize),
    out: &mut [u32],
    (ow, oh): (usize, usize),
    x_lut: &mut [T],
    encode: impl Fn(usize) -> T,
    decode: impl Fn(T) -> usize,
) {
    let max_x = w - 1;
    let max_y = h - 1;
    let strip_cap = x_lut.len();
    let mut x0 = 0;
    while x0 < ow {
        let strip_w = (ow - x0).min(strip_cap);
        let lut = &mut x_lut[..strip_w];
        // Precompute source X coordinates once for this horizontal strip and detect
        // any trailing clamped right-edge run (`sx == max_x`) so rows can `.fill()` it.
        let mut active_w = strip_w;
        for (i, slot) in lut.iter_mut().enumerate() {
            let sx = sample_coord(pan.0.saturating_add(x0 + i), w, sw, max_x);
            *slot = encode(sx);
            if sx == max_x && active_w == strip_w {
                active_w = i;
            }
        }
        let active_lut = &lut[..active_w];
        let mut prev_sy = usize::MAX;
        for oy in 0..oh {
            let sy = sample_coord(pan.1.saturating_add(oy), h, sh, max_y);
            if oy > 0 && sy == prev_sy {
                let (head, tail) = out.split_at_mut(oy * ow + x0);
                let prev_start = (oy - 1) * ow + x0;
                tail[..strip_w].copy_from_slice(&head[prev_start..prev_start + strip_w]);
                continue;
            }
            prev_sy = sy;
            let row = &src[sy * w..sy * w + w];
            let dst_strip = &mut out[oy * ow + x0..oy * ow + x0 + strip_w];
            let (dst_active, dst_tail) = dst_strip.split_at_mut(active_w);
            let mut d_chunks = dst_active.chunks_exact_mut(4);
            let mut l_chunks = active_lut.chunks_exact(4);
            for (dc, lc) in (&mut d_chunks).zip(&mut l_chunks) {
                dc[0] = row[decode(lc[0]).min(max_x)];
                dc[1] = row[decode(lc[1]).min(max_x)];
                dc[2] = row[decode(lc[2]).min(max_x)];
                dc[3] = row[decode(lc[3]).min(max_x)];
            }
            for (d, &sx) in d_chunks.into_remainder().iter_mut().zip(l_chunks.remainder()) {
                *d = row[decode(sx).min(max_x)];
            }
            if !dst_tail.is_empty() {
                dst_tail.fill(row[max_x]);
            }
        }
        x0 += strip_w;
    }
}

/// Whether a file name ends in an extension View opens, in any case.
pub fn is_picture_name(name: &[u8]) -> bool {
    let Some(dot) = name.iter().rposition(|b| *b == b'.') else { return false };
    let ext = &name[dot + 1..];
    [&b"png"[..], b"jpg", b"jpeg", b"webp", b"gif"].iter().any(|e| ext.eq_ignore_ascii_case(e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    // 3 by 2:  0 1 2
    //          3 4 5
    const SRC: [u32; 6] = [0, 1, 2, 3, 4, 5];

    #[test]
    fn quarter_turns_move_each_pixel() {
        let mut dst = [9u32; 6];
        assert_eq!(rotate_into(&SRC, (3, 2), 1, &mut dst), (2, 3));
        // Clockwise: the left column, read bottom up, becomes the top row.
        assert_eq!(dst, [3, 0, 4, 1, 5, 2]);
        assert_eq!(rotate_into(&SRC, (3, 2), 2, &mut dst), (3, 2));
        assert_eq!(dst, [5, 4, 3, 2, 1, 0]);
        assert_eq!(rotate_into(&SRC, (3, 2), 3, &mut dst), (2, 3));
        assert_eq!(dst, [2, 5, 1, 4, 0, 3]);
        assert_eq!(rotate_into(&SRC, (3, 2), 4, &mut dst), (3, 2));
        assert_eq!(dst, SRC);
    }

    #[test]
    fn zoom_steps_and_fit() {
        assert_eq!(fit_percent((300, 200), (640, 400)), 100);
        assert_eq!(fit_percent((1200, 400), (600, 400)), 50);
        assert_eq!(fit_percent((400, 1600), (600, 400)), 25);
        assert_eq!(zoom_in(100), 125);
        assert_eq!(zoom_in(57), 67);
        assert_eq!(zoom_out(100), 75);
        assert_eq!(zoom_out(10), 10);
        assert_eq!(zoom_in(800), 800);
        assert_eq!(scaled((300, 200), 200), (600, 400));
    }

    #[test]
    fn panned_window_shows_the_right_pixels() {
        // At 200 % the 3 by 2 picture is 6 by 4; a 2 by 2 area from (2, 2) sees the
        // bottom-middle source pixel four times.
        let mut out = vec![0u32; 4];
        let pan = clamp_pan((2, 2), scaled((3, 2), 200), (2, 2));
        assert_eq!(pan, (2, 2));
        assert_eq!(view_into(&SRC, (3, 2), 200, pan, &mut out, (2, 2)), (2, 2));
        assert_eq!(out, [4, 4, 4, 4]);
        // Pans beyond the far edge stop there; an axis that fits never pans.
        assert_eq!(clamp_pan((50, -5), (6, 4), (2, 8)), (4, 0));
        // A picture smaller than the area is drawn at its own scaled size.
        let mut all = vec![0u32; 24];
        assert_eq!(view_into(&SRC, (3, 2), 200, (0, 0), &mut all, (10, 10)), (6, 4));
        assert_eq!(&all[..6], &[0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn picture_names() {
        assert!(is_picture_name(b"a.PNG"));
        assert!(is_picture_name(b"x.y.webp"));
        assert!(is_picture_name(b"photo.JPeG"));
        assert!(!is_picture_name(b"notes.txt"));
        assert!(!is_picture_name(b"png"));
    }
}
