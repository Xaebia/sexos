// SPDX-License-Identifier: GPL-3.0-only
//! Cross-architecture parity tests, adversarial edge-case tests, and paired `--release`
//! microbenchmarks for `cabaret_core::compositor` and `cabaret_core::filters`.

use std::hint::black_box;
use std::time::Instant;

use cabaret_core::compositor::{
    blend_pixel, sample_linear, scale_frame, Anchor, BlendMode, BoundsMode, Compositor,
    CompositorError, CompositorLayer, CropRect, FrameBuffer, LinearRgba, MixColorSpace, Scaler,
    Transform2D,
};
use cabaret_core::filters::{
    apply_video_filter, auto_pick_backdrop_color, process_filter_chain, AiMatteInput, AiMatteMode,
    AiMatteStatus, BlurKind, ColorWheel, DeinterlaceMode, FilterChain, FilterContext, FilterEntry,
    FilterError, Lut3D, MaskBlendMode, ScaleAspectMode, ToneMapMethod, VideoFilter,
};

// ---------------------------------------------------------------------------
// Deterministic synthetic frame generators (no host-specific hashes)
// ---------------------------------------------------------------------------

fn make_frame(width: u32, height: u32, opaque: bool) -> FrameBuffer {
    let w = width as usize;
    let h = height as usize;
    let mut pixels = Vec::with_capacity(w * h);
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    for y in 0..h {
        let fy = y as f32 / h.max(1) as f32;
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n1 = (((state >> 33) as u32) as f32 / u32::MAX as f32) - 0.5;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n2 = (((state >> 33) as u32) as f32 / u32::MAX as f32) - 0.5;

            let mut r = (0.15 + 0.70 * fx + 0.12 * n1).max(0.0);
            let mut g = (0.10 + 0.75 * fy + 0.10 * n2).max(0.0);
            let b = (0.80 * (1.0 - fx) * (0.2 + 0.8 * fy) + 0.08 * n1).max(0.0);
            if x % 31 == 0 && y % 23 == 0 {
                r *= 4.0;
                g *= 2.5;
            }
            let a = if opaque {
                1.0
            } else if (x + y) % 13 == 0 {
                0.0
            } else {
                0.2 + 0.8 * ((x * 3 + y * 5) % 11) as f32 / 10.0
            };
            pixels.push([r, g, b, a]);
        }
    }
    FrameBuffer::from_pixels(width, height, pixels).expect("valid frame")
}

fn make_chroma_frame(width: u32, height: u32) -> FrameBuffer {
    let w = width as usize;
    let h = height as usize;
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let on_border = x < w / 8 || x >= w - w / 8 || y < h / 8 || y >= h - h / 8;
            let p = if on_border {
                [0.05, 0.82, 0.08, 1.0]
            } else if (x + y) % 7 == 0 {
                [0.25, 0.55, 0.20, 1.0] // green spill fringe
            } else {
                [
                    0.6 + 0.2 * (x as f32 / w.max(1) as f32),
                    0.35,
                    0.25 + 0.3 * (y as f32 / h.max(1) as f32),
                    1.0,
                ]
            };
            pixels.push(p);
        }
    }
    FrameBuffer::from_pixels(width, height, pixels).expect("valid chroma frame")
}

fn make_non_identity_lut(size: u8) -> Lut3D {
    let mut lut = Lut3D::identity(size).unwrap();
    for entry in &mut lut.table {
        entry[0] = (entry[0] * 0.92 + 0.04 + 0.05 * entry[1]).clamp(0.0, 1.0);
        entry[1] = (entry[1] * 0.95 + 0.02).clamp(0.0, 1.0);
        entry[2] = (entry[2] * 1.04 - 0.02 + 0.03 * entry[0]).clamp(0.0, 1.0);
    }
    lut
}

fn max_premul_diff(a: &FrameBuffer, b: &FrameBuffer) -> f32 {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    let mut max_f = 0.0_f32;
    for (pa, pb) in a.pixels.iter().zip(b.pixels.iter()) {
        max_f = max_f.max((pa[3] - pb[3]).abs());
        for c in 0..3 {
            max_f = max_f.max((pa[c] * pa[3] - pb[c] * pb[3]).abs());
        }
    }
    max_f
}

fn max_abs_diff(a: &FrameBuffer, b: &FrameBuffer) -> (f32, u8) {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    let mut max_f = 0.0_f32;
    for (pa, pb) in a.pixels.iter().zip(b.pixels.iter()) {
        for c in 0..4 {
            assert!(pa[c].is_finite(), "non-finite pixel in optimized output: {pa:?}");
            max_f = max_f.max((pa[c] - pb[c]).abs());
        }
    }
    let ua = a.to_srgb_rgba8();
    let ub = b.to_srgb_rgba8();
    let max_u8 = ua
        .iter()
        .zip(ub.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0);
    (max_f, max_u8)
}

// ---------------------------------------------------------------------------
// Verbatim origin/master baseline implementations for parity & paired benches
// ---------------------------------------------------------------------------

#[inline]
fn base_clamp01(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else {
        x.clamp(0.0, 1.0)
    }
}

#[inline]
fn base_lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn base_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if libm::fabsf(span) < 1e-7 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = base_clamp01((x - edge0) / span);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn base_rec709_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn base_sinc(x: f32) -> f32 {
    let ax = libm::fabsf(x);
    if ax < 1e-5 {
        1.0
    } else {
        let px = core::f32::consts::PI * x;
        libm::sinf(px) / px
    }
}

#[inline]
fn base_lanczos3_weight(x: f32) -> f32 {
    let ax = libm::fabsf(x);
    if ax >= 3.0 {
        0.0
    } else {
        base_sinc(x) * base_sinc(x / 3.0)
    }
}

#[inline]
fn base_bicubic_catmull_rom(x: f32) -> f32 {
    let ax = libm::fabsf(x);
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

#[inline]
fn base_to_premul(p: LinearRgba) -> [f32; 4] {
    let a = base_clamp01(p[3]);
    [p[0] * a, p[1] * a, p[2] * a, a]
}

#[inline]
fn base_from_premul(acc: [f32; 4], wsum: f32) -> LinearRgba {
    if libm::fabsf(wsum) < 1e-7 {
        return [0.0; 4];
    }
    let a = base_clamp01(acc[3] / wsum);
    if a <= 1e-6 {
        [0.0; 4]
    } else {
        let inv = 1.0 / (a * wsum);
        [
            (acc[0] * inv).max(0.0),
            (acc[1] * inv).max(0.0),
            (acc[2] * inv).max(0.0),
            a,
        ]
    }
}

#[inline]
fn base_from_premul_unit(acc: [f32; 4]) -> LinearRgba {
    let a = base_clamp01(acc[3]);
    if a <= 1e-6 {
        [0.0; 4]
    } else {
        let inv = 1.0 / a;
        [
            (acc[0] * inv).max(0.0),
            (acc[1] * inv).max(0.0),
            (acc[2] * inv).max(0.0),
            a,
        ]
    }
}

/// Verbatim origin/master `blend_pixel` (per-channel division + unsimplified Normal formula).
fn baseline_blend_pixel(
    dst: LinearRgba,
    src: LinearRgba,
    mode: BlendMode,
    opacity: f32,
    mix_space: MixColorSpace,
) -> LinearRgba {
    let sa = base_clamp01(src[3] * base_clamp01(opacity));
    if sa <= 1e-6 {
        return dst;
    }
    let da = base_clamp01(dst[3]);
    let srgb_to_lin = |c: f32| {
        let c = c.max(0.0);
        if c <= 0.04045 {
            c / 12.92
        } else {
            libm::powf((c + 0.055) / 1.055, 2.4)
        }
    };
    let lin_to_srgb = |c: f32| {
        let c = c.max(0.0);
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
        }
    };
    let (sr, dr) = match mix_space {
        MixColorSpace::Linear => ([src[0], src[1], src[2]], [dst[0], dst[1], dst[2]]),
        MixColorSpace::Srgb => (
            [lin_to_srgb(src[0]), lin_to_srgb(src[1]), lin_to_srgb(src[2])],
            [lin_to_srgb(dst[0]), lin_to_srgb(dst[1]), lin_to_srgb(dst[2])],
        ),
    };
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return [0.0; 4];
    }
    let mut out_rgb = [0.0_f32; 3];
    for c in 0..3 {
        let s = sr[c];
        let d = dr[c];
        let b = match mode {
            BlendMode::Normal => s,
            BlendMode::Additive => s + d,
            BlendMode::Subtract => (d - s).max(0.0),
            BlendMode::Screen => s + d - s * d,
            BlendMode::Multiply => s * d,
            BlendMode::Lighten => s.max(d),
            BlendMode::Darken => s.min(d),
            BlendMode::LinearBurn => (s + d - 1.0).max(0.0),
            BlendMode::Overlay => {
                if d < 0.5 {
                    2.0 * s * d
                } else {
                    1.0 - 2.0 * (1.0 - s) * (1.0 - d)
                }
            }
        };
        let premul = sa * (1.0 - da) * sr[c] + da * (1.0 - sa) * dr[c] + sa * da * b;
        let straight = premul / out_a;
        out_rgb[c] = match mix_space {
            MixColorSpace::Linear => straight.max(0.0),
            MixColorSpace::Srgb => srgb_to_lin(straight),
        };
    }
    [out_rgb[0], out_rgb[1], out_rgb[2], out_a]
}

/// Verbatim origin/master `sample_separable_kernel` (indirect fn ptr + `libm::sinf`).
fn baseline_sample_separable_kernel(
    frame: &FrameBuffer,
    sx: f32,
    sy: f32,
    radius: i32,
    kernel: fn(f32) -> f32,
) -> LinearRgba {
    let fx = sx - 0.5;
    let fy = sy - 0.5;
    let cx = libm::floorf(fx) as i32;
    let cy = libm::floorf(fy) as i32;
    let tx = fx - cx as f32;
    let ty = fy - cy as f32;
    let src_w = frame.width as usize;
    let max_x = frame.width as i32 - 1;
    let max_y = frame.height as i32 - 1;
    let tap_count = (radius * 2) as usize;
    let mut wx_arr = [0.0_f32; 6];
    let mut ix_arr = [0_usize; 6];
    let mut wsum_x = 0.0_f32;
    for k in 0..tap_count {
        let dx = (1 - radius) + k as i32;
        let wx = kernel(dx as f32 - tx);
        wx_arr[k] = wx;
        ix_arr[k] = (cx + dx).clamp(0, max_x) as usize;
        wsum_x += wx;
    }
    let mut acc = [0.0_f32; 4];
    let mut wsum_y = 0.0_f32;
    for k_y in 0..tap_count {
        let dy = (1 - radius) + k_y as i32;
        let wy = kernel(dy as f32 - ty);
        if libm::fabsf(wy) < 1e-7 {
            continue;
        }
        let iy = (cy + dy).clamp(0, max_y) as usize;
        let row = &frame.pixels[iy * src_w..(iy + 1) * src_w];
        let mut row_acc = [0.0_f32; 4];
        for k_x in 0..tap_count {
            let wx = wx_arr[k_x];
            if libm::fabsf(wx) < 1e-7 {
                continue;
            }
            let p = base_to_premul(row[ix_arr[k_x]]);
            for c in 0..4 {
                row_acc[c] += p[c] * wx;
            }
        }
        for c in 0..4 {
            acc[c] += row_acc[c] * wy;
        }
        wsum_y += wy;
    }
    base_from_premul(acc, wsum_x * wsum_y)
}

/// Verbatim origin/master `scale_frame` for Lanczos3 (full-frame `tmp` allocation + `libm::sinf`).
fn baseline_scale_lanczos3_full_tmp(frame: &FrameBuffer, dst_w: u32, dst_h: u32) -> FrameBuffer {
    let mut out = FrameBuffer::new(dst_w, dst_h).unwrap();
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let sx_ratio = dst_w as f32 / frame.width as f32;
    let sy_ratio = dst_h as f32 / frame.height as f32;
    let build = |len: usize, src_len: usize, ratio: f32| -> Vec<([usize; 6], [f32; 6])> {
        let max_i = src_len as i32 - 1;
        let mut taps = Vec::with_capacity(len);
        for i in 0..len {
            let s = (i as f32 + 0.5) / ratio;
            let f = s - 0.5;
            let c = libm::floorf(f) as i32;
            let t = f - c as f32;
            let mut idx = [0_usize; 6];
            let mut w = [0.0_f32; 6];
            let mut wsum = 0.0_f32;
            for k in 0..6 {
                let d = -2 + k as i32;
                idx[k] = (c + d).clamp(0, max_i) as usize;
                let wk = base_lanczos3_weight(d as f32 - t);
                w[k] = wk;
                wsum += wk;
            }
            if libm::fabsf(wsum) > 1e-7 {
                let inv_w = 1.0 / wsum;
                for wk in &mut w {
                    *wk *= inv_w;
                }
            }
            taps.push((idx, w));
        }
        taps
    };
    let x_taps = build(dw, src_w, sx_ratio);
    let y_taps = build(dh, src_h, sy_ratio);
    let mut row_map = vec![usize::MAX; src_h];
    let mut used = Vec::new();
    for (idx, _) in &y_taps {
        for &sy in idx {
            if row_map[sy] == usize::MAX {
                row_map[sy] = used.len();
                used.push(sy);
            }
        }
    }
    let mut tmp = vec![[0.0_f32; 4]; used.len() * dw];
    let mut src_pm = vec![[0.0_f32; 4]; src_w];
    for (ci, &sy) in used.iter().enumerate() {
        for (d, &s) in src_pm.iter_mut().zip(&frame.pixels[sy * src_w..(sy + 1) * src_w]) {
            *d = base_to_premul(s);
        }
        let tr = &mut tmp[ci * dw..(ci + 1) * dw];
        for (dst, (idx, w)) in tr.iter_mut().zip(&x_taps) {
            let mut acc = [0.0_f32; 4];
            for k in 0..6 {
                let p = src_pm[idx[k]];
                for c in 0..4 {
                    acc[c] += p[c] * w[k];
                }
            }
            *dst = acc;
        }
    }
    for (y, (idx, w)) in y_taps.iter().enumerate() {
        let dst_row = &mut out.pixels[y * dw..(y + 1) * dw];
        for x in 0..dw {
            let mut acc = [0.0_f32; 4];
            for k in 0..6 {
                let p = tmp[row_map[idx[k]] * dw + x];
                for c in 0..4 {
                    acc[c] += p[c] * w[k];
                }
            }
            dst_row[x] = base_from_premul_unit(acc);
        }
    }
    out
}

/// Verbatim origin/master rotated `draw_layer` (per-pixel AABB + `baseline_sample_separable_kernel` + `baseline_blend_pixel`).
fn baseline_draw_layer_rotated(canvas: &mut FrameBuffer, layer: &CompositorLayer<'_>) {
    let res = layer
        .transform
        .resolve(layer.frame.width as f32, layer.frame.height as f32);
    if res.cropped_size[0] <= 0.0 || res.cropped_size[1] <= 0.0 {
        return;
    }
    let min_x = libm::floorf(res.aabb.x).max(0.0) as u32;
    let min_y = libm::floorf(res.aabb.y).max(0.0) as u32;
    let max_x = libm::floorf(res.aabb.right() + 1.0).min(canvas.width as f32) as u32;
    let max_y = libm::floorf(res.aabb.bottom() + 1.0).min(canvas.height as f32) as u32;
    let anc = layer.transform.anchor.normalized();
    let ax = anc[0] * res.box_size[0];
    let ay = anc[1] * res.box_size[1];
    let rad = layer.transform.rot_deg * (core::f32::consts::PI / 180.0);
    let c = libm::cosf(rad);
    let s = libm::sinf(rad);
    let crop_l = layer.transform.crop.left.max(0.0);
    let crop_t = layer.transform.crop.top.max(0.0);
    let cw = res.cropped_size[0];
    let ch = res.cropped_size[1];
    let abs_inv_sx = (1.0 / res.effective_scale[0]).abs();
    let abs_inv_sy = (1.0 / res.effective_scale[1]).abs();
    let canvas_w = canvas.width as usize;

    for y in min_y..max_y {
        let py = y as f32 + 0.5 - layer.transform.pos[1];
        let row_off = (y as usize) * canvas_w;
        for x in min_x..max_x {
            let px = x as f32 + 0.5 - layer.transform.pos[0];
            let bx = px * c + py * s + ax;
            let by = -px * s + py * c + ay;
            if res.clip_to_box
                && (bx < 0.0 || bx >= res.box_size[0] || by < 0.0 || by >= res.box_size[1])
            {
                continue;
            }
            let lx = (bx - res.inner_offset[0]) * abs_inv_sx;
            let ly = (by - res.inner_offset[1]) * abs_inv_sy;
            if lx < 0.0 || lx >= cw || ly < 0.0 || ly >= ch {
                continue;
            }
            let u = if layer.transform.flip_h { cw - lx } else { lx };
            let v = if layer.transform.flip_v { ch - ly } else { ly };
            let sx = crop_l + u;
            let sy = crop_t + v;
            let sample = match layer.scaler {
                Scaler::Lanczos3 => {
                    baseline_sample_separable_kernel(layer.frame, sx, sy, 3, base_lanczos3_weight)
                }
                Scaler::Bicubic => baseline_sample_separable_kernel(
                    layer.frame,
                    sx,
                    sy,
                    2,
                    base_bicubic_catmull_rom,
                ),
                other => sample_linear(
                    layer.frame,
                    sx,
                    sy,
                    res.effective_scale[0],
                    res.effective_scale[1],
                    other,
                ),
            };
            let slot = &mut canvas.pixels[row_off + x as usize];
            *slot = baseline_blend_pixel(
                *slot,
                sample,
                layer.blend_mode,
                layer.opacity,
                layer.mix_space,
            );
        }
    }
}

/// Verbatim origin/master O(W*H*R) separable blur (Box or Gaussian, per-pass unpremultiply).
fn baseline_blur(frame: &FrameBuffer, kind: BlurKind, radius: f32, passes: u8) -> FrameBuffer {
    let mut out = frame.clone();
    let r = (libm::floorf(radius) as i32).clamp(0, 32);
    if r == 0 || out.pixels.is_empty() {
        return out;
    }
    let w = out.width as usize;
    let h = out.height as usize;
    let step = |pixels: &mut [LinearRgba], rad: i32, gaussian: bool| {
        let sigma = (rad as f32 * 0.5).max(0.5);
        let two_sig2 = 2.0 * sigma * sigma;
        let mut weights = Vec::with_capacity((rad * 2 + 1) as usize);
        let mut wsum = 0.0_f32;
        for k in -rad..=rad {
            let wt = if gaussian {
                libm::expf(-(k as f32 * k as f32) / two_sig2)
            } else {
                1.0
            };
            weights.push(wt);
            wsum += wt;
        }
        let inv = 1.0 / wsum;
        for wt in &mut weights {
            *wt *= inv;
        }
        let mut horiz = vec![[0.0_f32; 4]; w * h];
        let mut premul = vec![[0.0_f32; 4]; w];
        for y in 0..h {
            for (pm, &s) in premul.iter_mut().zip(&pixels[y * w..(y + 1) * w]) {
                let a = base_clamp01(s[3]);
                *pm = [s[0] * a, s[1] * a, s[2] * a, a];
            }
            for x in 0..w {
                let mut acc = [0.0_f32; 4];
                for (i, k) in (-rad..=rad).enumerate() {
                    let cx = (x as i32 + k).clamp(0, w as i32 - 1) as usize;
                    let s = premul[cx];
                    let wt = weights[i];
                    for c in 0..4 {
                        acc[c] += s[c] * wt;
                    }
                }
                horiz[y * w + x] = acc;
            }
        }
        let mut row_acc = vec![[0.0_f32; 4]; w];
        for y in 0..h {
            row_acc.fill([0.0; 4]);
            for (i, k) in (-rad..=rad).enumerate() {
                let cy = (y as i32 + k).clamp(0, h as i32 - 1) as usize;
                let wt = weights[i];
                let sr = &horiz[cy * w..(cy + 1) * w];
                for (acc, &s) in row_acc.iter_mut().zip(sr) {
                    for c in 0..4 {
                        acc[c] += s[c] * wt;
                    }
                }
            }
            let dst = &mut pixels[y * w..(y + 1) * w];
            for (d, &acc) in dst.iter_mut().zip(&row_acc) {
                let a = base_clamp01(acc[3]);
                *d = if a <= 1e-6 {
                    [0.0; 4]
                } else {
                    let inv_a = 1.0 / a;
                    [acc[0] * inv_a, acc[1] * inv_a, acc[2] * inv_a, a]
                };
            }
        }
    };
    for _ in 0..passes.clamp(1, 6) {
        match kind {
            BlurKind::Box => step(&mut out.pixels, r, false),
            BlurKind::Gaussian => step(&mut out.pixels, r, true),
            BlurKind::DualKawase => {
                step(&mut out.pixels, (r / 2).max(1), true);
                step(&mut out.pixels, r, true);
            }
        }
    }
    out
}

/// Verbatim origin/master 4-channel RGBA `DropShadow`.
fn baseline_drop_shadow(
    frame: &FrameBuffer,
    offset_x: f32,
    offset_y: f32,
    blur_radius: f32,
    color: LinearRgba,
    spread: f32,
) -> FrameBuffer {
    let w = frame.width;
    let h = frame.height;
    let mut alpha_buf = FrameBuffer::filled(w, h, [0.0; 4]).unwrap();
    let spread_gain = 1.0 + spread.clamp(0.0, 4.0);
    for y in 0..h {
        for x in 0..w {
            let sx = libm::floorf(x as f32 - offset_x) as i32;
            let sy = libm::floorf(y as f32 - offset_y) as i32;
            let a = if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                base_clamp01(frame.pixels[(sy as usize) * (w as usize) + (sx as usize)][3] * spread_gain)
            } else {
                0.0
            };
            alpha_buf.set_pixel(x, y, [color[0], color[1], color[2], a * color[3]]);
        }
    }
    let mut out = baseline_blur(&alpha_buf, BlurKind::Gaussian, blur_radius, 1);
    for (dst, &src) in out.pixels.iter_mut().zip(&frame.pixels) {
        let sa = base_clamp01(src[3]);
        let da = base_clamp01(dst[3]);
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 1e-6 {
            *dst = [0.0; 4];
        } else {
            let inv_a = 1.0 / out_a;
            for c in 0..3 {
                dst[c] = (src[c] * sa + dst[c] * da * (1.0 - sa)) * inv_a;
            }
            dst[3] = out_a;
        }
    }
    out
}

/// Verbatim origin/master `ApplyLut` (per-pixel `floorf` + 3 divisions).
fn baseline_apply_lut(frame: &FrameBuffer, lut: &Lut3D, intensity: f32) -> FrameBuffer {
    let mut out = frame.clone();
    let k = base_clamp01(intensity);
    let n = lut.size as usize;
    let max_idx = (n - 1) as f32;
    for p in &mut out.pixels {
        let mut coords = [0.0_f32; 3];
        for c in 0..3 {
            let span = (lut.domain_max[c] - lut.domain_min[c]).max(1e-6);
            let norm = base_clamp01((p[c] - lut.domain_min[c]) / span);
            coords[c] = norm * max_idx;
        }
        let r0 = (libm::floorf(coords[0]) as usize).min(n - 2);
        let g0 = (libm::floorf(coords[1]) as usize).min(n - 2);
        let b0 = (libm::floorf(coords[2]) as usize).min(n - 2);
        let fr = coords[0] - r0 as f32;
        let fg = coords[1] - g0 as f32;
        let fb = coords[2] - b0 as f32;
        let at = |r: usize, g: usize, b: usize| lut.table[(b * n + g) * n + r];
        let c000 = at(r0, g0, b0);
        let c100 = at(r0 + 1, g0, b0);
        let c010 = at(r0, g0 + 1, b0);
        let c110 = at(r0 + 1, g0 + 1, b0);
        let c001 = at(r0, g0, b0 + 1);
        let c101 = at(r0 + 1, g0, b0 + 1);
        let c011 = at(r0, g0 + 1, b0 + 1);
        let c111 = at(r0 + 1, g0 + 1, b0 + 1);
        for c in 0..3 {
            let c00 = base_lerp(c000[c], c100[c], fr);
            let c10 = base_lerp(c010[c], c110[c], fr);
            let c01 = base_lerp(c001[c], c101[c], fr);
            let c11 = base_lerp(c011[c], c111[c], fr);
            let mapped = base_lerp(base_lerp(c00, c10, fg), base_lerp(c01, c11, fg), fb);
            p[c] = base_lerp(p[c], mapped, k);
        }
    }
    out
}

/// Verbatim origin/master `ImageMaskBlend` (per-pixel 64-bit divisions + `get_pixel`).
fn baseline_image_mask_blend(
    frame: &FrameBuffer,
    mode: MaskBlendMode,
    mask: Option<&FrameBuffer>,
    color: LinearRgba,
    stretch: bool,
) -> FrameBuffer {
    let mut out = frame.clone();
    let w = out.width;
    let h = out.height;
    for y in 0..h {
        for x in 0..w {
            let m = if let Some(mf) = mask {
                let (mx, my) = if stretch {
                    (
                        ((x as u64 * mf.width as u64) / w as u64) as u32,
                        ((y as u64 * mf.height as u64) / h as u64) as u32,
                    )
                } else {
                    (x % mf.width, y % mf.height)
                };
                mf.get_pixel(mx, my).unwrap_or([1.0; 4])
            } else {
                [1.0; 4]
            };
            let p = &mut out.pixels[(y as usize) * (w as usize) + (x as usize)];
            let tinted = [
                m[0] * color[0],
                m[1] * color[1],
                m[2] * color[2],
                m[3] * color[3],
            ];
            match mode {
                MaskBlendMode::AlphaMaskAlphaChannel => p[3] = base_clamp01(p[3] * tinted[3]),
                MaskBlendMode::AlphaMaskColorChannel => {
                    p[3] = base_clamp01(p[3] * base_rec709_luma([tinted[0], tinted[1], tinted[2]]));
                }
                MaskBlendMode::ColorMultiply => {
                    p[0] *= tinted[0];
                    p[1] *= tinted[1];
                    p[2] *= tinted[2];
                }
                MaskBlendMode::ColorAdd => {
                    p[0] += tinted[0];
                    p[1] += tinted[1];
                    p[2] += tinted[2];
                }
                MaskBlendMode::ColorSubtract => {
                    p[0] = (p[0] - tinted[0]).max(0.0);
                    p[1] = (p[1] - tinted[1]).max(0.0);
                    p[2] = (p[2] - tinted[2]).max(0.0);
                }
            }
        }
    }
    out
}

/// Verbatim origin/master `Scroll` (per-pixel `fract`/`floorf`).
fn baseline_scroll(
    frame: &FrameBuffer,
    timestamp_us: i64,
    speed_x_px_s: f32,
    speed_y_px_s: f32,
    loop_wrap: bool,
) -> FrameBuffer {
    let out_w = frame.width;
    let out_h = frame.height;
    let mut out = FrameBuffer::new(out_w, out_h).unwrap();
    let t_s = timestamp_us as f32 / 1_000_000.0;
    let off_x = speed_x_px_s * t_s;
    let off_y = speed_y_px_s * t_s;
    let fw = frame.width as f32;
    let fh = frame.height as f32;
    let fract = |x: f32| x - libm::floorf(x);
    for y in 0..out_h {
        for x in 0..out_w {
            let sx = x as f32 + off_x;
            let sy = y as f32 + off_y;
            let (ux, uy) = if loop_wrap {
                (fract(sx / fw) * fw, fract(sy / fh) * fh)
            } else {
                (sx, sy)
            };
            if ux >= 0.0 && ux < fw && uy >= 0.0 && uy < fh {
                if let Some(p) = frame.get_pixel(libm::floorf(ux) as u32, libm::floorf(uy) as u32) {
                    out.set_pixel(x, y, p);
                }
            }
        }
    }
    out
}

/// Verbatim origin/master 6-call `guided_filter_alpha`.
fn baseline_guided_filter(guide: &FrameBuffer, p_mask: &[f32], radius: i32, eps: f32) -> Vec<f32> {
    let w = guide.width as usize;
    let h = guide.height as usize;
    let n = w * h;
    let box_f = |data: &[f32]| -> Vec<f32> {
        let r = radius.max(0) as usize;
        let mut horiz = vec![0.0_f32; n];
        let mut prefix = vec![0.0_f64; w + 1];
        for y in 0..h {
            let row = y * w;
            let mut acc = 0.0_f64;
            prefix[0] = 0.0;
            for x in 0..w {
                acc += data[row + x] as f64;
                prefix[x + 1] = acc;
            }
            for x in 0..w {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r).min(w - 1);
                horiz[row + x] = ((prefix[x1 + 1] - prefix[x0]) / ((x1 - x0 + 1) as f64)) as f32;
            }
        }
        let mut out = vec![0.0_f32; n];
        let mut col = vec![0.0_f64; w];
        for sy in 0..=r.min(h - 1) {
            for x in 0..w {
                col[x] += horiz[sy * w + x] as f64;
            }
        }
        for y in 0..h {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r).min(h - 1);
            let inv = 1.0 / ((y1 - y0 + 1) as f64);
            for x in 0..w {
                out[y * w + x] = (col[x] * inv) as f32;
            }
            if y + 1 < h {
                let ny0 = (y + 1).saturating_sub(r);
                let ny1 = (y + 1 + r).min(h - 1);
                if ny0 > y0 {
                    for x in 0..w {
                        col[x] -= horiz[y0 * w + x] as f64;
                    }
                }
                if ny1 > y1 {
                    for x in 0..w {
                        col[x] += horiz[ny1 * w + x] as f64;
                    }
                }
            }
        }
        out
    };
    let mut i_vals = Vec::with_capacity(n);
    let mut ii_vals = Vec::with_capacity(n);
    let mut ip_vals = Vec::with_capacity(n);
    for (px, &p) in guide.pixels.iter().zip(p_mask) {
        let g = base_rec709_luma([px[0], px[1], px[2]]);
        let pv = base_clamp01(p);
        i_vals.push(g);
        ii_vals.push(g * g);
        ip_vals.push(g * pv);
    }
    let mean_i = box_f(&i_vals);
    let mean_p = box_f(p_mask);
    let corr_i = box_f(&ii_vals);
    let corr_ip = box_f(&ip_vals);
    let mut a_buf = vec![0.0_f32; n];
    let mut b_buf = vec![0.0_f32; n];
    for idx in 0..n {
        let var_i = (corr_i[idx] - mean_i[idx] * mean_i[idx]).max(0.0);
        let cov_ip = corr_ip[idx] - mean_i[idx] * mean_p[idx];
        let a = cov_ip / (var_i + eps);
        a_buf[idx] = a;
        b_buf[idx] = mean_p[idx] - a * mean_i[idx];
    }
    let mean_a = box_f(&a_buf);
    let mean_b = box_f(&b_buf);
    (0..n)
        .map(|idx| base_clamp01(mean_a[idx] * i_vals[idx] + mean_b[idx]))
        .collect()
}

/// Verbatim origin/master `HdrToneMap`.
fn baseline_hdr_tonemap(
    frame: &FrameBuffer,
    method: ToneMapMethod,
    source_peak_nits: f32,
    target_peak_nits: f32,
    desat: f32,
) -> FrameBuffer {
    let mut out = frame.clone();
    let ratio = (source_peak_nits / target_peak_nits.max(1.0)).max(1.0);
    let inv_ratio = 1.0 / ratio;
    let bt2390_scale = 1.0 + inv_ratio;
    let desat = base_clamp01(desat);
    let hable = |v: f32| {
        ((v * (0.15 * v + 0.10 * 0.50) + 0.20 * 0.02) / (v * (0.15 * v + 0.50) + 0.20 * 0.30))
            - 0.02 / 0.30
    };
    let hable_white_inv = 1.0 / hable(11.2).max(1e-4);
    for p in &mut out.pixels {
        let mut mapped = [0.0_f32; 3];
        for c in 0..3 {
            let x = p[c].max(0.0);
            mapped[c] = match method {
                ToneMapMethod::Reinhard => x / (1.0 + x),
                ToneMapMethod::HableFilmic => hable(x * 2.0) * hable_white_inv,
                ToneMapMethod::AcesFitted => {
                    base_clamp01((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14))
                }
                ToneMapMethod::Bt2390Eetf => {
                    let scaled = x * inv_ratio;
                    scaled / (1.0 + scaled) * bt2390_scale
                }
            };
        }
        if desat > 0.0 {
            let luma = base_rec709_luma(mapped);
            let hi = base_smoothstep(0.6, 1.0, luma) * desat;
            for c in 0..3 {
                mapped[c] = base_lerp(mapped[c], luma, hi);
            }
        }
        p[0] = base_clamp01(mapped[0]);
        p[1] = base_clamp01(mapped[1]);
        p[2] = base_clamp01(mapped[2]);
    }
    out
}

/// Verbatim origin/master `auto_pick_backdrop_color`.
fn baseline_auto_pick_backdrop(frame: &FrameBuffer) -> [f32; 3] {
    let w = frame.width as usize;
    let h = frame.height as usize;
    const BINS: usize = 16;
    let mut counts = [0u32; BINS * BINS];
    let mut sums = [[0.0_f32; 3]; BINS * BINS];
    let border_x = (w / 10).max(1);
    let border_y = (h / 10).max(1);
    for y in 0..h {
        for x in 0..w {
            let on_border = x < border_x || x >= w - border_x || y < border_y || y >= h - border_y;
            if !on_border {
                continue;
            }
            let p = frame.pixels[y * w + x];
            if p[3] < 0.2 {
                continue;
            }
            let luma = base_rec709_luma([p[0], p[1], p[2]]);
            let cb = (p[2] - luma) / 1.8556;
            let cr = (p[0] - luma) / 1.5748;
            if libm::sqrtf(cb * cb + cr * cr) < 0.04 {
                continue;
            }
            let bx = (((cb + 0.5) * (BINS as f32 - 0.001)) as usize).min(BINS - 1);
            let by = (((cr + 0.5) * (BINS as f32 - 0.001)) as usize).min(BINS - 1);
            let bin = by * BINS + bx;
            counts[bin] += 1;
            sums[bin][0] += p[0];
            sums[bin][1] += p[1];
            sums[bin][2] += p[2];
        }
    }
    let mut best_bin = 0;
    let mut best_count = 0;
    for (idx, &cnt) in counts.iter().enumerate() {
        if cnt > best_count {
            best_count = cnt;
            best_bin = idx;
        }
    }
    if best_count == 0 {
        let tl = frame.pixels[0];
        let tr = frame.pixels[w - 1];
        [
            0.5 * (tl[0] + tr[0]),
            0.5 * (tl[1] + tr[1]),
            0.5 * (tl[2] + tr[2]),
        ]
    } else {
        let inv = 1.0 / best_count as f32;
        [
            sums[best_bin][0] * inv,
            sums[best_bin][1] * inv,
            sums[best_bin][2] * inv,
        ]
    }
}

// ---------------------------------------------------------------------------
// 1. Cross-arch parity tests (compositor & filters)
// ---------------------------------------------------------------------------

#[test]
fn parity_compositor_all_scalers_axis_aligned_and_rotated() {
    for opaque in [true, false] {
        let src = make_frame(37, 29, opaque);
        // scale_frame parity vs full-tmp Lanczos3 baseline + 1:1 / odd sizes
        let opt_l3 = scale_frame(&src, 61, 47, Scaler::Lanczos3).unwrap();
        let ref_l3 = baseline_scale_lanczos3_full_tmp(&src, 61, 47);
        let (df, du8) = max_abs_diff(&opt_l3, &ref_l3);
        let pm_df = max_premul_diff(&opt_l3, &ref_l3);
        if opaque {
            assert!(df <= 1e-5 && du8 == 0, "lanczos3 opaque=true df={df} du8={du8}");
        } else {
            assert!(pm_df <= 1e-5 && du8 <= 1, "lanczos3 opaque=false pm_df={pm_df} du8={du8}");
        }

        let comp = Compositor::new([0.1, 0.2, 0.3, if opaque { 1.0 } else { 0.7 }]);
        let transforms = [
            Transform2D {
                pos: [5.25, 3.75],
                scale: [1.0, 1.0],
                ..Transform2D::default()
            },
            Transform2D {
                pos: [32.0, 24.0],
                scale: [1.35, 1.15],
                rot_deg: 33.0,
                anchor: Anchor::Center,
                flip_h: true,
                crop: CropRect {
                    top: 2.0,
                    right: 3.0,
                    bottom: 2.0,
                    left: 3.0,
                },
                ..Transform2D::default()
            },
            Transform2D {
                pos: [28.0, 22.0],
                rot_deg: -48.5,
                anchor: Anchor::Center,
                bounds_mode: BoundsMode::Cover,
                bounds: [30.0, 20.0],
                bounds_alignment: Anchor::Center,
                ..Transform2D::default()
            },
        ];

        for transform in transforms {
            for scaler in [
                Scaler::Point,
                Scaler::Bilinear,
                Scaler::Bicubic,
                Scaler::Lanczos3,
                Scaler::Area,
            ] {
                let layer = CompositorLayer {
                    frame: &src,
                    transform,
                    blend_mode: BlendMode::Normal,
                    opacity: 0.85,
                    mix_space: MixColorSpace::Linear,
                    scaler,
                    visible: true,
                };
                let mut got = FrameBuffer::filled(64, 48, comp.background).unwrap();
                let mut want = got.clone();
                comp.draw_layer(&mut got, &layer);
                baseline_draw_layer_rotated(&mut want, &layer);
                let (df, du8) = max_abs_diff(&got, &want);
                assert!(
                    df <= 2e-5 && du8 <= 1,
                    "draw_layer opaque={opaque} rot={} scaler={scaler:?} df={df} du8={du8}",
                    transform.rot_deg
                );
            }
        }
    }
}

#[test]
fn parity_compositor_all_9_blend_modes_and_both_mix_spaces() {
    let modes = [
        BlendMode::Normal,
        BlendMode::Additive,
        BlendMode::Subtract,
        BlendMode::Screen,
        BlendMode::Multiply,
        BlendMode::Lighten,
        BlendMode::Darken,
        BlendMode::LinearBurn,
        BlendMode::Overlay,
    ];
    let spaces = [MixColorSpace::Linear, MixColorSpace::Srgb];
    let bg = make_frame(24, 18, false);
    let fg = make_frame(24, 18, false);
    let comp = Compositor::new([0.0; 4]);

    for &space in &spaces {
        for &mode in &modes {
            for &opacity in &[0.0_f32, 0.45, 1.0] {
                let layer = CompositorLayer {
                    frame: &fg,
                    transform: Transform2D::default(),
                    blend_mode: mode,
                    opacity,
                    mix_space: space,
                    scaler: Scaler::Point,
                    visible: true,
                };
                let mut got = bg.clone();
                comp.draw_layer(&mut got, &layer);

                let mut want = bg.clone();
                for (d, &s) in want.pixels.iter_mut().zip(&fg.pixels) {
                    *d = baseline_blend_pixel(*d, s, mode, opacity, space);
                }
                let (df, du8) = max_abs_diff(&got, &want);
                let (tol, max_u8) = match space {
                    MixColorSpace::Linear => (1e-6, 0_u8),
                    MixColorSpace::Srgb => (2e-5, 1_u8),
                };
                assert!(
                    df <= tol && du8 <= max_u8,
                    "blend mode={mode:?} space={space:?} op={opacity} df={df} du8={du8}"
                );
            }
        }
    }
}

#[test]
fn parity_filters_blur_shadow_lut_mask_scroll_guided_tonemap_backdrop() {
    let mut ctx = FilterContext::new();
    for opaque in [true, false] {
        let frame = make_frame(48, 36, opaque);

        // 1. Box blur (multi-pass & large radius)
        for &(r, passes) in &[(3.0_f32, 1_u8), (8.0, 2), (16.0, 1)] {
            let got = apply_video_filter(
                &VideoFilter::Blur {
                    kind: BlurKind::Box,
                    radius: r,
                    passes,
                },
                &frame,
                &mut ctx,
                AiMatteInput::Unavailable,
                None,
            )
            .unwrap();
            let want = baseline_blur(&frame, BlurKind::Box, r, passes);
            let (df, du8) = max_abs_diff(&got, &want);
            assert!(df <= 2e-5 && du8 <= 1, "box blur opaque={opaque} r={r} p={passes} df={df} du8={du8}");
        }

        // 2. Gaussian & DualKawase blur
        for kind in [BlurKind::Gaussian, BlurKind::DualKawase] {
            let got = apply_video_filter(
                &VideoFilter::Blur {
                    kind,
                    radius: 6.0,
                    passes: 2,
                },
                &frame,
                &mut ctx,
                AiMatteInput::Unavailable,
                None,
            )
            .unwrap();
            let want = baseline_blur(&frame, kind, 6.0, 2);
            let (df, du8) = max_abs_diff(&got, &want);
            assert!(df <= 2e-5 && du8 <= 1, "{kind:?} opaque={opaque} df={df} du8={du8}");
        }

        // 3. DropShadow (fractional & negative offsets, spread, blur)
        for &(ox, oy, rad) in &[(4.3_f32, 3.7_f32, 4.0_f32), (-3.2, 2.5, 0.0)] {
            let color = [0.05, 0.02, 0.1, 0.75];
            let got = apply_video_filter(
                &VideoFilter::DropShadow {
                    offset_x: ox,
                    offset_y: oy,
                    blur_radius: rad,
                    color,
                    spread: 0.5,
                },
                &frame,
                &mut ctx,
                AiMatteInput::Unavailable,
                None,
            )
            .unwrap();
            let want = baseline_drop_shadow(&frame, ox, oy, rad, color, 0.5);
            let (df, du8) = max_abs_diff(&got, &want);
            assert!(df <= 2e-5 && du8 <= 1, "drop_shadow ox={ox} oy={oy} rad={rad} df={df} du8={du8}");
        }

        // 4. Lut3D (both partial & full intensity)
        let lut = make_non_identity_lut(17);
        for &intensity in &[0.0_f32, 0.65, 1.0] {
            let got = apply_video_filter(
                &VideoFilter::ApplyLut {
                    path: String::new(),
                    lut: lut.clone(),
                    intensity,
                },
                &frame,
                &mut ctx,
                AiMatteInput::Unavailable,
                None,
            )
            .unwrap();
            let want = baseline_apply_lut(&frame, &lut, intensity);
            let (df, du8) = max_abs_diff(&got, &want);
            assert!(df <= 1e-5 && du8 == 0, "lut3d intensity={intensity} df={df} du8={du8}");
        }

        // 5. ImageMaskBlend (all 5 modes, stretched & tiled & None)
        let mask_small = make_frame(17, 13, false);
        let mask_same = make_frame(48, 36, false);
        let tint = [0.9, 0.8, 0.7, 0.85];
        for mode in [
            MaskBlendMode::AlphaMaskAlphaChannel,
            MaskBlendMode::AlphaMaskColorChannel,
            MaskBlendMode::ColorMultiply,
            MaskBlendMode::ColorAdd,
            MaskBlendMode::ColorSubtract,
        ] {
            for (mask_opt, stretch) in [
                (None, false),
                (Some(mask_small.clone()), true),
                (Some(mask_small.clone()), false),
                (Some(mask_same.clone()), true),
            ] {
                let got = apply_video_filter(
                    &VideoFilter::ImageMaskBlend {
                        mode,
                        mask: mask_opt.clone(),
                        color: tint,
                        stretch,
                    },
                    &frame,
                    &mut ctx,
                    AiMatteInput::Unavailable,
                    None,
                )
                .unwrap();
                let want = baseline_image_mask_blend(&frame, mode, mask_opt.as_ref(), tint, stretch);
                let (df, du8) = max_abs_diff(&got, &want);
                assert!(df <= 1e-6 && du8 == 0, "mask_blend mode={mode:?} stretch={stretch} df={df}");
            }
        }

        // 6. Scroll (wrapped & non-wrapped)
        ctx.timestamp_us = 1_350_000;
        for loop_wrap in [true, false] {
            let got = apply_video_filter(
                &VideoFilter::Scroll {
                    speed_x_px_s: 11.3,
                    speed_y_px_s: -7.7,
                    loop_wrap,
                    limit_width: None,
                    limit_height: None,
                },
                &frame,
                &mut ctx,
                AiMatteInput::Unavailable,
                None,
            )
            .unwrap();
            let want = baseline_scroll(&frame, ctx.timestamp_us, 11.3, -7.7, loop_wrap);
            let (df, du8) = max_abs_diff(&got, &want);
            assert!(df <= 1e-6 && du8 == 0, "scroll loop={loop_wrap} df={df}");
        }

        // 7. HdrToneMap (all 4 methods, with & without highlight desat)
        for method in [
            ToneMapMethod::Reinhard,
            ToneMapMethod::HableFilmic,
            ToneMapMethod::AcesFitted,
            ToneMapMethod::Bt2390Eetf,
        ] {
            for &desat in &[0.0_f32, 0.35] {
                let got = apply_video_filter(
                    &VideoFilter::HdrToneMap {
                        method,
                        source_peak_nits: 1000.0,
                        target_peak_nits: 100.0,
                        desaturate_highlights: desat,
                    },
                    &frame,
                    &mut ctx,
                    AiMatteInput::Unavailable,
                    None,
                )
                .unwrap();
                let want = baseline_hdr_tonemap(&frame, method, 1000.0, 100.0, desat);
                let (df, du8) = max_abs_diff(&got, &want);
                assert!(df <= 1e-5 && du8 == 0, "tonemap {method:?} desat={desat} df={df}");
            }
        }
    }

    // 8. AiBackgroundMatte fused guided filter parity
    let frame = make_frame(48, 36, true);
    let mask: Vec<f32> = (0..frame.pixels.len())
        .map(|i| ((i * 17) % 101) as f32 / 100.0)
        .collect();
    ctx.prev_matte_alpha = None;
    let got_matte = apply_video_filter(
        &VideoFilter::AiBackgroundMatte {
            mode: AiMatteMode::Cutout,
            blur_radius: 4.0,
            feather: 0.0,
            temporal_smoothing: 0.0,
            edge_refine_radius: 4,
            model_id: String::from("test"),
        },
        &frame,
        &mut ctx,
        AiMatteInput::Success(&mask),
        None,
    )
    .unwrap();
    assert_eq!(ctx.ai_matte_status, AiMatteStatus::Applied);
    let want_alpha = baseline_guided_filter(&frame, &mask, 4, 1e-3);
    let mut max_a_err = 0.0_f32;
    for (p, &wa) in got_matte.pixels.iter().zip(&want_alpha) {
        max_a_err = max_a_err.max((p[3] - wa).abs());
    }
    assert!(max_a_err <= 1e-5, "guided_filter_alpha max_err={max_a_err}");

    // 9. auto_pick_backdrop_color parity
    let chroma = make_chroma_frame(80, 60);
    let got_bg = auto_pick_backdrop_color(&chroma);
    let want_bg = baseline_auto_pick_backdrop(&chroma);
    for c in 0..3 {
        assert!((got_bg[c] - want_bg[c]).abs() <= 1e-5, "backdrop mismatch: {got_bg:?} vs {want_bg:?}");
    }
}

// ---------------------------------------------------------------------------
// 2. Adversarial & edge-case tests (0x0, 1x1, NaN/Inf/neg HDR, extreme bounds)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_zero_and_1x1_frames_never_panic() {
    let empty = FrameBuffer {
        width: 0,
        height: 0,
        pixels: Vec::new(),
    };
    let one = FrameBuffer::filled(1, 1, [0.4, 0.5, 0.6, 0.8]).unwrap();
    let comp = Compositor::new([0.0, 0.0, 0.0, 1.0]);

    // Compositor 0x0 checks
    assert_eq!(empty.sample_clamped(-5, 10), [0.0; 4]);
    assert_eq!(
        sample_linear(&empty, 0.5, 0.5, 1.0, 1.0, Scaler::Lanczos3),
        [0.0; 4]
    );
    assert_eq!(
        scale_frame(&empty, 4, 4, Scaler::Bicubic),
        Err(CompositorError::ZeroDimensions)
    );
    let mut canvas = FrameBuffer::new(8, 8).unwrap();
    comp.draw_layer(
        &mut canvas,
        &CompositorLayer {
            frame: &empty,
            transform: Transform2D::default(),
            blend_mode: BlendMode::Normal,
            opacity: 1.0,
            mix_space: MixColorSpace::Linear,
            scaler: Scaler::Auto,
            visible: true,
        },
    );
    let mut empty_canvas = empty.clone();
    comp.draw_layer(
        &mut empty_canvas,
        &CompositorLayer {
            frame: &one,
            transform: Transform2D::default(),
            blend_mode: BlendMode::Normal,
            opacity: 1.0,
            mix_space: MixColorSpace::Linear,
            scaler: Scaler::Auto,
            visible: true,
        },
    );

    // Filters on 0x0 frame & 0x0 mask
    let mut ctx = FilterContext::new();
    let _ = auto_pick_backdrop_color(&empty);
    for filter in [
        VideoFilter::Deinterlace {
            mode: DeinterlaceMode::MotionAdaptive,
            top_field_first: true,
        },
        VideoFilter::Denoise {
            temporal_strength: 0.5,
            chroma_strength: 0.5,
            radius: 2,
        },
        VideoFilter::Sharpen { amount: 0.5 },
        VideoFilter::Blur {
            kind: BlurKind::Box,
            radius: 5.0,
            passes: 2,
        },
        VideoFilter::Blur {
            kind: BlurKind::Gaussian,
            radius: 5.0,
            passes: 1,
        },
        VideoFilter::DropShadow {
            offset_x: 3.0,
            offset_y: 3.0,
            blur_radius: 4.0,
            color: [0.0, 0.0, 0.0, 0.5],
            spread: 0.5,
        },
        VideoFilter::ImageMaskBlend {
            mode: MaskBlendMode::ColorMultiply,
            mask: Some(empty.clone()),
            color: [1.0; 4],
            stretch: false,
        },
        VideoFilter::LightWrap {
            intensity: 0.5,
            radius: 3.0,
            luma_threshold: 0.2,
            soft_bleed: 0.5,
        },
        VideoFilter::AiBackgroundMatte {
            mode: AiMatteMode::Cutout,
            blur_radius: 4.0,
            feather: 0.2,
            temporal_smoothing: 0.3,
            edge_refine_radius: 2,
            model_id: String::new(),
        },
    ] {
        let _ = apply_video_filter(&filter, &empty, &mut ctx, AiMatteInput::Unavailable, Some(&empty));
    }
    assert_eq!(
        apply_video_filter(
            &VideoFilter::Scroll {
                speed_x_px_s: 10.0,
                speed_y_px_s: 10.0,
                loop_wrap: true,
                limit_width: None,
                limit_height: None,
            },
            &empty,
            &mut ctx,
            AiMatteInput::Unavailable,
            None,
        ),
        Err(FilterError::InvalidDimensions)
    );
    assert_eq!(
        apply_video_filter(
            &VideoFilter::ScaleAspect {
                target_width: 8,
                target_height: 8,
                scaler: Scaler::Bilinear,
                aspect_mode: ScaleAspectMode::FitLetterbox,
            },
            &empty,
            &mut ctx,
            AiMatteInput::Unavailable,
            None,
        ),
        Err(FilterError::InvalidDimensions)
    );

    // 1x1 frame across all scalers and rotated draw_layer
    for scaler in [
        Scaler::Auto,
        Scaler::Point,
        Scaler::Bilinear,
        Scaler::Bicubic,
        Scaler::Lanczos3,
        Scaler::Area,
    ] {
        let up = scale_frame(&one, 9, 7, scaler).unwrap();
        assert_eq!(up.pixels.len(), 63);
        let mut c = FrameBuffer::filled(8, 8, [0.0, 0.0, 0.0, 1.0]).unwrap();
        comp.draw_layer(
            &mut c,
            &CompositorLayer {
                frame: &one,
                transform: Transform2D {
                    pos: [4.0, 4.0],
                    scale: [4.0, 4.0],
                    rot_deg: 45.0,
                    anchor: Anchor::Center,
                    ..Transform2D::default()
                },
                blend_mode: BlendMode::Normal,
                opacity: 1.0,
                mix_space: MixColorSpace::Linear,
                scaler,
                visible: true,
            },
        );
    }
    // 1x1 mask with 0x0 mask edge case on valid frame (must not divide/mod by 0)
    let ok_mask = apply_video_filter(
        &VideoFilter::ImageMaskBlend {
            mode: MaskBlendMode::AlphaMaskAlphaChannel,
            mask: Some(empty),
            color: [1.0, 1.0, 1.0, 0.5],
            stretch: false,
        },
        &one,
        &mut ctx,
        AiMatteInput::Unavailable,
        None,
    )
    .unwrap();
    assert!((ok_mask.pixels[0][3] - 0.4).abs() <= 1e-6);
}

#[test]
fn adversarial_nan_inf_negative_hdr_and_extreme_bounds() {
    let mut ctx = FilterContext::new();

    // 1. HDR ToneMap must map +Inf cleanly to 1.0 (not NaN -> 0.0 black hole!), NaN/-Inf/neg -> 0.0.
    let hdr_extreme = FrameBuffer::from_pixels(
        4,
        1,
        vec![
            [f32::INFINITY, f32::INFINITY, f32::INFINITY, 1.0],
            [f32::NAN, f32::NEG_INFINITY, -5.0, 1.0],
            [10_000.0, 100.0, 0.5, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    .unwrap();
    for method in [
        ToneMapMethod::Reinhard,
        ToneMapMethod::HableFilmic,
        ToneMapMethod::AcesFitted,
        ToneMapMethod::Bt2390Eetf,
    ] {
        let out = apply_video_filter(
            &VideoFilter::HdrToneMap {
                method,
                source_peak_nits: 1000.0,
                target_peak_nits: 100.0,
                desaturate_highlights: 0.25,
            },
            &hdr_extreme,
            &mut ctx,
            AiMatteInput::Unavailable,
            None,
        )
        .unwrap();
        for c in 0..3 {
            assert!(
                out.pixels[0][c] >= 0.99 && out.pixels[0][c].is_finite(),
                "{method:?} +Inf specular should converge to ~1.0, got {}",
                out.pixels[0][c]
            );
            assert!(
                out.pixels[1][c] <= 1e-6 && out.pixels[1][c] >= 0.0,
                "{method:?} NaN/-Inf/neg must map to ~0.0, got {}",
                out.pixels[1][c]
            );
            assert!(out.pixels[2][c].is_finite());
        }
    }

    // 2. blend_pixel with +Inf HDR & opaque canvas must not turn into 0.0 via 0.0 * inf = NaN,
    //    and near-opaque (1.0 - 5e-7) over bright HDR canvas must preserve background linear energy.
    let blended = blend_pixel(
        [0.5, 0.5, 0.5, 1.0],
        [f32::INFINITY, 2.0, -1.0, 1.0],
        BlendMode::Normal,
        1.0,
        MixColorSpace::Linear,
    );
    assert!(blended[0].is_infinite() && blended[0].is_sign_positive());
    assert_eq!(blended[1], 2.0);
    assert_eq!(blended[2], 0.0);

    let near_op = 1.0_f32 - 5e-7_f32;
    let hdr_bg = [10_000.0_f32, 0.0, 0.0, 1.0];
    let fg_px = [0.0_f32, 0.0, 0.0, 1.0];
    let got_near = blend_pixel(hdr_bg, fg_px, BlendMode::Normal, near_op, MixColorSpace::Linear);
    let want_near = baseline_blend_pixel(hdr_bg, fg_px, BlendMode::Normal, near_op, MixColorSpace::Linear);
    assert!(
        (got_near[0] - want_near[0]).abs() <= 1e-4 && got_near[0] > 0.003,
        "near-opaque HDR blend dropped background energy: got={got_near:?} want={want_near:?}"
    );

    // 3. Box blur with +Inf/NaN must NOT suffer inf - inf = NaN corruption across the rest of the row
    let mut inf_frame = FrameBuffer::filled(16, 4, [0.5, 0.5, 0.5, 1.0]).unwrap();
    inf_frame.set_pixel(2, 1, [f32::INFINITY, 0.5, 0.5, 1.0]);
    let blurred = apply_video_filter(
        &VideoFilter::Blur {
            kind: BlurKind::Box,
            radius: 2.0,
            passes: 1,
        },
        &inf_frame,
        &mut ctx,
        AiMatteInput::Unavailable,
        None,
    )
    .unwrap();
    // Far right pixels (outside radius 2 of x=2) MUST remain finite ~0.5!
    assert!(
        (blurred.get_pixel(15, 1).unwrap()[0] - 0.5).abs() <= 1e-5,
        "box blur non-finite fallback leaked into clean pixels: {:?}",
        blurred.get_pixel(15, 1)
    );

    // 4. Extreme CropPad overflow, extreme DropShadow offsets, non-finite Transform2D
    let small = make_frame(8, 8, true);
    assert_eq!(
        apply_video_filter(
            &VideoFilter::CropPad {
                top: i32::MAX,
                right: i32::MAX,
                bottom: i32::MAX,
                left: i32::MAX,
                pad_color: [0.0; 4],
            },
            &small,
            &mut ctx,
            AiMatteInput::Unavailable,
            None,
        ),
        Err(FilterError::InvalidDimensions)
    );
    let _ = apply_video_filter(
        &VideoFilter::DropShadow {
            offset_x: 1e20,
            offset_y: -1e20,
            blur_radius: f32::NAN,
            color: [0.0, 0.0, 0.0, 1.0],
            spread: 1.0,
        },
        &small,
        &mut ctx,
        AiMatteInput::Unavailable,
        None,
    )
    .unwrap();

    let comp = Compositor::new([0.0, 0.0, 0.0, 1.0]);
    let mut canvas = FrameBuffer::new(16, 16).unwrap();
    comp.draw_layer(
        &mut canvas,
        &CompositorLayer {
            frame: &small,
            transform: Transform2D {
                pos: [f32::NAN, f32::INFINITY],
                scale: [f32::NAN, -1e30],
                rot_deg: f32::NAN,
                ..Transform2D::default()
            },
            blend_mode: BlendMode::Normal,
            opacity: f32::NAN,
            mix_space: MixColorSpace::Linear,
            scaler: Scaler::Lanczos3,
            visible: true,
        },
    );
    assert_eq!(
        sample_linear(&small, f32::NAN, f32::INFINITY, 1.0, 1.0, Scaler::Area),
        [0.0; 4]
    );
}

// ---------------------------------------------------------------------------
// 3. Paired microbenchmark (fast in debug, full 720p/1080p table in --release;
//    NO brittle wall-clock speedup threshold assertions!)
// ---------------------------------------------------------------------------

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn bench_ms<T, F: FnMut() -> T>(warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        black_box(f());
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        black_box(f());
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    median_ms(times)
}

#[test]
fn paired_video_compositor_benchmark_and_parity() {
    let (w, h, warmup, iters) = if cfg!(debug_assertions) {
        (64_u32, 36_u32, 0_usize, 1_usize)
    } else {
        (1280_u32, 720_u32, 1_usize, 5_usize)
    };
    let (up_w, up_h) = if cfg!(debug_assertions) {
        (96_u32, 54_u32)
    } else {
        (1920_u32, 1080_u32)
    };

    let frame = make_frame(w, h, true);
    let frame_alpha = make_frame(w, h, false);
    let mask_small = make_frame(w / 4, h / 4, false);
    let lut = make_non_identity_lut(33);
    let chroma = make_chroma_frame(w, h);
    let comp = Compositor::new([0.05, 0.08, 0.12, 1.0]);
    let mut ctx = FilterContext::new();
    ctx.timestamp_us = 2_500_000;

    // 1. scale_frame Lanczos3 (720p -> 1080p)
    let base_l3 = bench_ms(warmup, iters, || {
        baseline_scale_lanczos3_full_tmp(black_box(&frame), up_w, up_h)
    });
    let opt_l3 = bench_ms(warmup, iters, || {
        scale_frame(black_box(&frame), up_w, up_h, Scaler::Lanczos3).unwrap()
    });
    let (df, du8) = max_abs_diff(
        &scale_frame(&frame, up_w, up_h, Scaler::Lanczos3).unwrap(),
        &baseline_scale_lanczos3_full_tmp(&frame, up_w, up_h),
    );
    assert!(df <= 1e-5 && du8 <= 1, "bench lanczos3 parity df={df} du8={du8}");

    // 2. Rotated draw_layer Lanczos3 (30 deg)
    let rot_layer = CompositorLayer {
        frame: &frame,
        transform: Transform2D {
            pos: [w as f32 * 0.5, h as f32 * 0.5],
            scale: [0.85, 0.85],
            rot_deg: 30.0,
            anchor: Anchor::Center,
            ..Transform2D::default()
        },
        blend_mode: BlendMode::Normal,
        opacity: 0.9,
        mix_space: MixColorSpace::Linear,
        scaler: Scaler::Lanczos3,
        visible: true,
    };
    let base_rot = bench_ms(warmup, iters, || {
        let mut c = FrameBuffer::filled(w, h, comp.background).unwrap();
        baseline_draw_layer_rotated(&mut c, black_box(&rot_layer));
        c
    });
    let opt_rot = bench_ms(warmup, iters, || {
        let mut c = FrameBuffer::filled(w, h, comp.background).unwrap();
        comp.draw_layer(&mut c, black_box(&rot_layer));
        c
    });

    // 3. Axis-aligned 1:1 Normal Linear blend (full-frame composite)
    let aa_layer = CompositorLayer {
        frame: &frame_alpha,
        transform: Transform2D::default(),
        blend_mode: BlendMode::Normal,
        opacity: 0.8,
        mix_space: MixColorSpace::Linear,
        scaler: Scaler::Point,
        visible: true,
    };
    let base_blend = bench_ms(warmup, iters, || {
        let mut c = frame.clone();
        for (d, &s) in c.pixels.iter_mut().zip(&frame_alpha.pixels) {
            *d = baseline_blend_pixel(*d, s, BlendMode::Normal, 0.8, MixColorSpace::Linear);
        }
        c
    });
    let opt_blend = bench_ms(warmup, iters, || {
        let mut c = frame.clone();
        comp.draw_layer(&mut c, black_box(&aa_layer));
        c
    });

    // 4. Box blur radius=12 (O(W*H*R) -> O(W*H) sliding window)
    let box_f = VideoFilter::Blur {
        kind: BlurKind::Box,
        radius: 12.0,
        passes: 1,
    };
    let base_box = bench_ms(warmup, iters, || {
        baseline_blur(black_box(&frame), BlurKind::Box, 12.0, 1)
    });
    let opt_box = bench_ms(warmup, iters, || {
        apply_video_filter(&box_f, black_box(&frame), &mut ctx, AiMatteInput::Unavailable, None)
            .unwrap()
    });

    // 5. Gaussian blur radius=8, 2 passes (symmetric-folded L1-tiled + fused premul)
    let gauss_f = VideoFilter::Blur {
        kind: BlurKind::Gaussian,
        radius: 8.0,
        passes: 2,
    };
    let base_gauss = bench_ms(warmup, iters, || {
        baseline_blur(black_box(&frame_alpha), BlurKind::Gaussian, 8.0, 2)
    });
    let opt_gauss = bench_ms(warmup, iters, || {
        apply_video_filter(
            &gauss_f,
            black_box(&frame_alpha),
            &mut ctx,
            AiMatteInput::Unavailable,
            None,
        )
        .unwrap()
    });

    // 6. DropShadow radius=8 (4ch RGBA blur -> 1ch scalar alpha blur + fused composite)
    let shadow_f = VideoFilter::DropShadow {
        offset_x: 6.0,
        offset_y: 8.0,
        blur_radius: 8.0,
        color: [0.0, 0.0, 0.0, 0.7],
        spread: 0.3,
    };
    let base_shadow = bench_ms(warmup, iters, || {
        baseline_drop_shadow(black_box(&frame_alpha), 6.0, 8.0, 8.0, [0.0, 0.0, 0.0, 0.7], 0.3)
    });
    let opt_shadow = bench_ms(warmup, iters, || {
        apply_video_filter(
            &shadow_f,
            black_box(&frame_alpha),
            &mut ctx,
            AiMatteInput::Unavailable,
            None,
        )
        .unwrap()
    });

    // 7. ApplyLut 33^3 (hoisted inv_span, zero floorf, zero divisions)
    let lut_f = VideoFilter::ApplyLut {
        path: String::new(),
        lut: lut.clone(),
        intensity: 1.0,
    };
    let base_lut = bench_ms(warmup, iters, || baseline_apply_lut(black_box(&frame), &lut, 1.0));
    let opt_lut = bench_ms(warmup, iters, || {
        apply_video_filter(&lut_f, black_box(&frame), &mut ctx, AiMatteInput::Unavailable, None)
            .unwrap()
    });

    // 8. ImageMaskBlend stretched (precomputed x_map, zero per-pixel u64 div)
    let mask_f = VideoFilter::ImageMaskBlend {
        mode: MaskBlendMode::ColorMultiply,
        mask: Some(mask_small.clone()),
        color: [0.95, 0.9, 0.85, 1.0],
        stretch: true,
    };
    let base_mask = bench_ms(warmup, iters, || {
        baseline_image_mask_blend(
            black_box(&frame),
            MaskBlendMode::ColorMultiply,
            Some(&mask_small),
            [0.95, 0.9, 0.85, 1.0],
            true,
        )
    });
    let opt_mask = bench_ms(warmup, iters, || {
        apply_video_filter(&mask_f, black_box(&frame), &mut ctx, AiMatteInput::Unavailable, None)
            .unwrap()
    });

    // 9. Scroll wrapped (O(W) x_map instead of O(W*H) fract/floorf)
    let scroll_f = VideoFilter::Scroll {
        speed_x_px_s: 42.5,
        speed_y_px_s: 15.25,
        loop_wrap: true,
        limit_width: None,
        limit_height: None,
    };
    let base_scroll = bench_ms(warmup, iters, || {
        baseline_scroll(black_box(&frame), 2_500_000, 42.5, 15.25, true)
    });
    let opt_scroll = bench_ms(warmup, iters, || {
        apply_video_filter(&scroll_f, black_box(&frame), &mut ctx, AiMatteInput::Unavailable, None)
            .unwrap()
    });

    // 10. AiBackgroundMatte guided filter (18 allocs / 12 passes -> 3 allocs / 4 passes)
    let ai_mask: Vec<f32> = (0..frame.pixels.len())
        .map(|i| ((i * 13) % 97) as f32 / 96.0)
        .collect();
    let matte_f = VideoFilter::AiBackgroundMatte {
        mode: AiMatteMode::Cutout,
        blur_radius: 4.0,
        feather: 0.0,
        temporal_smoothing: 0.0,
        edge_refine_radius: 4,
        model_id: String::from("bench"),
    };
    let base_matte = bench_ms(warmup, iters, || {
        baseline_guided_filter(black_box(&frame), &ai_mask, 4, 1e-3)
    });
    let opt_matte = bench_ms(warmup, iters, || {
        ctx.prev_matte_alpha = None;
        apply_video_filter(
            &matte_f,
            black_box(&frame),
            &mut ctx,
            AiMatteInput::Success(&ai_mask),
            None,
        )
        .unwrap()
    });

    // 11. HdrToneMap AcesFitted + desat
    let tm_f = VideoFilter::HdrToneMap {
        method: ToneMapMethod::AcesFitted,
        source_peak_nits: 1000.0,
        target_peak_nits: 100.0,
        desaturate_highlights: 0.25,
    };
    let base_tm = bench_ms(warmup, iters, || {
        baseline_hdr_tonemap(black_box(&frame), ToneMapMethod::AcesFitted, 1000.0, 100.0, 0.25)
    });
    let opt_tm = bench_ms(warmup, iters, || {
        apply_video_filter(&tm_f, black_box(&frame), &mut ctx, AiMatteInput::Unavailable, None)
            .unwrap()
    });

    // 12. auto_pick_backdrop_color (border-only scan + zero sqrtf)
    let base_pick = bench_ms(warmup, iters, || baseline_auto_pick_backdrop(black_box(&chroma)));
    let opt_pick = bench_ms(warmup, iters, || auto_pick_backdrop_color(black_box(&chroma)));

    // 13. Multi-filter chain smoke (verifies process_filter_chain end-to-end)
    let mut chain = FilterChain::new();
    for (id, filter) in [
        VideoFilter::ColorWheels4Way {
            lift: ColorWheel { r: -0.02, g: 0.0, b: 0.02, master: 0.0 },
            gamma: ColorWheel { r: 1.1, g: 1.0, b: 0.95, master: 0.0 },
            gain: ColorWheel::ONE,
            offset: ColorWheel::ZERO,
            saturation: 1.08,
        },
        VideoFilter::LegacyColor {
            brightness: 0.01,
            contrast: 1.05,
            gamma: 1.0,
            saturation: 1.1,
            hue_shift_deg: 12.0,
            opacity: 1.0,
        },
        VideoFilter::ApplyLut {
            path: String::new(),
            lut,
            intensity: 0.75,
        },
        tm_f,
    ]
    .into_iter()
    .enumerate()
    {
        chain
            .add(FilterEntry {
                id: id as u64 + 1,
                name: format!("s{id}"),
                enabled: true,
                filter,
            })
            .unwrap();
    }
    let out_chain = process_filter_chain(&chain, &frame, &mut ctx, AiMatteInput::Unavailable, None)
        .unwrap();
    assert_eq!(out_chain.width, w);
    assert_eq!(out_chain.height, h);

    if !cfg!(debug_assertions) {
        println!(
            "\n=== CABARET-CORE VIDEO & COMPOSITOR BENCH ({w}x{h} / {up_w}x{up_h}, median ms, --release) ==="
        );
        let rows = [
            ("scale_frame Lanczos3 (720->1080)", base_l3, opt_l3),
            ("draw_layer rotated 30° Lanczos3 ", base_rot, opt_rot),
            ("draw_layer 1:1 Normal Linear    ", base_blend, opt_blend),
            ("Blur::Box r=12 p=1 (sliding)    ", base_box, opt_box),
            ("Blur::Gaussian r=8 p=2 (tiled)  ", base_gauss, opt_gauss),
            ("DropShadow r=8 (1ch alpha blur) ", base_shadow, opt_shadow),
            ("ApplyLut 33^3 (hoisted/no-div)  ", base_lut, opt_lut),
            ("ImageMaskBlend stretch (x_map)  ", base_mask, opt_mask),
            ("Scroll wrapped (O(W) x_map)     ", base_scroll, opt_scroll),
            ("AiMatte guided_filter (4ch+2ch) ", base_matte, opt_matte),
            ("HdrToneMap AcesFitted + desat   ", base_tm, opt_tm),
            ("auto_pick_backdrop_color        ", base_pick, opt_pick),
        ];
        for (name, b, o) in rows {
            println!("{name}: {b:7.3} ms -> {o:7.3} ms ({:5.2}x)", b / o.max(1e-6));
        }
    }
}
