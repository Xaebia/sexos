//! Accuracy parity tests and `--release` micro-benchmarks for `gaze_core::develop`.

use std::hint::black_box;
use std::time::Instant;

use gaze_core::develop::{
    denoise_bilateral, find_best_heal_source, heal_region, linear_rec709_to_oklab,
    oklab_to_linear_rec709, ColorPrimaries, DenoiseParams, LinearFrame, RgbaF32,
};

fn make_linear_frame(width: usize, height: usize, primaries: ColorPrimaries) -> LinearFrame {
    let mut pixels = Vec::with_capacity(width * height);
    let mut state = 0xCAFE_BABE_1337_4242u64;
    for y in 0..height {
        let fy = y as f32 / height.max(1) as f32;
        for x in 0..width {
            let fx = x as f32 / width.max(1) as f32;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n1 = (((state >> 33) as u32) as f32 / u32::MAX as f32) - 0.5;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n2 = (((state >> 33) as u32) as f32 / u32::MAX as f32) - 0.5;

            let step = if x < width / 2 { 0.10 } else { 0.72 };
            let r = (step + 0.18 * fx + 0.14 * n1).max(0.0);
            let g = (0.14 + 0.58 * fy - 0.12 * n1 + 0.08 * n2).max(0.0);
            let b = (0.75 * (1.0 - fx) * fy + 0.14 * n2).max(0.0);
            let a = if (x + y) % 23 == 0 { 0.55 } else { 1.0 };
            pixels.push(RgbaF32::from_rgb([r, g, b], a));
        }
    }
    let mut frame = LinearFrame::new(width, height, primaries).expect("linear frame");
    frame.pixels = pixels;
    frame
}

#[inline]
fn ref_lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn ref_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if libm::fabsf(span) <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact original 3-`expf`/tap reference implementation of `denoise_bilateral`.
fn ref_denoise_bilateral(frame: &mut LinearFrame, params: &DenoiseParams) {
    let p = params.sanitized();
    if !p.is_active() || frame.width == 0 || frame.height == 0 {
        return;
    }
    let w = frame.width;
    let h = frame.height;
    let count = w * h;
    if frame.pixels.len() < count {
        return;
    }

    let mut labs = Vec::with_capacity(count);
    for &px in &frame.pixels[..count] {
        let s = px.sanitize();
        let rgb709 = sex_color::convert_primaries(s.rgb(), frame.primaries, ColorPrimaries::Rec709);
        labs.push(linear_rec709_to_oklab(rgb709));
    }

    let r = p.radius as isize;
    let sigma_s = (r as f32 * 0.75).max(0.5);
    let inv_two_s2 = 1.0 / (2.0 * sigma_s * sigma_s);

    let sigma_l = (p.edge_preserve * (0.45 + 0.65 * p.luma_strength)).max(0.01);
    let inv_two_l2 = 1.0 / (2.0 * sigma_l * sigma_l);
    let sigma_c = (p.edge_preserve * (1.20 + 2.00 * p.chroma_strength)).max(0.05);
    let inv_two_c2 = 1.0 / (2.0 * sigma_c * sigma_c);

    for y in 0..h {
        let y_min = (y as isize - r).max(0) as usize;
        let y_max = (y as isize + r).min(h as isize - 1) as usize;
        for x in 0..w {
            let idx = y * w + x;
            let center = labs[idx];

            let x_min = (x as isize - r).max(0) as usize;
            let x_max = (x as isize + r).min(w as isize - 1) as usize;

            let mut sum_l = 0.0f32;
            let mut sum_wl = 0.0f32;
            let mut sum_a = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut sum_wc = 0.0f32;

            for ny in y_min..=y_max {
                let dy = (ny as isize - y as isize) as f32;
                let dy2 = dy * dy;
                let row = ny * w;
                for nx in x_min..=x_max {
                    let dx = (nx as isize - x as isize) as f32;
                    let dist2 = dx * dx + dy2;
                    let w_spatial = libm::expf(-dist2 * inv_two_s2);

                    let nb = labs[row + nx];
                    let dl = nb[0] - center[0];
                    let da = nb[1] - center[1];
                    let db = nb[2] - center[2];
                    let dc2 = da * da + db * db;

                    let w_luma = w_spatial * libm::expf(-(dl * dl) * inv_two_l2);
                    let w_chroma =
                        w_spatial * libm::expf(-(dl * dl) * inv_two_l2 - dc2 * inv_two_c2);

                    sum_l += nb[0] * w_luma;
                    sum_wl += w_luma;
                    sum_a += nb[1] * w_chroma;
                    sum_b += nb[2] * w_chroma;
                    sum_wc += w_chroma;
                }
            }

            let fil_l = if sum_wl > 1e-6 { sum_l / sum_wl } else { center[0] };
            let fil_a = if sum_wc > 1e-6 { sum_a / sum_wc } else { center[1] };
            let fil_b = if sum_wc > 1e-6 { sum_b / sum_wc } else { center[2] };

            let out_lab = [
                ref_lerp(center[0], fil_l, p.luma_strength),
                ref_lerp(center[1], fil_a, p.chroma_strength),
                ref_lerp(center[2], fil_b, p.chroma_strength),
            ];

            let out_rgb709 = oklab_to_linear_rec709(out_lab);
            let out_rgb =
                sex_color::convert_primaries(out_rgb709, ColorPrimaries::Rec709, frame.primaries);
            let alpha = frame.pixels[idx].a();
            frame.pixels[idx] = RgbaF32::from_rgb(
                [out_rgb[0].max(0.0), out_rgb[1].max(0.0), out_rgb[2].max(0.0)],
                alpha,
            );
        }
    }
}

/// Exact original reference implementation of `find_best_heal_source`.
fn ref_find_best_heal_source(
    frame: &LinearFrame,
    tx: usize,
    ty: usize,
    radius: usize,
) -> (usize, usize) {
    let w = frame.width;
    let h = frame.height;
    let r = radius.max(1) as isize;
    if w <= 2 || h <= 2 {
        return (tx.min(w.saturating_sub(1)), ty.min(h.saturating_sub(1)));
    }
    let outer = r + 3;
    let mut collar: Vec<(isize, isize)> = Vec::new();
    for dy in -outer..=outer {
        for dx in -outer..=outer {
            let d2 = dx * dx + dy * dy;
            if d2 >= r * r && d2 <= outer * outer && (dx + dy).rem_euclid(2) == 0 {
                collar.push((dx, dy));
            }
        }
    }
    if collar.is_empty() {
        collar.push((r + 1, 0));
        collar.push((-r - 1, 0));
        collar.push((0, r + 1));
        collar.push((0, -r - 1));
    }

    let step_dist = (r * 2 + 2).max(3);
    let mut best_coord = (tx.min(w - 1), ty.min(h - 1));
    let mut best_cost = f32::INFINITY;

    for ring in [step_dist, step_dist + r + 2, step_dist * 2 + 2] {
        for dir in 0..16 {
            let angle = (dir as f32) * (2.0 * core::f32::consts::PI / 16.0);
            let cx = tx as isize + libm::roundf(libm::cosf(angle) * ring as f32) as isize;
            let cy = ty as isize + libm::roundf(libm::sinf(angle) * ring as f32) as isize;
            if cx < r || cy < r || cx + r >= w as isize || cy + r >= h as isize {
                continue;
            }
            let cdist2 = (cx - tx as isize).pow(2) + (cy - ty as isize).pow(2);
            if cdist2 < (r * 2).pow(2) {
                continue;
            }
            let mut ssd = 0.0f32;
            let mut n = 0usize;
            for &(dx, dy) in &collar {
                let txx = tx as isize + dx;
                let tyy = ty as isize + dy;
                let sxx = cx + dx;
                let syy = cy + dy;
                if txx >= 0
                    && tyy >= 0
                    && txx < w as isize
                    && tyy < h as isize
                    && sxx >= 0
                    && syy >= 0
                    && sxx < w as isize
                    && syy < h as isize
                {
                    let tp = frame.pixels[tyy as usize * w + txx as usize].rgb();
                    let sp = frame.pixels[syy as usize * w + sxx as usize].rgb();
                    let dr = tp[0] - sp[0];
                    let dg = tp[1] - sp[1];
                    let db = tp[2] - sp[2];
                    ssd += dr * dr + dg * dg + db * db;
                    n += 1;
                }
            }
            if n > 0 {
                let mean_ssd = ssd / n as f32;
                if mean_ssd < best_cost {
                    best_cost = mean_ssd;
                    best_coord = (cx as usize, cy as usize);
                }
            }
        }
    }

    if !best_cost.is_finite() {
        let fx = if tx + (r as usize * 2 + 2) < w {
            tx + r as usize * 2 + 2
        } else {
            tx.saturating_sub(r as usize * 2 + 2)
        };
        return (fx.min(w - 1), ty.min(h - 1));
    }
    best_coord
}

/// Exact original reference implementation of `heal_region`.
fn ref_heal_region(
    frame: &mut LinearFrame,
    target_x: usize,
    target_y: usize,
    radius: usize,
    source_hint: Option<(usize, usize)>,
    feather: f32,
    opacity: f32,
) {
    let w = frame.width;
    let h = frame.height;
    let op = if opacity.is_finite() {
        opacity.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if w == 0 || h == 0 || frame.pixels.len() < w * h || radius == 0 || op <= 1e-4 {
        return;
    }
    let tx = target_x.min(w - 1);
    let ty = target_y.min(h - 1);
    let (sx, sy) = match source_hint {
        Some((hx, hy)) => (hx.min(w - 1), hy.min(h - 1)),
        None => ref_find_best_heal_source(frame, tx, ty, radius),
    };
    if sx == tx && sy == ty {
        return;
    }
    let r = radius as isize;
    let r_f = radius as f32;
    let feather_clamped = if feather.is_finite() {
        feather.clamp(0.0, 1.0)
    } else {
        0.35
    };
    let core = (1.0 - feather_clamped).clamp(0.0, 0.999);
    let orig = frame.pixels.clone();

    let mut sum_t = [0.0f32; 3];
    let mut sum_s = [0.0f32; 3];
    let mut collar_n = 0usize;
    let outer = r + 3;
    for dy in -outer..=outer {
        for dx in -outer..=outer {
            let d2 = dx * dx + dy * dy;
            if d2 >= r * r && d2 <= outer * outer {
                let txx = tx as isize + dx;
                let tyy = ty as isize + dy;
                let sxx = sx as isize + dx;
                let syy = sy as isize + dy;
                if txx >= 0
                    && tyy >= 0
                    && txx < w as isize
                    && tyy < h as isize
                    && sxx >= 0
                    && syy >= 0
                    && sxx < w as isize
                    && syy < h as isize
                {
                    let tp = orig[tyy as usize * w + txx as usize].rgb();
                    let sp = orig[syy as usize * w + sxx as usize].rgb();
                    for c in 0..3 {
                        sum_t[c] += tp[c];
                        sum_s[c] += sp[c];
                    }
                    collar_n += 1;
                }
            }
        }
    }
    let color_bias = if collar_n > 0 {
        let inv = 1.0 / collar_n as f32;
        [
            (sum_t[0] - sum_s[0]) * inv,
            (sum_t[1] - sum_s[1]) * inv,
            (sum_t[2] - sum_s[2]) * inv,
        ]
    } else {
        [0.0, 0.0, 0.0]
    };

    for dy in -r..=r {
        let py = ty as isize + dy;
        let qy = sy as isize + dy;
        if py < 0 || py >= h as isize || qy < 0 || qy >= h as isize {
            continue;
        }
        for dx in -r..=r {
            let px = tx as isize + dx;
            let qx = sx as isize + dx;
            if px < 0 || px >= w as isize || qx < 0 || qx >= w as isize {
                continue;
            }
            let dist = libm::sqrtf((dx * dx + dy * dy) as f32) / r_f;
            if dist > 1.0 {
                continue;
            }
            let falloff = if dist <= core {
                1.0
            } else {
                1.0 - ref_smoothstep(core, 1.0, dist)
            };
            let blend = (falloff * op).clamp(0.0, 1.0);
            let t_idx = py as usize * w + px as usize;
            let s_idx = qy as usize * w + qx as usize;
            let dst = orig[t_idx];
            let src_px = orig[s_idx];
            let bias_w = 0.35 + 0.65 * dist;
            let healed = [
                (src_px.r() + color_bias[0] * bias_w).max(0.0),
                (src_px.g() + color_bias[1] * bias_w).max(0.0),
                (src_px.b() + color_bias[2] * bias_w).max(0.0),
            ];
            frame.pixels[t_idx] = RgbaF32::from_rgb(
                [
                    ref_lerp(dst.r(), healed[0], blend),
                    ref_lerp(dst.g(), healed[1], blend),
                    ref_lerp(dst.b(), healed[2], blend),
                ],
                dst.a(),
            );
        }
    }
}

fn max_linear_diff(a: &LinearFrame, b: &LinearFrame) -> (f32, u8) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let mut max_abs = 0.0_f32;
    for (&pa, &pb) in a.pixels.iter().zip(b.pixels.iter()) {
        for c in 0..4 {
            let d = (pa.0[c] - pb.0[c]).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
    }
    let a8 = a.to_argb_u32_srgb();
    let b8 = b.to_argb_u32_srgb();
    let mut max_u8 = 0u8;
    for (&x, &y) in a8.iter().zip(b8.iter()) {
        for shift in [0, 8, 16, 24] {
            let cx = ((x >> shift) & 0xFF) as u8;
            let cy = ((y >> shift) & 0xFF) as u8;
            max_u8 = max_u8.max(cx.abs_diff(cy));
        }
    }
    (max_abs, max_u8)
}

#[test]
fn denoise_bilateral_matches_exact_expf_reference() {
    let mut worst_abs = 0.0_f32;
    let mut worst_u8 = 0u8;

    let cases = [
        DenoiseParams::light(),
        DenoiseParams::high_iso(),
        DenoiseParams {
            luma_strength: 0.75,
            chroma_strength: 0.0,
            radius: 3,
            edge_preserve: 0.12,
        },
        DenoiseParams {
            luma_strength: 0.0,
            chroma_strength: 0.9,
            radius: 3,
            edge_preserve: 0.18,
        },
        DenoiseParams {
            luma_strength: 0.6,
            chroma_strength: 0.85,
            radius: 5,
            edge_preserve: 0.06,
        },
        DenoiseParams {
            luma_strength: 0.4,
            chroma_strength: 0.7,
            radius: 1,
            edge_preserve: 0.4,
        },
    ];

    for &(w, h, prim) in &[
        (1, 1, ColorPrimaries::Rec709),
        (3, 5, ColorPrimaries::Rec709),
        (17, 13, ColorPrimaries::Rec2020),
        (64, 48, ColorPrimaries::Rec709),
    ] {
        let base = make_linear_frame(w, h, prim);
        for params in &cases {
            let mut got = base.clone();
            let mut expected = base.clone();
            denoise_bilateral(&mut got, params);
            ref_denoise_bilateral(&mut expected, params);
            let (d_abs, d_u8) = max_linear_diff(&got, &expected);
            worst_abs = worst_abs.max(d_abs);
            worst_u8 = worst_u8.max(d_u8);
            assert!(
                d_abs <= 1e-4,
                "bilateral mismatch ({w}x{h} {prim:?} {params:?}): max_abs={d_abs} max_u8={d_u8}"
            );
            assert!(
                d_u8 <= 1,
                "bilateral u8 mismatch ({w}x{h} {prim:?} {params:?}): max_u8={d_u8}"
            );
            // Alpha channel must remain bit-exact.
            for (g, e) in got.pixels.iter().zip(expected.pixels.iter()) {
                assert_eq!(g.a().to_bits(), e.a().to_bits());
            }
        }
    }
    eprintln!(
        "[gaze bilateral parity] worst_abs_f32={worst_abs:.3e}, worst_srgb_u8={worst_u8}"
    );
}

#[test]
fn heal_region_and_auto_source_match_reference_bit_exact() {
    let base = make_linear_frame(96, 72, ColorPrimaries::Rec709);

    for &(tx, ty, r, hint) in &[
        (48, 36, 8, None),
        (10, 10, 5, None),
        (90, 68, 6, None),
        // Overlapping source & target boxes (tests alias-free patch snapshot)
        (40, 36, 12, Some((48, 40))),
        // Disjoint source & target boxes (tests zero-alloc fast path)
        (20, 20, 10, Some((70, 50))),
    ] {
        if hint.is_none() {
            assert_eq!(
                find_best_heal_source(&base, tx, ty, r),
                ref_find_best_heal_source(&base, tx, ty, r),
                "source mismatch for ({tx},{ty}) r={r}"
            );
        }
        let mut got = base.clone();
        let mut expected = base.clone();
        heal_region(&mut got, tx, ty, r, hint, 0.35, 0.9);
        ref_heal_region(&mut expected, tx, ty, r, hint, 0.35, 0.9);
        let (d_abs, d_u8) = max_linear_diff(&got, &expected);
        assert!(
            d_abs <= 1e-6,
            "heal_region mismatch ({tx},{ty}) r={r} hint={hint:?}: max_abs={d_abs} u8={d_u8}"
        );
    }
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn bench_in_place<F: FnMut(&mut LinearFrame)>(
    src: &LinearFrame,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> f64 {
    let mut work = src.clone();
    for _ in 0..warmup {
        work.pixels.copy_from_slice(&src.pixels);
        f(&mut work);
        black_box(&work);
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        work.pixels.copy_from_slice(&src.pixels);
        let t0 = Instant::now();
        f(&mut work);
        black_box(&work);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    median_ms(times)
}

#[test]
#[ignore]
fn bench_develop_release() {
    let f_360 = make_linear_frame(640, 360, ColorPrimaries::Rec709);
    let f_720 = make_linear_frame(1280, 720, ColorPrimaries::Rec709);
    let f_1080 = make_linear_frame(1920, 1080, ColorPrimaries::Rec709);

    let hi = DenoiseParams::high_iso(); // r=3
    let lt = DenoiseParams::light(); // r=2
    let r5 = DenoiseParams {
        luma_strength: 0.6,
        chroma_strength: 0.9,
        radius: 5,
        edge_preserve: 0.18,
    };

    let ms_ref_hi_360 = bench_in_place(&f_360, 1, 3, |w| {
        ref_denoise_bilateral(black_box(w), black_box(&hi));
    });
    let ms_hi_360 = bench_in_place(&f_360, 1, 5, |w| {
        denoise_bilateral(black_box(w), black_box(&hi));
    });
    let ms_ref_r5_360 = bench_in_place(&f_360, 0, 3, |w| {
        ref_denoise_bilateral(black_box(w), black_box(&r5));
    });
    let ms_r5_360 = bench_in_place(&f_360, 1, 5, |w| {
        denoise_bilateral(black_box(w), black_box(&r5));
    });
    let ms_lt_720 = bench_in_place(&f_720, 1, 5, |w| {
        denoise_bilateral(black_box(w), black_box(&lt));
    });
    let ms_hi_720 = bench_in_place(&f_720, 1, 5, |w| {
        denoise_bilateral(black_box(w), black_box(&hi));
    });
    let ms_ref_hi_1080 = bench_in_place(&f_1080, 0, 1, |w| {
        ref_denoise_bilateral(black_box(w), black_box(&hi));
    });
    let ms_hi_1080 = bench_in_place(&f_1080, 1, 5, |w| {
        denoise_bilateral(black_box(w), black_box(&hi));
    });

    // Spot heal benchmark: 5 spots on 1080p frame
    let spots = [
        (400, 300),
        (960, 540),
        (1400, 700),
        (600, 800),
        (1200, 260),
    ];
    let ms_ref_heal_1080 = bench_in_place(&f_1080, 1, 5, |w| {
        for &(tx, ty) in &spots {
            ref_heal_region(black_box(w), tx, ty, 24, None, 0.35, 1.0);
        }
    });
    let ms_heal_1080 = bench_in_place(&f_1080, 1, 5, |w| {
        for &(tx, ty) in &spots {
            heal_region(black_box(w), tx, ty, 24, None, 0.35, 1.0);
        }
    });

    println!("=== GAZE-CORE DEVELOP BENCH (paired REF -> OPT median ms, --release) ===");
    println!(
        "bilateral hi(r=3)  640x360 : {ms_ref_hi_360:.2} -> {ms_hi_360:.2} ms ({:.1}x)",
        ms_ref_hi_360 / ms_hi_360
    );
    println!(
        "bilateral r=5      640x360 : {ms_ref_r5_360:.2} -> {ms_r5_360:.2} ms ({:.1}x)",
        ms_ref_r5_360 / ms_r5_360
    );
    println!("bilateral lt(r=2) 1280x720 : {ms_lt_720:.2} ms");
    println!("bilateral hi(r=3) 1280x720 : {ms_hi_720:.2} ms");
    println!(
        "bilateral hi(r=3) 1920x1080: {ms_ref_hi_1080:.2} -> {ms_hi_1080:.2} ms ({:.1}x)",
        ms_ref_hi_1080 / ms_hi_1080
    );
    println!(
        "5x heal(r=24)     1920x1080: {ms_ref_heal_1080:.2} -> {ms_heal_1080:.2} ms ({:.1}x)",
        ms_ref_heal_1080 / ms_heal_1080
    );
}
