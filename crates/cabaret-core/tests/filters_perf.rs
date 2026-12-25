//! Accuracy parity tests and `--release` micro-benchmarks for `cabaret_core::filters`.

use std::hint::black_box;
use std::time::Instant;

use cabaret_core::compositor::{FrameBuffer, LinearRgba};
use cabaret_core::filters::{
    apply_video_filter, process_filter_chain, AiMatteInput, AiMatteMode, BlurKind, ColorWheel,
    DeinterlaceMode, FilterChain, FilterContext, FilterEntry, Lut3D, ToneMapMethod, VideoFilter,
};

fn make_test_frame(width: u32, height: u32) -> FrameBuffer {
    let w = width as usize;
    let h = height as usize;
    let mut pixels = Vec::with_capacity(w * h);
    let mut state = 0x1234_5678_9ABC_DEF0u64;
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

            // Mix smooth gradients, sharp step edges, dark shadows, and occasional HDR peaks.
            let step = if x < w / 2 { 0.08 } else { 0.78 };
            let mut r = (step + 0.15 * fx + 0.12 * n1).max(0.0);
            let mut g = (0.12 + 0.65 * fy - 0.10 * n1 + 0.08 * n2).max(0.0);
            let b = (0.80 * (1.0 - fx) * fy + 0.14 * n2).max(0.0);
            if (x % 37 == 0) && (y % 29 == 0) {
                r *= 3.2;
                g *= 2.1;
            }
            let a = if (x + y) % 19 == 0 { 0.65 } else { 1.0 };
            pixels.push([r, g, b, a]);
        }
    }
    FrameBuffer::from_pixels(width, height, pixels).expect("frame")
}

#[inline]
fn ref_clamp01(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else {
        x.clamp(0.0, 1.0)
    }
}

#[inline]
fn ref_lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn ref_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if libm::fabsf(span) < 1e-7 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ref_clamp01((x - edge0) / span);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn ref_rec709_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn ref_rgb_to_ycbcr_709(rgb: [f32; 3]) -> [f32; 3] {
    let y = ref_rec709_luma(rgb);
    let cb = (rgb[2] - y) / 1.8556;
    let cr = (rgb[0] - y) / 1.5748;
    [y, cb, cr]
}

#[inline]
fn ref_ycbcr_709_to_rgb(ycc: [f32; 3]) -> [f32; 3] {
    let y = ycc[0];
    let cb = ycc[1];
    let cr = ycc[2];
    let r = y + 1.5748 * cr;
    let b = y + 1.8556 * cb;
    let g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
    [r, g, b]
}

/// Exact original reference implementation of `apply_denoise` using `libm::expf`.
fn ref_apply_denoise(
    frame: &FrameBuffer,
    prev: Option<&FrameBuffer>,
    temporal_strength: f32,
    chroma_strength: f32,
    radius: u8,
) -> FrameBuffer {
    let mut out = frame.clone();
    let w = frame.width as i32;
    let h = frame.height as i32;
    let r = (radius as i32).clamp(1, 4);
    let temp_s = ref_clamp01(temporal_strength);
    let chroma_s = ref_clamp01(chroma_strength);

    for y in 0..h {
        for x in 0..w {
            let center = frame.sample_clamped(x, y);
            let c_luma = ref_rec709_luma([center[0], center[1], center[2]]);
            let mut sum_cb = 0.0_f32;
            let mut sum_cr = 0.0_f32;
            let mut wsum = 0.0_f32;

            for dy in -r..=r {
                for dx in -r..=r {
                    let s = frame.sample_clamped(x + dx, y + dy);
                    let ycc = ref_rgb_to_ycbcr_709([s[0], s[1], s[2]]);
                    let dl = ycc[0] - c_luma;
                    let weight = libm::expf(-(dl * dl) / 0.005);
                    sum_cb += ycc[1] * weight;
                    sum_cr += ycc[2] * weight;
                    wsum += weight;
                }
            }

            let center_ycc = ref_rgb_to_ycbcr_709([center[0], center[1], center[2]]);
            let filt_cb = if wsum > 1e-6 { sum_cb / wsum } else { center_ycc[1] };
            let filt_cr = if wsum > 1e-6 { sum_cr / wsum } else { center_ycc[2] };

            let cb = ref_lerp(center_ycc[1], filt_cb, chroma_s);
            let cr = ref_lerp(center_ycc[2], filt_cr, chroma_s);
            let mut rgb = ref_ycbcr_709_to_rgb([center_ycc[0], cb, cr]);

            if temp_s > 0.0 {
                if let Some(pf) = prev {
                    if pf.width == frame.width && pf.height == frame.height {
                        let p = pf.pixels[(y as usize) * (w as usize) + (x as usize)];
                        let diff = libm::fabsf(rgb[0] - p[0])
                            .max(libm::fabsf(rgb[1] - p[1]))
                            .max(libm::fabsf(rgb[2] - p[2]));
                        let motion_gate = 1.0 - ref_smoothstep(0.03, 0.15, diff);
                        let blend = temp_s * motion_gate;
                        rgb = [
                            ref_lerp(rgb[0], p[0], blend),
                            ref_lerp(rgb[1], p[1], blend),
                            ref_lerp(rgb[2], p[2], blend),
                        ];
                    }
                }
            }

            let idx = (y as usize) * (w as usize) + (x as usize);
            out.pixels[idx] = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0), center[3]];
        }
    }
    out
}

/// Exact original reference implementation of `apply_color_wheels` using `libm::powf`.
fn ref_apply_color_wheels(
    frame: &FrameBuffer,
    lift: ColorWheel,
    gamma: ColorWheel,
    gain: ColorWheel,
    offset: ColorWheel,
    saturation: f32,
) -> FrameBuffer {
    let mut out = frame.clone();
    let lift_c = [
        lift.r + lift.master,
        lift.g + lift.master,
        lift.b + lift.master,
    ];
    let gamma_c = [
        (gamma.r + gamma.master).max(0.05),
        (gamma.g + gamma.master).max(0.05),
        (gamma.b + gamma.master).max(0.05),
    ];
    let gain_c = [
        (gain.r + gain.master).max(0.0),
        (gain.g + gain.master).max(0.0),
        (gain.b + gain.master).max(0.0),
    ];
    let offset_c = [
        offset.r + offset.master,
        offset.g + offset.master,
        offset.b + offset.master,
    ];

    for p in &mut out.pixels {
        let mut rgb = [p[0], p[1], p[2]];
        for c in 0..3 {
            let v = (rgb[c] + lift_c[c] * (1.0 - rgb[c])) * gain_c[c] + offset_c[c];
            let v = v.max(0.0);
            rgb[c] = libm::powf(v, 1.0 / gamma_c[c]);
        }
        let luma = ref_rec709_luma(rgb);
        for c in 0..3 {
            rgb[c] = (luma + (rgb[c] - luma) * saturation).max(0.0);
        }
        p[0] = rgb[0];
        p[1] = rgb[1];
        p[2] = rgb[2];
    }
    out
}

/// Exact original reference implementation of `apply_legacy_color` using `libm::powf`.
fn ref_apply_legacy_color(
    frame: &FrameBuffer,
    brightness: f32,
    contrast: f32,
    gamma: f32,
    saturation: f32,
    hue_shift_deg: f32,
    opacity: f32,
) -> FrameBuffer {
    let mut out = frame.clone();
    let inv_gamma = 1.0 / gamma.max(0.05);
    let rad = hue_shift_deg * (core::f32::consts::PI / 180.0);
    let cos_h = libm::cosf(rad);
    let sin_h = libm::sinf(rad);
    let k = 1.0 / 3.0;
    let sqrt_k = libm::sqrtf(k);

    for p in &mut out.pixels {
        let mut rgb = [
            libm::powf(p[0].max(0.0), inv_gamma),
            libm::powf(p[1].max(0.0), inv_gamma),
            libm::powf(p[2].max(0.0), inv_gamma),
        ];
        for c in 0..3 {
            rgb[c] = ((rgb[c] - 0.5) * contrast + 0.5 + brightness).max(0.0);
        }
        let luma = ref_rec709_luma(rgb);
        for c in 0..3 {
            rgb[c] = luma + (rgb[c] - luma) * saturation;
        }
        if libm::fabsf(hue_shift_deg) > 1e-4 {
            let dot = (rgb[0] + rgb[1] + rgb[2]) * k;
            let cross = [
                (rgb[2] - rgb[1]) * sqrt_k,
                (rgb[0] - rgb[2]) * sqrt_k,
                (rgb[1] - rgb[0]) * sqrt_k,
            ];
            for c in 0..3 {
                rgb[c] = rgb[c] * cos_h + cross[c] * sin_h + dot * (1.0 - cos_h);
            }
        }
        p[0] = rgb[0].max(0.0);
        p[1] = rgb[1].max(0.0);
        p[2] = rgb[2].max(0.0);
        p[3] = ref_clamp01(p[3] * opacity);
    }
    out
}

fn max_frame_diff(a: &FrameBuffer, b: &FrameBuffer) -> (f32, u8) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let mut max_abs = 0.0_f32;
    for (pa, pb) in a.pixels.iter().zip(b.pixels.iter()) {
        for c in 0..4 {
            let d = (pa[c] - pb[c]).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
    }
    let a8 = a.to_srgb_rgba8();
    let b8 = b.to_srgb_rgba8();
    let mut max_u8 = 0u8;
    for (&x, &y) in a8.iter().zip(b8.iter()) {
        max_u8 = max_u8.max(x.abs_diff(y));
    }
    (max_abs, max_u8)
}

#[test]
fn denoise_matches_exact_expf_reference() {
    let mut worst_abs = 0.0_f32;
    let mut worst_u8 = 0u8;

    for &(w, h) in &[(1, 1), (3, 5), (17, 13), (64, 48)] {
        let frame = make_test_frame(w, h);
        let prev = make_test_frame(w, h);
        for radius in [1u8, 2, 3, 4] {
            for &(temp_s, chroma_s, use_prev) in &[
                (0.0_f32, 0.8_f32, false),
                (0.45, 0.75, true),
                (0.6, 0.0, true),
                (0.0, 1.0, false),
            ] {
                let mut ctx = FilterContext::new();
                if use_prev {
                    ctx.prev_frame = Some(prev.clone());
                }
                let got = apply_video_filter(
                    &VideoFilter::Denoise {
                        temporal_strength: temp_s,
                        chroma_strength: chroma_s,
                        radius,
                    },
                    &frame,
                    &mut ctx,
                    AiMatteInput::Unavailable,
                    None,
                )
                .expect("denoise");
                let expected = ref_apply_denoise(
                    &frame,
                    if use_prev { Some(&prev) } else { None },
                    temp_s,
                    chroma_s,
                    radius,
                );
                let (d_abs, d_u8) = max_frame_diff(&got, &expected);
                worst_abs = worst_abs.max(d_abs);
                worst_u8 = worst_u8.max(d_u8);
                assert!(
                    d_abs <= 1e-4,
                    "denoise mismatch ({w}x{h} r={radius} ts={temp_s} cs={chroma_s}): max_abs={d_abs} max_u8={d_u8}"
                );
                assert!(
                    d_u8 <= 1,
                    "denoise u8 mismatch ({w}x{h} r={radius}): max_u8={d_u8}"
                );
            }
        }
    }
    eprintln!(
        "[cabaret denoise parity] worst_abs_f32={worst_abs:.3e}, worst_srgb_u8={worst_u8}"
    );
}

#[test]
fn color_wheels_and_legacy_color_match_exact_powf_reference() {
    let mut frame = make_test_frame(64, 48);
    // Inject explicit deep shadows, midtones, exact zero, and HDR values.
    let probe_vals: [LinearRgba; 8] = [
        [0.0, 0.0, 0.0, 1.0],
        [1e-6, 1e-4, 0.002, 1.0],
        [0.01, 0.05, 0.18, 0.5],
        [0.5, 0.75, 1.0, 1.0],
        [1.5, 2.5, 4.0, 1.0],
        [8.0, 16.0, 32.0, 1.0],
        [0.000_01, 0.003, 0.999, 0.8],
        [120.0, 0.000_5, 0.333, 1.0],
    ];
    for (i, &p) in probe_vals.iter().enumerate() {
        frame.pixels[i] = p;
    }

    let mut worst_cw_abs = 0.0_f32;
    let mut worst_cw_u8 = 0u8;
    let mut worst_lc_abs = 0.0_f32;
    let mut worst_lc_u8 = 0u8;

    let mut ctx = FilterContext::new();
    for &g in &[0.35_f32, 0.7, 1.0, 1.35, 2.2] {
        let lift = ColorWheel {
            r: -0.02,
            g: 0.01,
            b: 0.03,
            master: 0.0,
        };
        let gamma = ColorWheel {
            r: g,
            g: g * 0.9,
            b: g * 1.1,
            master: 0.0,
        };
        let gain = ColorWheel {
            r: 1.05,
            g: 0.98,
            b: 1.02,
            master: 0.0,
        };
        let offset = ColorWheel {
            r: 0.005,
            g: -0.002,
            b: 0.0,
            master: 0.0,
        };
        let got_cw = apply_video_filter(
            &VideoFilter::ColorWheels4Way {
                lift,
                gamma,
                gain,
                offset,
                saturation: 1.15,
            },
            &frame,
            &mut ctx,
            AiMatteInput::Unavailable,
            None,
        )
        .expect("cw");
        let exp_cw = ref_apply_color_wheels(&frame, lift, gamma, gain, offset, 1.15);
        for (pa, pb) in got_cw.pixels.iter().zip(exp_cw.pixels.iter()) {
            for c in 0..4 {
                let abs_err = (pa[c] - pb[c]).abs();
                let rel_err = abs_err / pb[c].abs().max(1.0);
                worst_cw_abs = worst_cw_abs.max(rel_err);
                assert!(
                    rel_err <= 1e-4,
                    "color_wheels g={g} c={c}: got={} exp={} rel_err={rel_err}",
                    pa[c],
                    pb[c]
                );
            }
        }
        let (_, u8_err) = max_frame_diff(&got_cw, &exp_cw);
        worst_cw_u8 = worst_cw_u8.max(u8_err);
        assert!(u8_err <= 1, "color_wheels u8 err {u8_err}");

        let got_lc = apply_video_filter(
            &VideoFilter::LegacyColor {
                brightness: 0.03,
                contrast: 1.12,
                gamma: g,
                saturation: 1.1,
                hue_shift_deg: 18.0,
                opacity: 0.9,
            },
            &frame,
            &mut ctx,
            AiMatteInput::Unavailable,
            None,
        )
        .expect("lc");
        let exp_lc = ref_apply_legacy_color(&frame, 0.03, 1.12, g, 1.1, 18.0, 0.9);
        for (pa, pb) in got_lc.pixels.iter().zip(exp_lc.pixels.iter()) {
            for c in 0..4 {
                let abs_err = (pa[c] - pb[c]).abs();
                let rel_err = abs_err / pb[c].abs().max(1.0);
                worst_lc_abs = worst_lc_abs.max(rel_err);
                assert!(
                    rel_err <= 1e-4,
                    "legacy_color g={g} c={c}: got={} exp={} rel_err={rel_err}",
                    pa[c],
                    pb[c]
                );
            }
        }
        let (_, u8_err_lc) = max_frame_diff(&got_lc, &exp_lc);
        worst_lc_u8 = worst_lc_u8.max(u8_err_lc);
        assert!(u8_err_lc <= 1, "legacy_color u8 err {u8_err_lc}");
    }
    eprintln!(
        "[cabaret color parity] cw_rel={worst_cw_abs:.3e} u8={worst_cw_u8}, lc_rel={worst_lc_abs:.3e} u8={worst_lc_u8}"
    );
}

#[test]
fn process_filter_chain_matches_sequential_filters_and_preserves_state() {
    let f1 = make_test_frame(48, 36);
    let f2 = make_test_frame(48, 36);
    let bg = make_test_frame(48, 36);
    let lut = Lut3D::identity(8).expect("lut");
    let mask = vec![0.75_f32; 48 * 36];

    let mut chain = FilterChain::new();
    let specs = vec![
        VideoFilter::Deinterlace {
            mode: DeinterlaceMode::MotionAdaptive,
            top_field_first: true,
        },
        VideoFilter::Denoise {
            temporal_strength: 0.4,
            chroma_strength: 0.8,
            radius: 2,
        },
        VideoFilter::ColorWheels4Way {
            lift: ColorWheel::ZERO,
            gamma: ColorWheel {
                r: 1.1,
                g: 1.0,
                b: 0.95,
                master: 0.0,
            },
            gain: ColorWheel::ONE,
            offset: ColorWheel::ZERO,
            saturation: 1.1,
        },
        VideoFilter::Sharpen { amount: 0.3 },
        VideoFilter::Blur {
            kind: BlurKind::Gaussian,
            radius: 2.0,
            passes: 2,
        },
        VideoFilter::ApplyLut {
            path: String::from("id.cube"),
            lut,
            intensity: 0.5,
        },
        VideoFilter::AiBackgroundMatte {
            mode: AiMatteMode::BackgroundBlur,
            blur_radius: 2.0,
            feather: 0.1,
            temporal_smoothing: 0.4,
            edge_refine_radius: 2,
            model_id: String::from("seg"),
        },
        VideoFilter::LightWrap {
            intensity: 0.5,
            radius: 2.0,
            luma_threshold: 0.2,
            soft_bleed: 0.2,
        },
        VideoFilter::HdrToneMap {
            method: ToneMapMethod::AcesFitted,
            source_peak_nits: 1000.0,
            target_peak_nits: 100.0,
            desaturate_highlights: 0.2,
        },
    ];
    for (idx, filter) in specs.into_iter().enumerate() {
        chain
            .add(FilterEntry {
                id: idx as u64 + 1,
                name: format!("f{idx}"),
                enabled: true,
                filter,
            })
            .unwrap();
    }

    let mut ctx_chain = FilterContext::new();
    let mut ctx_seq = FilterContext::new();

    for frame in [&f1, &f2] {
        let out_chain = process_filter_chain(
            &chain,
            frame,
            &mut ctx_chain,
            AiMatteInput::Success(&mask),
            Some(&bg),
        )
        .expect("chain");

        let mut cur = frame.clone();
        for entry in &chain.entries {
            if entry.enabled {
                cur = apply_video_filter(
                    &entry.filter,
                    &cur,
                    &mut ctx_seq,
                    AiMatteInput::Success(&mask),
                    Some(&bg),
                )
                .expect("seq");
            }
        }
        ctx_seq.prev_frame = Some(frame.clone());

        let (d_abs, d_u8) = max_frame_diff(&out_chain, &cur);
        assert!(
            d_abs <= 1e-5,
            "chain vs seq mismatch: max_abs={d_abs} max_u8={d_u8}"
        );
        assert_eq!(ctx_chain.prev_frame, ctx_seq.prev_frame);
        assert_eq!(ctx_chain.ai_matte_status, ctx_seq.ai_matte_status);
    }
}

#[test]
fn chroma_key_color_key_sharpen_and_blur_match_exact_reference() {
    let frame = make_test_frame(48, 36);
    let mut ctx = FilterContext::new();

    // 1. ChromaKey exact parity against sqrtf reference
    let key_rgb = [0.05_f32, 0.85, 0.05];
    let sim = 0.18_f32;
    let sm = 0.08_f32;
    let spill = 0.7_f32;
    let got_ck = apply_video_filter(
        &VideoFilter::ChromaKey {
            key_color_rgb: key_rgb,
            auto_backdrop_pick: false,
            similarity: sim,
            smoothness: sm,
            spill_suppression: spill,
        },
        &frame,
        &mut ctx,
        AiMatteInput::Unavailable,
        None,
    )
    .unwrap();
    let mut exp_ck = frame.clone();
    let key_ycc = ref_rgb_to_ycbcr_709(key_rgb);
    let key_mag = libm::sqrtf(key_ycc[1] * key_ycc[1] + key_ycc[2] * key_ycc[2]);
    let key_dir = [key_ycc[1] / key_mag, key_ycc[2] / key_mag];
    for p in &mut exp_ck.pixels {
        let ycc = ref_rgb_to_ycbcr_709([p[0], p[1], p[2]]);
        let dist = libm::sqrtf((ycc[1] - key_ycc[1]).powi(2) + (ycc[2] - key_ycc[2]).powi(2));
        p[3] = ref_clamp01(p[3] * ref_smoothstep(sim, sim + sm, dist));
        let proj = ycc[1] * key_dir[0] + ycc[2] * key_dir[1];
        if proj > 0.0 {
            let cap = p[0].max(p[2]);
            if p[1] > cap {
                p[1] = ref_lerp(p[1], cap, spill);
            }
        }
    }
    let (d_ck, u8_ck) = max_frame_diff(&got_ck, &exp_ck);
    assert!(d_ck <= 1e-5 && u8_ck == 0, "chroma_key err {d_ck} u8={u8_ck}");

    // 2. ColorKey exact parity
    let got_col = apply_video_filter(
        &VideoFilter::ColorKey {
            key_color_rgb: [0.2, 0.5, 0.3],
            similarity: 0.2,
            smoothness: 0.1,
        },
        &frame,
        &mut ctx,
        AiMatteInput::Unavailable,
        None,
    )
    .unwrap();
    let mut exp_col = frame.clone();
    for p in &mut exp_col.pixels {
        let d = libm::sqrtf((p[0] - 0.2).powi(2) + (p[1] - 0.5).powi(2) + (p[2] - 0.3).powi(2));
        p[3] = ref_clamp01(p[3] * ref_smoothstep(0.2, 0.3, d));
    }
    let (d_col, u8_col) = max_frame_diff(&got_col, &exp_col);
    assert!(d_col <= 1e-5 && u8_col == 0, "color_key err {d_col} u8={u8_col}");

    // 3. Sharpen exact parity
    let k = 0.45_f32;
    let got_sh = apply_video_filter(
        &VideoFilter::Sharpen { amount: k },
        &frame,
        &mut ctx,
        AiMatteInput::Unavailable,
        None,
    )
    .unwrap();
    let mut exp_sh = frame.clone();
    for y in 0..frame.height as i32 {
        for x in 0..frame.width as i32 {
            let c = frame.sample_clamped(x, y);
            let n = frame.sample_clamped(x, y - 1);
            let s = frame.sample_clamped(x, y + 1);
            let wp = frame.sample_clamped(x - 1, y);
            let ep = frame.sample_clamped(x + 1, y);
            let idx = (y as usize) * (frame.width as usize) + (x as usize);
            for ch in 0..3 {
                exp_sh.pixels[idx][ch] =
                    (c[ch] * (1.0 + 4.0 * k) - k * (n[ch] + s[ch] + wp[ch] + ep[ch])).max(0.0);
            }
        }
    }
    let (d_sh, u8_sh) = max_frame_diff(&got_sh, &exp_sh);
    assert!(d_sh <= 1e-5 && u8_sh == 0, "sharpen err {d_sh} u8={u8_sh}");

    // 4. Gaussian Blur exact parity
    let got_bl = apply_video_filter(
        &VideoFilter::Blur {
            kind: BlurKind::Gaussian,
            radius: 3.0,
            passes: 1,
        },
        &frame,
        &mut ctx,
        AiMatteInput::Unavailable,
        None,
    )
    .unwrap();
    // Reference separable blur
    let r = 3i32;
    let sigma = (r as f32 * 0.5).max(0.5);
    let two_sig2 = 2.0 * sigma * sigma;
    let mut wts: Vec<f32> = (-r..=r)
        .map(|k| libm::expf(-(k as f32 * k as f32) / two_sig2))
        .collect();
    let wsum: f32 = wts.iter().sum();
    for wt in &mut wts {
        *wt /= wsum;
    }
    let w = frame.width as i32;
    let h = frame.height as i32;
    let mut horiz = vec![[0.0_f32; 4]; frame.pixels.len()];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0_f32; 4];
            for (i, dk) in (-r..=r).enumerate() {
                let s = frame.sample_clamped(x + dk, y);
                let a = ref_clamp01(s[3]);
                let wt = wts[i];
                acc[0] += s[0] * a * wt;
                acc[1] += s[1] * a * wt;
                acc[2] += s[2] * a * wt;
                acc[3] += a * wt;
            }
            horiz[(y as usize) * (w as usize) + (x as usize)] = acc;
        }
    }
    let mut exp_bl = frame.clone();
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0_f32; 4];
            for (i, dk) in (-r..=r).enumerate() {
                let cy = (y + dk).clamp(0, h - 1) as usize;
                let s = horiz[cy * (w as usize) + (x as usize)];
                let wt = wts[i];
                for c in 0..4 {
                    acc[c] += s[c] * wt;
                }
            }
            let a = ref_clamp01(acc[3]);
            let idx = (y as usize) * (w as usize) + (x as usize);
            exp_bl.pixels[idx] = if a <= 1e-6 {
                [0.0; 4]
            } else {
                [acc[0] / a, acc[1] / a, acc[2] / a, a]
            };
        }
    }
    let (d_bl, u8_bl) = max_frame_diff(&got_bl, &exp_bl);
    assert!(d_bl <= 1e-5 && u8_bl == 0, "blur err {d_bl} u8={u8_bl}");
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn bench_ms<F: FnMut() -> FrameBuffer>(warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        black_box(f());
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let out = f();
        black_box(out);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    median_ms(times)
}

#[test]
#[ignore]
fn bench_filters_release() {
    let f_360 = make_test_frame(640, 360);
    let f_720 = make_test_frame(1280, 720);
    let f_1080 = make_test_frame(1920, 1080);

    let mut ctx = FilterContext::new();

    let denoise_r2 = VideoFilter::Denoise {
        temporal_strength: 0.35,
        chroma_strength: 0.75,
        radius: 2,
    };
    let denoise_r4 = VideoFilter::Denoise {
        temporal_strength: 0.35,
        chroma_strength: 0.75,
        radius: 4,
    };

    ctx.prev_frame = Some(f_360.clone());
    let ms_ref_dn_r2_360 = bench_ms(1, 3, || {
        ref_apply_denoise(black_box(&f_360), Some(&f_360), 0.35, 0.75, 2)
    });
    let ms_dn_r2_360 = bench_ms(1, 5, || {
        apply_video_filter(&denoise_r2, black_box(&f_360), &mut ctx, AiMatteInput::Unavailable, None).unwrap()
    });
    let ms_ref_dn_r4_360 = bench_ms(1, 3, || {
        ref_apply_denoise(black_box(&f_360), Some(&f_360), 0.35, 0.75, 4)
    });
    let ms_dn_r4_360 = bench_ms(1, 5, || {
        apply_video_filter(&denoise_r4, black_box(&f_360), &mut ctx, AiMatteInput::Unavailable, None).unwrap()
    });

    ctx.prev_frame = Some(f_720.clone());
    let ms_dn_r2_720 = bench_ms(1, 5, || {
        apply_video_filter(&denoise_r2, black_box(&f_720), &mut ctx, AiMatteInput::Unavailable, None).unwrap()
    });

    ctx.prev_frame = Some(f_1080.clone());
    let ms_ref_dn_r2_1080 = bench_ms(0, 3, || {
        ref_apply_denoise(black_box(&f_1080), Some(&f_1080), 0.35, 0.75, 2)
    });
    let ms_dn_r2_1080 = bench_ms(1, 5, || {
        apply_video_filter(&denoise_r2, black_box(&f_1080), &mut ctx, AiMatteInput::Unavailable, None).unwrap()
    });

    let cw = VideoFilter::ColorWheels4Way {
        lift: ColorWheel { r: -0.02, g: 0.0, b: 0.02, master: 0.0 },
        gamma: ColorWheel { r: 1.15, g: 1.05, b: 0.92, master: 0.0 },
        gain: ColorWheel { r: 1.08, g: 1.0, b: 0.96, master: 0.0 },
        offset: ColorWheel::ZERO,
        saturation: 1.12,
    };
    let ms_ref_cw_1080 = bench_ms(1, 3, || {
        ref_apply_color_wheels(
            black_box(&f_1080),
            ColorWheel { r: -0.02, g: 0.0, b: 0.02, master: 0.0 },
            ColorWheel { r: 1.15, g: 1.05, b: 0.92, master: 0.0 },
            ColorWheel { r: 1.08, g: 1.0, b: 0.96, master: 0.0 },
            ColorWheel::ZERO,
            1.12,
        )
    });
    let ms_cw_1080 = bench_ms(1, 5, || {
        apply_video_filter(&cw, black_box(&f_1080), &mut ctx, AiMatteInput::Unavailable, None).unwrap()
    });

    let lc = VideoFilter::LegacyColor {
        brightness: 0.02,
        contrast: 1.1,
        gamma: 1.25,
        saturation: 1.1,
        hue_shift_deg: 10.0,
        opacity: 1.0,
    };
    let ms_ref_lc_1080 = bench_ms(1, 3, || {
        ref_apply_legacy_color(black_box(&f_1080), 0.02, 1.1, 1.25, 1.1, 10.0, 1.0)
    });
    let ms_lc_1080 = bench_ms(1, 5, || {
        apply_video_filter(&lc, black_box(&f_1080), &mut ctx, AiMatteInput::Unavailable, None).unwrap()
    });

    let blur_720 = VideoFilter::Blur {
        kind: BlurKind::Gaussian,
        radius: 4.0,
        passes: 2,
    };
    let ms_blur_720 = bench_ms(1, 5, || {
        apply_video_filter(&blur_720, black_box(&f_720), &mut ctx, AiMatteInput::Unavailable, None).unwrap()
    });

    let mut chain = FilterChain::new();
    for (id, f) in [
        denoise_r2.clone(),
        cw.clone(),
        VideoFilter::Sharpen { amount: 0.35 },
        VideoFilter::ChromaKey {
            key_color_rgb: [0.0, 0.8, 0.0],
            auto_backdrop_pick: false,
            similarity: 0.15,
            smoothness: 0.05,
            spill_suppression: 0.5,
        },
        VideoFilter::HdrToneMap {
            method: ToneMapMethod::AcesFitted,
            source_peak_nits: 1000.0,
            target_peak_nits: 100.0,
            desaturate_highlights: 0.25,
        },
    ]
    .into_iter()
    .enumerate()
    {
        chain
            .add(FilterEntry {
                id: id as u64 + 1,
                name: format!("s{id}"),
                enabled: true,
                filter: f,
            })
            .unwrap();
    }
    ctx.prev_frame = Some(f_720.clone());
    let ms_chain_720 = bench_ms(1, 5, || {
        process_filter_chain(&chain, black_box(&f_720), &mut ctx, AiMatteInput::Unavailable, None).unwrap()
    });

    ctx.prev_frame = Some(f_1080.clone());
    let ms_chain_1080 = bench_ms(1, 5, || {
        process_filter_chain(&chain, black_box(&f_1080), &mut ctx, AiMatteInput::Unavailable, None).unwrap()
    });

    println!("=== CABARET-CORE FILTERS BENCH (paired REF -> OPT median ms, --release) ===");
    println!(
        "denoise r=2  640x360 : {ms_ref_dn_r2_360:.2} -> {ms_dn_r2_360:.2} ms ({:.1}x)",
        ms_ref_dn_r2_360 / ms_dn_r2_360
    );
    println!(
        "denoise r=4  640x360 : {ms_ref_dn_r4_360:.2} -> {ms_dn_r4_360:.2} ms ({:.1}x)",
        ms_ref_dn_r4_360 / ms_dn_r4_360
    );
    println!("denoise r=2 1280x720 : {ms_dn_r2_720:.2} ms");
    println!(
        "denoise r=2 1920x1080: {ms_ref_dn_r2_1080:.2} -> {ms_dn_r2_1080:.2} ms ({:.1}x)",
        ms_ref_dn_r2_1080 / ms_dn_r2_1080
    );
    println!(
        "wheels      1920x1080: {ms_ref_cw_1080:.2} -> {ms_cw_1080:.2} ms ({:.1}x)",
        ms_ref_cw_1080 / ms_cw_1080
    );
    println!(
        "legacy_clr  1920x1080: {ms_ref_lc_1080:.2} -> {ms_lc_1080:.2} ms ({:.1}x)",
        ms_ref_lc_1080 / ms_lc_1080
    );
    println!("blur r4 p2  1280x720 : {ms_blur_720:.2} ms");
    println!("5-stg chain 1280x720 : {ms_chain_720:.2} ms");
    println!("5-stg chain 1920x1080: {ms_chain_1080:.2} ms");
}
