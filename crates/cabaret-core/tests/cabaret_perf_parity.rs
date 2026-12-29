//! Parity and regression tests for `cabaret-core` sRGB LUTs, separable 2-pass scaling
//! (`scale_frame` & axis-aligned `Compositor::draw_layer`), and precomputed-twiddle FFT audio DSP.

use std::collections::BTreeMap;

use cabaret_core::audio::{
    AudioFilter, AudioFilterEntry, AudioMixer, AudioStrip, ChannelLayout, R128Meter, StripId,
};
use cabaret_core::compositor::{
    blend_pixel, sample_linear, scale_frame, Anchor, BlendMode, BoundsMode, Compositor,
    CompositorError, CompositorLayer, CropRect, FrameBuffer, LinearRgba, MixColorSpace, Scaler,
    Transform2D,
};

fn ref_srgb_to_linear(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        libm::powf((c + 0.055) / 1.055, 2.4)
    }
}

fn ref_linear_to_srgb(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
    }
}

fn ref_linear_to_srgb_u8(c: f32) -> u8 {
    let raw = ref_linear_to_srgb(c);
    let s = if raw.is_nan() {
        0.0
    } else {
        raw.clamp(0.0, 1.0)
    };
    libm::roundf(s * 255.0).clamp(0.0, 255.0) as u8
}

fn ref_blend_channel(s: f32, d: f32, mode: BlendMode) -> f32 {
    match mode {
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
    }
}

fn ref_blend_pixel_srgb(
    dst: LinearRgba,
    src: LinearRgba,
    mode: BlendMode,
    opacity: f32,
) -> LinearRgba {
    let clamp01 = |x: f32| if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
    let sa = clamp01(src[3] * clamp01(opacity));
    if sa <= 1e-6 {
        return dst;
    }
    let da = clamp01(dst[3]);
    let sr = [
        ref_linear_to_srgb(src[0]),
        ref_linear_to_srgb(src[1]),
        ref_linear_to_srgb(src[2]),
    ];
    let dr = [
        ref_linear_to_srgb(dst[0]),
        ref_linear_to_srgb(dst[1]),
        ref_linear_to_srgb(dst[2]),
    ];
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let mut out_rgb = [0.0_f32; 3];
    for c in 0..3 {
        let b = ref_blend_channel(sr[c], dr[c], mode);
        let premul = sa * (1.0 - da) * sr[c] + da * (1.0 - sa) * dr[c] + sa * da * b;
        out_rgb[c] = ref_srgb_to_linear(premul / out_a);
    }
    [out_rgb[0], out_rgb[1], out_rgb[2], out_a]
}

fn ref_scale_frame_2d(
    frame: &FrameBuffer,
    dst_w: u32,
    dst_h: u32,
    scaler: Scaler,
) -> FrameBuffer {
    let mut out = FrameBuffer::new(dst_w, dst_h).unwrap();
    let sx_ratio = dst_w as f32 / frame.width as f32;
    let sy_ratio = dst_h as f32 / frame.height as f32;
    for y in 0..dst_h {
        let sy = (y as f32 + 0.5) / sy_ratio;
        for x in 0..dst_w {
            let sx = (x as f32 + 0.5) / sx_ratio;
            let p = sample_linear(frame, sx, sy, sx_ratio, sy_ratio, scaler);
            out.set_pixel(x, y, p);
        }
    }
    out
}

fn ref_draw_layer_scalar(canvas: &mut FrameBuffer, layer: &CompositorLayer<'_>) {
    let res = layer
        .transform
        .resolve(layer.frame.width as f32, layer.frame.height as f32);
    if res.cropped_size[0] <= 0.0 || res.cropped_size[1] <= 0.0 {
        return;
    }
    if res.effective_scale[0].abs() < 1e-6 || res.effective_scale[1].abs() < 1e-6 {
        return;
    }
    let min_x = libm::floorf(res.aabb.x).max(0.0) as u32;
    let min_y = libm::floorf(res.aabb.y).max(0.0) as u32;
    let max_x = libm::floorf(res.aabb.right() + 1.0).min(canvas.width as f32) as u32;
    let max_y = libm::floorf(res.aabb.bottom() + 1.0).min(canvas.height as f32) as u32;
    if min_x >= max_x || min_y >= max_y {
        return;
    }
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
    let inv_sx = 1.0 / res.effective_scale[0];
    let inv_sy = 1.0 / res.effective_scale[1];

    for y in min_y..max_y {
        let py = y as f32 + 0.5 - layer.transform.pos[1];
        for x in min_x..max_x {
            let px = x as f32 + 0.5 - layer.transform.pos[0];
            let bx = px * c + py * s + ax;
            let by = -px * s + py * c + ay;
            if res.clip_to_box
                && (bx < 0.0 || bx >= res.box_size[0] || by < 0.0 || by >= res.box_size[1])
            {
                continue;
            }
            let lx = (bx - res.inner_offset[0]) * inv_sx.abs();
            let ly = (by - res.inner_offset[1]) * inv_sy.abs();
            if lx < 0.0 || lx >= cw || ly < 0.0 || ly >= ch {
                continue;
            }
            let u = if layer.transform.flip_h { cw - lx } else { lx };
            let v = if layer.transform.flip_v { ch - ly } else { ly };
            let sample = sample_linear(
                layer.frame,
                crop_l + u,
                crop_t + v,
                res.effective_scale[0],
                res.effective_scale[1],
                layer.scaler,
            );
            let dst = canvas.get_pixel(x, y).unwrap_or([0.0; 4]);
            let out = blend_pixel(dst, sample, layer.blend_mode, layer.opacity, layer.mix_space);
            canvas.set_pixel(x, y, out);
        }
    }
}

fn make_rich_frame(w: u32, h: u32) -> FrameBuffer {
    let mut fb = FrameBuffer::new(w, h).unwrap();
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            let r = (0.1 + 0.85 * fx + 0.1 * libm::sinf(x as f32 * 0.9)).clamp(0.0, 1.0);
            let g = (0.15 + 0.75 * fy + 0.1 * libm::cosf(y as f32 * 0.7)).clamp(0.0, 1.0);
            let b = ((x.wrapping_mul(37) ^ y.wrapping_mul(53)) & 255) as f32 / 255.0;
            let a = if (x + y) % 11 == 0 {
                0.0
            } else {
                0.25 + 0.75 * ((x + 2 * y) % 7) as f32 / 6.0
            };
            fb.set_pixel(x, y, [r, g, b, a]);
        }
    }
    fb
}

#[test]
fn srgb_rgba8_ingest_and_egress_zero_lsb_parity() {
    // All 256 u8 values for R, G, B, A
    let mut bytes = Vec::with_capacity(256 * 4);
    for v in 0..=255_u8 {
        bytes.extend_from_slice(&[v, 255 - v, v.wrapping_mul(37), v]);
    }
    let fb = FrameBuffer::from_srgb_rgba8(256, 1, &bytes).unwrap();
    for i in 0..256_usize {
        let p = fb.pixels[i];
        assert!((p[0] - ref_srgb_to_linear(bytes[4 * i] as f32 / 255.0)).abs() <= 1e-7);
        assert!((p[1] - ref_srgb_to_linear(bytes[4 * i + 1] as f32 / 255.0)).abs() <= 1e-7);
        assert!((p[2] - ref_srgb_to_linear(bytes[4 * i + 2] as f32 / 255.0)).abs() <= 1e-7);
        assert!((p[3] - bytes[4 * i + 3] as f32 / 255.0).abs() <= 1e-7);
    }
    let mut reused = FrameBuffer::new(4, 4).unwrap();
    reused.fill_from_srgb_rgba8(256, 1, &bytes).unwrap();
    assert_eq!(reused.pixels, fb.pixels);
    assert_eq!(fb.to_srgb_rgba8(), bytes);

    // Dense 120,000-channel linear -> sRGB u8 exact 0-LSB check + boundaries / NaN / inf
    let w = 200_u32;
    let h = 201_u32;
    let total = (w * h) as usize;
    let mut pixels = Vec::with_capacity(total);
    let specials: [LinearRgba; 4] = [
        [0.0, -0.0, 0.003_130_8, 0.0],
        [1.0, 1.5, -0.25, 1.0],
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        [0.000_151_76, 0.000_151_77, 0.995_545_2, 0.5],
    ];
    for i in 0..(total - specials.len()) {
        let denom = ((total - specials.len()) * 3) as f32;
        let c0 = (i * 3) as f32 / denom;
        let c1 = (i * 3 + 1) as f32 / denom;
        let c2 = (i * 3 + 2) as f32 / denom;
        pixels.push([c0, c1, c2, c0]);
    }
    pixels.extend_from_slice(&specials);
    let dense = FrameBuffer::from_pixels(w, h, pixels.clone()).unwrap();
    let encoded = dense.to_srgb_rgba8();
    for (idx, p) in pixels.iter().enumerate() {
        assert_eq!(encoded[4 * idx], ref_linear_to_srgb_u8(p[0]), "R idx={idx} p={p:?}");
        assert_eq!(encoded[4 * idx + 1], ref_linear_to_srgb_u8(p[1]), "G idx={idx} p={p:?}");
        assert_eq!(encoded[4 * idx + 2], ref_linear_to_srgb_u8(p[2]), "B idx={idx} p={p:?}");
    }
}

#[test]
fn blend_pixel_srgb_space_parity_all_modes() {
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
    let samples = [
        ([0.0, 0.0, 0.0, 1.0], [1.0, 0.5, 0.2, 1.0]),
        ([0.2, 0.4, 0.8, 0.9], [0.5, 0.1, 0.9, 0.6]),
        ([0.002, 0.003_130_8, 0.04, 0.5], [0.75, 0.33, 0.001, 0.8]),
        ([1.2, 0.6, 0.3, 1.0], [0.4, 1.5, 0.8, 0.7]),
    ];
    let mut max_err = 0.0_f32;
    for &mode in &modes {
        for &(dst, src) in &samples {
            for &op in &[0.0_f32, 0.35, 0.5, 1.0] {
                let got = blend_pixel(dst, src, mode, op, MixColorSpace::Srgb);
                let want = ref_blend_pixel_srgb(dst, src, mode, op);
                for c in 0..4 {
                    max_err = max_err.max((got[c] - want[c]).abs());
                }
            }
        }
    }
    assert!(max_err <= 1e-5, "blend_pixel sRGB max_err={max_err}");
}

#[test]
fn scale_frame_separable_parity_all_modes_and_edge_sizes() {
    let cases = [
        (8_u32, 6_u32, 16_u32, 12_u32), // exact 2x upscale
        (16, 12, 8, 6),                 // exact 2x downscale
        (7, 5, 19, 13),                 // odd prime upscale
        (23, 17, 5, 11),                // odd prime downscale
        (1, 1, 7, 5),                   // 1x1 upscale
        (7, 5, 1, 1),                   // collapse to 1x1
        (1, 1, 1, 1),                   // identity 1x1
        (12, 9, 12, 9),                 // 1:1 identity
    ];
    let scalers = [
        Scaler::Auto,
        Scaler::Point,
        Scaler::Bilinear,
        Scaler::Bicubic,
        Scaler::Lanczos3,
        Scaler::Area,
    ];

    let mut global_max_err = 0.0_f32;
    for &(sw, sh, dw, dh) in &cases {
        let src = make_rich_frame(sw, sh);
        for &scaler in &scalers {
            let fast = scale_frame(&src, dw, dh, scaler).unwrap();
            let reference = ref_scale_frame_2d(&src, dw, dh, scaler);
            let mut max_err = 0.0_f32;
            for (a, b) in fast.pixels.iter().zip(&reference.pixels) {
                for c in 0..4 {
                    max_err = max_err.max((a[c] - b[c]).abs());
                }
            }
            global_max_err = global_max_err.max(max_err);
            assert!(
                max_err <= 1e-5,
                "scale_frame {sw}x{sh}->{dw}x{dh} scaler={scaler:?} max_err={max_err}"
            );
            let fast_u8 = fast.to_srgb_rgba8();
            let ref_u8 = reference.to_srgb_rgba8();
            let max_u8_diff = fast_u8
                .iter()
                .zip(&ref_u8)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            let max_rgb_u8_diff = fast_u8
                .chunks_exact(4)
                .zip(ref_u8.chunks_exact(4))
                .flat_map(|(a, b)| [a[0].abs_diff(b[0]), a[1].abs_diff(b[1]), a[2].abs_diff(b[2])])
                .max()
                .unwrap_or(0);
            assert_eq!(
                max_rgb_u8_diff, 0,
                "0-LSB RGB u8 parity failed for {sw}x{sh}->{dw}x{dh} {scaler:?}"
            );
            assert!(
                max_u8_diff <= 1,
                "u8 parity exceeded 1 LSB on alpha tie for {sw}x{sh}->{dw}x{dh} {scaler:?}: {max_u8_diff}"
            );
        }
    }

    // Zero-dimension errors still fail closed
    let tiny = make_rich_frame(4, 4);
    assert_eq!(
        scale_frame(&tiny, 0, 4, Scaler::Lanczos3),
        Err(CompositorError::ZeroDimensions)
    );
    assert_eq!(
        scale_frame(&tiny, 4, 0, Scaler::Bicubic),
        Err(CompositorError::ZeroDimensions)
    );
    assert!(global_max_err <= 1e-5);
}

#[test]
fn draw_layer_axis_aligned_and_rotated_parity() {
    let src = make_rich_frame(13, 9);
    let comp = Compositor::new([0.12, 0.24, 0.36, 0.85]);

    let transforms = [
        Transform2D {
            pos: [3.25, 2.75],
            scale: [1.75, 1.5],
            ..Transform2D::default()
        },
        Transform2D {
            pos: [-4.0, -3.0],
            scale: [2.2, 1.8],
            flip_h: true,
            flip_v: true,
            crop: CropRect {
                top: 1.0,
                right: 2.0,
                bottom: 1.0,
                left: 2.0,
            },
            ..Transform2D::default()
        },
        Transform2D {
            pos: [16.0, 12.0],
            anchor: Anchor::Center,
            bounds_mode: BoundsMode::Cover,
            bounds: [18.0, 14.0],
            bounds_alignment: Anchor::Center,
            ..Transform2D::default()
        },
        Transform2D {
            pos: [16.0, 12.0],
            rot_deg: 27.5,
            scale: [1.4, 1.2],
            anchor: Anchor::Center,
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
                opacity: 0.78,
                mix_space: MixColorSpace::Linear,
                scaler,
                visible: true,
            };
            let mut fast_canvas = FrameBuffer::filled(32, 24, comp.background).unwrap();
            let mut ref_canvas = fast_canvas.clone();
            comp.draw_layer(&mut fast_canvas, &layer);
            ref_draw_layer_scalar(&mut ref_canvas, &layer);

            let max_err = fast_canvas
                .pixels
                .iter()
                .zip(&ref_canvas.pixels)
                .map(|(a, b)| {
                    (a[0] - b[0])
                        .abs()
                        .max((a[1] - b[1]).abs())
                        .max((a[2] - b[2]).abs())
                        .max((a[3] - b[3]).abs())
                })
                .fold(0.0_f32, f32::max);
            assert!(
                max_err <= 1e-5,
                "draw_layer rot={} scaler={scaler:?} max_err={max_err}",
                transform.rot_deg
            );
        }
    }
}

#[test]
fn audio_spectral_suppress_and_r128_true_peak_regression() {
    // Verify SpectralSuppress preserves strong tones while attenuating quiet floor,
    // handles non-multiple-of-64 lengths, and keeps L/R channels completely isolated.
    let mut mixer = AudioMixer::new(48_000, "Out");
    let mut strip = AudioStrip::new(StripId(7), "Talent", ChannelLayout::Stereo, 48_000);
    strip
        .add_filter(AudioFilterEntry {
            id: 1,
            name: String::from("Spec"),
            enabled: true,
            filter: AudioFilter::SpectralSuppress {
                threshold_db: -30.0,
                reduction_db: 24.0,
            },
        })
        .unwrap();
    mixer.add_strip(strip);

    let frames = 150_usize; // 2 full 64-pt blocks + 22-sample partial tail
    let mut pcm = vec![0.0_f32; frames * 2];
    for i in 0..frames {
        let t = i as f32 / 48_000.0;
        // Left: strong 1.5 kHz sine; Right: quiet noise only
        pcm[2 * i] = 0.5 * libm::sinf(2.0 * core::f32::consts::PI * 1500.0 * t);
        pcm[2 * i + 1] = 0.002 * libm::cosf(i as f32 * 1.7);
    }
    let mut inputs = BTreeMap::new();
    inputs.insert(StripId(7), pcm.as_slice());
    let out = mixer.mix_block(&inputs, frames).unwrap();

    let energy_l: f32 = out.tracks[0].iter().map(|s| s[0] * s[0]).sum();
    let energy_r: f32 = out.tracks[0].iter().map(|s| s[1] * s[1]).sum();
    assert!(energy_l > 10.0, "strong L tone should pass, energy_l={energy_l}");
    assert!(energy_r < 1e-4, "quiet R floor must be attenuated without L crosstalk, energy_r={energy_r}");

    // Verify 4x True-Peak still detects intersample peak > -0.6 dBTP
    let mut meter = R128Meter::new(48_000);
    let mut wave = Vec::with_capacity(2048);
    for n in 0..2048 {
        let v = libm::sinf(core::f32::consts::FRAC_PI_4 + n as f32 * core::f32::consts::FRAC_PI_2);
        wave.push([v, v]);
    }
    let m = meter.process_stereo_block(&wave);
    assert!(m.sample_peak_db < -2.9);
    assert!(m.true_peak_dbtp > -0.6);
}
