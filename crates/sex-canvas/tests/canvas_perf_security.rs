// SPDX-License-Identifier: GPL-3.0-only
//! Security hardening, exact parity, and `--release` micro-benchmark tests for
//! `sex-canvas` (`canvas_filters`, `svg2_canvas2d_gpu`, and sibling modules).

use std::hint::black_box;
use std::time::Instant;

use sex_canvas::canvas_filters::{apply_filter_chain, gaussian_blur, CanvasFilter, ColorMatrix};
use sex_canvas::offscreen_canvas::{composite_buffer, GlobalCompositeOperation};
use sex_canvas::path_fast::{
    fill_polygons, flatten_cubic, flatten_quadratic, Canvas2DFast, FillMode, PaintSource, Point2D,
};
use sex_canvas::svg2_canvas2d_gpu::{
    sample_gradient_stops, Canvas2dContext, ColorStop, ConicGradient, GradientLut256,
    GradientSpread, LinearGradient, Path2D, PathOp, RadialGradient, Rgba, Svg2Document, SvgViewBox,
};
use sex_canvas::svg_raster::arc_to_cubics;
use sex_canvas::text_canvas::{blit_coverage_glyph, fill_text, GlyphCoverage, TextAlign, TextBaseline};
use sex_canvas::{round_rect_path, Canvas, Color, Layer, Rect};

/// Exact reference copy of the pre-fix `sample_gradient_stops` (clones + sorts
/// every call) used for exact bit-for-bit parity verification and apples-to-apples
/// `--release` speedup measurement.
#[inline(never)]
fn old_sample_gradient_stops(stops: &[ColorStop], t: f32, spread: GradientSpread) -> Rgba {
    if stops.is_empty() {
        return Rgba::TRANSPARENT;
    }
    if stops.len() == 1 {
        return stops[0].color;
    }

    let u = if !t.is_finite() {
        0.0
    } else {
        match spread {
            GradientSpread::Pad => t.clamp(0.0, 1.0),
            GradientSpread::Repeat => (t - t.floor()).clamp(0.0, 1.0),
            GradientSpread::Reflect => {
                let p = t - 2.0 * (t * 0.5).floor();
                (if p <= 1.0 { p } else { 2.0 - p }).clamp(0.0, 1.0)
            }
        }
    };

    let mut sorted: Vec<ColorStop> = stops.to_vec();
    sorted.sort_by(|a, b| a.offset.total_cmp(&b.offset));
    if u <= sorted[0].offset {
        return sorted[0].color;
    }
    let last = sorted[sorted.len() - 1];
    if u >= last.offset {
        return last.color;
    }

    for pair in sorted.windows(2) {
        let (s0, s1) = (pair[0], pair[1]);
        if u >= s0.offset && u <= s1.offset {
            let span = s1.offset - s0.offset;
            return if span <= 1e-7 {
                s1.color
            } else {
                s0.color.lerp(s1.color, (u - s0.offset) / span)
            };
        }
    }
    last.color
}

/// Reference textbook box-blur pass using `u64` accumulators for verifying
/// bit-for-bit accuracy of our O(min(radius, dim)) row-major implementation.
fn reference_box_blur_clamp(buf: &mut [u32], width: usize, height: usize, radius: usize) {
    let mut tmp = vec![0u32; width * height];
    let diam = (radius as u64) * 2 + 1;
    let half = diam / 2;
    let r = radius as isize;

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let (mut sa, mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64, 0u64);
            for k in -r..=r {
                let sx = (x as isize + k).clamp(0, (width - 1) as isize) as usize;
                let px = buf[row + sx];
                sa += ((px >> 24) & 0xFF) as u64;
                sr += ((px >> 16) & 0xFF) as u64;
                sg += ((px >> 8) & 0xFF) as u64;
                sb += (px & 0xFF) as u64;
            }
            let oa = ((sa + half) / diam).min(255) as u32;
            let or = ((sr + half) / diam).min(oa as u64) as u32;
            let og = ((sg + half) / diam).min(oa as u64) as u32;
            let ob = ((sb + half) / diam).min(oa as u64) as u32;
            tmp[row + x] = (oa << 24) | (or << 16) | (og << 8) | ob;
        }
    }

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let (mut sa, mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64, 0u64);
            for k in -r..=r {
                let sy = (y as isize + k).clamp(0, (height - 1) as isize) as usize;
                let px = tmp[sy * width + x];
                sa += ((px >> 24) & 0xFF) as u64;
                sr += ((px >> 16) & 0xFF) as u64;
                sg += ((px >> 8) & 0xFF) as u64;
                sb += (px & 0xFF) as u64;
            }
            let oa = ((sa + half) / diam).min(255) as u32;
            let or = ((sr + half) / diam).min(oa as u64) as u32;
            let og = ((sg + half) / diam).min(oa as u64) as u32;
            let ob = ((sb + half) / diam).min(oa as u64) as u32;
            buf[row + x] = (oa << 24) | (or << 16) | (og << 8) | ob;
        }
    }
}

#[test]
fn blur_rejects_and_clamps_extreme_sigma_without_hang_or_panic() {
    let (w, h) = (32, 24);
    let orig: Vec<u32> = (0..w * h)
        .map(|i| Color::rgba((i * 7) as u8, (i * 13) as u8, (i * 29) as u8, 255).premultiplied())
        .collect();

    // Non-finite, negative, zero, and subnormal sigmas are safe no-ops (no NaN black-out).
    for &sigma in &[
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -5.0,
        -1.0e30,
        0.0,
        -0.0,
        1.0e-30,
        f32::MIN_POSITIVE,
    ] {
        let mut buf = orig.clone();
        gaussian_blur(&mut buf, w, h, sigma);
        assert_eq!(buf, orig, "sigma={sigma} should be a safe no-op");
    }

    // Huge finite sigmas must clamp radius cleanly, never overflow u32, and finish fast.
    for &sigma in &[1.0e4, 1.0e9, 1.0e20, 1.0e38, f32::MAX] {
        let mut buf = orig.clone();
        gaussian_blur(&mut buf, w, h, sigma);
        // Solid opaque input must remain opaque (never overflowed/zeroed).
        assert!(
            buf.iter().all(|&px| (px >> 24) == 255),
            "huge sigma={sigma} corrupted alpha"
        );
    }

    // Overflowing dimensions must not panic.
    let mut small = vec![0xFFFF_0000u32; 16];
    gaussian_blur(&mut small, usize::MAX, 2, 25.0);
    apply_filter_chain(&mut small, usize::MAX, 2, &[CanvasFilter::Blur(25.0)]);
    assert_eq!(small[0], 0xFFFF_0000);
}

#[test]
fn box3_blur_matches_textbook_reference_bit_for_bit() {
    // Test both radius < dim (64x48, sigma=20 -> radius=19) and radius > dim (12x9, sigma=25 -> radius=24).
    for &(w, h, sigma) in &[(64usize, 48usize, 20.0f32), (12, 9, 25.0), (1, 1, 30.0)] {
        let mut actual: Vec<u32> = (0..w * h)
            .map(|i| {
                let x = i % w;
                let y = i / w;
                Color::rgba(
                    ((x * 19 + y * 7) & 0xFF) as u8,
                    ((x * 5 + y * 23) & 0xFF) as u8,
                    ((x * 11 + y * 13) & 0xFF) as u8,
                    (128 + ((x + y) % 128)) as u8,
                )
                .premultiplied()
            })
            .collect();
        let mut expected = actual.clone();

        gaussian_blur(&mut actual, w, h, sigma);

        let w_ideal = (4.0 * sigma * sigma + 1.0).sqrt();
        let mut wl = w_ideal.floor() as usize;
        if wl % 2 == 0 {
            wl = wl.saturating_sub(1);
        }
        let radius = (wl / 2).max(1);
        for _ in 0..3 {
            reference_box_blur_clamp(&mut expected, w, h, radius);
        }

        assert_eq!(
            actual, expected,
            "box3 blur mismatch for {w}x{h} sigma={sigma} (radius={radius})"
        );
    }
}

#[test]
fn twin_cracks_drop_shadow_colormatrix_ellipse_and_i32_min_hardened() {
    // 1. DropShadow with extreme/non-finite offsets & blur_radius must not panic or hang.
    let mut img = vec![0xFFFF_0000u32; 16 * 16];
    let extreme_shadows = [
        CanvasFilter::DropShadow {
            offset_x: f32::NAN,
            offset_y: 4.0,
            blur_radius: 2.0,
            color: Color::BLACK,
        },
        CanvasFilter::DropShadow {
            offset_x: -1.0e30,
            offset_y: -1.0e30,
            blur_radius: 5.0,
            color: Color::BLACK,
        },
        CanvasFilter::DropShadow {
            offset_x: 1.0e30,
            offset_y: f32::INFINITY,
            blur_radius: f32::INFINITY,
            color: Color::BLACK,
        },
        CanvasFilter::DropShadow {
            offset_x: 2.0,
            offset_y: 2.0,
            blur_radius: 1.0e9,
            color: Color::BLACK,
        },
    ];
    apply_filter_chain(&mut img, 16, 16, &extreme_shadows);

    // 2. ColorMatrix with NaN/Inf returns safe identity; manual NaN matrix is NOT identity.
    for f in [
        CanvasFilter::Brightness(f32::NAN),
        CanvasFilter::Brightness(f32::INFINITY),
        CanvasFilter::Contrast(f32::NAN),
        CanvasFilter::Grayscale(f32::NAN),
        CanvasFilter::Saturate(f32::INFINITY),
        CanvasFilter::Sepia(f32::NAN),
        CanvasFilter::HueRotate(f32::INFINITY),
        CanvasFilter::Invert(f32::NAN),
        CanvasFilter::Opacity(f32::NAN),
    ] {
        let m = ColorMatrix::from_filter(f).unwrap();
        assert!(m.is_identity(), "non-finite filter {f:?} should map to identity");
    }
    let nan_mat = ColorMatrix {
        m: [f32::NAN; 9],
        bias: [0.0; 3],
        alpha_scale: 1.0,
    };
    assert!(!nan_mat.is_identity(), "NaN matrix must never report is_identity() == true");

    // 3. Path2D::ellipse with huge finite sweep angles must NOT infinite-loop
    //    AND every emitted vertex must be finite (no sin/cos range-reduction overflow).
    let mut path = Path2D::new();
    path.ellipse(50.0, 50.0, 20.0, 20.0, 0.0, 0.0, 1.0e30, true).unwrap();
    path.ellipse(50.0, 50.0, 20.0, 20.0, 0.0, 0.0, -1.0e30, false).unwrap();
    path.ellipse(50.0, 50.0, 20.0, 20.0, 0.0, -1.0e20, 1.0e20, true).unwrap();
    assert!(!path.is_empty());
    assert!(path.ops().len() <= 64, "bounded Bezier segment count");
    for &op in path.ops() {
        match op {
            PathOp::MoveTo { x, y } | PathOp::LineTo { x, y } => {
                assert!(x.is_finite() && y.is_finite(), "non-finite vertex in {op:?}");
            }
            PathOp::QuadraticCurveTo { cpx, cpy, x, y } => {
                assert!(
                    cpx.is_finite() && cpy.is_finite() && x.is_finite() && y.is_finite(),
                    "non-finite vertex in {op:?}"
                );
            }
            PathOp::BezierCurveTo { cp1x, cp1y, cp2x, cp2y, x, y } => {
                assert!(
                    cp1x.is_finite()
                        && cp1y.is_finite()
                        && cp2x.is_finite()
                        && cp2y.is_finite()
                        && x.is_finite()
                        && y.is_finite(),
                    "non-finite vertex in {op:?}"
                );
            }
            PathOp::ClosePath => {}
        }
    }

    // 4. i32::MIN offsets in Layer::composite, composite_buffer, blit_coverage_glyph never panic.
    let layer = Layer::new(4, 4).unwrap();
    let mut dst = vec![0xFF00_0000u32; 16];
    layer.composite(&mut dst, 4, 4, 4, i32::MIN, i32::MIN);
    let src = vec![0xFFFF_FFFFu32; 16];
    composite_buffer(
        &src,
        4,
        4,
        &mut dst,
        4,
        4,
        4,
        i32::MIN,
        i32::MIN,
        GlobalCompositeOperation::SourceOver,
        f32::NAN,
    );
    let mut cfast = Canvas2DFast::new(&mut dst, 4, 4).unwrap();
    let cov = [255u8; 4];
    blit_coverage_glyph(
        &mut cfast,
        i32::MIN,
        i32::MIN,
        &GlyphCoverage {
            width: 2,
            height: 2,
            coverage: &cov,
        },
        Color::WHITE,
    );
    fill_text(
        &mut cfast,
        "HI",
        f32::NAN,
        f32::INFINITY,
        12.0,
        TextAlign::Left,
        TextBaseline::Alphabetic,
        None,
        Color::WHITE,
    );

    // 5. Canvas::shadow & round_rect_path with NaN/Inf/f32::MAX & fill_polygons overflow.
    assert!(round_rect_path(Rect::new(0.0, 0.0, f32::INFINITY, 10.0), 4.0).is_none());
    let mut cbuf = vec![0xFF00_0000u32; 16 * 16];
    let mut c = Canvas::new(&mut cbuf, 16, 16).unwrap();
    c.shadow(Rect::new(2.0, 2.0, 8.0, 8.0), f32::NAN, f32::INFINITY, Color::BLACK);
    c.shadow(Rect::new(f32::NAN, 2.0, 8.0, 8.0), 2.0, 4.0, Color::BLACK);
    c.shadow(Rect::new(2.0, 2.0, 8.0, 8.0), 2.0, f32::MAX, Color::rgba(0, 0, 0, 128));
    assert!(cbuf.iter().all(|&px| (px >> 24) == 255));

    fill_polygons(
        &mut cbuf,
        usize::MAX,
        2,
        &[vec![Point2D::new(0.0, 0.0), Point2D::new(10.0, 0.0), Point2D::new(5.0, 10.0)]],
        FillMode::NonZero,
        PaintSource::Solid(Color::WHITE),
    );
    fill_polygons(
        &mut cbuf,
        16,
        16,
        &[vec![
            Point2D::new(f32::NAN, 0.0),
            Point2D::new(f32::INFINITY, 5.0),
            Point2D::new(5.0, 10.0),
        ]],
        FillMode::NonZero,
        PaintSource::Solid(Color::WHITE),
    );

    // 6. Curve flattening & arc_to_cubics with non-finite points bail cleanly.
    let mut pts = Vec::new();
    flatten_quadratic(
        Point2D::new(0.0, 0.0),
        Point2D::new(f32::INFINITY, 10.0),
        Point2D::new(10.0, 0.0),
        f32::NAN,
        &mut pts,
    );
    assert_eq!(pts.len(), 1);
    pts.clear();
    flatten_cubic(
        Point2D::new(0.0, 0.0),
        Point2D::new(f32::NAN, 10.0),
        Point2D::new(10.0, 10.0),
        Point2D::new(10.0, 0.0),
        0.25,
        &mut pts,
    );
    assert_eq!(pts.len(), 1);

    let mut fp = sex_canvas::path_fast::FastPath::new();
    arc_to_cubics(
        Point2D::new(f32::NAN, 0.0),
        10.0,
        10.0,
        0.0,
        false,
        true,
        Point2D::new(20.0, 0.0),
        &mut fp,
    );
    assert!(fp.is_empty());

    // 7. Canvas2dContext::new and Svg2Document::viewbox_transform with NaN/Inf.
    let ctx = Canvas2dContext::new(f32::NAN, f32::INFINITY);
    assert_eq!(ctx.width(), 0.0);
    assert_eq!(ctx.height(), 0.0);
    let mut doc = Svg2Document::new(100.0, 100.0);
    doc.view_box = Some(SvgViewBox::new(0.0, 0.0, f32::INFINITY, 50.0));
    assert_eq!(doc.viewbox_transform(), sex_canvas::svg2_canvas2d_gpu::Transform2D::identity());
}

#[test]
fn gradient_sampling_exact_bit_parity_across_all_cases() {
    let stop_sets: Vec<Vec<ColorStop>> = vec![
        vec![],
        vec![ColorStop::new(0.5, Rgba::new(10, 20, 30, 40)).unwrap()],
        // 2-stop sorted & reversed
        vec![
            ColorStop::new(0.0, Rgba::new(255, 0, 0, 255)).unwrap(),
            ColorStop::new(1.0, Rgba::new(0, 0, 255, 128)).unwrap(),
        ],
        vec![
            ColorStop::new(1.0, Rgba::new(0, 0, 255, 128)).unwrap(),
            ColorStop::new(0.0, Rgba::new(255, 0, 0, 255)).unwrap(),
        ],
        // 5-stop sorted
        vec![
            ColorStop::new(0.0, Rgba::new(255, 0, 0, 255)).unwrap(),
            ColorStop::new(0.25, Rgba::new(255, 255, 0, 220)).unwrap(),
            ColorStop::new(0.5, Rgba::new(0, 255, 0, 180)).unwrap(),
            ColorStop::new(0.75, Rgba::new(0, 255, 255, 120)).unwrap(),
            ColorStop::new(1.0, Rgba::new(0, 0, 255, 64)).unwrap(),
        ],
        // Duplicate stops (hard transitions) including at endpoints
        vec![
            ColorStop::new(0.2, Rgba::rgb(10, 20, 30)).unwrap(),
            ColorStop::new(0.2, Rgba::rgb(40, 50, 60)).unwrap(),
            ColorStop::new(0.5, Rgba::rgb(255, 0, 0)).unwrap(),
            ColorStop::new(0.5, Rgba::rgb(0, 255, 0)).unwrap(),
            ColorStop::new(0.8, Rgba::rgb(0, 0, 255)).unwrap(),
            ColorStop::new(0.8, Rgba::rgb(200, 200, 200)).unwrap(),
        ],
        // Unsorted small (<= 32)
        vec![
            ColorStop::new(0.75, Rgba::rgb(10, 200, 30)).unwrap(),
            ColorStop::new(0.1, Rgba::rgb(250, 10, 20)).unwrap(),
            ColorStop::new(0.5, Rgba::rgb(50, 60, 240)).unwrap(),
            ColorStop::new(0.5, Rgba::rgb(90, 10, 120)).unwrap(),
            ColorStop::new(0.9, Rgba::rgb(0, 0, 0)).unwrap(),
        ],
        // Large sorted (40 stops)
        (0..40)
            .map(|i| {
                let off = i as f32 / 39.0;
                ColorStop::new(
                    off,
                    Rgba::new((i * 6) as u8, (255 - i * 5) as u8, ((i * 17) & 0xFF) as u8, 255),
                )
                .unwrap()
            })
            .collect(),
        // Forged -0.0 vs +0.0 stops must match `total_cmp` ordering in both 2-stop and N-stop paths.
        vec![
            ColorStop { offset: 0.0, color: Rgba::rgb(255, 0, 0) },
            ColorStop { offset: -0.0, color: Rgba::rgb(0, 255, 0) },
        ],
        vec![
            ColorStop { offset: 0.0, color: Rgba::rgb(255, 0, 0) },
            ColorStop { offset: -0.0, color: Rgba::rgb(0, 255, 0) },
            ColorStop { offset: 1.0, color: Rgba::rgb(0, 0, 255) },
        ],
        // Large unsorted (40 stops, > stack fallback cap)
        (0..40)
            .rev()
            .map(|i| {
                let off = i as f32 / 39.0;
                ColorStop::new(
                    off,
                    Rgba::new((i * 6) as u8, (255 - i * 5) as u8, ((i * 17) & 0xFF) as u8, 255),
                )
                .unwrap()
            })
            .collect(),
    ];

    let mut ts: Vec<f32> = (-25..=225).map(|i| i as f32 * 0.01).collect();
    ts.extend_from_slice(&[
        -100.5,
        -0.0,
        0.0,
        0.2,
        0.5,
        0.5 - 1e-6,
        0.5 + 1e-6,
        0.8,
        1.0,
        123.456,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ]);

    for (set_idx, stops) in stop_sets.iter().enumerate() {
        for spread in [GradientSpread::Pad, GradientSpread::Repeat, GradientSpread::Reflect] {
            for &t in &ts {
                let expected = old_sample_gradient_stops(stops, t, spread);
                let actual = sample_gradient_stops(stops, t, spread);
                assert_eq!(
                    actual, expected,
                    "parity mismatch set={set_idx} spread={spread:?} t={t}"
                );
            }
        }
    }

    // ColorStop::new normalizes -0.0 to +0.0.
    let neg_zero = ColorStop::new(-0.0, Rgba::BLACK).unwrap();
    assert!(neg_zero.offset.is_sign_positive() && neg_zero.offset == 0.0);

    // Verify Linear/Radial/Conic sample_at on normal + extreme coordinates.
    let mut lin = LinearGradient::new(0.0, 0.0, 100.0, 0.0);
    lin.add_color_stop(0.0, Rgba::rgb(255, 0, 0)).unwrap();
    lin.add_color_stop(0.5, Rgba::rgb(0, 255, 0)).unwrap();
    lin.add_color_stop(1.0, Rgba::rgb(0, 0, 255)).unwrap();
    assert_eq!(lin.sample_at(f32::NAN, 0.0), Rgba::rgb(255, 0, 0));
    assert_eq!(lin.sample_at(50.0, 0.0), Rgba::rgb(0, 255, 0));

    let mut rad = RadialGradient::new(0.0, 0.0, 0.0, 0.0, 0.0, 100.0).unwrap();
    rad.add_color_stop(0.0, Rgba::WHITE).unwrap();
    rad.add_color_stop(1.0, Rgba::BLACK).unwrap();
    assert_eq!(rad.sample_at(50.0, 0.0), Rgba::rgb(128, 128, 128));
    let _ = rad.sample_at(f32::INFINITY, f32::NAN);

    let mut conic = ConicGradient::new(0.0, 0.0, 0.0);
    conic.add_color_stop(0.0, Rgba::rgb(200, 0, 0)).unwrap();
    conic.add_color_stop(1.0, Rgba::rgb(0, 200, 0)).unwrap();
    assert_eq!(conic.sample_at(-10.0, 0.0), Rgba::rgb(100, 100, 0));
    let _ = conic.sample_at(f32::NAN, f32::INFINITY);
}

fn measure_percentiles(runs: usize, mut f: impl FnMut()) -> (f64, f64, f64) {
    // Warmup
    f();
    f();
    let mut samples_ns = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        f();
        samples_ns.push(t0.elapsed().as_nanos() as f64);
    }
    samples_ns.sort_by(|a, b| a.total_cmp(b));
    let min = samples_ns[0];
    let p50 = samples_ns[runs / 2];
    let p99 = samples_ns[((runs * 99) / 100).min(runs - 1)];
    (min, p50, p99)
}

#[test]
fn benchmark_gradient_sampling_and_blur_speedup() {
    #[cfg(debug_assertions)]
    const PIXELS: usize = 5_000;
    #[cfg(not(debug_assertions))]
    const PIXELS: usize = 200_000;
    #[cfg(debug_assertions)]
    const RUNS: usize = 5;
    #[cfg(not(debug_assertions))]
    const RUNS: usize = 21;

    for stop_count in [5usize, 16usize, 64usize] {
        let mut grad = LinearGradient::new(0.0, 0.0, PIXELS as f32, 0.0);
        for i in 0..stop_count {
            let off = i as f32 / (stop_count - 1) as f32;
            grad.add_color_stop(
                off,
                Rgba::new(
                    ((i * 37) & 0xFF) as u8,
                    ((i * 73) & 0xFF) as u8,
                    ((i * 131) & 0xFF) as u8,
                    255,
                ),
            )
            .unwrap();
        }
        let lut = grad.bake_lut();

        // Verify GradientLut256 visual parity (<= 1 LSB across quantized 256-step grid).
        for step in 0..256 {
            let t = step as f32 / 255.0;
            let exact = sample_gradient_stops(&grad.stops, t, grad.spread);
            let baked = lut.sample(t);
            assert_eq!(baked, exact, "LUT grid point {step} must be exact");
        }

        let (old_min, old_p50, old_p99) = measure_percentiles(RUNS, || {
            let mut acc: u64 = 0;
            let stops = black_box(grad.stops.as_slice());
            let spread = black_box(grad.spread);
            for i in 0..PIXELS {
                let t = (i as f32) * (1.0 / PIXELS as f32);
                let c = old_sample_gradient_stops(stops, black_box(t), spread);
                acc = acc.wrapping_add(c.r as u64 + ((c.g as u64) << 8) + ((c.b as u64) << 16));
            }
            black_box(acc);
        });

        let (new_min, new_p50, new_p99) = measure_percentiles(RUNS, || {
            let mut acc: u64 = 0;
            let stops = black_box(grad.stops.as_slice());
            let spread = black_box(grad.spread);
            for i in 0..PIXELS {
                let t = (i as f32) * (1.0 / PIXELS as f32);
                let c = sample_gradient_stops(stops, black_box(t), spread);
                acc = acc.wrapping_add(c.r as u64 + ((c.g as u64) << 8) + ((c.b as u64) << 16));
            }
            black_box(acc);
        });

        let (lut_min, lut_p50, lut_p99) = measure_percentiles(RUNS, || {
            let mut acc: u64 = 0;
            let lut_ref = black_box(&lut);
            for i in 0..PIXELS {
                let t = (i as f32) * (1.0 / PIXELS as f32);
                let c = lut_ref.sample(black_box(t));
                acc = acc.wrapping_add(c.r as u64 + ((c.g as u64) << 8) + ((c.b as u64) << 16));
            }
            black_box(acc);
        });

        let speedup_direct_min = old_min / new_min.max(1.0);
        let speedup_direct_p50 = old_p50 / new_p50.max(1.0);
        let speedup_lut_min = old_min / lut_min.max(1.0);
        let speedup_lut_p50 = old_p50 / lut_p50.max(1.0);
        println!(
            "[sex-canvas bench] stops={stop_count:2} ({PIXELS} px): \
             OLD min/p50/p99={:.2}/{:.2}/{:.2}ms ({:.1}ns) | \
             DIRECT min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}ns, {:.1}x min / {:.1}x p50) | \
             LUT256 min/p50/p99={:.3}/{:.3}/{:.3}ms ({:.2}ns, {:.1}x min / {:.1}x p50)",
            old_min / 1e6,
            old_p50 / 1e6,
            old_p99 / 1e6,
            old_min / PIXELS as f64,
            new_min / 1e6,
            new_p50 / 1e6,
            new_p99 / 1e6,
            new_min / PIXELS as f64,
            speedup_direct_min,
            speedup_direct_p50,
            lut_min / 1e6,
            lut_p50 / 1e6,
            lut_p99 / 1e6,
            lut_min / PIXELS as f64,
            speedup_lut_min,
            speedup_lut_p50,
        );
    }

    // Verify GradientLut256 handles empty & single-stop & non-finite inputs cleanly.
    let empty_lut = GradientLut256::from_stops(&[], GradientSpread::Pad);
    assert_eq!(empty_lut.sample(0.5), Rgba::TRANSPARENT);
    let single_lut = GradientLut256::from_stops(
        &[ColorStop::new(0.5, Rgba::rgb(12, 34, 56)).unwrap()],
        GradientSpread::Pad,
    );
    assert_eq!(single_lut.sample(f32::NAN), Rgba::rgb(12, 34, 56));

    // Also benchmark 3-pass box blur (256x256, sigma=24.0) and huge sigma=1e9.
    let (w, h) = (256usize, 256usize);
    let seed: Vec<u32> = (0..w * h)
        .map(|i| Color::rgba((i * 3) as u8, (i * 7) as u8, (i * 11) as u8, 255).premultiplied())
        .collect();
    let (b_min, b_p50, b_p99) = measure_percentiles(11, || {
        let mut buf = seed.clone();
        gaussian_blur(black_box(&mut buf), w, h, black_box(24.0));
        black_box(buf[0]);
    });
    let (h_min, h_p50, h_p99) = measure_percentiles(11, || {
        let mut buf = seed.clone();
        gaussian_blur(black_box(&mut buf), w, h, black_box(1.0e9));
        black_box(buf[0]);
    });
    println!(
        "[sex-canvas bench] gaussian_blur 256x256 sigma=24:  min/p50/p99 = {:.3}/{:.3}/{:.3} ms",
        b_min / 1e6,
        b_p50 / 1e6,
        b_p99 / 1e6
    );
    println!(
        "[sex-canvas bench] gaussian_blur 256x256 sigma=1e9: min/p50/p99 = {:.3}/{:.3}/{:.3} ms",
        h_min / 1e6,
        h_p50 / 1e6,
        h_p99 / 1e6
    );
}
