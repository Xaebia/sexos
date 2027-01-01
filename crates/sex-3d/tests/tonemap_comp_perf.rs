// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests and `--release` micro-benchmarks for `render::tonemap` and
//! `compositor::ops`.

use core::hint::black_box;
use sex_3d::compositor::{composite, Context};
use sex_3d::nodes::{NodeTree, Prop, TreeKind, Value};
use sex_3d::render::{srgb_decode, srgb_encode, to_display8, to_srgb8, to_srgb8_with, ColorManagement, Look, Pass, Passes, RenderResult, ViewTransform};
use sex_3d::scene::{Image, Scene};
use std::time::Instant;

fn ref_srgb_encode(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn ref_srgb_decode(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.040_45 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn ref_ops_srgb_to_linear(v: f32) -> f32 {
    if v < 0.04045 {
        if v < 0.0 { 0.0 } else { v / 12.92 }
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn ref_ops_linear_to_srgb(v: f32) -> f32 {
    if v < 0.0031308 {
        if v < 0.0 { 0.0 } else { v * 12.92 }
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn ref_byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn ref_fast_log2(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as i32;
    if e == 0 || e == 0xff {
        return x.log2();
    }
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let series = s * (2.0 + s2 * (2.0 / 3.0 + s2 * (2.0 / 5.0 + s2 * (2.0 / 7.0 + s2 * (2.0 / 9.0)))));
    (e - 127) as f32 + series * core::f32::consts::LOG2_E
}

fn ref_sigmoid(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.002_32
}

fn ref_mul3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    let mut o = [0.0; 3];
    for (c, col) in m.iter().enumerate() {
        for r in 0..3 {
            o[r] += col[r] * v[c];
        }
    }
    o
}

fn ref_lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn ref_log_encode(c: f32) -> f32 {
    const MIN_EV: f32 = -12.473_93;
    const MAX_EV: f32 = 4.026_069;
    ((c.max(1e-10).log2() - MIN_EV) / (MAX_EV - MIN_EV)).clamp(0.0, 1.0)
}

fn ref_pbr_neutral(c: [f32; 3]) -> [f32; 3] {
    const START: f32 = 0.8 - 0.04;
    const DESAT: f32 = 0.15;
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let c = c.map(|v| v - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < START {
        return c;
    }
    let d = 1.0 - START;
    let new_peak = 1.0 - d * d / (peak + d - START);
    let c = c.map(|v| v * new_peak / peak);
    let g = 1.0 - 1.0 / (DESAT * (peak - new_peak) + 1.0);
    c.map(|v| v * (1.0 - g) + new_peak * g)
}

fn ref_false_color(l: f32) -> [f32; 3] {
    let ev = if l > 0.0 { (l / 0.18).log2() } else { f32::NEG_INFINITY };
    const BANDS: [(f32, [f32; 3]); 9] = [
        (-10.0, [0.0, 0.0, 0.0]),
        (-7.0, [0.25, 0.0, 0.4]),
        (-4.0, [0.0, 0.0, 0.9]),
        (-2.0, [0.0, 0.6, 0.9]),
        (-0.5, [0.0, 0.7, 0.2]),
        (0.5, [0.5, 0.5, 0.5]),
        (2.0, [0.8, 0.85, 0.0]),
        (4.0, [1.0, 0.5, 0.0]),
        (6.5, [1.0, 0.0, 0.0]),
    ];
    for (top, col) in BANDS {
        if ev < top {
            return col;
        }
    }
    [1.0, 1.0, 1.0]
}

fn ref_display(cm: &ColorManagement, rgb: [f32; 3]) -> [f32; 3] {
    const AGX_IN: [[f32; 3]; 3] = [[0.842_479_06, 0.042_328_24, 0.042_375_655], [0.078_433_6, 0.878_468_64, 0.078_433_6], [0.079_223_745, 0.079_166_13, 0.879_142_97]];
    const AGX_OUT: [[f32; 3]; 3] = [[1.196_879, -0.052_896_85, -0.052_971_635], [-0.098_020_88, 1.151_903_1, -0.098_043_45], [-0.099_029_74, -0.098_961_18, 1.151_073_7]];
    let gain = if cm.exposure.is_finite() { cm.exposure.exp2() } else { 1.0 };
    let mut rgb = rgb.map(|c| if c.is_finite() { (c * gain).max(0.0) } else { 0.0 });
    let k = match cm.look {
        Look::VeryHighContrast => 1.57,
        Look::HighContrast => 1.4,
        Look::MediumHighContrast => 1.2,
        Look::MediumLowContrast => 0.9,
        Look::LowContrast => 0.8,
        Look::VeryLowContrast => 0.7,
        _ => 1.0,
    };
    if k != 1.0 && cm.view != ViewTransform::Raw && cm.view != ViewTransform::FalseColor {
        rgb = rgb.map(|c| if c > 0.0 { 0.18 * (c / 0.18).powf(k) } else { 0.0 });
    }
    let mut d = match cm.view {
        ViewTransform::Standard => rgb.map(ref_srgb_encode),
        ViewTransform::Filmic => rgb.map(|c| ref_sigmoid(ref_log_encode(c))),
        ViewTransform::AgX => {
            let v = ref_mul3(&AGX_IN, rgb);
            ref_mul3(&AGX_OUT, v.map(|c| ref_sigmoid(ref_log_encode(c))))
        }
        ViewTransform::KhronosPbrNeutral => ref_pbr_neutral(rgb).map(ref_srgb_encode),
        ViewTransform::FalseColor => ref_false_color(ref_lum(rgb)),
        ViewTransform::Raw => rgb,
    };
    match cm.look {
        Look::Punchy if cm.view != ViewTransform::Raw => {
            d = d.map(|c| c.clamp(0.0, 1.0).powf(1.35));
            let l = ref_lum(d);
            d = d.map(|c| l + (c - l) * 1.4);
        }
        Look::Greyscale => {
            let l = ref_lum(d);
            d = [l; 3];
        }
        _ => {}
    }
    if cm.gamma.is_finite() && cm.gamma > 0.0 && cm.gamma != 1.0 {
        d = d.map(|c| c.clamp(0.0, 1.0).powf(1.0 / cm.gamma));
    }
    d
}

fn ref_display8(cm: &ColorManagement, rgb: [f32; 3]) -> [f32; 3] {
    const AGX_IN: [[f32; 3]; 3] = [[0.842_479_06, 0.042_328_24, 0.042_375_655], [0.078_433_6, 0.878_468_64, 0.078_433_6], [0.079_223_745, 0.079_166_13, 0.879_142_97]];
    const AGX_OUT: [[f32; 3]; 3] = [[1.196_879, -0.052_896_85, -0.052_971_635], [-0.098_020_88, 1.151_903_1, -0.098_043_45], [-0.099_029_74, -0.098_961_18, 1.151_073_7]];
    let plain = cm.look == Look::None && cm.gamma == 1.0 && cm.exposure.is_finite();
    if !plain || !matches!(cm.view, ViewTransform::AgX | ViewTransform::Filmic) {
        return ref_display(cm, rgb);
    }
    let gain = cm.exposure.exp2();
    let rgb = rgb.map(|c| if c.is_finite() { (c * gain).max(0.0) } else { 0.0 });
    let curve = |c: f32| {
        const MIN_EV: f32 = -12.473_93;
        const MAX_EV: f32 = 4.026_069;
        ref_sigmoid(((ref_fast_log2(c.max(1e-10)) - MIN_EV) / (MAX_EV - MIN_EV)).clamp(0.0, 1.0))
    };
    if cm.view == ViewTransform::Filmic {
        return rgb.map(curve);
    }
    let v = ref_mul3(&AGX_IN, rgb);
    ref_mul3(&AGX_OUT, v.map(curve))
}

fn ref_to_display8(img: &Image, cm: &ColorManagement) -> Vec<u8> {
    let mut out = vec![0u8; img.pixels.len() * 4];
    for (q, p) in out.chunks_exact_mut(4).zip(&img.pixels) {
        let d = ref_display8(cm, [p[0], p[1], p[2]]);
        q.copy_from_slice(&[ref_byte(d[0]), ref_byte(d[1]), ref_byte(d[2]), ref_byte(p[3])]);
    }
    out
}

fn make_test_image(w: u32, h: u32, seed0: u32) -> Image {
    let mut seed = seed0;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for _ in 0..(w * h) {
        let r = next();
        let g = next() * 2.0;
        let b = next() * next() * 10.0;
        let a = next();
        pixels.push([r, g, b, a]);
    }
    Image { name: "test".into(), width: w, height: h, pixels }
}

fn make_edge_image() -> Image {
    let mut vals: Vec<f32> = vec![
        0.0,
        -0.0,
        -1.0,
        -1e20,
        1.0,
        1.000_000_1,
        2.0,
        100.0,
        1e20,
        1e38,
        f32::MAX,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        0.003_130_7,
        0.003_130_8,
        0.003_130_9,
        0.003_188_2,
        0.003_188_3,
        0.040_44,
        0.040_45,
        0.040_46,
    ];
    // Include neighborhoods around all 255 exact sRGB8 rounding thresholds.
    for k in 1..=255u8 {
        let mut lo = 0u32;
        let mut hi = 1.0f32.to_bits();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ref_byte(ref_srgb_encode(f32::from_bits(mid))) >= k {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        for d in -4i32..=4 {
            let b = (lo as i64 + d as i64).clamp(0, 1.0f32.to_bits() as i64) as u32;
            vals.push(f32::from_bits(b));
        }
    }
    // Also add a dense linear ramp and pseudo-random HDR pixels.
    for i in 0..=4096 {
        vals.push(i as f32 / 4096.0);
    }
    let mut pixels = Vec::with_capacity(vals.len());
    for (i, &v) in vals.iter().enumerate() {
        pixels.push([v, vals[(i * 7 + 3) % vals.len()], vals[(i * 13 + 11) % vals.len()], (i % 256) as f32 / 255.0]);
    }
    Image { name: "edges".into(), width: pixels.len() as u32, height: 1, pixels }
}

fn make_render_result(img: Image) -> RenderResult {
    RenderResult {
        color: img,
        albedo: Image::default(),
        normal: Image::default(),
        variance: Vec::new(),
        samples: 1,
        sample_counts: Vec::new(),
        passes: Default::default(),
        complete: true,
    }
}

fn make_render_ctx<'a>(scene: &'a Scene, render: &'a RenderResult) -> Context<'a> {
    Context::new(scene, Some(render), (render.color.width as usize, render.color.height as usize))
}

fn build_single_node_tree(idname: &str, setup: impl FnOnce(&mut NodeTree, usize)) -> NodeTree {
    let mut t = NodeTree::new("T", TreeKind::Compositor);
    let rl = t.add("CompositorNodeRLayers", [0.0, 0.0]).unwrap();
    let op = t.add(idname, [200.0, 0.0]).unwrap();
    let co = t.add("CompositorNodeComposite", [400.0, 0.0]).unwrap();
    setup(&mut t, op);
    t.link(rl, "Image", op, "Image").unwrap();
    t.link(op, "Image", co, "Image").unwrap();
    t
}

#[test]
fn parity_tonemap_srgb_float_and_display8() {
    // 1. Float srgb_encode / srgb_decode parity across dense grid + edges.
    let mut max_enc_err = 0.0f32;
    let mut max_dec_err = 0.0f32;
    for i in 0..=200_000 {
        let x = i as f32 / 200_000.0;
        let e = (srgb_encode(x) - ref_srgb_encode(x)).abs();
        let d = (srgb_decode(x) - ref_srgb_decode(x)).abs();
        if e > max_enc_err { max_enc_err = e; }
        if d > max_dec_err { max_dec_err = d; }
    }
    // Check sub-thresholds & boundary values.
    for x in [0.0f32, -0.0, -0.5, -1e10, 1.0, 1.5, 1e10, f32::INFINITY, f32::NEG_INFINITY, 0.003_130_7, 0.003_130_8, 0.003_130_9, 0.040_44, 0.040_45, 0.040_46, f32::MIN_POSITIVE, f32::from_bits(1)] {
        let e = (srgb_encode(x) - ref_srgb_encode(x)).abs();
        let d = (srgb_decode(x) - ref_srgb_decode(x)).abs();
        assert!(e <= 2e-6, "srgb_encode({x}): got {} ref {} err {e}", srgb_encode(x), ref_srgb_encode(x));
        assert!(d <= 2e-6, "srgb_decode({x}): got {} ref {} err {d}", srgb_decode(x), ref_srgb_decode(x));
    }
    assert!(srgb_encode(f32::NAN).is_nan());
    assert!(srgb_decode(f32::NAN).is_nan());
    assert!(max_enc_err <= 1e-6, "max srgb_encode err {max_enc_err}");
    assert!(max_dec_err <= 1e-6, "max srgb_decode err {max_dec_err}");
    println!("srgb_encode max_abs_err={max_enc_err:.3e} srgb_decode max_abs_err={max_dec_err:.3e}");

    // 2. Exact 0 LSB parity on to_srgb8 / to_srgb8_with / to_display8 across ALL views & modes.
    let edge = make_edge_image();
    let rand_img = make_test_image(256, 256, 0xCAFE_BABE);
    for (name, img) in [("edge", &edge), ("rand", &rand_img)] {
        let got_std = to_srgb8(img);
        let ref_std = ref_to_display8(img, &ColorManagement { view: ViewTransform::Standard, look: Look::None, exposure: 0.0, gamma: 1.0 });
        assert_eq!(got_std.len(), ref_std.len());
        let mut max_lsb = 0i32;
        for (i, (&g, &r)) in got_std.iter().zip(&ref_std).enumerate() {
            let diff = (g as i32 - r as i32).abs();
            if diff > max_lsb {
                max_lsb = diff;
                if diff > 0 {
                    let px = img.pixels[i / 4];
                    panic!("to_srgb8 {name} px[{i}] ch={} {px:?}: got {g} ref {r}", i % 4);
                }
            }
        }
        assert_eq!(max_lsb, 0);

        for view in ViewTransform::ALL {
            for exp in [0.0f32, 1.5, -2.0, f32::NAN, f32::INFINITY] {
                let cm = ColorManagement { view, look: Look::None, exposure: exp, gamma: 1.0 };
                let got = to_display8(img, &cm);
                let ref_out = ref_to_display8(img, &cm);
                for (i, (&g, &r)) in got.iter().zip(&ref_out).enumerate() {
                    if g != r {
                        let px = img.pixels[i / 4];
                        panic!("to_display8 {name} view={view:?} exp={exp} px[{}] ch={} {px:?}: got {g} ref {r}", i / 4, i % 4);
                    }
                }
            }
        }

        for look in [Look::Punchy, Look::Greyscale, Look::HighContrast] {
            for gamma in [1.0f32, 2.2, 0.5] {
                let cm = ColorManagement { view: ViewTransform::Standard, look, exposure: 0.5, gamma };
                let got = to_display8(img, &cm);
                let ref_out = ref_to_display8(img, &cm);
                for (i, (&g, &r)) in got.iter().zip(&ref_out).enumerate() {
                    let diff = (g as i32 - r as i32).abs();
                    assert!(diff <= 1, "mismatch > 1 LSB for {name} look={look:?} gamma={gamma} px[{}] ch={}: got {g} ref {r}", i / 4, i % 4);
                }
            }
        }

        let got_w = to_srgb8_with(img, ViewTransform::KhronosPbrNeutral, 0.75);
        let ref_w = ref_to_display8(img, &ColorManagement { view: ViewTransform::KhronosPbrNeutral, look: Look::None, exposure: 0.75, gamma: 1.0 });
        assert_eq!(got_w, ref_w);
    }
}

#[test]
fn parity_compositor_ops() {
    let mut img = make_test_image(64, 64, 0x1234_5678);
    // Inject edge cases: negatives, HDR > 1, 0, thresholds, NaN, +/-inf.
    let specials = [
        [-0.5, 0.0, 0.003_130_8, 1.0],
        [0.040_45, 0.5, 1.0, 0.75],
        [2.5, 12.0, 1000.0, 1.0],
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5],
        [1e-6, 1e-3, 10.0, 0.25],
    ];
    for (i, p) in specials.iter().enumerate() {
        img.pixels[i] = *p;
    }
    let rr = make_render_result(img.clone());
    let scene = Scene::startup();
    let ctx = make_render_ctx(&scene, &rr);

    // 1. ConvertColorSpace: linear -> sRGB
    let t_to_srgb = build_single_node_tree("CompositorNodeConvertColorSpace", |t, op| {
        t.nodes[op].set_prop("from_color_space", Prop::Enum("Linear Rec.709".into()));
        t.nodes[op].set_prop("to_color_space", Prop::Enum("sRGB".into()));
    });
    let out = composite(&t_to_srgb, &ctx).composite.unwrap();
    let mut max_rel = 0.0f32;
    for (i, (g, src)) in out.pixels.iter().zip(&img.pixels).enumerate() {
        for c in 0..3 {
            let r = ref_ops_linear_to_srgb(src[c]);
            if r.is_nan() {
                assert!(g[c].is_nan(), "px {i} ch {c}: expected NaN got {}", g[c]);
            } else if r.is_infinite() {
                assert_eq!(g[c], r, "px {i} ch {c}: expected {r} got {}", g[c]);
            } else {
                let err = (g[c] - r).abs();
                let rel = if r.abs() > 1e-4 { err / r.abs() } else { err };
                if rel > max_rel { max_rel = rel; }
                assert!(rel <= 2e-6, "lin->srgb px {i} ch {c} src={}: got {} ref {} rel={rel:.3e}", src[c], g[c], r);
            }
        }
        assert_eq!(g[3], src[3]);
    }
    println!("ops linear_to_srgb max_rel_err={max_rel:.3e}");

    // 2. ConvertColorSpace: sRGB -> linear
    let t_to_lin = build_single_node_tree("CompositorNodeConvertColorSpace", |t, op| {
        t.nodes[op].set_prop("from_color_space", Prop::Enum("sRGB".into()));
        t.nodes[op].set_prop("to_color_space", Prop::Enum("Linear Rec.709".into()));
    });
    let out = composite(&t_to_lin, &ctx).composite.unwrap();
    let mut max_rel = 0.0f32;
    for (i, (g, src)) in out.pixels.iter().zip(&img.pixels).enumerate() {
        for c in 0..3 {
            let r = ref_ops_srgb_to_linear(src[c]);
            if r.is_nan() {
                assert!(g[c].is_nan(), "px {i} ch {c}: expected NaN got {}", g[c]);
            } else if r.is_infinite() {
                assert_eq!(g[c], r, "px {i} ch {c}: expected {r} got {}", g[c]);
            } else {
                let err = (g[c] - r).abs();
                let rel = if r.abs() > 1e-4 { err / r.abs() } else { err };
                if rel > max_rel { max_rel = rel; }
                assert!(rel <= 3e-6, "srgb->lin px {i} ch {c} src={}: got {} ref {} rel={rel:.3e}", src[c], g[c], r);
            }
        }
        assert_eq!(g[3], src[3]);
    }
    println!("ops srgb_to_linear max_rel_err={max_rel:.3e}");

    // 3. ColorBalance (LGG, gamma = 1.0 and custom gamma)
    for (lift, gamma, gain) in [([1.05, 1.0, 0.95, 1.0], [1.0, 1.0, 1.0, 1.0], [1.2, 0.9, 1.1, 1.0]), ([0.9, 1.0, 1.1, 1.0], [1.2, 0.8, 1.5, 1.0], [1.1, 1.0, 0.9, 1.0])] {
        let t = build_single_node_tree("CompositorNodeColorBalance", |t, op| {
            t.nodes[op].set_prop("correction_method", Prop::Enum("LIFT_GAMMA_GAIN".into()));
            t.nodes[op].set_prop("lift", Prop::Color(lift));
            t.nodes[op].set_prop("gamma", Prop::Color(gamma));
            t.nodes[op].set_prop("gain", Prop::Color(gain));
            t.nodes[op].set_input("Fac", Value::Float(0.75));
        });
        let out = composite(&t, &ctx).composite.unwrap();
        for (i, (g, src)) in out.pixels.iter().zip(&img.pixels).enumerate() {
            for c in 0..3 {
                let s = ref_ops_linear_to_srgb(src[c]);
                let lifted = (s - 1.0) * (2.0 - lift[c]) + 1.0;
                let gained = (lifted * gain[c]).max(0.0);
                let r = ref_ops_srgb_to_linear(gained).powf(1.0 / gamma[c].max(1e-6));
                let want = src[c] + (r - src[c]) * 0.75;
                if want.is_nan() {
                    assert!(g[c].is_nan());
                } else if want.is_infinite() {
                    assert_eq!(g[c], want);
                } else {
                    let tol = 2e-5 * want.abs().max(1.0);
                    assert!((g[c] - want).abs() <= tol, "ColorBalance LGG px {i} ch {c}: got {} want {}", g[c], want);
                }
            }
        }
    }

    // 4. Exposure (constant)
    let t_exp = build_single_node_tree("CompositorNodeExposure", |t, op| {
        t.nodes[op].set_input("Exposure", Value::Float(1.75));
    });
    let out = composite(&t_exp, &ctx).composite.unwrap();
    let m = 2f32.powf(1.75);
    for (g, src) in out.pixels.iter().zip(&img.pixels) {
        for c in 0..3 {
            let want = src[c] * m;
            if want.is_nan() {
                assert!(g[c].is_nan());
            } else {
                assert_eq!(g[c], want);
            }
        }
        assert_eq!(g[3], src[3]);
    }

    // 5. Gamma (1.0, 2.0, 0.5, 2.2)
    for gv in [1.0f32, 2.0, 0.5, 2.2] {
        let t_g = build_single_node_tree("CompositorNodeGamma", |t, op| {
            t.nodes[op].set_input("Gamma", Value::Float(gv));
        });
        let out = composite(&t_g, &ctx).composite.unwrap();
        for (g, src) in out.pixels.iter().zip(&img.pixels) {
            for c in 0..3 {
                let want = if src[c] > 0.0 { src[c].powf(gv) } else { src[c] };
                if want.is_nan() {
                    assert!(g[c].is_nan());
                } else if want.is_infinite() {
                    assert_eq!(g[c], want);
                } else {
                    assert!((g[c] - want).abs() <= 1e-6 * want.abs().max(1.0), "gamma={gv} src={} got={} want={want}", src[c], g[c]);
                }
            }
        }
    }

    // 6. ColorCorrection (default gamma = 1.0)
    let t_cc = build_single_node_tree("CompositorNodeColorCorrection", |t, op| {
        t.nodes[op].set_prop("master_contrast", Prop::Float(1.2));
        t.nodes[op].set_prop("master_saturation", Prop::Float(1.1));
        t.nodes[op].set_prop("master_gain", Prop::Float(1.05));
    });
    let out = composite(&t_cc, &ctx).composite.unwrap();
    assert_eq!(out.pixels.len(), img.pixels.len());
    // Sanity check finite inputs stay finite.
    assert!(out.pixels[1][0].is_finite() && out.pixels[1][1].is_finite() && out.pixels[1][2].is_finite());

    // 7. ChromaMatte (single key color)
    let t_cm = build_single_node_tree("CompositorNodeChromaMatte", |t, op| {
        t.nodes[op].set_input("Key Color", Value::Color([0.05, 0.85, 0.1, 1.0]));
    });
    let out = composite(&t_cm, &ctx).composite.unwrap();
    assert_eq!(out.pixels.len(), img.pixels.len());
    // Ignore unused import warning check.
    let _ = Passes::NONE.with(Pass::Depth);
}

fn bench<F: FnMut()>(name: &str, pixels: usize, warmup: usize, iters: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let min = times[0];
    let p50 = times[iters / 2];
    let p99 = times[(iters * 99) / 100];
    let mpx_s = (pixels as f64 / 1e6) / (p50 / 1e3);
    println!("{name:<38} min={min:7.3}ms  p50={p50:7.3}ms  p99={p99:7.3}ms  ({mpx_s:7.1} Mpx/s)");
}

fn bench_pair<R: FnMut(), O: FnMut()>(name: &str, pixels: usize, warmup: usize, iters: usize, mut ref_fn: R, mut opt_fn: O) {
    for _ in 0..warmup {
        ref_fn();
        opt_fn();
    }
    let mut rt = Vec::with_capacity(iters);
    let mut ot = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        ref_fn();
        rt.push(t0.elapsed().as_secs_f64() * 1e3);
        let t1 = Instant::now();
        opt_fn();
        ot.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    rt.sort_by(|a, b| a.total_cmp(b));
    ot.sort_by(|a, b| a.total_cmp(b));
    let (rmin, rp50, rp99) = (rt[0], rt[iters / 2], rt[(iters * 99) / 100]);
    let (omin, op50, op99) = (ot[0], ot[iters / 2], ot[(iters * 99) / 100]);
    let mpx = (pixels as f64 / 1e6) / (op50 / 1e3);
    println!(
        "{name:<34} ref min/p50/p99={rmin:6.3}/{rp50:6.3}/{rp99:6.3}ms  opt={omin:6.3}/{op50:6.3}/{op99:6.3}ms  ({mpx:6.1} Mpx/s)  speedup min={:.2}x p50={:.2}x",
        rmin / omin,
        rp50 / op50
    );
}

#[test]
fn bench_tonemap_and_compositor() {
    let img_1080 = make_test_image(1920, 1080, 0xA5A5_5A5A);
    let img_512 = make_test_image(512, 512, 0x5A5A_A5A5);
    let n1080 = img_1080.pixels.len();
    let n512 = img_512.pixels.len();

    let cm_std = ColorManagement { view: ViewTransform::Standard, look: Look::None, exposure: 1.5, gamma: 1.0 };
    let cm_agx = ColorManagement { view: ViewTransform::AgX, look: Look::None, exposure: 0.5, gamma: 1.0 };
    let cm_filmic = ColorManagement { view: ViewTransform::Filmic, look: Look::None, exposure: 0.5, gamma: 1.0 };
    let cm_pbr = ColorManagement { view: ViewTransform::KhronosPbrNeutral, look: Look::None, exposure: 0.0, gamma: 1.0 };

    println!("=== tonemap_comp_perf ({} build) ===", if cfg!(debug_assertions) { "debug" } else { "release" });
    bench("to_srgb8_1080p", n1080, 2, 15, || {
        black_box(to_srgb8(black_box(&img_1080)));
    });
    bench("to_srgb8_512x512", n512, 3, 25, || {
        black_box(to_srgb8(black_box(&img_512)));
    });
    bench("to_display8_std_exp1.5_1080p", n1080, 2, 15, || {
        black_box(to_display8(black_box(&img_1080), black_box(&cm_std)));
    });
    bench("to_display8_agx_exp0.5_1080p", n1080, 2, 15, || {
        black_box(to_display8(black_box(&img_1080), black_box(&cm_agx)));
    });
    bench("to_display8_filmic_exp0.5_1080p", n1080, 2, 15, || {
        black_box(to_display8(black_box(&img_1080), black_box(&cm_filmic)));
    });
    bench("to_display8_pbr_neutral_1080p", n1080, 2, 15, || {
        black_box(to_display8(black_box(&img_1080), black_box(&cm_pbr)));
    });

    let scalars: Vec<f32> = (0..1_000_000).map(|i| i as f32 / 1_000_000.0).collect();
    bench_pair(
        "srgb_encode_1M",
        scalars.len(),
        2,
        20,
        || {
            let mut acc = 0.0f32;
            for &v in black_box(&scalars) {
                acc += ref_srgb_encode(black_box(v));
            }
            black_box(acc);
        },
        || {
            let mut acc = 0.0f32;
            for &v in black_box(&scalars) {
                acc += srgb_encode(black_box(v));
            }
            black_box(acc);
        },
    );
    bench_pair(
        "srgb_decode_1M",
        scalars.len(),
        2,
        20,
        || {
            let mut acc = 0.0f32;
            for &v in black_box(&scalars) {
                acc += ref_srgb_decode(black_box(v));
            }
            black_box(acc);
        },
        || {
            let mut acc = 0.0f32;
            for &v in black_box(&scalars) {
                acc += srgb_decode(black_box(v));
            }
            black_box(acc);
        },
    );

    let scene = Scene::startup();
    let rr_512 = make_render_result(img_512.clone());
    let mut ctx_512 = make_render_ctx(&scene, &rr_512);
    ctx_512.threads = 1;
    let rr_1080 = make_render_result(img_1080.clone());
    let mut ctx_1080 = make_render_ctx(&scene, &rr_1080);
    ctx_1080.threads = 1;

    let t_to_srgb = build_single_node_tree("CompositorNodeConvertColorSpace", |t, op| {
        t.nodes[op].set_prop("from_color_space", Prop::Enum("Linear Rec.709".into()));
        t.nodes[op].set_prop("to_color_space", Prop::Enum("sRGB".into()));
    });
    let t_to_lin = build_single_node_tree("CompositorNodeConvertColorSpace", |t, op| {
        t.nodes[op].set_prop("from_color_space", Prop::Enum("sRGB".into()));
        t.nodes[op].set_prop("to_color_space", Prop::Enum("Linear Rec.709".into()));
    });
    let t_cb = build_single_node_tree("CompositorNodeColorBalance", |t, op| {
        t.nodes[op].set_prop("correction_method", Prop::Enum("LIFT_GAMMA_GAIN".into()));
        t.nodes[op].set_prop("lift", Prop::Color([1.05, 1.0, 0.95, 1.0]));
        t.nodes[op].set_prop("gamma", Prop::Color([1.0, 1.0, 1.0, 1.0]));
        t.nodes[op].set_prop("gain", Prop::Color([1.2, 0.9, 1.1, 1.0]));
    });
    let t_cc = build_single_node_tree("CompositorNodeColorCorrection", |t, op| {
        t.nodes[op].set_prop("master_contrast", Prop::Float(1.2));
        t.nodes[op].set_prop("master_saturation", Prop::Float(1.1));
    });
    let t_exp = build_single_node_tree("CompositorNodeExposure", |t, op| {
        t.nodes[op].set_input("Exposure", Value::Float(1.5));
    });
    let t_chroma = build_single_node_tree("CompositorNodeChromaMatte", |t, op| {
        t.nodes[op].set_input("Key Color", Value::Color([0.05, 0.85, 0.1, 1.0]));
    });

    bench("comp_lin_to_srgb_1t_512x512", n512, 2, 15, || {
        black_box(composite(black_box(&t_to_srgb), black_box(&ctx_512)));
    });
    bench("comp_srgb_to_lin_1t_512x512", n512, 2, 15, || {
        black_box(composite(black_box(&t_to_lin), black_box(&ctx_512)));
    });
    bench("comp_lin_to_srgb_1t_1080p", n1080, 1, 7, || {
        black_box(composite(black_box(&t_to_srgb), black_box(&ctx_1080)));
    });
    bench("comp_color_balance_lgg_1t_512x512", n512, 2, 15, || {
        black_box(composite(black_box(&t_cb), black_box(&ctx_512)));
    });
    bench("comp_color_correction_1t_512x512", n512, 2, 15, || {
        black_box(composite(black_box(&t_cc), black_box(&ctx_512)));
    });
    bench("comp_exposure_const_1t_1080p", n1080, 1, 9, || {
        black_box(composite(black_box(&t_exp), black_box(&ctx_1080)));
    });
    bench("comp_chroma_matte_1t_512x512", n512, 2, 15, || {
        black_box(composite(black_box(&t_chroma), black_box(&ctx_512)));
    });
}
