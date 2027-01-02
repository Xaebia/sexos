use std::hint::black_box;
use std::time::Instant;

use libm::{copysignf, exp2f, expf, fabsf, floorf, log10f, powf, roundf, sqrtf};
use sex_color::{
    cineon_log_to_linear, compute_histogram, convert_primaries, linear_to_cineon_log,
    linear_to_rec2020, linear_to_rec709, mul_mat3, ColorGrade, ColorPrimaries, Curve1D, FilmStock,
    HistogramData, InterpMode, LinearFrame, Lut1D, Lut3D, RgbaF32, ScopeInput, ScopeStandard,
    ScopeSurface, WaveformMode,
};

// ---------------------------------------------------------------------------
// Deterministic pseudo-random test data generators
// ---------------------------------------------------------------------------

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

fn make_bgra8(w: usize, h: usize, seed: u64) -> Vec<u8> {
    let mut rng = XorShift64::new(seed);
    let mut out = Vec::with_capacity(w * h * 4);
    for _ in 0..(w * h) {
        out.push(rng.next_u8());
        out.push(rng.next_u8());
        out.push(rng.next_u8());
        out.push(255);
    }
    out
}

fn make_argb_u32(w: usize, h: usize, seed: u64) -> Vec<u32> {
    let mut rng = XorShift64::new(seed);
    let mut out = Vec::with_capacity(w * h);
    for _ in 0..(w * h) {
        let r = rng.next_u8() as u32;
        let g = rng.next_u8() as u32;
        let b = rng.next_u8() as u32;
        out.push(0xFF00_0000 | (r << 16) | (g << 8) | b);
    }
    out
}

fn make_linear_frame(w: usize, h: usize, primaries: ColorPrimaries, seed: u64) -> LinearFrame {
    let mut rng = XorShift64::new(seed);
    let mut pixels = Vec::with_capacity(w * h);
    for _ in 0..(w * h) {
        // Mix dark toe, midtones, and occasional HDR values up to 2.0
        let r = rng.next_f32();
        let g = rng.next_f32();
        let b = rng.next_f32();
        let a = rng.next_f32();
        pixels.push(RgbaF32([r * r * 1.25, g * g * 1.25, b * b * 1.25, a]));
    }
    LinearFrame::from_pixels(w, h, primaries, pixels).unwrap()
}

fn bench_stats_us(iters: usize, mut f: impl FnMut()) -> (f64, f64, f64) {
    // Warmup
    f();
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let min = samples[0];
    let p50 = samples[samples.len() / 2];
    let p99 = samples[(samples.len() * 99) / 100];
    (min, p50, p99)
}

// ---------------------------------------------------------------------------
// Independent reference implementations (unoptimized ground truth)
// ---------------------------------------------------------------------------

fn ref_resolve_primaries(std: ScopeStandard, src: ColorPrimaries) -> ColorPrimaries {
    match std {
        ScopeStandard::Rec709 => ColorPrimaries::Rec709,
        ScopeStandard::Rec2020 => ColorPrimaries::Rec2020,
        ScopeStandard::Auto => match src {
            ColorPrimaries::Rec2020 => ColorPrimaries::Rec2020,
            ColorPrimaries::Rec709 | ColorPrimaries::Rec601 => ColorPrimaries::Rec709,
        },
    }
}

fn ref_oetf(rgb: [f32; 3], target: ColorPrimaries) -> [f32; 3] {
    match target {
        ColorPrimaries::Rec2020 => [
            linear_to_rec2020(rgb[0]).clamp(0.0, 1.0),
            linear_to_rec2020(rgb[1]).clamp(0.0, 1.0),
            linear_to_rec2020(rgb[2]).clamp(0.0, 1.0),
        ],
        _ => [
            linear_to_rec709(rgb[0]).clamp(0.0, 1.0),
            linear_to_rec709(rgb[1]).clamp(0.0, 1.0),
            linear_to_rec709(rgb[2]).clamp(0.0, 1.0),
        ],
    }
}

fn ref_histogram(input: ScopeInput<'_>, std: ScopeStandard) -> HistogramData {
    let mut h = HistogramData::default();
    let (w, ht, src_prim) = match input {
        ScopeInput::Linear(f) => (f.width, f.height, f.primaries),
        ScopeInput::Bgra8 { width, height, data } => {
            if width == 0 || data.len() / 4 < width.saturating_mul(height) {
                (0, 0, ColorPrimaries::Rec709)
            } else {
                (width, height, ColorPrimaries::Rec709)
            }
        }
        ScopeInput::ArgbU32 { width, height, data } => {
            if width == 0 || data.len() < width.saturating_mul(height) {
                (0, 0, ColorPrimaries::Rec709)
            } else {
                (width, height, ColorPrimaries::Rec709)
            }
        }
    };
    if w == 0 || ht == 0 {
        return h;
    }
    let target = ref_resolve_primaries(std, src_prim);
    let [kr, kg, kb] = target.luma_weights();
    let n = w * ht;
    h.total_pixels = n;
    for i in 0..n {
        let [r, g, b] = match input {
            ScopeInput::Linear(f) => {
                let px = f.pixels[i].sanitize();
                let rgb = convert_primaries(px.rgb(), f.primaries, target);
                ref_oetf(rgb, target)
            }
            ScopeInput::Bgra8 { data, .. } => [
                data[i * 4 + 2] as f32 / 255.0,
                data[i * 4 + 1] as f32 / 255.0,
                data[i * 4] as f32 / 255.0,
            ],
            ScopeInput::ArgbU32 { data, .. } => {
                let p = data[i];
                [
                    ((p >> 16) & 0xFF) as f32 / 255.0,
                    ((p >> 8) & 0xFF) as f32 / 255.0,
                    (p & 0xFF) as f32 / 255.0,
                ]
            }
        };
        let y = (kr * r + kg * g + kb * b).clamp(0.0, 1.0);
        h.r[(roundf(r * 255.0) as usize).min(255)] += 1;
        h.g[(roundf(g * 255.0) as usize).min(255)] += 1;
        h.b[(roundf(b * 255.0) as usize).min(255)] += 1;
        h.luma[(roundf(y * 255.0) as usize).min(255)] += 1;
    }
    h
}

fn ref_lut1d_eval(lut: &Lut1D, rgb: [f32; 3]) -> [f32; 3] {
    let max_idx = (lut.size - 1) as f32;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let v = if rgb[c].is_finite() { rgb[c] } else { 0.0 };
        let span = lut.domain_max[c] - lut.domain_min[c];
        let norm = if span > 1e-12 {
            ((v - lut.domain_min[c]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pos = norm * max_idx;
        let i0 = (floorf(pos) as usize).min(lut.size - 1);
        let i1 = (i0 + 1).min(lut.size - 1);
        let f = pos - i0 as f32;
        out[c] = lut.table[i0][c] + (lut.table[i1][c] - lut.table[i0][c]) * f;
    }
    out
}

fn ref_lut3d_eval(lut: &Lut3D, rgb: [f32; 3], mode: InterpMode) -> [f32; 3] {
    let max_idx = (lut.size - 1) as f32;
    let mut i0 = [0usize; 3];
    let mut i1 = [0usize; 3];
    let mut f = [0.0f32; 3];
    for c in 0..3 {
        let v = if rgb[c].is_finite() { rgb[c] } else { 0.0 };
        let span = lut.domain_max[c] - lut.domain_min[c];
        let norm = if span > 1e-12 {
            ((v - lut.domain_min[c]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pos = norm * max_idx;
        let lo = (floorf(pos) as usize).min(lut.size - 2);
        i0[c] = lo;
        i1[c] = lo + 1;
        f[c] = (pos - lo as f32).clamp(0.0, 1.0);
    }
    let samp = |r: usize, g: usize, b: usize| lut.table[(b * lut.size + g) * lut.size + r];
    let ([r0, g0, b0], [r1, g1, b1], [fr, fg, fb]) = (i0, i1, f);
    match mode {
        InterpMode::Trilinear => {
            let c000 = samp(r0, g0, b0);
            let c100 = samp(r1, g0, b0);
            let c010 = samp(r0, g1, b0);
            let c110 = samp(r1, g1, b0);
            let c001 = samp(r0, g0, b1);
            let c101 = samp(r1, g0, b1);
            let c011 = samp(r0, g1, b1);
            let c111 = samp(r1, g1, b1);
            let mut out = [0.0f32; 3];
            for c in 0..3 {
                let c00 = c000[c] + (c100[c] - c000[c]) * fr;
                let c10 = c010[c] + (c110[c] - c010[c]) * fr;
                let c01 = c001[c] + (c101[c] - c001[c]) * fr;
                let c11 = c011[c] + (c111[c] - c011[c]) * fr;
                let c0 = c00 + (c10 - c00) * fg;
                let c1 = c01 + (c11 - c01) * fg;
                out[c] = c0 + (c1 - c0) * fb;
            }
            out
        }
        InterpMode::Tetrahedral => {
            let c000 = samp(r0, g0, b0);
            let c111 = samp(r1, g1, b1);
            let (w0, w1, v1, w2, v2, w3) = if fr >= fg {
                if fg >= fb {
                    (1.0 - fr, fr - fg, samp(r1, g0, b0), fg - fb, samp(r1, g1, b0), fb)
                } else if fr >= fb {
                    (1.0 - fr, fr - fb, samp(r1, g0, b0), fb - fg, samp(r1, g0, b1), fg)
                } else {
                    (1.0 - fb, fb - fr, samp(r0, g0, b1), fr - fg, samp(r1, g0, b1), fg)
                }
            } else if fb > fg {
                (1.0 - fb, fb - fg, samp(r0, g0, b1), fg - fr, samp(r0, g1, b1), fr)
            } else if fb > fr {
                (1.0 - fg, fg - fb, samp(r0, g1, b0), fb - fr, samp(r0, g1, b1), fr)
            } else {
                (1.0 - fg, fg - fr, samp(r0, g1, b0), fr - fb, samp(r1, g1, b0), fb)
            };
            [
                w0 * c000[0] + w1 * v1[0] + w2 * v2[0] + w3 * c111[0],
                w0 * c000[1] + w1 * v1[1] + w2 * v2[1] + w3 * c111[1],
                w0 * c000[2] + w1 * v1[2] + w2 * v2[2] + w3 * c111[2],
            ]
        }
    }
}

fn ref_film_apply_linear(stock: FilmStock, rgb: [f32; 3]) -> [f32; 3] {
    let clean = [
        if rgb[0].is_finite() { rgb[0].max(0.0) } else { 0.0 },
        if rgb[1].is_finite() { rgb[1].max(0.0) } else { 0.0 },
        if rgb[2].is_finite() { rgb[2].max(0.0) } else { 0.0 },
    ];
    if matches!(stock, FilmStock::CineonLog) {
        let lin_black = 0.010_797_752_f32;
        let enc = |v: f32| {
            if !v.is_finite() || v <= 0.0 {
                95.0 / 1023.0
            } else {
                let s = v * (1.0 - lin_black) + lin_black;
                ((685.0 + 300.0 * log10f(s)) / 1023.0).clamp(0.0, 1.0)
            }
        };
        return [enc(clean[0]), enc(clean[1]), enc(clean[2])];
    }
    let p = stock.params();
    let dyed = mul_mat3(&p.dye_matrix, clean);
    let hd = |x: f32, c: usize| {
        let le = log10f(x.max(0.0) + p.toe) + p.exposure_shift;
        let d = p.dmin[c] + (p.dmax[c] - p.dmin[c]) / (1.0 + expf(p.gamma[c] * core::f32::consts::LN_10 * le));
        powf(10.0, -d)
    };
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let t0 = hd(0.0, c);
        let t1 = hd(1.0, c);
        let tv = hd(dyed[c].max(0.0), c);
        let norm = (tv - t0) / (t1 - t0).max(1e-6);
        out[c] = (p.black_floor[c] + (p.white_ceil[c] - p.black_floor[c]) * norm).max(0.0);
    }
    out
}

fn ref_grade_eval_rgb(grade: &ColorGrade, rgb: [f32; 3], primaries: ColorPrimaries) -> [f32; 3] {
    let exp_scale = if fabsf(grade.exposure_ev) > 1e-6 && grade.exposure_ev.is_finite() {
        exp2f(grade.exposure_ev)
    } else {
        1.0
    };
    let wb = {
        let temp = if grade.temperature.is_finite() { grade.temperature } else { 0.0 };
        let tnt = if grade.tint.is_finite() { grade.tint } else { 0.0 };
        if fabsf(temp) <= 1e-6 && fabsf(tnt) <= 1e-6 {
            [1.0, 1.0, 1.0]
        } else {
            let r = exp2f(0.45 * temp + 0.22 * tnt);
            let g = exp2f(-0.35 * tnt);
            let b = exp2f(-0.45 * temp + 0.22 * tnt);
            let [kr, kg, kb] = primaries.luma_weights();
            let luma = (kr * r + kg * g + kb * b).max(1e-6);
            [r / luma, g / luma, b / luma]
        }
    };
    let pivot = if grade.pivot.is_finite() && grade.pivot > 1e-4 { grade.pivot } else { 0.18 };
    let contrast = if grade.contrast.is_finite() { grade.contrast.max(0.0) } else { 1.0 };
    let do_contrast = fabsf(contrast - 1.0) > 1e-6;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let mut v = if rgb[c].is_finite() { rgb[c] } else { 0.0 };
        v = v * exp_scale * wb[c];
        let lift = if grade.lift[c].is_finite() { grade.lift[c] } else { 0.0 };
        let gain = if grade.gain[c].is_finite() { grade.gain[c] } else { 1.0 };
        let offset = if grade.offset[c].is_finite() { grade.offset[c] } else { 0.0 };
        if fabsf(lift) > 1e-6 || fabsf(gain - 1.0) > 1e-6 || fabsf(offset) > 1e-6 {
            v = gain * (v + lift * (1.0 - v)) + offset;
        }
        let gamma = if grade.gamma[c].is_finite() { grade.gamma[c].max(0.01) } else { 1.0 };
        if fabsf(gamma - 1.0) > 1e-6 {
            v = copysignf(powf(fabsf(v), 1.0 / gamma), v);
        }
        if do_contrast && v > 0.0 {
            v = pivot * powf(v / pivot, contrast);
        }
        out[c] = v;
    }
    let [kr, kg, kb] = primaries.luma_weights();
    let luma = kr * out[0] + kg * out[1] + kb * out[2];
    let sat = if grade.saturation.is_finite() { grade.saturation.max(0.0) } else { 1.0 };
    if fabsf(sat - 1.0) > 1e-6 {
        for ch in &mut out {
            *ch = luma + (*ch - luma) * sat;
        }
    }
    if fabsf(grade.vibrance) > 1e-6 && grade.vibrance.is_finite() {
        let max_c = out[0].max(out[1]).max(out[2]);
        let min_c = out[0].min(out[1]).min(out[2]);
        let cs = if max_c > 1e-5 { ((max_c - min_c) / max_c).clamp(0.0, 1.0) } else { 0.0 };
        let vm = (1.0 + grade.vibrance * (1.0 - cs)).max(0.0);
        for ch in &mut out {
            *ch = luma + (*ch - luma) * vm;
        }
    }
    if !grade.master.is_identity() {
        out[0] = grade.master.eval(out[0]);
        out[1] = grade.master.eval(out[1]);
        out[2] = grade.master.eval(out[2]);
    }
    if !grade.r.is_identity() {
        out[0] = grade.r.eval(out[0]);
    }
    if !grade.g.is_identity() {
        out[1] = grade.g.eval(out[1]);
    }
    if !grade.b.is_identity() {
        out[2] = grade.b.eval(out[2]);
    }
    if !grade.hue_vs_sat.is_flat(1.0) {
        let max_c = out[0].max(out[1]).max(out[2]);
        let min_c = out[0].min(out[1]).min(out[2]);
        let delta = max_c - min_c;
        if delta > 1e-6 {
            let mut h = if (max_c - out[0]).abs() <= 1e-9 {
                (out[1] - out[2]) / delta
            } else if (max_c - out[1]).abs() <= 1e-9 {
                2.0 + (out[2] - out[0]) / delta
            } else {
                4.0 + (out[0] - out[1]) / delta
            };
            h /= 6.0;
            if h < 0.0 {
                h += 1.0;
            }
            let mult = grade.hue_vs_sat.eval_periodic(h).max(0.0);
            let l2 = kr * out[0] + kg * out[1] + kb * out[2];
            for ch in &mut out {
                *ch = l2 + (*ch - l2) * mult;
            }
        }
    }
    out
}

fn make_complex_grade() -> ColorGrade {
    ColorGrade {
        lift: [0.02, -0.01, 0.03],
        gamma: [1.12, 0.98, 1.05],
        gain: [1.08, 1.02, 0.94],
        offset: [0.005, -0.003, 0.002],
        contrast: 1.28,
        pivot: 0.18,
        saturation: 1.18,
        vibrance: 0.25,
        temperature: 0.22,
        tint: -0.08,
        exposure_ev: 0.35,
        master: Curve1D::from_points(&[[0.0, 0.0], [0.2, 0.17], [0.5, 0.54], [0.85, 0.88], [1.0, 1.0]]),
        r: Curve1D::from_points(&[[0.0, 0.01], [0.5, 0.52], [1.0, 0.99]]),
        g: Curve1D::identity(),
        b: Curve1D::from_points(&[[0.0, 0.0], [0.4, 0.37], [1.0, 0.96]]),
        hue_vs_sat: Curve1D::from_points(&[[0.0, 0.9], [0.25, 1.15], [0.6, 0.85], [1.0, 0.9]]),
    }
}

fn make_basic_grade() -> ColorGrade {
    ColorGrade {
        lift: [0.01, 0.0, -0.01],
        gamma: [1.08, 1.0, 0.96],
        gain: [1.05, 1.02, 0.98],
        offset: [0.0, 0.0, 0.0],
        contrast: 1.15,
        pivot: 0.18,
        saturation: 1.12,
        vibrance: 0.0,
        temperature: 0.15,
        tint: -0.05,
        exposure_ev: 0.25,
        ..ColorGrade::default()
    }
}

// ---------------------------------------------------------------------------
// Parity & edge-case tests
// ---------------------------------------------------------------------------

#[test]
fn scopes_histogram_exact_sdr_and_tight_linear_parity() {
    let bgra = make_bgra8(96, 64, 0xA1B2_C3D4);
    let argb = make_argb_u32(96, 64, 0x5E6F_7081);
    let lin709 = make_linear_frame(64, 48, ColorPrimaries::Rec709, 0x1122_3344);
    let lin2020 = make_linear_frame(64, 48, ColorPrimaries::Rec2020, 0x9988_7766);
    let lin601 = make_linear_frame(48, 32, ColorPrimaries::Rec601, 0xDEAD_BEEF);

    for std in [ScopeStandard::Auto, ScopeStandard::Rec709, ScopeStandard::Rec2020] {
        // Exact 0-diff parity on BGRA8 and ARGB32 (every RGB and luma bin identical)
        let got_bgra = compute_histogram(ScopeInput::bgra8(96, 64, &bgra), std);
        let want_bgra = ref_histogram(ScopeInput::bgra8(96, 64, &bgra), std);
        assert_eq!(got_bgra.total_pixels, want_bgra.total_pixels);
        assert_eq!(got_bgra.r, want_bgra.r, "BGRA8 R histogram mismatch ({std:?})");
        assert_eq!(got_bgra.g, want_bgra.g, "BGRA8 G histogram mismatch ({std:?})");
        assert_eq!(got_bgra.b, want_bgra.b, "BGRA8 B histogram mismatch ({std:?})");
        assert_eq!(got_bgra.luma, want_bgra.luma, "BGRA8 Luma histogram mismatch ({std:?})");

        let got_argb = compute_histogram(ScopeInput::argb_u32(96, 64, &argb), std);
        let want_argb = ref_histogram(ScopeInput::argb_u32(96, 64, &argb), std);
        assert_eq!(got_argb, want_argb, "ARGB32 histogram mismatch ({std:?})");

        // Tight parity on LinearFrame (Rec709, Rec2020, Rec601): exact total, cumulative CDF diff <= 1 pixel
        for frame in [&lin709, &lin2020, &lin601] {
            let got = compute_histogram(frame, std);
            let want = ref_histogram(ScopeInput::Linear(frame), std);
            assert_eq!(got.total_pixels, want.total_pixels);
            for (name, a, b) in [
                ("R", &got.r, &want.r),
                ("G", &got.g, &want.g),
                ("B", &got.b, &want.b),
                ("Y", &got.luma, &want.luma),
            ] {
                let sum_a: u32 = a.iter().sum();
                let sum_b: u32 = b.iter().sum();
                assert_eq!(sum_a, sum_b);
                // Check Earth-Mover / CDF max displacement: any bin shift is <= 1 bin on tiny ties.
                let mut cdf_a = 0i64;
                let mut cdf_b = 0i64;
                let mut total_l1 = 0u64;
                for i in 0..256 {
                    cdf_a += a[i] as i64;
                    cdf_b += b[i] as i64;
                    total_l1 += (cdf_a - cdf_b).unsigned_abs();
                }
                // Average bin error across all pixels must be microscopic (< 0.002 bins)
                assert!(
                    total_l1 <= (got.total_pixels as u64 / 500).max(2),
                    "Linear histogram {name} ({std:?}, {:?}) CDF L1 too high: {total_l1}",
                    frame.primaries
                );
            }
        }
    }
}

#[test]
fn scopes_edge_cases_and_non_finite_safety() {
    // 0x0 and truncated inputs
    let empty_bgra = compute_histogram(ScopeInput::bgra8(0, 0, &[]), ScopeStandard::Auto);
    assert_eq!(empty_bgra.total_pixels, 0);
    let trunc_bgra = compute_histogram(ScopeInput::bgra8(10, 10, &[0u8; 16]), ScopeStandard::Rec709);
    assert_eq!(trunc_bgra.total_pixels, 0);
    let trunc_argb = compute_histogram(ScopeInput::argb_u32(10, 10, &[0u32; 4]), ScopeStandard::Rec2020);
    assert_eq!(trunc_argb.total_pixels, 0);

    // 0x0 and tiny ScopeSurface rendering must not panic
    for (w, h) in [(0, 0), (0, 8), (8, 0), (1, 1), (2, 2), (7, 7)] {
        let mut s = ScopeSurface::new(w, h);
        let bgra = make_bgra8(4, 4, 1);
        s.render_waveform(ScopeInput::bgra8(4, 4, &bgra), WaveformMode::Luma, ScopeStandard::Rec709);
        s.render_waveform(ScopeInput::bgra8(4, 4, &bgra), WaveformMode::RgbOverlay, ScopeStandard::Rec709);
        s.render_rgb_parade(ScopeInput::bgra8(4, 4, &bgra), ScopeStandard::Rec709);
        s.render_vectorscope(ScopeInput::bgra8(4, 4, &bgra), ScopeStandard::Rec709);
        let _ = s.render_histogram(ScopeInput::bgra8(4, 4, &bgra), ScopeStandard::Rec709);
    }

    // NaN / +/-Inf / negative / HDR pixels in LinearFrame
    let dirty_pixels = vec![
        RgbaF32([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]),
        RgbaF32([-0.5, -0.0, 0.0, 1.0]),
        RgbaF32([0.0001, 0.018, 0.01805397, 1.0]),
        RgbaF32([1.0, 10.0, 65504.0, 1.0]),
    ];
    let dirty = LinearFrame::from_pixels(2, 2, ColorPrimaries::Rec2020, dirty_pixels).unwrap();
    for std in [ScopeStandard::Auto, ScopeStandard::Rec709, ScopeStandard::Rec2020] {
        let hist = compute_histogram(&dirty, std);
        let ref_h = ref_histogram(ScopeInput::Linear(&dirty), std);
        assert_eq!(hist, ref_h, "dirty LinearFrame histogram mismatch ({std:?})");

        let mut surf = ScopeSurface::new(64, 64);
        surf.render_waveform(&dirty, WaveformMode::Luma, std);
        surf.render_waveform(&dirty, WaveformMode::RgbOverlay, std);
        surf.render_rgb_parade(&dirty, std);
        surf.render_vectorscope(&dirty, std);
        let _ = surf.render_histogram(&dirty, std);
    }
}

#[test]
fn scopes_waveform_parade_vectorscope_render_consistency() {
    // Verify BGRA8 vs identical ARGB32 produce bit-identical scope surfaces across all modes,
    // and verify exact/tight parity against independent reference renderers.
    let bgra = make_bgra8(64, 48, 0xCAFE_BABE);
    let argb: Vec<u32> = bgra
        .chunks_exact(4)
        .map(|c| ((c[3] as u32) << 24) | ((c[2] as u32) << 16) | ((c[1] as u32) << 8) | c[0] as u32)
        .collect();

    for std in [ScopeStandard::Rec709, ScopeStandard::Rec2020] {
        let mut s_bgra = ScopeSurface::new(128, 96);
        let mut s_argb = ScopeSurface::new(128, 96);

        s_bgra.render_waveform(ScopeInput::bgra8(64, 48, &bgra), WaveformMode::Luma, std);
        s_argb.render_waveform(ScopeInput::argb_u32(64, 48, &argb), WaveformMode::Luma, std);
        assert_eq!(s_bgra, s_argb, "Waveform Luma BGRA8 vs ARGB32 mismatch");

        s_bgra.render_waveform(ScopeInput::bgra8(64, 48, &bgra), WaveformMode::RgbOverlay, std);
        s_argb.render_waveform(ScopeInput::argb_u32(64, 48, &argb), WaveformMode::RgbOverlay, std);
        assert_eq!(s_bgra, s_argb, "Waveform RgbOverlay BGRA8 vs ARGB32 mismatch");

        // Independent reference check for RgbOverlay waveform on BGRA8: exact 0-diff!
        let mut ref_surf = ScopeSurface::new(128, 96);
        ref_surf.render_waveform(ScopeInput::bgra8(0, 0, &[]), WaveformMode::RgbOverlay, std);
        let mut counts = vec![[0u32; 3]; 128 * 96];
        let mut max_hit = 1u32;
        for y in 0..48 {
            for x in 0..64 {
                let sx = (x * 128) / 64;
                let off = (y * 64 + x) * 4;
                let rgb = [
                    bgra[off + 2] as f32 / 255.0,
                    bgra[off + 1] as f32 / 255.0,
                    bgra[off] as f32 / 255.0,
                ];
                for ch in 0..3 {
                    let sy = ref_surf.ire_to_y(rgb[ch] * 100.0);
                    let cell = &mut counts[sy * 128 + sx][ch];
                    *cell += 1;
                    if *cell > max_hit {
                        max_hit = *cell;
                    }
                }
            }
        }
        let inv_max = 1.0 / max_hit as f32;
        for (idx, &hits) in counts.iter().enumerate() {
            if hits[0] > 0 || hits[1] > 0 || hits[2] > 0 {
                let r = if hits[0] > 0 { roundf((0.35 + 0.65 * sqrtf(hits[0] as f32 * inv_max)) * 255.0) as u8 } else { 0 };
                let g = if hits[1] > 0 { roundf((0.35 + 0.65 * sqrtf(hits[1] as f32 * inv_max)) * 255.0) as u8 } else { 0 };
                let b = if hits[2] > 0 { roundf((0.35 + 0.65 * sqrtf(hits[2] as f32 * inv_max)) * 255.0) as u8 } else { 0 };
                let dst = ref_surf.bgra[idx];
                let nr = (((dst >> 16) & 0xFF) as u16 + r as u16).min(255) as u32;
                let ng = (((dst >> 8) & 0xFF) as u16 + g as u16).min(255) as u32;
                let nb = ((dst & 0xFF) as u16 + b as u16).min(255) as u32;
                ref_surf.bgra[idx] = 0xFF00_0000 | (nr << 16) | (ng << 8) | nb;
            }
        }
        assert_eq!(s_bgra, ref_surf, "Waveform RgbOverlay BGRA8 vs reference mismatch ({std:?})");

        s_bgra.render_rgb_parade(ScopeInput::bgra8(64, 48, &bgra), std);
        s_argb.render_rgb_parade(ScopeInput::argb_u32(64, 48, &argb), std);
        assert_eq!(s_bgra, s_argb, "Parade BGRA8 vs ARGB32 mismatch");

        s_bgra.render_vectorscope(ScopeInput::bgra8(64, 48, &bgra), std);
        s_argb.render_vectorscope(ScopeInput::argb_u32(64, 48, &argb), std);
        assert_eq!(s_bgra, s_argb, "Vectorscope BGRA8 vs ARGB32 mismatch");
    }
}

#[test]
fn lut1d_and_lut3d_parity_and_edge_cases() {
    // Non-trivial 1D LUT with custom domain
    let mut table1d = Vec::with_capacity(256);
    for i in 0..256 {
        let t = i as f32 / 255.0;
        table1d.push([powf(t, 0.8), powf(t, 1.15), sqrtf(t)]);
    }
    let lut1d = Lut1D {
        title: Some("Custom1D".into()),
        size: 256,
        domain_min: [-0.2, 0.0, 0.1],
        domain_max: [1.5, 2.0, 1.2],
        table: table1d,
    };

    // Non-trivial 3D LUT with custom domain (17^3)
    let mut lut3d = FilmStock::Kodak2383Print.bake_lut3d(17);
    lut3d.domain_min = [-0.1, 0.0, 0.05];
    lut3d.domain_max = [1.4, 1.2, 1.05];

    let mut pixels = vec![
        RgbaF32([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5]),
        RgbaF32([-1.0, 0.0, 5.0, 0.25]),
        RgbaF32([lut3d.domain_min[0], lut3d.domain_min[1], lut3d.domain_min[2], 1.0]),
        RgbaF32([lut3d.domain_max[0], lut3d.domain_max[1], lut3d.domain_max[2], 0.75]),
        RgbaF32([0.5, 0.5, 0.5, 0.9]),
    ];
    let mut rng = XorShift64::new(0x1357_9BDF);
    for _ in 0..507 {
        pixels.push(RgbaF32([
            rng.next_f32() * 1.8 - 0.3,
            rng.next_f32() * 1.8 - 0.3,
            rng.next_f32() * 1.8 - 0.3,
            rng.next_f32(),
        ]));
    }
    let base_frame = LinearFrame::from_pixels(16, 32, ColorPrimaries::Rec709, pixels).unwrap();

    // Check Lut1D apply_frame and eval
    let mut f1 = base_frame.clone();
    lut1d.apply_frame(&mut f1);
    for (orig, got) in base_frame.pixels.iter().zip(f1.pixels.iter()) {
        let want = ref_lut1d_eval(&lut1d, orig.rgb());
        let eval_got = lut1d.eval(orig.rgb());
        for c in 0..3 {
            assert!(
                (got.0[c] - want[c]).abs() <= 1e-5,
                "Lut1D apply_frame mismatch ch {c}: got={} want={} in={:?}",
                got.0[c],
                want[c],
                orig.rgb()
            );
            assert!((eval_got[c] - want[c]).abs() <= 1e-5);
        }
        assert_eq!(got.0[3].to_bits(), orig.0[3].to_bits(), "Lut1D altered alpha");
    }

    // Check Lut3D Trilinear and Tetrahedral apply_frame and eval
    for mode in [InterpMode::Trilinear, InterpMode::Tetrahedral] {
        let mut f3 = base_frame.clone();
        lut3d.apply_frame(&mut f3, mode);
        for (orig, got) in base_frame.pixels.iter().zip(f3.pixels.iter()) {
            let want = ref_lut3d_eval(&lut3d, orig.rgb(), mode);
            let eval_got = lut3d.eval(orig.rgb(), mode);
            for c in 0..3 {
                assert!(
                    (got.0[c] - want[c]).abs() <= 1e-5,
                    "Lut3D {mode:?} apply_frame mismatch ch {c}: got={} want={} in={:?}",
                    got.0[c],
                    want[c],
                    orig.rgb()
                );
                assert!((eval_got[c] - want[c]).abs() <= 1e-5);
            }
            assert_eq!(got.0[3].to_bits(), orig.0[3].to_bits(), "Lut3D altered alpha");
        }
    }

    // Degenerate domain_min == domain_max must not divide by zero or produce NaN (even on extreme inputs)
    let degen_1d = Lut1D {
        title: None,
        size: 2,
        domain_min: [-f32::MAX * 0.5, 0.5, f32::MAX * 0.5],
        domain_max: [-f32::MAX * 0.5, 0.5, f32::MAX * 0.5],
        table: vec![[0.2, 0.3, 0.4], [0.8, 0.9, 1.0]],
    };
    let mut fd = LinearFrame::filled(
        2,
        2,
        ColorPrimaries::Rec709,
        RgbaF32([f32::MAX, 0.5, -f32::MAX, 1.0]),
    )
    .unwrap();
    degen_1d.apply_frame(&mut fd);
    for c in 0..3 {
        assert!(fd.pixels[0].0[c].is_finite(), "Lut1D degenerate domain NaN on ch {c}");
    }

    let degen_3d = Lut3D {
        title: None,
        size: 2,
        domain_min: [-f32::MAX * 0.5, 0.5, f32::MAX * 0.5],
        domain_max: [-f32::MAX * 0.5, 0.5, f32::MAX * 0.5],
        table: vec![[0.25, 0.5, 0.75]; 8],
    };
    for mode in [InterpMode::Trilinear, InterpMode::Tetrahedral] {
        let mut fd3 = LinearFrame::filled(
            2,
            2,
            ColorPrimaries::Rec709,
            RgbaF32([f32::MAX, 0.5, -f32::MAX, 1.0]),
        )
        .unwrap();
        degen_3d.apply_frame(&mut fd3, mode);
        for c in 0..3 {
            assert!(
                fd3.pixels[0].0[c].is_finite(),
                "Lut3D {mode:?} degenerate domain NaN on ch {c}"
            );
        }
    }
}

#[test]
fn wheels_grade_parity_and_edge_cases() {
    let grades = [
        ("identity", ColorGrade::default()),
        ("basic", make_basic_grade()),
        ("complex", make_complex_grade()),
        (
            "nonfinite_params",
            ColorGrade {
                lift: [f32::NAN, 0.05, f32::INFINITY],
                gamma: [f32::NAN, 0.001, 2.2],
                gain: [1.2, f32::NEG_INFINITY, 0.8],
                offset: [0.01, f32::NAN, -0.02],
                contrast: f32::NAN,
                pivot: -1.0,
                saturation: f32::INFINITY,
                vibrance: f32::NAN,
                temperature: f32::NAN,
                tint: f32::INFINITY,
                exposure_ev: f32::NAN,
                ..ColorGrade::default()
            },
        ),
    ];

    let mut pixels = vec![
        RgbaF32([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.4]),
        RgbaF32([0.0, 0.0, 0.0, 1.0]),
        RgbaF32([0.18, 0.18, 0.18, 1.0]),
        RgbaF32([1.0, 1.0, 1.0, 1.0]),
        RgbaF32([-0.25, 0.5, 3.5, 0.8]),
    ];
    let mut rng = XorShift64::new(0x2468_ACE0);
    for _ in 0..251 {
        pixels.push(RgbaF32([
            rng.next_f32() * 2.5 - 0.2,
            rng.next_f32() * 2.5 - 0.2,
            rng.next_f32() * 2.5 - 0.2,
            rng.next_f32(),
        ]));
    }

    for primaries in [ColorPrimaries::Rec709, ColorPrimaries::Rec2020] {
        let base = LinearFrame::from_pixels(16, 16, primaries, pixels.clone()).unwrap();
        for (label, grade) in &grades {
            let mut frame = base.clone();
            grade.apply_frame(&mut frame);
            for (orig, got) in base.pixels.iter().zip(frame.pixels.iter()) {
                let want = ref_grade_eval_rgb(grade, orig.rgb(), primaries);
                let eval_got = grade.eval_rgb(orig.rgb(), primaries);
                for c in 0..3 {
                    let tol = (want[c].abs() * 1e-4).max(1e-4);
                    assert!(
                        (got.0[c] - want[c]).abs() <= tol,
                        "ColorGrade {label} ({primaries:?}) apply_frame ch {c}: got={} want={} in={:?}",
                        got.0[c],
                        want[c],
                        orig.rgb()
                    );
                    assert!(
                        (eval_got[c] - want[c]).abs() <= tol,
                        "ColorGrade {label} ({primaries:?}) eval_rgb ch {c}: got={} want={}",
                        eval_got[c],
                        want[c]
                    );
                }
                assert_eq!(got.0[3].to_bits(), orig.0[3].to_bits());
            }
        }
    }

    // Regression: high-contrast / small-pivot fused gamma+contrast must not overflow/underflow to NaN
    let extreme_cases = [
        (0.001f32, 15.0f32, [2.0, 2.0, 2.0], [1e-6f32, 0.001, 2e-6]),
        (0.18f32, 55.0f32, [2.0, 2.0, 2.0], [0.0324f32, 0.033, 0.031]),
        (0.0005f32, 18.0f32, [1.5, 2.0, 0.5], [1.118_034e-5f32, 2.5e-7, 0.022_360_68]),
    ];
    for (pivot, contrast, gamma, rgb) in extreme_cases {
        let mut g = ColorGrade::default();
        g.pivot = pivot;
        g.contrast = contrast;
        g.gamma = gamma;
        let mut frame =
            LinearFrame::filled(2, 2, ColorPrimaries::Rec709, RgbaF32::from_rgb(rgb, 1.0)).unwrap();
        g.apply_frame(&mut frame);
        let want = ref_grade_eval_rgb(&g, rgb, ColorPrimaries::Rec709);
        for c in 0..3 {
            let got = frame.pixels[0].0[c];
            assert!(
                got.is_finite(),
                "fused gamma+contrast produced non-finite {got} at pivot={pivot} contrast={contrast} ch={c}"
            );
            let tol = (want[c].abs() * 1e-3).max(1e-5);
            assert!(
                (got - want[c]).abs() <= tol,
                "fused gamma+contrast mismatch at pivot={pivot} contrast={contrast} ch={c}: got={got} want={}",
                want[c]
            );
        }
        // Also ensure bake_lut3d produces finite entries across the whole cube.
        let lut = g.bake_lut3d(5, ColorPrimaries::Rec709);
        for entry in &lut.table {
            assert!(entry[0].is_finite() && entry[1].is_finite() && entry[2].is_finite());
        }
    }
}

#[test]
fn film_all_stocks_parity_and_edge_cases() {
    let mut pixels = vec![
        RgbaF32([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.3]),
        RgbaF32([-0.5, 0.0, 1.0, 1.0]),
        RgbaF32([0.001, 0.18, 4.0, 0.9]),
        RgbaF32([10.0, 14.0, 50.0, 0.7]),
    ];
    let mut rng = XorShift64::new(0xFACE_FEED);
    for _ in 0..252 {
        pixels.push(RgbaF32([
            rng.next_f32() * 3.0 - 0.1,
            rng.next_f32() * 3.0 - 0.1,
            rng.next_f32() * 3.0 - 0.1,
            rng.next_f32(),
        ]));
    }
    let base = LinearFrame::from_pixels(16, 16, ColorPrimaries::Rec709, pixels).unwrap();

    for stock in FilmStock::ALL {
        let mut frame = base.clone();
        stock.apply_frame(&mut frame);
        for (orig, got) in base.pixels.iter().zip(frame.pixels.iter()) {
            let want = ref_film_apply_linear(stock, orig.rgb());
            let direct = stock.apply_linear(orig.rgb());
            for c in 0..3 {
                assert!(
                    (got.0[c] - want[c]).abs() <= 1e-4,
                    "FilmStock {stock:?} apply_frame ch {c}: got={} want={} in={:?}",
                    got.0[c],
                    want[c],
                    orig.rgb()
                );
                assert!(
                    (direct[c] - want[c]).abs() <= 1e-4,
                    "FilmStock {stock:?} apply_linear ch {c}: got={} want={}",
                    direct[c],
                    want[c]
                );
            }
            assert_eq!(got.0[3].to_bits(), orig.0[3].to_bits());
        }
    }

    // Cineon log scalar edge cases
    assert!((linear_to_cineon_log(0.0) - 95.0 / 1023.0).abs() <= 1e-6);
    assert!((linear_to_cineon_log(1.0) - 685.0 / 1023.0).abs() <= 1e-6);
    assert!((linear_to_cineon_log(f32::NAN) - 95.0 / 1023.0).abs() <= 1e-6);
    assert!((linear_to_cineon_log(-1.0) - 95.0 / 1023.0).abs() <= 1e-6);
    assert_eq!(cineon_log_to_linear(f32::NAN), 0.0);
    for i in 0..=100 {
        let v = (i as f32 / 30.0).powi(2);
        let back = cineon_log_to_linear(linear_to_cineon_log(v));
        assert!((back - v).abs() <= 1e-4, "Cineon roundtrip at {v}: {back}");
    }
}

// ---------------------------------------------------------------------------
// Matched-load release benchmarks (run with `--release -- --nocapture`)
// ---------------------------------------------------------------------------

#[test]
fn bench_color_pipeline_hot_paths() {
    let w = 1280usize;
    let h = 720usize;
    let bgra = make_bgra8(w, h, 0x1001);
    let argb = make_argb_u32(w, h, 0x2002);
    let lin709 = make_linear_frame(w, h, ColorPrimaries::Rec709, 0x3003);
    let lin2020 = make_linear_frame(w, h, ColorPrimaries::Rec2020, 0x4004);
    let mut surf = ScopeSurface::new(256, 256);
    let mut parade_surf = ScopeSurface::new(384, 256);

    let lut1d = Lut1D::identity(1024).unwrap();
    let lut3d = FilmStock::Kodak2383Print.bake_lut3d(33);
    let basic_grade = make_basic_grade();
    let complex_grade = make_complex_grade();

    let iters = 15usize;
    let mpx = (w * h) as f64 / 1_000_000.0;
    println!("\n=== sex-color pipeline benchmark ({w}x{h} = {mpx:.3} Mpx, {iters} iters) ===");

    let report = |name: &str, (min, p50, p99): (f64, f64, f64)| {
        let mpx_s = mpx / (p50 / 1_000_000.0);
        println!("{name:<38} min={min:8.1}us  p50={p50:8.1}us  p99={p99:8.1}us  ({mpx_s:7.1} Mpx/s)");
    };

    report(
        "scopes::histogram(Bgra8)",
        bench_stats_us(iters, || {
            black_box(compute_histogram(
                black_box(ScopeInput::bgra8(w, h, &bgra)),
                ScopeStandard::Rec709,
            ));
        }),
    );

    report(
        "scopes::histogram(ArgbU32)",
        bench_stats_us(iters, || {
            black_box(compute_histogram(
                black_box(ScopeInput::argb_u32(w, h, &argb)),
                ScopeStandard::Rec709,
            ));
        }),
    );

    report(
        "scopes::histogram(Linear709)",
        bench_stats_us(iters, || {
            black_box(compute_histogram(black_box(&lin709), ScopeStandard::Rec709));
        }),
    );

    report(
        "scopes::histogram(Linear2020->709)",
        bench_stats_us(iters, || {
            black_box(compute_histogram(black_box(&lin2020), ScopeStandard::Rec709));
        }),
    );

    report(
        "scopes::waveform_luma(Bgra8)",
        bench_stats_us(iters, || {
            surf.render_waveform(
                black_box(ScopeInput::bgra8(w, h, &bgra)),
                WaveformMode::Luma,
                ScopeStandard::Rec709,
            );
            black_box(&surf.bgra);
        }),
    );

    report(
        "scopes::waveform_rgb(Bgra8)",
        bench_stats_us(iters, || {
            surf.render_waveform(
                black_box(ScopeInput::bgra8(w, h, &bgra)),
                WaveformMode::RgbOverlay,
                ScopeStandard::Rec709,
            );
            black_box(&surf.bgra);
        }),
    );

    report(
        "scopes::waveform_luma(Linear709)",
        bench_stats_us(iters, || {
            surf.render_waveform(black_box(&lin709), WaveformMode::Luma, ScopeStandard::Rec709);
            black_box(&surf.bgra);
        }),
    );

    report(
        "scopes::rgb_parade(Bgra8)",
        bench_stats_us(iters, || {
            parade_surf.render_rgb_parade(
                black_box(ScopeInput::bgra8(w, h, &bgra)),
                ScopeStandard::Rec709,
            );
            black_box(&parade_surf.bgra);
        }),
    );

    report(
        "scopes::rgb_parade(Linear709)",
        bench_stats_us(iters, || {
            parade_surf.render_rgb_parade(black_box(&lin709), ScopeStandard::Rec709);
            black_box(&parade_surf.bgra);
        }),
    );

    report(
        "scopes::vectorscope(Bgra8)",
        bench_stats_us(iters, || {
            surf.render_vectorscope(
                black_box(ScopeInput::bgra8(w, h, &bgra)),
                ScopeStandard::Rec709,
            );
            black_box(&surf.bgra);
        }),
    );

    report(
        "scopes::vectorscope(Linear709)",
        bench_stats_us(iters, || {
            surf.render_vectorscope(black_box(&lin709), ScopeStandard::Rec709);
            black_box(&surf.bgra);
        }),
    );

    let mut work = lin709.clone();
    report(
        "lut::Lut1D::apply_frame(1024)",
        bench_stats_us(iters, || {
            work.pixels.copy_from_slice(&lin709.pixels);
            lut1d.apply_frame(black_box(&mut work));
            black_box(&work.pixels);
        }),
    );

    report(
        "lut::Lut3D::apply_frame(Trilinear)",
        bench_stats_us(iters, || {
            work.pixels.copy_from_slice(&lin709.pixels);
            lut3d.apply_frame(black_box(&mut work), InterpMode::Trilinear);
            black_box(&work.pixels);
        }),
    );

    report(
        "lut::Lut3D::apply_frame(Tetrahedral)",
        bench_stats_us(iters, || {
            work.pixels.copy_from_slice(&lin709.pixels);
            lut3d.apply_frame(black_box(&mut work), InterpMode::Tetrahedral);
            black_box(&work.pixels);
        }),
    );

    report(
        "wheels::ColorGrade::apply(basic)",
        bench_stats_us(iters, || {
            work.pixels.copy_from_slice(&lin709.pixels);
            basic_grade.apply_frame(black_box(&mut work));
            black_box(&work.pixels);
        }),
    );

    report(
        "wheels::ColorGrade::apply(complex)",
        bench_stats_us(iters, || {
            work.pixels.copy_from_slice(&lin709.pixels);
            complex_grade.apply_frame(black_box(&mut work));
            black_box(&work.pixels);
        }),
    );

    report(
        "film::Kodak2383::apply_frame",
        bench_stats_us(iters, || {
            work.pixels.copy_from_slice(&lin709.pixels);
            FilmStock::Kodak2383Print.apply_frame(black_box(&mut work));
            black_box(&work.pixels);
        }),
    );

    report(
        "film::CineonLog::apply_frame",
        bench_stats_us(iters, || {
            work.pixels.copy_from_slice(&lin709.pixels);
            FilmStock::CineonLog.apply_frame(black_box(&mut work));
            black_box(&work.pixels);
        }),
    );

    let bake_stats = bench_stats_us(iters, || {
        black_box(FilmStock::Kodak2383Print.bake_lut3d(black_box(33)));
    });
    println!(
        "{:<38} min={:8.1}us  p50={:8.1}us  p99={:8.1}us",
        "film::Kodak2383::bake_lut3d(33)", bake_stats.0, bake_stats.1, bake_stats.2
    );
}
