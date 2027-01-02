//! 4-way broadcast color wheels (Lift / Gamma / Gain / Offset), exposure,
//! temperature/tint, pivot contrast, luma-preserving saturation & vibrance,
//! and Fritsch-Carlson monotonic piecewise cubic splines (`Curve1D`).

use alloc::vec;
use alloc::vec::Vec;
use libm::{exp2f, fabsf, floorf, log2f, sqrtf};

use crate::frame::{LinearFrame, RgbaF32};
use crate::lut::Lut3D;
use crate::space::ColorPrimaries;

/// Fast branchless zero-division `< 1.7e-6`-accurate `log2(x)` for positive finite `x`, exact `0.0` at `x == 1.0`.
#[inline(always)]
fn fast_log2_pos(mut x: f32) -> f32 {
    let mut e_bias = 0.0f32;
    let mut bits = x.to_bits();
    if bits < 0x0080_0000 {
        // Subnormal: normalize by multiplying by 2^24.
        x *= 16_777_216.0;
        bits = x.to_bits();
        e_bias = -24.0;
    }
    let adj = bits.wrapping_sub(0x3F35_04F3);
    let e = ((adj as i32) >> 23) as f32;
    let m = f32::from_bits((adj & 0x007F_FFFF).wrapping_add(0x3F35_04F3));
    let u = m - 1.0;
    let poly = (((((0.163_373_93 * u - 0.270_253_15) * u + 0.298_494_2) * u - 0.359_271_5) * u
        + 0.480_392_93)
        * u
        - 0.721_368_13)
        * u
        + 1.442_701_1;
    (e + e_bias) + u * poly
}

/// Fast `< 2.1e-7`-relative-error `2^y`, exact `1.0` at `y == 0.0`.
#[inline(always)]
fn fast_exp2(y: f32) -> f32 {
    if y <= -126.0 {
        return 0.0;
    }
    if y >= 127.0 {
        return exp2f(y);
    }
    let n = (y + if y >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let f = y - n as f32;
    let poly = ((((0.001_339_086_3 * f + 0.009_676_032) * f + 0.055_503_57) * f
        + 0.240_221_07)
        * f
        + 0.693_147_2)
        * f
        + 1.0;
    let scale = f32::from_bits(((n + 127) as u32) << 23);
    poly * scale
}

/// Fast `< 2e-6`-relative-error `x^p` for `x >= 0.0`, `p >= 0.0`.
#[inline(always)]
fn fast_powf_pos(x: f32, p: f32) -> f32 {
    if p == 0.0 {
        return 1.0;
    }
    if !(x > 0.0) {
        return 0.0;
    }
    fast_exp2(p * fast_log2_pos(x))
}

#[inline(always)]
fn fast_copysign(mag: f32, sign: f32) -> f32 {
    f32::from_bits((mag.to_bits() & 0x7FFF_FFFF) | (sign.to_bits() & 0x8000_0000))
}

/// Piecewise monotonic cubic Hermite spline (Fritsch-Carlson PCHIP).
///
/// Guarantees `C1` continuity and zero overshoot on monotonic control points.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve1D {
    points: Vec<[f32; 2]>,
    tangents: Vec<f32>,
}

impl Default for Curve1D {
    fn default() -> Self {
        Self::identity()
    }
}

impl Curve1D {
    /// Standard `[0.0, 1.0]` identity curve `f(x) = x`.
    pub fn identity() -> Self {
        Self {
            points: vec![[0.0, 0.0], [1.0, 1.0]],
            tangents: vec![1.0, 1.0],
        }
    }

    /// Constant flat curve `f(x) = value` over `[0.0, 1.0]` (used as default for `hue_vs_sat` at `1.0`).
    pub fn flat(value: f32) -> Self {
        let v = if value.is_finite() { value } else { 1.0 };
        Self {
            points: vec![[0.0, v], [1.0, v]],
            tangents: vec![0.0, 0.0],
        }
    }

    /// Constructs a piecewise monotonic spline from `(x, y)` control points.
    ///
    /// Points are sorted by `x` and non-finite entries are ignored.
    pub fn from_points(raw_points: &[[f32; 2]]) -> Self {
        let mut pts: Vec<[f32; 2]> = raw_points
            .iter()
            .copied()
            .filter(|p| p[0].is_finite() && p[1].is_finite())
            .collect();
        if pts.is_empty() {
            return Self::identity();
        }
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));

        // Deduplicate identical x knots (keep latest y).
        let mut dedup: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
        for p in pts {
            if let Some(last) = dedup.last_mut() {
                if fabsf(p[0] - last[0]) <= 1e-6 {
                    last[1] = p[1];
                    continue;
                }
            }
            dedup.push(p);
        }

        let n = dedup.len();
        if n == 1 {
            return Self {
                points: dedup,
                tangents: vec![0.0],
            };
        }
        if n == 2 {
            let slope = (dedup[1][1] - dedup[0][1]) / (dedup[1][0] - dedup[0][0]);
            return Self {
                points: dedup,
                tangents: vec![slope, slope],
            };
        }

        let mut h = Vec::with_capacity(n - 1);
        let mut d = Vec::with_capacity(n - 1);
        for k in 0..(n - 1) {
            let hk = dedup[k + 1][0] - dedup[k][0];
            let dk = (dedup[k + 1][1] - dedup[k][1]) / hk;
            h.push(hk);
            d.push(dk);
        }

        let mut m = vec![0.0f32; n];
        // Interior tangents via weighted harmonic mean (Fritsch-Butland).
        for k in 1..(n - 1) {
            if d[k - 1] * d[k] > 0.0 {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k]);
            } else {
                m[k] = 0.0;
            }
        }

        // Endpoint tangents with non-overshoot shape clamp.
        m[0] = endpoint_slope(h[0], h[1], d[0], d[1]);
        m[n - 1] = endpoint_slope(h[n - 2], h[n - 3], d[n - 2], d[n - 3]);

        // Fritsch-Carlson monotonicity limiter.
        for k in 0..(n - 1) {
            if fabsf(d[k]) <= 1e-12 {
                m[k] = 0.0;
                m[k + 1] = 0.0;
            } else {
                let alpha = m[k] / d[k];
                let beta = m[k + 1] / d[k];
                let r2 = alpha * alpha + beta * beta;
                if r2 > 9.0 {
                    let tau = 3.0 / sqrtf(r2);
                    m[k] = tau * alpha * d[k];
                    m[k + 1] = tau * beta * d[k];
                }
            }
        }

        Self {
            points: dedup,
            tangents: m,
        }
    }

    /// Returns the sorted control points.
    #[inline]
    pub fn points(&self) -> &[[f32; 2]] {
        &self.points
    }

    /// Returns `true` if this curve is the exact identity `f(x) = x`.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.points.len() == 2
            && fabsf(self.points[0][0]) < 1e-6
            && fabsf(self.points[0][1]) < 1e-6
            && fabsf(self.points[1][0] - 1.0) < 1e-6
            && fabsf(self.points[1][1] - 1.0) < 1e-6
    }

    /// Returns `true` if this curve is constantly `value`.
    #[inline]
    pub fn is_flat(&self, value: f32) -> bool {
        !self.points.is_empty()
            && self.points.iter().all(|p| fabsf(p[1] - value) < 1e-6)
            && self.tangents.iter().all(|&t| fabsf(t) < 1e-6)
    }

    /// Evaluates the spline at `x`, linearly extending HDR values beyond the upper knot.
    pub fn eval(&self, x: f32) -> f32 {
        if !x.is_finite() {
            return 0.0;
        }
        if self.is_identity() {
            return x;
        }
        let n = self.points.len();
        if n == 0 {
            return x;
        }
        if n == 1 {
            return self.points[0][1];
        }
        if x <= self.points[0][0] {
            return self.points[0][1];
        }
        let last = n - 1;
        if x >= self.points[last][0] {
            let slope = self.tangents[last].max(0.0);
            return self.points[last][1] + slope * (x - self.points[last][0]);
        }

        // Binary search for segment [k, k+1].
        let mut lo = 0usize;
        let mut hi = last;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if self.points[mid][0] <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let x0 = self.points[lo][0];
        let x1 = self.points[lo + 1][0];
        let h = x1 - x0;
        let t = (x - x0) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;

        h00 * self.points[lo][1]
            + h10 * h * self.tangents[lo]
            + h01 * self.points[lo + 1][1]
            + h11 * h * self.tangents[lo + 1]
    }

    /// Evaluates the spline periodically over `[0.0, 1.0)` (for `hue_vs_sat`).
    pub fn eval_periodic(&self, x: f32) -> f32 {
        if !x.is_finite() {
            return 1.0;
        }
        let wrapped = if (0.0..1.0).contains(&x) {
            x
        } else {
            x - floorf(x)
        };
        if self.points.is_empty() {
            return 1.0;
        }
        let last = self.points.len() - 1;
        if wrapped >= self.points[last][0] {
            return self.points[last][1];
        }
        self.eval(wrapped)
    }

    fn prepare(&self) -> PreparedCurve {
        let n = self.points.len();
        if n == 0 {
            return PreparedCurve {
                x_first: 0.0,
                y_first: 0.0,
                x_last: 0.0,
                y_last: 0.0,
                end_slope: 1.0,
                empty: true,
                segments: Vec::new(),
            };
        }
        let last = n - 1;
        let mut segments = Vec::with_capacity(last);
        for k in 0..last {
            let x0 = self.points[k][0];
            let x1 = self.points[k + 1][0];
            let y0 = self.points[k][1];
            let y1 = self.points[k + 1][1];
            let h = x1 - x0;
            let hm0 = h * self.tangents[k];
            let hm1 = h * self.tangents[k + 1];
            // Monomial Horner form of Hermite cubic: ((a*t + b)*t + c)*t + d
            let d = y0;
            let c = hm0;
            let b = 3.0 * (y1 - y0) - 2.0 * hm0 - hm1;
            let a = 2.0 * (y0 - y1) + hm0 + hm1;
            segments.push(CubicSegment {
                x0,
                x1,
                inv_h: 1.0 / h,
                a,
                b,
                c,
                d,
            });
        }
        PreparedCurve {
            x_first: self.points[0][0],
            y_first: self.points[0][1],
            x_last: self.points[last][0],
            y_last: self.points[last][1],
            end_slope: self.tangents[last].max(0.0),
            empty: false,
            segments,
        }
    }
}

#[derive(Clone, Copy)]
struct CubicSegment {
    x0: f32,
    x1: f32,
    inv_h: f32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
}

struct PreparedCurve {
    x_first: f32,
    y_first: f32,
    x_last: f32,
    y_last: f32,
    end_slope: f32,
    empty: bool,
    segments: Vec<CubicSegment>,
}

impl PreparedCurve {
    #[inline(always)]
    fn eval(&self, x: f32) -> f32 {
        if self.empty {
            return if x.is_finite() { x } else { 0.0 };
        }
        let segs = self.segments.as_slice();
        if segs.is_empty() {
            return if x.is_finite() { self.y_first } else { 0.0 };
        }
        let seg = if segs.len() <= 8 {
            let mut idx = 0usize;
            for s in &segs[..segs.len() - 1] {
                idx += usize::from(x >= s.x1);
            }
            &segs[idx]
        } else {
            let mut lo = 0usize;
            let mut hi = segs.len();
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if segs[mid].x0 <= x {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            &segs[lo]
        };
        let t = (x - seg.x0) * seg.inv_h;
        let poly = ((seg.a * t + seg.b) * t + seg.c) * t + seg.d;
        let hi_val = self.y_last + self.end_slope * (x - self.x_last);
        let out = if x <= self.x_first {
            self.y_first
        } else if x >= self.x_last {
            hi_val
        } else {
            poly
        };
        if x.is_finite() { out } else { 0.0 }
    }

    #[inline(always)]
    fn eval_periodic(&self, x: f32) -> f32 {
        if !x.is_finite() {
            return 1.0;
        }
        if self.empty {
            return 1.0;
        }
        let wrapped = if (0.0..1.0).contains(&x) {
            x
        } else {
            x - floorf(x)
        };
        if wrapped >= self.x_last {
            return self.y_last;
        }
        self.eval(wrapped)
    }
}

fn endpoint_slope(h0: f32, h1: f32, d0: f32, d1: f32) -> f32 {
    let mut m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if m * d0 <= 0.0 {
        m = 0.0;
    } else if d0 * d1 <= 0.0 && fabsf(m) > 3.0 * fabsf(d0) {
        m = 3.0 * d0;
    } else if fabsf(m) > 3.0 * fabsf(d0) {
        m = 3.0 * d0;
    }
    m
}

/// 4-way broadcast color grading parameters and curves.
///
/// [`ColorGrade::default()`] is an exact identity transform across SDR and HDR ranges.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorGrade {
    /// Shadow lift `[R, G, B]` (default `[0.0; 3]`; anchors white at `1.0`).
    pub lift: [f32; 3],
    /// Midtone gamma `[R, G, B]` (default `[1.0; 3]`; `> 1.0` brightens midtones).
    pub gamma: [f32; 3],
    /// Highlight gain `[R, G, B]` (default `[1.0; 3]`; anchors black at `0.0`).
    pub gain: [f32; 3],
    /// Additive offset `[R, G, B]` (default `[0.0; 3]`).
    pub offset: [f32; 3],
    /// Power-law contrast around [`Self::pivot`] (default `1.0`).
    pub contrast: f32,
    /// Linear-light contrast pivot (default `0.18`).
    pub pivot: f32,
    /// Luma-preserving saturation multiplier (default `1.0`, `0.0` = grayscale).
    pub saturation: f32,
    /// Luma-preserving selective vibrance (default `0.0`; boosts muted colors while protecting vivid ones).
    pub vibrance: f32,
    /// White-balance warmth/coolness (`0.0` = neutral, positive = warmer, negative = cooler).
    pub temperature: f32,
    /// White-balance green/magenta tint (`0.0` = neutral, positive = magenta, negative = green).
    pub tint: f32,
    /// Exposure adjustment in photographic stops EV (`0.0` = `1.0x`, `+1.0` = `2.0x`).
    pub exposure_ev: f32,
    /// Master tonal spline applied equally to R, G, and B.
    pub master: Curve1D,
    /// Red channel spline.
    pub r: Curve1D,
    /// Green channel spline.
    pub g: Curve1D,
    /// Blue channel spline.
    pub b: Curve1D,
    /// Hue-vs-saturation multiplier spline (`x in [0, 1)` hue -> saturation multiplier, default flat `1.0`).
    pub hue_vs_sat: Curve1D,
}

impl Default for ColorGrade {
    fn default() -> Self {
        Self {
            lift: [0.0, 0.0, 0.0],
            gamma: [1.0, 1.0, 1.0],
            gain: [1.0, 1.0, 1.0],
            offset: [0.0, 0.0, 0.0],
            contrast: 1.0,
            pivot: 0.18,
            saturation: 1.0,
            vibrance: 0.0,
            temperature: 0.0,
            tint: 0.0,
            exposure_ev: 0.0,
            master: Curve1D::identity(),
            r: Curve1D::identity(),
            g: Curve1D::identity(),
            b: Curve1D::identity(),
            hue_vs_sat: Curve1D::flat(1.0),
        }
    }
}

struct PreparedGrade {
    affine_mul: [f32; 3],
    affine_add: [f32; 3],
    do_affine: bool,
    inv_gamma: [f32; 3],
    fused_exp: [f32; 3],
    do_gamma: [bool; 3],
    any_gamma: bool,
    do_contrast: bool,
    pivot: f32,
    inv_pivot: f32,
    contrast: f32,
    log2_contrast_scale: f32,
    luma_weights: [f32; 3],
    sat: f32,
    do_sat: bool,
    vibrance: f32,
    do_vibrance: bool,
    master: Option<PreparedCurve>,
    r_curve: Option<PreparedCurve>,
    g_curve: Option<PreparedCurve>,
    b_curve: Option<PreparedCurve>,
    hue_vs_sat: Option<PreparedCurve>,
    is_noop: bool,
}

impl PreparedGrade {
    fn new(grade: &ColorGrade, primaries: ColorPrimaries) -> Self {
        let exp_scale = if fabsf(grade.exposure_ev) > 1e-6 && grade.exposure_ev.is_finite() {
            exp2f(grade.exposure_ev)
        } else {
            1.0
        };
        let wb = wb_gains(grade.temperature, grade.tint, primaries);
        let pivot = if grade.pivot.is_finite() && grade.pivot > 1e-4 {
            grade.pivot
        } else {
            0.18
        };
        let inv_pivot = 1.0 / pivot;
        let contrast = if grade.contrast.is_finite() {
            grade.contrast.max(0.0)
        } else {
            1.0
        };
        let do_contrast = fabsf(contrast - 1.0) > 1e-6;
        let log2_contrast_scale = if do_contrast {
            log2f(pivot) * (1.0 - contrast)
        } else {
            0.0
        };

        let mut affine_mul = [1.0f32; 3];
        let mut affine_add = [0.0f32; 3];
        let mut do_affine = false;
        let mut inv_gamma = [1.0f32; 3];
        let mut fused_exp = [contrast; 3];
        let mut do_gamma = [false; 3];
        let mut any_gamma = false;

        for c in 0..3 {
            let exp_wb = exp_scale * wb[c];
            let lift = if grade.lift[c].is_finite() { grade.lift[c] } else { 0.0 };
            let gain = if grade.gain[c].is_finite() { grade.gain[c] } else { 1.0 };
            let offset = if grade.offset[c].is_finite() { grade.offset[c] } else { 0.0 };
            if fabsf(lift) > 1e-6 || fabsf(gain - 1.0) > 1e-6 || fabsf(offset) > 1e-6 {
                affine_mul[c] = gain * (1.0 - lift) * exp_wb;
                affine_add[c] = gain * lift + offset;
                do_affine = true;
            } else {
                affine_mul[c] = exp_wb;
                affine_add[c] = 0.0;
                if fabsf(exp_wb - 1.0) > 1e-6 {
                    do_affine = true;
                }
            }

            let gamma = if grade.gamma[c].is_finite() {
                grade.gamma[c].max(0.01)
            } else {
                1.0
            };
            if fabsf(gamma - 1.0) > 1e-6 {
                let ig = 1.0 / gamma;
                inv_gamma[c] = ig;
                fused_exp[c] = ig * contrast;
                do_gamma[c] = true;
                any_gamma = true;
            }
        }

        let sat = if grade.saturation.is_finite() {
            grade.saturation.max(0.0)
        } else {
            1.0
        };
        let do_sat = fabsf(sat - 1.0) > 1e-6;
        let do_vibrance = fabsf(grade.vibrance) > 1e-6 && grade.vibrance.is_finite();
        let vibrance = if do_vibrance { grade.vibrance } else { 0.0 };

        let master = if !grade.master.is_identity() {
            Some(grade.master.prepare())
        } else {
            None
        };
        let r_curve = if !grade.r.is_identity() {
            Some(grade.r.prepare())
        } else {
            None
        };
        let g_curve = if !grade.g.is_identity() {
            Some(grade.g.prepare())
        } else {
            None
        };
        let b_curve = if !grade.b.is_identity() {
            Some(grade.b.prepare())
        } else {
            None
        };
        let hue_vs_sat = if !grade.hue_vs_sat.is_flat(1.0) {
            Some(grade.hue_vs_sat.prepare())
        } else {
            None
        };

        let is_noop = !do_affine
            && !any_gamma
            && !do_contrast
            && !do_sat
            && !do_vibrance
            && master.is_none()
            && r_curve.is_none()
            && g_curve.is_none()
            && b_curve.is_none()
            && hue_vs_sat.is_none();

        Self {
            affine_mul,
            affine_add,
            do_affine,
            inv_gamma,
            fused_exp,
            do_gamma,
            any_gamma,
            do_contrast,
            pivot,
            inv_pivot,
            contrast,
            log2_contrast_scale,
            luma_weights: primaries.luma_weights(),
            sat,
            do_sat,
            vibrance,
            do_vibrance,
            master,
            r_curve,
            g_curve,
            b_curve,
            hue_vs_sat,
            is_noop,
        }
    }

    #[inline(always)]
    fn eval_channel_power(&self, v: f32, c: usize) -> f32 {
        if self.do_gamma[c] {
            if self.do_contrast {
                if v > 0.0 {
                    // Fused in log2 space to avoid linear-space overflow/underflow:
                    // pivot * ((v^(1/gamma)) / pivot)^contrast = 2^((contrast/gamma)*log2(v) + (1-contrast)*log2(pivot))
                    fast_exp2(self.fused_exp[c] * fast_log2_pos(v) + self.log2_contrast_scale)
                } else {
                    fast_copysign(fast_powf_pos(fabsf(v), self.inv_gamma[c]), v)
                }
            } else {
                fast_copysign(fast_powf_pos(fabsf(v), self.inv_gamma[c]), v)
            }
        } else if self.do_contrast && v > 0.0 {
            self.pivot * fast_powf_pos(v * self.inv_pivot, self.contrast)
        } else {
            v
        }
    }

    #[inline(always)]
    fn eval_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut r = if rgb[0].is_finite() { rgb[0] } else { 0.0 };
        let mut g = if rgb[1].is_finite() { rgb[1] } else { 0.0 };
        let mut b = if rgb[2].is_finite() { rgb[2] } else { 0.0 };

        if self.do_affine {
            r = r * self.affine_mul[0] + self.affine_add[0];
            g = g * self.affine_mul[1] + self.affine_add[1];
            b = b * self.affine_mul[2] + self.affine_add[2];
        }

        if self.any_gamma || self.do_contrast {
            r = self.eval_channel_power(r, 0);
            g = self.eval_channel_power(g, 1);
            b = self.eval_channel_power(b, 2);
        }

        let [kr, kg, kb] = self.luma_weights;
        if self.do_sat || self.do_vibrance {
            let luma = kr * r + kg * g + kb * b;
            if self.do_sat {
                r = luma + (r - luma) * self.sat;
                g = luma + (g - luma) * self.sat;
                b = luma + (b - luma) * self.sat;
            }
            if self.do_vibrance {
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let chroma_sat = if max_c > 1e-5 {
                    ((max_c - min_c) / max_c).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let vib_mult = (1.0 + self.vibrance * (1.0 - chroma_sat)).max(0.0);
                r = luma + (r - luma) * vib_mult;
                g = luma + (g - luma) * vib_mult;
                b = luma + (b - luma) * vib_mult;
            }
        }

        if let Some(ref m) = self.master {
            r = m.eval(r);
            g = m.eval(g);
            b = m.eval(b);
        }
        if let Some(ref rc) = self.r_curve {
            r = rc.eval(r);
        }
        if let Some(ref gc) = self.g_curve {
            g = gc.eval(g);
        }
        if let Some(ref bc) = self.b_curve {
            b = bc.eval(b);
        }

        if let Some(ref hvs) = self.hue_vs_sat {
            if let Some(hue) = rgb_hue([r, g, b]) {
                let mult = hvs.eval_periodic(hue).max(0.0);
                let l2 = kr * r + kg * g + kb * b;
                r = l2 + (r - l2) * mult;
                g = l2 + (g - l2) * mult;
                b = l2 + (b - l2) * mult;
            }
        }

        [r, g, b]
    }
}

impl ColorGrade {
    /// Creates a neutral identity grade.
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates the color grade on a linear RGB triplet using the specified primaries for luma.
    pub fn eval_rgb(&self, rgb: [f32; 3], primaries: ColorPrimaries) -> [f32; 3] {
        let exp_scale = if fabsf(self.exposure_ev) > 1e-6 && self.exposure_ev.is_finite() {
            exp2f(self.exposure_ev)
        } else {
            1.0
        };
        let wb = wb_gains(self.temperature, self.tint, primaries);
        let pivot = if self.pivot.is_finite() && self.pivot > 1e-4 {
            self.pivot
        } else {
            0.18
        };
        let inv_pivot = 1.0 / pivot;
        let contrast = if self.contrast.is_finite() {
            self.contrast.max(0.0)
        } else {
            1.0
        };
        let do_contrast = fabsf(contrast - 1.0) > 1e-6;

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let mut v = if rgb[c].is_finite() { rgb[c] } else { 0.0 };
            v = v * exp_scale * wb[c];

            let lift = if self.lift[c].is_finite() { self.lift[c] } else { 0.0 };
            let gain = if self.gain[c].is_finite() { self.gain[c] } else { 1.0 };
            let offset = if self.offset[c].is_finite() { self.offset[c] } else { 0.0 };
            if fabsf(lift) > 1e-6 || fabsf(gain - 1.0) > 1e-6 || fabsf(offset) > 1e-6 {
                v = gain * (v + lift * (1.0 - v)) + offset;
            }

            let gamma = if self.gamma[c].is_finite() {
                self.gamma[c].max(0.01)
            } else {
                1.0
            };
            if fabsf(gamma - 1.0) > 1e-6 {
                v = fast_copysign(fast_powf_pos(fabsf(v), 1.0 / gamma), v);
            }

            if do_contrast && v > 0.0 {
                v = pivot * fast_powf_pos(v * inv_pivot, contrast);
            }
            out[c] = v;
        }

        let [kr, kg, kb] = primaries.luma_weights();
        let luma = kr * out[0] + kg * out[1] + kb * out[2];

        // Luma-preserving saturation.
        let sat_setting = if self.saturation.is_finite() {
            self.saturation.max(0.0)
        } else {
            1.0
        };
        if fabsf(sat_setting - 1.0) > 1e-6 {
            out[0] = luma + (out[0] - luma) * sat_setting;
            out[1] = luma + (out[1] - luma) * sat_setting;
            out[2] = luma + (out[2] - luma) * sat_setting;
        }

        // Luma-preserving vibrance.
        if fabsf(self.vibrance) > 1e-6 && self.vibrance.is_finite() {
            let max_c = out[0].max(out[1]).max(out[2]);
            let min_c = out[0].min(out[1]).min(out[2]);
            let chroma_sat = if max_c > 1e-5 {
                ((max_c - min_c) / max_c).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let vib_mult = (1.0 + self.vibrance * (1.0 - chroma_sat)).max(0.0);
            out[0] = luma + (out[0] - luma) * vib_mult;
            out[1] = luma + (out[1] - luma) * vib_mult;
            out[2] = luma + (out[2] - luma) * vib_mult;
        }

        // Master and per-channel splines.
        if !self.master.is_identity() {
            out[0] = self.master.eval(out[0]);
            out[1] = self.master.eval(out[1]);
            out[2] = self.master.eval(out[2]);
        }
        if !self.r.is_identity() {
            out[0] = self.r.eval(out[0]);
        }
        if !self.g.is_identity() {
            out[1] = self.g.eval(out[1]);
        }
        if !self.b.is_identity() {
            out[2] = self.b.eval(out[2]);
        }

        // Hue vs saturation spline (luma-preserving).
        if !self.hue_vs_sat.is_flat(1.0) {
            if let Some(hue) = rgb_hue(out) {
                let mult = self.hue_vs_sat.eval_periodic(hue).max(0.0);
                let l2 = kr * out[0] + kg * out[1] + kb * out[2];
                out[0] = l2 + (out[0] - l2) * mult;
                out[1] = l2 + (out[1] - l2) * mult;
                out[2] = l2 + (out[2] - l2) * mult;
            }
        }

        out
    }

    /// Evaluates the color grade using [`ColorPrimaries::Rec709`] luma weights.
    #[inline]
    pub fn eval(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.eval_rgb(rgb, ColorPrimaries::Rec709)
    }

    /// Applies this color grade in place to every pixel in `frame` (preserving alpha).
    pub fn apply_frame(&self, frame: &mut LinearFrame) {
        let prep = PreparedGrade::new(self, frame.primaries);
        if prep.is_noop {
            for px in &mut frame.pixels {
                let r = if px.0[0].is_finite() { px.0[0] } else { 0.0 };
                let g = if px.0[1].is_finite() { px.0[1] } else { 0.0 };
                let b = if px.0[2].is_finite() { px.0[2] } else { 0.0 };
                *px = RgbaF32::from_rgb([r, g, b], px.0[3]);
            }
            return;
        }
        for px in &mut frame.pixels {
            let graded = prep.eval_rgb(px.rgb());
            *px = RgbaF32::from_rgb(graded, px.0[3]);
        }
    }

    /// Bakes this color grade into a `size x size x size` 3D LUT over linear `[0.0, 1.0]^3`.
    pub fn bake_lut3d(&self, size: usize, primaries: ColorPrimaries) -> Lut3D {
        let sz = size.clamp(2, 128);
        let inv_denom = 1.0 / (sz - 1) as f32;
        let prep = PreparedGrade::new(self, primaries);
        let mut table = Vec::with_capacity(sz * sz * sz);
        for b in 0..sz {
            let bf = b as f32 * inv_denom;
            for g in 0..sz {
                let gf = g as f32 * inv_denom;
                for r in 0..sz {
                    let rf = r as f32 * inv_denom;
                    let mapped = prep.eval_rgb([rf, gf, bf]);
                    table.push([
                        mapped[0].clamp(0.0, 1.0),
                        mapped[1].clamp(0.0, 1.0),
                        mapped[2].clamp(0.0, 1.0),
                    ]);
                }
            }
        }
        Lut3D {
            title: None,
            size: sz,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
            table,
        }
    }
}

fn wb_gains(temperature: f32, tint: f32, primaries: ColorPrimaries) -> [f32; 3] {
    let temp = if temperature.is_finite() { temperature } else { 0.0 };
    let tnt = if tint.is_finite() { tint } else { 0.0 };
    if fabsf(temp) <= 1e-6 && fabsf(tnt) <= 1e-6 {
        return [1.0, 1.0, 1.0];
    }
    let r = exp2f(0.45 * temp + 0.22 * tnt);
    let g = exp2f(-0.35 * tnt);
    let b = exp2f(-0.45 * temp + 0.22 * tnt);
    let [kr, kg, kb] = primaries.luma_weights();
    let luma = (kr * r + kg * g + kb * b).max(1e-6);
    let inv_luma = 1.0 / luma;
    [r * inv_luma, g * inv_luma, b * inv_luma]
}

#[inline(always)]
fn rgb_hue(rgb: [f32; 3]) -> Option<f32> {
    let r = rgb[0];
    let g = rgb[1];
    let b = rgb[2];
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    if delta <= 1e-6 {
        return None;
    }
    let inv_6delta = 1.0 / (6.0 * delta);
    let is_r = (max_c - r).abs() <= 1e-9;
    let is_g = (max_c - g).abs() <= 1e-9;
    let h_g = (b - r) * inv_6delta + (2.0 / 6.0);
    let h_b = (r - g) * inv_6delta + (4.0 / 6.0);
    let h_r = (g - b) * inv_6delta;
    let mut h = if is_r {
        h_r
    } else if is_g {
        h_g
    } else {
        h_b
    };
    if h < 0.0 {
        h += 1.0;
    }
    Some(h)
}
