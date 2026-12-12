//! Project SYMP — Clean-Room Core DSP Primitives (`dsp-for-vibecoders` standards).
//!
//! Strictly adheres to hard real-time & numerical invariants:
//! - Zero external crate dependencies, zero heap allocations in audio paths
//! - Exact sample-rate-invariant time constants (`exp(-1 / (tau * fs))`)
//! - Overflow-safe First- and Second-Order Antiderivative Anti-Aliasing (`Adaa1Tanh`, `Adaa2Tanh`)
//! - Unconditionally stable Cytomic/Simper TPT ZDF-SVF (`CytomicSvf`)
//! - Band-limited `PolyBlepOsc` and sample-rate-scaled Modulated All-Pass `PlateReverb`

use alloc::{boxed::Box, vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{LN_2, PI, TAU};

/// Overflow-safe First-Order Antiderivative Anti-Aliasing (ADAA1) for `tanh(x)`.
///
/// Uses `F1(x) = ln(cosh(x)) = |x| + ln(1 + exp(-2|x|)) - ln(2)` so arbitrarily large
/// inputs never overflow `cosh()` into `NaN`/`Inf`. Falls back to midpoint `tanh`
/// when `|x[n] - x[n-1]| < 1e-5` to avoid catastrophic cancellation.
#[derive(Debug, Clone, Copy)]
pub struct Adaa1Tanh {
    x1: f32,
    f1_x1: f32,
}

impl Adaa1Tanh {
    pub const fn new() -> Self {
        Self {
            x1: 0.0,
            f1_x1: 0.0,
        }
    }

    pub fn clear(&mut self) {
        self.x1 = 0.0;
        self.f1_x1 = 0.0;
    }

    /// Overflow-safe `ln(cosh(x))`.
    #[inline]
    fn antiderivative(x: f32) -> f32 {
        let ax = x.abs();
        ax + (-2.0 * ax).exp().ln_1p() - LN_2
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let f1_x = Self::antiderivative(x);
        let dx = x - self.x1;
        let y = if dx.abs() < 1e-5 {
            (0.5 * (x + self.x1)).tanh()
        } else {
            (f1_x - self.f1_x1) / dx
        };
        self.x1 = x;
        self.f1_x1 = f1_x;
        y
    }
}

/// Overflow-safe Second-Order Antiderivative Anti-Aliasing (ADAA2) for `tanh(x)`
/// (Parker, Bilbao, Esqueda, DAFx-2016).
///
/// Convolves `tanh(x(t))` with a continuous-time triangular (Bartlett) kernel over
/// `[n-2, n]` using the exact first and second antiderivatives:
/// - `F1(x) = ln(cosh(x)) = |x| + ln(1 + exp(-2|x|)) - ln(2)`
/// - `F2(x) = sign(x) * (x^2 / 2 - |x| ln(2) + Li2(-exp(-2|x|)) / 2 + pi^2 / 24)`
///
/// Evaluated in `f64` internally for numerical stability of the second-order
/// antiderivative differences, with a 2nd-order-accurate fallback
/// `0.5 * tanh((a + 2b) / 3)` whenever `|a - b|` is small. Strictly `#![no_std]`,
/// zero-allocation, and overflow-safe for arbitrarily large inputs.
#[derive(Debug, Clone, Copy)]
pub struct Adaa2Tanh {
    x1: f64,
    x2: f64,
    f1_x1: f64,
    f2_x1: f64,
    f2_x2: f64,
}

impl Adaa2Tanh {
    pub const fn new() -> Self {
        Self {
            x1: 0.0,
            x2: 0.0,
            f1_x1: 0.0,
            f2_x1: 0.0,
            f2_x2: 0.0,
        }
    }

    pub fn clear(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.f1_x1 = 0.0;
        self.f2_x1 = 0.0;
        self.f2_x2 = 0.0;
    }

    /// Overflow-safe `F1(x) = ln(cosh(x))` in `f64`.
    #[inline]
    fn f1(x: f64) -> f64 {
        let ax = x.abs();
        ax + (-2.0 * ax).exp().ln_1p() - core::f64::consts::LN_2
    }

    /// Dilogarithm `Li2(z)` for `z in [-1, 0]` accurate to full `f64` precision.
    ///
    /// Uses Euler's reflection identity `Li2(z) = -Li2(-z / (1 - z)) - 0.5 * ln(1 - z)^2`
    /// when `z < -0.5` so the power series `sum_{k>=1} u^k / k^2` always has `|u| <= 0.5`.
    #[inline]
    fn li2_neg_unit(z: f64) -> f64 {
        if z >= -1e-18 {
            return z;
        }
        if z < -0.5 {
            let w = -z / (1.0 - z); // w in (1/3, 1/2]
            let mut sum = 0.0_f64;
            let mut p = w;
            let mut k = 1u32;
            while k <= 44 {
                sum += p / ((k * k) as f64);
                p *= w;
                k += 1;
            }
            let l = (1.0 - z).ln();
            -sum - 0.5 * l * l
        } else {
            let mut sum = 0.0_f64;
            let mut p = z;
            let mut k = 1u32;
            while k <= 44 {
                sum += p / ((k * k) as f64);
                p *= z;
                k += 1;
            }
            sum
        }
    }

    /// Overflow-safe exact second antiderivative `F2(x) = integral_0^x ln(cosh(u)) du`.
    #[inline]
    fn f2(x: f64) -> f64 {
        const PI_SQ_OVER_24: f64 = core::f64::consts::PI * core::f64::consts::PI / 24.0;
        let ax = x.abs();
        let poly = 0.5 * ax * ax - ax * core::f64::consts::LN_2 + PI_SQ_OVER_24;
        let li2_term = if ax > 20.0 {
            0.0
        } else {
            0.5 * Self::li2_neg_unit(-(-2.0 * ax).exp())
        };
        let mag = poly + li2_term;
        if x < 0.0 { -mag } else { mag }
    }

    /// Half-kernel integral `I(a, b) = (F2(a) - F2(b) - (a - b) * F1(b)) / (a - b)^2`
    /// with 2nd-order-accurate fallback `0.5 * tanh((a + 2b) / 3)` for small `|a - b|`.
    #[inline]
    fn half_kernel(a: f64, b: f64, f2_a: f64, f2_b: f64, f1_b: f64) -> f64 {
        let d = a - b;
        let tol = 1e-4 * (1.0 + b.abs());
        if d.abs() < tol {
            0.5 * ((a + 2.0 * b) * (1.0 / 3.0)).tanh()
        } else {
            (f2_a - f2_b - d * f1_b) / (d * d)
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let x0 = x as f64;
        let f1_x0 = Self::f1(x0);
        let f2_x0 = Self::f2(x0);

        let i0 = Self::half_kernel(x0, self.x1, f2_x0, self.f2_x1, self.f1_x1);
        let i1 = Self::half_kernel(self.x2, self.x1, self.f2_x2, self.f2_x1, self.f1_x1);

        self.x2 = self.x1;
        self.f2_x2 = self.f2_x1;
        self.x1 = x0;
        self.f1_x1 = f1_x0;
        self.f2_x1 = f2_x0;

        (i0 + i1) as f32
    }
}

/// Maximum number of breakpoints supported by `MsegEnv`.
pub const MSEG_MAX_POINTS: usize = 16;

/// Single breakpoint in a `MsegEnv` multi-segment envelope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MsegPoint {
    /// Segment duration in seconds.
    pub time_sec: f32,
    /// Target output level at the end of this segment.
    pub level: f32,
    /// Segment curvature: `0.0` = linear, `> 0.0` = exponential/concave, `< 0.0` = logarithmic/convex.
    pub curve: f32,
}

impl MsegPoint {
    pub const fn new(time_sec: f32, level: f32, curve: f32) -> Self {
        Self {
            time_sec,
            level,
            curve,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MsegStage {
    Idle,
    Running,
    SustainHold,
    Releasing,
    ReleaseFallback,
}

/// `#![no_std]`, zero-allocation Multi-Segment Envelope Generator (`MsegEnv`).
///
/// Supports up to 16 `(time_sec, level, curve)` breakpoints, optional sustain loop
/// (`loop_start..=loop_end`), optional dedicated release segment index, and smooth
/// fallback release to `0.0`.
#[derive(Debug, Clone, Copy)]
pub struct MsegEnv {
    sample_rate: f32,
    points: [MsegPoint; MSEG_MAX_POINTS],
    len: usize,
    loop_start: Option<usize>,
    loop_end: Option<usize>,
    release_start: Option<usize>,
    release_time_sec: f32,
    release_curve: f32,
    stage: MsegStage,
    seg_idx: usize,
    seg_phase: f32,
    seg_start_level: f32,
    level: f32,
}

impl MsegEnv {
    pub const fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate < 8000.0 {
            8000.0
        } else {
            sample_rate
        };
        Self {
            sample_rate: sr,
            points: [MsegPoint::new(0.01, 0.0, 0.0); MSEG_MAX_POINTS],
            len: 0,
            loop_start: None,
            loop_end: None,
            release_start: None,
            release_time_sec: 0.05,
            release_curve: 0.0,
            stage: MsegStage::Idle,
            seg_idx: 0,
            seg_phase: 0.0,
            seg_start_level: 0.0,
            level: 0.0,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
    }

    /// Copy up to `MSEG_MAX_POINTS` (16) breakpoints into the envelope (zero-alloc).
    pub fn set_points(&mut self, points: &[MsegPoint]) {
        let count = points.len().min(MSEG_MAX_POINTS);
        let mut i = 0;
        while i < count {
            self.points[i] = points[i];
            i += 1;
        }
        self.len = count;
    }

    /// Configure inclusive sustain loop range (`start..=end`).
    pub fn set_loop(&mut self, start: Option<usize>, end: Option<usize>) {
        self.loop_start = start;
        self.loop_end = end;
    }

    /// Configure the first breakpoint index played on `release()`.
    pub fn set_release_segment(&mut self, start: Option<usize>) {
        self.release_start = start;
    }

    /// Configure fallback release duration & curve used when `release_segment` is `None`.
    pub fn set_release_fallback(&mut self, time_sec: f32, curve: f32) {
        self.release_time_sec = time_sec.max(1e-4);
        self.release_curve = curve.clamp(-8.0, 8.0);
    }

    pub fn clear(&mut self) {
        self.stage = MsegStage::Idle;
        self.seg_idx = 0;
        self.seg_phase = 0.0;
        self.seg_start_level = 0.0;
        self.level = 0.0;
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.stage != MsegStage::Idle
    }

    #[inline]
    pub fn level(&self) -> f32 {
        self.level
    }

    pub fn trigger(&mut self) {
        if self.len == 0 {
            self.clear();
            return;
        }
        self.stage = MsegStage::Running;
        self.seg_idx = 0;
        self.seg_phase = 0.0;
        self.seg_start_level = self.level;
    }

    pub fn release(&mut self) {
        if self.stage == MsegStage::Idle {
            return;
        }
        if let Some(r_idx) = self.release_start {
            if r_idx < self.len {
                self.stage = MsegStage::Releasing;
                self.seg_idx = r_idx;
                self.seg_phase = 0.0;
                self.seg_start_level = self.level;
                return;
            }
        }
        self.stage = MsegStage::ReleaseFallback;
        self.seg_phase = 0.0;
        self.seg_start_level = self.level;
    }

    #[inline]
    fn shape(t: f32, curve: f32) -> f32 {
        let tc = t.clamp(0.0, 1.0);
        let k = curve.clamp(-8.0, 8.0) * 4.0;
        if k.abs() < 1e-4 {
            tc
        } else {
            ((k * tc).exp() - 1.0) / (k.exp() - 1.0)
        }
    }

    #[inline]
    pub fn tick(&mut self) -> f32 {
        match self.stage {
            MsegStage::Idle => 0.0,
            MsegStage::SustainHold => self.level,
            MsegStage::Running => {
                let pt = self.points[self.seg_idx];
                if pt.time_sec <= 1e-6 {
                    self.level = pt.level;
                    self.seg_phase = 1.0;
                } else {
                    self.seg_phase += 1.0 / (pt.time_sec * self.sample_rate);
                    let t = self.seg_phase.min(1.0);
                    let s = Self::shape(t, pt.curve);
                    self.level = self.seg_start_level + (pt.level - self.seg_start_level) * s;
                }

                if self.seg_phase >= 1.0 {
                    self.level = pt.level;
                    let looped = match (self.loop_start, self.loop_end) {
                        (Some(ls), Some(le)) if ls <= le && le < self.len && self.seg_idx == le => {
                            if ls == le {
                                self.stage = MsegStage::SustainHold;
                            } else {
                                self.seg_idx = ls;
                                self.seg_start_level = self.level;
                                self.seg_phase = 0.0;
                            }
                            true
                        }
                        _ => false,
                    };
                    if !looped {
                        let next = self.seg_idx + 1;
                        let hit_release = self.release_start.map_or(false, |r| next == r);
                        if next >= self.len || hit_release {
                            self.stage = MsegStage::SustainHold;
                        } else {
                            self.seg_idx = next;
                            self.seg_start_level = self.level;
                            self.seg_phase = 0.0;
                        }
                    }
                }
                self.level
            }
            MsegStage::Releasing => {
                let pt = self.points[self.seg_idx];
                if pt.time_sec <= 1e-6 {
                    self.level = pt.level;
                    self.seg_phase = 1.0;
                } else {
                    self.seg_phase += 1.0 / (pt.time_sec * self.sample_rate);
                    let t = self.seg_phase.min(1.0);
                    let s = Self::shape(t, pt.curve);
                    self.level = self.seg_start_level + (pt.level - self.seg_start_level) * s;
                }

                if self.seg_phase >= 1.0 {
                    self.level = pt.level;
                    let next = self.seg_idx + 1;
                    if next < self.len {
                        self.seg_idx = next;
                        self.seg_start_level = self.level;
                        self.seg_phase = 0.0;
                    } else {
                        self.stage = MsegStage::Idle;
                    }
                }
                self.level
            }
            MsegStage::ReleaseFallback => {
                self.seg_phase += 1.0 / (self.release_time_sec.max(1e-4) * self.sample_rate);
                let t = self.seg_phase.min(1.0);
                let s = Self::shape(t, self.release_curve);
                self.level = self.seg_start_level * (1.0 - s);
                if self.seg_phase >= 1.0 {
                    self.level = 0.0;
                    self.stage = MsegStage::Idle;
                }
                self.level
            }
        }
    }
}

/// Number of macro knobs in `MacroBank`.
pub const MACRO_BANK_COUNT: usize = 8;

/// Maximum number of modulation routes in `MacroBank`.
pub const MACRO_BANK_MAX_ROUTES: usize = 32;

/// Single modulation route from one macro knob to a target parameter ID.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MacroRoute {
    /// Source macro index (`0..8`).
    pub macro_idx: u8,
    /// Destination target ID.
    pub target_id: u16,
    /// Bipolar modulation depth.
    pub amount: f32,
}

impl MacroRoute {
    pub const fn new(macro_idx: u8, target_id: u16, amount: f32) -> Self {
        Self {
            macro_idx,
            target_id,
            amount,
        }
    }
}

/// `#![no_std]`, zero-allocation 8-Macro smoothed modulation hub (`MacroBank`)
/// supporting up to 32 `(macro_idx, target_id, amount)` routes.
#[derive(Debug, Clone, Copy)]
pub struct MacroBank {
    targets: [f32; MACRO_BANK_COUNT],
    smoothed: [f32; MACRO_BANK_COUNT],
    coeff: f32,
    routes: [MacroRoute; MACRO_BANK_MAX_ROUTES],
    route_len: usize,
}

impl MacroBank {
    pub fn new(sample_rate: f32) -> Self {
        let mut bank = Self {
            targets: [0.0; MACRO_BANK_COUNT],
            smoothed: [0.0; MACRO_BANK_COUNT],
            coeff: 1.0,
            routes: [MacroRoute::new(0, 0, 0.0); MACRO_BANK_MAX_ROUTES],
            route_len: 0,
        };
        bank.set_sample_rate(sample_rate, 10.0);
        bank
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32, smooth_ms: f32) {
        let sr = sample_rate.max(8000.0);
        let tau_s = (smooth_ms.max(0.1)) * 0.001;
        let samples = (tau_s * sr).max(1.0);
        self.coeff = 1.0 - (-1.0 / samples).exp();
    }

    pub fn set_macro(&mut self, idx: usize, value: f32) {
        if idx < MACRO_BANK_COUNT {
            self.targets[idx] = value.clamp(0.0, 1.0);
        }
    }

    pub fn set_macro_immediate(&mut self, idx: usize, value: f32) {
        if idx < MACRO_BANK_COUNT {
            let v = value.clamp(0.0, 1.0);
            self.targets[idx] = v;
            self.smoothed[idx] = v;
        }
    }

    #[inline]
    pub fn macro_value(&self, idx: usize) -> f32 {
        if idx < MACRO_BANK_COUNT {
            self.smoothed[idx]
        } else {
            0.0
        }
    }

    pub fn add_route(&mut self, macro_idx: u8, target_id: u16, amount: f32) -> bool {
        if (macro_idx as usize) >= MACRO_BANK_COUNT || self.route_len >= MACRO_BANK_MAX_ROUTES {
            return false;
        }
        self.routes[self.route_len] = MacroRoute::new(macro_idx, target_id, amount);
        self.route_len += 1;
        true
    }

    pub fn clear_routes(&mut self) {
        self.route_len = 0;
    }

    #[inline]
    pub fn route_count(&self) -> usize {
        self.route_len
    }

    pub fn clear(&mut self) {
        self.targets = [0.0; MACRO_BANK_COUNT];
        self.smoothed = [0.0; MACRO_BANK_COUNT];
    }

    /// Advance all 8 macro smoothers by one sample (zero-alloc).
    #[inline]
    pub fn tick(&mut self) {
        let c = self.coeff;
        let mut i = 0;
        while i < MACRO_BANK_COUNT {
            self.smoothed[i] += c * (self.targets[i] - self.smoothed[i]);
            i += 1;
        }
    }

    /// Sum all active macro routes targeting `target_id` (zero-alloc).
    #[inline]
    pub fn modulation_for(&self, target_id: u16) -> f32 {
        let mut sum = 0.0_f32;
        let mut i = 0;
        while i < self.route_len {
            let r = self.routes[i];
            if r.target_id == target_id {
                sum += self.smoothed[r.macro_idx as usize] * r.amount;
            }
            i += 1;
        }
        sum
    }
}

/// Sample-rate-invariant 1-pole DC blocker (`fc` in Hz, default 15 Hz).
#[derive(Debug, Clone, Copy)]
pub struct SrDcBlocker {
    r: f32,
    x1: f32,
    y1: f32,
}

impl SrDcBlocker {
    pub fn new(sample_rate: f32, fc_hz: f32) -> Self {
        let r = (-TAU * fc_hz / sample_rate.max(8000.0)).exp().clamp(0.90, 0.9999);
        Self { r, x1: 0.0, y1: 0.0 }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32, fc_hz: f32) {
        self.r = (-TAU * fc_hz / sample_rate.max(8000.0)).exp().clamp(0.90, 0.9999);
    }

    pub fn clear(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvfMode {
    Lp12,
    Lp24,
    Bp12,
    Hp12,
    Notch,
}

/// Cytomic / Zavalishin Topology-Preserving Transform (TPT) Zero-Delay-Feedback SVF.
/// Unconditionally stable under per-sample audio-rate cutoff and resonance modulation.
#[derive(Debug, Clone, Copy)]
pub struct CytomicSvf {
    ic1_a: f32,
    ic2_a: f32,
    ic1_b: f32,
    ic2_b: f32,
}

impl CytomicSvf {
    pub const fn new() -> Self {
        Self {
            ic1_a: 0.0,
            ic2_a: 0.0,
            ic1_b: 0.0,
            ic2_b: 0.0,
        }
    }

    pub fn clear(&mut self) {
        self.ic1_a = 0.0;
        self.ic2_a = 0.0;
        self.ic1_b = 0.0;
        self.ic2_b = 0.0;
    }

    #[inline]
    fn stage(v0: f32, g: f32, k: f32, ic1: &mut f32, ic2: &mut f32) -> (f32, f32, f32) {
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = v0 - *ic2;
        let v1 = a1 * *ic1 + a2 * v3;
        let v2 = *ic2 + a2 * *ic1 + a3 * v3;
        *ic1 = 2.0 * v1 - *ic1;
        *ic2 = 2.0 * v2 - *ic2;
        let hp = v0 - k * v1 - v2;
        (v2, v1, hp) // (lp, bp, hp)
    }

    #[inline]
    pub fn process(&mut self, x: f32, cutoff_hz: f32, q: f32, mode: SvfMode, sample_rate: f32) -> f32 {
        let fc = cutoff_hz.clamp(20.0, sample_rate * 0.44);
        let g = (PI * fc / sample_rate).tan();
        let k = 1.0 / q.clamp(0.5, 18.0);
        let (lp, bp, hp) = Self::stage(x, g, k, &mut self.ic1_a, &mut self.ic2_a);
        match mode {
            SvfMode::Lp12 => lp,
            SvfMode::Bp12 => bp * k,
            SvfMode::Hp12 => hp,
            SvfMode::Notch => lp + hp,
            SvfMode::Lp24 => {
                // Distribute Q cleanly across the 2 cascaded poles (stage 2 carries Butterworth damping)
                // so total resonant peak tracks `q` instead of squaring to `q^2`!
                let k2 = 1.0 / (0.7071 + 0.18 * (q.clamp(0.5, 18.0) - 0.7071).max(0.0));
                let (lp2, _, _) = Self::stage(lp, g, k2, &mut self.ic1_b, &mut self.ic2_b);
                lp2
            }
        }
    }
}

/// Band-limited PolyBLEP oscillator (Sine / Saw / Square) for sub-oscillators & test signals.
#[derive(Debug, Clone, Copy)]
pub struct PolyBlepOsc {
    phase: f32,
}

impl PolyBlepOsc {
    pub const fn new() -> Self {
        Self { phase: 0.0 }
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
    }

    #[inline]
    fn poly_blep(t: f32, dt: f32) -> f32 {
        if t < dt {
            let u = t / dt;
            u + u - u * u - 1.0
        } else if t > 1.0 - dt {
            let u = (t - 1.0) / dt;
            u * u + u + u + 1.0
        } else {
            0.0
        }
    }

    #[inline]
    pub fn next_sine(&mut self, freq_hz: f32, sample_rate: f32) -> f32 {
        let dt = (freq_hz / sample_rate).clamp(0.0, 0.48);
        let y = (self.phase * TAU).sin();
        self.phase += dt;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        y
    }

    #[inline]
    pub fn next_square(&mut self, freq_hz: f32, sample_rate: f32) -> f32 {
        let dt = (freq_hz / sample_rate).clamp(1e-6, 0.48);
        let mut y = if self.phase < 0.5 { 1.0 } else { -1.0 };
        y += Self::poly_blep(self.phase, dt);
        let p2 = (self.phase + 0.5) - (self.phase + 0.5).floor();
        y -= Self::poly_blep(p2, dt);
        self.phase += dt;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        y
    }
}

/// Sample-rate-invariant Modulated All-Pass Plate Reverb (Dattorro-style figure-8 tank).
/// Fixed power-of-two ring buffers heap-allocated once at construction (zero stack bloat,
/// 100% zero-allocation inside `process()`, supports up to 192 kHz cleanly).
const PLATE_BUF: usize = 16384; // > 85 ms even at 192 kHz
const PLATE_MASK: usize = PLATE_BUF - 1;

fn alloc_plate_buf() -> Box<[f32; PLATE_BUF]> {
    vec![0.0_f32; PLATE_BUF]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

#[derive(Clone)]
struct PlateAllpass {
    buf: Box<[f32; PLATE_BUF]>,
    idx: usize,
    delay: usize,
}

impl PlateAllpass {
    fn new(delay_samples: usize) -> Self {
        Self {
            buf: alloc_plate_buf(),
            idx: 0,
            delay: delay_samples.clamp(4, PLATE_BUF - 8),
        }
    }

    fn set_delay(&mut self, delay_samples: usize) {
        self.delay = delay_samples.clamp(4, PLATE_BUF - 8);
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn process(&mut self, x: f32, gain: f32) -> f32 {
        let r = self.idx.wrapping_sub(self.delay) & PLATE_MASK;
        let d = self.buf[r];
        let v = x + gain * d;
        self.buf[self.idx] = v;
        self.idx = (self.idx + 1) & PLATE_MASK;
        d - gain * v
    }
}

#[derive(Clone)]
struct PlateDelay {
    buf: Box<[f32; PLATE_BUF]>,
    idx: usize,
}

impl PlateDelay {
    fn new() -> Self {
        Self {
            buf: alloc_plate_buf(),
            idx: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.idx] = x;
        self.idx = (self.idx + 1) & PLATE_MASK;
    }

    #[inline]
    fn read_linear(&self, delay: f32) -> f32 {
        let d = delay.clamp(2.0, (PLATE_BUF - 4) as f32);
        let fl = d.floor();
        let i0 = self.idx.wrapping_sub(fl as usize) & PLATE_MASK;
        let i1 = self.idx.wrapping_sub(fl as usize + 1) & PLATE_MASK;
        let frac = d - fl;
        self.buf[i0] + frac * (self.buf[i1] - self.buf[i0])
    }
}

#[derive(Clone)]
pub struct PlateReverb {
    sample_rate: f32,
    in_diff: [PlateAllpass; 4],
    tank_ap_l: PlateAllpass,
    tank_ap_r: PlateAllpass,
    tank_d_l: PlateDelay,
    tank_d_r: PlateDelay,
    tank_len_l: f32,
    tank_len_r: f32,
    lp_l: f32,
    lp_r: f32,
    lfo_phase: f32,
    denormal_flip: f32,
}

impl PlateReverb {
    pub fn new(sample_rate: f32) -> Self {
        let mut p = Self {
            sample_rate: 48_000.0,
            in_diff: [
                PlateAllpass::new(142),
                PlateAllpass::new(107),
                PlateAllpass::new(379),
                PlateAllpass::new(277),
            ],
            tank_ap_l: PlateAllpass::new(672),
            tank_ap_r: PlateAllpass::new(908),
            tank_d_l: PlateDelay::new(),
            tank_d_r: PlateDelay::new(),
            tank_len_l: 4217.0,
            tank_len_r: 4453.0,
            lp_l: 0.0,
            lp_r: 0.0,
            lfo_phase: 0.0,
            denormal_flip: 1e-20,
        };
        p.set_sample_rate(sample_rate);
        p
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        let s = self.sample_rate / 48_000.0;
        self.in_diff[0].set_delay((210.0 * s) as usize);
        self.in_diff[1].set_delay((158.0 * s) as usize);
        self.in_diff[2].set_delay((561.0 * s) as usize);
        self.in_diff[3].set_delay((410.0 * s) as usize);
        self.tank_ap_l.set_delay((992.0 * s) as usize);
        self.tank_ap_r.set_delay((1341.0 * s) as usize);
        self.tank_len_l = (4217.0 * s).clamp(64.0, (PLATE_BUF - 32) as f32);
        self.tank_len_r = (4453.0 * s).clamp(64.0, (PLATE_BUF - 32) as f32);
    }

    pub fn clear(&mut self) {
        for d in &mut self.in_diff {
            d.clear();
        }
        self.tank_ap_l.clear();
        self.tank_ap_r.clear();
        self.tank_d_l.clear();
        self.tank_d_r.clear();
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    /// Process stereo input through modulated Dattorro plate tank (`size` and `damp` in `0..1`).
    #[inline]
    pub fn process(&mut self, in_l: f32, in_r: f32, size: f32, damp: f32) -> (f32, f32) {
        self.denormal_flip = -self.denormal_flip;
        let mono = 0.5 * (in_l + in_r) + self.denormal_flip;

        // 4-stage input diffuser
        let mut x = self.in_diff[0].process(mono, 0.72);
        x = self.in_diff[1].process(x, 0.72);
        x = self.in_diff[2].process(x, 0.62);
        x = self.in_diff[3].process(x, 0.62);

        // Slow tank modulation (~0.55 Hz, ±0.16 ms) dissolves metallic modes
        self.lfo_phase += 0.55 / self.sample_rate;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let mod_ms = 0.16 * (self.lfo_phase * TAU).sin();
        let mod_samps = mod_ms * 0.001 * self.sample_rate;

        let decay = 0.45 + 0.46 * size.clamp(0.0, 1.0);
        // Sample-rate-invariant HF damping cutoff (1.5 kHz .. 12 kHz)
        let damp_fc = 12_000.0 * (1500.0 / 12_000.0_f32).powf(damp.clamp(0.0, 1.0));
        let damp_a = (-TAU * damp_fc / self.sample_rate).exp().clamp(0.05, 0.98);

        let fb_l = self.tank_d_r.read_linear(self.tank_len_r - mod_samps);
        let fb_r = self.tank_d_l.read_linear(self.tank_len_l + mod_samps);

        self.lp_l = (1.0 - damp_a) * fb_l + damp_a * self.lp_l;
        self.lp_r = (1.0 - damp_a) * fb_r + damp_a * self.lp_r;

        let tl = self.tank_ap_l.process(x + decay * self.lp_l, 0.55);
        let tr = self.tank_ap_r.process(x + decay * self.lp_r, 0.55);

        self.tank_d_l.push(tl);
        self.tank_d_r.push(tr);

        let out_l = 0.55 * self.tank_d_l.read_linear(self.tank_len_l * 0.31)
            + 0.45 * self.tank_d_r.read_linear(self.tank_len_r * 0.67);
        let out_r = 0.55 * self.tank_d_r.read_linear(self.tank_len_r * 0.29)
            + 0.45 * self.tank_d_l.read_linear(self.tank_len_l * 0.71);
        (out_l, out_r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plate_reverb_is_heap_backed_and_small_on_stack() {
        assert!(
            core::mem::size_of::<PlateReverb>() < 512,
            "PlateReverb should be small on stack (boxed delay buffers), got {} bytes",
            core::mem::size_of::<PlateReverb>()
        );
        let mut rev = PlateReverb::new(48_000.0);
        let mut energy = 0.0_f32;
        for i in 0..4096 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = rev.process(x, x, 0.7, 0.3);
            assert!(l.is_finite() && r.is_finite());
            energy += l * l + r * r;
        }
        assert!(energy > 1e-3, "PlateReverb impulse response too quiet: {energy}");
    }

    #[test]
    fn adaa2_tanh_strictly_lower_5khz_aliasing_than_raw_and_adaa1() {
        let sr = 48_000.0_f64;
        let freq = 5_000.0_f64;
        let drive = 8.0_f32;
        let warmup = 64usize;
        let n = 4096usize;

        let mut adaa1 = Adaa1Tanh::new();
        let mut adaa2 = Adaa2Tanh::new();

        let mut raw_buf = vec![0.0_f32; n];
        let mut adaa1_buf = vec![0.0_f32; n];
        let mut adaa2_buf = vec![0.0_f32; n];

        for i in 0..(warmup + n) {
            let phase = core::f64::consts::TAU * freq * (i as f64) / sr;
            let x = (phase.sin() as f32) * drive;
            let y_raw = x.tanh();
            let y_a1 = adaa1.process(x);
            let y_a2 = adaa2.process(x);
            assert!(y_a2.is_finite(), "Adaa2Tanh produced non-finite output at i={i}");
            if i >= warmup {
                let idx = i - warmup;
                raw_buf[idx] = y_raw;
                adaa1_buf[idx] = y_a1;
                adaa2_buf[idx] = y_a2;
            }
        }

        // Measure non-harmonic (aliased) energy using a 4-term Blackman-Harris windowed DFT.
        // At 5 kHz / 48 kHz, true odd harmonics below Nyquist are 5 kHz (h=1) and 15 kHz (h=3);
        // all other odd harmonics (25, 35, 45, 55... kHz) fold back onto distinct bins.
        let measure_alias_power = |buf: &[f32]| -> f64 {
            let harm1_bin = (freq * n as f64 / sr).round() as usize;
            let harm3_bin = (3.0 * freq * n as f64 / sr).round() as usize;
            let mut alias_power = 0.0_f64;
            for k in 1..(n / 2) {
                if k.abs_diff(harm1_bin) <= 6 || k.abs_diff(harm3_bin) <= 6 {
                    continue;
                }
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let w_step = core::f64::consts::TAU * k as f64 / n as f64;
                for (i, &s) in buf.iter().enumerate() {
                    let xw = core::f64::consts::TAU * i as f64 / n as f64;
                    let win = 0.35875
                        - 0.48829 * xw.cos()
                        + 0.14128 * (2.0 * xw).cos()
                        - 0.01168 * (3.0 * xw).cos();
                    let x = s as f64 * win;
                    let ang = w_step * i as f64;
                    re += x * ang.cos();
                    im -= x * ang.sin();
                }
                alias_power += re * re + im * im;
            }
            alias_power
        };

        let raw_pwr = measure_alias_power(&raw_buf);
        let a1_pwr = measure_alias_power(&adaa1_buf);
        let a2_pwr = measure_alias_power(&adaa2_buf);

        let a1_vs_raw_db = 10.0 * (raw_pwr / a1_pwr.max(1e-30)).log10();
        let a2_vs_a1_db = 10.0 * (a1_pwr / a2_pwr.max(1e-30)).log10();
        let a2_vs_raw_db = 10.0 * (raw_pwr / a2_pwr.max(1e-30)).log10();

        assert!(
            a1_pwr < raw_pwr,
            "ADAA1 should have lower 5 kHz aliasing than raw tanh (raw={raw_pwr}, a1={a1_pwr}, {a1_vs_raw_db:.2} dB)"
        );
        assert!(
            a2_pwr < a1_pwr && a2_vs_a1_db > 4.0,
            "ADAA2 must achieve strictly lower 5 kHz aliasing than ADAA1 (a1={a1_pwr}, a2={a2_pwr}, gain={a2_vs_a1_db:.2} dB, vs raw={a2_vs_raw_db:.2} dB)"
        );
    }

    #[test]
    fn adaa2_tanh_overflow_safe_and_constant_exact() {
        let mut shaper = Adaa2Tanh::new();
        // Constant input converges to exact tanh(x)
        let mut y = 0.0_f32;
        for _ in 0..8 {
            y = shaper.process(0.75);
        }
        assert!((y - 0.75_f32.tanh()).abs() < 1e-5, "Constant tanh mismatch: got {y}");

        // Large inputs never overflow into NaN/Inf
        shaper.clear();
        for &x in &[0.0_f32, 1e4, -1e4, 1e6, -1e6, 0.0] {
            let out = shaper.process(x);
            assert!(out.is_finite() && out.abs() <= 1.0001, "Bad output {out} for x={x}");
        }
    }

    #[test]
    fn mseg_env_curves_loop_release_and_zero_alloc() {
        let sr = 10_000.0_f32;
        // 1) Compare linear (0.0), exponential/concave (+1.0), and logarithmic/convex (-1.0)
        // at the midpoint of a 10 ms (100-sample) ramp from 0.0 -> 1.0.
        let sample_midpoint = |curve: f32| -> f32 {
            let mut env = MsegEnv::new(sr);
            env.set_points(&[MsegPoint::new(0.01, 1.0, curve)]);
            env.trigger();
            let mut mid = 0.0_f32;
            for i in 0..100 {
                let y = env.tick();
                if i == 49 {
                    mid = y;
                }
            }
            mid
        };
        let mid_lin = sample_midpoint(0.0);
        let mid_exp = sample_midpoint(1.0);
        let mid_log = sample_midpoint(-1.0);
        assert!((mid_lin - 0.5).abs() < 0.02, "Linear midpoint expected ~0.5, got {mid_lin}");
        assert!(mid_exp < 0.25, "Exponential (+1.0) midpoint expected <0.25, got {mid_exp}");
        assert!(mid_log > 0.75, "Logarithmic (-1.0) midpoint expected >0.75, got {mid_log}");

        // 2) Looping sustain + release segment + zero heap allocations
        let mut env = MsegEnv::new(sr);
        env.set_sample_rate(sr);
        env.set_points(&[
            MsegPoint::new(0.01, 1.0, 0.0),  // 0: attack 0 -> 1.0 (100 samples)
            MsegPoint::new(0.01, 0.3, 0.5),  // 1: loop_start (down to 0.3)
            MsegPoint::new(0.01, 0.9, -0.5), // 2: loop_end (up to 0.9)
            MsegPoint::new(0.01, 0.0, 0.0),  // 3: release segment -> 0.0
        ]);
        env.set_loop(Some(1), Some(2));
        env.set_release_segment(Some(3));

        let mut min_loop = f32::MAX;
        let mut max_loop = f32::MIN;
        let mut end_val = 1.0_f32;
        crate::tests::assert_zero_allocs("mseg_env_tick", || {
            env.trigger();
            // Run 100 attack + 400 looping samples (2 full loop cycles)
            for i in 0..500 {
                let y = env.tick();
                assert!(y.is_finite());
                if i >= 120 {
                    min_loop = min_loop.min(y);
                    max_loop = max_loop.max(y);
                }
            }
            assert!(env.is_active(), "Looping MSEG must remain active while held");
            env.release();
            for _ in 0..120 {
                end_val = env.tick();
            }
        });

        assert!(
            min_loop < 0.35 && max_loop > 0.85,
            "Looping sustain should oscillate between ~0.3 and ~0.9, got [{min_loop:.3}, {max_loop:.3}]"
        );
        assert!(!env.is_active(), "MSEG should become idle after release segment completes");
        assert!(end_val.abs() < 1e-5, "MSEG should finish at 0.0 after release, got {end_val}");
    }

    #[test]
    fn macro_bank_smooth_routing_and_zero_alloc() {
        let mut bank = MacroBank::new(48_000.0);
        bank.set_sample_rate(48_000.0, 5.0);

        // Route macro 0 (+0.8) and macro 1 (-0.3) to target 10; macro 2 (+1.0) to target 20
        assert!(bank.add_route(0, 10, 0.8));
        assert!(bank.add_route(1, 10, -0.3));
        assert!(bank.add_route(2, 20, 1.0));
        assert_eq!(bank.route_count(), 3);

        // Verify capacity cap (32 routes max) and invalid macro index rejection
        assert!(!bank.add_route(8, 99, 1.0));
        for i in 3..MACRO_BANK_MAX_ROUTES {
            assert!(bank.add_route((i % 8) as u8, 100 + i as u16, 0.1));
        }
        assert_eq!(bank.route_count(), MACRO_BANK_MAX_ROUTES);
        assert!(!bank.add_route(0, 999, 0.5));

        bank.set_macro(0, 1.0);
        bank.set_macro(1, 1.0);
        bank.set_macro(2, 0.5);

        let mut prev_t10 = 0.0_f32;
        let mut max_step = 0.0_f32;
        let mut final_t10 = 0.0_f32;
        let mut final_t20 = 0.0_f32;

        crate::tests::assert_zero_allocs("macro_bank_tick", || {
            for _ in 0..2400 {
                bank.tick();
                let cur_t10 = bank.modulation_for(10);
                max_step = max_step.max((cur_t10 - prev_t10).abs());
                prev_t10 = cur_t10;
            }
            final_t10 = bank.modulation_for(10);
            final_t20 = bank.modulation_for(20);
        });

        assert!(max_step < 0.01, "Macro smoothing should be click-free (max_step={max_step})");
        assert!(
            (final_t10 - 0.5).abs() < 1e-3,
            "Target 10 expected 1.0*0.8 + 1.0*(-0.3) = 0.5, got {final_t10}"
        );
        assert!(
            (final_t20 - 0.5).abs() < 1e-3,
            "Target 20 expected 0.5*1.0 = 0.5, got {final_t20}"
        );
    }
}
