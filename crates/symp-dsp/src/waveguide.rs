//! Fractional-delay waveguides, string-loss filters, and stiffness dispersion all-passes.
//!
//! Fixed power-of-two capacity (`MAX_DELAY = 2048` supports down to ~24 Hz at 48 kHz)
//! with zero heap allocation on the audio thread.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

pub const MAX_DELAY: usize = 2048;
const DELAY_MASK: usize = MAX_DELAY - 1;

/// Power-of-two circular delay line with 4-point cubic Lagrange fractional interpolation.
/// Click-free under continuous vibrato, portamento, and bow-position modulation.
#[derive(Clone)]
pub struct FracDelayLine {
    buf: [f32; MAX_DELAY],
    write_idx: usize,
}

impl FracDelayLine {
    pub fn new() -> Self {
        Self {
            buf: [0.0; MAX_DELAY],
            write_idx: 0,
        }
    }

    pub fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }

    #[inline]
    pub fn push(&mut self, x: f32) {
        self.buf[self.write_idx] = x;
        self.write_idx = (self.write_idx + 1) & DELAY_MASK;
    }

    /// Read at fractional delay `delay_samples >= 1.5` using 4-point cubic Lagrange interpolation.
    #[inline]
    pub fn read(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.5, (MAX_DELAY - 4) as f32);
        let d_floor = d.floor();
        let int_d = d_floor as usize;
        // Center interpolation around frac in [0, 1) between samples (int_d) and (int_d + 1)
        let frac = d - d_floor;

        // Latest written sample is at (write_idx - 1)
        let base = self.write_idx.wrapping_sub(int_d);
        let xm1 = self.buf[base.wrapping_add(1) & DELAY_MASK]; // delay = int_d - 1
        let x0 = self.buf[base & DELAY_MASK];                  // delay = int_d
        let x1 = self.buf[base.wrapping_sub(1) & DELAY_MASK];  // delay = int_d + 1
        let x2 = self.buf[base.wrapping_sub(2) & DELAY_MASK];  // delay = int_d + 2

        // Cubic Lagrange weights for t = frac in [0, 1] over points {-1, 0, 1, 2}
        let c0 = x0;
        let c1 = x1 - (1.0 / 3.0) * xm1 - 0.5 * x0 - (1.0 / 6.0) * x2;
        let c2 = 0.5 * (xm1 + x1) - x0;
        let c3 = (1.0 / 6.0) * (x2 - xm1) + 0.5 * (x0 - x1);

        ((c3 * frac + c2) * frac + c1) * frac + c0
    }

    /// Sample the delay line linearly across `[0, active_len)` for real-time string visualization.
    pub fn snapshot_into(&self, active_len: f32, out: &mut [f32]) {
        let n = out.len().max(1);
        let span = active_len.clamp(2.0, (MAX_DELAY - 4) as f32);
        for (i, slot) in out.iter_mut().enumerate() {
            let d = 1.5 + (i as f32 / n as f32) * (span - 1.5);
            *slot = self.read(d);
        }
    }
}

/// Passive 1-pole low-pass string reflection / damping filter (`|H(z)| <= gain <= 1`).
#[derive(Debug, Clone, Copy)]
pub struct LossFilter {
    z1: f32,
}

impl LossFilter {
    pub const fn new() -> Self {
        Self { z1: 0.0 }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.z1 = 0.0;
    }

    /// `brightness` in `[0.0, 0.99]`: higher = brighter (less HF loss).
    /// `gain` in `[0.0, 0.9999]`: DC reflection gain.
    #[inline]
    pub fn process(&mut self, x: f32, brightness: f32, gain: f32) -> f32 {
        // One-pole LP: y[n] = (1 - a)*x[n] + a*y[n-1], where a = 1 - brightness
        let a = (1.0 - brightness).clamp(0.02, 0.92);
        let y = (1.0 - a) * x + a * self.z1;
        self.z1 = y;
        y * gain
    }

    /// Approximate phase delay in samples at low frequencies for pitch compensation.
    #[inline]
    pub fn phase_delay_samples(brightness: f32) -> f32 {
        let a = (1.0 - brightness).clamp(0.02, 0.92);
        a / (1.0 - a).max(0.08)
    }
}

/// First-order all-pass filter for string stiffness dispersion (`|H(e^{jw})| = 1`).
#[derive(Debug, Clone, Copy)]
pub struct Allpass1 {
    x1: f32,
    y1: f32,
}

impl Allpass1 {
    pub const fn new() -> Self {
        Self { x1: 0.0, y1: 0.0 }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    /// `coeff` in `[-0.85, 0.85]`. Positive values introduce slight inharmonic dispersion.
    #[inline]
    pub fn process(&mut self, x: f32, coeff: f32) -> f32 {
        let a = coeff.clamp(-0.85, 0.85);
        let y = a * (x - self.y1) + self.x1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    /// Low-frequency phase delay in samples for pitch compensation.
    #[inline]
    pub fn phase_delay_samples(coeff: f32) -> f32 {
        let a = coeff.clamp(-0.85, 0.85);
        (1.0 - a) / (1.0 + a)
    }
}

/// Simple 1-pole DC blocker (`R = 0.996`).
#[derive(Debug, Clone, Copy)]
pub struct DcBlocker {
    x1: f32,
    y1: f32,
}

impl DcBlocker {
    pub const fn new() -> Self {
        Self { x1: 0.0, y1: 0.0 }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = x - self.x1 + 0.996 * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}
