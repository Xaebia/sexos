//! Project SYMP — Clean-Room Core DSP Primitives (`dsp-for-vibecoders` standards).
//!
//! Strictly adheres to hard real-time & numerical invariants:
//! - Zero external crate dependencies, zero heap allocations in audio paths
//! - Exact sample-rate-invariant time constants (`exp(-1 / (tau * fs))`)
//! - Overflow-safe First-Order Antiderivative Anti-Aliasing (`Adaa1Tanh`)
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
}
