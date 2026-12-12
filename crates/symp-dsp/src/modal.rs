//! 64-mode Structure-of-Arrays (SoA) SIMD Violin Body Resonator (v0.2 Voiced Spruce/Maple).
//!
//! Features:
//! - Warm A0 (277 Hz), CBR (405 Hz), B1- (462 Hz), B1+ (536 Hz) signature chest modes
//! - Silky broader-Q upper wood continuum (eliminating metallic comb-filter ringing)
//! - 2-tap early back-plate wood coupling + natural high-frequency wood radiation roll-off

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

pub const NUM_MODES: usize = 64;
pub const NUM_LANES: usize = NUM_MODES / 4; // 16 groups of 4

/// Voiced Stradivari-like violin bridge-admittance modal parameters: `(freq_hz, q, gain)`.
/// Lower modes carry higher Q for authentic wooden chest resonance; upper modes carry
/// broader Q (7..14) so the bridge hill & upper plate blend into a natural acoustic sheen.
const VIOLIN_BASE_MODES: [(f32, f32, f32); NUM_MODES] = [
    // Signature Air & Main Wood Modes (A0, CBR, B1-, B1+) — warm, full-bodied foundation
    (276.0, 20.0, 1.35),  (404.0, 16.0, -0.55), (464.0, 22.0, 1.25),  (538.0, 19.0, 1.40),
    (610.0, 15.0, -0.45), (690.0, 16.0, 0.72),  (748.0, 14.0, -0.42), (822.0, 16.0, 0.80),
    // Mid-Corpus Transition (850 Hz - 1.8 kHz) — nasal warmth & vocal formant
    (900.0, 14.0, 0.62),  (972.0, 13.0, -0.48), (1052.0, 15.0, 0.68), (1130.0, 12.0, 0.50),
    (1208.0, 13.0, -0.38),(1290.0, 14.0, 0.64), (1375.0, 12.0, -0.40),(1465.0, 13.0, 0.56),
    (1555.0, 12.0, 0.48), (1645.0, 12.0, -0.36),(1735.0, 11.0, 0.50), (1825.0, 11.0, 0.44),
    // Sculpted Bridge Hill (1.9 kHz - 3.1 kHz) — silky projection without harsh buzz
    (1940.0, 10.0, 0.58), (2050.0, 9.5,  0.64), (2165.0, 10.0, -0.48),(2280.0, 9.0,  0.70),
    (2395.0, 9.0,  0.74), (2515.0, 8.5,  -0.52),(2635.0, 9.0,  0.72), (2760.0, 8.5,  0.62),
    (2885.0, 9.0,  -0.44),(3015.0, 8.5,  0.52), (3150.0, 9.0,  0.42), (3295.0, 9.0,  -0.32),
    // Upper Spruce Plate Radiation (3.4 kHz - 5.8 kHz) — gentle silky roll-off
    (3460.0, 8.5,  0.32), (3630.0, 8.5,  -0.26),(3810.0, 9.0,  0.28), (4000.0, 8.5,  0.24),
    (4200.0, 9.0,  -0.20),(4410.0, 8.5,  0.22), (4630.0, 9.0,  0.18), (4850.0, 9.0,  -0.16),
    (5090.0, 8.5,  0.15), (5330.0, 8.5,  0.13), (5580.0, 9.0,  -0.12),(5840.0, 8.5,  0.11),
    // Air Sheen (6.0 kHz - 9.2 kHz) — subtle rosin sparkle
    (6110.0, 8.0,  0.09), (6380.0, 8.0,  -0.08),(6670.0, 8.0,  0.08), (6960.0, 8.0,  0.07),
    (7250.0, 8.5,  -0.06),(7550.0, 8.5,  0.06), (7860.0, 8.5,  0.05), (8180.0, 8.5,  -0.05),
    (8500.0, 9.0,  0.04), (8830.0, 9.0,  0.04), (9170.0, 9.0,  -0.03),(9500.0, 9.0,  0.03),
    // Warm Sub-Corpus & Rib Modes (fills out G3/D4 richness)
    (196.0, 14.0, 0.42),  (234.0, 15.0, -0.26), (336.0, 16.0, 0.52),  (578.0, 16.0, 0.45),
    (1415.0, 14.0, 0.30), (2455.0, 10.0, 0.34), (3115.0, 10.0, -0.20),(4510.0, 9.0,  0.12),
];

/// 64-mode parallel 2-pole resonant modal bank in Structure-of-Arrays layout + wood radiation.
#[derive(Clone)]
pub struct ModalBody {
    sample_rate: f32,
    current_scale: f32,
    b0: [[f32; 4]; NUM_LANES],
    c1: [[f32; 4]; NUM_LANES],
    c2: [[f32; 4]; NUM_LANES],
    y1: [[f32; 4]; NUM_LANES],
    y2: [[f32; 4]; NUM_LANES],
    x1: f32,
    x2: f32,
    // Short back-plate wood coupling line (128 samples covers 1.125 ms cleanly up to 96 kHz+)
    plate_buf: [f32; 128],
    plate_idx: usize,
    tap1_samples: usize,
    tap2_samples: usize,
    // Sample-rate-invariant wood radiation low-pass & warm chest emphasis
    rad_lp: f32,
    chest_lp: f32,
    rad_coeff: f32,
    chest_coeff: f32,
}

impl ModalBody {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let mut body = Self {
            sample_rate: sr,
            current_scale: -1.0,
            b0: [[0.0; 4]; NUM_LANES],
            c1: [[0.0; 4]; NUM_LANES],
            c2: [[0.0; 4]; NUM_LANES],
            y1: [[0.0; 4]; NUM_LANES],
            y2: [[0.0; 4]; NUM_LANES],
            x1: 0.0,
            x2: 0.0,
            plate_buf: [0.0; 128],
            plate_idx: 0,
            tap1_samples: 21,
            tap2_samples: 54,
            rad_lp: 0.0,
            chest_lp: 0.0,
            rad_coeff: 0.52,
            chest_coeff: 0.058,
        };
        body.update_sr_coeffs();
        body.set_body_size(0.5);
        body
    }

    fn update_sr_coeffs(&mut self) {
        let sr = self.sample_rate;
        self.tap1_samples = ((0.000_437_5 * sr).round() as usize).clamp(1, 125);
        self.tap2_samples = ((0.001_125 * sr).round() as usize).clamp(2, 126);
        self.chest_coeff = (1.0 - (-TAU * 450.0 / sr).exp()).clamp(0.005, 0.95);
        self.rad_coeff = (1.0 - (-TAU * 5600.0 / sr).exp()).clamp(0.05, 0.98);
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8_000.0);
        self.update_sr_coeffs();
        let prev_scale = self.current_scale;
        self.current_scale = -1.0;
        if prev_scale > 0.0 {
            let size_norm = ((1.28 - prev_scale) / 0.76).clamp(0.0, 1.0);
            self.set_body_size(size_norm);
        } else {
            self.set_body_size(0.5);
        }
    }

    pub fn clear(&mut self) {
        self.y1 = [[0.0; 4]; NUM_LANES];
        self.y2 = [[0.0; 4]; NUM_LANES];
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.plate_buf.fill(0.0);
        self.plate_idx = 0;
        self.rad_lp = 0.0;
        self.chest_lp = 0.0;
    }

    /// `size_norm` in `[0.0, 1.0]`:
    /// `0.5` = standard Violin (scale 1.0), `0.0` = small/bright (1.28x), `1.0` = Viola/Cello (0.52x).
    pub fn set_body_size(&mut self, size_norm: f32) {
        let freq_scale = 1.28 - 0.76 * size_norm.clamp(0.0, 1.0);
        if (freq_scale - self.current_scale).abs() < 1e-3 {
            return;
        }
        self.current_scale = freq_scale;
        let nyquist_limit = self.sample_rate * 0.44;

        for lane in 0..NUM_LANES {
            for k in 0..4 {
                let idx = lane * 4 + k;
                let (base_f, q, gain) = VIOLIN_BASE_MODES[idx];
                let f = (base_f * freq_scale).clamp(40.0, nyquist_limit);
                let w0 = 2.0 * PI * f / self.sample_rate;
                let bw = f / q.max(3.0);
                let r = (-PI * bw / self.sample_rate).exp().clamp(0.45, 0.9990);

                self.b0[lane][k] = (1.0 - r) * gain * 0.13;
                self.c1[lane][k] = 2.0 * r * w0.cos();
                self.c2[lane][k] = -(r * r);
            }
        }
    }

    /// Process one sample through all 64 body modes + early back-plate coupling + wood radiation.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let dx = x - self.x2;
        self.x2 = self.x1;
        self.x1 = x;

        let mut acc = [0.0_f32; 4];
        for lane in 0..NUM_LANES {
            let b0 = self.b0[lane];
            let c1 = self.c1[lane];
            let c2 = self.c2[lane];
            let y1 = self.y1[lane];
            let y2 = self.y2[lane];

            let mut y = [0.0_f32; 4];
            for k in 0..4 {
                y[k] = b0[k] * dx + c1[k] * y1[k] + c2[k] * y2[k];
                acc[k] += y[k];
            }
            self.y2[lane] = y1;
            self.y1[lane] = y;
        }

        let modal_sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);

        // 2-tap early wood back-plate coupling (0.44 ms & 1.125 ms, sample-rate invariant)
        let tap1 = self.plate_buf[self.plate_idx.wrapping_sub(self.tap1_samples) & 127];
        let tap2 = self.plate_buf[self.plate_idx.wrapping_sub(self.tap2_samples) & 127];
        self.plate_buf[self.plate_idx] = modal_sum;
        self.plate_idx = (self.plate_idx + 1) & 127;

        let coupled = modal_sum + 0.24 * tap1 - 0.14 * tap2;

        // Warm wooden chest shelf (~450 Hz) + natural HF wood radiation roll-off (~5.6 kHz)
        self.chest_lp += self.chest_coeff * (coupled - self.chest_lp);
        let warmed = coupled + 0.32 * self.chest_lp;
        self.rad_lp += self.rad_coeff * (warmed - self.rad_lp);
        self.rad_lp
    }
}
