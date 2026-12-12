//! Integrated 8-channel Modulated Householder Feedback Delay Network (FDN) Acoustic Space.
//!
//! Pre-allocated fixed buffers, zero heap allocations, mutually prime delay lengths with
//! per-sample LFO delay modulation (block-size invariant across 32..4096-sample buffers)
//! and sample-rate-invariant frequency-dependent RT60 absorption (highs decay faster than mids).

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;

const FDN_CHANNELS: usize = 8;
/// 8192 samples covers all 8 prime delay lines + modulation cleanly up to 96 kHz+
/// with zero heap allocations.
const MAX_FDN_DELAY: usize = 8192;
const FDN_MASK: usize = MAX_FDN_DELAY - 1;

// Mutually prime base delay times in seconds (~18.0 ms to ~55.4 ms, matching
// [863, 1031, 1229, 1453, 1699, 1973, 2287, 2657] samples at 48 kHz).
const BASE_DELAYS_48K: [usize; FDN_CHANNELS] = [863, 1031, 1229, 1453, 1699, 1973, 2287, 2657];

// Incommensurate slow LFO rates (Hz) per channel for metallic-free, chorused room tail.
const LFO_RATES_HZ: [f32; FDN_CHANNELS] = [0.21, 0.277, 0.344, 0.411, 0.478, 0.545, 0.612, 0.679];
// Initial phases (radians) spread across the unit circle for immediate stereo decorrelation.
const LFO_INIT_PHASES: [f32; FDN_CHANNELS] = [0.0, 0.79, 1.58, 2.37, 3.16, 3.95, 4.74, 5.53];

/// Default mid-band RT60 (~1.25 s, natural wooden chamber / studio room).
const DEFAULT_RT60_MID_S: f32 = 1.25;
/// Default HF damping corner frequency (Hz) so highs decay naturally faster than mids.
const DEFAULT_DAMP_HZ: f32 = 4600.0;
/// Subtle delay modulation depth in seconds (~3.2 samples at 48 kHz, ~6.4 at 96 kHz).
const MOD_DEPTH_S: f32 = 0.000_066;

#[derive(Clone)]
pub struct FdnSpace {
    sample_rate: f32,
    bufs: [[f32; MAX_FDN_DELAY]; FDN_CHANNELS],
    write_idx: [usize; FDN_CHANNELS],
    base_delays: [f32; FDN_CHANNELS],
    fb_gains: [f32; FDN_CHANNELS],
    lp: [f32; FDN_CHANNELS],
    lp_coeff: [f32; FDN_CHANNELS],
    lfo_phase: [f32; FDN_CHANNELS],
    lfo_inc: [f32; FDN_CHANNELS],
    mod_depth_samples: f32,
}

impl FdnSpace {
    pub fn new(sample_rate: f32) -> Self {
        let mut space = Self {
            sample_rate: 48_000.0,
            bufs: [[0.0; MAX_FDN_DELAY]; FDN_CHANNELS],
            write_idx: [0; FDN_CHANNELS],
            base_delays: [1000.0; FDN_CHANNELS],
            fb_gains: [0.78; FDN_CHANNELS],
            lp: [0.0; FDN_CHANNELS],
            lp_coeff: [0.5; FDN_CHANNELS],
            lfo_phase: LFO_INIT_PHASES,
            lfo_inc: [0.0; FDN_CHANNELS],
            mod_depth_samples: 3.0,
        };
        space.set_sample_rate(sample_rate);
        space
    }

    /// Reconfigure delay lengths, RT60 feedback gains, HF damping, and LFO increments
    /// for a new sample rate with zero heap allocations.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8_000.0);
        self.sample_rate = sr;
        let ratio = sr / 48_000.0;
        self.mod_depth_samples = (MOD_DEPTH_S * sr).clamp(0.5, 16.0);
        let max_safe = (MAX_FDN_DELAY as f32) - self.mod_depth_samples - 8.0;

        for ch in 0..FDN_CHANNELS {
            let d = (BASE_DELAYS_48K[ch] as f32 * ratio).clamp(32.0, max_safe);
            self.base_delays[ch] = d;
            let delay_s = d / sr;
            // Exact RT60 feedback gain per delay line: -60 dB = e^(-6.907755)
            self.fb_gains[ch] = (-6.907_755 * delay_s / DEFAULT_RT60_MID_S)
                .exp()
                .clamp(0.20, 0.96);

            // Natural frequency-dependent air & wall absorption: longer paths absorb
            // slightly more high frequencies, and cutoff is strictly sample-rate invariant.
            let ch_damp_hz = (DEFAULT_DAMP_HZ * (1.08 - 0.025 * ch as f32)).clamp(1200.0, sr * 0.42);
            self.lp_coeff[ch] = (1.0 - (-TAU * ch_damp_hz / sr).exp()).clamp(0.02, 0.99);

            // Per-sample LFO phase increment (strictly buffer-size invariant)
            self.lfo_inc[ch] = TAU * LFO_RATES_HZ[ch] / sr;
        }
    }

    pub fn clear(&mut self) {
        for ch in 0..FDN_CHANNELS {
            self.bufs[ch].fill(0.0);
            self.write_idx[ch] = 0;
            self.lp[ch] = 0.0;
            self.lfo_phase[ch] = LFO_INIT_PHASES[ch];
        }
    }

    /// Process one mono instrument sample into stereo room output `(wet_l, wet_r)`.
    /// All delay modulators advance strictly per-sample, guaranteeing bit-identical output
    /// across any audio buffer size (32 to 4096+ samples).
    #[inline]
    pub fn process(&mut self, mono_in: f32) -> (f32, f32) {
        let mut rd = [0.0_f32; FDN_CHANNELS];
        let mut sum = 0.0_f32;

        for ch in 0..FDN_CHANNELS {
            // Advance per-sample delay modulator
            let mut ph = self.lfo_phase[ch] + self.lfo_inc[ch];
            if ph >= TAU {
                ph -= TAU;
            }
            self.lfo_phase[ch] = ph;

            let d = self.base_delays[ch] + self.mod_depth_samples * ph.sin();
            let fl = d.floor();
            let d_int = fl as usize;
            let frac = d - fl;

            let w = self.write_idx[ch];
            let i0 = w.wrapping_sub(d_int) & FDN_MASK;
            let i1 = w.wrapping_sub(d_int + 1) & FDN_MASK;
            let s0 = self.bufs[ch][i0];
            let s1 = self.bufs[ch][i1];
            let raw = s0 + frac * (s1 - s0);

            // Sample-rate-invariant 1-pole HF absorption (highs decay faster than mids)
            let lpf = self.lp[ch] + self.lp_coeff[ch] * (raw - self.lp[ch]);
            self.lp[ch] = lpf;
            rd[ch] = lpf;
            sum += lpf;
        }

        // Householder orthogonal mixing matrix: H = I - (2/N) * 1*1^T
        let householder_term = sum * (2.0 / FDN_CHANNELS as f32);
        let in_scaled = mono_in * 0.25;

        for ch in 0..FDN_CHANNELS {
            let mixed = (rd[ch] - householder_term) * self.fb_gains[ch];
            let sign = if ch & 1 == 0 { 1.0 } else { -1.0 };
            let w = self.write_idx[ch];
            self.bufs[ch][w] = mixed + in_scaled * sign;
            self.write_idx[ch] = (w + 1) & FDN_MASK;
        }

        let wet_l = (rd[0] - rd[2] + rd[4] - rd[6]) * 0.35;
        let wet_r = (rd[1] - rd[3] + rd[5] - rd[7]) * 0.35;
        (wet_l, wet_r)
    }
}

/// Smooth soft-clip safety limiter preventing any output > ±1.0.
#[inline]
pub fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax < 0.85 {
        x
    } else {
        x.signum() * (0.85 + 0.15 * ((ax - 0.85) / 0.15).tanh())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdn_space_is_bit_identical_across_32_and_4096_sample_blocks() {
        let total = 8192usize;
        let mut input = vec![0.0_f32; total];
        input[0] = 1.0;
        input[37] = -0.6;
        input[512] = 0.8;

        let render = |block_size: usize| -> (Vec<f32>, Vec<f32>) {
            let mut fdn = FdnSpace::new(48_000.0);
            let mut ol = vec![0.0_f32; total];
            let mut or = vec![0.0_f32; total];
            let mut pos = 0;
            while pos < total {
                let end = (pos + block_size).min(total);
                for i in pos..end {
                    let (l, r) = fdn.process(input[i]);
                    ol[i] = l;
                    or[i] = r;
                }
                pos = end;
            }
            (ol, or)
        };

        let (l32, r32) = render(32);
        let (l4096, r4096) = render(4096);
        assert_eq!(l32, l4096, "FdnSpace left channel diverged between 32 and 4096 blocks");
        assert_eq!(r32, r4096, "FdnSpace right channel diverged between 32 and 4096 blocks");
    }

    #[test]
    fn fdn_space_highs_decay_faster_than_mids_and_is_sr_invariant() {
        let measure_tail_energy = |sr: f32, freq_hz: f32| -> (f32, f32) {
            let mut fdn = FdnSpace::new(sr);
            let n_burst = (0.04 * sr) as usize;
            let n_early = (0.15 * sr) as usize;
            let n_late = (0.65 * sr) as usize;
            let mut early_e = 0.0_f32;
            let mut late_e = 0.0_f32;

            for i in 0..n_late {
                let x = if i < n_burst {
                    (TAU * freq_hz * (i as f32) / sr).sin()
                } else {
                    0.0
                };
                let (l, r) = fdn.process(x);
                assert!(l.is_finite() && r.is_finite());
                let e = l * l + r * r;
                if i >= n_burst && i < n_early {
                    early_e += e;
                } else if i >= (0.45 * sr) as usize {
                    late_e += e;
                }
            }
            (early_e / (n_early - n_burst) as f32, late_e / (n_late - (0.45 * sr) as usize) as f32)
        };

        // High frequency (8 kHz) must decay faster than mid frequency (500 Hz)
        let (mid_early_48, mid_late_48) = measure_tail_energy(48_000.0, 500.0);
        let (hi_early_48, hi_late_48) = measure_tail_energy(48_000.0, 8_000.0);
        let mid_ratio_48 = mid_late_48 / mid_early_48.max(1e-12);
        let hi_ratio_48 = hi_late_48 / hi_early_48.max(1e-12);
        assert!(
            hi_ratio_48 < mid_ratio_48 * 0.5,
            "Expected 8 kHz tail ratio ({hi_ratio_48}) to decay faster than 500 Hz ({mid_ratio_48})"
        );

        // 96 kHz mid-band decay ratio should match 48 kHz closely
        let (mid_early_96, mid_late_96) = measure_tail_energy(96_000.0, 500.0);
        let mid_ratio_96 = mid_late_96 / mid_early_96.max(1e-12);
        let rel_diff = (mid_ratio_96 - mid_ratio_48).abs() / mid_ratio_48.max(1e-12);
        assert!(
            rel_diff < 0.25,
            "Expected 48k/96k RT60 decay ratios to match: 48k={mid_ratio_48}, 96k={mid_ratio_96}"
        );
    }
}
