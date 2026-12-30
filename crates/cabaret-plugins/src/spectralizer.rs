//! Pure-Rust ports of **spectralizer** and **waveform** audio visualizers for Cabaret.
//!
//! Includes a pure-Rust radix-2 Hann-windowed FFT analyzer with logarithmic frequency binning
//! and gravity peak-cap physics, rendering [`BarSpectrumConfig`] (with stereo mirror),
//! [`CircularSpectrumConfig`], and a Stereo Phase Goniometer / Lissajous Scope directly to
//! [`cabaret_core::compositor::FrameBuffer`].

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::{FRAC_1_SQRT_2, PI};

use cabaret_core::compositor::{CompositorError, FrameBuffer, LinearRgba};

use crate::util::{
    clamp01, cosf, deg_to_rad, draw_line, fill_circle, fill_rect_i64, fill_rounded_rect, floorf,
    lerp, log10f, powf, sinf, sqrtf,
};

/// Pure-Rust in-place radix-2/radix-4 Cooley-Tukey FFT (`no_std`).
pub fn fft_radix2(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len().min(im.len());
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    let re = &mut re[..n];
    let im = &mut im[..n];

    if n == 2 {
        let tr = re[1];
        let ti = im[1];
        re[1] = re[0] - tr;
        im[1] = im[0] - ti;
        re[0] += tr;
        im[0] += ti;
        if inverse {
            re[0] *= 0.5;
            im[0] *= 0.5;
            re[1] *= 0.5;
            im[1] *= 0.5;
        }
        return;
    }

    // Branchless bit-reversal permutation.
    let shift = usize::BITS - n.trailing_zeros();
    for i in 1..n {
        let j = i.reverse_bits() >> shift;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Fused stages len = 2 and len = 4 (zero trig, single pass).
    for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let a0r = rc[0];
        let a0i = ic[0];
        let a1r = rc[1];
        let a1i = ic[1];
        let a2r = rc[2];
        let a2i = ic[2];
        let a3r = rc[3];
        let a3i = ic[3];

        let t0r = a0r + a1r;
        let t0i = a0i + a1i;
        let t1r = a0r - a1r;
        let t1i = a0i - a1i;
        let t2r = a2r + a3r;
        let t2i = a2i + a3i;
        let t3r = a2r - a3r;
        let t3i = a2i - a3i;

        rc[0] = t0r + t2r;
        ic[0] = t0i + t2i;
        rc[2] = t0r - t2r;
        ic[2] = t0i - t2i;
        if inverse {
            rc[1] = t1r - t3i;
            ic[1] = t1i + t3r;
            rc[3] = t1r + t3i;
            ic[3] = t1i - t3r;
        } else {
            rc[1] = t1r + t3i;
            ic[1] = t1i - t3r;
            rc[3] = t1r - t3i;
            ic[3] = t1i + t3r;
        }
    }

    // Radix-4 stages for len = 16, 64, 256, ... with k-outer f64 twiddle recurrence.
    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    let mut len = 16_usize;
    while len <= n {
        let q = len >> 2;
        let half = len >> 1;
        let q3 = q + half;
        let ang = sign * 2.0_f64 * core::f64::consts::PI / len as f64;
        let wstep_r = libm::cos(ang);
        let wstep_i = libm::sin(ang);
        let mut wr64 = 1.0_f64;
        let mut wi64 = 0.0_f64;

        for k in 0..q {
            let w1r = wr64 as f32;
            let w1i = wi64 as f32;
            let w2r64 = wr64 * wr64 - wi64 * wi64;
            let w2i64 = 2.0_f64 * wr64 * wi64;
            let w2r = w2r64 as f32;
            let w2i = w2i64 as f32;
            let w3r = (w2r64 * wr64 - w2i64 * wi64) as f32;
            let w3i = (w2r64 * wi64 + w2i64 * wr64) as f32;

            let mut start = k;
            if inverse {
                while start < n {
                    let i1 = start + q;
                    let i2 = start + half;
                    let i3 = start + q3;

                    let ar = re[start];
                    let ai = im[start];
                    let x1r = re[i1];
                    let x1i = im[i1];
                    let x2r = re[i2];
                    let x2i = im[i2];
                    let x3r = re[i3];
                    let x3i = im[i3];

                    let cr = x1r * w2r - x1i * w2i;
                    let ci = x1r * w2i + x1i * w2r;
                    let br = x2r * w1r - x2i * w1i;
                    let bi = x2r * w1i + x2i * w1r;
                    let dr = x3r * w3r - x3i * w3i;
                    let di = x3r * w3i + x3i * w3r;

                    let t0r = ar + cr;
                    let t0i = ai + ci;
                    let t1r = ar - cr;
                    let t1i = ai - ci;
                    let t2r = br + dr;
                    let t2i = bi + di;
                    let t3r = br - dr;
                    let t3i = bi - di;

                    re[start] = t0r + t2r;
                    im[start] = t0i + t2i;
                    re[i2] = t0r - t2r;
                    im[i2] = t0i - t2i;
                    re[i1] = t1r - t3i;
                    im[i1] = t1i + t3r;
                    re[i3] = t1r + t3i;
                    im[i3] = t1i - t3r;

                    start += len;
                }
            } else {
                while start < n {
                    let i1 = start + q;
                    let i2 = start + half;
                    let i3 = start + q3;

                    let ar = re[start];
                    let ai = im[start];
                    let x1r = re[i1];
                    let x1i = im[i1];
                    let x2r = re[i2];
                    let x2i = im[i2];
                    let x3r = re[i3];
                    let x3i = im[i3];

                    let cr = x1r * w2r - x1i * w2i;
                    let ci = x1r * w2i + x1i * w2r;
                    let br = x2r * w1r - x2i * w1i;
                    let bi = x2r * w1i + x2i * w1r;
                    let dr = x3r * w3r - x3i * w3i;
                    let di = x3r * w3i + x3i * w3r;

                    let t0r = ar + cr;
                    let t0i = ai + ci;
                    let t1r = ar - cr;
                    let t1i = ai - ci;
                    let t2r = br + dr;
                    let t2i = bi + di;
                    let t3r = br - dr;
                    let t3i = bi - di;

                    re[start] = t0r + t2r;
                    im[start] = t0i + t2i;
                    re[i2] = t0r - t2r;
                    im[i2] = t0i - t2i;
                    re[i1] = t1r + t3i;
                    im[i1] = t1i - t3r;
                    re[i3] = t1r - t3i;
                    im[i3] = t1i + t3r;

                    start += len;
                }
            }

            let next_wr = wr64 * wstep_r - wi64 * wstep_i;
            wi64 = wr64 * wstep_i + wi64 * wstep_r;
            wr64 = next_wr;
        }
        len <<= 2;
    }

    // Optional final radix-2 stage when log2(n) is odd (e.g. 8, 32, 128, 512, 2048).
    if (len >> 2) < n {
        let half = n >> 1;
        let ang = sign * 2.0_f64 * core::f64::consts::PI / n as f64;
        let wstep_r = libm::cos(ang);
        let wstep_i = libm::sin(ang);
        let mut wr64 = 1.0_f64;
        let mut wi64 = 0.0_f64;

        let (re0, re1) = re.split_at_mut(half);
        let (im0, im1) = im.split_at_mut(half);
        for k in 0..half {
            let wr = wr64 as f32;
            let wi = wi64 as f32;
            let o_re = re1[k];
            let o_im = im1[k];
            let tr = o_re * wr - o_im * wi;
            let ti = o_re * wi + o_im * wr;
            let e_re = re0[k];
            let e_im = im0[k];
            re1[k] = e_re - tr;
            im1[k] = e_im - ti;
            re0[k] = e_re + tr;
            im0[k] = e_im + ti;

            let next_wr = wr64 * wstep_r - wi64 * wstep_i;
            wi64 = wr64 * wstep_i + wi64 * wstep_r;
            wr64 = next_wr;
        }
    }

    if inverse {
        let inv_n = 1.0 / n as f32;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Forward in-place radix-4 (plus optional final radix-2) FFT operating on already
/// bit-reversed buffers with precomputed contiguous twiddles.
fn fft_radix2_planned_forward(
    re: &mut [f32],
    im: &mut [f32],
    r4_tw: &[[f32; 6]],
    final_tw_re: &[f32],
    final_tw_im: &[f32],
) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n >= 4 && n.is_power_of_two());

    // Fused stages len = 2 and len = 4 (zero trig, single pass).
    for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let a0r = rc[0];
        let a0i = ic[0];
        let a1r = rc[1];
        let a1i = ic[1];
        let a2r = rc[2];
        let a2i = ic[2];
        let a3r = rc[3];
        let a3i = ic[3];

        let t0r = a0r + a1r;
        let t0i = a0i + a1i;
        let t1r = a0r - a1r;
        let t1i = a0i - a1i;
        let t2r = a2r + a3r;
        let t2i = a2i + a3i;
        let t3r = a2r - a3r;
        let t3i = a2i - a3i;

        rc[0] = t0r + t2r;
        ic[0] = t0i + t2i;
        rc[2] = t0r - t2r;
        ic[2] = t0i - t2i;
        rc[1] = t1r + t3i;
        ic[1] = t1i - t3r;
        rc[3] = t1r - t3i;
        ic[3] = t1i + t3r;
    }

    let mut len = 16_usize;
    let mut tw_base = 0_usize;
    while len <= n {
        let q = len >> 2;
        let half = len >> 1;
        let tw = &r4_tw[tw_base..tw_base + q];
        tw_base += q;

        for (rc, ic) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
            let (re01, re23) = rc.split_at_mut(half);
            let (re0, re1) = re01.split_at_mut(q);
            let (re2, re3) = re23.split_at_mut(q);
            let (im01, im23) = ic.split_at_mut(half);
            let (im0, im1) = im01.split_at_mut(q);
            let (im2, im3) = im23.split_at_mut(q);

            for k in 0..q {
                let [w1r, w1i, w2r, w2i, w3r, w3i] = tw[k];
                let ar = re0[k];
                let ai = im0[k];
                let x1r = re1[k];
                let x1i = im1[k];
                let x2r = re2[k];
                let x2i = im2[k];
                let x3r = re3[k];
                let x3i = im3[k];

                let cr = x1r * w2r - x1i * w2i;
                let ci = x1r * w2i + x1i * w2r;
                let br = x2r * w1r - x2i * w1i;
                let bi = x2r * w1i + x2i * w1r;
                let dr = x3r * w3r - x3i * w3i;
                let di = x3r * w3i + x3i * w3r;

                let t0r = ar + cr;
                let t0i = ai + ci;
                let t1r = ar - cr;
                let t1i = ai - ci;
                let t2r = br + dr;
                let t2i = bi + di;
                let t3r = br - dr;
                let t3i = bi - di;

                re0[k] = t0r + t2r;
                im0[k] = t0i + t2i;
                re2[k] = t0r - t2r;
                im2[k] = t0i - t2i;
                re1[k] = t1r + t3i;
                im1[k] = t1i - t3r;
                re3[k] = t1r - t3i;
                im3[k] = t1i + t3r;
            }
        }
        len <<= 2;
    }

    if (len >> 2) < n {
        let half = n >> 1;
        let (re0, re1) = re.split_at_mut(half);
        let (im0, im1) = im.split_at_mut(half);
        for k in 0..half {
            let wr = final_tw_re[k];
            let wi = final_tw_im[k];
            let o_re = re1[k];
            let o_im = im1[k];
            let tr = o_re * wr - o_im * wi;
            let ti = o_re * wi + o_im * wr;
            let e_re = re0[k];
            let e_im = im0[k];
            re1[k] = e_re - tr;
            im1[k] = e_im - ti;
            re0[k] = e_re + tr;
            im0[k] = e_im + ti;
        }
    }
}

/// Generates a symmetric Hann window of length `n`.
pub fn hann_window(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let denom = (n - 1) as f32;
    (0..n)
        .map(|i| 0.5 * (1.0 - cosf(2.0 * PI * (i as f32) / denom)))
        .collect()
}

/// Configuration for [`SpectrumAnalyzer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectrumConfig {
    pub sample_rate_hz: u32,
    pub fft_size: usize,
    pub num_bins: usize,
    pub min_freq_hz: f32,
    pub max_freq_hz: f32,
    pub min_db: f32,
    pub max_db: f32,
    pub smoothing: f32,
    /// Peak-cap downward gravity acceleration in normalized height/sec^2.
    pub gravity: f32,
    pub peak_hold_ms: f32,
}

impl Default for SpectrumConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            fft_size: 1024,
            num_bins: 32,
            min_freq_hz: 30.0,
            max_freq_hz: 18_000.0,
            min_db: -72.0,
            max_db: 0.0,
            smoothing: 0.5,
            gravity: 2.0,
            peak_hold_ms: 250.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ConfigKey {
    sample_rate_hz: u32,
    fft_size: usize,
    num_bins: usize,
    min_freq_bits: u32,
    max_freq_bits: u32,
}

impl ConfigKey {
    #[inline]
    fn from_config(c: &SpectrumConfig) -> Self {
        Self {
            sample_rate_hz: c.sample_rate_hz,
            fft_size: c.fft_size,
            num_bins: c.num_bins,
            min_freq_bits: c.min_freq_hz.to_bits(),
            max_freq_bits: c.max_freq_hz.to_bits(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BandBound {
    k_lo: u16,
    k_hi: u16,
    /// `[0, 1]` when `k_lo == k_hi && k_lo + 1 < half`; negative otherwise.
    interp_frac: f32,
}

#[inline]
fn normalize_fft_size(fft_size: usize) -> usize {
    fft_size.clamp(64, 4096).next_power_of_two().min(4096)
}

#[inline]
fn sanitized_freq_range(config: &SpectrumConfig) -> Option<(f32, f32)> {
    if config.sample_rate_hz == 0 || config.num_bins == 0 {
        return None;
    }
    let nyquist = config.sample_rate_hz as f32 * 0.49;
    if !nyquist.is_finite() || nyquist <= 20.0 {
        return None;
    }
    let raw_min = if config.min_freq_hz.is_finite() {
        config.min_freq_hz
    } else {
        10.0
    };
    let f_min = raw_min.max(10.0).min((nyquist - 10.0).max(10.0));
    let raw_max = if config.max_freq_hz.is_finite() {
        config.max_freq_hz
    } else {
        nyquist
    };
    let lo_bound = (f_min + 10.0).min(nyquist);
    let f_max = raw_max.clamp(lo_bound, nyquist);
    if !f_min.is_finite() || !f_max.is_finite() || f_min <= 0.0 || f_max <= f_min {
        return None;
    }
    Some((f_min, f_max))
}

/// Stateful Hann-windowed radix-2 FFT logarithmic spectrum analyzer with gravity peak caps.
#[derive(Clone, Debug)]
pub struct SpectrumAnalyzer {
    pub config: SpectrumConfig,
    window: Vec<f32>,
    inv_window_sum: f32,
    log_inv_wsum_20db: f32,
    silent_sq_thresh: f32,
    pub levels_mono: Vec<f32>,
    pub levels_left: Vec<f32>,
    pub levels_right: Vec<f32>,
    pub peak_caps: Vec<f32>,
    peak_velocities: Vec<f32>,
    peak_hold_timers: Vec<f32>,

    // Cached plans & zero-alloc workspace sized on config change.
    cached_key: ConfigKey,
    eff_fft_size: usize,
    eff_num_bins: usize,
    bit_rev: Vec<u16>,
    r4_tw: Vec<[f32; 6]>,
    twiddles_re: Vec<f32>,
    twiddles_im: Vec<f32>,
    band_bounds: Vec<BandBound>,
    circular_dirs: Vec<[f32; 2]>,
    fft_re: Vec<f32>,
    fft_im: Vec<f32>,
    mag_sq_mono: Vec<f32>,
    mag_sq_left: Vec<f32>,
    mag_sq_right: Vec<f32>,
}

impl SpectrumAnalyzer {
    pub fn new(mut config: SpectrumConfig) -> Self {
        config.fft_size = normalize_fft_size(config.fft_size);
        config.num_bins = config.num_bins.max(4);
        config.sample_rate_hz = config.sample_rate_hz.max(8000);

        let mut this = Self {
            config,
            window: Vec::new(),
            inv_window_sum: 1.0,
            log_inv_wsum_20db: 0.0,
            silent_sq_thresh: 1e-14,
            levels_mono: Vec::new(),
            levels_left: Vec::new(),
            levels_right: Vec::new(),
            peak_caps: Vec::new(),
            peak_velocities: Vec::new(),
            peak_hold_timers: Vec::new(),
            cached_key: ConfigKey {
                sample_rate_hz: 0,
                fft_size: 0,
                num_bins: 0,
                min_freq_bits: u32::MAX,
                max_freq_bits: u32::MAX,
            },
            eff_fft_size: 0,
            eff_num_bins: usize::MAX,
            bit_rev: Vec::new(),
            r4_tw: Vec::new(),
            twiddles_re: Vec::new(),
            twiddles_im: Vec::new(),
            band_bounds: Vec::new(),
            circular_dirs: Vec::new(),
            fft_re: Vec::new(),
            fft_im: Vec::new(),
            mag_sq_mono: Vec::new(),
            mag_sq_left: Vec::new(),
            mag_sq_right: Vec::new(),
        };
        this.rebuild_cache();
        this
    }

    fn rebuild_cache(&mut self) {
        let key = ConfigKey::from_config(&self.config);
        let fft_size = normalize_fft_size(self.config.fft_size);
        let num_bins = self.config.num_bins;
        let half = fft_size / 2;

        if fft_size != self.eff_fft_size {
            self.eff_fft_size = fft_size;
            self.window = hann_window(fft_size);
            let w_sum = self.window.iter().sum::<f32>().max(1e-6);
            self.inv_window_sum = 1.0 / w_sum;
            self.log_inv_wsum_20db = 20.0 * log10f(self.inv_window_sum);
            let thresh_lin = 1e-7 * w_sum;
            self.silent_sq_thresh = thresh_lin * thresh_lin;

            let log2_n = fft_size.trailing_zeros();
            self.bit_rev.resize(fft_size, 0);
            for (i, slot) in self.bit_rev.iter_mut().enumerate() {
                *slot = ((i as u32).reverse_bits() >> (32 - log2_n)) as u16;
            }

            // Precompute contiguous radix-4 twiddle tuples for stages 16, 64, 256, ...
            self.r4_tw.clear();
            let mut len = 16_usize;
            while len <= fft_size {
                let q = len >> 2;
                let angle_step = -2.0_f64 * core::f64::consts::PI / len as f64;
                self.r4_tw.reserve(q);
                for k in 0..q {
                    let a1 = angle_step * k as f64;
                    let a2 = a1 * 2.0;
                    let a3 = a1 * 3.0;
                    self.r4_tw.push([
                        libm::cos(a1) as f32,
                        libm::sin(a1) as f32,
                        libm::cos(a2) as f32,
                        libm::sin(a2) as f32,
                        libm::cos(a3) as f32,
                        libm::sin(a3) as f32,
                    ]);
                }
                len <<= 2;
            }

            // Final radix-2 stage twiddles only when log2(fft_size) is odd.
            if (log2_n & 1) != 0 {
                self.twiddles_re.resize(half, 0.0);
                self.twiddles_im.resize(half, 0.0);
                let angle_step = -2.0_f64 * core::f64::consts::PI / fft_size as f64;
                for k in 0..half {
                    let ang = angle_step * k as f64;
                    self.twiddles_re[k] = libm::cos(ang) as f32;
                    self.twiddles_im[k] = libm::sin(ang) as f32;
                }
            } else {
                self.twiddles_re.clear();
                self.twiddles_im.clear();
            }

            self.fft_re.resize(fft_size, 0.0);
            self.fft_im.resize(fft_size, 0.0);
            self.mag_sq_mono.resize(half, 0.0);
            self.mag_sq_left.resize(half, 0.0);
            self.mag_sq_right.resize(half, 0.0);
        }

        if num_bins != self.eff_num_bins {
            self.eff_num_bins = num_bins;
            self.levels_mono.resize(num_bins, 0.0);
            self.levels_left.resize(num_bins, 0.0);
            self.levels_right.resize(num_bins, 0.0);
            self.peak_caps.resize(num_bins, 0.0);
            self.peak_velocities.resize(num_bins, 0.0);
            self.peak_hold_timers.resize(num_bins, 0.0);

            self.circular_dirs.resize(num_bins, [1.0, 0.0]);
            if num_bins > 0 {
                let step = (2.0_f64 * core::f64::consts::PI) / num_bins as f64;
                for (i, dir) in self.circular_dirs.iter_mut().enumerate() {
                    let ang = step * i as f64;
                    *dir = [libm::cos(ang) as f32, libm::sin(ang) as f32];
                }
            }
        }

        self.band_bounds.clear();
        if let Some((f_min, f_max)) = sanitized_freq_range(&self.config) {
            self.band_bounds.reserve(num_bins);
            let bin_hz = self.config.sample_rate_hz as f32 / fft_size as f32;
            let ratio = f_max / f_min;
            let max_k = half.saturating_sub(1);
            let n_f = num_bins as f32;
            let mut prev_f = f_min;
            for b in 0..num_bins {
                let t1 = (b + 1) as f32 / n_f;
                let flo = prev_f;
                let fhi = f_min * powf(ratio, t1);
                prev_f = fhi;
                let k_lo_f = flo / bin_hz;
                let k_hi_f = fhi / bin_hz;
                let k_lo_fl = floorf(k_lo_f);
                let k_lo = (k_lo_fl as usize).clamp(1, max_k);
                let k_hi = (floorf(k_hi_f) as usize).clamp(k_lo, max_k);
                let interp_frac = if k_lo == k_hi && k_lo + 1 < half {
                    clamp01(k_lo_f - k_lo_fl)
                } else {
                    -1.0
                };
                self.band_bounds.push(BandBound {
                    k_lo: k_lo as u16,
                    k_hi: k_hi as u16,
                    interp_frac,
                });
            }
        }

        self.cached_key = key;
    }

    /// Computes normalized logarithmic spectrum levels and updates gravity peak caps.
    pub fn analyze(&mut self, stereo_samples: &[[f32; 2]], dt_ms: f32) {
        if ConfigKey::from_config(&self.config) != self.cached_key {
            self.rebuild_cache();
        }

        let num_bins = self.eff_num_bins;
        if num_bins == 0 {
            return;
        }
        // Keep public Vec lengths coherent even if a caller resized them externally.
        if self.levels_mono.len() != num_bins {
            self.levels_mono.resize(num_bins, 0.0);
        }
        if self.levels_left.len() != num_bins {
            self.levels_left.resize(num_bins, 0.0);
        }
        if self.levels_right.len() != num_bins {
            self.levels_right.resize(num_bins, 0.0);
        }
        if self.peak_caps.len() != num_bins {
            self.peak_caps.resize(num_bins, 0.0);
        }

        let min_db = if self.config.min_db.is_finite() {
            self.config.min_db
        } else {
            -72.0
        };
        let max_db = if self.config.max_db.is_finite() {
            self.config.max_db
        } else {
            0.0
        };
        let db_span = (max_db - min_db).max(1.0);
        let inv_db_span = 1.0 / db_span;
        let sm = if self.config.smoothing.is_finite() {
            self.config.smoothing.clamp(0.0, 0.96)
        } else {
            0.0
        };
        let dt_ms_clean = if dt_ms.is_finite() {
            dt_ms.max(0.0)
        } else {
            0.0
        };
        let dt_s = dt_ms_clean * 0.001;
        let gravity = if self.config.gravity.is_finite() {
            self.config.gravity.max(0.0)
        } else {
            0.0
        };
        let peak_hold_ms = if self.config.peak_hold_ms.is_finite() {
            self.config.peak_hold_ms.max(0.0)
        } else {
            0.0
        };

        const FLOOR_DB: f32 = -140.0; // 20.0 * log10(1e-7)
        let n_fft = self.eff_fft_size;
        let take = stereo_samples.len().min(n_fft);
        let floor_level = clamp01((FLOOR_DB - min_db) * inv_db_span);

        // Fast-path: no samples or invalid sample rate -> decay cleanly toward the noise floor.
        if take == 0 || self.band_bounds.len() != num_bins {
            for i in 0..num_bins {
                self.levels_mono[i] = lerp(floor_level, self.levels_mono[i], sm);
                self.levels_left[i] = lerp(floor_level, self.levels_left[i], sm);
                self.levels_right[i] = lerp(floor_level, self.levels_right[i], sm);
                Self::update_peak_cap(
                    self.levels_mono[i],
                    &mut self.peak_caps[i],
                    &mut self.peak_velocities[i],
                    &mut self.peak_hold_timers[i],
                    dt_ms_clean,
                    dt_s,
                    gravity,
                    peak_hold_ms,
                );
            }
            return;
        }

        // Pack stereo z[t] = (L[t] + i * R[t]) * window[t] directly into bit-reversed FFT slots.
        let offset = n_fft - take;
        if take < n_fft {
            self.fft_re.fill(0.0);
            self.fft_im.fill(0.0);
        }
        let src = &stereo_samples[stereo_samples.len() - take..];
        let window = &self.window;
        let bit_rev = &self.bit_rev;
        let fft_re = &mut self.fft_re;
        let fft_im = &mut self.fft_im;
        for i in 0..take {
            let [raw_l, raw_r] = src[i];
            let l = if raw_l.is_finite() {
                raw_l.clamp(-1e12, 1e12)
            } else {
                0.0
            };
            let r = if raw_r.is_finite() {
                raw_r.clamp(-1e12, 1e12)
            } else {
                0.0
            };
            let t = offset + i;
            let w = window[t];
            let dst = bit_rev[t] as usize;
            fft_re[dst] = l * w;
            fft_im[dst] = r * w;
        }

        // Single complex FFT for L, R, and M = 0.5 * (L + R).
        fft_radix2_planned_forward(
            fft_re,
            fft_im,
            &self.r4_tw,
            &self.twiddles_re,
            &self.twiddles_im,
        );

        // Recover X_L, X_R, X_M via conjugate symmetry for bins 1..half:
        //   Z[k] = X_L[k] + i*X_R[k], conj(Z[N-k]) = X_L[k] - i*X_R[k].
        let half = n_fft / 2;
        let sq_m = &mut self.mag_sq_mono;
        let sq_l = &mut self.mag_sq_left;
        let sq_r = &mut self.mag_sq_right;
        for k in 1..half {
            let a = fft_re[k];
            let b = fft_im[k];
            let c = fft_re[n_fft - k];
            let d = fft_im[n_fft - k];
            let lr2 = a + c;
            let li2 = b - d;
            let rr2 = b + d;
            let ri2 = c - a;
            let mr2 = 0.5 * (lr2 + rr2);
            let mi2 = 0.5 * (li2 + ri2);
            sq_l[k] = lr2 * lr2 + li2 * li2;
            sq_r[k] = rr2 * rr2 + ri2 * ri2;
            sq_m[k] = mr2 * mr2 + mi2 * mi2;
        }

        let inv_wsum = self.inv_window_sum;
        let log_inv_wsum_20db = self.log_inv_wsum_20db;
        let silent_sq_thresh = self.silent_sq_thresh;

        for b in 0..num_bins {
            let bound = self.band_bounds[b];
            let k_lo = bound.k_lo as usize;
            let k_hi = bound.k_hi as usize;

            let (raw_m, raw_l, raw_r) = if bound.interp_frac >= 0.0 {
                let frac = bound.interp_frac;
                let k1 = k_lo + 1;
                let m0 = sqrtf(sq_m[k_lo]) * inv_wsum;
                let m1 = sqrtf(sq_m[k1]) * inv_wsum;
                let l0 = sqrtf(sq_l[k_lo]) * inv_wsum;
                let l1 = sqrtf(sq_l[k1]) * inv_wsum;
                let r0 = sqrtf(sq_r[k_lo]) * inv_wsum;
                let r1 = sqrtf(sq_r[k1]) * inv_wsum;
                let max_m = m0.max(lerp(m0, m1, frac));
                let max_l = l0.max(lerp(l0, l1, frac));
                let max_r = r0.max(lerp(r0, r1, frac));
                (
                    Self::mag_to_level(max_m, min_db, inv_db_span),
                    Self::mag_to_level(max_l, min_db, inv_db_span),
                    Self::mag_to_level(max_r, min_db, inv_db_span),
                )
            } else {
                let mut max_sq_m = 0.0_f32;
                let mut max_sq_l = 0.0_f32;
                let mut max_sq_r = 0.0_f32;
                for k in k_lo..=k_hi {
                    let vm = sq_m[k];
                    let vl = sq_l[k];
                    let vr = sq_r[k];
                    if vm > max_sq_m {
                        max_sq_m = vm;
                    }
                    if vl > max_sq_l {
                        max_sq_l = vl;
                    }
                    if vr > max_sq_r {
                        max_sq_r = vr;
                    }
                }
                (
                    Self::mag_sq_to_level(max_sq_m, log_inv_wsum_20db, silent_sq_thresh, floor_level, min_db, inv_db_span),
                    Self::mag_sq_to_level(max_sq_l, log_inv_wsum_20db, silent_sq_thresh, floor_level, min_db, inv_db_span),
                    Self::mag_sq_to_level(max_sq_r, log_inv_wsum_20db, silent_sq_thresh, floor_level, min_db, inv_db_span),
                )
            };

            self.levels_mono[b] = lerp(raw_m, self.levels_mono[b], sm);
            self.levels_left[b] = lerp(raw_l, self.levels_left[b], sm);
            self.levels_right[b] = lerp(raw_r, self.levels_right[b], sm);

            Self::update_peak_cap(
                self.levels_mono[b],
                &mut self.peak_caps[b],
                &mut self.peak_velocities[b],
                &mut self.peak_hold_timers[b],
                dt_ms_clean,
                dt_s,
                gravity,
                peak_hold_ms,
            );
        }
    }

    #[inline(always)]
    fn mag_to_level(mag: f32, min_db: f32, inv_db_span: f32) -> f32 {
        let db = 20.0 * log10f(mag.max(1e-7));
        clamp01((db - min_db) * inv_db_span)
    }

    #[inline(always)]
    fn mag_sq_to_level(
        mag_sq: f32,
        log_inv_wsum_20db: f32,
        silent_sq_thresh: f32,
        floor_level: f32,
        min_db: f32,
        inv_db_span: f32,
    ) -> f32 {
        if mag_sq <= silent_sq_thresh {
            return floor_level;
        }
        // 20 * log10(sqrt(mag_sq) * inv_wsum) == 10 * log10(mag_sq) + 20 * log10(inv_wsum).
        let db = 10.0 * log10f(mag_sq) + log_inv_wsum_20db;
        clamp01((db - min_db) * inv_db_span)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn update_peak_cap(
        lvl: f32,
        peak_cap: &mut f32,
        peak_vel: &mut f32,
        hold_timer: &mut f32,
        dt_ms: f32,
        dt_s: f32,
        gravity: f32,
        peak_hold_ms: f32,
    ) {
        if lvl >= *peak_cap {
            *peak_cap = lvl;
            *peak_vel = 0.0;
            *hold_timer = peak_hold_ms;
        } else if *hold_timer > 0.0 {
            *hold_timer = (*hold_timer - dt_ms).max(0.0);
        } else {
            *peak_vel += gravity * dt_s;
            *peak_cap = (*peak_cap - *peak_vel * dt_s).max(lvl);
        }
    }

    /// Returns the center frequency in Hz for logarithmic bin `bin_idx`.
    pub fn bin_center_freq_hz(&self, bin_idx: usize) -> f32 {
        let Some((f_min, f_max)) = sanitized_freq_range(&self.config) else {
            return 0.0;
        };
        let n_bins = self.config.num_bins;
        let ratio = f_max / f_min;
        let n = n_bins as f32;
        let idx = bin_idx.min(n_bins - 1);
        let t0 = idx as f32 / n;
        let t1 = (idx + 1) as f32 / n;
        f_min * powf(ratio, 0.5 * (t0 + t1))
    }
}

// Raster helpers live in `crate::util` (division-free opaque/empty-dst blending, zero allocs).

/// Configuration for rendering a logarithmic bar spectrum (`BarSpectrum`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarSpectrumConfig {
    pub width: u32,
    pub height: u32,
    pub bg_color: LinearRgba,
    pub bar_color_low: LinearRgba,
    pub bar_color_high: LinearRgba,
    pub peak_cap_color: LinearRgba,
    pub bar_gap_px: u32,
    pub corner_radius_px: f32,
    pub show_peak_caps: bool,
    pub stereo_mirror: bool,
}

impl Default for BarSpectrumConfig {
    fn default() -> Self {
        Self {
            width: 640,
            height: 200,
            bg_color: [0.02, 0.02, 0.04, 0.85],
            bar_color_low: [0.05, 0.78, 0.95, 1.0],
            bar_color_high: [0.98, 0.25, 0.55, 1.0],
            peak_cap_color: [1.0, 0.95, 0.85, 1.0],
            bar_gap_px: 2,
            corner_radius_px: 2.0,
            show_peak_caps: true,
            stereo_mirror: false,
        }
    }
}

/// Renders a logarithmic frequency bar spectrum with gravity peak-caps and optional stereo mirror.
pub fn render_bar_spectrum(
    analyzer: &SpectrumAnalyzer,
    cfg: &BarSpectrumConfig,
) -> Result<FrameBuffer, CompositorError> {
    let mut fb = FrameBuffer::filled(cfg.width, cfg.height, cfg.bg_color)?;
    let n = analyzer.levels_mono.len();
    if n == 0 {
        return Ok(fb);
    }

    let gap = cfg.bar_gap_px as f32;
    let total_gap = gap * (n.saturating_sub(1)) as f32;
    let bar_w = ((cfg.width as f32 - total_gap) / n as f32).max(1.0);
    let wf = cfg.width as f32;
    let hf = cfg.height as f32;
    let max_bar_h = (hf - 4.0).max(0.0);
    let max_py = (hf - 2.0).max(0.0);
    let mid = hf * 0.5;
    let half_span = (mid - 2.0).max(0.0);
    let inv_n_minus_1 = if n > 1 { 1.0 / (n - 1) as f32 } else { 0.0 };

    for i in 0..n {
        let bx = i as f32 * (bar_w + gap);
        if !bx.is_finite() || bx >= wf {
            break;
        }
        let t_bin = if n > 1 { i as f32 * inv_n_minus_1 } else { 0.0 };
        let col = [
            lerp(cfg.bar_color_low[0], cfg.bar_color_high[0], t_bin),
            lerp(cfg.bar_color_low[1], cfg.bar_color_high[1], t_bin),
            lerp(cfg.bar_color_low[2], cfg.bar_color_high[2], t_bin),
            lerp(cfg.bar_color_low[3], cfg.bar_color_high[3], t_bin),
        ];

        let bx_i = bx as i64;
        let bw_i = bar_w.max(1.0).min(wf + 2.0) as i64;

        if cfg.stereo_mirror {
            let l_lvl = analyzer.levels_left.get(i).copied().unwrap_or(0.0);
            let r_lvl = analyzer.levels_right.get(i).copied().unwrap_or(0.0);
            let lh = clamp01(l_lvl) * half_span;
            let rh = clamp01(r_lvl) * half_span;
            if lh > 0.5 {
                fill_rounded_rect(&mut fb, bx, mid - lh, bar_w, lh, cfg.corner_radius_px, col);
            }
            if rh > 0.5 {
                fill_rounded_rect(&mut fb, bx, mid, bar_w, rh, cfg.corner_radius_px, col);
            }
            if cfg.show_peak_caps {
                let cap = analyzer.peak_caps.get(i).copied().unwrap_or(0.0);
                let p = clamp01(cap) * half_span;
                fill_rect_i64(
                    &mut fb,
                    bx_i,
                    (mid - p - 2.0) as i64,
                    bw_i,
                    2,
                    cfg.peak_cap_color,
                );
                fill_rect_i64(
                    &mut fb,
                    bx_i,
                    (mid + p) as i64,
                    bw_i,
                    2,
                    cfg.peak_cap_color,
                );
            }
        } else {
            let h_bar = clamp01(analyzer.levels_mono[i]) * max_bar_h;
            if h_bar > 0.5 {
                fill_rounded_rect(
                    &mut fb,
                    bx,
                    hf - h_bar,
                    bar_w,
                    h_bar,
                    cfg.corner_radius_px,
                    col,
                );
            }
            if cfg.show_peak_caps {
                let cap = analyzer.peak_caps.get(i).copied().unwrap_or(0.0);
                let py = (hf - clamp01(cap) * max_bar_h - 2.0).clamp(0.0, max_py);
                fill_rect_i64(
                    &mut fb,
                    bx_i,
                    py as i64,
                    bw_i,
                    2,
                    cfg.peak_cap_color,
                );
            }
        }
    }

    Ok(fb)
}

/// Configuration for rendering a radial [`CircularSpectrumConfig`] visualizer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircularSpectrumConfig {
    pub width: u32,
    pub height: u32,
    pub bg_color: LinearRgba,
    pub bar_color: LinearRgba,
    pub peak_color: LinearRgba,
    pub inner_radius_px: f32,
    pub max_bar_length_px: f32,
    pub bar_thickness_px: f32,
    pub rotation_deg: f32,
    pub show_peak_caps: bool,
}

impl Default for CircularSpectrumConfig {
    fn default() -> Self {
        Self {
            width: 320,
            height: 320,
            bg_color: [0.01, 0.01, 0.03, 0.85],
            bar_color: [0.15, 0.85, 1.0, 1.0],
            peak_color: [1.0, 0.4, 0.8, 1.0],
            inner_radius_px: 52.0,
            max_bar_length_px: 88.0,
            bar_thickness_px: 4.0,
            rotation_deg: -90.0,
            show_peak_caps: true,
        }
    }
}

/// Renders a radial circular spectrum visualizer around the canvas center.
pub fn render_circular_spectrum(
    analyzer: &SpectrumAnalyzer,
    cfg: &CircularSpectrumConfig,
) -> Result<FrameBuffer, CompositorError> {
    let mut fb = FrameBuffer::filled(cfg.width, cfg.height, cfg.bg_color)?;
    let n = analyzer.levels_mono.len();
    if n == 0 {
        return Ok(fb);
    }

    let cx = cfg.width as f32 * 0.5;
    let cy = cfg.height as f32 * 0.5;
    let rot_deg = if cfg.rotation_deg.is_finite() {
        cfg.rotation_deg
    } else {
        0.0
    };
    let rot = deg_to_rad(rot_deg);
    let cos_rot = cosf(rot);
    let sin_rot = sinf(rot);
    let use_cached_dirs = analyzer.circular_dirs.len() == n;
    let step = (2.0 * PI) / n as f32;
    let r0 = if cfg.inner_radius_px.is_finite() {
        cfg.inner_radius_px.max(2.0)
    } else {
        2.0
    };
    let max_len = if cfg.max_bar_length_px.is_finite() {
        cfg.max_bar_length_px.max(2.0)
    } else {
        2.0
    };
    let peak_r = if cfg.bar_thickness_px.is_finite() && cfg.bar_thickness_px > 0.0 {
        (cfg.bar_thickness_px * 0.55).max(1.5)
    } else {
        0.0
    };

    for i in 0..n {
        let (dx, dy) = if use_cached_dirs {
            let [ux, uy] = analyzer.circular_dirs[i];
            (ux * cos_rot - uy * sin_rot, uy * cos_rot + ux * sin_rot)
        } else {
            let ang = rot + step * i as f32;
            (cosf(ang), sinf(ang))
        };
        let len = clamp01(analyzer.levels_mono[i]) * max_len;
        let r1 = r0 + len.max(1.5);
        draw_line(
            &mut fb,
            cx + dx * r0,
            cy + dy * r0,
            cx + dx * r1,
            cy + dy * r1,
            cfg.bar_thickness_px,
            cfg.bar_color,
        );

        if cfg.show_peak_caps {
            let cap = analyzer.peak_caps.get(i).copied().unwrap_or(0.0);
            let rp = r0 + clamp01(cap) * max_len + 2.0;
            fill_circle(
                &mut fb,
                cx + dx * rp,
                cy + dy * rp,
                peak_r,
                cfg.peak_color,
            );
        }
    }

    Ok(fb)
}

/// Configuration for the Stereo Phase Goniometer / Lissajous vectorscope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoniometerConfig {
    pub width: u32,
    pub height: u32,
    pub bg_color: LinearRgba,
    pub trace_color: LinearRgba,
    pub reticle_color: LinearRgba,
    pub trace_thickness_px: f32,
    pub show_reticle: bool,
    pub persistence_decay: f32,
}

impl Default for GoniometerConfig {
    fn default() -> Self {
        Self {
            width: 256,
            height: 256,
            bg_color: [0.02, 0.03, 0.03, 0.92],
            trace_color: [0.1, 1.0, 0.55, 0.95],
            reticle_color: [0.22, 0.28, 0.28, 0.6],
            trace_thickness_px: 1.6,
            show_reticle: true,
            persistence_decay: 0.75,
        }
    }
}

/// Computes normalized stereo phase correlation `rho in [-1.0, +1.0]` (`+1` = mono, `0` = uncorrelated, `-1` = anti-phase).
pub fn compute_stereo_correlation(stereo_samples: &[[f32; 2]]) -> f32 {
    let mut sum_lr = 0.0_f64;
    let mut sum_l2 = 0.0_f64;
    let mut sum_r2 = 0.0_f64;
    for &[l, r] in stereo_samples {
        let lf = if l.is_finite() { l as f64 } else { 0.0 };
        let rf = if r.is_finite() { r as f64 } else { 0.0 };
        sum_lr += lf * rf;
        sum_l2 += lf * lf;
        sum_r2 += rf * rf;
    }
    let denom = libm::sqrt(sum_l2 * sum_r2);
    if !denom.is_finite() || denom <= 1e-12 {
        0.0
    } else {
        (sum_lr / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Renders a 45-degree rotated Stereo Phase Goniometer / Lissajous vectorscope directly to [`FrameBuffer`].
///
/// Mapping:
/// - Vertical axis (`+Y` up): `(L + R) / sqrt(2)` (Mono in-phase)
/// - Horizontal axis (`+X` right): `(R - L) / sqrt(2)` (Stereo side / anti-phase)
/// - `-45 deg` diagonal = Left channel only; `+45 deg` diagonal = Right channel only.
pub fn render_goniometer(
    stereo_samples: &[[f32; 2]],
    cfg: &GoniometerConfig,
    prev_frame: Option<&FrameBuffer>,
) -> Result<FrameBuffer, CompositorError> {
    let mut fb = if let Some(prev) = prev_frame {
        if prev.width == cfg.width && prev.height == cfg.height {
            let d = clamp01(cfg.persistence_decay);
            let bg0 = cfg.bg_color[0];
            let bg1 = cfg.bg_color[1];
            let bg2 = cfg.bg_color[2];
            let mut pixels = Vec::with_capacity(prev.pixels.len());
            for &dst in &prev.pixels {
                pixels.push([lerp(bg0, dst[0], d), lerp(bg1, dst[1], d), lerp(bg2, dst[2], d), dst[3]]);
            }
            FrameBuffer::from_pixels(cfg.width, cfg.height, pixels)?
        } else {
            FrameBuffer::filled(cfg.width, cfg.height, cfg.bg_color)?
        }
    } else {
        FrameBuffer::filled(cfg.width, cfg.height, cfg.bg_color)?
    };

    let cx = cfg.width as f32 * 0.5;
    let cy = cfg.height as f32 * 0.5;
    let rad = (cfg.width.min(cfg.height) as f32) * 0.42;

    if cfg.show_reticle {
        // Horizontal S axis and Vertical M axis.
        draw_line(&mut fb, cx - rad, cy, cx + rad, cy, 1.0, cfg.reticle_color);
        draw_line(&mut fb, cx, cy - rad, cx, cy + rad, 1.0, cfg.reticle_color);
        // L (-45 deg) and R (+45 deg) stereo axes.
        let d = rad * FRAC_1_SQRT_2;
        draw_line(&mut fb, cx - d, cy - d, cx + d, cy + d, 1.0, cfg.reticle_color);
        draw_line(&mut fb, cx + d, cy - d, cx - d, cy + d, 1.0, cfg.reticle_color);
    }

    let project = |l: f32, r: f32| -> (f32, f32) {
        let lc = if l.is_finite() { l } else { 0.0 };
        let rc = if r.is_finite() { r } else { 0.0 };
        let sx = ((rc - lc) * FRAC_1_SQRT_2).clamp(-1.0, 1.0);
        let sy = ((lc + rc) * FRAC_1_SQRT_2).clamp(-1.0, 1.0);
        (cx + sx * rad, cy - sy * rad)
    };

    if stereo_samples.len() == 1 {
        let (px, py) = project(stereo_samples[0][0], stereo_samples[0][1]);
        fill_circle(&mut fb, px, py, cfg.trace_thickness_px, cfg.trace_color);
    } else if stereo_samples.len() >= 2 {
        let (mut prev_x, mut prev_y) = project(stereo_samples[0][0], stereo_samples[0][1]);
        for &[l, r] in &stereo_samples[1..] {
            let (nx, ny) = project(l, r);
            draw_line(
                &mut fb,
                prev_x,
                prev_y,
                nx,
                ny,
                cfg.trace_thickness_px,
                cfg.trace_color,
            );
            prev_x = nx;
            prev_y = ny;
        }
    }

    Ok(fb)
}
