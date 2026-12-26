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
    absf, ceilf, clamp01, cosf, deg_to_rad, floorf, lerp, log10f, powf, sinf, sqrtf,
};

/// Pure-Rust in-place radix-2 Cooley-Tukey FFT (`no_std`).
pub fn fft_radix2(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len().min(im.len());
    if n <= 1 || !n.is_power_of_two() {
        return;
    }

    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Stage len = 2 (no trig needed).
    for (rc, ic) in re[..n].chunks_exact_mut(2).zip(im[..n].chunks_exact_mut(2)) {
        let tr = rc[1];
        let ti = ic[1];
        rc[1] = rc[0] - tr;
        ic[1] = ic[0] - ti;
        rc[0] += tr;
        ic[0] += ti;
    }

    // Stage len = 4 (twiddles are 1 and ±i).
    if n >= 4 {
        let sign4 = if inverse { 1.0_f32 } else { -1.0_f32 };
        for (rc, ic) in re[..n].chunks_exact_mut(4).zip(im[..n].chunks_exact_mut(4)) {
            let tr0 = rc[2];
            let ti0 = ic[2];
            rc[2] = rc[0] - tr0;
            ic[2] = ic[0] - ti0;
            rc[0] += tr0;
            ic[0] += ti0;

            let tr1 = -sign4 * ic[3];
            let ti1 = sign4 * rc[3];
            rc[3] = rc[1] - tr1;
            ic[3] = ic[1] - ti1;
            rc[1] += tr1;
            ic[1] += ti1;
        }
    }

    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    let mut len = 8_usize;
    while len <= n {
        let ang = sign * 2.0_f64 * core::f64::consts::PI / len as f64;
        let wlen_r = libm::cos(ang) as f32;
        let wlen_i = libm::sin(ang) as f32;
        let half = len >> 1;

        for (rc, ic) in re[..n].chunks_exact_mut(len).zip(im[..n].chunks_exact_mut(len)) {
            let (re0, re1) = rc.split_at_mut(half);
            let (im0, im1) = ic.split_at_mut(half);
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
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

                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / n as f32;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Forward in-place radix-2 FFT operating on already bit-reversed buffers with precomputed twiddles.
fn fft_radix2_planned_forward(
    re: &mut [f32],
    im: &mut [f32],
    tw_re: &[f32],
    tw_im: &[f32],
) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n >= 4 && n.is_power_of_two());

    for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
        let tr = rc[1];
        let ti = ic[1];
        rc[1] = rc[0] - tr;
        ic[1] = ic[0] - ti;
        rc[0] += tr;
        ic[0] += ti;
    }

    for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let tr0 = rc[2];
        let ti0 = ic[2];
        rc[2] = rc[0] - tr0;
        ic[2] = ic[0] - ti0;
        rc[0] += tr0;
        ic[0] += ti0;

        let tr1 = ic[3];
        let ti1 = -rc[3];
        rc[3] = rc[1] - tr1;
        ic[3] = ic[1] - ti1;
        rc[1] += tr1;
        ic[1] += ti1;
    }

    let mut len = 8_usize;
    while len <= n {
        let half = len >> 1;
        let tw_base = half - 1;
        let twr = &tw_re[tw_base..tw_base + half];
        let twi = &tw_im[tw_base..tw_base + half];
        for (rc, ic) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
            let (re0, re1) = rc.split_at_mut(half);
            let (im0, im1) = ic.split_at_mut(half);
            for k in 0..half {
                let wr = twr[k];
                let wi = twi[k];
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
        len <<= 1;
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

            let log2_n = fft_size.trailing_zeros();
            self.bit_rev.resize(fft_size, 0);
            for (i, slot) in self.bit_rev.iter_mut().enumerate() {
                *slot = ((i as u32).reverse_bits() >> (32 - log2_n)) as u16;
            }

            let tw_len = fft_size.saturating_sub(1);
            self.twiddles_re.resize(tw_len, 0.0);
            self.twiddles_im.resize(tw_len, 0.0);
            let mut len = 2_usize;
            while len <= fft_size {
                let h = len >> 1;
                let base = h - 1;
                let angle_step = -2.0_f64 * core::f64::consts::PI / len as f64;
                for k in 0..h {
                    let ang = angle_step * k as f64;
                    self.twiddles_re[base + k] = libm::cos(ang) as f32;
                    self.twiddles_im[base + k] = libm::sin(ang) as f32;
                }
                len <<= 1;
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

        let n_fft = self.eff_fft_size;
        let take = stereo_samples.len().min(n_fft);
        let floor_level = clamp01((20.0 * log10f(1e-7) - min_db) * inv_db_span);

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
        let silent_sq_thresh = (1e-7 * (1.0 / inv_wsum)) * (1e-7 * (1.0 / inv_wsum));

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
                    Self::mag_sq_to_level(max_sq_m, inv_wsum, silent_sq_thresh, floor_level, min_db, inv_db_span),
                    Self::mag_sq_to_level(max_sq_l, inv_wsum, silent_sq_thresh, floor_level, min_db, inv_db_span),
                    Self::mag_sq_to_level(max_sq_r, inv_wsum, silent_sq_thresh, floor_level, min_db, inv_db_span),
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
        inv_wsum: f32,
        silent_sq_thresh: f32,
        floor_level: f32,
        min_db: f32,
        inv_db_span: f32,
    ) -> f32 {
        if mag_sq <= silent_sq_thresh {
            return floor_level;
        }
        let mag = sqrtf(mag_sq) * inv_wsum;
        let db = 20.0 * log10f(mag.max(1e-7));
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

// =========================================================================
// Fast pixel-exact linear-RGBA raster helpers (no_std, zero heap allocs)
// =========================================================================

#[inline(always)]
fn blend_over_linear(dst: &mut LinearRgba, src: LinearRgba) {
    let sa = clamp01(src[3]);
    if sa <= 1e-6 {
        return;
    }
    if sa >= 1.0 {
        *dst = [src[0].max(0.0), src[1].max(0.0), src[2].max(0.0), 1.0];
        return;
    }
    let da = clamp01(dst[3]);
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        *dst = [0.0, 0.0, 0.0, 0.0];
        return;
    }
    let k_dst = da * (1.0 - sa);
    let inv_out_a = 1.0 / out_a;
    dst[0] = ((sa * src[0] + k_dst * dst[0]) * inv_out_a).max(0.0);
    dst[1] = ((sa * src[1] + k_dst * dst[1]) * inv_out_a).max(0.0);
    dst[2] = ((sa * src[2] + k_dst * dst[2]) * inv_out_a).max(0.0);
    dst[3] = out_a;
}

fn fill_rect_fast(fb: &mut FrameBuffer, x: i64, y: i64, w: i64, h: i64, color: LinearRgba) {
    if w <= 0 || h <= 0 || color[3] <= 0.0 || !color[3].is_finite() {
        return;
    }
    let fb_w = fb.width as i64;
    let fb_h = fb.height as i64;
    let x0 = x.clamp(0, fb_w);
    let y0 = y.clamp(0, fb_h);
    let x1 = x.saturating_add(w).clamp(x0, fb_w);
    let y1 = y.saturating_add(h).clamp(y0, fb_h);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let stride = fb.width as usize;
    let ux0 = x0 as usize;
    let ux1 = x1 as usize;
    if color[3] >= 1.0 {
        let opaque = [color[0].max(0.0), color[1].max(0.0), color[2].max(0.0), 1.0];
        for py in y0 as usize..y1 as usize {
            fb.pixels[py * stride + ux0..py * stride + ux1].fill(opaque);
        }
    } else {
        for py in y0 as usize..y1 as usize {
            for dst in &mut fb.pixels[py * stride + ux0..py * stride + ux1] {
                blend_over_linear(dst, color);
            }
        }
    }
}

fn fill_rounded_rect_fast(
    fb: &mut FrameBuffer,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    color: LinearRgba,
) {
    if !x.is_finite()
        || !y.is_finite()
        || !w.is_finite()
        || !h.is_finite()
        || w <= 0.0
        || h <= 0.0
        || !color[3].is_finite()
        || color[3] <= 0.0
    {
        return;
    }
    let rad = if radius.is_finite() { radius } else { 0.0 };
    let r = rad.clamp(0.0, (0.5 * w.min(h)).max(0.0));
    let fb_w = fb.width as i64;
    let fb_h = fb.height as i64;
    let x0 = (floorf(x) as i64).clamp(0, fb_w) as i32;
    let y0 = (floorf(y) as i64).clamp(0, fb_h) as i32;
    let x1 = (ceilf(x + w) as i64).clamp(x0 as i64, fb_w) as i32;
    let y1 = (ceilf(y + h) as i64).clamp(y0 as i64, fb_h) as i32;
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    if !cx.is_finite() || !cy.is_finite() {
        return;
    }
    let hx = (w * 0.5 - r).max(0.0);
    let hy = (h * 0.5 - r).max(0.0);
    let stride = fb.width as usize;
    let opaque = color[3] >= 1.0;
    let opaque_col = [color[0].max(0.0), color[1].max(0.0), color[2].max(0.0), 1.0];

    let inner_x0 = (ceilf(cx - hx - 0.5) as i64).clamp(x0 as i64, x1 as i64) as i32;
    let inner_x1 = (floorf(cx + hx - 0.5) as i64)
        .saturating_add(1)
        .clamp(inner_x0 as i64, x1 as i64) as i32;

    for py in y0..y1 {
        let fy = py as f32 + 0.5;
        let qy = (absf(fy - cy) - hy).max(0.0);
        let row = &mut fb.pixels[py as usize * stride..py as usize * stride + stride];

        for px in x0..inner_x0 {
            let fx = px as f32 + 0.5;
            let qx = (absf(fx - cx) - hx).max(0.0);
            let dist = sqrtf(qx * qx + qy * qy) - r;
            let cov = clamp01(0.5 - dist);
            if cov > 0.0 {
                let mut c = color;
                c[3] *= cov;
                blend_over_linear(&mut row[px as usize], c);
            }
        }

        if inner_x0 < inner_x1 {
            let cov = clamp01(0.5 + r - qy);
            if cov >= 1.0 {
                if opaque {
                    row[inner_x0 as usize..inner_x1 as usize].fill(opaque_col);
                } else {
                    for dst in &mut row[inner_x0 as usize..inner_x1 as usize] {
                        blend_over_linear(dst, color);
                    }
                }
            } else if cov > 0.0 {
                let mut c = color;
                c[3] *= cov;
                for dst in &mut row[inner_x0 as usize..inner_x1 as usize] {
                    blend_over_linear(dst, c);
                }
            }
        }

        for px in inner_x1..x1 {
            let fx = px as f32 + 0.5;
            let qx = (absf(fx - cx) - hx).max(0.0);
            let dist = sqrtf(qx * qx + qy * qy) - r;
            let cov = clamp01(0.5 - dist);
            if cov > 0.0 {
                let mut c = color;
                c[3] *= cov;
                blend_over_linear(&mut row[px as usize], c);
            }
        }
    }
}

fn fill_circle_fast(
    fb: &mut FrameBuffer,
    cx: f32,
    cy: f32,
    radius: f32,
    color: LinearRgba,
) {
    if !radius.is_finite()
        || radius <= 0.0
        || !color[3].is_finite()
        || color[3] <= 0.0
        || !cx.is_finite()
        || !cy.is_finite()
    {
        return;
    }
    let outer_r = radius + 0.5;
    let outer_r_sq = outer_r * outer_r;
    let inner_r = (radius - 0.5).max(0.0);
    let inner_r_sq = inner_r * inner_r;
    let fb_w = fb.width as i64;
    let fb_h = fb.height as i64;
    let x0 = (floorf(cx - radius - 1.0) as i64).clamp(0, fb_w) as i32;
    let y0 = (floorf(cy - radius - 1.0) as i64).clamp(0, fb_h) as i32;
    let x1 = (ceilf(cx + radius + 1.0) as i64).clamp(x0 as i64, fb_w) as i32;
    let y1 = (ceilf(cy + radius + 1.0) as i64).clamp(y0 as i64, fb_h) as i32;
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let stride = fb.width as usize;
    for py in y0..y1 {
        let dy = (py as f32 + 0.5) - cy;
        let dy2 = dy * dy;
        if dy2 >= outer_r_sq {
            continue;
        }
        let span = sqrtf(outer_r_sq - dy2);
        let rx0 = ((cx - span - 1.0) as i64).clamp(x0 as i64, x1 as i64) as i32;
        let rx1 = ((cx + span + 1.0) as i64)
            .saturating_add(1)
            .clamp(rx0 as i64, x1 as i64) as i32;
        let row = &mut fb.pixels[py as usize * stride..py as usize * stride + stride];
        for px in rx0..rx1 {
            let dx = (px as f32 + 0.5) - cx;
            let dist_sq = dx * dx + dy2;
            if dist_sq < outer_r_sq {
                if radius >= 0.5 && dist_sq <= inner_r_sq {
                    blend_over_linear(&mut row[px as usize], color);
                } else {
                    let cov = clamp01(outer_r - sqrtf(dist_sq));
                    if cov > 0.0 {
                        let mut c = color;
                        c[3] *= cov;
                        blend_over_linear(&mut row[px as usize], c);
                    }
                }
            }
        }
    }
}

fn draw_line_fast(
    fb: &mut FrameBuffer,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    thickness: f32,
    color: LinearRgba,
) {
    if !color[3].is_finite()
        || color[3] <= 0.0
        || !thickness.is_finite()
        || thickness <= 0.0
        || !x0.is_finite()
        || !y0.is_finite()
        || !x1.is_finite()
        || !y1.is_finite()
    {
        return;
    }
    let half_t = (thickness * 0.5).max(0.5);
    let outer_r = half_t + 0.5;
    let outer_r_sq = outer_r * outer_r;
    let inner_r = (outer_r - 1.0).max(0.0);
    let inner_r_sq = inner_r * inner_r;
    let fb_w = fb.width as i64;
    let fb_h = fb.height as i64;
    let min_x = (floorf(x0.min(x1) - half_t - 1.0) as i64).clamp(0, fb_w) as i32;
    let min_y = (floorf(y0.min(y1) - half_t - 1.0) as i64).clamp(0, fb_h) as i32;
    let max_x = (ceilf(x0.max(x1) + half_t + 1.0) as i64).clamp(min_x as i64, fb_w) as i32;
    let max_y = (ceilf(y0.max(y1) + half_t + 1.0) as i64).clamp(min_y as i64, fb_h) as i32;
    if min_x >= max_x || min_y >= max_y {
        return;
    }

    let vx = x1 - x0;
    let vy = y1 - y0;
    let len2 = vx * vx + vy * vy;
    if !len2.is_finite() || len2 <= 1e-6 {
        if len2 <= 1e-6 {
            fill_circle_fast(fb, x0, y0, half_t, color);
        }
        return;
    }

    let inv_len2 = 1.0 / len2;
    let stride = fb.width as usize;
    let has_y_slope = absf(vy) > 1e-4;
    let inv_vy = if has_y_slope { 1.0 / vy } else { 0.0 };

    for py in min_y..max_y {
        let fy = py as f32 + 0.5;
        let (rx0, rx1) = if has_y_slope {
            let t_a = ((fy - outer_r - y0) * inv_vy).clamp(0.0, 1.0);
            let t_b = ((fy + outer_r - y0) * inv_vy).clamp(0.0, 1.0);
            let xa = x0 + t_a * vx;
            let xb = x0 + t_b * vx;
            let lo = ((xa.min(xb) - outer_r - 1.0) as i64).clamp(min_x as i64, max_x as i64) as i32;
            let hi = ((xa.max(xb) + outer_r + 1.0) as i64)
                .saturating_add(1)
                .clamp(lo as i64, max_x as i64) as i32;
            (lo, hi)
        } else {
            (min_x, max_x)
        };
        if rx0 >= rx1 {
            continue;
        }
        let dy0 = fy - y0;
        let row = &mut fb.pixels[py as usize * stride..py as usize * stride + stride];
        for px in rx0..rx1 {
            let fx = px as f32 + 0.5;
            let dx0 = fx - x0;
            let t = clamp01((dx0 * vx + dy0 * vy) * inv_len2);
            let dx = dx0 - t * vx;
            let dy = dy0 - t * vy;
            let dist_sq = dx * dx + dy * dy;
            if dist_sq < outer_r_sq {
                if inner_r > 0.0 && dist_sq <= inner_r_sq {
                    blend_over_linear(&mut row[px as usize], color);
                } else {
                    let cov = clamp01(outer_r - sqrtf(dist_sq));
                    if cov > 0.0 {
                        let mut c = color;
                        c[3] *= cov;
                        blend_over_linear(&mut row[px as usize], c);
                    }
                }
            }
        }
    }
}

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
                fill_rounded_rect_fast(&mut fb, bx, mid - lh, bar_w, lh, cfg.corner_radius_px, col);
            }
            if rh > 0.5 {
                fill_rounded_rect_fast(&mut fb, bx, mid, bar_w, rh, cfg.corner_radius_px, col);
            }
            if cfg.show_peak_caps {
                let cap = analyzer.peak_caps.get(i).copied().unwrap_or(0.0);
                let p = clamp01(cap) * half_span;
                fill_rect_fast(
                    &mut fb,
                    bx_i,
                    (mid - p - 2.0) as i64,
                    bw_i,
                    2,
                    cfg.peak_cap_color,
                );
                fill_rect_fast(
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
                fill_rounded_rect_fast(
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
                fill_rect_fast(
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
        draw_line_fast(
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
            fill_circle_fast(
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
        draw_line_fast(&mut fb, cx - rad, cy, cx + rad, cy, 1.0, cfg.reticle_color);
        draw_line_fast(&mut fb, cx, cy - rad, cx, cy + rad, 1.0, cfg.reticle_color);
        // L (-45 deg) and R (+45 deg) stereo axes.
        let d = rad * FRAC_1_SQRT_2;
        draw_line_fast(&mut fb, cx - d, cy - d, cx + d, cy + d, 1.0, cfg.reticle_color);
        draw_line_fast(&mut fb, cx + d, cy - d, cx - d, cy + d, 1.0, cfg.reticle_color);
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
        fill_circle_fast(&mut fb, px, py, cfg.trace_thickness_px, cfg.trace_color);
    } else if stereo_samples.len() >= 2 {
        let (mut prev_x, mut prev_y) = project(stereo_samples[0][0], stereo_samples[0][1]);
        for &[l, r] in &stereo_samples[1..] {
            let (nx, ny) = project(l, r);
            draw_line_fast(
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
