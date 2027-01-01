//! Voice memo & podcast post-processing ("Quick Voice Fixes") and ITU-R BS.1770-4 /
//! EBU R128 loudness & 4x oversampled True-Peak readout for `AudioClip`.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, powered by `libm` and
//! register-resident block DSP.

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::f64::consts::PI;

use crate::edit::AudioClip;
use crate::fast_math::{
    abs_f32, fast_exp2f, fast_log2f, fast_sqrtf_nonneg_simd, sanitize_f32, DB_PER_OCTAVE,
    OCTAVES_PER_DB,
};
use crate::meter::MIN_DBFS;
use crate::SerenadeError;

/// Standard podcast integrated loudness target (-16.0 LUFS).
pub const PODCAST_TARGET_LUFS: f32 = -16.0;
/// Standard broadcast/podcast True-Peak brickwall ceiling (-1.0 dBTP).
pub const TRUE_PEAK_CEILING_DBTP: f32 = -1.0;

const K_OFFSET: f64 = -0.691;
const ABS_GATE_LUFS: f64 = -70.0;
const REL_GATE_OFFSET_LU: f64 = 10.0;

/// Precomputed 12-tap Kaiser-windowed sinc (`beta = 5.2`) polyphase coefficients for 4x True-Peak.
///
/// Exact symmetry allows computing all 3 interpolated phases in 18 multiplies instead of 36:
/// - Phase 1 (0.50): symmetric (`P1[k] == P1[11 - k]`), 6 multiplies on `w[k] + w[11 - k]`.
/// - Phase 0 (0.25) & Phase 2 (0.75): mirror pair (`P2[k] == P0[11 - k]`), decomposed into
///   6 even multiplies on `w[k] + w[11 - k]` and 6 odd multiplies on `w[k] - w[11 - k]`.
const TP_P1_HALF: [f32; 6] = [
    -0.004_282_579,
    0.015_239_648,
    -0.038_339_548,
    0.083_575_606,
    -0.183_212_65,
    0.627_019_5,
];
const TP_P02_EVEN: [f32; 6] = [
    0.5 * (-0.004_390_531_2 + -0.001_962_831),
    0.5 * (0.013_863_92 + 0.008_207_818),
    0.5 * (-0.033_205_442 + -0.021_931_6),
    0.5 * (0.071_327_45 + 0.048_926_45),
    0.5 * (-0.162_690_15 + -0.105_134_72),
    0.5 * (0.897_426_55 + 0.289_563_12),
];
const TP_P02_ODD: [f32; 6] = [
    0.5 * (-0.004_390_531_2 - -0.001_962_831),
    0.5 * (0.013_863_92 - 0.008_207_818),
    0.5 * (-0.033_205_442 - -0.021_931_6),
    0.5 * (0.071_327_45 - 0.048_926_45),
    0.5 * (-0.162_690_15 - -0.105_134_72),
    0.5 * (0.897_426_55 - 0.289_563_12),
];

/// Airtight Hölder L1 upper bound over all 3 polyphase FIR kernels (`max L1 = 1.9033391...`).
/// If `max_i |x_i| * TP_L1_BOUND <= threshold`, no interpolated sample in the window can exceed `threshold`.
const TP_L1_BOUND: f32 = 1.904;

/// ITU-R BS.1770-4 / EBU R128 loudness and 4x oversampled True-Peak readout on an [`AudioClip`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoudnessReadout {
    /// Gated integrated loudness (`-70 LKFS` abs + `-10 dB` relative gate) in LUFS.
    pub integrated_lufs: f32,
    /// Maximum 400 ms momentary loudness in LUFS.
    pub momentary_max_lufs: f32,
    /// Maximum 3 s short-term loudness in LUFS.
    pub short_term_max_lufs: f32,
    /// 4x oversampled True-Peak level in dBTP.
    pub true_peak_dbtp: f32,
    /// 4x oversampled True-Peak linear amplitude.
    pub true_peak_linear: f32,
}

impl Default for LoudnessReadout {
    fn default() -> Self {
        Self {
            integrated_lufs: MIN_DBFS,
            momentary_max_lufs: MIN_DBFS,
            short_term_max_lufs: MIN_DBFS,
            true_peak_dbtp: MIN_DBFS,
            true_peak_linear: 0.0,
        }
    }
}

#[inline(always)]
fn db_to_lin(db: f32) -> f32 {
    if !db.is_finite() || db <= MIN_DBFS {
        0.0
    } else {
        fast_exp2f(db * OCTAVES_PER_DB)
    }
}

#[inline(always)]
fn lin_to_db(lin: f32) -> f32 {
    if !lin.is_finite() {
        return MIN_DBFS;
    }
    let a = abs_f32(lin);
    if a <= 1e-6 {
        MIN_DBFS
    } else {
        DB_PER_OCTAVE * fast_log2f(a)
    }
}

#[inline]
fn time_coeff(ms: f32, sample_rate: f32) -> f32 {
    let denom = ms.max(0.05) * 0.001 * sample_rate.max(1.0);
    libm::expf(-1.0 / denom)
}

#[inline]
fn mean_sq_to_lufs(mean_sq: f64) -> f32 {
    if !mean_sq.is_finite() || mean_sq <= 1e-12 {
        return MIN_DBFS;
    }
    let lufs = (K_OFFSET + 10.0 * libm::log10(mean_sq)) as f32;
    if lufs < MIN_DBFS {
        MIN_DBFS
    } else {
        lufs
    }
}

#[inline(always)]
fn cmp_f32(a: &f32, b: &f32) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

/// Validates clip channel count and sample rate before DSP processing.
fn validate_clip(clip: &AudioClip) -> Result<(usize, u32, usize), SerenadeError> {
    if clip.channels == 0 || clip.channels > 2 {
        return Err(SerenadeError::InvalidFormat(
            "channels must be 1 (mono) or 2 (stereo)",
        ));
    }
    if clip.sample_rate == 0 {
        return Err(SerenadeError::InvalidSampleRate);
    }
    let ch = clip.channels as usize;
    if clip.samples.len() % ch != 0 {
        return Err(SerenadeError::InvalidFormat(
            "samples length not aligned to channel count",
        ));
    }
    let frames = clip.samples.len() / ch;
    Ok((ch, clip.sample_rate, frames))
}

/// Evaluates all 4 phases (original center + 3 polyphase interpolations) on a 12-sample window
/// using 18 multiplies via even/odd symmetry.
#[inline(always)]
fn eval_true_peak_window(w: &[f32; 12]) -> f32 {
    let s0 = w[0] + w[11];
    let s1 = w[1] + w[10];
    let s2 = w[2] + w[9];
    let s3 = w[3] + w[8];
    let s4 = w[4] + w[7];
    let s5 = w[5] + w[6];

    let d0 = w[0] - w[11];
    let d1 = w[1] - w[10];
    let d2 = w[2] - w[9];
    let d3 = w[3] - w[8];
    let d4 = w[4] - w[7];
    let d5 = w[5] - w[6];

    let p1 = s0 * TP_P1_HALF[0]
        + s1 * TP_P1_HALF[1]
        + s2 * TP_P1_HALF[2]
        + s3 * TP_P1_HALF[3]
        + s4 * TP_P1_HALF[4]
        + s5 * TP_P1_HALF[5];

    let even = s0 * TP_P02_EVEN[0]
        + s1 * TP_P02_EVEN[1]
        + s2 * TP_P02_EVEN[2]
        + s3 * TP_P02_EVEN[3]
        + s4 * TP_P02_EVEN[4]
        + s5 * TP_P02_EVEN[5];

    let odd = d0 * TP_P02_ODD[0]
        + d1 * TP_P02_ODD[1]
        + d2 * TP_P02_ODD[2]
        + d3 * TP_P02_ODD[3]
        + d4 * TP_P02_ODD[4]
        + d5 * TP_P02_ODD[5];

    let a_center = abs_f32(w[5]);
    let a_p1 = abs_f32(p1);
    let a_p0 = abs_f32(even + odd);
    let a_p2 = abs_f32(even - odd);

    let m01 = if a_center > a_p1 { a_center } else { a_p1 };
    let m23 = if a_p0 > a_p2 { a_p0 } else { a_p2 };
    if m01 > m23 { m01 } else { m23 }
}

/// Scans `len` consecutive 12-tap windows in `buf` (`buf.len() >= len + 11`) and updates `max_peak`.
/// Uses the Hölder L1 bound to skip the FIR completely whenever no sample in the block can beat `max_peak`.
#[inline]
fn scan_true_peak_block(buf: &[f32], len: usize, mut max_peak: f32) -> f32 {
    let mut chunk_max = 0.0f32;
    for &s in &buf[..len + 11] {
        let a = abs_f32(s);
        if a > chunk_max {
            chunk_max = a;
        }
    }
    if chunk_max * TP_L1_BOUND <= max_peak {
        return max_peak;
    }
    for i in 0..len {
        let w: &[f32; 12] = (&buf[i..i + 12]).try_into().unwrap();
        let p = eval_true_peak_window(w);
        if p > max_peak {
            max_peak = p;
        }
    }
    max_peak
}

/// Standalone 4x True-Peak scanner (no K-weighting or LUFS allocation).
fn measure_true_peak_linear(samples: &[f32], ch: usize, total_frames: usize) -> f32 {
    if total_frames == 0 {
        return 0.0;
    }
    const BLOCK: usize = 256;
    let mut max_peak = 0.0f32;

    if ch == 1 {
        let mut buf = [0.0f32; BLOCK + 11];
        let mut pos = 0usize;
        while pos < total_frames {
            let n = (total_frames - pos).min(BLOCK);
            for i in 0..n {
                buf[11 + i] = sanitize_f32(samples[pos + i]);
            }
            max_peak = scan_true_peak_block(&buf, n, max_peak);
            for k in 0..11 {
                buf[k] = buf[n + k];
            }
            pos += n;
        }
        // Flush 6 trailing zeros to match TruePeak4x::flush
        for i in 0..6 {
            buf[11 + i] = 0.0;
        }
        max_peak = scan_true_peak_block(&buf, 6, max_peak);
    } else {
        let mut buf0 = [0.0f32; BLOCK + 11];
        let mut buf1 = [0.0f32; BLOCK + 11];
        let mut pos = 0usize;
        while pos < total_frames {
            let n = (total_frames - pos).min(BLOCK);
            let pairs = &samples[pos * 2..(pos + n) * 2];
            for (i, pair) in pairs.chunks_exact(2).enumerate() {
                buf0[11 + i] = sanitize_f32(pair[0]);
                buf1[11 + i] = sanitize_f32(pair[1]);
            }
            max_peak = scan_true_peak_block(&buf0, n, max_peak);
            max_peak = scan_true_peak_block(&buf1, n, max_peak);
            for k in 0..11 {
                buf0[k] = buf0[n + k];
                buf1[k] = buf1[n + k];
            }
            pos += n;
        }
        for i in 0..6 {
            buf0[11 + i] = 0.0;
            buf1[11 + i] = 0.0;
        }
        max_peak = scan_true_peak_block(&buf0, 6, max_peak);
        max_peak = scan_true_peak_block(&buf1, 6, max_peak);
    }
    max_peak
}

/// `f64` biquad filter coefficients (state kept in local registers in hot loops).
#[derive(Clone, Copy, Debug)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoeffs {
    fn notch(freq_hz: f64, q: f64, sr: f64) -> Self {
        let fc = freq_hz.clamp(5.0, sr * 0.45);
        let q = q.clamp(0.5, 100.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = libm::cos(w0);
        let alpha = libm::sin(w0) / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: 1.0 / a0,
            b1: (-2.0 * cos_w0) / a0,
            b2: 1.0 / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn k_stage1(sample_rate: u32) -> Self {
        if sample_rate == 48_000 {
            return Self {
                b0: 1.53512485958697,
                b1: -2.69169618940638,
                b2: 1.19839281085285,
                a1: -1.69065929318241,
                a2: 0.73248077421585,
            };
        }
        let fs = (sample_rate as f64).max(8000.0);
        let f0 = 1681.974450955533;
        let g_db = 3.999843853973347;
        let q = 0.7071752369554196;
        let k = libm::tan(PI * f0 / fs);
        let vh = libm::pow(10.0, g_db / 20.0);
        let vb = libm::pow(vh, 0.4996667741545416);
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: (vh + vb * k / q + k * k) / a0,
            b1: 2.0 * (k * k - vh) / a0,
            b2: (vh - vb * k / q + k * k) / a0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
        }
    }

    fn k_stage2(sample_rate: u32) -> Self {
        if sample_rate == 48_000 {
            return Self {
                b0: 1.0,
                b1: -2.0,
                b2: 1.0,
                a1: -1.99004745483398,
                a2: 0.99007225036621,
            };
        }
        let fs = (sample_rate as f64).max(8000.0);
        let f0 = 38.13547087602444;
        let q = 0.5003270373238773;
        let k = libm::tan(PI * f0 / fs);
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
        }
    }
}

#[derive(Clone, Debug)]
struct Allpass1 {
    coeff: f64,
    x1: [f64; 2],
    y1: [f64; 2],
}

impl Allpass1 {
    fn new(freq_hz: f64, sr: f64) -> Self {
        let fc = freq_hz.clamp(5.0, sr * 0.45);
        let k = libm::tan(PI * fc / sr);
        Self {
            coeff: (k - 1.0) / (k + 1.0),
            x1: [0.0; 2],
            y1: [0.0; 2],
        }
    }

    #[inline(always)]
    fn step_mono(&mut self, x: f64) -> f64 {
        let y = self.coeff * (x - self.y1[0]) + self.x1[0];
        self.x1[0] = x;
        self.y1[0] = y;
        y
    }

    #[inline(always)]
    fn step_stereo(&mut self, xl: f64, xr: f64) -> (f64, f64) {
        let yl = self.coeff * (xl - self.y1[0]) + self.x1[0];
        let yr = self.coeff * (xr - self.y1[1]) + self.x1[1];
        self.x1[0] = xl;
        self.y1[0] = yl;
        self.x1[1] = xr;
        self.y1[1] = yr;
        (yl, yr)
    }

    fn flush_denormals(&mut self) {
        for c in 0..2 {
            if self.y1[c] * self.y1[c] < 1e-60 {
                self.y1[c] = 0.0;
            }
        }
    }

    fn reset(&mut self) {
        self.x1 = [0.0; 2];
        self.y1 = [0.0; 2];
    }
}

/// Shared-pole Direct Form II Linkwitz-Riley 2nd-order crossover (`Q = 0.5`).
///
/// Computes both `low` and `-high` from a single pole recursion (4 multiplies and 2 states
/// instead of 10 multiplies and 4 states), mathematically identical to dual biquads.
#[derive(Clone, Copy, Debug)]
struct Lr2 {
    a1: f64,
    a2: f64,
    b0_lp: f64,
    neg_b0_hp: f64,
    w1: [f64; 2],
    w2: [f64; 2],
}

impl Lr2 {
    fn new(freq_hz: f64, sr: f64) -> Self {
        let fc = freq_hz.clamp(5.0, sr * 0.45);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = libm::cos(w0);
        let alpha = libm::sin(w0); // sin(w0) / (2 * 0.5)
        let a0 = 1.0 + alpha;
        Self {
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            b0_lp: 0.5 * (1.0 - cos_w0) / a0,
            neg_b0_hp: -0.5 * (1.0 + cos_w0) / a0,
            w1: [0.0; 2],
            w2: [0.0; 2],
        }
    }

    #[inline(always)]
    fn step_mono(&mut self, x: f64) -> (f64, f64) {
        let w0 = x - self.a1 * self.w1[0] - self.a2 * self.w2[0];
        let sum_e = w0 + self.w2[0];
        let two_w1 = self.w1[0] + self.w1[0];
        let lo = self.b0_lp * (sum_e + two_w1);
        let hi = self.neg_b0_hp * (sum_e - two_w1);
        self.w2[0] = self.w1[0];
        self.w1[0] = w0;
        (lo, hi)
    }

    #[inline(always)]
    fn step_stereo(&mut self, xl: f64, xr: f64) -> ((f64, f64), (f64, f64)) {
        let w0l = xl - self.a1 * self.w1[0] - self.a2 * self.w2[0];
        let w0r = xr - self.a1 * self.w1[1] - self.a2 * self.w2[1];
        let sum_el = w0l + self.w2[0];
        let sum_er = w0r + self.w2[1];
        let two_w1l = self.w1[0] + self.w1[0];
        let two_w1r = self.w1[1] + self.w1[1];
        let lol = self.b0_lp * (sum_el + two_w1l);
        let lor = self.b0_lp * (sum_er + two_w1r);
        let hil = self.neg_b0_hp * (sum_el - two_w1l);
        let hir = self.neg_b0_hp * (sum_er - two_w1r);
        self.w2[0] = self.w1[0];
        self.w1[0] = w0l;
        self.w2[1] = self.w1[1];
        self.w1[1] = w0r;
        ((lol, lor), (hil, hir))
    }

    fn flush_denormals(&mut self) {
        for c in 0..2 {
            if self.w1[c] * self.w1[c] < 1e-60 {
                self.w1[c] = 0.0;
            }
            if self.w2[c] * self.w2[c] < 1e-60 {
                self.w2[c] = 0.0;
            }
        }
    }

    fn reset(&mut self) {
        self.w1 = [0.0; 2];
        self.w2 = [0.0; 2];
    }
}

/// Measures ITU-R BS.1770-4 / EBU R128 loudness and 4x True-Peak on an [`AudioClip`].
pub fn measure_loudness(clip: &AudioClip) -> Result<LoudnessReadout, SerenadeError> {
    let (ch, sr, total_frames) = validate_clip(clip)?;
    if total_frames == 0 {
        return Ok(LoudnessReadout::default());
    }

    let s1 = BiquadCoeffs::k_stage1(sr);
    let s2 = BiquadCoeffs::k_stage2(sr);

    let sub_block_frames = (sr as usize / 10).max(1);
    let mut sub_blocks = Vec::new();
    let expected_blocks = total_frames / sub_block_frames + 1;
    sub_blocks
        .try_reserve(expected_blocks)
        .map_err(|_| SerenadeError::AllocationFailed)?;

    let mut cur_sum_sq = 0.0f64;
    let mut cur_frames = 0usize;
    let mut total_sum_sq = 0.0f64;

    // Track momentary (4-block) and short-term (30-block) max in linear mean-square energy
    // using O(1) sliding sums; convert to LUFS once at the end instead of twice per 100 ms.
    let mut m_sum = 0.0f64;
    let mut st_sum = 0.0f64;
    let mut max_m_mean_sq = 0.0f64;
    let mut max_st_mean_sq = 0.0f64;
    let inv_sub = 1.0 / (sub_block_frames as f64);

    let mut push_sub_block = |block_mean_sq: f64| {
        sub_blocks.push(block_mean_sq);
        let n = sub_blocks.len();
        m_sum += block_mean_sq;
        if n > 4 {
            m_sum -= sub_blocks[n - 5];
        }
        if n >= 4 {
            let m_avg = 0.25 * m_sum;
            if m_avg > max_m_mean_sq {
                max_m_mean_sq = m_avg;
            }
        }
        st_sum += block_mean_sq;
        if n > 30 {
            st_sum -= sub_blocks[n - 31];
            let st_avg = st_sum * (1.0 / 30.0);
            if st_avg > max_st_mean_sq {
                max_st_mean_sq = st_avg;
            }
        } else {
            let st_avg = st_sum / (n as f64);
            if st_avg > max_st_mean_sq {
                max_st_mean_sq = st_avg;
            }
        }
    };

    const BLOCK: usize = 256;
    let mut max_tp = 0.0f32;

    if ch == 1 {
        let mut buf = [0.0f32; BLOCK + 11];
        let mut z1_1 = 0.0f64;
        let mut z2_1 = 0.0f64;
        let mut z1_2 = 0.0f64;
        let mut z2_2 = 0.0f64;
        let mut pos = 0usize;

        while pos < total_frames {
            let n = (total_frames - pos).min(BLOCK);
            let slice = &clip.samples[pos..pos + n];
            for i in 0..n {
                let x = sanitize_f32(slice[i]);
                buf[11 + i] = x;

                let v = x as f64;
                let y1 = s1.b0 * v + z1_1;
                z1_1 = s1.b1 * v - s1.a1 * y1 + z2_1;
                z2_1 = s1.b2 * v - s1.a2 * y1;

                // k_stage2 always has b0 = 1.0, b1 = -2.0, b2 = 1.0
                let y2 = y1 + z1_2;
                z1_2 = -2.0 * y1 - s2.a1 * y2 + z2_2;
                z2_2 = y1 - s2.a2 * y2;

                let sq = y2 * y2;
                cur_sum_sq += sq;
                total_sum_sq += sq;
                cur_frames += 1;
                if cur_frames == sub_block_frames {
                    push_sub_block(cur_sum_sq * inv_sub);
                    cur_sum_sq = 0.0;
                    cur_frames = 0;
                }
            }
            max_tp = scan_true_peak_block(&buf, n, max_tp);
            for k in 0..11 {
                buf[k] = buf[n + k];
            }
            pos += n;
        }
        for i in 0..6 {
            buf[11 + i] = 0.0;
        }
        max_tp = scan_true_peak_block(&buf, 6, max_tp);
    } else {
        let mut buf0 = [0.0f32; BLOCK + 11];
        let mut buf1 = [0.0f32; BLOCK + 11];
        let mut z1_1l = 0.0f64;
        let mut z2_1l = 0.0f64;
        let mut z1_1r = 0.0f64;
        let mut z2_1r = 0.0f64;
        let mut z1_2l = 0.0f64;
        let mut z2_2l = 0.0f64;
        let mut z1_2r = 0.0f64;
        let mut z2_2r = 0.0f64;
        let mut pos = 0usize;

        while pos < total_frames {
            let n = (total_frames - pos).min(BLOCK);
            let slice = &clip.samples[pos * 2..(pos + n) * 2];
            for (i, pair) in slice.chunks_exact(2).enumerate() {
                let xl = sanitize_f32(pair[0]);
                let xr = sanitize_f32(pair[1]);
                buf0[11 + i] = xl;
                buf1[11 + i] = xr;

                let vl = xl as f64;
                let vr = xr as f64;

                let y1l = s1.b0 * vl + z1_1l;
                let y1r = s1.b0 * vr + z1_1r;
                z1_1l = s1.b1 * vl - s1.a1 * y1l + z2_1l;
                z1_1r = s1.b1 * vr - s1.a1 * y1r + z2_1r;
                z2_1l = s1.b2 * vl - s1.a2 * y1l;
                z2_1r = s1.b2 * vr - s1.a2 * y1r;

                let y2l = y1l + z1_2l;
                let y2r = y1r + z1_2r;
                z1_2l = -2.0 * y1l - s2.a1 * y2l + z2_2l;
                z1_2r = -2.0 * y1r - s2.a1 * y2r + z2_2r;
                z2_2l = y1l - s2.a2 * y2l;
                z2_2r = y1r - s2.a2 * y2r;

                let sq = y2l * y2l + y2r * y2r;
                cur_sum_sq += sq;
                total_sum_sq += sq;
                cur_frames += 1;
                if cur_frames == sub_block_frames {
                    push_sub_block(cur_sum_sq * inv_sub);
                    cur_sum_sq = 0.0;
                    cur_frames = 0;
                }
            }
            max_tp = scan_true_peak_block(&buf0, n, max_tp);
            max_tp = scan_true_peak_block(&buf1, n, max_tp);
            for k in 0..11 {
                buf0[k] = buf0[n + k];
                buf1[k] = buf1[n + k];
            }
            pos += n;
        }
        for i in 0..6 {
            buf0[11 + i] = 0.0;
            buf1[11 + i] = 0.0;
        }
        max_tp = scan_true_peak_block(&buf0, 6, max_tp);
        max_tp = scan_true_peak_block(&buf1, 6, max_tp);
    }

    let tp_lin = max_tp;
    let tp_dbtp = lin_to_db(tp_lin);
    let mut momentary_max = if sub_blocks.len() >= 4 {
        mean_sq_to_lufs(max_m_mean_sq)
    } else {
        MIN_DBFS
    };
    let mut short_term_max = if !sub_blocks.is_empty() {
        mean_sq_to_lufs(max_st_mean_sq)
    } else {
        MIN_DBFS
    };

    let integrated_lufs = if sub_blocks.len() < 4 {
        let lufs = mean_sq_to_lufs(total_sum_sq / (total_frames as f64));
        if momentary_max == MIN_DBFS {
            momentary_max = lufs;
        }
        if short_term_max == MIN_DBFS {
            short_term_max = lufs;
        }
        if lufs <= ABS_GATE_LUFS as f32 {
            MIN_DBFS
        } else {
            lufs
        }
    } else {
        let abs_thresh = libm::pow(10.0, (ABS_GATE_LUFS - K_OFFSET) / 10.0);
        let mut abs_sum = 0.0f64;
        let mut abs_count = 0usize;
        for w in sub_blocks.windows(4) {
            let z = 0.25 * (w[0] + w[1] + w[2] + w[3]);
            if z > abs_thresh {
                abs_sum += z;
                abs_count += 1;
            }
        }
        if abs_count == 0 {
            MIN_DBFS
        } else {
            let gamma_r =
                K_OFFSET + 10.0 * libm::log10(abs_sum / abs_count as f64) - REL_GATE_OFFSET_LU;
            let rel_thresh = libm::pow(10.0, (gamma_r - K_OFFSET) / 10.0);
            let mut rel_sum = 0.0f64;
            let mut rel_count = 0usize;
            for w in sub_blocks.windows(4) {
                let z = 0.25 * (w[0] + w[1] + w[2] + w[3]);
                if z > abs_thresh && z > rel_thresh {
                    rel_sum += z;
                    rel_count += 1;
                }
            }
            if rel_count == 0 {
                MIN_DBFS
            } else {
                mean_sq_to_lufs(rel_sum / rel_count as f64)
            }
        }
    };

    Ok(LoudnessReadout {
        integrated_lufs,
        momentary_max_lufs: momentary_max,
        short_term_max_lufs: short_term_max,
        true_peak_dbtp: tp_dbtp,
        true_peak_linear: tp_lin,
    })
}

/// Removes 50 Hz / 60 Hz AC mains hum and up to its 6th harmonic from an [`AudioClip`].
///
/// Uses a fused 6-stage register-resident cascade (exploiting notch symmetry `b0 == b2`,
/// `b1 == a1` for 4 multiplies per notch) so out-of-order CPU pipelines overlap all 6
/// biquads across consecutive samples simultaneously.
pub fn clean_hum(clip: &mut AudioClip, hum_hz: f32) -> Result<(), SerenadeError> {
    if !hum_hz.is_finite() || !(20.0..=120.0).contains(&hum_hz) {
        return Err(SerenadeError::InvalidParameter(
            "hum_hz must be finite and within 20..=120 Hz",
        ));
    }
    let (ch, sr, total_frames) = validate_clip(clip)?;
    if total_frames == 0 {
        return Ok(());
    }

    let sr_f64 = sr as f64;
    let mut b0 = [1.0f64; 6];
    let mut a1 = [0.0f64; 6];
    let mut a2 = [0.0f64; 6];
    let mut notch_count = 0usize;
    for h in 1..=6 {
        let f = (hum_hz as f64) * (h as f64);
        if f < sr_f64 * 0.45 {
            let n = BiquadCoeffs::notch(f, 25.0, sr_f64);
            b0[notch_count] = n.b0;
            a1[notch_count] = n.a1;
            a2[notch_count] = n.a2;
            notch_count += 1;
        }
    }
    if notch_count == 0 {
        return Ok(());
    }

    if ch == 1 {
        let mut z1 = [0.0f64; 6];
        let mut z2 = [0.0f64; 6];
        if notch_count == 6 {
            for s in &mut clip.samples {
                let mut v = sanitize_f32(*s) as f64;
                for k in 0..6 {
                    let y = b0[k] * v + z1[k];
                    z1[k] = a1[k] * (v - y) + z2[k];
                    z2[k] = b0[k] * v - a2[k] * y;
                    v = y;
                }
                *s = v as f32;
            }
        } else {
            for s in &mut clip.samples {
                let mut v = sanitize_f32(*s) as f64;
                for k in 0..notch_count {
                    let y = b0[k] * v + z1[k];
                    z1[k] = a1[k] * (v - y) + z2[k];
                    z2[k] = b0[k] * v - a2[k] * y;
                    v = y;
                }
                *s = v as f32;
            }
        }
    } else {
        let mut z1l = [0.0f64; 6];
        let mut z2l = [0.0f64; 6];
        let mut z1r = [0.0f64; 6];
        let mut z2r = [0.0f64; 6];
        if notch_count == 6 {
            for pair in clip.samples.chunks_exact_mut(2) {
                let mut vl = sanitize_f32(pair[0]) as f64;
                let mut vr = sanitize_f32(pair[1]) as f64;
                for k in 0..6 {
                    let yl = b0[k] * vl + z1l[k];
                    let yr = b0[k] * vr + z1r[k];
                    z1l[k] = a1[k] * (vl - yl) + z2l[k];
                    z1r[k] = a1[k] * (vr - yr) + z2r[k];
                    z2l[k] = b0[k] * vl - a2[k] * yl;
                    z2r[k] = b0[k] * vr - a2[k] * yr;
                    vl = yl;
                    vr = yr;
                }
                pair[0] = vl as f32;
                pair[1] = vr as f32;
            }
        } else {
            for pair in clip.samples.chunks_exact_mut(2) {
                let mut vl = sanitize_f32(pair[0]) as f64;
                let mut vr = sanitize_f32(pair[1]) as f64;
                for k in 0..notch_count {
                    let yl = b0[k] * vl + z1l[k];
                    let yr = b0[k] * vr + z1r[k];
                    z1l[k] = a1[k] * (vl - yl) + z2l[k];
                    z1r[k] = a1[k] * (vr - yr) + z2r[k];
                    z2l[k] = b0[k] * vl - a2[k] * yl;
                    z2r[k] = b0[k] * vr - a2[k] * yr;
                    vl = yl;
                    vr = yr;
                }
                pair[0] = vl as f32;
                pair[1] = vr as f32;
            }
        }
    }
    Ok(())
}

/// Phase-aligned 8-band Linkwitz-Riley + Allpass filterbank using shared-pole DF2
/// crossovers and fused sample-pipelined evaluation.
struct Bank8 {
    s1500: Lr2,
    s400: Lr2,
    s5000: Lr2,
    s180: Lr2,
    s800: Lr2,
    s2800: Lr2,
    s8500: Lr2,
    ap_l_5000: Allpass1,
    ap_l_2800: Allpass1,
    ap_l_8500: Allpass1,
    ap_h_400: Allpass1,
    ap_h_180: Allpass1,
    ap_h_800: Allpass1,
    ap_ll_800: Allpass1,
    ap_lh_180: Allpass1,
    ap_hl_8500: Allpass1,
    ap_hh_2800: Allpass1,
}

impl Bank8 {
    fn new(sr: f64) -> Self {
        let scale = (sr / 48_000.0).min(1.0);
        let f1500 = 1500.0 * scale;
        let f400 = 400.0 * scale;
        let f5000 = 5000.0 * scale;
        let f180 = 180.0 * scale;
        let f800 = 800.0 * scale;
        let f2800 = 2800.0 * scale;
        let f8500 = 8500.0 * scale;
        Self {
            s1500: Lr2::new(f1500, sr),
            s400: Lr2::new(f400, sr),
            s5000: Lr2::new(f5000, sr),
            s180: Lr2::new(f180, sr),
            s800: Lr2::new(f800, sr),
            s2800: Lr2::new(f2800, sr),
            s8500: Lr2::new(f8500, sr),
            ap_l_5000: Allpass1::new(f5000, sr),
            ap_l_2800: Allpass1::new(f2800, sr),
            ap_l_8500: Allpass1::new(f8500, sr),
            ap_h_400: Allpass1::new(f400, sr),
            ap_h_180: Allpass1::new(f180, sr),
            ap_h_800: Allpass1::new(f800, sr),
            ap_ll_800: Allpass1::new(f800, sr),
            ap_lh_180: Allpass1::new(f180, sr),
            ap_hl_8500: Allpass1::new(f8500, sr),
            ap_hh_2800: Allpass1::new(f2800, sr),
        }
    }

    #[inline(always)]
    fn split_mono(&mut self, x: f64) -> [f32; 8] {
        let (mut l, mut h) = self.s1500.step_mono(x);
        l = self.ap_l_5000.step_mono(l);
        h = self.ap_h_400.step_mono(h);
        l = self.ap_l_2800.step_mono(l);
        h = self.ap_h_180.step_mono(h);
        l = self.ap_l_8500.step_mono(l);
        h = self.ap_h_800.step_mono(h);

        let (ll, lh) = self.s400.step_mono(l);
        let (hl, hh) = self.s5000.step_mono(h);

        let ll = self.ap_ll_800.step_mono(ll);
        let lh = self.ap_lh_180.step_mono(lh);
        let hl = self.ap_hl_8500.step_mono(hl);
        let hh = self.ap_hh_2800.step_mono(hh);

        let (b0, b1) = self.s180.step_mono(ll);
        let (b2, b3) = self.s800.step_mono(lh);
        let (b4, b5) = self.s2800.step_mono(hl);
        let (b6, b7) = self.s8500.step_mono(hh);
        [
            b0 as f32, b1 as f32, b2 as f32, b3 as f32, b4 as f32, b5 as f32, b6 as f32, b7 as f32,
        ]
    }

    #[inline(always)]
    fn split_stereo(&mut self, xl: f64, xr: f64) -> ([f32; 8], [f32; 8]) {
        let ((mut ll, mut lr), (mut hl, mut hr)) = self.s1500.step_stereo(xl, xr);
        (ll, lr) = self.ap_l_5000.step_stereo(ll, lr);
        (hl, hr) = self.ap_h_400.step_stereo(hl, hr);
        (ll, lr) = self.ap_l_2800.step_stereo(ll, lr);
        (hl, hr) = self.ap_h_180.step_stereo(hl, hr);
        (ll, lr) = self.ap_l_8500.step_stereo(ll, lr);
        (hl, hr) = self.ap_h_800.step_stereo(hl, hr);

        let (a_ll, a_lh) = self.s400.step_stereo(ll, lr);
        let (a_hl, a_hh) = self.s5000.step_stereo(hl, hr);

        let a_ll = self.ap_ll_800.step_stereo(a_ll.0, a_ll.1);
        let a_lh = self.ap_lh_180.step_stereo(a_lh.0, a_lh.1);
        let a_hl = self.ap_hl_8500.step_stereo(a_hl.0, a_hl.1);
        let a_hh = self.ap_hh_2800.step_stereo(a_hh.0, a_hh.1);

        let (b0, b1) = self.s180.step_stereo(a_ll.0, a_ll.1);
        let (b2, b3) = self.s800.step_stereo(a_lh.0, a_lh.1);
        let (b4, b5) = self.s2800.step_stereo(a_hl.0, a_hl.1);
        let (b6, b7) = self.s8500.step_stereo(a_hh.0, a_hh.1);
        (
            [
                b0.0 as f32,
                b1.0 as f32,
                b2.0 as f32,
                b3.0 as f32,
                b4.0 as f32,
                b5.0 as f32,
                b6.0 as f32,
                b7.0 as f32,
            ],
            [
                b0.1 as f32,
                b1.1 as f32,
                b2.1 as f32,
                b3.1 as f32,
                b4.1 as f32,
                b5.1 as f32,
                b6.1 as f32,
                b7.1 as f32,
            ],
        )
    }

    fn flush_denormals(&mut self) {
        self.s1500.flush_denormals();
        self.s400.flush_denormals();
        self.s5000.flush_denormals();
        self.s180.flush_denormals();
        self.s800.flush_denormals();
        self.s2800.flush_denormals();
        self.s8500.flush_denormals();
        self.ap_l_5000.flush_denormals();
        self.ap_l_2800.flush_denormals();
        self.ap_l_8500.flush_denormals();
        self.ap_h_400.flush_denormals();
        self.ap_h_180.flush_denormals();
        self.ap_h_800.flush_denormals();
        self.ap_ll_800.flush_denormals();
        self.ap_lh_180.flush_denormals();
        self.ap_hl_8500.flush_denormals();
        self.ap_hh_2800.flush_denormals();
    }

    fn reset(&mut self) {
        self.s1500.reset();
        self.s400.reset();
        self.s5000.reset();
        self.s180.reset();
        self.s800.reset();
        self.s2800.reset();
        self.s8500.reset();
        self.ap_l_5000.reset();
        self.ap_l_2800.reset();
        self.ap_l_8500.reset();
        self.ap_h_400.reset();
        self.ap_h_180.reset();
        self.ap_h_800.reset();
        self.ap_ll_800.reset();
        self.ap_lh_180.reset();
        self.ap_hl_8500.reset();
        self.ap_hh_2800.reset();
    }
}

/// Suppresses stationary background noise / room hiss across 8 phase-aligned sub-bands
/// (`reduction_db` in `0.0..=36.0`).
pub fn suppress_background_noise(
    clip: &mut AudioClip,
    reduction_db: f32,
) -> Result<(), SerenadeError> {
    if !reduction_db.is_finite() || !(0.0..=36.0).contains(&reduction_db) {
        return Err(SerenadeError::InvalidParameter(
            "reduction_db must be within 0..=36 dB",
        ));
    }
    let (ch, sr, total_frames) = validate_clip(clip)?;
    if total_frames == 0 || reduction_db <= 0.0 {
        return Ok(());
    }

    let sr_f64 = sr as f64;
    let mut bank = Bank8::new(sr_f64);

    // Pass 1: First check dynamic range from raw waveform (zero filter cost!).
    // Only run the Pass-1 8-band filterbank if dynamic range actually qualifies for seeded floor.
    let win_frames = ((sr as usize) / 50).max(64);
    let num_wins = total_frames / win_frames;
    let mut seeded_floor = [1e-4f32; 8];
    let mut use_seeded = false;

    if num_wins >= 4 {
        let mut total_win_rms = Vec::new();
        total_win_rms
            .try_reserve(num_wins)
            .map_err(|_| SerenadeError::AllocationFailed)?;

        let inv_win_ch = 1.0 / ((win_frames * ch) as f64);
        for w in 0..num_wins {
            let start = w * win_frames * ch;
            let end = start + win_frames * ch;
            let mut tot_sq = 0.0f64;
            for &raw in &clip.samples[start..end] {
                let s = sanitize_f32(raw) as f64;
                tot_sq += s * s;
            }
            total_win_rms.push(libm::sqrt(tot_sq * inv_win_ch) as f32);
        }

        // O(N) selection of 90th and 10th percentiles (instead of O(N log N) full sort)
        let p90_idx = (num_wins * 9) / 10;
        let p10_idx = num_wins / 10;
        let (_, p90_ref, _) = total_win_rms.select_nth_unstable_by(p90_idx, cmp_f32);
        let p90_tot = *p90_ref;
        let p10_tot = if p10_idx < p90_idx {
            *total_win_rms[..p90_idx]
                .select_nth_unstable_by(p10_idx, cmp_f32)
                .1
        } else {
            p90_tot
        };

        if p10_tot > 1e-6 && p10_tot < p90_tot * 0.45 {
            use_seeded = true;
            let mut win_bands: [Vec<f32>; 8] = core::array::from_fn(|_| Vec::new());
            for wb in &mut win_bands {
                wb.try_reserve(num_wins)
                    .map_err(|_| SerenadeError::AllocationFailed)?;
            }

            let inv_win = 1.0 / (win_frames as f64);
            let inv_win_2 = 1.0 / ((win_frames * 2) as f64);

            if ch == 1 {
                for w in 0..num_wins {
                    let mut sum_sq = [0.0f64; 8];
                    let w_base = w * win_frames;
                    for &raw in &clip.samples[w_base..w_base + win_frames] {
                        let bands = bank.split_mono(sanitize_f32(raw) as f64);
                        for b in 0..8 {
                            let v64 = bands[b] as f64;
                            sum_sq[b] += v64 * v64;
                        }
                    }
                    bank.flush_denormals();
                    for b in 0..8 {
                        win_bands[b].push(libm::sqrt(sum_sq[b] * inv_win) as f32);
                    }
                }
            } else {
                for w in 0..num_wins {
                    let mut sum_sq = [0.0f64; 8];
                    let w_base = w * win_frames * 2;
                    for pair in clip.samples[w_base..w_base + win_frames * 2].chunks_exact(2) {
                        let (bl, br) =
                            bank.split_stereo(sanitize_f32(pair[0]) as f64, sanitize_f32(pair[1]) as f64);
                        for b in 0..8 {
                            let l64 = bl[b] as f64;
                            let r64 = br[b] as f64;
                            sum_sq[b] += l64 * l64 + r64 * r64;
                        }
                    }
                    bank.flush_denormals();
                    for b in 0..8 {
                        win_bands[b].push(libm::sqrt(sum_sq[b] * inv_win_2) as f32);
                    }
                }
            }

            let p15_idx = (num_wins * 15) / 100;
            for b in 0..8 {
                let (_, p15, _) = win_bands[b].select_nth_unstable_by(p15_idx, cmp_f32);
                seeded_floor[b] = (*p15).max(1e-6);
            }
            bank.reset();
        }
    }

    // Pass 2: Smooth sub-band Wiener noise suppression with 8-band SIMD-parallel inner loop
    let sr_f32 = sr as f32;
    let min_gain = db_to_lin(-reduction_db);
    let one_minus_min = 1.0 - min_gain;
    let sensitivity = 1.6f32;
    let sens_sq = sensitivity * sensitivity;
    let env_att = time_coeff(4.0, sr_f32);
    let env_rel = time_coeff(55.0, sr_f32);
    let floor_dn = time_coeff(35.0, sr_f32);
    let floor_up = time_coeff(2500.0, sr_f32);
    let gain_att = time_coeff(8.0, sr_f32);
    let gain_rel = time_coeff(85.0, sr_f32);

    let one_m_env_att = 1.0 - env_att;
    let one_m_env_rel = 1.0 - env_rel;
    let one_m_floor_dn = 1.0 - floor_dn;
    let one_m_floor_up = 1.0 - floor_up;
    let one_m_gain_att = 1.0 - gain_att;
    let one_m_gain_rel = 1.0 - gain_rel;

    let mut band_env = if use_seeded { seeded_floor } else { [0.0; 8] };
    let mut noise_floor = seeded_floor;
    let mut band_gain = [1.0f32; 8];
    let warm_up = (sr_f32 * 0.015) as usize;
    let half_warm = warm_up / 2;

    let mut thresh_sq_seeded = [0.0f32; 8];
    for b in 0..8 {
        let t = noise_floor[b] * sensitivity;
        thresh_sq_seeded[b] = t * t;
    }

    if ch == 1 {
        if use_seeded {
            for chunk in clip.samples.chunks_mut(256) {
                for sample in chunk.iter_mut() {
                    let bands = bank.split_mono(sanitize_f32(*sample) as f64);
                    let mut out = 0.0f32;
                    for b in 0..8 {
                        let s = bands[b];
                        let level = abs_f32(s);
                        let e = band_env[b];
                        let ec = if level > e { env_att } else { env_rel };
                        let omec = if level > e { one_m_env_att } else { one_m_env_rel };
                        let e = ec * e + omec * level;
                        band_env[b] = e;

                        let env_sq = e * e;
                        let num = env_sq - thresh_sq_seeded[b];
                        let excess = if num > 0.0 { num / (env_sq + 1e-12) } else { 0.0 };
                        let tg = if env_sq <= 1e-12 {
                            min_gain
                        } else {
                            min_gain + one_minus_min * fast_sqrtf_nonneg_simd(excess)
                        };

                        let g = band_gain[b];
                        let gc = if tg > g { gain_att } else { gain_rel };
                        let omgc = if tg > g { one_m_gain_att } else { one_m_gain_rel };
                        let g = gc * g + omgc * tg;
                        band_gain[b] = g;
                        out += s * g;
                    }
                    *sample = out;
                }
                bank.flush_denormals();
            }
        } else {
            let warm_end = (warm_up + 1).min(total_frames);
            for frame_idx in 0..warm_end {
                let bands = bank.split_mono(sanitize_f32(clip.samples[frame_idx]) as f64);
                let mut out = 0.0f32;
                for b in 0..8 {
                    let s = bands[b];
                    let level = abs_f32(s);
                    let e = band_env[b];
                    let ec = if level > e { env_att } else { env_rel };
                    let omec = if level > e { one_m_env_att } else { one_m_env_rel };
                    let e = ec * e + omec * level;
                    band_env[b] = e;
                    if frame_idx == half_warm {
                        noise_floor[b] = e.max(1e-6);
                    }
                    let g = band_gain[b];
                    let gc = if 1.0 > g { gain_att } else { gain_rel };
                    let omgc = if 1.0 > g { one_m_gain_att } else { one_m_gain_rel };
                    let g = gc * g + omgc;
                    band_gain[b] = g;
                    out += s * g;
                }
                clip.samples[frame_idx] = out;
            }
            for chunk in clip.samples[warm_end..].chunks_mut(256) {
                for sample in chunk.iter_mut() {
                    let bands = bank.split_mono(sanitize_f32(*sample) as f64);
                    let mut out = 0.0f32;
                    for b in 0..8 {
                        let s = bands[b];
                        let level = abs_f32(s);
                        let e = band_env[b];
                        let ec = if level > e { env_att } else { env_rel };
                        let omec = if level > e { one_m_env_att } else { one_m_env_rel };
                        let e = ec * e + omec * level;
                        band_env[b] = e;

                        let nf = noise_floor[b];
                        let fc = if e < nf { floor_dn } else { floor_up };
                        let omfc = if e < nf { one_m_floor_dn } else { one_m_floor_up };
                        let nf = (fc * nf + omfc * e).max(1e-6);
                        noise_floor[b] = nf;

                        let env_sq = e * e;
                        let num = env_sq - nf * nf * sens_sq;
                        let excess = if num > 0.0 { num / (env_sq + 1e-12) } else { 0.0 };
                        let tg = if env_sq <= 1e-12 {
                            min_gain
                        } else {
                            min_gain + one_minus_min * fast_sqrtf_nonneg_simd(excess)
                        };

                        let g = band_gain[b];
                        let gc = if tg > g { gain_att } else { gain_rel };
                        let omgc = if tg > g { one_m_gain_att } else { one_m_gain_rel };
                        let g = gc * g + omgc * tg;
                        band_gain[b] = g;
                        out += s * g;
                    }
                    *sample = out;
                }
                bank.flush_denormals();
            }
        }
    } else if use_seeded {
        for chunk in clip.samples.chunks_mut(512) {
            for pair in chunk.chunks_exact_mut(2) {
                let (bl, br) =
                    bank.split_stereo(sanitize_f32(pair[0]) as f64, sanitize_f32(pair[1]) as f64);
                let mut out_l = 0.0f32;
                let mut out_r = 0.0f32;
                for b in 0..8 {
                    let sl = bl[b];
                    let sr = br[b];
                    let level = fast_sqrtf_nonneg_simd(0.5 * (sl * sl + sr * sr));
                    let e = band_env[b];
                    let ec = if level > e { env_att } else { env_rel };
                    let omec = if level > e { one_m_env_att } else { one_m_env_rel };
                    let e = ec * e + omec * level;
                    band_env[b] = e;

                    let env_sq = e * e;
                    let num = env_sq - thresh_sq_seeded[b];
                    let excess = if num > 0.0 { num / (env_sq + 1e-12) } else { 0.0 };
                    let tg = if env_sq <= 1e-12 {
                        min_gain
                    } else {
                        min_gain + one_minus_min * fast_sqrtf_nonneg_simd(excess)
                    };

                    let g = band_gain[b];
                    let gc = if tg > g { gain_att } else { gain_rel };
                    let omgc = if tg > g { one_m_gain_att } else { one_m_gain_rel };
                    let g = gc * g + omgc * tg;
                    band_gain[b] = g;
                    out_l += sl * g;
                    out_r += sr * g;
                }
                pair[0] = out_l;
                pair[1] = out_r;
            }
            bank.flush_denormals();
        }
    } else {
        let warm_end = (warm_up + 1).min(total_frames);
        for (frame_idx, pair) in clip.samples[..warm_end * 2].chunks_exact_mut(2).enumerate() {
            let (bl, br) =
                bank.split_stereo(sanitize_f32(pair[0]) as f64, sanitize_f32(pair[1]) as f64);
            let mut out_l = 0.0f32;
            let mut out_r = 0.0f32;
            for b in 0..8 {
                let sl = bl[b];
                let sr = br[b];
                let level = fast_sqrtf_nonneg_simd(0.5 * (sl * sl + sr * sr));
                let e = band_env[b];
                let ec = if level > e { env_att } else { env_rel };
                let omec = if level > e { one_m_env_att } else { one_m_env_rel };
                let e = ec * e + omec * level;
                band_env[b] = e;
                if frame_idx == half_warm {
                    noise_floor[b] = e.max(1e-6);
                }
                let g = band_gain[b];
                let gc = if 1.0 > g { gain_att } else { gain_rel };
                let omgc = if 1.0 > g { one_m_gain_att } else { one_m_gain_rel };
                let g = gc * g + omgc;
                band_gain[b] = g;
                out_l += sl * g;
                out_r += sr * g;
            }
            pair[0] = out_l;
            pair[1] = out_r;
        }
        for chunk in clip.samples[warm_end * 2..].chunks_mut(512) {
            for pair in chunk.chunks_exact_mut(2) {
                let (bl, br) =
                    bank.split_stereo(sanitize_f32(pair[0]) as f64, sanitize_f32(pair[1]) as f64);
                let mut out_l = 0.0f32;
                let mut out_r = 0.0f32;
                for b in 0..8 {
                    let sl = bl[b];
                    let sr = br[b];
                    let level = fast_sqrtf_nonneg_simd(0.5 * (sl * sl + sr * sr));
                    let e = band_env[b];
                    let ec = if level > e { env_att } else { env_rel };
                    let omec = if level > e { one_m_env_att } else { one_m_env_rel };
                    let e = ec * e + omec * level;
                    band_env[b] = e;

                    let nf = noise_floor[b];
                    let fc = if e < nf { floor_dn } else { floor_up };
                    let omfc = if e < nf { one_m_floor_dn } else { one_m_floor_up };
                    let nf = (fc * nf + omfc * e).max(1e-6);
                    noise_floor[b] = nf;

                    let env_sq = e * e;
                    let num = env_sq - nf * nf * sens_sq;
                    let excess = if num > 0.0 { num / (env_sq + 1e-12) } else { 0.0 };
                    let tg = if env_sq <= 1e-12 {
                        min_gain
                    } else {
                        min_gain + one_minus_min * fast_sqrtf_nonneg_simd(excess)
                    };

                    let g = band_gain[b];
                    let gc = if tg > g { gain_att } else { gain_rel };
                    let omgc = if tg > g { one_m_gain_att } else { one_m_gain_rel };
                    let g = gc * g + omgc * tg;
                    band_gain[b] = g;
                    out_l += sl * g;
                    out_r += sr * g;
                }
                pair[0] = out_l;
                pair[1] = out_r;
            }
            bank.flush_denormals();
        }
    }

    Ok(())
}

/// Split-band `4.5–10 kHz` de-esser removing harsh `"s"`/`"sh"` sibilance from an [`AudioClip`].
///
/// Uses a single fused register-resident loop with shared-pole DF2 for the matched 4.5 kHz
/// crossover (`13` multiplies total across all 5 biquads instead of `25`) and branchless
/// `fast_log2f`/`fast_exp2f` gain computation (zero per-sample `libm::log10f`/`powf`).
pub fn de_ess(
    clip: &mut AudioClip,
    threshold_db: f32,
    reduction_db: f32,
) -> Result<(), SerenadeError> {
    if !threshold_db.is_finite() || !(-60.0..=0.0).contains(&threshold_db) {
        return Err(SerenadeError::InvalidParameter(
            "threshold_db must be within -60..=0 dBFS",
        ));
    }
    if !reduction_db.is_finite() || !(0.0..=30.0).contains(&reduction_db) {
        return Err(SerenadeError::InvalidParameter(
            "reduction_db must be within 0..=30 dB",
        ));
    }
    let (ch, sr, total_frames) = validate_clip(clip)?;
    if total_frames == 0 || reduction_db <= 0.0 {
        return Ok(());
    }

    let sr_f64 = sr as f64;
    let q = 0.70710678;

    // Matched 4.5 kHz LR4 crossover coefficients (shared poles for lp1/hp1/lp2/hp2)
    let fc = 4500.0_f64.min(sr_f64 * 0.40).clamp(5.0, sr_f64 * 0.45);
    let w0 = 2.0 * PI * fc / sr_f64;
    let cos_w0 = libm::cos(w0);
    let alpha = libm::sin(w0) / (2.0 * q);
    let a0 = 1.0 + alpha;
    let c_a1 = (-2.0 * cos_w0) / a0;
    let c_a2 = (1.0 - alpha) / a0;
    let c_b0_lp = 0.5 * (1.0 - cos_w0) / a0;
    let c_b0_hp = 0.5 * (1.0 + cos_w0) / a0;

    // Sidechain 10 kHz lowpass coefficients
    let sc_fc = 10_000.0_f64.min(sr_f64 * 0.44).clamp(5.0, sr_f64 * 0.45);
    let sc_w0 = 2.0 * PI * sc_fc / sr_f64;
    let sc_cos = libm::cos(sc_w0);
    let sc_alpha = libm::sin(sc_w0) / (2.0 * q);
    let sc_a0 = 1.0 + sc_alpha;
    let sc_a1 = (-2.0 * sc_cos) / sc_a0;
    let sc_a2 = (1.0 - sc_alpha) / sc_a0;
    let sc_b0 = 0.5 * (1.0 - sc_cos) / sc_a0;

    let sr_f32 = sr as f32;
    let thresh_lin = db_to_lin(threshold_db);
    let ratio = 5.5f32;
    let slope = 1.0 - 1.0 / ratio;
    let min_gain = db_to_lin(-reduction_db);
    let clamp_env = thresh_lin * db_to_lin(reduction_db / slope);
    let log2_thresh = threshold_db * OCTAVES_PER_DB;
    let att = time_coeff(0.8, sr_f32);
    let rel = time_coeff(45.0, sr_f32);
    let one_m_att = 1.0 - att;
    let one_m_rel = 1.0 - rel;
    let mut env = 0.0f32;

    if ch == 1 {
        let (mut w1, mut w2) = (0.0f64, 0.0f64);
        let (mut lw1, mut lw2) = (0.0f64, 0.0f64);
        let (mut hw1, mut hw2) = (0.0f64, 0.0f64);
        let (mut sw1, mut sw2) = (0.0f64, 0.0f64);

        for sample in &mut clip.samples {
            let v = sanitize_f32(*sample) as f64;
            let w0 = v - c_a1 * w1 - c_a2 * w2;
            let se = w0 + w2;
            let tw = w1 + w1;
            let l1 = c_b0_lp * (se + tw);
            let h1 = c_b0_hp * (se - tw);
            w2 = w1;
            w1 = w0;

            let lw0 = l1 - c_a1 * lw1 - c_a2 * lw2;
            let low = c_b0_lp * ((lw0 + lw2) + (lw1 + lw1));
            lw2 = lw1;
            lw1 = lw0;

            let hw0 = h1 - c_a1 * hw1 - c_a2 * hw2;
            let high = c_b0_hp * ((hw0 + hw2) - (hw1 + hw1));
            hw2 = hw1;
            hw1 = hw0;

            let sw0 = high - sc_a1 * sw1 - sc_a2 * sw2;
            let sib = sc_b0 * ((sw0 + sw2) + (sw1 + sw1));
            sw2 = sw1;
            sw1 = sw0;

            let peak = abs_f32(sib as f32);
            if peak > env {
                env = att * env + one_m_att * peak;
            } else {
                env = rel * env + one_m_rel * peak;
            }
            let gain = if env <= thresh_lin {
                1.0
            } else if env >= clamp_env {
                min_gain
            } else {
                fast_exp2f(slope * (log2_thresh - fast_log2f(env)))
            };
            *sample = (low as f32) + (high as f32) * gain;
        }
    } else {
        let (mut w1l, mut w2l, mut w1r, mut w2r) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut lw1l, mut lw2l, mut lw1r, mut lw2r) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut hw1l, mut hw2l, mut hw1r, mut hw2r) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut sw1l, mut sw2l, mut sw1r, mut sw2r) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

        for pair in clip.samples.chunks_exact_mut(2) {
            let vl = sanitize_f32(pair[0]) as f64;
            let vr = sanitize_f32(pair[1]) as f64;

            let w0l = vl - c_a1 * w1l - c_a2 * w2l;
            let w0r = vr - c_a1 * w1r - c_a2 * w2r;
            let sel = w0l + w2l;
            let ser = w0r + w2r;
            let twl = w1l + w1l;
            let twr = w1r + w1r;
            let l1l = c_b0_lp * (sel + twl);
            let l1r = c_b0_lp * (ser + twr);
            let h1l = c_b0_hp * (sel - twl);
            let h1r = c_b0_hp * (ser - twr);
            w2l = w1l;
            w1l = w0l;
            w2r = w1r;
            w1r = w0r;

            let lw0l = l1l - c_a1 * lw1l - c_a2 * lw2l;
            let lw0r = l1r - c_a1 * lw1r - c_a2 * lw2r;
            let low_l = c_b0_lp * ((lw0l + lw2l) + (lw1l + lw1l));
            let low_r = c_b0_lp * ((lw0r + lw2r) + (lw1r + lw1r));
            lw2l = lw1l;
            lw1l = lw0l;
            lw2r = lw1r;
            lw1r = lw0r;

            let hw0l = h1l - c_a1 * hw1l - c_a2 * hw2l;
            let hw0r = h1r - c_a1 * hw1r - c_a2 * hw2r;
            let high_l = c_b0_hp * ((hw0l + hw2l) - (hw1l + hw1l));
            let high_r = c_b0_hp * ((hw0r + hw2r) - (hw1r + hw1r));
            hw2l = hw1l;
            hw1l = hw0l;
            hw2r = hw1r;
            hw1r = hw0r;

            let sw0l = high_l - sc_a1 * sw1l - sc_a2 * sw2l;
            let sw0r = high_r - sc_a1 * sw1r - sc_a2 * sw2r;
            let sib_l = sc_b0 * ((sw0l + sw2l) + (sw1l + sw1l));
            let sib_r = sc_b0 * ((sw0r + sw2r) + (sw1r + sw1r));
            sw2l = sw1l;
            sw1l = sw0l;
            sw2r = sw1r;
            sw1r = sw0r;

            let al = abs_f32(sib_l as f32);
            let ar = abs_f32(sib_r as f32);
            let peak = if al > ar { al } else { ar };
            if peak > env {
                env = att * env + one_m_att * peak;
            } else {
                env = rel * env + one_m_rel * peak;
            }
            let gain = if env <= thresh_lin {
                1.0
            } else if env >= clamp_env {
                min_gain
            } else {
                fast_exp2f(slope * (log2_thresh - fast_log2f(env)))
            };
            pair[0] = (low_l as f32) + (high_l as f32) * gain;
            pair[1] = (low_r as f32) + (high_r as f32) * gain;
        }
    }

    Ok(())
}

/// Normalizes an [`AudioClip`] to `target_lufs` (e.g. `-16.0` LUFS for podcasts) with a
/// 4x oversampled True-Peak brickwall limiter at `-1.0 dBTP`.
pub fn normalize_podcast_lufs(
    clip: &mut AudioClip,
    target_lufs: f32,
) -> Result<LoudnessReadout, SerenadeError> {
    if !target_lufs.is_finite() || !(-60.0..=-1.0).contains(&target_lufs) {
        return Err(SerenadeError::InvalidParameter(
            "target_lufs must be within -60..=-1 LUFS",
        ));
    }
    let (ch, sr, total_frames) = validate_clip(clip)?;
    let before = measure_loudness(clip)?;
    if total_frames == 0 || before.integrated_lufs <= MIN_DBFS + 1.0 || before.true_peak_linear <= 1e-7 {
        return Ok(before);
    }

    let gain_db = (target_lufs - before.integrated_lufs).clamp(-48.0, 48.0);
    let gain_lin = db_to_lin(gain_db);
    let ceiling_lin = db_to_lin(TRUE_PEAK_CEILING_DBTP);

    for s in &mut clip.samples {
        *s = sanitize_f32(*s) * gain_lin;
    }

    apply_clip_true_peak_brickwall(clip, ch, sr, total_frames, ceiling_lin)?;
    let mut after = measure_loudness(clip)?;

    // Up to 3 bounded makeup passes if limiting attenuated peaks below target loudness
    for _ in 0..3 {
        let residual = target_lufs - after.integrated_lufs;
        if residual <= 0.2 || after.integrated_lufs <= MIN_DBFS + 1.0 {
            break;
        }
        let makeup = db_to_lin(residual.min(6.0));
        for s in &mut clip.samples {
            *s *= makeup;
        }
        apply_clip_true_peak_brickwall(clip, ch, sr, total_frames, ceiling_lin)?;
        let next = measure_loudness(clip)?;
        if next.integrated_lufs <= after.integrated_lufs + 0.05 {
            after = next;
            break;
        }
        after = next;
    }

    Ok(after)
}

fn apply_clip_true_peak_brickwall(
    clip: &mut AudioClip,
    ch: usize,
    sr: u32,
    total_frames: usize,
    ceiling_lin: f32,
) -> Result<(), SerenadeError> {
    if total_frames == 0 {
        return Ok(());
    }

    let mut req_gain = Vec::new();
    req_gain
        .try_reserve_exact(total_frames)
        .map_err(|_| SerenadeError::AllocationFailed)?;

    let mut engaged = false;
    let mut max_tp = 0.0f32;
    let lead = 5.min(total_frames);

    // Block-based 4x True-Peak lookahead scanner with Hölder fast-skip on sub-ceiling blocks.
    const BLOCK: usize = 256;
    if ch == 1 {
        let mut buf = [0.0f32; BLOCK + 11];
        // Pre-load the `lead` samples into the tail of the 11-sample prefix
        let pad_start = 11 - lead;
        for idx in 0..lead {
            let s = sanitize_f32(clip.samples[idx]);
            buf[pad_start + idx] = s;
        }
        // Check peak during pre-load (only needed if !engaged fallback triggers)
        let mut pre_max = 0.0f32;
        for k in 0..lead {
            let a = abs_f32(buf[pad_start + k]);
            if a > pre_max {
                pre_max = a;
            }
        }
        if pre_max * TP_L1_BOUND > ceiling_lin {
            let mut tmp = [0.0f32; 12];
            for idx in 0..lead {
                for j in 0..11 {
                    tmp[j] = tmp[j + 1];
                }
                tmp[11] = buf[pad_start + idx];
                let p = eval_true_peak_window(&tmp);
                if p > max_tp {
                    max_tp = p;
                }
            }
        }

        let mut pos = 0usize;
        while pos < total_frames {
            let n = (total_frames - pos).min(BLOCK);
            let mut chunk_max = 0.0f32;
            for k in 0..11 {
                let a = abs_f32(buf[k]);
                if a > chunk_max {
                    chunk_max = a;
                }
            }
            for i in 0..n {
                let src_idx = pos + i + 5;
                let s = if src_idx < total_frames {
                    sanitize_f32(clip.samples[src_idx])
                } else {
                    0.0
                };
                buf[11 + i] = s;
                let a = abs_f32(s);
                if a > chunk_max {
                    chunk_max = a;
                }
            }

            if chunk_max * TP_L1_BOUND <= ceiling_lin {
                // Entire block is guaranteed <= ceiling_lin; skip 3-phase FIR completely.
                req_gain.resize(req_gain.len() + n, 1.0);
            } else {
                for i in 0..n {
                    let w: &[f32; 12] = (&buf[i..i + 12]).try_into().unwrap();
                    let step_tp = eval_true_peak_window(w);
                    if step_tp > max_tp {
                        max_tp = step_tp;
                    }
                    let g = if step_tp > ceiling_lin && step_tp > 1e-9 {
                        engaged = true;
                        ceiling_lin / step_tp
                    } else {
                        1.0
                    };
                    req_gain.push(g);
                }
            }
            for k in 0..11 {
                buf[k] = buf[n + k];
            }
            pos += n;
        }
    } else {
        let mut buf0 = [0.0f32; BLOCK + 11];
        let mut buf1 = [0.0f32; BLOCK + 11];
        let pad_start = 11 - lead;
        let mut pre_max = 0.0f32;
        for idx in 0..lead {
            let s0 = sanitize_f32(clip.samples[idx * 2]);
            let s1 = sanitize_f32(clip.samples[idx * 2 + 1]);
            buf0[pad_start + idx] = s0;
            buf1[pad_start + idx] = s1;
            let a0 = abs_f32(s0);
            let a1 = abs_f32(s1);
            if a0 > pre_max {
                pre_max = a0;
            }
            if a1 > pre_max {
                pre_max = a1;
            }
        }
        if pre_max * TP_L1_BOUND > ceiling_lin {
            let mut tmp0 = [0.0f32; 12];
            let mut tmp1 = [0.0f32; 12];
            for idx in 0..lead {
                for j in 0..11 {
                    tmp0[j] = tmp0[j + 1];
                    tmp1[j] = tmp1[j + 1];
                }
                tmp0[11] = buf0[pad_start + idx];
                tmp1[11] = buf1[pad_start + idx];
                let p0 = eval_true_peak_window(&tmp0);
                let p1 = eval_true_peak_window(&tmp1);
                let p = if p0 > p1 { p0 } else { p1 };
                if p > max_tp {
                    max_tp = p;
                }
            }
        }

        let mut pos = 0usize;
        while pos < total_frames {
            let n = (total_frames - pos).min(BLOCK);
            let mut chunk_max = 0.0f32;
            for k in 0..11 {
                let a0 = abs_f32(buf0[k]);
                let a1 = abs_f32(buf1[k]);
                if a0 > chunk_max {
                    chunk_max = a0;
                }
                if a1 > chunk_max {
                    chunk_max = a1;
                }
            }
            for i in 0..n {
                let src_idx = pos + i + 5;
                let (s0, s1) = if src_idx < total_frames {
                    (
                        sanitize_f32(clip.samples[src_idx * 2]),
                        sanitize_f32(clip.samples[src_idx * 2 + 1]),
                    )
                } else {
                    (0.0, 0.0)
                };
                buf0[11 + i] = s0;
                buf1[11 + i] = s1;
                let a0 = abs_f32(s0);
                let a1 = abs_f32(s1);
                if a0 > chunk_max {
                    chunk_max = a0;
                }
                if a1 > chunk_max {
                    chunk_max = a1;
                }
            }

            if chunk_max * TP_L1_BOUND <= ceiling_lin {
                req_gain.resize(req_gain.len() + n, 1.0);
            } else {
                for i in 0..n {
                    let w0: &[f32; 12] = (&buf0[i..i + 12]).try_into().unwrap();
                    let w1: &[f32; 12] = (&buf1[i..i + 12]).try_into().unwrap();
                    let p0 = eval_true_peak_window(w0);
                    let p1 = eval_true_peak_window(w1);
                    let step_tp = if p0 > p1 { p0 } else { p1 };
                    if step_tp > max_tp {
                        max_tp = step_tp;
                    }
                    let g = if step_tp > ceiling_lin && step_tp > 1e-9 {
                        engaged = true;
                        ceiling_lin / step_tp
                    } else {
                        1.0
                    };
                    req_gain.push(g);
                }
            }
            for k in 0..11 {
                buf0[k] = buf0[n + k];
                buf1[k] = buf1[n + k];
            }
            pos += n;
        }
    }

    if !engaged {
        if max_tp > ceiling_lin && max_tp > 1e-9 {
            let trim = (ceiling_lin * 0.999) / max_tp;
            for s in &mut clip.samples {
                *s *= trim;
            }
        }
        return Ok(());
    }

    let attack_frames = ((sr as f32 * 0.0015) as usize).max(16);
    let attack_step = 1.0f32 / (attack_frames as f32);
    for i in (0..total_frames.saturating_sub(1)).rev() {
        let next = req_gain[i + 1] + attack_step;
        if next < req_gain[i] {
            req_gain[i] = next;
        }
    }

    let rel_coeff = libm::expf(-1.0 / (0.055 * sr as f32));
    let mut gr = 0.0f32;
    if ch == 1 {
        for (s, &rg) in clip.samples.iter_mut().zip(req_gain.iter()) {
            let needed_gr = (1.0 - rg).max(0.0);
            gr = (gr * rel_coeff).max(needed_gr);
            let g = (1.0 - gr).clamp(0.0, 1.0);
            *s *= g;
        }
    } else {
        for (pair, &rg) in clip.samples.chunks_exact_mut(2).zip(req_gain.iter()) {
            let needed_gr = (1.0 - rg).max(0.0);
            gr = (gr * rel_coeff).max(needed_gr);
            let g = (1.0 - gr).clamp(0.0, 1.0);
            pair[0] *= g;
            pair[1] *= g;
        }
    }

    // Verify True-Peak only (skips full K-weighting + LUFS gating work)
    let verify_tp = measure_true_peak_linear(&clip.samples, ch, total_frames);
    if verify_tp > ceiling_lin && verify_tp > 1e-9 {
        let trim = (ceiling_lin * 0.998) / verify_tp;
        for s in &mut clip.samples {
            *s *= trim;
        }
    }

    Ok(())
}

/// 1-click OmaAudio-grade studio podcast voice polish:
/// DC offset removal -> 6-harmonic hum removal -> 8-band background noise suppression ->
/// 4.5–10 kHz de-esser -> `-16.0 LUFS` podcast loudness normalization (`-1.0 dBTP` ceiling).
pub fn polish_podcast_voice(
    clip: &mut AudioClip,
    hum_hz: f32,
) -> Result<LoudnessReadout, SerenadeError> {
    clip.remove_dc_offset();
    clean_hum(clip, hum_hz)?;
    suppress_background_noise(clip, 14.0)?;
    de_ess(clip, -24.0, 10.0)?;
    normalize_podcast_lufs(clip, PODCAST_TARGET_LUFS)
}

impl AudioClip {
    /// Measures ITU-R BS.1770-4 / EBU R128 LUFS and 4x oversampled True-Peak dBTP on this clip.
    pub fn loudness(&self) -> Result<LoudnessReadout, SerenadeError> {
        measure_loudness(self)
    }

    /// Removes 50/60 Hz mains hum and up to its 6th harmonic in-place.
    pub fn clean_hum(&mut self, hum_hz: f32) -> Result<(), SerenadeError> {
        clean_hum(self, hum_hz)
    }

    /// Suppresses stationary background noise / room hiss in-place (`0..=36 dB`).
    pub fn suppress_background_noise(&mut self, reduction_db: f32) -> Result<(), SerenadeError> {
        suppress_background_noise(self, reduction_db)
    }

    /// Reduces harsh `4.5–10 kHz` sibilance in-place.
    pub fn de_ess(&mut self, threshold_db: f32, reduction_db: f32) -> Result<(), SerenadeError> {
        de_ess(self, threshold_db, reduction_db)
    }

    /// Normalizes this clip to `target_lufs` (typically `-16.0` LUFS) with `-1.0 dBTP` brickwall ceiling.
    pub fn normalize_podcast_lufs(
        &mut self,
        target_lufs: f32,
    ) -> Result<LoudnessReadout, SerenadeError> {
        normalize_podcast_lufs(self, target_lufs)
    }

    /// Applies 1-click OmaAudio-grade studio podcast voice post-processing and returns final LUFS/dBTP.
    pub fn polish_podcast_voice(&mut self, hum_hz: f32) -> Result<LoudnessReadout, SerenadeError> {
        polish_podcast_voice(self, hum_hz)
    }
}
