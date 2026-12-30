// SPDX-License-Identifier: GPL-3.0-only
//! ITU-R BS.1770-4 / EBU R128 loudness measurement, 4x oversampled True-Peak detection,
//! and delivery target normalization with `-1.0 dBTP` brickwall limiting.
//! Pure `#![no_std]` + `alloc`, zero `unsafe`.

use crate::{
    dsp_math::{abs_f32, round_f32},
    Frame, RATE,
};
use alloc::{vec, vec::Vec};

/// Digital silence floor for LUFS / dBTP reporting.
pub const SILENCE_LUFS: f32 = -120.0;
const ABS_GATE_LUFS: f64 = -70.0;
const REL_GATE_OFFSET_LU: f64 = 10.0;
const K_OFFSET: f64 = -0.691;

const PI_F64: f64 = 3.14159265358979323846;
const TAU_F64: f64 = 6.28318530717958647692;
const FRAC_PI_2_F64: f64 = 1.57079632679489661923;
const LN_2_F64: f64 = 0.69314718055994530942;
const LOG2_E_F64: f64 = 1.44269504088896340736;
const LOG10_2_F64: f64 = 0.30102999566398119521;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoudnessError {
    InvalidSampleRate,
    InvalidTarget,
    Memory,
}

/// Broadcast & streaming loudness delivery targets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DeliveryTarget {
    /// Spotify / YouTube / Apple Music streaming (`-14.0 LUFS`, `-1.0 dBTP` ceiling).
    StreamingMinus14,
    /// Apple Podcasts / Spotify Spoken Word (`-16.0 LUFS`, `-1.0 dBTP` ceiling).
    PodcastMinus16,
    /// EBU R128 European Broadcast (`-23.0 LUFS`, `-1.0 dBTP` ceiling).
    BroadcastMinus23,
    /// Film / ATSC A/85 theatrical & drama (`-24.0 LUFS`, `-1.0 dBTP` ceiling).
    FilmMinus24,
    /// Custom loudness target and True-Peak brickwall ceiling.
    Custom {
        target_lufs: f32,
        max_true_peak_dbtp: f32,
    },
}

impl DeliveryTarget {
    pub fn target_lufs(self) -> f32 {
        match self {
            Self::StreamingMinus14 => -14.0,
            Self::PodcastMinus16 => -16.0,
            Self::BroadcastMinus23 => -23.0,
            Self::FilmMinus24 => -24.0,
            Self::Custom { target_lufs, .. } => target_lufs,
        }
    }

    pub fn max_true_peak_dbtp(self) -> f32 {
        match self {
            Self::StreamingMinus14
            | Self::PodcastMinus16
            | Self::BroadcastMinus23
            | Self::FilmMinus24 => -1.0,
            Self::Custom {
                max_true_peak_dbtp, ..
            } => max_true_peak_dbtp,
        }
    }
}

/// Complete ITU-R BS.1770-4 / EBU R128 loudness snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoudnessMeasurement {
    /// Gated integrated loudness (`-70 LKFS` abs + `-10 dB` relative gate) in LUFS.
    pub integrated_lufs: f32,
    /// Latest 400 ms momentary loudness in LUFS.
    pub momentary_lufs: f32,
    /// Maximum 400 ms momentary loudness observed across the stream in LUFS.
    pub momentary_max_lufs: f32,
    /// Latest 3 s short-term loudness in LUFS.
    pub short_term_lufs: f32,
    /// Maximum 3 s short-term loudness observed across the stream in LUFS.
    pub short_term_max_lufs: f32,
    /// EBU Tech 3342 Loudness Range (LRA) in LU.
    pub loudness_range_lu: f32,
    /// 4x oversampled True-Peak amplitude in linear scale.
    pub true_peak_linear: f32,
    /// 4x oversampled True-Peak level in dBTP.
    pub true_peak_dbtp: f32,
}

/// Report returned by [`normalize_to_target`] and [`normalize_f32_to_target`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalizationReport {
    pub before: LoudnessMeasurement,
    pub after: LoudnessMeasurement,
    pub gain_applied_db: f32,
    pub limiter_engaged: bool,
}

// --- High-precision no_std f64 math helpers ---

#[inline]
fn sin_f64(mut x: f64) -> f64 {
    let k = (x / TAU_F64 + if x >= 0.0 { 0.5 } else { -0.5 }) as i64 as f64;
    x -= k * TAU_F64;
    if x > FRAC_PI_2_F64 {
        x = PI_F64 - x;
    } else if x < -FRAC_PI_2_F64 {
        x = -PI_F64 - x;
    }
    let z = x * x;
    x * (1.0
        + z * (-0.16666666666666666
            + z * (0.008333333333333333
                + z * (-0.0001984126984126984
                    + z * (0.0000027557319223985893 - z * 0.00000002505210838544172)))))
}

#[inline]
fn cos_f64(x: f64) -> f64 {
    sin_f64(x + FRAC_PI_2_F64)
}

#[inline]
fn tan_f64(x: f64) -> f64 {
    let c = cos_f64(x);
    if c.abs() < 1e-15 {
        if sin_f64(x) >= 0.0 {
            1e15
        } else {
            -1e15
        }
    } else {
        sin_f64(x) / c
    }
}

#[inline]
fn log2_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) as i64) - 1023;
    let mant = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    let u = (mant - 1.0) / (mant + 1.0);
    let u2 = u * u;
    let ln_mant = 2.0
        * u
        * (1.0
            + u2 * (1.0 / 3.0
                + u2 * (1.0 / 5.0
                    + u2 * (1.0 / 7.0 + u2 * (1.0 / 9.0 + u2 * (1.0 / 11.0 + u2 / 13.0))))));
    (exp as f64) + ln_mant * LOG2_E_F64
}

#[inline]
fn log10_f64(x: f64) -> f64 {
    log2_f64(x) * LOG10_2_F64
}

#[inline]
fn exp2_f64(x: f64) -> f64 {
    if x <= -1020.0 {
        return 0.0;
    }
    if x >= 1020.0 {
        return f64::INFINITY;
    }
    let fl = if x < 0.0 {
        let i = x as i64;
        if (i as f64) > x {
            (i - 1) as f64
        } else {
            i as f64
        }
    } else {
        (x as i64) as f64
    };
    let i = fl as i64;
    let f = x - fl;
    let z = f * LN_2_F64;
    let p = 1.0
        + z * (1.0
            + z * (0.5
                + z * (1.0 / 6.0
                    + z * (1.0 / 24.0
                        + z * (1.0 / 120.0
                            + z * (1.0 / 720.0 + z * (1.0 / 5040.0 + z / 40320.0)))))));
    let scale = f64::from_bits(((i + 1023) as u64) << 52);
    p * scale
}

#[inline]
fn pow10_f64(x: f64) -> f64 {
    exp2_f64(x / LOG10_2_F64)
}

/// Precomputed 4-phase (0.25, 0.50, 0.75), 12-tap Kaiser-windowed sinc (`beta = 5.2`)
/// polyphase FIR coefficients per ITU-R BS.1770-4 Annex 2 (normalized to unit DC gain).
const TRUE_PEAK_PHASES: [[f32; 12]; 3] = [
    [
        -0.004390531_f32, 0.01386392_f32, -0.033205442_f32, 0.07132745_f32,
        -0.16269015_f32, 0.89742655_f32, 0.28956312_f32, -0.10513472_f32,
        0.04892645_f32, -0.0219316_f32, 0.008207818_f32, -0.001962831_f32,
    ],
    [
        -0.004282579_f32, 0.015239648_f32, -0.038339548_f32, 0.08357561_f32,
        -0.18321265_f32, 0.6270195_f32, 0.6270195_f32, -0.18321265_f32,
        0.08357561_f32, -0.038339548_f32, 0.015239648_f32, -0.004282579_f32,
    ],
    [
        -0.001962831_f32, 0.008207818_f32, -0.0219316_f32, 0.04892645_f32,
        -0.10513472_f32, 0.28956312_f32, 0.89742655_f32, -0.16269015_f32,
        0.07132745_f32, -0.033205442_f32, 0.01386392_f32, -0.004390531_f32,
    ],
];

const TP_BLOCK: usize = 256;

#[inline(always)]
fn sanitize_f32(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline(always)]
fn eval_tp_window(w: &[f32]) -> f32 {
    let p0 = &TRUE_PEAK_PHASES[0];
    let p1 = &TRUE_PEAK_PHASES[1];
    let p2 = &TRUE_PEAK_PHASES[2];
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    for k in 0..12 {
        let s = w[k];
        a0 += s * p0[k];
        a1 += s * p1[k];
        a2 += s * p2[k];
    }
    let m0 = abs_f32(w[5]);
    let m1 = abs_f32(a0);
    let m2 = abs_f32(a1);
    let m3 = abs_f32(a2);
    let lo = if m0 > m1 { m0 } else { m1 };
    let hi = if m2 > m3 { m2 } else { m3 };
    if lo > hi { lo } else { hi }
}

/// Conservative upper bound on the L1 norm `sum(|h_k|)` of all 3 polyphase FIR filters
/// (`max = 1.903339` on phase 1). By Holder's inequality, any 12-sample window whose peak
/// magnitude satisfies `window_max * TP_L1_UPPER <= current_max` cannot exceed `current_max`
/// on any oversampled phase (exact, zero approximation).
const TP_L1_UPPER: f32 = 1.904;

#[inline(always)]
fn eval_tp_block16(x: &[f32], out: &mut [f32; 16]) -> f32 {
    let p0 = &TRUE_PEAK_PHASES[0];
    let p1 = &TRUE_PEAK_PHASES[1];
    let p2 = &TRUE_PEAK_PHASES[2];
    let mut a0 = [0.0f32; 16];
    let mut a1 = [0.0f32; 16];
    let mut a2 = [0.0f32; 16];
    for k in 0..12 {
        let c0 = p0[k];
        let c1 = p1[k];
        let c2 = p2[k];
        let s = &x[k..k + 16];
        for m in 0..16 {
            let v = s[m];
            a0[m] += v * c0;
            a1[m] += v * c1;
            a2[m] += v * c2;
        }
    }
    let mut max_p = 0.0f32;
    for m in 0..16 {
        let p = abs_f32(x[m + 5])
            .max(abs_f32(a0[m]))
            .max(abs_f32(a1[m]))
            .max(abs_f32(a2[m]));
        out[m] = p;
        if p > max_p { max_p = p; }
    }
    max_p
}

#[inline(always)]
fn eval_tp_channel_block(x: &[f32; TP_BLOCK + 11], count: usize, dst: &mut [f32; TP_BLOCK]) -> f32 {
    let mut max_p = 0.0f32;
    let mut j = 0usize;
    let mut tmp = [0.0f32; 16];
    while j + 16 <= count {
        let p = eval_tp_block16(&x[j..j + 27], &mut tmp);
        dst[j..j + 16].copy_from_slice(&tmp);
        if p > max_p { max_p = p; }
        j += 16;
    }
    while j < count {
        let p = eval_tp_window(&x[j..j + 12]);
        dst[j] = p;
        if p > max_p { max_p = p; }
        j += 1;
    }
    max_p
}

/// Evaluates 4x True-Peak over `count` contiguous windows starting at `l/r[0..count + 11]`.
/// When `out` is `None`, applies the exact Holder L1-norm bound (`bm * TP_L1_UPPER <= current_max`)
/// seeded with `current_max` to skip blocks provably unable to raise the running peak.
#[inline]
fn eval_tp_block(
    l: &[f32; TP_BLOCK + 11],
    r: &[f32; TP_BLOCK + 11],
    count: usize,
    current_max: f32,
    out: Option<&mut [f32]>,
) -> f32 {
    if let Some(dst) = out {
        let mut pl = [0.0f32; TP_BLOCK];
        let mut pr = [0.0f32; TP_BLOCK];
        let ml = eval_tp_channel_block(l, count, &mut pl);
        let mr = eval_tp_channel_block(r, count, &mut pr);
        for j in 0..count {
            dst[j] = if pl[j] > pr[j] { pl[j] } else { pr[j] };
        }
        if ml > mr { ml } else { mr }
    } else {
        let mut mx = current_max;
        let mut tmp = [0.0f32; 16];
        for x in [l, r] {
            let mut j = 0usize;
            while j + 16 <= count {
                let win = &x[j..j + 27];
                let mut bm = 0.0f32;
                for &v in win {
                    let a = abs_f32(v);
                    if a > bm { bm = a; }
                }
                if bm * TP_L1_UPPER > mx {
                    let p = eval_tp_block16(win, &mut tmp);
                    if p > mx { mx = p; }
                }
                j += 16;
            }
            while j < count {
                let p = eval_tp_window(&x[j..j + 12]);
                if p > mx { mx = p; }
                j += 1;
            }
        }
        mx
    }
}

#[inline]
fn mean_sq_to_lufs(mean_sq: f64) -> f32 {
    if !mean_sq.is_finite() || mean_sq <= 1e-12 {
        return SILENCE_LUFS;
    }
    let lufs = (K_OFFSET + 10.0 * log10_f64(mean_sq)) as f32;
    if lufs < SILENCE_LUFS {
        SILENCE_LUFS
    } else {
        lufs
    }
}

#[inline]
fn linear_to_dbtp(lin: f32) -> f32 {
    let a = abs_f32(lin);
    if !a.is_finite() || a <= 1e-6 {
        return SILENCE_LUFS;
    }
    (20.0 * log10_f64(a as f64)) as f32
}

#[derive(Clone, Debug)]
struct KWeightBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: [f64; 2],
    z2: [f64; 2],
}

impl KWeightBiquad {
    /// ITU-R BS.1770-4 Stage 1 high-shelf pre-filter (+4 dB above ~1.68 kHz).
    fn stage1(sample_rate: u32) -> Self {
        if sample_rate == 48_000 {
            return Self {
                b0: 1.53512485958697,
                b1: -2.69169618940638,
                b2: 1.19839281085285,
                a1: -1.69065929318241,
                a2: 0.73248077421585,
                z1: [0.0; 2],
                z2: [0.0; 2],
            };
        }
        let fs = (sample_rate as f64).max(8000.0);
        let f0 = 1681.974450955533;
        let g_db = 3.999843853973347;
        let q = 0.7071752369554196;
        let k = tan_f64(PI_F64 * f0 / fs);
        let vh = pow10_f64(g_db / 20.0);
        let vb = exp2_f64(0.4996667741545416 * log2_f64(vh));
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: (vh + vb * k / q + k * k) / a0,
            b1: 2.0 * (k * k - vh) / a0,
            b2: (vh - vb * k / q + k * k) / a0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    /// ITU-R BS.1770-4 Stage 2 RLB high-pass filter (~38.1 Hz).
    fn stage2(sample_rate: u32) -> Self {
        if sample_rate == 48_000 {
            return Self {
                b0: 1.0,
                b1: -2.0,
                b2: 1.0,
                a1: -1.99004745483398,
                a2: 0.99007225036621,
                z1: [0.0; 2],
                z2: [0.0; 2],
            };
        }
        let fs = (sample_rate as f64).max(8000.0);
        let f0 = 38.13547087602444;
        let q = 0.5003270373238773;
        let k = tan_f64(PI_F64 * f0 / fs);
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    #[inline]
    fn process(&mut self, x: [f64; 2]) -> [f64; 2] {
        let v0 = if x[0].is_finite() { x[0] } else { 0.0 };
        let v1 = if x[1].is_finite() { x[1] } else { 0.0 };
        let y0 = self.b0 * v0 + self.z1[0];
        self.z1[0] = self.b1 * v0 - self.a1 * y0 + self.z2[0];
        self.z2[0] = self.b2 * v0 - self.a2 * y0;
        let y1 = self.b0 * v1 + self.z1[1];
        self.z1[1] = self.b1 * v1 - self.a1 * y1 + self.z2[1];
        self.z2[1] = self.b2 * v1 - self.a2 * y1;
        [y0, y1]
    }

    fn reset(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }
}

/// 4x oversampled True-Peak detector using a 4-phase, 12-tap Kaiser-windowed sinc polyphase FIR
/// filter per ITU-R BS.1770-4 Annex 2.
#[derive(Clone, Debug)]
pub struct TruePeakDetector {
    /// Mirrored 12-sample ring buffer per channel: `history[c][pos..pos+12]` holds a contiguous
    /// 12-sample window without shifting on every frame.
    history: [[f32; 24]; 2],
    pos: usize,
    max_peak: f32,
}

impl TruePeakDetector {
    pub fn new() -> Self {
        Self {
            history: [[0.0; 24]; 2],
            pos: 0,
            max_peak: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.history = [[0.0; 24]; 2];
        self.pos = 0;
        self.max_peak = 0.0;
    }

    /// Feeds one stereo `f32` frame and returns the 4x oversampled true-peak amplitude for this step.
    #[inline]
    pub fn process_frame(&mut self, frame: [f32; 2]) -> f32 {
        let p = self.pos;
        let sl = sanitize_f32(frame[0]);
        let sr = sanitize_f32(frame[1]);
        self.history[0][p] = sl;
        self.history[0][p + 12] = sl;
        self.history[1][p] = sr;
        self.history[1][p + 12] = sr;
        let pl = eval_tp_window(&self.history[0][p + 1..p + 13]);
        let pr = eval_tp_window(&self.history[1][p + 1..p + 13]);
        let step_peak = if pl > pr { pl } else { pr };
        self.pos = if p == 11 { 0 } else { p + 1 };
        if step_peak > self.max_peak {
            self.max_peak = step_peak;
        }
        step_peak
    }

    /// Processes a contiguous stereo `f32` slice using unit-stride 4-wide polyphase blocks.
    /// Produces the exact same history state and peak as calling `process_frame` per frame.
    pub fn process_slice(&mut self, frames: &[[f32; 2]]) {
        if frames.len() < 12 {
            for &f in frames {
                self.process_frame(f);
            }
            return;
        }
        // The 11 oldest-to-newest samples prior to the next write sit at `pos + 1..pos + 12`
        // (since `process_frame` writes at `pos`, evaluates `pos + 1..pos + 13`, then increments `pos`).
        let mut bl = [0.0f32; TP_BLOCK + 11];
        let mut br = [0.0f32; TP_BLOCK + 11];
        let p = self.pos;
        bl[..11].copy_from_slice(&self.history[0][p + 1..p + 12]);
        br[..11].copy_from_slice(&self.history[1][p + 1..p + 12]);

        let mut max_p = self.max_peak;
        let mut off = 0usize;
        while off < frames.len() {
            let chunk = (frames.len() - off).min(TP_BLOCK);
            let src = &frames[off..off + chunk];
            for i in 0..chunk {
                bl[11 + i] = sanitize_f32(src[i][0]);
                br[11 + i] = sanitize_f32(src[i][1]);
            }
            max_p = eval_tp_block(&bl, &br, chunk, max_p, None);
            bl.copy_within(chunk..chunk + 11, 0);
            br.copy_within(chunk..chunk + 11, 0);
            off += chunk;
        }
        self.max_peak = max_p;
        // Restore mirrored ring buffer with the last 11 sanitized samples.
        for i in 0..11 {
            self.history[0][i] = bl[i];
            self.history[0][i + 12] = bl[i];
            self.history[1][i] = br[i];
            self.history[1][i + 12] = br[i];
        }
        self.history[0][11] = 0.0;
        self.history[0][23] = 0.0;
        self.history[1][11] = 0.0;
        self.history[1][23] = 0.0;
        self.pos = 11;
    }

    /// Evaluates aligned per-frame 4x True-Peak values (center at index `i`, compensating for
    /// the 5-sample FIR group delay) into `out_tp` (must have `out_tp.len() == frames.len()`),
    /// returning the overall maximum peak including the 6-sample flush tail.
    fn measure_aligned_into(frames: &[[f32; 2]], out_tp: &mut [f32]) -> f32 {
        let n = frames.len();
        if n == 0 {
            return 0.0;
        }
        if n < 12 {
            let mut det = Self::new();
            let lead = 5.min(n);
            for &f in &frames[..lead] {
                det.process_frame(f);
            }
            for i in 0..n {
                out_tp[i] = if i + 5 < n {
                    det.process_frame(frames[i + 5])
                } else {
                    det.process_frame([0.0, 0.0])
                };
            }
            return det.flush();
        }
        // Aligned step i corresponds to feeding frames[i + 5], so the 12-sample window for step i
        // spans frames[(i - 6)..=(i + 5)], zero-padded outside [0, n).
        let mut bl = [0.0f32; TP_BLOCK + 11];
        let mut br = [0.0f32; TP_BLOCK + 11];
        let mut max_p = 0.0f32;
        // Pre-warm the 5 leading samples (before aligned frame 0).
        let mut det = Self::new();
        for &f in &frames[..5] {
            let p = det.process_frame(f);
            if p > max_p { max_p = p; }
        }
        bl[..11].copy_from_slice(&det.history[0][det.pos + 1..det.pos + 12]);
        br[..11].copy_from_slice(&det.history[1][det.pos + 1..det.pos + 12]);

        let mut i = 0usize;
        while i < n {
            let chunk = (n - i).min(TP_BLOCK);
            for k in 0..chunk {
                let src_idx = i + 5 + k;
                if src_idx < n {
                    bl[11 + k] = sanitize_f32(frames[src_idx][0]);
                    br[11 + k] = sanitize_f32(frames[src_idx][1]);
                } else {
                    bl[11 + k] = 0.0;
                    br[11 + k] = 0.0;
                }
            }
            let bp = eval_tp_block(&bl, &br, chunk, 0.0, Some(&mut out_tp[i..i + chunk]));
            if bp > max_p { max_p = bp; }
            bl.copy_within(chunk..chunk + 11, 0);
            br.copy_within(chunk..chunk + 11, 0);
            i += chunk;
        }
        // Flush remaining zero-padded tail sample beyond the 5 zeros fed at the end of `0..n`.
        let mut tail_bl = [0.0f32; 17];
        let mut tail_br = [0.0f32; 17];
        tail_bl[..11].copy_from_slice(&bl[..11]);
        tail_br[..11].copy_from_slice(&br[..11]);
        for j in 0..6 {
            let pl = eval_tp_window(&tail_bl[j..j + 12]);
            let pr = eval_tp_window(&tail_br[j..j + 12]);
            let p = if pl > pr { pl } else { pr };
            if p > max_p { max_p = p; }
        }
        max_p
    }

    /// Flushes the 6-sample FIR tail with silence so peaks near buffer end are evaluated across all phases.
    pub fn flush(&mut self) -> f32 {
        for _ in 0..6 {
            self.process_frame([0.0, 0.0]);
        }
        self.max_peak
    }

    pub fn max_true_peak_linear(&self) -> f32 {
        self.max_peak
    }

    pub fn max_true_peak_dbtp(&self) -> f32 {
        linear_to_dbtp(self.max_peak)
    }

    /// Measures 4x oversampled True-Peak across a stereo `f32` slice.
    pub fn measure_slice(frames: &[[f32; 2]]) -> f32 {
        let mut det = Self::new();
        det.process_slice(frames);
        det.flush()
    }
}

impl Default for TruePeakDetector {
    fn default() -> Self {
        Self::new()
    }
}

/// Stateful ITU-R BS.1770-4 / EBU R128 loudness meter supporting Momentary (400 ms),
/// Short-Term (3 s), Gated Integrated LUFS (`-70 LKFS` / `-10 dB`), LRA, and True-Peak dBTP.
#[derive(Clone, Debug)]
pub struct LoudnessMeter {
    sample_rate: u32,
    sub_block_frames: usize,
    stage1: KWeightBiquad,
    stage2: KWeightBiquad,
    true_peak: TruePeakDetector,
    // Current 100 ms sub-block accumulator
    cur_sum_sq: f64,
    cur_frames: usize,
    // Completed 100 ms sub-block mean-square values (L+R sum per frame)
    sub_blocks: Vec<f64>,
    // 400 ms momentary and 3 s short-term tracking
    latest_momentary_lufs: f32,
    max_momentary_lufs: f32,
    latest_short_term_lufs: f32,
    max_short_term_lufs: f32,
    // Fallback accumulator if total input < 400 ms
    total_sum_sq: f64,
    total_frames: u64,
}

impl LoudnessMeter {
    /// Creates a BS.1770-4 / EBU R128 meter at 48,000 Hz.
    pub fn new() -> Self {
        Self::with_sample_rate(RATE).expect("48 kHz is always valid")
    }

    pub fn with_sample_rate(sample_rate: u32) -> Result<Self, LoudnessError> {
        if !(8000..=192_000).contains(&sample_rate) {
            return Err(LoudnessError::InvalidSampleRate);
        }
        let sub_block_frames = (sample_rate as usize / 10).max(1); // 100 ms hop
        Ok(Self {
            sample_rate,
            sub_block_frames,
            stage1: KWeightBiquad::stage1(sample_rate),
            stage2: KWeightBiquad::stage2(sample_rate),
            true_peak: TruePeakDetector::new(),
            cur_sum_sq: 0.0,
            cur_frames: 0,
            sub_blocks: Vec::new(),
            latest_momentary_lufs: SILENCE_LUFS,
            max_momentary_lufs: SILENCE_LUFS,
            latest_short_term_lufs: SILENCE_LUFS,
            max_short_term_lufs: SILENCE_LUFS,
            total_sum_sq: 0.0,
            total_frames: 0,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn reset(&mut self) {
        self.stage1.reset();
        self.stage2.reset();
        self.true_peak.reset();
        self.cur_sum_sq = 0.0;
        self.cur_frames = 0;
        self.sub_blocks.clear();
        self.latest_momentary_lufs = SILENCE_LUFS;
        self.max_momentary_lufs = SILENCE_LUFS;
        self.latest_short_term_lufs = SILENCE_LUFS;
        self.max_short_term_lufs = SILENCE_LUFS;
        self.total_sum_sq = 0.0;
        self.total_frames = 0;
    }

    #[inline]
    pub fn process_frame_f32(&mut self, frame: [f32; 2]) {
        self.true_peak.process_frame(frame);
        let x = [
            if frame[0].is_finite() { frame[0] as f64 } else { 0.0 },
            if frame[1].is_finite() { frame[1] as f64 } else { 0.0 },
        ];
        let s1 = self.stage1.process(x);
        let s2 = self.stage2.process(s1);
        let sq = s2[0] * s2[0] + s2[1] * s2[1];

        self.cur_sum_sq += sq;
        self.cur_frames += 1;
        self.total_sum_sq += sq;
        self.total_frames += 1;

        if self.cur_frames == self.sub_block_frames {
            let block_mean = self.cur_sum_sq / (self.sub_block_frames as f64);
            self.cur_sum_sq = 0.0;
            self.cur_frames = 0;
            self.push_sub_block(block_mean);
        }
    }

    #[inline]
    fn push_sub_block(&mut self, block_mean: f64) {
        self.sub_blocks.push(block_mean);
        let n = self.sub_blocks.len();
        if n >= 4 {
            let m_mean = 0.25 * (self.sub_blocks[n - 4] + self.sub_blocks[n - 3]
                + self.sub_blocks[n - 2] + self.sub_blocks[n - 1]);
            let m_lufs = mean_sq_to_lufs(m_mean);
            self.latest_momentary_lufs = m_lufs;
            if m_lufs > self.max_momentary_lufs {
                self.max_momentary_lufs = m_lufs;
            }
        }
        if n >= 30 {
            let s_mean = self.sub_blocks[n - 30..n].iter().sum::<f64>() / 30.0;
            let s_lufs = mean_sq_to_lufs(s_mean);
            self.latest_short_term_lufs = s_lufs;
            if s_lufs > self.max_short_term_lufs {
                self.max_short_term_lufs = s_lufs;
            }
        } else {
            let s_mean = self.sub_blocks.iter().sum::<f64>() / (n as f64);
            let s_lufs = mean_sq_to_lufs(s_mean);
            self.latest_short_term_lufs = s_lufs;
            if s_lufs > self.max_short_term_lufs {
                self.max_short_term_lufs = s_lufs;
            }
        }
    }

    #[inline]
    fn process_f32_kweight(&mut self, frames: &[[f32; 2]]) {
        let s1_b0 = self.stage1.b0;
        let s1_b1 = self.stage1.b1;
        let s1_b2 = self.stage1.b2;
        let s1_a1 = self.stage1.a1;
        let s1_a2 = self.stage1.a2;
        let mut s1_z1_l = self.stage1.z1[0];
        let mut s1_z2_l = self.stage1.z2[0];
        let mut s1_z1_r = self.stage1.z1[1];
        let mut s1_z2_r = self.stage1.z2[1];

        let s2_b0 = self.stage2.b0;
        let s2_b1 = self.stage2.b1;
        let s2_b2 = self.stage2.b2;
        let s2_a1 = self.stage2.a1;
        let s2_a2 = self.stage2.a2;
        let mut s2_z1_l = self.stage2.z1[0];
        let mut s2_z2_l = self.stage2.z2[0];
        let mut s2_z1_r = self.stage2.z1[1];
        let mut s2_z2_r = self.stage2.z2[1];

        let s2_rlb_unit = s2_b0 == 1.0 && s2_b1 == -2.0 && s2_b2 == 1.0;
        let sub_len = self.sub_block_frames;
        let inv_sub_len = 1.0 / (sub_len as f64);

        let mut off = 0usize;
        while off < frames.len() {
            let take = (sub_len - self.cur_frames).min(frames.len() - off);
            let chunk = &frames[off..off + take];
            let mut sum_sq = 0.0f64;

            if s2_rlb_unit {
                for &f in chunk {
                    let xl = if f[0].is_finite() { f[0] as f64 } else { 0.0 };
                    let xr = if f[1].is_finite() { f[1] as f64 } else { 0.0 };

                    let y1l = s1_b0 * xl + s1_z1_l;
                    s1_z1_l = s1_b1 * xl - s1_a1 * y1l + s1_z2_l;
                    s1_z2_l = s1_b2 * xl - s1_a2 * y1l;

                    let y1r = s1_b0 * xr + s1_z1_r;
                    s1_z1_r = s1_b1 * xr - s1_a1 * y1r + s1_z2_r;
                    s1_z2_r = s1_b2 * xr - s1_a2 * y1r;

                    let y2l = y1l + s2_z1_l;
                    s2_z1_l = -2.0 * y1l - s2_a1 * y2l + s2_z2_l;
                    s2_z2_l = y1l - s2_a2 * y2l;

                    let y2r = y1r + s2_z1_r;
                    s2_z1_r = -2.0 * y1r - s2_a1 * y2r + s2_z2_r;
                    s2_z2_r = y1r - s2_a2 * y2r;

                    sum_sq += y2l * y2l + y2r * y2r;
                }
            } else {
                for &f in chunk {
                    let xl = if f[0].is_finite() { f[0] as f64 } else { 0.0 };
                    let xr = if f[1].is_finite() { f[1] as f64 } else { 0.0 };

                    let y1l = s1_b0 * xl + s1_z1_l;
                    s1_z1_l = s1_b1 * xl - s1_a1 * y1l + s1_z2_l;
                    s1_z2_l = s1_b2 * xl - s1_a2 * y1l;

                    let y1r = s1_b0 * xr + s1_z1_r;
                    s1_z1_r = s1_b1 * xr - s1_a1 * y1r + s1_z2_r;
                    s1_z2_r = s1_b2 * xr - s1_a2 * y1r;

                    let y2l = s2_b0 * y1l + s2_z1_l;
                    s2_z1_l = s2_b1 * y1l - s2_a1 * y2l + s2_z2_l;
                    s2_z2_l = s2_b2 * y1l - s2_a2 * y2l;

                    let y2r = s2_b0 * y1r + s2_z1_r;
                    s2_z1_r = s2_b1 * y1r - s2_a1 * y2r + s2_z2_r;
                    s2_z2_r = s2_b2 * y1r - s2_a2 * y2r;

                    sum_sq += y2l * y2l + y2r * y2r;
                }
            }

            self.cur_sum_sq += sum_sq;
            self.total_sum_sq += sum_sq;
            self.cur_frames += take;
            self.total_frames += take as u64;
            if self.cur_frames == sub_len {
                let block_mean = self.cur_sum_sq * inv_sub_len;
                self.cur_sum_sq = 0.0;
                self.cur_frames = 0;
                self.push_sub_block(block_mean);
            }
            off += take;
        }

        self.stage1.z1 = [s1_z1_l, s1_z1_r];
        self.stage1.z2 = [s1_z2_l, s1_z2_r];
        self.stage2.z1 = [s2_z1_l, s2_z1_r];
        self.stage2.z2 = [s2_z2_l, s2_z2_r];
    }

    /// Computes exact scaled summary for a uniform linear gain `gain` without re-filtering.
    fn scaled_summary(&self, gain: f64, scaled_tp: f32) -> LoudnessMeasurement {
        let g2 = gain * gain;
        let scaled_total = self.total_sum_sq * g2;
        let n_sub = self.sub_blocks.len();
        let (integrated_lufs, momentary_lufs, momentary_max_lufs, short_term_lufs, short_term_max_lufs, loudness_range_lu) =
            if self.total_frames == 0 {
                (SILENCE_LUFS, SILENCE_LUFS, SILENCE_LUFS, SILENCE_LUFS, SILENCE_LUFS, 0.0)
            } else {
                let mut m_max = SILENCE_LUFS;
                let mut m_last = SILENCE_LUFS;
                let mut s_max = SILENCE_LUFS;
                let mut s_last = SILENCE_LUFS;
                let scaled_blocks: Vec<f64> = self.sub_blocks.iter().map(|&b| b * g2).collect();
                for idx in 0..n_sub {
                    let count = idx + 1;
                    if count >= 4 {
                        let ml = mean_sq_to_lufs(
                            0.25 * (scaled_blocks[idx - 3] + scaled_blocks[idx - 2]
                                + scaled_blocks[idx - 1] + scaled_blocks[idx]),
                        );
                        m_last = ml;
                        if ml > m_max { m_max = ml; }
                    }
                    let sl = if count >= 30 {
                        mean_sq_to_lufs(scaled_blocks[count - 30..count].iter().sum::<f64>() / 30.0)
                    } else {
                        mean_sq_to_lufs(scaled_blocks[..count].iter().sum::<f64>() / (count as f64))
                    };
                    s_last = sl;
                    if sl > s_max { s_max = sl; }
                }
                if n_sub < 4 {
                    let u = mean_sq_to_lufs(scaled_total / (self.total_frames as f64));
                    m_last = u;
                    m_max = m_max.max(u);
                }
                if n_sub == 0 {
                    let u = mean_sq_to_lufs(scaled_total / (self.total_frames as f64));
                    s_last = u;
                    s_max = s_max.max(u);
                }
                let integ = compute_integrated_from_blocks(&scaled_blocks, scaled_total, self.total_frames);
                let lra = compute_lra_from_blocks(&scaled_blocks);
                (integ, m_last, m_max.max(m_last), s_last, s_max.max(s_last), lra)
            };
        LoudnessMeasurement {
            integrated_lufs,
            momentary_lufs,
            momentary_max_lufs,
            short_term_lufs,
            short_term_max_lufs,
            loudness_range_lu,
            true_peak_linear: scaled_tp,
            true_peak_dbtp: linear_to_dbtp(scaled_tp),
        }
    }

    pub fn process_f32(&mut self, frames: &[[f32; 2]]) {
        self.true_peak.process_slice(frames);
        self.process_f32_kweight(frames);
    }

    pub fn process_frames(&mut self, frames: &[Frame]) {
        const SCALE: f32 = 1.0 / 32768.0;
        let mut tmp = [[0.0f32; 2]; TP_BLOCK];
        let mut off = 0usize;
        while off < frames.len() {
            let take = (frames.len() - off).min(TP_BLOCK);
            for i in 0..take {
                let f = frames[off + i];
                tmp[i] = [f[0] as f32 * SCALE, f[1] as f32 * SCALE];
            }
            self.process_f32(&tmp[..take]);
            off += take;
        }
    }

    pub fn momentary_lufs(&self) -> f32 {
        if self.sub_blocks.len() >= 4 {
            self.latest_momentary_lufs
        } else if self.total_frames > 0 {
            mean_sq_to_lufs(self.total_sum_sq / (self.total_frames as f64))
        } else {
            SILENCE_LUFS
        }
    }

    pub fn short_term_lufs(&self) -> f32 {
        if !self.sub_blocks.is_empty() {
            self.latest_short_term_lufs
        } else if self.total_frames > 0 {
            mean_sq_to_lufs(self.total_sum_sq / (self.total_frames as f64))
        } else {
            SILENCE_LUFS
        }
    }

    /// Computes ITU-R BS.1770-4 two-stage gated integrated loudness (`-70 LKFS` / `-10 dB` relative).
    /// Falls back to ungated K-weighted loudness if the stream is shorter than 400 ms.
    pub fn integrated_lufs(&self) -> f32 {
        compute_integrated_from_blocks(&self.sub_blocks, self.total_sum_sq, self.total_frames)
    }

    /// EBU Tech 3342 Loudness Range (LRA) over 3 s short-term blocks.
    pub fn loudness_range_lu(&self) -> f32 {
        compute_lra_from_blocks(&self.sub_blocks)
    }

    pub fn true_peak_linear(&self) -> f32 {
        self.true_peak.max_true_peak_linear()
    }

    pub fn true_peak_dbtp(&self) -> f32 {
        self.true_peak.max_true_peak_dbtp()
    }

    /// Finalizes True-Peak tail evaluation and returns a full [`LoudnessMeasurement`].
    pub fn finish(&mut self) -> LoudnessMeasurement {
        self.true_peak.flush();
        self.summary()
    }

    pub fn summary(&self) -> LoudnessMeasurement {
        let momentary = self.momentary_lufs();
        let short_term = self.short_term_lufs();
        LoudnessMeasurement {
            integrated_lufs: self.integrated_lufs(),
            momentary_lufs: momentary,
            momentary_max_lufs: self.max_momentary_lufs.max(momentary),
            short_term_lufs: short_term,
            short_term_max_lufs: self.max_short_term_lufs.max(short_term),
            loudness_range_lu: self.loudness_range_lu(),
            true_peak_linear: self.true_peak_linear(),
            true_peak_dbtp: self.true_peak_dbtp(),
        }
    }
}

impl Default for LoudnessMeter {
    fn default() -> Self {
        Self::new()
    }
}

fn compute_integrated_from_blocks(sub_blocks: &[f64], total_sum_sq: f64, total_frames: u64) -> f32 {
    if total_frames == 0 {
        return SILENCE_LUFS;
    }
    if sub_blocks.len() < 4 {
        let lufs = mean_sq_to_lufs(total_sum_sq / (total_frames as f64));
        return if lufs <= ABS_GATE_LUFS as f32 {
            SILENCE_LUFS
        } else {
            lufs
        };
    }

    let abs_thresh = pow10_f64((ABS_GATE_LUFS - K_OFFSET) / 10.0);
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
        return SILENCE_LUFS;
    }

    let gamma_r_lufs = K_OFFSET + 10.0 * log10_f64(abs_sum / (abs_count as f64)) - REL_GATE_OFFSET_LU;
    let rel_thresh = pow10_f64((gamma_r_lufs - K_OFFSET) / 10.0);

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
        return SILENCE_LUFS;
    }
    mean_sq_to_lufs(rel_sum / (rel_count as f64))
}

fn compute_lra_from_blocks(sub_blocks: &[f64]) -> f32 {
    if sub_blocks.len() < 30 {
        return 0.0;
    }
    let abs_thresh = pow10_f64((-70.0 - K_OFFSET) / 10.0);
    let mut st_powers: Vec<f64> = Vec::new();
    let mut abs_sum = 0.0f64;
    for w in sub_blocks.windows(30) {
        let z = w.iter().sum::<f64>() / 30.0;
        if z > abs_thresh {
            st_powers.push(z);
            abs_sum += z;
        }
    }
    if st_powers.len() < 2 {
        return 0.0;
    }
    let ungated = K_OFFSET + 10.0 * log10_f64(abs_sum / (st_powers.len() as f64));
    let rel_thresh = pow10_f64(((ungated - 20.0) - K_OFFSET) / 10.0);
    let mut gated: Vec<f64> = st_powers
        .into_iter()
        .filter(|&z| z > rel_thresh)
        .map(|z| K_OFFSET + 10.0 * log10_f64(z))
        .collect();
    if gated.len() < 2 {
        return 0.0;
    }
    gated.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let p10 = gated[(gated.len() - 1) * 10 / 100];
    let p95 = gated[(gated.len() - 1) * 95 / 100];
    (p95 - p10).max(0.0) as f32
}

/// Measures ITU-R BS.1770-4 / EBU R128 loudness and 4x True-Peak on 48 kHz stereo `Frame`s.
pub fn measure_frames(frames: &[Frame]) -> LoudnessMeasurement {
    let mut meter = LoudnessMeter::new();
    meter.process_frames(frames);
    meter.finish()
}

/// Measures ITU-R BS.1770-4 / EBU R128 loudness and 4x True-Peak on stereo `f32` frames.
pub fn measure_f32(frames: &[[f32; 2]], sample_rate: u32) -> Result<LoudnessMeasurement, LoudnessError> {
    let mut meter = LoudnessMeter::with_sample_rate(sample_rate)?;
    meter.process_f32(frames);
    Ok(meter.finish())
}

fn measure_lufs_with_tp(
    frames: &[[f32; 2]],
    sample_rate: u32,
    known_tp: f32,
) -> Result<LoudnessMeasurement, LoudnessError> {
    let mut meter = LoudnessMeter::with_sample_rate(sample_rate)?;
    meter.process_f32_kweight(frames);
    meter.true_peak.max_peak = known_tp;
    Ok(meter.summary())
}

/// Applies lookahead 4x True-Peak brickwall limiting to `buf` at `ceiling_lin`, reusing
/// `step_tp` (containing aligned per-frame peaks if `have_step_tp` is true) and `req_gain`.
/// Returns `(engaged, final_true_peak_linear)` and leaves `step_tp` updated for `buf`.
fn apply_true_peak_brickwall_reuse(
    buf: &mut [[f32; 2]],
    sample_rate: u32,
    ceiling_lin: f32,
    step_tp: &mut Vec<f32>,
    req_gain: &mut Vec<f32>,
    have_step_tp: bool,
) -> Result<(bool, f32), LoudnessError> {
    if buf.is_empty() {
        return Ok((false, 0.0));
    }

    let n = buf.len();
    if step_tp.len() != n {
        step_tp.clear();
        step_tp.try_reserve_exact(n).map_err(|_| LoudnessError::Memory)?;
        step_tp.resize(n, 0.0);
    }
    let max_tp = if have_step_tp {
        let mut m = 0.0f32;
        for &p in step_tp.iter() {
            if p > m { m = p; }
        }
        m
    } else {
        TruePeakDetector::measure_aligned_into(buf, step_tp)
    };

    let mut engaged = false;
    for &p in step_tp.iter() {
        if p > ceiling_lin && p > 1e-9 {
            engaged = true;
            break;
        }
    }

    if !engaged {
        if max_tp <= ceiling_lin {
            return Ok((false, max_tp));
        }
        let scale = (ceiling_lin * 0.999) / max_tp;
        for f in buf.iter_mut() {
            f[0] *= scale;
            f[1] *= scale;
        }
        for p in step_tp.iter_mut() {
            *p *= scale;
        }
        return Ok((true, max_tp * scale));
    }

    if req_gain.len() != n {
        req_gain.clear();
        req_gain.try_reserve_exact(n).map_err(|_| LoudnessError::Memory)?;
        req_gain.resize(n, 1.0);
    }
    for (dst, &tp) in req_gain.iter_mut().zip(step_tp.iter()) {
        *dst = if tp > ceiling_lin && tp > 1e-9 {
            ceiling_lin / tp
        } else {
            1.0
        };
    }

    // Backward lookahead attack ramp (~1.5 ms) so gain drops smoothly BEFORE any transient.
    let attack_frames = ((sample_rate as f32 * 0.0015) as usize).max(16);
    let attack_step = 1.0f32 / (attack_frames as f32);
    for i in (0..n.saturating_sub(1)).rev() {
        let next = req_gain[i + 1] + attack_step;
        if next < req_gain[i] {
            req_gain[i] = next;
        }
    }

    // Forward exponential release (~55 ms) maintaining gain <= req_gain[i] everywhere.
    let rel_coeff = crate::dsp_math::exp_f32(-1.0 / (0.055 * sample_rate as f32));
    let mut gr = 0.0f32; // gain reduction in [0, 1)
    for i in 0..n {
        let needed_gr = (1.0 - req_gain[i]).max(0.0);
        gr = (gr * rel_coeff).max(needed_gr);
        let g = (1.0 - gr).clamp(0.0, 1.0);
        buf[i][0] *= g;
        buf[i][1] *= g;
    }

    // Final safety guarantee against residual FIR edge overshoot (also refreshes `step_tp`).
    let mut final_tp = TruePeakDetector::measure_aligned_into(buf, step_tp);
    if final_tp > ceiling_lin && final_tp > 1e-9 {
        let trim = (ceiling_lin * 0.998) / final_tp;
        for f in buf.iter_mut() {
            f[0] *= trim;
            f[1] *= trim;
        }
        for p in step_tp.iter_mut() {
            *p *= trim;
        }
        final_tp *= trim;
    }

    Ok((true, final_tp))
}

fn normalize_f32_with_meter(
    frames: &mut [[f32; 2]],
    sample_rate: u32,
    target_lufs: f32,
    max_tp_dbtp: f32,
    before_meter: LoudnessMeter,
    before: LoudnessMeasurement,
) -> Result<NormalizationReport, LoudnessError> {
    if frames.is_empty()
        || before.integrated_lufs <= SILENCE_LUFS + 1.0
        || before.true_peak_linear <= 1e-7
    {
        return Ok(NormalizationReport {
            before,
            after: before,
            gain_applied_db: 0.0,
            limiter_engaged: false,
        });
    }

    let gain_db = (target_lufs - before.integrated_lufs).clamp(-48.0, 48.0);
    let gain_lin = pow10_f64(gain_db as f64 / 20.0) as f32;
    let ceiling_lin = pow10_f64(max_tp_dbtp as f64 / 20.0) as f32;

    for f in frames.iter_mut() {
        f[0] = sanitize_f32(f[0]) * gain_lin;
        f[1] = sanitize_f32(f[1]) * gain_lin;
    }

    // Fast path: uniform gain stays strictly below the True-Peak ceiling, so no brickwall
    // limiting occurs and scaled sub-block energies give the exact BS.1770-4 summary.
    let scaled_tp_f64 = (before.true_peak_linear as f64) * (gain_lin as f64);
    if scaled_tp_f64 <= (ceiling_lin as f64) * 0.99999 {
        let after = before_meter.scaled_summary(gain_lin as f64, before.true_peak_linear * gain_lin);
        return Ok(NormalizationReport {
            before,
            after,
            gain_applied_db: gain_db,
            limiter_engaged: false,
        });
    }

    let mut step_tp = Vec::new();
    let mut req_gain = Vec::new();
    let (mut limiter_engaged, mut final_tp) =
        apply_true_peak_brickwall_reuse(frames, sample_rate, ceiling_lin, &mut step_tp, &mut req_gain, false)?;
    let mut after = measure_lufs_with_tp(frames, sample_rate, final_tp)?;

    // If brickwall limiting slightly pulled loudness below target, apply bounded makeup trims,
    // scaling the cached `step_tp` buffer directly to avoid redundant FIR passes.
    for _ in 0..3 {
        let residual_db = target_lufs - after.integrated_lufs;
        if !limiter_engaged || residual_db <= 0.2 || after.integrated_lufs <= SILENCE_LUFS + 1.0 {
            break;
        }
        let makeup_db = residual_db.min(6.0);
        let makeup_lin = pow10_f64(makeup_db as f64 / 20.0) as f32;
        for f in frames.iter_mut() {
            f[0] *= makeup_lin;
            f[1] *= makeup_lin;
        }
        for p in step_tp.iter_mut() {
            *p *= makeup_lin;
        }
        let (eng, next_tp) =
            apply_true_peak_brickwall_reuse(frames, sample_rate, ceiling_lin, &mut step_tp, &mut req_gain, true)?;
        limiter_engaged |= eng;
        final_tp = next_tp;
        let next = measure_lufs_with_tp(frames, sample_rate, final_tp)?;
        if next.integrated_lufs <= after.integrated_lufs + 0.05 {
            after = next;
            break;
        }
        after = next;
    }

    Ok(NormalizationReport {
        before,
        after,
        gain_applied_db: gain_db,
        limiter_engaged,
    })
}

/// Normalizes stereo `f32` audio in-place to `target` LUFS with a True-Peak brickwall ceiling.
pub fn normalize_f32_to_target(
    frames: &mut [[f32; 2]],
    sample_rate: u32,
    target: DeliveryTarget,
) -> Result<NormalizationReport, LoudnessError> {
    let target_lufs = target.target_lufs();
    let max_tp_dbtp = target.max_true_peak_dbtp();
    if !target_lufs.is_finite()
        || !max_tp_dbtp.is_finite()
        || !(-60.0..=-1.0).contains(&target_lufs)
        || !(-12.0..=0.0).contains(&max_tp_dbtp)
    {
        return Err(LoudnessError::InvalidTarget);
    }

    let mut before_meter = LoudnessMeter::with_sample_rate(sample_rate)?;
    before_meter.process_f32(frames);
    let before = before_meter.finish();
    normalize_f32_with_meter(frames, sample_rate, target_lufs, max_tp_dbtp, before_meter, before)
}

/// Normalizes 48 kHz stereo `Frame`s in-place to `target` LUFS with `-1.0 dBTP` brickwall ceiling.
pub fn normalize_to_target(
    frames: &mut [Frame],
    target: DeliveryTarget,
) -> Result<NormalizationReport, LoudnessError> {
    let target_lufs = target.target_lufs();
    let max_tp_dbtp = target.max_true_peak_dbtp();
    if !target_lufs.is_finite()
        || !max_tp_dbtp.is_finite()
        || !(-60.0..=-1.0).contains(&target_lufs)
        || !(-12.0..=0.0).contains(&max_tp_dbtp)
    {
        return Err(LoudnessError::InvalidTarget);
    }

    if frames.is_empty() {
        let before = measure_frames(frames);
        return Ok(NormalizationReport {
            before,
            after: before,
            gain_applied_db: 0.0,
            limiter_engaged: false,
        });
    }

    let mut work = Vec::new();
    work.try_reserve_exact(frames.len())
        .map_err(|_| LoudnessError::Memory)?;
    const SCALE: f32 = 1.0 / 32768.0;
    for &f in frames.iter() {
        work.push([f[0] as f32 * SCALE, f[1] as f32 * SCALE]);
    }

    let mut before_meter = LoudnessMeter::new();
    before_meter.process_f32(&work);
    let before = before_meter.finish();
    if before.integrated_lufs <= SILENCE_LUFS + 1.0 || before.true_peak_linear <= 1e-7 {
        return Ok(NormalizationReport {
            before,
            after: before,
            gain_applied_db: 0.0,
            limiter_engaged: false,
        });
    }

    let mut report =
        normalize_f32_with_meter(&mut work, RATE, target_lufs, max_tp_dbtp, before_meter, before)?;

    // Account for i16 quantization safety margin so quantized PCM never breaches True-Peak ceiling.
    let ceiling_lin = pow10_f64(max_tp_dbtp as f64 / 20.0) as f32;
    let q_safety = ceiling_lin * (32766.0 / 32768.0);
    if report.after.true_peak_linear > q_safety && report.after.true_peak_linear > 1e-9 {
        let trim = q_safety / report.after.true_peak_linear;
        for f in &mut work {
            f[0] *= trim;
            f[1] *= trim;
        }
    }

    for (dst, src) in frames.iter_mut().zip(work.iter()) {
        *dst = [
            round_f32(src[0] * 32768.0).clamp(-32768.0, 32767.0) as i16,
            round_f32(src[1] * 32768.0).clamp(-32768.0, 32767.0) as i16,
        ];
    }

    // Ensure quantized frames strictly respect ceiling even under rounding.
    let final_check = measure_frames(frames);
    if final_check.true_peak_linear > ceiling_lin && final_check.true_peak_linear > 1e-9 {
        let scale = (ceiling_lin * 0.998) / final_check.true_peak_linear;
        for f in frames.iter_mut() {
            f[0] = round_f32(f[0] as f32 * scale).clamp(-32768.0, 32767.0) as i16;
            f[1] = round_f32(f[1] as f32 * scale).clamp(-32768.0, 32767.0) as i16;
        }
        report.limiter_engaged = true;
        report.after = measure_frames(frames);
    } else {
        report.after = final_check;
    }

    Ok(report)
}

/// Keeps `vec![0.0]` import clean for internal tests if needed.
#[allow(dead_code)]
fn _zero_pad(len: usize) -> Vec<[f32; 2]> {
    vec![[0.0, 0.0]; len]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bessel_i0_ref(x: f64) -> f64 {
        let half = 0.5 * x;
        let mut sum = 1.0;
        let mut term = 1.0;
        for k in 1..=16 {
            let kf = k as f64;
            term *= (half / kf) * (half / kf);
            sum += term;
        }
        sum
    }

    #[test]
    fn true_peak_phases_match_kaiser_sinc_and_holder_bound() {
        let beta = 5.2_f64;
        let i0_beta = bessel_i0_ref(beta);
        let mut max_l1 = 0.0f64;
        for (p_idx, phase) in TRUE_PEAK_PHASES.iter().enumerate() {
            let frac = (p_idx + 1) as f64 * 0.25;
            let mut sum = 0.0f64;
            let mut tmp = [0.0f64; 12];
            for (i, coeff) in tmp.iter_mut().enumerate() {
                let m = (i as f64 - 5.0) - frac;
                let r = m / 6.0;
                let w = if r.abs() < 1.0 {
                    bessel_i0_ref(beta * (1.0 - r * r).sqrt()) / i0_beta
                } else {
                    0.0
                };
                let sinc = if m.abs() < 1e-12 {
                    1.0
                } else {
                    sin_f64(PI_F64 * m) / (PI_F64 * m)
                };
                *coeff = w * sinc;
                sum += *coeff;
            }
            let mut l1 = 0.0f64;
            for i in 0..12 {
                let expected = (tmp[i] / sum) as f32;
                assert_eq!(
                    phase[i].to_bits(),
                    expected.to_bits(),
                    "phase {p_idx} tap {i} mismatch: got {} expected {}",
                    phase[i],
                    expected
                );
                l1 += (phase[i] as f64).abs();
            }
            if l1 > max_l1 {
                max_l1 = l1;
            }
        }
        assert!(
            (TP_L1_UPPER as f64) > max_l1 + 1e-4,
            "TP_L1_UPPER {TP_L1_UPPER} must strictly exceed filter L1 norm {max_l1}"
        );
    }

    #[test]
    fn true_peak_process_slice_matches_process_frame_across_splits_and_nonfinite() {
        let mut frames = Vec::with_capacity(5000);
        for i in 0..5000 {
            let t = i as f32 / 48_000.0;
            let l = 0.7 * (2.0 * 3.14159265 * 11_990.0 * t).sin();
            let r = 0.7 * (2.0 * 3.14159265 * 6_300.0 * t).cos();
            frames.push([l, r]);
        }
        frames[12] = [f32::NAN, 0.2];
        frames[277] = [0.1, f32::INFINITY];
        frames[278] = [f32::NEG_INFINITY, -0.3];
        frames[4999] = [0.91, -0.92];

        let mut d_ref = TruePeakDetector::new();
        for &f in &frames {
            d_ref.process_frame(f);
        }
        let tp_ref = d_ref.flush();

        let mut d_blk = TruePeakDetector::new();
        d_blk.process_slice(&frames[..13]);
        d_blk.process_slice(&frames[13..17]);
        d_blk.process_slice(&frames[17..300]);
        d_blk.process_frame(frames[300]);
        d_blk.process_slice(&frames[301..2500]);
        d_blk.process_slice(&frames[2500..]);
        let tp_blk = d_blk.flush();

        assert_eq!(tp_ref.to_bits(), tp_blk.to_bits());
        assert_eq!(tp_ref.to_bits(), TruePeakDetector::measure_slice(&frames).to_bits());

        // Verify aligned per-frame output matches reference shifted by 5 frames.
        let mut aligned = vec![0.0f32; frames.len()];
        let max_aligned = TruePeakDetector::measure_aligned_into(&frames, &mut aligned);
        let mut d_al = TruePeakDetector::new();
        for &f in &frames[..5] {
            d_al.process_frame(f);
        }
        for i in 0..frames.len() {
            let expected = if i + 5 < frames.len() {
                d_al.process_frame(frames[i + 5])
            } else {
                d_al.process_frame([0.0, 0.0])
            };
            assert_eq!(
                aligned[i].to_bits(),
                expected.to_bits(),
                "aligned mismatch at frame {i}"
            );
        }
        assert_eq!(max_aligned.to_bits(), d_al.flush().to_bits());
    }

    #[test]
    fn true_peak_holder_bound_catches_late_intersample_peak() {
        let mut frames = vec![[0.01f32, -0.01f32]; 10_000];
        // Late fs/4 45-degree burst well after quiet blocks populate the running peak.
        for i in 9_900..9_940 {
            let s = match i % 4 {
                0 | 1 => 0.70710677_f32,
                _ => -0.70710677_f32,
            };
            frames[i] = [s, -s];
        }
        let mut d_ref = TruePeakDetector::new();
        for &f in &frames {
            d_ref.process_frame(f);
        }
        let tp_ref = d_ref.flush();
        let tp_fast = TruePeakDetector::measure_slice(&frames);
        assert_eq!(tp_ref.to_bits(), tp_fast.to_bits());
        assert!(tp_fast > 0.96, "expected intersample peak > 0.96, got {tp_fast}");
    }

    #[test]
    fn loud_meter_slice_matches_frame_at_48k_and_44k1_and_normalize_paths() {
        for sr in [48_000u32, 44_100u32] {
            let len = (sr as usize) * 2;
            let mut buf = Vec::with_capacity(len);
            for i in 0..len {
                let t = i as f32 / sr as f32;
                let env = if i < len / 2 { 0.12 } else { 0.01 };
                buf.push([
                    env * (2.0 * 3.14159265 * 997.0 * t).sin(),
                    env * (2.0 * 3.14159265 * 1403.0 * t).cos(),
                ]);
            }
            let mut m_frame = LoudnessMeter::with_sample_rate(sr).unwrap();
            for &f in &buf {
                m_frame.process_frame_f32(f);
            }
            let r_frame = m_frame.finish();

            let r_slice = measure_f32(&buf, sr).unwrap();
            assert_eq!(r_frame.integrated_lufs.to_bits(), r_slice.integrated_lufs.to_bits());
            assert_eq!(r_frame.momentary_max_lufs.to_bits(), r_slice.momentary_max_lufs.to_bits());
            assert_eq!(r_frame.short_term_max_lufs.to_bits(), r_slice.short_term_max_lufs.to_bits());
            assert_eq!(r_frame.true_peak_linear.to_bits(), r_slice.true_peak_linear.to_bits());

            // Clean fast path matches direct re-measurement of the normalized buffer.
            let mut clean = buf.clone();
            clean[42] = [f32::NAN, 0.0];
            let rep = normalize_f32_to_target(&mut clean, sr, DeliveryTarget::BroadcastMinus23).unwrap();
            assert!(!rep.limiter_engaged);
            let verify = measure_f32(&clean, sr).unwrap();
            assert!(
                (rep.after.integrated_lufs - verify.integrated_lufs).abs() < 1e-4,
                "sr={sr} fast-path LUFS {} != verify {}",
                rep.after.integrated_lufs,
                verify.integrated_lufs
            );
            assert!(
                (rep.after.true_peak_linear - verify.true_peak_linear).abs() < 1e-5,
                "sr={sr} fast-path tp {} != verify {}",
                rep.after.true_peak_linear,
                verify.true_peak_linear
            );
        }

        // Dynamic limited path respects ceiling and reaches near target.
        let n = 96_000usize;
        let mut dyn_buf = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / 48_000.0;
            let env = if (i % 24_000) < 480 { 0.9 } else { 0.06 };
            dyn_buf.push([
                env * (2.0 * 3.14159265 * 440.0 * t).sin(),
                env * (2.0 * 3.14159265 * 880.0 * t).sin(),
            ]);
        }
        let rep = normalize_f32_to_target(&mut dyn_buf, 48_000, DeliveryTarget::StreamingMinus14).unwrap();
        assert!(rep.limiter_engaged);
        let verify = measure_f32(&dyn_buf, 48_000).unwrap();
        assert!(verify.true_peak_dbtp <= -0.99, "got {} dBTP", verify.true_peak_dbtp);
        assert!((rep.after.true_peak_linear - verify.true_peak_linear).abs() < 1e-6);
    }
}
