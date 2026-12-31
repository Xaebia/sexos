// SPDX-License-Identifier: GPL-3.0-only
//! Fast `#![no_std]` Radix-4/Radix-2 real-to-complex FFT for `Analyser` and
//! conjugate-symmetric real IFFT for `periodic_wave`. Zero `unsafe`, zero per-frame
//! allocations, contiguous per-stage twiddles for SIMD auto-vectorization.
use alloc::vec;
use alloc::vec::Vec;

/// Samples go in as Q15 (1.0 = 32768), clamped to ±2.0 (`1 << 16`).
const IN_LIMIT: i32 = 1 << 16;
/// 20 / ln(10) * ln(2) = 20 * log10(2), converts log2(mag) to decibels.
const DB_PER_LOG2: f32 = 6.020_599_9;
/// Magnitude floor below which bins flush to exact 0.0 (-360 dB, prevents subnormals).
const MAG_FLOOR: f32 = 1.0e-18;
const MAG_SQ_FLOOR: f32 = 1.0e-36;

// ---------------------------------------------------------------------------
// Compile-time exact f64 quarter-wave table & bit-reversal for N = 2048
// ---------------------------------------------------------------------------

const fn cos_quadrant_f64(x: f64) -> f64 {
    // x in [0, pi/2]. Reduce to [0, pi/4] for < 1 ULP accuracy with 9-term Taylor series.
    const HALF_PI: f64 = core::f64::consts::FRAC_PI_2;
    const QUARTER_PI: f64 = core::f64::consts::FRAC_PI_4;
    if x <= QUARTER_PI {
        let x2 = x * x;
        1.0 + x2
            * (-1.0 / 2.0
                + x2 * (1.0 / 24.0
                    + x2 * (-1.0 / 720.0
                        + x2 * (1.0 / 40_320.0
                            + x2 * (-1.0 / 3_628_800.0
                                + x2 * (1.0 / 479_001_600.0
                                    + x2 * (-1.0 / 87_178_291_200.0
                                        + x2 * (1.0 / 20_922_789_888_000.0))))))))
    } else {
        let y = HALF_PI - x;
        let y2 = y * y;
        y * (1.0
            + y2 * (-1.0 / 6.0
                + y2 * (1.0 / 120.0
                    + y2 * (-1.0 / 5_040.0
                        + y2 * (1.0 / 362_880.0
                            + y2 * (-1.0 / 39_916_800.0
                                + y2 * (1.0 / 6_227_020_800.0
                                    + y2 * (-1.0 / 1_307_674_368_000.0
                                        + y2 * (1.0 / 355_687_428_096_000.0)))))))))
    }
}

const fn build_cos_q2048() -> [f64; 513] {
    let mut t = [0.0f64; 513];
    let step = core::f64::consts::PI / 1024.0;
    let mut k = 0usize;
    while k < 512 {
        t[k] = cos_quadrant_f64(k as f64 * step);
        k += 1;
    }
    t[0] = 1.0;
    t[512] = 0.0;
    t
}

const fn build_bitrev_1024() -> [u16; 1024] {
    let mut t = [0u16; 1024];
    let mut i = 0usize;
    while i < 1024 {
        t[i] = (i.reverse_bits() >> (usize::BITS - 10)) as u16;
        i += 1;
    }
    t
}

/// Exact `cos(k * pi / 1024)` for `k in 0..=512`; `sin(k * pi / 1024) = COS_Q2048[512 - k]`.
const COS_Q2048: [f64; 513] = build_cos_q2048();
const BITREV_1024: [u16; 1024] = build_bitrev_1024();

/// Precomputed contiguous radix-4 stage twiddles for `M = 1024` (`q = 4, 16, 64, 256`; 340 entries).
struct Twiddles1024 {
    c1: [f64; 340],
    s1: [f64; 340],
    c2: [f64; 340],
    s2: [f64; 340],
    c3: [f64; 340],
    s3: [f64; 340],
}

/// Returns `(cos(2*pi*idx/2048), sin(2*pi*idx/2048))` for `idx in 0..2048` from `COS_Q2048`.
const fn cos_sin_2048(idx: usize) -> (f64, f64) {
    let i = idx & 2047;
    if i <= 512 {
        (COS_Q2048[i], COS_Q2048[512 - i])
    } else if i <= 1024 {
        (-COS_Q2048[1024 - i], COS_Q2048[i - 512])
    } else if i <= 1536 {
        (-COS_Q2048[i - 1024], -COS_Q2048[1536 - i])
    } else {
        (COS_Q2048[2048 - i], -COS_Q2048[i - 1536])
    }
}

const fn build_twiddles_1024() -> Twiddles1024 {
    let mut tw = Twiddles1024 {
        c1: [0.0; 340],
        s1: [0.0; 340],
        c2: [0.0; 340],
        s2: [0.0; 340],
        c3: [0.0; 340],
        s3: [0.0; 340],
    };
    let mut off = 0usize;
    let mut q = 4usize;
    while q <= 256 {
        // W_{4q}^k = e^{-i * 2*pi*k/(4q)} = e^{-i * 2*pi*(k * (512/q))/2048}
        let step = 512 / q;
        let mut k = 0usize;
        while k < q {
            let (c1, s1) = cos_sin_2048(k * step);
            let (c2, s2) = cos_sin_2048(2 * k * step);
            let (c3, s3) = cos_sin_2048(3 * k * step);
            tw.c1[off + k] = c1;
            tw.s1[off + k] = s1;
            tw.c2[off + k] = c2;
            tw.s2[off + k] = s2;
            tw.c3[off + k] = c3;
            tw.s3[off + k] = s3;
            k += 1;
        }
        off += q;
        q *= 4;
    }
    tw
}

const TW_1024: Twiddles1024 = build_twiddles_1024();

// ---------------------------------------------------------------------------
// Radix-4 complex forward FFT (f64, M = 1024, DIT from binary bit-reversed input)
// ---------------------------------------------------------------------------

#[inline]
fn fft_radix4_1024_f64(re: &mut [f64; 1024], im: &mut [f64; 1024]) {
    // Stage 0 (q = 1, length 4): multiply-free radix-4 butterflies.
    for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let (r0, r1, r2, r3) = (rc[0], rc[1], rc[2], rc[3]);
        let (i0, i1, i2, i3) = (ic[0], ic[1], ic[2], ic[3]);
        let (t0r, t0i) = (r0 + r1, i0 + i1);
        let (t1r, t1i) = (r0 - r1, i0 - i1);
        let (t2r, t2i) = (r2 + r3, i2 + i3);
        let (t3r, t3i) = (r2 - r3, i2 - i3);
        rc[0] = t0r + t2r;
        ic[0] = t0i + t2i;
        rc[1] = t1r + t3i;
        ic[1] = t1i - t3r;
        rc[2] = t0r - t2r;
        ic[2] = t0i - t2i;
        rc[3] = t1r - t3i;
        ic[3] = t1i + t3r;
    }

    // Stages q = 4, 16, 64, 256 with contiguous compile-time twiddles.
    let mut off = 0usize;
    let mut q = 4usize;
    while q <= 256 {
        let c1 = &TW_1024.c1[off..off + q];
        let s1 = &TW_1024.s1[off..off + q];
        let c2 = &TW_1024.c2[off..off + q];
        let s2 = &TW_1024.s2[off..off + q];
        let c3 = &TW_1024.c3[off..off + q];
        let s3 = &TW_1024.s3[off..off + q];
        let span = q * 4;
        for (rb, ib) in re.chunks_exact_mut(span).zip(im.chunks_exact_mut(span)) {
            let (r01, r23) = rb.split_at_mut(2 * q);
            let (r0, r1) = r01.split_at_mut(q);
            let (r2, r3) = r23.split_at_mut(q);
            let (i01, i23) = ib.split_at_mut(2 * q);
            let (i0, i1) = i01.split_at_mut(q);
            let (i2, i3) = i23.split_at_mut(q);

            for k in 0..q {
                let a0r = r0[k];
                let a0i = i0[k];
                // Under binary bit-reversal: slot 1 gets W2, slot 2 gets W1, slot 3 gets W3.
                let (x1r, x1i) = (r1[k], i1[k]);
                let (c2k, s2k) = (c2[k], s2[k]);
                let a1r = x1r * c2k + x1i * s2k;
                let a1i = x1i * c2k - x1r * s2k;

                let (x2r, x2i) = (r2[k], i2[k]);
                let (c1k, s1k) = (c1[k], s1[k]);
                let a2r = x2r * c1k + x2i * s1k;
                let a2i = x2i * c1k - x2r * s1k;

                let (x3r, x3i) = (r3[k], i3[k]);
                let (c3k, s3k) = (c3[k], s3[k]);
                let a3r = x3r * c3k + x3i * s3k;
                let a3i = x3i * c3k - x3r * s3k;

                let t0r = a0r + a1r;
                let t0i = a0i + a1i;
                let t1r = a0r - a1r;
                let t1i = a0i - a1i;
                let t2r = a2r + a3r;
                let t2i = a2i + a3i;
                let t3r = a2r - a3r;
                let t3i = a2i - a3i;

                r0[k] = t0r + t2r;
                i0[k] = t0i + t2i;
                r1[k] = t1r + t3i;
                i1[k] = t1i - t3r;
                r2[k] = t0r - t2r;
                i2[k] = t0i - t2i;
                r3[k] = t1r - t3i;
                i3[k] = t1i + t3r;
            }
        }
        off += q;
        q *= 4;
    }
}

#[inline(always)]
fn finite_at(s: &[f32], idx: usize) -> f64 {
    if idx < s.len() {
        let v = s[idx];
        if v.is_finite() { v as f64 } else { 0.0 }
    } else {
        0.0
    }
}

/// Core 2048-point real periodic wave synthesis via a single 1024-point Radix-4 complex FFT:
///   `out[n] = sum_{h=1}^{L-1} (real[h] * cos(2*pi*h*n/2048) + imag[h] * sin(2*pi*h*n/2048))`
/// where `L = real.len().max(imag.len()).min(2048)`, DC (`h = 0`) is ignored, non-finite
/// entries are treated as `0.0`, and `h > 1024` aliases per `2048`-sample periodicity.
/// Returns `true` if the waveform had any nonzero harmonic; writes interleaved output into `re`/`im`
/// (`out[2*m] = re[m]`, `out[2*m+1] = im[m]`).
fn synthesize_periodic_wave_packed(
    real: &[f32],
    imag: &[f32],
    re: &mut [f64; 1024],
    im: &mut [f64; 1024],
) -> bool {
    let len = real.len().max(imag.len()).min(2048);
    if len <= 1 {
        return false;
    }

    let mut any = false;

    // k = 0 carries Nyquist h = 1024: U[0] = (A[1024], -A[1024]).
    if len > 1024 {
        let nyq = finite_at(real, 1024);
        if nyq != 0.0 {
            any = true;
            re[0] = nyq;
            im[0] = -nyq;
        }
    }

    // k = 512 carries h = 512 and aliased h = 1536: U[512] = (A[512], B[512]).
    if len > 512 {
        let a512 = finite_at(real, 512) + finite_at(real, 1536);
        let b512 = finite_at(imag, 512) - finite_at(imag, 1536);
        if a512 != 0.0 || b512 != 0.0 {
            any = true;
            let j = BITREV_1024[512] as usize;
            re[j] = a512;
            im[j] = b512;
        }
    }

    // Paired conjugate-symmetric packing for k in 1..512 and k' = 1024 - k.
    if len <= 512 {
        // Fast path: h2 = 1024 - k >= 513 >= len, h3 >= 1025 >= len, h4 >= 1537 >= len are all zero.
        for k in 1..len {
            let ak = finite_at(real, k);
            let bk = finite_at(imag, k);
            if ak == 0.0 && bk == 0.0 {
                continue;
            }
            any = true;
            let ha = 0.5 * ak;
            let hb = 0.5 * bk;
            let ck = COS_Q2048[k];
            let sk = COS_Q2048[512 - k];
            let tr = ha * sk - hb * ck;
            let ti = ha * ck + hb * sk;
            let j0 = BITREV_1024[k] as usize;
            let j1 = BITREV_1024[1024 - k] as usize;
            re[j0] = ha + tr;
            im[j0] = hb + ti;
            re[j1] = ha - tr;
            im[j1] = -hb + ti;
        }
    } else {
        for k in 1..512 {
            let k2 = 1024 - k;
            let ak = finite_at(real, k) + finite_at(real, 2048 - k);
            let bk = finite_at(imag, k) - finite_at(imag, 2048 - k);
            let ak2 = finite_at(real, k2) + finite_at(real, 1024 + k);
            let bk2 = finite_at(imag, k2) - finite_at(imag, 1024 + k);
            if ak == 0.0 && bk == 0.0 && ak2 == 0.0 && bk2 == 0.0 {
                continue;
            }
            any = true;
            let sr = 0.5 * (ak + ak2);
            let si = 0.5 * (bk - bk2);
            let dr = 0.5 * (ak - ak2);
            let di = 0.5 * (bk + bk2);
            let ck = COS_Q2048[k];
            let sk = COS_Q2048[512 - k];
            let tr = dr * sk - di * ck;
            let ti = dr * ck + di * sk;
            let j0 = BITREV_1024[k] as usize;
            let j1 = BITREV_1024[k2] as usize;
            re[j0] = sr + tr;
            im[j0] = si + ti;
            re[j1] = sr - tr;
            im[j1] = -si + ti;
        }
    }

    if !any {
        return false;
    }

    fft_radix4_1024_f64(re, im);
    true
}

/// Synthesizes a 2048-point `f64` periodic wavetable matching Web Audio API §2.27
/// (`PeriodicWave`) via a single 1024-point Radix-4 IFFT.
pub fn periodic_wave_f64(real: &[f32], imag: &[f32], normalize: bool, out: &mut [f64; 2048]) {
    let mut re = [0.0f64; 1024];
    let mut im = [0.0f64; 1024];
    if !synthesize_periodic_wave_packed(real, imag, &mut re, &mut im) {
        out.fill(0.0);
        return;
    }
    if normalize {
        let mut peak = 0.0f64;
        for m in 0..1024 {
            let ar = re[m].abs();
            let ai = im[m].abs();
            if ar > peak { peak = ar; }
            if ai > peak { peak = ai; }
        }
        if peak == 0.0 || !peak.is_finite() {
            out.fill(0.0);
            return;
        }
        let inv_peak = 1.0 / peak;
        for m in 0..1024 {
            out[2 * m] = re[m] * inv_peak;
            out[2 * m + 1] = im[m] * inv_peak;
        }
    } else {
        for m in 0..1024 {
            out[2 * m] = re[m];
            out[2 * m + 1] = im[m];
        }
    }
}

/// Synthesizes a 2048-point Q15 (`i32`) periodic wavetable for `node::periodic_wave`
/// without any intermediate 2048-element float buffer.
pub(crate) fn periodic_wave_q15(real: &[f32], imag: &[f32], normalize: bool) -> Vec<i32> {
    let mut re = [0.0f64; 1024];
    let mut im = [0.0f64; 1024];
    if !synthesize_periodic_wave_packed(real, imag, &mut re, &mut im) {
        return vec![0i32; 2048];
    }
    let mut out = vec![0i32; 2048];
    if normalize {
        let mut peak = 0.0f64;
        for m in 0..1024 {
            let ar = re[m].abs();
            let ai = im[m].abs();
            if ar > peak { peak = ar; }
            if ai > peak { peak = ai; }
        }
        if peak == 0.0 || !peak.is_finite() {
            return out;
        }
        let scale = 32767.0 / peak;
        for m in 0..1024 {
            out[2 * m] = round_clamp_i32(re[m] * scale, -32767, 32767);
            out[2 * m + 1] = round_clamp_i32(im[m] * scale, -32767, 32767);
        }
    } else {
        const CLAMP_LIM: i32 = 1 << 24;
        for m in 0..1024 {
            out[2 * m] = round_clamp_i32(re[m] * 32767.0, -CLAMP_LIM, CLAMP_LIM);
            out[2 * m + 1] = round_clamp_i32(im[m] * 32767.0, -CLAMP_LIM, CLAMP_LIM);
        }
    }
    out
}

#[inline(always)]
fn round_clamp_i32(v: f64, lo: i32, hi: i32) -> i32 {
    let r = if v >= 0.0 { v + 0.5 } else { v - 0.5 };
    (r.clamp(lo as f64, hi as f64)) as i32
}

// ---------------------------------------------------------------------------
// Fast branchless, zero-libm f32 sqrt & log2 helpers for Analyser
// ---------------------------------------------------------------------------

#[inline(always)]
fn fast_sqrt_f32(x: f32) -> f32 {
    if x < MAG_SQ_FLOOR {
        return 0.0;
    }
    // 2 Newton-Raphson iterations on rsqrt from Lomont constant -> < 1e-7 relative error.
    let half = 0.5 * x;
    let mut y = f32::from_bits(0x5f37_5a86u32.wrapping_sub(x.to_bits() >> 1));
    y *= 1.5 - half * y * y;
    y *= 1.5 - half * y * y;
    x * y
}

#[inline(always)]
fn fast_log2_f32(x: f32) -> f32 {
    // Range reduction to m in [sqrt(0.5), sqrt(2)), then odd-power atanh series (< 1e-6 dB).
    let adj = x.to_bits().wrapping_add(0x004a_fb0d);
    let e = ((adj >> 23) as i32 - 127) as f32;
    let m = f32::from_bits((adj & 0x007f_ffff).wrapping_add(0x3f35_04f3));
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    const C1: f32 = 2.885_390_1;
    const C3: f32 = 0.961_796_7;
    const C5: f32 = 0.577_078_04;
    const C7: f32 = 0.412_198_57;
    e + u * (C1 + u2 * (C3 + u2 * (C5 + u2 * C7)))
}

/// Builds a quarter-wave `cos(k * 2*pi / n)` table (`len = n/4 + 1`) in `f64` using
/// block-anchored angle recurrence (1 `libm::cos/sin` anchor every 32 steps -> `< 1e-14` error).
fn build_quarter_cos_f64(n: usize) -> Vec<f64> {
    let q = n / 4;
    let mut out = vec![0.0f64; q + 1];
    let step = 2.0 * core::f64::consts::PI / n as f64;
    let (dc, ds) = (libm::cos(step), libm::sin(step));
    let mut k = 0usize;
    while k < q {
        let mut c = libm::cos(k as f64 * step);
        let mut s = libm::sin(k as f64 * step);
        let end = (k + 32).min(q);
        for slot in &mut out[k..end] {
            *slot = c;
            let nc = c * dc - s * ds;
            let ns = s * dc + c * ds;
            c = nc;
            s = ns;
        }
        k = end;
    }
    out[0] = 1.0;
    out[q] = 0.0;
    out
}

#[inline(always)]
fn lookup_cos_sin(qcos: &[f64], n: usize, idx: usize) -> (f32, f32) {
    let q = n / 4;
    let h = n / 2;
    let t = h + q;
    let i = idx & (n - 1);
    let (c, s) = if i <= q {
        (qcos[i], qcos[q - i])
    } else if i <= h {
        (-qcos[h - i], qcos[i - q])
    } else if i <= t {
        (-qcos[i - h], -qcos[t - i])
    } else {
        (qcos[n - i], -qcos[i - t])
    };
    (c as f32, s as f32)
}

// ---------------------------------------------------------------------------
// Analyser: Real-to-Complex Radix-4/Radix-2 FFT with Blackman window & smoothing
// ---------------------------------------------------------------------------

pub struct Analyser {
    pub size: usize,
    pub min_db: f64,
    pub max_db: f64,
    pub smoothing: f64,
    /// The last `size` mono samples (Q15), a power-of-two ring.
    history: Vec<i32>,
    at: usize,
    /// Blackman window pre-scaled by `1 / (32768 * size)` so FFT output is normalized.
    window: Vec<f32>,
    /// Bit-reversal indices for the half-size (`size / 2`) complex FFT.
    bitrev: Vec<u16>,
    /// Contiguous packed per-stage radix-4 twiddles (`c1, s1, c2, s2, c3, s3` per stage).
    r4_c1: Vec<f32>,
    r4_s1: Vec<f32>,
    r4_c2: Vec<f32>,
    r4_s2: Vec<f32>,
    r4_c3: Vec<f32>,
    r4_s3: Vec<f32>,
    /// Optional final radix-2 stage twiddles (used when `log2(size / 2)` is odd).
    r2_c: Vec<f32>,
    r2_s: Vec<f32>,
    /// Unpack twiddles `cos/sin(2*pi*k/size)` for `k in 0..size/4`.
    up_c: Vec<f32>,
    up_s: Vec<f32>,
    /// Smoothed linear magnitudes, `size / 2` bins.
    mags: Vec<f32>,
    /// The frame count the magnitudes were worked out at.
    pub done_at: Option<u64>,
    /// Reusable half-size (`size / 2`) complex FFT scratch buffers.
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Analyser {
    pub fn new() -> Analyser {
        let mut a = Analyser {
            size: 0,
            min_db: -100.0,
            max_db: -30.0,
            smoothing: 0.8,
            history: Vec::new(),
            at: 0,
            window: Vec::new(),
            bitrev: Vec::new(),
            r4_c1: Vec::new(),
            r4_s1: Vec::new(),
            r4_c2: Vec::new(),
            r4_s2: Vec::new(),
            r4_c3: Vec::new(),
            r4_s3: Vec::new(),
            r2_c: Vec::new(),
            r2_s: Vec::new(),
            up_c: Vec::new(),
            up_s: Vec::new(),
            mags: Vec::new(),
            done_at: None,
            re: Vec::new(),
            im: Vec::new(),
        };
        a.resize(2048);
        a
    }

    /// A power of two from 32 to 32768 (others are refused).
    pub fn resize(&mut self, n: usize) -> bool {
        if !(32..=32768).contains(&n) || !n.is_power_of_two() {
            return false;
        }
        if n == self.size {
            return true;
        }
        // Keep the newest samples.
        let mut h = vec![0i32; n];
        if self.size > 0 {
            let keep = n.min(self.size);
            let old_mask = self.size - 1;
            for i in 0..keep {
                h[n - 1 - i] = self.history[(self.at + self.size - 1 - i) & old_mask];
            }
        }
        self.history = h;
        self.at = 0;
        self.size = n;

        let m = n / 2;
        let q = n / 4;
        let qcos = build_quarter_cos_f64(n);

        // Pre-scaled Blackman window: w[i] = (0.42 - 0.5 cos(x) + 0.08 (2 cos^2(x) - 1)) / (32768 * n)
        let norm = 1.0 / (32768.0 * n as f64);
        let mut win = vec![0.0f32; n];
        for i in 0..=m {
            let cx = if i <= q { qcos[i] } else { -qcos[m - i] };
            let c2x = 2.0 * cx * cx - 1.0;
            let w = ((0.42 - 0.5 * cx + 0.08 * c2x) * norm) as f32;
            win[i] = w;
            if i > 0 && i < m {
                win[n - i] = w;
            }
        }
        self.window = win;

        // Bit-reversal table for half-size M = n/2 complex FFT.
        let mbits = m.trailing_zeros();
        self.bitrev = (0..m)
            .map(|i| (i.reverse_bits() >> (usize::BITS - mbits)) as u16)
            .collect();

        // Contiguous per-stage radix-4 twiddles for stages q_s = 4, 16, 64, ... while 4*q_s <= m.
        let mut r4_len = 0usize;
        let mut qs = 4usize;
        while qs * 4 <= m {
            r4_len += qs;
            qs *= 4;
        }
        self.r4_c1 = Vec::with_capacity(r4_len);
        self.r4_s1 = Vec::with_capacity(r4_len);
        self.r4_c2 = Vec::with_capacity(r4_len);
        self.r4_s2 = Vec::with_capacity(r4_len);
        self.r4_c3 = Vec::with_capacity(r4_len);
        self.r4_s3 = Vec::with_capacity(r4_len);
        let mut qs = 4usize;
        while qs * 4 <= m {
            // W_{4*qs}^k = e^{-i 2*pi*k / (4*qs)} = e^{-i 2*pi*(k * (n / (4*qs))) / n}
            let step = n / (4 * qs);
            for k in 0..qs {
                let (c1, s1) = lookup_cos_sin(&qcos, n, k * step);
                let (c2, s2) = lookup_cos_sin(&qcos, n, 2 * k * step);
                let (c3, s3) = lookup_cos_sin(&qcos, n, 3 * k * step);
                self.r4_c1.push(c1);
                self.r4_s1.push(s1);
                self.r4_c2.push(c2);
                self.r4_s2.push(s2);
                self.r4_c3.push(c3);
                self.r4_s3.push(s3);
            }
            qs *= 4;
        }

        // Optional final radix-2 stage if log2(m) is odd.
        self.r2_c.clear();
        self.r2_s.clear();
        if mbits & 1 != 0 {
            let half = m / 2;
            self.r2_c.reserve(half);
            self.r2_s.reserve(half);
            // W_m^k = e^{-i 2*pi*k / m} = e^{-i 2*pi*(2*k) / n}
            for k in 0..half {
                let (c, s) = lookup_cos_sin(&qcos, n, 2 * k);
                self.r2_c.push(c);
                self.r2_s.push(s);
            }
        }

        // Unpack twiddles for k in 0..n/4: cos/sin(2*pi*k / n).
        self.up_c = (0..q).map(|k| qcos[k] as f32).collect();
        self.up_s = (0..q).map(|k| qcos[q - k] as f32).collect();

        self.mags = vec![0.0; m];
        self.re = vec![0.0; m];
        self.im = vec![0.0; m];
        self.done_at = None;
        true
    }

    /// Takes the newest mono samples (Q15).
    pub fn push(&mut self, s: &[i32]) {
        let n = self.size;
        if s.is_empty() || n == 0 {
            return;
        }
        if s.len() >= n {
            self.history.copy_from_slice(&s[s.len() - n..]);
            self.at = 0;
            return;
        }
        let first = (n - self.at).min(s.len());
        self.history[self.at..self.at + first].copy_from_slice(&s[..first]);
        let rem = s.len() - first;
        if rem > 0 {
            self.history[..rem].copy_from_slice(&s[first..]);
        }
        self.at = (self.at + s.len()) & (n - 1);
    }

    /// Works the spectrum out again if frames came since (`now`: frames rendered).
    pub fn update(&mut self, now: u64) {
        if self.done_at == Some(now) {
            return;
        }
        self.done_at = Some(now);
        let n = self.size;
        let m = n / 2;

        // 1. Window + pack even/odd real samples into bit-reversed complex buffer of length M = N/2.
        let re = &mut self.re[..m];
        let im = &mut self.im[..m];
        let bitrev = &self.bitrev[..m];
        let win = &self.window[..n];
        let hist = &self.history[..n];

        if self.at & 1 == 0 {
            // Common fast path (quantum push is 128 samples -> even): zero modulo / bitmask!
            let split = n - self.at;
            let split_pairs = split / 2;
            let (tail, head) = (&hist[self.at..], &hist[..self.at]);
            let (win_tail, win_head) = win.split_at(split);
            let (br_tail, br_head) = bitrev.split_at(split_pairs);

            for ((hc, wc), &j) in tail.chunks_exact(2).zip(win_tail.chunks_exact(2)).zip(br_tail) {
                let x0 = hc[0].clamp(-IN_LIMIT, IN_LIMIT) as f32 * wc[0];
                let x1 = hc[1].clamp(-IN_LIMIT, IN_LIMIT) as f32 * wc[1];
                let ju = j as usize;
                re[ju] = x0;
                im[ju] = x1;
            }
            for ((hc, wc), &j) in head.chunks_exact(2).zip(win_head.chunks_exact(2)).zip(br_head) {
                let x0 = hc[0].clamp(-IN_LIMIT, IN_LIMIT) as f32 * wc[0];
                let x1 = hc[1].clamp(-IN_LIMIT, IN_LIMIT) as f32 * wc[1];
                let ju = j as usize;
                re[ju] = x0;
                im[ju] = x1;
            }
        } else {
            let mask = n - 1;
            let at = self.at;
            for (p, (&j, wc)) in bitrev.iter().zip(win.chunks_exact(2)).enumerate() {
                let idx0 = (at + 2 * p) & mask;
                let idx1 = (idx0 + 1) & mask;
                let x0 = hist[idx0].clamp(-IN_LIMIT, IN_LIMIT) as f32 * wc[0];
                let x1 = hist[idx1].clamp(-IN_LIMIT, IN_LIMIT) as f32 * wc[1];
                let ju = j as usize;
                re[ju] = x0;
                im[ju] = x1;
            }
        }

        // 2. Half-size M-point complex forward FFT: multiply-free radix-4 stage 0, then radix-4 stages.
        for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
            let (r0, r1, r2, r3) = (rc[0], rc[1], rc[2], rc[3]);
            let (i0, i1, i2, i3) = (ic[0], ic[1], ic[2], ic[3]);
            let (t0r, t0i) = (r0 + r1, i0 + i1);
            let (t1r, t1i) = (r0 - r1, i0 - i1);
            let (t2r, t2i) = (r2 + r3, i2 + i3);
            let (t3r, t3i) = (r2 - r3, i2 - i3);
            rc[0] = t0r + t2r;
            ic[0] = t0i + t2i;
            rc[1] = t1r + t3i;
            ic[1] = t1i - t3r;
            rc[2] = t0r - t2r;
            ic[2] = t0i - t2i;
            rc[3] = t1r - t3i;
            ic[3] = t1i + t3r;
        }

        let mut off = 0usize;
        let mut qs = 4usize;
        while qs * 4 <= m {
            let c1 = &self.r4_c1[off..off + qs];
            let s1 = &self.r4_s1[off..off + qs];
            let c2 = &self.r4_c2[off..off + qs];
            let s2 = &self.r4_s2[off..off + qs];
            let c3 = &self.r4_c3[off..off + qs];
            let s3 = &self.r4_s3[off..off + qs];
            let span = qs * 4;
            for (rb, ib) in re.chunks_exact_mut(span).zip(im.chunks_exact_mut(span)) {
                let (r01, r23) = rb.split_at_mut(2 * qs);
                let (r0, r1) = r01.split_at_mut(qs);
                let (r2, r3) = r23.split_at_mut(qs);
                let (i01, i23) = ib.split_at_mut(2 * qs);
                let (i0, i1) = i01.split_at_mut(qs);
                let (i2, i3) = i23.split_at_mut(qs);

                for k in 0..qs {
                    let a0r = r0[k];
                    let a0i = i0[k];

                    let (x1r, x1i) = (r1[k], i1[k]);
                    let (c2k, s2k) = (c2[k], s2[k]);
                    let a1r = x1r * c2k + x1i * s2k;
                    let a1i = x1i * c2k - x1r * s2k;

                    let (x2r, x2i) = (r2[k], i2[k]);
                    let (c1k, s1k) = (c1[k], s1[k]);
                    let a2r = x2r * c1k + x2i * s1k;
                    let a2i = x2i * c1k - x2r * s1k;

                    let (x3r, x3i) = (r3[k], i3[k]);
                    let (c3k, s3k) = (c3[k], s3[k]);
                    let a3r = x3r * c3k + x3i * s3k;
                    let a3i = x3i * c3k - x3r * s3k;

                    let t0r = a0r + a1r;
                    let t0i = a0i + a1i;
                    let t1r = a0r - a1r;
                    let t1i = a0i - a1i;
                    let t2r = a2r + a3r;
                    let t2i = a2i + a3i;
                    let t3r = a2r - a3r;
                    let t3i = a2i - a3i;

                    r0[k] = t0r + t2r;
                    i0[k] = t0i + t2i;
                    r1[k] = t1r + t3i;
                    i1[k] = t1i - t3r;
                    r2[k] = t0r - t2r;
                    i2[k] = t0i - t2i;
                    r3[k] = t1r - t3i;
                    i3[k] = t1i + t3r;
                }
            }
            off += qs;
            qs *= 4;
        }

        // Optional final radix-2 stage when log2(M) is odd.
        if !self.r2_c.is_empty() {
            let half = m / 2;
            let (r0, r1) = re.split_at_mut(half);
            let (i0, i1) = im.split_at_mut(half);
            let rc = &self.r2_c[..half];
            let rs = &self.r2_s[..half];
            for k in 0..half {
                let (br, bi) = (r1[k], i1[k]);
                let (ck, sk) = (rc[k], rs[k]);
                let tr = br * ck + bi * sk;
                let ti = bi * ck - br * sk;
                let (ar, ai) = (r0[k], i0[k]);
                r0[k] = ar + tr;
                i0[k] = ai + ti;
                r1[k] = ar - tr;
                i1[k] = ai - ti;
            }
        }

        // 3. Fused real-to-complex unpack + magnitude + temporal smoothing for bins 0..M.
        let tau = self.smoothing.clamp(0.0, 1.0) as f32;
        let one_minus_tau = 1.0 - tau;
        let mags = &mut self.mags[..m];
        let half = m / 2;

        // Bin 0 (DC): X[0] = Z_r[0] + Z_i[0] (purely real).
        let m0 = (re[0] + im[0]).abs();
        let s0 = tau * mags[0] + one_minus_tau * m0;
        mags[0] = if s0 >= MAG_FLOOR { s0 } else { 0.0 };

        // Bin M/2: X[M/2] = Z_r[M/2] - i Z_i[M/2].
        let mh = fast_sqrt_f32(re[half] * re[half] + im[half] * im[half]);
        let sh = tau * mags[half] + one_minus_tau * mh;
        mags[half] = if sh >= MAG_FLOOR { sh } else { 0.0 };

        // Paired bins k and M - k for k in 1..M/2 (disjoint slices -> zero bounds checks, SIMD-friendly).
        let (re_lo, re_hi) = re.split_at(half);
        let (im_lo, im_hi) = im.split_at(half);
        let (mags_lo, mags_hi) = mags.split_at_mut(half);
        let up_c = &self.up_c[1..half];
        let up_s = &self.up_s[1..half];
        let lo_iter = re_lo[1..]
            .iter()
            .zip(&im_lo[1..])
            .zip(mags_lo[1..].iter_mut());
        let hi_iter = re_hi[1..]
            .iter()
            .rev()
            .zip(im_hi[1..].iter().rev())
            .zip(mags_hi[1..].iter_mut().rev());
        for ((((&ar, &ai), ml), ((&br, &bi), mh)), (&ck, &sk)) in
            lo_iter.zip(hi_iter).zip(up_c.iter().zip(up_s.iter()))
        {
            let er = 0.5 * (ar + br);
            let ei = 0.5 * (ai - bi);
            let or = 0.5 * (ai + bi);
            let oi = 0.5 * (br - ar);
            let tr = or * ck + oi * sk;
            let ti = oi * ck - or * sk;

            let x1r = er + tr;
            let x1i = ei + ti;
            let mag1 = fast_sqrt_f32(x1r * x1r + x1i * x1i);
            let sm1 = tau * *ml + one_minus_tau * mag1;
            *ml = if sm1 >= MAG_FLOOR { sm1 } else { 0.0 };

            let x2r = er - tr;
            let x2i = ei - ti;
            let mag2 = fast_sqrt_f32(x2r * x2r + x2i * x2i);
            let sm2 = tau * *mh + one_minus_tau * mag2;
            *mh = if sm2 >= MAG_FLOOR { sm2 } else { 0.0 };
        }
    }

    pub fn bins(&self) -> usize {
        self.size / 2
    }

    /// Decibels of bin `k`, Q16; None for silence (minus infinity).
    pub fn db_q16(&self, k: usize) -> Option<i64> {
        let m = self.mags[k];
        if m <= 0.0 || !m.is_finite() {
            return None;
        }
        Some((fast_log2_f32(m) * (DB_PER_LOG2 * 65536.0)) as i64)
    }

    pub fn float_frequency(&self, out: &mut [f32]) {
        let n = out.len().min(self.bins());
        for (o, &m) in out[..n].iter_mut().zip(&self.mags[..n]) {
            *o = if m > 0.0 {
                fast_log2_f32(m) * DB_PER_LOG2
            } else {
                f32::NEG_INFINITY
            };
        }
    }

    pub fn byte_frequency(&self, out: &mut [u8]) {
        let n = out.len().min(self.bins());
        let lo = self.min_db as f32;
        let inv_span = 255.0 / ((self.max_db - self.min_db) as f32).max(1.0e-6);
        for (o, &m) in out[..n].iter_mut().zip(&self.mags[..n]) {
            *o = if m > 0.0 {
                let db = fast_log2_f32(m) * DB_PER_LOG2;
                ((db - lo) * inv_span).clamp(0.0, 255.0) as u8
            } else {
                0
            };
        }
    }

    pub fn float_time(&self, out: &mut [f32]) {
        let n = out.len().min(self.size);
        let first = (self.size - self.at).min(n);
        let inv = 1.0f32 / 32768.0;
        for (o, &s) in out[..first].iter_mut().zip(&self.history[self.at..self.at + first]) {
            *o = s as f32 * inv;
        }
        if first < n {
            for (o, &s) in out[first..n].iter_mut().zip(&self.history[..n - first]) {
                *o = s as f32 * inv;
            }
        }
    }

    pub fn byte_time(&self, out: &mut [u8]) {
        let n = out.len().min(self.size);
        let first = (self.size - self.at).min(n);
        for (o, &s) in out[..first].iter_mut().zip(&self.history[self.at..self.at + first]) {
            *o = (128 + (s >> 8)).clamp(0, 255) as u8;
        }
        if first < n {
            for (o, &s) in out[first..n].iter_mut().zip(&self.history[..n - first]) {
                *o = (128 + (s >> 8)).clamp(0, 255) as u8;
            }
        }
    }
}

impl Default for Analyser {
    fn default() -> Self {
        Self::new()
    }
}

pub fn isqrt(v: u64) -> u64 {
    v.isqrt()
}

/// log2(v) in Q16, from the top bit and a short table for the rest.
pub fn log2_q16(v: u64) -> i64 {
    // log2(1 + i/64) in Q16, i = 0..=64
    const T: [u32; 65] = [
        0, 1466, 2909, 4331, 5732, 7112, 8473, 9814, 11136, 12440, 13727, 14996, 16248, 17484,
        18704, 19909, 21098, 22272, 23433, 24579, 25711, 26830, 27936, 29029, 30109, 31178, 32234,
        33279, 34312, 35334, 36346, 37346, 38336, 39316, 40286, 41246, 42196, 43137, 44068, 44990,
        45904, 46809, 47705, 48593, 49472, 50344, 51207, 52063, 52911, 53751, 54584, 55410, 56229,
        57040, 57845, 58643, 59434, 60219, 60997, 61769, 62534, 63294, 64047, 64794, 65536,
    ];
    let top = 63 - v.leading_zeros() as i64;
    // The 22 bits below the top one.
    let frac = if top >= 22 {
        (v >> (top - 22)) & 0x3F_FFFF
    } else {
        (v << (22 - top)) & 0x3F_FFFF
    };
    let i = (frac >> 16) as usize;
    let f = (frac & 0xFFFF) as i64;
    let (a, b) = (T[i] as i64, T[i + 1] as i64);
    (top << 16) + a + (((b - a) * f) >> 16)
}
