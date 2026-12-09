// SPDX-License-Identifier: GPL-3.0-only
//! SIMD-accelerated DSP kernels for Moan (`#![no_std]`-compatible).
//!
//! Provides deterministic, safe-interface x86_64 AVX2/SSE2 and aarch64 NEON
//! implementations with scalar fallbacks for soft-float targets
//! (`x86_64-sex.json`, `aarch64-sex.json`):
//! - [`complex_mac`]: frequency-domain complex multiply-accumulate (partitioned convolution)
//! - [`fft_butterfly_block`]: Radix-2 FFT butterfly inner loop
//! - [`scale_complex`]: complex buffer scaling (IFFT `1/N` normalization)
//! - [`apply_window_f32`]: in-place spectral window multiplication
//! - [`ncc_dot_energy`]: WSOLA cross-correlation dot product & candidate energy
//! - [`overlap_add_mono_slice`] / [`overlap_add_stereo_slice`]: windowed overlap-add
//! - [`stereo_i16_minmax`]: stereo `i16` waveform peak extrema reduction

use crate::spectral_fft::Complex;

// Compile-time layout guarantee for casting `&[Complex]` to `*const f32`.
const _: () = {
    assert!(core::mem::size_of::<Complex>() == 8);
    assert!(core::mem::align_of::<Complex>() == 4);
};

// ---------------------------------------------------------------------------
// Public dispatch functions
// ---------------------------------------------------------------------------

/// Compute `acc[i] += a[i] * b[i]` across `0..acc.len().min(a.len()).min(b.len())`.
#[inline]
pub fn complex_mac(acc: &mut [Complex], a: &[Complex], b: &[Complex]) {
    let len = acc.len().min(a.len()).min(b.len());
    let acc = &mut acc[..len];
    let a = &a[..len];
    let b = &b[..len];

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled by target_feature and all slices have length `len`.
        unsafe { neon::complex_mac(acc, a, b) };
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled by target_feature and all slices have length `len`.
            unsafe { x86::complex_mac_avx2(acc, a, b) };
            return;
        }
        #[cfg(all(not(target_feature = "avx2"), test))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime and all slices have length `len`.
                unsafe { x86::complex_mac_avx2(acc, a, b) };
                return;
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is enabled by target_feature and all slices have length `len`.
            unsafe { x86::complex_mac_sse2(acc, a, b) };
            return;
        }
    }

    #[allow(unreachable_code)]
    complex_mac_scalar(acc, a, b);
}

/// Apply Radix-2 Cooley-Tukey butterflies in-place:
/// `t = v[k] * twiddles[k]; (u[k], v[k]) = (u[k] + t, u[k] - t)`.
#[inline]
pub fn fft_butterfly_block(u: &mut [Complex], v: &mut [Complex], twiddles: &[Complex]) {
    let len = u.len().min(v.len()).min(twiddles.len());
    let u = &mut u[..len];
    let v = &mut v[..len];
    let twiddles = &twiddles[..len];

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled by target_feature and all slices have length `len`.
        unsafe { neon::fft_butterfly_block(u, v, twiddles) };
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled by target_feature and all slices have length `len`.
            unsafe { x86::fft_butterfly_block_avx2(u, v, twiddles) };
            return;
        }
        #[cfg(all(not(target_feature = "avx2"), test))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime and all slices have length `len`.
                unsafe { x86::fft_butterfly_block_avx2(u, v, twiddles) };
                return;
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is enabled by target_feature and all slices have length `len`.
            unsafe { x86::fft_butterfly_block_sse2(u, v, twiddles) };
            return;
        }
    }

    #[allow(unreachable_code)]
    fft_butterfly_block_scalar(u, v, twiddles);
}

/// Multiply every complex sample in `buf` by scalar `scale`.
#[inline]
pub fn scale_complex(buf: &mut [Complex], scale: f32) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled by target_feature.
        unsafe { neon::scale_complex(buf, scale) };
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled by target_feature.
            unsafe { x86::scale_complex_avx2(buf, scale) };
            return;
        }
        #[cfg(all(not(target_feature = "avx2"), test))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime.
                unsafe { x86::scale_complex_avx2(buf, scale) };
                return;
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is enabled by target_feature.
            unsafe { x86::scale_complex_sse2(buf, scale) };
            return;
        }
    }

    #[allow(unreachable_code)]
    scale_complex_scalar(buf, scale);
}

/// Multiply `samples[i] *= window[i]` across `0..samples.len().min(window.len())`.
#[inline]
pub fn apply_window_f32(samples: &mut [f32], window: &[f32]) {
    let len = samples.len().min(window.len());
    let samples = &mut samples[..len];
    let window = &window[..len];

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled by target_feature and both slices have length `len`.
        unsafe { neon::apply_window_f32(samples, window) };
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled by target_feature and both slices have length `len`.
            unsafe { x86::apply_window_f32_avx2(samples, window) };
            return;
        }
        #[cfg(all(not(target_feature = "avx2"), test))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime and both slices have length `len`.
                unsafe { x86::apply_window_f32_avx2(samples, window) };
                return;
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is enabled by target_feature and both slices have length `len`.
            unsafe { x86::apply_window_f32_sse2(samples, window) };
            return;
        }
    }

    #[allow(unreachable_code)]
    apply_window_f32_scalar(samples, window);
}

/// Compute `(dot, energy_b)` = `(sum(a[i]*b[i]), sum(b[i]*b[i]))` stepping by `step` (`1` or `2`).
#[inline]
pub fn ncc_dot_energy(a: &[f32], b: &[f32], step: usize) -> (f32, f32) {
    let len = a.len().min(b.len());
    if len == 0 || step == 0 {
        return (0.0, 0.0);
    }
    let a = &a[..len];
    let b = &b[..len];

    if step == 1 || step == 2 {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: NEON is enabled by target_feature and both slices have length `len`.
            return unsafe {
                if step == 1 {
                    neon::ncc_dot_energy_step1(a, b)
                } else {
                    neon::ncc_dot_energy_step2(a, b)
                }
            };
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            #[cfg(target_feature = "avx2")]
            {
                // SAFETY: AVX2 is enabled by target_feature and both slices have length `len`.
                return unsafe {
                    if step == 1 {
                        x86::ncc_dot_energy_step1_avx2(a, b)
                    } else {
                        x86::ncc_dot_energy_step2_sse2(a, b)
                    }
                };
            }
            #[cfg(all(not(target_feature = "avx2"), test))]
            {
                if step == 1 && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 verified at runtime and both slices have length `len`.
                    return unsafe { x86::ncc_dot_energy_step1_avx2(a, b) };
                }
            }
            #[cfg(not(target_feature = "avx2"))]
            {
                // SAFETY: SSE2 is enabled by target_feature and both slices have length `len`.
                return unsafe {
                    if step == 1 {
                        x86::ncc_dot_energy_step1_sse2(a, b)
                    } else {
                        x86::ncc_dot_energy_step2_sse2(a, b)
                    }
                };
            }
        }
    }

    #[allow(unreachable_code)]
    ncc_dot_energy_scalar(a, b, step)
}

/// Windowed mono overlap-add: `out[i] += input[i] * hann[i]; weights[i] += hann[i]`.
#[inline]
pub fn overlap_add_mono_slice(input: &[f32], out: &mut [f32], weights: &mut [f32], hann: &[f32]) {
    let len = input.len().min(out.len()).min(weights.len()).min(hann.len());
    let input = &input[..len];
    let out = &mut out[..len];
    let weights = &mut weights[..len];
    let hann = &hann[..len];

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled by target_feature and all slices have length `len`.
        unsafe { neon::overlap_add_mono(input, out, weights, hann) };
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled by target_feature and all slices have length `len`.
            unsafe { x86::overlap_add_mono_avx2(input, out, weights, hann) };
            return;
        }
        #[cfg(all(not(target_feature = "avx2"), test))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime and all slices have length `len`.
                unsafe { x86::overlap_add_mono_avx2(input, out, weights, hann) };
                return;
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is enabled by target_feature and all slices have length `len`.
            unsafe { x86::overlap_add_mono_sse2(input, out, weights, hann) };
            return;
        }
    }

    #[allow(unreachable_code)]
    overlap_add_mono_scalar(input, out, weights, hann);
}

/// Windowed stereo overlap-add:
/// `out_l[i] += in_l[i] * hann[i]; out_r[i] += in_r[i] * hann[i]; weights[i] += hann[i]`.
#[inline]
pub fn overlap_add_stereo_slice(
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
    weights: &mut [f32],
    hann: &[f32],
) {
    let len = in_l
        .len()
        .min(in_r.len())
        .min(out_l.len())
        .min(out_r.len())
        .min(weights.len())
        .min(hann.len());
    let in_l = &in_l[..len];
    let in_r = &in_r[..len];
    let out_l = &mut out_l[..len];
    let out_r = &mut out_r[..len];
    let weights = &mut weights[..len];
    let hann = &hann[..len];

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled by target_feature and all slices have length `len`.
        unsafe { neon::overlap_add_stereo(in_l, in_r, out_l, out_r, weights, hann) };
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled by target_feature and all slices have length `len`.
            unsafe { x86::overlap_add_stereo_avx2(in_l, in_r, out_l, out_r, weights, hann) };
            return;
        }
        #[cfg(all(not(target_feature = "avx2"), test))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime and all slices have length `len`.
                unsafe { x86::overlap_add_stereo_avx2(in_l, in_r, out_l, out_r, weights, hann) };
                return;
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is enabled by target_feature and all slices have length `len`.
            unsafe { x86::overlap_add_stereo_sse2(in_l, in_r, out_l, out_r, weights, hann) };
            return;
        }
    }

    #[allow(unreachable_code)]
    overlap_add_stereo_scalar(in_l, in_r, out_l, out_r, weights, hann);
}

/// Reduce a slice of stereo `i16` frames to `(lo, hi)` extrema anchored at `(0, 0)`.
#[inline]
pub fn stereo_i16_minmax(frames: &[[i16; 2]]) -> (i32, i32) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled by target_feature.
        return unsafe { neon::stereo_i16_minmax(frames) };
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled by target_feature.
            return unsafe { x86::stereo_i16_minmax_avx2(frames) };
        }
        #[cfg(all(not(target_feature = "avx2"), test))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime.
                return unsafe { x86::stereo_i16_minmax_avx2(frames) };
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is enabled by target_feature.
            return unsafe { x86::stereo_i16_minmax_sse2(frames) };
        }
    }

    #[allow(unreachable_code)]
    stereo_i16_minmax_scalar(frames)
}

// ---------------------------------------------------------------------------
// Scalar reference implementations
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn complex_mac_scalar(acc: &mut [Complex], a: &[Complex], b: &[Complex]) {
    let len = acc.len().min(a.len()).min(b.len());
    for k in 0..len {
        let av = a[k];
        let bv = b[k];
        acc[k].re += av.re * bv.re - av.im * bv.im;
        acc[k].im += av.re * bv.im + av.im * bv.re;
    }
}

#[inline]
pub(crate) fn fft_butterfly_block_scalar(
    u: &mut [Complex],
    v: &mut [Complex],
    twiddles: &[Complex],
) {
    let len = u.len().min(v.len()).min(twiddles.len());
    for k in 0..len {
        let uk = u[k];
        let vk = v[k];
        let w = twiddles[k];
        let t = Complex {
            re: vk.re * w.re - vk.im * w.im,
            im: vk.re * w.im + vk.im * w.re,
        };
        u[k] = Complex {
            re: uk.re + t.re,
            im: uk.im + t.im,
        };
        v[k] = Complex {
            re: uk.re - t.re,
            im: uk.im - t.im,
        };
    }
}

#[inline]
pub(crate) fn scale_complex_scalar(buf: &mut [Complex], scale: f32) {
    for c in buf.iter_mut() {
        c.re *= scale;
        c.im *= scale;
    }
}

#[inline]
pub(crate) fn apply_window_f32_scalar(samples: &mut [f32], window: &[f32]) {
    for (s, &w) in samples.iter_mut().zip(window.iter()) {
        *s *= w;
    }
}

#[inline]
pub(crate) fn ncc_dot_energy_scalar(a: &[f32], b: &[f32], step: usize) -> (f32, f32) {
    let mut dot = 0.0f32;
    let mut energy_b = 0.0f32;
    let len = a.len().min(b.len());
    let mut i = 0;
    while i < len {
        let av = a[i];
        let bv = b[i];
        dot += av * bv;
        energy_b += bv * bv;
        i += step;
    }
    (dot, energy_b)
}

#[inline]
pub(crate) fn overlap_add_mono_scalar(
    input: &[f32],
    out: &mut [f32],
    weights: &mut [f32],
    hann: &[f32],
) {
    let len = input.len().min(out.len()).min(weights.len()).min(hann.len());
    for i in 0..len {
        let w = hann[i];
        out[i] += input[i] * w;
        weights[i] += w;
    }
}

#[inline]
pub(crate) fn overlap_add_stereo_scalar(
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
    weights: &mut [f32],
    hann: &[f32],
) {
    let len = in_l
        .len()
        .min(in_r.len())
        .min(out_l.len())
        .min(out_r.len())
        .min(weights.len())
        .min(hann.len());
    for i in 0..len {
        let w = hann[i];
        out_l[i] += in_l[i] * w;
        out_r[i] += in_r[i] * w;
        weights[i] += w;
    }
}

#[inline]
pub(crate) fn stereo_i16_minmax_scalar(frames: &[[i16; 2]]) -> (i32, i32) {
    let (mut lo, mut hi) = (0i32, 0i32);
    for frame in frames {
        lo = lo.min(frame[0] as i32).min(frame[1] as i32);
        hi = hi.max(frame[0] as i32).max(frame[1] as i32);
    }
    (lo, hi)
}

// ---------------------------------------------------------------------------
// aarch64 NEON backend
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use core::arch::aarch64::*;

    use crate::spectral_fft::Complex;

    use super::{
        apply_window_f32_scalar, complex_mac_scalar, fft_butterfly_block_scalar,
        overlap_add_mono_scalar, overlap_add_stereo_scalar, scale_complex_scalar,
    };

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn complex_mac(acc: &mut [Complex], a: &[Complex], b: &[Complex]) {
        let len = acc.len();
        let chunks = len / 4;
        let p_acc = acc.as_mut_ptr() as *mut f32;
        let p_a = a.as_ptr() as *const f32;
        let p_b = b.as_ptr() as *const f32;

        for c in 0..chunks {
            let off = c * 8;
            let av = vld2q_f32(p_a.add(off));
            let bv = vld2q_f32(p_b.add(off));
            let accv = vld2q_f32(p_acc.add(off));

            let re = vfmsq_f32(vfmaq_f32(accv.0, av.0, bv.0), av.1, bv.1);
            let im = vfmaq_f32(vfmaq_f32(accv.1, av.0, bv.1), av.1, bv.0);

            vst2q_f32(p_acc.add(off), float32x4x2_t(re, im));
        }

        let done = chunks * 4;
        if done < len {
            complex_mac_scalar(&mut acc[done..], &a[done..], &b[done..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn fft_butterfly_block(
        u: &mut [Complex],
        v: &mut [Complex],
        twiddles: &[Complex],
    ) {
        let len = u.len();
        let chunks = len / 4;
        let p_u = u.as_mut_ptr() as *mut f32;
        let p_v = v.as_mut_ptr() as *mut f32;
        let p_w = twiddles.as_ptr() as *const f32;

        for c in 0..chunks {
            let off = c * 8;
            let uv = vld2q_f32(p_u.add(off));
            let vv = vld2q_f32(p_v.add(off));
            let wv = vld2q_f32(p_w.add(off));

            let t_re = vfmsq_f32(vmulq_f32(vv.0, wv.0), vv.1, wv.1);
            let t_im = vfmaq_f32(vmulq_f32(vv.0, wv.1), vv.1, wv.0);

            let out_u = float32x4x2_t(vaddq_f32(uv.0, t_re), vaddq_f32(uv.1, t_im));
            let out_v = float32x4x2_t(vsubq_f32(uv.0, t_re), vsubq_f32(uv.1, t_im));

            vst2q_f32(p_u.add(off), out_u);
            vst2q_f32(p_v.add(off), out_v);
        }

        let done = chunks * 4;
        if done < len {
            fft_butterfly_block_scalar(&mut u[done..], &mut v[done..], &twiddles[done..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scale_complex(buf: &mut [Complex], scale: f32) {
        let len = buf.len();
        let chunks = len / 2;
        let ptr = buf.as_mut_ptr() as *mut f32;
        let vs = vdupq_n_f32(scale);

        for c in 0..chunks {
            let off = c * 4;
            let v = vld1q_f32(ptr.add(off));
            vst1q_f32(ptr.add(off), vmulq_f32(v, vs));
        }

        let done = chunks * 2;
        if done < len {
            scale_complex_scalar(&mut buf[done..], scale);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn apply_window_f32(samples: &mut [f32], window: &[f32]) {
        let len = samples.len();
        let chunks = len / 4;
        let p_s = samples.as_mut_ptr();
        let p_w = window.as_ptr();

        for c in 0..chunks {
            let off = c * 4;
            let vs = vld1q_f32(p_s.add(off));
            let vw = vld1q_f32(p_w.add(off));
            vst1q_f32(p_s.add(off), vmulq_f32(vs, vw));
        }

        let done = chunks * 4;
        if done < len {
            apply_window_f32_scalar(&mut samples[done..], &window[done..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn ncc_dot_energy_step1(a: &[f32], b: &[f32]) -> (f32, f32) {
        let len = a.len();
        let chunks = len / 4;
        let p_a = a.as_ptr();
        let p_b = b.as_ptr();

        let mut acc_dot = vdupq_n_f32(0.0);
        let mut acc_en = vdupq_n_f32(0.0);

        for c in 0..chunks {
            let off = c * 4;
            let va = vld1q_f32(p_a.add(off));
            let vb = vld1q_f32(p_b.add(off));
            acc_dot = vaddq_f32(acc_dot, vmulq_f32(va, vb));
            acc_en = vaddq_f32(acc_en, vmulq_f32(vb, vb));
        }

        let mut dot = vaddvq_f32(acc_dot);
        let mut en = vaddvq_f32(acc_en);

        for i in (chunks * 4)..len {
            let av = *p_a.add(i);
            let bv = *p_b.add(i);
            dot += av * bv;
            en += bv * bv;
        }
        (dot, en)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn ncc_dot_energy_step2(a: &[f32], b: &[f32]) -> (f32, f32) {
        let len = a.len();
        let chunks = len / 8;
        let p_a = a.as_ptr();
        let p_b = b.as_ptr();

        let mut acc_dot = vdupq_n_f32(0.0);
        let mut acc_en = vdupq_n_f32(0.0);

        for c in 0..chunks {
            let off = c * 8;
            // `.0` contains the 4 even-indexed elements `[0, 2, 4, 6]`.
            let va = vld2q_f32(p_a.add(off)).0;
            let vb = vld2q_f32(p_b.add(off)).0;
            acc_dot = vaddq_f32(acc_dot, vmulq_f32(va, vb));
            acc_en = vaddq_f32(acc_en, vmulq_f32(vb, vb));
        }

        let mut dot = vaddvq_f32(acc_dot);
        let mut en = vaddvq_f32(acc_en);

        let mut i = chunks * 8;
        while i < len {
            let av = *p_a.add(i);
            let bv = *p_b.add(i);
            dot += av * bv;
            en += bv * bv;
            i += 2;
        }
        (dot, en)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn overlap_add_mono(
        input: &[f32],
        out: &mut [f32],
        weights: &mut [f32],
        hann: &[f32],
    ) {
        let len = input.len();
        let chunks = len / 4;
        let p_in = input.as_ptr();
        let p_out = out.as_mut_ptr();
        let p_w = weights.as_mut_ptr();
        let p_h = hann.as_ptr();

        for c in 0..chunks {
            let off = c * 4;
            let vi = vld1q_f32(p_in.add(off));
            let vh = vld1q_f32(p_h.add(off));
            let vo = vld1q_f32(p_out.add(off));
            let vw = vld1q_f32(p_w.add(off));

            vst1q_f32(p_out.add(off), vaddq_f32(vo, vmulq_f32(vi, vh)));
            vst1q_f32(p_w.add(off), vaddq_f32(vw, vh));
        }

        let done = chunks * 4;
        if done < len {
            overlap_add_mono_scalar(
                &input[done..],
                &mut out[done..],
                &mut weights[done..],
                &hann[done..],
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn overlap_add_stereo(
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        weights: &mut [f32],
        hann: &[f32],
    ) {
        let len = in_l.len();
        let chunks = len / 4;
        let p_il = in_l.as_ptr();
        let p_ir = in_r.as_ptr();
        let p_ol = out_l.as_mut_ptr();
        let p_or = out_r.as_mut_ptr();
        let p_w = weights.as_mut_ptr();
        let p_h = hann.as_ptr();

        for c in 0..chunks {
            let off = c * 4;
            let vh = vld1q_f32(p_h.add(off));
            let vil = vld1q_f32(p_il.add(off));
            let vir = vld1q_f32(p_ir.add(off));
            let vol = vld1q_f32(p_ol.add(off));
            let vor = vld1q_f32(p_or.add(off));
            let vw = vld1q_f32(p_w.add(off));

            vst1q_f32(p_ol.add(off), vaddq_f32(vol, vmulq_f32(vil, vh)));
            vst1q_f32(p_or.add(off), vaddq_f32(vor, vmulq_f32(vir, vh)));
            vst1q_f32(p_w.add(off), vaddq_f32(vw, vh));
        }

        let done = chunks * 4;
        if done < len {
            overlap_add_stereo_scalar(
                &in_l[done..],
                &in_r[done..],
                &mut out_l[done..],
                &mut out_r[done..],
                &mut weights[done..],
                &hann[done..],
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn stereo_i16_minmax(frames: &[[i16; 2]]) -> (i32, i32) {
        let total_i16 = frames.len() * 2;
        let ptr = frames.as_ptr() as *const i16;
        let chunks4 = total_i16 / 32;

        let mut vmin0 = vdupq_n_s16(0);
        let mut vmin1 = vdupq_n_s16(0);
        let mut vmin2 = vdupq_n_s16(0);
        let mut vmin3 = vdupq_n_s16(0);
        let mut vmax0 = vdupq_n_s16(0);
        let mut vmax1 = vdupq_n_s16(0);
        let mut vmax2 = vdupq_n_s16(0);
        let mut vmax3 = vdupq_n_s16(0);

        for c in 0..chunks4 {
            let base = c * 32;
            let v0 = vld1q_s16(ptr.add(base));
            let v1 = vld1q_s16(ptr.add(base + 8));
            let v2 = vld1q_s16(ptr.add(base + 16));
            let v3 = vld1q_s16(ptr.add(base + 24));
            vmin0 = vminq_s16(vmin0, v0);
            vmax0 = vmaxq_s16(vmax0, v0);
            vmin1 = vminq_s16(vmin1, v1);
            vmax1 = vmaxq_s16(vmax1, v1);
            vmin2 = vminq_s16(vmin2, v2);
            vmax2 = vmaxq_s16(vmax2, v2);
            vmin3 = vminq_s16(vmin3, v3);
            vmax3 = vmaxq_s16(vmax3, v3);
        }

        let mut vmin = vminq_s16(vminq_s16(vmin0, vmin1), vminq_s16(vmin2, vmin3));
        let mut vmax = vmaxq_s16(vmaxq_s16(vmax0, vmax1), vmaxq_s16(vmax2, vmax3));

        let mut idx = chunks4 * 32;
        while idx + 8 <= total_i16 {
            let v = vld1q_s16(ptr.add(idx));
            vmin = vminq_s16(vmin, v);
            vmax = vmaxq_s16(vmax, v);
            idx += 8;
        }

        let mut lo = vminvq_s16(vmin) as i32;
        let mut hi = vmaxvq_s16(vmax) as i32;

        while idx < total_i16 {
            let s = *ptr.add(idx) as i32;
            lo = lo.min(s);
            hi = hi.max(s);
            idx += 1;
        }
        (lo, hi)
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 / SSE2 backend
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use core::arch::x86_64::*;

    use crate::spectral_fft::Complex;

    use super::{
        apply_window_f32_scalar, complex_mac_scalar, fft_butterfly_block_scalar,
        overlap_add_mono_scalar, overlap_add_stereo_scalar, scale_complex_scalar,
    };

    #[cfg(any(target_feature = "avx2", test))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn complex_mac_avx2(acc: &mut [Complex], a: &[Complex], b: &[Complex]) {
        let len = acc.len();
        let chunks = len / 4;
        let p_acc = acc.as_mut_ptr() as *mut f32;
        let p_a = a.as_ptr() as *const f32;
        let p_b = b.as_ptr() as *const f32;

        for c in 0..chunks {
            let off = c * 8;
            let av = _mm256_loadu_ps(p_a.add(off));
            let bv = _mm256_loadu_ps(p_b.add(off));
            let accv = _mm256_loadu_ps(p_acc.add(off));

            let a_re = _mm256_moveldup_ps(av);
            let a_im = _mm256_movehdup_ps(av);
            let b_swap = _mm256_permute_ps(bv, 0xB1);

            let prod1 = _mm256_mul_ps(a_re, bv);
            let prod2 = _mm256_mul_ps(a_im, b_swap);
            let prod = _mm256_addsub_ps(prod1, prod2);

            _mm256_storeu_ps(p_acc.add(off), _mm256_add_ps(accv, prod));
        }

        let done = chunks * 4;
        if done < len {
            complex_mac_sse2(&mut acc[done..], &a[done..], &b[done..]);
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn complex_mac_sse2(acc: &mut [Complex], a: &[Complex], b: &[Complex]) {
        let len = acc.len();
        let chunks = len / 2;
        let p_acc = acc.as_mut_ptr() as *mut f32;
        let p_a = a.as_ptr() as *const f32;
        let p_b = b.as_ptr() as *const f32;
        let sign_even = _mm_setr_ps(-0.0, 0.0, -0.0, 0.0);

        for c in 0..chunks {
            let off = c * 4;
            let av = _mm_loadu_ps(p_a.add(off));
            let bv = _mm_loadu_ps(p_b.add(off));
            let accv = _mm_loadu_ps(p_acc.add(off));

            let a_re = _mm_shuffle_ps(av, av, 0xA0); // [ar0, ar0, ar1, ar1]
            let a_im = _mm_shuffle_ps(av, av, 0xF5); // [ai0, ai0, ai1, ai1]
            let b_swap = _mm_shuffle_ps(bv, bv, 0xB1); // [bi0, br0, bi1, br1]

            let prod1 = _mm_mul_ps(a_re, bv);
            let prod2 = _mm_xor_ps(_mm_mul_ps(a_im, b_swap), sign_even);
            let prod = _mm_add_ps(prod1, prod2);

            _mm_storeu_ps(p_acc.add(off), _mm_add_ps(accv, prod));
        }

        let done = chunks * 2;
        if done < len {
            complex_mac_scalar(&mut acc[done..], &a[done..], &b[done..]);
        }
    }

    #[cfg(any(target_feature = "avx2", test))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn fft_butterfly_block_avx2(
        u: &mut [Complex],
        v: &mut [Complex],
        twiddles: &[Complex],
    ) {
        let len = u.len();
        let chunks = len / 4;
        let p_u = u.as_mut_ptr() as *mut f32;
        let p_v = v.as_mut_ptr() as *mut f32;
        let p_w = twiddles.as_ptr() as *const f32;

        for c in 0..chunks {
            let off = c * 8;
            let uv = _mm256_loadu_ps(p_u.add(off));
            let vv = _mm256_loadu_ps(p_v.add(off));
            let wv = _mm256_loadu_ps(p_w.add(off));

            let v_re = _mm256_moveldup_ps(vv);
            let v_im = _mm256_movehdup_ps(vv);
            let w_swap = _mm256_permute_ps(wv, 0xB1);

            let t = _mm256_addsub_ps(_mm256_mul_ps(v_re, wv), _mm256_mul_ps(v_im, w_swap));
            _mm256_storeu_ps(p_u.add(off), _mm256_add_ps(uv, t));
            _mm256_storeu_ps(p_v.add(off), _mm256_sub_ps(uv, t));
        }

        let done = chunks * 4;
        if done < len {
            fft_butterfly_block_sse2(&mut u[done..], &mut v[done..], &twiddles[done..]);
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn fft_butterfly_block_sse2(
        u: &mut [Complex],
        v: &mut [Complex],
        twiddles: &[Complex],
    ) {
        let len = u.len();
        let chunks = len / 2;
        let p_u = u.as_mut_ptr() as *mut f32;
        let p_v = v.as_mut_ptr() as *mut f32;
        let p_w = twiddles.as_ptr() as *const f32;
        let sign_even = _mm_setr_ps(-0.0, 0.0, -0.0, 0.0);

        for c in 0..chunks {
            let off = c * 4;
            let uv = _mm_loadu_ps(p_u.add(off));
            let vv = _mm_loadu_ps(p_v.add(off));
            let wv = _mm_loadu_ps(p_w.add(off));

            let v_re = _mm_shuffle_ps(vv, vv, 0xA0);
            let v_im = _mm_shuffle_ps(vv, vv, 0xF5);
            let w_swap = _mm_shuffle_ps(wv, wv, 0xB1);

            let prod1 = _mm_mul_ps(v_re, wv);
            let prod2 = _mm_xor_ps(_mm_mul_ps(v_im, w_swap), sign_even);
            let t = _mm_add_ps(prod1, prod2);

            _mm_storeu_ps(p_u.add(off), _mm_add_ps(uv, t));
            _mm_storeu_ps(p_v.add(off), _mm_sub_ps(uv, t));
        }

        let done = chunks * 2;
        if done < len {
            fft_butterfly_block_scalar(&mut u[done..], &mut v[done..], &twiddles[done..]);
        }
    }

    #[cfg(any(target_feature = "avx2", test))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scale_complex_avx2(buf: &mut [Complex], scale: f32) {
        let len = buf.len();
        let chunks = len / 4;
        let ptr = buf.as_mut_ptr() as *mut f32;
        let vs = _mm256_set1_ps(scale);

        for c in 0..chunks {
            let off = c * 8;
            let v = _mm256_loadu_ps(ptr.add(off));
            _mm256_storeu_ps(ptr.add(off), _mm256_mul_ps(v, vs));
        }

        let done = chunks * 4;
        if done < len {
            scale_complex_sse2(&mut buf[done..], scale);
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn scale_complex_sse2(buf: &mut [Complex], scale: f32) {
        let len = buf.len();
        let chunks = len / 2;
        let ptr = buf.as_mut_ptr() as *mut f32;
        let vs = _mm_set1_ps(scale);

        for c in 0..chunks {
            let off = c * 4;
            let v = _mm_loadu_ps(ptr.add(off));
            _mm_storeu_ps(ptr.add(off), _mm_mul_ps(v, vs));
        }

        let done = chunks * 2;
        if done < len {
            scale_complex_scalar(&mut buf[done..], scale);
        }
    }

    #[cfg(any(target_feature = "avx2", test))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn apply_window_f32_avx2(samples: &mut [f32], window: &[f32]) {
        let len = samples.len();
        let chunks = len / 8;
        let p_s = samples.as_mut_ptr();
        let p_w = window.as_ptr();

        for c in 0..chunks {
            let off = c * 8;
            let vs = _mm256_loadu_ps(p_s.add(off));
            let vw = _mm256_loadu_ps(p_w.add(off));
            _mm256_storeu_ps(p_s.add(off), _mm256_mul_ps(vs, vw));
        }

        let done = chunks * 8;
        if done < len {
            apply_window_f32_sse2(&mut samples[done..], &window[done..]);
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn apply_window_f32_sse2(samples: &mut [f32], window: &[f32]) {
        let len = samples.len();
        let chunks = len / 4;
        let p_s = samples.as_mut_ptr();
        let p_w = window.as_ptr();

        for c in 0..chunks {
            let off = c * 4;
            let vs = _mm_loadu_ps(p_s.add(off));
            let vw = _mm_loadu_ps(p_w.add(off));
            _mm_storeu_ps(p_s.add(off), _mm_mul_ps(vs, vw));
        }

        let done = chunks * 4;
        if done < len {
            apply_window_f32_scalar(&mut samples[done..], &window[done..]);
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn hsum_ps_sse2(v: __m128) -> f32 {
        let shuf = _mm_shuffle_ps(v, v, 0xEE); // [v2, v3, v2, v3]
        let sum1 = _mm_add_ps(v, shuf);
        let shuf2 = _mm_shuffle_ps(sum1, sum1, 0x55); // [v1+v3, ...]
        _mm_cvtss_f32(_mm_add_ss(sum1, shuf2))
    }

    #[cfg(any(target_feature = "avx2", test))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn ncc_dot_energy_step1_avx2(a: &[f32], b: &[f32]) -> (f32, f32) {
        let len = a.len();
        let chunks = len / 8;
        let p_a = a.as_ptr();
        let p_b = b.as_ptr();

        let mut acc_dot = _mm256_setzero_ps();
        let mut acc_en = _mm256_setzero_ps();

        for c in 0..chunks {
            let off = c * 8;
            let va = _mm256_loadu_ps(p_a.add(off));
            let vb = _mm256_loadu_ps(p_b.add(off));
            acc_dot = _mm256_add_ps(acc_dot, _mm256_mul_ps(va, vb));
            acc_en = _mm256_add_ps(acc_en, _mm256_mul_ps(vb, vb));
        }

        let dot128 = _mm_add_ps(
            _mm256_castps256_ps128(acc_dot),
            _mm256_extractf128_ps(acc_dot, 1),
        );
        let en128 = _mm_add_ps(
            _mm256_castps256_ps128(acc_en),
            _mm256_extractf128_ps(acc_en, 1),
        );
        let mut dot = hsum_ps_sse2(dot128);
        let mut en = hsum_ps_sse2(en128);

        for i in (chunks * 8)..len {
            let av = *p_a.add(i);
            let bv = *p_b.add(i);
            dot += av * bv;
            en += bv * bv;
        }
        (dot, en)
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn ncc_dot_energy_step1_sse2(a: &[f32], b: &[f32]) -> (f32, f32) {
        let len = a.len();
        let chunks = len / 4;
        let p_a = a.as_ptr();
        let p_b = b.as_ptr();

        let mut acc_dot = _mm_setzero_ps();
        let mut acc_en = _mm_setzero_ps();

        for c in 0..chunks {
            let off = c * 4;
            let va = _mm_loadu_ps(p_a.add(off));
            let vb = _mm_loadu_ps(p_b.add(off));
            acc_dot = _mm_add_ps(acc_dot, _mm_mul_ps(va, vb));
            acc_en = _mm_add_ps(acc_en, _mm_mul_ps(vb, vb));
        }

        let mut dot = hsum_ps_sse2(acc_dot);
        let mut en = hsum_ps_sse2(acc_en);

        for i in (chunks * 4)..len {
            let av = *p_a.add(i);
            let bv = *p_b.add(i);
            dot += av * bv;
            en += bv * bv;
        }
        (dot, en)
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn ncc_dot_energy_step2_sse2(a: &[f32], b: &[f32]) -> (f32, f32) {
        let len = a.len();
        let chunks = len / 8;
        let p_a = a.as_ptr();
        let p_b = b.as_ptr();

        let mut acc_dot = _mm_setzero_ps();
        let mut acc_en = _mm_setzero_ps();

        for c in 0..chunks {
            let off = c * 8;
            let a0 = _mm_loadu_ps(p_a.add(off));
            let a1 = _mm_loadu_ps(p_a.add(off + 4));
            let b0 = _mm_loadu_ps(p_b.add(off));
            let b1 = _mm_loadu_ps(p_b.add(off + 4));
            let va = _mm_shuffle_ps(a0, a1, 0x88); // [0, 2, 4, 6]
            let vb = _mm_shuffle_ps(b0, b1, 0x88);
            acc_dot = _mm_add_ps(acc_dot, _mm_mul_ps(va, vb));
            acc_en = _mm_add_ps(acc_en, _mm_mul_ps(vb, vb));
        }

        let mut dot = hsum_ps_sse2(acc_dot);
        let mut en = hsum_ps_sse2(acc_en);

        let mut i = chunks * 8;
        while i < len {
            let av = *p_a.add(i);
            let bv = *p_b.add(i);
            dot += av * bv;
            en += bv * bv;
            i += 2;
        }
        (dot, en)
    }

    #[cfg(any(target_feature = "avx2", test))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn overlap_add_mono_avx2(
        input: &[f32],
        out: &mut [f32],
        weights: &mut [f32],
        hann: &[f32],
    ) {
        let len = input.len();
        let chunks = len / 8;
        let p_in = input.as_ptr();
        let p_out = out.as_mut_ptr();
        let p_w = weights.as_mut_ptr();
        let p_h = hann.as_ptr();

        for c in 0..chunks {
            let off = c * 8;
            let vi = _mm256_loadu_ps(p_in.add(off));
            let vh = _mm256_loadu_ps(p_h.add(off));
            let vo = _mm256_loadu_ps(p_out.add(off));
            let vw = _mm256_loadu_ps(p_w.add(off));

            _mm256_storeu_ps(p_out.add(off), _mm256_add_ps(vo, _mm256_mul_ps(vi, vh)));
            _mm256_storeu_ps(p_w.add(off), _mm256_add_ps(vw, vh));
        }

        let done = chunks * 8;
        if done < len {
            overlap_add_mono_sse2(
                &input[done..],
                &mut out[done..],
                &mut weights[done..],
                &hann[done..],
            );
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn overlap_add_mono_sse2(
        input: &[f32],
        out: &mut [f32],
        weights: &mut [f32],
        hann: &[f32],
    ) {
        let len = input.len();
        let chunks = len / 4;
        let p_in = input.as_ptr();
        let p_out = out.as_mut_ptr();
        let p_w = weights.as_mut_ptr();
        let p_h = hann.as_ptr();

        for c in 0..chunks {
            let off = c * 4;
            let vi = _mm_loadu_ps(p_in.add(off));
            let vh = _mm_loadu_ps(p_h.add(off));
            let vo = _mm_loadu_ps(p_out.add(off));
            let vw = _mm_loadu_ps(p_w.add(off));

            _mm_storeu_ps(p_out.add(off), _mm_add_ps(vo, _mm_mul_ps(vi, vh)));
            _mm_storeu_ps(p_w.add(off), _mm_add_ps(vw, vh));
        }

        let done = chunks * 4;
        if done < len {
            overlap_add_mono_scalar(
                &input[done..],
                &mut out[done..],
                &mut weights[done..],
                &hann[done..],
            );
        }
    }

    #[cfg(any(target_feature = "avx2", test))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn overlap_add_stereo_avx2(
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        weights: &mut [f32],
        hann: &[f32],
    ) {
        let len = in_l.len();
        let chunks = len / 8;
        let p_il = in_l.as_ptr();
        let p_ir = in_r.as_ptr();
        let p_ol = out_l.as_mut_ptr();
        let p_or = out_r.as_mut_ptr();
        let p_w = weights.as_mut_ptr();
        let p_h = hann.as_ptr();

        for c in 0..chunks {
            let off = c * 8;
            let vh = _mm256_loadu_ps(p_h.add(off));
            let vil = _mm256_loadu_ps(p_il.add(off));
            let vir = _mm256_loadu_ps(p_ir.add(off));
            let vol = _mm256_loadu_ps(p_ol.add(off));
            let vor = _mm256_loadu_ps(p_or.add(off));
            let vw = _mm256_loadu_ps(p_w.add(off));

            _mm256_storeu_ps(p_ol.add(off), _mm256_add_ps(vol, _mm256_mul_ps(vil, vh)));
            _mm256_storeu_ps(p_or.add(off), _mm256_add_ps(vor, _mm256_mul_ps(vir, vh)));
            _mm256_storeu_ps(p_w.add(off), _mm256_add_ps(vw, vh));
        }

        let done = chunks * 8;
        if done < len {
            overlap_add_stereo_sse2(
                &in_l[done..],
                &in_r[done..],
                &mut out_l[done..],
                &mut out_r[done..],
                &mut weights[done..],
                &hann[done..],
            );
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn overlap_add_stereo_sse2(
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        weights: &mut [f32],
        hann: &[f32],
    ) {
        let len = in_l.len();
        let chunks = len / 4;
        let p_il = in_l.as_ptr();
        let p_ir = in_r.as_ptr();
        let p_ol = out_l.as_mut_ptr();
        let p_or = out_r.as_mut_ptr();
        let p_w = weights.as_mut_ptr();
        let p_h = hann.as_ptr();

        for c in 0..chunks {
            let off = c * 4;
            let vh = _mm_loadu_ps(p_h.add(off));
            let vil = _mm_loadu_ps(p_il.add(off));
            let vir = _mm_loadu_ps(p_ir.add(off));
            let vol = _mm_loadu_ps(p_ol.add(off));
            let vor = _mm_loadu_ps(p_or.add(off));
            let vw = _mm_loadu_ps(p_w.add(off));

            _mm_storeu_ps(p_ol.add(off), _mm_add_ps(vol, _mm_mul_ps(vil, vh)));
            _mm_storeu_ps(p_or.add(off), _mm_add_ps(vor, _mm_mul_ps(vir, vh)));
            _mm_storeu_ps(p_w.add(off), _mm_add_ps(vw, vh));
        }

        let done = chunks * 4;
        if done < len {
            overlap_add_stereo_scalar(
                &in_l[done..],
                &in_r[done..],
                &mut out_l[done..],
                &mut out_r[done..],
                &mut weights[done..],
                &hann[done..],
            );
        }
    }

    #[cfg(any(target_feature = "avx2", test))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn stereo_i16_minmax_avx2(frames: &[[i16; 2]]) -> (i32, i32) {
        let total_i16 = frames.len() * 2;
        let ptr = frames.as_ptr() as *const i16;
        let chunks = total_i16 / 16;

        let mut vmin = _mm256_setzero_si256();
        let mut vmax = _mm256_setzero_si256();

        for c in 0..chunks {
            let v = _mm256_loadu_si256(ptr.add(c * 16) as *const __m256i);
            vmin = _mm256_min_epi16(vmin, v);
            vmax = _mm256_max_epi16(vmax, v);
        }

        let mut min_lanes = [0i16; 16];
        let mut max_lanes = [0i16; 16];
        _mm256_storeu_si256(min_lanes.as_mut_ptr() as *mut __m256i, vmin);
        _mm256_storeu_si256(max_lanes.as_mut_ptr() as *mut __m256i, vmax);

        let mut lo = 0i32;
        let mut hi = 0i32;
        for i in 0..16 {
            lo = lo.min(min_lanes[i] as i32);
            hi = hi.max(max_lanes[i] as i32);
        }
        for i in (chunks * 16)..total_i16 {
            let s = *ptr.add(i) as i32;
            lo = lo.min(s);
            hi = hi.max(s);
        }
        (lo, hi)
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn stereo_i16_minmax_sse2(frames: &[[i16; 2]]) -> (i32, i32) {
        let total_i16 = frames.len() * 2;
        let ptr = frames.as_ptr() as *const i16;
        let chunks = total_i16 / 8;

        let mut vmin = _mm_setzero_si128();
        let mut vmax = _mm_setzero_si128();

        for c in 0..chunks {
            let v = _mm_loadu_si128(ptr.add(c * 8) as *const __m128i);
            vmin = _mm_min_epi16(vmin, v);
            vmax = _mm_max_epi16(vmax, v);
        }

        let mut min_lanes = [0i16; 8];
        let mut max_lanes = [0i16; 8];
        _mm_storeu_si128(min_lanes.as_mut_ptr() as *mut __m128i, vmin);
        _mm_storeu_si128(max_lanes.as_mut_ptr() as *mut __m128i, vmax);

        let mut lo = 0i32;
        let mut hi = 0i32;
        for i in 0..8 {
            lo = lo.min(min_lanes[i] as i32);
            hi = hi.max(max_lanes[i] as i32);
        }
        for i in (chunks * 8)..total_i16 {
            let s = *ptr.add(i) as i32;
            lo = lo.min(s);
            hi = hi.max(s);
        }
        (lo, hi)
    }
}

// ---------------------------------------------------------------------------
// Parity & Microbenchmark Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    extern crate std;
    use alloc::vec;
    use alloc::vec::Vec;
    use std::time::Instant;

    use super::*;

    fn gen_f32(len: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            out.push(u * 2.0 - 1.0);
        }
        out
    }

    fn gen_complex(len: usize, seed: u64) -> Vec<Complex> {
        let raw = gen_f32(len * 2, seed);
        (0..len)
            .map(|i| Complex::new(raw[i * 2], raw[i * 2 + 1]))
            .collect()
    }

    #[test]
    fn simd_complex_mac_and_butterfly_match_scalar() {
        for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 256, 512, 1025] {
            let a = gen_complex(len, 11 + len as u64);
            let b = gen_complex(len, 29 + len as u64);
            let init = gen_complex(len, 47 + len as u64);

            let mut acc_simd = init.clone();
            let mut acc_scalar = init.clone();
            complex_mac(&mut acc_simd, &a, &b);
            complex_mac_scalar(&mut acc_scalar, &a, &b);
            for i in 0..len {
                assert!(
                    (acc_simd[i].re - acc_scalar[i].re).abs() < 1e-6
                        && (acc_simd[i].im - acc_scalar[i].im).abs() < 1e-6,
                    "complex_mac mismatch at len={} i={}",
                    len,
                    i
                );
            }

            let mut u_simd = a.clone();
            let mut v_simd = b.clone();
            let mut u_scalar = a.clone();
            let mut v_scalar = b.clone();
            let tw = gen_complex(len, 73 + len as u64);

            fft_butterfly_block(&mut u_simd, &mut v_simd, &tw);
            fft_butterfly_block_scalar(&mut u_scalar, &mut v_scalar, &tw);
            for i in 0..len {
                assert!(
                    (u_simd[i].re - u_scalar[i].re).abs() < 1e-6
                        && (u_simd[i].im - u_scalar[i].im).abs() < 1e-6
                        && (v_simd[i].re - v_scalar[i].re).abs() < 1e-6
                        && (v_simd[i].im - v_scalar[i].im).abs() < 1e-6,
                    "fft_butterfly mismatch at len={} i={}",
                    len,
                    i
                );
            }

            let mut sc_simd = a.clone();
            let mut sc_scalar = a.clone();
            scale_complex(&mut sc_simd, 0.001953125);
            scale_complex_scalar(&mut sc_scalar, 0.001953125);
            assert_eq!(sc_simd, sc_scalar);
        }
    }

    #[test]
    fn simd_window_ncc_overlap_add_and_peaks_match_scalar() {
        for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 257, 1024] {
            let a = gen_f32(len, 101 + len as u64);
            let b = gen_f32(len, 211 + len as u64);
            let h = gen_f32(len, 307 + len as u64);

            // apply_window_f32
            let mut s_simd = a.clone();
            let mut s_scalar = a.clone();
            apply_window_f32(&mut s_simd, &h);
            apply_window_f32_scalar(&mut s_scalar, &h);
            assert_eq!(s_simd, s_scalar);

            // ncc_dot_energy (step 1 & step 2)
            for &step in &[1usize, 2] {
                let (d_simd, e_simd) = ncc_dot_energy(&a, &b, step);
                let (d_sc, e_sc) = ncc_dot_energy_scalar(&a, &b, step);
                let d_tol = 1e-5 * d_sc.abs().max(1.0);
                let e_tol = 1e-5 * e_sc.abs().max(1.0);
                assert!(
                    (d_simd - d_sc).abs() <= d_tol && (e_simd - e_sc).abs() <= e_tol,
                    "ncc mismatch len={} step={}: simd=({},{}) scalar=({},{})",
                    len,
                    step,
                    d_simd,
                    e_simd,
                    d_sc,
                    e_sc
                );
            }

            // overlap_add_mono_slice
            let mut out_simd = vec![0.25f32; len];
            let mut w_simd = vec![0.5f32; len];
            let mut out_sc = out_simd.clone();
            let mut w_sc = w_simd.clone();
            overlap_add_mono_slice(&a, &mut out_simd, &mut w_simd, &h);
            overlap_add_mono_scalar(&a, &mut out_sc, &mut w_sc, &h);
            for i in 0..len {
                assert!((out_simd[i] - out_sc[i]).abs() < 1e-6);
                assert!((w_simd[i] - w_sc[i]).abs() < 1e-6);
            }

            // overlap_add_stereo_slice
            let mut ol_simd = vec![0.1f32; len];
            let mut or_simd = vec![-0.2f32; len];
            let mut ws_simd = vec![0.3f32; len];
            let mut ol_sc = ol_simd.clone();
            let mut or_sc = or_simd.clone();
            let mut ws_sc = ws_simd.clone();
            overlap_add_stereo_slice(&a, &b, &mut ol_simd, &mut or_simd, &mut ws_simd, &h);
            overlap_add_stereo_scalar(&a, &b, &mut ol_sc, &mut or_sc, &mut ws_sc, &h);
            for i in 0..len {
                assert!((ol_simd[i] - ol_sc[i]).abs() < 1e-6);
                assert!((or_simd[i] - or_sc[i]).abs() < 1e-6);
                assert!((ws_simd[i] - ws_sc[i]).abs() < 1e-6);
            }

            // stereo_i16_minmax (bit-exact)
            let frames: Vec<[i16; 2]> = (0..len)
                .map(|i| {
                    let l = (a[i] * 32767.0) as i16;
                    let r = (b[i] * 32767.0) as i16;
                    [l, r]
                })
                .collect();
            assert_eq!(
                stereo_i16_minmax(&frames),
                stereo_i16_minmax_scalar(&frames),
                "stereo_i16_minmax mismatch at len={}",
                len
            );
        }

        // Edge case: i16::MIN and i16::MAX
        let edge = vec![[i16::MIN, 0], [0, i16::MAX], [-1, 1]];
        assert_eq!(stereo_i16_minmax(&edge), (i16::MIN as i32, i16::MAX as i32));
    }

    #[test]
    fn microbench_moan_dsp_simd_vs_scalar() {
        use core::hint::black_box;

        // 1. Complex MAC: 512 bins x 500 partitions (Cathedral reverb block)
        let n_bins = 512usize;
        let parts = 500usize;
        let a = gen_complex(n_bins, 1);
        let b = gen_complex(n_bins, 2);
        let mut acc_simd = vec![Complex::zero(); n_bins];
        let mut acc_sc = vec![Complex::zero(); n_bins];

        let t0 = Instant::now();
        for _ in 0..parts {
            complex_mac(black_box(&mut acc_simd), black_box(&a), black_box(&b));
        }
        let dt_cmac_simd = t0.elapsed();

        let t1 = Instant::now();
        for _ in 0..parts {
            complex_mac_scalar(black_box(&mut acc_sc), black_box(&a), black_box(&b));
        }
        let dt_cmac_sc = t1.elapsed();
        assert!((acc_simd[0].re - acc_sc[0].re).abs() < 1e-2);

        // 2. Waveform peak reduction: 262,144 stereo frames (~6s @ 44.1kHz)
        let pcm: Vec<[i16; 2]> = (0..262_144usize)
            .map(|i| [((i * 37) as i16), ((i * 53) as i16).wrapping_neg()])
            .collect();
        let t2 = Instant::now();
        let mut p_simd = (0, 0);
        for _ in 0..16 {
            p_simd = black_box(stereo_i16_minmax(black_box(&pcm)));
        }
        let dt_peak_simd = t2.elapsed();

        let t3 = Instant::now();
        let mut p_sc = (0, 0);
        for _ in 0..16 {
            p_sc = black_box(stereo_i16_minmax_scalar(black_box(&pcm)));
        }
        let dt_peak_sc = t3.elapsed();
        assert_eq!(p_simd, p_sc);

        // 3. WSOLA NCC step=2 (512 samples x 2000 candidates)
        let x = gen_f32(512, 3);
        let y = gen_f32(512, 4);
        let t4 = Instant::now();
        let mut ncc_s = 0.0f32;
        for _ in 0..2000 {
            let (d, e) = ncc_dot_energy(black_box(&x), black_box(&y), 2);
            ncc_s += d + e;
        }
        let dt_ncc_simd = t4.elapsed();

        let t5 = Instant::now();
        let mut ncc_c = 0.0f32;
        for _ in 0..2000 {
            let (d, e) = ncc_dot_energy_scalar(black_box(&x), black_box(&y), 2);
            ncc_c += d + e;
        }
        let dt_ncc_sc = t5.elapsed();
        assert!((ncc_s - ncc_c).abs() < 1.0);

        std::eprintln!(
            "[moan dsp microbench] cmac 500x512: simd={:?} scalar={:?} | peaks 16x262k: simd={:?} scalar={:?} | ncc2 2000x512: simd={:?} scalar={:?}",
            dt_cmac_simd, dt_cmac_sc, dt_peak_simd, dt_peak_sc, dt_ncc_simd, dt_ncc_sc
        );
    }
}
