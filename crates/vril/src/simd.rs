//! Zero-dependency cross-platform SIMD math kernels for VRIL's neural and DSP hot paths.
//!
//! Dispatch strategy:
//! - `aarch64`: NEON (`vld1q_f32` / `vfmaq_f32` / `vaddvq_f32`), 2×4 unrolled accumulators
//!   with 4-wide and scalar tails.
//! - `x86_64` (standard OSes with `std`): runtime feature detection via
//!   `std::arch::is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`
//!   dispatching to an 8-wide `_mm256_fmadd_ps` kernel, falling back cleanly to 4-wide
//!   unrolled SSE2/scalar.
//! - `x86_64` bare-metal / SexOS (`target_os = "none"` / `target_os = "hermit"`), `wasm32`,
//!   and other targets: 4-wide unrolled scalar accumulators that auto-vectorize cleanly to
//!   SSE2 / WASM SIMD with zero illegal-instruction risk.

/// Returns the name of the SIMD backend active at runtime on the current CPU/target.
pub fn active_simd_backend() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "aarch64-neon"
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_os = "hermit"),
        not(target_os = "none")
    ))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            "x86_64-avx2-fma"
        } else {
            "x86_64-sse2"
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "hermit", target_os = "none")
    ))]
    {
        "x86_64-sse2"
    }
    #[cfg(target_arch = "wasm32")]
    {
        "wasm32"
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )))]
    {
        "scalar"
    }
}

/// Computes the inner (dot) product `sum(a[i] * b[i])` over `0..a.len().min(b.len())`.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if len < 4 {
            return dot_f32_scalar_short(a, b, len);
        }
        // SAFETY: NEON is mandatory on aarch64 and all loads are bounds-checked by `len`.
        unsafe { dot_f32_neon(a.as_ptr(), b.as_ptr(), len) }
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(target_os = "hermit"),
        not(target_os = "none")
    ))]
    {
        if len >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 + FMA verified at runtime; pointers are valid for `len` floats.
            return unsafe { dot_f32_avx2_fma(a.as_ptr(), b.as_ptr(), len) };
        }
        dot_f32_scalar(&a[..len], &b[..len])
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            not(target_os = "hermit"),
            not(target_os = "none")
        )
    )))]
    {
        dot_f32_scalar(&a[..len], &b[..len])
    }
}

/// Computes `dst[i] += src[i] * gain` in-place over `0..dst.len().min(src.len())`.
#[inline]
pub fn mul_acc_f32(dst: &mut [f32], src: &[f32], gain: f32) {
    let len = dst.len().min(src.len());
    if len == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if len < 4 {
            mul_acc_f32_scalar_short(dst, src, gain, len);
            return;
        }
        // SAFETY: NEON is mandatory on aarch64 and all accesses are bounded by `len`.
        unsafe { mul_acc_f32_neon(dst.as_mut_ptr(), src.as_ptr(), gain, len) }
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(target_os = "hermit"),
        not(target_os = "none")
    ))]
    {
        if len >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 + FMA verified at runtime; pointers are valid for `len` floats.
            unsafe { mul_acc_f32_avx2_fma(dst.as_mut_ptr(), src.as_ptr(), gain, len) };
            return;
        }
        mul_acc_f32_scalar(&mut dst[..len], &src[..len], gain)
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            not(target_os = "hermit"),
            not(target_os = "none")
        )
    )))]
    {
        mul_acc_f32_scalar(&mut dst[..len], &src[..len], gain)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_f32_scalar_short(a: &[f32], b: &[f32], len: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..len {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn mul_acc_f32_scalar_short(dst: &mut [f32], src: &[f32], gain: f32, len: usize) {
    for i in 0..len {
        dst[i] += src[i] * gain;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;

    while i + 8 <= len {
        let va0 = vld1q_f32(a.add(i));
        let vb0 = vld1q_f32(b.add(i));
        let va1 = vld1q_f32(a.add(i + 4));
        let vb1 = vld1q_f32(b.add(i + 4));
        acc0 = vfmaq_f32(acc0, va0, vb0);
        acc1 = vfmaq_f32(acc1, va1, vb1);
        i += 8;
    }

    if i + 4 <= len {
        let va0 = vld1q_f32(a.add(i));
        let vb0 = vld1q_f32(b.add(i));
        acc0 = vfmaq_f32(acc0, va0, vb0);
        i += 4;
    }

    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < len {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mul_acc_f32_neon(dst: *mut f32, src: *const f32, gain: f32, len: usize) {
    use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};

    let vg = vdupq_n_f32(gain);
    let mut i = 0usize;

    while i + 8 <= len {
        let vd0 = vld1q_f32(dst.add(i));
        let vs0 = vld1q_f32(src.add(i));
        let vd1 = vld1q_f32(dst.add(i + 4));
        let vs1 = vld1q_f32(src.add(i + 4));
        vst1q_f32(dst.add(i), vfmaq_f32(vd0, vs0, vg));
        vst1q_f32(dst.add(i + 4), vfmaq_f32(vd1, vs1, vg));
        i += 8;
    }

    if i + 4 <= len {
        let vd0 = vld1q_f32(dst.add(i));
        let vs0 = vld1q_f32(src.add(i));
        vst1q_f32(dst.add(i), vfmaq_f32(vd0, vs0, vg));
        i += 4;
    }

    while i < len {
        *dst.add(i) += *src.add(i) * gain;
        i += 1;
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_os = "hermit"),
    not(target_os = "none")
))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_setzero_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps,
        _mm_shuffle_ps,
    };

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= len {
        let va0 = _mm256_loadu_ps(a.add(i));
        let vb0 = _mm256_loadu_ps(b.add(i));
        let va1 = _mm256_loadu_ps(a.add(i + 8));
        let vb1 = _mm256_loadu_ps(b.add(i + 8));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }

    if i + 8 <= len {
        let va0 = _mm256_loadu_ps(a.add(i));
        let vb0 = _mm256_loadu_ps(b.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        i += 8;
    }

    let combined = _mm256_add_ps(acc0, acc1);
    let lo = _mm256_castps256_ps128(combined);
    let hi = _mm256_extractf128_ps(combined, 1);
    let sum4 = _mm_add_ps(lo, hi);
    let sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
    let sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 1));
    let mut sum = _mm_cvtss_f32(sum1);

    while i < len {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_os = "hermit"),
    not(target_os = "none")
))]
#[target_feature(enable = "avx2,fma")]
unsafe fn mul_acc_f32_avx2_fma(dst: *mut f32, src: *const f32, gain: f32, len: usize) {
    use core::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};

    let vg = _mm256_set1_ps(gain);
    let mut i = 0usize;

    while i + 16 <= len {
        let vd0 = _mm256_loadu_ps(dst.add(i));
        let vs0 = _mm256_loadu_ps(src.add(i));
        let vd1 = _mm256_loadu_ps(dst.add(i + 8));
        let vs1 = _mm256_loadu_ps(src.add(i + 8));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(vs0, vg, vd0));
        _mm256_storeu_ps(dst.add(i + 8), _mm256_fmadd_ps(vs1, vg, vd1));
        i += 16;
    }

    if i + 8 <= len {
        let vd0 = _mm256_loadu_ps(dst.add(i));
        let vs0 = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(vs0, vg, vd0));
        i += 8;
    }

    while i < len {
        *dst.add(i) += *src.add(i) * gain;
        i += 1;
    }
}

/// 4-wide unrolled scalar dot product (auto-vectorizes cleanly to SSE2 / WASM SIMD).
#[allow(dead_code)]
#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut i = 0usize;

    while i + 4 <= len {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
        i += 4;
    }

    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// 4-wide unrolled scalar multiply-accumulate (auto-vectorizes cleanly to SSE2 / WASM SIMD).
#[allow(dead_code)]
#[inline]
fn mul_acc_f32_scalar(dst: &mut [f32], src: &[f32], gain: f32) {
    let len = dst.len().min(src.len());
    let mut i = 0usize;

    while i + 4 <= len {
        dst[i] += src[i] * gain;
        dst[i + 1] += src[i + 1] * gain;
        dst[i + 2] += src[i + 2] * gain;
        dst[i + 3] += src[i + 3] * gain;
        i += 4;
    }

    while i < len {
        dst[i] += src[i] * gain;
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_LENS: &[usize] = &[0, 1, 3, 7, 8, 15, 16, 33, 128, 257];

    fn ref_dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn ref_mul_acc(dst: &mut [f32], src: &[f32], gain: f32) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s * gain;
        }
    }

    #[test]
    fn dot_f32_matches_scalar_reference() {
        for &len in TEST_LENS {
            let a: Vec<f32> = (0..len)
                .map(|i| ((i as f32 * 0.37).sin()) * 0.85)
                .collect();
            let b: Vec<f32> = (0..len)
                .map(|i| ((i as f32 * 0.19 + 0.5).cos()) * 0.75)
                .collect();

            let expected = ref_dot(&a, &b);
            let actual = dot_f32(&a, &b);
            let scalar = dot_f32_scalar(&a, &b);

            assert!(
                (actual - expected).abs() < 1e-5,
                "dot_f32 mismatch at len={}: actual={} expected={}",
                len,
                actual,
                expected
            );
            assert!(
                (scalar - expected).abs() < 1e-5,
                "dot_f32_scalar mismatch at len={}: scalar={} expected={}",
                len,
                scalar,
                expected
            );
        }
    }

    #[test]
    fn mul_acc_f32_matches_scalar_reference() {
        let gain = -0.625f32;
        for &len in TEST_LENS {
            let init: Vec<f32> = (0..len)
                .map(|i| ((i as f32 * 0.23).cos()) * 0.5)
                .collect();
            let src: Vec<f32> = (0..len)
                .map(|i| ((i as f32 * 0.41).sin()) * 0.9)
                .collect();

            let mut expected = init.clone();
            let mut actual = init.clone();
            let mut scalar = init;

            ref_mul_acc(&mut expected, &src, gain);
            mul_acc_f32(&mut actual, &src, gain);
            mul_acc_f32_scalar(&mut scalar, &src, gain);

            for i in 0..len {
                assert!(
                    (actual[i] - expected[i]).abs() < 1e-5,
                    "mul_acc_f32 mismatch at len={} idx={}: actual={} expected={}",
                    len,
                    i,
                    actual[i],
                    expected[i]
                );
                assert!(
                    (scalar[i] - expected[i]).abs() < 1e-5,
                    "mul_acc_f32_scalar mismatch at len={} idx={}: scalar={} expected={}",
                    len,
                    i,
                    scalar[i],
                    expected[i]
                );
            }
        }
    }

    #[test]
    fn active_backend_is_known() {
        let backend = active_simd_backend();
        assert!(
            matches!(
                backend,
                "aarch64-neon" | "x86_64-avx2-fma" | "x86_64-sse2" | "wasm32" | "scalar"
            ),
            "Unexpected SIMD backend: {}",
            backend
        );
    }
}
