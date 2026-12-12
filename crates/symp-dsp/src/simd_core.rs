//! Project SYMP — Portable SIMD (`SoA` Voice & Modal Vectorization) & Silence-Gating Core.
//!
//! Zero external dependencies, zero heap allocations, `#![no_std]`-friendly core types:
//! - [`F32x4`] / [`F32x8`]: Safe, aligned SIMD vectors with explicit hardware intrinsics:
//!   - `x86_64 + avx2`: `_mm256_*` for `F32x8`, `_mm_*` SSE2 for `F32x4`
//!   - `x86_64` (baseline SSE2): `_mm_*` for `F32x4`, dual SSE2 for `F32x8`
//!   - `aarch64` (Apple Silicon / ARM64 NEON): `v*q_f32` for `F32x4`, dual NEON for `F32x8`
//!   - Portable scalar fallback on all other targets (SexOS, WASM, RISC-V, etc.)
//! - [`SimdCytomicSvf4`] & [`SimdCytomicSvf8`]: 4-wide and 8-wide SoA zero-delay-feedback
//!   Cytomic/Simper state-variable filters (`process_lp`, `process_bp`, `process_hp`).
//! - [`SimdModalBank64`]: 64 damped 2nd-order modal resonators packed into 8 × `F32x8` SoA lanes
//!   (32-byte aligned) — processes all 64 modes in 8 SIMD steps instead of 64 scalar iterations.
//! - [`SimdPolyBlep4`]: 4 parallel band-limited PolyBLEP saw/pulse oscillators.
//! - [`VoiceSleepGate`]: Zero-CPU silence-gating detector (`-110 dBFS` default + configurable hold).
//! - [`AdaptiveOversampler2x`]: Polyphase halfband 2× oversampler that bypasses when `drive == 0.0`.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};
use core::fmt;
use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// Returns the active SIMD backend identifier compiled for the current target.
#[inline]
pub const fn simd_backend_name() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        "x86_64-avx2"
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        "x86_64-sse2"
    }
    #[cfg(target_arch = "aarch64")]
    {
        "aarch64-neon"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "portable-scalar"
    }
}

// ============================================================================
// F32x4 — 4-wide 16-byte aligned portable SIMD vector
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod f32x4_impl {
    use core::arch::x86_64::*;

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub struct F32x4(pub(crate) __m128);

    impl F32x4 {
        #[inline(always)]
        pub fn splat(v: f32) -> Self {
            unsafe { Self(_mm_set1_ps(v)) }
        }

        #[inline(always)]
        pub fn zero() -> Self {
            unsafe { Self(_mm_setzero_ps()) }
        }

        #[inline(always)]
        pub fn from_array(arr: [f32; 4]) -> Self {
            unsafe { Self(_mm_loadu_ps(arr.as_ptr())) }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0_f32; 4];
            unsafe { _mm_storeu_ps(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline(always)]
        pub fn add(self, rhs: Self) -> Self {
            unsafe { Self(_mm_add_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            unsafe { Self(_mm_sub_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            unsafe { Self(_mm_mul_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn div(self, rhs: Self) -> Self {
            unsafe { Self(_mm_div_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn neg_val(self) -> Self {
            unsafe { Self(_mm_xor_ps(self.0, _mm_set1_ps(-0.0))) }
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            unsafe { Self(_mm_andnot_ps(_mm_set1_ps(-0.0), self.0)) }
        }

        #[inline(always)]
        pub fn min(self, rhs: Self) -> Self {
            unsafe { Self(_mm_min_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn max(self, rhs: Self) -> Self {
            unsafe { Self(_mm_max_ps(self.0, rhs.0)) }
        }

        /// Computes `self * b + c`.
        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            #[cfg(target_feature = "fma")]
            unsafe {
                Self(_mm_fmadd_ps(self.0, b.0, c.0))
            }
            #[cfg(not(target_feature = "fma"))]
            unsafe {
                Self(_mm_add_ps(_mm_mul_ps(self.0, b.0), c.0))
            }
        }

        /// Computes `c - self * b`.
        #[inline(always)]
        pub fn neg_mul_add(self, b: Self, c: Self) -> Self {
            #[cfg(target_feature = "fma")]
            unsafe {
                Self(_mm_fnmadd_ps(self.0, b.0, c.0))
            }
            #[cfg(not(target_feature = "fma"))]
            unsafe {
                Self(_mm_sub_ps(c.0, _mm_mul_ps(self.0, b.0)))
            }
        }

        #[inline(always)]
        pub fn horizontal_sum(self) -> f32 {
            unsafe {
                let shuf = _mm_shuffle_ps(self.0, self.0, 0b01_00_11_10);
                let sums = _mm_add_ps(self.0, shuf);
                let shuf2 = _mm_shuffle_ps(sums, sums, 0b00_00_00_01);
                _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
            }
        }

        #[inline(always)]
        pub fn select_lt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            unsafe {
                let mask = _mm_cmplt_ps(a.0, b.0);
                Self(_mm_or_ps(
                    _mm_and_ps(mask, if_true.0),
                    _mm_andnot_ps(mask, if_false.0),
                ))
            }
        }

        #[inline(always)]
        pub fn select_gt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            unsafe {
                let mask = _mm_cmpgt_ps(a.0, b.0);
                Self(_mm_or_ps(
                    _mm_and_ps(mask, if_true.0),
                    _mm_andnot_ps(mask, if_false.0),
                ))
            }
        }

        #[inline(always)]
        pub fn select_ge(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            unsafe {
                let mask = _mm_cmpge_ps(a.0, b.0);
                Self(_mm_or_ps(
                    _mm_and_ps(mask, if_true.0),
                    _mm_andnot_ps(mask, if_false.0),
                ))
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod f32x4_impl {
    use core::arch::aarch64::*;

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub struct F32x4(pub(crate) float32x4_t);

    impl F32x4 {
        #[inline(always)]
        pub fn splat(v: f32) -> Self {
            unsafe { Self(vdupq_n_f32(v)) }
        }

        #[inline(always)]
        pub fn zero() -> Self {
            unsafe { Self(vdupq_n_f32(0.0)) }
        }

        #[inline(always)]
        pub fn from_array(arr: [f32; 4]) -> Self {
            unsafe { Self(vld1q_f32(arr.as_ptr())) }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0_f32; 4];
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline(always)]
        pub fn add(self, rhs: Self) -> Self {
            unsafe { Self(vaddq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            unsafe { Self(vsubq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            unsafe { Self(vmulq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn div(self, rhs: Self) -> Self {
            unsafe { Self(vdivq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn neg_val(self) -> Self {
            unsafe { Self(vnegq_f32(self.0)) }
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            unsafe { Self(vabsq_f32(self.0)) }
        }

        #[inline(always)]
        pub fn min(self, rhs: Self) -> Self {
            unsafe { Self(vminq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn max(self, rhs: Self) -> Self {
            unsafe { Self(vmaxq_f32(self.0, rhs.0)) }
        }

        /// Computes `self * b + c` using hardware NEON FMA (`vfmaq_f32`).
        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            unsafe { Self(vfmaq_f32(c.0, self.0, b.0)) }
        }

        /// Computes `c - self * b` using hardware NEON FMS (`vfmsq_f32`).
        #[inline(always)]
        pub fn neg_mul_add(self, b: Self, c: Self) -> Self {
            unsafe { Self(vfmsq_f32(c.0, self.0, b.0)) }
        }

        #[inline(always)]
        pub fn horizontal_sum(self) -> f32 {
            unsafe { vaddvq_f32(self.0) }
        }

        #[inline(always)]
        pub fn select_lt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            unsafe {
                let mask = vcltq_f32(a.0, b.0);
                Self(vbslq_f32(mask, if_true.0, if_false.0))
            }
        }

        #[inline(always)]
        pub fn select_gt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            unsafe {
                let mask = vcgtq_f32(a.0, b.0);
                Self(vbslq_f32(mask, if_true.0, if_false.0))
            }
        }

        #[inline(always)]
        pub fn select_ge(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            unsafe {
                let mask = vcgeq_f32(a.0, b.0);
                Self(vbslq_f32(mask, if_true.0, if_false.0))
            }
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod f32x4_impl {
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub struct F32x4(pub(crate) [f32; 4]);

    impl F32x4 {
        #[inline(always)]
        pub const fn splat(v: f32) -> Self {
            Self([v; 4])
        }

        #[inline(always)]
        pub const fn zero() -> Self {
            Self([0.0; 4])
        }

        #[inline(always)]
        pub const fn from_array(arr: [f32; 4]) -> Self {
            Self(arr)
        }

        #[inline(always)]
        pub const fn to_array(self) -> [f32; 4] {
            self.0
        }

        #[inline(always)]
        pub fn add(self, rhs: Self) -> Self {
            Self([
                self.0[0] + rhs.0[0],
                self.0[1] + rhs.0[1],
                self.0[2] + rhs.0[2],
                self.0[3] + rhs.0[3],
            ])
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            Self([
                self.0[0] - rhs.0[0],
                self.0[1] - rhs.0[1],
                self.0[2] - rhs.0[2],
                self.0[3] - rhs.0[3],
            ])
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            Self([
                self.0[0] * rhs.0[0],
                self.0[1] * rhs.0[1],
                self.0[2] * rhs.0[2],
                self.0[3] * rhs.0[3],
            ])
        }

        #[inline(always)]
        pub fn div(self, rhs: Self) -> Self {
            Self([
                self.0[0] / rhs.0[0],
                self.0[1] / rhs.0[1],
                self.0[2] / rhs.0[2],
                self.0[3] / rhs.0[3],
            ])
        }

        #[inline(always)]
        pub fn neg_val(self) -> Self {
            Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            Self([
                self.0[0].abs(),
                self.0[1].abs(),
                self.0[2].abs(),
                self.0[3].abs(),
            ])
        }

        #[inline(always)]
        pub fn min(self, rhs: Self) -> Self {
            Self([
                self.0[0].min(rhs.0[0]),
                self.0[1].min(rhs.0[1]),
                self.0[2].min(rhs.0[2]),
                self.0[3].min(rhs.0[3]),
            ])
        }

        #[inline(always)]
        pub fn max(self, rhs: Self) -> Self {
            Self([
                self.0[0].max(rhs.0[0]),
                self.0[1].max(rhs.0[1]),
                self.0[2].max(rhs.0[2]),
                self.0[3].max(rhs.0[3]),
            ])
        }

        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            Self([
                self.0[0] * b.0[0] + c.0[0],
                self.0[1] * b.0[1] + c.0[1],
                self.0[2] * b.0[2] + c.0[2],
                self.0[3] * b.0[3] + c.0[3],
            ])
        }

        #[inline(always)]
        pub fn neg_mul_add(self, b: Self, c: Self) -> Self {
            Self([
                c.0[0] - self.0[0] * b.0[0],
                c.0[1] - self.0[1] * b.0[1],
                c.0[2] - self.0[2] * b.0[2],
                c.0[3] - self.0[3] * b.0[3],
            ])
        }

        #[inline(always)]
        pub fn horizontal_sum(self) -> f32 {
            (self.0[0] + self.0[1]) + (self.0[2] + self.0[3])
        }

        #[inline(always)]
        pub fn select_lt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            Self([
                if a.0[0] < b.0[0] { if_true.0[0] } else { if_false.0[0] },
                if a.0[1] < b.0[1] { if_true.0[1] } else { if_false.0[1] },
                if a.0[2] < b.0[2] { if_true.0[2] } else { if_false.0[2] },
                if a.0[3] < b.0[3] { if_true.0[3] } else { if_false.0[3] },
            ])
        }

        #[inline(always)]
        pub fn select_gt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            Self([
                if a.0[0] > b.0[0] { if_true.0[0] } else { if_false.0[0] },
                if a.0[1] > b.0[1] { if_true.0[1] } else { if_false.0[1] },
                if a.0[2] > b.0[2] { if_true.0[2] } else { if_false.0[2] },
                if a.0[3] > b.0[3] { if_true.0[3] } else { if_false.0[3] },
            ])
        }

        #[inline(always)]
        pub fn select_ge(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            Self([
                if a.0[0] >= b.0[0] { if_true.0[0] } else { if_false.0[0] },
                if a.0[1] >= b.0[1] { if_true.0[1] } else { if_false.0[1] },
                if a.0[2] >= b.0[2] { if_true.0[2] } else { if_false.0[2] },
                if a.0[3] >= b.0[3] { if_true.0[3] } else { if_false.0[3] },
            ])
        }
    }
}

pub use f32x4_impl::F32x4;

impl F32x4 {
    #[inline(always)]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }
}

impl Default for F32x4 {
    #[inline(always)]
    fn default() -> Self {
        Self::zero()
    }
}

impl fmt::Debug for F32x4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("F32x4").field(&self.to_array()).finish()
    }
}

impl Add for F32x4 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        F32x4::add(self, rhs)
    }
}

impl AddAssign for F32x4 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = F32x4::add(*self, rhs);
    }
}

impl Sub for F32x4 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        F32x4::sub(self, rhs)
    }
}

impl SubAssign for F32x4 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = F32x4::sub(*self, rhs);
    }
}

impl Mul for F32x4 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        F32x4::mul(self, rhs)
    }
}

impl MulAssign for F32x4 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = F32x4::mul(*self, rhs);
    }
}

impl Div for F32x4 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        F32x4::div(self, rhs)
    }
}

impl Neg for F32x4 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.neg_val()
    }
}

// ============================================================================
// F32x8 — 8-wide 32-byte aligned portable SIMD vector
// ============================================================================

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod f32x8_impl {
    use core::arch::x86_64::*;

    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    pub struct F32x8(pub(crate) __m256);

    impl F32x8 {
        #[inline(always)]
        pub fn splat(v: f32) -> Self {
            unsafe { Self(_mm256_set1_ps(v)) }
        }

        #[inline(always)]
        pub fn zero() -> Self {
            unsafe { Self(_mm256_setzero_ps()) }
        }

        #[inline(always)]
        pub fn from_array(arr: [f32; 8]) -> Self {
            unsafe { Self(_mm256_loadu_ps(arr.as_ptr())) }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 8] {
            let mut out = [0.0_f32; 8];
            unsafe { _mm256_storeu_ps(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline(always)]
        pub fn add(self, rhs: Self) -> Self {
            unsafe { Self(_mm256_add_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            unsafe { Self(_mm256_sub_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            unsafe { Self(_mm256_mul_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn div(self, rhs: Self) -> Self {
            unsafe { Self(_mm256_div_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn neg_val(self) -> Self {
            unsafe { Self(_mm256_xor_ps(self.0, _mm256_set1_ps(-0.0))) }
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            unsafe { Self(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0)) }
        }

        #[inline(always)]
        pub fn min(self, rhs: Self) -> Self {
            unsafe { Self(_mm256_min_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn max(self, rhs: Self) -> Self {
            unsafe { Self(_mm256_max_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            #[cfg(target_feature = "fma")]
            unsafe {
                Self(_mm256_fmadd_ps(self.0, b.0, c.0))
            }
            #[cfg(not(target_feature = "fma"))]
            unsafe {
                Self(_mm256_add_ps(_mm256_mul_ps(self.0, b.0), c.0))
            }
        }

        #[inline(always)]
        pub fn neg_mul_add(self, b: Self, c: Self) -> Self {
            #[cfg(target_feature = "fma")]
            unsafe {
                Self(_mm256_fnmadd_ps(self.0, b.0, c.0))
            }
            #[cfg(not(target_feature = "fma"))]
            unsafe {
                Self(_mm256_sub_ps(c.0, _mm256_mul_ps(self.0, b.0)))
            }
        }

        #[inline(always)]
        pub fn horizontal_sum(self) -> f32 {
            unsafe {
                let lo = _mm256_castps256_ps128(self.0);
                let hi = _mm256_extractf128_ps::<1>(self.0);
                let sum4 = _mm_add_ps(lo, hi);
                let shuf = _mm_shuffle_ps(sum4, sum4, 0b01_00_11_10);
                let sums = _mm_add_ps(sum4, shuf);
                let shuf2 = _mm_shuffle_ps(sums, sums, 0b00_00_00_01);
                _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
            }
        }

        #[inline(always)]
        pub fn select_lt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            unsafe {
                let mask = _mm256_cmp_ps::<_CMP_LT_OQ>(a.0, b.0);
                Self(_mm256_blendv_ps(if_false.0, if_true.0, mask))
            }
        }

        #[inline(always)]
        pub fn select_gt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            unsafe {
                let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(a.0, b.0);
                Self(_mm256_blendv_ps(if_false.0, if_true.0, mask))
            }
        }

        #[inline(always)]
        pub fn select_ge(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            unsafe {
                let mask = _mm256_cmp_ps::<_CMP_GE_OQ>(a.0, b.0);
                Self(_mm256_blendv_ps(if_false.0, if_true.0, mask))
            }
        }
    }
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", not(target_feature = "avx2"))
))]
mod f32x8_impl {
    use super::F32x4;

    /// Dual 128-bit SIMD register `F32x8` (dual NEON on `aarch64`, dual SSE2 on `x86_64`).
    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    pub struct F32x8 {
        pub(crate) lo: F32x4,
        pub(crate) hi: F32x4,
    }

    impl F32x8 {
        #[inline(always)]
        pub fn splat(v: f32) -> Self {
            let s = F32x4::splat(v);
            Self { lo: s, hi: s }
        }

        #[inline(always)]
        pub fn zero() -> Self {
            let z = F32x4::zero();
            Self { lo: z, hi: z }
        }

        #[inline(always)]
        pub fn from_array(arr: [f32; 8]) -> Self {
            Self {
                lo: F32x4::from_array([arr[0], arr[1], arr[2], arr[3]]),
                hi: F32x4::from_array([arr[4], arr[5], arr[6], arr[7]]),
            }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 8] {
            let l = self.lo.to_array();
            let h = self.hi.to_array();
            [l[0], l[1], l[2], l[3], h[0], h[1], h[2], h[3]]
        }

        #[inline(always)]
        pub fn add(self, rhs: Self) -> Self {
            Self {
                lo: self.lo.add(rhs.lo),
                hi: self.hi.add(rhs.hi),
            }
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            Self {
                lo: self.lo.sub(rhs.lo),
                hi: self.hi.sub(rhs.hi),
            }
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            Self {
                lo: self.lo.mul(rhs.lo),
                hi: self.hi.mul(rhs.hi),
            }
        }

        #[inline(always)]
        pub fn div(self, rhs: Self) -> Self {
            Self {
                lo: self.lo.div(rhs.lo),
                hi: self.hi.div(rhs.hi),
            }
        }

        #[inline(always)]
        pub fn neg_val(self) -> Self {
            Self {
                lo: self.lo.neg_val(),
                hi: self.hi.neg_val(),
            }
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            Self {
                lo: self.lo.abs(),
                hi: self.hi.abs(),
            }
        }

        #[inline(always)]
        pub fn min(self, rhs: Self) -> Self {
            Self {
                lo: self.lo.min(rhs.lo),
                hi: self.hi.min(rhs.hi),
            }
        }

        #[inline(always)]
        pub fn max(self, rhs: Self) -> Self {
            Self {
                lo: self.lo.max(rhs.lo),
                hi: self.hi.max(rhs.hi),
            }
        }

        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            Self {
                lo: self.lo.mul_add(b.lo, c.lo),
                hi: self.hi.mul_add(b.hi, c.hi),
            }
        }

        #[inline(always)]
        pub fn neg_mul_add(self, b: Self, c: Self) -> Self {
            Self {
                lo: self.lo.neg_mul_add(b.lo, c.lo),
                hi: self.hi.neg_mul_add(b.hi, c.hi),
            }
        }

        #[inline(always)]
        pub fn horizontal_sum(self) -> f32 {
            self.lo.add(self.hi).horizontal_sum()
        }

        #[inline(always)]
        pub fn select_lt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            Self {
                lo: F32x4::select_lt(a.lo, b.lo, if_true.lo, if_false.lo),
                hi: F32x4::select_lt(a.hi, b.hi, if_true.hi, if_false.hi),
            }
        }

        #[inline(always)]
        pub fn select_gt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            Self {
                lo: F32x4::select_gt(a.lo, b.lo, if_true.lo, if_false.lo),
                hi: F32x4::select_gt(a.hi, b.hi, if_true.hi, if_false.hi),
            }
        }

        #[inline(always)]
        pub fn select_ge(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            Self {
                lo: F32x4::select_ge(a.lo, b.lo, if_true.lo, if_false.lo),
                hi: F32x4::select_ge(a.hi, b.hi, if_true.hi, if_false.hi),
            }
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod f32x8_impl {
    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    pub struct F32x8(pub(crate) [f32; 8]);

    impl F32x8 {
        #[inline(always)]
        pub const fn splat(v: f32) -> Self {
            Self([v; 8])
        }

        #[inline(always)]
        pub const fn zero() -> Self {
            Self([0.0; 8])
        }

        #[inline(always)]
        pub const fn from_array(arr: [f32; 8]) -> Self {
            Self(arr)
        }

        #[inline(always)]
        pub const fn to_array(self) -> [f32; 8] {
            self.0
        }

        #[inline(always)]
        pub fn add(self, rhs: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = self.0[i] + rhs.0[i];
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = self.0[i] - rhs.0[i];
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = self.0[i] * rhs.0[i];
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn div(self, rhs: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = self.0[i] / rhs.0[i];
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn neg_val(self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = -self.0[i];
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = self.0[i].abs();
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn min(self, rhs: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = self.0[i].min(rhs.0[i]);
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn max(self, rhs: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = self.0[i].max(rhs.0[i]);
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = self.0[i] * b.0[i] + c.0[i];
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn neg_mul_add(self, b: Self, c: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = c.0[i] - self.0[i] * b.0[i];
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn horizontal_sum(self) -> f32 {
            ((self.0[0] + self.0[1]) + (self.0[2] + self.0[3]))
                + ((self.0[4] + self.0[5]) + (self.0[6] + self.0[7]))
        }

        #[inline(always)]
        pub fn select_lt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = if a.0[i] < b.0[i] { if_true.0[i] } else { if_false.0[i] };
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn select_gt(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = if a.0[i] > b.0[i] { if_true.0[i] } else { if_false.0[i] };
                i += 1;
            }
            Self(out)
        }

        #[inline(always)]
        pub fn select_ge(a: Self, b: Self, if_true: Self, if_false: Self) -> Self {
            let mut out = [0.0; 8];
            let mut i = 0;
            while i < 8 {
                out[i] = if a.0[i] >= b.0[i] { if_true.0[i] } else { if_false.0[i] };
                i += 1;
            }
            Self(out)
        }
    }
}

pub use f32x8_impl::F32x8;

impl F32x8 {
    #[inline(always)]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }
}

impl Default for F32x8 {
    #[inline(always)]
    fn default() -> Self {
        Self::zero()
    }
}

impl fmt::Debug for F32x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("F32x8").field(&self.to_array()).finish()
    }
}

impl Add for F32x8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        F32x8::add(self, rhs)
    }
}

impl AddAssign for F32x8 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = F32x8::add(*self, rhs);
    }
}

impl Sub for F32x8 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        F32x8::sub(self, rhs)
    }
}

impl SubAssign for F32x8 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = F32x8::sub(*self, rhs);
    }
}

impl Mul for F32x8 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        F32x8::mul(self, rhs)
    }
}

impl MulAssign for F32x8 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = F32x8::mul(*self, rhs);
    }
}

impl Div for F32x8 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        F32x8::div(self, rhs)
    }
}

impl Neg for F32x8 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.neg_val()
    }
}

// ============================================================================
// SimdCytomicSvf4 & SimdCytomicSvf8 — Vectorized ZDF Cytomic SVF (SoA)
// ============================================================================

#[inline]
fn compute_svf_coeffs(cutoff_hz: f32, q: f32, sample_rate: f32) -> (f32, f32, f32, f32) {
    let sr = sample_rate.max(8_000.0);
    let fc = cutoff_hz.clamp(20.0, sr * 0.44);
    let g = (PI * fc / sr).tan();
    let k = 1.0 / q.clamp(0.5, 18.0);
    let a1 = 1.0 / (1.0 + g * (g + k));
    let a2 = g * a1;
    let a3 = g * a2;
    (k, a1, a2, a3)
}

/// 4-wide SoA Cytomic/Zavalishin TPT Zero-Delay-Feedback State-Variable Filter.
///
/// Processes 4 independent voice/channel filters in parallel with exact numerical parity
/// against [`crate::primitives::CytomicSvf`].
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub struct SimdCytomicSvf4 {
    ic1: F32x4,
    ic2: F32x4,
    k: F32x4,
    a1: F32x4,
    a2: F32x4,
    a3: F32x4,
}

impl Default for SimdCytomicSvf4 {
    fn default() -> Self {
        Self::new()
    }
}

impl SimdCytomicSvf4 {
    pub fn new() -> Self {
        let mut s = Self {
            ic1: F32x4::zero(),
            ic2: F32x4::zero(),
            k: F32x4::splat(1.0 / 0.7071),
            a1: F32x4::zero(),
            a2: F32x4::zero(),
            a3: F32x4::zero(),
        };
        s.set_params_uniform(1_000.0, 0.7071, 48_000.0);
        s
    }

    pub fn clear(&mut self) {
        self.ic1 = F32x4::zero();
        self.ic2 = F32x4::zero();
    }

    /// Update per-lane cutoff (Hz) and Q simultaneously.
    pub fn set_params(&mut self, cutoffs_hz: [f32; 4], qs: [f32; 4], sample_rate: f32) {
        let mut k = [0.0_f32; 4];
        let mut a1 = [0.0_f32; 4];
        let mut a2 = [0.0_f32; 4];
        let mut a3 = [0.0_f32; 4];
        for i in 0..4 {
            let (ki, a1i, a2i, a3i) = compute_svf_coeffs(cutoffs_hz[i], qs[i], sample_rate);
            k[i] = ki;
            a1[i] = a1i;
            a2[i] = a2i;
            a3[i] = a3i;
        }
        self.k = F32x4::from_array(k);
        self.a1 = F32x4::from_array(a1);
        self.a2 = F32x4::from_array(a2);
        self.a3 = F32x4::from_array(a3);
    }

    /// Update all 4 lanes with identical cutoff (Hz) and Q.
    pub fn set_params_uniform(&mut self, cutoff_hz: f32, q: f32, sample_rate: f32) {
        let (k, a1, a2, a3) = compute_svf_coeffs(cutoff_hz, q, sample_rate);
        self.k = F32x4::splat(k);
        self.a1 = F32x4::splat(a1);
        self.a2 = F32x4::splat(a2);
        self.a3 = F32x4::splat(a3);
    }

    /// Core TPT ZDF step returning `(lp, bp_raw, hp)`.
    #[inline(always)]
    fn step(&mut self, v0: F32x4) -> (F32x4, F32x4, F32x4) {
        let two = F32x4::splat(2.0);
        let v3 = v0 - self.ic2;
        let v1 = self.a1.mul_add(self.ic1, self.a2 * v3);
        let v2 = self.a2.mul_add(self.ic1, self.a3.mul_add(v3, self.ic2));
        self.ic1 = two.mul_add(v1, -self.ic1);
        self.ic2 = two.mul_add(v2, -self.ic2);
        let hp = self.k.neg_mul_add(v1, v0 - v2);
        (v2, v1, hp)
    }

    /// Process 4 parallel low-pass outputs.
    #[inline(always)]
    pub fn process_lp(&mut self, v0: F32x4) -> F32x4 {
        let (lp, _, _) = self.step(v0);
        lp
    }

    /// Process 4 parallel normalized band-pass outputs (`k * v1`, matching `SvfMode::Bp12`).
    #[inline(always)]
    pub fn process_bp(&mut self, v0: F32x4) -> F32x4 {
        let (_, bp, _) = self.step(v0);
        bp * self.k
    }

    /// Process 4 parallel high-pass outputs.
    #[inline(always)]
    pub fn process_hp(&mut self, v0: F32x4) -> F32x4 {
        let (_, _, hp) = self.step(v0);
        hp
    }

    /// Process 4 parallel outputs simultaneously: `(lp, bp_normalized, hp)`.
    #[inline(always)]
    pub fn process_all(&mut self, v0: F32x4) -> (F32x4, F32x4, F32x4) {
        let (lp, bp, hp) = self.step(v0);
        (lp, bp * self.k, hp)
    }
}

/// 8-wide SoA Cytomic/Zavalishin TPT Zero-Delay-Feedback State-Variable Filter.
///
/// Processes 8 independent voice/channel filters in parallel (single AVX2 register on x86_64
/// or dual NEON registers on aarch64).
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy)]
pub struct SimdCytomicSvf8 {
    ic1: F32x8,
    ic2: F32x8,
    k: F32x8,
    a1: F32x8,
    a2: F32x8,
    a3: F32x8,
}

impl Default for SimdCytomicSvf8 {
    fn default() -> Self {
        Self::new()
    }
}

impl SimdCytomicSvf8 {
    pub fn new() -> Self {
        let mut s = Self {
            ic1: F32x8::zero(),
            ic2: F32x8::zero(),
            k: F32x8::splat(1.0 / 0.7071),
            a1: F32x8::zero(),
            a2: F32x8::zero(),
            a3: F32x8::zero(),
        };
        s.set_params_uniform(1_000.0, 0.7071, 48_000.0);
        s
    }

    pub fn clear(&mut self) {
        self.ic1 = F32x8::zero();
        self.ic2 = F32x8::zero();
    }

    /// Update per-lane cutoff (Hz) and Q for all 8 lanes.
    pub fn set_params(&mut self, cutoffs_hz: [f32; 8], qs: [f32; 8], sample_rate: f32) {
        let mut k = [0.0_f32; 8];
        let mut a1 = [0.0_f32; 8];
        let mut a2 = [0.0_f32; 8];
        let mut a3 = [0.0_f32; 8];
        for i in 0..8 {
            let (ki, a1i, a2i, a3i) = compute_svf_coeffs(cutoffs_hz[i], qs[i], sample_rate);
            k[i] = ki;
            a1[i] = a1i;
            a2[i] = a2i;
            a3[i] = a3i;
        }
        self.k = F32x8::from_array(k);
        self.a1 = F32x8::from_array(a1);
        self.a2 = F32x8::from_array(a2);
        self.a3 = F32x8::from_array(a3);
    }

    /// Update all 8 lanes with identical cutoff (Hz) and Q.
    pub fn set_params_uniform(&mut self, cutoff_hz: f32, q: f32, sample_rate: f32) {
        let (k, a1, a2, a3) = compute_svf_coeffs(cutoff_hz, q, sample_rate);
        self.k = F32x8::splat(k);
        self.a1 = F32x8::splat(a1);
        self.a2 = F32x8::splat(a2);
        self.a3 = F32x8::splat(a3);
    }

    #[inline(always)]
    fn step(&mut self, v0: F32x8) -> (F32x8, F32x8, F32x8) {
        let two = F32x8::splat(2.0);
        let v3 = v0 - self.ic2;
        let v1 = self.a1.mul_add(self.ic1, self.a2 * v3);
        let v2 = self.a2.mul_add(self.ic1, self.a3.mul_add(v3, self.ic2));
        self.ic1 = two.mul_add(v1, -self.ic1);
        self.ic2 = two.mul_add(v2, -self.ic2);
        let hp = self.k.neg_mul_add(v1, v0 - v2);
        (v2, v1, hp)
    }

    #[inline(always)]
    pub fn process_lp(&mut self, v0: F32x8) -> F32x8 {
        let (lp, _, _) = self.step(v0);
        lp
    }

    #[inline(always)]
    pub fn process_bp(&mut self, v0: F32x8) -> F32x8 {
        let (_, bp, _) = self.step(v0);
        bp * self.k
    }

    #[inline(always)]
    pub fn process_hp(&mut self, v0: F32x8) -> F32x8 {
        let (_, _, hp) = self.step(v0);
        hp
    }

    #[inline(always)]
    pub fn process_all(&mut self, v0: F32x8) -> (F32x8, F32x8, F32x8) {
        let (lp, bp, hp) = self.step(v0);
        (lp, bp * self.k, hp)
    }
}

// ============================================================================
// SimdModalBank64 — 64 Coupled Damped 2nd-Order Modal Resonators (8 × F32x8)
// ============================================================================

/// 64 damped 2nd-order modal resonators packed into 8 × `F32x8` SoA lanes (32-byte aligned).
///
/// Implements the exact difference equation of `modal_physics::ModalPartial`:
/// `y[n] = b0 * (x[n] - x[n-2]) - a1 * y[n-1] - a2 * y[n-2]`
///
/// Processes all 64 physical body modes in 8 branchless SIMD iterations instead of 64 scalar
/// loops. Supports both unified 64-mode excitation (`process_sample` / `process_block`) and
/// split 32+32 dual-body excitation (`process_split_ab`).
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy)]
pub struct SimdModalBank64 {
    b0: [F32x8; 8],
    a1: [F32x8; 8],
    a2: [F32x8; 8],
    y1: [F32x8; 8],
    y2: [F32x8; 8],
    x1: f32,
    x2: f32,
    x1_b: f32,
    x2_b: f32,
}

impl Default for SimdModalBank64 {
    fn default() -> Self {
        Self::new()
    }
}

impl SimdModalBank64 {
    pub fn new() -> Self {
        let z = [F32x8::zero(); 8];
        Self {
            b0: z,
            a1: z,
            a2: z,
            y1: z,
            y2: z,
            x1: 0.0,
            x2: 0.0,
            x1_b: 0.0,
            x2_b: 0.0,
        }
    }

    /// Zero all resonator delay states without modifying tuned modal coefficients.
    pub fn clear(&mut self) {
        for i in 0..8 {
            self.y1[i] = F32x8::zero();
            self.y2[i] = F32x8::zero();
        }
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.x1_b = 0.0;
        self.x2_b = 0.0;
    }

    /// Configure a single mode (`0..64`) from physical frequency (Hz), decay time (s), and gain.
    /// Modes outside `[18 Hz, min(0.44 * sr, 19.5 kHz))` are cleanly disabled (zeroed).
    pub fn set_mode(&mut self, idx: usize, freq_hz: f32, decay_s: f32, gain: f32, sample_rate: f32) {
        if idx >= 64 {
            return;
        }
        let sr = sample_rate.max(8_000.0);
        let max_freq = (sr * 0.44).min(19_500.0);
        if !freq_hz.is_finite() || freq_hz < 18.0 || freq_hz >= max_freq {
            self.disable_mode(idx);
            return;
        }
        let omega = TAU * freq_hz / sr;
        let mode_decay = decay_s.clamp(0.008, 18.0);
        let r = (-3.0 / (mode_decay * sr)).exp().clamp(0.45, 0.999_95);
        let a1 = -2.0 * r * omega.cos();
        let a2 = r * r;
        self.set_mode_raw(idx, gain, a1, a2);
    }

    /// Directly set raw biquad modal coefficients `(b0, a1, a2)` for mode `idx` (`0..64`).
    pub fn set_mode_raw(&mut self, idx: usize, b0: f32, a1: f32, a2: f32) {
        if idx >= 64 {
            return;
        }
        let chunk = idx >> 3;
        let lane = idx & 7;
        let mut b0_arr = self.b0[chunk].to_array();
        let mut a1_arr = self.a1[chunk].to_array();
        let mut a2_arr = self.a2[chunk].to_array();
        b0_arr[lane] = b0;
        a1_arr[lane] = a1;
        a2_arr[lane] = a2;
        self.b0[chunk] = F32x8::from_array(b0_arr);
        self.a1[chunk] = F32x8::from_array(a1_arr);
        self.a2[chunk] = F32x8::from_array(a2_arr);
    }

    /// Disable mode `idx` (`0..64`) branchlessly by zeroing its coefficients and state.
    pub fn disable_mode(&mut self, idx: usize) {
        if idx >= 64 {
            return;
        }
        let chunk = idx >> 3;
        let lane = idx & 7;
        let mut b0_arr = self.b0[chunk].to_array();
        let mut a1_arr = self.a1[chunk].to_array();
        let mut a2_arr = self.a2[chunk].to_array();
        let mut y1_arr = self.y1[chunk].to_array();
        let mut y2_arr = self.y2[chunk].to_array();
        b0_arr[lane] = 0.0;
        a1_arr[lane] = 0.0;
        a2_arr[lane] = 0.0;
        y1_arr[lane] = 0.0;
        y2_arr[lane] = 0.0;
        self.b0[chunk] = F32x8::from_array(b0_arr);
        self.a1[chunk] = F32x8::from_array(a1_arr);
        self.a2[chunk] = F32x8::from_array(a2_arr);
        self.y1[chunk] = F32x8::from_array(y1_arr);
        self.y2[chunk] = F32x8::from_array(y2_arr);
    }

    /// Process one sample through all 64 modal resonators in 8 SIMD steps.
    #[inline(always)]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let dx = F32x8::splat(x - self.x2);
        self.x2 = self.x1;
        self.x1 = x;

        let mut acc0 = F32x8::zero();
        let mut acc1 = F32x8::zero();

        // 8 SIMD lanes × 8 floats = 64 coupled modes (2 independent accumulators hide FMA latency)
        for i in 0..4 {
            let j = i + 4;

            let y_i = self.a2[i].neg_mul_add(
                self.y2[i],
                self.a1[i].neg_mul_add(self.y1[i], self.b0[i] * dx),
            );
            self.y2[i] = self.y1[i];
            self.y1[i] = y_i;
            acc0 += y_i;

            let y_j = self.a2[j].neg_mul_add(
                self.y2[j],
                self.a1[j].neg_mul_add(self.y1[j], self.b0[j] * dx),
            );
            self.y2[j] = self.y1[j];
            self.y1[j] = y_j;
            acc1 += y_j;
        }

        (acc0 + acc1).horizontal_sum()
    }

    /// Process a block of audio samples through all 64 modes.
    #[inline]
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let len = input.len().min(output.len());
        for n in 0..len {
            output[n] = self.process_sample(input[n]);
        }
    }

    /// Process split dual-body excitation: modes `0..32` driven by `x_a`, modes `32..64` driven by `x_b`.
    /// Returns `(sum_a, sum_b)` for serial (`A -> B`) or parallel (`A + B`) coupled bodies.
    #[inline(always)]
    pub fn process_split_ab(&mut self, x_a: f32, x_b: f32) -> (f32, f32) {
        let dx_a = F32x8::splat(x_a - self.x2);
        self.x2 = self.x1;
        self.x1 = x_a;

        let dx_b = F32x8::splat(x_b - self.x2_b);
        self.x2_b = self.x1_b;
        self.x1_b = x_b;

        let mut acc_a = F32x8::zero();
        let mut acc_b = F32x8::zero();

        for i in 0..4 {
            let y_a = self.a2[i].neg_mul_add(
                self.y2[i],
                self.a1[i].neg_mul_add(self.y1[i], self.b0[i] * dx_a),
            );
            self.y2[i] = self.y1[i];
            self.y1[i] = y_a;
            acc_a += y_a;

            let j = i + 4;
            let y_b = self.a2[j].neg_mul_add(
                self.y2[j],
                self.a1[j].neg_mul_add(self.y1[j], self.b0[j] * dx_b),
            );
            self.y2[j] = self.y1[j];
            self.y1[j] = y_b;
            acc_b += y_b;
        }

        (acc_a.horizontal_sum(), acc_b.horizontal_sum())
    }
}

// ============================================================================
// SimdPolyBlep4 — 4 Parallel Band-Limited Saw / Pulse Oscillators
// ============================================================================

/// 4 parallel band-limited PolyBLEP oscillators in `F32x4` SoA layout.
///
/// Designed for unison supersaw clusters and 4-voice polyphonic oscillator banks with
/// fully branchless SIMD PolyBLEP residual computation.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub struct SimdPolyBlep4 {
    phase: F32x4,
}

impl Default for SimdPolyBlep4 {
    fn default() -> Self {
        Self::new()
    }
}

impl SimdPolyBlep4 {
    pub fn new() -> Self {
        Self {
            phase: F32x4::zero(),
        }
    }

    pub fn reset(&mut self) {
        self.phase = F32x4::zero();
    }

    pub fn set_phases(&mut self, phases: [f32; 4]) {
        let mut wrapped = [0.0_f32; 4];
        for i in 0..4 {
            let p = phases[i] - phases[i].floor();
            wrapped[i] = if p >= 1.0 { 0.0 } else { p };
        }
        self.phase = F32x4::from_array(wrapped);
    }

    /// Branchless 4-wide PolyBLEP residual matching `primitives::PolyBlepOsc::poly_blep`.
    #[inline(always)]
    fn poly_blep(t: F32x4, dt: F32x4) -> F32x4 {
        let one = F32x4::splat(1.0);
        let zero = F32x4::zero();

        // t < dt branch: u = t / dt; u + u - u*u - 1
        let u_lo = t / dt;
        let blep_lo = (u_lo + u_lo) - (u_lo * u_lo) - one;

        // t > 1 - dt branch: u = (t - 1) / dt; u*u + u + u + 1
        let u_hi = (t - one) / dt;
        let blep_hi = (u_hi * u_hi) + (u_hi + u_hi) + one;

        let hi_sel = F32x4::select_gt(t, one - dt, blep_hi, zero);
        F32x4::select_lt(t, dt, blep_lo, hi_sel)
    }

    /// Advance 4 band-limited sawtooth oscillators (`-1..+1`).
    #[inline(always)]
    pub fn next_saw(&mut self, freqs_hz: F32x4, sample_rate: f32) -> F32x4 {
        let inv_sr = F32x4::splat(1.0 / sample_rate.max(8_000.0));
        let dt = (freqs_hz * inv_sr).clamp(F32x4::splat(1e-6), F32x4::splat(0.48));
        let one = F32x4::splat(1.0);
        let two = F32x4::splat(2.0);

        let naive = two.mul_add(self.phase, -one);
        let y = naive - Self::poly_blep(self.phase, dt);

        let next_p = self.phase + dt;
        self.phase = F32x4::select_ge(next_p, one, next_p - one, next_p);
        y
    }

    /// Advance 4 band-limited pulse/PWM oscillators (`pulse_width` in `0.05..0.95`).
    #[inline(always)]
    pub fn next_pulse(&mut self, freqs_hz: F32x4, pulse_width: F32x4, sample_rate: f32) -> F32x4 {
        let inv_sr = F32x4::splat(1.0 / sample_rate.max(8_000.0));
        let dt = (freqs_hz * inv_sr).clamp(F32x4::splat(1e-6), F32x4::splat(0.48));
        let pw = pulse_width.clamp(F32x4::splat(0.05), F32x4::splat(0.95));
        let one = F32x4::splat(1.0);

        let naive = F32x4::select_lt(self.phase, pw, one, -one);
        let mut y = naive + Self::poly_blep(self.phase, dt);

        // Shifted discontinuity at phase == pw -> wraps to 0 at (phase + (1 - pw)) mod 1
        let p2_raw = self.phase + (one - pw);
        let p2 = F32x4::select_ge(p2_raw, one, p2_raw - one, p2_raw);
        y -= Self::poly_blep(p2, dt);

        let next_p = self.phase + dt;
        self.phase = F32x4::select_ge(next_p, one, next_p - one, next_p);
        y
    }

    /// Advance 4 band-limited 50% duty square oscillators (exact parity with `PolyBlepOsc::next_square`).
    #[inline(always)]
    pub fn next_square(&mut self, freqs_hz: F32x4, sample_rate: f32) -> F32x4 {
        self.next_pulse(freqs_hz, F32x4::splat(0.5), sample_rate)
    }
}

// ============================================================================
// VoiceSleepGate — Zero-CPU Silence-Gating Detector (-110 dBFS default)
// ============================================================================

/// Default linear amplitude threshold corresponding to `-110 dBFS` (`10^(-110 / 20)`).
pub const VOICE_SLEEP_THRESHOLD_MINUS_110_DBFS: f32 = 3.162_277_7e-6;

/// Zero-CPU silence-gating detector for polyphonic voices and modal tails.
///
/// Tracks consecutive samples below `threshold` (default `-110 dBFS`). Once `hold_samples`
/// consecutive silent samples elapse, the voice transitions to `asleep` so callers can skip
/// DSP work entirely. Any impulse above `threshold` (or an explicit [`Self::wake`]) wakes the
/// gate immediately on the same sample/block.
#[derive(Debug, Clone, Copy)]
pub struct VoiceSleepGate {
    threshold: f32,
    hold_samples: u32,
    silent_counter: u32,
    asleep: bool,
}

impl VoiceSleepGate {
    /// Create a new gate with `-110 dBFS` threshold and `hold_samples` silence hold.
    pub const fn new(hold_samples: u32) -> Self {
        Self {
            threshold: VOICE_SLEEP_THRESHOLD_MINUS_110_DBFS,
            hold_samples,
            silent_counter: 0,
            asleep: false,
        }
    }

    /// Create a new gate with `-110 dBFS` threshold and hold time in milliseconds.
    pub fn from_hold_ms(hold_ms: f32, sample_rate: f32) -> Self {
        let samples = ((hold_ms.max(0.0) * 0.001) * sample_rate.max(8_000.0)) as u32;
        Self::new(samples.max(1))
    }

    /// Create a new gate with custom threshold in dBFS (e.g. `-110.0`) and `hold_samples`.
    pub fn with_threshold_db(threshold_db: f32, hold_samples: u32) -> Self {
        let lin = 10.0_f32.powf(threshold_db * 0.05);
        Self {
            threshold: lin,
            hold_samples,
            silent_counter: 0,
            asleep: false,
        }
    }

    #[inline]
    pub const fn threshold(&self) -> f32 {
        self.threshold
    }

    #[inline]
    pub const fn hold_samples(&self) -> u32 {
        self.hold_samples
    }

    #[inline]
    pub const fn is_asleep(&self) -> bool {
        self.asleep
    }

    /// Wake the gate immediately (e.g. on MIDI NoteOn or exciter trigger).
    #[inline]
    pub fn wake(&mut self) {
        self.silent_counter = 0;
        self.asleep = false;
    }

    /// Put the gate into the sleeping state immediately.
    #[inline]
    pub fn sleep_now(&mut self) {
        self.silent_counter = self.hold_samples;
        self.asleep = true;
    }

    /// Feed one sample; returns `true` if the voice is awake, `false` if asleep.
    #[inline(always)]
    pub fn update_sample(&mut self, sample: f32) -> bool {
        if sample.abs() > self.threshold {
            self.silent_counter = 0;
            self.asleep = false;
            true
        } else {
            self.silent_counter = self.silent_counter.saturating_add(1);
            if self.silent_counter >= self.hold_samples {
                self.asleep = true;
            }
            !self.asleep
        }
    }

    /// Feed a mono block; wakes immediately if any sample exceeds `threshold`.
    /// Returns `true` if awake, `false` if asleep.
    #[inline]
    pub fn update_block(&mut self, block: &[f32]) -> bool {
        let mut peak = 0.0_f32;
        for &s in block {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
        }
        if peak > self.threshold {
            self.silent_counter = 0;
            self.asleep = false;
            true
        } else {
            self.silent_counter = self.silent_counter.saturating_add(block.len() as u32);
            if self.silent_counter >= self.hold_samples {
                self.asleep = true;
            }
            !self.asleep
        }
    }

    /// Feed a stereo block; wakes immediately if either channel exceeds `threshold`.
    /// Returns `true` if awake, `false` if asleep.
    #[inline]
    pub fn update_stereo_block(&mut self, left: &[f32], right: &[f32]) -> bool {
        let len = left.len().min(right.len());
        let mut peak = 0.0_f32;
        for i in 0..len {
            let a = left[i].abs().max(right[i].abs());
            if a > peak {
                peak = a;
            }
        }
        if peak > self.threshold {
            self.silent_counter = 0;
            self.asleep = false;
            true
        } else {
            self.silent_counter = self.silent_counter.saturating_add(len as u32);
            if self.silent_counter >= self.hold_samples {
                self.asleep = true;
            }
            !self.asleep
        }
    }
}

// ============================================================================
// AdaptiveOversampler2x — Zero-Cost-Bypass Halfband 2× Oversampler
// ============================================================================

/// 4-stage polyphase allpass branch for halfband 2× interpolation / decimation.
#[derive(Debug, Clone, Copy)]
struct HalfbandBranch {
    coeff: [f32; 4],
    x1: [f32; 4],
    y1: [f32; 4],
}

impl HalfbandBranch {
    const fn new(coeff: [f32; 4]) -> Self {
        Self {
            coeff,
            x1: [0.0; 4],
            y1: [0.0; 4],
        }
    }

    fn clear(&mut self) {
        self.x1 = [0.0; 4];
        self.y1 = [0.0; 4];
    }

    #[inline(always)]
    fn process(&mut self, mut x: f32) -> f32 {
        for i in 0..4 {
            let y = self.coeff[i] * (x - self.y1[i]) + self.x1[i];
            self.x1[i] = x;
            self.y1[i] = y;
            x = y;
        }
        x
    }
}

// Interleaved 8th-order elliptic polyphase halfband allpass coefficients (>90 dB stopband).
const HALFBAND_A: [f32; 4] = [
    0.036_681_502,
    0.274_631_76,
    0.561_098_70,
    0.769_741_83,
];
const HALFBAND_B: [f32; 4] = [
    0.136_547_62,
    0.423_138_62,
    0.677_540_05,
    0.880_751_86,
];

/// Polyphase halfband 2× oversampler with automatic zero-CPU bypass when `drive == 0.0`.
///
/// Uses an unconditionally stable 8th-order elliptic polyphase IIR allpass pair with exact
/// unity DC gain and >90 dB imaging/aliasing rejection. When `drive <= 0.0`, the filter bank
/// and nonlinear shaper are bypassed completely.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveOversampler2x {
    up_a: HalfbandBranch,
    up_b: HalfbandBranch,
    dn_a: HalfbandBranch,
    dn_b: HalfbandBranch,
    was_active: bool,
}

impl Default for AdaptiveOversampler2x {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveOversampler2x {
    pub const fn new() -> Self {
        Self {
            up_a: HalfbandBranch::new(HALFBAND_A),
            up_b: HalfbandBranch::new(HALFBAND_B),
            dn_a: HalfbandBranch::new(HALFBAND_A),
            dn_b: HalfbandBranch::new(HALFBAND_B),
            was_active: false,
        }
    }

    pub fn clear(&mut self) {
        self.up_a.clear();
        self.up_b.clear();
        self.dn_a.clear();
        self.dn_b.clear();
        self.was_active = false;
    }

    /// Returns `true` when `drive` triggers automatic zero-CPU bypass.
    #[inline(always)]
    pub fn is_bypassed(drive: f32) -> bool {
        drive <= 0.0
    }

    /// Upsample 1 input sample into 2 halfband-filtered 2×-rate samples.
    #[inline(always)]
    pub fn upsample(&mut self, x: f32) -> [f32; 2] {
        [self.up_a.process(x), self.up_b.process(x)]
    }

    /// Decimate 2 oversampled samples back to 1 base-rate sample.
    #[inline(always)]
    pub fn downsample(&mut self, samples: [f32; 2]) -> f32 {
        0.5 * (self.dn_a.process(samples[0]) + self.dn_b.process(samples[1]))
    }

    /// Process a single sample through the 2× oversampled `shaper`, or bypass with zero CPU
    /// overhead when `drive <= 0.0`.
    #[inline(always)]
    pub fn process_sample<F: FnMut(f32) -> f32>(&mut self, x: f32, drive: f32, mut shaper: F) -> f32 {
        if Self::is_bypassed(drive) {
            if self.was_active {
                self.clear();
            }
            return x;
        }
        self.was_active = true;
        let [u0, u1] = self.upsample(x);
        let s0 = shaper(u0);
        let s1 = shaper(u1);
        self.downsample([s0, s1])
    }

    /// Process a block through 2× oversampled `shaper`, or copy directly when `drive <= 0.0`.
    #[inline]
    pub fn process_block<F: FnMut(f32) -> f32>(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        drive: f32,
        mut shaper: F,
    ) {
        let len = input.len().min(output.len());
        if Self::is_bypassed(drive) {
            if self.was_active {
                self.clear();
            }
            output[..len].copy_from_slice(&input[..len]);
            return;
        }
        self.was_active = true;
        for i in 0..len {
            let [u0, u1] = self.upsample(input[i]);
            let s0 = shaper(u0);
            let s1 = shaper(u1);
            output[i] = self.downsample([s0, s1]);
        }
    }
}

// ============================================================================
// Unit Tests & Release Micro-Benchmark
// ============================================================================

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{println};
    use super::*;
    use crate::primitives::{CytomicSvf, PolyBlepOsc, SvfMode};
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn f32x4_and_f32x8_basic_ops_and_alignment() {
        assert!(core::mem::align_of::<F32x4>() >= 16);
        assert!(core::mem::align_of::<F32x8>() >= 32);
        assert!(core::mem::align_of::<SimdModalBank64>() >= 32);

        let a = F32x4::from_array([1.0, -2.0, 3.0, -4.0]);
        let b = F32x4::from_array([2.0, 3.0, -1.0, 0.5]);
        let fma = a.mul_add(b, F32x4::splat(10.0)).to_array();
        assert!((fma[0] - 12.0).abs() < 1e-6);
        assert!((fma[1] - 4.0).abs() < 1e-6);
        assert!((fma[2] - 7.0).abs() < 1e-6);
        assert!((fma[3] - 8.0).abs() < 1e-6);
        assert!((a.abs().horizontal_sum() - 10.0).abs() < 1e-6);

        let a8 = F32x8::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let b8 = F32x8::splat(2.0);
        let c8 = F32x8::splat(100.0);
        let nma = a8.neg_mul_add(b8, c8).to_array();
        for i in 0..8 {
            let expected = 100.0 - (i + 1) as f32 * 2.0;
            assert!((nma[i] - expected).abs() < 1e-5);
        }
        assert!((a8.horizontal_sum() - 36.0).abs() < 1e-5);
    }

    #[test]
    fn simd_cytomic_svf4_and_svf8_exact_parity_with_scalar() {
        let sr = 48_000.0_f32;
        let cutoffs4 = [220.0, 880.0, 2_400.0, 7_500.0];
        let qs4 = [0.7071, 2.5, 6.0, 12.0];

        let mut simd_lp = SimdCytomicSvf4::new();
        let mut simd_bp = SimdCytomicSvf4::new();
        let mut simd_hp = SimdCytomicSvf4::new();
        simd_lp.set_params(cutoffs4, qs4, sr);
        simd_bp.set_params(cutoffs4, qs4, sr);
        simd_hp.set_params(cutoffs4, qs4, sr);

        let mut ref_lp = [CytomicSvf::new(); 4];
        let mut ref_bp = [CytomicSvf::new(); 4];
        let mut ref_hp = [CytomicSvf::new(); 4];

        let mut max_err = 0.0_f32;

        crate::tests::assert_zero_allocs("SimdCytomicSvf4", || {
            for n in 0..512 {
                let x_arr = [
                    ((n as f32) * 0.13).sin(),
                    if n == 0 { 1.0 } else { 0.0 },
                    ((n as f32) * 0.37).cos() * 0.8,
                    ((n as f32) * 0.07).sin() + 0.3 * ((n as f32) * 0.51).sin(),
                ];
                let x = F32x4::from_array(x_arr);
                let lp = simd_lp.process_lp(x).to_array();
                let bp = simd_bp.process_bp(x).to_array();
                let hp = simd_hp.process_hp(x).to_array();

                for i in 0..4 {
                    let r_lp = ref_lp[i].process(x_arr[i], cutoffs4[i], qs4[i], SvfMode::Lp12, sr);
                    let r_bp = ref_bp[i].process(x_arr[i], cutoffs4[i], qs4[i], SvfMode::Bp12, sr);
                    let r_hp = ref_hp[i].process(x_arr[i], cutoffs4[i], qs4[i], SvfMode::Hp12, sr);

                    assert!(lp[i].is_finite() && bp[i].is_finite() && hp[i].is_finite());
                    max_err = max_err
                        .max((lp[i] - r_lp).abs())
                        .max((bp[i] - r_bp).abs())
                        .max((hp[i] - r_hp).abs());
                }
            }
        });

        assert!(
            max_err < 1e-5,
            "SimdCytomicSvf4 diverged from scalar CytomicSvf: max_err={max_err}"
        );

        // Also verify SimdCytomicSvf8 parity
        let cutoffs8 = [150.0, 320.0, 640.0, 1200.0, 2400.0, 4200.0, 6800.0, 9500.0];
        let qs8 = [0.7071, 1.0, 1.8, 3.0, 4.5, 6.0, 8.5, 11.0];
        let mut svf8 = SimdCytomicSvf8::new();
        svf8.set_params(cutoffs8, qs8, sr);
        let mut ref8 = [CytomicSvf::new(); 8];
        let mut max_err8 = 0.0_f32;

        for n in 0..256 {
            let mut x_arr = [0.0_f32; 8];
            for i in 0..8 {
                x_arr[i] = ((n as f32) * (0.09 + 0.04 * i as f32)).sin();
            }
            let out = svf8.process_lp(F32x8::from_array(x_arr)).to_array();
            for i in 0..8 {
                let r = ref8[i].process(x_arr[i], cutoffs8[i], qs8[i], SvfMode::Lp12, sr);
                assert!(out[i].is_finite());
                max_err8 = max_err8.max((out[i] - r).abs());
            }
        }
        assert!(
            max_err8 < 1e-5,
            "SimdCytomicSvf8 diverged from scalar CytomicSvf: max_err8={max_err8}"
        );
    }

    #[test]
    fn simd_polyblep4_exact_parity_with_scalar() {
        let sr = 48_000.0_f32;
        let freqs = [110.0, 220.5, 440.0, 1_760.0];
        let freqs_v = F32x4::from_array(freqs);

        // 1. Verify square wave parity against primitives::PolyBlepOsc::next_square
        let mut simd_sq = SimdPolyBlep4::new();
        let mut ref_sq = [PolyBlepOsc::new(); 4];
        let mut max_sq_err = 0.0_f32;

        crate::tests::assert_zero_allocs("SimdPolyBlep4", || {
            for _ in 0..512 {
                let y = simd_sq.next_square(freqs_v, sr).to_array();
                for i in 0..4 {
                    let r = ref_sq[i].next_square(freqs[i], sr);
                    assert!(y[i].is_finite());
                    max_sq_err = max_sq_err.max((y[i] - r).abs());
                }
            }
        });
        assert!(
            max_sq_err < 1e-5,
            "SimdPolyBlep4 square diverged from scalar PolyBlepOsc: max_err={max_sq_err}"
        );

        // 2. Verify sawtooth parity against scalar PolyBLEP saw reference
        let mut simd_saw = SimdPolyBlep4::new();
        let mut scalar_phase = [0.0_f32; 4];
        let mut max_saw_err = 0.0_f32;

        let scalar_blep = |t: f32, dt: f32| -> f32 {
            if t < dt {
                let u = t / dt;
                u + u - u * u - 1.0
            } else if t > 1.0 - dt {
                let u = (t - 1.0) / dt;
                u * u + u + u + 1.0
            } else {
                0.0
            }
        };

        for _ in 0..512 {
            let y = simd_saw.next_saw(freqs_v, sr).to_array();
            for i in 0..4 {
                let dt = (freqs[i] / sr).clamp(1e-6, 0.48);
                let r = (2.0 * scalar_phase[i] - 1.0) - scalar_blep(scalar_phase[i], dt);
                scalar_phase[i] += dt;
                if scalar_phase[i] >= 1.0 {
                    scalar_phase[i] -= 1.0;
                }
                assert!(y[i].is_finite());
                max_saw_err = max_saw_err.max((y[i] - r).abs());
            }
        }
        assert!(
            max_saw_err < 1e-5,
            "SimdPolyBlep4 saw diverged from scalar reference: max_err={max_saw_err}"
        );
    }

    #[derive(Clone, Copy)]
    struct ScalarModalMode {
        b0: f32,
        a1: f32,
        a2: f32,
        x1: f32,
        x2: f32,
        y1: f32,
        y2: f32,
    }

    impl ScalarModalMode {
        const fn new() -> Self {
            Self {
                b0: 0.0,
                a1: 0.0,
                a2: 0.0,
                x1: 0.0,
                x2: 0.0,
                y1: 0.0,
                y2: 0.0,
            }
        }

        fn configure(&mut self, freq_hz: f32, decay_s: f32, gain: f32, sr: f32) {
            let omega = TAU * freq_hz / sr;
            let r = (-3.0 / (decay_s.clamp(0.008, 18.0) * sr))
                .exp()
                .clamp(0.45, 0.999_95);
            self.a1 = -2.0 * r * omega.cos();
            self.a2 = r * r;
            self.b0 = gain;
        }

        #[inline(always)]
        fn process(&mut self, x: f32) -> f32 {
            let y = self.b0 * (x - self.x2) - self.a1 * self.y1 - self.a2 * self.y2;
            self.x2 = self.x1;
            self.x1 = x;
            self.y2 = self.y1;
            self.y1 = y;
            y
        }
    }

    #[test]
    fn simd_modal_bank64_exact_parity_with_scalar() {
        let sr = 48_000.0_f32;
        let mut simd_bank = SimdModalBank64::new();
        let mut scalar_modes = [ScalarModalMode::new(); 64];

        for k in 0..64 {
            let freq = 110.0 * (1.0 + 0.37 * k as f32) * (1.0 + 0.0015 * (k as f32));
            let decay = 1.8 / (1.0 + 0.08 * k as f32);
            let gain = (TAU / sr) * 4.0 / (1.0 + 0.05 * k as f32);
            simd_bank.set_mode(k, freq, decay, gain, sr);
            scalar_modes[k].configure(freq, decay, gain, sr);
        }

        let mut max_err = 0.0_f32;
        let mut peak = 0.0_f32;

        crate::tests::assert_zero_allocs("SimdModalBank64", || {
            for n in 0..1024 {
                // Short mallet impulse + gentle noise-like excitation
                let exc = if n < 16 {
                    (1.0 - n as f32 / 16.0) * ((n as f32) * 0.7).cos()
                } else {
                    0.0
                };
                let y_simd = simd_bank.process_sample(exc);
                let mut y_scalar = 0.0_f32;
                for m in &mut scalar_modes {
                    y_scalar += m.process(exc);
                }
                assert!(y_simd.is_finite(), "SimdModalBank64 produced non-finite sample");
                peak = peak.max(y_simd.abs());
                max_err = max_err.max((y_simd - y_scalar).abs());
            }
        });

        assert!(peak > 0.01, "Expected audible modal response, got peak={peak}");
        assert!(
            max_err < 1e-5,
            "SimdModalBank64 diverged from 64-mode scalar reference: max_err={max_err}"
        );
    }

    #[test]
    fn voice_sleep_gate_sleeps_quiet_voices_and_wakes_on_impulse() {
        let mut gate = VoiceSleepGate::new(64);
        assert!(!gate.is_asleep());

        // Feed 63 silent samples (below -110 dBFS) -> still awake
        for _ in 0..63 {
            assert!(gate.update_sample(1e-7));
        }
        assert!(!gate.is_asleep());

        // 64th silent sample -> transitions to asleep
        assert!(!gate.update_sample(0.0));
        assert!(gate.is_asleep());

        // Stays asleep on sub-threshold block
        let quiet_blk = [1e-6_f32; 32];
        assert!(!gate.update_block(&quiet_blk));
        assert!(gate.is_asleep());

        // Wakes immediately on impulse above -110 dBFS (~3.16e-6)
        assert!(gate.update_sample(1e-4));
        assert!(!gate.is_asleep());

        // Sleep again via block, then wake on stereo right-channel impulse
        let zero_blk = [0.0_f32; 64];
        assert!(!gate.update_block(&zero_blk));
        assert!(gate.is_asleep());

        let mut right_imp = [0.0_f32; 64];
        right_imp[17] = -5e-5;
        assert!(gate.update_stereo_block(&zero_blk, &right_imp));
        assert!(!gate.is_asleep());
    }

    #[test]
    fn adaptive_oversampler2x_bypasses_at_zero_drive_and_filters_when_driven() {
        let mut os = AdaptiveOversampler2x::new();
        let input = [0.25_f32, -0.5, 0.75, -0.125, 0.0, 0.9, -0.8, 0.4];
        let mut output = [0.0_f32; 8];

        // When drive == 0.0, shaper must NEVER be invoked and output == input bit-exact
        let mut shaper_calls = 0usize;
        crate::tests::assert_zero_allocs("AdaptiveOversampler2x_bypass", || {
            os.process_block(&input, &mut output, 0.0, |x| {
                shaper_calls += 1;
                (x * 4.0).tanh()
            });
        });
        assert_eq!(shaper_calls, 0, "Shaper must not run when drive == 0.0");
        assert_eq!(output, input, "Bypass must be bit-exact");

        // When drive > 0.0, verify DC unity gain through polyphase halfband + linear shaper
        let mut dc_out = 0.0_f32;
        for _ in 0..128 {
            dc_out = os.process_sample(1.0, 1.0, |x| x);
        }
        assert!(
            (dc_out - 1.0).abs() < 1e-4,
            "Expected unity DC gain through halfband 2x oversampler, got {dc_out}"
        );

        // Nonlinear drive produces finite, bounded output with zero allocations
        // (Brickwall halfband decimation of a saturated wave naturally exhibits ~1.12 Gibbs overshoot)
        os.clear();
        crate::tests::assert_zero_allocs("AdaptiveOversampler2x_active", || {
            for i in 0..64 {
                let s = ((i as f32) * 0.25).sin();
                let y = os.process_sample(s, 3.5, |x| (x * 3.5).tanh());
                assert!(y.is_finite() && y.abs() <= 1.25, "Unexpected oversampler output: {y}");
            }
        });
    }

    #[test]
    fn bench_simd_modal_bank64_vs_scalar_64_modes() {
        const BLOCK: usize = 64;
        const ITERS: usize = 4_000;
        let sr = 48_000.0_f32;

        let mut simd_bank = SimdModalBank64::new();
        let mut scalar_modes = [ScalarModalMode::new(); 64];

        for k in 0..64 {
            let freq = 95.0 * (1.0 + 0.31 * k as f32);
            let decay = 2.0 / (1.0 + 0.05 * k as f32);
            let gain = (TAU / sr) * 3.5 / (1.0 + 0.04 * k as f32);
            simd_bank.set_mode(k, freq, decay, gain, sr);
            scalar_modes[k].configure(freq, decay, gain, sr);
        }

        let mut exc = [0.0_f32; BLOCK];
        for (i, s) in exc.iter_mut().enumerate() {
            *s = ((i as f32) * 0.21).sin() * 0.1;
        }
        let mut out_simd = [0.0_f32; BLOCK];
        let mut out_scalar = [0.0_f32; BLOCK];

        // Warmup
        for _ in 0..64 {
            simd_bank.process_block(black_box(&exc), black_box(&mut out_simd));
            for n in 0..BLOCK {
                let mut sum = 0.0_f32;
                let x = exc[n];
                for m in &mut scalar_modes {
                    sum += m.process(x);
                }
                out_scalar[n] = sum;
            }
        }
        simd_bank.clear();
        for m in &mut scalar_modes {
            m.x1 = 0.0;
            m.x2 = 0.0;
            m.y1 = 0.0;
            m.y2 = 0.0;
        }

        let t0 = Instant::now();
        for _ in 0..ITERS {
            simd_bank.process_block(black_box(&exc), black_box(&mut out_simd));
        }
        let simd_ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;

        let t1 = Instant::now();
        for _ in 0..ITERS {
            let inp = black_box(&exc);
            for n in 0..BLOCK {
                let mut sum = 0.0_f32;
                let x = inp[n];
                for m in &mut scalar_modes {
                    sum += m.process(x);
                }
                out_scalar[n] = sum;
            }
            black_box(&out_scalar);
        }
        let scalar_ns = t1.elapsed().as_nanos() as f64 / ITERS as f64;

        let speedup = scalar_ns / simd_ns.max(1.0);
        println!(
            "[simd_core bench | backend={}] SimdModalBank64 (64 modes x 64 samples): simd={simd_ns:.1} ns/block, scalar={scalar_ns:.1} ns/block, speedup={speedup:.2}x",
            simd_backend_name()
        );

        // Sanity check outputs remain finite
        assert!(out_simd.iter().all(|s| s.is_finite()));
        assert!(out_scalar.iter().all(|s| s.is_finite()));
    }
}
