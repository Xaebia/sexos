// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust `#![no_std]` floating-point math extensions and lock-free `OnceCell`.
//!
//! When `feature = "std"` is enabled, inherent `f32`/`f64` methods take precedence with
//! zero overhead; when compiled with `--no-default-features` (`#![no_std]`), `FloatExt` and
//! `F64Ext` supply deterministic, accurate pure-Rust implementations matching `moan_core::dsp_math`.

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU8, Ordering};

/// Minimal `#![no_std]` spin-initialized `OnceCell` replacing `std::sync::OnceLock`.
pub struct OnceCell<T> {
    state: AtomicU8,
    value: UnsafeCell<MaybeUninit<T>>,
}

unsafe impl<T: Send + Sync> Sync for OnceCell<T> {}

impl<T> OnceCell<T> {
    pub const fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    #[inline]
    pub fn get_or_init<F: FnOnce() -> T>(&self, init: F) -> &T {
        if self.state.load(Ordering::Acquire) == 2 {
            // SAFETY: state == 2 guarantees initialization has completed.
            return unsafe { (*self.value.get()).assume_init_ref() };
        }
        if self
            .state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let v = init();
            // SAFETY: exclusive writer while state == 1.
            unsafe {
                (*self.value.get()).write(v);
            }
            self.state.store(2, Ordering::Release);
            // SAFETY: initialized above.
            return unsafe { (*self.value.get()).assume_init_ref() };
        }
        while self.state.load(Ordering::Acquire) != 2 {
            core::hint::spin_loop();
        }
        // SAFETY: state == 2 guarantees initialization has completed.
        unsafe { (*self.value.get()).assume_init_ref() }
    }
}

pub trait FloatExt {
    fn abs(self) -> f32;
    fn signum(self) -> f32;
    fn floor(self) -> f32;
    fn ceil(self) -> f32;
    fn round(self) -> f32;
    fn trunc(self) -> f32;
    fn fract(self) -> f32;
    fn sqrt(self) -> f32;
    fn cbrt(self) -> f32;
    fn sin(self) -> f32;
    fn cos(self) -> f32;
    fn sin_cos(self) -> (f32, f32);
    fn tan(self) -> f32;
    fn tanh(self) -> f32;
    fn atan(self) -> f32;
    fn atan2(self, x: f32) -> f32;
    fn exp(self) -> f32;
    fn exp2(self) -> f32;
    fn ln(self) -> f32;
    fn ln_1p(self) -> f32;
    fn log10(self) -> f32;
    fn log2(self) -> f32;
    fn powf(self, exp: f32) -> f32;
    fn powi(self, exp: i32) -> f32;
    fn rem_euclid(self, rhs: f32) -> f32;
}

pub trait F64Ext {
    fn abs(self) -> f64;
    fn signum(self) -> f64;
    fn floor(self) -> f64;
    fn ceil(self) -> f64;
    fn round(self) -> f64;
    fn trunc(self) -> f64;
    fn fract(self) -> f64;
    fn sqrt(self) -> f64;
    fn sin(self) -> f64;
    fn cos(self) -> f64;
    fn sin_cos(self) -> (f64, f64);
    fn tan(self) -> f64;
    fn tanh(self) -> f64;
    fn atan(self) -> f64;
    fn atan2(self, x: f64) -> f64;
    fn exp(self) -> f64;
    fn exp2(self) -> f64;
    fn ln(self) -> f64;
    fn ln_1p(self) -> f64;
    fn log10(self) -> f64;
    fn log2(self) -> f64;
    fn powf(self, exp: f64) -> f64;
    fn powi(self, exp: i32) -> f64;
    fn rem_euclid(self, rhs: f64) -> f64;
}

#[cfg(not(feature = "std"))]
const PI32: f32 = core::f32::consts::PI;
#[cfg(not(feature = "std"))]
const TAU32: f32 = core::f32::consts::TAU;
#[cfg(not(feature = "std"))]
const FRAC_PI_2_32: f32 = core::f32::consts::FRAC_PI_2;
#[cfg(not(feature = "std"))]
const LN_2_32: f32 = core::f32::consts::LN_2;
#[cfg(not(feature = "std"))]
const LOG2_E_32: f32 = core::f32::consts::LOG2_E;
#[cfg(not(feature = "std"))]
const LOG10_2_32: f32 = core::f32::consts::LOG10_2;

#[cfg(not(feature = "std"))]
const PI64: f64 = core::f64::consts::PI;
#[cfg(not(feature = "std"))]
const TAU64: f64 = core::f64::consts::TAU;
#[cfg(not(feature = "std"))]
const FRAC_PI_2_64: f64 = core::f64::consts::FRAC_PI_2;
#[cfg(not(feature = "std"))]
const LN_2_64: f64 = core::f64::consts::LN_2;
#[cfg(not(feature = "std"))]
const LOG2_E_64: f64 = core::f64::consts::LOG2_E;
#[cfg(not(feature = "std"))]
const LOG10_2_64: f64 = core::f64::consts::LOG10_2;

#[cfg(not(feature = "std"))]
#[inline]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[cfg(not(feature = "std"))]
#[inline]
fn floor_f32(x: f32) -> f32 {
    if x.is_nan() || x >= 8_388_608.0 || x <= -8_388_608.0 {
        return x;
    }
    let i = x as i32;
    let fi = i as f32;
    if x < fi { fi - 1.0 } else { fi }
}

#[cfg(not(feature = "std"))]
#[inline]
fn round_f32(x: f32) -> f32 {
    if x >= 0.0 {
        floor_f32(x + 0.5)
    } else {
        -floor_f32(-x + 0.5)
    }
}

#[cfg(not(feature = "std"))]
#[inline]
fn trunc_f32(x: f32) -> f32 {
    if x.is_nan() || x >= 8_388_608.0 || x <= -8_388_608.0 {
        return x;
    }
    (x as i32) as f32
}

#[cfg(not(feature = "std"))]
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x < 0.0 || x.is_nan() {
        return f32::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let bits = x.to_bits();
    let mut y = f32::from_bits((bits >> 1) + 0x1FBB_4000);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

#[cfg(not(feature = "std"))]
#[inline]
fn sin_f32(mut x: f32) -> f32 {
    if x.is_nan() || x.is_infinite() {
        return f32::NAN;
    }
    let div = x / TAU32;
    x -= round_f32(div) * TAU32;
    if x > FRAC_PI_2_32 {
        x = PI32 - x;
    } else if x < -FRAC_PI_2_32 {
        x = -PI32 - x;
    }
    let z = x * x;
    x * (0.999_999_94
        + z * (-0.166_666_52
            + z * (0.008_333_026 + z * (-0.000_198_074 + z * 0.000_002_602))))
}

#[cfg(not(feature = "std"))]
#[inline]
fn cos_f32(x: f32) -> f32 {
    sin_f32(x + FRAC_PI_2_32)
}

#[cfg(not(feature = "std"))]
#[inline]
fn exp2_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= -126.0 {
        return 0.0;
    }
    if x >= 127.0 {
        return f32::INFINITY;
    }
    let fl = floor_f32(x);
    let i = fl as i32;
    let f = x - fl;
    let p = 1.0
        + f * (0.693_147_2
            + f * (0.240_226_5
                + f * (0.055_504_1 + f * (0.009_618_1 + f * 0.001_333_4))));
    let scale = f32::from_bits(((i + 127) as u32) << 23);
    p * scale
}

#[cfg(not(feature = "std"))]
#[inline]
fn log2_f32(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return -f32::INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let bx = x.to_bits();
    let exp = ((bx >> 23) as i32) - 127;
    let mant = f32::from_bits((bx & 0x007F_FFFF) | 0x3F80_0000);
    let u = (mant - 1.0) / (mant + 1.0);
    let u2 = u * u;
    let ln_mant = 2.0
        * u
        * (1.0 + u2 * (0.333_333_34 + u2 * (0.2 + u2 * (0.142_857_15 + u2 * 0.111_111_11))));
    (exp as f32) + ln_mant * LOG2_E_32
}

#[cfg(not(feature = "std"))]
#[inline]
fn atan_f32_unit(x: f32) -> f32 {
    // Accurate on [0, tan(pi/12) ~ 0.267949]
    let x2 = x * x;
    x * (0.999_999_94 - x2 * (0.333_331_35 - x2 * (0.199_922_79 - x2 * 0.140_586_35)))
}

#[cfg(not(feature = "std"))]
#[inline]
fn atan_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let mut ax = abs_f32(x);
    let mut complement = false;
    if ax > 1.0 {
        ax = 1.0 / ax;
        complement = true;
    }
    const TAN_PI_12: f32 = 0.267_949_2;
    const SQRT3: f32 = 1.732_050_8;
    const FRAC_PI_6: f32 = 0.523_598_8;
    let mut res = if ax > TAN_PI_12 {
        let reduced = (SQRT3 * ax - 1.0) / (SQRT3 + ax);
        FRAC_PI_6 + atan_f32_unit(reduced)
    } else {
        atan_f32_unit(ax)
    };
    if complement {
        res = FRAC_PI_2_32 - res;
    }
    sign * res
}

impl FloatExt for f32 {
    #[inline]
    fn abs(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::abs(self)
        }
        #[cfg(not(feature = "std"))]
        {
            abs_f32(self)
        }
    }

    #[inline]
    fn signum(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::signum(self)
        }
        #[cfg(not(feature = "std"))]
        {
            if self.is_nan() {
                f32::NAN
            } else if (self.to_bits() & 0x8000_0000) != 0 {
                -1.0
            } else {
                1.0
            }
        }
    }

    #[inline]
    fn floor(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::floor(self)
        }
        #[cfg(not(feature = "std"))]
        {
            floor_f32(self)
        }
    }

    #[inline]
    fn ceil(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::ceil(self)
        }
        #[cfg(not(feature = "std"))]
        {
            -floor_f32(-self)
        }
    }

    #[inline]
    fn round(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::round(self)
        }
        #[cfg(not(feature = "std"))]
        {
            round_f32(self)
        }
    }

    #[inline]
    fn trunc(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::trunc(self)
        }
        #[cfg(not(feature = "std"))]
        {
            trunc_f32(self)
        }
    }

    #[inline]
    fn fract(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::fract(self)
        }
        #[cfg(not(feature = "std"))]
        {
            self - trunc_f32(self)
        }
    }

    #[inline]
    fn sqrt(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::sqrt(self)
        }
        #[cfg(not(feature = "std"))]
        {
            sqrt_f32(self)
        }
    }

    #[inline]
    fn cbrt(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::cbrt(self)
        }
        #[cfg(not(feature = "std"))]
        {
            if self == 0.0 || self.is_nan() || self.is_infinite() {
                return self;
            }
            let neg = self < 0.0;
            let x = abs_f32(self);
            let mut y = f32::from_bits((x.to_bits() / 3) + 0x2A51_7D40);
            y = (2.0 * y + x / (y * y)) / 3.0;
            y = (2.0 * y + x / (y * y)) / 3.0;
            y = (2.0 * y + x / (y * y)) / 3.0;
            if neg { -y } else { y }
        }
    }

    #[inline]
    fn sin(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::sin(self)
        }
        #[cfg(not(feature = "std"))]
        {
            sin_f32(self)
        }
    }

    #[inline]
    fn cos(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::cos(self)
        }
        #[cfg(not(feature = "std"))]
        {
            cos_f32(self)
        }
    }

    #[inline]
    fn sin_cos(self) -> (f32, f32) {
        #[cfg(feature = "std")]
        {
            f32::sin_cos(self)
        }
        #[cfg(not(feature = "std"))]
        {
            (sin_f32(self), cos_f32(self))
        }
    }

    #[inline]
    fn tan(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::tan(self)
        }
        #[cfg(not(feature = "std"))]
        {
            let c = cos_f32(self);
            if abs_f32(c) < 1e-12 {
                if sin_f32(self) >= 0.0 { 1e12 } else { -1e12 }
            } else {
                sin_f32(self) / c
            }
        }
    }

    #[inline]
    fn tanh(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::tanh(self)
        }
        #[cfg(not(feature = "std"))]
        {
            if self.is_nan() {
                return f32::NAN;
            }
            if self > 10.0 {
                return 1.0;
            }
            if self < -10.0 {
                return -1.0;
            }
            if self >= 0.0 {
                let e = exp2_f32(-2.0 * self * LOG2_E_32);
                (1.0 - e) / (1.0 + e)
            } else {
                let e = exp2_f32(2.0 * self * LOG2_E_32);
                (e - 1.0) / (e + 1.0)
            }
        }
    }

    #[inline]
    fn atan(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::atan(self)
        }
        #[cfg(not(feature = "std"))]
        {
            atan_f32(self)
        }
    }

    #[inline]
    fn atan2(self, x: f32) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::atan2(self, x)
        }
        #[cfg(not(feature = "std"))]
        {
            if self.is_nan() || x.is_nan() {
                return f32::NAN;
            }
            if x > 0.0 {
                atan_f32(self / x)
            } else if x < 0.0 {
                if self >= 0.0 {
                    atan_f32(self / x) + PI32
                } else {
                    atan_f32(self / x) - PI32
                }
            } else if self > 0.0 {
                FRAC_PI_2_32
            } else if self < 0.0 {
                -FRAC_PI_2_32
            } else {
                0.0
            }
        }
    }

    #[inline]
    fn exp(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::exp(self)
        }
        #[cfg(not(feature = "std"))]
        {
            exp2_f32(self * LOG2_E_32)
        }
    }

    #[inline]
    fn exp2(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::exp2(self)
        }
        #[cfg(not(feature = "std"))]
        {
            exp2_f32(self)
        }
    }

    #[inline]
    fn ln(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::ln(self)
        }
        #[cfg(not(feature = "std"))]
        {
            log2_f32(self) * LN_2_32
        }
    }

    #[inline]
    fn ln_1p(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::ln_1p(self)
        }
        #[cfg(not(feature = "std"))]
        {
            if abs_f32(self) < 1e-4 {
                self - 0.5 * self * self
            } else {
                log2_f32(1.0 + self) * LN_2_32
            }
        }
    }

    #[inline]
    fn log10(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::log10(self)
        }
        #[cfg(not(feature = "std"))]
        {
            log2_f32(self) * LOG10_2_32
        }
    }

    #[inline]
    fn log2(self) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::log2(self)
        }
        #[cfg(not(feature = "std"))]
        {
            log2_f32(self)
        }
    }

    #[inline]
    fn powf(self, exp: f32) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::powf(self, exp)
        }
        #[cfg(not(feature = "std"))]
        {
            if exp == 0.0 {
                return 1.0;
            }
            if self == 0.0 {
                return if exp > 0.0 { 0.0 } else { f32::INFINITY };
            }
            if self < 0.0 {
                let int_exp = round_f32(exp);
                if abs_f32(exp - int_exp) < 1e-6 {
                    let p = exp2_f32(exp * log2_f32(abs_f32(self)));
                    return if (int_exp as i32) % 2 != 0 { -p } else { p };
                }
                return f32::NAN;
            }
            exp2_f32(exp * log2_f32(self))
        }
    }

    #[inline]
    fn powi(self, exp: i32) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::powi(self, exp)
        }
        #[cfg(not(feature = "std"))]
        {
            if exp == 0 {
                return 1.0;
            }
            let neg = exp < 0;
            let mut n = exp.unsigned_abs();
            let mut base = self;
            let mut acc = 1.0_f32;
            while n > 0 {
                if (n & 1) != 0 {
                    acc *= base;
                }
                n >>= 1;
                if n > 0 {
                    base *= base;
                }
            }
            if neg { 1.0 / acc } else { acc }
        }
    }

    #[inline]
    fn rem_euclid(self, rhs: f32) -> f32 {
        #[cfg(feature = "std")]
        {
            f32::rem_euclid(self, rhs)
        }
        #[cfg(not(feature = "std"))]
        {
            let r = self % rhs;
            if r < 0.0 {
                r + abs_f32(rhs)
            } else {
                r
            }
        }
    }
}

// ============================================================================
// f64 implementations
// ============================================================================

#[cfg(not(feature = "std"))]
#[inline]
fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

#[cfg(not(feature = "std"))]
#[inline]
fn floor_f64(x: f64) -> f64 {
    if x.is_nan() || x >= 4_503_599_627_370_496.0 || x <= -4_503_599_627_370_496.0 {
        return x;
    }
    let i = x as i64;
    let fi = i as f64;
    if x < fi { fi - 1.0 } else { fi }
}

#[cfg(not(feature = "std"))]
#[inline]
fn round_f64(x: f64) -> f64 {
    if x >= 0.0 {
        floor_f64(x + 0.5)
    } else {
        -floor_f64(-x + 0.5)
    }
}

#[cfg(not(feature = "std"))]
#[inline]
fn trunc_f64(x: f64) -> f64 {
    if x.is_nan() || x >= 4_503_599_627_370_496.0 || x <= -4_503_599_627_370_496.0 {
        return x;
    }
    (x as i64) as f64
}

#[cfg(not(feature = "std"))]
#[inline]
fn sqrt_f64(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let bits = x.to_bits();
    let mut y = f64::from_bits((bits >> 1) + 0x1FF8_0000_0000_0000);
    for _ in 0..5 {
        y = 0.5 * (y + x / y);
    }
    y
}

#[cfg(not(feature = "std"))]
#[inline]
fn sin_f64(mut x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let div = x / TAU64;
    x -= round_f64(div) * TAU64;
    if x > FRAC_PI_2_64 {
        x = PI64 - x;
    } else if x < -FRAC_PI_2_64 {
        x = -PI64 - x;
    }
    let z = x * x;
    x * (1.0
        + z * (-1.0 / 6.0
            + z * (1.0 / 120.0
                + z * (-1.0 / 5040.0
                    + z * (1.0 / 362_880.0
                        + z * (-1.0 / 39_916_800.0 + z * (1.0 / 6_227_020_800.0)))))))
}

#[cfg(not(feature = "std"))]
#[inline]
fn cos_f64(x: f64) -> f64 {
    sin_f64(x + FRAC_PI_2_64)
}

#[cfg(not(feature = "std"))]
#[inline]
fn exp2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= -1022.0 {
        return 0.0;
    }
    if x >= 1023.0 {
        return f64::INFINITY;
    }
    let fl = floor_f64(x);
    let i = fl as i64;
    let f = x - fl;
    let lf = f * LN_2_64;
    let p = 1.0
        + lf * (1.0
            + lf * (0.5
                + lf * (1.0 / 6.0
                    + lf * (1.0 / 24.0
                        + lf * (1.0 / 120.0
                            + lf * (1.0 / 720.0 + lf * (1.0 / 5040.0)))))));
    let scale = f64::from_bits(((i + 1023) as u64) << 52);
    p * scale
}

#[cfg(not(feature = "std"))]
#[inline]
fn log2_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return -f64::INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let bx = x.to_bits();
    let exp = ((bx >> 52) as i64) - 1023;
    let mant = f64::from_bits((bx & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    let u = (mant - 1.0) / (mant + 1.0);
    let u2 = u * u;
    let ln_mant = 2.0
        * u
        * (1.0
            + u2 * (1.0 / 3.0
                + u2 * (1.0 / 5.0
                    + u2 * (1.0 / 7.0
                        + u2 * (1.0 / 9.0 + u2 * (1.0 / 11.0 + u2 * (1.0 / 13.0)))))));
    (exp as f64) + ln_mant * LOG2_E_64
}

#[cfg(not(feature = "std"))]
#[inline]
fn atan_f64_unit(x: f64) -> f64 {
    let x2 = x * x;
    x * (1.0
        - x2 * (1.0 / 3.0
            - x2 * (1.0 / 5.0
                - x2 * (1.0 / 7.0 - x2 * (1.0 / 9.0 - x2 * (1.0 / 11.0))))))
}

#[cfg(not(feature = "std"))]
#[inline]
fn atan_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let mut ax = abs_f64(x);
    let mut complement = false;
    if ax > 1.0 {
        ax = 1.0 / ax;
        complement = true;
    }
    const TAN_PI_12: f64 = 0.267_949_192_431_122_7;
    const SQRT3: f64 = 1.732_050_807_568_877_2;
    const FRAC_PI_6: f64 = 0.523_598_775_598_298_9;
    let mut res = if ax > TAN_PI_12 {
        let reduced = (SQRT3 * ax - 1.0) / (SQRT3 + ax);
        FRAC_PI_6 + atan_f64_unit(reduced)
    } else {
        atan_f64_unit(ax)
    };
    if complement {
        res = FRAC_PI_2_64 - res;
    }
    sign * res
}

impl F64Ext for f64 {
    #[inline]
    fn abs(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::abs(self)
        }
        #[cfg(not(feature = "std"))]
        {
            abs_f64(self)
        }
    }

    #[inline]
    fn signum(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::signum(self)
        }
        #[cfg(not(feature = "std"))]
        {
            if self.is_nan() {
                f64::NAN
            } else if (self.to_bits() & 0x8000_0000_0000_0000) != 0 {
                -1.0
            } else {
                1.0
            }
        }
    }

    #[inline]
    fn floor(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::floor(self)
        }
        #[cfg(not(feature = "std"))]
        {
            floor_f64(self)
        }
    }

    #[inline]
    fn ceil(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::ceil(self)
        }
        #[cfg(not(feature = "std"))]
        {
            -floor_f64(-self)
        }
    }

    #[inline]
    fn round(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::round(self)
        }
        #[cfg(not(feature = "std"))]
        {
            round_f64(self)
        }
    }

    #[inline]
    fn trunc(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::trunc(self)
        }
        #[cfg(not(feature = "std"))]
        {
            trunc_f64(self)
        }
    }

    #[inline]
    fn fract(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::fract(self)
        }
        #[cfg(not(feature = "std"))]
        {
            self - trunc_f64(self)
        }
    }

    #[inline]
    fn sqrt(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::sqrt(self)
        }
        #[cfg(not(feature = "std"))]
        {
            sqrt_f64(self)
        }
    }

    #[inline]
    fn sin(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::sin(self)
        }
        #[cfg(not(feature = "std"))]
        {
            sin_f64(self)
        }
    }

    #[inline]
    fn cos(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::cos(self)
        }
        #[cfg(not(feature = "std"))]
        {
            cos_f64(self)
        }
    }

    #[inline]
    fn sin_cos(self) -> (f64, f64) {
        #[cfg(feature = "std")]
        {
            f64::sin_cos(self)
        }
        #[cfg(not(feature = "std"))]
        {
            (sin_f64(self), cos_f64(self))
        }
    }

    #[inline]
    fn tan(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::tan(self)
        }
        #[cfg(not(feature = "std"))]
        {
            let c = cos_f64(self);
            if abs_f64(c) < 1e-15 {
                if sin_f64(self) >= 0.0 { 1e15 } else { -1e15 }
            } else {
                sin_f64(self) / c
            }
        }
    }

    #[inline]
    fn tanh(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::tanh(self)
        }
        #[cfg(not(feature = "std"))]
        {
            if self.is_nan() {
                return f64::NAN;
            }
            if self > 20.0 {
                return 1.0;
            }
            if self < -20.0 {
                return -1.0;
            }
            if self >= 0.0 {
                let e = exp2_f64(-2.0 * self * LOG2_E_64);
                (1.0 - e) / (1.0 + e)
            } else {
                let e = exp2_f64(2.0 * self * LOG2_E_64);
                (e - 1.0) / (e + 1.0)
            }
        }
    }

    #[inline]
    fn atan(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::atan(self)
        }
        #[cfg(not(feature = "std"))]
        {
            atan_f64(self)
        }
    }

    #[inline]
    fn atan2(self, x: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::atan2(self, x)
        }
        #[cfg(not(feature = "std"))]
        {
            if self.is_nan() || x.is_nan() {
                return f64::NAN;
            }
            if x > 0.0 {
                atan_f64(self / x)
            } else if x < 0.0 {
                if self >= 0.0 {
                    atan_f64(self / x) + PI64
                } else {
                    atan_f64(self / x) - PI64
                }
            } else if self > 0.0 {
                FRAC_PI_2_64
            } else if self < 0.0 {
                -FRAC_PI_2_64
            } else {
                0.0
            }
        }
    }

    #[inline]
    fn exp(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::exp(self)
        }
        #[cfg(not(feature = "std"))]
        {
            exp2_f64(self * LOG2_E_64)
        }
    }

    #[inline]
    fn exp2(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::exp2(self)
        }
        #[cfg(not(feature = "std"))]
        {
            exp2_f64(self)
        }
    }

    #[inline]
    fn ln(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::ln(self)
        }
        #[cfg(not(feature = "std"))]
        {
            log2_f64(self) * LN_2_64
        }
    }

    #[inline]
    fn ln_1p(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::ln_1p(self)
        }
        #[cfg(not(feature = "std"))]
        {
            if abs_f64(self) < 1e-7 {
                self - 0.5 * self * self
            } else {
                log2_f64(1.0 + self) * LN_2_64
            }
        }
    }

    #[inline]
    fn log10(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::log10(self)
        }
        #[cfg(not(feature = "std"))]
        {
            log2_f64(self) * LOG10_2_64
        }
    }

    #[inline]
    fn log2(self) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::log2(self)
        }
        #[cfg(not(feature = "std"))]
        {
            log2_f64(self)
        }
    }

    #[inline]
    fn powf(self, exp: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::powf(self, exp)
        }
        #[cfg(not(feature = "std"))]
        {
            if exp == 0.0 {
                return 1.0;
            }
            if self == 0.0 {
                return if exp > 0.0 { 0.0 } else { f64::INFINITY };
            }
            if self < 0.0 {
                let int_exp = round_f64(exp);
                if abs_f64(exp - int_exp) < 1e-12 {
                    let p = exp2_f64(exp * log2_f64(abs_f64(self)));
                    return if (int_exp as i64) % 2 != 0 { -p } else { p };
                }
                return f64::NAN;
            }
            exp2_f64(exp * log2_f64(self))
        }
    }

    #[inline]
    fn powi(self, exp: i32) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::powi(self, exp)
        }
        #[cfg(not(feature = "std"))]
        {
            if exp == 0 {
                return 1.0;
            }
            let neg = exp < 0;
            let mut n = exp.unsigned_abs();
            let mut base = self;
            let mut acc = 1.0_f64;
            while n > 0 {
                if (n & 1) != 0 {
                    acc *= base;
                }
                n >>= 1;
                if n > 0 {
                    base *= base;
                }
            }
            if neg { 1.0 / acc } else { acc }
        }
    }

    #[inline]
    fn rem_euclid(self, rhs: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            f64::rem_euclid(self, rhs)
        }
        #[cfg(not(feature = "std"))]
        {
            let r = self % rhs;
            if r < 0.0 {
                r + abs_f64(rhs)
            } else {
                r
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atan2_propagates_nan() {
        assert!(FloatExt::atan2(f32::NAN, f32::NAN).is_nan());
        assert!(FloatExt::atan2(1.0_f32, f32::NAN).is_nan());
        assert!(FloatExt::atan2(f32::NAN, 1.0_f32).is_nan());
        assert!(F64Ext::atan2(f64::NAN, f64::NAN).is_nan());
        assert!(F64Ext::atan2(1.0_f64, f64::NAN).is_nan());
        assert!(F64Ext::atan2(f64::NAN, 1.0_f64).is_nan());
    }
}
