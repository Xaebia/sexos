// SPDX-License-Identifier: GPL-3.0-only
//! `<math.h>` over the `libm` crate (musl's maths in Rust).
//!
//! In the SexOS C/C++ sysroot headers (SysV x86-64 ABI), `long double` is the
//! 80-bit x87 extended type (16 bytes on stack for arguments, returned in `%st(0)`).
//! Every `*l` math entry point adapts the SysV x86-64 `long double` ABI to `libm`
//! and returns in `%st(0)` (never reading/writing `%xmm0` for `long double`).
use crate::{c_int, c_long};

#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
macro_rules! one { ($($n:ident $f:ident $nl:ident),*) => { $(
    #[no_mangle] pub extern "C" fn $n(x: f64) -> f64 { libm::$n(x) }
    #[no_mangle] pub extern "C" fn $f(x: f32) -> f32 { libm::$f(x) }
    #[unsafe(naked)]
    #[no_mangle]
    pub unsafe extern "C" fn $nl() {
        core::arch::naked_asm!(
            "fld tbyte ptr [rsp + 8]",
            "sub rsp, 8",
            "fstp qword ptr [rsp]",
            "movsd xmm0, qword ptr [rsp]",
            "call {func}",
            "movsd qword ptr [rsp], xmm0",
            "fld qword ptr [rsp]",
            "add rsp, 8",
            "ret",
            func = sym $n,
        );
    }
)* } }

#[cfg(not(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit"))))]
macro_rules! one { ($($n:ident $f:ident $nl:ident),*) => { $(
    #[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn $n(x: f64) -> f64 { libm::$n(x) }
    #[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn $f(x: f32) -> f32 { libm::$f(x) }
    #[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn $nl(x: f64) -> f64 { libm::$n(x) }
)* } }

#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
macro_rules! two { ($($n:ident $f:ident $nl:ident),*) => { $(
    #[no_mangle] pub extern "C" fn $n(x: f64, y: f64) -> f64 { libm::$n(x, y) }
    #[no_mangle] pub extern "C" fn $f(x: f32, y: f32) -> f32 { libm::$f(x, y) }
    #[unsafe(naked)]
    #[no_mangle]
    pub unsafe extern "C" fn $nl() {
        core::arch::naked_asm!(
            "fld tbyte ptr [rsp + 8]",
            "fld tbyte ptr [rsp + 24]",
            "sub rsp, 24",
            "fstp qword ptr [rsp + 8]",
            "fstp qword ptr [rsp]",
            "movsd xmm0, qword ptr [rsp]",
            "movsd xmm1, qword ptr [rsp + 8]",
            "call {func}",
            "movsd qword ptr [rsp], xmm0",
            "fld qword ptr [rsp]",
            "add rsp, 24",
            "ret",
            func = sym $n,
        );
    }
)* } }

#[cfg(not(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit"))))]
macro_rules! two { ($($n:ident $f:ident $nl:ident),*) => { $(
    #[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn $n(x: f64, y: f64) -> f64 { libm::$n(x, y) }
    #[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn $f(x: f32, y: f32) -> f32 { libm::$f(x, y) }
    #[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn $nl(x: f64, y: f64) -> f64 { libm::$n(x, y) }
)* } }

one!(acos acosf acosl, acosh acoshf acoshl, asinh asinhf asinhl, atanh atanhf atanhl, asin asinf asinl, atan atanf atanl, cos cosf cosl, cosh coshf coshl, sin sinf sinl, sinh sinhf sinhl, tan tanf tanl, tanh tanhf tanhl, exp expf expl, exp2 exp2f exp2l, expm1 expm1f expm1l, log logf logl, log10 log10f log10l, log2 log2f log2l, log1p log1pf log1pl, sqrt sqrtf sqrtl, cbrt cbrtf cbrtl, ceil ceilf ceill, floor floorf floorl, round roundf roundl, trunc truncf truncl, rint rintf rintl, fabs fabsf fabsl, erf erff erfl, erfc erfcf erfcl, tgamma tgammaf tgammal, lgamma lgammaf lgammal);
two!(atan2 atan2f atan2l, pow powf powl, fmod fmodf fmodl, hypot hypotf hypotl, copysign copysignf copysignl, fmin fminf fminl, fmax fmaxf fmaxl, fdim fdimf fdiml, remainder remainderf remainderl, nextafter nextafterf nextafterl);

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn ldexp(x: f64, e: c_int) -> f64 { libm::ldexp(x, e) }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn ldexpf(x: f32, e: c_int) -> f32 { libm::ldexpf(x, e) }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn scalbn(x: f64, e: c_int) -> f64 { libm::scalbn(x, e) }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn scalbnf(x: f32, e: c_int) -> f32 { libm::scalbnf(x, e) }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub unsafe extern "C" fn frexp(x: f64, e: *mut c_int) -> f64 { let (m, k) = libm::frexp(x); unsafe { *e = k }; m }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub unsafe extern "C" fn frexpf(x: f32, e: *mut c_int) -> f32 { let (m, k) = libm::frexpf(x); unsafe { *e = k }; m }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub unsafe extern "C" fn modf(x: f64, i: *mut f64) -> f64 { let (f, n) = libm::modf(x); unsafe { *i = n }; f }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn lrint(x: f64) -> c_long { libm::rint(x) as c_long }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn lrintf(x: f32) -> c_long { libm::rintf(x) as c_long }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn llrint(x: f64) -> i64 { libm::rint(x) as i64 }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn llrintf(x: f32) -> i64 { libm::rintf(x) as i64 }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn lround(x: f64) -> c_long { libm::round(x) as c_long }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn llround(x: f64) -> i64 { libm::round(x) as i64 }

#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
mod x87_extra {
    use super::*;
    macro_rules! ld_int {
        ($nl:ident, $d:ident) => {
            #[unsafe(naked)]
            #[no_mangle]
            pub unsafe extern "C" fn $nl() {
                core::arch::naked_asm!(
                    "fld tbyte ptr [rsp + 8]",
                    "sub rsp, 8",
                    "fstp qword ptr [rsp]",
                    "movsd xmm0, qword ptr [rsp]",
                    "call {func}",
                    "movsd qword ptr [rsp], xmm0",
                    "fld qword ptr [rsp]",
                    "add rsp, 8",
                    "ret",
                    func = sym $d,
                );
            }
        };
    }
    macro_rules! ld_to_int {
        ($nl:ident, $d:ident) => {
            #[unsafe(naked)]
            #[no_mangle]
            pub unsafe extern "C" fn $nl() {
                core::arch::naked_asm!(
                    "fld tbyte ptr [rsp + 8]",
                    "sub rsp, 8",
                    "fstp qword ptr [rsp]",
                    "movsd xmm0, qword ptr [rsp]",
                    "add rsp, 8",
                    "jmp {func}",
                    func = sym $d,
                );
            }
        };
    }
    ld_int!(ldexpl, ldexp);
    ld_int!(scalbnl, scalbn);
    ld_int!(nearbyintl, rint);
    ld_to_int!(lrintl, lrint);
    ld_to_int!(llrintl, llrint);
    ld_to_int!(lroundl, lround);
    ld_to_int!(llroundl, llround);
}

/// musl's classification numbers: FP_NAN 0, FP_INFINITE 1, FP_ZERO 2, FP_SUBNORMAL 3, FP_NORMAL 4.
fn classify(bits: u64, exp_bits: u32, mant_bits: u32) -> c_int {
    let exp = (bits >> mant_bits) & ((1 << exp_bits) - 1);
    let mant = bits & ((1u64 << mant_bits) - 1);
    match (exp, mant) {
        (0, 0) => 2,
        (0, _) => 3,
        (e, 0) if e == (1 << exp_bits) - 1 => 1,
        (e, _) if e == (1 << exp_bits) - 1 => 0,
        _ => 4,
    }
}

/// Classifies an 80-bit x87 extended `long double` stored in a 16-byte SysV slot.
#[cfg(any(test, all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit"))))]
pub(crate) fn classify_x87(bytes: &[u8; 16]) -> c_int {
    let sig = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let exp = u16::from_le_bytes([bytes[8], bytes[9]]) & 0x7fff;
    let int_bit = sig >> 63;
    let frac = sig & ((1u64 << 63) - 1);
    match (exp, int_bit, frac) {
        (0, 0, 0) => 2,       // FP_ZERO
        (0, _, _) => 3,       // FP_SUBNORMAL (and pseudo-denormal)
        (0x7fff, 1, 0) => 1,  // FP_INFINITE
        (0x7fff, _, _) => 0,  // FP_NAN
        (_, 0, _) => 0,       // unnormal -> NaN
        _ => 4,               // FP_NORMAL
    }
}

#[cfg(test)]
pub(crate) fn signbit_x87(bytes: &[u8; 16]) -> c_int {
    ((bytes[9] >> 7) & 1) as c_int
}

#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
extern "C" fn classify_x87_ptr(ptr: *const [u8; 16]) -> c_int {
    classify_x87(unsafe { &*ptr })
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn __fpclassify(x: f64) -> c_int { classify(x.to_bits(), 11, 52) }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn __fpclassifyf(x: f32) -> c_int { classify(x.to_bits() as u64, 8, 23) }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn __signbit(x: f64) -> c_int { x.is_sign_negative() as c_int }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn __signbitf(x: f32) -> c_int { x.is_sign_negative() as c_int }

#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
#[unsafe(naked)]
#[no_mangle]
pub unsafe extern "C" fn __fpclassifyl() -> c_int {
    core::arch::naked_asm!(
        "lea rdi, [rsp + 8]",
        "jmp {func}",
        func = sym classify_x87_ptr,
    );
}

#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
#[unsafe(naked)]
#[no_mangle]
pub unsafe extern "C" fn __signbitl() -> c_int {
    core::arch::naked_asm!(
        "movzx eax, word ptr [rsp + 16]",
        "shr eax, 15",
        "ret",
    );
}

#[cfg(not(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit"))))]
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn __fpclassifyl(x: f64) -> c_int { classify(x.to_bits(), 11, 52) }
#[cfg(not(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit"))))]
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] pub extern "C" fn __signbitl(x: f64) -> c_int { x.is_sign_negative() as c_int }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn classification_and_rounding() {
        assert_eq!(__fpclassify(0.0), 2);
        assert_eq!(__fpclassify(f64::MIN_POSITIVE / 2.0), 3);
        assert_eq!(__fpclassify(1.0), 4);
        assert_eq!(__fpclassify(f64::INFINITY), 1);
        assert_eq!(__fpclassify(f64::NAN), 0);
        assert_eq!(__fpclassifyf(f32::NAN), 0);
        assert_eq!(lrint(2.5), 2, "round half to even");
        assert_eq!(llrint(-3.5), -4);
        assert!((pow(2.0, 10.0) - 1024.0).abs() < 1e-9);
        let mut e = 0;
        assert_eq!(unsafe { frexp(8.0, &mut e) }, 0.5);
        assert_eq!(e, 4);
    }

    #[test]
    fn x87_long_double_classify_and_signbit() {
        let pos_zero = [0u8; 16];
        let mut neg_zero = [0u8; 16];
        neg_zero[9] = 0x80;
        assert_eq!(classify_x87(&pos_zero), 2);
        assert_eq!(classify_x87(&neg_zero), 2);
        assert_eq!(signbit_x87(&pos_zero), 0);
        assert_eq!(signbit_x87(&neg_zero), 1);

        // 1.0L in x87: sig = 0x8000_0000_0000_0000, exp = 0x3fff
        let mut one = [0u8; 16];
        one[7] = 0x80;
        one[8..10].copy_from_slice(&0x3fffu16.to_le_bytes());
        assert_eq!(classify_x87(&one), 4);
        assert_eq!(signbit_x87(&one), 0);

        // -infL: sig = 0x8000_0000_0000_0000, exp = 0xffff
        let mut neg_inf = one;
        neg_inf[8..10].copy_from_slice(&0xffffu16.to_le_bytes());
        assert_eq!(classify_x87(&neg_inf), 1);
        assert_eq!(signbit_x87(&neg_inf), 1);

        // qNaNL: sig = 0xc000_0000_0000_0000, exp = 0x7fff
        let mut qnan = [0u8; 16];
        qnan[7] = 0xc0;
        qnan[8..10].copy_from_slice(&0x7fffu16.to_le_bytes());
        assert_eq!(classify_x87(&qnan), 0);

        // subnormalL: sig = 1, exp = 0
        let mut sub = [0u8; 16];
        sub[0] = 1;
        assert_eq!(classify_x87(&sub), 3);
    }
}

