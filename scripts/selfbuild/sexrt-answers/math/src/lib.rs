// SPDX-License-Identifier: GPL-3.0-only
//! `nearbyint` and `nearbyintf` for a std program that links no C library.
//!
//! The second member of `libsexrt_answers.a` (see the alloc member for why): pxfm
//! names the two in code that the image build's compiler drops and the compiler on
//! SexOS keeps. Round to an integer in the current rounding direction, which on SexOS
//! is always to nearest, ties to even: adding and taking away 2^52 (2^23) does that.
#![no_std]

#[cfg_attr(not(test), no_mangle)]
pub extern "C" fn nearbyint(x: f64) -> f64 {
    const SIGN: u64 = 1 << 63;
    const WHOLE: f64 = 4_503_599_627_370_496.0; // 2^52: from here up every value is whole
    let size = f64::from_bits(x.to_bits() & !SIGN);
    if !(size < WHOLE) {
        return x; // whole already, infinite, or not a number
    }
    let rounded = (size + WHOLE) - WHOLE;
    f64::from_bits(rounded.to_bits() | (x.to_bits() & SIGN))
}

#[cfg_attr(not(test), no_mangle)]
pub extern "C" fn nearbyintf(x: f32) -> f32 {
    const SIGN: u32 = 1 << 31;
    const WHOLE: f32 = 8_388_608.0; // 2^23
    let size = f32::from_bits(x.to_bits() & !SIGN);
    if !(size < WHOLE) {
        return x;
    }
    let rounded = (size + WHOLE) - WHOLE;
    f32::from_bits(rounded.to_bits() | (x.to_bits() & SIGN))
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    #[test]
    fn ties_go_to_even_and_signs_stay() {
        for (x, want) in [(0.5, 0.0), (1.5, 2.0), (2.5, 2.0), (-2.5, -2.0), (2.4, 2.0), (2.6, 3.0), (-0.2, -0.0), (1e300, 1e300)] {
            assert_eq!(nearbyint(x).to_bits(), f64::to_bits(want), "{x}");
            assert_eq!(nearbyintf(x as f32).to_bits(), f32::to_bits(want as f32), "{x}");
        }
        assert!(nearbyint(f64::NAN).is_nan() && nearbyintf(f32::NAN).is_nan());
        assert_eq!(nearbyint(f64::NEG_INFINITY), f64::NEG_INFINITY);
        // Against the machine's own rounding, over a spread of values.
        let mut x = -1000.37_f64;
        while x < 1000.0 {
            assert_eq!(nearbyint(x), x.round_ties_even(), "{x}");
            assert_eq!(nearbyintf(x as f32), (x as f32).round_ties_even(), "{x}");
            x += 0.173;
        }
    }
}
