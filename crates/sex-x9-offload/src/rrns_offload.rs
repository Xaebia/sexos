//! Redundant Residue Number System (RRNS) Sharded Matrix Offload (`rrns_offload`).
//!
//! Enables thin SexOS clients to split high-precision INT8-quantized matrix
//! computations (aligned with Ozaki Scheme II / `ozaki_rns`) across local CPU
//! and multiple authenticated LAN `X9` peers (`rtx3070` workstations and server
//! pods) using [`crate::X9OffloadScheduler`], with single-peer fault isolation,
//! Byzantine residue detection, peer lease quarantine/revocation, and graceful
//! anytime precision degradation under deadline.
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, and `+soft-float` safe:
//! all planning, routing, CRT/Garner math, and IEEE-754 bit packing use pure
//! integer arithmetic.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use crate::{
    ActiveLeaseRecord, ComputeWorkload, ExecutionTarget, FallbackAction, LanPeerNode,
    OffloadLease, OffloadPolicy, PeerRefusalReason, X9OffloadScheduler,
};

/// Canonical alias matching `X9` workload descriptors.
pub type WorkloadKind = ComputeWorkload;
/// Canonical alias matching `X9` peer capability descriptors.
pub type PeerCapabilities = LanPeerNode;
/// Canonical alias matching `X9` attenuated capability leases.
pub type CapabilityLease = OffloadLease;
/// Canonical peer identifier type in `X9`.
pub type PeerId = u64;

/// Maximum total moduli supported per RRNS offload schedule (`k_info + r <= 20`).
pub const MAX_MODULI: usize = 20;

/// Maximum number of redundant RRNS check moduli supported per schedule (`2 <= r <= 8`).
pub const MAX_CHECK_MODULI: usize = 8;

/// Maximum single RNS modulus fitting signed symmetric `i8` residues `[-127, 127]`.
pub const MAX_MODULUS_U8: u8 = 255;

/// IEEE-754 binary32 (FP32) significand precision in bits.
pub const FP32_MANTISSA_BITS: u32 = 24;

/// IEEE-754 binary64 (FP64) significand precision in bits.
pub const FP64_MANTISSA_BITS: u32 = 53;

/// All 54 primes in `[2, 255]`, enabling O(1) `u64` bitmask pairwise-coprimality checks.
const PRIMES_LE_255: [u8; 54] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
    97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191,
    193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251,
];

const fn build_prime_masks() -> [u64; 256] {
    let mut masks = [0u64; 256];
    let mut m = 2usize;
    while m < 256 {
        let mut mask = 0u64;
        let mut i = 0usize;
        while i < PRIMES_LE_255.len() {
            if m % (PRIMES_LE_255[i] as usize) == 0 {
                mask |= 1u64 << i;
            }
            i += 1;
        }
        masks[m] = mask;
        m += 1;
    }
    masks
}

const fn build_is_prime() -> [bool; 256] {
    let mut table = [false; 256];
    let mut i = 0usize;
    while i < PRIMES_LE_255.len() {
        table[PRIMES_LE_255[i] as usize] = true;
        i += 1;
    }
    table
}

const PRIME_MASKS: [u64; 256] = build_prime_masks();
const IS_PRIME: [bool; 256] = build_is_prime();

/// Precomputed combinatorially optimal RRNS schedules in `[2, 255]` with `r = 2`
/// check moduli (`k_info = 1..=18`, total `n = k_info + 2`).
const OPT_255_R2: [[u8; MAX_MODULI]; MAX_MODULI - 2] = [
    [255, 254, 253, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [255, 254, 253, 251, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [255, 254, 253, 251, 247, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 245, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 245, 241, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 245, 241, 239, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 245, 241, 239, 233, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 245, 241, 239, 233, 229, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 245, 241, 239, 233, 229, 227, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 245, 241, 239, 233, 229, 227, 223, 0, 0, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 245, 241, 239, 233, 229, 227, 223, 211, 0, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 0, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 0, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 0, 0, 0, 0],
    [254, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193, 0, 0, 0],
    [254, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 0, 0],
    [254, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 0],
    [254, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179],
];

// ---------------------------------------------------------------------------
// Error Type
// ---------------------------------------------------------------------------

/// Errors produced by RRNS modulus planning, shard scheduling, or CRT recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RrnsError {
    InvalidKMax,
    InvalidModulusCount,
    InsufficientRedundancy,
    ModulusExceedsI32Bound,
    ModuliNotDescending,
    ModuliNotPairwiseCoprime,
    PrecisionUnreachable,
    Overflow256,
    OverflowI128,
    InvalidDimension,
    BufferTooSmall { need: usize, have: usize },
    NonFiniteFloatBits,
    UncorrectableFault {
        surviving_shards: usize,
        required_shards: usize,
    },
    InvalidShardIndex,
    InvalidShardState,
    MismatchedPlan,
}

// ---------------------------------------------------------------------------
// Stack-Only 256-Bit Unsigned Integer (`U256`) & Pure-Integer IEEE-754 Helpers
// ---------------------------------------------------------------------------

/// Little-endian 256-bit unsigned integer (`[u64; 4]`) on the stack.
/// Exactly represents products of up to 20+ moduli `<= 255` (`255^20 < 2^160`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct U256 {
    pub limbs: [u64; 4],
}

impl U256 {
    pub const ZERO: Self = Self { limbs: [0; 4] };
    pub const ONE: Self = Self { limbs: [1, 0, 0, 0] };

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self { limbs: [v, 0, 0, 0] }
    }

    #[inline]
    pub const fn from_u128(v: u128) -> Self {
        Self {
            limbs: [v as u64, (v >> 64) as u64, 0, 0],
        }
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.limbs[0] == 0 && self.limbs[1] == 0 && self.limbs[2] == 0 && self.limbs[3] == 0
    }

    #[inline]
    pub const fn low_u64(self) -> u64 {
        self.limbs[0]
    }

    #[inline]
    pub const fn to_u128(self) -> Option<u128> {
        if self.limbs[2] != 0 || self.limbs[3] != 0 {
            None
        } else {
            Some((self.limbs[0] as u128) | ((self.limbs[1] as u128) << 64))
        }
    }

    /// Exact minimum bit width (`0` for `0`, `1..=256` otherwise).
    pub const fn bit_len(self) -> u32 {
        if self.limbs[3] != 0 {
            256 - self.limbs[3].leading_zeros()
        } else if self.limbs[2] != 0 {
            192 - self.limbs[2].leading_zeros()
        } else if self.limbs[1] != 0 {
            128 - self.limbs[1].leading_zeros()
        } else {
            64 - self.limbs[0].leading_zeros()
        }
    }

    #[inline]
    pub fn cmp_u256(self, other: Self) -> core::cmp::Ordering {
        for i in (0..4).rev() {
            if self.limbs[i] != other.limbs[i] {
                return self.limbs[i].cmp(&other.limbs[i]);
            }
        }
        core::cmp::Ordering::Equal
    }

    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        let mut out = [0u64; 4];
        let mut carry: u128 = 0;
        for i in 0..4 {
            let sum = (self.limbs[i] as u128) + (rhs.limbs[i] as u128) + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
        }
        if carry != 0 {
            None
        } else {
            Some(Self { limbs: out })
        }
    }

    pub fn checked_sub(self, rhs: Self) -> Option<Self> {
        let mut out = [0u64; 4];
        let mut borrow: u128 = 0;
        for i in 0..4 {
            let lhs_i = self.limbs[i] as u128;
            let rhs_i = (rhs.limbs[i] as u128) + borrow;
            if lhs_i >= rhs_i {
                out[i] = (lhs_i - rhs_i) as u64;
                borrow = 0;
            } else {
                out[i] = ((1u128 << 64) + lhs_i - rhs_i) as u64;
                borrow = 1;
            }
        }
        if borrow != 0 {
            None
        } else {
            Some(Self { limbs: out })
        }
    }

    pub fn checked_shl(self, bits: u32) -> Option<Self> {
        if self.is_zero() {
            return Some(Self::ZERO);
        }
        if self.bit_len() + bits > 256 {
            return None;
        }
        let word_shift = (bits / 64) as usize;
        let bit_shift = bits % 64;
        let mut out = [0u64; 4];
        if bit_shift == 0 {
            out[word_shift..4].copy_from_slice(&self.limbs[..(4 - word_shift)]);
        } else {
            let inv = 64 - bit_shift;
            for (dst_idx, out_slot) in out.iter_mut().enumerate().skip(word_shift) {
                let src = dst_idx - word_shift;
                let lo = self.limbs[src] << bit_shift;
                let hi = if src > 0 { self.limbs[src - 1] >> inv } else { 0 };
                *out_slot = lo | hi;
            }
        }
        Some(Self { limbs: out })
    }

    pub fn shr(self, bits: u32) -> Self {
        if bits >= 256 {
            return Self::ZERO;
        }
        let word_shift = (bits / 64) as usize;
        let bit_shift = bits % 64;
        let mut out = [0u64; 4];
        if bit_shift == 0 {
            out[..(4 - word_shift)].copy_from_slice(&self.limbs[word_shift..4]);
        } else {
            let inv = 64 - bit_shift;
            for (i, out_slot) in out.iter_mut().enumerate().take(4 - word_shift) {
                let src = i + word_shift;
                let lo = self.limbs[src] >> bit_shift;
                let hi = if src + 1 < 4 {
                    self.limbs[src + 1] << inv
                } else {
                    0
                };
                *out_slot = lo | hi;
            }
        }
        Self { limbs: out }
    }

    #[inline]
    pub fn bit(self, idx: u32) -> bool {
        if idx >= 256 {
            return false;
        }
        ((self.limbs[(idx / 64) as usize] >> (idx % 64)) & 1) != 0
    }

    pub fn has_low_bits_below(self, limit: u32) -> bool {
        if limit == 0 {
            return false;
        }
        let full_words = ((limit / 64) as usize).min(4);
        for i in 0..full_words {
            if self.limbs[i] != 0 {
                return true;
            }
        }
        let rem_bits = limit % 64;
        if rem_bits != 0 && full_words < 4 {
            let mask = (1u64 << rem_bits) - 1;
            if (self.limbs[full_words] & mask) != 0 {
                return true;
            }
        }
        false
    }

    pub fn checked_mul_u64(self, rhs: u64) -> Option<Self> {
        let r = rhs as u128;
        let mut out = [0u64; 4];
        let mut carry: u128 = 0;
        for i in 0..4 {
            let prod = (self.limbs[i] as u128) * r + carry;
            out[i] = prod as u64;
            carry = prod >> 64;
        }
        if carry != 0 {
            None
        } else {
            Some(Self { limbs: out })
        }
    }

    pub fn div_rem_u64(self, d: u64) -> (Self, u64) {
        let d128 = d as u128;
        let mut q = [0u64; 4];
        let mut rem: u128 = 0;
        for i in (0..4).rev() {
            let cur = (rem << 64) | (self.limbs[i] as u128);
            q[i] = (cur / d128) as u64;
            rem = cur % d128;
        }
        (Self { limbs: q }, rem as u64)
    }

    #[inline]
    fn shl1(self) -> Option<Self> {
        self.checked_shl(1)
    }
}

impl Ord for U256 {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.cmp_u256(*other)
    }
}

impl PartialOrd for U256 {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Pure-integer helper adding two signed `U256` magnitudes: `(neg1, abs1) + (neg2, abs2)`.
fn signed_u256_add(
    neg1: bool,
    abs1: U256,
    neg2: bool,
    abs2: U256,
) -> Result<(bool, U256), RrnsError> {
    if neg1 == neg2 {
        let sum = abs1.checked_add(abs2).ok_or(RrnsError::Overflow256)?;
        Ok((if sum.is_zero() { false } else { neg1 }, sum))
    } else if abs1 >= abs2 {
        let diff = abs1.checked_sub(abs2).ok_or(RrnsError::Overflow256)?;
        Ok((if diff.is_zero() { false } else { neg1 }, diff))
    } else {
        let diff = abs2.checked_sub(abs1).ok_or(RrnsError::Overflow256)?;
        Ok((neg2, diff))
    }
}

fn signed_u256_to_i128(is_neg: bool, abs_val: U256) -> Result<i128, RrnsError> {
    let mag = abs_val.to_u128().ok_or(RrnsError::OverflowI128)?;
    if is_neg {
        if mag > (i128::MAX as u128) + 1 {
            return Err(RrnsError::OverflowI128);
        }
        if mag == (i128::MAX as u128) + 1 {
            Ok(i128::MIN)
        } else {
            Ok(-(mag as i128))
        }
    } else {
        if mag > i128::MAX as u128 {
            return Err(RrnsError::OverflowI128);
        }
        Ok(mag as i128)
    }
}

#[derive(Clone, Copy)]
struct F64BitParts {
    is_neg: bool,
    sig: u64,
    exp: i32,
}

fn extract_f64_bits(bits: u64) -> Result<Option<F64BitParts>, RrnsError> {
    let is_neg = (bits >> 63) != 0;
    let biased_exp = ((bits >> 52) & 0x7ff) as u32;
    let frac = bits & ((1u64 << 52) - 1);

    if biased_exp == 0x7ff {
        return Err(RrnsError::NonFiniteFloatBits);
    }
    if biased_exp == 0 {
        if frac == 0 {
            return Ok(None);
        }
        let lz = frac.leading_zeros() - 11;
        let sig = frac << lz;
        let exp = -1022 - (lz as i32);
        return Ok(Some(F64BitParts { is_neg, sig, exp }));
    }
    let sig = (1u64 << 52) | frac;
    let exp = (biased_exp as i32) - 1023;
    Ok(Some(F64BitParts { is_neg, sig, exp }))
}

/// Pure-integer rounding of IEEE-754 `f64` bit pattern `* 2^shift` to nearest integer (ties to even).
pub fn f64_bits_to_scaled_i128(bits: u64, shift: i32) -> Result<i128, RrnsError> {
    let parts = match extract_f64_bits(bits)? {
        Some(p) => p,
        None => return Ok(0),
    };
    let p2 = (parts.exp - 52)
        .checked_add(shift)
        .ok_or(RrnsError::OverflowI128)?;
    let mag: u128 = if p2 >= 0 {
        if p2 > 74 {
            return Err(RrnsError::OverflowI128);
        }
        (parts.sig as u128) << (p2 as u32)
    } else {
        let sh = (-p2) as u32;
        if sh >= 64 {
            0
        } else {
            let q = parts.sig >> sh;
            let rem = parts.sig & ((1u64 << sh) - 1);
            let half = 1u64 << (sh - 1);
            let round_up = rem > half || (rem == half && (q & 1) == 1);
            (q + (round_up as u64)) as u128
        }
    };
    if parts.is_neg {
        Ok(-(mag as i128))
    } else {
        Ok(mag as i128)
    }
}

/// Pure-integer conversion of `(-1)^is_neg * abs_val * 2^(-shift_sum)` into IEEE-754 `f64` bits.
///
/// Uses zero floating-point operations (`+soft-float` safe).
pub fn u256_to_f64_bits(is_neg: bool, abs_val: U256, shift_sum: i32) -> u64 {
    if abs_val.is_zero() {
        return 0;
    }
    let sign_bit: u64 = if is_neg { 1u64 << 63 } else { 0 };
    let bits = abs_val.bit_len();
    let msb = (bits - 1) as i32;
    let mut exp = msb - shift_sum;

    if exp > 1023 {
        return sign_bit | (0x7ffu64 << 52);
    }

    if exp >= -1022 {
        let mut sig: u64 = if msb <= 52 {
            abs_val.low_u64() << (52 - msb)
        } else {
            let drop = (msb - 52) as u32;
            let mut q = abs_val.shr(drop).low_u64();
            let half = abs_val.bit(drop - 1);
            let sticky = abs_val.has_low_bits_below(drop - 1);
            if half && (sticky || (q & 1) == 1) {
                q += 1;
                if q == (1u64 << 53) {
                    q >>= 1;
                    exp += 1;
                }
            }
            q
        };
        if exp > 1023 {
            return sign_bit | (0x7ffu64 << 52);
        }
        let biased = (exp + 1023) as u64;
        sig &= (1u64 << 52) - 1;
        return sign_bit | (biased << 52) | sig;
    }

    if exp < -1075 {
        return sign_bit;
    }
    let shift_to_sub_ulp = 1074 - shift_sum;
    let mant: u64 = if shift_to_sub_ulp >= 0 {
        let sh = shift_to_sub_ulp as u32;
        if sh >= 64 {
            return sign_bit;
        }
        abs_val.low_u64() << sh
    } else {
        let drop = (-shift_to_sub_ulp) as u32;
        if drop >= 256 {
            return sign_bit;
        }
        let mut q = abs_val.shr(drop).low_u64();
        let half = abs_val.bit(drop - 1);
        let sticky = abs_val.has_low_bits_below(drop - 1);
        if half && (sticky || (q & 1) == 1) {
            q += 1;
        }
        q
    };
    if mant == 0 {
        return sign_bit;
    }
    if mant >= (1u64 << 52) {
        return sign_bit | (1u64 << 52) | (mant & ((1u64 << 52) - 1));
    }
    sign_bit | mant
}

/// Convert a signed `i128 * 2^(-shift_sum)` into IEEE-754 `f64` via pure integer bit packing.
#[inline]
pub fn i128_to_f64_bits(val: i128, shift_sum: i32) -> u64 {
    let is_neg = val < 0;
    let abs_u128 = val.unsigned_abs();
    u256_to_f64_bits(is_neg, U256::from_u128(abs_u128), shift_sum)
}

/// Pure-integer bit-level `f64` reconstruction using `f64::from_bits` (zero FPU arithmetic).
#[inline]
pub fn u256_to_f64(is_neg: bool, abs_val: U256, shift_sum: i32) -> f64 {
    f64::from_bits(u256_to_f64_bits(is_neg, abs_val, shift_sum))
}

/// Pure-integer bit-level `i128 * 2^(-shift_sum)` to `f64` via `f64::from_bits`.
#[inline]
pub fn i128_to_f64(val: i128, shift_sum: i32) -> f64 {
    f64::from_bits(i128_to_f64_bits(val, shift_sum))
}

/// Compute per-row binary exponent shifts from raw IEEE-754 `f64` bit patterns.
pub fn compute_row_shifts_f64_bits(
    a_bits: &[u64],
    m: usize,
    k: usize,
    precision_bits: u32,
    shifts_out: &mut [i32],
) -> Result<(), RrnsError> {
    if precision_bits == 0 || precision_bits > 120 {
        return Err(RrnsError::PrecisionUnreachable);
    }
    let need = m.checked_mul(k).ok_or(RrnsError::InvalidDimension)?;
    if a_bits.len() < need {
        return Err(RrnsError::BufferTooSmall {
            need,
            have: a_bits.len(),
        });
    }
    if shifts_out.len() < m {
        return Err(RrnsError::BufferTooSmall {
            need: m,
            have: shifts_out.len(),
        });
    }
    let p_target = (precision_bits as i32) - 1;
    for i in 0..m {
        let mut max_exp: Option<i32> = None;
        for &bits in &a_bits[i * k..(i + 1) * k] {
            if let Some(parts) = extract_f64_bits(bits)? {
                max_exp = Some(match max_exp {
                    Some(e) => e.max(parts.exp),
                    None => parts.exp,
                });
            }
        }
        shifts_out[i] = match max_exp {
            Some(e) => p_target - e,
            None => 0,
        };
    }
    Ok(())
}

/// Compute per-column binary exponent shifts from raw IEEE-754 `f64` bit patterns.
pub fn compute_col_shifts_f64_bits(
    b_bits: &[u64],
    k: usize,
    n: usize,
    precision_bits: u32,
    shifts_out: &mut [i32],
) -> Result<(), RrnsError> {
    if precision_bits == 0 || precision_bits > 120 {
        return Err(RrnsError::PrecisionUnreachable);
    }
    let need = k.checked_mul(n).ok_or(RrnsError::InvalidDimension)?;
    if b_bits.len() < need {
        return Err(RrnsError::BufferTooSmall {
            need,
            have: b_bits.len(),
        });
    }
    if shifts_out.len() < n {
        return Err(RrnsError::BufferTooSmall {
            need: n,
            have: shifts_out.len(),
        });
    }
    let p_target = (precision_bits as i32) - 1;
    for j in 0..n {
        let mut max_exp: Option<i32> = None;
        for t in 0..k {
            if let Some(parts) = extract_f64_bits(b_bits[t * n + j])? {
                max_exp = Some(match max_exp {
                    Some(e) => e.max(parts.exp),
                    None => parts.exp,
                });
            }
        }
        shifts_out[j] = match max_exp {
            Some(e) => p_target - e,
            None => 0,
        };
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Certified RRNS Modulus & Shard Planner (`RrnsOffloadPlan`)
// ---------------------------------------------------------------------------

/// Dynamic range specification for [`RrnsOffloadPlan::plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionTarget {
    /// Target operand mantissa precision `p` bits (`24` = FP32, `53` = FP64).
    /// Certifies `M_info > 2 * k_max * (2^p)^2`.
    MantissaBits(u32),
    /// Direct signed dynamic range requirement `M_info >= 2^bits`.
    DynamicRangeBits(u32),
    /// Explicit maximum absolute inner-product integer `max_abs`.
    /// Certifies `M_info >= 2 * max_abs + 1`.
    MaxAbsProduct(U256),
}

/// Role of a modulus slice within an RRNS schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardRole {
    /// Redundant check modulus (`0..redundant_count`), strictly larger than all info moduli.
    Check,
    /// Information modulus (`redundant_count..len`), contributing to `M_info`.
    Info,
}

/// Certified RRNS modulus schedule, Garner/CRT constants, and syndrome tables.
///
/// Moduli are strictly descending `[m_0, ..., m_{n-1}]` with `2 <= m_i <= 255`:
/// - `0..redundant_count`: strictly largest check moduli (`r >= 2`).
/// - `redundant_count..len`: `k_info` pairwise coprime information moduli.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RrnsOffloadPlan {
    moduli: [u8; MAX_MODULI],
    len: usize,
    redundant_count: usize,
    k_max: u32,
    m_max_allowed: u8,
    garner_inv: [u8; MAX_MODULI],
    info_garner_inv: [u8; MAX_MODULI],
    crt_inv: [u8; MAX_MODULI],
    crt_cofactors: [U256; MAX_MODULI],
    prefix_products: [U256; MAX_MODULI],
    info_product: U256,
    info_cofactors: [U256; MAX_MODULI],
    info_cofactor_mod_check: [[u8; MAX_CHECK_MODULI]; MAX_MODULI],
    syndrome_inv: [[u8; MAX_CHECK_MODULI]; MAX_MODULI],
}

impl RrnsOffloadPlan {
    /// Plan a minimal certified RRNS schedule for `target`, `k_max`, and `redundant_count >= 2`.
    pub fn plan(
        target: PrecisionTarget,
        k_max: u32,
        redundant_count: usize,
    ) -> Result<Self, RrnsError> {
        plan_internal(target, k_max, redundant_count, true)
    }

    /// Convenience planner for `mantissa_bits` operands (`24` = FP32, `53` = FP64).
    pub fn for_mantissa(
        mantissa_bits: u32,
        k_max: u32,
        redundant_count: usize,
    ) -> Result<Self, RrnsError> {
        Self::plan(PrecisionTarget::MantissaBits(mantissa_bits), k_max, redundant_count)
    }

    /// Exact combinatorial solver without precomputed LUT bypass (useful for testing/auditing).
    pub fn plan_exact(
        target: PrecisionTarget,
        k_max: u32,
        redundant_count: usize,
    ) -> Result<Self, RrnsError> {
        plan_internal(target, k_max, redundant_count, false)
    }

    /// Certify an explicit strictly descending modulus list and precompute all Garner,
    /// CRT, and single-modulus syndrome correction tables.
    pub fn from_moduli(
        moduli: &[u8],
        k_max: u32,
        redundant_count: usize,
    ) -> Result<Self, RrnsError> {
        if moduli.is_empty() || moduli.len() > MAX_MODULI {
            return Err(RrnsError::InvalidModulusCount);
        }
        if redundant_count < 2 || redundant_count > MAX_CHECK_MODULI {
            return Err(RrnsError::InsufficientRedundancy);
        }
        if redundant_count >= moduli.len() {
            return Err(RrnsError::InvalidModulusCount);
        }
        let m_max_allowed = max_modulus_for_k(k_max)?;

        let mut used_mask = 0u64;
        for (i, &m) in moduli.iter().enumerate() {
            if m < 2 || m > m_max_allowed {
                return Err(RrnsError::ModulusExceedsI32Bound);
            }
            if i > 0 && m >= moduli[i - 1] {
                return Err(RrnsError::ModuliNotDescending);
            }
            let r_max = (m as u128) / 2;
            if (k_max as u128) * r_max * r_max > i32::MAX as u128 {
                return Err(RrnsError::ModulusExceedsI32Bound);
            }
            let pm = PRIME_MASKS[m as usize];
            if (pm & used_mask) != 0 {
                return Err(RrnsError::ModuliNotPairwiseCoprime);
            }
            used_mask |= pm;
        }

        let len = moduli.len();
        let mut mod_arr = [0u8; MAX_MODULI];
        let mut garner_inv = [0u8; MAX_MODULI];
        let mut info_garner_inv = [0u8; MAX_MODULI];
        let mut crt_inv = [0u8; MAX_MODULI];
        let mut crt_cofactors = [U256::ZERO; MAX_MODULI];
        let mut prefix_products = [U256::ZERO; MAX_MODULI];

        let mut running = U256::ONE;
        for i in 0..len {
            let m = moduli[i];
            mod_arr[i] = m;
            if i == 0 {
                garner_inv[i] = 1;
            } else {
                let (_, rem) = running.div_rem_u64(m as u64);
                garner_inv[i] = mod_inverse_u64(rem, m as u64)? as u8;
            }
            running = running
                .checked_mul_u64(m as u64)
                .ok_or(RrnsError::Overflow256)?;
            prefix_products[i] = running;
        }

        let total = prefix_products[len - 1];
        for i in 0..len {
            let m = mod_arr[i] as u64;
            let (cofactor, rem) = total.div_rem_u64(m);
            if rem != 0 {
                return Err(RrnsError::ModuliNotPairwiseCoprime);
            }
            crt_cofactors[i] = cofactor;
            let (_, cof_mod_m) = cofactor.div_rem_u64(m);
            crt_inv[i] = mod_inverse_u64(cof_mod_m, m)? as u8;
        }

        let mut info_running = U256::ONE;
        for i in redundant_count..len {
            let m = mod_arr[i] as u64;
            if i == redundant_count {
                info_garner_inv[i] = 1;
            } else {
                let (_, rem) = info_running.div_rem_u64(m);
                info_garner_inv[i] = mod_inverse_u64(rem, m)? as u8;
            }
            info_running = info_running
                .checked_mul_u64(m)
                .ok_or(RrnsError::Overflow256)?;
        }
        let info_product = info_running;

        // Precompute single-modulus error-correction syndrome tables for info moduli.
        let mut info_cofactors = [U256::ZERO; MAX_MODULI];
        let mut info_cofactor_mod_check = [[0u8; MAX_CHECK_MODULI]; MAX_MODULI];
        let mut syndrome_inv = [[0u8; MAX_CHECK_MODULI]; MAX_MODULI];

        for i in redundant_count..len {
            let m_i = mod_arr[i] as u64;
            let (u_i, rem) = info_product.div_rem_u64(m_i);
            if rem != 0 {
                return Err(RrnsError::ModuliNotPairwiseCoprime);
            }
            info_cofactors[i] = u_i;
            for c in 0..redundant_count {
                let m_c = mod_arr[c] as u64;
                let (_, u_mod_c) = u_i.div_rem_u64(m_c);
                info_cofactor_mod_check[i][c] = u_mod_c as u8;
                syndrome_inv[i][c] = mod_inverse_u64(u_mod_c, m_c)? as u8;
            }
        }

        Ok(Self {
            moduli: mod_arr,
            len,
            redundant_count,
            k_max,
            m_max_allowed,
            garner_inv,
            info_garner_inv,
            crt_inv,
            crt_cofactors,
            prefix_products,
            info_product,
            info_cofactors,
            info_cofactor_mod_check,
            syndrome_inv,
        })
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn redundant_count(&self) -> usize {
        self.redundant_count
    }

    #[inline]
    pub const fn k_info(&self) -> usize {
        self.len - self.redundant_count
    }

    #[inline]
    pub const fn k_max(&self) -> u32 {
        self.k_max
    }

    #[inline]
    pub const fn m_max_allowed(&self) -> u8 {
        self.m_max_allowed
    }

    #[inline]
    pub fn moduli(&self) -> &[u8] {
        &self.moduli[..self.len]
    }

    #[inline]
    pub fn check_moduli(&self) -> &[u8] {
        &self.moduli[..self.redundant_count]
    }

    #[inline]
    pub fn info_moduli(&self) -> &[u8] {
        &self.moduli[self.redundant_count..self.len]
    }

    #[inline]
    pub const fn shard_role(&self, shard_idx: usize) -> ShardRole {
        if shard_idx < self.redundant_count {
            ShardRole::Check
        } else {
            ShardRole::Info
        }
    }

    #[inline]
    pub const fn total_product(&self) -> U256 {
        self.prefix_products[self.len - 1]
    }

    #[inline]
    pub const fn info_product(&self) -> U256 {
        self.info_product
    }

    #[inline]
    pub const fn garner_inv(&self, idx: usize) -> u8 {
        self.garner_inv[idx]
    }

    #[inline]
    pub const fn crt_inv(&self, idx: usize) -> u8 {
        self.crt_inv[idx]
    }

    #[inline]
    pub const fn crt_cofactor(&self, idx: usize) -> U256 {
        self.crt_cofactors[idx]
    }

    /// Precomputed syndrome projection `(M_info / m_i)^{-1} mod m_c` for info index `i >= r`
    /// and check index `c < r`.
    #[inline]
    pub const fn syndrome_inv(&self, info_idx: usize, check_idx: usize) -> Option<u8> {
        if info_idx >= self.redundant_count
            && info_idx < self.len
            && check_idx < self.redundant_count
        {
            Some(self.syndrome_inv[info_idx][check_idx])
        } else {
            None
        }
    }

    /// Precomputed `(M_info / m_i)` cofactor for info index `i >= r`.
    #[inline]
    pub const fn info_cofactor(&self, info_idx: usize) -> Option<U256> {
        if info_idx >= self.redundant_count && info_idx < self.len {
            Some(self.info_cofactors[info_idx])
        } else {
            None
        }
    }

    /// Exact worst-case `IMMA` / AVX-VNNI `i32` accumulator magnitude over `k_max` terms.
    pub fn max_accumulator_abs(&self) -> u128 {
        let r_max = (self.moduli[0] as u128) / 2;
        (self.k_max as u128) * r_max * r_max
    }

    /// Certify pairwise coprimality, strict descending ordering, and `i32` accumulator safety.
    pub fn certify_i32_accumulator(&self) -> bool {
        if self.len == 0
            || self.len > MAX_MODULI
            || self.redundant_count < 2
            || self.redundant_count >= self.len
            || self.k_max == 0
        {
            return false;
        }
        let mut mask = 0u64;
        for (i, &m) in self.moduli().iter().enumerate() {
            if m < 2 || m > self.m_max_allowed {
                return false;
            }
            if i > 0 && m >= self.moduli[i - 1] {
                return false;
            }
            let r_max = (m as u128) / 2;
            if (self.k_max as u128) * r_max * r_max > i32::MAX as u128 {
                return false;
            }
            let pm = PRIME_MASKS[m as usize];
            if (pm & mask) != 0 {
                return false;
            }
            mask |= pm;
        }
        true
    }

    /// Certified signed integer dynamic-range bits (`b` with `2 * 2^b < M_info`).
    pub fn info_signed_bits(&self) -> u32 {
        signed_bits_of_product(self.info_product)
    }

    /// Certified operand mantissa bits `p` at `k_dim` (`2 * k_dim * (2^p)^2 < M_info`).
    pub fn info_operand_bits(&self, k_dim: u32) -> Result<u32, RrnsError> {
        operand_bits_of_product(self.info_product, k_dim)
    }

    /// Product of moduli selected by bitmask `mask` (`bit i` -> `self.moduli[i]`).
    pub fn subset_product(&self, mask: u32) -> Result<U256, RrnsError> {
        let mut p = U256::ONE;
        for i in 0..self.len {
            if ((mask >> i) & 1) != 0 {
                p = p
                    .checked_mul_u64(self.moduli[i] as u64)
                    .ok_or(RrnsError::Overflow256)?;
            }
        }
        Ok(p)
    }

    /// Certified signed dynamic-range bits achieved by the moduli in `mask`.
    pub fn subset_signed_bits(&self, mask: u32) -> u32 {
        if mask == 0 {
            return 0;
        }
        self.subset_product(mask)
            .map(signed_bits_of_product)
            .unwrap_or(0)
    }

    /// Certified operand mantissa bits achieved by `mask` at inner dimension `k_dim`.
    pub fn subset_operand_bits(&self, mask: u32, k_dim: u32) -> Result<u32, RrnsError> {
        if mask == 0 {
            return Ok(0);
        }
        let prod = self.subset_product(mask)?;
        operand_bits_of_product(prod, k_dim)
    }

    /// Compute check syndromes `s_c = (r_c - (X_info mod m_c)) mod m_c` (`0 <= c < r`).
    pub fn compute_check_syndromes(
        &self,
        residues: &[i8],
    ) -> Result<[u8; MAX_CHECK_MODULI], RrnsError> {
        if residues.len() < self.len {
            return Err(RrnsError::BufferTooSmall {
                need: self.len,
                have: residues.len(),
            });
        }
        let (x_neg, x_abs, _) = self.reconstruct_info_u256(residues)?;
        let mut syndromes = [0u8; MAX_CHECK_MODULI];
        for c in 0..self.redundant_count {
            syndromes[c] = self.check_syndrome_for_x_info(c, residues[c], x_neg, x_abs);
        }
        Ok(syndromes)
    }

    #[inline]
    fn check_syndrome_for_x_info(
        &self,
        c: usize,
        r_c: i8,
        x_info_neg: bool,
        x_info_abs: U256,
    ) -> u8 {
        let m_c = self.moduli[c] as u64;
        let r_u = (r_c as i32).rem_euclid(m_c as i32) as u64;
        let (_, abs_mod) = x_info_abs.div_rem_u64(m_c);
        let x_mod = if x_info_neg && abs_mod != 0 {
            m_c - abs_mod
        } else {
            abs_mod
        };
        ((r_u + m_c - x_mod) % m_c) as u8
    }

    fn reconstruct_info_u256(&self, residues: &[i8]) -> Result<(bool, U256, U256), RrnsError> {
        let mut x = U256::ZERO;
        let mut prod = U256::ONE;
        let r = self.redundant_count;
        for i in r..self.len {
            let m = self.moduli[i] as u64;
            let res = (residues[i] as i32).rem_euclid(m as i32) as u64;
            if i == r {
                x = U256::from_u64(res);
                prod = U256::from_u64(m);
            } else {
                let x_mod = x.div_rem_u64(m).1;
                let inv = self.info_garner_inv[i] as u64;
                let diff = (res + m - x_mod) % m;
                let v = (diff * inv) % m;
                let term = prod.checked_mul_u64(v).ok_or(RrnsError::Overflow256)?;
                x = x.checked_add(term).ok_or(RrnsError::Overflow256)?;
                prod = prod.checked_mul_u64(m).ok_or(RrnsError::Overflow256)?;
            }
        }
        center_u256_in_prod(x, prod)
    }

    /// Reconstruct a single element from partial or potentially faulty shard residues.
    ///
    /// - All `n` present & clean: exact reconstruction (`Clean`).
    /// - `1` corrupted residue (`0` erasures): O(k_info) syndrome-table recovery (`CorrectedSingleFault`).
    /// - `1..=r` erasures (`0` corruptions): exact reconstruction (`RecoveredErasures`).
    /// - `1..=(r-2)` erasures + `1` corruption (when `r >= 3`): exact recovery (`RecoveredErasuresAndFault`).
    /// - `> r` erasures: best surviving subset reconstruction with `DegradedPrecision`.
    pub fn reconstruct_with_recovery(
        &self,
        residues: &[Option<i8>],
    ) -> Result<ElementRecovery<i128>, RrnsError> {
        let rec_u256 = self.reconstruct_u256_with_recovery(residues)?;
        let value = signed_u256_to_i128(rec_u256.is_neg, rec_u256.abs_val)?;
        Ok(ElementRecovery {
            value,
            status: rec_u256.status,
            achieved_bits: rec_u256.achieved_bits,
            target_bits: self.info_signed_bits(),
        })
    }

    /// Reconstruct a single element into pure-integer `U256` + sign, supporting full 155-bit range.
    pub fn reconstruct_u256_with_recovery(
        &self,
        residues: &[Option<i8>],
    ) -> Result<ElementRecoveryU256, RrnsError> {
        if residues.len() < self.len {
            return Err(RrnsError::BufferTooSmall {
                need: self.len,
                have: residues.len(),
            });
        }

        let mut present_mask = 0u32;
        let mut present_count = 0usize;
        let mut dense_vals = [0i8; MAX_MODULI];
        for (i, slot) in residues.iter().enumerate().take(self.len) {
            if let Some(v) = *slot {
                present_mask |= 1u32 << i;
                present_count += 1;
                dense_vals[i] = v;
            }
        }

        let k_info = self.k_info();
        if present_count == 0 {
            return Err(RrnsError::UncorrectableFault {
                surviving_shards: 0,
                required_shards: k_info,
            });
        }

        // Case 1: Deadline degradation (> r moduli missing => surviving < k_info).
        if present_count < k_info {
            let (is_neg, abs_val, prod) =
                self.garner_subset_u256(&dense_vals, present_mask, None)?;
            let achieved_bits = signed_bits_of_product(prod);
            let degraded = DegradedPrecision {
                achieved_bits,
                target_bits: self.info_signed_bits(),
                achieved_operand_bits: operand_bits_of_product(prod, self.k_max).unwrap_or(0),
                surviving_shards: present_count,
                required_shards: k_info,
                dropped_shards: self.len - present_count,
                surviving_mask: present_mask,
                achieved_product: prod,
            };
            return Ok(ElementRecoveryU256 {
                is_neg,
                abs_val,
                status: RecoveryStatus::Degraded(degraded),
                achieved_bits,
            });
        }

        // Case 2: All `n` moduli present -> fast O(k_info) info CRT + precomputed syndrome table!
        if present_count == self.len {
            let (x_info_neg, x_info_abs, _) = self.reconstruct_info_u256(&dense_vals)?;
            let mut syndromes = [0u8; MAX_CHECK_MODULI];
            let mut nonzero_checks = 0usize;
            let mut last_nonzero_check = 0usize;
            for (c, syn_slot) in syndromes.iter_mut().enumerate().take(self.redundant_count) {
                let s = self.check_syndrome_for_x_info(
                    c,
                    dense_vals[c],
                    x_info_neg,
                    x_info_abs,
                );
                *syn_slot = s;
                if s != 0 {
                    nonzero_checks += 1;
                    last_nonzero_check = c;
                }
            }

            let target_bits = self.info_signed_bits();

            if nonzero_checks == 0 {
                // Verify strict range 2 * |X_info| < M_info (protects against even-M_info boundary).
                if fits_strict_half_range(x_info_abs, self.info_product) {
                    return Ok(ElementRecoveryU256 {
                        is_neg: x_info_neg,
                        abs_val: x_info_abs,
                        status: RecoveryStatus::Clean,
                        achieved_bits: target_bits,
                    });
                }
                return Err(RrnsError::UncorrectableFault {
                    surviving_shards: self.len,
                    required_shards: k_info,
                });
            }

            // Single check-modulus fault (`nonzero_checks == 1`): no single info fault can leave
            // any check syndrome zero because m_c > m_i => c * (M_info / m_i) > M_info.
            if nonzero_checks == 1 {
                if fits_strict_half_range(x_info_abs, self.info_product) {
                    return Ok(ElementRecoveryU256 {
                        is_neg: x_info_neg,
                        abs_val: x_info_abs,
                        status: RecoveryStatus::CorrectedSingleFault {
                            modulus_idx: last_nonzero_check,
                            modulus: self.moduli[last_nonzero_check],
                        },
                        achieved_bits: target_bits,
                    });
                }
                return Err(RrnsError::UncorrectableFault {
                    surviving_shards: self.len,
                    required_shards: k_info,
                });
            }

            // Single info-modulus fault search using precomputed `syndrome_inv[i][c]`.
            if let Some((cand_neg, cand_abs, bad_idx)) =
                self.syndrome_recover_info_fault(x_info_neg, x_info_abs, &syndromes)
            {
                return Ok(ElementRecoveryU256 {
                    is_neg: cand_neg,
                    abs_val: cand_abs,
                    status: RecoveryStatus::CorrectedSingleFault {
                        modulus_idx: bad_idx,
                        modulus: self.moduli[bad_idx],
                    },
                    achieved_bits: target_bits,
                });
            }

            return Err(RrnsError::UncorrectableFault {
                surviving_shards: self.len,
                required_shards: k_info,
            });
        }

        // Case 3: `1..=r` erasures (`k_info <= present_count < len`).
        let erasures = self.len - present_count;
        let target_bits = self.info_signed_bits();
        let (x_neg, x_abs, _) = self.garner_subset_u256(&dense_vals, present_mask, None)?;

        if present_count == k_info {
            // Exactly k_info shards left: exact reconstruction (0 redundant checks remaining).
            return Ok(ElementRecoveryU256 {
                is_neg: x_neg,
                abs_val: x_abs,
                status: RecoveryStatus::RecoveredErasures {
                    erased_shards: erasures,
                    parity_checked: false,
                },
                achieved_bits: target_bits,
            });
        }

        // `k_info + 1 <= present_count < len`: at least 1 check parity remains.
        if fits_strict_half_range(x_abs, self.info_product) {
            return Ok(ElementRecoveryU256 {
                is_neg: x_neg,
                abs_val: x_abs,
                status: RecoveryStatus::RecoveredErasures {
                    erased_shards: erasures,
                    parity_checked: true,
                },
                achieved_bits: target_bits,
            });
        }

        // If `present_count >= k_info + 2` (possible when `r >= 3`), can also isolate 1 silent fault!
        if present_count >= k_info + 2 {
            let mut found: Option<(bool, U256, usize)> = None;
            for idx in 0..self.len {
                if ((present_mask >> idx) & 1) == 0 {
                    continue;
                }
                let (c_neg, c_abs, _) =
                    self.garner_subset_u256(&dense_vals, present_mask, Some(idx))?;
                if fits_strict_half_range(c_abs, self.info_product) {
                    if found.is_some() {
                        return Err(RrnsError::UncorrectableFault {
                            surviving_shards: present_count,
                            required_shards: k_info,
                        });
                    }
                    found = Some((c_neg, c_abs, idx));
                }
            }
            if let Some((c_neg, c_abs, bad_idx)) = found {
                return Ok(ElementRecoveryU256 {
                    is_neg: c_neg,
                    abs_val: c_abs,
                    status: RecoveryStatus::RecoveredErasuresAndFault {
                        erased_shards: erasures,
                        modulus_idx: bad_idx,
                        modulus: self.moduli[bad_idx],
                    },
                    achieved_bits: target_bits,
                });
            }
        }

        Err(RrnsError::UncorrectableFault {
            surviving_shards: present_count,
            required_shards: k_info,
        })
    }

    fn syndrome_recover_info_fault(
        &self,
        x_info_neg: bool,
        x_info_abs: U256,
        syndromes: &[u8; MAX_CHECK_MODULI],
    ) -> Option<(bool, U256, usize)> {
        let r = self.redundant_count;
        let m_c0 = self.moduli[0] as u64;
        let s0 = syndromes[0] as u64;
        let neg_s0 = (m_c0 - s0) % m_c0;

        let mut unique: Option<(bool, U256, usize)> = None;

        for i in r..self.len {
            let m_i = self.moduli[i] as u64;
            let a0 = (neg_s0 * (self.syndrome_inv[i][0] as u64)) % m_c0;
            if a0 == 0 {
                continue;
            }

            // Since |k_i| < m_i < m_c0 and k_i != 0, at most two signed integers in
            // [-(m_i - 1), m_i - 1] \ {0} are congruent to a0 (mod m_c0).
            let mut k_candidates = [0i64; 2];
            let mut k_len = 0usize;
            if a0 < m_i {
                k_candidates[k_len] = a0 as i64;
                k_len += 1;
            }
            if m_c0 - a0 < m_i {
                k_candidates[k_len] = (a0 as i64) - (m_c0 as i64);
                k_len += 1;
            }

            for &k_i in &k_candidates[..k_len] {
                let mut all_checks_ok = true;
                for c in 1..r {
                    let m_c = self.moduli[c] as i64;
                    let target = ((m_c - (syndromes[c] as i64)) % m_c) as u64;
                    let k_mod = k_i.rem_euclid(m_c) as u64;
                    let u_mod = self.info_cofactor_mod_check[i][c] as u64;
                    if (k_mod * u_mod) % (m_c as u64) != target {
                        all_checks_ok = false;
                        break;
                    }
                }
                if !all_checks_ok {
                    continue;
                }

                // Compute X_cand = X_info - k_i * U_i in exact signed U256.
                let k_abs = k_i.unsigned_abs();
                let term_abs = match self.info_cofactors[i].checked_mul_u64(k_abs) {
                    Some(v) => v,
                    None => continue,
                };
                // Subtracting `k_i * U_i`: if `k_i > 0`, add `(-1) * term_abs`; else add `+term_abs`.
                let term_neg = k_i > 0;
                let (cand_neg, cand_abs) =
                    match signed_u256_add(x_info_neg, x_info_abs, term_neg, term_abs) {
                        Ok(v) => v,
                        Err(_) => continue,
                    };
                if fits_strict_half_range(cand_abs, self.info_product) {
                    if unique.is_some() {
                        return None;
                    }
                    unique = Some((cand_neg, cand_abs, i));
                }
            }
        }

        unique
    }

    fn garner_subset_u256(
        &self,
        dense_vals: &[i8; MAX_MODULI],
        mask: u32,
        skip_idx: Option<usize>,
    ) -> Result<(bool, U256, U256), RrnsError> {
        let mut x = U256::ZERO;
        let mut prod = U256::ONE;
        let mut first = true;

        for (i, &val_i8) in dense_vals.iter().enumerate().take(self.len) {
            if ((mask >> i) & 1) == 0 || Some(i) == skip_idx {
                continue;
            }
            let m = self.moduli[i] as u64;
            let r = (val_i8 as i32).rem_euclid(m as i32) as u64;
            if first {
                x = U256::from_u64(r);
                prod = U256::from_u64(m);
                first = false;
            } else {
                let x_mod = x.div_rem_u64(m).1;
                let prod_mod = prod.div_rem_u64(m).1;
                let inv = mod_inverse_u64(prod_mod, m)?;
                let diff = (r + m - x_mod) % m;
                let v = (diff * inv) % m;
                let term = prod.checked_mul_u64(v).ok_or(RrnsError::Overflow256)?;
                x = x.checked_add(term).ok_or(RrnsError::Overflow256)?;
                prod = prod.checked_mul_u64(m).ok_or(RrnsError::Overflow256)?;
            }
        }

        if first {
            return Err(RrnsError::UncorrectableFault {
                surviving_shards: 0,
                required_shards: self.k_info(),
            });
        }
        center_u256_in_prod(x, prod)
    }
}

#[inline]
fn fits_strict_half_range(abs_val: U256, modulus_prod: U256) -> bool {
    match abs_val.shl1() {
        Some(two_abs) => two_abs < modulus_prod,
        None => false,
    }
}

fn center_u256_in_prod(x: U256, prod: U256) -> Result<(bool, U256, U256), RrnsError> {
    let two_x = x.shl1().ok_or(RrnsError::Overflow256)?;
    if two_x > prod {
        let mag = prod.checked_sub(x).ok_or(RrnsError::Overflow256)?;
        Ok((true, mag, prod))
    } else {
        Ok((false, x, prod))
    }
}

fn signed_bits_of_product(prod: U256) -> u32 {
    let prod_m1 = match prod.checked_sub(U256::ONE) {
        Some(v) if !v.is_zero() => v,
        _ => return 0,
    };
    prod_m1.bit_len().saturating_sub(2)
}

fn operand_bits_of_product(prod: U256, k_dim: u32) -> Result<u32, RrnsError> {
    if k_dim == 0 {
        return Err(RrnsError::InvalidDimension);
    }
    let k_u256 = U256::from_u64(k_dim as u64);
    let mut best = 0u32;
    for p in 1..=64u32 {
        if let Some(req) = k_u256.checked_shl(2 * p + 1) {
            if req < prod {
                best = p;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    Ok(best)
}

/// Compute largest allowed modulus `m <= 255` such that `k_max * (m / 2)^2 <= i32::MAX`.
pub fn max_modulus_for_k(k_max: u32) -> Result<u8, RrnsError> {
    if k_max == 0 {
        return Err(RrnsError::InvalidKMax);
    }
    let per_term = (i32::MAX as u64) / (k_max as u64);
    if per_term == 0 {
        return Err(RrnsError::ModulusExceedsI32Bound);
    }
    let r_max = isqrt_u64(per_term);
    let m_max = (2 * r_max + 1).min(MAX_MODULUS_U8 as u64);
    Ok(m_max as u8)
}

fn required_modulus_product(target: PrecisionTarget, k_max: u32) -> Result<U256, RrnsError> {
    match target {
        PrecisionTarget::MantissaBits(bits) => {
            if bits == 0 || bits > 120 {
                return Err(RrnsError::PrecisionUnreachable);
            }
            let k_u = U256::from_u64(k_max as u64);
            let two_max = k_u
                .checked_shl(2 * bits + 1)
                .ok_or(RrnsError::PrecisionUnreachable)?;
            two_max
                .checked_add(U256::ONE)
                .ok_or(RrnsError::PrecisionUnreachable)
        }
        PrecisionTarget::DynamicRangeBits(bits) => {
            if bits == 0 || bits > 255 {
                return Err(RrnsError::PrecisionUnreachable);
            }
            U256::ONE
                .checked_shl(bits)
                .ok_or(RrnsError::PrecisionUnreachable)
        }
        PrecisionTarget::MaxAbsProduct(max_abs) => {
            let two_max = max_abs.shl1().ok_or(RrnsError::PrecisionUnreachable)?;
            two_max
                .checked_add(U256::ONE)
                .ok_or(RrnsError::PrecisionUnreachable)
        }
    }
}

fn plan_internal(
    target: PrecisionTarget,
    k_max: u32,
    redundant_count: usize,
    allow_lut: bool,
) -> Result<RrnsOffloadPlan, RrnsError> {
    if redundant_count < 2 || redundant_count > MAX_CHECK_MODULI {
        return Err(RrnsError::InsufficientRedundancy);
    }
    let m_max = max_modulus_for_k(k_max)?;
    let req_prod = required_modulus_product(target, k_max)?;

    if allow_lut && m_max == MAX_MODULUS_U8 && redundant_count == 2 {
        for (idx, row) in OPT_255_R2.iter().enumerate() {
            let k_info = idx + 1;
            let n = k_info + 2;
            if product_of_slice(&row[2..n]) >= req_prod {
                return RrnsOffloadPlan::from_moduli(&row[..n], k_max, 2);
            }
        }
        return Err(RrnsError::PrecisionUnreachable);
    }

    let mut cands = [(0u8, 0u64, false); 256];
    let mut cand_len = 0usize;
    let half_m = m_max / 2;
    for m in (2..=m_max).rev() {
        let pm = PRIME_MASKS[m as usize];
        let mut seen = false;
        for cand in cands.iter().take(cand_len) {
            if cand.1 == pm {
                seen = true;
                break;
            }
        }
        if !seen {
            let dominant = IS_PRIME[m as usize] && m > half_m;
            cands[cand_len] = (m, pm, dominant);
            cand_len += 1;
        }
    }

    let max_info = MAX_MODULI.saturating_sub(redundant_count);
    for k_info in 1..=max_info {
        let n_total = k_info + redundant_count;
        if cand_len < n_total {
            break;
        }
        let mut ub_mods = [0u8; MAX_MODULI];
        for (slot, cand) in ub_mods
            .iter_mut()
            .zip(cands[redundant_count..redundant_count + k_info].iter())
        {
            *slot = cand.0;
        }
        if product_of_slice(&ub_mods[..k_info]) < req_prod {
            continue;
        }
        if let Some((best_mods, best_info_prod)) =
            exact_coprime_subset(&cands[..cand_len], n_total, redundant_count)
        {
            if best_info_prod >= req_prod {
                return RrnsOffloadPlan::from_moduli(
                    &best_mods[..n_total],
                    k_max,
                    redundant_count,
                );
            }
        }
    }

    Err(RrnsError::PrecisionUnreachable)
}

fn product_of_slice(mods: &[u8]) -> U256 {
    let mut p = U256::ONE;
    for &m in mods {
        if let Some(next) = p.checked_mul_u64(m as u64) {
            p = next;
        } else {
            return U256 {
                limbs: [u64::MAX; 4],
            };
        }
    }
    p
}

fn exact_coprime_subset(
    cands: &[(u8, u64, bool)],
    n_total: usize,
    redundant: usize,
) -> Option<([u8; MAX_MODULI], U256)> {
    if n_total == 0 || n_total > MAX_MODULI || cands.len() < n_total {
        return None;
    }

    let mut best_info_prod = U256::ZERO;
    let mut best_mods = [0u8; MAX_MODULI];
    let mut found_seed = false;

    for skip in 0..=2usize {
        if skip >= cands.len() {
            break;
        }
        let mut g_mods = [0u8; MAX_MODULI];
        let mut g_len = 0usize;
        let mut g_mask = 0u64;
        for (idx, &(m, pm, dominant)) in cands.iter().enumerate() {
            if idx < skip && !dominant {
                continue;
            }
            if (pm & g_mask) == 0 {
                g_mods[g_len] = m;
                g_len += 1;
                g_mask |= pm;
                if g_len == n_total {
                    break;
                }
            }
        }
        if g_len == n_total {
            let p = product_of_slice(&g_mods[redundant..n_total]);
            if !found_seed || p > best_info_prod {
                best_info_prod = p;
                best_mods = g_mods;
                found_seed = true;
            }
        }
    }

    struct BnbState<'a> {
        cands: &'a [(u8, u64, bool)],
        n_total: usize,
        redundant: usize,
        best_info_prod: U256,
        best_mods: [u8; MAX_MODULI],
        found: bool,
        cur_mods: [u8; MAX_MODULI],
    }

    fn dfs(st: &mut BnbState<'_>, idx: usize, count: usize, used_mask: u64, info_prod: U256) {
        if count == st.n_total {
            if !st.found || info_prod > st.best_info_prod {
                st.best_info_prod = info_prod;
                st.best_mods = st.cur_mods;
                st.found = true;
            }
            return;
        }
        let rem = st.n_total - count;
        if idx + rem > st.cands.len() {
            return;
        }

        let skip_checks = st.redundant.saturating_sub(count);
        let mut ub = info_prod;
        let mut k = 0usize;
        let mut j = idx;
        while k < rem && j < st.cands.len() {
            let (m, pm, _) = st.cands[j];
            if (pm & used_mask) == 0 {
                if k >= skip_checks {
                    ub = match ub.checked_mul_u64(m as u64) {
                        Some(v) => v,
                        None => return,
                    };
                }
                k += 1;
            }
            j += 1;
        }
        if k < rem || (st.found && ub <= st.best_info_prod) {
            return;
        }

        let (m, pm, dominant) = st.cands[idx];
        if (pm & used_mask) == 0 {
            st.cur_mods[count] = m;
            let next_prod = if count >= st.redundant {
                match info_prod.checked_mul_u64(m as u64) {
                    Some(v) => v,
                    None => return,
                }
            } else {
                info_prod
            };
            dfs(st, idx + 1, count + 1, used_mask | pm, next_prod);
        }
        if !dominant {
            dfs(st, idx + 1, count, used_mask, info_prod);
        }
    }

    let mut st = BnbState {
        cands,
        n_total,
        redundant,
        best_info_prod,
        best_mods,
        found: found_seed,
        cur_mods: [0u8; MAX_MODULI],
    };
    dfs(&mut st, 0, 0, 0, U256::ONE);

    if st.found {
        Some((st.best_mods, st.best_info_prod))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Residue Encoding & Pure-Integer Modular GEMM Helpers
// ---------------------------------------------------------------------------

/// Reduce signed `i32` into symmetric centered `i8` residue `[-floor(m/2), floor(m/2)]`.
#[inline]
pub fn center_mod_i8(val: i32, modulus: u8) -> i8 {
    let m = modulus as i32;
    let mut r = val.rem_euclid(m);
    if r > m / 2 {
        r -= m;
    }
    r as i8
}

/// Reduce signed `i128` into symmetric centered `i8` residue `[-floor(m/2), floor(m/2)]`.
#[inline]
pub fn center_mod_i128(val: i128, modulus: u8) -> i8 {
    let m = modulus as i128;
    let mut r = val.rem_euclid(m);
    if r > m / 2 {
        r -= m;
    }
    r as i8
}

/// Encode signed `i128` matrix/vector entries into one centered `i8` residue shard for `modulus`.
pub fn encode_i128_shard(
    modulus: u8,
    values: &[i128],
    out_shard: &mut [i8],
) -> Result<(), RrnsError> {
    if modulus < 2 {
        return Err(RrnsError::ModulusExceedsI32Bound);
    }
    if out_shard.len() < values.len() {
        return Err(RrnsError::BufferTooSmall {
            need: values.len(),
            have: out_shard.len(),
        });
    }
    for (idx, &v) in values.iter().enumerate() {
        out_shard[idx] = center_mod_i128(v, modulus);
    }
    Ok(())
}

/// Encode signed `i128` matrix/vector entries across all shards of `plan`.
pub fn encode_i128_all(
    plan: &RrnsOffloadPlan,
    values: &[i128],
    out_shards: &mut [i8],
) -> Result<(), RrnsError> {
    let n_elem = values.len();
    let need = plan.len().checked_mul(n_elem).ok_or(RrnsError::InvalidDimension)?;
    if out_shards.len() < need {
        return Err(RrnsError::BufferTooSmall {
            need,
            have: out_shards.len(),
        });
    }
    for (s, &m) in plan.moduli().iter().enumerate() {
        encode_i128_shard(m, values, &mut out_shards[s * n_elem..(s + 1) * n_elem])?;
    }
    Ok(())
}

/// Encode row-major `A (m x k)` from raw IEEE-754 `f64` bits with per-row shifts into one shard.
pub fn encode_f64_bits_row_scaled_shard(
    modulus: u8,
    a_bits: &[u64],
    m: usize,
    k: usize,
    row_shifts: &[i32],
    out_shard: &mut [i8],
) -> Result<(), RrnsError> {
    if modulus < 2 {
        return Err(RrnsError::ModulusExceedsI32Bound);
    }
    let elems = m.checked_mul(k).ok_or(RrnsError::InvalidDimension)?;
    if a_bits.len() < elems {
        return Err(RrnsError::BufferTooSmall {
            need: elems,
            have: a_bits.len(),
        });
    }
    if row_shifts.len() < m {
        return Err(RrnsError::BufferTooSmall {
            need: m,
            have: row_shifts.len(),
        });
    }
    if out_shard.len() < elems {
        return Err(RrnsError::BufferTooSmall {
            need: elems,
            have: out_shard.len(),
        });
    }
    for i in 0..m {
        let sh = row_shifts[i];
        for t in 0..k {
            let idx = i * k + t;
            let scaled = f64_bits_to_scaled_i128(a_bits[idx], sh)?;
            out_shard[idx] = center_mod_i128(scaled, modulus);
        }
    }
    Ok(())
}

/// Encode row-major `B (k x n)` from raw IEEE-754 `f64` bits with per-column shifts into one shard.
pub fn encode_f64_bits_col_scaled_shard(
    modulus: u8,
    b_bits: &[u64],
    k: usize,
    n: usize,
    col_shifts: &[i32],
    out_shard: &mut [i8],
) -> Result<(), RrnsError> {
    if modulus < 2 {
        return Err(RrnsError::ModulusExceedsI32Bound);
    }
    let elems = k.checked_mul(n).ok_or(RrnsError::InvalidDimension)?;
    if b_bits.len() < elems {
        return Err(RrnsError::BufferTooSmall {
            need: elems,
            have: b_bits.len(),
        });
    }
    if col_shifts.len() < n {
        return Err(RrnsError::BufferTooSmall {
            need: n,
            have: col_shifts.len(),
        });
    }
    if out_shard.len() < elems {
        return Err(RrnsError::BufferTooSmall {
            need: elems,
            have: out_shard.len(),
        });
    }
    for t in 0..k {
        for j in 0..n {
            let idx = t * n + j;
            let scaled = f64_bits_to_scaled_i128(b_bits[idx], col_shifts[j])?;
            out_shard[idx] = center_mod_i128(scaled, modulus);
        }
    }
    Ok(())
}

/// Single-modulus INT8 GEMM (`A[m,k] * B[k,n] mod* modulus`) modeling `IMMA` / AVX-VNNI
/// with checked `i32` accumulation.
pub fn int8_mod_gemm_shard(
    modulus: u8,
    m: usize,
    n: usize,
    k: usize,
    a_shard: &[i8],
    b_shard: &[i8],
    c_out: &mut [i8],
) -> Result<(), RrnsError> {
    if modulus < 2 {
        return Err(RrnsError::ModulusExceedsI32Bound);
    }
    let r_bound = (modulus as u128) / 2;
    if (k as u128) * r_bound * r_bound > i32::MAX as u128 {
        return Err(RrnsError::ModulusExceedsI32Bound);
    }
    let a_need = m.checked_mul(k).ok_or(RrnsError::InvalidDimension)?;
    let b_need = k.checked_mul(n).ok_or(RrnsError::InvalidDimension)?;
    let c_need = m.checked_mul(n).ok_or(RrnsError::InvalidDimension)?;
    if a_shard.len() < a_need {
        return Err(RrnsError::BufferTooSmall {
            need: a_need,
            have: a_shard.len(),
        });
    }
    if b_shard.len() < b_need {
        return Err(RrnsError::BufferTooSmall {
            need: b_need,
            have: b_shard.len(),
        });
    }
    if c_out.len() < c_need {
        return Err(RrnsError::BufferTooSmall {
            need: c_need,
            have: c_out.len(),
        });
    }
    for i in 0..m {
        for j in 0..n {
            let mut acc: i32 = 0;
            for t in 0..k {
                let prod = (a_shard[i * k + t] as i32) * (b_shard[t * n + j] as i32);
                acc = acc.checked_add(prod).ok_or(RrnsError::ModulusExceedsI32Bound)?;
            }
            c_out[i * n + j] = center_mod_i8(acc, modulus);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// RRNS Recovery Outcomes & Precision Metadata
// ---------------------------------------------------------------------------

/// Metadata returned when more than `r` shards dropped under deadline and
/// reconstruction degrades gracefully to the best surviving residue subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DegradedPrecision {
    pub achieved_bits: u32,
    pub target_bits: u32,
    pub achieved_operand_bits: u32,
    pub surviving_shards: usize,
    pub required_shards: usize,
    pub dropped_shards: usize,
    pub surviving_mask: u32,
    pub achieved_product: U256,
}

/// Recovery status for an individual element or scalar dot product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryStatus {
    /// All `n` shards agreed within `(-M_info/2, M_info/2)`.
    Clean,
    /// Single corrupted shard detected via syndrome tables and corrected exactly.
    CorrectedSingleFault { modulus_idx: usize, modulus: u8 },
    /// `1..=r` shards dropped; exact result recovered from surviving `>= k_info` shards.
    RecoveredErasures {
        erased_shards: usize,
        parity_checked: bool,
    },
    /// Up to `r - 2` erasures AND 1 silent fault recovered simultaneously (`r >= 3`).
    RecoveredErasuresAndFault {
        erased_shards: usize,
        modulus_idx: usize,
        modulus: u8,
    },
    /// More than `r` shards dropped; best surviving subset precision achieved.
    Degraded(DegradedPrecision),
}

/// Exact `i128` element recovery outcome with achieved vs target dynamic range bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElementRecovery<T> {
    pub value: T,
    pub status: RecoveryStatus,
    pub achieved_bits: u32,
    pub target_bits: u32,
}

/// Arbitrary-width signed `U256` element recovery outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElementRecoveryU256 {
    pub is_neg: bool,
    pub abs_val: U256,
    pub status: RecoveryStatus,
    pub achieved_bits: u32,
}

/// Standalone RRNS recovery helper for scalar residue slices.
pub fn reconstruct_with_recovery(
    plan: &RrnsOffloadPlan,
    residues: &[Option<i8>],
) -> Result<ElementRecovery<i128>, RrnsError> {
    plan.reconstruct_with_recovery(residues)
}

// ---------------------------------------------------------------------------
// Heterogeneous Multi-Peer Shard Scheduler (`RrnsShardScheduler`)
// ---------------------------------------------------------------------------

/// Reason a shard transitioned to [`ShardState::Dropped`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropReason {
    PeerDisconnected,
    LeaseExpired,
    DeadlineExceeded,
    ExplicitDrop,
}

/// Per-shard lease lifecycle (`Assigned -> Completed | Dropped | Corrupted`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardState {
    Assigned,
    Completed,
    Dropped(DropReason),
    Corrupted,
}

/// Assignment record for one RRNS modulus slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RrnsShardAssignment {
    pub shard_idx: usize,
    pub modulus: u8,
    pub role: ShardRole,
    pub target: ExecutionTarget,
    pub job_id: u64,
    pub lease: Option<OffloadLease>,
    pub attenuated_rights: u64,
    pub state: ShardState,
}

/// Configuration for dispatching an RRNS matrix workload across `X9` peers + local CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RrnsDispatchConfig {
    pub base_workload: ComputeWorkload,
    pub now_us: u64,
    pub ttl_us: u64,
    /// Optional explicit count of smallest tail info moduli anchored to local CPU
    /// (when local fits VRAM and has free compute capacity). `None` uses adaptive
    /// pure-integer placement.
    pub local_tail_shards: Option<usize>,
    /// Spread bulk shards across eligible AC LAN peers for single-peer fault isolation.
    pub fault_spread: bool,
}

impl RrnsDispatchConfig {
    pub const fn new(base_workload: ComputeWorkload, now_us: u64, ttl_us: u64) -> Self {
        Self {
            base_workload,
            now_us,
            ttl_us,
            local_tail_shards: None,
            fault_spread: true,
        }
    }
}

/// Active batch of scheduled RRNS shards tied to a [`RrnsOffloadPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RrnsShardBatch {
    pub plan: RrnsOffloadPlan,
    pub per_shard_workload: ComputeWorkload,
    pub shards: Vec<RrnsShardAssignment>,
}

impl RrnsShardBatch {
    /// Look up the assignment record for `shard_idx`.
    pub fn shard(&self, shard_idx: usize) -> Option<&RrnsShardAssignment> {
        self.shards.get(shard_idx)
    }

    /// Count how many shards are currently assigned to `target`.
    pub fn count_for_target(&self, target: ExecutionTarget) -> usize {
        self.shards.iter().filter(|s| s.target == target).count()
    }

    /// Mark shard `shard_idx` as `Completed` and complete its remote lease in `sched` if remote.
    pub fn complete_shard(
        &mut self,
        sched: &mut X9OffloadScheduler,
        shard_idx: usize,
    ) -> Result<(), RrnsError> {
        let shard = self
            .shards
            .get_mut(shard_idx)
            .ok_or(RrnsError::InvalidShardIndex)?;
        if shard.state != ShardState::Assigned {
            return Err(RrnsError::InvalidShardState);
        }
        if let Some(lease) = shard.lease {
            let _ = sched.complete_lease(lease.job_id, lease.generation);
        }
        shard.state = ShardState::Completed;
        Ok(())
    }

    /// Mark shard `shard_idx` as `Dropped` (e.g., missed deadline before completion).
    pub fn drop_shard(&mut self, shard_idx: usize, reason: DropReason) -> Result<(), RrnsError> {
        let shard = self
            .shards
            .get_mut(shard_idx)
            .ok_or(RrnsError::InvalidShardIndex)?;
        if shard.state == ShardState::Assigned || shard.state == ShardState::Completed {
            shard.state = ShardState::Dropped(reason);
            Ok(())
        } else {
            Err(RrnsError::InvalidShardState)
        }
    }

    /// Propagate a peer disconnect from `X9OffloadScheduler` into shard lifecycle states.
    pub fn on_peer_disconnect(
        &mut self,
        sched: &mut X9OffloadScheduler,
        peer_id: PeerId,
    ) -> Vec<FallbackAction> {
        let actions = sched.on_peer_disconnect(peer_id);
        for shard in &mut self.shards {
            if shard.target == ExecutionTarget::RemotePeer(peer_id)
                && shard.state == ShardState::Assigned
            {
                shard.state = ShardState::Dropped(DropReason::PeerDisconnected);
            }
        }
        actions
    }

    /// Propagate lease expiry cleanup from `X9OffloadScheduler` into shard lifecycle states.
    pub fn prune_expired_leases(
        &mut self,
        sched: &mut X9OffloadScheduler,
        now_us: u64,
    ) -> Vec<FallbackAction> {
        let actions = sched.prune_expired_leases(now_us);
        let expired_jobs: BTreeSet<u64> = actions
            .iter()
            .map(|&FallbackAction::RequeueLocal(job_id)| job_id)
            .collect();
        for shard in &mut self.shards {
            if shard.state == ShardState::Assigned && expired_jobs.contains(&shard.job_id) {
                shard.state = ShardState::Dropped(DropReason::LeaseExpired);
            }
        }
        actions
    }
}

/// Quarantine record emitted when a peer returns a silently corrupted modulus residue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerFaultReport {
    pub peer_id: Option<PeerId>,
    pub modulus_idx: usize,
    pub modulus: u8,
    pub job_id: u64,
    pub quarantined: bool,
    pub revoked_fallbacks: Vec<FallbackAction>,
}

/// Matrix-wide RRNS recovery report returned by [`RrnsShardScheduler::reconstruct_with_recovery`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryReport {
    pub exact_recovery: bool,
    pub degraded: Option<DegradedPrecision>,
    pub fault_shard_mask: u32,
    pub corrected_elements: usize,
    pub erased_shards: usize,
    pub fault_reports: Vec<PeerFaultReport>,
}

/// Heterogeneous RRNS shard scheduler layered on top of [`X9OffloadScheduler`].
#[derive(Clone, Debug, Default)]
pub struct RrnsShardScheduler {
    quarantined_peers: BTreeSet<PeerId>,
    last_refusals: Vec<(PeerId, PeerRefusalReason)>,
}

impl RrnsShardScheduler {
    pub const fn new() -> Self {
        Self {
            quarantined_peers: BTreeSet::new(),
            last_refusals: Vec::new(),
        }
    }

    /// Returns `true` if `peer_id` is currently quarantined for Byzantine residue corruption.
    pub fn is_quarantined(&self, peer_id: PeerId) -> bool {
        self.quarantined_peers.contains(&peer_id)
    }

    /// Quarantine `peer_id` and revoke/prune it in `X9OffloadScheduler`.
    pub fn quarantine_peer(
        &mut self,
        sched: &mut X9OffloadScheduler,
        peer_id: PeerId,
    ) -> Vec<FallbackAction> {
        self.quarantined_peers.insert(peer_id);
        sched.prune_peer(peer_id)
    }

    /// Explicitly clear quarantine on `peer_id` (e.g., after peer attestation/reset).
    pub fn clear_quarantine(&mut self, peer_id: PeerId) -> bool {
        self.quarantined_peers.remove(&peer_id)
    }

    /// Refusal diagnostics recorded during the most recent [`Self::dispatch`] call.
    pub fn last_refusals(&self) -> &[(PeerId, PeerRefusalReason)] {
        &self.last_refusals
    }

    /// Schedule all `plan.len()` RRNS modulus shards across local CPU and eligible `X9` LAN peers.
    ///
    /// - Under `OffloadPolicy::LocalOnly` or when no authenticated eligible peer beats local cost,
    ///   all shards execute locally.
    /// - Under hybrid LAN offload, small tail info moduli are anchored to local CPU (if local
    ///   fits shard VRAM and has CPU capacity) or the lowest-RTT fastest peer, while bulk moduli
    ///   are distributed across authenticated LAN peers (`rtx3070` / server pods) respecting VRAM,
    ///   capability rights (`CAP_RIGHT_GPU_COMPUTE`, `CAP_RIGHT_LLM_INFER`, etc.), RTT, battery
    ///   penalties, and queue depth.
    pub fn dispatch(
        &mut self,
        sched: &mut X9OffloadScheduler,
        plan: &RrnsOffloadPlan,
        cfg: &RrnsDispatchConfig,
    ) -> Result<RrnsShardBatch, RrnsError> {
        if !plan.certify_i32_accumulator() {
            return Err(RrnsError::ModulusExceedsI32Bound);
        }
        let n_shards = plan.len();
        let shard_workload = scale_workload_per_shard(cfg.base_workload, n_shards as u32);
        let req_vram = shard_workload.required_vram_mb();
        let req_rights = shard_workload.required_cap_rights();

        self.last_refusals.clear();
        let mut eligible_count = 0usize;
        for (&peer_id, peer) in &sched.peers {
            if self.quarantined_peers.contains(&peer_id) {
                self.last_refusals
                    .push((peer_id, PeerRefusalReason::Unauthenticated));
                continue;
            }
            match sched.evaluate_peer(peer, shard_workload) {
                Ok(_) => eligible_count += 1,
                Err(reason) => self.last_refusals.push((peer_id, reason)),
            }
        }

        let mut targets = [ExecutionTarget::Local; MAX_MODULI];

        if sched.policy() != OffloadPolicy::LocalOnly && eligible_count > 0 {
            let local_cost = sched.evaluate_local(shard_workload);
            let local_fits_vram = sched.local.free_vram_mb >= req_vram;
            let local_has_cpu = sched.local.cpu_cores_free > 0 || sched.local.gpu_score > 0;

            let local_tail_count = if !local_fits_vram || !local_has_cpu {
                0
            } else if let Some(explicit) = cfg.local_tail_shards {
                explicit.min(plan.k_info())
            } else if n_shards >= 3 {
                // Anchor 1 small tail info modulus (or 2 when local has >= 8 free CPU cores
                // and schedule is wide) to local CPU for zero-RTT tail execution + fault diversity.
                let auto = if sched.local.cpu_cores_free >= 8 && plan.k_info() >= 6 {
                    2
                } else {
                    1
                };
                auto.min(plan.k_info())
            } else {
                0
            };

            let bulk_end = n_shards - local_tail_count;
            let mut assigned_counts: Vec<(PeerId, usize)> = Vec::new();

            // When local cannot take the tail info shard, assign the smallest info modulus
            // (`n_shards - 1`) first so it lands on the lowest-RTT fastest peer before bulk spread.
            let assign_order: Vec<usize> = if local_tail_count == 0 && bulk_end >= 2 {
                let mut order = Vec::with_capacity(bulk_end);
                order.push(bulk_end - 1);
                order.extend(0..(bulk_end - 1));
                order
            } else {
                (0..bulk_end).collect()
            };

            // Assign bulk shards across eligible LAN peers while temporarily updating peer
            // VRAM/queue state so subsequent shards balance accurately.
            for idx in assign_order {
                let chosen = self.pick_best_peer_for_shard(
                    sched,
                    shard_workload,
                    local_cost,
                    cfg.fault_spread,
                    &assigned_counts,
                );
                if let Some(peer_id) = chosen {
                    targets[idx] = ExecutionTarget::RemotePeer(peer_id);
                    if let Some(entry) = assigned_counts.iter_mut().find(|(id, _)| *id == peer_id) {
                        entry.1 += 1;
                    } else {
                        assigned_counts.push((peer_id, 1));
                    }
                    if let Some(peer) = sched.peers.get_mut(&peer_id) {
                        peer.free_vram_mb = peer.free_vram_mb.saturating_sub(req_vram);
                        peer.queue_depth = peer.queue_depth.saturating_add(1);
                    }
                } else {
                    targets[idx] = ExecutionTarget::Local;
                }
            }

            // Revert the temporary capacity preview before issuing real leases in index order 0..n
            // so `job_id` and `generation` stay monotonically ordered by `shard_idx`.
            for (peer_id, count) in assigned_counts {
                if let Some(peer) = sched.peers.get_mut(&peer_id) {
                    peer.free_vram_mb = peer
                        .free_vram_mb
                        .saturating_add(req_vram.saturating_mul(count as u32));
                    peer.queue_depth = peer.queue_depth.saturating_sub(count as u32);
                }
            }
        }

        // Materialize leases in `X9OffloadScheduler` in shard index order 0..n_shards.
        let mut shards = Vec::with_capacity(n_shards);
        for (idx, &target) in targets.iter().enumerate().take(n_shards) {
            let modulus = plan.moduli()[idx];
            let role = plan.shard_role(idx);
            let job_id = sched.next_job_id;
            sched.next_job_id = sched.next_job_id.saturating_add(1);
            sched.stats.jobs_submitted = sched.stats.jobs_submitted.saturating_add(1);

            let (lease, attenuated_rights) = match target {
                ExecutionTarget::Local => {
                    sched.stats.jobs_local = sched.stats.jobs_local.saturating_add(1);
                    (None, 0)
                }
                ExecutionTarget::RemotePeer(peer_id) => {
                    let rights = sched
                        .peers
                        .get(&peer_id)
                        .map(|p| p.cap_rights_mask & req_rights)
                        .unwrap_or(0);
                    if let Some(peer) = sched.peers.get_mut(&peer_id) {
                        peer.free_vram_mb = peer.free_vram_mb.saturating_sub(req_vram);
                        peer.queue_depth = peer.queue_depth.saturating_add(1);
                    }
                    sched.generation = sched.generation.saturating_add(1);
                    let lease = OffloadLease {
                        job_id,
                        peer_id,
                        generation: sched.generation,
                        expires_us: cfg.now_us.saturating_add(cfg.ttl_us),
                    };
                    sched.active_leases.insert(
                        job_id,
                        ActiveLeaseRecord {
                            lease,
                            reserved_vram_mb: req_vram,
                            attenuated_rights: rights,
                        },
                    );
                    sched.stats.jobs_offloaded = sched.stats.jobs_offloaded.saturating_add(1);
                    (Some(lease), rights)
                }
            };

            shards.push(RrnsShardAssignment {
                shard_idx: idx,
                modulus,
                role,
                target,
                job_id,
                lease,
                attenuated_rights,
                state: ShardState::Assigned,
            });
        }

        Ok(RrnsShardBatch {
            plan: *plan,
            per_shard_workload: shard_workload,
            shards,
        })
    }

    fn pick_best_peer_for_shard(
        &self,
        sched: &X9OffloadScheduler,
        shard_workload: ComputeWorkload,
        local_cost: u64,
        fault_spread: bool,
        assigned_counts: &[(PeerId, usize)],
    ) -> Option<PeerId> {
        // Tuple: (effective_cost, rtt_us, free_vram_mb, node_id)
        let mut best: Option<(u64, u32, u32, PeerId)> = None;

        for peer in sched.peers.values() {
            if self.quarantined_peers.contains(&peer.node_id) {
                continue;
            }
            let Ok(base_cost) = sched.evaluate_peer(peer, shard_workload) else {
                continue;
            };
            // Never pick a peer whose raw cost doesn't beat local execution (e.g., high RTT
            // or heavy battery penalty when local fits VRAM).
            if base_cost >= local_cost {
                continue;
            }

            let count_on_peer = assigned_counts
                .iter()
                .find(|(id, _)| *id == peer.node_id)
                .map(|(_, c)| *c)
                .unwrap_or(0);

            let effective_cost = if fault_spread && count_on_peer > 0 {
                let spread_step = (base_cost / 2).max(100);
                base_cost.saturating_add((count_on_peer as u64).saturating_mul(spread_step))
            } else {
                base_cost
            };

            let better = match best {
                None => true,
                Some((b_cost, b_rtt, b_vram, b_id)) => {
                    effective_cost < b_cost
                        || (effective_cost == b_cost && peer.rtt_us < b_rtt)
                        || (effective_cost == b_cost
                            && peer.rtt_us == b_rtt
                            && peer.free_vram_mb > b_vram)
                        || (effective_cost == b_cost
                            && peer.rtt_us == b_rtt
                            && peer.free_vram_mb == b_vram
                            && peer.node_id < b_id)
                }
            };
            if better {
                best = Some((effective_cost, peer.rtt_us, peer.free_vram_mb, peer.node_id));
            }
        }

        best.map(|(_, _, _, id)| id)
    }

    /// Reconstruct an `m * n` `i128` matrix from peer shard outputs with full RRNS
    /// fault detection, single-modulus silent corruption recovery, peer quarantine,
    /// and graceful anytime precision degradation.
    ///
    /// `shard_outputs` has length `batch.plan.len()`:
    /// - `Some(slice)` provides `elems` residues from that shard.
    /// - `None` indicates an erased/dropped shard (disconnect, timeout, deadline).
    pub fn reconstruct_with_recovery(
        &mut self,
        sched: &mut X9OffloadScheduler,
        batch: &mut RrnsShardBatch,
        shard_outputs: &[Option<&[i8]>],
        out_values: &mut [i128],
    ) -> Result<RecoveryReport, RrnsError> {
        let mut out_u256 = Vec::with_capacity(out_values.len());
        out_u256.resize(out_values.len(), (false, U256::ZERO));
        let report =
            self.reconstruct_u256_matrix_with_recovery(sched, batch, shard_outputs, &mut out_u256)?;
        for (dst, &(is_neg, abs_val)) in out_values.iter_mut().zip(out_u256.iter()) {
            *dst = signed_u256_to_i128(is_neg, abs_val)?;
        }
        Ok(report)
    }

    /// Matrix recovery into IEEE-754 `f64` bit patterns (`+soft-float` safe pure integer).
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_f64_bits_with_recovery(
        &mut self,
        sched: &mut X9OffloadScheduler,
        batch: &mut RrnsShardBatch,
        shard_outputs: &[Option<&[i8]>],
        m: usize,
        n: usize,
        row_shifts: &[i32],
        col_shifts: &[i32],
        out_f64_bits: &mut [u64],
    ) -> Result<RecoveryReport, RrnsError> {
        let elems = m.checked_mul(n).ok_or(RrnsError::InvalidDimension)?;
        if row_shifts.len() < m {
            return Err(RrnsError::BufferTooSmall {
                need: m,
                have: row_shifts.len(),
            });
        }
        if col_shifts.len() < n {
            return Err(RrnsError::BufferTooSmall {
                need: n,
                have: col_shifts.len(),
            });
        }
        if out_f64_bits.len() < elems {
            return Err(RrnsError::BufferTooSmall {
                need: elems,
                have: out_f64_bits.len(),
            });
        }

        let mut out_u256 = Vec::with_capacity(elems);
        out_u256.resize(elems, (false, U256::ZERO));
        let report =
            self.reconstruct_u256_matrix_with_recovery(sched, batch, shard_outputs, &mut out_u256)?;
        for i in 0..m {
            for j in 0..n {
                let idx = i * n + j;
                let (is_neg, abs_val) = out_u256[idx];
                out_f64_bits[idx] =
                    u256_to_f64_bits(is_neg, abs_val, row_shifts[i] + col_shifts[j]);
            }
        }
        Ok(report)
    }

    /// Matrix recovery into `f64` values via `f64::from_bits` (zero FPU arithmetic).
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_f64_with_recovery(
        &mut self,
        sched: &mut X9OffloadScheduler,
        batch: &mut RrnsShardBatch,
        shard_outputs: &[Option<&[i8]>],
        m: usize,
        n: usize,
        row_shifts: &[i32],
        col_shifts: &[i32],
        out_f64: &mut [f64],
    ) -> Result<RecoveryReport, RrnsError> {
        let elems = m.checked_mul(n).ok_or(RrnsError::InvalidDimension)?;
        if out_f64.len() < elems {
            return Err(RrnsError::BufferTooSmall {
                need: elems,
                have: out_f64.len(),
            });
        }
        let mut bits_buf = Vec::with_capacity(elems);
        bits_buf.resize(elems, 0u64);
        let report = self.reconstruct_f64_bits_with_recovery(
            sched,
            batch,
            shard_outputs,
            m,
            n,
            row_shifts,
            col_shifts,
            &mut bits_buf,
        )?;
        for (dst, &bits) in out_f64.iter_mut().zip(bits_buf.iter()) {
            *dst = f64::from_bits(bits);
        }
        Ok(report)
    }

    fn reconstruct_u256_matrix_with_recovery(
        &mut self,
        sched: &mut X9OffloadScheduler,
        batch: &mut RrnsShardBatch,
        shard_outputs: &[Option<&[i8]>],
        out_u256: &mut [(bool, U256)],
    ) -> Result<RecoveryReport, RrnsError> {
        let n_shards = batch.plan.len();
        if batch.shards.len() != n_shards {
            return Err(RrnsError::MismatchedPlan);
        }
        if shard_outputs.len() < n_shards {
            return Err(RrnsError::BufferTooSmall {
                need: n_shards,
                have: shard_outputs.len(),
            });
        }

        let elems = out_u256.len();
        if elems == 0 {
            return Err(RrnsError::InvalidDimension);
        }
        let mut erased_shards = 0usize;
        for (s, shard_opt) in shard_outputs.iter().enumerate().take(n_shards) {
            match shard_opt {
                Some(slice) => {
                    if slice.len() < elems {
                        return Err(RrnsError::BufferTooSmall {
                            need: elems,
                            have: slice.len(),
                        });
                    }
                    if batch.shards[s].state == ShardState::Assigned {
                        if let Some(lease) = batch.shards[s].lease {
                            let _ = sched.complete_lease(lease.job_id, lease.generation);
                        }
                        batch.shards[s].state = ShardState::Completed;
                    }
                }
                None => {
                    erased_shards += 1;
                    if batch.shards[s].state == ShardState::Assigned {
                        batch.shards[s].state = ShardState::Dropped(DropReason::DeadlineExceeded);
                    }
                }
            }
        }

        let mut fault_shard_mask = 0u32;
        let mut corrected_elements = 0usize;
        let mut degraded: Option<DegradedPrecision> = None;
        let mut elem_residues = [None; MAX_MODULI];

        for (elem_idx, out_slot) in out_u256.iter_mut().enumerate() {
            for s in 0..n_shards {
                elem_residues[s] = shard_outputs[s].map(|slice| slice[elem_idx]);
            }
            let rec = batch
                .plan
                .reconstruct_u256_with_recovery(&elem_residues[..n_shards])?;
            *out_slot = (rec.is_neg, rec.abs_val);

            match rec.status {
                RecoveryStatus::Clean | RecoveryStatus::RecoveredErasures { .. } => {}
                RecoveryStatus::CorrectedSingleFault { modulus_idx, .. }
                | RecoveryStatus::RecoveredErasuresAndFault { modulus_idx, .. } => {
                    fault_shard_mask |= 1u32 << modulus_idx;
                    corrected_elements += 1;
                }
                RecoveryStatus::Degraded(deg) => {
                    degraded = Some(deg);
                }
            }
        }

        // Flag every offending shard & quarantine/revoke its PeerId in `X9OffloadScheduler`.
        let mut fault_reports = Vec::new();
        for s in 0..n_shards {
            if ((fault_shard_mask >> s) & 1) == 0 {
                continue;
            }
            batch.shards[s].state = ShardState::Corrupted;
            let modulus = batch.shards[s].modulus;
            let job_id = batch.shards[s].job_id;
            match batch.shards[s].target {
                ExecutionTarget::RemotePeer(peer_id) => {
                    let already_quarantined = self.is_quarantined(peer_id);
                    let revoked_fallbacks = if already_quarantined {
                        Vec::new()
                    } else {
                        self.quarantine_peer(sched, peer_id)
                    };
                    // Mark any other Assigned shards on the quarantined peer as Dropped.
                    for other in &mut batch.shards {
                        if other.shard_idx != s
                            && other.target == ExecutionTarget::RemotePeer(peer_id)
                            && other.state == ShardState::Assigned
                        {
                            other.state = ShardState::Dropped(DropReason::PeerDisconnected);
                        }
                    }
                    fault_reports.push(PeerFaultReport {
                        peer_id: Some(peer_id),
                        modulus_idx: s,
                        modulus,
                        job_id,
                        quarantined: true,
                        revoked_fallbacks,
                    });
                }
                ExecutionTarget::Local => {
                    fault_reports.push(PeerFaultReport {
                        peer_id: None,
                        modulus_idx: s,
                        modulus,
                        job_id,
                        quarantined: false,
                        revoked_fallbacks: Vec::new(),
                    });
                }
            }
        }

        let exact_recovery = degraded.is_none();
        Ok(RecoveryReport {
            exact_recovery,
            degraded,
            fault_shard_mask,
            corrected_elements,
            erased_shards,
            fault_reports,
        })
    }
}

fn scale_workload_per_shard(base: ComputeWorkload, n_shards: u32) -> ComputeWorkload {
    let div = n_shards.max(1);
    match base {
        ComputeWorkload::ZebraLlmInference { vram_mb, tokens } => {
            ComputeWorkload::ZebraLlmInference {
                vram_mb: if vram_mb == 0 { 0 } else { vram_mb.div_ceil(div).max(1) },
                tokens: if tokens == 0 { 0 } else { tokens.div_ceil(div).max(1) },
            }
        }
        ComputeWorkload::PolyamourPathTrace { vram_mb, samples } => {
            ComputeWorkload::PolyamourPathTrace {
                vram_mb: if vram_mb == 0 { 0 } else { vram_mb.div_ceil(div).max(1) },
                samples: if samples == 0 { 0 } else { samples.div_ceil(div).max(1) },
            }
        }
        ComputeWorkload::SplicyVideoEncode { width, height } => {
            ComputeWorkload::SplicyVideoEncode {
                width: if width == 0 { 0 } else { width.div_ceil(div).max(1) },
                height,
            }
        }
        ComputeWorkload::CargoBuildJob { crates_count } => ComputeWorkload::CargoBuildJob {
            crates_count: if crates_count == 0 {
                0
            } else {
                crates_count.div_ceil(div).max(1)
            },
        },
    }
}

// ---------------------------------------------------------------------------
// Pure-Integer Square Root & Extended-GCD Modular Inverse
// ---------------------------------------------------------------------------

fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros() + 1) / 2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

fn mod_inverse_u64(a: u64, m: u64) -> Result<u64, RrnsError> {
    if m <= 1 {
        return Err(RrnsError::ModuliNotPairwiseCoprime);
    }
    let m128 = m as i128;
    let mut t: i128 = 0;
    let mut new_t: i128 = 1;
    let mut r: i128 = m128;
    let mut new_r: i128 = (a % m) as i128;
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    if r != 1 {
        return Err(RrnsError::ModuliNotPairwiseCoprime);
    }
    if t < 0 {
        t += m128;
    }
    Ok(t as u64)
}

// ---------------------------------------------------------------------------
// Comprehensive Verification Suite
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        LocalNodeProfile, CAP_RIGHT_ALL_COMPUTE, CAP_RIGHT_CARGO_BUILD, CAP_RIGHT_GPU_COMPUTE,
        CAP_RIGHT_LLM_INFER, CAP_RIGHT_X9_OFFLOAD,
    };
    use alloc::vec;

    fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    fn rtx3070_peer(node_id: u64) -> LanPeerNode {
        LanPeerNode {
            node_id,
            rtt_us: 400,
            free_vram_mb: 8192,
            gpu_score: 8500,
            cpu_cores_free: 12,
            queue_depth: 0,
            authenticated: true,
            on_battery: false,
            cap_rights_mask: CAP_RIGHT_ALL_COMPUTE,
        }
    }

    fn gpu_server_pod(node_id: u64) -> LanPeerNode {
        LanPeerNode {
            node_id,
            rtt_us: 550,
            free_vram_mb: 24_576,
            gpu_score: 12_000,
            cpu_cores_free: 32,
            queue_depth: 0,
            authenticated: true,
            on_battery: false,
            cap_rights_mask: CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_LLM_INFER,
        }
    }

    fn cpu_server_pod(node_id: u64) -> LanPeerNode {
        LanPeerNode {
            node_id,
            rtt_us: 300,
            free_vram_mb: 0,
            gpu_score: 0,
            cpu_cores_free: 32,
            queue_depth: 0,
            authenticated: true,
            on_battery: false,
            cap_rights_mask: CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_CARGO_BUILD,
        }
    }

    fn verify_plan_certified(plan: &RrnsOffloadPlan, min_info_prod: U256) {
        assert!(plan.certify_i32_accumulator());
        assert!(plan.redundant_count() >= 2);
        assert!(plan.info_product() >= min_info_prod);
        assert!(plan.max_accumulator_abs() <= i32::MAX as u128);

        let mods = plan.moduli();
        let r = plan.redundant_count();
        for i in 0..mods.len() {
            let m_i = mods[i];
            assert!(m_i >= 2 && m_i <= plan.m_max_allowed());
            if i > 0 {
                assert!(m_i < mods[i - 1], "moduli must be strictly descending");
            }
            if i < r {
                assert_eq!(plan.shard_role(i), ShardRole::Check);
                assert!(m_i > plan.info_moduli()[0]);
            } else {
                assert_eq!(plan.shard_role(i), ShardRole::Info);
            }
            for &m_j in &mods[(i + 1)..] {
                assert_eq!(gcd_u32(m_i as u32, m_j as u32), 1);
            }
            let r_max = (m_i as u128) / 2;
            assert!((plan.k_max() as u128) * r_max * r_max <= i32::MAX as u128);

            // Verify CRT cofactor & inverse: M_i * M_i^{-1} == 1 mod m_i.
            let cof = plan.crt_cofactor(i);
            let inv = plan.crt_inv(i) as u64;
            let (_, cof_mod) = cof.div_rem_u64(m_i as u64);
            assert_eq!((cof_mod * inv) % (m_i as u64), 1);

            // Verify info syndrome inverse table: (M_info / m_i) * inv == 1 mod m_c.
            if i >= r {
                let u_i = plan.info_cofactor(i).unwrap();
                for c in 0..r {
                    let m_c = mods[c] as u64;
                    let (_, u_mod_c) = u_i.div_rem_u64(m_c);
                    let syn_inv = plan.syndrome_inv(i, c).unwrap() as u64;
                    assert_eq!((u_mod_c * syn_inv) % m_c, 1);
                }
            }
        }
    }

    #[test]
    fn certified_modulus_selection_and_i32_bound_across_k_max() {
        for &k_max in &[64u32, 1024, 4096] {
            for &bits in &[FP32_MANTISSA_BITS, FP64_MANTISSA_BITS] {
                let plan = RrnsOffloadPlan::for_mantissa(bits, k_max, 2).unwrap();
                let req = U256::from_u64(k_max as u64)
                    .checked_shl(2 * bits + 1)
                    .unwrap()
                    .checked_add(U256::ONE)
                    .unwrap();
                verify_plan_certified(&plan, req);

                let exact =
                    RrnsOffloadPlan::plan_exact(PrecisionTarget::MantissaBits(bits), k_max, 2)
                        .unwrap();
                assert_eq!(plan.moduli(), exact.moduli());
                assert!(plan.info_operand_bits(k_max).unwrap() >= bits);
            }
        }

        // Verify r = 3 and r = 4 extra check moduli at k_max = 1024 / 4096.
        let plan_r3 =
            RrnsOffloadPlan::plan(PrecisionTarget::DynamicRangeBits(64), 1024, 3).unwrap();
        assert_eq!(plan_r3.redundant_count(), 3);
        verify_plan_certified(&plan_r3, U256::ONE.checked_shl(64).unwrap());

        let plan_r4 =
            RrnsOffloadPlan::plan(PrecisionTarget::DynamicRangeBits(48), 4096, 4).unwrap();
        assert_eq!(plan_r4.redundant_count(), 4);
        verify_plan_certified(&plan_r4, U256::ONE.checked_shl(48).unwrap());

        // Verify IMMA / AVX-VNNI i32 accumulator safety forces m_max < 255 above k_max = 133_144.
        assert_eq!(max_modulus_for_k(133_144).unwrap(), 255);
        assert_eq!(max_modulus_for_k(133_145).unwrap(), 253);
        let big_k = 262_144u32;
        assert_eq!(max_modulus_for_k(big_k).unwrap(), 181);
        let plan_big = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, big_k, 2).unwrap();
        let req_big = U256::from_u64(big_k as u64)
            .checked_shl(2 * FP32_MANTISSA_BITS + 1)
            .unwrap()
            .checked_add(U256::ONE)
            .unwrap();
        verify_plan_certified(&plan_big, req_big);
        assert!(plan_big.moduli()[0] <= 181);

        // Reject redundant_count < 2.
        assert_eq!(
            RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 64, 1),
            Err(RrnsError::InsufficientRedundancy)
        );
    }

    #[test]
    fn heterogeneous_sharding_local_cpu_plus_rtx3070_and_server_pod() {
        let mut x9 =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        x9.graft_peer(rtx3070_peer(3070));
        x9.graft_peer(gpu_server_pod(9001));

        let plan = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 1024, 2).unwrap();
        assert_eq!(plan.len(), 10); // 2 check + 8 info moduli

        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 2560,
                tokens: 5120,
            },
            1_000,
            30_000_000,
        );

        let batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();
        assert_eq!(batch.shards.len(), 10);

        let local_shards = batch.count_for_target(ExecutionTarget::Local);
        let rtx_shards = batch.count_for_target(ExecutionTarget::RemotePeer(3070));
        let srv_shards = batch.count_for_target(ExecutionTarget::RemotePeer(9001));

        // Low-latency smallest tail info shard assigned to local CPU; bulk shards spread
        // across both authenticated LAN peers (rtx3070 + server pod).
        assert_eq!(local_shards, 1);
        assert_eq!(batch.shards[9].target, ExecutionTarget::Local);
        assert_eq!(batch.shards[9].role, ShardRole::Info);
        assert!(rtx_shards >= 3, "expected rtx3070 bulk shards, got {}", rtx_shards);
        assert!(srv_shards >= 3, "expected server pod bulk shards, got {}", srv_shards);
        assert_eq!(local_shards + rtx_shards + srv_shards, 10);

        // Check moduli must reside on remote bulk peers and carry strictly attenuated LLM rights.
        for s in 0..2 {
            assert_eq!(batch.shards[s].role, ShardRole::Check);
            assert!(matches!(
                batch.shards[s].target,
                ExecutionTarget::RemotePeer(_)
            ));
            let lease = batch.shards[s].lease.expect("remote check shard needs lease");
            assert_eq!(
                batch.shards[s].attenuated_rights,
                CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_LLM_INFER
            );
            assert_eq!(batch.shards[s].attenuated_rights & CAP_RIGHT_CARGO_BUILD, 0);
            assert_eq!(x9.active_lease(lease.job_id), Some(lease));
        }

        // Verify VRAM & queue depth accounting inside X9OffloadScheduler.
        let per_vram = batch.per_shard_workload.required_vram_mb();
        assert_eq!(
            x9.peer(3070).unwrap().free_vram_mb,
            8192 - per_vram * (rtx_shards as u32)
        );
        assert_eq!(x9.peer(3070).unwrap().queue_depth, rtx_shards as u32);
        assert_eq!(
            x9.peer(9001).unwrap().free_vram_mb,
            24_576 - per_vram * (srv_shards as u32)
        );
        assert_eq!(x9.peer(9001).unwrap().queue_depth, srv_shards as u32);
    }

    #[test]
    fn respects_auth_rights_vram_battery_and_local_only_policies() {
        let mut x9 =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferAcOnly);

        // 1) Unauthenticated peer -> refused.
        let mut unauth = rtx3070_peer(1);
        unauth.authenticated = false;
        x9.graft_peer(unauth);

        // 2) Battery peer under PreferAcOnly -> refused.
        let mut battery = rtx3070_peer(2);
        battery.on_battery = true;
        x9.graft_peer(battery);

        // 3) CPU build pod lacking GPU/LLM rights & VRAM -> refused for LLM.
        x9.graft_peer(cpu_server_pod(3));

        // 4) Small VRAM peer -> refused when shard VRAM exceeds its free VRAM.
        let mut low_vram = rtx3070_peer(4);
        low_vram.free_vram_mb = 128;
        x9.graft_peer(low_vram);

        // 5) One valid AC peer with exact LLM rights.
        x9.graft_peer(gpu_server_pod(5));

        let plan = RrnsOffloadPlan::plan(PrecisionTarget::DynamicRangeBits(48), 64, 2).unwrap();
        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: plan.len() as u32 * 512,
                tokens: 2048,
            },
            100,
            10_000_000,
        );

        let batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();
        for shard in &batch.shards {
            assert!(
                shard.target == ExecutionTarget::Local
                    || shard.target == ExecutionTarget::RemotePeer(5),
                "unexpected peer assignment: {:?}",
                shard.target
            );
        }
        assert!(rrns.last_refusals().contains(&(1, PeerRefusalReason::Unauthenticated)));
        assert!(rrns.last_refusals().contains(&(2, PeerRefusalReason::OnBattery)));
        assert!(rrns
            .last_refusals()
            .contains(&(3, PeerRefusalReason::InsufficientVram)));
        assert!(rrns
            .last_refusals()
            .contains(&(4, PeerRefusalReason::InsufficientVram)));

        // Hotswap to LocalOnly: all shards must run locally with 0 remote leases.
        x9.hotswap_policy(OffloadPolicy::LocalOnly);
        let local_batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();
        assert_eq!(
            local_batch.count_for_target(ExecutionTarget::Local),
            plan.len()
        );
    }

    #[test]
    fn battery_penalty_under_prefer_fastest_avoids_battery_peer_when_local_fits() {
        let local = LocalNodeProfile {
            free_vram_mb: 4096,
            gpu_score: 600,
            cpu_cores_free: 8,
            queue_depth: 0,
            on_battery: false,
        };
        let mut x9 = X9OffloadScheduler::new(local, OffloadPolicy::PreferFastest);
        let mut fast_battery = rtx3070_peer(88);
        fast_battery.gpu_score = 15_000;
        fast_battery.on_battery = true;
        x9.graft_peer(fast_battery);

        let plan = RrnsOffloadPlan::plan(PrecisionTarget::DynamicRangeBits(32), 64, 2).unwrap();
        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 512,
                tokens: 1024,
            },
            0,
            10_000_000,
        );
        let batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();
        // Because local fits VRAM and peer carries BATTERY_PEER_PENALTY, all shards stay Local.
        assert_eq!(batch.count_for_target(ExecutionTarget::Local), plan.len());
    }

    #[test]
    fn single_peer_disconnect_erasure_recovery_recovers_exact_matrix() {
        // 48-bit dynamic range, k_max = 64, r = 4 check moduli -> k_info = 7, total = 11 shards.
        // Distributed across Local (1 shard) + rtx3070 (5? wait: with 3 LAN peers or r=4,
        // wait: with Local(2) + rtx3070(4) + server_pod(4) = 10 or r=4 with 11 shards ->
        // if rtx3070 gets <= 4 shards, disconnecting rtx3070 drops <= r shards => exact!).
        let local = LocalNodeProfile {
            free_vram_mb: 4096,
            gpu_score: 400,
            cpu_cores_free: 8, // anchors 2 tail info shards locally
            queue_depth: 0,
            on_battery: false,
        };
        let mut x9 = X9OffloadScheduler::new(local, OffloadPolicy::PreferAcOnly);
        x9.graft_peer(rtx3070_peer(3070));
        x9.graft_peer(gpu_server_pod(9001));

        let plan = RrnsOffloadPlan::plan(PrecisionTarget::DynamicRangeBits(40), 64, 4).unwrap();
        // k_info = 6, r = 4 => 10 shards: Local=2, rtx3070=4, server_pod=4.
        assert_eq!(plan.k_info(), 6);
        assert_eq!(plan.redundant_count(), 4);
        assert_eq!(plan.len(), 10);

        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 2560,
                tokens: 4096,
            },
            1_000,
            30_000_000,
        );
        let mut batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();
        let rtx_count = batch.count_for_target(ExecutionTarget::RemotePeer(3070));
        assert!(rtx_count <= 4, "rtx_count={} must be <= r=4", rtx_count);

        // Compute exact INT8 modular GEMM shards for 2 x 4 x 2 matrix with large i128 entries.
        const M: usize = 2;
        const K: usize = 4;
        const N: usize = 2;
        let a: [i128; M * K] = [12_345, -67_890, 54_321, -11_111, 99_999, -42, 77_777, -8_888];
        let b: [i128; K * N] = [3_333, -4_444, 5_555, -6_666, 7_777, -8_888, 9_999, -1_234];
        let mut expected = [0i128; M * N];
        for i in 0..M {
            for j in 0..N {
                let mut acc = 0i128;
                for t in 0..K {
                    acc += a[i * K + t] * b[t * N + j];
                }
                expected[i * N + j] = acc;
            }
        }

        let n_mod = plan.len();
        let mut a_shards = vec![0i8; n_mod * M * K];
        let mut b_shards = vec![0i8; n_mod * K * N];
        let mut c_shards = vec![0i8; n_mod * M * N];
        encode_i128_all(&plan, &a, &mut a_shards).unwrap();
        encode_i128_all(&plan, &b, &mut b_shards).unwrap();
        for s in 0..n_mod {
            int8_mod_gemm_shard(
                plan.moduli()[s],
                M,
                N,
                K,
                &a_shards[s * M * K..(s + 1) * M * K],
                &b_shards[s * K * N..(s + 1) * K * N],
                &mut c_shards[s * M * N..(s + 1) * M * N],
            )
            .unwrap();
        }

        // Simulate abrupt mid-job disconnect of RTX 3070 peer!
        let actions = batch.on_peer_disconnect(&mut x9, 3070);
        assert_eq!(actions.len(), rtx_count);
        assert!(x9.peer(3070).is_none());

        let mut shard_outputs: Vec<Option<&[i8]>> = Vec::with_capacity(n_mod);
        for s in 0..n_mod {
            if batch.shards[s].target == ExecutionTarget::RemotePeer(3070) {
                assert_eq!(
                    batch.shards[s].state,
                    ShardState::Dropped(DropReason::PeerDisconnected)
                );
                shard_outputs.push(None);
            } else {
                shard_outputs.push(Some(&c_shards[s * M * N..(s + 1) * M * N]));
            }
        }

        let mut recovered = [0i128; M * N];
        let report = rrns
            .reconstruct_with_recovery(&mut x9, &mut batch, &shard_outputs, &mut recovered)
            .unwrap();

        assert!(report.exact_recovery);
        assert!(report.degraded.is_none());
        assert_eq!(report.erased_shards, rtx_count);
        assert_eq!(recovered, expected);
    }

    #[test]
    fn silent_byzantine_corruption_detects_peer_quarantines_and_recovers_exact() {
        let mut x9 =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        x9.graft_peer(rtx3070_peer(3070));
        x9.graft_peer(gpu_server_pod(9001));

        let plan = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 1024, 2).unwrap();
        let n_mod = plan.len();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 2560,
                tokens: 4096,
            },
            10_000,
            60_000_000,
        );

        const M: usize = 2;
        const K: usize = 3;
        const N: usize = 2;
        let a: [i128; M * K] = [100_001, -200_003, 300_007, -400_009, 500_011, -600_013];
        let b: [i128; K * N] = [-70_001, 80_003, 90_007, -10_009, -11_011, 12_013];
        let mut expected = [0i128; M * N];
        for i in 0..M {
            for j in 0..N {
                let mut acc = 0i128;
                for t in 0..K {
                    acc += a[i * K + t] * b[t * N + j];
                }
                expected[i * N + j] = acc;
            }
        }

        let mut a_shards = vec![0i8; n_mod * M * K];
        let mut b_shards = vec![0i8; n_mod * K * N];
        let mut c_clean = vec![0i8; n_mod * M * N];
        encode_i128_all(&plan, &a, &mut a_shards).unwrap();
        encode_i128_all(&plan, &b, &mut b_shards).unwrap();
        for s in 0..n_mod {
            int8_mod_gemm_shard(
                plan.moduli()[s],
                M,
                N,
                K,
                &a_shards[s * M * K..(s + 1) * M * K],
                &b_shards[s * K * N..(s + 1) * K * N],
                &mut c_clean[s * M * N..(s + 1) * M * N],
            )
            .unwrap();
        }

        // Test corruption on BOTH a check modulus (shard 0) and a mid-schedule info modulus (shard 3).
        for &bad_shard in &[0usize, 3usize] {
            let mut x9_run = x9.clone();
            let mut rrns_run = RrnsShardScheduler::new();
            let mut batch = rrns_run.dispatch(&mut x9_run, &plan, &cfg).unwrap();

            let bad_peer = match batch.shards[bad_shard].target {
                ExecutionTarget::RemotePeer(pid) => pid,
                ExecutionTarget::Local => panic!("expected bulk shard on remote peer"),
            };

            let mut c_corrupted = c_clean.clone();
            let m_bad = plan.moduli()[bad_shard];
            for idx in 0..(M * N) {
                let orig = c_corrupted[bad_shard * (M * N) + idx];
                c_corrupted[bad_shard * (M * N) + idx] = center_mod_i8((orig as i32) + 19, m_bad);
            }

            let mut outputs: Vec<Option<&[i8]>> = Vec::with_capacity(n_mod);
            for s in 0..n_mod {
                outputs.push(Some(&c_corrupted[s * M * N..(s + 1) * M * N]));
            }

            let mut recovered = [0i128; M * N];
            let report = rrns_run
                .reconstruct_with_recovery(&mut x9_run, &mut batch, &outputs, &mut recovered)
                .unwrap();

            assert!(report.exact_recovery);
            assert!(report.degraded.is_none());
            assert_eq!(report.fault_shard_mask, 1u32 << bad_shard);
            assert_eq!(report.corrected_elements, M * N);
            assert_eq!(recovered, expected);

            // Offending shard transitioned to Corrupted, peer flagged & quarantined in X9OffloadScheduler!
            assert_eq!(batch.shards[bad_shard].state, ShardState::Corrupted);
            assert_eq!(report.fault_reports.len(), 1);
            assert_eq!(report.fault_reports[0].peer_id, Some(bad_peer));
            assert_eq!(report.fault_reports[0].modulus_idx, bad_shard);
            assert!(report.fault_reports[0].quarantined);
            assert!(rrns_run.is_quarantined(bad_peer));
            assert!(x9_run.peer(bad_peer).is_none());
            // All leases on the quarantined peer were cleaned up or revoked.
            for shard in &batch.shards {
                if shard.target == ExecutionTarget::RemotePeer(bad_peer) {
                    assert_ne!(shard.state, ShardState::Assigned);
                }
            }

            // Re-grafting the same peer ID without clearing quarantine must still block dispatch.
            x9_run.graft_peer(rtx3070_peer(bad_peer));
            let next_batch = rrns_run.dispatch(&mut x9_run, &plan, &cfg).unwrap();
            assert_eq!(
                next_batch.count_for_target(ExecutionTarget::RemotePeer(bad_peer)),
                0
            );
        }
    }

    #[test]
    fn multi_peer_drop_graceful_anytime_precision_degradation() {
        let mut x9 =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        x9.graft_peer(rtx3070_peer(3070));
        x9.graft_peer(gpu_server_pod(9001));

        let plan = RrnsOffloadPlan::for_mantissa(FP64_MANTISSA_BITS, 4096, 2).unwrap();
        assert_eq!(plan.k_info(), 16);
        assert_eq!(plan.redundant_count(), 2);
        assert_eq!(plan.len(), 18);

        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 3600,
                tokens: 7200,
            },
            5_000,
            30_000_000,
        );
        let mut batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();

        // Simulate deadline drop where rtx3070 disconnects AND several server_pod shards
        // miss deadline, leaving 11 surviving shards (< k_info = 16).
        let _ = batch.on_peer_disconnect(&mut x9, 3070);
        let mut dropped = 0usize;
        for s in 0..plan.len() {
            if batch.shards[s].state == ShardState::Assigned
                && batch.shards[s].target == ExecutionTarget::RemotePeer(9001)
                && dropped < 3
            {
                batch.drop_shard(s, DropReason::DeadlineExceeded).unwrap();
                dropped += 1;
            }
        }

        let small_dot: [i128; 2] = [987_654_321_012, -123_456_789_098];
        let mut shards_buf = vec![0i8; plan.len() * 2];
        encode_i128_all(&plan, &small_dot, &mut shards_buf).unwrap();

        let mut outputs: Vec<Option<&[i8]>> = Vec::with_capacity(plan.len());
        let mut surviving = 0usize;
        let mut surviving_mask = 0u32;
        for s in 0..plan.len() {
            if matches!(batch.shards[s].state, ShardState::Dropped(_)) {
                outputs.push(None);
            } else {
                surviving += 1;
                surviving_mask |= 1u32 << s;
                outputs.push(Some(&shards_buf[s * 2..(s + 1) * 2]));
            }
        }
        assert!(surviving < plan.k_info());

        let mut out = [0i128; 2];
        let report = rrns
            .reconstruct_with_recovery(&mut x9, &mut batch, &outputs, &mut out)
            .unwrap();

        assert!(!report.exact_recovery);
        let deg = report.degraded.expect("expected DegradedPrecision metadata");
        assert_eq!(deg.surviving_shards, surviving);
        assert_eq!(deg.required_shards, plan.k_info());
        assert_eq!(deg.dropped_shards, plan.len() - surviving);
        assert_eq!(deg.surviving_mask, surviving_mask);
        assert_eq!(deg.achieved_bits, plan.subset_signed_bits(surviving_mask));
        assert_eq!(deg.target_bits, plan.info_signed_bits());
        assert!(deg.achieved_bits > 0 && deg.achieved_bits < deg.target_bits);
        assert_eq!(
            deg.achieved_operand_bits,
            plan.subset_operand_bits(surviving_mask, plan.k_max()).unwrap()
        );
        // Since actual integer fits in M_surviving (~80 bits > 40 bits), output still matches!
        assert_eq!(out, small_dot);
    }

    #[test]
    fn pure_integer_f64_bit_conversion_and_combined_erasure_plus_corruption_with_r3() {
        // Test pure-integer IEEE-754 f64 round-trip and r=3 simultaneous erasure + silent fault.
        let mut x9 =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        x9.graft_peer(rtx3070_peer(3070));
        x9.graft_peer(gpu_server_pod(9001));

        let plan = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 64, 3).unwrap();
        assert_eq!(plan.redundant_count(), 3);
        let n_mod = plan.len();

        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 1024,
                tokens: 2048,
            },
            0,
            10_000_000,
        );
        let mut batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();

        const M: usize = 2;
        const K: usize = 3;
        const N: usize = 2;
        let a_f64: [f64; M * K] = [1.5, -2.25, 3.125, -4.5, 0.75, -1.25];
        let b_f64: [f64; K * N] = [2.0, -1.5, -3.5, 4.25, 1.25, -0.5];
        let a_bits: [u64; M * K] = a_f64.map(f64::to_bits);
        let b_bits: [u64; K * N] = b_f64.map(f64::to_bits);

        let mut rsh = [0i32; M];
        let mut csh = [0i32; N];
        compute_row_shifts_f64_bits(&a_bits, M, K, FP32_MANTISSA_BITS, &mut rsh).unwrap();
        compute_col_shifts_f64_bits(&b_bits, K, N, FP32_MANTISSA_BITS, &mut csh).unwrap();

        let mut a_shards = vec![0i8; n_mod * M * K];
        let mut b_shards = vec![0i8; n_mod * K * N];
        let mut c_shards = vec![0i8; n_mod * M * N];
        for s in 0..n_mod {
            let m = plan.moduli()[s];
            encode_f64_bits_row_scaled_shard(
                m,
                &a_bits,
                M,
                K,
                &rsh,
                &mut a_shards[s * M * K..(s + 1) * M * K],
            )
            .unwrap();
            encode_f64_bits_col_scaled_shard(
                m,
                &b_bits,
                K,
                N,
                &csh,
                &mut b_shards[s * K * N..(s + 1) * K * N],
            )
            .unwrap();
            int8_mod_gemm_shard(
                m,
                M,
                N,
                K,
                &a_shards[s * M * K..(s + 1) * M * K],
                &b_shards[s * K * N..(s + 1) * K * N],
                &mut c_shards[s * M * N..(s + 1) * M * N],
            )
            .unwrap();
        }

        // Erase shard 0 AND silently corrupt shard 4 simultaneously (possible because r = 3!).
        c_shards[4 * (M * N)] = center_mod_i8((c_shards[4 * (M * N)] as i32) + 23, plan.moduli()[4]);
        let mut outputs: Vec<Option<&[i8]>> = Vec::with_capacity(n_mod);
        for s in 0..n_mod {
            if s == 0 {
                outputs.push(None);
            } else {
                outputs.push(Some(&c_shards[s * M * N..(s + 1) * M * N]));
            }
        }

        let mut c_out = [0.0f64; M * N];
        let report = rrns
            .reconstruct_f64_with_recovery(
                &mut x9,
                &mut batch,
                &outputs,
                M,
                N,
                &rsh,
                &csh,
                &mut c_out,
            )
            .unwrap();

        assert!(report.exact_recovery);
        assert_eq!(report.erased_shards, 1);
        assert_eq!(report.fault_shard_mask, 1u32 << 4);
        assert_eq!(batch.shards[0].state, ShardState::Dropped(DropReason::DeadlineExceeded));
        assert_eq!(batch.shards[4].state, ShardState::Corrupted);

        for i in 0..M {
            for j in 0..N {
                let mut ref_sum = 0.0f64;
                for t in 0..K {
                    ref_sum += a_f64[i * K + t] * b_f64[t * N + j];
                }
                let rel = (c_out[i * N + j] - ref_sum).abs() / ref_sum.abs().max(1e-12);
                assert!(rel < 1e-6, "i={} j={} got={} ref={}", i, j, c_out[i * N + j], ref_sum);
            }
        }

        // Verify scalar reconstruct_with_recovery rejects 2 simultaneous silent faults (r = 2).
        let plan_r2 = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 64, 2).unwrap();
        let val = 9_876_543_210i128;
        let mut r_vec = [0i8; MAX_MODULI];
        encode_i128_all(&plan_r2, &[val], &mut r_vec).unwrap();
        let mut opts = [None; MAX_MODULI];
        for s in 0..plan_r2.len() {
            opts[s] = Some(r_vec[s]);
        }
        opts[0] = Some(center_mod_i8((r_vec[0] as i32) + 7, plan_r2.moduli()[0]));
        opts[3] = Some(center_mod_i8((r_vec[3] as i32) + 13, plan_r2.moduli()[3]));
        assert!(matches!(
            reconstruct_with_recovery(&plan_r2, &opts[..plan_r2.len()]),
            Err(RrnsError::UncorrectableFault { .. })
        ));
    }

    #[test]
    fn exhaustive_single_fault_recovery_and_lease_expiry_fallback() {
        // Exhaustively inject a single corruption at EVERY modulus index 0..n across
        // negative, zero, and positive large values, verifying syndrome-table recovery.
        let plan = RrnsOffloadPlan::plan(PrecisionTarget::DynamicRangeBits(64), 1024, 2).unwrap();
        let n_mod = plan.len();
        for &val in &[0i128, -1, 42, -9_223_372_036_854_775_807, 9_223_372_036_854_775_807] {
            let mut r_clean = [0i8; MAX_MODULI];
            encode_i128_all(&plan, &[val], &mut r_clean).unwrap();

            let mut clean_opts = [None; MAX_MODULI];
            for s in 0..n_mod {
                clean_opts[s] = Some(r_clean[s]);
            }
            let clean_rec = reconstruct_with_recovery(&plan, &clean_opts[..n_mod]).unwrap();
            assert_eq!(clean_rec.value, val);
            assert_eq!(clean_rec.status, RecoveryStatus::Clean);

            for bad_idx in 0..n_mod {
                let mut bad_opts = clean_opts;
                bad_opts[bad_idx] = Some(center_mod_i8(
                    (r_clean[bad_idx] as i32) + 37,
                    plan.moduli()[bad_idx],
                ));
                let rec = reconstruct_with_recovery(&plan, &bad_opts[..n_mod]).unwrap();
                assert_eq!(rec.value, val, "failed recovery for val={} bad_idx={}", val, bad_idx);
                assert_eq!(
                    rec.status,
                    RecoveryStatus::CorrectedSingleFault {
                        modulus_idx: bad_idx,
                        modulus: plan.moduli()[bad_idx],
                    }
                );
            }
        }

        // Verify local_tail_count==0 routes tail shard to lowest-RTT fastest peer AND
        // lease expiry transitions Assigned -> Dropped(LeaseExpired) with exact recovery.
        let no_local_vram = LocalNodeProfile {
            free_vram_mb: 0,
            gpu_score: 0,
            cpu_cores_free: 0,
            queue_depth: 0,
            on_battery: true,
        };
        let mut x9 = X9OffloadScheduler::new(no_local_vram, OffloadPolicy::PreferFastest);
        let mut fast_low_rtt = rtx3070_peer(100);
        fast_low_rtt.rtt_us = 150;
        let mut slower_rtt = gpu_server_pod(200);
        slower_rtt.rtt_us = 900;
        x9.graft_peer(fast_low_rtt);
        x9.graft_peer(slower_rtt);

        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 1100,
                tokens: 2200,
            },
            1_000,
            5_000, // expires at 6_000
        );
        let mut batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();
        assert_eq!(batch.count_for_target(ExecutionTarget::Local), 0);
        assert_eq!(
            batch.shards[n_mod - 1].target,
            ExecutionTarget::RemotePeer(100)
        );

        // Renew all shards on peer 200 and complete shards on peer 100 except shard 0;
        // then expire shard 0 at now_us = 7_000 and recover exact output from remaining n-1.
        for s in 1..n_mod {
            if batch.shards[s].target == ExecutionTarget::RemotePeer(200) {
                let lease = batch.shards[s].lease.unwrap();
                assert!(x9.renew_lease(lease.job_id, lease.generation, 2_000, 20_000).is_some());
            }
            batch.complete_shard(&mut x9, s).unwrap();
            assert_eq!(batch.shards[s].state, ShardState::Completed);
        }
        let expired = batch.prune_expired_leases(&mut x9, 7_000);
        assert_eq!(expired, vec![FallbackAction::RequeueLocal(batch.shards[0].job_id)]);
        assert_eq!(batch.shards[0].state, ShardState::Dropped(DropReason::LeaseExpired));

        let secret_val: [i128; 1] = [-77_665_544_332_211];
        let mut shards_buf = vec![0i8; n_mod];
        encode_i128_all(&plan, &secret_val, &mut shards_buf).unwrap();
        let mut shard_outputs: Vec<Option<&[i8]>> = Vec::with_capacity(n_mod);
        for s in 0..n_mod {
            if s == 0 {
                shard_outputs.push(None);
            } else {
                shard_outputs.push(Some(&shards_buf[s..s + 1]));
            }
        }
        let mut recovered = [0i128; 1];
        let report = rrns
            .reconstruct_with_recovery(&mut x9, &mut batch, &shard_outputs, &mut recovered)
            .unwrap();
        assert!(report.exact_recovery);
        assert_eq!(report.erased_shards, 1);
        assert_eq!(recovered, secret_val);
    }
}
