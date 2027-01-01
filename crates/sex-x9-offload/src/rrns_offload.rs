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

/// Precomputed exact division & chunk-folding constants for every `u8` modulus `2..=255`.
///
/// Enables zero-division Barrett reduction for:
/// - `i32` centered residues (`center_mod_i8`) via `magic32 = ceil(2^32 / m)`
/// - unsigned `u32 < 2^24` exact remainders via `magic32`
/// - `u64`, `u128`, and full `U256` exact remainders via 32-bit chunk folding + `magic64 = ceil(2^64 / m)`
#[derive(Clone, Copy)]
struct ModU8Info {
    /// `ceil(2^64 / m)`. For any `x < 2^56`, `((x as u128 * magic64 as u128) >> 64) as u64 == x / m`.
    magic64: u64,
    /// `ceil(2^32 / m)`. Exact quotient for `u32 < 2^24` and 1-step centered Barrett for all `i32`.
    magic32: u32,
    /// `2^(32 * (k + 1)) mod m` for `k = 0..7` (powers `2^32, 2^64, ..., 2^224 mod m`).
    pow32: [u8; 7],
}

const fn build_mod_u8_table() -> [ModU8Info; 256] {
    let mut table = [ModU8Info {
        magic64: 0,
        magic32: 0,
        pow32: [0; 7],
    }; 256];
    let mut m = 2usize;
    while m < 256 {
        let m128 = m as u128;
        let magic64 = (((1u128 << 64) + m128 - 1) / m128) as u64;
        let magic32 = (((1u64 << 32) + (m as u64) - 1) / (m as u64)) as u32;
        let p32 = ((1u64 << 32) % (m as u64)) as u64;
        let mut pow32 = [0u8; 7];
        let mut cur = p32;
        let mut k = 0usize;
        while k < 7 {
            pow32[k] = cur as u8;
            cur = (cur * p32) % (m as u64);
            k += 1;
        }
        table[m] = ModU8Info {
            magic64,
            magic32,
            pow32,
        };
        m += 1;
    }
    table
}

const MOD_U8_TABLE: [ModU8Info; 256] = build_mod_u8_table();

/// Exact `x % m` for any `x < 2^24` and `m in 2..=255`, with zero hardware division.
#[inline(always)]
fn fast_rem_u32_small_u8(x: u32, m: u8) -> u32 {
    let magic32 = MOD_U8_TABLE[m as usize].magic32 as u64;
    let q = ((x as u64 * magic32) >> 32) as u32;
    x - q * (m as u32)
}

/// Exact `x % m` for any `x < 2^56` and `m in 2..=255`, with zero hardware division
/// and zero 32-bit chunk folding (single `umulh` + `msub`).
#[inline(always)]
fn fast_rem_u56_u8(x: u64, m: u8, magic64: u64) -> u64 {
    let q = ((x as u128 * magic64 as u128) >> 64) as u64;
    x - q * (m as u64)
}

/// Exact `x % m` for any `x < 2^24` and `m in 2..=255`, using preloaded `magic32`.
#[inline(always)]
fn fast_rem_u32_precomp(x: u32, m: u32, magic32: u64) -> u32 {
    let q = ((x as u64 * magic32) >> 32) as u32;
    x - q * m
}

/// Exact `x % m` for any `x: u64` and `m in 2..=255`, with zero hardware division.
#[inline(always)]
fn fast_rem_u64_u8(x: u64, m: u8) -> u64 {
    let info = &MOD_U8_TABLE[m as usize];
    let sum = ((x as u32) as u64) + (x >> 32) * (info.pow32[0] as u64);
    let q = ((sum as u128 * info.magic64 as u128) >> 64) as u64;
    sum - q * (m as u64)
}

/// Exact `x % m` for any `x: u128` and `m in 2..=255`, using preloaded constants.
#[inline(always)]
fn fast_rem_u128_precomp(
    x: u128,
    m64: u64,
    magic64: u64,
    p1: u64,
    p2: u64,
    p3: u64,
) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let sum = ((lo as u32) as u64)
        + (lo >> 32) * p1
        + ((hi as u32) as u64) * p2
        + (hi >> 32) * p3;
    let q = ((sum as u128 * magic64 as u128) >> 64) as u64;
    sum - q * m64
}

/// Exact `x % m` for any `x: u128` and `m in 2..=255`, with zero hardware division.
#[inline(always)]
fn fast_rem_u128_u8(x: u128, m: u8) -> u64 {
    let info = &MOD_U8_TABLE[m as usize];
    let p = info.pow32;
    fast_rem_u128_precomp(x, m as u64, info.magic64, p[0] as u64, p[1] as u64, p[2] as u64)
}

/// Branchless Euclidean `val.rem_euclid(m)` when `m >= 128` (true for all FP32/FP64 RRNS moduli).
#[inline(always)]
fn i8_rem_euclid_ge128(val: i8, m64: u64) -> u64 {
    let v = val as i64;
    if v < 0 {
        (v + (m64 as i64)) as u64
    } else {
        v as u64
    }
}

/// Exact Euclidean `val.rem_euclid(m)` for `val: i8` and `m in 2..=255`, zero hardware division.
#[inline(always)]
fn i8_rem_euclid_u8(val: i8, m: u8) -> u64 {
    let v = val as i32;
    let mi = m as i32;
    if v >= 0 && v < mi {
        return v as u64;
    }
    if v < 0 && v >= -mi {
        return (v + mi) as u64;
    }
    let u = (v + 256 * mi) as u32;
    fast_rem_u32_small_u8(u, m) as u64
}

/// Centered `i32` modulo `m in 2..=255` using preloaded Barrett constants (zero division).
///
/// Proven mathematically exact for all `val: i32` and all `m in 2..=255`:
/// `magic32 * m = 2^32 + eps` (`0 <= eps < m`), so `-(m-1)/2 <= val - q*m < 3m/2`.
#[inline(always)]
fn center_mod_i8_precomp(val: i32, m_i64: i64, half_i64: i64, magic32_i64: i64) -> i8 {
    let v = val as i64;
    let q = (v * magic32_i64) >> 32;
    let mut r = v - q * m_i64;
    if r > half_i64 {
        r -= m_i64;
    }
    r as i8
}

/// Centered `i128` modulo `m in 2..=255` using preloaded chunk-folding + Barrett constants.
#[inline(always)]
fn center_mod_i128_precomp(
    val: i128,
    m64: u64,
    half: u64,
    magic64: u128,
    p1: u64,
    p2: u64,
    p3: u64,
) -> i8 {
    let neg = val < 0;
    let abs_v = val.unsigned_abs();
    let lo = abs_v as u64;
    let hi = (abs_v >> 64) as u64;
    let sum = ((lo as u32) as u64)
        + (lo >> 32) * p1
        + ((hi as u32) as u64) * p2
        + (hi >> 32) * p3;
    let q = ((sum as u128 * magic64) >> 64) as u64;
    let r_abs = sum - q * m64;
    let r = if neg && r_abs != 0 { m64 - r_abs } else { r_abs };
    let centered = if r > half {
        (r as i64) - (m64 as i64)
    } else {
        r as i64
    };
    centered as i8
}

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
        if bits >= 256 || self.bit_len() > 256 - bits {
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
            let limb = self.limbs[i];
            if rem == 0 && limb == 0 {
                continue;
            }
            let cur = (rem << 64) | (limb as u128);
            q[i] = (cur / d128) as u64;
            rem = cur % d128;
        }
        (Self { limbs: q }, rem as u64)
    }

    /// Exact `self % m` for any `m in 2..=255` with zero hardware/software division.
    #[inline(always)]
    fn rem_u8(self, m: u8) -> u64 {
        let info = &MOD_U8_TABLE[m as usize];
        let l0 = self.limbs[0];
        let l1 = self.limbs[1];
        let l2 = self.limbs[2];
        let l3 = self.limbs[3];
        let p = info.pow32;
        let s0 = ((l0 as u32) as u64)
            + (l0 >> 32) * (p[0] as u64)
            + ((l1 as u32) as u64) * (p[1] as u64)
            + (l1 >> 32) * (p[2] as u64);
        let s1 = ((l2 as u32) as u64) * (p[3] as u64)
            + (l2 >> 32) * (p[4] as u64)
            + ((l3 as u32) as u64) * (p[5] as u64)
            + (l3 >> 32) * (p[6] as u64);
        let sum = s0 + s1;
        let q = ((sum as u128 * info.magic64 as u128) >> 64) as u64;
        sum - q * (m as u64)
    }

    /// Fast `self % m` for 3-limb `U256` (`limbs[3] == 0`, always true for `<= 20` `u8` moduli).
    #[inline(always)]
    fn rem_u8_3limb(self, m: u8) -> u64 {
        let info = &MOD_U8_TABLE[m as usize];
        let l0 = self.limbs[0];
        let l1 = self.limbs[1];
        let l2 = self.limbs[2];
        let p = info.pow32;
        let s0 = ((l0 as u32) as u64)
            + (l0 >> 32) * (p[0] as u64)
            + ((l1 as u32) as u64) * (p[1] as u64);
        let s1 = (l1 >> 32) * (p[2] as u64)
            + ((l2 as u32) as u64) * (p[3] as u64)
            + (l2 >> 32) * (p[4] as u64);
        let sum = s0 + s1;
        let q = ((sum as u128 * info.magic64 as u128) >> 64) as u64;
        sum - q * (m as u64)
    }

    /// Compute `self + rhs * v` for 3-limb values where no overflow past 256 bits is possible.
    #[inline(always)]
    fn add_mul_u64_3limb(self, rhs: Self, v: u64) -> Self {
        let v128 = v as u128;
        let p0 = (self.limbs[0] as u128) + (rhs.limbs[0] as u128) * v128;
        let p1 = (self.limbs[1] as u128) + (rhs.limbs[1] as u128) * v128 + (p0 >> 64);
        let p2 = (self.limbs[2] as u128) + (rhs.limbs[2] as u128) * v128 + (p1 >> 64);
        Self {
            limbs: [p0 as u64, p1 as u64, p2 as u64, (p2 >> 64) as u64],
        }
    }

    /// Compute `ceil(self / 2) = (self >> 1) + (self & 1)`, so `2 * a < self` iff `a < half_ceil`.
    #[inline]
    fn half_ceil(self) -> Self {
        let half = self.shr(1);
        if (self.limbs[0] & 1) != 0 {
            half.checked_add(Self::ONE).unwrap_or(half)
        } else {
            half
        }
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

/// Pure-integer conversion of `(-1)^is_neg * v * 2^(-shift_sum)` into IEEE-754 `f64` bits.
#[inline]
fn u64_to_f64_bits(is_neg: bool, v: u64, shift_sum: i32) -> u64 {
    if v == 0 {
        return 0;
    }
    let sign_bit: u64 = if is_neg { 1u64 << 63 } else { 0 };
    let msb = (63 - v.leading_zeros()) as i64;
    let mut exp = msb - (shift_sum as i64);

    if exp > 1023 {
        return sign_bit | (0x7ffu64 << 52);
    }

    if exp >= -1022 {
        let mut sig: u64 = if msb <= 52 {
            v << (52 - msb)
        } else {
            let drop = (msb - 52) as u32;
            let mut q = v >> drop;
            let rem = v & ((1u64 << drop) - 1);
            let half = 1u64 << (drop - 1);
            if rem + (q & 1) > half {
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
    let shift_to_sub_ulp = 1074i64 - (shift_sum as i64);
    let mant: u64 = if shift_to_sub_ulp >= 0 {
        let sh = shift_to_sub_ulp as u32;
        if sh >= 64 {
            return sign_bit;
        }
        v << sh
    } else {
        let drop = (-shift_to_sub_ulp) as u32;
        if drop >= 64 {
            let half = drop == 64 && (v >> 63) != 0;
            let sticky = drop == 64 && (v & ((1u64 << 63) - 1)) != 0;
            u64::from(half && sticky)
        } else {
            let mut q = v >> drop;
            let rem = v & ((1u64 << drop) - 1);
            let half = 1u64 << (drop - 1);
            if rem + (q & 1) > half {
                q += 1;
            }
            q
        }
    };
    if mant == 0 {
        return sign_bit;
    }
    if mant >= (1u64 << 52) {
        return sign_bit | (1u64 << 52) | (mant & ((1u64 << 52) - 1));
    }
    sign_bit | mant
}

/// Pure-integer conversion of `(-1)^is_neg * v * 2^(-shift_sum)` into IEEE-754 `f64` bits.
#[inline]
fn u128_to_f64_bits(is_neg: bool, v: u128, shift_sum: i32) -> u64 {
    if v <= u64::MAX as u128 {
        return u64_to_f64_bits(is_neg, v as u64, shift_sum);
    }
    let sign_bit: u64 = if is_neg { 1u64 << 63 } else { 0 };
    let msb = (127 - v.leading_zeros()) as i64;
    let mut exp = msb - (shift_sum as i64);

    if exp > 1023 {
        return sign_bit | (0x7ffu64 << 52);
    }

    if exp >= -1022 {
        let drop = (msb - 52) as u32;
        let mut q = (v >> drop) as u64;
        let rem = v & ((1u128 << drop) - 1);
        let half = 1u128 << (drop - 1);
        if rem + ((q & 1) as u128) > half {
            q += 1;
            if q == (1u64 << 53) {
                q >>= 1;
                exp += 1;
            }
        }
        if exp > 1023 {
            return sign_bit | (0x7ffu64 << 52);
        }
        let biased = (exp + 1023) as u64;
        return sign_bit | (biased << 52) | (q & ((1u64 << 52) - 1));
    }

    if exp < -1075 {
        return sign_bit;
    }
    let drop = (shift_sum as i64) - 1074i64;
    if drop <= 0 || drop > 128 {
        return sign_bit;
    }
    let drop = drop as u32;
    let mant: u64 = if drop == 128 {
        let half = (v >> 127) != 0;
        let sticky = (v & ((1u128 << 127) - 1)) != 0;
        u64::from(half && sticky)
    } else {
        let mut q = (v >> drop) as u64;
        let rem = v & ((1u128 << drop) - 1);
        let half = 1u128 << (drop - 1);
        if rem + ((q & 1) as u128) > half {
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

/// Pure-integer conversion of `(-1)^is_neg * abs_val * 2^(-shift_sum)` into IEEE-754 `f64` bits.
///
/// Uses zero floating-point operations (`+soft-float` safe).
pub fn u256_to_f64_bits(is_neg: bool, abs_val: U256, shift_sum: i32) -> u64 {
    if (abs_val.limbs[2] | abs_val.limbs[3]) == 0 {
        if abs_val.limbs[1] == 0 {
            return u64_to_f64_bits(is_neg, abs_val.limbs[0], shift_sum);
        }
        let v128 = (abs_val.limbs[0] as u128) | ((abs_val.limbs[1] as u128) << 64);
        return u128_to_f64_bits(is_neg, v128, shift_sum);
    }
    let sign_bit: u64 = if is_neg { 1u64 << 63 } else { 0 };
    let bits = abs_val.bit_len();
    let msb = (bits - 1) as i64;
    let mut exp = msb - (shift_sum as i64);

    if exp > 1023 {
        return sign_bit | (0x7ffu64 << 52);
    }

    if exp >= -1022 {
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
        if exp > 1023 {
            return sign_bit | (0x7ffu64 << 52);
        }
        let biased = (exp + 1023) as u64;
        return sign_bit | (biased << 52) | (q & ((1u64 << 52) - 1));
    }

    if exp < -1075 {
        return sign_bit;
    }
    let shift_to_sub_ulp = 1074i64 - (shift_sum as i64);
    let mant: u64 = if shift_to_sub_ulp >= 0 {
        return sign_bit;
    } else {
        let drop = (-shift_to_sub_ulp) as u64;
        if drop >= 256 {
            let half = drop == 256 && abs_val.bit(255);
            let sticky = drop == 256 && abs_val.has_low_bits_below(255);
            u64::from(half && sticky)
        } else {
            let drop = drop as u32;
            let mut q = abs_val.shr(drop).low_u64();
            let half = abs_val.bit(drop - 1);
            let sticky = abs_val.has_low_bits_below(drop - 1);
            if half && (sticky || (q & 1) == 1) {
                q += 1;
            }
            q
        }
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
    for (row_idx, out_slot) in shifts_out.iter_mut().enumerate().take(m) {
        let row = &a_bits[row_idx * k..(row_idx + 1) * k];
        let mut max_biased = 0u32;
        for &bits in row {
            let be = ((bits >> 52) & 0x7ff) as u32;
            if be > max_biased {
                max_biased = be;
            }
        }
        if max_biased == 0x7ff {
            return Err(RrnsError::NonFiniteFloatBits);
        }
        if max_biased != 0 {
            *out_slot = p_target - ((max_biased as i32) - 1023);
        } else {
            let mut max_exp = i32::MIN;
            for &bits in row {
                let frac = bits & ((1u64 << 52) - 1);
                if frac != 0 {
                    let lz = frac.leading_zeros() - 11;
                    let exp = -1022 - (lz as i32);
                    if exp > max_exp {
                        max_exp = exp;
                    }
                }
            }
            *out_slot = if max_exp == i32::MIN {
                0
            } else {
                p_target - max_exp
            };
        }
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
    // Branchless row-major biased-exponent max scan: `0x7ff` is the max 11-bit value, so
    // any NaN/Inf automatically saturates `max_biased` to `0x7ff` without a per-element branch.
    let out = &mut shifts_out[..n];
    out.fill(0);
    for t in 0..k {
        let row = &b_bits[t * n..(t + 1) * n];
        for (max_slot, &bits) in out.iter_mut().zip(row.iter()) {
            let be = ((bits >> 52) & 0x7ff) as i32;
            if be > *max_slot {
                *max_slot = be;
            }
        }
    }
    for (j, slot) in out.iter_mut().enumerate() {
        let max_biased = *slot;
        if max_biased == 0x7ff {
            return Err(RrnsError::NonFiniteFloatBits);
        }
        if max_biased != 0 {
            *slot = p_target - (max_biased - 1023);
        } else {
            // All-zero or subnormal-only column: exact scan.
            let mut max_exp = i32::MIN;
            for t in 0..k {
                let frac = b_bits[t * n + j] & ((1u64 << 52) - 1);
                if frac != 0 {
                    let lz = frac.leading_zeros() - 11;
                    let exp = -1022 - (lz as i32);
                    if exp > max_exp {
                        max_exp = exp;
                    }
                }
            }
            *slot = if max_exp == i32::MIN {
                0
            } else {
                p_target - max_exp
            };
        }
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

/// Precomputed Garner CRT table for an arbitrary active subset of moduli in a [`RrnsOffloadPlan`].
///
/// Built once per matrix (or embedded for the info moduli inside [`RrnsOffloadPlan`]), eliminating
/// all per-element `mod_inverse_u64`, `U256::div_rem_u64`, indirect modulus LUT loads, and
/// running-product multiplications.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SubsetGarnerTable {
    count: usize,
    all_ge_128: bool,
    indices: [u8; MAX_MODULI],
    moduli: [u8; MAX_MODULI],
    garner_inv: [u8; MAX_MODULI],
    magic64: [u64; MAX_MODULI],
    magic32: [u32; MAX_MODULI],
    pow32: [[u8; 5]; MAX_MODULI],
    prefix_u64: [u64; 8],
    prefix_u128: [u128; 16],
    prefix_u256: [U256; MAX_MODULI],
    total_prod: U256,
    half_prod: U256,
}

impl SubsetGarnerTable {
    const EMPTY: Self = Self {
        count: 0,
        all_ge_128: true,
        indices: [0; MAX_MODULI],
        moduli: [0; MAX_MODULI],
        garner_inv: [0; MAX_MODULI],
        magic64: [0; MAX_MODULI],
        magic32: [0; MAX_MODULI],
        pow32: [[0; 5]; MAX_MODULI],
        prefix_u64: [0; 8],
        prefix_u128: [0; 16],
        prefix_u256: [U256::ZERO; MAX_MODULI],
        total_prod: U256::ONE,
        half_prod: U256::ZERO,
    };

    /// Build a Garner table for the moduli in `mask` (excluding optional `skip_idx`)
    /// using the exact erasure-compensation identity:
    /// `(prod_{j<i, j in S} m_j)^{-1} == garner_inv[i] * prod_{e<i, e not in S} m_e (mod m_i)`.
    /// Zero `mod_inverse_u64` and zero `U256` division!
    fn from_plan_mask(
        plan: &RrnsOffloadPlan,
        mask: u32,
        skip_idx: Option<usize>,
    ) -> Result<Self, RrnsError> {
        let active_mask = match skip_idx {
            Some(s) => mask & !(1u32 << s),
            None => mask,
        };
        let full_mask = (1u32 << plan.len) - 1;
        let erased_mask = full_mask & !active_mask;

        let mut tbl = Self::EMPTY;
        let mut count = 0usize;
        let mut all_ge_128 = true;
        for i in 0..plan.len {
            if ((active_mask >> i) & 1) == 0 {
                continue;
            }
            let m = plan.moduli[i];
            if m < 128 {
                all_ge_128 = false;
            }
            let info = &MOD_U8_TABLE[m as usize];
            tbl.indices[count] = i as u8;
            tbl.moduli[count] = m;
            tbl.magic64[count] = info.magic64;
            tbl.magic32[count] = info.magic32;
            tbl.pow32[count] = [
                info.pow32[0],
                info.pow32[1],
                info.pow32[2],
                info.pow32[3],
                info.pow32[4],
            ];
            let m64 = m as u64;
            if count == 0 {
                tbl.garner_inv[0] = 1;
                tbl.prefix_u64[0] = m64;
                tbl.prefix_u128[0] = m64 as u128;
                tbl.prefix_u256[0] = U256::from_u64(m64);
            } else {
                let mut inv = plan.garner_inv[i] as u32;
                let mut em = erased_mask & ((1u32 << i) - 1);
                while em != 0 {
                    let e = em.trailing_zeros() as usize;
                    em &= em - 1;
                    inv = fast_rem_u32_precomp(
                        inv * (plan.moduli[e] as u32),
                        m as u32,
                        info.magic32 as u64,
                    );
                }
                tbl.garner_inv[count] = inv as u8;
                if count < 8 {
                    let p = tbl.prefix_u64[count - 1] * m64;
                    tbl.prefix_u64[count] = p;
                    tbl.prefix_u128[count] = p as u128;
                    tbl.prefix_u256[count] = U256::from_u64(p);
                } else if count < 16 {
                    let p = tbl.prefix_u128[count - 1] * (m64 as u128);
                    tbl.prefix_u128[count] = p;
                    tbl.prefix_u256[count] = U256::from_u128(p);
                } else {
                    tbl.prefix_u256[count] = tbl.prefix_u256[count - 1]
                        .checked_mul_u64(m64)
                        .ok_or(RrnsError::Overflow256)?;
                }
            }
            count += 1;
        }
        if count == 0 {
            return Err(RrnsError::UncorrectableFault {
                surviving_shards: 0,
                required_shards: plan.k_info(),
            });
        }
        tbl.count = count;
        tbl.all_ge_128 = all_ge_128;
        tbl.total_prod = tbl.prefix_u256[count - 1];
        tbl.half_prod = tbl.total_prod.shr(1);
        Ok(tbl)
    }

    #[inline(always)]
    fn reorder_slices<'a>(&self, raw: &[&'a [i8]; MAX_MODULI]) -> [&'a [i8]; MAX_MODULI] {
        const EMPTY: &[i8] = &[];
        let mut out = [EMPTY; MAX_MODULI];
        for step in 0..self.count {
            out[step] = raw[self.indices[step] as usize];
        }
        out
    }

    #[inline(always)]
    fn step_res_u64<F: Fn(usize) -> i8>(&self, get_step: &F, step: usize, m: u8) -> u64 {
        let raw = get_step(step);
        if self.all_ge_128 {
            i8_rem_euclid_ge128(raw, m as u64)
        } else {
            i8_rem_euclid_u8(raw, m)
        }
    }

    /// Core pure-`u64` Garner evaluation (`count <= 8`, `prod <= 255^8 < 2^64`).
    #[inline(always)]
    fn eval_u64_step<F: Fn(usize) -> i8>(&self, get_step: F) -> (bool, u64) {
        let count = self.count;
        let mut x64 = self.step_res_u64(&get_step, 0, self.moduli[0]);

        for step in 1..count {
            let m = self.moduli[step];
            let m64 = m as u64;
            let r = self.step_res_u64(&get_step, step, m);
            // Before step <= 7, `x64 < 255^7 < 2^56`, so single `umulh` + `msub` is exact.
            let x_mod = fast_rem_u56_u8(x64, m, self.magic64[step]);
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            let v = fast_rem_u32_precomp(
                (diff as u32) * (self.garner_inv[step] as u32),
                m as u32,
                self.magic32[step] as u64,
            ) as u64;
            x64 += self.prefix_u64[step - 1] * v;
        }

        let prod64 = self.total_prod.limbs[0];
        if x64 > (prod64 >> 1) {
            (true, prod64 - x64)
        } else {
            (false, x64)
        }
    }

    /// Core tiered `u64 -> u128` Garner evaluation (`9 <= count <= 16`, `prod <= 255^16 < 2^128`).
    #[inline(always)]
    fn eval_u128_step<F: Fn(usize) -> i8>(&self, get_step: F) -> (bool, u128) {
        let count = self.count;
        let mut x64 = self.step_res_u64(&get_step, 0, self.moduli[0]);

        for step in 1..8 {
            let m = self.moduli[step];
            let m64 = m as u64;
            let r = self.step_res_u64(&get_step, step, m);
            let x_mod = fast_rem_u56_u8(x64, m, self.magic64[step]);
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            let v = fast_rem_u32_precomp(
                (diff as u32) * (self.garner_inv[step] as u32),
                m as u32,
                self.magic32[step] as u64,
            ) as u64;
            x64 += self.prefix_u64[step - 1] * v;
        }

        let mut x128 = x64 as u128;
        for step in 8..count {
            let m = self.moduli[step];
            let m64 = m as u64;
            let r = self.step_res_u64(&get_step, step, m);
            let p = self.pow32[step];
            let x_mod = fast_rem_u128_precomp(
                x128,
                m64,
                self.magic64[step],
                p[0] as u64,
                p[1] as u64,
                p[2] as u64,
            );
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            let v = fast_rem_u32_precomp(
                (diff as u32) * (self.garner_inv[step] as u32),
                m as u32,
                self.magic32[step] as u64,
            ) as u128;
            x128 += self.prefix_u128[step - 1] * v;
        }

        let prod128 = (self.total_prod.limbs[0] as u128)
            | ((self.total_prod.limbs[1] as u128) << 64);
        if x128 > (prod128 >> 1) {
            (true, prod128 - x128)
        } else {
            (false, x128)
        }
    }

    /// Core tiered `u64 -> u128 -> 3-limb U256` Garner evaluation (`17 <= count <= 20`).
    #[inline(always)]
    fn eval_u256_step<F: Fn(usize) -> i8>(&self, get_step: F) -> (bool, U256) {
        let count = self.count;
        let mut x64 = self.step_res_u64(&get_step, 0, self.moduli[0]);
        for step in 1..8 {
            let m = self.moduli[step];
            let m64 = m as u64;
            let r = self.step_res_u64(&get_step, step, m);
            let x_mod = fast_rem_u56_u8(x64, m, self.magic64[step]);
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            let v = fast_rem_u32_precomp(
                (diff as u32) * (self.garner_inv[step] as u32),
                m as u32,
                self.magic32[step] as u64,
            ) as u64;
            x64 += self.prefix_u64[step - 1] * v;
        }
        let mut x128 = x64 as u128;
        for step in 8..16 {
            let m = self.moduli[step];
            let m64 = m as u64;
            let r = self.step_res_u64(&get_step, step, m);
            let p = self.pow32[step];
            let x_mod = fast_rem_u128_precomp(
                x128,
                m64,
                self.magic64[step],
                p[0] as u64,
                p[1] as u64,
                p[2] as u64,
            );
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            let v = fast_rem_u32_precomp(
                (diff as u32) * (self.garner_inv[step] as u32),
                m as u32,
                self.magic32[step] as u64,
            ) as u128;
            x128 += self.prefix_u128[step - 1] * v;
        }
        let mut x = U256::from_u128(x128);
        for step in 16..count {
            let m = self.moduli[step];
            let m64 = m as u64;
            let r = self.step_res_u64(&get_step, step, m);
            let l0 = x.limbs[0];
            let l1 = x.limbs[1];
            let l2 = x.limbs[2];
            let p = self.pow32[step];
            let s0 = ((l0 as u32) as u64)
                + (l0 >> 32) * (p[0] as u64)
                + ((l1 as u32) as u64) * (p[1] as u64);
            let s1 = (l1 >> 32) * (p[2] as u64)
                + ((l2 as u32) as u64) * (p[3] as u64)
                + (l2 >> 32) * (p[4] as u64);
            let x_mod = fast_rem_u56_u8(s0 + s1, m, self.magic64[step]);
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            let v = fast_rem_u32_precomp(
                (diff as u32) * (self.garner_inv[step] as u32),
                m as u32,
                self.magic32[step] as u64,
            ) as u64;
            x = x.add_mul_u64_3limb(self.prefix_u256[step - 1], v);
        }
        if x > self.half_prod {
            let mag = self.total_prod.checked_sub(x).unwrap_or(U256::ZERO);
            (true, mag)
        } else {
            (false, x)
        }
    }

    #[inline(always)]
    fn eval_u64_ordered(&self, slices: &[&[i8]; MAX_MODULI], elem_idx: usize) -> (bool, u64) {
        self.eval_u64_step(|step| slices[step][elem_idx])
    }

    #[inline(always)]
    fn eval_u128_ordered(&self, slices: &[&[i8]; MAX_MODULI], elem_idx: usize) -> (bool, u128) {
        self.eval_u128_step(|step| slices[step][elem_idx])
    }

    #[inline(always)]
    fn eval_u256_ordered(&self, slices: &[&[i8]; MAX_MODULI], elem_idx: usize) -> (bool, U256) {
        self.eval_u256_step(|step| slices[step][elem_idx])
    }

    /// Evaluate centered signed `U256` from residues supplied by `get_res(shard_idx)`.
    #[inline(always)]
    fn eval_with<F: Fn(usize) -> i8>(&self, get_res: F) -> (bool, U256) {
        let count = self.count;
        if count <= 8 {
            let (neg, mag) = self.eval_u64_step(|step| get_res(self.indices[step] as usize));
            (neg, U256::from_u64(mag))
        } else if count <= 16 {
            let (neg, mag) = self.eval_u128_step(|step| get_res(self.indices[step] as usize));
            (neg, U256::from_u128(mag))
        } else {
            self.eval_u256_step(|step| get_res(self.indices[step] as usize))
        }
    }
}

/// Width tier for overflow-free Kawamura-RNS parallel CRT accumulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CrtTier {
    U64,
    U128,
    U256,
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
    info_half_ceil: U256,
    info_signed_bits_val: u32,
    info_garner_table: SubsetGarnerTable,
    info_cofactors: [U256; MAX_MODULI],
    info_cofactor_mod_check: [[u8; MAX_CHECK_MODULI]; MAX_MODULI],
    info_crt_inv: [u8; MAX_MODULI],
    info_product_mod_check: [u8; MAX_CHECK_MODULI],
    info_crt_tier: CrtTier,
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
                let rem = running.rem_u8(m);
                garner_inv[i] = mod_inverse_u64(rem, m as u64)? as u8;
            }
            running = running
                .checked_mul_u64(m as u64)
                .ok_or(RrnsError::Overflow256)?;
            prefix_products[i] = running;
        }

        let total = prefix_products[len - 1];
        for i in 0..len {
            let m = mod_arr[i];
            let (cofactor, rem) = total.div_rem_u64(m as u64);
            if rem != 0 {
                return Err(RrnsError::ModuliNotPairwiseCoprime);
            }
            crt_cofactors[i] = cofactor;
            let cof_mod_m = cofactor.rem_u8(m);
            crt_inv[i] = mod_inverse_u64(cof_mod_m, m as u64)? as u8;
        }

        let mut info_running = U256::ONE;
        let mut info_garner_table = SubsetGarnerTable::EMPTY;
        let k_info = len - redundant_count;
        let mut info_all_ge_128 = true;
        for step in 0..k_info {
            let i = redundant_count + step;
            let m = mod_arr[i];
            if m < 128 {
                info_all_ge_128 = false;
            }
            let info = &MOD_U8_TABLE[m as usize];
            let m64 = m as u64;
            info_garner_table.indices[step] = i as u8;
            info_garner_table.moduli[step] = m;
            info_garner_table.magic64[step] = info.magic64;
            info_garner_table.magic32[step] = info.magic32;
            info_garner_table.pow32[step] = [
                info.pow32[0],
                info.pow32[1],
                info.pow32[2],
                info.pow32[3],
                info.pow32[4],
            ];
            if step == 0 {
                info_garner_inv[i] = 1;
                info_garner_table.garner_inv[0] = 1;
                info_garner_table.prefix_u64[0] = m64;
                info_garner_table.prefix_u128[0] = m64 as u128;
                info_garner_table.prefix_u256[0] = U256::from_u64(m64);
            } else {
                let rem = info_running.rem_u8(m);
                let inv = mod_inverse_u64(rem, m64)? as u8;
                info_garner_inv[i] = inv;
                info_garner_table.garner_inv[step] = inv;
                if step < 8 {
                    let p = info_garner_table.prefix_u64[step - 1] * m64;
                    info_garner_table.prefix_u64[step] = p;
                    info_garner_table.prefix_u128[step] = p as u128;
                    info_garner_table.prefix_u256[step] = U256::from_u64(p);
                } else if step < 16 {
                    let p = info_garner_table.prefix_u128[step - 1] * (m64 as u128);
                    info_garner_table.prefix_u128[step] = p;
                    info_garner_table.prefix_u256[step] = U256::from_u128(p);
                } else {
                    info_garner_table.prefix_u256[step] = info_garner_table.prefix_u256[step - 1]
                        .checked_mul_u64(m64)
                        .ok_or(RrnsError::Overflow256)?;
                }
            }
            info_running = info_running
                .checked_mul_u64(m64)
                .ok_or(RrnsError::Overflow256)?;
        }
        let info_product = info_running;
        info_garner_table.count = k_info;
        info_garner_table.all_ge_128 = info_all_ge_128;
        info_garner_table.total_prod = info_product;
        info_garner_table.half_prod = info_product.shr(1);
        let info_half_ceil = info_product.half_ceil();
        let info_signed_bits_val = signed_bits_of_product(info_product);

        // Precompute single-modulus error-correction syndrome tables and Kawamura-RNS parallel
        // CRT constants for info moduli.
        let mut info_cofactors = [U256::ZERO; MAX_MODULI];
        let mut info_cofactor_mod_check = [[0u8; MAX_CHECK_MODULI]; MAX_MODULI];
        let mut info_crt_inv = [0u8; MAX_MODULI];
        let mut info_product_mod_check = [0u8; MAX_CHECK_MODULI];
        let mut syndrome_inv = [[0u8; MAX_CHECK_MODULI]; MAX_MODULI];

        for c in 0..redundant_count {
            info_product_mod_check[c] = info_product.rem_u8(mod_arr[c]) as u8;
        }

        for i in redundant_count..len {
            let m_i_u8 = mod_arr[i];
            let m_i = m_i_u8 as u64;
            let (u_i, rem) = info_product.div_rem_u64(m_i);
            if rem != 0 {
                return Err(RrnsError::ModuliNotPairwiseCoprime);
            }
            info_cofactors[i] = u_i;
            let u_mod_self = u_i.rem_u8(m_i_u8);
            info_crt_inv[i - redundant_count] = mod_inverse_u64(u_mod_self, m_i)? as u8;
            for c in 0..redundant_count {
                let m_c = mod_arr[c];
                let u_mod_c = u_i.rem_u8(m_c);
                info_cofactor_mod_check[i][c] = u_mod_c as u8;
                syndrome_inv[i][c] = mod_inverse_u64(u_mod_c, m_c as u64)? as u8;
            }
        }

        // Kawamura quotient `q = floor(sum a_i * ceil(2^32 / m_i) / 2^32)` is guaranteed to be
        // in `{q_true, q_true + 1}` with `q <= k_info`, and `M - X < M * (k_info*255/2^32) < M >> 16`.
        // Using modular-wrapping ring arithmetic, the narrowest tier only needs
        // `M <= MAX - (M >> 16)` (so `[0, M)` and `(MAX - M>>16, MAX]` are disjoint!).
        let info_crt_tier = if (info_product.limbs[1]
            | info_product.limbs[2]
            | info_product.limbs[3])
            == 0
            && info_product.limbs[0] <= u64::MAX - (info_product.limbs[0] >> 16)
        {
            CrtTier::U64
        } else if (info_product.limbs[2] | info_product.limbs[3]) == 0 {
            let p128 = (info_product.limbs[0] as u128) | ((info_product.limbs[1] as u128) << 64);
            if p128 <= u128::MAX - (p128 >> 16) {
                CrtTier::U128
            } else {
                CrtTier::U256
            }
        } else {
            CrtTier::U256
        };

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
            info_half_ceil,
            info_signed_bits_val,
            info_garner_table,
            info_cofactors,
            info_cofactor_mod_check,
            info_crt_inv,
            info_product_mod_check,
            info_crt_tier,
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
    #[inline]
    pub fn info_signed_bits(&self) -> u32 {
        self.info_signed_bits_val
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

    #[inline(always)]
    fn check_syndrome_for_x_info(
        &self,
        c: usize,
        r_c: i8,
        x_info_neg: bool,
        x_info_abs: U256,
    ) -> u8 {
        let m_c_u8 = self.moduli[c];
        let m_c = m_c_u8 as u64;
        let r_u = i8_rem_euclid_u8(r_c, m_c_u8);
        let abs_mod = if x_info_abs.limbs[1] == 0
            && x_info_abs.limbs[2] == 0
            && x_info_abs.limbs[3] == 0
        {
            fast_rem_u64_u8(x_info_abs.limbs[0], m_c_u8)
        } else if x_info_abs.limbs[2] == 0 && x_info_abs.limbs[3] == 0 {
            let v128 = (x_info_abs.limbs[0] as u128) | ((x_info_abs.limbs[1] as u128) << 64);
            fast_rem_u128_u8(v128, m_c_u8)
        } else {
            x_info_abs.rem_u8(m_c_u8)
        };
        let x_mod = if x_info_neg && abs_mod != 0 {
            m_c - abs_mod
        } else {
            abs_mod
        };
        let diff = if r_u >= x_mod {
            r_u - x_mod
        } else {
            r_u + m_c - x_mod
        };
        diff as u8
    }

    #[inline(always)]
    fn reconstruct_info_u256(&self, residues: &[i8]) -> Result<(bool, U256, U256), RrnsError> {
        let (is_neg, abs_val) = self.info_garner_table.eval_with(|idx| residues[idx]);
        Ok((is_neg, abs_val, self.info_product))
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
            target_bits: self.info_signed_bits_val,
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
                target_bits: self.info_signed_bits_val,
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

        let target_bits = self.info_signed_bits_val;

        // Case 2: All `n` moduli present -> fast O(k_info) info CRT + precomputed syndrome table!
        if present_count == self.len {
            let (x_info_neg, x_info_abs) =
                self.info_garner_table.eval_with(|idx| dense_vals[idx]);
            return self.finalize_all_present(
                x_info_neg,
                x_info_abs,
                |c| dense_vals[c],
                target_bits,
            );
        }

        // Case 3: `1..=r` erasures (`k_info <= present_count < len`).
        let erasures = self.len - present_count;
        let all_info_mask = ((1u32 << k_info) - 1) << self.redundant_count;
        let all_info_present = (present_mask & all_info_mask) == all_info_mask;

        if present_count == k_info {
            // Exactly k_info shards left: exact reconstruction (0 redundant checks remaining).
            let (x_neg, x_abs) = if all_info_present {
                self.info_garner_table.eval_with(|idx| dense_vals[idx])
            } else {
                let (n, a, _) = self.garner_subset_u256(&dense_vals, present_mask, None)?;
                (n, a)
            };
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

        // Fast path when all info shards survived (only check shards were erased):
        // O(k_info) info Garner + surviving check syndromes (avoids full subset Garner + O(n^2) skip loop!).
        if all_info_present {
            let (x_info_neg, x_info_abs) =
                self.info_garner_table.eval_with(|idx| dense_vals[idx]);
            return self.finalize_check_erasures_all_info(
                present_mask,
                present_count,
                erasures,
                x_info_neg,
                x_info_abs,
                |c| dense_vals[c],
                target_bits,
            );
        }

        // General erasure path (at least one info shard was erased):
        let (x_neg, x_abs, _) = self.garner_subset_u256(&dense_vals, present_mask, None)?;

        if x_abs < self.info_half_ceil {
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
                if c_abs < self.info_half_ceil {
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

    #[cold]
    #[inline(never)]
    fn handle_all_present_slow(
        &self,
        slices: &[&[i8]; MAX_MODULI],
        info_ordered: &[&[i8]; MAX_MODULI],
        elem_idx: usize,
        target_bits: u32,
        fault_shard_mask: &mut u32,
        corrected_elements: &mut usize,
    ) -> Result<(bool, U256), RrnsError> {
        let info_tbl = &self.info_garner_table;
        let (fi_neg, fi_abs) = if info_tbl.count <= 8 {
            let (n, m) = info_tbl.eval_u64_ordered(info_ordered, elem_idx);
            (n, U256::from_u64(m))
        } else if info_tbl.count <= 16 {
            let (n, m) = info_tbl.eval_u128_ordered(info_ordered, elem_idx);
            (n, U256::from_u128(m))
        } else {
            info_tbl.eval_u256_ordered(info_ordered, elem_idx)
        };
        let rec = self.finalize_all_present(
            fi_neg,
            fi_abs,
            |c| slices[c][elem_idx],
            target_bits,
        )?;
        if let RecoveryStatus::CorrectedSingleFault { modulus_idx, .. } = rec.status {
            *fault_shard_mask |= 1u32 << modulus_idx;
            *corrected_elements += 1;
        }
        Ok((rec.is_neg, rec.abs_val))
    }

    #[inline(always)]
    fn finalize_all_present<F: Fn(usize) -> i8>(
        &self,
        x_info_neg: bool,
        x_info_abs: U256,
        get_check: F,
        target_bits: u32,
    ) -> Result<ElementRecoveryU256, RrnsError> {
        let r = self.redundant_count;
        let k_info = self.k_info();
        let mut syndromes = [0u8; MAX_CHECK_MODULI];
        let mut nonzero_checks = 0usize;
        let mut last_nonzero_check = 0usize;
        for c in 0..r {
            let s = self.check_syndrome_for_x_info(c, get_check(c), x_info_neg, x_info_abs);
            syndromes[c] = s;
            if s != 0 {
                nonzero_checks += 1;
                last_nonzero_check = c;
            }
        }

        if nonzero_checks == 0 {
            if x_info_abs < self.info_half_ceil {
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

        if nonzero_checks == 1 {
            if x_info_abs < self.info_half_ceil {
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

        const ALL_CHECKS: [usize; MAX_CHECK_MODULI] = [0, 1, 2, 3, 4, 5, 6, 7];
        if let Some((cand_neg, cand_abs, bad_idx)) = self.syndrome_recover_info_fault_checks(
            x_info_neg,
            x_info_abs,
            &syndromes,
            &ALL_CHECKS[..r],
        ) {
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

        Err(RrnsError::UncorrectableFault {
            surviving_shards: self.len,
            required_shards: k_info,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn finalize_check_erasures_all_info<F: Fn(usize) -> i8>(
        &self,
        present_mask: u32,
        present_count: usize,
        erasures: usize,
        x_info_neg: bool,
        x_info_abs: U256,
        get_check: F,
        target_bits: u32,
    ) -> Result<ElementRecoveryU256, RrnsError> {
        let r = self.redundant_count;
        let k_info = self.k_info();
        let mut syndromes = [0u8; MAX_CHECK_MODULI];
        let mut surv_checks = [0usize; MAX_CHECK_MODULI];
        let mut surv_check_len = 0usize;
        let mut nonzero_checks = 0usize;
        let mut last_nonzero_check = 0usize;

        for c in 0..r {
            if ((present_mask >> c) & 1) == 0 {
                continue;
            }
            surv_checks[surv_check_len] = c;
            surv_check_len += 1;
            let s = self.check_syndrome_for_x_info(c, get_check(c), x_info_neg, x_info_abs);
            syndromes[c] = s;
            if s != 0 {
                nonzero_checks += 1;
                last_nonzero_check = c;
            }
        }

        if nonzero_checks == 0 {
            if x_info_abs < self.info_half_ceil {
                return Ok(ElementRecoveryU256 {
                    is_neg: x_info_neg,
                    abs_val: x_info_abs,
                    status: RecoveryStatus::RecoveredErasures {
                        erased_shards: erasures,
                        parity_checked: true,
                    },
                    achieved_bits: target_bits,
                });
            }
            return Err(RrnsError::UncorrectableFault {
                surviving_shards: present_count,
                required_shards: k_info,
            });
        }

        // At least 2 surviving checks are required to isolate 1 silent fault alongside erasures.
        if surv_check_len >= 2 {
            if nonzero_checks == 1 {
                if x_info_abs < self.info_half_ceil {
                    return Ok(ElementRecoveryU256 {
                        is_neg: x_info_neg,
                        abs_val: x_info_abs,
                        status: RecoveryStatus::RecoveredErasuresAndFault {
                            erased_shards: erasures,
                            modulus_idx: last_nonzero_check,
                            modulus: self.moduli[last_nonzero_check],
                        },
                        achieved_bits: target_bits,
                    });
                }
                return Err(RrnsError::UncorrectableFault {
                    surviving_shards: present_count,
                    required_shards: k_info,
                });
            }

            if let Some((cand_neg, cand_abs, bad_idx)) = self.syndrome_recover_info_fault_checks(
                x_info_neg,
                x_info_abs,
                &syndromes,
                &surv_checks[..surv_check_len],
            ) {
                return Ok(ElementRecoveryU256 {
                    is_neg: cand_neg,
                    abs_val: cand_abs,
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

    fn syndrome_recover_info_fault_checks(
        &self,
        x_info_neg: bool,
        x_info_abs: U256,
        syndromes: &[u8; MAX_CHECK_MODULI],
        check_indices: &[usize],
    ) -> Option<(bool, U256, usize)> {
        let c0 = check_indices[0];
        let m_c0_u8 = self.moduli[c0];
        let m_c0 = m_c0_u8 as u64;
        let s0 = syndromes[c0] as u64;
        let neg_s0 = if s0 == 0 { 0 } else { m_c0 - s0 };
        if neg_s0 == 0 {
            return None;
        }

        let r = self.redundant_count;
        let mut unique: Option<(bool, U256, usize)> = None;

        for i in r..self.len {
            let m_i = self.moduli[i] as u64;
            let a0 = fast_rem_u32_small_u8(
                (neg_s0 as u32) * (self.syndrome_inv[i][c0] as u32),
                m_c0_u8,
            ) as u64;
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
                for &c in &check_indices[1..] {
                    let m_c_u8 = self.moduli[c];
                    let m_c = m_c_u8 as i64;
                    let sc = syndromes[c] as u64;
                    let target = if sc == 0 { 0 } else { (m_c_u8 as u64) - sc };
                    // Strictly descending moduli guarantee |k_i| < m_i < m_c.
                    let k_mod = if k_i < 0 {
                        (k_i + m_c) as u32
                    } else {
                        k_i as u32
                    };
                    let u_mod = self.info_cofactor_mod_check[i][c] as u32;
                    if fast_rem_u32_small_u8(k_mod * u_mod, m_c_u8) as u64 != target {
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
                if cand_abs < self.info_half_ceil {
                    if unique.is_some() {
                        return None;
                    }
                    unique = Some((cand_neg, cand_abs, i));
                }
            }
        }

        unique
    }

    /// Single-element register-only subset Garner (zero `SubsetGarnerTable` memset/copy,
    /// zero `mod_inverse_u64` via erasure-compensated `self.garner_inv[i]`, tiered `u64`/`u128`/`U256`).
    fn garner_subset_u256(
        &self,
        dense_vals: &[i8; MAX_MODULI],
        mask: u32,
        skip_idx: Option<usize>,
    ) -> Result<(bool, U256, U256), RrnsError> {
        let active_mask = match skip_idx {
            Some(s) => mask & !(1u32 << s),
            None => mask,
        };
        if active_mask == 0 {
            return Err(RrnsError::UncorrectableFault {
                surviving_shards: 0,
                required_shards: self.k_info(),
            });
        }
        let full_mask = (1u32 << self.len) - 1;
        let erased_mask = full_mask & !active_mask;

        let mut rem_active = active_mask;
        let i0 = rem_active.trailing_zeros() as usize;
        rem_active &= rem_active - 1;

        let m0 = self.moduli[i0];
        let mut x64 = i8_rem_euclid_u8(dense_vals[i0], m0);
        let mut prod64 = m0 as u64;
        let mut step = 1usize;

        while rem_active != 0 && step < 8 {
            let i = rem_active.trailing_zeros() as usize;
            rem_active &= rem_active - 1;
            let m = self.moduli[i];
            let m64 = m as u64;
            let info = &MOD_U8_TABLE[m as usize];
            let r = i8_rem_euclid_u8(dense_vals[i], m);
            let x_mod = fast_rem_u56_u8(x64, m, info.magic64);
            let mut inv = self.garner_inv[i] as u32;
            let mut em = erased_mask & ((1u32 << i) - 1);
            while em != 0 {
                let e = em.trailing_zeros() as usize;
                em &= em - 1;
                inv = fast_rem_u32_precomp(
                    inv * (self.moduli[e] as u32),
                    m as u32,
                    info.magic32 as u64,
                );
            }
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            let v = fast_rem_u32_precomp(
                (diff as u32) * inv,
                m as u32,
                info.magic32 as u64,
            ) as u64;
            x64 += prod64 * v;
            prod64 *= m64;
            step += 1;
        }

        if rem_active == 0 {
            let prod_u256 = U256::from_u64(prod64);
            return if x64 > (prod64 >> 1) {
                Ok((true, U256::from_u64(prod64 - x64), prod_u256))
            } else {
                Ok((false, U256::from_u64(x64), prod_u256))
            };
        }

        let mut x128 = x64 as u128;
        let mut prod128 = prod64 as u128;
        while rem_active != 0 && step < 16 {
            let i = rem_active.trailing_zeros() as usize;
            rem_active &= rem_active - 1;
            let m = self.moduli[i];
            let m64 = m as u64;
            let info = &MOD_U8_TABLE[m as usize];
            let p = info.pow32;
            let r = i8_rem_euclid_u8(dense_vals[i], m);
            let x_mod = fast_rem_u128_precomp(
                x128,
                m64,
                info.magic64,
                p[0] as u64,
                p[1] as u64,
                p[2] as u64,
            );
            let mut inv = self.garner_inv[i] as u32;
            let mut em = erased_mask & ((1u32 << i) - 1);
            while em != 0 {
                let e = em.trailing_zeros() as usize;
                em &= em - 1;
                inv = fast_rem_u32_precomp(
                    inv * (self.moduli[e] as u32),
                    m as u32,
                    info.magic32 as u64,
                );
            }
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            let v = fast_rem_u32_precomp(
                (diff as u32) * inv,
                m as u32,
                info.magic32 as u64,
            ) as u128;
            x128 += prod128 * v;
            prod128 *= m64 as u128;
            step += 1;
        }

        if rem_active == 0 {
            let prod_u256 = U256::from_u128(prod128);
            return if x128 > (prod128 >> 1) {
                Ok((true, U256::from_u128(prod128 - x128), prod_u256))
            } else {
                Ok((false, U256::from_u128(x128), prod_u256))
            };
        }

        let mut x = U256::from_u128(x128);
        let mut prod = U256::from_u128(prod128);
        while rem_active != 0 {
            let i = rem_active.trailing_zeros() as usize;
            rem_active &= rem_active - 1;
            let m = self.moduli[i];
            let m64 = m as u64;
            let info = &MOD_U8_TABLE[m as usize];
            let r = i8_rem_euclid_u8(dense_vals[i], m);
            let x_mod = x.rem_u8_3limb(m);
            let mut inv = self.garner_inv[i] as u32;
            let mut em = erased_mask & ((1u32 << i) - 1);
            while em != 0 {
                let e = em.trailing_zeros() as usize;
                em &= em - 1;
                inv = fast_rem_u32_precomp(
                    inv * (self.moduli[e] as u32),
                    m as u32,
                    info.magic32 as u64,
                );
            }
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            let v = fast_rem_u32_precomp(
                (diff as u32) * inv,
                m as u32,
                info.magic32 as u64,
            ) as u64;
            x = x.add_mul_u64_3limb(prod, v);
            prod = prod.checked_mul_u64(m64).ok_or(RrnsError::Overflow256)?;
        }

        let half = prod.shr(1);
        if x > half {
            let mag = prod.checked_sub(x).ok_or(RrnsError::Overflow256)?;
            Ok((true, mag, prod))
        } else {
            Ok((false, x, prod))
        }
    }
}

#[inline]
#[allow(dead_code)]
fn fits_strict_half_range(abs_val: U256, modulus_prod: U256) -> bool {
    match abs_val.shl1() {
        Some(two_abs) => two_abs < modulus_prod,
        None => false,
    }
}

#[allow(dead_code)]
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
    assert!(
        modulus != 0,
        "attempt to calculate the remainder with a divisor of zero"
    );
    if modulus == 1 {
        return 0;
    }
    let magic32 = MOD_U8_TABLE[modulus as usize].magic32 as i64;
    center_mod_i8_precomp(val, modulus as i64, (modulus >> 1) as i64, magic32)
}

/// Reduce signed `i128` into symmetric centered `i8` residue `[-floor(m/2), floor(m/2)]`.
#[inline]
pub fn center_mod_i128(val: i128, modulus: u8) -> i8 {
    assert!(
        modulus != 0,
        "attempt to calculate the remainder with a divisor of zero"
    );
    if modulus == 1 {
        return 0;
    }
    let info = &MOD_U8_TABLE[modulus as usize];
    let m64 = modulus as u64;
    center_mod_i128_precomp(
        val,
        m64,
        m64 >> 1,
        info.magic64 as u128,
        info.pow32[0] as u64,
        info.pow32[1] as u64,
        info.pow32[2] as u64,
    )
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
    let info = &MOD_U8_TABLE[modulus as usize];
    let m64 = modulus as u64;
    let half = m64 >> 1;
    let magic64 = info.magic64 as u128;
    let p1 = info.pow32[0] as u64;
    let p2 = info.pow32[1] as u64;
    let p3 = info.pow32[2] as u64;
    for (dst, &v) in out_shard.iter_mut().zip(values.iter()) {
        *dst = center_mod_i128_precomp(v, m64, half, magic64, p1, p2, p3);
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

/// Fused pure-integer IEEE-754 `f64`-bit scaling (round-to-nearest-even) and centered
/// modulo `m in 2..=255` with narrow `u32`/`u56` Barrett fast paths.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn f64_bits_to_centered_mod_i8(
    bits: u64,
    shift: i32,
    m64: u64,
    half: u64,
    magic32: u64,
    magic64: u128,
    p1: u64,
    p2: u64,
    p3: u64,
) -> Result<i8, RrnsError> {
    let is_neg = (bits >> 63) != 0;
    let biased_exp = ((bits >> 52) & 0x7ff) as u32;
    if biased_exp == 0x7ff {
        return Err(RrnsError::NonFiniteFloatBits);
    }
    let frac = bits & ((1u64 << 52) - 1);
    let (sig, exp) = if biased_exp != 0 {
        ((1u64 << 52) | frac, (biased_exp as i32) - 1023)
    } else if frac == 0 {
        return Ok(0);
    } else {
        let lz = frac.leading_zeros() - 11;
        (frac << lz, -1022 - (lz as i32))
    };
    let p2_exp = (exp - 52)
        .checked_add(shift)
        .ok_or(RrnsError::OverflowI128)?;
    let r_abs = if p2_exp >= 0 {
        if p2_exp > 74 {
            return Err(RrnsError::OverflowI128);
        }
        if p2_exp < 4 {
            let v = sig << (p2_exp as u32);
            fast_rem_u56_u8(v, m64 as u8, magic64 as u64)
        } else {
            let mag = (sig as u128) << (p2_exp as u32);
            fast_rem_u128_precomp(mag, m64, magic64 as u64, p1, p2, p3)
        }
    } else {
        let sh = (-p2_exp) as u32;
        let mag = if sh >= 64 {
            0u64
        } else {
            let q = sig >> sh;
            let rem = sig & ((1u64 << sh) - 1);
            let half_sh = 1u64 << (sh - 1);
            q + u64::from(rem + (q & 1) > half_sh)
        };
        if mag < (1u64 << 24) {
            fast_rem_u32_precomp(mag as u32, m64 as u32, magic32) as u64
        } else {
            fast_rem_u56_u8(mag, m64 as u8, magic64 as u64)
        }
    };
    let r = if is_neg && r_abs != 0 {
        m64 - r_abs
    } else {
        r_abs
    };
    let centered = if r > half {
        (r as i64) - (m64 as i64)
    } else {
        r as i64
    };
    Ok(centered as i8)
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
    let info = &MOD_U8_TABLE[modulus as usize];
    let m64 = modulus as u64;
    let half = m64 >> 1;
    let magic32 = info.magic32 as u64;
    let magic64 = info.magic64 as u128;
    let p1 = info.pow32[0] as u64;
    let p2 = info.pow32[1] as u64;
    let p3 = info.pow32[2] as u64;
    for i in 0..m {
        let sh = row_shifts[i];
        let a_row = &a_bits[i * k..(i + 1) * k];
        let out_row = &mut out_shard[i * k..(i + 1) * k];
        for (dst, &bits) in out_row.iter_mut().zip(a_row.iter()) {
            *dst = f64_bits_to_centered_mod_i8(bits, sh, m64, half, magic32, magic64, p1, p2, p3)?;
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
    let info = &MOD_U8_TABLE[modulus as usize];
    let m64 = modulus as u64;
    let half = m64 >> 1;
    let magic32 = info.magic32 as u64;
    let magic64 = info.magic64 as u128;
    let p1 = info.pow32[0] as u64;
    let p2 = info.pow32[1] as u64;
    let p3 = info.pow32[2] as u64;
    let shifts = &col_shifts[..n];
    for t in 0..k {
        let b_row = &b_bits[t * n..(t + 1) * n];
        let out_row = &mut out_shard[t * n..(t + 1) * n];
        for ((dst, &bits), &sh) in out_row.iter_mut().zip(b_row.iter()).zip(shifts.iter()) {
            *dst = f64_bits_to_centered_mod_i8(bits, sh, m64, half, magic32, magic64, p1, p2, p3)?;
        }
    }
    Ok(())
}

/// Contiguous `4 x 4` INT8 dot-product micro-kernel over stride-1 `A` rows and transposed
/// `B` columns (`a[0..len]`, `b[0..len]`).
///
/// 16 `i32` accumulators + 8 input vectors fit in 32 ARM64 NEON registers, doubling
/// arithmetic intensity (`16 SDOT / 8 loads`) vs `2 x 4`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn gemm_dot_4x4(
    a0: &[i8],
    a1: &[i8],
    a2: &[i8],
    a3: &[i8],
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    b3: &[i8],
    c0: &mut [i32],
    c1: &mut [i32],
    c2: &mut [i32],
    c3: &mut [i32],
) {
    let len = a0.len();
    let a0 = &a0[..len];
    let a1 = &a1[..len];
    let a2 = &a2[..len];
    let a3 = &a3[..len];
    let b0 = &b0[..len];
    let b1 = &b1[..len];
    let b2 = &b2[..len];
    let b3 = &b3[..len];

    let (mut c00, mut c01, mut c02, mut c03) = (0i32, 0i32, 0i32, 0i32);
    let (mut c10, mut c11, mut c12, mut c13) = (0i32, 0i32, 0i32, 0i32);
    let (mut c20, mut c21, mut c22, mut c23) = (0i32, 0i32, 0i32, 0i32);
    let (mut c30, mut c31, mut c32, mut c33) = (0i32, 0i32, 0i32, 0i32);

    for t in 0..len {
        let x0 = a0[t] as i32;
        let x1 = a1[t] as i32;
        let x2 = a2[t] as i32;
        let x3 = a3[t] as i32;
        let y0 = b0[t] as i32;
        let y1 = b1[t] as i32;
        let y2 = b2[t] as i32;
        let y3 = b3[t] as i32;

        c00 = c00.wrapping_add(x0.wrapping_mul(y0));
        c01 = c01.wrapping_add(x0.wrapping_mul(y1));
        c02 = c02.wrapping_add(x0.wrapping_mul(y2));
        c03 = c03.wrapping_add(x0.wrapping_mul(y3));

        c10 = c10.wrapping_add(x1.wrapping_mul(y0));
        c11 = c11.wrapping_add(x1.wrapping_mul(y1));
        c12 = c12.wrapping_add(x1.wrapping_mul(y2));
        c13 = c13.wrapping_add(x1.wrapping_mul(y3));

        c20 = c20.wrapping_add(x2.wrapping_mul(y0));
        c21 = c21.wrapping_add(x2.wrapping_mul(y1));
        c22 = c22.wrapping_add(x2.wrapping_mul(y2));
        c23 = c23.wrapping_add(x2.wrapping_mul(y3));

        c30 = c30.wrapping_add(x3.wrapping_mul(y0));
        c31 = c31.wrapping_add(x3.wrapping_mul(y1));
        c32 = c32.wrapping_add(x3.wrapping_mul(y2));
        c33 = c33.wrapping_add(x3.wrapping_mul(y3));
    }

    c0[0] = c0[0].wrapping_add(c00);
    c0[1] = c0[1].wrapping_add(c01);
    c0[2] = c0[2].wrapping_add(c02);
    c0[3] = c0[3].wrapping_add(c03);

    c1[0] = c1[0].wrapping_add(c10);
    c1[1] = c1[1].wrapping_add(c11);
    c1[2] = c1[2].wrapping_add(c12);
    c1[3] = c1[3].wrapping_add(c13);

    c2[0] = c2[0].wrapping_add(c20);
    c2[1] = c2[1].wrapping_add(c21);
    c2[2] = c2[2].wrapping_add(c22);
    c2[3] = c2[3].wrapping_add(c23);

    c3[0] = c3[0].wrapping_add(c30);
    c3[1] = c3[1].wrapping_add(c31);
    c3[2] = c3[2].wrapping_add(c32);
    c3[3] = c3[3].wrapping_add(c33);
}

/// Contiguous `2 x 4` INT8 dot-product micro-kernel over stride-1 `A` rows and transposed
/// `B` columns (`a[0..len]`, `b[0..len]`).
///
/// Using 8 `i32` accumulators with contiguous stride-1 slices keeps register pressure well
/// below 32 NEON / 16 AVX2 registers so LLVM's Loop Vectorizer emits pure vector `ldr q` +
/// `smull`/`smlal`/`sadalp` (or `sdot`/VNNI) with zero byte-gather `ld1.b` and zero spills.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn gemm_dot_2x4(
    a0: &[i8],
    a1: &[i8],
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    b3: &[i8],
    c0: &mut [i32],
    c1: &mut [i32],
) {
    let len = a0.len();
    let a0 = &a0[..len];
    let a1 = &a1[..len];
    let b0 = &b0[..len];
    let b1 = &b1[..len];
    let b2 = &b2[..len];
    let b3 = &b3[..len];

    let mut c00 = 0i32;
    let mut c01 = 0i32;
    let mut c02 = 0i32;
    let mut c03 = 0i32;
    let mut c10 = 0i32;
    let mut c11 = 0i32;
    let mut c12 = 0i32;
    let mut c13 = 0i32;

    for t in 0..len {
        let x0 = a0[t] as i32;
        let x1 = a1[t] as i32;
        let y0 = b0[t] as i32;
        let y1 = b1[t] as i32;
        let y2 = b2[t] as i32;
        let y3 = b3[t] as i32;
        c00 = c00.wrapping_add(x0.wrapping_mul(y0));
        c01 = c01.wrapping_add(x0.wrapping_mul(y1));
        c02 = c02.wrapping_add(x0.wrapping_mul(y2));
        c03 = c03.wrapping_add(x0.wrapping_mul(y3));
        c10 = c10.wrapping_add(x1.wrapping_mul(y0));
        c11 = c11.wrapping_add(x1.wrapping_mul(y1));
        c12 = c12.wrapping_add(x1.wrapping_mul(y2));
        c13 = c13.wrapping_add(x1.wrapping_mul(y3));
    }

    c0[0] = c0[0].wrapping_add(c00);
    c0[1] = c0[1].wrapping_add(c01);
    c0[2] = c0[2].wrapping_add(c02);
    c0[3] = c0[3].wrapping_add(c03);
    c1[0] = c1[0].wrapping_add(c10);
    c1[1] = c1[1].wrapping_add(c11);
    c1[2] = c1[2].wrapping_add(c12);
    c1[3] = c1[3].wrapping_add(c13);
}

#[inline(always)]
fn gemm_dot_1x4(
    a0: &[i8],
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    b3: &[i8],
    c0: &mut [i32],
) {
    let len = a0.len();
    let a0 = &a0[..len];
    let b0 = &b0[..len];
    let b1 = &b1[..len];
    let b2 = &b2[..len];
    let b3 = &b3[..len];

    let mut c00 = 0i32;
    let mut c01 = 0i32;
    let mut c02 = 0i32;
    let mut c03 = 0i32;

    for t in 0..len {
        let x0 = a0[t] as i32;
        c00 = c00.wrapping_add(x0.wrapping_mul(b0[t] as i32));
        c01 = c01.wrapping_add(x0.wrapping_mul(b1[t] as i32));
        c02 = c02.wrapping_add(x0.wrapping_mul(b2[t] as i32));
        c03 = c03.wrapping_add(x0.wrapping_mul(b3[t] as i32));
    }

    c0[0] = c0[0].wrapping_add(c00);
    c0[1] = c0[1].wrapping_add(c01);
    c0[2] = c0[2].wrapping_add(c02);
    c0[3] = c0[3].wrapping_add(c03);
}

/// Cache-friendly sequential `ikj` path for skinny `m < 2` or tiny GEMMs (zero B-packing overhead).
#[allow(clippy::too_many_arguments)]
fn gemm_ikj_small(
    m: usize,
    n: usize,
    k: usize,
    a_shard: &[i8],
    b_shard: &[i8],
    c_out: &mut [i8],
    m_i64: i64,
    half_i64: i64,
    magic32_i64: i64,
) {
    const JTILE: usize = 64;
    let mut acc = [0i32; JTILE];
    for i in 0..m {
        let a_row = &a_shard[i * k..(i + 1) * k];
        let c_row = &mut c_out[i * n..(i + 1) * n];
        let mut j0 = 0usize;
        while j0 < n {
            let jlen = (n - j0).min(JTILE);
            let acc_slice = &mut acc[..jlen];
            acc_slice.fill(0);
            for (t, &a_val) in a_row.iter().enumerate() {
                let av = a_val as i32;
                let b_row = &b_shard[t * n + j0..t * n + j0 + jlen];
                for (a_slot, &bv) in acc_slice.iter_mut().zip(b_row.iter()) {
                    *a_slot = a_slot.wrapping_add(av.wrapping_mul(bv as i32));
                }
            }
            for (c_slot, &v) in c_row[j0..j0 + jlen].iter_mut().zip(acc_slice.iter()) {
                *c_slot = center_mod_i8_precomp(v, m_i64, half_i64, magic32_i64);
            }
            j0 += jlen;
        }
    }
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

    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        c_out[..c_need].fill(0);
        return Ok(());
    }

    let m_i64 = modulus as i64;
    let half_i64 = (modulus >> 1) as i64;
    let magic32_i64 = MOD_U8_TABLE[modulus as usize].magic32 as i64;

    // For `k <= 131_071`, `k * 128 * 128 = 2_147_467_264 <= i32::MAX`, so NO partial or total
    // sum of ANY `i8 * i8` terms can ever overflow `i32`. For larger `k`, verify actual operand
    // bounds once in O(mk + kn) and fall back to checked scalar only on out-of-range inputs.
    const SAFE_ANY_I8_K: usize = (i32::MAX as usize) / (128 * 128);
    if k > SAFE_ANY_I8_K {
        let mut max_a = 0u32;
        for &v in &a_shard[..a_need] {
            let av = v.unsigned_abs() as u32;
            if av > max_a {
                max_a = av;
            }
        }
        let mut max_b = 0u32;
        for &v in &b_shard[..b_need] {
            let bv = v.unsigned_abs() as u32;
            if bv > max_b {
                max_b = bv;
            }
        }
        if (k as u128) * (max_a as u128) * (max_b as u128) > i32::MAX as u128 {
            for i in 0..m {
                for j in 0..n {
                    let mut acc: i32 = 0;
                    for t in 0..k {
                        let prod = (a_shard[i * k + t] as i32) * (b_shard[t * n + j] as i32);
                        acc = acc.checked_add(prod).ok_or(RrnsError::ModulusExceedsI32Bound)?;
                    }
                    c_out[i * n + j] = center_mod_i8_precomp(acc, m_i64, half_i64, magic32_i64);
                }
            }
            return Ok(());
        }
    }

    if m < 2 || k < 16 || m.saturating_mul(n).saturating_mul(k) < 2048 {
        gemm_ikj_small(
            m,
            n,
            k,
            a_shard,
            b_shard,
            c_out,
            m_i64,
            half_i64,
            magic32_i64,
        );
        return Ok(());
    }

    // Cache-blocked GEMM with transposed B panels `[NC][KC]` (4 KiB, L1-resident):
    // - For `m <= MC`, stays strictly on the stack (`~8 KiB`, zero heap allocations).
    // - For `m > MC`, loops `j0` outer -> `k0` middle -> `i0` inner so each `B` panel is
    //   transposed ONCE (instead of `ceil(m / MC)` times), keeping `b_pack` hot in L1D.
    const MC: usize = 64;
    const NC: usize = 16;
    const KC: usize = 256;

    let mut b_pack = [[0i8; KC]; NC];

    #[inline(always)]
    fn pack_b_panel(
        b_shard: &[i8],
        n: usize,
        k0: usize,
        kc: usize,
        j0: usize,
        nc: usize,
        nc_pad: usize,
        b_pack: &mut [[i8; KC]; NC],
    ) {
        if nc == NC {
            for t in 0..kc {
                let b_src = &b_shard[(k0 + t) * n + j0..(k0 + t) * n + j0 + NC];
                for jj in 0..NC {
                    b_pack[jj][t] = b_src[jj];
                }
            }
        } else {
            for t in 0..kc {
                let b_src = &b_shard[(k0 + t) * n + j0..(k0 + t) * n + j0 + nc];
                for jj in 0..nc {
                    b_pack[jj][t] = b_src[jj];
                }
            }
            for b_col in &mut b_pack[nc..nc_pad] {
                b_col[..kc].fill(0);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn run_panel_k_slice(
        a_shard: &[i8],
        k: usize,
        k0: usize,
        kc: usize,
        m: usize,
        nc_pad: usize,
        b_pack: &[[i8; KC]; NC],
        c_acc: &mut [[i32; NC]],
    ) {
        let mut ii = 0usize;
        while ii + 4 <= m {
            let a0 = &a_shard[ii * k + k0..ii * k + k0 + kc];
            let a1 = &a_shard[(ii + 1) * k + k0..(ii + 1) * k + k0 + kc];
            let a2 = &a_shard[(ii + 2) * k + k0..(ii + 2) * k + k0 + kc];
            let a3 = &a_shard[(ii + 3) * k + k0..(ii + 3) * k + k0 + kc];
            let (r0, rest) = c_acc[ii..ii + 4].split_at_mut(1);
            let (r1, rest) = rest.split_at_mut(1);
            let (r2, r3) = rest.split_at_mut(1);
            let mut jj = 0usize;
            while jj < nc_pad {
                gemm_dot_4x4(
                    a0,
                    a1,
                    a2,
                    a3,
                    &b_pack[jj][..kc],
                    &b_pack[jj + 1][..kc],
                    &b_pack[jj + 2][..kc],
                    &b_pack[jj + 3][..kc],
                    &mut r0[0][jj..jj + 4],
                    &mut r1[0][jj..jj + 4],
                    &mut r2[0][jj..jj + 4],
                    &mut r3[0][jj..jj + 4],
                );
                jj += 4;
            }
            ii += 4;
        }
        while ii + 2 <= m {
            let a0 = &a_shard[ii * k + k0..ii * k + k0 + kc];
            let a1 = &a_shard[(ii + 1) * k + k0..(ii + 1) * k + k0 + kc];
            let (r0, r1) = c_acc[ii..ii + 2].split_at_mut(1);
            let mut jj = 0usize;
            while jj < nc_pad {
                gemm_dot_2x4(
                    a0,
                    a1,
                    &b_pack[jj][..kc],
                    &b_pack[jj + 1][..kc],
                    &b_pack[jj + 2][..kc],
                    &b_pack[jj + 3][..kc],
                    &mut r0[0][jj..jj + 4],
                    &mut r1[0][jj..jj + 4],
                );
                jj += 4;
            }
            ii += 2;
        }
        if ii < m {
            let a0 = &a_shard[ii * k + k0..ii * k + k0 + kc];
            let mut jj = 0usize;
            while jj < nc_pad {
                gemm_dot_1x4(
                    a0,
                    &b_pack[jj][..kc],
                    &b_pack[jj + 1][..kc],
                    &b_pack[jj + 2][..kc],
                    &b_pack[jj + 3][..kc],
                    &mut c_acc[ii][jj..jj + 4],
                );
                jj += 4;
            }
        }
    }

    if m <= MC {
        let mut c_acc = [[0i32; NC]; MC];
        let mut j0 = 0usize;
        while j0 < n {
            let nc = (n - j0).min(NC);
            let nc_pad = (nc + 3) & !3;
            for row in &mut c_acc[..m] {
                row[..nc_pad].fill(0);
            }
            let mut k0 = 0usize;
            while k0 < k {
                let kc = (k - k0).min(KC);
                pack_b_panel(b_shard, n, k0, kc, j0, nc, nc_pad, &mut b_pack);
                run_panel_k_slice(a_shard, k, k0, kc, m, nc_pad, &b_pack, &mut c_acc[..m]);
                k0 += kc;
            }
            for (ii, acc_row) in c_acc.iter().enumerate().take(m) {
                let c_row = &mut c_out[ii * n + j0..ii * n + j0 + nc];
                for (dst, &val) in c_row.iter_mut().zip(acc_row[..nc].iter()) {
                    *dst = center_mod_i8_precomp(val, m_i64, half_i64, magic32_i64);
                }
            }
            j0 += nc;
        }
    } else {
        let mut c_acc = alloc::vec![[0i32; NC]; m];
        let mut j0 = 0usize;
        while j0 < n {
            let nc = (n - j0).min(NC);
            let nc_pad = (nc + 3) & !3;
            for row in &mut c_acc {
                row[..nc_pad].fill(0);
            }
            let mut k0 = 0usize;
            while k0 < k {
                let kc = (k - k0).min(KC);
                pack_b_panel(b_shard, n, k0, kc, j0, nc, nc_pad, &mut b_pack);
                run_panel_k_slice(a_shard, k, k0, kc, m, nc_pad, &b_pack, &mut c_acc);
                k0 += kc;
            }
            for (ii, acc_row) in c_acc.iter().enumerate() {
                let c_row = &mut c_out[ii * n + j0..ii * n + j0 + nc];
                for (dst, &val) in c_row.iter_mut().zip(acc_row[..nc].iter()) {
                    *dst = center_mod_i8_precomp(val, m_i64, half_i64, magic32_i64);
                }
            }
            j0 += nc;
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
        if actions.len() <= 32 {
            for shard in &mut self.shards {
                if shard.state == ShardState::Assigned
                    && actions
                        .iter()
                        .any(|&FallbackAction::RequeueLocal(job_id)| job_id == shard.job_id)
                {
                    shard.state = ShardState::Dropped(DropReason::LeaseExpired);
                }
            }
        } else {
            let expired_jobs: BTreeSet<u64> = actions
                .iter()
                .map(|&FallbackAction::RequeueLocal(job_id)| job_id)
                .collect();
            for shard in &mut self.shards {
                if shard.state == ShardState::Assigned && expired_jobs.contains(&shard.job_id) {
                    shard.state = ShardState::Dropped(DropReason::LeaseExpired);
                }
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

const CRT_TILE: usize = 64;

/// 64-element L1-tiled Kawamura-RNS parallel CRT for `CrtTier::U64` (`r == 2`, all moduli >= 128).
///
/// Uses pure `u32 * u32 -> u64` (`umlal.2d` / `vpmuludq`) and `u32` (`mla.4s`) accumulators
/// because neither ARM64 NEON nor x86_64 AVX2 has native `u64 * u64 -> u64` SIMD multiply.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn reconstruct_all_present_u64_r2<F>(
    plan: &RrnsOffloadPlan,
    slices: &[&[i8]; MAX_MODULI],
    info_ordered: &[&[i8]; MAX_MODULI],
    elems: usize,
    target_bits: u32,
    fault_shard_mask: &mut u32,
    corrected_elements: &mut usize,
    mut emit: F,
) -> Result<(), RrnsError>
where
    F: FnMut(usize, bool, U256) -> Result<(), RrnsError>,
{
    let k_info = plan.k_info();
    let info_tbl = &plan.info_garner_table;
    let prod64 = plan.info_product.limbs[0];
    let half64 = prod64 >> 1;
    let half_ceil64 = plan.info_half_ceil.limbs[0];
    let mc0 = plan.moduli[0] as u32;
    let mc1 = plan.moduli[1] as u32;
    let magic_c0 = MOD_U8_TABLE[mc0 as usize].magic32 as u64;
    let magic_c1 = MOD_U8_TABLE[mc1 as usize].magic32 as u64;
    let pm0 = plan.info_product_mod_check[0] as u32;
    let pm1 = plan.info_product_mod_check[1] as u32;
    let (s_c0, s_c1) = (slices[0], slices[1]);

    let mut acc0_buf = [0u64; CRT_TILE];
    let mut acc1_buf = [0u32; CRT_TILE];
    let mut frac_buf = [0u64; CRT_TILE];
    let mut c0_buf = [0u32; CRT_TILE];
    let mut c1_buf = [0u32; CRT_TILE];

    let mut base = 0usize;
    while base < elems {
        let tlen = (elems - base).min(CRT_TILE);
        acc0_buf.fill(0);
        acc1_buf.fill(0);
        frac_buf.fill(0);
        c0_buf.fill(0);
        c1_buf.fill(0);

        if tlen == CRT_TILE {
            for step in 0..k_info {
                let i = 2 + step;
                let m32 = info_tbl.moduli[step] as u32;
                let m_i32 = m32 as i32;
                let inv = plan.info_crt_inv[step] as u32;
                let magic = info_tbl.magic32[step] as u64;
                let cof = plan.info_cofactors[i].limbs[0];
                let w0 = (cof as u32) as u64;
                let w1 = (cof >> 32) as u32;
                let cm0 = plan.info_cofactor_mod_check[i][0] as u32;
                let cm1 = plan.info_cofactor_mod_check[i][1] as u32;
                let src = &info_ordered[step][base..base + CRT_TILE];

                for j in 0..CRT_TILE {
                    let v = src[j] as i32;
                    let r_u = if v < 0 { v + m_i32 } else { v } as u32;
                    let prod_inv = r_u * inv;
                    let q_a = ((prod_inv as u64 * magic) >> 32) as u32;
                    let a = prod_inv - q_a * m32;
                    let a64 = a as u64;
                    acc0_buf[j] += a64 * w0;
                    acc1_buf[j] = acc1_buf[j].wrapping_add(a.wrapping_mul(w1));
                    frac_buf[j] += a64 * magic;
                    c0_buf[j] += a * cm0;
                    c1_buf[j] += a * cm1;
                }
            }
        } else {
            for step in 0..k_info {
                let i = 2 + step;
                let m32 = info_tbl.moduli[step] as u32;
                let m_i32 = m32 as i32;
                let inv = plan.info_crt_inv[step] as u32;
                let magic = info_tbl.magic32[step] as u64;
                let cof = plan.info_cofactors[i].limbs[0];
                let w0 = (cof as u32) as u64;
                let w1 = (cof >> 32) as u32;
                let cm0 = plan.info_cofactor_mod_check[i][0] as u32;
                let cm1 = plan.info_cofactor_mod_check[i][1] as u32;
                let src = &info_ordered[step][base..base + tlen];

                for j in 0..tlen {
                    let v = src[j] as i32;
                    let r_u = if v < 0 { v + m_i32 } else { v } as u32;
                    let prod_inv = r_u * inv;
                    let q_a = ((prod_inv as u64 * magic) >> 32) as u32;
                    let a = prod_inv - q_a * m32;
                    let a64 = a as u64;
                    acc0_buf[j] += a64 * w0;
                    acc1_buf[j] = acc1_buf[j].wrapping_add(a.wrapping_mul(w1));
                    frac_buf[j] += a64 * magic;
                    c0_buf[j] += a * cm0;
                    c1_buf[j] += a * cm1;
                }
            }
        }

        let rc0 = &s_c0[base..base + tlen];
        let rc1 = &s_c1[base..base + tlen];
        for j in 0..tlen {
            let sum = acc0_buf[j].wrapping_add((acc1_buf[j] as u64) << 32);
            let q = frac_buf[j] >> 32;
            let diff = sum.wrapping_sub(q.wrapping_mul(prod64));
            let (x_neg, x_u64, q_true) = if diff >= prod64 {
                (true, diff.wrapping_neg(), q - 1)
            } else if diff > half64 {
                (true, prod64 - diff, q)
            } else {
                (false, diff, q)
            };
            let qt = q_true as u32;
            let e0 = fast_rem_u32_precomp(c0_buf[j] + (mc0 << 5) - qt * pm0, mc0, magic_c0);
            let e1 = fast_rem_u32_precomp(c1_buf[j] + (mc1 << 5) - qt * pm1, mc1, magic_c1);
            let r0 = i8_rem_euclid_ge128(rc0[j], mc0 as u64) as u32;
            let r1 = i8_rem_euclid_ge128(rc1[j], mc1 as u64) as u32;
            if x_u64 < half_ceil64 && e0 == r0 && e1 == r1 {
                emit(base + j, x_neg, U256::from_u64(x_u64))?;
            } else {
                let (fn_neg, fn_abs) = plan.handle_all_present_slow(
                    slices,
                    info_ordered,
                    base + j,
                    target_bits,
                    fault_shard_mask,
                    corrected_elements,
                )?;
                emit(base + j, fn_neg, fn_abs)?;
            }
        }
        base += tlen;
    }
    Ok(())
}

/// 64-element L1-tiled Kawamura-RNS parallel CRT for `CrtTier::U128` (`r == 2`, all moduli >= 128).
/// Pure `u32 * u32 -> u64` (`umlal.2d` / `vpmuludq`) accumulators across 4 32-bit limbs.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn reconstruct_all_present_u128_r2<F>(
    plan: &RrnsOffloadPlan,
    slices: &[&[i8]; MAX_MODULI],
    info_ordered: &[&[i8]; MAX_MODULI],
    elems: usize,
    target_bits: u32,
    fault_shard_mask: &mut u32,
    corrected_elements: &mut usize,
    mut emit: F,
) -> Result<(), RrnsError>
where
    F: FnMut(usize, bool, U256) -> Result<(), RrnsError>,
{
    let k_info = plan.k_info();
    let info_tbl = &plan.info_garner_table;
    let prod128 =
        (plan.info_product.limbs[0] as u128) | ((plan.info_product.limbs[1] as u128) << 64);
    let half128 = prod128 >> 1;
    let half_ceil128 =
        (plan.info_half_ceil.limbs[0] as u128) | ((plan.info_half_ceil.limbs[1] as u128) << 64);
    let mc0 = plan.moduli[0] as u32;
    let mc1 = plan.moduli[1] as u32;
    let magic_c0 = MOD_U8_TABLE[mc0 as usize].magic32 as u64;
    let magic_c1 = MOD_U8_TABLE[mc1 as usize].magic32 as u64;
    let pm0 = plan.info_product_mod_check[0] as u32;
    let pm1 = plan.info_product_mod_check[1] as u32;
    let (s_c0, s_c1) = (slices[0], slices[1]);

    let mut acc0_buf = [0u64; CRT_TILE];
    let mut acc1_buf = [0u64; CRT_TILE];
    let mut acc2_buf = [0u64; CRT_TILE];
    let mut acc3_buf = [0u32; CRT_TILE];
    let mut frac_buf = [0u64; CRT_TILE];
    let mut c0_buf = [0u32; CRT_TILE];
    let mut c1_buf = [0u32; CRT_TILE];

    let mut base = 0usize;
    while base < elems {
        let tlen = (elems - base).min(CRT_TILE);
        acc0_buf.fill(0);
        acc1_buf.fill(0);
        acc2_buf.fill(0);
        acc3_buf.fill(0);
        frac_buf.fill(0);
        c0_buf.fill(0);
        c1_buf.fill(0);

        if tlen == CRT_TILE {
            for step in 0..k_info {
                let i = 2 + step;
                let m32 = info_tbl.moduli[step] as u32;
                let m_i32 = m32 as i32;
                let inv = plan.info_crt_inv[step] as u32;
                let magic = info_tbl.magic32[step] as u64;
                let l0 = plan.info_cofactors[i].limbs[0];
                let l1 = plan.info_cofactors[i].limbs[1];
                let w0 = (l0 as u32) as u64;
                let w1 = l0 >> 32;
                let w2 = (l1 as u32) as u64;
                let w3 = (l1 >> 32) as u32;
                let cm0 = plan.info_cofactor_mod_check[i][0] as u32;
                let cm1 = plan.info_cofactor_mod_check[i][1] as u32;
                let src = &info_ordered[step][base..base + CRT_TILE];

                for j in 0..CRT_TILE {
                    let v = src[j] as i32;
                    let r_u = if v < 0 { v + m_i32 } else { v } as u32;
                    let prod_inv = r_u * inv;
                    let q_a = ((prod_inv as u64 * magic) >> 32) as u32;
                    let a = prod_inv - q_a * m32;
                    let a64 = a as u64;
                    acc0_buf[j] += a64 * w0;
                    acc1_buf[j] += a64 * w1;
                    acc2_buf[j] += a64 * w2;
                    acc3_buf[j] = acc3_buf[j].wrapping_add(a.wrapping_mul(w3));
                    frac_buf[j] += a64 * magic;
                    c0_buf[j] += a * cm0;
                    c1_buf[j] += a * cm1;
                }
            }
        } else {
            for step in 0..k_info {
                let i = 2 + step;
                let m32 = info_tbl.moduli[step] as u32;
                let m_i32 = m32 as i32;
                let inv = plan.info_crt_inv[step] as u32;
                let magic = info_tbl.magic32[step] as u64;
                let l0 = plan.info_cofactors[i].limbs[0];
                let l1 = plan.info_cofactors[i].limbs[1];
                let w0 = (l0 as u32) as u64;
                let w1 = l0 >> 32;
                let w2 = (l1 as u32) as u64;
                let w3 = (l1 >> 32) as u32;
                let cm0 = plan.info_cofactor_mod_check[i][0] as u32;
                let cm1 = plan.info_cofactor_mod_check[i][1] as u32;
                let src = &info_ordered[step][base..base + tlen];

                for j in 0..tlen {
                    let v = src[j] as i32;
                    let r_u = if v < 0 { v + m_i32 } else { v } as u32;
                    let prod_inv = r_u * inv;
                    let q_a = ((prod_inv as u64 * magic) >> 32) as u32;
                    let a = prod_inv - q_a * m32;
                    let a64 = a as u64;
                    acc0_buf[j] += a64 * w0;
                    acc1_buf[j] += a64 * w1;
                    acc2_buf[j] += a64 * w2;
                    acc3_buf[j] = acc3_buf[j].wrapping_add(a.wrapping_mul(w3));
                    frac_buf[j] += a64 * magic;
                    c0_buf[j] += a * cm0;
                    c1_buf[j] += a * cm1;
                }
            }
        }

        let rc0 = &s_c0[base..base + tlen];
        let rc1 = &s_c1[base..base + tlen];
        for j in 0..tlen {
            let t0 = acc0_buf[j];
            let t1 = acc1_buf[j] + (t0 >> 32);
            let t2 = acc2_buf[j] + (t1 >> 32);
            let t3 = acc3_buf[j].wrapping_add((t2 >> 32) as u32);
            let lo = ((t0 as u32) as u64) | (((t1 as u32) as u64) << 32);
            let hi = ((t2 as u32) as u64) | ((t3 as u64) << 32);
            let sum = (lo as u128) | ((hi as u128) << 64);
            let q = frac_buf[j] >> 32;
            let diff = sum.wrapping_sub((q as u128).wrapping_mul(prod128));
            let (x_neg, x_u128, q_true) = if diff >= prod128 {
                (true, diff.wrapping_neg(), q - 1)
            } else if diff > half128 {
                (true, prod128 - diff, q)
            } else {
                (false, diff, q)
            };
            let qt = q_true as u32;
            let e0 = fast_rem_u32_precomp(c0_buf[j] + (mc0 << 5) - qt * pm0, mc0, magic_c0);
            let e1 = fast_rem_u32_precomp(c1_buf[j] + (mc1 << 5) - qt * pm1, mc1, magic_c1);
            let r0 = i8_rem_euclid_ge128(rc0[j], mc0 as u64) as u32;
            let r1 = i8_rem_euclid_ge128(rc1[j], mc1 as u64) as u32;
            if x_u128 < half_ceil128 && e0 == r0 && e1 == r1 {
                emit(base + j, x_neg, U256::from_u128(x_u128))?;
            } else {
                let (fn_neg, fn_abs) = plan.handle_all_present_slow(
                    slices,
                    info_ordered,
                    base + j,
                    target_bits,
                    fault_shard_mask,
                    corrected_elements,
                )?;
                emit(base + j, fn_neg, fn_abs)?;
            }
        }
        base += tlen;
    }
    Ok(())
}

/// 64-element L1-tiled Kawamura-RNS parallel CRT for 3-limb `CrtTier::U256` (`r == 2`, all >= 128).
/// Pure `u32 * u32 -> u64` (`umlal.2d` / `vpmuludq`) accumulators across 6 32-bit limbs.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn reconstruct_all_present_u256_r2<F>(
    plan: &RrnsOffloadPlan,
    slices: &[&[i8]; MAX_MODULI],
    info_ordered: &[&[i8]; MAX_MODULI],
    elems: usize,
    target_bits: u32,
    fault_shard_mask: &mut u32,
    corrected_elements: &mut usize,
    mut emit: F,
) -> Result<(), RrnsError>
where
    F: FnMut(usize, bool, U256) -> Result<(), RrnsError>,
{
    let k_info = plan.k_info();
    let info_tbl = &plan.info_garner_table;
    let prod = plan.info_product;
    let half = prod.shr(1);
    let half_ceil = plan.info_half_ceil;
    let mc0 = plan.moduli[0] as u32;
    let mc1 = plan.moduli[1] as u32;
    let magic_c0 = MOD_U8_TABLE[mc0 as usize].magic32 as u64;
    let magic_c1 = MOD_U8_TABLE[mc1 as usize].magic32 as u64;
    let pm0 = plan.info_product_mod_check[0] as u32;
    let pm1 = plan.info_product_mod_check[1] as u32;
    let (s_c0, s_c1) = (slices[0], slices[1]);

    let mut acc0_buf = [0u64; CRT_TILE];
    let mut acc1_buf = [0u64; CRT_TILE];
    let mut acc2_buf = [0u64; CRT_TILE];
    let mut acc3_buf = [0u64; CRT_TILE];
    let mut acc4_buf = [0u64; CRT_TILE];
    let mut acc5_buf = [0u64; CRT_TILE];
    let mut frac_buf = [0u64; CRT_TILE];
    let mut c0_buf = [0u32; CRT_TILE];
    let mut c1_buf = [0u32; CRT_TILE];

    let mut base = 0usize;
    while base < elems {
        let tlen = (elems - base).min(CRT_TILE);
        acc0_buf.fill(0);
        acc1_buf.fill(0);
        acc2_buf.fill(0);
        acc3_buf.fill(0);
        acc4_buf.fill(0);
        acc5_buf.fill(0);
        frac_buf.fill(0);
        c0_buf.fill(0);
        c1_buf.fill(0);

        if tlen == CRT_TILE {
            for step in 0..k_info {
                let i = 2 + step;
                let m32 = info_tbl.moduli[step] as u32;
                let m_i32 = m32 as i32;
                let inv = plan.info_crt_inv[step] as u32;
                let magic = info_tbl.magic32[step] as u64;
                let l0 = plan.info_cofactors[i].limbs[0];
                let l1 = plan.info_cofactors[i].limbs[1];
                let l2 = plan.info_cofactors[i].limbs[2];
                let w0 = (l0 as u32) as u64;
                let w1 = l0 >> 32;
                let w2 = (l1 as u32) as u64;
                let w3 = l1 >> 32;
                let w4 = (l2 as u32) as u64;
                let w5 = l2 >> 32;
                let cm0 = plan.info_cofactor_mod_check[i][0] as u32;
                let cm1 = plan.info_cofactor_mod_check[i][1] as u32;
                let src = &info_ordered[step][base..base + CRT_TILE];

                for j in 0..CRT_TILE {
                    let v = src[j] as i32;
                    let r_u = if v < 0 { v + m_i32 } else { v } as u32;
                    let prod_inv = r_u * inv;
                    let q_a = ((prod_inv as u64 * magic) >> 32) as u32;
                    let a = prod_inv - q_a * m32;
                    let a64 = a as u64;
                    acc0_buf[j] += a64 * w0;
                    acc1_buf[j] += a64 * w1;
                    acc2_buf[j] += a64 * w2;
                    acc3_buf[j] += a64 * w3;
                    acc4_buf[j] += a64 * w4;
                    acc5_buf[j] += a64 * w5;
                    frac_buf[j] += a64 * magic;
                    c0_buf[j] += a * cm0;
                    c1_buf[j] += a * cm1;
                }
            }
        } else {
            for step in 0..k_info {
                let i = 2 + step;
                let m32 = info_tbl.moduli[step] as u32;
                let m_i32 = m32 as i32;
                let inv = plan.info_crt_inv[step] as u32;
                let magic = info_tbl.magic32[step] as u64;
                let l0 = plan.info_cofactors[i].limbs[0];
                let l1 = plan.info_cofactors[i].limbs[1];
                let l2 = plan.info_cofactors[i].limbs[2];
                let w0 = (l0 as u32) as u64;
                let w1 = l0 >> 32;
                let w2 = (l1 as u32) as u64;
                let w3 = l1 >> 32;
                let w4 = (l2 as u32) as u64;
                let w5 = l2 >> 32;
                let cm0 = plan.info_cofactor_mod_check[i][0] as u32;
                let cm1 = plan.info_cofactor_mod_check[i][1] as u32;
                let src = &info_ordered[step][base..base + tlen];

                for j in 0..tlen {
                    let v = src[j] as i32;
                    let r_u = if v < 0 { v + m_i32 } else { v } as u32;
                    let prod_inv = r_u * inv;
                    let q_a = ((prod_inv as u64 * magic) >> 32) as u32;
                    let a = prod_inv - q_a * m32;
                    let a64 = a as u64;
                    acc0_buf[j] += a64 * w0;
                    acc1_buf[j] += a64 * w1;
                    acc2_buf[j] += a64 * w2;
                    acc3_buf[j] += a64 * w3;
                    acc4_buf[j] += a64 * w4;
                    acc5_buf[j] += a64 * w5;
                    frac_buf[j] += a64 * magic;
                    c0_buf[j] += a * cm0;
                    c1_buf[j] += a * cm1;
                }
            }
        }

        let rc0 = &s_c0[base..base + tlen];
        let rc1 = &s_c1[base..base + tlen];
        for j in 0..tlen {
            let t0 = acc0_buf[j];
            let t1 = acc1_buf[j] + (t0 >> 32);
            let t2 = acc2_buf[j] + (t1 >> 32);
            let t3 = acc3_buf[j] + (t2 >> 32);
            let t4 = acc4_buf[j] + (t3 >> 32);
            let t5 = acc5_buf[j] + (t4 >> 32);
            let sum = U256 {
                limbs: [
                    ((t0 as u32) as u64) | (((t1 as u32) as u64) << 32),
                    ((t2 as u32) as u64) | (((t3 as u32) as u64) << 32),
                    ((t4 as u32) as u64) | (((t5 as u32) as u64) << 32),
                    t5 >> 32,
                ],
            };
            let q = frac_buf[j] >> 32;
            let qm = U256::ZERO.add_mul_u64_3limb(prod, q);
            let (x_neg, x_abs, q_true) = if sum >= qm {
                let x = sum.checked_sub(qm).unwrap_or(U256::ZERO);
                if x > half {
                    (true, prod.checked_sub(x).unwrap_or(U256::ZERO), q)
                } else {
                    (false, x, q)
                }
            } else {
                (true, qm.checked_sub(sum).unwrap_or(U256::ZERO), q - 1)
            };
            let qt = q_true as u32;
            let e0 = fast_rem_u32_precomp(c0_buf[j] + (mc0 << 5) - qt * pm0, mc0, magic_c0);
            let e1 = fast_rem_u32_precomp(c1_buf[j] + (mc1 << 5) - qt * pm1, mc1, magic_c1);
            let r0 = i8_rem_euclid_ge128(rc0[j], mc0 as u64) as u32;
            let r1 = i8_rem_euclid_ge128(rc1[j], mc1 as u64) as u32;
            if x_abs < half_ceil && e0 == r0 && e1 == r1 {
                emit(base + j, x_neg, x_abs)?;
            } else {
                let (fn_neg, fn_abs) = plan.handle_all_present_slow(
                    slices,
                    info_ordered,
                    base + j,
                    target_bits,
                    fault_shard_mask,
                    corrected_elements,
                )?;
                emit(base + j, fn_neg, fn_abs)?;
            }
        }
        base += tlen;
    }
    Ok(())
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
            let mut assigned_counts = [(0u64, 0usize); MAX_MODULI];
            let mut assigned_len = 0usize;

            // When local cannot take the tail info shard, assign the smallest info modulus
            // (`n_shards - 1`) first so it lands on the lowest-RTT fastest peer before bulk spread.
            let mut assign_order = [0usize; MAX_MODULI];
            if local_tail_count == 0 && bulk_end >= 2 {
                assign_order[0] = bulk_end - 1;
                for (pos, slot) in assign_order.iter_mut().enumerate().take(bulk_end).skip(1) {
                    *slot = pos - 1;
                }
            } else {
                for (pos, slot) in assign_order.iter_mut().enumerate().take(bulk_end) {
                    *slot = pos;
                }
            }

            // Assign bulk shards across eligible LAN peers while temporarily updating peer
            // VRAM/queue state so subsequent shards balance accurately.
            for &idx in assign_order.iter().take(bulk_end) {
                let chosen = self.pick_best_peer_for_shard(
                    sched,
                    shard_workload,
                    local_cost,
                    cfg.fault_spread,
                    &assigned_counts[..assigned_len],
                );
                if let Some(peer_id) = chosen {
                    targets[idx] = ExecutionTarget::RemotePeer(peer_id);
                    if let Some(entry) = assigned_counts[..assigned_len]
                        .iter_mut()
                        .find(|(id, _)| *id == peer_id)
                    {
                        entry.1 += 1;
                    } else {
                        assigned_counts[assigned_len] = (peer_id, 1);
                        assigned_len += 1;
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
            for &(peer_id, count) in &assigned_counts[..assigned_len] {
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
        let elems = out_values.len();
        self.reconstruct_matrix_core(sched, batch, shard_outputs, elems, |idx, is_neg, abs_val| {
            out_values[idx] = signed_u256_to_i128(is_neg, abs_val)?;
            Ok(())
        })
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

        let rsh = &row_shifts[..m];
        let csh = &col_shifts[..n];
        let mut row = 0usize;
        let mut col = 0usize;
        self.reconstruct_matrix_core(sched, batch, shard_outputs, elems, |idx, is_neg, abs_val| {
            let shift_sum = rsh[row].saturating_add(csh[col]);
            out_f64_bits[idx] = u256_to_f64_bits(is_neg, abs_val, shift_sum);
            col += 1;
            if col == n {
                col = 0;
                row += 1;
            }
            Ok(())
        })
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

        let rsh = &row_shifts[..m];
        let csh = &col_shifts[..n];
        let mut row = 0usize;
        let mut col = 0usize;
        self.reconstruct_matrix_core(sched, batch, shard_outputs, elems, |idx, is_neg, abs_val| {
            let shift_sum = rsh[row].saturating_add(csh[col]);
            out_f64[idx] = f64::from_bits(u256_to_f64_bits(is_neg, abs_val, shift_sum));
            col += 1;
            if col == n {
                col = 0;
                row += 1;
            }
            Ok(())
        })
    }

    /// Zero-allocation hoisted matrix reconstruction core: builds subset Garner tables
    /// once per matrix (instead of per element) and streams outputs directly into `emit`.
    fn reconstruct_matrix_core<F>(
        &mut self,
        sched: &mut X9OffloadScheduler,
        batch: &mut RrnsShardBatch,
        shard_outputs: &[Option<&[i8]>],
        elems: usize,
        mut emit: F,
    ) -> Result<RecoveryReport, RrnsError>
    where
        F: FnMut(usize, bool, U256) -> Result<(), RrnsError>,
    {
        let plan = batch.plan;
        let n_shards = plan.len();
        if batch.shards.len() != n_shards {
            return Err(RrnsError::MismatchedPlan);
        }
        if shard_outputs.len() < n_shards {
            return Err(RrnsError::BufferTooSmall {
                need: n_shards,
                have: shard_outputs.len(),
            });
        }

        if elems == 0 {
            return Err(RrnsError::InvalidDimension);
        }

        const EMPTY_SLICE: &[i8] = &[];
        let mut slices = [EMPTY_SLICE; MAX_MODULI];
        let mut present_mask = 0u32;
        let mut present_count = 0usize;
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
                    slices[s] = &slice[..elems];
                    present_mask |= 1u32 << s;
                    present_count += 1;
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

        let k_info = plan.k_info();
        if present_count == 0 {
            return Err(RrnsError::UncorrectableFault {
                surviving_shards: 0,
                required_shards: k_info,
            });
        }

        let target_bits = plan.info_signed_bits_val;
        let mut fault_shard_mask = 0u32;
        let mut corrected_elements = 0usize;
        let mut degraded: Option<DegradedPrecision> = None;

        if present_count < k_info {
            // Case 1 (Degraded): hoist SubsetGarnerTable + DegradedPrecision metadata ONCE.
            let table = SubsetGarnerTable::from_plan_mask(&plan, present_mask, None)?;
            let ordered = table.reorder_slices(&slices);
            let prod = table.total_prod;
            let achieved_bits = signed_bits_of_product(prod);
            degraded = Some(DegradedPrecision {
                achieved_bits,
                target_bits,
                achieved_operand_bits: operand_bits_of_product(prod, plan.k_max).unwrap_or(0),
                surviving_shards: present_count,
                required_shards: k_info,
                dropped_shards: n_shards - present_count,
                surviving_mask: present_mask,
                achieved_product: prod,
            });
            if table.count <= 8 {
                for elem_idx in 0..elems {
                    let (is_neg, mag) = table.eval_u64_ordered(&ordered, elem_idx);
                    emit(elem_idx, is_neg, U256::from_u64(mag))?;
                }
            } else if table.count <= 16 {
                for elem_idx in 0..elems {
                    let (is_neg, mag) = table.eval_u128_ordered(&ordered, elem_idx);
                    emit(elem_idx, is_neg, U256::from_u128(mag))?;
                }
            } else {
                for elem_idx in 0..elems {
                    let (is_neg, abs_val) = table.eval_u256_ordered(&ordered, elem_idx);
                    emit(elem_idx, is_neg, abs_val)?;
                }
            }
        } else if present_count == n_shards {
            // Case 2 (All shards present): 64-element L1-tiled Kawamura-RNS parallel CRT!
            let r = plan.redundant_count;
            let info_tbl = &plan.info_garner_table;
            let info_ordered = info_tbl.reorder_slices(&slices);
            let mut chk_m = [0u32; MAX_CHECK_MODULI];
            let mut chk_magic32 = [0u64; MAX_CHECK_MODULI];
            let mut chk_prod_mod = [0u32; MAX_CHECK_MODULI];
            let mut chk_all_ge128 = true;
            for c in 0..r {
                let m = plan.moduli[c];
                if m < 128 {
                    chk_all_ge128 = false;
                }
                chk_m[c] = m as u32;
                chk_magic32[c] = MOD_U8_TABLE[m as usize].magic32 as u64;
                chk_prod_mod[c] = plan.info_product_mod_check[c] as u32;
            }

            let fast_r2_ge128 = r == 2 && info_tbl.all_ge_128 && chk_all_ge128;

            match plan.info_crt_tier {
                CrtTier::U64 if fast_r2_ge128 => {
                    reconstruct_all_present_u64_r2(
                        &plan,
                        &slices,
                        &info_ordered,
                        elems,
                        target_bits,
                        &mut fault_shard_mask,
                        &mut corrected_elements,
                        emit,
                    )?;
                }
                CrtTier::U128 if fast_r2_ge128 => {
                    reconstruct_all_present_u128_r2(
                        &plan,
                        &slices,
                        &info_ordered,
                        elems,
                        target_bits,
                        &mut fault_shard_mask,
                        &mut corrected_elements,
                        emit,
                    )?;
                }
                CrtTier::U256 if fast_r2_ge128 && plan.info_product.limbs[3] == 0 => {
                    reconstruct_all_present_u256_r2(
                        &plan,
                        &slices,
                        &info_ordered,
                        elems,
                        target_bits,
                        &mut fault_shard_mask,
                        &mut corrected_elements,
                        emit,
                    )?;
                }
                _ => {
                    // General path (`r > 2` or small moduli `< 128`): parallel CRT + loop over r checks.
                    let prod = plan.info_product;
                    let half = prod.shr(1);
                    let half_ceil = plan.info_half_ceil;
                    for elem_idx in 0..elems {
                        let mut a_vals = [0u32; MAX_MODULI];
                        let mut frac = 0u64;
                        for step in 0..k_info {
                            let m_u8 = info_tbl.moduli[step];
                            let r_u = if info_tbl.all_ge_128 {
                                i8_rem_euclid_ge128(info_ordered[step][elem_idx], m_u8 as u64) as u32
                            } else {
                                i8_rem_euclid_u8(info_ordered[step][elem_idx], m_u8) as u32
                            };
                            let magic = info_tbl.magic32[step] as u64;
                            let a = fast_rem_u32_precomp(
                                r_u * (plan.info_crt_inv[step] as u32),
                                m_u8 as u32,
                                magic,
                            );
                            a_vals[step] = a;
                            frac += (a as u64) * magic;
                        }
                        let q = frac >> 32;
                        let (x_neg, x_abs, q_true) = match plan.info_crt_tier {
                            CrtTier::U64 => {
                                let mut sum = 0u64;
                                for step in 0..k_info {
                                    sum = sum.wrapping_add(
                                        (a_vals[step] as u64)
                                            .wrapping_mul(plan.info_cofactors[r + step].limbs[0]),
                                    );
                                }
                                let p64 = prod.limbs[0];
                                let diff = sum.wrapping_sub(q.wrapping_mul(p64));
                                if diff >= p64 {
                                    (true, U256::from_u64(diff.wrapping_neg()), q - 1)
                                } else if diff > (p64 >> 1) {
                                    (true, U256::from_u64(p64 - diff), q)
                                } else {
                                    (false, U256::from_u64(diff), q)
                                }
                            }
                            CrtTier::U128 => {
                                let mut sum = 0u128;
                                for step in 0..k_info {
                                    let u = plan.info_cofactors[r + step];
                                    let u128 = (u.limbs[0] as u128) | ((u.limbs[1] as u128) << 64);
                                    sum = sum.wrapping_add((a_vals[step] as u128).wrapping_mul(u128));
                                }
                                let p128 = (prod.limbs[0] as u128) | ((prod.limbs[1] as u128) << 64);
                                let diff = sum.wrapping_sub((q as u128).wrapping_mul(p128));
                                if diff >= p128 {
                                    (true, U256::from_u128(diff.wrapping_neg()), q - 1)
                                } else if diff > (p128 >> 1) {
                                    (true, U256::from_u128(p128 - diff), q)
                                } else {
                                    (false, U256::from_u128(diff), q)
                                }
                            }
                            CrtTier::U256 => {
                                let mut s0 = 0u128;
                                let mut s1 = 0u128;
                                let mut s2 = 0u128;
                                for step in 0..k_info {
                                    let u = plan.info_cofactors[r + step];
                                    let a128 = a_vals[step] as u128;
                                    s0 += a128 * (u.limbs[0] as u128);
                                    s1 += a128 * (u.limbs[1] as u128);
                                    s2 += a128 * (u.limbs[2] as u128);
                                }
                                let t1 = s1 + (s0 >> 64);
                                let t2 = s2 + (t1 >> 64);
                                let sum = U256 {
                                    limbs: [s0 as u64, t1 as u64, t2 as u64, (t2 >> 64) as u64],
                                };
                                let qm = U256::ZERO.add_mul_u64_3limb(prod, q);
                                if sum >= qm {
                                    let x = sum.checked_sub(qm).unwrap_or(U256::ZERO);
                                    if x > half {
                                        (true, prod.checked_sub(x).unwrap_or(U256::ZERO), q)
                                    } else {
                                        (false, x, q)
                                    }
                                } else {
                                    (true, qm.checked_sub(sum).unwrap_or(U256::ZERO), q - 1)
                                }
                            }
                        };
                        let mut all_ok = x_abs < half_ceil;
                        if all_ok {
                            let qt = q_true as u32;
                            for c in 0..r {
                                let mut cs = 0u32;
                                for step in 0..k_info {
                                    cs += a_vals[step]
                                        * (plan.info_cofactor_mod_check[r + step][c] as u32);
                                }
                                let mc = chk_m[c];
                                let ec = fast_rem_u32_precomp(
                                    cs + (mc << 5) - qt * chk_prod_mod[c],
                                    mc,
                                    chk_magic32[c],
                                );
                                let rc = if chk_all_ge128 {
                                    i8_rem_euclid_ge128(slices[c][elem_idx], mc as u64) as u32
                                } else {
                                    i8_rem_euclid_u8(slices[c][elem_idx], mc as u8) as u32
                                };
                                if ec != rc {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if all_ok {
                            emit(elem_idx, x_neg, x_abs)?;
                        } else {
                            let (fn_neg, fn_abs) = plan.handle_all_present_slow(
                                &slices,
                                &info_ordered,
                                elem_idx,
                                target_bits,
                                &mut fault_shard_mask,
                                &mut corrected_elements,
                            )?;
                            emit(elem_idx, fn_neg, fn_abs)?;
                        }
                    }
                }
            }
        } else {
            // Case 3 (`1..=r` erasures): hoist subset Garner table(s) ONCE for the whole matrix.
            let all_info_mask = ((1u32 << k_info) - 1) << plan.redundant_count;
            let all_info_present = (present_mask & all_info_mask) == all_info_mask;

            if present_count == k_info {
                let table = if all_info_present {
                    plan.info_garner_table
                } else {
                    SubsetGarnerTable::from_plan_mask(&plan, present_mask, None)?
                };
                let ordered = table.reorder_slices(&slices);
                if table.count <= 8 {
                    for elem_idx in 0..elems {
                        let (is_neg, mag) = table.eval_u64_ordered(&ordered, elem_idx);
                        emit(elem_idx, is_neg, U256::from_u64(mag))?;
                    }
                } else if table.count <= 16 {
                    for elem_idx in 0..elems {
                        let (is_neg, mag) = table.eval_u128_ordered(&ordered, elem_idx);
                        emit(elem_idx, is_neg, U256::from_u128(mag))?;
                    }
                } else {
                    for elem_idx in 0..elems {
                        let (is_neg, abs_val) = table.eval_u256_ordered(&ordered, elem_idx);
                        emit(elem_idx, is_neg, abs_val)?;
                    }
                }
            } else if all_info_present {
                // Only check shards erased: O(k_info) info Garner + surviving check syndromes.
                let info_tbl = &plan.info_garner_table;
                let info_ordered = info_tbl.reorder_slices(&slices);
                for elem_idx in 0..elems {
                    let (x_info_neg, x_info_abs) = if k_info <= 8 {
                        let (n, m) = info_tbl.eval_u64_ordered(&info_ordered, elem_idx);
                        (n, U256::from_u64(m))
                    } else if k_info <= 16 {
                        let (n, m) = info_tbl.eval_u128_ordered(&info_ordered, elem_idx);
                        (n, U256::from_u128(m))
                    } else {
                        info_tbl.eval_u256_ordered(&info_ordered, elem_idx)
                    };
                    let rec = plan.finalize_check_erasures_all_info(
                        present_mask,
                        present_count,
                        erased_shards,
                        x_info_neg,
                        x_info_abs,
                        |c| slices[c][elem_idx],
                        target_bits,
                    )?;
                    if let RecoveryStatus::RecoveredErasuresAndFault { modulus_idx, .. } =
                        rec.status
                    {
                        fault_shard_mask |= 1u32 << modulus_idx;
                        corrected_elements += 1;
                    }
                    emit(elem_idx, rec.is_neg, rec.abs_val)?;
                }
            } else {
                // Info shard(s) erased with >= 1 parity shard remaining.
                let table = SubsetGarnerTable::from_plan_mask(&plan, present_mask, None)?;
                let ordered = table.reorder_slices(&slices);
                // Lazily allocate skip tables only if a silent fault actually occurs (avoids ~30 KiB stack frame).
                let mut skip_tables: Option<Vec<SubsetGarnerTable>> = None;
                let mut skip_ordered: [[&[i8]; MAX_MODULI]; MAX_MODULI] =
                    [[EMPTY_SLICE; MAX_MODULI]; MAX_MODULI];

                for elem_idx in 0..elems {
                    let (x_neg, x_abs) = if table.count <= 8 {
                        let (n, m) = table.eval_u64_ordered(&ordered, elem_idx);
                        (n, U256::from_u64(m))
                    } else if table.count <= 16 {
                        let (n, m) = table.eval_u128_ordered(&ordered, elem_idx);
                        (n, U256::from_u128(m))
                    } else {
                        table.eval_u256_ordered(&ordered, elem_idx)
                    };
                    if x_abs < plan.info_half_ceil {
                        emit(elem_idx, x_neg, x_abs)?;
                        continue;
                    }
                    if present_count < k_info + 2 {
                        return Err(RrnsError::UncorrectableFault {
                            surviving_shards: present_count,
                            required_shards: k_info,
                        });
                    }
                    let st_vec = match skip_tables {
                        Some(ref v) => v,
                        None => {
                            let mut v = Vec::with_capacity(n_shards);
                            for idx in 0..n_shards {
                                if ((present_mask >> idx) & 1) != 0 {
                                    let st = SubsetGarnerTable::from_plan_mask(
                                        &plan,
                                        present_mask,
                                        Some(idx),
                                    )?;
                                    skip_ordered[idx] = st.reorder_slices(&slices);
                                    v.push(st);
                                } else {
                                    v.push(SubsetGarnerTable::EMPTY);
                                }
                            }
                            skip_tables = Some(v);
                            skip_tables.as_ref().ok_or(RrnsError::InvalidShardState)?
                        }
                    };
                    let mut found: Option<(bool, U256, usize)> = None;
                    for idx in 0..n_shards {
                        if ((present_mask >> idx) & 1) == 0 {
                            continue;
                        }
                        let st = &st_vec[idx];
                        let (c_neg, c_abs) = if st.count <= 8 {
                            let (n, m) = st.eval_u64_ordered(&skip_ordered[idx], elem_idx);
                            (n, U256::from_u64(m))
                        } else if st.count <= 16 {
                            let (n, m) = st.eval_u128_ordered(&skip_ordered[idx], elem_idx);
                            (n, U256::from_u128(m))
                        } else {
                            st.eval_u256_ordered(&skip_ordered[idx], elem_idx)
                        };
                        if c_abs < plan.info_half_ceil {
                            if found.is_some() {
                                return Err(RrnsError::UncorrectableFault {
                                    surviving_shards: present_count,
                                    required_shards: k_info,
                                });
                            }
                            found = Some((c_neg, c_abs, idx));
                        }
                    }
                    let Some((c_neg, c_abs, bad_idx)) = found else {
                        return Err(RrnsError::UncorrectableFault {
                            surviving_shards: present_count,
                            required_shards: k_info,
                        });
                    };
                    fault_shard_mask |= 1u32 << bad_idx;
                    corrected_elements += 1;
                    emit(elem_idx, c_neg, c_abs)?;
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

/// Extended-GCD modular inverse `a^{-1} mod m` using pure 32-bit/64-bit integer
/// arithmetic (zero `i128` software divisions, overflow-safe up to `m == u64::MAX`).
fn mod_inverse_u64(a: u64, m: u64) -> Result<u64, RrnsError> {
    if m <= 1 {
        return Err(RrnsError::ModuliNotPairwiseCoprime);
    }
    if m <= (i32::MAX as u64) {
        let m32 = m as i32;
        let mut t: i32 = 0;
        let mut new_t: i32 = 1;
        let mut r: i32 = m32;
        let mut new_r: i32 = if a < m { a as i32 } else { (a % m) as i32 };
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
            t += m32;
        }
        return Ok(t as u64);
    }

    // Unsigned alternating-sign Extended GCD: `|t_k| <= m <= u64::MAX` at every step.
    let mut t: u64 = 0;
    let mut new_t: u64 = 1;
    let mut r: u64 = m;
    let mut new_r: u64 = if a < m { a } else { a % m };
    let mut odd_iter = false;
    while new_r != 0 {
        let q = r / new_r;
        let next_r = r - q * new_r;
        let next_t = t.wrapping_add(q.wrapping_mul(new_t));
        r = new_r;
        new_r = next_r;
        t = new_t;
        new_t = next_t;
        odd_iter = !odd_iter;
    }
    if r != 1 {
        return Err(RrnsError::ModuliNotPairwiseCoprime);
    }
    // Invariant: after `iter` iterations, `r ≡ (-1)^(iter + 1) * t * a (mod m)`.
    // So when `odd_iter` is true (odd `iter`), sign is `+1` (`t`); else `-1` (`m - t`).
    Ok(if odd_iter { t } else { m - t })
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

    // -----------------------------------------------------------------------
    // Bit-Exact Scalar Reference Verification Suite (MV18-W2-4)
    // -----------------------------------------------------------------------

    fn ref_lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn ref_scalar_center_mod_i8(val: i32, modulus: u8) -> i8 {
        let m = modulus as i32;
        let mut r = val.rem_euclid(m);
        if r > m / 2 {
            r -= m;
        }
        r as i8
    }

    fn ref_scalar_center_mod_i128(val: i128, modulus: u8) -> i8 {
        let m = modulus as i128;
        let mut r = val.rem_euclid(m);
        if r > m / 2 {
            r -= m;
        }
        r as i8
    }

    fn ref_scalar_mod_inverse_u64(a: u64, m: u64) -> Result<u64, RrnsError> {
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

    fn ref_scalar_int8_mod_gemm_shard(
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
                c_out[i * n + j] = ref_scalar_center_mod_i8(acc, modulus);
            }
        }
        Ok(())
    }

    fn ref_scalar_garner_subset(
        plan: &RrnsOffloadPlan,
        dense_vals: &[i8; MAX_MODULI],
        mask: u32,
        skip_idx: Option<usize>,
    ) -> Result<(bool, U256, U256), RrnsError> {
        let mut x = U256::ZERO;
        let mut prod = U256::ONE;
        let mut first = true;
        for (i, &val_i8) in dense_vals.iter().enumerate().take(plan.len()) {
            if ((mask >> i) & 1) == 0 || Some(i) == skip_idx {
                continue;
            }
            let m = plan.moduli()[i] as u64;
            let r = (val_i8 as i32).rem_euclid(m as i32) as u64;
            if first {
                x = U256::from_u64(r);
                prod = U256::from_u64(m);
                first = false;
            } else {
                let x_mod = x.div_rem_u64(m).1;
                let prod_mod = prod.div_rem_u64(m).1;
                let inv = ref_scalar_mod_inverse_u64(prod_mod, m)?;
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
                required_shards: plan.k_info(),
            });
        }
        center_u256_in_prod(x, prod)
    }

    fn ref_scalar_reconstruct_u256(
        plan: &RrnsOffloadPlan,
        residues: &[Option<i8>],
    ) -> Result<ElementRecoveryU256, RrnsError> {
        if residues.len() < plan.len() {
            return Err(RrnsError::BufferTooSmall {
                need: plan.len(),
                have: residues.len(),
            });
        }
        let mut present_mask = 0u32;
        let mut present_count = 0usize;
        let mut dense_vals = [0i8; MAX_MODULI];
        for (i, slot) in residues.iter().enumerate().take(plan.len()) {
            if let Some(v) = *slot {
                present_mask |= 1u32 << i;
                present_count += 1;
                dense_vals[i] = v;
            }
        }
        let k_info = plan.k_info();
        if present_count == 0 {
            return Err(RrnsError::UncorrectableFault {
                surviving_shards: 0,
                required_shards: k_info,
            });
        }
        if present_count < k_info {
            let (is_neg, abs_val, prod) =
                ref_scalar_garner_subset(plan, &dense_vals, present_mask, None)?;
            let achieved_bits = signed_bits_of_product(prod);
            let degraded = DegradedPrecision {
                achieved_bits,
                target_bits: signed_bits_of_product(plan.info_product()),
                achieved_operand_bits: operand_bits_of_product(prod, plan.k_max()).unwrap_or(0),
                surviving_shards: present_count,
                required_shards: k_info,
                dropped_shards: plan.len() - present_count,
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
        let target_bits = signed_bits_of_product(plan.info_product());
        let (x_neg, x_abs, _) = ref_scalar_garner_subset(plan, &dense_vals, present_mask, None)?;
        if present_count == plan.len() {
            if fits_strict_half_range(x_abs, plan.info_product()) {
                return Ok(ElementRecoveryU256 {
                    is_neg: x_neg,
                    abs_val: x_abs,
                    status: RecoveryStatus::Clean,
                    achieved_bits: target_bits,
                });
            }
            let mut found: Option<(bool, U256, usize)> = None;
            for idx in 0..plan.len() {
                let (c_neg, c_abs, _) =
                    ref_scalar_garner_subset(plan, &dense_vals, present_mask, Some(idx))?;
                if fits_strict_half_range(c_abs, plan.info_product()) {
                    if found.is_some() {
                        return Err(RrnsError::UncorrectableFault {
                            surviving_shards: plan.len(),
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
                    status: RecoveryStatus::CorrectedSingleFault {
                        modulus_idx: bad_idx,
                        modulus: plan.moduli()[bad_idx],
                    },
                    achieved_bits: target_bits,
                });
            }
            return Err(RrnsError::UncorrectableFault {
                surviving_shards: plan.len(),
                required_shards: k_info,
            });
        }
        let erasures = plan.len() - present_count;
        if present_count == k_info {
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
        if fits_strict_half_range(x_abs, plan.info_product()) {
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
        if present_count >= k_info + 2 {
            let mut found: Option<(bool, U256, usize)> = None;
            for idx in 0..plan.len() {
                if ((present_mask >> idx) & 1) == 0 {
                    continue;
                }
                let (c_neg, c_abs, _) =
                    ref_scalar_garner_subset(plan, &dense_vals, present_mask, Some(idx))?;
                if fits_strict_half_range(c_abs, plan.info_product()) {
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
                        modulus: plan.moduli()[bad_idx],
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

    #[test]
    fn bit_exact_barrett_center_mod_and_u256_rem_all_moduli() {
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for m in 1u8..=255 {
            // Edge i32 values around i32::MIN, 0, i32::MAX, and exact half-modulus boundaries.
            let mut probes_i32 = vec![
                i32::MIN,
                i32::MIN + 1,
                i32::MIN + 2,
                i32::MAX - 2,
                i32::MAX - 1,
                i32::MAX,
                0,
                1,
                -1,
            ];
            for delta in -260i32..=260 {
                probes_i32.push(delta);
                if let Some(v) = i32::MIN.checked_add(delta) {
                    probes_i32.push(v);
                }
                if let Some(v) = i32::MAX.checked_add(delta) {
                    probes_i32.push(v);
                }
            }
            for _ in 0..256 {
                probes_i32.push(ref_lcg(&mut rng) as i32);
            }
            for &v in &probes_i32 {
                assert_eq!(
                    center_mod_i8(v, m),
                    ref_scalar_center_mod_i8(v, m),
                    "center_mod_i8 mismatch for val={} m={}",
                    v,
                    m
                );
            }

            // Edge & randomized i128 values for center_mod_i128.
            let mut probes_i128 = vec![
                i128::MIN,
                i128::MIN + 1,
                i128::MAX - 1,
                i128::MAX,
                0,
                1,
                -1,
                1i128 << 64,
                -(1i128 << 64),
                1i128 << 96,
                -(1i128 << 96),
                (1i128 << 126) - 1,
                -((1i128 << 126) - 1),
            ];
            for delta in -130i128..=130 {
                probes_i128.push(delta);
            }
            for _ in 0..128 {
                let lo = ref_lcg(&mut rng) as u128;
                let hi = ref_lcg(&mut rng) as u128;
                probes_i128.push(((hi << 64) | lo) as i128);
            }
            for &v in &probes_i128 {
                assert_eq!(
                    center_mod_i128(v, m),
                    ref_scalar_center_mod_i128(v, m),
                    "center_mod_i128 mismatch for val={} m={}",
                    v,
                    m
                );
            }

            if m >= 2 {
                // Verify U256::rem_u8, rem_u8_3limb, fast_rem_u64_u8, fast_rem_u128_u8, i8_rem_euclid_u8.
                for val_i8 in i8::MIN..=i8::MAX {
                    assert_eq!(
                        i8_rem_euclid_u8(val_i8, m),
                        (val_i8 as i32).rem_euclid(m as i32) as u64
                    );
                    if m >= 128 {
                        assert_eq!(
                            i8_rem_euclid_ge128(val_i8, m as u64),
                            (val_i8 as i32).rem_euclid(m as i32) as u64
                        );
                    }
                }
                for _ in 0..32 {
                    let l0 = ref_lcg(&mut rng);
                    let l1 = ref_lcg(&mut rng);
                    let l2 = ref_lcg(&mut rng);
                    let l3 = ref_lcg(&mut rng);
                    let u_full = U256 {
                        limbs: [l0, l1, l2, l3],
                    };
                    assert_eq!(u_full.rem_u8(m), u_full.div_rem_u64(m as u64).1);
                    let u_3 = U256 {
                        limbs: [l0, l1, l2, 0],
                    };
                    assert_eq!(u_3.rem_u8_3limb(m), u_3.div_rem_u64(m as u64).1);
                    assert_eq!(fast_rem_u64_u8(l0, m), l0 % (m as u64));
                    let v128 = (l0 as u128) | ((l1 as u128) << 64);
                    assert_eq!(fast_rem_u128_u8(v128, m), (v128 % (m as u128)) as u64);
                }
                let u_max = U256 {
                    limbs: [u64::MAX; 4],
                };
                assert_eq!(u_max.rem_u8(m), u_max.div_rem_u64(m as u64).1);
                assert_eq!(fast_rem_u64_u8(u64::MAX, m), u64::MAX % (m as u64));
                assert_eq!(fast_rem_u128_u8(u128::MAX, m), (u128::MAX % (m as u128)) as u64);
            }
        }
    }

    #[test]
    fn bit_exact_mod_inverse_u64_edge_cases_and_large_moduli() {
        assert_eq!(mod_inverse_u64(1, 0), Err(RrnsError::ModuliNotPairwiseCoprime));
        assert_eq!(mod_inverse_u64(1, 1), Err(RrnsError::ModuliNotPairwiseCoprime));
        assert_eq!(mod_inverse_u64(0, 7), Err(RrnsError::ModuliNotPairwiseCoprime));
        assert_eq!(mod_inverse_u64(7, 7), Err(RrnsError::ModuliNotPairwiseCoprime));
        assert_eq!(mod_inverse_u64(6, 9), Err(RrnsError::ModuliNotPairwiseCoprime));

        for m in 2u64..=64 {
            for a in 0u64..=130 {
                let got = mod_inverse_u64(a, m);
                let expected = ref_scalar_mod_inverse_u64(a, m);
                assert_eq!(got, expected, "a={} m={}", a, m);
                if let Ok(inv) = got {
                    assert_eq!(((a as u128) * (inv as u128)) % (m as u128), 1);
                }
            }
        }

        // Test crossing i32::MAX, u32::MAX, i64::MAX, and u64::MAX boundaries.
        let large_moduli = [
            (i32::MAX as u64) - 1,
            i32::MAX as u64,
            (i32::MAX as u64) + 1,
            (i32::MAX as u64) + 2,
            u32::MAX as u64,
            (u32::MAX as u64) + 15,
            1_000_000_007,
            (i64::MAX as u64) - 24,
            i64::MAX as u64,
            (i64::MAX as u64) + 1,
            u64::MAX - 58, // largest 64-bit prime
            u64::MAX - 1,
            u64::MAX,
        ];
        let mut rng = 0xCAFE_BABE_1111_2222u64;
        for &m in &large_moduli {
            let test_as = [0u64, 1, 2, 3, m - 2, m - 1, m, u64::MAX];
            for &a in &test_as {
                let got = mod_inverse_u64(a, m);
                let expected = ref_scalar_mod_inverse_u64(a, m);
                assert_eq!(got, expected, "large a={} m={}", a, m);
            }
            for _ in 0..64 {
                let a = ref_lcg(&mut rng);
                let got = mod_inverse_u64(a, m);
                let expected = ref_scalar_mod_inverse_u64(a, m);
                assert_eq!(got, expected, "rand a={} m={}", a, m);
                if let Ok(inv) = got {
                    assert_eq!(((a as u128) * (inv as u128)) % (m as u128), 1);
                }
            }
        }
    }

    #[test]
    fn bit_exact_int8_mod_gemm_shard_shapes_moduli_and_edge_cases() {
        // Invalid moduli
        for bad_m in [0u8, 1u8] {
            assert_eq!(
                int8_mod_gemm_shard(bad_m, 2, 2, 2, &[0; 4], &[0; 4], &mut [0; 4]),
                Err(RrnsError::ModulusExceedsI32Bound)
            );
        }

        // Zero dimensions: m=0, n=0, k=0, 0x0x0
        assert_eq!(int8_mod_gemm_shard(251, 0, 5, 7, &[], &[1; 35], &mut []), Ok(()));
        assert_eq!(int8_mod_gemm_shard(251, 5, 0, 7, &[1; 35], &[], &mut []), Ok(()));
        assert_eq!(int8_mod_gemm_shard(251, 0, 0, 0, &[], &[], &mut []), Ok(()));
        let mut c_zero_k = [99i8; 35];
        assert_eq!(int8_mod_gemm_shard(251, 5, 7, 0, &[], &[], &mut c_zero_k), Ok(()));
        assert_eq!(c_zero_k, [0i8; 35]);

        // Buffer size validation parity
        assert_eq!(
            int8_mod_gemm_shard(251, 4, 4, 4, &[0; 15], &[0; 16], &mut [0; 16]),
            Err(RrnsError::BufferTooSmall { need: 16, have: 15 })
        );
        assert_eq!(
            int8_mod_gemm_shard(251, 4, 4, 4, &[0; 16], &[0; 15], &mut [0; 16]),
            Err(RrnsError::BufferTooSmall { need: 16, have: 15 })
        );
        assert_eq!(
            int8_mod_gemm_shard(251, 4, 4, 4, &[0; 16], &[0; 16], &mut [0; 15]),
            Err(RrnsError::BufferTooSmall { need: 16, have: 15 })
        );

        let shapes: &[(usize, usize, usize)] = &[
            (1, 1, 1),
            (1, 17, 33),
            (2, 19, 15),
            (3, 33, 65),
            (4, 4, 16),
            (4, 15, 17),
            (5, 16, 31),
            (6, 17, 32),
            (7, 18, 33),
            (9, 5, 260),
            (15, 31, 63),
            (16, 16, 16),
            (17, 19, 23),
            (31, 33, 129),
            (64, 64, 64),
            (65, 17, 257),
            (67, 35, 260),
            (73, 117, 95),
        ];
        let moduli: &[u8] = &[2, 3, 4, 5, 7, 16, 17, 63, 64, 127, 128, 129, 179, 241, 251, 253, 254, 255];

        let mut rng = 0xFEED_FACE_DEAD_BEEFu64;
        for (si, &(m, n, k)) in shapes.iter().enumerate() {
            let modulus = moduli[si % moduli.len()];
            let half = (modulus / 2) as i32;
            // Alternate valid centered residues and arbitrary full-range i8 (including -128, 127).
            let full_i8 = si % 3 == 0;
            let a: Vec<i8> = (0..m * k)
                .map(|idx| {
                    if full_i8 {
                        if idx % 17 == 0 {
                            i8::MIN
                        } else if idx % 19 == 0 {
                            i8::MAX
                        } else {
                            (ref_lcg(&mut rng) >> 56) as i8
                        }
                    } else {
                        (((ref_lcg(&mut rng) >> 32) % (modulus as u64)) as i32 - half) as i8
                    }
                })
                .collect();
            let b: Vec<i8> = (0..k * n)
                .map(|idx| {
                    if full_i8 {
                        if idx % 13 == 0 {
                            i8::MIN
                        } else if idx % 23 == 0 {
                            i8::MAX
                        } else {
                            (ref_lcg(&mut rng) >> 56) as i8
                        }
                    } else {
                        (((ref_lcg(&mut rng) >> 32) % (modulus as u64)) as i32 - half) as i8
                    }
                })
                .collect();

            let mut c_got = vec![0i8; m * n];
            let mut c_ref = vec![0i8; m * n];
            int8_mod_gemm_shard(modulus, m, n, k, &a, &b, &mut c_got).unwrap();
            ref_scalar_int8_mod_gemm_shard(modulus, m, n, k, &a, &b, &mut c_ref).unwrap();
            assert_eq!(
                c_got, c_ref,
                "GEMM mismatch on shape {}x{}x{} mod {} full_i8={}",
                m, n, k, modulus, full_i8
            );
        }

        // Large k > SAFE_ANY_I8_K (131_071): valid residues succeed bit-exact; adversarial -128 errors.
        let k_big = 131_072usize;
        let a_valid = vec![127i8; 2 * k_big];
        let b_valid = vec![-127i8; k_big * 2];
        let mut c_got = [0i8; 4];
        let mut c_ref = [0i8; 4];
        int8_mod_gemm_shard(255, 2, 2, k_big, &a_valid, &b_valid, &mut c_got).unwrap();
        ref_scalar_int8_mod_gemm_shard(255, 2, 2, k_big, &a_valid, &b_valid, &mut c_ref).unwrap();
        assert_eq!(c_got, c_ref);

        let a_adv = vec![-128i8; k_big];
        let b_adv = vec![-128i8; k_big];
        let mut c_adv = [0i8; 1];
        assert_eq!(
            int8_mod_gemm_shard(255, 1, 1, k_big, &a_adv, &b_adv, &mut c_adv),
            Err(RrnsError::ModulusExceedsI32Bound)
        );
    }

    #[test]
    fn bit_exact_reconstruction_all_tiers_erasures_faults_and_even_modulus() {
        // Test across ALL width tiers & special plans:
        // 1. Small moduli < 128 (`!all_ge_128`, k_info = 4, r = 2)
        // 2. Even M_info (`248` in info moduli -> tests exact ±M_info/2 boundary!)
        // 3. FP32 plan (`k_info = 8, r = 2`)
        // 4. FP64 plan (`k_info = 16, r = 2`)
        // 5. 20-modulus plan (`k_info = 18, r = 2`, > 128-bit 3-limb U256 path!)
        // 6. r = 3 plan (`k_info = 8, r = 3`) & r = 4 plan (`k_info = 6, r = 4`)
        let plan_small = RrnsOffloadPlan::from_moduli(&[113, 109, 107, 103, 101, 97], 64, 2).unwrap();
        let plan_even_info =
            RrnsOffloadPlan::from_moduli(&[255, 253, 251, 248, 247, 241], 64, 2).unwrap();
        let plan_fp32 = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 1024, 2).unwrap();
        let plan_fp64 = RrnsOffloadPlan::for_mantissa(FP64_MANTISSA_BITS, 4096, 2).unwrap();
        let plan_20 = RrnsOffloadPlan::from_moduli(&OPT_255_R2[17], 64, 2).unwrap();
        let plan_r3 = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 64, 3).unwrap();
        let plan_r4 = RrnsOffloadPlan::plan(PrecisionTarget::DynamicRangeBits(40), 64, 4).unwrap();

        let plans = [
            &plan_small,
            &plan_even_info,
            &plan_fp32,
            &plan_fp64,
            &plan_20,
            &plan_r3,
            &plan_r4,
        ];

        // Even M_info exact boundary test: x = M_info / 2 MUST fail strict half-range;
        // x = ±(M_info / 2 - 1) MUST succeed clean and under check erasure!
        {
            let half_even = plan_even_info.info_product().shr(1);
            let n = plan_even_info.len();
            let mut opts_boundary = [None; MAX_MODULI];
            for s in 0..n {
                let m = plan_even_info.moduli()[s];
                let r = half_even.rem_u8(m) as i32;
                opts_boundary[s] = Some(center_mod_i8(r, m));
            }
            assert_eq!(
                plan_even_info.reconstruct_u256_with_recovery(&opts_boundary[..n]),
                ref_scalar_reconstruct_u256(&plan_even_info, &opts_boundary[..n])
            );
            assert!(matches!(
                plan_even_info.reconstruct_u256_with_recovery(&opts_boundary[..n]),
                Err(RrnsError::UncorrectableFault { .. })
            ));
            // Also with check shard 0 erased
            let mut opts_b_erased = opts_boundary;
            opts_b_erased[0] = None;
            assert_eq!(
                plan_even_info.reconstruct_u256_with_recovery(&opts_b_erased[..n]),
                ref_scalar_reconstruct_u256(&plan_even_info, &opts_b_erased[..n])
            );

            // Now test ±(M_info / 2 - 1)
            let max_ok = half_even.checked_sub(U256::ONE).unwrap();
            for &is_neg in &[false, true] {
                let mut opts_ok = [None; MAX_MODULI];
                for s in 0..n {
                    let m = plan_even_info.moduli()[s];
                    let rem = max_ok.rem_u8(m) as i32;
                    let signed_rem = if is_neg { -rem } else { rem };
                    opts_ok[s] = Some(center_mod_i8(signed_rem, m));
                }
                let got = plan_even_info.reconstruct_u256_with_recovery(&opts_ok[..n]);
                let expected = ref_scalar_reconstruct_u256(&plan_even_info, &opts_ok[..n]);
                assert_eq!(got, expected);
                let ok_rec = got.unwrap();
                assert_eq!(ok_rec.is_neg, is_neg);
                assert_eq!(ok_rec.abs_val, max_ok);
            }
        }

        let mut rng = 0xA1B2_C3D4_E5F6_0718u64;
        for plan in plans {
            let n = plan.len();
            let r = plan.redundant_count();
            let k_info = plan.k_info();
            let max_bits = plan.info_signed_bits().min(140);

            // Generate 16 values in (-M_info/2, M_info/2) including > 128-bit U256 for plan_20!
            let mut vals_u256: Vec<(bool, U256)> = Vec::new();
            vals_u256.push((false, U256::ZERO));
            vals_u256.push((true, U256::ONE));
            vals_u256.push((false, U256::ONE));
            for _ in 0..13 {
                let neg = (ref_lcg(&mut rng) & 1) != 0;
                let shift = (ref_lcg(&mut rng) as u32) % max_bits.max(1);
                let raw = U256 {
                    limbs: [
                        ref_lcg(&mut rng),
                        ref_lcg(&mut rng),
                        ref_lcg(&mut rng) & 0xFFFF_FFFF,
                        0,
                    ],
                };
                let masked = raw.shr(256 - shift.max(1));
                let mag = if masked < plan.info_half_ceil {
                    masked
                } else {
                    U256::from_u64(ref_lcg(&mut rng) & 0xFFFF_FFFF)
                };
                vals_u256.push((if mag.is_zero() { false } else { neg }, mag));
            }

            // Build shard matrix for both scalar and matrix reconstruction tests
            let elems = vals_u256.len();
            let mut shards = vec![0i8; n * elems];
            for (elem_idx, &(neg, mag)) in vals_u256.iter().enumerate() {
                for s in 0..n {
                    let m = plan.moduli()[s];
                    let rem = mag.rem_u8(m) as i32;
                    let signed = if neg { -rem } else { rem };
                    shards[s * elems + elem_idx] = center_mod_i8(signed, m);
                }
            }

            // Compare scalar reconstruct_u256_with_recovery against ref_scalar_reconstruct_u256
            // on: clean, 1 check fault, 1 info fault, 2 faults, 1 check erasure, 1 info erasure,
            // 1 check erasure + 1 info fault, 1 info erasure + 1 fault, r erasures, >r degraded!
            for elem_idx in 0..elems {
                let mut base = [None; MAX_MODULI];
                for s in 0..n {
                    base[s] = Some(shards[s * elems + elem_idx]);
                }
                // Clean
                assert_eq!(
                    plan.reconstruct_u256_with_recovery(&base[..n]),
                    ref_scalar_reconstruct_u256(plan, &base[..n])
                );

                // Single fault at check 0, check r-1, info r, info n-1
                for bad in [0usize, r - 1, r, n - 1] {
                    let mut opts = base;
                    let orig = opts[bad].unwrap() as i32;
                    opts[bad] = Some(center_mod_i8(orig + 19, plan.moduli()[bad]));
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts[..n]),
                        "single fault mismatch plan len={} bad={}",
                        n,
                        bad
                    );
                }

                // Double fault (uncorrectable)
                {
                    let mut opts = base;
                    opts[0] = Some(center_mod_i8(opts[0].unwrap() as i32 + 11, plan.moduli()[0]));
                    opts[r] = Some(center_mod_i8(opts[r].unwrap() as i32 + 13, plan.moduli()[r]));
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts[..n])
                    );
                }

                // 1 check erasure (clean + fault on check + fault on info)
                {
                    let mut opts = base;
                    opts[0] = None;
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts[..n])
                    );
                    let mut opts_f_chk = opts;
                    opts_f_chk[1] =
                        Some(center_mod_i8(opts_f_chk[1].unwrap() as i32 + 7, plan.moduli()[1]));
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts_f_chk[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts_f_chk[..n])
                    );
                    let mut opts_f_inf = opts;
                    opts_f_inf[r] =
                        Some(center_mod_i8(opts_f_inf[r].unwrap() as i32 + 21, plan.moduli()[r]));
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts_f_inf[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts_f_inf[..n])
                    );
                }

                // 1 info erasure (clean + fault on check + fault on other info)
                {
                    let mut opts = base;
                    opts[r] = None;
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts[..n])
                    );
                    let mut opts_f = opts;
                    opts_f[n - 1] = Some(center_mod_i8(
                        opts_f[n - 1].unwrap() as i32 + 17,
                        plan.moduli()[n - 1],
                    ));
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts_f[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts_f[..n])
                    );
                }

                // Exactly r erasures (all checks erased, and mixed check+info erased)
                {
                    let mut opts_all_chk = base;
                    for slot in opts_all_chk.iter_mut().take(r) {
                        *slot = None;
                    }
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts_all_chk[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts_all_chk[..n])
                    );
                    let mut opts_mixed = base;
                    for s in 0..r {
                        opts_mixed[s * 2 % n] = None;
                    }
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts_mixed[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts_mixed[..n])
                    );
                }

                // Degraded (> r erasures: leave k_info - 1 surviving)
                if k_info > 1 {
                    let mut opts_deg = base;
                    for slot in opts_deg.iter_mut().take(r + 1) {
                        *slot = None;
                    }
                    assert_eq!(
                        plan.reconstruct_u256_with_recovery(&opts_deg[..n]),
                        ref_scalar_reconstruct_u256(plan, &opts_deg[..n])
                    );
                }
            }

            // Matrix-level verification through RrnsShardScheduler::reconstruct_matrix_core
            // for every scenario (clean, 1 fault, 1 check erasure, 1 info erasure, 1 info erasure + fault on r>=3, degraded)
            let mut x9 =
                X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::LocalOnly);
            let mut rrns = RrnsShardScheduler::new();
            let cfg = RrnsDispatchConfig::new(
                ComputeWorkload::ZebraLlmInference {
                    vram_mb: 512,
                    tokens: 1024,
                },
                0,
                10_000_000,
            );

            // Helper comparing matrix output against scalar reference for each element
            let check_matrix = |label: &str,
                                shards_data: &[i8],
                                drop_mask: u32,
                                x9: &mut X9OffloadScheduler,
                                rrns: &mut RrnsShardScheduler| {
                let mut batch = rrns.dispatch(x9, plan, &cfg).unwrap();
                let mut outs: Vec<Option<&[i8]>> = Vec::with_capacity(n);
                for s in 0..n {
                    if ((drop_mask >> s) & 1) != 0 {
                        outs.push(None);
                    } else {
                        outs.push(Some(&shards_data[s * elems..(s + 1) * elems]));
                    }
                }
                let mut got_u256 = vec![(false, U256::ZERO); elems];
                let rep = rrns
                    .reconstruct_matrix_core(x9, &mut batch, &outs, elems, |idx, neg, abs| {
                        got_u256[idx] = (neg, abs);
                        Ok(())
                    })
                    .unwrap();
                let mut ref_fault_mask = 0u32;
                let mut ref_corrected = 0usize;
                let mut ref_degraded = None;
                for elem_idx in 0..elems {
                    let mut opts = [None; MAX_MODULI];
                    for s in 0..n {
                        opts[s] = outs[s].map(|sl| sl[elem_idx]);
                    }
                    let r_ref = ref_scalar_reconstruct_u256(plan, &opts[..n]).unwrap();
                    assert_eq!(
                        got_u256[elem_idx],
                        (r_ref.is_neg, r_ref.abs_val),
                        "matrix mismatch {} plan len={} elem={}",
                        label,
                        n,
                        elem_idx
                    );
                    match r_ref.status {
                        RecoveryStatus::CorrectedSingleFault { modulus_idx, .. }
                        | RecoveryStatus::RecoveredErasuresAndFault { modulus_idx, .. } => {
                            ref_fault_mask |= 1u32 << modulus_idx;
                            ref_corrected += 1;
                        }
                        RecoveryStatus::Degraded(d) => ref_degraded = Some(d),
                        _ => {}
                    }
                }
                assert_eq!(rep.fault_shard_mask, ref_fault_mask, "fault_mask {}", label);
                assert_eq!(rep.corrected_elements, ref_corrected, "corrected {}", label);
                assert_eq!(rep.degraded, ref_degraded, "degraded {}", label);
            };

            check_matrix("clean", &shards, 0, &mut x9, &mut rrns);
            check_matrix("drop_check0", &shards, 1u32 << 0, &mut x9, &mut rrns);
            check_matrix("drop_info0", &shards, 1u32 << r, &mut x9, &mut rrns);
            check_matrix("drop_all_checks", &shards, (1u32 << r) - 1, &mut x9, &mut rrns);
            if k_info > 1 {
                check_matrix("degraded", &shards, (1u32 << (r + 1)) - 1, &mut x9, &mut rrns);
            }
            let mut corrupted_info = shards.clone();
            for elem_idx in 0..elems {
                corrupted_info[r * elems + elem_idx] = center_mod_i8(
                    corrupted_info[r * elems + elem_idx] as i32 + 29,
                    plan.moduli()[r],
                );
            }
            check_matrix("fault_info0", &corrupted_info, 0, &mut x9, &mut rrns);
            if r >= 3 {
                check_matrix("drop_check0_fault_info0", &corrupted_info, 1u32 << 0, &mut x9, &mut rrns);
                check_matrix(
                    "drop_info_last_fault_info0",
                    &corrupted_info,
                    1u32 << (n - 1),
                    &mut x9,
                    &mut rrns,
                );
            }
        }
    }

    #[test]
    fn bit_exact_f64_shifts_and_encoding_edge_cases() {
        // Test subnormals, ±0.0, normal values, NaN/Inf error, zero dims, row & col shifts + encode.
        let vals: [f64; 12] = [
            0.0,
            -0.0,
            f64::from_bits(1),                  // smallest subnormal
            f64::from_bits((1u64 << 63) | 42),  // negative subnormal
            1.5,
            -2.25,
            1e-10,
            -1e10,
            3.141592653589793,
            -2.718281828459045,
            0.0,
            -0.0,
        ];
        let bits: [u64; 12] = vals.map(f64::to_bits);
        let mut rsh = [0i32; 3];
        let mut csh = [0i32; 4];
        compute_row_shifts_f64_bits(&bits, 3, 4, FP32_MANTISSA_BITS, &mut rsh).unwrap();
        compute_col_shifts_f64_bits(&bits, 3, 4, FP32_MANTISSA_BITS, &mut csh).unwrap();

        // Reference col shift computation
        let p_target = (FP32_MANTISSA_BITS as i32) - 1;
        let mut ref_csh = [0i32; 4];
        for j in 0..4 {
            let mut max_exp: Option<i32> = None;
            for t in 0..3 {
                if let Some(p) = extract_f64_bits(bits[t * 4 + j]).unwrap() {
                    max_exp = Some(match max_exp {
                        Some(e) => e.max(p.exp),
                        None => p.exp,
                    });
                }
            }
            ref_csh[j] = match max_exp {
                Some(e) => p_target - e,
                None => 0,
            };
        }
        assert_eq!(csh, ref_csh);

        // Zero k / zero n / zero m
        let mut z = [77i32; 4];
        compute_col_shifts_f64_bits(&[], 0, 4, FP32_MANTISSA_BITS, &mut z).unwrap();
        assert_eq!(z, [0; 4]);
        compute_row_shifts_f64_bits(&[], 4, 0, FP32_MANTISSA_BITS, &mut z).unwrap();
        assert_eq!(z, [0; 4]);
        compute_col_shifts_f64_bits(&[], 5, 0, FP32_MANTISSA_BITS, &mut []).unwrap();

        // Non-finite rejection
        let bad_bits = [0.0f64.to_bits(), f64::NAN.to_bits(), 1.0f64.to_bits(), f64::INFINITY.to_bits()];
        assert_eq!(
            compute_col_shifts_f64_bits(&bad_bits, 2, 2, FP32_MANTISSA_BITS, &mut [0; 2]),
            Err(RrnsError::NonFiniteFloatBits)
        );
        assert_eq!(
            compute_row_shifts_f64_bits(&bad_bits, 2, 2, FP32_MANTISSA_BITS, &mut [0; 2]),
            Err(RrnsError::NonFiniteFloatBits)
        );

        // Compare encode_f64_bits_row_scaled_shard & col_scaled_shard against scalar center_mod_i128
        for &m in &[2u8, 17, 128, 251, 254, 255] {
            let mut row_enc = [0i8; 12];
            let mut col_enc = [0i8; 12];
            encode_f64_bits_row_scaled_shard(m, &bits, 3, 4, &rsh, &mut row_enc).unwrap();
            encode_f64_bits_col_scaled_shard(m, &bits, 3, 4, &csh, &mut col_enc).unwrap();
            for i in 0..3 {
                for j in 0..4 {
                    let idx = i * 4 + j;
                    let s_row = f64_bits_to_scaled_i128(bits[idx], rsh[i]).unwrap();
                    let s_col = f64_bits_to_scaled_i128(bits[idx], csh[j]).unwrap();
                    assert_eq!(row_enc[idx], ref_scalar_center_mod_i128(s_row, m));
                    assert_eq!(col_enc[idx], ref_scalar_center_mod_i128(s_col, m));
                }
            }
        }
    }
}
