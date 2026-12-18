// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Track 3A: Ozaki Scheme II RNS Kernel Designer & QMD Graph Planner for Ampere (`GA104` / `0xC7C0`).
//!
//! Grounded in ETH Zurich's *arXiv:2609.37693* ("FP64 Is All You Want, INT8 Is All You Need,
//! FP4/6/8 Is All You Have"), this module provides:
//!
//! 1. **Pure `#![no_std]`, zero-allocation (`no alloc`), zero-dependency** fixed-capacity
//!    Residue Number System (RNS) scheduling, encoding, modular GEMM, and CRT reconstruction.
//! 2. **Certified Combinatorial Modulus Schedule Solver** (`solve_int8_schedule`,
//!    `solve_int8_schedule_rrns`, `solve_int8_schedule_exact`):
//!    Selects the minimal set of pairwise coprime moduli `m_i` in `[2, 255]` (using signed
//!    symmetric INT8 residues `r in [-127, 127]` with `|r| <= floor(m_i / 2)`) such that:
//!    - Tensor Core `IMMA` `i32` accumulation over `k_max` terms never overflows:
//!      `k_max * floor(m_i / 2)^2 <= i32::MAX` for every chosen modulus `m_i`.
//!    - The information modulus product `M_info` strictly covers `2 * max_abs_product`
//!      (using block-shared row/column binary exponent alignment or custom Q-format range).
//! 3. **Exact CRT / Garner Mixed-Radix Reconstruction**:
//!    - **Anytime progressive truncation** (`prefix_len <= n`): reconstructs from the `prefix_len`
//!      largest moduli for elastic deadline compute, reporting exact certified bit precision.
//!    - **Redundant RNS (RRNS) single-modulus fault recovery** (`r = 2` check moduli placed
//!      as the two strictly largest moduli in the schedule): detects and recovers from any
//!      single silent residue corruption or dropped/erased slice (e.g. from `sex-x9-offload`).
//! 4. **Ampere `QmdV03_00` `DEPENDENT_QMD0` Graph Planner** (`build_ozaki_qmd_chain`):
//!    Emits an ordered chain of up to [`MAX_MODULI`] `QmdV03_00` descriptors (`SASS_VERSION_SM86`),
//!    linked via `DEPENDENT_QMD0`, releasing monotonic progress payloads on `RELEASE0` (and
//!    optional cumulative precision metadata on `RELEASE1`).

use crate::qmd::{QmdV03_00, QMD_SIZE};
use crate::Error;

/// Maximum number of RNS moduli supported per schedule (covers up to ~155.7 bits,
/// sufficient for FP64 + large `K` + `r = 2` RRNS redundancy without heap allocation).
pub const MAX_MODULI: usize = 20;

/// Maximum single RNS modulus fitting signed symmetric `i8` residues `[-127, 127]`.
pub const MAX_MODULUS_U8: u8 = 255;

/// IEEE-754 binary32 (FP32) significand bits (including implicit leading bit).
pub const FP32_MANTISSA_BITS: u32 = 24;

/// IEEE-754 binary64 (FP64) significand bits (including implicit leading bit).
pub const FP64_MANTISSA_BITS: u32 = 53;

/// Default Ampere INT8 `IMMA` CTA tile height (`M`) used by [`OzakiQmdConfig::for_gemm`].
pub const DEFAULT_IMMA_TILE_M: u32 = 64;

/// Default Ampere INT8 `IMMA` CTA tile width (`N`) used by [`OzakiQmdConfig::for_gemm`].
pub const DEFAULT_IMMA_TILE_N: u32 = 64;

/// All 54 primes <= 255. Because there are <= 64 primes in `[2, 255]`,
/// pairwise coprimality across `[2, 255]` reduces to a single `u64` bitwise AND.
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

/// Precomputed combinatorially optimal pairwise coprime sets in `[2, 255]` for `r = 0` (`n = 1..=20`).
/// Certified to match [`solve_int8_schedule_exact`] bit-for-bit.
const OPT_255_R0: [[u8; MAX_MODULI]; MAX_MODULI] = [
    [255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [255, 254, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [255, 254, 253, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [255, 254, 253, 251, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [255, 254, 253, 251, 247, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [255, 254, 253, 251, 247, 241, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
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

/// Precomputed combinatorially optimal RRNS sets in `[2, 255]` with `r = 2` redundant check
/// moduli (`k_info = 1..=18`, total `n = k_info + 2`). The two largest moduli occupy indices `0..2`.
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
// Stack-only 256-bit unsigned integer (`U256`) for exact RNS modulus products
// ---------------------------------------------------------------------------

/// Little-endian 256-bit unsigned integer on the stack (`[u64; 4]`).
/// Covers products of up to 32 moduli `<= 255` (`255^20 < 2^160 << 2^256`) without overflow.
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
        Self { limbs: [v as u64, (v >> 64) as u64, 0, 0] }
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

    /// Exact number of bits needed to represent `self` (`0` for `0`, `1..=256` otherwise).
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
            for i in word_shift..4 {
                out[i] = self.limbs[i - word_shift];
            }
        } else {
            let inv = 64 - bit_shift;
            for i in word_shift..4 {
                let src = i - word_shift;
                let lo = self.limbs[src] << bit_shift;
                let hi = if src > 0 { self.limbs[src - 1] >> inv } else { 0 };
                out[i] = lo | hi;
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
            for i in 0..(4 - word_shift) {
                out[i] = self.limbs[i + word_shift];
            }
        } else {
            let inv = 64 - bit_shift;
            for i in 0..(4 - word_shift) {
                let src = i + word_shift;
                let lo = self.limbs[src] >> bit_shift;
                let hi = if src + 1 < 4 { self.limbs[src + 1] << inv } else { 0 };
                out[i] = lo | hi;
            }
        }
        Self { limbs: out }
    }

    #[inline]
    pub fn bit(self, idx: u32) -> bool {
        if idx >= 256 {
            return false;
        }
        let w = (idx / 64) as usize;
        let b = idx % 64;
        ((self.limbs[w] >> b) & 1) != 0
    }

    /// True if any bit strictly below index `limit` (`0..limit`) is set.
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

// ---------------------------------------------------------------------------
// Precision Targets & Certified Combinatorial Modulus Solver
// ---------------------------------------------------------------------------

/// Dynamic range specification for [`solve_int8_schedule_for_target`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionTarget {
    /// Target operand mantissa precision `p` bits (`24` = FP32, `53` = FP64).
    /// Requires `M_info > 2 * k_max * (2^p)^2` so row/col-scaled rounded operands
    /// of magnitude `<= 2^p` never wrap modulo `M_info`.
    MantissaBits(u32),
    /// Direct signed dynamic range requirement `M_info >= 2^bits`.
    DynamicRangeBits(u32),
    /// Explicit maximum absolute inner-product integer `max_abs_product`.
    /// Requires `M_info >= 2 * max_abs_product + 1`.
    MaxAbsProduct(U256),
}

/// Certified INT8 RNS schedule (ordered largest-to-smallest modulus).
///
/// When `redundant_count > 0` (RRNS mode), indices `0..redundant_count` hold the
/// strictly largest check moduli and indices `redundant_count..len` hold the information
/// moduli whose product `info_product` satisfies the target dynamic range. This ordering
/// guarantees single-fault identification without ambiguity while keeping prefix
/// truncation optimal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiSchedule {
    moduli: [u8; MAX_MODULI],
    len: usize,
    redundant_count: usize,
    k_max: u32,
    m_max_allowed: u8,
    garner_inv: [u8; MAX_MODULI],
    crt_inv: [u8; MAX_MODULI],
    prefix_products: [U256; MAX_MODULI],
    info_product: U256,
}

impl OzakiSchedule {
    /// Validate, certify, and precompute Garner + CRT constants for an explicit
    /// descending modulus slice.
    pub fn from_moduli(
        moduli: &[u8],
        k_max: u32,
        redundant_count: usize,
    ) -> Result<Self, Error> {
        if moduli.is_empty() || moduli.len() > MAX_MODULI {
            return Err(Error::Gsp("ozaki_rns: modulus count must be in 1..=20"));
        }
        if redundant_count >= moduli.len() {
            return Err(Error::Gsp("ozaki_rns: redundant_count must leave >= 1 info modulus"));
        }
        let m_max_allowed = max_modulus_for_k(k_max)?;

        // Certify descending order, bounds [2, m_max_allowed], i32 IMMA non-overflow,
        // and pairwise coprimality.
        let mut used_mask = 0u64;
        for (i, &m) in moduli.iter().enumerate() {
            if m < 2 || m > m_max_allowed {
                return Err(Error::Gsp("ozaki_rns: modulus exceeds certified IMMA i32 bound"));
            }
            if i > 0 && m >= moduli[i - 1] {
                return Err(Error::Gsp("ozaki_rns: moduli must be strictly descending"));
            }
            let r_max = (m as u128) / 2;
            let acc_bound = (k_max as u128) * r_max * r_max;
            if acc_bound > i32::MAX as u128 {
                return Err(Error::Gsp("ozaki_rns: k_max * (m/2)^2 overflows i32"));
            }
            let pm = PRIME_MASKS[m as usize];
            if (pm & used_mask) != 0 {
                return Err(Error::Gsp("ozaki_rns: moduli are not pairwise coprime"));
            }
            used_mask |= pm;
        }

        let len = moduli.len();
        let mut mod_arr = [0u8; MAX_MODULI];
        let mut garner_inv = [0u8; MAX_MODULI];
        let mut crt_inv = [0u8; MAX_MODULI];
        let mut prefix_products = [U256::ZERO; MAX_MODULI];

        let mut running = U256::ONE;
        for i in 0..len {
            let m = moduli[i];
            mod_arr[i] = m;
            if i == 0 {
                garner_inv[i] = 1;
            } else {
                let (_, rem) = running.div_rem_u64(m as u64);
                garner_inv[i] = mod_inverse_i128(rem as i128, m as i128)? as u8;
            }
            running = running
                .checked_mul_u64(m as u64)
                .ok_or(Error::Gsp("ozaki_rns: total modulus product exceeds 256 bits"))?;
            prefix_products[i] = running;
        }

        let total = prefix_products[len - 1];
        for i in 0..len {
            let m = mod_arr[i];
            let (cofactor, rem) = total.div_rem_u64(m as u64);
            if rem != 0 {
                return Err(Error::Gsp("ozaki_rns: internal product divisibility error"));
            }
            let (_, cofactor_mod_m) = cofactor.div_rem_u64(m as u64);
            crt_inv[i] = mod_inverse_i128(cofactor_mod_m as i128, m as i128)? as u8;
        }

        let mut info_product = U256::ONE;
        for &m in &mod_arr[redundant_count..len] {
            info_product = info_product
                .checked_mul_u64(m as u64)
                .ok_or(Error::Gsp("ozaki_rns: info product exceeds 256 bits"))?;
        }

        Ok(Self {
            moduli: mod_arr,
            len,
            redundant_count,
            k_max,
            m_max_allowed,
            garner_inv,
            crt_inv,
            prefix_products,
            info_product,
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
    pub fn moduli(&self) -> &[u8] {
        &self.moduli[..self.len]
    }

    #[inline]
    pub const fn redundant_count(&self) -> usize {
        self.redundant_count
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
    pub const fn k_max(&self) -> u32 {
        self.k_max
    }

    #[inline]
    pub const fn m_max_allowed(&self) -> u8 {
        self.m_max_allowed
    }

    #[inline]
    pub const fn total_product(&self) -> U256 {
        self.prefix_products[self.len - 1]
    }

    #[inline]
    pub const fn info_product(&self) -> U256 {
        self.info_product
    }

    pub fn prefix_product(&self, prefix_len: usize) -> Result<U256, Error> {
        if prefix_len == 0 || prefix_len > self.len {
            return Err(Error::Gsp("ozaki_rns: prefix_len out of range"));
        }
        Ok(self.prefix_products[prefix_len - 1])
    }

    /// Precomputed standard CRT cofactor `M_i = M_total / m_i`.
    pub fn crt_cofactor(&self, idx: usize) -> Result<U256, Error> {
        if idx >= self.len {
            return Err(Error::Gsp("ozaki_rns: modulus index out of range"));
        }
        Ok(self.total_product().div_rem_u64(self.moduli[idx] as u64).0)
    }

    /// Precomputed standard CRT inverse `M_i^{-1} mod m_i`.
    pub fn crt_inv(&self, idx: usize) -> Result<u8, Error> {
        if idx >= self.len {
            return Err(Error::Gsp("ozaki_rns: modulus index out of range"));
        }
        Ok(self.crt_inv[idx])
    }

    /// Precomputed Garner mixed-radix inverse `(prod_{j < idx} m_j)^{-1} mod m_idx`.
    pub fn garner_inv(&self, idx: usize) -> Result<u8, Error> {
        if idx >= self.len {
            return Err(Error::Gsp("ozaki_rns: modulus index out of range"));
        }
        Ok(self.garner_inv[idx])
    }

    /// Exact worst-case `IMMA` `i32` accumulator magnitude across `k_max` terms.
    pub fn max_accumulator_abs(&self) -> u128 {
        let r_max = (self.moduli[0] as u128) / 2;
        (self.k_max as u128) * r_max * r_max
    }

    /// Certify pairwise coprimality and strict `i32` `IMMA` non-overflow across `k_max`.
    pub fn certify_i32_accumulator(&self) -> bool {
        if self.len == 0 || self.len > MAX_MODULI || self.k_max == 0 {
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

    /// Number of signed magnitude bits `b` guaranteed representable without wrap-around
    /// in centered RNS for prefix `0..prefix_len`: largest `b` with `2 * 2^b < M_k`
    /// (`0` if `M_k <= 2`).
    pub fn prefix_signed_bits(&self, prefix_len: usize) -> Result<u32, Error> {
        let mk = self.prefix_product(prefix_len)?;
        let mk_m1 = match mk.checked_sub(U256::ONE) {
            Some(v) if !v.is_zero() => v,
            _ => return Ok(0),
        };
        // 2 * 2^b <= M_k - 1  <=>  b + 1 <= floor(log2(M_k - 1)) = mk_m1.bit_len() - 1
        Ok(mk_m1.bit_len().saturating_sub(2))
    }

    /// Maximum operand mantissa precision `p` (bits) supported by prefix `0..prefix_len`
    /// at inner GEMM dimension `k_dim` such that `2 * k_dim * (2^p)^2 < M_k`.
    pub fn prefix_operand_bits(&self, prefix_len: usize, k_dim: u32) -> Result<u32, Error> {
        if k_dim == 0 {
            return Err(Error::Gsp("ozaki_rns: k_dim must be >= 1"));
        }
        let mk = self.prefix_product(prefix_len)?;
        let k_u256 = U256::from_u64(k_dim as u64);
        let mut best = 0u32;
        for p in 1..=64u32 {
            if let Some(req) = k_u256.checked_shl(2 * p + 1) {
                if req < mk {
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
}

/// Compute largest allowed modulus `m <= 255` such that `k_max * (m / 2)^2 <= i32::MAX`.
pub fn max_modulus_for_k(k_max: u32) -> Result<u8, Error> {
    if k_max == 0 {
        return Err(Error::Gsp("ozaki_rns: k_max must be >= 1"));
    }
    let per_term_budget = (i32::MAX as u64) / (k_max as u64);
    if per_term_budget == 0 {
        return Err(Error::Gsp("ozaki_rns: k_max exceeds i32 accumulator capacity"));
    }
    let r_max = isqrt_u64(per_term_budget);
    let m_max = (2 * r_max + 1).min(MAX_MODULUS_U8 as u64);
    Ok(m_max as u8)
}

/// Solve for the minimal INT8 RNS schedule supporting `target_mantissa_bits` operands
/// (`24` for FP32, `53` for FP64) up to inner dimension `k_max`.
///
/// Uses O(1) precomputed combinatorially optimal tables when `m_max == 255`
/// (`k_max <= 133_144`) and falls back to the exact greedy + branch-and-bound
/// pruning solver for larger `k_max`.
pub fn solve_int8_schedule(target_mantissa_bits: u32, k_max: u32) -> Result<OzakiSchedule, Error> {
    solve_int8_schedule_for_target(PrecisionTarget::MantissaBits(target_mantissa_bits), k_max, 0)
}

/// Solve for the minimal RRNS-protected schedule with `redundant_moduli` (typically `2`)
/// extra largest coprime check moduli so any single corrupted/dropped slice can be corrected.
pub fn solve_int8_schedule_rrns(
    target_mantissa_bits: u32,
    k_max: u32,
    redundant_moduli: usize,
) -> Result<OzakiSchedule, Error> {
    solve_int8_schedule_for_target(
        PrecisionTarget::MantissaBits(target_mantissa_bits),
        k_max,
        redundant_moduli,
    )
}

/// Fast schedule solver accepting arbitrary [`PrecisionTarget`] and RRNS redundancy count.
pub fn solve_int8_schedule_for_target(
    target: PrecisionTarget,
    k_max: u32,
    redundant_moduli: usize,
) -> Result<OzakiSchedule, Error> {
    solve_internal(target, k_max, redundant_moduli, true)
}

/// Runtime exact combinatorial solver (greedy lower bound + prime-dominance-pruned
/// branch-and-bound) without precomputed table bypass.
pub fn solve_int8_schedule_exact(
    target: PrecisionTarget,
    k_max: u32,
    redundant_moduli: usize,
) -> Result<OzakiSchedule, Error> {
    solve_internal(target, k_max, redundant_moduli, false)
}

fn required_modulus_product(target: PrecisionTarget, k_max: u32) -> Result<U256, Error> {
    match target {
        PrecisionTarget::MantissaBits(bits) => {
            if bits == 0 || bits > 120 {
                return Err(Error::Gsp("ozaki_rns: mantissa bits must be in 1..=120"));
            }
            let k_u = U256::from_u64(k_max as u64);
            let two_max = k_u
                .checked_shl(2 * bits + 1)
                .ok_or(Error::Gsp("ozaki_rns: target product exceeds 256 bits"))?;
            two_max
                .checked_add(U256::ONE)
                .ok_or(Error::Gsp("ozaki_rns: target product exceeds 256 bits"))
        }
        PrecisionTarget::DynamicRangeBits(bits) => {
            if bits == 0 || bits > 255 {
                return Err(Error::Gsp("ozaki_rns: dynamic range bits must be in 1..=255"));
            }
            U256::ONE
                .checked_shl(bits)
                .ok_or(Error::Gsp("ozaki_rns: dynamic range exceeds 256 bits"))
        }
        PrecisionTarget::MaxAbsProduct(max_abs) => {
            let two_max = max_abs
                .shl1()
                .ok_or(Error::Gsp("ozaki_rns: max_abs_product exceeds 255 bits"))?;
            two_max
                .checked_add(U256::ONE)
                .ok_or(Error::Gsp("ozaki_rns: required modulus exceeds 256 bits"))
        }
    }
}

fn solve_internal(
    target: PrecisionTarget,
    k_max: u32,
    redundant_moduli: usize,
    allow_lut: bool,
) -> Result<OzakiSchedule, Error> {
    let m_max = max_modulus_for_k(k_max)?;
    let req_prod = required_modulus_product(target, k_max)?;

    // Fast O(1) lookup for the common m_max == 255 regime (k_max <= 133_144).
    if allow_lut && m_max == MAX_MODULUS_U8 {
        if redundant_moduli == 0 {
            for (idx, row) in OPT_255_R0.iter().enumerate() {
                let n = idx + 1;
                if product_of_slice(&row[..n]) >= req_prod {
                    return OzakiSchedule::from_moduli(&row[..n], k_max, 0);
                }
            }
            return Err(Error::Gsp(
                "ozaki_rns: required precision exceeds MAX_MODULI=20 capacity",
            ));
        } else if redundant_moduli == 2 {
            for (idx, row) in OPT_255_R2.iter().enumerate() {
                let k_info = idx + 1;
                let n = k_info + 2;
                if product_of_slice(&row[2..n]) >= req_prod {
                    return OzakiSchedule::from_moduli(&row[..n], k_max, 2);
                }
            }
            return Err(Error::Gsp(
                "ozaki_rns: required RRNS precision exceeds MAX_MODULI=20 capacity",
            ));
        }
    }

    // Build deduplicated candidate list ordered descending by m <= m_max.
    // For each distinct prime-factor bitmask, keeping only the largest m is strictly optimal.
    let mut cands = [(0u8, 0u64, false); 256];
    let mut cand_len = 0usize;
    let half_m = m_max / 2;
    for m in (2..=m_max).rev() {
        let pm = PRIME_MASKS[m as usize];
        let mut seen = false;
        for i in 0..cand_len {
            if cands[i].1 == pm {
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

    let max_info = MAX_MODULI.saturating_sub(redundant_moduli);
    for k_info in 1..=max_info {
        let n_total = k_info + redundant_moduli;
        if cand_len < n_total {
            break;
        }
        // Quick mathematical lower bound: even ignoring coprimality, the product of the
        // `k_info` largest available moduli after skipping `redundant_moduli` largest
        // candidates cannot exceed this bound.
        let mut ub_mods = [0u8; MAX_MODULI];
        for i in 0..k_info {
            ub_mods[i] = cands[redundant_moduli + i].0;
        }
        if product_of_slice(&ub_mods[..k_info]) < req_prod {
            continue;
        }
        if let Some((best_mods, best_info_prod)) =
            exact_coprime_subset(&cands[..cand_len], n_total, redundant_moduli)
        {
            if best_info_prod >= req_prod {
                return OzakiSchedule::from_moduli(
                    &best_mods[..n_total],
                    k_max,
                    redundant_moduli,
                );
            }
        }
    }

    Err(Error::Gsp(
        "ozaki_rns: target dynamic range unreachable within MAX_MODULI=20 and IMMA i32 bound",
    ))
}

fn product_of_slice(mods: &[u8]) -> U256 {
    let mut p = U256::ONE;
    for &m in mods {
        if let Some(next) = p.checked_mul_u64(m as u64) {
            p = next;
        } else {
            return U256 { limbs: [u64::MAX; 4] };
        }
    }
    p
}

/// Exact branch-and-bound solver finding `n_total` pairwise coprime moduli in `cands`
/// (sorted strictly descending) maximizing the product of indices `redundant..n_total`.
fn exact_coprime_subset(
    cands: &[(u8, u64, bool)],
    n_total: usize,
    redundant: usize,
) -> Option<([u8; MAX_MODULI], U256)> {
    if n_total == 0 || n_total > MAX_MODULI || cands.len() < n_total {
        return None;
    }

    // Seed lower bound with greedy and greedy-skipping-top-composite.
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
        for (idx, &(m, pm, _)) in cands.iter().enumerate() {
            if idx < skip && !cands[idx].2 {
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

        // Upper bound: take the next `rem` compatible candidates in descending order,
        // skipping the first `max(0, redundant - count)` slots (which map to check moduli).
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
// Pure-Integer IEEE-754 f64 Scaling, Residue Encoding, & IMMA Modular GEMM
// ---------------------------------------------------------------------------

/// Reduce a signed `i32` into symmetric centered INT8 residue `r in [-127, 127]`
/// with `|r| <= floor(modulus / 2)`.
#[inline]
pub fn center_mod_i8(val: i32, modulus: u8) -> i8 {
    let m = modulus as i32;
    let mut r = val.rem_euclid(m);
    if r > m / 2 {
        r -= m;
    }
    r as i8
}

/// Reduce a signed `i128` into symmetric centered INT8 residue `r in [-127, 127]`
/// with `|r| <= floor(modulus / 2)`.
#[inline]
pub fn center_mod_i128(val: i128, modulus: u8) -> i8 {
    let m = modulus as i128;
    let mut r = val.rem_euclid(m);
    if r > m / 2 {
        r -= m;
    }
    r as i8
}

#[derive(Clone, Copy)]
struct F64Parts {
    is_neg: bool,
    sig: u64, // 53-bit significand in [2^52, 2^53 - 1] (normalized)
    exp: i32, // unbiased exponent so val = (-1)^is_neg * sig * 2^(exp - 52)
}

fn extract_f64(val: f64) -> Result<Option<F64Parts>, Error> {
    let bits = val.to_bits();
    let is_neg = (bits >> 63) != 0;
    let biased_exp = ((bits >> 52) & 0x7ff) as u32;
    let frac = bits & ((1u64 << 52) - 1);

    if biased_exp == 0x7ff {
        return Err(Error::Gsp("ozaki_rns: non-finite f64 input (NaN/Inf)"));
    }
    if biased_exp == 0 {
        if frac == 0 {
            return Ok(None);
        }
        // Subnormal: value = frac * 2^(-1074). Normalize so sig in [2^52, 2^53-1].
        let lz = frac.leading_zeros() - 11; // >= 1
        let sig = frac << lz;
        let exp = -1022 - (lz as i32);
        return Ok(Some(F64Parts { is_neg, sig, exp }));
    }
    let sig = (1u64 << 52) | frac;
    let exp = (biased_exp as i32) - 1023;
    Ok(Some(F64Parts { is_neg, sig, exp }))
}

/// Round `val * 2^shift` to nearest integer (ties to even) in pure integer arithmetic.
pub fn f64_to_scaled_i128(val: f64, shift: i32) -> Result<i128, Error> {
    let parts = match extract_f64(val)? {
        Some(p) => p,
        None => return Ok(0),
    };
    let p2 = (parts.exp - 52).checked_add(shift).ok_or(Error::Gsp(
        "ozaki_rns: exponent shift overflow",
    ))?;
    let mag: u128 = if p2 >= 0 {
        if p2 > 74 {
            return Err(Error::Gsp("ozaki_rns: scaled f64 exceeds i128"));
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

/// Convert a signed `U256` integer representing `(-1)^is_neg * abs_val * 2^(-shift_sum)`
/// back to IEEE-754 `f64` with single round-to-nearest-even and exact subnormal handling.
pub fn u256_to_f64_scaled(is_neg: bool, abs_val: U256, shift_sum: i32) -> f64 {
    if abs_val.is_zero() {
        return 0.0;
    }
    let sign_bit: u64 = if is_neg { 1u64 << 63 } else { 0 };
    let bits = abs_val.bit_len();
    let msb = (bits - 1) as i32;
    let mut exp = msb - shift_sum;

    if exp > 1023 {
        return f64::from_bits(sign_bit | (0x7ffu64 << 52));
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
            return f64::from_bits(sign_bit | (0x7ffu64 << 52));
        }
        let biased = (exp + 1023) as u64;
        sig &= (1u64 << 52) - 1;
        return f64::from_bits(sign_bit | (biased << 52) | sig);
    }

    // Subnormal / underflow: ULP = 2^-1074
    if exp < -1075 {
        return f64::from_bits(sign_bit);
    }
    let shift_to_sub_ulp = 1074 - shift_sum;
    let mant: u64 = if shift_to_sub_ulp >= 0 {
        let sh = shift_to_sub_ulp as u32;
        if sh >= 64 {
            return f64::from_bits(sign_bit);
        }
        abs_val.low_u64() << sh
    } else {
        let drop = (-shift_to_sub_ulp) as u32;
        if drop >= 256 {
            return f64::from_bits(sign_bit);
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
        return f64::from_bits(sign_bit);
    }
    if mant >= (1u64 << 52) {
        // Rounded up to smallest normal (biased exponent = 1).
        return f64::from_bits(sign_bit | (1u64 << 52) | (mant & ((1u64 << 52) - 1)));
    }
    f64::from_bits(sign_bit | mant)
}

/// Compute per-row binary exponent shifts for row-major `A (m x k)` so the largest
/// entry in each row scales into `[2^(precision_bits - 1), 2^precision_bits)`.
pub fn compute_row_shifts_f64(
    a: &[f64],
    m: usize,
    k: usize,
    precision_bits: u32,
    shifts_out: &mut [i32],
) -> Result<(), Error> {
    if precision_bits == 0 || precision_bits > 120 {
        return Err(Error::Gsp("ozaki_rns: precision_bits must be in 1..=120"));
    }
    if a.len() < m.saturating_mul(k) || shifts_out.len() < m {
        return Err(Error::BufferTooSmall { need: m, have: shifts_out.len() });
    }
    let p_target = (precision_bits as i32) - 1;
    for i in 0..m {
        let mut max_exp: Option<i32> = None;
        let row = &a[i * k..(i + 1) * k];
        for &v in row {
            if let Some(parts) = extract_f64(v)? {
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

/// Compute per-column binary exponent shifts for row-major `B (k x n)` so the largest
/// entry in each column scales into `[2^(precision_bits - 1), 2^precision_bits)`.
pub fn compute_col_shifts_f64(
    b: &[f64],
    k: usize,
    n: usize,
    precision_bits: u32,
    shifts_out: &mut [i32],
) -> Result<(), Error> {
    if precision_bits == 0 || precision_bits > 120 {
        return Err(Error::Gsp("ozaki_rns: precision_bits must be in 1..=120"));
    }
    if b.len() < k.saturating_mul(n) || shifts_out.len() < n {
        return Err(Error::BufferTooSmall { need: n, have: shifts_out.len() });
    }
    let p_target = (precision_bits as i32) - 1;
    for j in 0..n {
        let mut max_exp: Option<i32> = None;
        for t in 0..k {
            if let Some(parts) = extract_f64(b[t * n + j])? {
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

/// Compute a single matrix-wide binary exponent shift for `mat`.
pub fn compute_global_shift_f64(mat: &[f64], precision_bits: u32) -> Result<i32, Error> {
    if precision_bits == 0 || precision_bits > 120 {
        return Err(Error::Gsp("ozaki_rns: precision_bits must be in 1..=120"));
    }
    let mut max_exp: Option<i32> = None;
    for &v in mat {
        if let Some(parts) = extract_f64(v)? {
            max_exp = Some(match max_exp {
                Some(e) => e.max(parts.exp),
                None => parts.exp,
            });
        }
    }
    Ok(match max_exp {
        Some(e) => (precision_bits as i32) - 1 - e,
        None => 0,
    })
}

/// Encode signed `i128` matrix/vector values into `active_slices` contiguous centered `i8`
/// RNS slices (`out_slices.len() >= active_slices * values.len()`).
pub fn encode_i128_slices(
    schedule: &OzakiSchedule,
    active_slices: usize,
    values: &[i128],
    out_slices: &mut [i8],
) -> Result<(), Error> {
    if active_slices == 0 || active_slices > schedule.len() {
        return Err(Error::Gsp("ozaki_rns: active_slices out of range"));
    }
    let need = active_slices
        .checked_mul(values.len())
        .ok_or(Error::Gsp("ozaki_rns: buffer size overflow"))?;
    if out_slices.len() < need {
        return Err(Error::BufferTooSmall { need, have: out_slices.len() });
    }
    let n_elem = values.len();
    for s in 0..active_slices {
        let m = schedule.moduli[s];
        let dst = &mut out_slices[s * n_elem..(s + 1) * n_elem];
        for (idx, &v) in values.iter().enumerate() {
            dst[idx] = center_mod_i128(v, m);
        }
    }
    Ok(())
}

/// Encode row-major `A (m x k)` using per-row exponent shifts `row_shifts[0..m]` into
/// `active_slices` contiguous `i8` slices (`slices_out.len() >= active_slices * m * k`).
pub fn encode_f64_row_scaled_slices(
    schedule: &OzakiSchedule,
    active_slices: usize,
    a: &[f64],
    m: usize,
    k: usize,
    row_shifts: &[i32],
    slices_out: &mut [i8],
) -> Result<(), Error> {
    if active_slices == 0 || active_slices > schedule.len() {
        return Err(Error::Gsp("ozaki_rns: active_slices out of range"));
    }
    let elems = m
        .checked_mul(k)
        .ok_or(Error::Gsp("ozaki_rns: matrix dimension overflow"))?;
    if a.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: a.len() });
    }
    if row_shifts.len() < m {
        return Err(Error::BufferTooSmall { need: m, have: row_shifts.len() });
    }
    let need = active_slices
        .checked_mul(elems)
        .ok_or(Error::Gsp("ozaki_rns: slice buffer overflow"))?;
    if slices_out.len() < need {
        return Err(Error::BufferTooSmall { need, have: slices_out.len() });
    }

    for i in 0..m {
        let sh = row_shifts[i];
        for t in 0..k {
            let idx = i * k + t;
            let scaled = f64_to_scaled_i128(a[idx], sh)?;
            for s in 0..active_slices {
                slices_out[s * elems + idx] = center_mod_i128(scaled, schedule.moduli[s]);
            }
        }
    }
    Ok(())
}

/// Encode row-major `B (k x n)` using per-column exponent shifts `col_shifts[0..n]` into
/// `active_slices` contiguous `i8` slices (`slices_out.len() >= active_slices * k * n`).
pub fn encode_f64_col_scaled_slices(
    schedule: &OzakiSchedule,
    active_slices: usize,
    b: &[f64],
    k: usize,
    n: usize,
    col_shifts: &[i32],
    slices_out: &mut [i8],
) -> Result<(), Error> {
    if active_slices == 0 || active_slices > schedule.len() {
        return Err(Error::Gsp("ozaki_rns: active_slices out of range"));
    }
    let elems = k
        .checked_mul(n)
        .ok_or(Error::Gsp("ozaki_rns: matrix dimension overflow"))?;
    if b.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: b.len() });
    }
    if col_shifts.len() < n {
        return Err(Error::BufferTooSmall { need: n, have: col_shifts.len() });
    }
    let need = active_slices
        .checked_mul(elems)
        .ok_or(Error::Gsp("ozaki_rns: slice buffer overflow"))?;
    if slices_out.len() < need {
        return Err(Error::BufferTooSmall { need, have: slices_out.len() });
    }

    for t in 0..k {
        for j in 0..n {
            let idx = t * n + j;
            let scaled = f64_to_scaled_i128(b[idx], col_shifts[j])?;
            for s in 0..active_slices {
                slices_out[s * elems + idx] = center_mod_i128(scaled, schedule.moduli[s]);
            }
        }
    }
    Ok(())
}

/// Encode a matrix using a single global exponent shift into `active_slices` `i8` slices.
pub fn encode_f64_global_scaled_slices(
    schedule: &OzakiSchedule,
    active_slices: usize,
    mat: &[f64],
    global_shift: i32,
    slices_out: &mut [i8],
) -> Result<(), Error> {
    if active_slices == 0 || active_slices > schedule.len() {
        return Err(Error::Gsp("ozaki_rns: active_slices out of range"));
    }
    let elems = mat.len();
    let need = active_slices
        .checked_mul(elems)
        .ok_or(Error::Gsp("ozaki_rns: slice buffer overflow"))?;
    if slices_out.len() < need {
        return Err(Error::BufferTooSmall { need, have: slices_out.len() });
    }
    for (idx, &v) in mat.iter().enumerate() {
        let scaled = f64_to_scaled_i128(v, global_shift)?;
        for s in 0..active_slices {
            slices_out[s * elems + idx] = center_mod_i128(scaled, schedule.moduli[s]);
        }
    }
    Ok(())
}

/// Reference single-modulus INT8 GEMM modeling Ampere `IMMA.8816` (`0xC7C0`):
/// accumulates `a_slice[i,t] * b_slice[t,j]` in signed `i32` (certifying non-overflow)
/// and reduces into centered INT8 residues `c_slice_out[i,j]` modulo `modulus`.
pub fn int8_mod_gemm_slice(
    modulus: u8,
    m: usize,
    n: usize,
    k: usize,
    a_slice: &[i8],
    b_slice: &[i8],
    c_slice_out: &mut [i8],
) -> Result<(), Error> {
    if modulus < 2 {
        return Err(Error::Gsp("ozaki_rns: modulus must be >= 2"));
    }
    let r_bound = (modulus as u128) / 2;
    if (k as u128) * r_bound * r_bound > i32::MAX as u128 {
        return Err(Error::Gsp("ozaki_rns: GEMM k exceeds i32 IMMA accumulator bound"));
    }
    let a_need = m.checked_mul(k).ok_or(Error::Gsp("ozaki_rns: dim overflow"))?;
    let b_need = k.checked_mul(n).ok_or(Error::Gsp("ozaki_rns: dim overflow"))?;
    let c_need = m.checked_mul(n).ok_or(Error::Gsp("ozaki_rns: dim overflow"))?;
    if a_slice.len() < a_need {
        return Err(Error::BufferTooSmall { need: a_need, have: a_slice.len() });
    }
    if b_slice.len() < b_need {
        return Err(Error::BufferTooSmall { need: b_need, have: b_slice.len() });
    }
    if c_slice_out.len() < c_need {
        return Err(Error::BufferTooSmall { need: c_need, have: c_slice_out.len() });
    }

    for i in 0..m {
        for j in 0..n {
            let mut acc: i32 = 0;
            for t in 0..k {
                let prod = (a_slice[i * k + t] as i32) * (b_slice[t * n + j] as i32);
                acc = acc
                    .checked_add(prod)
                    .ok_or(Error::Gsp("ozaki_rns: i32 accumulator overflow"))?;
            }
            c_slice_out[i * n + j] = center_mod_i8(acc, modulus);
        }
    }
    Ok(())
}

/// Run [`int8_mod_gemm_slice`] across the first `active_slices` moduli of `schedule`.
pub fn int8_mod_gemm(
    schedule: &OzakiSchedule,
    active_slices: usize,
    m: usize,
    n: usize,
    k: usize,
    a_slices: &[i8],
    b_slices: &[i8],
    c_slices_out: &mut [i8],
) -> Result<(), Error> {
    if active_slices == 0 || active_slices > schedule.len() {
        return Err(Error::Gsp("ozaki_rns: active_slices out of range"));
    }
    if (k as u32) > schedule.k_max {
        return Err(Error::Gsp("ozaki_rns: k exceeds schedule certified k_max"));
    }
    let a_sz = m.checked_mul(k).ok_or(Error::Gsp("ozaki_rns: dim overflow"))?;
    let b_sz = k.checked_mul(n).ok_or(Error::Gsp("ozaki_rns: dim overflow"))?;
    let c_sz = m.checked_mul(n).ok_or(Error::Gsp("ozaki_rns: dim overflow"))?;
    for s in 0..active_slices {
        int8_mod_gemm_slice(
            schedule.moduli[s],
            m,
            n,
            k,
            &a_slices[s * a_sz..(s + 1) * a_sz],
            &b_slices[s * b_sz..(s + 1) * b_sz],
            &mut c_slices_out[s * c_sz..(s + 1) * c_sz],
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// CRT Reconstruction (Anytime Prefix Truncation & RRNS Fault Recovery)
// ---------------------------------------------------------------------------

/// Result of progressive CRT reconstruction, carrying certified bit-precision metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrtReconstruction<T> {
    pub value: T,
    /// Achieved precision bits: signed dynamic range bits for integers, or operand
    /// mantissa precision bits for `f64`.
    pub precision_bits: u32,
    /// Total signed integer dynamic range capacity `b` (`2 * 2^b < M_prefix`).
    pub dynamic_range_bits: u32,
}

/// Fault classification for Redundant RNS (RRNS) reconstruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RrnsFaultStatus {
    /// All residues were consistent within the legitimate information dynamic range.
    Clean,
    /// Exactly one corrupted or dropped residue slice was isolated and corrected.
    CorrectedSingleFault { modulus_idx: usize, modulus: u8 },
}

/// Result of RRNS fault-tolerant reconstruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RrnsReconstruction<T> {
    pub value: T,
    pub status: RrnsFaultStatus,
    pub precision_bits: u32,
}

/// Matrix-wide summary returned by [`rrns_reconstruct_f64_matrix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RrnsMatrixSummary {
    pub precision_bits: u32,
    /// Bitmask of modulus slice indices (`bit s`) where at least one fault was corrected.
    pub fault_mask: u32,
    pub corrected_elements: usize,
}

/// Garner mixed-radix reconstruction over any active subset of `schedule.moduli()`
/// (skipping indices in `skip_a` / `skip_b` if `Some`), returning `(is_neg, abs_val, M_used)`.
fn garner_reconstruct_centered(
    schedule: &OzakiSchedule,
    residues: &[i8],
    count: usize,
    skip_a: Option<usize>,
    skip_b: Option<usize>,
) -> Result<(bool, U256, U256), Error> {
    if count == 0 || count > schedule.len() || residues.len() < count {
        return Err(Error::Gsp("ozaki_rns: invalid residue slice or count"));
    }

    let fast_prefix = skip_a.is_none() && skip_b.is_none();
    let mut x = U256::ZERO;
    let mut prod = U256::ONE;
    let mut first = true;

    for i in 0..count {
        if Some(i) == skip_a || Some(i) == skip_b {
            continue;
        }
        let m = schedule.moduli[i];
        let r = (residues[i] as i32).rem_euclid(m as i32) as u64;
        if first {
            x = U256::from_u64(r);
            prod = U256::from_u64(m as u64);
            first = false;
        } else {
            let x_mod = x.div_rem_u64(m as u64).1;
            let inv = if fast_prefix {
                schedule.garner_inv[i] as u64
            } else {
                let prod_mod = prod.div_rem_u64(m as u64).1;
                mod_inverse_i128(prod_mod as i128, m as i128)? as u64
            };
            let m64 = m as u64;
            let diff = (r + m64 - x_mod) % m64;
            let v = (diff * inv) % m64;
            let term = prod
                .checked_mul_u64(v)
                .ok_or(Error::Gsp("ozaki_rns: Garner accumulation overflow"))?;
            x = x
                .checked_add(term)
                .ok_or(Error::Gsp("ozaki_rns: Garner sum overflow"))?;
            prod = prod
                .checked_mul_u64(m64)
                .ok_or(Error::Gsp("ozaki_rns: modulus product overflow"))?;
        }
    }

    if first {
        return Err(Error::Gsp("ozaki_rns: no active moduli remaining"));
    }

    let two_x = x
        .shl1()
        .ok_or(Error::Gsp("ozaki_rns: centered shift overflow"))?;
    if two_x > prod {
        let mag = prod
            .checked_sub(x)
            .ok_or(Error::Gsp("ozaki_rns: centered subtraction underflow"))?;
        Ok((true, mag, prod))
    } else {
        Ok((false, x, prod))
    }
}

fn signed_u256_to_i128(is_neg: bool, abs_val: U256) -> Result<i128, Error> {
    let mag = abs_val
        .to_u128()
        .ok_or(Error::Gsp("ozaki_rns: reconstructed value exceeds i128"))?;
    if is_neg {
        if mag > (i128::MAX as u128) + 1 {
            return Err(Error::Gsp("ozaki_rns: reconstructed value below i128::MIN"));
        }
        if mag == (i128::MAX as u128) + 1 {
            Ok(i128::MIN)
        } else {
            Ok(-(mag as i128))
        }
    } else {
        if mag > i128::MAX as u128 {
            return Err(Error::Gsp("ozaki_rns: reconstructed value exceeds i128::MAX"));
        }
        Ok(mag as i128)
    }
}

/// Exact CRT reconstruction into signed `U256` supporting anytime prefix truncation
/// (`prefix_len <= schedule.len()`), returning `(is_neg, abs_val, achieved_signed_bits)`.
pub fn crt_reconstruct_i256(
    schedule: &OzakiSchedule,
    residues: &[i8],
    prefix_len: usize,
) -> Result<(bool, U256, u32), Error> {
    let (is_neg, abs_val, _) =
        garner_reconstruct_centered(schedule, residues, prefix_len, None, None)?;
    let bits = schedule.prefix_signed_bits(prefix_len)?;
    Ok((is_neg, abs_val, bits))
}

/// Exact CRT reconstruction into `i128` supporting anytime progressive truncation
/// (`prefix_len <= schedule.len()`), returning the reconstructed integer and achieved
/// signed dynamic-range bits.
pub fn crt_reconstruct_i128(
    schedule: &OzakiSchedule,
    residues: &[i8],
    prefix_len: usize,
) -> Result<CrtReconstruction<i128>, Error> {
    let (is_neg, abs_val, bits) = crt_reconstruct_i256(schedule, residues, prefix_len)?;
    let val = signed_u256_to_i128(is_neg, abs_val)?;
    Ok(CrtReconstruction {
        value: val,
        precision_bits: bits,
        dynamic_range_bits: bits,
    })
}

/// Exact CRT reconstruction into `f64` supporting anytime progressive truncation
/// (`prefix_len <= schedule.len()`), dividing by `2^shift_sum` and returning achieved
/// operand mantissa precision bits at inner dimension `k_dim`.
pub fn crt_reconstruct_f64(
    schedule: &OzakiSchedule,
    residues: &[i8],
    prefix_len: usize,
    shift_sum: i32,
    k_dim: u32,
) -> Result<CrtReconstruction<f64>, Error> {
    let (is_neg, abs_val, dyn_bits) = crt_reconstruct_i256(schedule, residues, prefix_len)?;
    let op_bits = schedule.prefix_operand_bits(prefix_len, k_dim)?;
    let val = u256_to_f64_scaled(is_neg, abs_val, shift_sum);
    Ok(CrtReconstruction {
        value: val,
        precision_bits: op_bits.min(FP64_MANTISSA_BITS),
        dynamic_range_bits: dyn_bits,
    })
}

/// Reconstruct an entire `m x n` row-major `f64` output matrix from the first `prefix_len`
/// slices in `c_slices` (`c_slices.len() >= prefix_len * m * n`), returning achieved
/// operand precision bits (capped at 53).
#[allow(clippy::too_many_arguments)]
pub fn crt_reconstruct_f64_matrix(
    schedule: &OzakiSchedule,
    c_slices: &[i8],
    prefix_len: usize,
    m: usize,
    n: usize,
    k_dim: u32,
    row_shifts: &[i32],
    col_shifts: &[i32],
    c_out: &mut [f64],
) -> Result<u32, Error> {
    if prefix_len == 0 || prefix_len > schedule.len() {
        return Err(Error::Gsp("ozaki_rns: prefix_len out of range"));
    }
    let elems = m.checked_mul(n).ok_or(Error::Gsp("ozaki_rns: dim overflow"))?;
    let need_slices = prefix_len
        .checked_mul(elems)
        .ok_or(Error::Gsp("ozaki_rns: slice size overflow"))?;
    if c_slices.len() < need_slices {
        return Err(Error::BufferTooSmall { need: need_slices, have: c_slices.len() });
    }
    if row_shifts.len() < m || col_shifts.len() < n || c_out.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: c_out.len() });
    }

    let op_bits = schedule.prefix_operand_bits(prefix_len, k_dim)?.min(FP64_MANTISSA_BITS);
    let mut r_buf = [0i8; MAX_MODULI];
    for i in 0..m {
        for j in 0..n {
            let idx = i * n + j;
            for s in 0..prefix_len {
                r_buf[s] = c_slices[s * elems + idx];
            }
            let (is_neg, abs_val, _) =
                garner_reconstruct_centered(schedule, &r_buf[..prefix_len], prefix_len, None, None)?;
            c_out[idx] = u256_to_f64_scaled(is_neg, abs_val, row_shifts[i] + col_shifts[j]);
        }
    }
    Ok(op_bits)
}

/// Core RRNS single-modulus fault detection and correction in `U256`.
///
/// Requires `schedule.redundant_count() >= 2` (with the two largest moduli at `0..2`).
/// An element `X` is consistent iff `2 * |X| < info_product`.
fn rrns_reconstruct_u256(
    schedule: &OzakiSchedule,
    residues: &[i8],
) -> Result<(bool, U256, RrnsFaultStatus), Error> {
    if schedule.redundant_count < 2 {
        return Err(Error::Gsp(
            "ozaki_rns: RRNS correction requires redundant_count >= 2",
        ));
    }
    let n = schedule.len;
    if residues.len() < n {
        return Err(Error::BufferTooSmall { need: n, have: residues.len() });
    }
    let m_info = schedule.info_product;

    // Fast path: full reconstruction over all `n` moduli.
    let (is_neg_all, abs_all, _) =
        garner_reconstruct_centered(schedule, residues, n, None, None)?;
    if let Some(two_abs) = abs_all.shl1() {
        if two_abs < m_info {
            return Ok((is_neg_all, abs_all, RrnsFaultStatus::Clean));
        }
    }

    // Leave-one-out syndrome search across all `n` slices (detects and corrects
    // any single fault among both check moduli and info moduli).
    let mut found: Option<(bool, U256, usize)> = None;
    for candidate in 0..n {
        let (neg_c, abs_c, _) =
            garner_reconstruct_centered(schedule, residues, n, Some(candidate), None)?;
        if let Some(two_abs) = abs_c.shl1() {
            if two_abs < m_info {
                if found.is_some() {
                    return Err(Error::Gsp(
                        "ozaki_rns: ambiguous multi-modulus RRNS fault",
                    ));
                }
                found = Some((neg_c, abs_c, candidate));
            }
        }
    }

    match found {
        Some((neg_c, abs_c, idx)) => Ok((
            neg_c,
            abs_c,
            RrnsFaultStatus::CorrectedSingleFault {
                modulus_idx: idx,
                modulus: schedule.moduli[idx],
            },
        )),
        None => Err(Error::Gsp("ozaki_rns: uncorrectable multi-slice RRNS fault")),
    }
}

/// Fault-tolerant RRNS reconstruction to `i128`, detecting and correcting any single
/// corrupted or dropped residue slice.
pub fn rrns_reconstruct_i128(
    schedule: &OzakiSchedule,
    residues: &[i8],
) -> Result<RrnsReconstruction<i128>, Error> {
    let (is_neg, abs_val, status) = rrns_reconstruct_u256(schedule, residues)?;
    let val = signed_u256_to_i128(is_neg, abs_val)?;
    let info_m1 = schedule.info_product.checked_sub(U256::ONE).unwrap_or(U256::ZERO);
    let bits = info_m1.bit_len().saturating_sub(2);
    Ok(RrnsReconstruction {
        value: val,
        status,
        precision_bits: bits,
    })
}

/// Fault-tolerant RRNS reconstruction to `f64`.
pub fn rrns_reconstruct_f64(
    schedule: &OzakiSchedule,
    residues: &[i8],
    shift_sum: i32,
    k_dim: u32,
) -> Result<RrnsReconstruction<f64>, Error> {
    let (is_neg, abs_val, status) = rrns_reconstruct_u256(schedule, residues)?;
    let val = u256_to_f64_scaled(is_neg, abs_val, shift_sum);
    let bits = info_operand_bits(schedule, k_dim)?.min(FP64_MANTISSA_BITS);
    Ok(RrnsReconstruction {
        value: val,
        status,
        precision_bits: bits,
    })
}

/// Known-index erasure recovery: reconstructs `i128` directly skipping `dropped_idx`
/// when `schedule.redundant_count() >= 1` (e.g. a timed-out `sex-x9-offload` peer).
pub fn rrns_reconstruct_with_erasure_i128(
    schedule: &OzakiSchedule,
    residues: &[i8],
    dropped_idx: usize,
) -> Result<i128, Error> {
    if schedule.redundant_count < 1 {
        return Err(Error::Gsp(
            "ozaki_rns: erasure recovery requires redundant_count >= 1",
        ));
    }
    if dropped_idx >= schedule.len {
        return Err(Error::Gsp("ozaki_rns: dropped_idx out of range"));
    }
    let (is_neg, abs_val, _) =
        garner_reconstruct_centered(schedule, residues, schedule.len, Some(dropped_idx), None)?;
    signed_u256_to_i128(is_neg, abs_val)
}

/// Reconstruct an entire `m x n` `f64` matrix with per-element RRNS single-modulus
/// fault detection and recovery.
#[allow(clippy::too_many_arguments)]
pub fn rrns_reconstruct_f64_matrix(
    schedule: &OzakiSchedule,
    c_slices: &[i8],
    m: usize,
    n: usize,
    k_dim: u32,
    row_shifts: &[i32],
    col_shifts: &[i32],
    c_out: &mut [f64],
) -> Result<RrnsMatrixSummary, Error> {
    let n_mod = schedule.len;
    let elems = m.checked_mul(n).ok_or(Error::Gsp("ozaki_rns: dim overflow"))?;
    let need = n_mod
        .checked_mul(elems)
        .ok_or(Error::Gsp("ozaki_rns: slice size overflow"))?;
    if c_slices.len() < need {
        return Err(Error::BufferTooSmall { need, have: c_slices.len() });
    }
    if row_shifts.len() < m || col_shifts.len() < n || c_out.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: c_out.len() });
    }

    let op_bits = info_operand_bits(schedule, k_dim)?.min(FP64_MANTISSA_BITS);
    let mut r_buf = [0i8; MAX_MODULI];
    let mut fault_mask = 0u32;
    let mut corrected_elements = 0usize;

    for i in 0..m {
        for j in 0..n {
            let idx = i * n + j;
            for s in 0..n_mod {
                r_buf[s] = c_slices[s * elems + idx];
            }
            let (is_neg, abs_val, status) = rrns_reconstruct_u256(schedule, &r_buf[..n_mod])?;
            if let RrnsFaultStatus::CorrectedSingleFault { modulus_idx, .. } = status {
                fault_mask |= 1u32 << modulus_idx;
                corrected_elements += 1;
            }
            c_out[idx] = u256_to_f64_scaled(is_neg, abs_val, row_shifts[i] + col_shifts[j]);
        }
    }

    Ok(RrnsMatrixSummary {
        precision_bits: op_bits,
        fault_mask,
        corrected_elements,
    })
}

fn info_operand_bits(schedule: &OzakiSchedule, k_dim: u32) -> Result<u32, Error> {
    if k_dim == 0 {
        return Err(Error::Gsp("ozaki_rns: k_dim must be >= 1"));
    }
    let m_info = schedule.info_product;
    let k_u256 = U256::from_u64(k_dim as u64);
    let mut best = 0u32;
    for p in 1..=64u32 {
        if let Some(req) = k_u256.checked_shl(2 * p + 1) {
            if req < m_info {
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

// ---------------------------------------------------------------------------
// Ampere `QmdV03_00` `DEPENDENT_QMD0` Graph Planner (`0xC7C0` / `SASS_VERSION_SM86`)
// ---------------------------------------------------------------------------

/// Launch configuration for [`build_ozaki_qmd_chain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiQmdConfig {
    /// CTA grid dimensions `(width, height, depth)`.
    pub cta_raster: (u32, u16, u16),
    /// CTA thread-block dimensions `(x, y, z)`.
    pub cta_thread_dim: (u16, u16, u16),
    /// 49-bit GPU VA of the SM86 `IMMA` modular GEMM kernel entry point.
    pub program_gpu_va: u64,
    /// Instruction prefetch size in bytes (clamped to `>= 256` in QMD).
    pub program_prefetch_bytes: u32,
    /// Per-CTA shared memory size in bytes (`>= 0x400`).
    pub shared_memory_bytes: u32,
    /// Per-thread register budget (`0..=511`).
    pub register_count: u16,
    /// 256-byte-aligned 40-bit GPU VA where the QMD ring resides (`qmd[i]` at `base + i * 256`).
    pub qmd_ring_base_va: u64,
    /// Optional 49-bit base GPU VA of per-modulus constant buffer `c[0]` (`0` = unbound).
    pub cbuf0_base_va: u64,
    /// Byte stride between consecutive modulus `c[0]` constant buffers.
    pub cbuf0_stride_bytes: u32,
    /// Size of each `c[0]` constant buffer (16-byte aligned, `<= 131056`).
    pub cbuf0_size_bytes: u32,
    /// 40-bit GPU VA for `RELEASE0` progressive completion semaphore (`sysmembar = true`).
    pub release0_sem_va: u64,
    /// Base payload added before `(i + 1)` on `RELEASE0` (`base + 1 ..= base + len`).
    pub release0_base_payload: u64,
    /// Optional 40-bit GPU VA for `RELEASE1` precision-progress semaphore.
    /// Payload packs `(prefix_signed_bits << 32) | (i + 1)`.
    pub release1_sem_va: Option<u64>,
    /// Optional prefix limit (`<= schedule.len()`) for deadline-truncated launches.
    pub active_slices: Option<usize>,
}

impl OzakiQmdConfig {
    /// Construct a default SM86 `IMMA` GEMM QMD chain configuration for an `m x n` output matrix.
    pub fn for_gemm(
        m: u32,
        n: u32,
        program_gpu_va: u64,
        qmd_ring_base_va: u64,
        release0_sem_va: u64,
    ) -> Self {
        let grid_x = n.max(1).div_ceil(DEFAULT_IMMA_TILE_N);
        let grid_y = m.max(1).div_ceil(DEFAULT_IMMA_TILE_M).min(u16::MAX as u32) as u16;
        Self {
            cta_raster: (grid_x, grid_y, 1),
            cta_thread_dim: (128, 1, 1),
            program_gpu_va,
            program_prefetch_bytes: 1024,
            shared_memory_bytes: 16 * 1024,
            register_count: 64,
            qmd_ring_base_va,
            cbuf0_base_va: 0,
            cbuf0_stride_bytes: 0,
            cbuf0_size_bytes: 0,
            release0_sem_va,
            release0_base_payload: 0,
            release1_sem_va: None,
            active_slices: None,
        }
    }
}

/// Fixed-capacity stack-allocated `QmdV03_00` execution graph (`DEPENDENT_QMD0` chain).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiQmdChain {
    pub qmds: [QmdV03_00; MAX_MODULI],
    pub qmd_gpu_vas: [u64; MAX_MODULI],
    pub moduli: [u8; MAX_MODULI],
    pub len: usize,
}

impl OzakiQmdChain {
    /// Active `QmdV03_00` descriptors in descending modulus launch order.
    #[inline]
    pub fn as_slice(&self) -> &[QmdV03_00] {
        &self.qmds[..self.len]
    }

    /// Serialize all `len` QMD descriptors contiguously into `dst` (256 bytes each).
    /// Returns total bytes written (`len * 256`).
    pub fn write_all_bytes(&self, dst: &mut [u8]) -> Result<usize, Error> {
        let need = self.len * QMD_SIZE;
        if dst.len() < need {
            return Err(Error::BufferTooSmall { need, have: dst.len() });
        }
        for i in 0..self.len {
            self.qmds[i].write_into(&mut dst[i * QMD_SIZE..(i + 1) * QMD_SIZE])?;
        }
        Ok(need)
    }
}

/// Build an ordered hardware `DEPENDENT_QMD0` graph of SM86 (`0xC7C0`) `QmdV03_00`
/// descriptors — one launch per modulus in descending size — with monotonic completion
/// semaphores so deadline-sensitive consumers can stop after any prefix of slices.
pub fn build_ozaki_qmd_chain(
    schedule: &OzakiSchedule,
    cfg: &OzakiQmdConfig,
) -> Result<OzakiQmdChain, Error> {
    let count = cfg.active_slices.unwrap_or(schedule.len);
    if count == 0 || count > schedule.len {
        return Err(Error::Gsp("ozaki_rns: QMD chain active_slices out of range"));
    }
    if (cfg.qmd_ring_base_va & 0xff) != 0 || (cfg.qmd_ring_base_va >> 40) != 0 {
        return Err(Error::Gsp(
            "ozaki_rns: qmd_ring_base_va must be 256-byte aligned and < 1 TiB",
        ));
    }
    let last_qmd_va = cfg
        .qmd_ring_base_va
        .checked_add(((count - 1) as u64) * (QMD_SIZE as u64))
        .ok_or(Error::Gsp("ozaki_rns: QMD ring VA overflow"))?;
    if (last_qmd_va >> 40) != 0 {
        return Err(Error::Gsp("ozaki_rns: QMD ring end VA exceeds 40 bits"));
    }

    let mut qmds = [QmdV03_00::new_sm86(); MAX_MODULI];
    let mut qmd_gpu_vas = [0u64; MAX_MODULI];
    let mut moduli = [0u8; MAX_MODULI];

    for i in 0..count {
        let qmd_va = cfg.qmd_ring_base_va + (i as u64) * (QMD_SIZE as u64);
        qmd_gpu_vas[i] = qmd_va;
        moduli[i] = schedule.moduli[i];

        let mut q = QmdV03_00::new_sm86();
        q.set_cta_raster(cfg.cta_raster.0, cfg.cta_raster.1, cfg.cta_raster.2)
            .set_cta_thread_dim(
                cfg.cta_thread_dim.0,
                cfg.cta_thread_dim.1,
                cfg.cta_thread_dim.2,
            );
        q.set_shared_memory_size(cfg.shared_memory_bytes)?;
        q.set_register_count(cfg.register_count)?;
        q.set_program_address(cfg.program_gpu_va, cfg.program_prefetch_bytes)?;

        if cfg.cbuf0_base_va != 0 {
            let cbuf_va = cfg
                .cbuf0_base_va
                .checked_add((i as u64) * (cfg.cbuf0_stride_bytes as u64))
                .ok_or(Error::Gsp("ozaki_rns: cbuf0 VA overflow"))?;
            q.set_constant_buffer(0, cbuf_va, cfg.cbuf0_size_bytes, true)?;
        }

        let sem0_payload = cfg
            .release0_base_payload
            .checked_add((i as u64) + 1)
            .ok_or(Error::Gsp("ozaki_rns: release0 payload overflow"))?;
        q.set_release0(cfg.release0_sem_va, sem0_payload, true)?;

        if let Some(r1_va) = cfg.release1_sem_va {
            let prefix_bits = schedule.prefix_signed_bits(i + 1)? as u64;
            let sem1_payload = (prefix_bits << 32) | ((i as u64) + 1);
            q.set_release1(r1_va, sem1_payload, true)?;
        }

        if i + 1 < count {
            let next_va = cfg.qmd_ring_base_va + ((i + 1) as u64) * (QMD_SIZE as u64);
            q.set_dependent_qmd0(next_va)?;
        } else {
            q.clear_dependent_qmd0();
        }

        qmds[i] = q;
    }

    Ok(OzakiQmdChain {
        qmds,
        qmd_gpu_vas,
        moduli,
        len: count,
    })
}

// ---------------------------------------------------------------------------
// Helpers: Integer Square Root & Extended GCD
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

fn mod_inverse_i128(a: i128, m: i128) -> Result<i128, Error> {
    if m <= 1 {
        return Err(Error::Gsp("ozaki_rns: modulus must be >= 2"));
    }
    let mut t: i128 = 0;
    let mut new_t: i128 = 1;
    let mut r: i128 = m;
    let mut new_r: i128 = a.rem_euclid(m);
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
        return Err(Error::Gsp("ozaki_rns: moduli are not pairwise coprime"));
    }
    if t < 0 {
        t += m;
    }
    Ok(t)
}

// ---------------------------------------------------------------------------
// Comprehensive Verification Suite
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qmd::SASS_VERSION_SM86;

    fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    fn verify_schedule_certified(sched: &OzakiSchedule, min_info_product: U256) {
        assert!(sched.certify_i32_accumulator());
        assert!(sched.info_product() >= min_info_product);
        assert!(sched.max_accumulator_abs() <= i32::MAX as u128);

        let mods = sched.moduli();
        for i in 0..mods.len() {
            let m_i = mods[i];
            assert!(m_i >= 2 && m_i <= sched.m_max_allowed());
            if i > 0 {
                assert!(m_i < mods[i - 1], "moduli not strictly descending");
            }
            for j in (i + 1)..mods.len() {
                assert_eq!(
                    gcd_u32(m_i as u32, mods[j] as u32),
                    1,
                    "not pairwise coprime: {} and {}",
                    m_i,
                    mods[j]
                );
            }
            let r_max = (m_i as u128) / 2;
            assert!(
                (sched.k_max() as u128) * r_max * r_max <= i32::MAX as u128,
                "i32 IMMA bound violated for m={} k_max={}",
                m_i,
                sched.k_max()
            );

            // Verify precomputed CRT constants (M_i * M_i^{-1} == 1 mod m_i).
            let cof = sched.crt_cofactor(i).unwrap();
            let inv = sched.crt_inv(i).unwrap() as u64;
            let (_, cof_mod) = cof.div_rem_u64(m_i as u64);
            assert_eq!((cof_mod * inv) % (m_i as u64), 1);
        }
    }

    #[test]
    fn certify_schedules_across_k_max_and_fp32_fp64() {
        for &k_max in &[64u32, 512, 4096, 16384] {
            for &bits in &[FP32_MANTISSA_BITS, FP64_MANTISSA_BITS] {
                let sched = solve_int8_schedule(bits, k_max).unwrap();
                let req = (U256::from_u64(k_max as u64)
                    .checked_shl(2 * bits + 1)
                    .unwrap())
                .checked_add(U256::ONE)
                .unwrap();
                verify_schedule_certified(&sched, req);

                // Exact solver must match the precomputed fast-path identically.
                let exact = solve_int8_schedule_exact(
                    PrecisionTarget::MantissaBits(bits),
                    k_max,
                    0,
                )
                .unwrap();
                assert_eq!(sched.moduli(), exact.moduli());
            }
        }

        // Verify tightening bound above k_max = 133_144 (where m_max < 255).
        let big_k = 262_144u32;
        assert_eq!(max_modulus_for_k(big_k).unwrap(), 181);
        let sched_big = solve_int8_schedule(FP32_MANTISSA_BITS, big_k).unwrap();
        let req_big = (U256::from_u64(big_k as u64)
            .checked_shl(2 * FP32_MANTISSA_BITS + 1)
            .unwrap())
        .checked_add(U256::ONE)
        .unwrap();
        verify_schedule_certified(&sched_big, req_big);
        assert!(sched_big.moduli()[0] <= 181);

        // Combinatorial optimum vs naive greedy at exact boundary:
        // 8 moduli greedy max = 255*254*253*251*247*241*239*233 (~63.564 bits)
        // 8 moduli exact max  = 254*253*251*249*247*245*241*239 (~63.602 bits)
        // At p = 24, k = 24576 -> req = 2 * 24576 * 2^48 + 1 (~63.585 bits):
        // Exact solver finds an 8-modulus schedule instead of falling back to 9!
        let edge_sched = solve_int8_schedule(FP32_MANTISSA_BITS, 24_576).unwrap();
        assert_eq!(edge_sched.len(), 8);
        assert!(edge_sched.certify_i32_accumulator());
    }

    #[test]
    fn exact_matrix_multiply_f64_well_conditioned_hdr_negative_nonsquare() {
        // Non-square 3 x 5 x 4 with negative values, cancellation, and extreme dynamic range (1e18 .. 1e-18).
        const M: usize = 3;
        const K: usize = 5;
        const N: usize = 4;

        let a: [f64; M * K] = [
            // Row 0: moderate mixed signs
            1.25, -3.5, 0.75, 4.125, -2.0,
            // Row 1: large scale (~1e18)
            1.5e18, -2.25e18, 0.5e18, 3.75e18, -1.0e18,
            // Row 2: tiny scale (~1e-18) + near-zero
            -1.25e-18, 2.5e-18, 0.0, -3.125e-18, 1.75e-18,
        ];
        let b: [f64; K * N] = [
            // Cols vary across 1e-15 .. 1e15 and negative entries
            2.0, -1.5e15, 3.25e-15, -0.5,
            -4.0, 2.5e15, -1.75e-15, 1.25,
            1.5, 0.75e15, 2.0e-15, -3.5,
            -0.25, -1.25e15, 0.5e-15, 2.75,
            3.0, 3.0e15, -4.25e-15, -1.0,
        ];

        // Ground truth computed in f64 (here values inside rows/cols have clean dyadic/exact ratios).
        let mut c_ref = [0.0f64; M * N];
        for i in 0..M {
            for j in 0..N {
                let mut s = 0.0f64;
                for t in 0..K {
                    s += a[i * K + t] * b[t * N + j];
                }
                c_ref[i * N + j] = s;
            }
        }

        let sched = solve_int8_schedule(FP64_MANTISSA_BITS, 64).unwrap();
        let n_mod = sched.len();

        let mut row_shifts = [0i32; M];
        let mut col_shifts = [0i32; N];
        compute_row_shifts_f64(&a, M, K, FP64_MANTISSA_BITS, &mut row_shifts).unwrap();
        compute_col_shifts_f64(&b, K, N, FP64_MANTISSA_BITS, &mut col_shifts).unwrap();

        let mut a_slices = [0i8; MAX_MODULI * M * K];
        let mut b_slices = [0i8; MAX_MODULI * K * N];
        let mut c_slices = [0i8; MAX_MODULI * M * N];

        encode_f64_row_scaled_slices(&sched, n_mod, &a, M, K, &row_shifts, &mut a_slices).unwrap();
        encode_f64_col_scaled_slices(&sched, n_mod, &b, K, N, &col_shifts, &mut b_slices).unwrap();

        // Certify every encoded residue satisfies |r| <= floor(m_s / 2) <= 127.
        for s in 0..n_mod {
            let half = (sched.moduli()[s] / 2) as i8;
            for &r in &a_slices[s * M * K..(s + 1) * M * K] {
                assert!(r.abs() <= half);
            }
            for &r in &b_slices[s * K * N..(s + 1) * K * N] {
                assert!(r.abs() <= half);
            }
        }

        int8_mod_gemm(&sched, n_mod, M, N, K, &a_slices, &b_slices, &mut c_slices).unwrap();

        let mut c_out = [0.0f64; M * N];
        let achieved_bits = crt_reconstruct_f64_matrix(
            &sched,
            &c_slices,
            n_mod,
            M,
            N,
            K as u32,
            &row_shifts,
            &col_shifts,
            &mut c_out,
        )
        .unwrap();
        assert_eq!(achieved_bits, FP64_MANTISSA_BITS);

        for idx in 0..(M * N) {
            let diff = (c_out[idx] - c_ref[idx]).abs();
            let scale = c_ref[idx].abs().max(1e-300);
            let rel_err = diff / scale;
            assert!(
                rel_err < 1e-14,
                "idx={} got={} ref={} rel_err={}",
                idx,
                c_out[idx],
                c_ref[idx],
                rel_err
            );
        }
    }

    #[test]
    fn exact_integer_dot_product_i128_and_subnormal_f64() {
        let sched = solve_int8_schedule(FP64_MANTISSA_BITS, 64).unwrap();
        let n_mod = sched.len();

        // Large signed 64-bit integer vectors multiplied exactly without float rounding.
        let a_i: [i128; 4] = [1_000_000_000_003, -999_999_999_997, 123_456_789_012, -42];
        let b_i: [i128; 4] = [-777_777_777_779, 888_888_888_883, -555_555_555_551, 999_999_999];
        let expected: i128 = a_i.iter().zip(b_i.iter()).map(|(&x, &y)| x * y).sum();

        let mut a_slices = [0i8; MAX_MODULI * 4];
        let mut b_slices = [0i8; MAX_MODULI * 4];
        let mut c_slices = [0i8; MAX_MODULI];
        encode_i128_slices(&sched, n_mod, &a_i, &mut a_slices).unwrap();
        encode_i128_slices(&sched, n_mod, &b_i, &mut b_slices).unwrap();
        int8_mod_gemm(&sched, n_mod, 1, 1, 4, &a_slices, &b_slices, &mut c_slices).unwrap();

        let rec = crt_reconstruct_i128(&sched, &c_slices[..n_mod], n_mod).unwrap();
        assert_eq!(rec.value, expected);

        // Subnormal f64 round-trip test.
        let sub_a = [1.5e-310f64, -2.25e-310];
        let sub_b = [2.0f64, 4.0];
        let sub_ref = sub_a[0] * sub_b[0] + sub_a[1] * sub_b[1];
        let mut rsh = [0i32; 1];
        let mut csh = [0i32; 1];
        compute_row_shifts_f64(&sub_a, 1, 2, FP64_MANTISSA_BITS, &mut rsh).unwrap();
        compute_col_shifts_f64(&sub_b, 2, 1, FP64_MANTISSA_BITS, &mut csh).unwrap();
        let mut sa = [0i8; MAX_MODULI * 2];
        let mut sb = [0i8; MAX_MODULI * 2];
        let mut sc = [0i8; MAX_MODULI];
        encode_f64_row_scaled_slices(&sched, n_mod, &sub_a, 1, 2, &rsh, &mut sa).unwrap();
        encode_f64_col_scaled_slices(&sched, n_mod, &sub_b, 2, 1, &csh, &mut sb).unwrap();
        int8_mod_gemm(&sched, n_mod, 1, 1, 2, &sa, &sb, &mut sc).unwrap();
        let mut out = [0.0f64; 1];
        crt_reconstruct_f64_matrix(&sched, &sc, n_mod, 1, 1, 2, &rsh, &csh, &mut out).unwrap();
        assert!((out[0] - sub_ref).abs() <= sub_ref.abs() * 1e-14);
    }

    #[test]
    fn progressive_anytime_precision_curve() {
        const M: usize = 4;
        const K: usize = 8;
        const N: usize = 4;

        // Well-conditioned non-trivial values with fractional bits requiring full FP64 to nail.
        let mut a = [0.0f64; M * K];
        let mut b = [0.0f64; K * N];
        for i in 0..M {
            for t in 0..K {
                let sign = if ((i + t) & 1) == 0 { 1.0 } else { -1.0 };
                a[i * K + t] = sign * (1.0 + ((i * 7 + t * 13 + 1) as f64) / 97.0);
            }
        }
        for t in 0..K {
            for j in 0..N {
                let sign = if ((t * 3 + j) & 1) == 0 { 1.0 } else { -1.0 };
                b[t * N + j] = sign * (0.5 + ((t * 11 + j * 5 + 3) as f64) / 89.0);
            }
        }

        let mut c_ref = [0.0f64; M * N];
        for i in 0..M {
            for j in 0..N {
                let mut s = 0.0f64;
                for t in 0..K {
                    s += a[i * K + t] * b[t * N + j];
                }
                c_ref[i * N + j] = s;
            }
        }

        let sched = solve_int8_schedule(FP64_MANTISSA_BITS, K as u32).unwrap();
        let n_mod = sched.len();

        let mut prev_err = f64::INFINITY;
        let mut prev_bits = 0u32;

        // Sweep prefix_len k = 2, 4, 6, ..., n (and include final n if n is odd).
        let mut k = 2usize;
        loop {
            let prefix = k.min(n_mod);
            let op_bits = sched.prefix_operand_bits(prefix, K as u32).unwrap();
            assert!(op_bits > prev_bits, "prefix {} precision did not increase", prefix);

            let mut row_shifts = [0i32; M];
            let mut col_shifts = [0i32; N];
            compute_row_shifts_f64(&a, M, K, op_bits, &mut row_shifts).unwrap();
            compute_col_shifts_f64(&b, K, N, op_bits, &mut col_shifts).unwrap();

            let mut a_slices = [0i8; MAX_MODULI * M * K];
            let mut b_slices = [0i8; MAX_MODULI * K * N];
            let mut c_slices = [0i8; MAX_MODULI * M * N];
            encode_f64_row_scaled_slices(&sched, prefix, &a, M, K, &row_shifts, &mut a_slices)
                .unwrap();
            encode_f64_col_scaled_slices(&sched, prefix, &b, K, N, &col_shifts, &mut b_slices)
                .unwrap();
            int8_mod_gemm(&sched, prefix, M, N, K, &a_slices, &b_slices, &mut c_slices).unwrap();

            let mut c_out = [0.0f64; M * N];
            let got_bits = crt_reconstruct_f64_matrix(
                &sched,
                &c_slices,
                prefix,
                M,
                N,
                K as u32,
                &row_shifts,
                &col_shifts,
                &mut c_out,
            )
            .unwrap();
            assert_eq!(got_bits, op_bits.min(FP64_MANTISSA_BITS));

            let mut max_rel_err = 0.0f64;
            for idx in 0..(M * N) {
                let rel = (c_out[idx] - c_ref[idx]).abs() / c_ref[idx].abs();
                if rel > max_rel_err {
                    max_rel_err = rel;
                }
            }
            assert!(
                max_rel_err < prev_err,
                "error failed to decrease at prefix={}: cur={} prev={}",
                prefix,
                max_rel_err,
                prev_err
            );

            prev_err = max_rel_err;
            prev_bits = op_bits;

            if prefix == n_mod {
                break;
            }
            k = (k + 2).min(n_mod);
        }

        // At full schedule n, we reach FP64 precision.
        assert!(prev_err < 1e-14, "final FP64 rel_err too high: {}", prev_err);
    }

    #[test]
    fn rrns_single_modulus_fault_detection_and_exact_recovery() {
        let sched = solve_int8_schedule_rrns(FP64_MANTISSA_BITS, 64, 2).unwrap();
        let n_mod = sched.len();
        assert_eq!(sched.redundant_count(), 2);
        // Two largest moduli must be the RRNS check moduli.
        assert!(sched.check_moduli()[0] > sched.check_moduli()[1]);
        assert!(sched.check_moduli()[1] > sched.info_moduli()[0]);

        const M: usize = 2;
        const K: usize = 4;
        const N: usize = 2;
        let a: [f64; M * K] = [
            1.125, -2.5, 3.75, -0.25,
            -4.5, 1.75, -2.125, 3.5,
        ];
        let b: [f64; K * N] = [
            2.25, -1.5,
            -3.0, 4.125,
            1.5, -2.75,
            -0.75, 5.5,
        ];
        let mut c_ref = [0.0f64; M * N];
        for i in 0..M {
            for j in 0..N {
                let mut s = 0.0f64;
                for t in 0..K {
                    s += a[i * K + t] * b[t * N + j];
                }
                c_ref[i * N + j] = s;
            }
        }

        let mut row_shifts = [0i32; M];
        let mut col_shifts = [0i32; N];
        compute_row_shifts_f64(&a, M, K, FP64_MANTISSA_BITS, &mut row_shifts).unwrap();
        compute_col_shifts_f64(&b, K, N, FP64_MANTISSA_BITS, &mut col_shifts).unwrap();

        let mut a_slices = [0i8; MAX_MODULI * M * K];
        let mut b_slices = [0i8; MAX_MODULI * K * N];
        let mut c_slices_clean = [0i8; MAX_MODULI * M * N];
        encode_f64_row_scaled_slices(&sched, n_mod, &a, M, K, &row_shifts, &mut a_slices).unwrap();
        encode_f64_col_scaled_slices(&sched, n_mod, &b, K, N, &col_shifts, &mut b_slices).unwrap();
        int8_mod_gemm(&sched, n_mod, M, N, K, &a_slices, &b_slices, &mut c_slices_clean).unwrap();

        // Inject single-slice corruption across check slot (idx=0), middle info slot, and tail slot.
        for &bad_idx in &[0usize, 1, 2, n_mod / 2, n_mod - 1] {
            let mut c_corrupted = c_slices_clean;
            let elems = M * N;
            for idx in 0..elems {
                let orig = c_corrupted[bad_idx * elems + idx];
                // Perturb inside valid centered range by +17 (or flip to non-congruent value).
                let m_i = sched.moduli()[bad_idx];
                c_corrupted[bad_idx * elems + idx] = center_mod_i8((orig as i32) + 17, m_i);
            }

            let mut c_recovered = [0.0f64; M * N];
            let summary = rrns_reconstruct_f64_matrix(
                &sched,
                &c_corrupted,
                M,
                N,
                K as u32,
                &row_shifts,
                &col_shifts,
                &mut c_recovered,
            )
            .unwrap();

            assert_eq!(summary.fault_mask, 1u32 << bad_idx);
            assert_eq!(summary.corrected_elements, elems);
            assert_eq!(summary.precision_bits, FP64_MANTISSA_BITS);

            for idx in 0..elems {
                let rel = (c_recovered[idx] - c_ref[idx]).abs() / c_ref[idx].abs();
                assert!(rel < 1e-14, "bad_idx={} idx={} rel={}", bad_idx, idx, rel);
            }
        }

        // Known-erasure recovery test and 2-fault rejection test on scalar i128.
        let scalar_val: i128 = 123_456_789_012_345_678_901;
        let mut r_scalar = [0i8; MAX_MODULI];
        encode_i128_slices(&sched, n_mod, &[scalar_val], &mut r_scalar).unwrap();
        let clean = rrns_reconstruct_i128(&sched, &r_scalar[..n_mod]).unwrap();
        assert_eq!(clean.value, scalar_val);
        assert_eq!(clean.status, RrnsFaultStatus::Clean);

        // Known erasure (drop slice 3 -> set to garbage and pass dropped_idx=3).
        let mut r_erased = r_scalar;
        r_erased[3] = 0;
        let recovered = rrns_reconstruct_with_erasure_i128(&sched, &r_erased[..n_mod], 3).unwrap();
        assert_eq!(recovered, scalar_val);

        // 2 simultaneous silent corruptions must be rejected as uncorrectable.
        let mut r_two_bad = r_scalar;
        r_two_bad[0] = center_mod_i8((r_two_bad[0] as i32) + 11, sched.moduli()[0]);
        r_two_bad[5] = center_mod_i8((r_two_bad[5] as i32) + 29, sched.moduli()[5]);
        assert!(rrns_reconstruct_i128(&sched, &r_two_bad[..n_mod]).is_err());
    }

    #[test]
    fn qmd_chain_builds_valid_dependent_qmd0_graph_with_semaphores() {
        let sched = solve_int8_schedule(FP64_MANTISSA_BITS, 4096).unwrap();
        let n_mod = sched.len();
        assert_eq!(n_mod, 16);

        let ring_base = 0x0000_0010_0008_0000u64;
        let prog_va = 0x0000_0010_0004_0000u64;
        let sem0_va = 0x0000_0010_0003_2000u64;
        let sem1_va = 0x0000_0010_0003_2010u64;
        let cbuf0_va = 0x0000_0010_0003_0000u64;

        let mut cfg = OzakiQmdConfig::for_gemm(256, 512, prog_va, ring_base, sem0_va);
        cfg.cbuf0_base_va = cbuf0_va;
        cfg.cbuf0_stride_bytes = 256;
        cfg.cbuf0_size_bytes = 256;
        cfg.release1_sem_va = Some(sem1_va);

        let chain = build_ozaki_qmd_chain(&sched, &cfg).unwrap();
        assert_eq!(chain.len, n_mod);

        let mut prev_bits = 0u32;
        for i in 0..n_mod {
            let q = &chain.qmds[i];
            assert_eq!(q.sass_version(), SASS_VERSION_SM86);
            assert_eq!(q.program_address(), prog_va);
            assert_eq!(q.cta_raster(), (8, 4, 1));
            assert_eq!(q.cta_thread_dim(), (128, 1, 1));
            assert_eq!(chain.moduli[i], sched.moduli()[i]);
            assert_eq!(chain.qmd_gpu_vas[i], ring_base + (i as u64) * (QMD_SIZE as u64));

            // Constant buffer binding per modulus.
            let cb = q.constant_buffer(0).unwrap();
            assert!(cb.valid);
            assert!(cb.invalidate);
            assert_eq!(cb.size_bytes, 256);
            assert_eq!(cb.gpu_va, cbuf0_va + (i as u64) * 256);

            // Monotonic non-zero RELEASE0 progress semaphore.
            let r0 = q.release0();
            assert!(r0.enabled);
            assert!(r0.sysmembar);
            assert_eq!(r0.gpu_va, sem0_va);
            assert_eq!(r0.payload, (i as u64) + 1);

            // Monotonic precision metadata on RELEASE1.
            let r1 = q.release1();
            assert!(r1.enabled);
            assert_eq!(r1.gpu_va, sem1_va);
            let packed_bits = (r1.payload >> 32) as u32;
            let slice_num = (r1.payload & 0xffff_ffff) as usize;
            assert_eq!(slice_num, i + 1);
            assert!(packed_bits > prev_bits);
            prev_bits = packed_bits;

            // Hardware DEPENDENT_QMD0 linkage.
            if i + 1 < n_mod {
                assert_eq!(
                    q.dependent_qmd0(),
                    Some(ring_base + ((i + 1) as u64) * (QMD_SIZE as u64))
                );
            } else {
                assert_eq!(q.dependent_qmd0(), None);
            }
        }

        // Verify contiguous 256-byte DMA serialization roundtrip.
        let mut dma_bytes = [0u8; MAX_MODULI * QMD_SIZE];
        let written = chain.write_all_bytes(&mut dma_bytes).unwrap();
        assert_eq!(written, n_mod * QMD_SIZE);
        for i in 0..n_mod {
            let parsed = QmdV03_00::from_bytes(&dma_bytes[i * QMD_SIZE..(i + 1) * QMD_SIZE]).unwrap();
            assert_eq!(parsed, chain.qmds[i]);
        }

        // Verify truncated deadline-bounded QMD chain (`active_slices = Some(8)`).
        cfg.active_slices = Some(8);
        let trunc = build_ozaki_qmd_chain(&sched, &cfg).unwrap();
        assert_eq!(trunc.len, 8);
        assert_eq!(trunc.qmds[6].dependent_qmd0(), Some(ring_base + 7 * QMD_SIZE as u64));
        assert_eq!(trunc.qmds[7].dependent_qmd0(), None);
        assert_eq!(trunc.qmds[7].release0().payload, 8);
    }

    #[test]
    fn rrns_schedule_at_k16384_and_nonsquare_k64_non_dyadic_gemm() {
        // Verify RRNS schedule at k_max = 16384 (16 info + 2 check = 18 moduli <= MAX_MODULI)
        // and verify exact solver matches LUT for r = 2.
        let rrns_16k = solve_int8_schedule_rrns(FP64_MANTISSA_BITS, 16_384, 2).unwrap();
        assert_eq!(rrns_16k.len(), 18);
        assert_eq!(rrns_16k.redundant_count(), 2);
        let req_16k = (U256::from_u64(16_384)
            .checked_shl(2 * FP64_MANTISSA_BITS + 1)
            .unwrap())
        .checked_add(U256::ONE)
        .unwrap();
        verify_schedule_certified(&rrns_16k, req_16k);

        let exact_rrns_16k = solve_int8_schedule_exact(
            PrecisionTarget::MantissaBits(FP64_MANTISSA_BITS),
            16_384,
            2,
        )
        .unwrap();
        assert_eq!(rrns_16k.moduli(), exact_rrns_16k.moduli());

        // Verify 18-QMD RRNS chain fits cleanly inside MAX_MODULI.
        let rrns_cfg = OzakiQmdConfig::for_gemm(
            128,
            128,
            0x0000_0010_0004_0000,
            0x0000_0010_0008_0000,
            0x0000_0010_0003_2000,
        );
        let rrns_chain = build_ozaki_qmd_chain(&rrns_16k, &rrns_cfg).unwrap();
        assert_eq!(rrns_chain.len, 18);
        assert_eq!(rrns_chain.qmds[17].release0().payload, 18);
        assert_eq!(rrns_chain.qmds[17].dependent_qmd0(), None);

        // Non-square 4 x 64 x 3 non-dyadic GEMM with zero row, -0.0, and wide scales.
        const M: usize = 4;
        const K: usize = 64;
        const N: usize = 3;
        let mut a = [0.0f64; M * K];
        let mut b = [0.0f64; K * N];
        for i in 0..M {
            for t in 0..K {
                if i == 2 {
                    a[i * K + t] = if (t & 1) == 0 { 0.0 } else { -0.0 };
                } else {
                    let s = if ((i + t) & 1) == 0 { 1.0 } else { -1.0 };
                    let scale = if i == 1 { 1e12 } else if i == 3 { 1e-12 } else { 1.0 };
                    a[i * K + t] = s * scale * (1.0 + ((t + 1) as f64) / 37.0);
                }
            }
        }
        for t in 0..K {
            for j in 0..N {
                let s = if ((t * 5 + j) & 1) == 0 { 1.0 } else { -1.0 };
                let scale = if j == 0 { 1e-6 } else if j == 2 { 1e9 } else { 1.0 };
                b[t * N + j] = s * scale * (0.75 + ((t + j + 1) as f64) / 41.0);
            }
        }

        let mut c_ref = [0.0f64; M * N];
        for i in 0..M {
            for j in 0..N {
                let mut acc = 0.0f64;
                for t in 0..K {
                    acc += a[i * K + t] * b[t * N + j];
                }
                c_ref[i * N + j] = acc;
            }
        }

        let sched = solve_int8_schedule(FP64_MANTISSA_BITS, K as u32).unwrap();
        let n_mod = sched.len();
        let mut rsh = [0i32; M];
        let mut csh = [0i32; N];
        compute_row_shifts_f64(&a, M, K, FP64_MANTISSA_BITS, &mut rsh).unwrap();
        compute_col_shifts_f64(&b, K, N, FP64_MANTISSA_BITS, &mut csh).unwrap();

        let mut a_slices = [0i8; MAX_MODULI * M * K];
        let mut b_slices = [0i8; MAX_MODULI * K * N];
        let mut c_slices = [0i8; MAX_MODULI * M * N];
        encode_f64_row_scaled_slices(&sched, n_mod, &a, M, K, &rsh, &mut a_slices).unwrap();
        encode_f64_col_scaled_slices(&sched, n_mod, &b, K, N, &csh, &mut b_slices).unwrap();
        int8_mod_gemm(&sched, n_mod, M, N, K, &a_slices, &b_slices, &mut c_slices).unwrap();

        let mut c_out = [0.0f64; M * N];
        crt_reconstruct_f64_matrix(&sched, &c_slices, n_mod, M, N, K as u32, &rsh, &csh, &mut c_out)
            .unwrap();

        for i in 0..M {
            for j in 0..N {
                let idx = i * N + j;
                if i == 2 {
                    assert_eq!(c_out[idx], 0.0);
                } else {
                    let rel = (c_out[idx] - c_ref[idx]).abs() / c_ref[idx].abs();
                    assert!(rel < 1e-13, "i={} j={} rel={}", i, j, rel);
                }
            }
        }
    }
}
