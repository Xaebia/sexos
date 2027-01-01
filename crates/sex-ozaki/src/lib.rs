// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ozaki scheme II: FP64-accurate matrix multiply from INT8 products.
//!
//! Pure math, no GPU code: pick pairwise-coprime moduli <= 255 whose INT8
//! residue products can't overflow an i32 accumulator over K terms, encode
//! scaled f64 matrices into signed residues, run the per-modulus INT8 GEMM
//! (CPU reference here; the GPU runs the same slices), and rebuild the result
//! exactly with CRT/Garner. Optional redundant moduli (RRNS) detect and fix one
//! bad slice.
//!
//! Origin: Gemini's wave-2 `sex-gpu-nv/src/ozaki_rns.rs` (backup branch
//! gemini/wave2-backup-2026-12-18 a4de7fe0a). Its QMD chain planner is left
//! out: GPU launches go through Satin (qmd::build) with Bobbin kernels.
//! Method: Ozaki, Uchino, Imamura, "Ozaki Scheme II: A GEMM-oriented
//! emulation of floating-point matrix multiplication using an integer
//! modular technique" (arXiv:2504.08009). The paper Gemini cited
//! (arXiv:2609.37693) is unverified.
#![no_std]
#![forbid(unsafe_code)]

mod error;
pub use error::Error;

pub const MAX_MODULI: usize = 20;

/// Maximum single RNS modulus fitting signed symmetric `i8` residues `[-127, 127]`.
pub const MAX_MODULUS_U8: u8 = 255;

/// IEEE-754 binary32 (FP32) significand bits (including implicit leading bit).
pub const FP32_MANTISSA_BITS: u32 = 24;

/// IEEE-754 binary64 (FP64) significand bits (including implicit leading bit).
pub const FP64_MANTISSA_BITS: u32 = 53;

/// Default Ampere INT8 `IMMA` CTA tile height (`M`) used by a GPU launch planner.
pub const DEFAULT_IMMA_TILE_M: u32 = 64;

/// Default Ampere INT8 `IMMA` CTA tile width (`N`) used by a GPU launch planner.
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
        if bits >= 256 || self.bit_len() > 256 - bits {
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

    /// Fused `self + rhs * factor` without an intermediate `U256` temporary.
    /// Exact in `u128`: `(2^64-1) + (2^64-1)^2 + (2^64-1) = 2^128 - 1 = u128::MAX`.
    #[inline]
    fn checked_add_mul_u64(self, rhs: Self, factor: u64) -> Option<Self> {
        let f = factor as u128;
        let mut out = [0u64; 4];
        let mut carry: u128 = 0;
        for i in 0..4 {
            let sum = (self.limbs[i] as u128) + (rhs.limbs[i] as u128) * f + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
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

    /// Exact zero-division remainder `self % entry.m` for any `m in 2..=255`.
    #[inline]
    fn rem_u8_entry(self, entry: &ModU8) -> u64 {
        let p64 = entry.pow64_mod as u32;
        let mut rem = if self.limbs[3] != 0 {
            let r = rem_u64_entry(self.limbs[3], entry);
            let r = rem_u32_entry(r * p64 + rem_u64_entry(self.limbs[2], entry), entry);
            let r = rem_u32_entry(r * p64 + rem_u64_entry(self.limbs[1], entry), entry);
            rem_u32_entry(r * p64 + rem_u64_entry(self.limbs[0], entry), entry)
        } else if self.limbs[2] != 0 {
            let r = rem_u64_entry(self.limbs[2], entry);
            let r = rem_u32_entry(r * p64 + rem_u64_entry(self.limbs[1], entry), entry);
            rem_u32_entry(r * p64 + rem_u64_entry(self.limbs[0], entry), entry)
        } else if self.limbs[1] != 0 {
            let r = rem_u64_entry(self.limbs[1], entry);
            rem_u32_entry(r * p64 + rem_u64_entry(self.limbs[0], entry), entry)
        } else {
            rem_u64_entry(self.limbs[0], entry)
        };
        // Defensive clamp-free guarantee: rem is already in 0..entry.m.
        let _ = &mut rem;
        rem as u64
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
            return Err(Error::Invalid("ozaki_rns: modulus count must be in 1..=20"));
        }
        if redundant_count >= moduli.len() {
            return Err(Error::Invalid("ozaki_rns: redundant_count must leave >= 1 info modulus"));
        }
        let m_max_allowed = max_modulus_for_k(k_max)?;

        // Certify descending order, bounds [2, m_max_allowed], i32 IMMA non-overflow,
        // and pairwise coprimality.
        let mut used_mask = 0u64;
        for (i, &m) in moduli.iter().enumerate() {
            if m < 2 || m > m_max_allowed {
                return Err(Error::Invalid("ozaki_rns: modulus exceeds certified IMMA i32 bound"));
            }
            if i > 0 && m >= moduli[i - 1] {
                return Err(Error::Invalid("ozaki_rns: moduli must be strictly descending"));
            }
            let r_max = (m as u128) / 2;
            let acc_bound = (k_max as u128) * r_max * r_max;
            if acc_bound > i32::MAX as u128 {
                return Err(Error::Invalid("ozaki_rns: k_max * (m/2)^2 overflows i32"));
            }
            let pm = PRIME_MASKS[m as usize];
            if (pm & used_mask) != 0 {
                return Err(Error::Invalid("ozaki_rns: moduli are not pairwise coprime"));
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
                .ok_or(Error::Invalid("ozaki_rns: total modulus product exceeds 256 bits"))?;
            prefix_products[i] = running;
        }

        let total = prefix_products[len - 1];
        for i in 0..len {
            let m = mod_arr[i];
            let (cofactor, rem) = total.div_rem_u64(m as u64);
            if rem != 0 {
                return Err(Error::Invalid("ozaki_rns: internal product divisibility error"));
            }
            let (_, cofactor_mod_m) = cofactor.div_rem_u64(m as u64);
            crt_inv[i] = mod_inverse_i128(cofactor_mod_m as i128, m as i128)? as u8;
        }

        let mut info_product = U256::ONE;
        for &m in &mod_arr[redundant_count..len] {
            info_product = info_product
                .checked_mul_u64(m as u64)
                .ok_or(Error::Invalid("ozaki_rns: info product exceeds 256 bits"))?;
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
            return Err(Error::Invalid("ozaki_rns: prefix_len out of range"));
        }
        Ok(self.prefix_products[prefix_len - 1])
    }

    /// Precomputed standard CRT cofactor `M_i = M_total / m_i`.
    pub fn crt_cofactor(&self, idx: usize) -> Result<U256, Error> {
        if idx >= self.len {
            return Err(Error::Invalid("ozaki_rns: modulus index out of range"));
        }
        Ok(self.total_product().div_rem_u64(self.moduli[idx] as u64).0)
    }

    /// Precomputed standard CRT inverse `M_i^{-1} mod m_i`.
    pub fn crt_inv(&self, idx: usize) -> Result<u8, Error> {
        if idx >= self.len {
            return Err(Error::Invalid("ozaki_rns: modulus index out of range"));
        }
        Ok(self.crt_inv[idx])
    }

    /// Precomputed Garner mixed-radix inverse `(prod_{j < idx} m_j)^{-1} mod m_idx`.
    pub fn garner_inv(&self, idx: usize) -> Result<u8, Error> {
        if idx >= self.len {
            return Err(Error::Invalid("ozaki_rns: modulus index out of range"));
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
            return Err(Error::Invalid("ozaki_rns: k_dim must be >= 1"));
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
        return Err(Error::Invalid("ozaki_rns: k_max must be >= 1"));
    }
    let per_term_budget = (i32::MAX as u64) / (k_max as u64);
    if per_term_budget == 0 {
        return Err(Error::Invalid("ozaki_rns: k_max exceeds i32 accumulator capacity"));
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
                return Err(Error::Invalid("ozaki_rns: mantissa bits must be in 1..=120"));
            }
            let k_u = U256::from_u64(k_max as u64);
            let two_max = k_u
                .checked_shl(2 * bits + 1)
                .ok_or(Error::Invalid("ozaki_rns: target product exceeds 256 bits"))?;
            two_max
                .checked_add(U256::ONE)
                .ok_or(Error::Invalid("ozaki_rns: target product exceeds 256 bits"))
        }
        PrecisionTarget::DynamicRangeBits(bits) => {
            if bits == 0 || bits > 255 {
                return Err(Error::Invalid("ozaki_rns: dynamic range bits must be in 1..=255"));
            }
            U256::ONE
                .checked_shl(bits)
                .ok_or(Error::Invalid("ozaki_rns: dynamic range exceeds 256 bits"))
        }
        PrecisionTarget::MaxAbsProduct(max_abs) => {
            let two_max = max_abs
                .shl1()
                .ok_or(Error::Invalid("ozaki_rns: max_abs_product exceeds 255 bits"))?;
            two_max
                .checked_add(U256::ONE)
                .ok_or(Error::Invalid("ozaki_rns: required modulus exceeds 256 bits"))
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
            return Err(Error::Invalid(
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
            return Err(Error::Invalid(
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

    Err(Error::Invalid(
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
// Zero-Division Const Barrett Table (`MOD_U8_TABLE`) for Moduli `2..=255`
// ---------------------------------------------------------------------------

/// 16-byte precomputed zero-division reduction constants for a single `u8` modulus.
///
/// Exactness proofs (for every `m in 2..=255`):
/// - `magic32 = floor(2^32 / m)`: write `magic32 * m = 2^32 - d` with `0 <= d < m`.
///   For any `x <= 2^32 + 253`, `x * magic32 <= (2^32 + 253) * 2^31 < 2^64` and
///   `0 <= x * d < m * 2^32`, so `q = (x * magic32) >> 32` satisfies
///   `floor(x / m) - 1 <= q <= floor(x / m)`. Thus `r = x - q * m` lies in `0..2*m`
///   and a single conditional subtraction `if r >= m { r -= m }` yields exact `x % m`.
/// - `magic64 = floor(2^64 / m)`: identically, for any `x: u64`,
///   `q = ((x as u128 * magic64 as u128) >> 64) as u64` satisfies
///   `floor(x / m) - 1 <= q <= floor(x / m)`, so one conditional subtract yields exact `x % m`.
/// - `bias_off = (m - (2^31 % m)) % m`: `bias = 2^31 + bias_off` is divisible by `m` and
///   maps every `val: i32` to `x = (val as i64 + bias as i64) as u64 in 0..=2^32 + m - 2`.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct ModU8 {
    magic64: u64,
    magic32: u32,
    magic_s31: i32,
    m: u8,
    half: u8,
    pow64_mod: u8,
    pow30_mod: u8,
    bias54_off: u8,
    bias63_off: u8,
    _pad: [u8; 10],
}

const fn build_mod_u8_table() -> [ModU8; 256] {
    let mut table = [ModU8 {
        magic64: 0,
        magic32: 0,
        magic_s31: 0,
        m: 0,
        half: 0,
        pow64_mod: 0,
        pow30_mod: 0,
        bias54_off: 0,
        bias63_off: 0,
        _pad: [0; 10],
    }; 256];
    let mut m = 2usize;
    while m < 256 {
        let m64 = m as u64;
        let m128 = m as u128;
        let magic32 = ((1u64 << 32) / m64) as u32;
        let magic64 = ((1u128 << 64) / m128) as u64;
        let magic_s31 = (((1i64 << 31) + ((m64 as i64) / 2)) / (m64 as i64)) as i32;
        let pow64_mod = ((1u128 << 64) % m128) as u8;
        let pow30_mod = ((1u64 << 30) % m64) as u8;
        let rem_2p54 = ((1u64 << 54) % m64) as u8;
        let bias54_off = if rem_2p54 == 0 {
            0
        } else {
            (m as u8) - rem_2p54
        };
        let rem_2p63 = ((1u64 << 63) % m64) as u8;
        let bias63_off = if rem_2p63 == 0 {
            0
        } else {
            (m as u8) - rem_2p63
        };
        table[m] = ModU8 {
            magic64,
            magic32,
            magic_s31,
            m: m as u8,
            half: (m / 2) as u8,
            pow64_mod,
            pow30_mod,
            bias54_off,
            bias63_off,
            _pad: [0; 10],
        };
        m += 1;
    }
    table
}

static MOD_U8_TABLE: [ModU8; 256] = build_mod_u8_table();

/// Exact zero-division `x % entry.m` for any `x: u32` and `entry.m in 2..=255`.
#[inline(always)]
fn rem_u32_entry(x: u32, entry: &ModU8) -> u32 {
    let m = entry.m as u32;
    let q = (((x as u64) * (entry.magic32 as u64)) >> 32) as u32;
    let mut r = x.wrapping_sub(q.wrapping_mul(m));
    if r >= m {
        r -= m;
    }
    r
}

/// Exact zero-division `x % entry.m` for any `x: u64` and `entry.m in 2..=255`.
#[inline(always)]
fn rem_u64_entry(x: u64, entry: &ModU8) -> u32 {
    let m = entry.m as u64;
    let q = (((x as u128) * (entry.magic64 as u128)) >> 64) as u64;
    let mut r = (x.wrapping_sub(q.wrapping_mul(m))) as u32;
    let m32 = entry.m as u32;
    if r >= m32 {
        r -= m32;
    }
    r
}

/// Exact zero-division `val.rem_euclid(entry.m as i32)` for any `val: i32` and `entry.m in 2..=255`.
///
/// Uses rounded 31-bit signed Barrett (`magic_s31 = round(2^31 / m)`):
/// `|magic_s31 * m - 2^31| < m / 2` (exact `0` for powers of 2), so
/// `|q - val / m| < 1` strictly and `r = val - q * m` lies strictly in `(-(m-1), m-1)`.
#[inline(always)]
fn rem_euclid_i32_entry(val: i32, entry: &ModU8) -> u32 {
    let m = entry.m as i32;
    let q = (((val as i64) * (entry.magic_s31 as i64) + (1i64 << 30)) >> 31) as i32;
    let mut r = val.wrapping_sub(q.wrapping_mul(m));
    if r < 0 {
        r += m;
    }
    r as u32
}

/// Exact zero-division centered residue for any `val: i32` and `entry.m in 2..=255`.
/// Pure 32x32->64 widening multiply autovectorizes cleanly across 4-lane NEON / 8-lane AVX2.
#[inline(always)]
fn center_mod_i8_entry(val: i32, entry: &ModU8) -> i8 {
    let m = entry.m as i32;
    let half = entry.half as i32;
    let q = (((val as i64) * (entry.magic_s31 as i64) + (1i64 << 30)) >> 31) as i32;
    let mut r = val.wrapping_sub(q.wrapping_mul(m));
    if r > half {
        r -= m;
    } else if r <= half - m {
        r += m;
    }
    r as i8
}

/// Exact zero-division centered residue for `|val| <= 2^54` using pure 32-bit Barrett
/// (splits biased unsigned value at bit 30 so inner encoder loops autovectorize in NEON/AVX2).
#[inline(always)]
fn center_mod_i64_54_entry(val: i64, entry: &ModU8) -> i8 {
    let x = (val + (1i64 << 54) + (entry.bias54_off as i64)) as u64;
    let hi = (x >> 30) as u32;
    let lo = (x as u32) & 0x3FFF_FFFF;
    let r_hi = rem_u32_entry(hi, entry);
    let mut r = rem_u32_entry(r_hi * (entry.pow30_mod as u32) + lo, entry);
    let m = entry.m as u32;
    if r > entry.half as u32 {
        r = r.wrapping_sub(m);
    }
    r as i8
}

/// Exact zero-division centered residue for any `val: i64` (`i64::MIN..=i64::MAX`)
/// via bijective `val ^ (1<<63)` shift and single `umulh`.
#[inline(always)]
fn center_mod_i64_full_entry(val: i64, entry: &ModU8) -> i8 {
    let x = (val as u64) ^ (1u64 << 63);
    let m = entry.m as u32;
    let mut r = rem_u64_entry(x, entry) + (entry.bias63_off as u32);
    if r >= m {
        r -= m;
    }
    if r > entry.half as u32 {
        r = r.wrapping_sub(m);
    }
    r as i8
}

/// Exact zero-division centered residue for any `val: i128` and `entry.m in 2..=255`.
#[inline(always)]
fn center_mod_i128_entry(val: i128, entry: &ModU8) -> i8 {
    let mag = val.unsigned_abs();
    let hi = (mag >> 64) as u64;
    let lo = mag as u64;
    let r_mag = if hi == 0 {
        rem_u64_entry(lo, entry)
    } else {
        let r_hi = rem_u64_entry(hi, entry);
        let r_lo = rem_u64_entry(lo, entry);
        rem_u32_entry(r_hi * (entry.pow64_mod as u32) + r_lo, entry)
    };
    let m = entry.m as u32;
    let mut r = if val < 0 && r_mag != 0 {
        m - r_mag
    } else {
        r_mag
    };
    if r > entry.half as u32 {
        r = r.wrapping_sub(m);
    }
    r as i8
}

/// Branchless Euclidean remainder `(r as i32).rem_euclid(m as i32)` when `m >= 128`.
/// Since `-128 <= r <= 127` and `m >= 128`, `r < 0` implies `0 <= r + m < m`.
#[inline(always)]
fn i8_rem_euclid_ge128(r: i8, m: u8) -> u64 {
    let ri = r as i32;
    let mask = ri >> 31;
    (ri + ((m as i32) & mask)) as u64
}

// ---------------------------------------------------------------------------
// Pure-Integer IEEE-754 f64 Scaling, Residue Encoding, & IMMA Modular GEMM
// ---------------------------------------------------------------------------

/// Reduce a signed `i32` into symmetric centered INT8 residue `r in [-127, 127]`
/// with `|r| <= floor(modulus / 2)`.
#[inline]
pub fn center_mod_i8(val: i32, modulus: u8) -> i8 {
    if modulus <= 1 {
        if modulus == 1 {
            return 0;
        }
        // Preserve identical divide-by-zero panic semantics for modulus == 0.
        return val.rem_euclid(0) as i8;
    }
    center_mod_i8_entry(val, &MOD_U8_TABLE[modulus as usize])
}

/// Reduce a signed `i128` into symmetric centered INT8 residue `r in [-127, 127]`
/// with `|r| <= floor(modulus / 2)`.
#[inline]
pub fn center_mod_i128(val: i128, modulus: u8) -> i8 {
    if modulus <= 1 {
        if modulus == 1 {
            return 0;
        }
        return val.rem_euclid(0) as i8;
    }
    center_mod_i128_entry(val, &MOD_U8_TABLE[modulus as usize])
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
        return Err(Error::Invalid("ozaki_rns: non-finite f64 input (NaN/Inf)"));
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
    let p2 = (parts.exp - 52).checked_add(shift).ok_or(Error::Invalid(
        "ozaki_rns: exponent shift overflow",
    ))?;
    let mag: u128 = if p2 >= 0 {
        if p2 > 74 {
            return Err(Error::Invalid("ozaki_rns: scaled f64 exceeds i128"));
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
    let msb = (bits - 1) as i64;
    let mut exp = msb - (shift_sum as i64);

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
    let shift_to_sub_ulp = 1074i64 - (shift_sum as i64);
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

/// Fast-path `u128` specialization of [`u256_to_f64_scaled`], bit-exact for all `u128` magnitudes.
#[inline]
fn u128_to_f64_scaled(is_neg: bool, abs_val: u128, shift_sum: i32) -> f64 {
    if abs_val == 0 {
        return 0.0;
    }
    let sign_bit: u64 = if is_neg { 1u64 << 63 } else { 0 };
    let msb = (127 - abs_val.leading_zeros()) as i64;
    let mut exp = msb - (shift_sum as i64);

    if exp > 1023 {
        return f64::from_bits(sign_bit | (0x7ffu64 << 52));
    }

    if exp >= -1022 {
        let mut sig: u64 = if msb <= 52 {
            (abs_val as u64) << (52 - msb)
        } else {
            let drop = (msb - 52) as u32;
            let mut q = (abs_val >> drop) as u64;
            let rem = abs_val & ((1u128 << drop) - 1);
            let half = 1u128 << (drop - 1);
            if rem > half || (rem == half && (q & 1) == 1) {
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

    if exp < -1075 {
        return f64::from_bits(sign_bit);
    }
    let shift_to_sub_ulp = 1074i64 - (shift_sum as i64);
    let mant: u64 = if shift_to_sub_ulp >= 0 {
        let sh = shift_to_sub_ulp as u32;
        if sh >= 64 {
            return f64::from_bits(sign_bit);
        }
        (abs_val as u64) << sh
    } else {
        let drop = (-shift_to_sub_ulp) as u32;
        if drop > 128 {
            return f64::from_bits(sign_bit);
        } else if drop == 128 {
            if abs_val > (1u128 << 127) {
                1
            } else {
                0
            }
        } else {
            let mut q = (abs_val >> drop) as u64;
            let rem = abs_val & ((1u128 << drop) - 1);
            let half = 1u128 << (drop - 1);
            if rem > half || (rem == half && (q & 1) == 1) {
                q += 1;
            }
            q
        }
    };
    if mant == 0 {
        return f64::from_bits(sign_bit);
    }
    if mant >= (1u64 << 52) {
        return f64::from_bits(sign_bit | (1u64 << 52) | (mant & ((1u64 << 52) - 1)));
    }
    f64::from_bits(sign_bit | mant)
}

#[inline]
fn shift_from_max_abs_bits(max_abs: u64, p_target: i32) -> Result<i32, Error> {
    if max_abs >= 0x7ff0_0000_0000_0000 {
        return Err(Error::Invalid("ozaki_rns: non-finite f64 input (NaN/Inf)"));
    }
    if max_abs == 0 {
        return Ok(0);
    }
    let biased_exp = (max_abs >> 52) as u32;
    let max_exp = if biased_exp == 0 {
        let lz = max_abs.leading_zeros() - 11;
        -1022 - (lz as i32)
    } else {
        (biased_exp as i32) - 1023
    };
    Ok(p_target - max_exp)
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
        return Err(Error::Invalid("ozaki_rns: precision_bits must be in 1..=120"));
    }
    let elems = m
        .checked_mul(k)
        .ok_or(Error::Invalid("ozaki_rns: matrix dimension overflow"))?;
    if a.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: a.len() });
    }
    if shifts_out.len() < m {
        return Err(Error::BufferTooSmall { need: m, have: shifts_out.len() });
    }
    let p_target = (precision_bits as i32) - 1;
    for i in 0..m {
        let mut max_abs = 0u64;
        for &v in &a[i * k..(i + 1) * k] {
            let abs = v.to_bits() & 0x7fff_ffff_ffff_ffff;
            if abs > max_abs {
                max_abs = abs;
            }
        }
        shifts_out[i] = shift_from_max_abs_bits(max_abs, p_target)?;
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
        return Err(Error::Invalid("ozaki_rns: precision_bits must be in 1..=120"));
    }
    let elems = k
        .checked_mul(n)
        .ok_or(Error::Invalid("ozaki_rns: matrix dimension overflow"))?;
    if b.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: b.len() });
    }
    if shifts_out.len() < n {
        return Err(Error::BufferTooSmall { need: n, have: shifts_out.len() });
    }
    let p_target = (precision_bits as i32) - 1;
    if k == 0 {
        shifts_out[..n].fill(0);
        return Ok(());
    }
    // Row-major tiled scan across 64-column strips so every read of `b` is contiguous.
    const COL_STRIP: usize = 64;
    let mut jb = 0usize;
    while jb < n {
        let strip = (n - jb).min(COL_STRIP);
        let mut max_abs = [0u64; COL_STRIP];
        for t in 0..k {
            let row = &b[t * n + jb..t * n + jb + strip];
            for j in 0..strip {
                let abs = row[j].to_bits() & 0x7fff_ffff_ffff_ffff;
                if abs > max_abs[j] {
                    max_abs[j] = abs;
                }
            }
        }
        for j in 0..strip {
            shifts_out[jb + j] = shift_from_max_abs_bits(max_abs[j], p_target)?;
        }
        jb += COL_STRIP;
    }
    Ok(())
}

/// Compute a single matrix-wide binary exponent shift for `mat`.
pub fn compute_global_shift_f64(mat: &[f64], precision_bits: u32) -> Result<i32, Error> {
    if precision_bits == 0 || precision_bits > 120 {
        return Err(Error::Invalid("ozaki_rns: precision_bits must be in 1..=120"));
    }
    let mut max_abs = 0u64;
    for &v in mat {
        let abs = v.to_bits() & 0x7fff_ffff_ffff_ffff;
        if abs > max_abs {
            max_abs = abs;
        }
    }
    shift_from_max_abs_bits(max_abs, (precision_bits as i32) - 1)
}

const ENC_TILE: usize = 64;

/// Encode a tile of `len <= ENC_TILE` signed `i64` values (with `|v| <= 2^54` when `fits_54`)
/// into `active_slices` contiguous slice segments.
#[inline]
fn encode_i64_tile(
    schedule: &OzakiSchedule,
    active_slices: usize,
    vals64: &[i64],
    fits_54: bool,
    elems: usize,
    base: usize,
    slices_out: &mut [i8],
) {
    let len = vals64.len();
    if fits_54 {
        for s in 0..active_slices {
            let entry = &MOD_U8_TABLE[schedule.moduli[s] as usize];
            let dst = &mut slices_out[s * elems + base..s * elems + base + len];
            for i in 0..len {
                dst[i] = center_mod_i64_54_entry(vals64[i], entry);
            }
        }
    } else {
        for s in 0..active_slices {
            let entry = &MOD_U8_TABLE[schedule.moduli[s] as usize];
            let dst = &mut slices_out[s * elems + base..s * elems + base + len];
            for i in 0..len {
                dst[i] = center_mod_i64_full_entry(vals64[i], entry);
            }
        }
    }
}

/// Fast-path `f64 * 2^shift` rounded to nearest-even `i64` when `|result| <= 2^62`;
/// returns `Ok(None)` if the value needs full `i128` range (e.g., `precision_bits > 62`).
#[inline]
fn f64_to_scaled_i64_try(val: f64, shift: i32) -> Result<Option<i64>, Error> {
    let bits = val.to_bits();
    let is_neg = (bits >> 63) != 0;
    let biased_exp = ((bits >> 52) & 0x7ff) as u32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased_exp == 0x7ff {
        return Err(Error::Invalid("ozaki_rns: non-finite f64 input (NaN/Inf)"));
    }
    let (sig, exp) = if biased_exp == 0 {
        if frac == 0 {
            return Ok(Some(0));
        }
        let lz = frac.leading_zeros() - 11;
        (frac << lz, -1022 - (lz as i32))
    } else {
        ((1u64 << 52) | frac, (biased_exp as i32) - 1023)
    };
    let p2 = (exp - 52)
        .checked_add(shift)
        .ok_or(Error::Invalid("ozaki_rns: exponent shift overflow"))?;
    let mag: u64 = if p2 >= 0 {
        if p2 > 9 {
            return Ok(None);
        }
        sig << (p2 as u32)
    } else {
        let sh = (-p2) as u32;
        if sh >= 54 {
            0
        } else {
            let q = sig >> sh;
            let rem = sig & ((1u64 << sh) - 1);
            let half = 1u64 << (sh - 1);
            q + ((rem > half || (rem == half && (q & 1) == 1)) as u64)
        }
    };
    let signed = if is_neg { -(mag as i64) } else { mag as i64 };
    Ok(Some(signed))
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
        return Err(Error::Invalid("ozaki_rns: active_slices out of range"));
    }
    let n_elem = values.len();
    let need = active_slices
        .checked_mul(n_elem)
        .ok_or(Error::Invalid("ozaki_rns: buffer size overflow"))?;
    if out_slices.len() < need {
        return Err(Error::BufferTooSmall { need, have: out_slices.len() });
    }
    let mut vals64 = [0i64; ENC_TILE];
    let mut base = 0usize;
    while base < n_elem {
        let len = (n_elem - base).min(ENC_TILE);
        let tile = &values[base..base + len];
        let mut all_i64 = true;
        let mut all_54 = true;
        for i in 0..len {
            let v = tile[i];
            let v64 = v as i64;
            if (v64 as i128) != v {
                all_i64 = false;
                break;
            }
            vals64[i] = v64;
            if v.unsigned_abs() > (1u128 << 54) {
                all_54 = false;
            }
        }
        if all_i64 {
            encode_i64_tile(
                schedule,
                active_slices,
                &vals64[..len],
                all_54,
                n_elem,
                base,
                out_slices,
            );
        } else {
            for s in 0..active_slices {
                let entry = &MOD_U8_TABLE[schedule.moduli[s] as usize];
                let dst = &mut out_slices[s * n_elem + base..s * n_elem + base + len];
                for i in 0..len {
                    dst[i] = center_mod_i128_entry(tile[i], entry);
                }
            }
        }
        base += len;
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
        return Err(Error::Invalid("ozaki_rns: active_slices out of range"));
    }
    let elems = m
        .checked_mul(k)
        .ok_or(Error::Invalid("ozaki_rns: matrix dimension overflow"))?;
    if a.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: a.len() });
    }
    if row_shifts.len() < m {
        return Err(Error::BufferTooSmall { need: m, have: row_shifts.len() });
    }
    let need = active_slices
        .checked_mul(elems)
        .ok_or(Error::Invalid("ozaki_rns: slice buffer overflow"))?;
    if slices_out.len() < need {
        return Err(Error::BufferTooSmall { need, have: slices_out.len() });
    }

    let mut vals64 = [0i64; ENC_TILE];
    let mut vals128 = [0i128; ENC_TILE];
    for i in 0..m {
        let sh = row_shifts[i];
        let row_base = i * k;
        let mut t = 0usize;
        while t < k {
            let len = (k - t).min(ENC_TILE);
            let mut all_i64 = true;
            let mut all_54 = true;
            for j in 0..len {
                match f64_to_scaled_i64_try(a[row_base + t + j], sh)? {
                    Some(v) => {
                        vals64[j] = v;
                        if v.unsigned_abs() > (1u64 << 54) {
                            all_54 = false;
                        }
                    }
                    None => {
                        all_i64 = false;
                        break;
                    }
                }
            }
            if all_i64 {
                encode_i64_tile(
                    schedule,
                    active_slices,
                    &vals64[..len],
                    all_54,
                    elems,
                    row_base + t,
                    slices_out,
                );
            } else {
                for j in 0..len {
                    vals128[j] = f64_to_scaled_i128(a[row_base + t + j], sh)?;
                }
                for s in 0..active_slices {
                    let entry = &MOD_U8_TABLE[schedule.moduli[s] as usize];
                    let dst = &mut slices_out[s * elems + row_base + t..s * elems + row_base + t + len];
                    for j in 0..len {
                        dst[j] = center_mod_i128_entry(vals128[j], entry);
                    }
                }
            }
            t += len;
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
        return Err(Error::Invalid("ozaki_rns: active_slices out of range"));
    }
    let elems = k
        .checked_mul(n)
        .ok_or(Error::Invalid("ozaki_rns: matrix dimension overflow"))?;
    if b.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: b.len() });
    }
    if col_shifts.len() < n {
        return Err(Error::BufferTooSmall { need: n, have: col_shifts.len() });
    }
    let need = active_slices
        .checked_mul(elems)
        .ok_or(Error::Invalid("ozaki_rns: slice buffer overflow"))?;
    if slices_out.len() < need {
        return Err(Error::BufferTooSmall { need, have: slices_out.len() });
    }

    let mut vals64 = [0i64; ENC_TILE];
    let mut vals128 = [0i128; ENC_TILE];
    for t in 0..k {
        let row_base = t * n;
        let mut jb = 0usize;
        while jb < n {
            let len = (n - jb).min(ENC_TILE);
            let mut all_i64 = true;
            let mut all_54 = true;
            for j in 0..len {
                match f64_to_scaled_i64_try(b[row_base + jb + j], col_shifts[jb + j])? {
                    Some(v) => {
                        vals64[j] = v;
                        if v.unsigned_abs() > (1u64 << 54) {
                            all_54 = false;
                        }
                    }
                    None => {
                        all_i64 = false;
                        break;
                    }
                }
            }
            if all_i64 {
                encode_i64_tile(
                    schedule,
                    active_slices,
                    &vals64[..len],
                    all_54,
                    elems,
                    row_base + jb,
                    slices_out,
                );
            } else {
                for j in 0..len {
                    vals128[j] = f64_to_scaled_i128(b[row_base + jb + j], col_shifts[jb + j])?;
                }
                for s in 0..active_slices {
                    let entry = &MOD_U8_TABLE[schedule.moduli[s] as usize];
                    let dst = &mut slices_out[s * elems + row_base + jb..s * elems + row_base + jb + len];
                    for j in 0..len {
                        dst[j] = center_mod_i128_entry(vals128[j], entry);
                    }
                }
            }
            jb += len;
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
        return Err(Error::Invalid("ozaki_rns: active_slices out of range"));
    }
    let elems = mat.len();
    let need = active_slices
        .checked_mul(elems)
        .ok_or(Error::Invalid("ozaki_rns: slice buffer overflow"))?;
    if slices_out.len() < need {
        return Err(Error::BufferTooSmall { need, have: slices_out.len() });
    }
    let mut vals64 = [0i64; ENC_TILE];
    let mut vals128 = [0i128; ENC_TILE];
    let mut base = 0usize;
    while base < elems {
        let len = (elems - base).min(ENC_TILE);
        let mut all_i64 = true;
        let mut all_54 = true;
        for j in 0..len {
            match f64_to_scaled_i64_try(mat[base + j], global_shift)? {
                Some(v) => {
                    vals64[j] = v;
                    if v.unsigned_abs() > (1u64 << 54) {
                        all_54 = false;
                    }
                }
                None => {
                    all_i64 = false;
                    break;
                }
            }
        }
        if all_i64 {
            encode_i64_tile(
                schedule,
                active_slices,
                &vals64[..len],
                all_54,
                elems,
                base,
                slices_out,
            );
        } else {
            for j in 0..len {
                vals128[j] = f64_to_scaled_i128(mat[base + j], global_shift)?;
            }
            for s in 0..active_slices {
                let entry = &MOD_U8_TABLE[schedule.moduli[s] as usize];
                let dst = &mut slices_out[s * elems + base..s * elems + base + len];
                for j in 0..len {
                    dst[j] = center_mod_i128_entry(vals128[j], entry);
                }
            }
        }
        base += len;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Cache-Blocked Packed-B SDOT-Autovectorizable INT8 Modular GEMM Kernel
// ---------------------------------------------------------------------------

const GEMM_MC: usize = 64;
const GEMM_NC: usize = 16;
const GEMM_KC: usize = 256;

/// Maximum inner dimension `k` where the sum of `k` arbitrary `i8 * i8` products
/// (`|prod| <= 128 * 128 = 16_384`) cannot overflow `i32` in any accumulation order.
const SAFE_ANY_I8_K: usize = (i32::MAX as usize) / (128 * 128);

/// Pack `B[kb..kb+k_len, jb..jb+n_len]` transposed into `b_pack[0..n_pad][0..k_len]`,
/// zero-padding `n_len..n_pad` (next multiple of 4) so all micro-kernels process full 4-col groups.
fn pack_b_panel<const NC: usize>(
    b: &[i8],
    n: usize,
    kb: usize,
    k_len: usize,
    jb: usize,
    n_len: usize,
    b_pack: &mut [[i8; GEMM_KC]; NC],
) {
    let n_pad = (n_len + 3) & !3;

    if n_len == NC {
        for t in 0..k_len {
            let src = &b[(kb + t) * n + jb..(kb + t) * n + jb + NC];
            for jc in 0..NC {
                b_pack[jc][t] = src[jc];
            }
        }
    } else {
        for t in 0..k_len {
            let src = &b[(kb + t) * n + jb..(kb + t) * n + jb + n_len];
            for jc in 0..n_len {
                b_pack[jc][t] = src[jc];
            }
        }
        for row in &mut b_pack[n_len..n_pad] {
            row[..k_len].fill(0);
        }
    }
}

/// `4x4` SDOT-autovectorizable dot-product micro-kernel: computes 4 contiguous rows of `A`
/// against 4 contiguous packed columns of `B` over `len` elements.
///
/// The clean equal-length `0..len` wrapping-add reduction lowers on AArch64 (`+dotprod`)
/// directly into 8×`ldr q` + 16×`sdot.4s` per 16-byte K-step with zero register spills.
#[inline]
fn dot_4x4(
    a0: &[i8],
    a1: &[i8],
    a2: &[i8],
    a3: &[i8],
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    b3: &[i8],
    len: usize,
) -> [[i32; 4]; 4] {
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

        c00 = c00.wrapping_add(x0 * y0);
        c01 = c01.wrapping_add(x0 * y1);
        c02 = c02.wrapping_add(x0 * y2);
        c03 = c03.wrapping_add(x0 * y3);

        c10 = c10.wrapping_add(x1 * y0);
        c11 = c11.wrapping_add(x1 * y1);
        c12 = c12.wrapping_add(x1 * y2);
        c13 = c13.wrapping_add(x1 * y3);

        c20 = c20.wrapping_add(x2 * y0);
        c21 = c21.wrapping_add(x2 * y1);
        c22 = c22.wrapping_add(x2 * y2);
        c23 = c23.wrapping_add(x2 * y3);

        c30 = c30.wrapping_add(x3 * y0);
        c31 = c31.wrapping_add(x3 * y1);
        c32 = c32.wrapping_add(x3 * y2);
        c33 = c33.wrapping_add(x3 * y3);
    }

    [
        [c00, c01, c02, c03],
        [c10, c11, c12, c13],
        [c20, c21, c22, c23],
        [c30, c31, c32, c33],
    ]
}

/// `2x4` SDOT-autovectorizable dot-product micro-kernel for `m % 4` row tails.
#[inline]
fn dot_2x4(
    a0: &[i8],
    a1: &[i8],
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    b3: &[i8],
    len: usize,
) -> [[i32; 4]; 2] {
    let a0 = &a0[..len];
    let a1 = &a1[..len];
    let b0 = &b0[..len];
    let b1 = &b1[..len];
    let b2 = &b2[..len];
    let b3 = &b3[..len];

    let (mut c00, mut c01, mut c02, mut c03) = (0i32, 0i32, 0i32, 0i32);
    let (mut c10, mut c11, mut c12, mut c13) = (0i32, 0i32, 0i32, 0i32);

    for t in 0..len {
        let x0 = a0[t] as i32;
        let x1 = a1[t] as i32;
        let y0 = b0[t] as i32;
        let y1 = b1[t] as i32;
        let y2 = b2[t] as i32;
        let y3 = b3[t] as i32;

        c00 = c00.wrapping_add(x0 * y0);
        c01 = c01.wrapping_add(x0 * y1);
        c02 = c02.wrapping_add(x0 * y2);
        c03 = c03.wrapping_add(x0 * y3);

        c10 = c10.wrapping_add(x1 * y0);
        c11 = c11.wrapping_add(x1 * y1);
        c12 = c12.wrapping_add(x1 * y2);
        c13 = c13.wrapping_add(x1 * y3);
    }

    [[c00, c01, c02, c03], [c10, c11, c12, c13]]
}

/// `1x4` SDOT-autovectorizable dot-product micro-kernel for odd `m % 2` row tail.
#[inline]
fn dot_1x4(
    a0: &[i8],
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    b3: &[i8],
    len: usize,
) -> [i32; 4] {
    let a0 = &a0[..len];
    let b0 = &b0[..len];
    let b1 = &b1[..len];
    let b2 = &b2[..len];
    let b3 = &b3[..len];

    let (mut c00, mut c01, mut c02, mut c03) = (0i32, 0i32, 0i32, 0i32);

    for t in 0..len {
        let x0 = a0[t] as i32;
        let y0 = b0[t] as i32;
        let y1 = b1[t] as i32;
        let y2 = b2[t] as i32;
        let y3 = b3[t] as i32;

        c00 = c00.wrapping_add(x0 * y0);
        c01 = c01.wrapping_add(x0 * y1);
        c02 = c02.wrapping_add(x0 * y2);
        c03 = c03.wrapping_add(x0 * y3);
    }

    [c00, c01, c02, c03]
}

const GEMM_NC_SINGLE: usize = 32;

/// Fast path when `k <= GEMM_KC`: packs 32-col `B` panels once across all `m` rows (8 KiB stack)
/// and reduces micro-kernel accumulators directly to `c_out` without an intermediate `c_acc` tile.
#[inline(never)]
fn int8_mod_gemm_slice_single_k(
    entry: &ModU8,
    m: usize,
    n: usize,
    k: usize,
    a: &[i8],
    b: &[i8],
    c_out: &mut [i8],
) {
    let mut b_pack = [[0i8; GEMM_KC]; GEMM_NC_SINGLE];

    let mut jb = 0usize;
    while jb < n {
        let n_len = (n - jb).min(GEMM_NC_SINGLE);
        let n_pad = (n_len + 3) & !3;
        pack_b_panel(b, n, 0, k, jb, n_len, &mut b_pack);

        let mut i = 0usize;
        while i + 4 <= m {
            let a0 = &a[i * k..(i + 1) * k];
            let a1 = &a[(i + 1) * k..(i + 2) * k];
            let a2 = &a[(i + 2) * k..(i + 3) * k];
            let a3 = &a[(i + 3) * k..(i + 4) * k];

            for (blk, b4) in b_pack[..n_pad].chunks_exact(4).enumerate() {
                let jc = blk * 4;
                let acc = dot_4x4(a0, a1, a2, a3, &b4[0], &b4[1], &b4[2], &b4[3], k);
                let col_base = jb + jc;
                if jc + 4 <= n_len {
                    for r in 0..4 {
                        let dst = &mut c_out[(i + r) * n + col_base..(i + r) * n + col_base + 4];
                        dst[0] = center_mod_i8_entry(acc[r][0], entry);
                        dst[1] = center_mod_i8_entry(acc[r][1], entry);
                        dst[2] = center_mod_i8_entry(acc[r][2], entry);
                        dst[3] = center_mod_i8_entry(acc[r][3], entry);
                    }
                } else {
                    let cols = n_len - jc;
                    for r in 0..4 {
                        let dst = &mut c_out[(i + r) * n + col_base..(i + r) * n + col_base + cols];
                        for c in 0..cols {
                            dst[c] = center_mod_i8_entry(acc[r][c], entry);
                        }
                    }
                }
            }
            i += 4;
        }

        if i + 2 <= m {
            let a0 = &a[i * k..(i + 1) * k];
            let a1 = &a[(i + 1) * k..(i + 2) * k];

            for (blk, b4) in b_pack[..n_pad].chunks_exact(4).enumerate() {
                let jc = blk * 4;
                let acc = dot_2x4(a0, a1, &b4[0], &b4[1], &b4[2], &b4[3], k);
                let cols = (n_len - jc).min(4);
                let col_base = jb + jc;
                for r in 0..2 {
                    let dst = &mut c_out[(i + r) * n + col_base..(i + r) * n + col_base + cols];
                    for c in 0..cols {
                        dst[c] = center_mod_i8_entry(acc[r][c], entry);
                    }
                }
            }
            i += 2;
        }

        if i < m {
            let a0 = &a[i * k..(i + 1) * k];

            for (blk, b4) in b_pack[..n_pad].chunks_exact(4).enumerate() {
                let jc = blk * 4;
                let acc = dot_1x4(a0, &b4[0], &b4[1], &b4[2], &b4[3], k);
                let cols = (n_len - jc).min(4);
                let col_base = jb + jc;
                let dst = &mut c_out[i * n + col_base..i * n + col_base + cols];
                for c in 0..cols {
                    dst[c] = center_mod_i8_entry(acc[c], entry);
                }
            }
        }

        jb += GEMM_NC_SINGLE;
    }
}

/// Cache-blocked `MC=64, NC=16, KC=256` kernel for `k > GEMM_KC` using 8 KiB stack tiles.
#[inline(never)]
fn int8_mod_gemm_slice_multi_k(
    entry: &ModU8,
    m: usize,
    n: usize,
    k: usize,
    a: &[i8],
    b: &[i8],
    c_out: &mut [i8],
) {
    let mut b_pack = [[0i8; GEMM_KC]; GEMM_NC];
    let mut c_acc = [[0i32; GEMM_NC]; GEMM_MC];

    let mut ib = 0usize;
    while ib < m {
        let m_len = (m - ib).min(GEMM_MC);

        let mut jb = 0usize;
        while jb < n {
            let n_len = (n - jb).min(GEMM_NC);
            let n_pad = (n_len + 3) & !3;

            for row in &mut c_acc[..m_len] {
                row[..n_pad].fill(0);
            }

            let mut kb = 0usize;
            while kb < k {
                let k_len = (k - kb).min(GEMM_KC);
                pack_b_panel(b, n, kb, k_len, jb, n_len, &mut b_pack);

                let mut ir = 0usize;
                while ir + 4 <= m_len {
                    let row_i = ib + ir;
                    let a0 = &a[row_i * k + kb..row_i * k + kb + k_len];
                    let a1 = &a[(row_i + 1) * k + kb..(row_i + 1) * k + kb + k_len];
                    let a2 = &a[(row_i + 2) * k + kb..(row_i + 2) * k + kb + k_len];
                    let a3 = &a[(row_i + 3) * k + kb..(row_i + 3) * k + kb + k_len];

                    for (blk, b4) in b_pack[..n_pad].chunks_exact(4).enumerate() {
                        let jc = blk * 4;
                        let d = dot_4x4(a0, a1, a2, a3, &b4[0], &b4[1], &b4[2], &b4[3], k_len);
                        for r in 0..4 {
                            let acc_row = &mut c_acc[ir + r][jc..jc + 4];
                            acc_row[0] = acc_row[0].wrapping_add(d[r][0]);
                            acc_row[1] = acc_row[1].wrapping_add(d[r][1]);
                            acc_row[2] = acc_row[2].wrapping_add(d[r][2]);
                            acc_row[3] = acc_row[3].wrapping_add(d[r][3]);
                        }
                    }
                    ir += 4;
                }

                if ir + 2 <= m_len {
                    let row_i = ib + ir;
                    let a0 = &a[row_i * k + kb..row_i * k + kb + k_len];
                    let a1 = &a[(row_i + 1) * k + kb..(row_i + 1) * k + kb + k_len];

                    for (blk, b4) in b_pack[..n_pad].chunks_exact(4).enumerate() {
                        let jc = blk * 4;
                        let d = dot_2x4(a0, a1, &b4[0], &b4[1], &b4[2], &b4[3], k_len);
                        for r in 0..2 {
                            let acc_row = &mut c_acc[ir + r][jc..jc + 4];
                            acc_row[0] = acc_row[0].wrapping_add(d[r][0]);
                            acc_row[1] = acc_row[1].wrapping_add(d[r][1]);
                            acc_row[2] = acc_row[2].wrapping_add(d[r][2]);
                            acc_row[3] = acc_row[3].wrapping_add(d[r][3]);
                        }
                    }
                    ir += 2;
                }

                if ir < m_len {
                    let row_i = ib + ir;
                    let a0 = &a[row_i * k + kb..row_i * k + kb + k_len];

                    for (blk, b4) in b_pack[..n_pad].chunks_exact(4).enumerate() {
                        let jc = blk * 4;
                        let d = dot_1x4(a0, &b4[0], &b4[1], &b4[2], &b4[3], k_len);
                        let acc_row = &mut c_acc[ir][jc..jc + 4];
                        acc_row[0] = acc_row[0].wrapping_add(d[0]);
                        acc_row[1] = acc_row[1].wrapping_add(d[1]);
                        acc_row[2] = acc_row[2].wrapping_add(d[2]);
                        acc_row[3] = acc_row[3].wrapping_add(d[3]);
                    }
                }

                kb += GEMM_KC;
            }

            // Epilogue: zero-division 32-bit Barrett centered reduction into output slice.
            for ir in 0..m_len {
                let dst = &mut c_out[(ib + ir) * n + jb..(ib + ir) * n + jb + n_len];
                let src = &c_acc[ir][..n_len];
                for jc in 0..n_len {
                    dst[jc] = center_mod_i8_entry(src[jc], entry);
                }
            }

            jb += GEMM_NC;
        }

        ib += GEMM_MC;
    }
}

#[inline]
fn max_unsigned_abs(slice: &[i8]) -> u8 {
    let mut best = 0u8;
    for &v in slice {
        let a = v.unsigned_abs();
        if a > best {
            best = a;
        }
    }
    best
}

/// Exact left-to-right `checked_add` scalar fallback for `k > SAFE_ANY_I8_K` when
/// unreduced inputs could theoretically overflow `i32`.
#[cold]
#[inline(never)]
fn int8_mod_gemm_slice_checked_scalar(
    entry: &ModU8,
    m: usize,
    n: usize,
    k: usize,
    a_slice: &[i8],
    b_slice: &[i8],
    c_slice_out: &mut [i8],
) -> Result<(), Error> {
    for i in 0..m {
        let a_row = &a_slice[i * k..(i + 1) * k];
        let c_row = &mut c_slice_out[i * n..(i + 1) * n];
        for j in 0..n {
            let mut acc: i32 = 0;
            for t in 0..k {
                let prod = (a_row[t] as i32) * (b_slice[t * n + j] as i32);
                acc = acc
                    .checked_add(prod)
                    .ok_or(Error::Invalid("ozaki_rns: i32 accumulator overflow"))?;
            }
            c_row[j] = center_mod_i8_entry(acc, entry);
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
        return Err(Error::Invalid("ozaki_rns: modulus must be >= 2"));
    }
    let r_bound = (modulus as u128) / 2;
    if (k as u128) * r_bound * r_bound > i32::MAX as u128 {
        return Err(Error::Invalid("ozaki_rns: GEMM k exceeds i32 IMMA accumulator bound"));
    }
    let a_need = m.checked_mul(k).ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    let b_need = k.checked_mul(n).ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    let c_need = m.checked_mul(n).ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    if a_slice.len() < a_need {
        return Err(Error::BufferTooSmall { need: a_need, have: a_slice.len() });
    }
    if b_slice.len() < b_need {
        return Err(Error::BufferTooSmall { need: b_need, have: b_slice.len() });
    }
    if c_slice_out.len() < c_need {
        return Err(Error::BufferTooSmall { need: c_need, have: c_slice_out.len() });
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        c_slice_out[..c_need].fill(0);
        return Ok(());
    }

    let entry = &MOD_U8_TABLE[modulus as usize];
    let a_used = &a_slice[..a_need];
    let b_used = &b_slice[..b_need];
    let c_used = &mut c_slice_out[..c_need];

    let overflow_free = if k <= SAFE_ANY_I8_K {
        true
    } else {
        let max_a = max_unsigned_abs(a_used) as u128;
        if max_a == 0 {
            c_used.fill(0);
            return Ok(());
        }
        let max_b = max_unsigned_abs(b_used) as u128;
        if max_b == 0 {
            c_used.fill(0);
            return Ok(());
        }
        (k as u128) * max_a * max_b <= i32::MAX as u128
    };

    if !overflow_free {
        return int8_mod_gemm_slice_checked_scalar(entry, m, n, k, a_used, b_used, c_used);
    }

    if k <= GEMM_KC {
        int8_mod_gemm_slice_single_k(entry, m, n, k, a_used, b_used, c_used);
    } else {
        int8_mod_gemm_slice_multi_k(entry, m, n, k, a_used, b_used, c_used);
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
        return Err(Error::Invalid("ozaki_rns: active_slices out of range"));
    }
    if k > schedule.k_max as usize {
        return Err(Error::Invalid("ozaki_rns: k exceeds schedule certified k_max"));
    }
    let a_sz = m.checked_mul(k).ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    let b_sz = k.checked_mul(n).ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    let c_sz = m.checked_mul(n).ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    let a_need = active_slices
        .checked_mul(a_sz)
        .ok_or(Error::Invalid("ozaki_rns: slice size overflow"))?;
    let b_need = active_slices
        .checked_mul(b_sz)
        .ok_or(Error::Invalid("ozaki_rns: slice size overflow"))?;
    let c_need = active_slices
        .checked_mul(c_sz)
        .ok_or(Error::Invalid("ozaki_rns: slice size overflow"))?;
    if a_slices.len() < a_need {
        return Err(Error::BufferTooSmall { need: a_need, have: a_slices.len() });
    }
    if b_slices.len() < b_need {
        return Err(Error::BufferTooSmall { need: b_need, have: b_slices.len() });
    }
    if c_slices_out.len() < c_need {
        return Err(Error::BufferTooSmall { need: c_need, have: c_slices_out.len() });
    }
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

/// Exact `x_all % m_c` given `0 <= x_all < 256 * m_c` and `m_c >= 1`.
#[inline]
fn u256_rem_small_quotient(x_all: U256, m_c: U256) -> U256 {
    if x_all < m_c {
        return x_all;
    }
    let b = m_c.bit_len();
    if b <= 64 {
        let x128 = (x_all.limbs[0] as u128) | ((x_all.limbs[1] as u128) << 64);
        return U256::from_u64((x128 % (m_c.limbs[0] as u128)) as u64);
    }
    let sh = b - 63;
    let m_top = m_c.shr(sh).low_u64() as u128;
    let x_shifted = x_all.shr(sh);
    let x_top = (x_shifted.limbs[0] as u128) | ((x_shifted.limbs[1] as u128) << 64);
    let q_est = (x_top / m_top) as u64;
    let mut prod = match m_c.checked_mul_u64(q_est) {
        Some(p) => p,
        None => m_c
            .checked_mul_u64(q_est.saturating_sub(1))
            .unwrap_or(U256::ZERO),
    };
    let mut rem = if prod > x_all {
        prod = prod.checked_sub(m_c).unwrap_or(U256::ZERO);
        x_all.checked_sub(prod).unwrap_or(U256::ZERO)
    } else {
        x_all.checked_sub(prod).unwrap_or(U256::ZERO)
    };
    while rem >= m_c {
        rem = rem.checked_sub(m_c).unwrap_or(U256::ZERO);
    }
    rem
}

const CRT_LIMB_BITS: u32 = 51;
const CRT_LIMB_MASK: u64 = (1u64 << CRT_LIMB_BITS) - 1;
const CRT_TILE: usize = 64;

/// Precomputed stack-only Direct CRT plan in base `2^51` for `p <= MAX_MODULI` moduli.
///
/// Why base `2^51`:
/// - Every `M_s = M / m_s < 2^150 < (2^51)^3` fits in at most 3 limbs `(w0, w1, w2)`.
/// - Every signed partial sum `|sum_{s=0}^{p-1} u_s * w_k| <= 20 * 127 * (2^51 - 1) < 2^62.4 < i64::MAX`
///   fits in a plain 64-bit `i64` register (`madd`) with zero `i128` multiplications and zero carries
///   inside the slice loop.
/// - Processing `CRT_TILE = 64` contiguous elements per slice eliminates strided multi-stream L1
///   cache-set thrashing and pins `u_lut[s]` (256 B) in L1 for 64 lookups in a row.
struct DirectCrtPlan {
    p: usize,
    total: U256,
    half_pos: U256,
    half_neg_abs: U256,
    m_b51: [i64; 3],
    q_shift: u32,
    inv_m_top: i64,
    two_limb: bool,
    fits_i128: bool,
    cofactors: [U256; MAX_MODULI],
    cof_b51: [[i64; 3]; MAX_MODULI],
    u_lut: [[i8; 256]; MAX_MODULI],
}

impl DirectCrtPlan {
    fn build(schedule: &OzakiSchedule, prefix_len: usize) -> Result<Self, Error> {
        let total = schedule.prefix_products[prefix_len - 1];
        let half_pos = total.shr(1);
        let half_neg_abs = total
            .checked_sub(U256::ONE)
            .unwrap_or(U256::ZERO)
            .shr(1);
        let m_b51 = [
            (total.limbs[0] & CRT_LIMB_MASK) as i64,
            (total.shr(CRT_LIMB_BITS).limbs[0] & CRT_LIMB_MASK) as i64,
            total.shr(2 * CRT_LIMB_BITS).limbs[0] as i64,
        ];
        let bit_len = total.bit_len();
        let q_shift = bit_len.saturating_sub(28);
        let m_top = total.shr(q_shift).low_u64();
        let inv_m_top = (((1u64 << 54) + (m_top / 2)) / m_top) as i64;
        let two_limb = bit_len <= 98;
        let fits_i128 =
            total.limbs[2] == 0 && total.limbs[3] == 0 && total.limbs[1] < (1u64 << 62);

        let full_schedule = prefix_len == schedule.len;
        let mut cofactors = [U256::ZERO; MAX_MODULI];
        let mut cof_b51 = [[0i64; 3]; MAX_MODULI];
        let mut u_lut = [[0i8; 256]; MAX_MODULI];

        for s in 0..prefix_len {
            let m = schedule.moduli[s];
            let m64 = m as u64;
            let (cof, _) = total.div_rem_u64(m64);
            cofactors[s] = cof;
            cof_b51[s] = [
                (cof.limbs[0] & CRT_LIMB_MASK) as i64,
                (cof.shr(CRT_LIMB_BITS).limbs[0] & CRT_LIMB_MASK) as i64,
                cof.shr(2 * CRT_LIMB_BITS).limbs[0] as i64,
            ];
            let inv = if full_schedule {
                schedule.crt_inv[s] as i32
            } else {
                let entry = &MOD_U8_TABLE[m as usize];
                let cof_mod = cof.rem_u8_entry(entry);
                mod_inverse_i128(cof_mod as i128, m as i128)? as i32
            };
            let entry = &MOD_U8_TABLE[m as usize];
            let lut = &mut u_lut[s];
            for raw in 0usize..256usize {
                let r = (raw as u8) as i8;
                lut[raw] = center_mod_i8_entry((r as i32) * inv, entry);
            }
        }

        Ok(Self {
            p: prefix_len,
            total,
            half_pos,
            half_neg_abs,
            m_b51,
            q_shift,
            inv_m_top,
            two_limb,
            fits_i128,
            cofactors,
            cof_b51,
            u_lut,
        })
    }

    /// Accumulate `len <= CRT_TILE` contiguous elements (`c_slices[s * elems + base .. + len]`)
    /// into base-`2^51` `i64` accumulators (2-limb specialization for `M < 2^98`).
    #[inline]
    fn accumulate_tile_2limb(
        &self,
        c_slices: &[i8],
        elems: usize,
        base: usize,
        len: usize,
        acc0: &mut [i64; CRT_TILE],
        acc1: &mut [i64; CRT_TILE],
    ) {
        {
            let src = &c_slices[base..base + len];
            let lut = &self.u_lut[0];
            let w0 = self.cof_b51[0][0];
            let w1 = self.cof_b51[0][1];
            for k in 0..len {
                let u = lut[src[k] as u8 as usize] as i64;
                acc0[k] = u * w0;
                acc1[k] = u * w1;
            }
        }
        for s in 1..self.p {
            let off = s * elems + base;
            let src = &c_slices[off..off + len];
            let lut = &self.u_lut[s];
            let w0 = self.cof_b51[s][0];
            let w1 = self.cof_b51[s][1];
            for k in 0..len {
                let u = lut[src[k] as u8 as usize] as i64;
                acc0[k] += u * w0;
                acc1[k] += u * w1;
            }
        }
    }

    /// Accumulate `len <= CRT_TILE` contiguous elements into base-`2^51` `i64` accumulators
    /// (3-limb general path covering all `p <= 20`, including all FP64 and RRNS schedules).
    #[inline]
    fn accumulate_tile_3limb(
        &self,
        c_slices: &[i8],
        elems: usize,
        base: usize,
        len: usize,
        acc0: &mut [i64; CRT_TILE],
        acc1: &mut [i64; CRT_TILE],
        acc2: &mut [i64; CRT_TILE],
    ) {
        {
            let src = &c_slices[base..base + len];
            let lut = &self.u_lut[0];
            let w0 = self.cof_b51[0][0];
            let w1 = self.cof_b51[0][1];
            let w2 = self.cof_b51[0][2];
            for k in 0..len {
                let u = lut[src[k] as u8 as usize] as i64;
                acc0[k] = u * w0;
                acc1[k] = u * w1;
                acc2[k] = u * w2;
            }
        }
        for s in 1..self.p {
            let off = s * elems + base;
            let src = &c_slices[off..off + len];
            let lut = &self.u_lut[s];
            let w0 = self.cof_b51[s][0];
            let w1 = self.cof_b51[s][1];
            let w2 = self.cof_b51[s][2];
            for k in 0..len {
                let u = lut[src[k] as u8 as usize] as i64;
                acc0[k] += u * w0;
                acc1[k] += u * w1;
                acc2[k] += u * w2;
            }
        }
    }

    #[inline]
    fn finalize_2limb_i128(&self, acc0: i64, acc1: i64) -> (bool, u128) {
        let l0 = (acc0 as u64) & CRT_LIMB_MASK;
        let c1 = acc1 + (acc0 >> CRT_LIMB_BITS);
        let s_top = if self.q_shift >= CRT_LIMB_BITS {
            c1 >> (self.q_shift - CRT_LIMB_BITS)
        } else {
            (c1 << (CRT_LIMB_BITS - self.q_shift)) | ((l0 >> self.q_shift) as i64)
        };
        let q = (s_top * self.inv_m_top + (1i64 << 53)) >> 54;
        let a0 = (l0 as i64) - q * self.m_b51[0];
        let a1 = c1 - q * self.m_b51[1] + (a0 >> CRT_LIMB_BITS);
        let r0 = (a0 as u64) & CRT_LIMB_MASK;
        let mut x = ((a1 as i128) << CRT_LIMB_BITS) | (r0 as i128);
        let m128 = ((self.total.limbs[1] as u128) << 64 | (self.total.limbs[0] as u128)) as i128;
        let half_pos =
            ((self.half_pos.limbs[1] as u128) << 64 | (self.half_pos.limbs[0] as u128)) as i128;
        let half_neg = -(((self.half_neg_abs.limbs[1] as u128) << 64
            | (self.half_neg_abs.limbs[0] as u128)) as i128);
        if x > half_pos {
            x -= m128;
        } else if x < half_neg {
            x += m128;
        }
        (x < 0, x.unsigned_abs())
    }

    #[inline]
    fn finalize_3limb_i128(&self, acc0: i64, acc1: i64, acc2: i64) -> (bool, u128) {
        let l0 = (acc0 as u64) & CRT_LIMB_MASK;
        let c1 = acc1 + (acc0 >> CRT_LIMB_BITS);
        let l1 = (c1 as u64) & CRT_LIMB_MASK;
        let c2 = acc2 + (c1 >> CRT_LIMB_BITS);
        let s_top = if self.q_shift >= 2 * CRT_LIMB_BITS {
            c2 >> (self.q_shift - 2 * CRT_LIMB_BITS)
        } else {
            (c2 << (2 * CRT_LIMB_BITS - self.q_shift)) | ((l1 >> (self.q_shift - CRT_LIMB_BITS)) as i64)
        };
        let q = (s_top * self.inv_m_top + (1i64 << 53)) >> 54;
        let a0 = (l0 as i64) - q * self.m_b51[0];
        let a1 = (l1 as i64) - q * self.m_b51[1] + (a0 >> CRT_LIMB_BITS);
        let a2 = c2 - q * self.m_b51[2] + (a1 >> CRT_LIMB_BITS);
        let r0 = (a0 as u64) & CRT_LIMB_MASK;
        let r1 = (a1 as u64) & CRT_LIMB_MASK;
        let lo102 = (r0 as u128) | ((r1 as u128) << CRT_LIMB_BITS);
        let mut x = ((a2 as i128) << (2 * CRT_LIMB_BITS)).wrapping_add(lo102 as i128);
        let m128 = ((self.total.limbs[1] as u128) << 64 | (self.total.limbs[0] as u128)) as i128;
        let half_pos =
            ((self.half_pos.limbs[1] as u128) << 64 | (self.half_pos.limbs[0] as u128)) as i128;
        let half_neg = -(((self.half_neg_abs.limbs[1] as u128) << 64
            | (self.half_neg_abs.limbs[0] as u128)) as i128);
        if x > half_pos {
            x -= m128;
        } else if x < half_neg {
            x += m128;
        }
        (x < 0, x.unsigned_abs())
    }

    #[inline]
    fn finalize_3limb_u256(&self, acc0: i64, acc1: i64, acc2: i64) -> (bool, U256) {
        let l0 = (acc0 as u64) & CRT_LIMB_MASK;
        let c1 = acc1 + (acc0 >> CRT_LIMB_BITS);
        let l1 = (c1 as u64) & CRT_LIMB_MASK;
        let c2 = acc2 + (c1 >> CRT_LIMB_BITS);
        let s_top = if self.q_shift >= 2 * CRT_LIMB_BITS {
            c2 >> (self.q_shift - 2 * CRT_LIMB_BITS)
        } else {
            (c2 << (2 * CRT_LIMB_BITS - self.q_shift)) | ((l1 >> (self.q_shift - CRT_LIMB_BITS)) as i64)
        };
        let q = (s_top * self.inv_m_top + (1i64 << 53)) >> 54;
        let a0 = (l0 as i64) - q * self.m_b51[0];
        let a1 = (l1 as i64) - q * self.m_b51[1] + (a0 >> CRT_LIMB_BITS);
        let a2 = c2 - q * self.m_b51[2] + (a1 >> CRT_LIMB_BITS);
        let r0 = (a0 as u64) & CRT_LIMB_MASK;
        let r1 = (a1 as u64) & CRT_LIMB_MASK;

        // Pack signed `a2 * 2^102 + r1 * 2^51 + r0` into `(is_neg, U256)`.
        let lo102 = (r0 as u128) | ((r1 as u128) << CRT_LIMB_BITS);
        let (mut is_neg, mut abs_val) = if a2 >= 0 {
            let a2u = a2 as u128;
            let lo128 = lo102 | (a2u << 102);
            let hi64 = (a2u >> 26) as u64;
            (
                false,
                U256 {
                    limbs: [lo128 as u64, (lo128 >> 64) as u64, hi64, 0],
                },
            )
        } else {
            // Exact negative magnitude = (-a2) * 2^102 - lo102.
            let neg_a2 = (-a2) as u128;
            let a2_lo128 = neg_a2 << 102;
            let a2_hi64 = (neg_a2 >> 26) as u64;
            let (mag_lo128, borrow) = a2_lo128.overflowing_sub(lo102);
            let mag_hi64 = a2_hi64 - (borrow as u64);
            (
                true,
                U256 {
                    limbs: [mag_lo128 as u64, (mag_lo128 >> 64) as u64, mag_hi64, 0],
                },
            )
        };

        if !is_neg {
            if abs_val > self.half_pos {
                if abs_val >= self.total {
                    abs_val = abs_val.checked_sub(self.total).unwrap_or(U256::ZERO);
                } else {
                    is_neg = true;
                    abs_val = self.total.checked_sub(abs_val).unwrap_or(U256::ZERO);
                }
            }
        } else if abs_val > self.half_neg_abs {
            if abs_val > self.total {
                abs_val = abs_val.checked_sub(self.total).unwrap_or(U256::ZERO);
            } else {
                is_neg = false;
                abs_val = self.total.checked_sub(abs_val).unwrap_or(U256::ZERO);
            }
        }
        (is_neg, abs_val)
    }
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
        return Err(Error::Invalid("ozaki_rns: invalid residue slice or count"));
    }

    let fast_prefix = skip_a.is_none() && skip_b.is_none();
    let (x, prod) = if fast_prefix {
        let m0 = schedule.moduli[0];
        let r0 = if m0 >= 128 {
            i8_rem_euclid_ge128(residues[0], m0)
        } else {
            rem_euclid_i32_entry(residues[0] as i32, &MOD_U8_TABLE[m0 as usize]) as u64
        };
        let mut x = U256::from_u64(r0);
        for i in 1..count {
            let m = schedule.moduli[i];
            let entry = &MOD_U8_TABLE[m as usize];
            let r = if m >= 128 {
                i8_rem_euclid_ge128(residues[i], m)
            } else {
                rem_euclid_i32_entry(residues[i] as i32, entry) as u64
            };
            let x_mod = x.rem_u8_entry(entry);
            let m64 = m as u64;
            let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
            if diff != 0 {
                let inv = schedule.garner_inv[i] as u64;
                let v = rem_u32_entry((diff * inv) as u32, entry) as u64;
                if v != 0 {
                    x = x
                        .checked_add_mul_u64(schedule.prefix_products[i - 1], v)
                        .ok_or(Error::Invalid("ozaki_rns: Garner sum overflow"))?;
                }
            }
        }
        (x, schedule.prefix_products[count - 1])
    } else if skip_a.is_some() && skip_b.is_none() {
        // Algebraic leave-one-out shortcut: reconstruct mod M_count, then reduce mod M_c = M_count / m_skip.
        let skip = skip_a.unwrap_or(usize::MAX);
        if skip >= count {
            return garner_reconstruct_centered(schedule, residues, count, None, None);
        }
        if count == 1 {
            return Err(Error::Invalid("ozaki_rns: no active moduli remaining"));
        }
        let (neg_all, abs_all, m_all) =
            garner_reconstruct_centered(schedule, residues, count, None, None)?;
        let x_all = if neg_all && !abs_all.is_zero() {
            m_all.checked_sub(abs_all).unwrap_or(U256::ZERO)
        } else {
            abs_all
        };
        let (m_c, _) = m_all.div_rem_u64(schedule.moduli[skip] as u64);
        let rem = u256_rem_small_quotient(x_all, m_c);
        (rem, m_c)
    } else {
        let mut x = U256::ZERO;
        let mut prod = U256::ONE;
        let mut first = true;

        for i in 0..count {
            if Some(i) == skip_a || Some(i) == skip_b {
                continue;
            }
            let m = schedule.moduli[i];
            let entry = &MOD_U8_TABLE[m as usize];
            let r = if m >= 128 {
                i8_rem_euclid_ge128(residues[i], m)
            } else {
                rem_euclid_i32_entry(residues[i] as i32, entry) as u64
            };
            if first {
                x = U256::from_u64(r);
                prod = U256::from_u64(m as u64);
                first = false;
            } else {
                let x_mod = x.rem_u8_entry(entry);
                let prod_mod = prod.rem_u8_entry(entry);
                let inv = mod_inverse_i128(prod_mod as i128, m as i128)? as u64;
                let m64 = m as u64;
                let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
                if diff != 0 {
                    let v = rem_u32_entry((diff * inv) as u32, entry) as u64;
                    if v != 0 {
                        x = x
                            .checked_add_mul_u64(prod, v)
                            .ok_or(Error::Invalid("ozaki_rns: Garner sum overflow"))?;
                    }
                }
                prod = prod
                    .checked_mul_u64(m64)
                    .ok_or(Error::Invalid("ozaki_rns: modulus product overflow"))?;
            }
        }

        if first {
            return Err(Error::Invalid("ozaki_rns: no active moduli remaining"));
        }
        (x, prod)
    };

    let two_x = x
        .shl1()
        .ok_or(Error::Invalid("ozaki_rns: centered shift overflow"))?;
    if two_x > prod {
        let mag = prod
            .checked_sub(x)
            .ok_or(Error::Invalid("ozaki_rns: centered subtraction underflow"))?;
        Ok((true, mag, prod))
    } else {
        Ok((false, x, prod))
    }
}

fn signed_u256_to_i128(is_neg: bool, abs_val: U256) -> Result<i128, Error> {
    let mag = abs_val
        .to_u128()
        .ok_or(Error::Invalid("ozaki_rns: reconstructed value exceeds i128"))?;
    if is_neg {
        if mag > (i128::MAX as u128) + 1 {
            return Err(Error::Invalid("ozaki_rns: reconstructed value below i128::MIN"));
        }
        if mag == (i128::MAX as u128) + 1 {
            Ok(i128::MIN)
        } else {
            Ok(-(mag as i128))
        }
    } else {
        if mag > i128::MAX as u128 {
            return Err(Error::Invalid("ozaki_rns: reconstructed value exceeds i128::MAX"));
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
        return Err(Error::Invalid("ozaki_rns: prefix_len out of range"));
    }
    let elems = m.checked_mul(n).ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    let need_slices = prefix_len
        .checked_mul(elems)
        .ok_or(Error::Invalid("ozaki_rns: slice size overflow"))?;
    if c_slices.len() < need_slices {
        return Err(Error::BufferTooSmall { need: need_slices, have: c_slices.len() });
    }
    if row_shifts.len() < m {
        return Err(Error::BufferTooSmall { need: m, have: row_shifts.len() });
    }
    if col_shifts.len() < n {
        return Err(Error::BufferTooSmall { need: n, have: col_shifts.len() });
    }
    if c_out.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: c_out.len() });
    }

    let op_bits = schedule.prefix_operand_bits(prefix_len, k_dim)?.min(FP64_MANTISSA_BITS);
    if elems == 0 {
        return Ok(op_bits);
    }

    // For tiny matrices (< 16 elements), skip LUT setup and use Garner directly.
    if elems < 16 {
        let mut r_buf = [0i8; MAX_MODULI];
        for i in 0..m {
            let rsh = row_shifts[i];
            for j in 0..n {
                let idx = i * n + j;
                for s in 0..prefix_len {
                    r_buf[s] = c_slices[s * elems + idx];
                }
                let (is_neg, abs_val, _) = garner_reconstruct_centered(
                    schedule,
                    &r_buf[..prefix_len],
                    prefix_len,
                    None,
                    None,
                )?;
                c_out[idx] = u256_to_f64_scaled(is_neg, abs_val, rsh.saturating_add(col_shifts[j]));
            }
        }
        return Ok(op_bits);
    }

    let plan = DirectCrtPlan::build(schedule, prefix_len)?;
    let mut acc0 = [0i64; CRT_TILE];
    let mut acc1 = [0i64; CRT_TILE];
    let mut acc2 = [0i64; CRT_TILE];

    if plan.two_limb {
        for i in 0..m {
            let rsh = row_shifts[i];
            let row_base = i * n;
            let mut jb = 0usize;
            while jb < n {
                let len = (n - jb).min(CRT_TILE);
                plan.accumulate_tile_2limb(c_slices, elems, row_base + jb, len, &mut acc0, &mut acc1);
                let out_tile = &mut c_out[row_base + jb..row_base + jb + len];
                let csh_tile = &col_shifts[jb..jb + len];
                for k in 0..len {
                    let (is_neg, abs_val) = plan.finalize_2limb_i128(acc0[k], acc1[k]);
                    out_tile[k] = u128_to_f64_scaled(is_neg, abs_val, rsh.saturating_add(csh_tile[k]));
                }
                jb += len;
            }
        }
    } else if plan.fits_i128 {
        for i in 0..m {
            let rsh = row_shifts[i];
            let row_base = i * n;
            let mut jb = 0usize;
            while jb < n {
                let len = (n - jb).min(CRT_TILE);
                plan.accumulate_tile_3limb(
                    c_slices,
                    elems,
                    row_base + jb,
                    len,
                    &mut acc0,
                    &mut acc1,
                    &mut acc2,
                );
                let out_tile = &mut c_out[row_base + jb..row_base + jb + len];
                let csh_tile = &col_shifts[jb..jb + len];
                for k in 0..len {
                    let (is_neg, abs_val) = plan.finalize_3limb_i128(acc0[k], acc1[k], acc2[k]);
                    out_tile[k] = u128_to_f64_scaled(is_neg, abs_val, rsh.saturating_add(csh_tile[k]));
                }
                jb += len;
            }
        }
    } else {
        for i in 0..m {
            let rsh = row_shifts[i];
            let row_base = i * n;
            let mut jb = 0usize;
            while jb < n {
                let len = (n - jb).min(CRT_TILE);
                plan.accumulate_tile_3limb(
                    c_slices,
                    elems,
                    row_base + jb,
                    len,
                    &mut acc0,
                    &mut acc1,
                    &mut acc2,
                );
                let out_tile = &mut c_out[row_base + jb..row_base + jb + len];
                let csh_tile = &col_shifts[jb..jb + len];
                for k in 0..len {
                    let (is_neg, abs_val) = plan.finalize_3limb_u256(acc0[k], acc1[k], acc2[k]);
                    out_tile[k] = u256_to_f64_scaled(is_neg, abs_val, rsh.saturating_add(csh_tile[k]));
                }
                jb += len;
            }
        }
    }
    Ok(op_bits)
}

/// Algebraic leave-one-out RRNS single-fault search from already-reconstructed `(is_neg_all, abs_all)`.
///
/// Since `X_all ≡ r_s (mod m_s)` for all `s`, the unique CRT value skipping slice `c` is
/// `center_mod(X_all, M_total / m_c)`. Requires zero `mod_inverse_i128` calls and zero Garner loops.
#[inline]
fn rrns_recover_from_full(
    schedule: &OzakiSchedule,
    cofactors: &[U256],
    is_neg_all: bool,
    abs_all: U256,
) -> Result<(bool, U256, RrnsFaultStatus), Error> {
    let m_info = schedule.info_product;
    let info_half_strict = m_info
        .checked_sub(U256::ONE)
        .unwrap_or(U256::ZERO)
        .shr(1);
    if abs_all <= info_half_strict {
        return Ok((is_neg_all, abs_all, RrnsFaultStatus::Clean));
    }

    let m_total = schedule.total_product();
    let x_all = if is_neg_all && !abs_all.is_zero() {
        m_total.checked_sub(abs_all).unwrap_or(U256::ZERO)
    } else {
        abs_all
    };

    let n = schedule.len;
    let mut found: Option<(bool, U256, usize)> = None;
    for candidate in 0..n {
        let m_c = cofactors[candidate];
        let rem = u256_rem_small_quotient(x_all, m_c);
        let two_rem = rem
            .shl1()
            .ok_or(Error::Invalid("ozaki_rns: centered shift overflow"))?;
        let (neg_c, abs_c) = if two_rem > m_c {
            (true, m_c.checked_sub(rem).unwrap_or(U256::ZERO))
        } else {
            (false, rem)
        };
        if abs_c <= info_half_strict {
            if found.is_some() {
                return Err(Error::Invalid(
                    "ozaki_rns: ambiguous multi-modulus RRNS fault",
                ));
            }
            found = Some((neg_c, abs_c, candidate));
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
        None => Err(Error::Invalid("ozaki_rns: uncorrectable multi-slice RRNS fault")),
    }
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
        return Err(Error::Invalid(
            "ozaki_rns: RRNS correction requires redundant_count >= 2",
        ));
    }
    let n = schedule.len;
    if residues.len() < n {
        return Err(Error::BufferTooSmall { need: n, have: residues.len() });
    }
    let m_info = schedule.info_product;
    let info_half_strict = m_info
        .checked_sub(U256::ONE)
        .unwrap_or(U256::ZERO)
        .shr(1);

    // Fast path: full reconstruction over all `n` moduli.
    let (is_neg_all, abs_all, m_total) =
        garner_reconstruct_centered(schedule, residues, n, None, None)?;
    if abs_all <= info_half_strict {
        return Ok((is_neg_all, abs_all, RrnsFaultStatus::Clean));
    }

    let mut cofactors = [U256::ZERO; MAX_MODULI];
    for c in 0..n {
        cofactors[c] = m_total.div_rem_u64(schedule.moduli[c] as u64).0;
    }
    rrns_recover_from_full(schedule, &cofactors[..n], is_neg_all, abs_all)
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
        return Err(Error::Invalid(
            "ozaki_rns: erasure recovery requires redundant_count >= 1",
        ));
    }
    if dropped_idx >= schedule.len {
        return Err(Error::Invalid("ozaki_rns: dropped_idx out of range"));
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
    if schedule.redundant_count < 2 {
        return Err(Error::Invalid(
            "ozaki_rns: RRNS correction requires redundant_count >= 2",
        ));
    }
    let n_mod = schedule.len;
    let elems = m.checked_mul(n).ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    let need = n_mod
        .checked_mul(elems)
        .ok_or(Error::Invalid("ozaki_rns: slice size overflow"))?;
    if c_slices.len() < need {
        return Err(Error::BufferTooSmall { need, have: c_slices.len() });
    }
    if row_shifts.len() < m {
        return Err(Error::BufferTooSmall { need: m, have: row_shifts.len() });
    }
    if col_shifts.len() < n {
        return Err(Error::BufferTooSmall { need: n, have: col_shifts.len() });
    }
    if c_out.len() < elems {
        return Err(Error::BufferTooSmall { need: elems, have: c_out.len() });
    }

    let op_bits = info_operand_bits(schedule, k_dim)?.min(FP64_MANTISSA_BITS);
    if elems == 0 {
        return Ok(RrnsMatrixSummary {
            precision_bits: op_bits,
            fault_mask: 0,
            corrected_elements: 0,
        });
    }

    let plan = DirectCrtPlan::build(schedule, n_mod)?;
    let cofactors = &plan.cofactors[..n_mod];
    let info_half_strict = schedule
        .info_product
        .checked_sub(U256::ONE)
        .unwrap_or(U256::ZERO)
        .shr(1);
    let mut fault_mask = 0u32;
    let mut corrected_elements = 0usize;
    let mut acc0 = [0i64; CRT_TILE];
    let mut acc1 = [0i64; CRT_TILE];
    let mut acc2 = [0i64; CRT_TILE];

    for i in 0..m {
        let rsh = row_shifts[i];
        let row_base = i * n;
        let mut jb = 0usize;
        while jb < n {
            let len = (n - jb).min(CRT_TILE);
            if plan.two_limb {
                plan.accumulate_tile_2limb(c_slices, elems, row_base + jb, len, &mut acc0, &mut acc1);
            } else {
                plan.accumulate_tile_3limb(
                    c_slices,
                    elems,
                    row_base + jb,
                    len,
                    &mut acc0,
                    &mut acc1,
                    &mut acc2,
                );
            }
            let out_tile = &mut c_out[row_base + jb..row_base + jb + len];
            let csh_tile = &col_shifts[jb..jb + len];
            for k in 0..len {
                let (mut is_neg, mut abs_val) = if plan.two_limb {
                    let (neg, v) = plan.finalize_2limb_i128(acc0[k], acc1[k]);
                    (neg, U256::from_u128(v))
                } else if plan.fits_i128 {
                    let (neg, v) = plan.finalize_3limb_i128(acc0[k], acc1[k], acc2[k]);
                    (neg, U256::from_u128(v))
                } else {
                    plan.finalize_3limb_u256(acc0[k], acc1[k], acc2[k])
                };
                if abs_val > info_half_strict {
                    let (n_rec, a_rec, status) =
                        rrns_recover_from_full(schedule, cofactors, is_neg, abs_val)?;
                    if let RrnsFaultStatus::CorrectedSingleFault { modulus_idx, .. } = status {
                        fault_mask |= 1u32 << modulus_idx;
                        corrected_elements += 1;
                    }
                    is_neg = n_rec;
                    abs_val = a_rec;
                }
                out_tile[k] = u256_to_f64_scaled(is_neg, abs_val, rsh.saturating_add(csh_tile[k]));
            }
            jb += len;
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
        return Err(Error::Invalid("ozaki_rns: k_dim must be >= 1"));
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
        return Err(Error::Invalid("ozaki_rns: modulus must be >= 2"));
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
        return Err(Error::Invalid("ozaki_rns: moduli are not pairwise coprime"));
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
}
