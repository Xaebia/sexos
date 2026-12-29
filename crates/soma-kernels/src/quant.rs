// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Quantized weight block layouts (`Q4_K`, `Q6_K`) and pure-Rust reference
//! oracles for `Q4_K`, `Q6_K`, `FP16`, and `BF16` GEMV/GEMM.

use alloc::vec::Vec;

use crate::math::{abs_f32, bf16_to_f32, clamp_f32, f16_to_f32, f32_to_bf16, f32_to_f16, round_f32};
use crate::KernelError;

/// Elements per K-quant super-block (`Q4_K` and `Q6_K`).
pub const QK_K: usize = 256;

/// Serialized size of one `Q4_K` super-block in bytes (36 `u32` words).
pub const Q4K_BLOCK_BYTES: usize = 144;
/// Serialized size of one `Q4_K` super-block in 32-bit words.
pub const Q4K_BLOCK_WORDS: usize = 36;

/// Serialized GGML size of one `Q6_K` super-block in bytes.
pub const Q6K_BLOCK_BYTES: usize = 210;
/// 4-byte-aligned GPU SSBO stride for one `Q6_K` super-block in 32-bit words (212 bytes).
pub const Q6K_GPU_WORDS: usize = 53;

/// Standard GGML / SexOS `Q4_K` super-block (256 weights in 144 bytes).
///
/// Exact binary match with `crates/sex-satin/tests/zebra/matvec_q4k.comp`:
/// - bytes `0..2`: `d` (IEEE-754 FP16 super-block scale)
/// - bytes `2..4`: `dmin` (IEEE-754 FP16 super-block min)
/// - bytes `4..16`: 12 bytes packing eight 6-bit scales and eight 6-bit mins
/// - bytes `16..144`: 128 bytes of 4-bit unsigned quants (four 64-weight chunks;
///   low nibbles = first 32 weights, high nibbles = next 32 weights).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

#[inline(always)]
fn sum32_vec(x: &[f32; 32]) -> f32 {
    let mut v0 = [0.0f32; 4];
    let mut v1 = [0.0f32; 4];
    let mut k = 0;
    while k < 32 {
        v0 = [
            v0[0] + x[k],
            v0[1] + x[k + 1],
            v0[2] + x[k + 2],
            v0[3] + x[k + 3],
        ];
        v1 = [
            v1[0] + x[k + 4],
            v1[1] + x[k + 5],
            v1[2] + x[k + 6],
            v1[3] + x[k + 7],
        ];
        k += 8;
    }
    let v = [v0[0] + v1[0], v0[1] + v1[1], v0[2] + v1[2], v0[3] + v1[3]];
    (v[0] + v[1]) + (v[2] + v[3])
}

/// 4-wide NEON accumulator keeping return type `[f32; 4]` (NOT `f32`) to defeat LLVM's
/// AArch64 half-width SLP bug (`ld2.2s` + `fmul.2s` + `fadd.2s` — 2x+ slower).
/// Calling this sequentially across `b in 0..blocks_per_row` emits pure `ldp q` + `fmul.4s`
/// + `fadd.4s` with zero lane shuffles and zero horizontal reductions inside the inner loop.
#[inline(always)]
fn dot256_acc_v4(w: &[f32; QK_K], x: &[f32; QK_K], acc: [f32; 4]) -> [f32; 4] {
    let mut s0 = acc;
    let mut s1 = [0.0f32; 4];
    let mut s2 = [0.0f32; 4];
    let mut s3 = [0.0f32; 4];
    let mut k = 0;
    while k < QK_K {
        s0 = [
            w[k] * x[k] + s0[0],
            w[k + 1] * x[k + 1] + s0[1],
            w[k + 2] * x[k + 2] + s0[2],
            w[k + 3] * x[k + 3] + s0[3],
        ];
        s1 = [
            w[k + 4] * x[k + 4] + s1[0],
            w[k + 5] * x[k + 5] + s1[1],
            w[k + 6] * x[k + 6] + s1[2],
            w[k + 7] * x[k + 7] + s1[3],
        ];
        s2 = [
            w[k + 8] * x[k + 8] + s2[0],
            w[k + 9] * x[k + 9] + s2[1],
            w[k + 10] * x[k + 10] + s2[2],
            w[k + 11] * x[k + 11] + s2[3],
        ];
        s3 = [
            w[k + 12] * x[k + 12] + s3[0],
            w[k + 13] * x[k + 13] + s3[1],
            w[k + 14] * x[k + 14] + s3[2],
            w[k + 15] * x[k + 15] + s3[3],
        ];
        k += 16;
    }
    let a = [s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]];
    let b = [s2[0] + s3[0], s2[1] + s3[1], s2[2] + s3[2], s2[3] + s3[3]];
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

/// Kept `#[inline(never)]` so LLVM's SLP vectorizer cannot see `(v[0]+v[1])+(v[2]+v[3])`
/// and downgrade `dot256_acc_v4` from `128-bit fmul.4s/fadd.4s` to `64-bit ld2.2s/fmul.2s`.
#[inline(never)]
fn hsum4(v: [f32; 4]) -> f32 {
    (v[0] + v[1]) + (v[2] + v[3])
}

/// Bit-exact branchless 4-bit unsigned (`0..=15`) to `f32` dequantization via IEEE-754
/// `2^23` mantissa bias (`0x4b00_0000 | q - 8388608.0`), eliminating LLVM's AArch64
/// `zip1/zip2/bic/ushll/ucvtf` unpack sequence while remaining `#![no_std]` and
/// `#![forbid(unsafe_code)]`. Naturally overflow-safe `(dl * q - mnl) * x`.
#[inline(always)]
fn deq_q4k_magic(b: &BlockQ4K, w: &mut [f32; QK_K]) {
    const MAGIC_U: u32 = 0x4b00_0000;
    const MAGIC_F: f32 = 8_388_608.0;
    let d = f16_to_f32(b.d);
    let dm = f16_to_f32(b.dmin);
    for j in 0..4 {
        let (sl, ml) = b.unpack_scale_min(2 * j);
        let (sh, mh) = b.unpack_scale_min(2 * j + 1);
        let dl = d * (sl as f32);
        let mnl = dm * (ml as f32);
        let dh = d * (sh as f32);
        let mnh = dm * (mh as f32);
        let qs: &[u8; 32] = b.qs[32 * j..32 * j + 32].try_into().unwrap();
        let lo = 64 * j;
        let hi = lo + 32;
        for l in 0..32 {
            let ql = f32::from_bits(MAGIC_U | ((qs[l] & 0x0f) as u32)) - MAGIC_F;
            w[lo + l] = dl * ql - mnl;
        }
        for l in 0..32 {
            let qh = f32::from_bits(MAGIC_U | ((qs[l] >> 4) as u32)) - MAGIC_F;
            w[hi + l] = dh * qh - mnh;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dot_q4k_magic_m5(
    b: &BlockQ4K,
    w: &mut [f32; QK_K],
    x0: &[f32; QK_K],
    x1: &[f32; QK_K],
    x2: &[f32; QK_K],
    x3: &[f32; QK_K],
    x4: &[f32; QK_K],
) -> [f32; 5] {
    deq_q4k_magic(b, w);
    let v0 = dot256_acc_v4(w, x0, [0.0; 4]);
    let v1 = dot256_acc_v4(w, x1, [0.0; 4]);
    let v2 = dot256_acc_v4(w, x2, [0.0; 4]);
    let v3 = dot256_acc_v4(w, x3, [0.0; 4]);
    let v4 = dot256_acc_v4(w, x4, [0.0; 4]);
    let mut out = [hsum4(v0), hsum4(v1), hsum4(v2), hsum4(v3), hsum4(v4)];
    let bad = !(out[0].is_finite()
        && out[1].is_finite()
        && out[2].is_finite()
        && out[3].is_finite()
        && out[4].is_finite());
    if bad {
        let d = f16_to_f32(b.d);
        let dm = f16_to_f32(b.dmin);
        let xs = [x0, x1, x2, x3, x4];
        for m in 0..5 {
            if !out[m].is_finite() {
                out[m] = b.dot_f32_scaled_safe(d, dm, xs[m]);
            }
        }
    }
    out
}

/// Cold per-row overflow-safe `Q4_K` dot product shared by `gemm_q4k_m5` and
/// `gemm_q4k_m5_partial` whenever a vectorized row accumulator becomes non-finite.
#[cold]
fn row_dot_q4k_scaled_safe(rb: &[BlockQ4K], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (b, blk) in rb.iter().enumerate() {
        let off = b * QK_K;
        let xb: &[f32; QK_K] = x[off..off + QK_K].try_into().unwrap();
        let d = f16_to_f32(blk.d);
        let dm = f16_to_f32(blk.dmin);
        acc += blk.dot_f32_scaled_safe(d, dm, xb);
    }
    acc
}

/// Value-copied `[f32; 4]` accumulator required for LLVM NEON `fmla.4s` auto-vectorization
/// in `BlockQ4K::dot_f32_4x`.
#[inline(always)]
fn acc32_vec_exact(q: &[f32; 32], x: &[f32; 32], ds: f32, va: [f32; 4]) -> [f32; 4] {
    let mut s0 = [0.0f32; 4];
    let mut s1 = [0.0f32; 4];
    let mut k = 0;
    while k < 32 {
        s0 = [
            q[k] * x[k] + s0[0],
            q[k + 1] * x[k + 1] + s0[1],
            q[k + 2] * x[k + 2] + s0[2],
            q[k + 3] * x[k + 3] + s0[3],
        ];
        s1 = [
            q[k + 4] * x[k + 4] + s1[0],
            q[k + 5] * x[k + 5] + s1[1],
            q[k + 6] * x[k + 6] + s1[2],
            q[k + 7] * x[k + 7] + s1[3],
        ];
        k += 8;
    }
    [
        (s0[0] + s1[0]) * ds + va[0],
        (s0[1] + s1[1]) * ds + va[1],
        (s0[2] + s1[2]) * ds + va[2],
        (s0[3] + s1[3]) * ds + va[3],
    ]
}

impl BlockQ4K {
    /// Unpack the 6-bit `(scale, min)` pair for sub-block `sub` (`0..8`).
    #[inline]
    pub fn unpack_scale_min(&self, sub: usize) -> (u8, u8) {
        debug_assert!(sub < 8);
        if sub < 4 {
            (self.scales[sub] & 63, self.scales[sub + 4] & 63)
        } else {
            let sc = (self.scales[sub + 4] & 0x0f) | ((self.scales[sub - 4] >> 6) << 4);
            let mn = (self.scales[sub + 4] >> 4) | ((self.scales[sub] >> 6) << 4);
            (sc, mn)
        }
    }

    /// Pack eight 6-bit scales (`0..=63`) and eight 6-bit mins (`0..=63`) into the
    /// 12-byte GGML `scales` layout.
    pub fn pack_scales_mins(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
        let mut out = [0u8; 12];
        for i in 0..4 {
            out[i] = (sc[i] & 63) | ((sc[i + 4] >> 4) << 6);
            out[i + 4] = (mn[i] & 63) | ((mn[i + 4] >> 4) << 6);
            out[i + 8] = (sc[i + 4] & 0x0f) | ((mn[i + 4] & 0x0f) << 4);
        }
        out
    }

    /// Serialize into exact 144-byte GGML representation.
    pub fn to_bytes(&self) -> [u8; Q4K_BLOCK_BYTES] {
        let mut out = [0u8; Q4K_BLOCK_BYTES];
        out[0..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..4].copy_from_slice(&self.dmin.to_le_bytes());
        out[4..16].copy_from_slice(&self.scales);
        out[16..144].copy_from_slice(&self.qs);
        out
    }

    /// Deserialize from exact 144-byte GGML representation.
    pub fn from_bytes(bytes: &[u8; Q4K_BLOCK_BYTES]) -> Self {
        let d = u16::from_le_bytes([bytes[0], bytes[1]]);
        let dmin = u16::from_le_bytes([bytes[2], bytes[3]]);
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&bytes[4..16]);
        let mut qs = [0u8; 128];
        qs.copy_from_slice(&bytes[16..144]);
        Self { d, dmin, scales, qs }
    }

    /// Serialize into 36 little-endian `u32` words for GPU SSBO upload.
    pub fn to_u32_words(&self) -> [u32; Q4K_BLOCK_WORDS] {
        let b = self.to_bytes();
        let mut words = [0u32; Q4K_BLOCK_WORDS];
        for (i, chunk) in b.chunks_exact(4).enumerate() {
            words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        words
    }

    /// Deserialize from 36 little-endian `u32` words.
    pub fn from_u32_words(words: &[u32; Q4K_BLOCK_WORDS]) -> Self {
        let mut b = [0u8; Q4K_BLOCK_BYTES];
        for (i, w) in words.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        Self::from_bytes(&b)
    }

    /// Quantize 256 `f32` weights into a `BlockQ4K` super-block using affine
    /// per-sub-block quantization (`8` sub-blocks of `32` weights).
    pub fn quantize(src: &[f32; QK_K]) -> Self {
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for sub in 0..8 {
            let slice = &src[sub * 32..(sub + 1) * 32];
            let mut vmin = slice[0];
            let mut vmax = slice[0];
            for &v in &slice[1..] {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
            // Affine min is stored non-negative as `m = -min_val` (clamped at 0 if all >= 0).
            let m = if vmin < 0.0 { -vmin } else { 0.0 };
            let span = vmax + m;
            let s = if span > 0.0 { span / 15.0 } else { 0.0 };
            sub_scales[sub] = s;
            sub_mins[sub] = m;
            max_scale = max_scale.max(s);
            max_min = max_min.max(m);
        }

        let d_f32 = if max_scale > 0.0 { max_scale / 63.0 } else { 0.0 };
        let dmin_f32 = if max_min > 0.0 { max_min / 63.0 } else { 0.0 };
        let d_u16 = f32_to_f16(d_f32);
        let dmin_u16 = f32_to_f16(dmin_f32);
        let d_eff = f16_to_f32(d_u16);
        let dmin_eff = f16_to_f32(dmin_u16);

        let mut sc_q = [0u8; 8];
        let mut mn_q = [0u8; 8];
        for sub in 0..8 {
            sc_q[sub] = if d_eff > 0.0 {
                clamp_f32(round_f32(sub_scales[sub] / d_eff), 0.0, 63.0) as u8
            } else {
                0
            };
            mn_q[sub] = if dmin_eff > 0.0 {
                clamp_f32(round_f32(sub_mins[sub] / dmin_eff), 0.0, 63.0) as u8
            } else {
                0
            };
        }

        let scales = Self::pack_scales_mins(&sc_q, &mn_q);
        let mut qs = [0u8; 128];

        for j in 0..4 {
            let sub_lo = 2 * j;
            let sub_hi = 2 * j + 1;
            let scale_lo = d_eff * (sc_q[sub_lo] as f32);
            let min_lo = dmin_eff * (mn_q[sub_lo] as f32);
            let scale_hi = d_eff * (sc_q[sub_hi] as f32);
            let min_hi = dmin_eff * (mn_q[sub_hi] as f32);

            for l in 0..32 {
                let v_lo = src[64 * j + l];
                let q_lo = if scale_lo > 0.0 {
                    clamp_f32(round_f32((v_lo + min_lo) / scale_lo), 0.0, 15.0) as u8
                } else {
                    0
                };
                let v_hi = src[64 * j + 32 + l];
                let q_hi = if scale_hi > 0.0 {
                    clamp_f32(round_f32((v_hi + min_hi) / scale_hi), 0.0, 15.0) as u8
                } else {
                    0
                };
                qs[32 * j + l] = (q_lo & 0x0f) | ((q_hi & 0x0f) << 4);
            }
        }

        Self {
            d: d_u16,
            dmin: dmin_u16,
            scales,
            qs,
        }
    }

    /// Dequantize all 256 weights into `dst`.
    pub fn dequantize(&self, dst: &mut [f32; QK_K]) {
        let d = f16_to_f32(self.d);
        let dmin = f16_to_f32(self.dmin);

        for j in 0..4 {
            let (sc_lo, mn_lo) = self.unpack_scale_min(2 * j);
            let (sc_hi, mn_hi) = self.unpack_scale_min(2 * j + 1);
            let dl = d * (sc_lo as f32);
            let ml = dmin * (mn_lo as f32);
            let dh = d * (sc_hi as f32);
            let mh = dmin * (mn_hi as f32);

            for l in 0..32 {
                let qb = self.qs[32 * j + l];
                let q_lo = (qb & 0x0f) as f32;
                let q_hi = (qb >> 4) as f32;
                dst[64 * j + l] = dl * q_lo - ml;
                dst[64 * j + 32 + l] = dh * q_hi - mh;
            }
        }
    }

    /// Compute the fused dot product `sum(dequant(self)[i] * x[i])` without
    /// materializing a temporary dequantized buffer.
    /// Falls back to pre-scaled `(dl * q - ml) * x` if an unscaled accumulator overflows,
    /// avoiding `inf` or `inf - inf = NaN` when `|x|` is large and `d`/`dmin` are tiny.
    pub fn dot_f32(&self, x: &[f32; QK_K]) -> f32 {
        let d = f16_to_f32(self.d);
        let dmin = f16_to_f32(self.dmin);
        let mut acc = 0.0f32;

        for j in 0..4 {
            let (sc_lo, mn_lo) = self.unpack_scale_min(2 * j);
            let (sc_hi, mn_hi) = self.unpack_scale_min(2 * j + 1);
            let dl = d * (sc_lo as f32);
            let ml = dmin * (mn_lo as f32);
            let dh = d * (sc_hi as f32);
            let mh = dmin * (mn_hi as f32);

            let mut s_lo = 0.0f32;
            let mut sx_lo = 0.0f32;
            let mut s_hi = 0.0f32;
            let mut sx_hi = 0.0f32;
            for l in 0..32 {
                let qb = self.qs[32 * j + l];
                let x_lo = x[64 * j + l];
                let x_hi = x[64 * j + 32 + l];
                s_lo += ((qb & 0x0f) as f32) * x_lo;
                sx_lo += x_lo;
                s_hi += ((qb >> 4) as f32) * x_hi;
                sx_hi += x_hi;
            }
            acc += (dl * s_lo - ml * sx_lo) + (dh * s_hi - mh * sx_hi);
        }
        if acc.is_finite() {
            acc
        } else {
            self.dot_f32_scaled_safe(d, dmin, x)
        }
    }

    /// Overflow-safe `Q4_K` dot product matching `dequantize` scale ordering
    /// `(dl * q_lo - ml) * x_lo + (dh * q_hi - mh) * x_hi`.
    #[cold]
    fn dot_f32_scaled_safe(&self, d: f32, dmin: f32, x: &[f32; QK_K]) -> f32 {
        let mut acc = 0.0f32;
        for j in 0..4 {
            let (sc_lo, mn_lo) = self.unpack_scale_min(2 * j);
            let (sc_hi, mn_hi) = self.unpack_scale_min(2 * j + 1);
            let dl = d * (sc_lo as f32);
            let ml = dmin * (mn_lo as f32);
            let dh = d * (sc_hi as f32);
            let mh = dmin * (mn_hi as f32);

            for l in 0..32 {
                let qb = self.qs[32 * j + l];
                let q_lo = (qb & 0x0f) as f32;
                let q_hi = (qb >> 4) as f32;
                acc += (dl * q_lo - ml) * x[64 * j + l]
                    + (dh * q_hi - mh) * x[64 * j + 32 + l];
            }
        }
        acc
    }

    /// Compute four fused `Q4_K` dot products against the same `x` block simultaneously,
    /// keeping `x_lo`/`x_hi` hot across all 4 rows (`j` outer, `r` inner), amortizing
    /// `sx_lo`/`sx_hi` sums 4×, unpacking contiguous `[f32; 32]` nibble streams into a single
    /// reused buffer, and accumulating in dual 4-wide `[f32; 4]` SIMD lanes (eliminating the
    /// 10 interleaved scalar FP reduction chains).
    /// Falls back per row to pre-scaled `(dl * q - ml) * x` if an unscaled accumulator overflows.
    #[inline]
    pub fn dot_f32_4x(
        b0: &Self,
        b1: &Self,
        b2: &Self,
        b3: &Self,
        x: &[f32; QK_K],
    ) -> [f32; 4] {
        #[inline(always)]
        fn dot64_q4_row(
            b: &BlockQ4K,
            d: f32,
            dmin: f32,
            j: usize,
            x_lo: &[f32; 32],
            x_hi: &[f32; 32],
            sx_lo: f32,
            sx_hi: f32,
            va: &mut [f32; 4],
            m_acc: &mut f32,
        ) {
            let qs: &[u8; 32] = b.qs[32 * j..32 * j + 32].try_into().unwrap();
            let (sc_lo, mn_lo) = b.unpack_scale_min(2 * j);
            let (sc_hi, mn_hi) = b.unpack_scale_min(2 * j + 1);

            let mut q = [0.0f32; 32];
            for l in 0..32 {
                q[l] = (qs[l] & 0x0f) as f32;
            }
            let v = acc32_vec_exact(&q, x_lo, d * (sc_lo as f32), *va);

            for l in 0..32 {
                q[l] = (qs[l] >> 4) as f32;
            }
            *va = acc32_vec_exact(&q, x_hi, d * (sc_hi as f32), v);

            *m_acc += dmin * ((mn_lo as f32) * sx_lo + (mn_hi as f32) * sx_hi);
        }

        let bs = [b0, b1, b2, b3];
        let ds = [
            f16_to_f32(b0.d),
            f16_to_f32(b1.d),
            f16_to_f32(b2.d),
            f16_to_f32(b3.d),
        ];
        let ms = [
            f16_to_f32(b0.dmin),
            f16_to_f32(b1.dmin),
            f16_to_f32(b2.dmin),
            f16_to_f32(b3.dmin),
        ];
        let mut va = [[0.0f32; 4]; 4];
        let mut m_acc = [0.0f32; 4];

        for j in 0..4 {
            let x_lo: &[f32; 32] = x[64 * j..64 * j + 32].try_into().unwrap();
            let x_hi: &[f32; 32] = x[64 * j + 32..64 * j + 64].try_into().unwrap();
            let sx_lo = sum32_vec(x_lo);
            let sx_hi = sum32_vec(x_hi);
            for r in 0..4 {
                dot64_q4_row(
                    bs[r],
                    ds[r],
                    ms[r],
                    j,
                    x_lo,
                    x_hi,
                    sx_lo,
                    sx_hi,
                    &mut va[r],
                    &mut m_acc[r],
                );
            }
        }

        let mut a = [
            ((va[0][0] + va[0][1]) + (va[0][2] + va[0][3])) - m_acc[0],
            ((va[1][0] + va[1][1]) + (va[1][2] + va[1][3])) - m_acc[1],
            ((va[2][0] + va[2][1]) + (va[2][2] + va[2][3])) - m_acc[2],
            ((va[3][0] + va[3][1]) + (va[3][2] + va[3][3])) - m_acc[3],
        ];
        for r in 0..4 {
            if !a[r].is_finite() {
                a[r] = bs[r].dot_f32_scaled_safe(ds[r], ms[r], x);
            }
        }
        a
    }

    /// Compute one `Q4_K` block dot product across 5 activation vectors (`1 row x 5 tokens`)
    /// using branchless `2^23`-bias nibble dequantization into an L1 `[f32; 256]` scratch buffer
    /// followed by 5 sequential 4-wide `dot256_acc_v4` + `hsum4` reductions.
    /// Overflow-safe by construction (`(dl * q - mnl) * x`), with a single-branch finiteness guard.
    #[inline]
    pub fn dot_f32_m5(
        &self,
        x0: &[f32; QK_K],
        x1: &[f32; QK_K],
        x2: &[f32; QK_K],
        x3: &[f32; QK_K],
        x4: &[f32; QK_K],
    ) -> [f32; 5] {
        let mut w = [0.0f32; QK_K];
        dot_q4k_magic_m5(self, &mut w, x0, x1, x2, x3, x4)
    }

    /// Compute four `Q4_K` block dot products across 5 activation vectors (`4 rows x 5 tokens`),
    /// reusing one hoisted `[f32; 256]` scratch buffer across all four rows.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn dot_f32_4x_m5(
        b0: &Self,
        b1: &Self,
        b2: &Self,
        b3: &Self,
        x0: &[f32; QK_K],
        x1: &[f32; QK_K],
        x2: &[f32; QK_K],
        x3: &[f32; QK_K],
        x4: &[f32; QK_K],
    ) -> [[f32; 5]; 4] {
        let mut w = [0.0f32; QK_K];
        [
            dot_q4k_magic_m5(b0, &mut w, x0, x1, x2, x3, x4),
            dot_q4k_magic_m5(b1, &mut w, x0, x1, x2, x3, x4),
            dot_q4k_magic_m5(b2, &mut w, x0, x1, x2, x3, x4),
            dot_q4k_magic_m5(b3, &mut w, x0, x1, x2, x3, x4),
        ]
    }
}

/// Pack a slice of `BlockQ4K` blocks into a contiguous `u32` word buffer for GPU SSBO binding.
pub fn pack_q4k_gpu_words(blocks: &[BlockQ4K]) -> Vec<u32> {
    let mut out = Vec::with_capacity(blocks.len() * Q4K_BLOCK_WORDS);
    for blk in blocks {
        out.extend_from_slice(&blk.to_u32_words());
    }
    out
}

/// Pure-Rust reference oracle for `Q4_K` matrix-vector multiplication `out = W * x`.
///
/// `cols` must be a non-zero multiple of `QK_K` (256), and `weights.len()` must
/// equal `rows * (cols / 256)`.
pub fn gemv_q4k(
    weights: &[BlockQ4K],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), KernelError> {
    if cols == 0 || cols % QK_K != 0 {
        return Err(KernelError::UnalignedDimension);
    }
    let blocks_per_row = cols / QK_K;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(KernelError::DimensionMismatch)?;
    if weights.len() != expected_blocks || x.len() != cols || out.len() != rows {
        return Err(KernelError::DimensionMismatch);
    }

    let mut row = 0usize;
    while row + 4 <= rows {
        let r0 = &weights[row * blocks_per_row..(row + 1) * blocks_per_row];
        let r1 = &weights[(row + 1) * blocks_per_row..(row + 2) * blocks_per_row];
        let r2 = &weights[(row + 2) * blocks_per_row..(row + 3) * blocks_per_row];
        let r3 = &weights[(row + 3) * blocks_per_row..(row + 4) * blocks_per_row];
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for (b, chunk) in x.chunks_exact(QK_K).enumerate() {
            let x_blk: &[f32; QK_K] = chunk.try_into().unwrap();
            let [d0, d1, d2, d3] = BlockQ4K::dot_f32_4x(&r0[b], &r1[b], &r2[b], &r3[b], x_blk);
            a0 += d0;
            a1 += d1;
            a2 += d2;
            a3 += d3;
        }
        out[row] = a0;
        out[row + 1] = a1;
        out[row + 2] = a2;
        out[row + 3] = a3;
        row += 4;
    }
    while row < rows {
        let mut acc = 0.0f32;
        let row_blocks = &weights[row * blocks_per_row..(row + 1) * blocks_per_row];
        for (blk, chunk) in row_blocks.iter().zip(x.chunks_exact(QK_K)) {
            let x_blk: &[f32; QK_K] = chunk.try_into().unwrap();
            acc += blk.dot_f32(x_blk);
        }
        out[row] = acc;
        row += 1;
    }
    Ok(())
}

/// Pure-Rust `Q4_K` batched matrix-matrix multiplication `out[m] = W * xs[m]` for `M = 5`
/// tokens (`gamma = 4` speculative verification), reading each `BlockQ4K` weight block once
/// instead of 5× while preserving LLVM NEON `fmla.4s` auto-vectorization (`WB1` winner).
///
/// Streams row-major `BlockQ4K` blocks through one hoisted L1 `[f32; 256]` buffer
/// (`deq_q4k_magic`) and persistent `[f32; 4]` vector accumulators (`dot256_acc_v4` + `hsum4`),
/// falling back per non-finite output to `row_dot_q4k_scaled_safe`.
pub fn gemm_q4k_m5(
    out: &mut [&mut [f32]; 5],
    weights: &[BlockQ4K],
    xs: &[&[f32]; 5],
    rows: usize,
    cols: usize,
) -> Result<(), KernelError> {
    if cols == 0 || cols % QK_K != 0 {
        return Err(KernelError::UnalignedDimension);
    }
    let blocks_per_row = cols / QK_K;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(KernelError::DimensionMismatch)?;
    if weights.len() != expected_blocks {
        return Err(KernelError::DimensionMismatch);
    }
    for m in 0..5 {
        if xs[m].len() != cols || out[m].len() != rows {
            return Err(KernelError::DimensionMismatch);
        }
    }

    // Sequential row-major weight streaming with one hoisted L1 `[f32; 256]` buffer (zero memset)
    // and persistent `[f32; 4]` vector accumulators across `blocks_per_row` (zero `ld2.2s` SLP!).
    let mut w = [0.0f32; QK_K];
    for row in 0..rows {
        let rb = &weights[row * blocks_per_row..(row + 1) * blocks_per_row];
        let mut a0 = [0.0f32; 4];
        let mut a1 = [0.0f32; 4];
        let mut a2 = [0.0f32; 4];
        let mut a3 = [0.0f32; 4];
        let mut a4 = [0.0f32; 4];
        for b in 0..blocks_per_row {
            let off = b * QK_K;
            let x0: &[f32; QK_K] = xs[0][off..off + QK_K].try_into().unwrap();
            let x1: &[f32; QK_K] = xs[1][off..off + QK_K].try_into().unwrap();
            let x2: &[f32; QK_K] = xs[2][off..off + QK_K].try_into().unwrap();
            let x3: &[f32; QK_K] = xs[3][off..off + QK_K].try_into().unwrap();
            let x4: &[f32; QK_K] = xs[4][off..off + QK_K].try_into().unwrap();
            deq_q4k_magic(&rb[b], &mut w);
            a0 = dot256_acc_v4(&w, x0, a0);
            a1 = dot256_acc_v4(&w, x1, a1);
            a2 = dot256_acc_v4(&w, x2, a2);
            a3 = dot256_acc_v4(&w, x3, a3);
            a4 = dot256_acc_v4(&w, x4, a4);
        }
        let r0 = hsum4(a0);
        let r1 = hsum4(a1);
        let r2 = hsum4(a2);
        let r3 = hsum4(a3);
        let r4 = hsum4(a4);
        let bad = !(r0.is_finite()
            && r1.is_finite()
            && r2.is_finite()
            && r3.is_finite()
            && r4.is_finite());
        if !bad {
            out[0][row] = r0;
            out[1][row] = r1;
            out[2][row] = r2;
            out[3][row] = r3;
            out[4][row] = r4;
        } else {
            let rs = [r0, r1, r2, r3, r4];
            for m in 0..5 {
                out[m][row] = if rs[m].is_finite() {
                    rs[m]
                } else {
                    row_dot_q4k_scaled_safe(rb, xs[m])
                };
            }
        }
    }
    Ok(())
}

/// Zero-alloc `M = 3` or `M = 4` adapter reusing `deq_q4k_magic` + `dot256_acc_v4`,
/// with per-output non-finite fallback to `row_dot_q4k_scaled_safe` matching `gemm_q4k_m5`.
fn gemm_q4k_m5_partial<const M: usize>(
    out: &mut [&mut [f32]],
    weights: &[BlockQ4K],
    xs: &[&[f32]],
    rows: usize,
    cols: usize,
) -> Result<(), KernelError> {
    debug_assert!(M == 3 || M == 4);
    let blocks_per_row = cols / QK_K;
    let x0_s = xs[0];
    let x1_s = xs[1];
    let x2_s = xs[2];
    let x3_s = if M >= 4 { xs[3] } else { xs[0] };

    let mut w = [0.0f32; QK_K];
    for row in 0..rows {
        let rb = &weights[row * blocks_per_row..(row + 1) * blocks_per_row];
        let mut a0 = [0.0f32; 4];
        let mut a1 = [0.0f32; 4];
        let mut a2 = [0.0f32; 4];
        let mut a3 = [0.0f32; 4];
        for b in 0..blocks_per_row {
            let off = b * QK_K;
            let x0: &[f32; QK_K] = x0_s[off..off + QK_K].try_into().unwrap();
            let x1: &[f32; QK_K] = x1_s[off..off + QK_K].try_into().unwrap();
            let x2: &[f32; QK_K] = x2_s[off..off + QK_K].try_into().unwrap();
            deq_q4k_magic(&rb[b], &mut w);
            a0 = dot256_acc_v4(&w, x0, a0);
            a1 = dot256_acc_v4(&w, x1, a1);
            a2 = dot256_acc_v4(&w, x2, a2);
            if M >= 4 {
                let x3: &[f32; QK_K] = x3_s[off..off + QK_K].try_into().unwrap();
                a3 = dot256_acc_v4(&w, x3, a3);
            }
        }
        let r0 = hsum4(a0);
        let r1 = hsum4(a1);
        let r2 = hsum4(a2);
        let r3 = if M >= 4 { hsum4(a3) } else { 0.0 };
        let bad = !(r0.is_finite() && r1.is_finite() && r2.is_finite() && r3.is_finite());
        if !bad {
            out[0][row] = r0;
            out[1][row] = r1;
            out[2][row] = r2;
            if M >= 4 {
                out[3][row] = r3;
            }
        } else {
            out[0][row] = if r0.is_finite() {
                r0
            } else {
                row_dot_q4k_scaled_safe(rb, x0_s)
            };
            out[1][row] = if r1.is_finite() {
                r1
            } else {
                row_dot_q4k_scaled_safe(rb, x1_s)
            };
            out[2][row] = if r2.is_finite() {
                r2
            } else {
                row_dot_q4k_scaled_safe(rb, x2_s)
            };
            if M >= 4 {
                out[3][row] = if r3.is_finite() {
                    r3
                } else {
                    row_dot_q4k_scaled_safe(rb, x3_s)
                };
            }
        }
    }
    Ok(())
}

/// Pure-Rust `Q4_K` batched matrix-matrix multiplication supporting any batch size
/// (optimized single-weight-read fast paths for `1..=5` tokens; chunks of 5 for `M > 5`).
pub fn gemm_q4k_batch(
    out: &mut [&mut [f32]],
    weights: &[BlockQ4K],
    xs: &[&[f32]],
    rows: usize,
    cols: usize,
) -> Result<(), KernelError> {
    if out.len() != xs.len() {
        return Err(KernelError::DimensionMismatch);
    }
    if cols == 0 || cols % QK_K != 0 {
        return Err(KernelError::UnalignedDimension);
    }
    let blocks_per_row = cols / QK_K;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(KernelError::DimensionMismatch)?;
    if weights.len() != expected_blocks {
        return Err(KernelError::DimensionMismatch);
    }
    for (o, x) in out.iter().zip(xs.iter()) {
        if x.len() != cols || o.len() != rows {
            return Err(KernelError::DimensionMismatch);
        }
    }

    let mut pos = 0usize;
    let total = xs.len();
    while pos + 5 <= total {
        let out_chunk = &mut out[pos..pos + 5];
        let [o0, o1, o2, o3, o4] = out_chunk else {
            unreachable!()
        };
        let mut o_arr: [&mut [f32]; 5] = [&mut **o0, &mut **o1, &mut **o2, &mut **o3, &mut **o4];
        let x_arr: [&[f32]; 5] = [
            xs[pos],
            xs[pos + 1],
            xs[pos + 2],
            xs[pos + 3],
            xs[pos + 4],
        ];
        gemm_q4k_m5(&mut o_arr, weights, &x_arr, rows, cols)?;
        pos += 5;
    }

    match total - pos {
        0 => Ok(()),
        1 => gemv_q4k(weights, rows, cols, xs[pos], out[pos]),
        2 => {
            gemv_q4k(weights, rows, cols, xs[pos], out[pos])?;
            gemv_q4k(weights, rows, cols, xs[pos + 1], out[pos + 1])
        }
        3 => gemm_q4k_m5_partial::<3>(&mut out[pos..pos + 3], weights, &xs[pos..pos + 3], rows, cols),
        4 => gemm_q4k_m5_partial::<4>(&mut out[pos..pos + 4], weights, &xs[pos..pos + 4], rows, cols),
        _ => unreachable!(),
    }
}

/// Standard GGML `Q6_K` super-block (256 weights in 210 bytes).
///
/// Layout:
/// - `ql[0..128]`: low 4 bits of each 6-bit quant
/// - `qh[0..64]`: high 2 bits of each 6-bit quant (4 quants packed per byte)
/// - `scales[0..16]`: 16 signed 8-bit sub-block scales (one per 16 weights)
/// - `d`: IEEE-754 FP16 super-block scale
///
/// Dequantization: `w = d * (scale as f32) * ((q6 as i32 - 32) as f32)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ6K {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: u16,
}

impl BlockQ6K {
    /// Serialize into exact 210-byte GGML representation.
    pub fn to_bytes(&self) -> [u8; Q6K_BLOCK_BYTES] {
        let mut out = [0u8; Q6K_BLOCK_BYTES];
        out[0..128].copy_from_slice(&self.ql);
        out[128..192].copy_from_slice(&self.qh);
        for (i, &s) in self.scales.iter().enumerate() {
            out[192 + i] = s as u8;
        }
        out[208..210].copy_from_slice(&self.d.to_le_bytes());
        out
    }

    /// Deserialize from exact 210-byte GGML representation.
    pub fn from_bytes(bytes: &[u8; Q6K_BLOCK_BYTES]) -> Self {
        let mut ql = [0u8; 128];
        ql.copy_from_slice(&bytes[0..128]);
        let mut qh = [0u8; 64];
        qh.copy_from_slice(&bytes[128..192]);
        let mut scales = [0i8; 16];
        for i in 0..16 {
            scales[i] = bytes[192 + i] as i8;
        }
        let d = u16::from_le_bytes([bytes[208], bytes[209]]);
        Self { ql, qh, scales, d }
    }

    /// Serialize into 53 little-endian `u32` words (212 bytes, 2 trailing zero
    /// pad bytes) for aligned GPU SSBO access by `spv_q6k_gemv`.
    pub fn to_u32_words_padded(&self) -> [u32; Q6K_GPU_WORDS] {
        let raw = self.to_bytes();
        let mut padded = [0u8; Q6K_GPU_WORDS * 4];
        padded[..Q6K_BLOCK_BYTES].copy_from_slice(&raw);
        let mut words = [0u32; Q6K_GPU_WORDS];
        for (i, chunk) in padded.chunks_exact(4).enumerate() {
            words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        words
    }

    /// Deserialize from 53 padded little-endian `u32` words.
    pub fn from_u32_words_padded(words: &[u32; Q6K_GPU_WORDS]) -> Self {
        let mut padded = [0u8; Q6K_GPU_WORDS * 4];
        for (i, w) in words.iter().enumerate() {
            padded[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut raw = [0u8; Q6K_BLOCK_BYTES];
        raw.copy_from_slice(&padded[..Q6K_BLOCK_BYTES]);
        Self::from_bytes(&raw)
    }

    /// Quantize 256 `f32` weights into a `BlockQ6K` super-block (16 sub-blocks
    /// of 16 weights each, symmetric 6-bit quants in `[-32, 31]`).
    pub fn quantize(src: &[f32; QK_K]) -> Self {
        let mut sub_scales = [0.0f32; 16];
        let mut max_abs_scale = 0.0f32;

        for sub in 0..16 {
            let slice = &src[sub * 16..(sub + 1) * 16];
            let mut max_abs = 0.0f32;
            let mut signed_peak = 0.0f32;
            for &v in slice {
                let av = abs_f32(v);
                if av > max_abs {
                    max_abs = av;
                    signed_peak = v;
                }
            }
            // Preserve sign in scale so asymmetric peaks map cleanly into [-32, 31].
            let s = if max_abs > 0.0 {
                if signed_peak >= 0.0 {
                    max_abs / 31.0
                } else {
                    -max_abs / 32.0
                }
            } else {
                0.0
            };
            sub_scales[sub] = s;
            max_abs_scale = max_abs_scale.max(abs_f32(s));
        }

        let d_f32 = if max_abs_scale > 0.0 {
            max_abs_scale / 127.0
        } else {
            0.0
        };
        let d_u16 = f32_to_f16(d_f32);
        let d_eff = f16_to_f32(d_u16);

        let mut scales = [0i8; 16];
        for sub in 0..16 {
            scales[sub] = if d_eff > 0.0 {
                clamp_f32(round_f32(sub_scales[sub] / d_eff), -127.0, 127.0) as i8
            } else {
                0
            };
        }

        // First compute all 256 unsigned 6-bit quants (biased by +32, range 0..=63).
        let mut q_all = [32u8; QK_K];
        for sub in 0..16 {
            let eff_scale = d_eff * (scales[sub] as f32);
            for k in 0..16 {
                let idx = sub * 16 + k;
                if eff_scale != 0.0 {
                    let q = clamp_f32(round_f32(src[idx] / eff_scale), -32.0, 31.0) as i32;
                    q_all[idx] = (q + 32) as u8;
                } else {
                    q_all[idx] = 32;
                }
            }
        }

        // Pack into GGML Q6_K interleaved ql/qh layout.
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for half in 0..2 {
            let base = half * 128;
            let ql_off = half * 64;
            let qh_off = half * 32;
            for l in 0..32 {
                let q1 = q_all[base + l];
                let q2 = q_all[base + l + 32];
                let q3 = q_all[base + l + 64];
                let q4 = q_all[base + l + 96];
                ql[ql_off + l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4);
                ql[ql_off + l + 32] = (q2 & 0x0f) | ((q4 & 0x0f) << 4);
                qh[qh_off + l] = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
            }
        }

        Self {
            ql,
            qh,
            scales,
            d: d_u16,
        }
    }

    /// Dequantize all 256 weights into `dst`.
    pub fn dequantize(&self, dst: &mut [f32; QK_K]) {
        let d = f16_to_f32(self.d);
        for half in 0..2 {
            let base = half * 128;
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_off = half * 8;
            for l in 0..32 {
                let is = l >> 4;
                let ql0 = self.ql[ql_off + l];
                let ql1 = self.ql[ql_off + l + 32];
                let qhv = self.qh[qh_off + l];

                let q1 = (((ql0 & 0x0f) | ((qhv & 3) << 4)) as i32 - 32) as f32;
                let q2 = (((ql1 & 0x0f) | (((qhv >> 2) & 3) << 4)) as i32 - 32) as f32;
                let q3 = (((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) as i32 - 32) as f32;
                let q4 = (((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) as i32 - 32) as f32;

                dst[base + l] = d * (self.scales[sc_off + is] as f32) * q1;
                dst[base + l + 32] = d * (self.scales[sc_off + is + 2] as f32) * q2;
                dst[base + l + 64] = d * (self.scales[sc_off + is + 4] as f32) * q3;
                dst[base + l + 96] = d * (self.scales[sc_off + is + 6] as f32) * q4;
            }
        }
    }

    /// Compute fused dot product `sum(dequant(self)[i] * x[i])` without
    /// premature `f32` overflow when `|x|` is large and `d` is tiny.
    #[inline]
    pub fn dot_f32(&self, x: &[f32; QK_K]) -> f32 {
        let d = f16_to_f32(self.d);
        let mut acc = 0.0f32;
        for half in 0..2 {
            let base = half * 128;
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_off = half * 8;
            for is in 0..2 {
                let l_base = is * 16;
                let ds0 = d * (self.scales[sc_off + is] as f32);
                let ds2 = d * (self.scales[sc_off + is + 2] as f32);
                let ds4 = d * (self.scales[sc_off + is + 4] as f32);
                let ds6 = d * (self.scales[sc_off + is + 6] as f32);

                let ql_a: &[u8; 16] = self.ql[ql_off + l_base..ql_off + l_base + 16]
                    .try_into()
                    .unwrap();
                let ql_b: &[u8; 16] = self.ql[ql_off + 32 + l_base..ql_off + 32 + l_base + 16]
                    .try_into()
                    .unwrap();
                let qh_a: &[u8; 16] = self.qh[qh_off + l_base..qh_off + l_base + 16]
                    .try_into()
                    .unwrap();
                let x0: &[f32; 16] = x[base + l_base..base + l_base + 16].try_into().unwrap();
                let x1: &[f32; 16] = x[base + 32 + l_base..base + 32 + l_base + 16]
                    .try_into()
                    .unwrap();
                let x2: &[f32; 16] = x[base + 64 + l_base..base + 64 + l_base + 16]
                    .try_into()
                    .unwrap();
                let x3: &[f32; 16] = x[base + 96 + l_base..base + 96 + l_base + 16]
                    .try_into()
                    .unwrap();

                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
                for l in 0..16 {
                    let ql0 = ql_a[l];
                    let ql1 = ql_b[l];
                    let qhv = qh_a[l];
                    let q1 = (((ql0 & 0x0f) | ((qhv & 0x03) << 4)) as i32 - 32) as f32;
                    let q2 = (((ql1 & 0x0f) | ((qhv & 0x0c) << 2)) as i32 - 32) as f32;
                    let q3 = (((ql0 >> 4) | (qhv & 0x30)) as i32 - 32) as f32;
                    let q4 = (((ql1 >> 4) | ((qhv & 0xc0) >> 2)) as i32 - 32) as f32;
                    s0 += q1 * x0[l];
                    s1 += q2 * x1[l];
                    s2 += q3 * x2[l];
                    s3 += q4 * x3[l];
                }
                acc += ds0 * s0 + ds2 * s1 + ds4 * s2 + ds6 * s3;
            }
        }
        if acc.is_finite() {
            acc
        } else {
            self.dot_f32_scaled_safe(d, x)
        }
    }

    /// Overflow-safe `Q6_K` dot product matching `dequantize` scale ordering `(d * s) * q * x`.
    #[cold]
    fn dot_f32_scaled_safe(&self, d: f32, x: &[f32; QK_K]) -> f32 {
        let mut acc = 0.0f32;
        for half in 0..2 {
            let base = half * 128;
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_off = half * 8;
            for is in 0..2 {
                let l_base = is * 16;
                let ds0 = d * (self.scales[sc_off + is] as f32);
                let ds2 = d * (self.scales[sc_off + is + 2] as f32);
                let ds4 = d * (self.scales[sc_off + is + 4] as f32);
                let ds6 = d * (self.scales[sc_off + is + 6] as f32);
                for l in 0..16 {
                    let ql0 = self.ql[ql_off + l_base + l];
                    let ql1 = self.ql[ql_off + 32 + l_base + l];
                    let qhv = self.qh[qh_off + l_base + l];
                    let q1 = (((ql0 & 0x0f) | ((qhv & 0x03) << 4)) as i32 - 32) as f32;
                    let q2 = (((ql1 & 0x0f) | ((qhv & 0x0c) << 2)) as i32 - 32) as f32;
                    let q3 = (((ql0 >> 4) | (qhv & 0x30)) as i32 - 32) as f32;
                    let q4 = (((ql1 >> 4) | ((qhv & 0xc0) >> 2)) as i32 - 32) as f32;
                    acc += (ds0 * q1) * x[base + l_base + l]
                        + (ds2 * q2) * x[base + 32 + l_base + l]
                        + (ds4 * q3) * x[base + 64 + l_base + l]
                        + (ds6 * q4) * x[base + 96 + l_base + l];
                }
            }
        }
        acc
    }

    /// Compute four fused `Q6_K` dot products against the same zero-copy `x` block,
    /// hoisting the four 16-element `x` slices across rows and keeping a compact
    /// `for r in 0..4` body that unpacks contiguous `[f32; 16]` streams and accumulates
    /// with 4-wide independent `[f32; 4]` lanes (NEON `fmul.4s`/`fadd.4s`, zero `mov s`
    /// lane extracts, zero `zip` shuffles, zero stack spills).
    /// Falls back per row to pre-scaled `(d * s * q) * x` if an unscaled accumulator overflows,
    /// avoiding premature `f32` overflow when `|x| > 1e34` with tiny `d`.
    pub fn dot_f32_4x(
        b0: &Self,
        b1: &Self,
        b2: &Self,
        b3: &Self,
        x: &[f32; QK_K],
    ) -> [f32; 4] {
        #[inline(always)]
        fn acc4_vec(q: &[f32; 16], x: &[f32; 16], ds: f32, va: &mut [f32; 4]) {
            let s0 = [q[0] * x[0], q[1] * x[1], q[2] * x[2], q[3] * x[3]];
            let s1 = [
                q[4] * x[4] + s0[0],
                q[5] * x[5] + s0[1],
                q[6] * x[6] + s0[2],
                q[7] * x[7] + s0[3],
            ];
            let s2 = [
                q[8] * x[8] + s1[0],
                q[9] * x[9] + s1[1],
                q[10] * x[10] + s1[2],
                q[11] * x[11] + s1[3],
            ];
            let s3 = [
                q[12] * x[12] + s2[0],
                q[13] * x[13] + s2[1],
                q[14] * x[14] + s2[2],
                q[15] * x[15] + s2[3],
            ];
            *va = [
                s3[0] * ds + va[0],
                s3[1] * ds + va[1],
                s3[2] * ds + va[2],
                s3[3] * ds + va[3],
            ];
        }

        #[inline(always)]
        fn dot64_q6_row(
            b: &BlockQ6K,
            d: f32,
            half: usize,
            is: usize,
            x0: &[f32; 16],
            x1: &[f32; 16],
            x2: &[f32; 16],
            x3: &[f32; 16],
            va: &mut [f32; 4],
        ) {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_off = half * 8;
            let l_base = is * 16;
            let ql_a: &[u8; 16] = b.ql[ql_off + l_base..ql_off + l_base + 16]
                .try_into()
                .unwrap();
            let ql_b: &[u8; 16] = b.ql[ql_off + 32 + l_base..ql_off + 32 + l_base + 16]
                .try_into()
                .unwrap();
            let qh_a: &[u8; 16] = b.qh[qh_off + l_base..qh_off + l_base + 16]
                .try_into()
                .unwrap();

            let (mut q1, mut q2, mut q3, mut q4) =
                ([0.0f32; 16], [0.0f32; 16], [0.0f32; 16], [0.0f32; 16]);
            for l in 0..16 {
                let ql0 = ql_a[l];
                let ql1 = ql_b[l];
                let qhv = qh_a[l];
                q1[l] = (((ql0 & 0x0f) | ((qhv & 0x03) << 4)) as i32 - 32) as f32;
                q2[l] = (((ql1 & 0x0f) | ((qhv & 0x0c) << 2)) as i32 - 32) as f32;
                q3[l] = (((ql0 >> 4) | (qhv & 0x30)) as i32 - 32) as f32;
                q4[l] = (((ql1 >> 4) | ((qhv & 0xc0) >> 2)) as i32 - 32) as f32;
            }

            let ds0 = d * (b.scales[sc_off + is] as f32);
            let ds2 = d * (b.scales[sc_off + is + 2] as f32);
            let ds4 = d * (b.scales[sc_off + is + 4] as f32);
            let ds6 = d * (b.scales[sc_off + is + 6] as f32);
            acc4_vec(&q1, x0, ds0, va);
            acc4_vec(&q2, x1, ds2, va);
            acc4_vec(&q3, x2, ds4, va);
            acc4_vec(&q4, x3, ds6, va);
        }

        let bs = [b0, b1, b2, b3];
        let ds = [
            f16_to_f32(b0.d),
            f16_to_f32(b1.d),
            f16_to_f32(b2.d),
            f16_to_f32(b3.d),
        ];
        let mut va = [[0.0f32; 4]; 4];

        for half in 0..2 {
            let base = half * 128;
            for is in 0..2 {
                let l_base = is * 16;
                let x0: &[f32; 16] = x[base + l_base..base + l_base + 16].try_into().unwrap();
                let x1: &[f32; 16] = x[base + 32 + l_base..base + 32 + l_base + 16]
                    .try_into()
                    .unwrap();
                let x2: &[f32; 16] = x[base + 64 + l_base..base + 64 + l_base + 16]
                    .try_into()
                    .unwrap();
                let x3: &[f32; 16] = x[base + 96 + l_base..base + 96 + l_base + 16]
                    .try_into()
                    .unwrap();
                for r in 0..4 {
                    dot64_q6_row(bs[r], ds[r], half, is, x0, x1, x2, x3, &mut va[r]);
                }
            }
        }

        let mut a = [
            (va[0][0] + va[0][1]) + (va[0][2] + va[0][3]),
            (va[1][0] + va[1][1]) + (va[1][2] + va[1][3]),
            (va[2][0] + va[2][1]) + (va[2][2] + va[2][3]),
            (va[3][0] + va[3][1]) + (va[3][2] + va[3][3]),
        ];
        for r in 0..4 {
            if !a[r].is_finite() {
                a[r] = bs[r].dot_f32_scaled_safe(ds[r], x);
            }
        }
        a
    }
}

/// Pack a slice of `BlockQ6K` blocks into contiguous 53-word padded GPU SSBO words.
pub fn pack_q6k_gpu_words(blocks: &[BlockQ6K]) -> Vec<u32> {
    let mut out = Vec::with_capacity(blocks.len() * Q6K_GPU_WORDS);
    for blk in blocks {
        out.extend_from_slice(&blk.to_u32_words_padded());
    }
    out
}

/// Pure-Rust reference oracle for `Q6_K` matrix-vector multiplication `out = W * x`.
pub fn gemv_q6k(
    weights: &[BlockQ6K],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), KernelError> {
    if cols == 0 || cols % QK_K != 0 {
        return Err(KernelError::UnalignedDimension);
    }
    let blocks_per_row = cols / QK_K;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(KernelError::DimensionMismatch)?;
    if weights.len() != expected_blocks || x.len() != cols || out.len() != rows {
        return Err(KernelError::DimensionMismatch);
    }

    let mut row = 0usize;
    while row + 4 <= rows {
        let r0 = &weights[row * blocks_per_row..(row + 1) * blocks_per_row];
        let r1 = &weights[(row + 1) * blocks_per_row..(row + 2) * blocks_per_row];
        let r2 = &weights[(row + 2) * blocks_per_row..(row + 3) * blocks_per_row];
        let r3 = &weights[(row + 3) * blocks_per_row..(row + 4) * blocks_per_row];
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for (b, chunk) in x.chunks_exact(QK_K).enumerate() {
            let x_blk: &[f32; QK_K] = chunk.try_into().unwrap();
            let [d0, d1, d2, d3] = BlockQ6K::dot_f32_4x(&r0[b], &r1[b], &r2[b], &r3[b], x_blk);
            a0 += d0;
            a1 += d1;
            a2 += d2;
            a3 += d3;
        }
        out[row] = a0;
        out[row + 1] = a1;
        out[row + 2] = a2;
        out[row + 3] = a3;
        row += 4;
    }
    while row < rows {
        let mut acc = 0.0f32;
        let row_blocks = &weights[row * blocks_per_row..(row + 1) * blocks_per_row];
        for (blk, chunk) in row_blocks.iter().zip(x.chunks_exact(QK_K)) {
            let x_blk: &[f32; QK_K] = chunk.try_into().unwrap();
            acc += blk.dot_f32(x_blk);
        }
        out[row] = acc;
        row += 1;
    }
    Ok(())
}

/// Encode an `f32` slice as IEEE-754 FP16 (`u16` bits).
pub fn f32_slice_to_f16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_f16(v)).collect()
}

/// Encode an `f32` slice as BF16 (`u16` bits).
pub fn f32_slice_to_bf16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_bf16(v)).collect()
}

/// Pure-Rust FP16 matrix-vector multiplication `out = W_f16 * x` with FP32 accumulation.
pub fn gemv_f16(
    weights: &[u16],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), KernelError> {
    let expected = rows.checked_mul(cols).ok_or(KernelError::DimensionMismatch)?;
    if weights.len() != expected || x.len() != cols || out.len() != rows {
        return Err(KernelError::DimensionMismatch);
    }
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += f16_to_f32(row[c]) * x[c];
        }
        out[r] = acc;
    }
    Ok(())
}

/// Pure-Rust FP16 matrix-matrix multiplication `C = A_f16 * B_f16` (`[m, k] x [k, n] -> [m, n]`)
/// with FP32 accumulation.
pub fn gemm_f16(
    a: &[u16],
    b: &[u16],
    m: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
) -> Result<(), KernelError> {
    let a_len = m.checked_mul(k).ok_or(KernelError::DimensionMismatch)?;
    let b_len = k.checked_mul(n).ok_or(KernelError::DimensionMismatch)?;
    let c_len = m.checked_mul(n).ok_or(KernelError::DimensionMismatch)?;
    if a.len() != a_len || b.len() != b_len || c.len() != c_len {
        return Err(KernelError::DimensionMismatch);
    }
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += f16_to_f32(a[row * k + kk]) * f16_to_f32(b[kk * n + col]);
            }
            c[row * n + col] = acc;
        }
    }
    Ok(())
}

/// Pure-Rust BF16 matrix-vector multiplication `out = W_bf16 * x` with FP32 accumulation.
pub fn gemv_bf16(
    weights: &[u16],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), KernelError> {
    let expected = rows.checked_mul(cols).ok_or(KernelError::DimensionMismatch)?;
    if weights.len() != expected || x.len() != cols || out.len() != rows {
        return Err(KernelError::DimensionMismatch);
    }
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += bf16_to_f32(row[c]) * x[c];
        }
        out[r] = acc;
    }
    Ok(())
}

/// Pure-Rust BF16 matrix-matrix multiplication `C = A_bf16 * B_bf16` (`[m, k] x [k, n] -> [m, n]`)
/// with FP32 accumulation.
pub fn gemm_bf16(
    a: &[u16],
    b: &[u16],
    m: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
) -> Result<(), KernelError> {
    let a_len = m.checked_mul(k).ok_or(KernelError::DimensionMismatch)?;
    let b_len = k.checked_mul(n).ok_or(KernelError::DimensionMismatch)?;
    let c_len = m.checked_mul(n).ok_or(KernelError::DimensionMismatch)?;
    if a.len() != a_len || b.len() != b_len || c.len() != c_len {
        return Err(KernelError::DimensionMismatch);
    }
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += bf16_to_f32(a[row * k + kk]) * bf16_to_f32(b[kk * n + col]);
            }
            c[row * n + col] = acc;
        }
    }
    Ok(())
}
