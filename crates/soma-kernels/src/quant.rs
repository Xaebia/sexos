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
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }
            // Affine min is stored non-negative as `m = -min_val` (clamped at 0 if all >= 0).
            let m = if vmin < 0.0 { -vmin } else { 0.0 };
            let span = vmax + m;
            let s = if span > 0.0 { span / 15.0 } else { 0.0 };
            sub_scales[sub] = s;
            sub_mins[sub] = m;
            if s > max_scale {
                max_scale = s;
            }
            if m > max_min {
                max_min = m;
            }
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
        acc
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

    for row in 0..rows {
        let mut acc = 0.0f32;
        let row_blocks = &weights[row * blocks_per_row..(row + 1) * blocks_per_row];
        for (b, blk) in row_blocks.iter().enumerate() {
            let mut x_blk = [0.0f32; QK_K];
            x_blk.copy_from_slice(&x[b * QK_K..(b + 1) * QK_K]);
            acc += blk.dot_f32(&x_blk);
        }
        out[row] = acc;
    }
    Ok(())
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
            let as_val = abs_f32(s);
            if as_val > max_abs_scale {
                max_abs_scale = as_val;
            }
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

    /// Compute fused dot product `sum(dequant(self)[i] * x[i])`.
    pub fn dot_f32(&self, x: &[f32; QK_K]) -> f32 {
        let d = f16_to_f32(self.d);
        let mut acc = 0.0f32;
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

                let s0 = self.scales[sc_off + is] as f32;
                let s2 = self.scales[sc_off + is + 2] as f32;
                let s4 = self.scales[sc_off + is + 4] as f32;
                let s6 = self.scales[sc_off + is + 6] as f32;

                acc += d
                    * (s0 * q1 * x[base + l]
                        + s2 * q2 * x[base + l + 32]
                        + s4 * q3 * x[base + l + 64]
                        + s6 * q4 * x[base + l + 96]);
            }
        }
        acc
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

    for row in 0..rows {
        let mut acc = 0.0f32;
        let row_blocks = &weights[row * blocks_per_row..(row + 1) * blocks_per_row];
        for (b, blk) in row_blocks.iter().enumerate() {
            let mut x_blk = [0.0f32; QK_K];
            x_blk.copy_from_slice(&x[b * QK_K..(b + 1) * QK_K]);
            acc += blk.dot_f32(&x_blk);
        }
        out[row] = acc;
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
