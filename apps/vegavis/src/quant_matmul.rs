// SPDX-License-Identifier: GPL-3.0-only
//! Block-quantized `Q4_0` / `Q4_K` / `Q8_0` kernels, fused dot products, cache-friendly
//! unrolled matrix-vector multiplication, x86-64 AVX2+FMA+F16C SIMD acceleration (inspired by
//! `alesha-pro/llm.asm`, MIT), and quantization SNR verification.
//!
//! Block layouts match GGML / GGUF binary representations byte-for-byte:
//! - [`BlockQ4_0`]: 18 bytes = 1 IEEE-754 `f16` scale (`d`) + 16 packed bytes (32 4-bit
//!   weights in split-half nibble order, bias `-8`).
//! - [`BlockQ8_0`]: 34 bytes = 1 IEEE-754 `f16` scale (`d`) + 32 signed `i8` weights.
//! - [`BlockQ4_K`]: 144 bytes = `d` (`f16`) + `dmin` (`f16`) + 12 bytes of packed 6-bit
//!   sub-block scales/mins + 128 packed nibble bytes (256 unsigned 4-bit weights).

use std::fmt;

/// Number of scalar weights per `Q4_0` block.
pub const QK4_0: usize = 32;
/// Number of scalar weights per `Q8_0` block.
pub const QK8_0: usize = 32;
/// Number of scalar weights per `Q4_K` super-block (8 sub-blocks of 32 weights).
pub const QK_K: usize = 256;
/// Encoded byte size of one `Q4_0` block (2-byte f16 scale + 16 nibble bytes).
pub const Q4_0_BLOCK_BYTES: usize = 18;
/// Encoded byte size of one `Q8_0` block (2-byte f16 scale + 32 int8 weights).
pub const Q8_0_BLOCK_BYTES: usize = 34;
/// Encoded byte size of one `Q4_K` super-block (2B `d` + 2B `dmin` + 12B scales + 128B qs).
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// Returns `true` when running on x86-64 with AVX2, FMA, and F16C enabled at runtime.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx2_fma_f16c() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
}

/// Errors returned by quantized kernel operations on shape or dimension mismatches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantError {
    /// Input length was not a multiple of the quantization block size (`32`).
    UnalignedLength { len: usize, block_size: usize },
    /// Matrix / vector dimensions did not match the supplied buffers.
    DimensionMismatch { expected: usize, actual: usize },
    /// Arithmetic overflow while computing buffer dimensions.
    Overflow,
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnalignedLength { len, block_size } => {
                write!(f, "length {len} is not a multiple of block size {block_size}")
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::Overflow => write!(f, "arithmetic overflow in quantized tensor dimensions"),
        }
    }
}

impl std::error::Error for QuantError {}

/// Converts an IEEE-754 binary16 (`f16`) bit pattern to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Normalize f16 subnormal: value = (-1)^sign * frac * 2^-24.
        let shift = (frac as u16).leading_zeros() - 5;
        let norm_frac = (frac << shift) & 0x03FF;
        let f32_exp = 113u32 - shift;
        return f32::from_bits(sign | (f32_exp << 23) | (norm_frac << 13));
    }

    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (frac << 13));
    }

    let f32_exp = exp + 112;
    f32::from_bits(sign | (f32_exp << 23) | (frac << 13))
}

/// Converts an `f32` value to an IEEE-754 binary16 (`f16`) bit pattern using
/// round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((frac >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }

    if unbiased < -14 {
        // Subnormal f16 range: -24 <= unbiased <= -15.
        let mant = frac | 0x0080_0000;
        let shift = (-1 - unbiased) as u32;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let mut q = mant >> shift;
        let rem = mant & mask;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }

    let mut h_exp = (unbiased + 15) as u32;
    let mut q = frac >> 13;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
        if q == 0x0400 {
            q = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }

    sign | ((h_exp as u16) << 10) | (q as u16)
}

/// GGML-compatible `Q4_0` quantization block (32 weights + 1 f16 scale = 18 bytes).
///
/// Nibble layout matches GGML split-half packing:
/// - Low nibble (`qs[j] & 0x0F`) stores weight index `j` (`0..16`).
/// - High nibble (`qs[j] >> 4`) stores weight index `j + 16` (`16..32`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_0 {
    /// IEEE-754 `f16` block scale factor.
    pub d: u16,
    /// 16 bytes holding 32 unsigned 4-bit nibbles (bias `-8`).
    pub qs: [u8; QK4_0 / 2],
}

impl BlockQ4_0 {
    /// Decodes a `BlockQ4_0` from an 18-byte little-endian GGUF slice.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Q4_0_BLOCK_BYTES {
            return None;
        }
        let d = u16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0u8; QK4_0 / 2];
        qs.copy_from_slice(&bytes[2..Q4_0_BLOCK_BYTES]);
        Some(Self { d, qs })
    }

    /// Serializes this block to its 18-byte little-endian GGUF representation.
    #[cfg(test)]
    pub fn to_bytes(self) -> [u8; Q4_0_BLOCK_BYTES] {
        let mut out = [0u8; Q4_0_BLOCK_BYTES];
        out[0..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..Q4_0_BLOCK_BYTES].copy_from_slice(&self.qs);
        out
    }

    /// Zero-copy borrows a contiguous GGUF `Q4_0` byte slice as `&[BlockQ4_0]` when
    /// running on a little-endian target with proper alignment and block-multiple length.
    ///
    /// Returns `None` if `bytes` is misaligned, has a non-multiple length, or on big-endian
    /// targets (callers can fall back to [`Self::vec_from_bytes`]).
    #[inline]
    pub fn slice_from_bytes(bytes: &[u8]) -> Option<&[Self]> {
        const _: () = assert!(std::mem::size_of::<BlockQ4_0>() == Q4_0_BLOCK_BYTES);
        if bytes.is_empty() {
            return Some(&[]);
        }
        #[cfg(target_endian = "little")]
        {
            if bytes.len() % Q4_0_BLOCK_BYTES != 0 {
                return None;
            }
            if (bytes.as_ptr() as usize) % std::mem::align_of::<Self>() != 0 {
                return None;
            }
            let count = bytes.len() / Q4_0_BLOCK_BYTES;
            // SAFETY: `BlockQ4_0` is `#[repr(C)]` with no padding (`size_of == 18`), all bit
            // patterns are valid for `u16` and `[u8; 16]`, alignment and length were verified
            // above, and target endianness is little-endian (matching GGUF).
            Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const Self, count) })
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = bytes;
            None
        }
    }

    /// Decodes a contiguous GGUF `Q4_0` tensor payload into a `Vec<BlockQ4_0>`.
    pub fn vec_from_bytes(bytes: &[u8]) -> Result<Vec<Self>, QuantError> {
        if bytes.len() % Q4_0_BLOCK_BYTES != 0 {
            return Err(QuantError::UnalignedLength {
                len: bytes.len(),
                block_size: Q4_0_BLOCK_BYTES,
            });
        }
        let mut out = Vec::with_capacity(bytes.len() / Q4_0_BLOCK_BYTES);
        for chunk in bytes.chunks_exact(Q4_0_BLOCK_BYTES) {
            if let Some(blk) = Self::from_bytes(chunk) {
                out.push(blk);
            }
        }
        Ok(out)
    }
}

/// GGML-compatible `Q8_0` quantization block (32 int8 weights + 1 f16 scale = 34 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    /// IEEE-754 `f16` block scale factor.
    pub d: u16,
    /// 32 signed 8-bit quantized weights (`-127..=127`).
    pub qs: [i8; QK8_0],
}

impl BlockQ8_0 {
    /// Decodes a `BlockQ8_0` from a 34-byte little-endian GGUF slice.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Q8_0_BLOCK_BYTES {
            return None;
        }
        let d = u16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0i8; QK8_0];
        for (dst, &src) in qs.iter_mut().zip(&bytes[2..Q8_0_BLOCK_BYTES]) {
            *dst = src as i8;
        }
        Some(Self { d, qs })
    }

    /// Serializes this block to its 34-byte little-endian GGUF representation.
    #[cfg(test)]
    pub fn to_bytes(self) -> [u8; Q8_0_BLOCK_BYTES] {
        let mut out = [0u8; Q8_0_BLOCK_BYTES];
        out[0..2].copy_from_slice(&self.d.to_le_bytes());
        for (dst, &src) in out[2..Q8_0_BLOCK_BYTES].iter_mut().zip(&self.qs) {
            *dst = src as u8;
        }
        out
    }

    /// Zero-copy borrows a contiguous GGUF `Q8_0` byte slice as `&[BlockQ8_0]` when
    /// running on a little-endian target with proper alignment and block-multiple length.
    ///
    /// Returns `None` if `bytes` is misaligned, has a non-multiple length, or on big-endian
    /// targets (callers can fall back to [`Self::vec_from_bytes`]).
    #[inline]
    pub fn slice_from_bytes(bytes: &[u8]) -> Option<&[Self]> {
        const _: () = assert!(std::mem::size_of::<BlockQ8_0>() == Q8_0_BLOCK_BYTES);
        if bytes.is_empty() {
            return Some(&[]);
        }
        #[cfg(target_endian = "little")]
        {
            if bytes.len() % Q8_0_BLOCK_BYTES != 0 {
                return None;
            }
            if (bytes.as_ptr() as usize) % std::mem::align_of::<Self>() != 0 {
                return None;
            }
            let count = bytes.len() / Q8_0_BLOCK_BYTES;
            // SAFETY: `BlockQ8_0` is `#[repr(C)]` with no padding (`size_of == 34`), all bit
            // patterns are valid for `u16` and `[i8; 32]`, alignment and length were verified
            // above, and target endianness is little-endian (matching GGUF).
            Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const Self, count) })
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = bytes;
            None
        }
    }

    /// Decodes a contiguous GGUF `Q8_0` tensor payload into a `Vec<BlockQ8_0>`.
    pub fn vec_from_bytes(bytes: &[u8]) -> Result<Vec<Self>, QuantError> {
        if bytes.len() % Q8_0_BLOCK_BYTES != 0 {
            return Err(QuantError::UnalignedLength {
                len: bytes.len(),
                block_size: Q8_0_BLOCK_BYTES,
            });
        }
        let mut out = Vec::with_capacity(bytes.len() / Q8_0_BLOCK_BYTES);
        for chunk in bytes.chunks_exact(Q8_0_BLOCK_BYTES) {
            if let Some(blk) = Self::from_bytes(chunk) {
                out.push(blk);
            }
        }
        Ok(out)
    }
}

/// GGML-compatible `Q4_K` super-block (256 weights = 8 sub-blocks of 32 weights = 144 bytes).
///
/// Layout matches `block_q4_K` in GGML / GGUF:
/// - `d`: `f16` super-block scale for quantized 6-bit sub-block scales.
/// - `dmin`: `f16` super-block scale for quantized 6-bit sub-block mins.
/// - `scales`: 12 bytes packing 8 x 6-bit scales and 8 x 6-bit mins.
/// - `qs`: 128 bytes (4 chunks of 32 bytes; in chunk `c`, low nibbles are sub-block `2*c`
///   and high nibbles are sub-block `2*c + 1`, unsigned in `0..=15`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_K {
    /// IEEE-754 `f16` super-block scale.
    pub d: u16,
    /// IEEE-754 `f16` super-block minimum scale.
    pub dmin: u16,
    /// Packed 6-bit sub-block scales and minimums (8 sub-blocks).
    pub scales: [u8; 12],
    /// 128 packed nibble bytes holding 256 unsigned 4-bit quantized weights.
    pub qs: [u8; QK_K / 2],
}

impl BlockQ4_K {
    /// Decodes a `BlockQ4_K` from a 144-byte little-endian GGUF slice.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Q4_K_BLOCK_BYTES {
            return None;
        }
        let d = u16::from_le_bytes([bytes[0], bytes[1]]);
        let dmin = u16::from_le_bytes([bytes[2], bytes[3]]);
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&bytes[4..16]);
        let mut qs = [0u8; QK_K / 2];
        qs.copy_from_slice(&bytes[16..Q4_K_BLOCK_BYTES]);
        Some(Self { d, dmin, scales, qs })
    }

    /// Serializes this super-block to its 144-byte little-endian GGUF representation.
    #[cfg(test)]
    pub fn to_bytes(self) -> [u8; Q4_K_BLOCK_BYTES] {
        let mut out = [0u8; Q4_K_BLOCK_BYTES];
        out[0..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..4].copy_from_slice(&self.dmin.to_le_bytes());
        out[4..16].copy_from_slice(&self.scales);
        out[16..Q4_K_BLOCK_BYTES].copy_from_slice(&self.qs);
        out
    }

    /// Zero-copy borrows a contiguous GGUF `Q4_K` byte slice as `&[BlockQ4_K]` when
    /// running on a little-endian target with proper alignment and super-block-multiple length.
    ///
    /// Returns `None` if `bytes` is misaligned, has a non-multiple length, or on big-endian
    /// targets (callers can fall back to [`Self::vec_from_bytes`]).
    #[inline]
    pub fn slice_from_bytes(bytes: &[u8]) -> Option<&[Self]> {
        const _: () = assert!(std::mem::size_of::<BlockQ4_K>() == Q4_K_BLOCK_BYTES);
        if bytes.is_empty() {
            return Some(&[]);
        }
        #[cfg(target_endian = "little")]
        {
            if bytes.len() % Q4_K_BLOCK_BYTES != 0 {
                return None;
            }
            if (bytes.as_ptr() as usize) % std::mem::align_of::<Self>() != 0 {
                return None;
            }
            let count = bytes.len() / Q4_K_BLOCK_BYTES;
            // SAFETY: `BlockQ4_K` is `#[repr(C)]` with no padding (`size_of == 144`), all bit
            // patterns are valid for `u16` and byte arrays, alignment and length were verified
            // above, and target endianness is little-endian (matching GGUF).
            Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const Self, count) })
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = bytes;
            None
        }
    }

    /// Decodes a contiguous GGUF `Q4_K` tensor payload into a `Vec<BlockQ4_K>`.
    pub fn vec_from_bytes(bytes: &[u8]) -> Result<Vec<Self>, QuantError> {
        if bytes.len() % Q4_K_BLOCK_BYTES != 0 {
            return Err(QuantError::UnalignedLength {
                len: bytes.len(),
                block_size: Q4_K_BLOCK_BYTES,
            });
        }
        let mut out = Vec::with_capacity(bytes.len() / Q4_K_BLOCK_BYTES);
        for chunk in bytes.chunks_exact(Q4_K_BLOCK_BYTES) {
            if let Some(blk) = Self::from_bytes(chunk) {
                out.push(blk);
            }
        }
        Ok(out)
    }

    /// Unpacks the 6-bit `(scale, min)` pair for sub-block `j` (`0..8`).
    #[inline]
    pub fn decode_scale_min(&self, j: usize) -> (u8, u8) {
        debug_assert!(j < 8);
        if j < 4 {
            (self.scales[j] & 63, self.scales[j + 4] & 63)
        } else {
            let sc = (self.scales[j + 4] & 0x0F) | ((self.scales[j - 4] >> 6) << 4);
            let m = (self.scales[j + 4] >> 4) | ((self.scales[j] >> 6) << 4);
            (sc, m)
        }
    }
}

/// Quantizes 32 `f32` weights into a single [`BlockQ4_0`].
#[cfg(test)]
pub fn quantize_block_q4_0(src: &[f32; QK4_0]) -> BlockQ4_0 {
    let mut amax = 0.0f32;
    let mut signed_max = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > amax {
            amax = av;
            signed_max = v;
        }
    }

    let d_raw = signed_max / -8.0;
    let d_f16 = f32_to_f16(d_raw);
    let d_quant = f16_to_f32(d_f16);
    let inv_d = if d_quant != 0.0 { 1.0 / d_quant } else { 0.0 };

    let mut qs = [0u8; QK4_0 / 2];
    for j in 0..(QK4_0 / 2) {
        let v0 = src[j] * inv_d;
        let v1 = src[j + 16] * inv_d;
        let q0 = (v0 + 8.5).floor().clamp(0.0, 15.0) as u8;
        let q1 = (v1 + 8.5).floor().clamp(0.0, 15.0) as u8;
        qs[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
    }

    BlockQ4_0 { d: d_f16, qs }
}

/// Dequantizes a single [`BlockQ4_0`] back into 32 `f32` weights.
#[cfg(test)]
pub fn dequantize_block_q4_0(block: &BlockQ4_0) -> [f32; QK4_0] {
    let d = f16_to_f32(block.d);
    let mut out = [0.0f32; QK4_0];
    for j in 0..(QK4_0 / 2) {
        let packed = block.qs[j];
        let q0 = i32::from(packed & 0x0F) - 8;
        let q1 = i32::from(packed >> 4) - 8;
        out[j] = (q0 as f32) * d;
        out[j + 16] = (q1 as f32) * d;
    }
    out
}

/// Quantizes an `f32` slice (length must be a multiple of 32) into `Q4_0` blocks.
#[cfg(test)]
pub fn quantize_q4_0(src: &[f32]) -> Result<Vec<BlockQ4_0>, QuantError> {
    if src.len() % QK4_0 != 0 {
        return Err(QuantError::UnalignedLength {
            len: src.len(),
            block_size: QK4_0,
        });
    }
    let mut out = Vec::with_capacity(src.len() / QK4_0);
    for chunk in src.chunks_exact(QK4_0) {
        let arr: &[f32; QK4_0] = chunk.try_into().unwrap();
        out.push(quantize_block_q4_0(arr));
    }
    Ok(out)
}

/// Dequantizes a slice of `Q4_0` blocks into a contiguous `Vec<f32>`.
#[cfg(test)]
pub fn dequantize_q4_0(blocks: &[BlockQ4_0]) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks.len() * QK4_0);
    for blk in blocks {
        out.extend_from_slice(&dequantize_block_q4_0(blk));
    }
    out
}

/// Quantizes 32 `f32` weights into a single [`BlockQ8_0`].
pub fn quantize_block_q8_0(src: &[f32; QK8_0]) -> BlockQ8_0 {
    let mut amax = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > amax {
            amax = av;
        }
    }

    let d_raw = amax / 127.0;
    let d_f16 = f32_to_f16(d_raw);
    let d_quant = f16_to_f32(d_f16);
    let inv_d = if d_quant != 0.0 { 1.0 / d_quant } else { 0.0 };

    let mut qs = [0i8; QK8_0];
    for (dst, &v) in qs.iter_mut().zip(src.iter()) {
        *dst = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
    }

    BlockQ8_0 { d: d_f16, qs }
}

/// Dequantizes a single [`BlockQ8_0`] back into 32 `f32` weights.
#[cfg(test)]
pub fn dequantize_block_q8_0(block: &BlockQ8_0) -> [f32; QK8_0] {
    let d = f16_to_f32(block.d);
    let mut out = [0.0f32; QK8_0];
    for (dst, &q) in out.iter_mut().zip(block.qs.iter()) {
        *dst = f32::from(q) * d;
    }
    out
}

/// Quantizes an `f32` slice (length must be a multiple of 32) into `Q8_0` blocks.
///
/// Uses the x86-64 AVX2+FMA+F16C vector quantizer when available at runtime, falling back
/// to the pure-Rust scalar implementation otherwise.
pub fn quantize_q8_0(src: &[f32]) -> Result<Vec<BlockQ8_0>, QuantError> {
    if src.len() % QK8_0 != 0 {
        return Err(QuantError::UnalignedLength {
            len: src.len(),
            block_size: QK8_0,
        });
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support verified above and `src.len() % QK8_0 == 0`.
        return Ok(unsafe { avx2::quantize_q8_0_avx2(src) });
    }
    Ok(quantize_q8_0_scalar(src))
}

#[inline]
fn quantize_q8_0_scalar(src: &[f32]) -> Vec<BlockQ8_0> {
    let mut out = Vec::with_capacity(src.len() / QK8_0);
    for chunk in src.chunks_exact(QK8_0) {
        let arr: &[f32; QK8_0] = chunk.try_into().unwrap();
        out.push(quantize_block_q8_0(arr));
    }
    out
}

/// Dequantizes a slice of `Q8_0` blocks into a contiguous `Vec<f32>`.
#[cfg(test)]
pub fn dequantize_q8_0(blocks: &[BlockQ8_0]) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks.len() * QK8_0);
    for blk in blocks {
        out.extend_from_slice(&dequantize_block_q8_0(blk));
    }
    out
}

/// Quantizes 256 `f32` weights into a single GGML-compatible [`BlockQ4_K`] super-block.
#[cfg(test)]
pub fn quantize_block_q4_k(src: &[f32; QK_K]) -> BlockQ4_K {
    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;

    for j in 0..8 {
        let sub = &src[j * 32..(j + 1) * 32];
        let mut vmin = sub[0];
        let mut vmax = sub[0];
        for &v in &sub[1..] {
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
        let m = (-vmin).max(0.0);
        let span = (vmax + m).max(0.0);
        let sc = span / 15.0;
        sub_scales[j] = sc;
        sub_mins[j] = m;
        if sc > max_scale {
            max_scale = sc;
        }
        if m > max_min {
            max_min = m;
        }
    }

    let d_f16 = f32_to_f16(max_scale / 63.0);
    let dmin_f16 = f32_to_f16(max_min / 63.0);
    let d = f16_to_f32(d_f16);
    let dmin = f16_to_f32(dmin_f16);
    let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let inv_dmin = if dmin != 0.0 { 1.0 / dmin } else { 0.0 };

    let mut q_scales = [0u8; 8];
    let mut q_mins = [0u8; 8];
    for j in 0..8 {
        q_scales[j] = (sub_scales[j] * inv_d).round().clamp(0.0, 63.0) as u8;
        q_mins[j] = (sub_mins[j] * inv_dmin).round().clamp(0.0, 63.0) as u8;
    }

    let mut scales = [0u8; 12];
    for j in 0..4 {
        scales[j] = q_scales[j] & 63;
        scales[j + 4] = q_mins[j] & 63;
    }
    for j in 4..8 {
        scales[j + 4] = (q_scales[j] & 0x0F) | ((q_mins[j] & 0x0F) << 4);
        scales[j - 4] |= (q_scales[j] >> 4) << 6;
        scales[j] |= (q_mins[j] >> 4) << 6;
    }

    let mut qs = [0u8; QK_K / 2];
    for c in 0..4 {
        let j_lo = c * 2;
        let j_hi = c * 2 + 1;
        let sc_lo = d * f32::from(q_scales[j_lo]);
        let m_lo = dmin * f32::from(q_mins[j_lo]);
        let inv_lo = if sc_lo != 0.0 { 1.0 / sc_lo } else { 0.0 };

        let sc_hi = d * f32::from(q_scales[j_hi]);
        let m_hi = dmin * f32::from(q_mins[j_hi]);
        let inv_hi = if sc_hi != 0.0 { 1.0 / sc_hi } else { 0.0 };

        let base = c * 64;
        for l in 0..32 {
            let q0 = ((src[base + l] + m_lo) * inv_lo)
                .round()
                .clamp(0.0, 15.0) as u8;
            let q1 = ((src[base + 32 + l] + m_hi) * inv_hi)
                .round()
                .clamp(0.0, 15.0) as u8;
            qs[c * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }

    BlockQ4_K {
        d: d_f16,
        dmin: dmin_f16,
        scales,
        qs,
    }
}

/// Dequantizes a single [`BlockQ4_K`] super-block back into 256 `f32` weights.
#[cfg(test)]
pub fn dequantize_block_q4_k(block: &BlockQ4_K) -> [f32; QK_K] {
    let d = f16_to_f32(block.d);
    let dmin = f16_to_f32(block.dmin);
    let mut out = [0.0f32; QK_K];

    for c in 0..4 {
        let (sc_lo, m_lo) = block.decode_scale_min(c * 2);
        let (sc_hi, m_hi) = block.decode_scale_min(c * 2 + 1);
        let d_lo = d * f32::from(sc_lo);
        let min_lo = dmin * f32::from(m_lo);
        let d_hi = d * f32::from(sc_hi);
        let min_hi = dmin * f32::from(m_hi);

        let base = c * 64;
        for l in 0..32 {
            let packed = block.qs[c * 32 + l];
            out[base + l] = d_lo * f32::from(packed & 0x0F) - min_lo;
            out[base + 32 + l] = d_hi * f32::from(packed >> 4) - min_hi;
        }
    }
    out
}

/// Quantizes an `f32` slice (length must be a multiple of 256) into `Q4_K` super-blocks.
#[cfg(test)]
pub fn quantize_q4_k(src: &[f32]) -> Result<Vec<BlockQ4_K>, QuantError> {
    if src.len() % QK_K != 0 {
        return Err(QuantError::UnalignedLength {
            len: src.len(),
            block_size: QK_K,
        });
    }
    let mut out = Vec::with_capacity(src.len() / QK_K);
    for chunk in src.chunks_exact(QK_K) {
        let arr: &[f32; QK_K] = chunk.try_into().unwrap();
        out.push(quantize_block_q4_k(arr));
    }
    Ok(out)
}

/// Dequantizes a slice of `Q4_K` super-blocks into a contiguous `Vec<f32>`.
#[cfg(test)]
pub fn dequantize_q4_k(blocks: &[BlockQ4_K]) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks.len() * QK_K);
    for blk in blocks {
        out.extend_from_slice(&dequantize_block_q4_k(blk));
    }
    out
}

/// Fused inner kernel for one `Q4_0` block against 32 `f32` activations with 4-way unrolled
/// accumulation (scale applied once per block).
#[cfg(test)]
#[inline]
fn dot_block_q4_0_f32(blk: &BlockQ4_0, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK4_0);
    let d = f16_to_f32(blk.d);
    if d == 0.0 {
        return 0.0;
    }

    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    // Unroll 4 packed bytes (= 8 weights: 4 low-half + 4 high-half) per iteration.
    let mut j = 0usize;
    while j < 16 {
        let b0 = blk.qs[j];
        let b1 = blk.qs[j + 1];
        let b2 = blk.qs[j + 2];
        let b3 = blk.qs[j + 3];

        s0 += ((i32::from(b0 & 0x0F) - 8) as f32) * x[j]
            + ((i32::from(b0 >> 4) - 8) as f32) * x[j + 16];
        s1 += ((i32::from(b1 & 0x0F) - 8) as f32) * x[j + 1]
            + ((i32::from(b1 >> 4) - 8) as f32) * x[j + 17];
        s2 += ((i32::from(b2 & 0x0F) - 8) as f32) * x[j + 2]
            + ((i32::from(b2 >> 4) - 8) as f32) * x[j + 18];
        s3 += ((i32::from(b3 & 0x0F) - 8) as f32) * x[j + 3]
            + ((i32::from(b3 >> 4) - 8) as f32) * x[j + 19];

        j += 4;
    }

    d * ((s0 + s1) + (s2 + s3))
}

/// Fused inner kernel for one `Q8_0` block against 32 `f32` activations with 4-way unrolled
/// accumulation (scale applied once per block).
#[cfg(test)]
#[inline]
fn dot_block_q8_0_f32(blk: &BlockQ8_0, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK8_0);
    let d = f16_to_f32(blk.d);
    if d == 0.0 {
        return 0.0;
    }

    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let mut j = 0usize;
    while j < QK8_0 {
        s0 += f32::from(blk.qs[j]) * x[j];
        s1 += f32::from(blk.qs[j + 1]) * x[j + 1];
        s2 += f32::from(blk.qs[j + 2]) * x[j + 2];
        s3 += f32::from(blk.qs[j + 3]) * x[j + 3];
        j += 4;
    }

    d * ((s0 + s1) + (s2 + s3))
}

/// Integer-accumulated fused inner kernel for one `Q4_0` block against one `Q8_0` block.
#[inline]
fn dot_block_q4_0_q8_0(w: &BlockQ4_0, x: &BlockQ8_0) -> f32 {
    let scale = f16_to_f32(w.d) * f16_to_f32(x.d);
    if scale == 0.0 {
        return 0.0;
    }

    let mut i0 = 0i32;
    let mut i1 = 0i32;
    let mut i2 = 0i32;
    let mut i3 = 0i32;

    let mut j = 0usize;
    while j < 16 {
        let b0 = w.qs[j];
        let b1 = w.qs[j + 1];
        let b2 = w.qs[j + 2];
        let b3 = w.qs[j + 3];

        i0 += (i32::from(b0 & 0x0F) - 8) * i32::from(x.qs[j])
            + (i32::from(b0 >> 4) - 8) * i32::from(x.qs[j + 16]);
        i1 += (i32::from(b1 & 0x0F) - 8) * i32::from(x.qs[j + 1])
            + (i32::from(b1 >> 4) - 8) * i32::from(x.qs[j + 17]);
        i2 += (i32::from(b2 & 0x0F) - 8) * i32::from(x.qs[j + 2])
            + (i32::from(b2 >> 4) - 8) * i32::from(x.qs[j + 18]);
        i3 += (i32::from(b3 & 0x0F) - 8) * i32::from(x.qs[j + 3])
            + (i32::from(b3 >> 4) - 8) * i32::from(x.qs[j + 19]);

        j += 4;
    }

    scale * ((i0 + i1 + i2 + i3) as f32)
}

/// Integer-accumulated fused inner kernel for one `Q8_0` block against one `Q8_0` block.
#[inline]
fn dot_block_q8_0_q8_0(w: &BlockQ8_0, x: &BlockQ8_0) -> f32 {
    let scale = f16_to_f32(w.d) * f16_to_f32(x.d);
    if scale == 0.0 {
        return 0.0;
    }

    let mut i0 = 0i32;
    let mut i1 = 0i32;
    let mut i2 = 0i32;
    let mut i3 = 0i32;

    let mut j = 0usize;
    while j < QK8_0 {
        i0 += i32::from(w.qs[j]) * i32::from(x.qs[j]);
        i1 += i32::from(w.qs[j + 1]) * i32::from(x.qs[j + 1]);
        i2 += i32::from(w.qs[j + 2]) * i32::from(x.qs[j + 2]);
        i3 += i32::from(w.qs[j + 3]) * i32::from(x.qs[j + 3]);
        j += 4;
    }

    scale * ((i0 + i1 + i2 + i3) as f32)
}

/// Fused inner kernel for one `Q4_K` super-block (256 weights) against 256 `f32` activations.
#[cfg(test)]
#[inline]
fn dot_block_q4_k_f32(w: &BlockQ4_K, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK_K);
    let d = f16_to_f32(w.d);
    let dmin = f16_to_f32(w.dmin);
    if d == 0.0 && dmin == 0.0 {
        return 0.0;
    }

    let mut total = 0.0f32;
    for c in 0..4 {
        let (sc_lo, m_lo) = w.decode_scale_min(c * 2);
        let (sc_hi, m_hi) = w.decode_scale_min(c * 2 + 1);
        let d_lo = d * f32::from(sc_lo);
        let min_lo = dmin * f32::from(m_lo);
        let d_hi = d * f32::from(sc_hi);
        let min_hi = dmin * f32::from(m_hi);

        let base = c * 64;
        let mut qx_lo = 0.0f32;
        let mut sx_lo = 0.0f32;
        let mut qx_hi = 0.0f32;
        let mut sx_hi = 0.0f32;

        for l in 0..32 {
            let packed = w.qs[c * 32 + l];
            let x0 = x[base + l];
            let x1 = x[base + 32 + l];
            qx_lo += f32::from(packed & 0x0F) * x0;
            sx_lo += x0;
            qx_hi += f32::from(packed >> 4) * x1;
            sx_hi += x1;
        }

        total += (d_lo * qx_lo - min_lo * sx_lo) + (d_hi * qx_hi - min_hi * sx_hi);
    }
    total
}

/// Integer-accumulated fused inner kernel for one `Q4_K` super-block against 8 `Q8_0` blocks.
#[inline]
fn dot_block_q4_k_q8_0(w: &BlockQ4_K, x: &[BlockQ8_0]) -> f32 {
    debug_assert!(x.len() >= 8);
    let d = f16_to_f32(w.d);
    let dmin = f16_to_f32(w.dmin);
    if d == 0.0 && dmin == 0.0 {
        return 0.0;
    }

    let mut total = 0.0f32;
    for c in 0..4 {
        let (sc_lo, m_lo) = w.decode_scale_min(c * 2);
        let (sc_hi, m_hi) = w.decode_scale_min(c * 2 + 1);
        let x_lo = &x[c * 2];
        let x_hi = &x[c * 2 + 1];
        let dx_lo = f16_to_f32(x_lo.d);
        let dx_hi = f16_to_f32(x_hi.d);

        let mut dot_lo = 0i32;
        let mut sum_lo = 0i32;
        let mut dot_hi = 0i32;
        let mut sum_hi = 0i32;

        for l in 0..32 {
            let packed = w.qs[c * 32 + l];
            let ql = i32::from(packed & 0x0F);
            let qh = i32::from(packed >> 4);
            let xl = i32::from(x_lo.qs[l]);
            let xh = i32::from(x_hi.qs[l]);
            dot_lo += ql * xl;
            sum_lo += xl;
            dot_hi += qh * xh;
            sum_hi += xh;
        }

        total += dx_lo * (d * f32::from(sc_lo) * (dot_lo as f32) - dmin * f32::from(m_lo) * (sum_lo as f32));
        total += dx_hi * (d * f32::from(sc_hi) * (dot_hi as f32) - dmin * f32::from(m_hi) * (sum_hi as f32));
    }
    total
}

#[cfg(test)]
#[inline]
fn dot_q4_0_f32_scalar(w_blocks: &[BlockQ4_0], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, x_chunk) in w_blocks.iter().zip(x.chunks_exact(QK4_0)) {
        acc += dot_block_q4_0_f32(blk, x_chunk);
    }
    acc
}

#[inline]
fn dot_q4_0_q8_0_scalar(w_blocks: &[BlockQ4_0], x_blocks: &[BlockQ8_0]) -> f32 {
    let mut acc = 0.0f32;
    for (wb, xb) in w_blocks.iter().zip(x_blocks.iter()) {
        acc += dot_block_q4_0_q8_0(wb, xb);
    }
    acc
}

#[cfg(test)]
#[inline]
fn dot_q8_0_f32_scalar(w_blocks: &[BlockQ8_0], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, x_chunk) in w_blocks.iter().zip(x.chunks_exact(QK8_0)) {
        acc += dot_block_q8_0_f32(blk, x_chunk);
    }
    acc
}

#[inline]
fn dot_q8_0_q8_0_scalar(w_blocks: &[BlockQ8_0], x_blocks: &[BlockQ8_0]) -> f32 {
    let mut acc = 0.0f32;
    for (wb, xb) in w_blocks.iter().zip(x_blocks.iter()) {
        acc += dot_block_q8_0_q8_0(wb, xb);
    }
    acc
}

#[cfg(test)]
#[inline]
fn dot_q4_k_f32_scalar(w_blocks: &[BlockQ4_K], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, x_chunk) in w_blocks.iter().zip(x.chunks_exact(QK_K)) {
        acc += dot_block_q4_k_f32(blk, x_chunk);
    }
    acc
}

#[inline]
fn dot_q4_k_q8_0_scalar(w_blocks: &[BlockQ4_K], x_blocks: &[BlockQ8_0]) -> f32 {
    let mut acc = 0.0f32;
    for (wb, xb) in w_blocks.iter().zip(x_blocks.chunks_exact(8)) {
        acc += dot_block_q4_k_q8_0(wb, xb);
    }
    acc
}

/// Fused quantized dot product between `Q4_0` weights and an `f32` activation vector.
#[cfg(test)]
pub fn dot_q4_0_f32(w_blocks: &[BlockQ4_0], x: &[f32]) -> Result<f32, QuantError> {
    let expected = w_blocks
        .len()
        .checked_mul(QK4_0)
        .ok_or(QuantError::Overflow)?;
    if x.len() != expected {
        return Err(QuantError::DimensionMismatch {
            expected,
            actual: x.len(),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support verified above and slice lengths match.
        return Ok(unsafe { avx2::dot_q4_0_f32_avx2(w_blocks, x) });
    }
    Ok(dot_q4_0_f32_scalar(w_blocks, x))
}

/// Fused integer-accumulated dot product between `Q4_0` weights and `Q8_0` activations.
pub fn dot_q4_0_q8_0(w_blocks: &[BlockQ4_0], x_blocks: &[BlockQ8_0]) -> Result<f32, QuantError> {
    if w_blocks.len() != x_blocks.len() {
        return Err(QuantError::DimensionMismatch {
            expected: w_blocks.len(),
            actual: x_blocks.len(),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support verified above and slice lengths match.
        return Ok(unsafe { avx2::dot_q4_0_q8_0_avx2(w_blocks, x_blocks) });
    }
    Ok(dot_q4_0_q8_0_scalar(w_blocks, x_blocks))
}

/// Fused quantized dot product between `Q8_0` weights and an `f32` activation vector.
#[cfg(test)]
pub fn dot_q8_0_f32(w_blocks: &[BlockQ8_0], x: &[f32]) -> Result<f32, QuantError> {
    let expected = w_blocks
        .len()
        .checked_mul(QK8_0)
        .ok_or(QuantError::Overflow)?;
    if x.len() != expected {
        return Err(QuantError::DimensionMismatch {
            expected,
            actual: x.len(),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support verified above and slice lengths match.
        return Ok(unsafe { avx2::dot_q8_0_f32_avx2(w_blocks, x) });
    }
    Ok(dot_q8_0_f32_scalar(w_blocks, x))
}

/// Fused integer-accumulated dot product between `Q8_0` weights and `Q8_0` activations.
///
/// Uses the `llm.asm` `FAST_Q8=1` INT8xINT8 AVX2+FMA+F16C kernel (`vpabsb` + `vpsignb` +
/// `vpmaddubsw` + `vpmaddwd` + `vcvtph2ps` + `vfmadd231ps`) on x86-64 CPUs with support.
pub fn dot_q8_0_q8_0(w_blocks: &[BlockQ8_0], x_blocks: &[BlockQ8_0]) -> Result<f32, QuantError> {
    if w_blocks.len() != x_blocks.len() {
        return Err(QuantError::DimensionMismatch {
            expected: w_blocks.len(),
            actual: x_blocks.len(),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support verified above and slice lengths match.
        return Ok(unsafe { avx2::dot_q8_0_q8_0_avx2(w_blocks, x_blocks) });
    }
    Ok(dot_q8_0_q8_0_scalar(w_blocks, x_blocks))
}

/// Fused quantized dot product between `Q4_K` super-blocks and an `f32` activation vector.
#[cfg(test)]
pub fn dot_q4_k_f32(w_blocks: &[BlockQ4_K], x: &[f32]) -> Result<f32, QuantError> {
    let expected = w_blocks
        .len()
        .checked_mul(QK_K)
        .ok_or(QuantError::Overflow)?;
    if x.len() != expected {
        return Err(QuantError::DimensionMismatch {
            expected,
            actual: x.len(),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support verified above and slice lengths match.
        return Ok(unsafe { avx2::dot_q4_k_f32_avx2(w_blocks, x) });
    }
    Ok(dot_q4_k_f32_scalar(w_blocks, x))
}

/// Fused integer-accumulated dot product between `Q4_K` super-blocks and `Q8_0` activations.
///
/// Requires `x_blocks.len() == w_blocks.len() * 8` (8 `Q8_0` blocks per 256-weight `Q4_K`
/// super-block).
pub fn dot_q4_k_q8_0(w_blocks: &[BlockQ4_K], x_blocks: &[BlockQ8_0]) -> Result<f32, QuantError> {
    let expected = w_blocks.len().checked_mul(8).ok_or(QuantError::Overflow)?;
    if x_blocks.len() != expected {
        return Err(QuantError::DimensionMismatch {
            expected,
            actual: x_blocks.len(),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support verified above and slice lengths match.
        return Ok(unsafe { avx2::dot_q4_k_q8_0_avx2(w_blocks, x_blocks) });
    }
    Ok(dot_q4_k_q8_0_scalar(w_blocks, x_blocks))
}

/// Cache-friendly 4-row-tiled fused matrix-vector multiply: `out = W_q4_0 * x`.
///
/// Reuses each 32-element activation tile of `x` across 4 weight rows simultaneously to keep
/// `x` hot in L1 cache and reduce memory traffic. Dispatches to AVX2+FMA+F16C when available.
#[cfg(test)]
pub fn matvec_q4_0(
    weights: &[BlockQ4_0],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if cols % QK4_0 != 0 {
        return Err(QuantError::UnalignedLength {
            len: cols,
            block_size: QK4_0,
        });
    }
    if x.len() != cols {
        return Err(QuantError::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(QuantError::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    let blocks_per_row = cols / QK4_0;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(QuantError::Overflow)?;
    if weights.len() != expected_blocks {
        return Err(QuantError::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support and all buffer dimensions were verified above.
        unsafe { avx2::matvec_q4_0_f32_avx2(weights, x, rows, blocks_per_row, out) };
        return Ok(());
    }

    matvec_q4_0_scalar(weights, x, rows, blocks_per_row, out);
    Ok(())
}

#[cfg(test)]
fn matvec_q4_0_scalar(
    weights: &[BlockQ4_0],
    x: &[f32],
    rows: usize,
    blocks_per_row: usize,
    out: &mut [f32],
) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let row0 = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        let row1 = &weights[(r + 1) * blocks_per_row..(r + 2) * blocks_per_row];
        let row2 = &weights[(r + 2) * blocks_per_row..(r + 3) * blocks_per_row];
        let row3 = &weights[(r + 3) * blocks_per_row..(r + 4) * blocks_per_row];

        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;

        for b in 0..blocks_per_row {
            let x_tile = &x[b * QK4_0..(b + 1) * QK4_0];
            a0 += dot_block_q4_0_f32(&row0[b], x_tile);
            a1 += dot_block_q4_0_f32(&row1[b], x_tile);
            a2 += dot_block_q4_0_f32(&row2[b], x_tile);
            a3 += dot_block_q4_0_f32(&row3[b], x_tile);
        }

        out[r] = a0;
        out[r + 1] = a1;
        out[r + 2] = a2;
        out[r + 3] = a3;
        r += 4;
    }

    while r < rows {
        let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        let mut acc = 0.0f32;
        for b in 0..blocks_per_row {
            let x_tile = &x[b * QK4_0..(b + 1) * QK4_0];
            acc += dot_block_q4_0_f32(&row[b], x_tile);
        }
        out[r] = acc;
        r += 1;
    }
}

/// Fast quantized-activation matrix-vector multiply: `out = W_q4_0 * quantize_q8_0(x)`.
///
/// Quantizes `x` on the fly once into `Q8_0` blocks and runs integer INT8xINT8 dot products
/// across all rows (matching `llm.asm`'s `matmul_q4_0_range`).
pub fn matvec_q4_0_fast(
    weights: &[BlockQ4_0],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if cols % QK4_0 != 0 {
        return Err(QuantError::UnalignedLength {
            len: cols,
            block_size: QK4_0,
        });
    }
    if x.len() != cols {
        return Err(QuantError::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(QuantError::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    let blocks_per_row = cols / QK4_0;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(QuantError::Overflow)?;
    if weights.len() != expected_blocks {
        return Err(QuantError::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }

    let x_q8 = quantize_q8_0(x)?;

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support and all buffer dimensions were verified above.
        unsafe { avx2::matvec_q4_0_q8_0_avx2(weights, &x_q8, rows, blocks_per_row, out) };
        return Ok(());
    }

    matvec_q4_0_q8_0_scalar(weights, &x_q8, rows, blocks_per_row, out);
    Ok(())
}

fn matvec_q4_0_q8_0_scalar(
    weights: &[BlockQ4_0],
    x_q8: &[BlockQ8_0],
    rows: usize,
    blocks_per_row: usize,
    out: &mut [f32],
) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let row0 = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        let row1 = &weights[(r + 1) * blocks_per_row..(r + 2) * blocks_per_row];
        let row2 = &weights[(r + 2) * blocks_per_row..(r + 3) * blocks_per_row];
        let row3 = &weights[(r + 3) * blocks_per_row..(r + 4) * blocks_per_row];

        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;

        for b in 0..blocks_per_row {
            let xb = &x_q8[b];
            a0 += dot_block_q4_0_q8_0(&row0[b], xb);
            a1 += dot_block_q4_0_q8_0(&row1[b], xb);
            a2 += dot_block_q4_0_q8_0(&row2[b], xb);
            a3 += dot_block_q4_0_q8_0(&row3[b], xb);
        }

        out[r] = a0;
        out[r + 1] = a1;
        out[r + 2] = a2;
        out[r + 3] = a3;
        r += 4;
    }

    while r < rows {
        let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        let mut acc = 0.0f32;
        for b in 0..blocks_per_row {
            acc += dot_block_q4_0_q8_0(&row[b], &x_q8[b]);
        }
        out[r] = acc;
        r += 1;
    }
}

/// Cache-friendly 4-row-tiled fused matrix-vector multiply: `out = W_q8_0 * x`.
///
/// Dispatches to AVX2+FMA+F16C when available on x86-64.
#[cfg(test)]
pub fn matvec_q8_0(
    weights: &[BlockQ8_0],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if cols % QK8_0 != 0 {
        return Err(QuantError::UnalignedLength {
            len: cols,
            block_size: QK8_0,
        });
    }
    if x.len() != cols {
        return Err(QuantError::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(QuantError::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    let blocks_per_row = cols / QK8_0;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(QuantError::Overflow)?;
    if weights.len() != expected_blocks {
        return Err(QuantError::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support and all buffer dimensions were verified above.
        unsafe { avx2::matvec_q8_0_f32_avx2(weights, x, rows, blocks_per_row, out) };
        return Ok(());
    }

    matvec_q8_0_scalar(weights, x, rows, blocks_per_row, out);
    Ok(())
}

#[cfg(test)]
fn matvec_q8_0_scalar(
    weights: &[BlockQ8_0],
    x: &[f32],
    rows: usize,
    blocks_per_row: usize,
    out: &mut [f32],
) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let row0 = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        let row1 = &weights[(r + 1) * blocks_per_row..(r + 2) * blocks_per_row];
        let row2 = &weights[(r + 2) * blocks_per_row..(r + 3) * blocks_per_row];
        let row3 = &weights[(r + 3) * blocks_per_row..(r + 4) * blocks_per_row];

        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;

        for b in 0..blocks_per_row {
            let x_tile = &x[b * QK8_0..(b + 1) * QK8_0];
            a0 += dot_block_q8_0_f32(&row0[b], x_tile);
            a1 += dot_block_q8_0_f32(&row1[b], x_tile);
            a2 += dot_block_q8_0_f32(&row2[b], x_tile);
            a3 += dot_block_q8_0_f32(&row3[b], x_tile);
        }

        out[r] = a0;
        out[r + 1] = a1;
        out[r + 2] = a2;
        out[r + 3] = a3;
        r += 4;
    }

    while r < rows {
        let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        let mut acc = 0.0f32;
        for b in 0..blocks_per_row {
            let x_tile = &x[b * QK8_0..(b + 1) * QK8_0];
            acc += dot_block_q8_0_f32(&row[b], x_tile);
        }
        out[r] = acc;
        r += 1;
    }
}

/// Fast quantized-activation `Q8_0 x Q8_0` matrix-vector multiply matching `llm.asm`'s
/// `FAST_Q8=1` technique: quantizes `x: &[f32]` on the fly into `Q8_0` blocks once, then
/// computes `out = W_q8_0 * x_q8` using INT8xINT8 (`vpmaddubsw`/`vpmaddwd`) on AVX2+FMA+F16C
/// or pure-Rust integer accumulation on fallback targets.
pub fn matvec_q8_0_fast(
    weights: &[BlockQ8_0],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if cols % QK8_0 != 0 {
        return Err(QuantError::UnalignedLength {
            len: cols,
            block_size: QK8_0,
        });
    }
    if x.len() != cols {
        return Err(QuantError::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(QuantError::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    let blocks_per_row = cols / QK8_0;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(QuantError::Overflow)?;
    if weights.len() != expected_blocks {
        return Err(QuantError::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }

    let x_q8 = quantize_q8_0(x)?;

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support and all buffer dimensions were verified above.
        unsafe { avx2::matvec_q8_0_q8_0_avx2(weights, &x_q8, rows, blocks_per_row, out) };
        return Ok(());
    }

    matvec_q8_0_q8_0_scalar(weights, &x_q8, rows, blocks_per_row, out);
    Ok(())
}

fn matvec_q8_0_q8_0_scalar(
    weights: &[BlockQ8_0],
    x_q8: &[BlockQ8_0],
    rows: usize,
    blocks_per_row: usize,
    out: &mut [f32],
) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let row0 = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        let row1 = &weights[(r + 1) * blocks_per_row..(r + 2) * blocks_per_row];
        let row2 = &weights[(r + 2) * blocks_per_row..(r + 3) * blocks_per_row];
        let row3 = &weights[(r + 3) * blocks_per_row..(r + 4) * blocks_per_row];

        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;

        for b in 0..blocks_per_row {
            let xb = &x_q8[b];
            a0 += dot_block_q8_0_q8_0(&row0[b], xb);
            a1 += dot_block_q8_0_q8_0(&row1[b], xb);
            a2 += dot_block_q8_0_q8_0(&row2[b], xb);
            a3 += dot_block_q8_0_q8_0(&row3[b], xb);
        }

        out[r] = a0;
        out[r + 1] = a1;
        out[r + 2] = a2;
        out[r + 3] = a3;
        r += 4;
    }

    while r < rows {
        let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        let mut acc = 0.0f32;
        for b in 0..blocks_per_row {
            acc += dot_block_q8_0_q8_0(&row[b], &x_q8[b]);
        }
        out[r] = acc;
        r += 1;
    }
}

/// Fused matrix-vector multiply: `out = W_q4_k * x` (with `cols % 256 == 0`).
#[cfg(test)]
pub fn matvec_q4_k(
    weights: &[BlockQ4_K],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if cols % QK_K != 0 {
        return Err(QuantError::UnalignedLength {
            len: cols,
            block_size: QK_K,
        });
    }
    if x.len() != cols {
        return Err(QuantError::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(QuantError::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    let blocks_per_row = cols / QK_K;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(QuantError::Overflow)?;
    if weights.len() != expected_blocks {
        return Err(QuantError::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support and all buffer dimensions were verified above.
        unsafe { avx2::matvec_q4_k_f32_avx2(weights, x, rows, blocks_per_row, out) };
        return Ok(());
    }

    matvec_q4_k_scalar(weights, x, rows, blocks_per_row, out);
    Ok(())
}

#[cfg(test)]
fn matvec_q4_k_scalar(
    weights: &[BlockQ4_K],
    x: &[f32],
    rows: usize,
    blocks_per_row: usize,
    out: &mut [f32],
) {
    for r in 0..rows {
        let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        out[r] = dot_q4_k_f32_scalar(row, x);
    }
}

/// Fast quantized-activation `Q4_K x Q8_0` matrix-vector multiply: quantizes `x` once into
/// `Q8_0` blocks and runs unsigned-4-bit x signed-8-bit integer dot products (`vpmaddubsw`).
pub fn matvec_q4_k_fast(
    weights: &[BlockQ4_K],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if cols % QK_K != 0 {
        return Err(QuantError::UnalignedLength {
            len: cols,
            block_size: QK_K,
        });
    }
    if x.len() != cols {
        return Err(QuantError::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(QuantError::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    let blocks_per_row = cols / QK_K;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(QuantError::Overflow)?;
    if weights.len() != expected_blocks {
        return Err(QuantError::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }

    let x_q8 = quantize_q8_0(x)?;

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: CPU feature support and all buffer dimensions were verified above.
        unsafe { avx2::matvec_q4_k_q8_0_avx2(weights, &x_q8, rows, blocks_per_row, out) };
        return Ok(());
    }

    matvec_q4_k_q8_0_scalar(weights, &x_q8, rows, blocks_per_row, out);
    Ok(())
}

fn matvec_q4_k_q8_0_scalar(
    weights: &[BlockQ4_K],
    x_q8: &[BlockQ8_0],
    rows: usize,
    blocks_per_row: usize,
    out: &mut [f32],
) {
    for r in 0..rows {
        let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
        out[r] = dot_q4_k_q8_0_scalar(row, x_q8);
    }
}

/// Reference `f32` matrix-vector multiply (`out = W * x`) used for accuracy verification.
#[cfg(test)]
pub fn matvec_f32_ref(
    weights: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if x.len() != cols {
        return Err(QuantError::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(QuantError::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    let expected_weights = rows.checked_mul(cols).ok_or(QuantError::Overflow)?;
    if weights.len() != expected_weights {
        return Err(QuantError::DimensionMismatch {
            expected: expected_weights,
            actual: weights.len(),
        });
    }
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &weights[r * cols..(r + 1) * cols];
        let mut sum = 0.0f64;
        for (&w, &xv) in row.iter().zip(x.iter()) {
            sum += f64::from(w) * f64::from(xv);
        }
        *dst = sum as f32;
    }
    Ok(())
}

/// Accuracy and signal-to-noise metrics comparing a quantized output against an `f32` reference.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantMetrics {
    /// Signal-to-noise ratio in decibels (`10 * log10(signal_power / noise_power)`).
    pub snr_db: f32,
    /// Root-mean-square error.
    pub rmse: f32,
    /// Maximum absolute element-wise error.
    pub max_abs_err: f32,
    /// Relative L2 norm error (`||ref - approx||_2 / ||ref||_2`).
    pub rel_l2_err: f32,
}

/// Computes [`QuantMetrics`] (SNR in dB, RMSE, max abs error, relative L2 error) between
/// `reference` and `approx`.
#[cfg(test)]
pub fn quantization_snr(reference: &[f32], approx: &[f32]) -> Result<QuantMetrics, QuantError> {
    if reference.len() != approx.len() {
        return Err(QuantError::DimensionMismatch {
            expected: reference.len(),
            actual: approx.len(),
        });
    }
    if reference.is_empty() {
        return Ok(QuantMetrics {
            snr_db: f32::INFINITY,
            rmse: 0.0,
            max_abs_err: 0.0,
            rel_l2_err: 0.0,
        });
    }

    let mut sig_pow = 0.0f64;
    let mut noise_pow = 0.0f64;
    let mut max_abs = 0.0f64;

    for (&r, &a) in reference.iter().zip(approx.iter()) {
        let rf = f64::from(r);
        let diff = rf - f64::from(a);
        sig_pow += rf * rf;
        noise_pow += diff * diff;
        let ad = diff.abs();
        if ad > max_abs {
            max_abs = ad;
        }
    }

    let rmse = (noise_pow / reference.len() as f64).sqrt() as f32;
    let snr_db = if noise_pow == 0.0 {
        f32::INFINITY
    } else if sig_pow == 0.0 {
        f32::NEG_INFINITY
    } else {
        (10.0 * (sig_pow / noise_pow).log10()) as f32
    };
    let rel_l2_err = if sig_pow == 0.0 {
        if noise_pow == 0.0 {
            0.0
        } else {
            f32::INFINITY
        }
    } else {
        (noise_pow / sig_pow).sqrt() as f32
    };

    Ok(QuantMetrics {
        snr_db,
        rmse,
        max_abs_err: max_abs as f32,
        rel_l2_err,
    })
}

/// x86-64 AVX2 + FMA + F16C SIMD kernels (adapted from `alesha-pro/llm.asm`, MIT).
///
/// Every function in this module requires `avx2`, `fma`, and `f16c` CPU features and
/// pre-validated slice lengths; callers must gate entry through [`has_avx2_fma_f16c`].
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod avx2 {
    use super::{BlockQ4_0, BlockQ4_K, BlockQ8_0, QK8_0};
    #[cfg(test)]
    use super::{QK4_0, QK_K};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn f16_bits_to_f32(bits: u16) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn f32_to_f16_bits(val: f32) -> u16 {
        let h = _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set_ss(val));
        _mm_extract_epi16::<0>(h) as u16
    }

    /// Converts 4 weight f16 scales and 4 activation f16 scales into 4 paired products
    /// `[w0*x0, w1*x1, w2*x2, w3*x3]` using a single 8-lane `_mm256_cvtph_ps` F16C instruction.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn f16x4_mul_scales(
        w0: u16,
        w1: u16,
        w2: u16,
        w3: u16,
        x0: u16,
        x1: u16,
        x2: u16,
        x3: u16,
    ) -> __m128 {
        let w_packed: i64 = i64::from(w0)
            | (i64::from(w1) << 16)
            | (i64::from(w2) << 32)
            | (i64::from(w3) << 48);
        let x_packed: i64 = i64::from(x0)
            | (i64::from(x1) << 16)
            | (i64::from(x2) << 32)
            | (i64::from(x3) << 48);
        let f8 = _mm256_cvtph_ps(_mm_set_epi64x(x_packed, w_packed));
        let sw = _mm256_castps256_ps128(f8);
        let sx = _mm256_extractf128_ps::<1>(f8);
        _mm_mul_ps(sw, sx)
    }

    #[cfg(test)]
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum128_ps(v: __m128) -> f32 {
        let shuf = _mm_movehdup_ps(v);
        let sums = _mm_add_ps(v, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum256_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi32(lo, hi);
        let sum64 = _mm_add_epi32(sum128, _mm_shuffle_epi32::<0x4E>(sum128));
        let sum32 = _mm_add_epi32(sum64, _mm_shuffle_epi32::<0xB1>(sum64));
        _mm_cvtsi128_si32(sum32)
    }

    /// Horizontally reduces four 8-lane `i32` block accumulators into `[T0, T1, T2, T3]`
    /// as `f32` (matching `llm.asm`'s `A5_T4` macro).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum4_epi32_to_ps(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128 {
        let s01 = _mm256_hadd_epi32(v0, v1);
        let s23 = _mm256_hadd_epi32(v2, v3);
        let s0123 = _mm256_hadd_epi32(s01, s23);
        let lo = _mm256_castsi256_si128(s0123);
        let hi = _mm256_extracti128_si256::<1>(s0123);
        _mm_cvtepi32_ps(_mm_add_epi32(lo, hi))
    }

    /// Exact INT8 x INT8 32-element inner product producing 8 x `i32` partial sums:
    /// `vpabsb(|w|)` + `vpsignb(x, w)` + `vpmaddubsw` + `vpmaddwd`.
    ///
    /// With `x` in `[-127, 127]` and `w` in `[-128, 127]`, adjacent pair products have
    /// magnitude `<= 2 * 128 * 127 = 32512 < 32767`, so `vpmaddubsw` never saturates.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn mul_sum_i8_pairs(w: __m256i, x: __m256i, ones16: __m256i) -> __m256i {
        let abs_w = _mm256_abs_epi8(w);
        let signed_x = _mm256_sign_epi8(x, w);
        let prod16 = _mm256_maddubs_epi16(abs_w, signed_x);
        _mm256_madd_epi16(prod16, ones16)
    }

    /// Unpacks one GGML `BlockQ4_0` (16 nibble bytes) into 32 signed `i8` weights in `[-8, 7]`
    /// matching linear activation order `[0..31]`.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn unpack_q4_0_i8(blk: &BlockQ4_0, mask0f_128: __m128i, eight_256: __m256i) -> __m256i {
        let packed = _mm_loadu_si128(blk.qs.as_ptr() as *const __m128i);
        let lo = _mm_and_si128(packed, mask0f_128);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask0f_128);
        let nibs = _mm256_set_m128i(hi, lo);
        _mm256_sub_epi8(nibs, eight_256)
    }

    /// AVX2+FMA+F16C on-the-fly `f32 -> Q8_0` activation quantizer (matching `llm.asm`'s
    /// `quantize_x_q8_0`), clamping codes to `[-127, 127]` to avoid `-128` sign-flip overflow.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn quantize_q8_0_avx2(src: &[f32]) -> Vec<BlockQ8_0> {
        let n_blocks = src.len() / QK8_0;
        let mut out = Vec::with_capacity(n_blocks);

        let sign_mask = _mm256_set1_ps(-0.0);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let min_i8 = _mm256_set1_epi8(-127);

        for b in 0..n_blocks {
            let p = src.as_ptr().add(b * QK8_0);
            let v0 = _mm256_loadu_ps(p);
            let v1 = _mm256_loadu_ps(p.add(8));
            let v2 = _mm256_loadu_ps(p.add(16));
            let v3 = _mm256_loadu_ps(p.add(24));

            let m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
            let m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
            let m = _mm256_max_ps(m01, m23);
            let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
            let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            let m32 = _mm_max_ss(m64, _mm_movehdup_ps(m64));
            let amax = _mm_cvtss_f32(m32);

            let d_f16 = f32_to_f16_bits(amax / 127.0);
            let d_quant = f16_bits_to_f32(d_f16);
            let inv_d = if d_quant != 0.0 { 1.0 / d_quant } else { 0.0 };
            let v_inv = _mm256_set1_ps(inv_d);

            let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, v_inv));
            let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, v_inv));
            let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, v_inv));
            let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, v_inv));

            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let packed = _mm256_packs_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(packed, perm);
            let clamped = _mm256_max_epi8(ordered, min_i8);

            let mut qs = [0i8; QK8_0];
            _mm256_storeu_si256(qs.as_mut_ptr() as *mut __m256i, clamped);
            out.push(BlockQ8_0 { d: d_f16, qs });
        }

        out
    }

    /// AVX2+FMA+F16C `Q8_0 x Q8_0` 4-block-unrolled dot product (matching `llm.asm` `FAST_Q8=1`).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0_q8_0_avx2(w_blocks: &[BlockQ8_0], x_blocks: &[BlockQ8_0]) -> f32 {
        let n = w_blocks.len();
        let ones16 = _mm256_set1_epi16(1);
        let mut acc4 = _mm_setzero_ps();
        let mut b = 0usize;

        while b + 4 <= n {
            if b + 8 <= n {
                _mm_prefetch::<_MM_HINT_T0>(w_blocks.as_ptr().add(b + 4) as *const i8);
            }
            let w0 = _mm256_loadu_si256(w_blocks[b].qs.as_ptr() as *const __m256i);
            let x0 = _mm256_loadu_si256(x_blocks[b].qs.as_ptr() as *const __m256i);
            let w1 = _mm256_loadu_si256(w_blocks[b + 1].qs.as_ptr() as *const __m256i);
            let x1 = _mm256_loadu_si256(x_blocks[b + 1].qs.as_ptr() as *const __m256i);
            let w2 = _mm256_loadu_si256(w_blocks[b + 2].qs.as_ptr() as *const __m256i);
            let x2 = _mm256_loadu_si256(x_blocks[b + 2].qs.as_ptr() as *const __m256i);
            let w3 = _mm256_loadu_si256(w_blocks[b + 3].qs.as_ptr() as *const __m256i);
            let x3 = _mm256_loadu_si256(x_blocks[b + 3].qs.as_ptr() as *const __m256i);

            let v0 = mul_sum_i8_pairs(w0, x0, ones16);
            let v1 = mul_sum_i8_pairs(w1, x1, ones16);
            let v2 = mul_sum_i8_pairs(w2, x2, ones16);
            let v3 = mul_sum_i8_pairs(w3, x3, ones16);

            let t4 = hsum4_epi32_to_ps(v0, v1, v2, v3);
            let s4 = f16x4_mul_scales(
                w_blocks[b].d,
                w_blocks[b + 1].d,
                w_blocks[b + 2].d,
                w_blocks[b + 3].d,
                x_blocks[b].d,
                x_blocks[b + 1].d,
                x_blocks[b + 2].d,
                x_blocks[b + 3].d,
            );
            acc4 = _mm_fmadd_ps(t4, s4, acc4);
            b += 4;
        }

        let mut tail = 0.0f32;
        while b < n {
            let w = _mm256_loadu_si256(w_blocks[b].qs.as_ptr() as *const __m256i);
            let x = _mm256_loadu_si256(x_blocks[b].qs.as_ptr() as *const __m256i);
            let sum_i32 = hsum256_epi32(mul_sum_i8_pairs(w, x, ones16));
            let s = f16_bits_to_f32(w_blocks[b].d) * f16_bits_to_f32(x_blocks[b].d);
            tail += (sum_i32 as f32) * s;
            b += 1;
        }

        hsum128_ps(acc4) + tail
    }

    /// AVX2+FMA+F16C `Q4_0 x Q8_0` 4-block-unrolled dot product (matching `llm.asm` `matmul_q4_0_range`).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_0_q8_0_avx2(w_blocks: &[BlockQ4_0], x_blocks: &[BlockQ8_0]) -> f32 {
        let n = w_blocks.len();
        let ones16 = _mm256_set1_epi16(1);
        let mask0f_128 = _mm_set1_epi8(0x0F);
        let eight_256 = _mm256_set1_epi8(8);
        let mut acc4 = _mm_setzero_ps();
        let mut b = 0usize;

        while b + 4 <= n {
            if b + 8 <= n {
                _mm_prefetch::<_MM_HINT_T0>(w_blocks.as_ptr().add(b + 4) as *const i8);
            }
            let w0 = unpack_q4_0_i8(&w_blocks[b], mask0f_128, eight_256);
            let x0 = _mm256_loadu_si256(x_blocks[b].qs.as_ptr() as *const __m256i);
            let w1 = unpack_q4_0_i8(&w_blocks[b + 1], mask0f_128, eight_256);
            let x1 = _mm256_loadu_si256(x_blocks[b + 1].qs.as_ptr() as *const __m256i);
            let w2 = unpack_q4_0_i8(&w_blocks[b + 2], mask0f_128, eight_256);
            let x2 = _mm256_loadu_si256(x_blocks[b + 2].qs.as_ptr() as *const __m256i);
            let w3 = unpack_q4_0_i8(&w_blocks[b + 3], mask0f_128, eight_256);
            let x3 = _mm256_loadu_si256(x_blocks[b + 3].qs.as_ptr() as *const __m256i);

            let v0 = mul_sum_i8_pairs(w0, x0, ones16);
            let v1 = mul_sum_i8_pairs(w1, x1, ones16);
            let v2 = mul_sum_i8_pairs(w2, x2, ones16);
            let v3 = mul_sum_i8_pairs(w3, x3, ones16);

            let t4 = hsum4_epi32_to_ps(v0, v1, v2, v3);
            let s4 = f16x4_mul_scales(
                w_blocks[b].d,
                w_blocks[b + 1].d,
                w_blocks[b + 2].d,
                w_blocks[b + 3].d,
                x_blocks[b].d,
                x_blocks[b + 1].d,
                x_blocks[b + 2].d,
                x_blocks[b + 3].d,
            );
            acc4 = _mm_fmadd_ps(t4, s4, acc4);
            b += 4;
        }

        let mut tail = 0.0f32;
        while b < n {
            let w = unpack_q4_0_i8(&w_blocks[b], mask0f_128, eight_256);
            let x = _mm256_loadu_si256(x_blocks[b].qs.as_ptr() as *const __m256i);
            let sum_i32 = hsum256_epi32(mul_sum_i8_pairs(w, x, ones16));
            let s = f16_bits_to_f32(w_blocks[b].d) * f16_bits_to_f32(x_blocks[b].d);
            tail += (sum_i32 as f32) * s;
            b += 1;
        }

        hsum128_ps(acc4) + tail
    }

    /// AVX2+FMA+F16C exact FP32-activation `Q8_0 x f32` dot product.
    #[cfg(test)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0_f32_avx2(w_blocks: &[BlockQ8_0], x: &[f32]) -> f32 {
        let mut total = _mm256_setzero_ps();
        for (b, blk) in w_blocks.iter().enumerate() {
            let d = f16_bits_to_f32(blk.d);
            if d == 0.0 {
                continue;
            }
            let wp = blk.qs.as_ptr();
            let xp = x.as_ptr().add(b * QK8_0);

            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp as *const __m128i)));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(8) as *const __m128i)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(16) as *const __m128i)));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(24) as *const __m128i)));

            let p0 = _mm256_mul_ps(q0, _mm256_loadu_ps(xp));
            let p1 = _mm256_mul_ps(q1, _mm256_loadu_ps(xp.add(8)));
            let p2 = _mm256_mul_ps(q2, _mm256_loadu_ps(xp.add(16)));
            let p3 = _mm256_mul_ps(q3, _mm256_loadu_ps(xp.add(24)));

            let b_sum = _mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3));
            total = _mm256_fmadd_ps(b_sum, _mm256_set1_ps(d), total);
        }
        hsum256_ps(total)
    }

    /// AVX2+FMA+F16C exact FP32-activation `Q4_0 x f32` dot product.
    #[cfg(test)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_0_f32_avx2(w_blocks: &[BlockQ4_0], x: &[f32]) -> f32 {
        let mask0f = _mm_set1_epi8(0x0F);
        let eight = _mm_set1_epi8(8);
        let mut total = _mm256_setzero_ps();

        for (b, blk) in w_blocks.iter().enumerate() {
            let d = f16_bits_to_f32(blk.d);
            if d == 0.0 {
                continue;
            }
            let packed = _mm_loadu_si128(blk.qs.as_ptr() as *const __m128i);
            let lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask0f), eight);
            let hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(packed), mask0f), eight);

            let xp = x.as_ptr().add(b * QK4_0);
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_i8)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_i8)));

            let p0 = _mm256_mul_ps(q0, _mm256_loadu_ps(xp));
            let p1 = _mm256_mul_ps(q1, _mm256_loadu_ps(xp.add(8)));
            let p2 = _mm256_mul_ps(q2, _mm256_loadu_ps(xp.add(16)));
            let p3 = _mm256_mul_ps(q3, _mm256_loadu_ps(xp.add(24)));

            let b_sum = _mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3));
            total = _mm256_fmadd_ps(b_sum, _mm256_set1_ps(d), total);
        }
        hsum256_ps(total)
    }

    /// AVX2+FMA+F16C `Q4_K x Q8_0` dot product using unsigned 4-bit `_mm256_maddubs_epi16`
    /// directly (matching `llm.asm`'s `Q4K_GROUP`).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_k_q8_0_avx2(w_blocks: &[BlockQ4_K], x_blocks: &[BlockQ8_0]) -> f32 {
        let ones16 = _mm256_set1_epi16(1);
        let ones8 = _mm256_set1_epi8(1);
        let mask0f = _mm256_set1_epi8(0x0F);
        let mut total = 0.0f32;

        for (sb, wb) in w_blocks.iter().enumerate() {
            let d = f16_bits_to_f32(wb.d);
            let dmin = f16_bits_to_f32(wb.dmin);
            if d == 0.0 && dmin == 0.0 {
                continue;
            }
            let x_sub = &x_blocks[sb * 8..(sb + 1) * 8];
            for c in 0..4 {
                let packed = _mm256_loadu_si256(wb.qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(packed, mask0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask0f);

                let x_lo = _mm256_loadu_si256(x_sub[c * 2].qs.as_ptr() as *const __m256i);
                let x_hi = _mm256_loadu_si256(x_sub[c * 2 + 1].qs.as_ptr() as *const __m256i);

                let dot_lo = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones16));
                let dot_hi = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones16));
                let sum_lo = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x_lo), ones16));
                let sum_hi = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x_hi), ones16));

                let (sc_lo, m_lo) = wb.decode_scale_min(c * 2);
                let (sc_hi, m_hi) = wb.decode_scale_min(c * 2 + 1);
                let dx_lo = f16_bits_to_f32(x_sub[c * 2].d);
                let dx_hi = f16_bits_to_f32(x_sub[c * 2 + 1].d);

                total += dx_lo
                    * (d * f32::from(sc_lo) * (dot_lo as f32)
                        - dmin * f32::from(m_lo) * (sum_lo as f32));
                total += dx_hi
                    * (d * f32::from(sc_hi) * (dot_hi as f32)
                        - dmin * f32::from(m_hi) * (sum_hi as f32));
            }
        }
        total
    }

    /// AVX2+FMA+F16C exact FP32-activation `Q4_K x f32` dot product.
    #[cfg(test)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4_k_f32_avx2(w_blocks: &[BlockQ4_K], x: &[f32]) -> f32 {
        let mask0f = _mm256_set1_epi8(0x0F);
        let mut total = _mm256_setzero_ps();

        for (sb, wb) in w_blocks.iter().enumerate() {
            let d = f16_bits_to_f32(wb.d);
            let dmin = f16_bits_to_f32(wb.dmin);
            if d == 0.0 && dmin == 0.0 {
                continue;
            }
            let x_base = x.as_ptr().add(sb * QK_K);
            for c in 0..4 {
                let packed = _mm256_loadu_si256(wb.qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(packed, mask0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask0f);

                let (sc_lo, m_lo) = wb.decode_scale_min(c * 2);
                let (sc_hi, m_hi) = wb.decode_scale_min(c * 2 + 1);
                let d_lo = _mm256_set1_ps(d * f32::from(sc_lo));
                let min_lo = _mm256_set1_ps(-dmin * f32::from(m_lo));
                let d_hi = _mm256_set1_ps(d * f32::from(sc_hi));
                let min_hi = _mm256_set1_ps(-dmin * f32::from(m_hi));

                // Sub-block 2*c (low nibbles, 32 weights).
                let lo0 = _mm256_castsi256_si128(q_lo);
                let lo1 = _mm256_extracti128_si256::<1>(q_lo);
                let xp_lo = x_base.add(c * 64);
                let mut qx_lo = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)),
                    _mm256_loadu_ps(xp_lo),
                );
                let mut sx_lo = _mm256_loadu_ps(xp_lo);
                let x1 = _mm256_loadu_ps(xp_lo.add(8));
                qx_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo0))), x1, qx_lo);
                sx_lo = _mm256_add_ps(sx_lo, x1);
                let x2 = _mm256_loadu_ps(xp_lo.add(16));
                qx_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), x2, qx_lo);
                sx_lo = _mm256_add_ps(sx_lo, x2);
                let x3 = _mm256_loadu_ps(xp_lo.add(24));
                qx_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo1))), x3, qx_lo);
                sx_lo = _mm256_add_ps(sx_lo, x3);

                total = _mm256_fmadd_ps(qx_lo, d_lo, total);
                total = _mm256_fmadd_ps(sx_lo, min_lo, total);

                // Sub-block 2*c + 1 (high nibbles, 32 weights).
                let hi0 = _mm256_castsi256_si128(q_hi);
                let hi1 = _mm256_extracti128_si256::<1>(q_hi);
                let xp_hi = xp_lo.add(32);
                let mut qx_hi = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)),
                    _mm256_loadu_ps(xp_hi),
                );
                let mut sx_hi = _mm256_loadu_ps(xp_hi);
                let y1 = _mm256_loadu_ps(xp_hi.add(8));
                qx_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi0))), y1, qx_hi);
                sx_hi = _mm256_add_ps(sx_hi, y1);
                let y2 = _mm256_loadu_ps(xp_hi.add(16));
                qx_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), y2, qx_hi);
                sx_hi = _mm256_add_ps(sx_hi, y2);
                let y3 = _mm256_loadu_ps(xp_hi.add(24));
                qx_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi1))), y3, qx_hi);
                sx_hi = _mm256_add_ps(sx_hi, y3);

                total = _mm256_fmadd_ps(qx_hi, d_hi, total);
                total = _mm256_fmadd_ps(sx_hi, min_hi, total);
            }
        }
        hsum256_ps(total)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec_q8_0_q8_0_avx2(
        weights: &[BlockQ8_0],
        x_q8: &[BlockQ8_0],
        rows: usize,
        blocks_per_row: usize,
        out: &mut [f32],
    ) {
        for r in 0..rows {
            let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            out[r] = dot_q8_0_q8_0_avx2(row, x_q8);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec_q4_0_q8_0_avx2(
        weights: &[BlockQ4_0],
        x_q8: &[BlockQ8_0],
        rows: usize,
        blocks_per_row: usize,
        out: &mut [f32],
    ) {
        for r in 0..rows {
            let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            out[r] = dot_q4_0_q8_0_avx2(row, x_q8);
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec_q8_0_f32_avx2(
        weights: &[BlockQ8_0],
        x: &[f32],
        rows: usize,
        blocks_per_row: usize,
        out: &mut [f32],
    ) {
        for r in 0..rows {
            let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            out[r] = dot_q8_0_f32_avx2(row, x);
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec_q4_0_f32_avx2(
        weights: &[BlockQ4_0],
        x: &[f32],
        rows: usize,
        blocks_per_row: usize,
        out: &mut [f32],
    ) {
        for r in 0..rows {
            let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            out[r] = dot_q4_0_f32_avx2(row, x);
        }
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec_q4_k_f32_avx2(
        weights: &[BlockQ4_K],
        x: &[f32],
        rows: usize,
        blocks_per_row: usize,
        out: &mut [f32],
    ) {
        for r in 0..rows {
            let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            out[r] = dot_q4_k_f32_avx2(row, x);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec_q4_k_q8_0_avx2(
        weights: &[BlockQ4_K],
        x_q8: &[BlockQ8_0],
        rows: usize,
        blocks_per_row: usize,
        out: &mut [f32],
    ) {
        for r in 0..rows {
            let row = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            out[r] = dot_q4_k_q8_0_avx2(row, x_q8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* PRNG producing values in `[-1.0, 1.0]`.
    fn gen_weights(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let unit = ((u >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
            out.push(unit * 2.0 - 1.0);
        }
        out
    }

    #[test]
    fn f16_conversion_handles_normals_subnormals_zeros_and_specials() {
        let cases = [
            0.0f32, -0.0, 1.0, -1.0, 0.5, -2.25, 65504.0, 6.1035156e-5, // min normal
            5.9604645e-8, // min subnormal (2^-24)
        ];
        for &v in &cases {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert_eq!(back.to_bits(), v.to_bits(), "f16 exact roundtrip failed for {v}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NEG_INFINITY)).is_sign_negative());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn q4_0_and_q8_0_quantize_dequantize_and_byte_roundtrip() {
        let src = gen_weights(128, 0xCAFE_BABE_1234_5678);

        let q4_blocks = quantize_q4_0(&src).unwrap();
        assert_eq!(q4_blocks.len(), 4);
        let q4_bytes: Vec<u8> = q4_blocks.iter().flat_map(|b| b.to_bytes()).collect();
        let q4_decoded = BlockQ4_0::vec_from_bytes(&q4_bytes).unwrap();
        assert_eq!(q4_blocks, q4_decoded);
        let q4_deq = dequantize_q4_0(&q4_decoded);
        let m4 = quantization_snr(&src, &q4_deq).unwrap();
        assert!(m4.snr_db > 16.0, "Q4_0 SNR too low: {} dB", m4.snr_db);
        assert!(m4.rel_l2_err < 0.16, "Q4_0 rel L2 err too high: {}", m4.rel_l2_err);

        let q8_blocks = quantize_q8_0(&src).unwrap();
        assert_eq!(q8_blocks.len(), 4);
        let q8_bytes: Vec<u8> = q8_blocks.iter().flat_map(|b| b.to_bytes()).collect();
        let q8_decoded = BlockQ8_0::vec_from_bytes(&q8_bytes).unwrap();
        assert_eq!(q8_blocks, q8_decoded);
        let q8_deq = dequantize_q8_0(&q8_decoded);
        let m8 = quantization_snr(&src, &q8_deq).unwrap();
        assert!(m8.snr_db > 40.0, "Q8_0 SNR too low: {} dB", m8.snr_db);
        assert!(m8.rel_l2_err < 0.01, "Q8_0 rel L2 err too high: {}", m8.rel_l2_err);
    }

    #[test]
    fn matvec_q4_0_and_q8_0_match_f32_reference_with_bounded_error() {
        // Non-multiple-of-4 row count exercises both the 4-row tiled fast path and tail loop.
        let rows = 19;
        let cols = 128;
        let w_f32 = gen_weights(rows * cols, 0x1122_3344_5566_7788);
        let x = gen_weights(cols, 0x99AA_BBCC_DDEE_FF01);

        let mut y_ref = vec![0.0f32; rows];
        matvec_f32_ref(&w_f32, &x, rows, cols, &mut y_ref).unwrap();

        let w_q4 = quantize_q4_0(&w_f32).unwrap();
        let mut y_q4 = vec![0.0f32; rows];
        matvec_q4_0(&w_q4, &x, rows, cols, &mut y_q4).unwrap();
        let m_q4 = quantization_snr(&y_ref, &y_q4).unwrap();
        assert!(
            m_q4.snr_db > 15.0 && m_q4.rel_l2_err < 0.18,
            "matvec_q4_0 accuracy out of bounds: {m_q4:?}"
        );

        let w_q8 = quantize_q8_0(&w_f32).unwrap();
        let mut y_q8 = vec![0.0f32; rows];
        matvec_q8_0(&w_q8, &x, rows, cols, &mut y_q8).unwrap();
        let m_q8 = quantization_snr(&y_ref, &y_q8).unwrap();
        assert!(
            m_q8.snr_db > 40.0 && m_q8.rel_l2_err < 0.01,
            "matvec_q8_0 accuracy out of bounds: {m_q8:?}"
        );

        // Verify fused integer-accumulated Q4_0 x Q8_0 and Q8_0 x Q8_0 dot products match row 0.
        let x_q8 = quantize_q8_0(&x).unwrap();
        let blocks_per_row = cols / QK4_0;
        let d_q4_q8 = dot_q4_0_q8_0(&w_q4[..blocks_per_row], &x_q8).unwrap();
        let d_q8_q8 = dot_q8_0_q8_0(&w_q8[..blocks_per_row], &x_q8).unwrap();
        assert!((d_q4_q8 - y_q4[0]).abs() < 0.15);
        assert!((d_q8_q8 - y_ref[0]).abs() < 0.05);
    }

    #[test]
    fn quantized_kernels_reject_invalid_dimensions_and_handle_all_zeros_safely() {
        // Zero vector quantization must not divide by zero or produce NaN.
        let zeros = vec![0.0f32; 64];
        let z4 = quantize_q4_0(&zeros).unwrap();
        let z8 = quantize_q8_0(&zeros).unwrap();
        assert_eq!(dot_q4_0_f32(&z4, &zeros).unwrap(), 0.0);
        assert_eq!(dot_q8_0_f32(&z8, &zeros).unwrap(), 0.0);
        assert_eq!(dot_q4_0_q8_0(&z4, &z8).unwrap(), 0.0);
        assert_eq!(dot_q8_0_q8_0(&z8, &z8).unwrap(), 0.0);
        let m = quantization_snr(&zeros, &zeros).unwrap();
        assert!(m.snr_db.is_infinite() && m.snr_db.is_sign_positive());
        assert_eq!(m.rel_l2_err, 0.0);

        // Unaligned lengths and dimension mismatches return Err without panicking.
        assert!(matches!(
            quantize_q4_0(&[0.0f32; 31]),
            Err(QuantError::UnalignedLength { len: 31, block_size: 32 })
        ));
        assert!(matches!(
            quantize_q8_0(&[0.0f32; 33]),
            Err(QuantError::UnalignedLength { len: 33, block_size: 32 })
        ));
        let mut out = vec![0.0f32; 2];
        assert!(matches!(
            matvec_q4_0(&z4, &zeros, 2, 64, &mut out),
            Err(QuantError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            matvec_q8_0(&z8, &[0.0f32; 32], 1, 64, &mut out[..1]),
            Err(QuantError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            quantization_snr(&[1.0, 2.0], &[1.0]),
            Err(QuantError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn gguf_v3_end_to_end_q4_0_and_q8_0_tensor_load_and_matvec() {
        use crate::gguf_loader::{GgmlType, GgufBuilder, GgufFile, GgufValue};

        let rows = 8usize;
        let cols = 64usize;
        let w_f32 = gen_weights(rows * cols, 0xDEAD_BEEF_0001_0002);
        let x = gen_weights(cols, 0xFACE_FEED_0003_0004);

        let w_q4_bytes: Vec<u8> = quantize_q4_0(&w_f32)
            .unwrap()
            .into_iter()
            .flat_map(BlockQ4_0::to_bytes)
            .collect();
        let w_q8_bytes: Vec<u8> = quantize_q8_0(&w_f32)
            .unwrap()
            .into_iter()
            .flat_map(BlockQ8_0::to_bytes)
            .collect();

        let gguf_bytes = GgufBuilder::new(3)
            .with_alignment(32)
            .add_metadata("general.architecture", GgufValue::String("vegavis-test".into()))
            .add_tensor("layer.q4", vec![cols as u64, rows as u64], GgmlType::Q4_0, w_q4_bytes)
            .add_tensor("layer.q8", vec![cols as u64, rows as u64], GgmlType::Q8_0, w_q8_bytes)
            .build();

        let gguf = GgufFile::parse(&gguf_bytes).unwrap();
        let q4_blocks = BlockQ4_0::vec_from_bytes(gguf.tensor_data(&gguf_bytes, "layer.q4").unwrap()).unwrap();
        let q8_blocks = BlockQ8_0::vec_from_bytes(gguf.tensor_data(&gguf_bytes, "layer.q8").unwrap()).unwrap();

        let mut y_ref = vec![0.0f32; rows];
        let mut y_q4 = vec![0.0f32; rows];
        let mut y_q8 = vec![0.0f32; rows];
        matvec_f32_ref(&w_f32, &x, rows, cols, &mut y_ref).unwrap();
        matvec_q4_0(&q4_blocks, &x, rows, cols, &mut y_q4).unwrap();
        matvec_q8_0(&q8_blocks, &x, rows, cols, &mut y_q8).unwrap();

        assert!(quantization_snr(&y_ref, &y_q4).unwrap().rel_l2_err < 0.18);
        assert!(quantization_snr(&y_ref, &y_q8).unwrap().rel_l2_err < 0.01);
    }

    #[test]
    fn fast_q8_0_and_q4_0_matvec_parity_across_row_and_block_tails() {
        // Test non-multiple-of-4 rows and block counts (1, 3, 5, 7) to cover both the
        // 4-block unrolled main loop and tail blocks.
        for &(rows, blocks_per_row) in &[(1usize, 1usize), (3, 3), (5, 5), (19, 7)] {
            let cols = blocks_per_row * QK8_0;
            let w_f32 = gen_weights(rows * cols, 0xA1B2_C3D4_E5F6_0001 ^ (rows as u64));
            let x = gen_weights(cols, 0x0102_0304_0506_0708 ^ (cols as u64));

            let mut y_ref = vec![0.0f32; rows];
            matvec_f32_ref(&w_f32, &x, rows, cols, &mut y_ref).unwrap();

            let w_q8 = quantize_q8_0(&w_f32).unwrap();
            let mut y_q8_f32 = vec![0.0f32; rows];
            let mut y_q8_fast = vec![0.0f32; rows];
            matvec_q8_0(&w_q8, &x, rows, cols, &mut y_q8_f32).unwrap();
            matvec_q8_0_fast(&w_q8, &x, rows, cols, &mut y_q8_fast).unwrap();

            let m_q8_ref = quantization_snr(&y_ref, &y_q8_fast).unwrap();
            assert!(
                m_q8_ref.snr_db > 30.0 && m_q8_ref.rel_l2_err < 0.035,
                "matvec_q8_0_fast vs f32 ref failed for ({rows}, {cols}): {m_q8_ref:?}"
            );
            let m_q8_parity = quantization_snr(&y_q8_f32, &y_q8_fast).unwrap();
            assert!(
                m_q8_parity.snr_db > 30.0 && m_q8_parity.rel_l2_err < 0.035,
                "matvec_q8_0_fast vs matvec_q8_0 parity failed for ({rows}, {cols}): {m_q8_parity:?}"
            );

            // Also check row-by-row dot_q8_0_q8_0 matches matvec_q8_0_fast exactly.
            let x_q8 = quantize_q8_0(&x).unwrap();
            for r in 0..rows {
                let row = &w_q8[r * blocks_per_row..(r + 1) * blocks_per_row];
                let d = dot_q8_0_q8_0(row, &x_q8).unwrap();
                assert!(
                    (d - y_q8_fast[r]).abs() < 1e-4,
                    "row {r} dot_q8_0_q8_0 ({d}) != matvec_q8_0_fast ({})",
                    y_q8_fast[r]
                );
            }

            let w_q4 = quantize_q4_0(&w_f32).unwrap();
            let mut y_q4_f32 = vec![0.0f32; rows];
            let mut y_q4_fast = vec![0.0f32; rows];
            matvec_q4_0(&w_q4, &x, rows, cols, &mut y_q4_f32).unwrap();
            matvec_q4_0_fast(&w_q4, &x, rows, cols, &mut y_q4_fast).unwrap();

            let m_q4_parity = quantization_snr(&y_q4_f32, &y_q4_fast).unwrap();
            assert!(
                m_q4_parity.snr_db > 35.0 && m_q4_parity.rel_l2_err < 0.02,
                "matvec_q4_0_fast vs matvec_q4_0 parity failed for ({rows}, {cols}): {m_q4_parity:?}"
            );
        }
    }

    #[test]
    fn q4_k_quantize_roundtrip_and_matvec_fast_accuracy() {
        let rows = 7usize;
        let cols = 512usize; // 2 Q4_K super-blocks per row
        let w_f32 = gen_weights(rows * cols, 0x55AA_1234_9876_FEDC);
        let x = gen_weights(cols, 0x1357_2468_ACE0_BDF1);

        let w_q4k = quantize_q4_k(&w_f32).unwrap();
        assert_eq!(w_q4k.len(), rows * (cols / QK_K));

        // Byte roundtrip matches GGML 144-byte super-block layout.
        let raw: Vec<u8> = w_q4k.iter().flat_map(|b| b.to_bytes()).collect();
        assert_eq!(raw.len(), w_q4k.len() * Q4_K_BLOCK_BYTES);
        let decoded = BlockQ4_K::vec_from_bytes(&raw).unwrap();
        assert_eq!(w_q4k, decoded);

        let deq = dequantize_q4_k(&decoded);
        let m_deq = quantization_snr(&w_f32, &deq).unwrap();
        assert!(
            m_deq.snr_db > 17.0 && m_deq.rel_l2_err < 0.15,
            "Q4_K dequantization SNR out of bounds: {m_deq:?}"
        );

        let mut y_ref = vec![0.0f32; rows];
        let mut y_q4k = vec![0.0f32; rows];
        let mut y_q4k_fast = vec![0.0f32; rows];
        matvec_f32_ref(&w_f32, &x, rows, cols, &mut y_ref).unwrap();
        matvec_q4_k(&decoded, &x, rows, cols, &mut y_q4k).unwrap();
        matvec_q4_k_fast(&decoded, &x, rows, cols, &mut y_q4k_fast).unwrap();

        let m_q4k = quantization_snr(&y_ref, &y_q4k).unwrap();
        assert!(
            m_q4k.snr_db > 16.0 && m_q4k.rel_l2_err < 0.16,
            "matvec_q4_k accuracy out of bounds: {m_q4k:?}"
        );
        let m_fast = quantization_snr(&y_q4k, &y_q4k_fast).unwrap();
        assert!(
            m_fast.snr_db > 35.0 && m_fast.rel_l2_err < 0.02,
            "matvec_q4_k_fast parity out of bounds: {m_fast:?}"
        );
    }

    #[test]
    fn edge_cases_negative_values_zero_blocks_extremes_and_errors() {
        // 1. All-negative weights and activations (5 blocks = 160 elements).
        let cols = 160usize;
        let w_neg: Vec<f32> = gen_weights(cols, 0x4444_5555_6666_7777)
            .into_iter()
            .map(|v| -v.abs() - 0.1)
            .collect();
        let x_neg: Vec<f32> = gen_weights(cols, 0x8888_9999_AAAA_BBBB)
            .into_iter()
            .map(|v| -v.abs() - 0.1)
            .collect();

        let mut y_ref = [0.0f32; 1];
        matvec_f32_ref(&w_neg, &x_neg, 1, cols, &mut y_ref).unwrap();
        assert!(y_ref[0] > 0.0, "dot product of two negative vectors must be positive");

        let w_q8 = quantize_q8_0(&w_neg).unwrap();
        let mut y_fast = [0.0f32; 1];
        matvec_q8_0_fast(&w_q8, &x_neg, 1, cols, &mut y_fast).unwrap();
        assert!(
            ((y_fast[0] - y_ref[0]) / y_ref[0]).abs() < 0.01,
            "all-negative Q8_0 fast mismatch: ref={}, fast={}",
            y_ref[0],
            y_fast[0]
        );

        // 2. Mixed zero blocks and non-zero blocks.
        let mut w_mix = w_q8.clone();
        w_mix[0] = BlockQ8_0 { d: 0, qs: [0; QK8_0] };
        w_mix[2] = BlockQ8_0 { d: 0, qs: [0; QK8_0] };
        let x_q8 = quantize_q8_0(&x_neg).unwrap();
        let d_mix = dot_q8_0_q8_0(&w_mix, &x_q8).unwrap();
        let d_mix_scalar = dot_q8_0_q8_0_scalar(&w_mix, &x_q8);
        assert!((d_mix - d_mix_scalar).abs() < 1e-4);

        // 3. Extreme weight -128 paired with +127/-127 activations (verifies no i16 saturation).
        let w_ext = vec![
            BlockQ8_0 {
                d: f32_to_f16(1.0),
                qs: [-128i8; QK8_0],
            };
            5
        ];
        let x_ext = vec![
            BlockQ8_0 {
                d: f32_to_f16(1.0),
                qs: [127i8; QK8_0],
            };
            5
        ];
        let expected_ext = (5 * 32 * (-128i32) * 127i32) as f32;
        assert_eq!(dot_q8_0_q8_0(&w_ext, &x_ext).unwrap(), expected_ext);

        let x_ext_neg = vec![
            BlockQ8_0 {
                d: f32_to_f16(1.0),
                qs: [-127i8; QK8_0],
            };
            5
        ];
        let expected_ext_pos = (5 * 32 * (-128i32) * (-127i32)) as f32;
        assert_eq!(dot_q8_0_q8_0(&w_ext, &x_ext_neg).unwrap(), expected_ext_pos);

        // 4. Zero rows and error handling for fast / Q4_K paths.
        let mut empty_out: Vec<f32> = Vec::new();
        matvec_q8_0_fast(&[], &x_neg, 0, cols, &mut empty_out).unwrap();
        matvec_q4_0_fast(&[], &x_neg, 0, cols, &mut empty_out).unwrap();
        matvec_q4_k_fast(&[], &[0.0f32; QK_K], 0, QK_K, &mut empty_out).unwrap();

        assert!(matches!(
            matvec_q8_0_fast(&w_q8, &[0.0f32; 31], 1, 31, &mut [0.0]),
            Err(QuantError::UnalignedLength { len: 31, block_size: 32 })
        ));
        assert!(matches!(
            matvec_q4_k_fast(&[], &[0.0f32; 128], 0, 128, &mut []),
            Err(QuantError::UnalignedLength { len: 128, block_size: 256 })
        ));
        assert!(matches!(
            dot_q4_k_q8_0(&[BlockQ4_K { d: 0, dmin: 0, scales: [0; 12], qs: [0; 128] }], &x_q8[..4]),
            Err(QuantError::DimensionMismatch { expected: 8, actual: 4 })
        ));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_kernels_match_scalar_reference_when_supported() {
        if !has_avx2_fma_f16c() {
            return;
        }
        let rows = 9usize;
        let cols = 512usize; // 16 Q8_0/Q4_0 blocks, 2 Q4_K super-blocks
        let w_f32 = gen_weights(rows * cols, 0xCAFE_0001_BEEF_0002);
        let x = gen_weights(cols, 0xFEED_0003_FACE_0004);

        let w_q8 = quantize_q8_0_scalar(&w_f32);
        let w_q4 = quantize_q4_0(&w_f32).unwrap();
        let w_q4k = quantize_q4_k(&w_f32).unwrap();
        let x_q8_scalar = quantize_q8_0_scalar(&x);
        let x_q8_avx2 = unsafe { avx2::quantize_q8_0_avx2(&x) };

        // Quantizer parity (scales identical, integer codes within +/-1 from tie rounding).
        assert_eq!(x_q8_scalar.len(), x_q8_avx2.len());
        for (a, b) in x_q8_scalar.iter().zip(x_q8_avx2.iter()) {
            assert_eq!(a.d, b.d);
            for (qa, qb) in a.qs.iter().zip(b.qs.iter()) {
                assert!((i16::from(*qa) - i16::from(*qb)).abs() <= 1);
            }
        }

        // Exact dot-product parity between scalar and AVX2 kernels.
        let blocks = cols / QK8_0;
        let d_q8_q8_s = dot_q8_0_q8_0_scalar(&w_q8[..blocks], &x_q8_scalar);
        let d_q8_q8_v = unsafe { avx2::dot_q8_0_q8_0_avx2(&w_q8[..blocks], &x_q8_scalar) };
        assert!((d_q8_q8_s - d_q8_q8_v).abs() < 1e-3);

        let d_q4_q8_s = dot_q4_0_q8_0_scalar(&w_q4[..blocks], &x_q8_scalar);
        let d_q4_q8_v = unsafe { avx2::dot_q4_0_q8_0_avx2(&w_q4[..blocks], &x_q8_scalar) };
        assert!((d_q4_q8_s - d_q4_q8_v).abs() < 1e-3);

        let d_q8_f32_s = dot_q8_0_f32_scalar(&w_q8[..blocks], &x);
        let d_q8_f32_v = unsafe { avx2::dot_q8_0_f32_avx2(&w_q8[..blocks], &x) };
        assert!((d_q8_f32_s - d_q8_f32_v).abs() < 1e-3);

        let d_q4_f32_s = dot_q4_0_f32_scalar(&w_q4[..blocks], &x);
        let d_q4_f32_v = unsafe { avx2::dot_q4_0_f32_avx2(&w_q4[..blocks], &x) };
        assert!((d_q4_f32_s - d_q4_f32_v).abs() < 1e-3);

        let sb = cols / QK_K;
        let d_q4k_q8_s = dot_q4_k_q8_0_scalar(&w_q4k[..sb], &x_q8_scalar);
        let d_q4k_q8_v = unsafe { avx2::dot_q4_k_q8_0_avx2(&w_q4k[..sb], &x_q8_scalar) };
        assert!((d_q4k_q8_s - d_q4k_q8_v).abs() < 1e-3);

        let d_q4k_f32_s = dot_q4_k_f32_scalar(&w_q4k[..sb], &x);
        let d_q4k_f32_v = unsafe { avx2::dot_q4_k_f32_avx2(&w_q4k[..sb], &x) };
        assert!((d_q4k_f32_s - d_q4k_f32_v).abs() < 1e-3);
    }
}
