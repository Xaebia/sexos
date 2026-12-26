// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! **Fast-TurboQuant** online KV-cache compressor (`arXiv:2606.21448` + `arXiv:2504.19874`).
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero-heap-allocation implementation:
//! 1. **Multiplier-free Fast Walsh-Hadamard Transform ([`fwht_inplace`])** paired with
//!    deterministic Rademacher `±1` sign flips (`S_1`) spreads channel outliers uniformly
//!    across all `D` coordinates — additions & subtractions only, **0 multiplies during
//!    rotation**.
//! 2. **Universal Lloyd-Max Gaussian MSE quantization** (2-bit, 3-bit, or 4-bit symmetric
//!    codebooks optimal for `N(0, 1)` scaled by `||k||_2 / sqrt(D)`). Zero per-channel
//!    calibration and zero outlier tables required.
//! 3. **1-bit QJL residual sign projection (`arXiv:2504.19874`)** using a second
//!    independent Rademacher-FWHT transform (`R_2`) on the quantization residual
//!    `r = y - y_hat`. Storing 1 sign bit per dimension plus `||r||_2` eliminates the
//!    Lloyd-Max shrinkage bias AND cuts single-sample inner-product variance by ~43%
//!    (`pi/2 - 1 ≈ 0.571` vs `1.0`).
//!
//! ## Serialized Layout (`compressed_bytes = 8 + mse_bytes + qjl_bytes`)
//! - `bytes[0..4]`: `k_scale = ||k||_2 / sqrt(D)` (little-endian `f32`)
//! - `bytes[4..8]`: `r_scale = ||r||_2 * sqrt(pi / 2) / D` (little-endian `f32`)
//! - `bytes[8 .. 8 + mse_bytes]`: bit-packed 2-bit / 3-bit / 4-bit centroid indices
//! - `bytes[8 + mse_bytes ..]`: bit-packed 1-bit QJL residual sign sketch
//!
//! For `head_dim = 128`:
//! - FP16 baseline: `256 bytes/token/head` (FP32: `512 bytes/token/head`)
//! - [`TurboKvMode::Bits3Qjl1`]: `48 + 16 + 8 = 72 bytes` (**3.56× vs FP16, 7.11× vs FP32**)
//! - [`TurboKvMode::Bits2Qjl1`]: `32 + 16 + 8 = 56 bytes` (**4.57× vs FP16, 9.14× vs FP32**)
//! - [`TurboKvMode::Bits4Qjl1`]: `64 + 16 + 8 = 88 bytes` (**2.91× vs FP16, 5.82× vs FP32**)

use crate::math::sqrt_f32;
use crate::KernelError;

/// Maximum supported KV head dimension (stack scratch sizing).
pub const TURBO_KV_MAX_DIM: usize = 256;

/// Header size in bytes: `k_scale: f32` + `r_scale: f32`.
pub const TURBO_KV_HEADER_BYTES: usize = 8;

/// Exact `sqrt(pi / 2)` scaling constant for unbiased 1-bit QJL inner-product estimation.
const SQRT_PI_OVER_2: f32 = 1.253_314_137_315_500_1;

/// Exact 2-bit symmetric Lloyd-Max centroids for standard normal `N(0, 1)`.
/// Theoretical MSE distortion = `0.117482` (`9.30 dB` SQNR).
pub const LLOYD_MAX_2BIT: [f32; 4] = [-1.510_417_61, -0.452_780_03, 0.452_780_03, 1.510_417_61];
const BOUNDS_2BIT: [f32; 3] = [-0.981_598_82, 0.0, 0.981_598_82];

/// Exact 3-bit symmetric Lloyd-Max centroids for standard normal `N(0, 1)`.
/// Theoretical MSE distortion = `0.034548` (`14.62 dB` SQNR).
pub const LLOYD_MAX_3BIT: [f32; 8] = [
    -2.151_945_70,
    -1.343_909_28,
    -0.756_005_28,
    -0.245_094_18,
    0.245_094_18,
    0.756_005_28,
    1.343_909_28,
    2.151_945_70,
];
const BOUNDS_3BIT: [f32; 7] = [
    -1.747_927_49,
    -1.049_957_28,
    -0.500_549_73,
    0.0,
    0.500_549_73,
    1.049_957_28,
    1.747_927_49,
];

/// Exact 4-bit symmetric Lloyd-Max centroids for standard normal `N(0, 1)`.
/// Theoretical MSE distortion = `0.009501` (`20.22 dB` SQNR).
pub const LLOYD_MAX_4BIT: [f32; 16] = [
    -2.732_896_76,
    -2.069_364_26,
    -1.618_400_44,
    -1.256_564_85,
    -0.942_629_10,
    -0.656_981_75,
    -0.388_188_71,
    -0.128_443_00,
    0.128_443_00,
    0.388_188_71,
    0.656_981_75,
    0.942_629_10,
    1.256_564_85,
    1.618_400_44,
    2.069_364_26,
    2.732_896_76,
];
const BOUNDS_4BIT: [f32; 15] = [
    -2.401_130_51,
    -1.843_882_35,
    -1.437_482_64,
    -1.099_596_97,
    -0.799_805_43,
    -0.522_585_23,
    -0.258_315_86,
    0.0,
    0.258_315_86,
    0.522_585_23,
    0.799_805_43,
    1.099_596_97,
    1.437_482_64,
    1.843_882_35,
    2.401_130_51,
];

/// Fast-TurboQuant bit budget for the MSE stage (+ always 1-bit QJL residual sketch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TurboKvMode {
    /// 2-bit Lloyd-Max MSE + 1-bit QJL residual (`56 B` at `D=128`, `4.57×` vs FP16).
    Bits2Qjl1 = 2,
    /// 3-bit Lloyd-Max MSE + 1-bit QJL residual (`72 B` at `D=128`, `3.56×` vs FP16).
    Bits3Qjl1 = 3,
    /// 4-bit Lloyd-Max MSE + 1-bit QJL residual (`88 B` at `D=128`, `2.91×` vs FP16).
    Bits4Qjl1 = 4,
}

impl TurboKvMode {
    /// Bits per dimension allocated to the MSE Lloyd-Max stage.
    #[inline]
    pub const fn mse_bits(self) -> usize {
        self as usize
    }

    /// Packed byte count of the MSE stage for vector dimension `dim`.
    #[inline]
    pub const fn mse_bytes(self, dim: usize) -> usize {
        (dim * self.mse_bits()) / 8
    }

    /// Packed byte count of the 1-bit QJL residual sign sketch for dimension `dim`.
    #[inline]
    pub const fn qjl_bytes(dim: usize) -> usize {
        dim / 8
    }
}

/// Returns `true` for supported Fast-TurboQuant head dimensions (`32 | 64 | 128 | 256`).
#[inline]
pub const fn is_valid_turbo_dim(dim: usize) -> bool {
    matches!(dim, 32 | 64 | 128 | 256)
}

/// SplitMix64 mixing function for deterministic Rademacher sign masks.
#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Build a 256-bit Rademacher sign mask (`bit == 1` => negate element).
const fn build_sign_mask(seed: u64) -> [u64; 4] {
    [
        splitmix64(seed ^ 0x0123_4567_89ab_cdef),
        splitmix64(seed ^ 0xfedc_ba98_7654_3210),
        splitmix64(seed ^ 0xa5a5_5a5a_f0f0_0f0f),
        splitmix64(seed ^ 0x5555_aaaa_3333_cccc),
    ]
}

/// Apply deterministic Rademacher sign flips (`±1`) in place — **0 multiplications**.
#[inline]
fn apply_signs_inplace(x: &mut [f32], mask: &[u64; 4]) {
    let n = x.len();
    let mut base = 0usize;
    let mut word_idx = 0usize;
    while base < n {
        let mut bits = mask[word_idx];
        let end = (base + 64).min(n);
        let chunk = &mut x[base..end];
        for v in chunk.iter_mut() {
            if (bits & 1) != 0 {
                *v = -*v;
            }
            bits >>= 1;
        }
        base = end;
        word_idx += 1;
    }
}

/// Multiplier-free in-place Fast Walsh-Hadamard Transform (`H * x`).
///
/// Requires `x.len()` to be a non-zero power of 2. Uses strictly additions and
/// subtractions (**0 multiplications**). Satisfies the involution identity
/// `fwht_inplace(fwht_inplace(x)) == D * x`.
pub fn fwht_inplace(x: &mut [f32]) -> Result<(), KernelError> {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(KernelError::UnalignedDimension);
    }

    let mut half = 1usize;
    while half < n {
        let stride = half << 1;
        let mut start = 0usize;
        while start < n {
            let (left, right) = x[start..start + stride].split_at_mut(half);
            for j in 0..half {
                let u = left[j];
                let v = right[j];
                left[j] = u + v;
                right[j] = u - v;
            }
            start += stride;
        }
        half = stride;
    }
    Ok(())
}

/// Normalized orthonormal Fast Walsh-Hadamard Transform (`H * x / sqrt(D)`).
///
/// Satisfies exact orthogonality `⟨H_norm(x), H_norm(y)⟩ = ⟨x, y⟩` and exact
/// involution `H_norm(H_norm(x)) = x`.
pub fn fwht_normalized_inplace(x: &mut [f32]) -> Result<(), KernelError> {
    fwht_inplace(x)?;
    let inv_sqrt_n = 1.0 / sqrt_f32(x.len() as f32);
    for v in x.iter_mut() {
        *v *= inv_sqrt_n;
    }
    Ok(())
}

/// Pre-rotated query vector ready to dot against any number of compressed KV entries.
///
/// Constructed once per attention query via [`TurboKvCodec::prepare_query`] with zero
/// heap allocation.
#[derive(Clone, Copy, Debug)]
pub struct PreparedQuery {
    dim: usize,
    /// Orthonormal rotated query `R_1(q) = H_norm(S_1 * q)`.
    pub q_rot: [f32; TURBO_KV_MAX_DIM],
    /// Unnormalized QJL query `H(S_2 * R_1(q))`. Paired with `r_scale = ||r||_2 * sqrt(pi/2) / D`.
    pub q_qjl: [f32; TURBO_KV_MAX_DIM],
}

impl PreparedQuery {
    /// Active head dimension stored in this prepared query.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

/// Fast-TurboQuant codec for a fixed `(dim, mode, seed)` configuration.
///
/// Pure value type (`Copy`, zero heap allocation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurboKvCodec {
    dim: usize,
    mode: TurboKvMode,
    seed: u64,
    inv_sqrt_dim: f32,
    qjl_r_factor: f32,
    signs_mse: [u64; 4],
    signs_qjl: [u64; 4],
}

impl TurboKvCodec {
    /// Create a new Fast-TurboQuant codec for `dim ∈ {32, 64, 128, 256}`.
    pub fn new(dim: usize, mode: TurboKvMode, seed: u64) -> Result<Self, KernelError> {
        if !is_valid_turbo_dim(dim) {
            return Err(KernelError::UnalignedDimension);
        }
        let d_f32 = dim as f32;
        let inv_sqrt_dim = 1.0 / sqrt_f32(d_f32);
        // Combined with unnormalized H(S_2 * R_1(q)) in PreparedQuery::q_qjl:
        //   r_norm * sqrt(pi / (2 * D)) * <R_2(q_rot), sign(R_2(r))>
        // = r_norm * sqrt(pi / 2) / D   * <H(S_2 * q_rot), sign(H(S_2 * r))>
        let qjl_r_factor = SQRT_PI_OVER_2 / d_f32;
        let signs_mse = build_sign_mask(seed);
        let signs_qjl = build_sign_mask(splitmix64(seed ^ 0x9e37_79b9_7f4a_7c15));
        Ok(Self {
            dim,
            mode,
            seed,
            inv_sqrt_dim,
            qjl_r_factor,
            signs_mse,
            signs_qjl,
        })
    }

    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub const fn mode(&self) -> TurboKvMode {
        self.mode
    }

    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Exact serialized byte size per compressed KV vector.
    #[inline]
    pub const fn compressed_bytes_for(dim: usize, mode: TurboKvMode) -> usize {
        TURBO_KV_HEADER_BYTES + mode.mse_bytes(dim) + TurboKvMode::qjl_bytes(dim)
    }

    /// Exact serialized byte size per compressed KV vector for this codec.
    #[inline]
    pub const fn compressed_bytes(&self) -> usize {
        Self::compressed_bytes_for(self.dim, self.mode)
    }

    /// Baseline FP16 vector size in bytes (`2 * dim`).
    #[inline]
    pub const fn fp16_bytes(&self) -> usize {
        self.dim * 2
    }

    /// Baseline FP32 vector size in bytes (`4 * dim`).
    #[inline]
    pub const fn fp32_bytes(&self) -> usize {
        self.dim * 4
    }

    /// Compression ratio relative to FP16 KV cache.
    #[inline]
    pub fn compression_ratio_vs_fp16(&self) -> f32 {
        (self.fp16_bytes() as f32) / (self.compressed_bytes() as f32)
    }

    /// Compression ratio relative to FP32 KV cache.
    #[inline]
    pub fn compression_ratio_vs_fp32(&self) -> f32 {
        (self.fp32_bytes() as f32) / (self.compressed_bytes() as f32)
    }

    /// Compress a single FP32 key/value vector `k` (length `dim`) into `out`
    /// (length `self.compressed_bytes()`). Zero heap allocations.
    pub fn compress(&self, k: &[f32], out: &mut [u8]) -> Result<(), KernelError> {
        let d = self.dim;
        let expected_out = self.compressed_bytes();
        if k.len() != d || out.len() != expected_out {
            return Err(KernelError::DimensionMismatch);
        }

        // 1. Apply R_1(k) = H_norm(S_1 * k) with zero multiplies during FWHT.
        let mut buf = [0.0f32; TURBO_KV_MAX_DIM];
        let y = &mut buf[..d];
        y.copy_from_slice(k);
        apply_signs_inplace(y, &self.signs_mse);
        fwht_inplace(y)?;

        let inv_sqrt_d = self.inv_sqrt_dim;
        let mut norm_sq = 0.0f32;
        for v in y.iter_mut() {
            let scaled = *v * inv_sqrt_d;
            *v = scaled;
            norm_sq += scaled * scaled;
        }

        if norm_sq == 0.0 {
            out.fill(0);
            return Ok(());
        }

        let k_scale = sqrt_f32(norm_sq) * inv_sqrt_d;
        let inv_k_scale = 1.0 / k_scale;

        // 2. Lloyd-Max MSE quantization + residual computation (in-place inside `y`).
        let mut codes = [0u8; TURBO_KV_MAX_DIM];
        let mut r_norm_sq = 0.0f32;
        match self.mode {
            TurboKvMode::Bits2Qjl1 => {
                for i in 0..d {
                    let z = y[i] * inv_k_scale;
                    let idx = quantize_2bit(z);
                    codes[i] = idx;
                    let r = y[i] - k_scale * LLOYD_MAX_2BIT[idx as usize];
                    y[i] = r;
                    r_norm_sq += r * r;
                }
            }
            TurboKvMode::Bits3Qjl1 => {
                for i in 0..d {
                    let z = y[i] * inv_k_scale;
                    let idx = quantize_3bit(z);
                    codes[i] = idx;
                    let r = y[i] - k_scale * LLOYD_MAX_3BIT[idx as usize];
                    y[i] = r;
                    r_norm_sq += r * r;
                }
            }
            TurboKvMode::Bits4Qjl1 => {
                for i in 0..d {
                    let z = y[i] * inv_k_scale;
                    let idx = quantize_4bit(z);
                    codes[i] = idx;
                    let r = y[i] - k_scale * LLOYD_MAX_4BIT[idx as usize];
                    y[i] = r;
                    r_norm_sq += r * r;
                }
            }
        }

        let mse_bytes = self.mode.mse_bytes(d);
        let (header, rest) = out.split_at_mut(TURBO_KV_HEADER_BYTES);
        let (mse_dst, qjl_dst) = rest.split_at_mut(mse_bytes);

        pack_mse_codes(self.mode, &codes[..d], mse_dst);

        // 3. 1-bit QJL residual sign projection via second Rademacher-FWHT `R_2`.
        //    Scaling by `1/sqrt(D)` is omitted since positive scale preserves signs.
        let r_norm = sqrt_f32(r_norm_sq);
        let r_scale = r_norm * self.qjl_r_factor;
        apply_signs_inplace(y, &self.signs_qjl);
        fwht_inplace(y)?;
        pack_qjl_signs(y, qjl_dst);

        header[0..4].copy_from_slice(&k_scale.to_le_bytes());
        header[4..8].copy_from_slice(&r_scale.to_le_bytes());
        Ok(())
    }

    /// Pre-rotate a query vector `q` (length `dim`) once for fast asymmetric dot products.
    pub fn prepare_query(&self, q: &[f32]) -> Result<PreparedQuery, KernelError> {
        let d = self.dim;
        if q.len() != d {
            return Err(KernelError::DimensionMismatch);
        }
        let mut pq = PreparedQuery {
            dim: d,
            q_rot: [0.0f32; TURBO_KV_MAX_DIM],
            q_qjl: [0.0f32; TURBO_KV_MAX_DIM],
        };

        // q_rot = H_norm(S_1 * q)
        let qr = &mut pq.q_rot[..d];
        qr.copy_from_slice(q);
        apply_signs_inplace(qr, &self.signs_mse);
        fwht_inplace(qr)?;
        let inv_sqrt_d = self.inv_sqrt_dim;
        for v in qr.iter_mut() {
            *v *= inv_sqrt_d;
        }

        // q_qjl = H(S_2 * q_rot)  (1/sqrt(D) folded into stored `r_scale`)
        let qq = &mut pq.q_qjl[..d];
        qq.copy_from_slice(qr);
        apply_signs_inplace(qq, &self.signs_qjl);
        fwht_inplace(qq)?;

        Ok(pq)
    }

    /// Compute unbiased asymmetric dot product `<q, k_hat>` (MSE + 1-bit QJL correction)
    /// directly in the rotated domain without materializing full FP32 `k`.
    pub fn dot_prepared(
        &self,
        pq: &PreparedQuery,
        compressed_k: &[u8],
    ) -> Result<f32, KernelError> {
        let d = self.dim;
        if pq.dim != d || compressed_k.len() != self.compressed_bytes() {
            return Err(KernelError::DimensionMismatch);
        }
        let k_scale = f32::from_le_bytes([
            compressed_k[0],
            compressed_k[1],
            compressed_k[2],
            compressed_k[3],
        ]);
        if k_scale == 0.0 {
            return Ok(0.0);
        }
        let r_scale = f32::from_le_bytes([
            compressed_k[4],
            compressed_k[5],
            compressed_k[6],
            compressed_k[7],
        ]);
        let mse_bytes = self.mode.mse_bytes(d);
        let mse_src = &compressed_k[TURBO_KV_HEADER_BYTES..TURBO_KV_HEADER_BYTES + mse_bytes];
        let qjl_src = &compressed_k[TURBO_KV_HEADER_BYTES + mse_bytes..];

        let mse_dot = dot_mse_packed(self.mode, &pq.q_rot[..d], mse_src);
        let qjl_dot = dot_qjl_packed(&pq.q_qjl[..d], qjl_src);
        Ok(k_scale * mse_dot + r_scale * qjl_dot)
    }

    /// Compute MSE-only asymmetric dot product `<q, k_mse>` (omitting QJL residual term).
    /// Useful for ablating QJL bias/variance reduction against [`Self::dot_prepared`].
    pub fn dot_mse_only(
        &self,
        pq: &PreparedQuery,
        compressed_k: &[u8],
    ) -> Result<f32, KernelError> {
        let d = self.dim;
        if pq.dim != d || compressed_k.len() != self.compressed_bytes() {
            return Err(KernelError::DimensionMismatch);
        }
        let k_scale = f32::from_le_bytes([
            compressed_k[0],
            compressed_k[1],
            compressed_k[2],
            compressed_k[3],
        ]);
        if k_scale == 0.0 {
            return Ok(0.0);
        }
        let mse_bytes = self.mode.mse_bytes(d);
        let mse_src = &compressed_k[TURBO_KV_HEADER_BYTES..TURBO_KV_HEADER_BYTES + mse_bytes];
        Ok(k_scale * dot_mse_packed(self.mode, &pq.q_rot[..d], mse_src))
    }

    /// Convenience one-shot asymmetric dot product `<q, k_hat>`.
    /// For scoring many cached keys against one query, prefer [`Self::prepare_query`]
    /// followed by [`Self::dot_prepared`].
    pub fn dot_compressed_query(
        &self,
        q: &[f32],
        compressed_k: &[u8],
    ) -> Result<f32, KernelError> {
        let pq = self.prepare_query(q)?;
        self.dot_prepared(&pq, compressed_k)
    }

    /// Reconstruct the MSE-stage vector in the rotated domain (`R_1(k_mse)`).
    pub fn dequantize_rotated(
        &self,
        compressed_k: &[u8],
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        let d = self.dim;
        if compressed_k.len() != self.compressed_bytes() || out.len() != d {
            return Err(KernelError::DimensionMismatch);
        }
        let k_scale = f32::from_le_bytes([
            compressed_k[0],
            compressed_k[1],
            compressed_k[2],
            compressed_k[3],
        ]);
        if k_scale == 0.0 {
            out.fill(0.0);
            return Ok(());
        }
        let mse_bytes = self.mode.mse_bytes(d);
        let mse_src = &compressed_k[TURBO_KV_HEADER_BYTES..TURBO_KV_HEADER_BYTES + mse_bytes];
        unpack_mse_scaled(self.mode, mse_src, k_scale, out);
        Ok(())
    }

    /// Reconstruct the MSE-stage vector back into the original key/value coordinate basis.
    pub fn dequantize(&self, compressed_k: &[u8], out: &mut [f32]) -> Result<(), KernelError> {
        self.dequantize_rotated(compressed_k, out)?;
        // Inverse of R_1(k) = H_norm(S_1 * k) is R_1^T(y) = S_1 * H_norm(y).
        fwht_normalized_inplace(out)?;
        apply_signs_inplace(out, &self.signs_mse);
        Ok(())
    }
}

#[inline]
fn quantize_2bit(z: f32) -> u8 {
    if z <= BOUNDS_2BIT[1] {
        if z <= BOUNDS_2BIT[0] {
            0
        } else {
            1
        }
    } else if z <= BOUNDS_2BIT[2] {
        2
    } else {
        3
    }
}

#[inline]
fn quantize_3bit(z: f32) -> u8 {
    if z <= BOUNDS_3BIT[3] {
        if z <= BOUNDS_3BIT[1] {
            if z <= BOUNDS_3BIT[0] {
                0
            } else {
                1
            }
        } else if z <= BOUNDS_3BIT[2] {
            2
        } else {
            3
        }
    } else if z <= BOUNDS_3BIT[5] {
        if z <= BOUNDS_3BIT[4] {
            4
        } else {
            5
        }
    } else if z <= BOUNDS_3BIT[6] {
        6
    } else {
        7
    }
}

#[inline]
fn quantize_4bit(z: f32) -> u8 {
    let mut lo = 0usize;
    let mut hi = 15usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if z > BOUNDS_4BIT[mid] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo as u8
}

#[inline]
fn pack_mse_codes(mode: TurboKvMode, codes: &[u8], dst: &mut [u8]) {
    match mode {
        TurboKvMode::Bits2Qjl1 => {
            for (out_byte, chunk) in dst.iter_mut().zip(codes.chunks_exact(4)) {
                *out_byte = (chunk[0] & 0x03)
                    | ((chunk[1] & 0x03) << 2)
                    | ((chunk[2] & 0x03) << 4)
                    | ((chunk[3] & 0x03) << 6);
            }
        }
        TurboKvMode::Bits3Qjl1 => {
            for (out_chunk, chunk) in dst.chunks_exact_mut(3).zip(codes.chunks_exact(8)) {
                let packed: u32 = (chunk[0] as u32 & 0x07)
                    | ((chunk[1] as u32 & 0x07) << 3)
                    | ((chunk[2] as u32 & 0x07) << 6)
                    | ((chunk[3] as u32 & 0x07) << 9)
                    | ((chunk[4] as u32 & 0x07) << 12)
                    | ((chunk[5] as u32 & 0x07) << 15)
                    | ((chunk[6] as u32 & 0x07) << 18)
                    | ((chunk[7] as u32 & 0x07) << 21);
                out_chunk[0] = packed as u8;
                out_chunk[1] = (packed >> 8) as u8;
                out_chunk[2] = (packed >> 16) as u8;
            }
        }
        TurboKvMode::Bits4Qjl1 => {
            for (out_byte, chunk) in dst.iter_mut().zip(codes.chunks_exact(2)) {
                *out_byte = (chunk[0] & 0x0f) | ((chunk[1] & 0x0f) << 4);
            }
        }
    }
}

#[inline]
fn pack_qjl_signs(projected: &[f32], dst: &mut [u8]) {
    for (out_byte, chunk) in dst.iter_mut().zip(projected.chunks_exact(8)) {
        let mut b = 0u8;
        if chunk[0] >= 0.0 {
            b |= 1 << 0;
        }
        if chunk[1] >= 0.0 {
            b |= 1 << 1;
        }
        if chunk[2] >= 0.0 {
            b |= 1 << 2;
        }
        if chunk[3] >= 0.0 {
            b |= 1 << 3;
        }
        if chunk[4] >= 0.0 {
            b |= 1 << 4;
        }
        if chunk[5] >= 0.0 {
            b |= 1 << 5;
        }
        if chunk[6] >= 0.0 {
            b |= 1 << 6;
        }
        if chunk[7] >= 0.0 {
            b |= 1 << 7;
        }
        *out_byte = b;
    }
}

#[inline]
fn dot_mse_packed(mode: TurboKvMode, q_rot: &[f32], src: &[u8]) -> f32 {
    let mut acc = 0.0f32;
    match mode {
        TurboKvMode::Bits2Qjl1 => {
            for (&byte, q) in src.iter().zip(q_rot.chunks_exact(4)) {
                acc += q[0] * LLOYD_MAX_2BIT[(byte & 0x03) as usize]
                    + q[1] * LLOYD_MAX_2BIT[((byte >> 2) & 0x03) as usize]
                    + q[2] * LLOYD_MAX_2BIT[((byte >> 4) & 0x03) as usize]
                    + q[3] * LLOYD_MAX_2BIT[((byte >> 6) & 0x03) as usize];
            }
        }
        TurboKvMode::Bits3Qjl1 => {
            for (c, q) in src.chunks_exact(3).zip(q_rot.chunks_exact(8)) {
                let p = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16);
                acc += q[0] * LLOYD_MAX_3BIT[(p & 0x07) as usize]
                    + q[1] * LLOYD_MAX_3BIT[((p >> 3) & 0x07) as usize]
                    + q[2] * LLOYD_MAX_3BIT[((p >> 6) & 0x07) as usize]
                    + q[3] * LLOYD_MAX_3BIT[((p >> 9) & 0x07) as usize]
                    + q[4] * LLOYD_MAX_3BIT[((p >> 12) & 0x07) as usize]
                    + q[5] * LLOYD_MAX_3BIT[((p >> 15) & 0x07) as usize]
                    + q[6] * LLOYD_MAX_3BIT[((p >> 18) & 0x07) as usize]
                    + q[7] * LLOYD_MAX_3BIT[((p >> 21) & 0x07) as usize];
            }
        }
        TurboKvMode::Bits4Qjl1 => {
            for (&byte, q) in src.iter().zip(q_rot.chunks_exact(2)) {
                acc += q[0] * LLOYD_MAX_4BIT[(byte & 0x0f) as usize]
                    + q[1] * LLOYD_MAX_4BIT[((byte >> 4) & 0x0f) as usize];
            }
        }
    }
    acc
}

#[inline]
fn dot_qjl_packed(q_qjl: &[f32], src: &[u8]) -> f32 {
    let mut acc = 0.0f32;
    for (&byte, q) in src.iter().zip(q_qjl.chunks_exact(8)) {
        acc += if (byte & 0x01) != 0 { q[0] } else { -q[0] };
        acc += if (byte & 0x02) != 0 { q[1] } else { -q[1] };
        acc += if (byte & 0x04) != 0 { q[2] } else { -q[2] };
        acc += if (byte & 0x08) != 0 { q[3] } else { -q[3] };
        acc += if (byte & 0x10) != 0 { q[4] } else { -q[4] };
        acc += if (byte & 0x20) != 0 { q[5] } else { -q[5] };
        acc += if (byte & 0x40) != 0 { q[6] } else { -q[6] };
        acc += if (byte & 0x80) != 0 { q[7] } else { -q[7] };
    }
    acc
}

#[inline]
fn unpack_mse_scaled(mode: TurboKvMode, src: &[u8], k_scale: f32, out: &mut [f32]) {
    match mode {
        TurboKvMode::Bits2Qjl1 => {
            for (&byte, dst) in src.iter().zip(out.chunks_exact_mut(4)) {
                dst[0] = k_scale * LLOYD_MAX_2BIT[(byte & 0x03) as usize];
                dst[1] = k_scale * LLOYD_MAX_2BIT[((byte >> 2) & 0x03) as usize];
                dst[2] = k_scale * LLOYD_MAX_2BIT[((byte >> 4) & 0x03) as usize];
                dst[3] = k_scale * LLOYD_MAX_2BIT[((byte >> 6) & 0x03) as usize];
            }
        }
        TurboKvMode::Bits3Qjl1 => {
            for (c, dst) in src.chunks_exact(3).zip(out.chunks_exact_mut(8)) {
                let p = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16);
                dst[0] = k_scale * LLOYD_MAX_3BIT[(p & 0x07) as usize];
                dst[1] = k_scale * LLOYD_MAX_3BIT[((p >> 3) & 0x07) as usize];
                dst[2] = k_scale * LLOYD_MAX_3BIT[((p >> 6) & 0x07) as usize];
                dst[3] = k_scale * LLOYD_MAX_3BIT[((p >> 9) & 0x07) as usize];
                dst[4] = k_scale * LLOYD_MAX_3BIT[((p >> 12) & 0x07) as usize];
                dst[5] = k_scale * LLOYD_MAX_3BIT[((p >> 15) & 0x07) as usize];
                dst[6] = k_scale * LLOYD_MAX_3BIT[((p >> 18) & 0x07) as usize];
                dst[7] = k_scale * LLOYD_MAX_3BIT[((p >> 21) & 0x07) as usize];
            }
        }
        TurboKvMode::Bits4Qjl1 => {
            for (&byte, dst) in src.iter().zip(out.chunks_exact_mut(2)) {
                dst[0] = k_scale * LLOYD_MAX_4BIT[(byte & 0x0f) as usize];
                dst[1] = k_scale * LLOYD_MAX_4BIT[((byte >> 4) & 0x0f) as usize];
            }
        }
    }
}
