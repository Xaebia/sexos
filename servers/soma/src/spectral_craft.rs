// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc` 1.58-Bit Ternary Spectral `.craft` Bank + Fixed `M=12`
//! INT4/BF16 [`SkillCode`] + 12-Scalar Spectral TTT (`#![forbid(unsafe_code)]`, zero new deps).
//!
//! Layout & ABI parity:
//! - [`SkillCode`] is strictly **8 bytes**: 6 bytes of offset-8 packed INT4 nibbles
//!   (`12` signed coordinates in `[-8, +7]`, even index in low nibble, odd in high nibble)
//!   followed by a 2-byte little-endian BF16 scale factor — **bit-identical** to bytes
//!   `0..8` of [`sex_soma_abi::TelepathyPacket`].
//! - Shared ternary spectral basis (`1..=12` atoms) is quantized with BitNet b1.58 absmean
//!   thresholding to `{-1, 0, +1}` and bit-packed at 2 bits/weight (4 weights per byte).
//! - Base atoms remain immutable across `insert` / `remove` / `compose_delta` / TTT / TENT-12,
//!   so unmounting any skill yields **bit-exact `0.0` drift** and zero catastrophic forgetting.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use sex_soma_abi::{DecodedTelepathy, TelepathyPacket};

use crate::error::SomaDaemonError;

/// Fixed spectral rank (`M = 12`) matching [`sex_soma_abi::TelepathyPacket`].
pub const SKILL_M: usize = 12;

/// Packed INT4 coordinate bytes (`12` nibbles × `4` bits = `6` bytes).
pub const SKILL_PACKED_BYTES: usize = SKILL_M / 2;

/// Exact byte size of [`SkillCode`] (`6` nibble bytes + `2` BF16 scale bytes = `8` bytes).
pub const SKILL_CODE_BYTES: usize = SKILL_PACKED_BYTES + 2;

/// Binary magic header for [`SpectralCraftBank::encode_bytes`] / `decode_bytes`.
const BANK_MAGIC: [u8; 8] = *b"SOMA-SC1";
const BANK_FORMAT_VERSION: u32 = 1;

/// Exact 12×12 Paley Hadamard matrix (`H_12 ∈ {-1, +1}^{12×12}`, quadratic residues mod 11).
const H12: [[f32; SKILL_M]; SKILL_M] = [
    [1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
    [1., -1., 1., -1., 1., 1., 1., -1., -1., -1., 1., -1.],
    [1., -1., -1., 1., -1., 1., 1., 1., -1., -1., -1., 1.],
    [1., 1., -1., -1., 1., -1., 1., 1., 1., -1., -1., -1.],
    [1., -1., 1., -1., -1., 1., -1., 1., 1., 1., -1., -1.],
    [1., -1., -1., 1., -1., -1., 1., -1., 1., 1., 1., -1.],
    [1., -1., -1., -1., 1., -1., -1., 1., -1., 1., 1., 1.],
    [1., 1., -1., -1., -1., 1., -1., -1., 1., -1., 1., 1.],
    [1., 1., 1., -1., -1., -1., 1., -1., -1., 1., -1., 1.],
    [1., 1., 1., 1., -1., -1., -1., 1., -1., -1., 1., -1.],
    [1., -1., 1., 1., 1., -1., -1., -1., 1., -1., -1., 1.],
    [1., 1., -1., 1., 1., 1., -1., -1., -1., 1., -1., -1.],
];

/// Fixed `M=12` signed INT4 + BF16 scale skill code (**exact 8 bytes**).
///
/// Wire layout (identical to `TelepathyPacket.0[0..8]`):
/// - `packed_nibbles[0..6]`: 12 signed INT4 coefficients (`[-8, +7]`, offset-8 encoded `0..=15`),
///   even index in low nibble (`0x0F`), odd index in high nibble (`<< 4`).
/// - `bf16_scale_bits`: little-endian BF16 scale factor (high 16 bits of IEEE-754 `f32`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SkillCode {
    pub packed_nibbles: [u8; SKILL_PACKED_BYTES],
    pub bf16_scale_bits: u16,
}

const _: () = assert!(size_of::<SkillCode>() == SKILL_CODE_BYTES);
const _: () = assert!(SKILL_CODE_BYTES == 8);

impl SkillCode {
    /// Quantize 12 finite `f32` spectral coefficients into an 8-byte INT4+BF16 [`SkillCode`],
    /// matching [`TelepathyPacket::encode_f32`] bit-for-bit on bytes `0..8`.
    ///
    /// Rejects any `NaN` or `±Inf` coefficient.
    pub fn quantize(coeffs: &[f32; SKILL_M]) -> Result<Self, SomaDaemonError> {
        let mut max_abs = 0.0_f32;
        for (idx, &v) in coeffs.iter().enumerate() {
            if !v.is_finite() {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "non-finite spectral coeff at index {idx}"
                )));
            }
            let a = abs_f32(v);
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
        let bf16_bits = bf16_bits_from_f32(scale);
        let eff_scale = f32_from_bf16_bits(bf16_bits);
        let mut qs = [0_i8; SKILL_M];
        if eff_scale > 0.0 {
            for k in 0..SKILL_M {
                let r = coeffs[k] / eff_scale;
                let rounded = if r >= 0.0 {
                    (r + 0.5) as i32
                } else {
                    (r - 0.5) as i32
                };
                qs[k] = rounded.clamp(-8, 7) as i8;
            }
        }
        Ok(Self::pack_quantized_unchecked(qs, bf16_bits))
    }

    /// Construct a [`SkillCode`] from pre-quantized INT4 coordinates (`-8..=+7`) and a finite
    /// BF16 scale factor.
    pub fn from_quantized(
        coords_i4: [i8; SKILL_M],
        bf16_scale_bits: u16,
    ) -> Result<Self, SomaDaemonError> {
        if !f32_from_bf16_bits(bf16_scale_bits).is_finite() {
            return Err(SomaDaemonError::CraftConflict(
                "non-finite bf16_scale_bits in SkillCode".into(),
            ));
        }
        Ok(Self::pack_quantized_unchecked(coords_i4, bf16_scale_bits))
    }

    #[inline]
    fn pack_quantized_unchecked(coords_i4: [i8; SKILL_M], bf16_scale_bits: u16) -> Self {
        let mut packed_nibbles = [0_u8; SKILL_PACKED_BYTES];
        for i in 0..SKILL_M {
            let q = coords_i4[i].clamp(-8, 7);
            let nib = (q + 8) as u8;
            if i & 1 == 0 {
                packed_nibbles[i >> 1] = nib;
            } else {
                packed_nibbles[i >> 1] |= nib << 4;
            }
        }
        Self {
            packed_nibbles,
            bf16_scale_bits,
        }
    }

    /// Unpack the 12 signed INT4 coordinates (`[-8, +7]`).
    #[inline]
    pub fn coords_i4(&self) -> [i8; SKILL_M] {
        let mut out = [0_i8; SKILL_M];
        for i in 0..SKILL_M {
            let b = self.packed_nibbles[i >> 1];
            let nib = if i & 1 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
            out[i] = (nib as i8) - 8;
        }
        out
    }

    /// Return the decoded `f32` scale factor, or `None` if `bf16_scale_bits` is `Inf`/`NaN`.
    #[inline]
    pub fn scale_f32(&self) -> Option<f32> {
        let scale = f32_from_bf16_bits(self.bf16_scale_bits);
        scale.is_finite().then_some(scale)
    }

    /// Dequantize into 12 `f32` spectral coefficients, rejecting non-finite BF16 scales.
    #[inline]
    pub fn dequantize(&self) -> Result<[f32; SKILL_M], SomaDaemonError> {
        let scale = self.scale_f32().ok_or_else(|| {
            SomaDaemonError::CraftConflict("non-finite bf16_scale_bits in SkillCode".into())
        })?;
        let qs = self.coords_i4();
        let mut out = [0.0_f32; SKILL_M];
        for i in 0..SKILL_M {
            out[i] = (qs[i] as f32) * scale;
        }
        Ok(out)
    }

    /// Exact wire byte count (`8` bytes).
    #[inline]
    pub const fn payload_bytes(&self) -> usize {
        SKILL_CODE_BYTES
    }

    /// Serialize into canonical 8-byte little-endian wire layout matching `TelepathyPacket.0[0..8]`.
    #[inline]
    pub fn to_bytes(self) -> [u8; SKILL_CODE_BYTES] {
        let sc = self.bf16_scale_bits.to_le_bytes();
        [
            self.packed_nibbles[0],
            self.packed_nibbles[1],
            self.packed_nibbles[2],
            self.packed_nibbles[3],
            self.packed_nibbles[4],
            self.packed_nibbles[5],
            sc[0],
            sc[1],
        ]
    }

    /// Deserialize from canonical 8-byte little-endian wire layout.
    ///
    /// Note: callers handling untrusted bytes should call [`Self::dequantize`] or
    /// [`Self::scale_f32`] to reject non-finite BF16 scales.
    #[inline]
    pub fn from_bytes(bytes: [u8; SKILL_CODE_BYTES]) -> Self {
        Self {
            packed_nibbles: [bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5]],
            bf16_scale_bits: u16::from_le_bytes([bytes[6], bytes[7]]),
        }
    }

    /// Deserialize from an exact 8-byte slice, rejecting wrong lengths or non-finite scales.
    pub fn try_from_slice(bytes: &[u8]) -> Result<Self, SomaDaemonError> {
        let arr: [u8; SKILL_CODE_BYTES] = bytes.try_into().map_err(|_| {
            SomaDaemonError::CraftConflict(format!(
                "SkillCode requires {SKILL_CODE_BYTES} bytes, got {}",
                bytes.len()
            ))
        })?;
        let code = Self::from_bytes(arr);
        let _ = code.scale_f32().ok_or_else(|| {
            SomaDaemonError::CraftConflict("non-finite bf16_scale_bits in SkillCode bytes".into())
        })?;
        Ok(code)
    }

    /// Wrap this 8-byte [`SkillCode`] inside an authenticated 16-byte [`TelepathyPacket`].
    pub fn to_telepathy_packet(
        self,
        service_id: u8,
        caller_caps: u8,
        hyp_fp16: u16,
        domain_salt: &[u8],
    ) -> Option<TelepathyPacket> {
        self.scale_f32()?;
        TelepathyPacket::encode_quantized(
            self.coords_i4(),
            self.bf16_scale_bits,
            service_id,
            caller_caps,
            hyp_fp16,
            domain_salt,
        )
    }

    /// Construct a [`SkillCode`] from an already-verified [`DecodedTelepathy`] payload.
    pub fn from_decoded_telepathy(dec: &DecodedTelepathy) -> Result<Self, SomaDaemonError> {
        Self::from_quantized(dec.coords_i4, dec.bf16_scale_bits)
    }

    /// Verify a [`TelepathyPacket`] against `domain_salt` and extract its 8-byte [`SkillCode`]
    /// alongside the decoded packet header.
    pub fn from_telepathy_packet(
        pkt: &TelepathyPacket,
        domain_salt: &[u8],
    ) -> Option<(Self, DecodedTelepathy)> {
        let dec = pkt.decode_verified(domain_salt)?;
        let code = Self::from_decoded_telepathy(&dec).ok()?;
        Some((code, dec))
    }
}

/// Pack ternary values in `{-1, 0, +1}` into 2 bits per element (4 values per byte):
/// `0b00 -> 0`, `0b01 -> +1`, `0b10 -> -1`.
pub fn pack_ternary(vals: &[i8]) -> Vec<u8> {
    let n_bytes = vals.len().div_ceil(4);
    let mut out = vec![0_u8; n_bytes];
    for (i, &v) in vals.iter().enumerate() {
        let code: u8 = match v {
            1 => 0b01,
            -1 => 0b10,
            _ => 0b00,
        };
        out[i >> 2] |= code << ((i & 3) << 1);
    }
    out
}

/// Unpack a single 2-bit ternary weight at `idx` directly from packed bytes (zero copy).
///
/// Returns `0.0` if `idx >> 2` is out of bounds for `packed`.
#[inline(always)]
pub fn unpack_ternary_at(packed: &[u8], idx: usize) -> f32 {
    let Some(&byte) = packed.get(idx >> 2) else {
        return 0.0;
    };
    let code = (byte >> ((idx & 3) << 1)) & 0b11;
    match code {
        0b01 => 1.0,
        0b10 => -1.0,
        _ => 0.0,
    }
}

/// Unpack `len` 2-bit ternary weights into `{-1, 0, +1}` integers.
pub fn unpack_ternary(packed: &[u8], len: usize) -> Result<Vec<i8>, SomaDaemonError> {
    let need = len.div_ceil(4);
    if packed.len() < need {
        return Err(SomaDaemonError::CraftConflict(format!(
            "packed ternary len {} < required {need} for {len} weights",
            packed.len()
        )));
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let code = (packed[i >> 2] >> ((i & 3) << 1)) & 0b11;
        let v = match code {
            0b01 => 1_i8,
            0b10 => -1_i8,
            _ => 0_i8,
        };
        out.push(v);
    }
    Ok(out)
}

/// Absmean 1.58-bit ternary quantization (BitNet b1.58 style):
/// `gamma = mean(|w|)`, `q = clamp(round(w / gamma), -1, 1)`.
///
/// Rejects any `NaN` or `±Inf` element.
pub fn quantize_absmean_ternary(w: &[f32]) -> Result<(Vec<u8>, f32), SomaDaemonError> {
    if w.is_empty() {
        return Ok((Vec::new(), 0.0));
    }
    let mut abs_sum = 0.0_f64;
    for (idx, &v) in w.iter().enumerate() {
        if !v.is_finite() {
            return Err(SomaDaemonError::CraftConflict(format!(
                "non-finite ternary atom weight at index {idx}"
            )));
        }
        abs_sum += abs_f32(v) as f64;
    }
    let absmean = (abs_sum / (w.len() as f64)) as f32;
    let gamma = absmean.max(1.0e-8);
    let inv = 1.0 / gamma;
    let mut q = Vec::with_capacity(w.len());
    for &v in w {
        let rounded = round_f32(v * inv).clamp(-1.0, 1.0) as i8;
        q.push(rounded);
    }
    Ok((pack_ternary(&q), gamma))
}

/// Shared 1.58-bit ternary spectral `.craft` bank for linear LoRA/delta projections
/// `[out_dim, in_dim]`, storing named 8-byte [`SkillCode`] entries in a deterministic `BTreeMap`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralCraftBank {
    pub out_dim: usize,
    pub in_dim: usize,
    pub m_atoms: usize,
    /// Packed 2-bit ternary atoms, laid out atom-major: `m_atoms` chunks of `ceil(out_dim*in_dim/4)` bytes.
    pub packed_atoms: Vec<u8>,
    pub bytes_per_atom: usize,
    /// Per-atom absmean scale `gamma_m`.
    pub atom_gammas: Vec<f32>,
    /// Named compact skills (8 bytes payload each!), iterated deterministically.
    skills: BTreeMap<String, SkillCode>,
}

impl SpectralCraftBank {
    /// Construct a bank from `1..=12` full-precision spectral basis matrices `[out_dim, in_dim]`.
    pub fn from_fp32_atoms(
        out_dim: usize,
        in_dim: usize,
        atoms: &[Vec<f32>],
    ) -> Result<Self, SomaDaemonError> {
        let mat_len = out_dim.checked_mul(in_dim).ok_or_else(|| {
            SomaDaemonError::CraftConflict("out_dim * in_dim overflow".into())
        })?;
        if out_dim == 0 || in_dim == 0 {
            return Err(SomaDaemonError::CraftConflict(
                "SpectralCraftBank requires non-zero out_dim and in_dim".into(),
            ));
        }
        let m_atoms = atoms.len();
        if m_atoms == 0 || m_atoms > SKILL_M {
            return Err(SomaDaemonError::CraftConflict(format!(
                "SpectralCraftBank requires 1..={SKILL_M} atoms, got {m_atoms}"
            )));
        }
        let bytes_per_atom = mat_len.div_ceil(4);
        let total_packed = m_atoms.checked_mul(bytes_per_atom).ok_or_else(|| {
            SomaDaemonError::CraftConflict("packed_atoms size overflow".into())
        })?;
        let mut packed_atoms = Vec::with_capacity(total_packed);
        let mut atom_gammas = Vec::with_capacity(m_atoms);
        for (idx, a) in atoms.iter().enumerate() {
            if a.len() != mat_len {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "atom {idx} len {} != expected {mat_len}",
                    a.len()
                )));
            }
            let (pk, gamma) = quantize_absmean_ternary(a)?;
            packed_atoms.extend_from_slice(&pk);
            atom_gammas.push(gamma);
        }
        Ok(Self {
            out_dim,
            in_dim,
            m_atoms,
            packed_atoms,
            bytes_per_atom,
            atom_gammas,
            skills: BTreeMap::new(),
        })
    }

    /// Quantize and insert a named skill from `M=12` finite `f32` spectral coefficients.
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        coeffs: &[f32; SKILL_M],
    ) -> Result<SkillCode, SomaDaemonError> {
        let code = SkillCode::quantize(coeffs)?;
        self.skills.insert(name.into(), code);
        Ok(code)
    }

    /// Insert a pre-quantized 8-byte [`SkillCode`], rejecting non-finite BF16 scales.
    pub fn insert_code(
        &mut self,
        name: impl Into<String>,
        code: SkillCode,
    ) -> Result<Option<SkillCode>, SomaDaemonError> {
        let _ = code.scale_f32().ok_or_else(|| {
            SomaDaemonError::CraftConflict("non-finite bf16_scale_bits on insert_code".into())
        })?;
        Ok(self.skills.insert(name.into(), code))
    }

    /// Look up a registered skill code by name.
    #[inline]
    pub fn get(&self, name: &str) -> Option<&SkillCode> {
        self.skills.get(name)
    }

    /// Unmount / remove a registered skill code by name.
    ///
    /// Leaves the frozen ternary basis and every other skill untouched (**bit-exact `0.0` drift**).
    #[inline]
    pub fn remove(&mut self, name: &str) -> Option<SkillCode> {
        self.skills.remove(name)
    }

    /// Number of registered skills.
    #[inline]
    pub fn len(&self) -> usize {
        self.skills.len()
    }

    /// Whether no skills are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// Return all registered skill names in deterministic lexicographic order.
    pub fn skill_names(&self) -> Vec<&str> {
        self.skills.keys().map(|s| s.as_str()).collect()
    }

    /// Compute `y_m = (gamma_m * A_m_ternary) @ x` for all `m in 0..M` directly from 2-bit packed bytes.
    pub fn project_atoms(&self, x: &[f32]) -> Result<Vec<Vec<f32>>, SomaDaemonError> {
        if x.len() != self.in_dim {
            return Err(SomaDaemonError::CraftConflict(format!(
                "x len {} != in_dim {}",
                x.len(),
                self.in_dim
            )));
        }
        validate_finite_slice(x, "x")?;
        let mut atom_outs = Vec::with_capacity(self.m_atoms);
        let row_aligned = self.in_dim & 3 == 0;
        let row_bytes = self.in_dim >> 2;
        for m in 0..self.m_atoms {
            let pk = &self.packed_atoms[m * self.bytes_per_atom..(m + 1) * self.bytes_per_atom];
            let gamma = self.atom_gammas[m];
            let mut y = vec![0.0_f32; self.out_dim];
            if row_aligned {
                for (row_pk, out_r) in pk.chunks_exact(row_bytes).zip(y.iter_mut()) {
                    *out_r = dot_ternary_aligned_row(row_pk, x) * gamma;
                }
            } else {
                for (r, out_r) in y.iter_mut().enumerate() {
                    *out_r = dot_ternary_unaligned_row(pk, r * self.in_dim, x) * gamma;
                }
            }
            atom_outs.push(y);
        }
        Ok(atom_outs)
    }

    /// Compose the additive delta for a slice of mounted skill names without mutating the bank:
    /// `delta_y = sum_s sum_m c_{s,m} * (gamma_m * A_m) @ x`.
    ///
    /// Adding/removing unrelated skills never alters the output of `names` (**bit-exact `0.0` drift**).
    pub fn compose_delta(&self, names: &[&str], x: &[f32]) -> Result<Vec<f32>, SomaDaemonError> {
        let mut out = vec![0.0_f32; self.out_dim];
        self.compose_delta_into(names, x, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation [`Self::compose_delta`] writing directly into caller-owned `out`.
    pub fn compose_delta_into(
        &self,
        names: &[&str],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), SomaDaemonError> {
        let mut coeffs = [0.0_f32; SKILL_M];
        for &name in names {
            let code = self.skills.get(name).ok_or_else(|| {
                SomaDaemonError::NotFound(format!("spectral skill '{name}' not found"))
            })?;
            let decoded = code.dequantize()?;
            for m in 0..self.m_atoms {
                coeffs[m] += decoded[m];
            }
        }
        self.forward_with_coeffs_into(&coeffs, x, out)
    }

    /// Compose the additive delta directly from raw 8-byte [`SkillCode`] values.
    pub fn compose_codes(
        &self,
        codes: &[SkillCode],
        x: &[f32],
    ) -> Result<Vec<f32>, SomaDaemonError> {
        let mut out = vec![0.0_f32; self.out_dim];
        self.compose_codes_into(codes, x, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation [`Self::compose_codes`] writing directly into caller-owned `out`.
    pub fn compose_codes_into(
        &self,
        codes: &[SkillCode],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), SomaDaemonError> {
        let mut coeffs = [0.0_f32; SKILL_M];
        for code in codes {
            let decoded = code.dequantize()?;
            for m in 0..self.m_atoms {
                coeffs[m] += decoded[m];
            }
        }
        self.forward_with_coeffs_into(&coeffs, x, out)
    }

    /// Apply a single named skill (`delta_y = sum_m c_m * (gamma_m * A_m) @ x`).
    pub fn forward_skill(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, SomaDaemonError> {
        let code = self.skills.get(name).ok_or_else(|| {
            SomaDaemonError::NotFound(format!("spectral skill '{name}' not found"))
        })?;
        let coeffs = code.dequantize()?;
        self.forward_with_coeffs(&coeffs, x)
    }

    /// Apply arbitrary spectral coefficients `c` (delegates to [`Self::forward_with_coeffs_into`]).
    pub fn forward_with_coeffs(
        &self,
        coeffs: &[f32; SKILL_M],
        x: &[f32],
    ) -> Result<Vec<f32>, SomaDaemonError> {
        let mut out = vec![0.0_f32; self.out_dim];
        self.forward_with_coeffs_into(coeffs, x, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation forward projection applying arbitrary spectral coefficients `coeffs`
    /// directly into `out` using a 4-wide packed ternary byte LUT (`TERNARY4_LUT`) with
    /// zero heap allocation, zero per-row alignment branching, and hoisted atom scales.
    pub fn forward_with_coeffs_into(
        &self,
        coeffs: &[f32; SKILL_M],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), SomaDaemonError> {
        if x.len() != self.in_dim {
            return Err(SomaDaemonError::CraftConflict(format!(
                "x len {} != in_dim {}",
                x.len(),
                self.in_dim
            )));
        }
        if out.len() != self.out_dim {
            return Err(SomaDaemonError::CraftConflict(format!(
                "out len {} != out_dim {}",
                out.len(),
                self.out_dim
            )));
        }
        validate_finite_slice(&coeffs[..self.m_atoms], "coeffs")?;
        validate_finite_slice(x, "x")?;

        let mut active: [(&[u8], f32); SKILL_M] = [(&[], 0.0); SKILL_M];
        let mut n_active = 0usize;
        for (m, &cm) in coeffs[..self.m_atoms].iter().enumerate() {
            if cm == 0.0 {
                continue;
            }
            let pk = &self.packed_atoms[m * self.bytes_per_atom..(m + 1) * self.bytes_per_atom];
            active[n_active] = (pk, cm * self.atom_gammas[m]);
            n_active += 1;
        }
        if n_active == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let active = &active[..n_active];
        if let Ok(x64) = <&[f32; 64]>::try_from(x) {
            forward_64_atoms_xlut(active, x64, out);
        } else if self.in_dim & 3 == 0 {
            let row_bytes = self.in_dim >> 2;
            let mut r = 0usize;
            while r + 4 <= self.out_dim {
                let mut out_acc = [0.0_f32; 4];
                let base = r * row_bytes;
                for &(pk, scale) in active {
                    let rows = &pk[base..base + 4 * row_bytes];
                    let r0 = &rows[..row_bytes];
                    let r1 = &rows[row_bytes..2 * row_bytes];
                    let r2 = &rows[2 * row_bytes..3 * row_bytes];
                    let r3 = &rows[3 * row_bytes..];
                    out_acc[0] += dot_ternary_aligned_row(r0, x) * scale;
                    out_acc[1] += dot_ternary_aligned_row(r1, x) * scale;
                    out_acc[2] += dot_ternary_aligned_row(r2, x) * scale;
                    out_acc[3] += dot_ternary_aligned_row(r3, x) * scale;
                }
                out[r] = out_acc[0];
                out[r + 1] = out_acc[1];
                out[r + 2] = out_acc[2];
                out[r + 3] = out_acc[3];
                r += 4;
            }
            while r < self.out_dim {
                let mut acc = 0.0_f32;
                let base = r * row_bytes;
                for &(pk, scale) in active {
                    acc += dot_ternary_aligned_row(&pk[base..base + row_bytes], x) * scale;
                }
                out[r] = acc;
                r += 1;
            }
        } else {
            for (r, out_r) in out.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                let base = r * self.in_dim;
                for &(pk, scale) in active {
                    acc += dot_ternary_unaligned_row(pk, base, x) * scale;
                }
                *out_r = acc;
            }
        }
        Ok(())
    }

    /// P8 12-Scalar Spectral TTT: adapt to an unseen task from `(xs, ys)` pairs by optimizing
    /// only the `M` scalar coefficients while keeping the shared ternary basis frozen
    /// (**`0.00%` catastrophic forgetting** on all previously stored skills).
    pub fn spectral_ttt_adapt(
        &mut self,
        skill_name: impl Into<String>,
        xs: &[Vec<f32>],
        ys: &[Vec<f32>],
        steps: usize,
        lr: f32,
    ) -> Result<(SkillCode, f32, f32), SomaDaemonError> {
        if xs.is_empty() || xs.len() != ys.len() {
            return Err(SomaDaemonError::CraftConflict("invalid TTT dataset".into()));
        }
        if !lr.is_finite() || lr <= 0.0 {
            return Err(SomaDaemonError::CraftConflict("invalid TTT learning rate".into()));
        }
        let mut basis_projs = Vec::with_capacity(xs.len());
        for (x, y) in xs.iter().zip(ys.iter()) {
            if y.len() != self.out_dim {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "TTT target len {} != out_dim {}",
                    y.len(),
                    self.out_dim
                )));
            }
            validate_finite_slice(y, "y")?;
            basis_projs.push(self.project_atoms(x)?);
        }

        // Break the c = 0 saddle point with small deterministic init.
        let mut coeffs = [0.0_f32; SKILL_M];
        for m in 0..self.m_atoms {
            coeffs[m] = if m & 1 == 0 { 0.05 } else { -0.05 };
        }

        let eval_mse = |c: &[f32; SKILL_M]| -> f32 {
            let mut loss = 0.0_f32;
            let mut count = 0_usize;
            for (bp, target) in basis_projs.iter().zip(ys.iter()) {
                for r in 0..self.out_dim {
                    let mut pred = 0.0_f32;
                    for m in 0..self.m_atoms {
                        pred += c[m] * bp[m][r];
                    }
                    let diff = pred - target[r];
                    loss += diff * diff;
                    count += 1;
                }
            }
            loss / (count.max(1) as f32)
        };

        let init_mse = eval_mse(&coeffs);
        let n_elems = (xs.len() * self.out_dim) as f32;

        let mut m1 = [0.0_f32; SKILL_M];
        let mut m2 = [0.0_f32; SKILL_M];
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1.0e-8_f32;
        let mut b1_pow = 1.0_f32;
        let mut b2_pow = 1.0_f32;

        for _ in 0..steps {
            let mut grad = [0.0_f32; SKILL_M];
            for (bp, target) in basis_projs.iter().zip(ys.iter()) {
                for r in 0..self.out_dim {
                    let mut pred = 0.0_f32;
                    for m in 0..self.m_atoms {
                        pred += coeffs[m] * bp[m][r];
                    }
                    let err = 2.0 * (pred - target[r]) / n_elems;
                    for m in 0..self.m_atoms {
                        grad[m] += err * bp[m][r];
                    }
                }
            }
            b1_pow *= beta1;
            b2_pow *= beta2;
            let bc1 = 1.0 - b1_pow;
            let bc2 = 1.0 - b2_pow;
            for m in 0..self.m_atoms {
                m1[m] = beta1 * m1[m] + (1.0 - beta1) * grad[m];
                m2[m] = beta2 * m2[m] + (1.0 - beta2) * grad[m] * grad[m];
                let mh = m1[m] / bc1;
                let vh = m2[m] / bc2;
                coeffs[m] -= lr * mh / (sqrt_f32(vh) + eps);
            }
        }

        let final_mse = eval_mse(&coeffs);
        let code = self.insert(skill_name, &coeffs)?;
        Ok((code, init_mse, final_mse))
    }

    /// Zero-label, zero-backprop unsupervised `TENT-12` adaptation via coordinate finite differences
    /// minimizing Shannon entropy on `(base_logits, xs)` while keeping prior skills bit-identical.
    pub fn tent12_unsupervised_adapt(
        &mut self,
        skill_name: impl Into<String>,
        base_logits: &[Vec<f32>],
        xs: &[Vec<f32>],
        steps: usize,
        lr: f32,
        l2_trust_region: f32,
    ) -> Result<(SkillCode, f32, f32), SomaDaemonError> {
        let basis_projs = self.validate_and_project_tent(base_logits, xs, lr, l2_trust_region)?;
        let mut coeffs = [0.0_f32; SKILL_M];
        for m in 0..self.m_atoms {
            coeffs[m] = if m & 1 == 0 { 0.15 } else { -0.15 };
        }
        let (init_h, _) =
            eval_entropy_loss(&basis_projs, base_logits, &coeffs, self.m_atoms, self.out_dim, l2_trust_region);
        let eps = 0.02_f32;
        let mut m1 = [0.0_f32; SKILL_M];
        let mut m2 = [0.0_f32; SKILL_M];
        let mut b1_pow = 1.0_f32;
        let mut b2_pow = 1.0_f32;

        for _ in 0..steps {
            let mut grad = [0.0_f32; SKILL_M];
            for m in 0..self.m_atoms {
                coeffs[m] += eps;
                let (_, lp) = eval_entropy_loss(
                    &basis_projs,
                    base_logits,
                    &coeffs,
                    self.m_atoms,
                    self.out_dim,
                    l2_trust_region,
                );
                coeffs[m] -= 2.0 * eps;
                let (_, lm) = eval_entropy_loss(
                    &basis_projs,
                    base_logits,
                    &coeffs,
                    self.m_atoms,
                    self.out_dim,
                    l2_trust_region,
                );
                coeffs[m] += eps;
                grad[m] = (lp - lm) / (2.0 * eps);
            }
            b1_pow *= 0.9;
            b2_pow *= 0.999;
            let bc1 = 1.0 - b1_pow;
            let bc2 = 1.0 - b2_pow;
            for m in 0..self.m_atoms {
                m1[m] = 0.9 * m1[m] + 0.1 * grad[m];
                m2[m] = 0.999 * m2[m] + 0.001 * grad[m] * grad[m];
                let step = lr * (m1[m] / bc1) / (sqrt_f32(m2[m] / bc2) + 1.0e-8);
                coeffs[m] = (coeffs[m] - step).clamp(-3.0, 3.0);
            }
        }

        let (final_h, _) =
            eval_entropy_loss(&basis_projs, base_logits, &coeffs, self.m_atoms, self.out_dim, l2_trust_region);
        let code = self.insert(skill_name, &coeffs)?;
        Ok((code, init_h, final_h))
    }

    /// Paley Hadamard-12 all-axis SPSA `TENT-12` adaptation (2 forward evals per step).
    pub fn tent12_hadamard_spsa_adapt(
        &mut self,
        skill_name: impl Into<String>,
        base_logits: &[Vec<f32>],
        xs: &[Vec<f32>],
        steps: usize,
        lr: f32,
        l2_trust_region: f32,
    ) -> Result<(SkillCode, f32, f32), SomaDaemonError> {
        let basis_projs = self.validate_and_project_tent(base_logits, xs, lr, l2_trust_region)?;
        let mut coeffs = [0.0_f32; SKILL_M];
        for m in 0..self.m_atoms {
            coeffs[m] = if m & 1 == 0 { 0.15 } else { -0.15 };
        }
        let (init_h, _) =
            eval_entropy_loss(&basis_projs, base_logits, &coeffs, self.m_atoms, self.out_dim, l2_trust_region);
        let eps = 0.03_f32;
        let mut m1 = [0.0_f32; SKILL_M];
        let mut m2 = [0.0_f32; SKILL_M];
        let mut c_plus = [0.0_f32; SKILL_M];
        let mut c_minus = [0.0_f32; SKILL_M];
        let mut b1_pow = 1.0_f32;
        let mut b2_pow = 1.0_f32;

        for t in 0..steps {
            let dir = &H12[t % SKILL_M];
            for m in 0..self.m_atoms {
                let dm = dir[m];
                c_plus[m] = coeffs[m] + eps * dm;
                c_minus[m] = coeffs[m] - eps * dm;
            }
            let (_, lp) = eval_entropy_loss(
                &basis_projs,
                base_logits,
                &c_plus,
                self.m_atoms,
                self.out_dim,
                l2_trust_region,
            );
            let (_, lm) = eval_entropy_loss(
                &basis_projs,
                base_logits,
                &c_minus,
                self.m_atoms,
                self.out_dim,
                l2_trust_region,
            );
            let g_proj = (lp - lm) / (2.0 * eps);

            b1_pow *= 0.9;
            b2_pow *= 0.999;
            let bc1 = 1.0 - b1_pow;
            let bc2 = 1.0 - b2_pow;
            for m in 0..self.m_atoms {
                let gm = g_proj * dir[m];
                m1[m] = 0.9 * m1[m] + 0.1 * gm;
                m2[m] = 0.999 * m2[m] + 0.001 * gm * gm;
                let step = lr * (m1[m] / bc1) / (sqrt_f32(m2[m] / bc2) + 1.0e-8);
                coeffs[m] = (coeffs[m] - step).clamp(-3.0, 3.0);
            }
        }

        let (final_h, _) =
            eval_entropy_loss(&basis_projs, base_logits, &coeffs, self.m_atoms, self.out_dim, l2_trust_region);
        let code = self.insert(skill_name, &coeffs)?;
        Ok((code, init_h, final_h))
    }

    fn validate_and_project_tent(
        &self,
        base_logits: &[Vec<f32>],
        xs: &[Vec<f32>],
        lr: f32,
        l2_trust_region: f32,
    ) -> Result<Vec<Vec<Vec<f32>>>, SomaDaemonError> {
        if xs.is_empty() || xs.len() != base_logits.len() {
            return Err(SomaDaemonError::CraftConflict(
                "invalid TENT-12 input batch".into(),
            ));
        }
        if !lr.is_finite() || lr <= 0.0 || !l2_trust_region.is_finite() || l2_trust_region < 0.0 {
            return Err(SomaDaemonError::CraftConflict(
                "invalid TENT-12 hyperparameters".into(),
            ));
        }
        let mut basis_projs = Vec::with_capacity(xs.len());
        for (x, bl) in xs.iter().zip(base_logits.iter()) {
            if bl.len() != self.out_dim {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "base_logits len {} != out_dim {}",
                    bl.len(),
                    self.out_dim
                )));
            }
            validate_finite_slice(bl, "base_logits")?;
            basis_projs.push(self.project_atoms(x)?);
        }
        Ok(basis_projs)
    }

    /// Total and marginal compression ratio vs storing `K` dense FP16 matrices `[out_dim, in_dim]`.
    pub fn compression_ratio_vs_fp16(&self) -> (f64, f64) {
        let k = self.skills.len().max(1);
        let fp16_per_skill = (self.out_dim * self.in_dim * 2) as f64;
        let fp16_total = fp16_per_skill * (k as f64);
        let basis_bytes = (self.packed_atoms.len() + self.atom_gammas.len() * 4) as f64;
        let skills_bytes = (self.skills.len() * SKILL_CODE_BYTES) as f64;
        let marginal_bytes = SKILL_CODE_BYTES as f64;
        (
            fp16_total / (basis_bytes + skills_bytes).max(1.0),
            fp16_per_skill / marginal_bytes,
        )
    }

    /// Encode this bank into a deterministic pure-Rust binary snapshot (`SOMA-SC1`).
    pub fn encode_bytes(&self) -> Result<Vec<u8>, SomaDaemonError> {
        let mut out = Vec::with_capacity(32 + self.packed_atoms.len() + self.atom_gammas.len() * 4);
        out.extend_from_slice(&BANK_MAGIC);
        out.extend_from_slice(&BANK_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.out_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.in_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.m_atoms as u32).to_le_bytes());
        out.extend_from_slice(&(self.bytes_per_atom as u32).to_le_bytes());
        out.extend_from_slice(&self.packed_atoms);
        for &g in &self.atom_gammas {
            if !g.is_finite() {
                return Err(SomaDaemonError::CraftConflict(
                    "non-finite atom gamma during encode".into(),
                ));
            }
            out.extend_from_slice(&g.to_le_bytes());
        }
        out.extend_from_slice(&(self.skills.len() as u32).to_le_bytes());
        for (name, code) in &self.skills {
            let nb = name.as_bytes();
            let nlen: u32 = nb.len().try_into().map_err(|_| {
                SomaDaemonError::CraftConflict("skill name exceeds u32 length".into())
            })?;
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&code.to_bytes());
        }
        Ok(out)
    }

    /// Decode a deterministic `SOMA-SC1` binary snapshot, rejecting corruption and non-finite floats.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, SomaDaemonError> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.take(8)?;
        if magic != BANK_MAGIC {
            return Err(SomaDaemonError::CraftConflict(
                "invalid SOMA-SC1 spectral bank magic".into(),
            ));
        }
        let version = cur.read_u32()?;
        if version != BANK_FORMAT_VERSION {
            return Err(SomaDaemonError::CraftConflict(format!(
                "unsupported SOMA-SC1 version {version}"
            )));
        }
        let out_dim = cur.read_u32()? as usize;
        let in_dim = cur.read_u32()? as usize;
        let m_atoms = cur.read_u32()? as usize;
        let bytes_per_atom = cur.read_u32()? as usize;
        if out_dim == 0 || in_dim == 0 || m_atoms == 0 || m_atoms > SKILL_M {
            return Err(SomaDaemonError::CraftConflict(
                "invalid spectral bank dimensions".into(),
            ));
        }
        let mat_len = out_dim.checked_mul(in_dim).ok_or_else(|| {
            SomaDaemonError::CraftConflict("spectral bank dims overflow".into())
        })?;
        let expected_bpa = mat_len.div_ceil(4);
        if bytes_per_atom != expected_bpa {
            return Err(SomaDaemonError::CraftConflict(format!(
                "bytes_per_atom {bytes_per_atom} != expected {expected_bpa}"
            )));
        }
        let total_packed = m_atoms.checked_mul(bytes_per_atom).ok_or_else(|| {
            SomaDaemonError::CraftConflict("packed_atoms length overflow".into())
        })?;
        let packed_atoms = cur.take(total_packed)?.to_vec();
        let mut atom_gammas = Vec::with_capacity(m_atoms);
        for _ in 0..m_atoms {
            let g = cur.read_f32()?;
            if !g.is_finite() || g < 0.0 {
                return Err(SomaDaemonError::CraftConflict(
                    "invalid non-finite or negative atom gamma".into(),
                ));
            }
            atom_gammas.push(g);
        }
        let skill_count = cur.read_u32()? as usize;
        let mut skills = BTreeMap::new();
        for _ in 0..skill_count {
            let nlen = cur.read_u32()? as usize;
            let nb = cur.take(nlen)?;
            let name = core::str::from_utf8(nb)
                .map_err(|_| SomaDaemonError::CraftConflict("invalid utf-8 skill name".into()))?;
            let code_bytes = cur.take(SKILL_CODE_BYTES)?;
            let code = SkillCode::try_from_slice(code_bytes)?;
            skills.insert(String::from(name), code);
        }
        if !cur.is_eof() {
            return Err(SomaDaemonError::CraftConflict(
                "trailing bytes after SOMA-SC1 payload".into(),
            ));
        }
        Ok(Self {
            out_dim,
            in_dim,
            m_atoms,
            packed_atoms,
            bytes_per_atom,
            atom_gammas,
            skills,
        })
    }
}

fn eval_entropy_loss(
    basis_projs: &[Vec<Vec<f32>>],
    base_logits: &[Vec<f32>],
    c: &[f32; SKILL_M],
    m_atoms: usize,
    out_dim: usize,
    l2_trust_region: f32,
) -> (f32, f32) {
    let mut h_sum = 0.0_f32;
    let mut logits = vec![0.0_f32; out_dim];
    for (bp, base_l) in basis_projs.iter().zip(base_logits.iter()) {
        logits.copy_from_slice(base_l);
        for m in 0..m_atoms {
            let cm = c[m];
            if cm != 0.0 {
                let ym = &bp[m];
                for r in 0..out_dim {
                    logits[r] += cm * ym[r];
                }
            }
        }
        let mut max_l = f32::NEG_INFINITY;
        for &v in &logits {
            if v > max_l {
                max_l = v;
            }
        }
        let mut sum_e = 0.0_f32;
        for v in &mut logits {
            let e = exp_f32(*v - max_l);
            *v = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e.max(1.0e-12);
        let mut h = 0.0_f32;
        for &e in &logits {
            let p = e * inv_s;
            if p > 1.0e-12 {
                h -= p * ln_f32(p);
            }
        }
        h_sum += h;
    }
    let mean_h = h_sum / (basis_projs.len() as f32);
    let mut l2 = 0.0_f32;
    for m in 0..m_atoms {
        l2 += c[m] * c[m];
    }
    (mean_h, mean_h + l2_trust_region * l2)
}

/// Pre-expanded 4-weight ternary byte table (`00 -> 0, 01 -> +1, 10 -> -1, 11 -> 0`),
/// exact 4 KiB in `.rodata`, turning 4 packed weights into one contiguous 16-byte SIMD load.
const TERNARY4_LUT: [[f32; 4]; 256] = {
    let lut1 = [0.0_f32, 1.0_f32, -1.0_f32, 0.0_f32];
    let mut table = [[0.0_f32; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        table[b] = [
            lut1[b & 3],
            lut1[(b >> 2) & 3],
            lut1[(b >> 4) & 3],
            lut1[(b >> 6) & 3],
        ];
        b += 1;
    }
    table
};

/// Build a 16 KiB L1d-resident dot-product table for `in_dim == 64`:
/// `lut[k][b] = dot(ternary(b), x[4k..4k+4])`, eliminating all inner-loop `fmul`s,
/// 16-byte LUT loads, and horizontal reductions.
#[inline(always)]
fn build_x_lut_64(x: &[f32; 64]) -> [[f32; 256]; 16] {
    let mut lut = [[0.0_f32; 256]; 16];
    for (k, dst) in lut.iter_mut().enumerate() {
        let xb = k * 4;
        let x0 = x[xb];
        let x1 = x[xb + 1];
        let x2 = x[xb + 2];
        let x3 = x[xb + 3];
        let p = x0 + x1;
        let m = x1 - x0;
        let lo0 = [0.0_f32, x0, -x0, 0.0];
        let lo1 = [x1, p, m, x1];
        let lo2 = [-x1, -m, -p, -x1];
        let hi_vals = [
            0.0_f32,
            x2,
            -x2,
            0.0,
            x3,
            x2 + x3,
            x3 - x2,
            x3,
            -x3,
            x2 - x3,
            -(x2 + x3),
            -x3,
            0.0,
            x2,
            -x2,
            0.0,
        ];
        for (hi, &h) in hi_vals.iter().enumerate() {
            let off = hi * 16;
            let row = &mut dst[off..off + 16];
            row[0] = lo0[0] + h;
            row[1] = lo0[1] + h;
            row[2] = lo0[2] + h;
            row[3] = lo0[3] + h;
            row[4] = lo1[0] + h;
            row[5] = lo1[1] + h;
            row[6] = lo1[2] + h;
            row[7] = lo1[3] + h;
            row[8] = lo2[0] + h;
            row[9] = lo2[1] + h;
            row[10] = lo2[2] + h;
            row[11] = lo2[3] + h;
            row[12] = lo0[0] + h;
            row[13] = lo0[1] + h;
            row[14] = lo0[2] + h;
            row[15] = lo0[3] + h;
        }
    }
    lut
}

/// Evaluate one 16-byte packed ternary row (`64` weights) using two `u64` loads and
/// a balanced depth-4 binary reduction tree against `lut`.
#[inline(always)]
fn dot_row_64_xlut(lut: &[[f32; 256]; 16], row: &[u8]) -> f32 {
    let (Ok(lo), Ok(hi)) = (
        <&[u8; 8]>::try_from(&row[..8]),
        <&[u8; 8]>::try_from(&row[8..16]),
    ) else {
        return 0.0;
    };
    let wl = u64::from_le_bytes(*lo);
    let wh = u64::from_le_bytes(*hi);
    let s0 = (lut[0][(wl & 0xFF) as usize] + lut[1][((wl >> 8) & 0xFF) as usize])
        + (lut[2][((wl >> 16) & 0xFF) as usize] + lut[3][((wl >> 24) & 0xFF) as usize]);
    let s1 = (lut[4][((wl >> 32) & 0xFF) as usize] + lut[5][((wl >> 40) & 0xFF) as usize])
        + (lut[6][((wl >> 48) & 0xFF) as usize] + lut[7][(wl >> 56) as usize]);
    let s2 = (lut[8][(wh & 0xFF) as usize] + lut[9][((wh >> 8) & 0xFF) as usize])
        + (lut[10][((wh >> 16) & 0xFF) as usize] + lut[11][((wh >> 24) & 0xFF) as usize]);
    let s3 = (lut[12][((wh >> 32) & 0xFF) as usize] + lut[13][((wh >> 40) & 0xFF) as usize])
        + (lut[14][((wh >> 48) & 0xFF) as usize] + lut[15][(wh >> 56) as usize]);
    (s0 + s1) + (s2 + s3)
}

/// Fixed `in_dim == 64` ternary forward kernel: streams each 1 KiB atom sequentially
/// with 4-row cache-line tiling (64 bytes), 2× `u64` row loads, and `x_lut` dot lookup.
#[inline(always)]
fn forward_64_atoms_xlut(active: &[(&[u8], f32)], x: &[f32; 64], out: &mut [f32]) {
    let lut = build_x_lut_64(x);
    out.fill(0.0);
    for &(pk, scale) in active {
        let mut out_chunks = out.chunks_exact_mut(4);
        let mut pk_chunks = pk.chunks_exact(64);
        for (chunk, rows) in out_chunks.by_ref().zip(pk_chunks.by_ref()) {
            let mut acc = [0.0_f32; 4];
            acc[0] = dot_row_64_xlut(&lut, &rows[..16]);
            acc[1] = dot_row_64_xlut(&lut, &rows[16..32]);
            acc[2] = dot_row_64_xlut(&lut, &rows[32..48]);
            acc[3] = dot_row_64_xlut(&lut, &rows[48..64]);
            chunk[0] += acc[0] * scale;
            chunk[1] += acc[1] * scale;
            chunk[2] += acc[2] * scale;
            chunk[3] += acc[3] * scale;
        }
        for (out_r, row) in out_chunks
            .into_remainder()
            .iter_mut()
            .zip(pk_chunks.remainder().chunks_exact(16))
        {
            *out_r += dot_row_64_xlut(&lut, row) * scale;
        }
    }
}

/// Fast aligned packed ternary row dot product (`x.len() == row_pk.len() * 4`).
#[inline(always)]
fn dot_ternary_aligned_row(row_pk: &[u8], x: &[f32]) -> f32 {
    let mut acc = [0.0_f32; 4];
    for (&b, xs) in row_pk.iter().zip(x.chunks_exact(4)) {
        let w = &TERNARY4_LUT[b as usize];
        acc[0] += w[0] * xs[0];
        acc[1] += w[1] * xs[1];
        acc[2] += w[2] * xs[2];
        acc[3] += w[3] * xs[3];
    }
    acc[0] + acc[1] + acc[2] + acc[3]
}

#[inline]
fn dot_ternary_unaligned_row(pk: &[u8], row_base: usize, x: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (c, &xc) in x.iter().enumerate() {
        acc += unpack_ternary_at(pk, row_base + c) * xc;
    }
    acc
}

#[inline]
pub(crate) fn validate_finite_slice(vals: &[f32], label: &str) -> Result<(), SomaDaemonError> {
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(SomaDaemonError::CraftConflict(format!(
                "non-finite {label} element at index {idx}"
            )));
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn bf16_bits_from_f32(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

#[inline]
pub(crate) fn f32_from_bf16_bits(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub(crate) fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline]
pub(crate) fn round_f32(x: f32) -> f32 {
    if !x.is_finite() || abs_f32(x) >= 8_388_608.0 {
        return x;
    }
    let t = (x as i64) as f32;
    let frac = x - t;
    if frac >= 0.5 {
        t + 1.0
    } else if frac <= -0.5 {
        t - 1.0
    } else {
        t
    }
}

#[inline]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    if x < 0.0 || x.is_nan() {
        return f32::NAN;
    }
    if !x.is_finite() {
        return f32::INFINITY;
    }
    let (xs, scale) = if x < 1.175_494_4e-38_f32 {
        (x * 16_777_216.0, 1.0 / 4_096.0)
    } else {
        (x, 1.0)
    };
    let mut y = f32::from_bits((xs.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5 * (y + xs / y);
    y = 0.5 * (y + xs / y);
    y = 0.5 * (y + xs / y);
    y = 0.5 * (y + xs / y);
    y * scale
}

pub(crate) fn exp_f32(x: f32) -> f32 {
    const LN2: f64 = core::f64::consts::LN_2;
    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= -88.722_84_f32 {
        return 0.0;
    }
    if x >= 88.722_84_f32 {
        return f32::INFINITY;
    }
    let xd = x as f64;
    let kf = (xd * INV_LN2) + if xd >= 0.0 { 0.5 } else { -0.5 };
    let k = kf as i64;
    let r = xd - (k as f64) * LN2;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    (p * scale) as f32
}

pub(crate) fn ln_f32(x: f32) -> f32 {
    const LN2: f64 = core::f64::consts::LN_2;
    const SQRT2: f64 = core::f64::consts::SQRT_2;
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if !x.is_finite() {
        return f32::INFINITY;
    }
    let xd = x as f64;
    let bits = xd.to_bits();
    let mut exp = ((bits >> 52) & 0x7FF) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023_u64 << 52));
    if m > SQRT2 {
        m *= 0.5;
        exp += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 2.0
        * t
        * (1.0
            + t2 * (1.0 / 3.0
                + t2 * (1.0 / 5.0
                    + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0))))));
    ((exp as f64) * LN2 + poly) as f32
}

pub(crate) fn ln_1p_f32(x: f32) -> f32 {
    if abs_f32(x) < 1.0e-3 {
        x - 0.5 * x * x + (x * x * x) / 3.0
    } else {
        ln_f32((1.0_f64 + (x as f64)) as f32)
    }
}

pub(crate) struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], SomaDaemonError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            SomaDaemonError::CraftConflict("binary decode offset overflow".into())
        })?;
        if end > self.bytes.len() {
            return Err(SomaDaemonError::CraftConflict(
                "truncated binary payload".into(),
            ));
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32, SomaDaemonError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub(crate) fn read_u64(&mut self) -> Result<u64, SomaDaemonError> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    pub(crate) fn read_f32(&mut self) -> Result<f32, SomaDaemonError> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    pub(crate) fn is_eof(&self) -> bool {
        self.pos == self.bytes.len()
    }
}
