// SPDX-License-Identifier: GPL-3.0-only
//! Temporary zero-dependency exact mirror of the frozen `sex-soma-abi` 16B/64B wire layouts.
//!
//! Exists solely so `servers/soma` builds cleanly on `origin/master` with zero conflict
//! against pending PR #2005 (`crates/sex-soma-abi/`). Once PR #2005 merges, swap
//! `crate::abi_layout` imports to re-exports from `sex_soma_abi` and remove this module.
//!
//! Reuses [`crate::crypto::blake3_hash`] so zero duplicate BLAKE3 compression code is added.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Compute standard BLAKE3-256 over a single block of length `<= 64` using
/// [`crate::crypto::blake3_hash`].
///
/// Returns `None` if `input.len() > 64`.
#[inline]
pub fn blake3_single_block(input: &[u8]) -> Option<[u8; 32]> {
    if input.len() > 64 {
        return None;
    }
    Some(crate::crypto::blake3_hash(input))
}

/// Truncated 32-bit BLAKE3 authentication tag for `header12 || salt` (`salt.len() <= 52`).
pub fn tag32_header12(header12: &[u8; 12], domain_salt: &[u8]) -> Option<[u8; 4]> {
    if domain_salt.len() > 52 {
        return None;
    }
    let mut buf = [0u8; 64];
    buf[..12].copy_from_slice(header12);
    buf[12..12 + domain_salt.len()].copy_from_slice(domain_salt);
    let digest = blake3_single_block(&buf[..12 + domain_salt.len()])?;
    Some([digest[0], digest[1], digest[2], digest[3]])
}

/// Constant-time 4-byte equality check (avoids early-exit timing leaks).
#[inline]
pub fn ct_eq_4(a: &[u8; 4], b: &[u8; 4]) -> bool {
    let diff = (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3]);
    diff == 0
}

/// Domain identifiers for [`SurpriseEvent::domain`].
///
/// NOTE: `VoiceUrsula (4)` is strictly isolated from `AudioPms (3)` — they share only this
/// pure data enum and never import code or weights from each other.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JepaDomain {
    Unknown = 0,
    OsKernel = 1,
    CodeAst = 2,
    AudioPms = 3,
    VoiceUrsula = 4,
    FaceGenny = 5,
    RayHouse = 6,
    ThermalDvfs = 7,
}

impl JepaDomain {
    #[inline]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::OsKernel),
            2 => Some(Self::CodeAst),
            3 => Some(Self::AudioPms),
            4 => Some(Self::VoiceUrsula),
            5 => Some(Self::FaceGenny),
            6 => Some(Self::RayHouse),
            7 => Some(Self::ThermalDvfs),
            _ => None,
        }
    }
}

/// Deterministic blind-spot verifier bitmask flags for [`SurpriseEvent::verifier_flags`].
pub const VERIFY_NONE: u16 = 0;
pub const VERIFY_COMPILER_OR_KANI: u16 = 1 << 0;
pub const VERIFY_AUDIO_ECHOGRAM: u16 = 1 << 1;
pub const VERIFY_AUDIO_PHASE_PLV: u16 = 1 << 2;
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 3;
pub const VERIFY_SCHED_DEADLINE: u16 = 1 << 4;
pub const VERIFY_PKU_BOUNDS: u16 = 1 << 5;

/// Strictly 16-byte (`128-bit`) zero-English cross-mind skill + capability packet.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TelepathyPacket(pub [u8; 16]);

const _: () = assert!(core::mem::size_of::<TelepathyPacket>() == 16);
const _: () = assert!(core::mem::align_of::<TelepathyPacket>() == 1);

impl TelepathyPacket {
    /// Encode 12 quantized INT4 coordinates (`-8..=+7`), BF16 scale bits, service/caps header,
    /// 16D hyperbolic sign fingerprint, and a BLAKE3-32 tag (`domain_salt.len() <= 52`).
    pub fn encode_quantized(
        coords_i4: [i8; 12],
        bf16_scale_bits: u16,
        service_id: u8,
        caller_caps: u8,
        hyp_fp16: u16,
        domain_salt: &[u8],
    ) -> Option<Self> {
        let mut buf = [0u8; 16];
        let mut i = 0;
        while i < 12 {
            let q = coords_i4[i].clamp(-8, 7);
            let nib = (q + 8) as u8;
            if i % 2 == 0 {
                buf[i / 2] = nib;
            } else {
                buf[i / 2] |= nib << 4;
            }
            i += 1;
        }
        let sc = bf16_scale_bits.to_le_bytes();
        buf[6] = sc[0];
        buf[7] = sc[1];
        buf[8] = service_id;
        buf[9] = caller_caps;
        let hp = hyp_fp16.to_le_bytes();
        buf[10] = hp[0];
        buf[11] = hp[1];

        let mut header12 = [0u8; 12];
        header12.copy_from_slice(&buf[..12]);
        let tag = tag32_header12(&header12, domain_salt)?;
        buf[12..16].copy_from_slice(&tag);
        Some(Self(buf))
    }

    /// Encode `f32` 12D spectral coords by quantizing cleanly to INT4 + BF16 scale.
    pub fn encode_f32(
        coeffs: &[f32; 12],
        service_id: u8,
        caller_caps: u8,
        hyp_fp16: u16,
        domain_salt: &[u8],
    ) -> Option<Self> {
        let mut max_abs = 0.0f32;
        let mut i = 0;
        while i < 12 {
            let v = coeffs[i];
            if !v.is_finite() {
                return None;
            }
            let a = if v < 0.0 { -v } else { v };
            if a > max_abs {
                max_abs = a;
            }
            i += 1;
        }
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
        let bf16_bits = (scale.to_bits() >> 16) as u16;
        let eff_scale = f32::from_bits((bf16_bits as u32) << 16);
        let mut qs = [0i8; 12];
        if eff_scale > 0.0 {
            let mut k = 0;
            while k < 12 {
                let r = coeffs[k] / eff_scale;
                let rounded = if r >= 0.0 {
                    (r + 0.5) as i32
                } else {
                    (r - 0.5) as i32
                };
                qs[k] = rounded.clamp(-8, 7) as i8;
                k += 1;
            }
        }
        Self::encode_quantized(qs, bf16_bits, service_id, caller_caps, hyp_fp16, domain_salt)
    }

    /// Verify BLAKE3-32 tag in constant time and decode the quantized fields.
    pub fn decode_verified(&self, domain_salt: &[u8]) -> Option<DecodedTelepathy> {
        let mut header12 = [0u8; 12];
        header12.copy_from_slice(&self.0[..12]);
        let want = tag32_header12(&header12, domain_salt)?;
        let got = [self.0[12], self.0[13], self.0[14], self.0[15]];
        if !ct_eq_4(&want, &got) {
            return None;
        }
        let mut coords_i4 = [0i8; 12];
        let mut i = 0;
        while i < 12 {
            let b = self.0[i / 2];
            let nib = if i % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
            coords_i4[i] = (nib as i8) - 8;
            i += 1;
        }
        Some(DecodedTelepathy {
            coords_i4,
            bf16_scale_bits: u16::from_le_bytes([self.0[6], self.0[7]]),
            service_id: self.0[8],
            caller_caps: self.0[9],
            hyp_fp16: u16::from_le_bytes([self.0[10], self.0[11]]),
        })
    }

    #[inline]
    pub fn to_words(self) -> [u64; 2] {
        let lo = u64::from_le_bytes([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
        ]);
        let hi = u64::from_le_bytes([
            self.0[8], self.0[9], self.0[10], self.0[11], self.0[12], self.0[13], self.0[14],
            self.0[15],
        ]);
        [lo, hi]
    }

    #[inline]
    pub fn from_words(w: [u64; 2]) -> Self {
        let lo = w[0].to_le_bytes();
        let hi = w[1].to_le_bytes();
        Self([
            lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3],
            hi[4], hi[5], hi[6], hi[7],
        ])
    }
}

/// Verified unpacked payload of a [`TelepathyPacket`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedTelepathy {
    pub coords_i4: [i8; 12],
    pub bf16_scale_bits: u16,
    pub service_id: u8,
    pub caller_caps: u8,
    pub hyp_fp16: u16,
}

impl DecodedTelepathy {
    /// Reconstruct approximate `f32` 12D spectral coordinates, rejecting non-finite
    /// `bf16_scale_bits` (`Inf`/`NaN`).
    #[inline]
    pub fn try_dequantize_f32(&self) -> Option<[f32; 12]> {
        let scale = f32::from_bits((self.bf16_scale_bits as u32) << 16);
        if !scale.is_finite() {
            return None;
        }
        let mut out = [0.0f32; 12];
        let mut i = 0;
        while i < 12 {
            out[i] = (self.coords_i4[i] as f32) * scale;
            i += 1;
        }
        Some(out)
    }

    /// Reconstruct approximate `f32` 12D spectral coordinates without rejecting non-finite
    /// `bf16_scale_bits` (`Inf`/`NaN`).
    #[inline]
    pub fn dequantize_f32(&self) -> [f32; 12] {
        let scale = f32::from_bits((self.bf16_scale_bits as u32) << 16);
        let mut out = [0.0f32; 12];
        let mut i = 0;
        while i < 12 {
            out[i] = (self.coords_i4[i] as f32) * scale;
            i += 1;
        }
        out
    }
}

/// Strictly 64-byte cache-line-aligned cross-modal JEPA prediction-error event (`JEPA-Bus`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurpriseEvent {
    pub epoch: u64,
    pub domain: u16,
    pub tile_or_id: u16,
    /// `||P(z_{t-1}, du) - z_t||_2` in Q16.16 fixed point (zero floats needed in ring 0).
    pub surprise_q16: u32,
    pub energy_budget: u32,
    pub confidence_q16: u16,
    pub verifier_flags: u16,
    pub hyp_fp16: u16,
    pub pad: u16,
    pub reserved: [u8; 4],
    pub latent_hash: [u8; 8],
    pub telepathy: [u8; 16],
    pub tail_reserved: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<SurpriseEvent>() == 64);
const _: () = assert!(core::mem::align_of::<SurpriseEvent>() == 64);

impl SurpriseEvent {
    #[inline]
    pub fn to_words(&self) -> [u64; 8] {
        let w0 = self.epoch;
        let w1 = (self.domain as u64)
            | ((self.tile_or_id as u64) << 16)
            | ((self.surprise_q16 as u64) << 32);
        let w2 = (self.energy_budget as u64)
            | ((self.confidence_q16 as u64) << 32)
            | ((self.verifier_flags as u64) << 48);
        let w3 = (self.hyp_fp16 as u64)
            | ((self.pad as u64) << 16)
            | ((u32::from_le_bytes(self.reserved) as u64) << 32);
        let w4 = u64::from_le_bytes(self.latent_hash);
        let [t0, t1] = TelepathyPacket(self.telepathy).to_words();
        let w7 = u64::from_le_bytes(self.tail_reserved);
        [w0, w1, w2, w3, w4, t0, t1, w7]
    }

    #[inline]
    pub fn from_words(w: [u64; 8]) -> Self {
        let pkt = TelepathyPacket::from_words([w[5], w[6]]);
        Self {
            epoch: w[0],
            domain: w[1] as u16,
            tile_or_id: (w[1] >> 16) as u16,
            surprise_q16: (w[1] >> 32) as u32,
            energy_budget: w[2] as u32,
            confidence_q16: (w[2] >> 32) as u16,
            verifier_flags: (w[2] >> 48) as u16,
            hyp_fp16: w[3] as u16,
            pad: (w[3] >> 16) as u16,
            reserved: ((w[3] >> 32) as u32).to_le_bytes(),
            latent_hash: w[4].to_le_bytes(),
            telepathy: pkt.0,
            tail_reserved: w[7].to_le_bytes(),
        }
    }

    /// True if any deterministic blind-spot verifier bit is mandatory before committing.
    #[inline]
    pub const fn requires_verifier(&self) -> bool {
        self.verifier_flags != VERIFY_NONE
    }
}

/// Power/DVFS phase hint published by `servers/soma`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DvfsPhase {
    Idle = 0,
    Decode = 1,
    Prefill = 2,
    Burst = 3,
}

impl DvfsPhase {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Idle),
            1 => Some(Self::Decode),
            2 => Some(Self::Prefill),
            3 => Some(Self::Burst),
            _ => None,
        }
    }
}

/// Task burst class hint for the scheduler (`0` = unknown / fallback).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BurstClass {
    Unknown = 0,
    Interactive = 1,
    SteadyStream = 2,
    BatchCompute = 3,
    RealTimeMedia = 4,
}

impl BurstClass {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::Interactive),
            2 => Some(Self::SteadyStream),
            3 => Some(Self::BatchCompute),
            4 => Some(Self::RealTimeMedia),
            _ => None,
        }
    }
}

/// Exact 64-byte cache-line-aligned advisory policy slot (`#[repr(C, align(64))]`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvisoryPolicySlot {
    pub epoch: u64,
    pub prefetch_lba: u64,
    pub core_hint: u16,
    pub max_staleness: u16,
    pub prefetch_pages: u16,
    pub ray_spp_budget: u16,
    pub burst_class: u8,
    pub dvfs_phase: u8,
    pub confidence_q16: u16,
    pub flags: u32,
    pub checksum: u32,
    pub reserved: [u8; 28],
}

const _: () = assert!(core::mem::size_of::<AdvisoryPolicySlot>() == 64);
const _: () = assert!(core::mem::align_of::<AdvisoryPolicySlot>() == 64);

/// Validated, bounds-checked policy decision returned to Ring 0 or a service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyDecision {
    pub core_hint: u16,
    pub burst_class: BurstClass,
    pub dvfs_phase: DvfsPhase,
    pub prefetch_lba: u64,
    pub prefetch_pages: u16,
    pub ray_spp_budget: u16,
    pub confidence_q16: u16,
    pub flags: u32,
}

/// Reason an advisory slot was rejected in favor of the deterministic baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    Disabled,
    ChecksumMismatch,
    StaleEpoch,
    FutureEpoch,
    InvalidCore,
    InvalidEnum,
    LowConfidence,
    PrefetchOutOfBounds,
    InvalidSppBudget,
}

impl AdvisoryPolicySlot {
    #[inline]
    pub const fn compute_checksum(&self) -> u32 {
        let mut h = 0x9E37_79B9u32;
        h ^= self.epoch as u32;
        h = h.rotate_left(7) ^ (self.epoch >> 32) as u32;
        h ^= self.prefetch_lba as u32;
        h = h.rotate_left(11) ^ (self.prefetch_lba >> 32) as u32;
        h ^= ((self.core_hint as u32) << 16) | (self.max_staleness as u32);
        h = h.rotate_left(5) ^ (((self.prefetch_pages as u32) << 16) | (self.ray_spp_budget as u32));
        h ^= ((self.burst_class as u32) << 24)
            | ((self.dvfs_phase as u32) << 16)
            | (self.confidence_q16 as u32);
        h = h.rotate_left(13) ^ self.flags;
        h ^ 0x5A5A_A5A5
    }

    #[inline]
    pub fn seal(mut self) -> Self {
        self.reserved = [0u8; 28];
        self.checksum = self.compute_checksum();
        self
    }

    #[inline]
    pub fn to_words(&self) -> [u64; 8] {
        let mut w = [0u64; 8];
        w[0] = self.epoch;
        w[1] = self.prefetch_lba;
        w[2] = (self.core_hint as u64)
            | ((self.max_staleness as u64) << 16)
            | ((self.prefetch_pages as u64) << 32)
            | ((self.ray_spp_budget as u64) << 48);
        w[3] = (self.burst_class as u64)
            | ((self.dvfs_phase as u64) << 8)
            | ((self.confidence_q16 as u64) << 16)
            | ((self.flags as u64) << 32);
        w[4] = self.checksum as u64;
        w
    }

    #[inline]
    pub fn from_words(w: [u64; 8]) -> Self {
        Self {
            epoch: w[0],
            prefetch_lba: w[1],
            core_hint: w[2] as u16,
            max_staleness: (w[2] >> 16) as u16,
            prefetch_pages: (w[2] >> 32) as u16,
            ray_spp_budget: (w[2] >> 48) as u16,
            burst_class: w[3] as u8,
            dvfs_phase: (w[3] >> 8) as u8,
            confidence_q16: (w[3] >> 16) as u16,
            flags: (w[3] >> 32) as u32,
            checksum: w[4] as u32,
            reserved: [0u8; 28],
        }
    }

    #[inline]
    pub fn validate_or_fallback(
        &self,
        current_epoch: u64,
        max_cores: u16,
        min_confidence_q16: u16,
        max_prefetch_pages: u16,
        max_spp: u16,
    ) -> Result<PolicyDecision, FallbackReason> {
        if self.checksum != self.compute_checksum() {
            return Err(FallbackReason::ChecksumMismatch);
        }
        if self.max_staleness == 0 {
            return Err(FallbackReason::Disabled);
        }
        if self.epoch > current_epoch {
            return Err(FallbackReason::FutureEpoch);
        }
        if current_epoch - self.epoch > self.max_staleness as u64 {
            return Err(FallbackReason::StaleEpoch);
        }
        if max_cores == 0 || self.core_hint >= max_cores {
            return Err(FallbackReason::InvalidCore);
        }
        let burst_class = BurstClass::from_u8(self.burst_class).ok_or(FallbackReason::InvalidEnum)?;
        let dvfs_phase = DvfsPhase::from_u8(self.dvfs_phase).ok_or(FallbackReason::InvalidEnum)?;
        if self.confidence_q16 < min_confidence_q16 {
            return Err(FallbackReason::LowConfidence);
        }
        if self.prefetch_pages > max_prefetch_pages {
            return Err(FallbackReason::PrefetchOutOfBounds);
        }
        if self.ray_spp_budget > max_spp {
            return Err(FallbackReason::InvalidSppBudget);
        }
        Ok(PolicyDecision {
            core_hint: self.core_hint,
            burst_class,
            dvfs_phase,
            prefetch_lba: self.prefetch_lba,
            prefetch_pages: self.prefetch_pages,
            ray_spp_budget: self.ray_spp_budget,
            confidence_q16: self.confidence_q16,
            flags: self.flags,
        })
    }
}

/// Compact request descriptor checked by [`CsrRegluGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateFrame {
    pub magic_ok: bool,
    pub version_ok: bool,
    pub service_id: u8,
    pub caller_caps: u8,
    pub required_caps: u8,
    pub payload_len: u32,
    pub max_payload_len: u32,
    pub anchor_mismatch: bool,
}

/// Decision returned by [`CsrRegluGate::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateVerdict {
    pub accepted: bool,
    pub fault_bits: u8,
    pub route_port: u8,
}

pub const FAULT_MAGIC: u8 = 1 << 0;
pub const FAULT_VERSION: u8 = 1 << 1;
pub const FAULT_CAPS: u8 = 1 << 2;
pub const FAULT_PAYLOAD: u8 = 1 << 3;
pub const FAULT_ANCHOR: u8 = 1 << 4;
pub const FAULT_SERVICE: u8 = 1 << 5;

/// Fixed-size zero-alloc Sparse CSR gate table mapping 256 `service_id`s to route ports.
#[derive(Clone, Copy, Debug)]
pub struct CsrRegluGate {
    routes: [u8; 256],
    deny_mask: u8,
}

impl CsrRegluGate {
    pub const fn new_closed(deny_mask: u8) -> Self {
        Self {
            routes: [0xFF; 256],
            deny_mask,
        }
    }

    #[inline]
    pub fn set_route(&mut self, service_id: u8, route_port: u8) {
        self.routes[service_id as usize] = route_port;
    }

    #[inline]
    pub fn evaluate(&self, f: &GateFrame) -> GateVerdict {
        let mut faults = 0u8;
        if !f.magic_ok {
            faults |= FAULT_MAGIC;
        }
        if !f.version_ok {
            faults |= FAULT_VERSION;
        }
        let effective_caps = f.caller_caps & !self.deny_mask;
        if (effective_caps & f.required_caps) != f.required_caps {
            faults |= FAULT_CAPS;
        }
        if f.payload_len > f.max_payload_len {
            faults |= FAULT_PAYLOAD;
        }
        if f.anchor_mismatch {
            faults |= FAULT_ANCHOR;
        }
        let route_port = self.routes[f.service_id as usize];
        if route_port == 0xFF {
            faults |= FAULT_SERVICE;
        }
        GateVerdict {
            accepted: faults == 0,
            fault_bits: faults,
            route_port: if faults == 0 { route_port } else { 0xFF },
        }
    }
}

#[repr(align(64))]
struct CacheAlignedUsize(AtomicUsize);

impl CacheAlignedUsize {
    const fn new(v: usize) -> Self {
        Self(AtomicUsize::new(v))
    }
}

/// Lock-free wait-free SPSC ring for 16-byte [`TelepathyPacket`]s (`N` power of 2 >= 2).
pub struct TelepathyRing<const N: usize> {
    slots: [[AtomicU64; 2]; N],
    head: CacheAlignedUsize,
    tail: CacheAlignedUsize,
}

impl<const N: usize> TelepathyRing<N> {
    const _ASSERT_POW2: () = assert!(N >= 2 && N.is_power_of_two());

    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY_SLOT: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

    pub const fn new() -> Self {
        let () = Self::_ASSERT_POW2;
        Self {
            slots: [Self::EMPTY_SLOT; N],
            head: CacheAlignedUsize::new(0),
            tail: CacheAlignedUsize::new(0),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        let h = self.head.0.load(Ordering::Acquire);
        let t = self.tail.0.load(Ordering::Acquire);
        h.wrapping_sub(t)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub fn try_push(&self, pkt: TelepathyPacket) -> bool {
        let h = self.head.0.load(Ordering::Relaxed);
        let t = self.tail.0.load(Ordering::Acquire);
        if h.wrapping_sub(t) >= N {
            return false;
        }
        let idx = h & (N - 1);
        let [w0, w1] = pkt.to_words();
        self.slots[idx][0].store(w0, Ordering::Relaxed);
        self.slots[idx][1].store(w1, Ordering::Relaxed);
        self.head.0.store(h.wrapping_add(1), Ordering::Release);
        true
    }

    #[inline]
    pub fn try_pop(&self) -> Option<TelepathyPacket> {
        let t = self.tail.0.load(Ordering::Relaxed);
        let h = self.head.0.load(Ordering::Acquire);
        if t == h {
            return None;
        }
        let idx = t & (N - 1);
        let w0 = self.slots[idx][0].load(Ordering::Relaxed);
        let w1 = self.slots[idx][1].load(Ordering::Relaxed);
        self.tail.0.store(t.wrapping_add(1), Ordering::Release);
        Some(TelepathyPacket::from_words([w0, w1]))
    }
}

impl<const N: usize> Default for TelepathyRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Lock-free wait-free SPSC ring for 64-byte [`SurpriseEvent`]s (`N` power of 2 >= 2).
pub struct SurpriseRing<const N: usize> {
    slots: [[AtomicU64; 8]; N],
    head: CacheAlignedUsize,
    tail: CacheAlignedUsize,
}

impl<const N: usize> SurpriseRing<N> {
    const _ASSERT_POW2: () = assert!(N >= 2 && N.is_power_of_two());

    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY_SLOT: [AtomicU64; 8] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];

    pub const fn new() -> Self {
        let () = Self::_ASSERT_POW2;
        Self {
            slots: [Self::EMPTY_SLOT; N],
            head: CacheAlignedUsize::new(0),
            tail: CacheAlignedUsize::new(0),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        let h = self.head.0.load(Ordering::Acquire);
        let t = self.tail.0.load(Ordering::Acquire);
        h.wrapping_sub(t)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub fn try_push(&self, ev: &SurpriseEvent) -> bool {
        let h = self.head.0.load(Ordering::Relaxed);
        let t = self.tail.0.load(Ordering::Acquire);
        if h.wrapping_sub(t) >= N {
            return false;
        }
        let idx = h & (N - 1);
        let words = ev.to_words();
        let mut i = 0;
        while i < 8 {
            self.slots[idx][i].store(words[i], Ordering::Relaxed);
            i += 1;
        }
        self.head.0.store(h.wrapping_add(1), Ordering::Release);
        true
    }

    #[inline]
    pub fn try_pop(&self) -> Option<SurpriseEvent> {
        let t = self.tail.0.load(Ordering::Relaxed);
        let h = self.head.0.load(Ordering::Acquire);
        if t == h {
            return None;
        }
        let idx = t & (N - 1);
        let mut words = [0u64; 8];
        let mut i = 0;
        while i < 8 {
            words[i] = self.slots[idx][i].load(Ordering::Relaxed);
            i += 1;
        }
        self.tail.0.store(t.wrapping_add(1), Ordering::Release);
        Some(SurpriseEvent::from_words(words))
    }
}

impl<const N: usize> Default for SurpriseRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Seqlock-protected lock-free [`AdvisoryPolicySlot`] (1 writer, N non-blocking readers).
pub struct AtomicPolicySlot {
    seq: AtomicU64,
    words: [AtomicU64; 8],
}

impl AtomicPolicySlot {
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    #[inline]
    pub fn publish(&self, slot: &AdvisoryPolicySlot) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        core::sync::atomic::fence(Ordering::Release);
        let w = slot.to_words();
        let mut i = 0;
        while i < 8 {
            self.words[i].store(w[i], Ordering::Relaxed);
            i += 1;
        }
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    pub fn try_load(&self) -> Option<AdvisoryPolicySlot> {
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 & 1 != 0 || s1 == 0 {
            return None;
        }
        let mut w = [0u64; 8];
        let mut i = 0;
        while i < 8 {
            w[i] = self.words[i].load(Ordering::Relaxed);
            i += 1;
        }
        core::sync::atomic::fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Acquire);
        if s1 != s2 {
            return None;
        }
        Some(AdvisoryPolicySlot::from_words(w))
    }
}

impl Default for AtomicPolicySlot {
    fn default() -> Self {
        Self::new()
    }
}
