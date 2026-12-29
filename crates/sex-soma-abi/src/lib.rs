// SPDX-License-Identifier: Apache-2.0 OR MIT
//! `sex-soma-abi`: Minimal, zero-dependency, `#![no_std]`, `#![forbid(unsafe_code)]` ABI shared
//! across SexOS, `servers/soma`, `crates/sex-kernel-rules` (layout-mirrored), `pms`, `genny`,
//! `rays-house`, and (data-only, zero code/weights coupling) `ursula`.

#![no_std]
#![forbid(unsafe_code)]

pub mod blake3_block;
pub mod csr_gate;
pub mod policy;
pub mod ring;
pub mod shadow_gate;

pub use blake3_block::{blake3_single_block, ct_eq_4, tag32_header12};
pub use csr_gate::{
    CsrRegluGate, GateFrame, GateVerdict, FAULT_ANCHOR, FAULT_CAPS, FAULT_MAGIC, FAULT_PAYLOAD,
    FAULT_SERVICE, FAULT_VERSION,
};
pub use policy::{AdvisoryPolicySlot, BurstClass, DvfsPhase, FallbackReason, PolicyDecision};
pub use ring::{
    AtomicPolicySlot, DekkerDoorbell, PushNotify, SleepDecision, SurpriseRing, TelepathyRing,
};
pub use shadow_gate::{
    AdvisoryMode, AdvisorySwitch, O2ShadowGate, O3ShadowGate, O4ShadowGate, PromoteBlock,
    ShadowGateConfig, ShadowRegretTracker, ADVISORY_SWITCH,
};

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
///
/// Generalizes the PMS Hybrid-Loss Law OS-wide: a JEPA never commits alone when any required
/// verifier bit is set.
pub const VERIFY_NONE: u16 = 0;
pub const VERIFY_COMPILER_OR_KANI: u16 = 1 << 0;
pub const VERIFY_AUDIO_ECHOGRAM: u16 = 1 << 1;
pub const VERIFY_AUDIO_PHASE_PLV: u16 = 1 << 2;
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 3;
pub const VERIFY_SCHED_DEADLINE: u16 = 1 << 4;
pub const VERIFY_PKU_BOUNDS: u16 = 1 << 5;

/// Strictly 16-byte (`128-bit`) zero-English cross-mind skill + capability packet.
///
/// Wire layout:
/// - `0..6`   : 12 signed INT4 Spectral `.craft` coords (offset-8 encoded `0..=15`)
/// - `6..8`   : BF16 scale factor (little-endian)
/// - `8`      : `service_id` (`0..=255`)
/// - `9`      : `caller_caps` (8-bit capability mask)
/// - `10..12` : 16-bit hyperbolic Poincaré sign fingerprint
/// - `12..16` : truncated BLAKE3-32 authentication tag over `0..12 || domain_salt`
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TelepathyPacket(pub [u8; 16]);

const _: () = assert!(core::mem::size_of::<TelepathyPacket>() == 16);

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
    /// `bf16_scale_bits` (`Inf`/`NaN`). Callers handling untrusted packets should prefer
    /// [`Self::try_dequantize_f32`].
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
