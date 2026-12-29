// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Self-contained ABI & scheduler constant mirror for standalone `ray-jepa-bench`.
//!
//! Mirrors `crates/sex-soma-abi` and `crates/sex-ray-jepa` verbatim so `tools/ray-jepa-bench`
//! compiles as a zero-dependency standalone `[workspace]` tool without conflicting with PR #2005.
//! Compile-time assertions enforce exact wire sizes and cache-line alignment.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

/// Cross-modal JEPA domain identifier matching `sex-soma-abi::JepaDomain`.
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

/// Verifier gate bitmasks matching `sex-soma-abi::VERIFY_*`.
pub const VERIFY_NONE: u16 = 0;
pub const VERIFY_COMPILER_OR_KANI: u16 = 1 << 0;
pub const VERIFY_AUDIO_ECHOGRAM: u16 = 1 << 1;
pub const VERIFY_AUDIO_PHASE_PLV: u16 = 1 << 2;
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 3;
pub const VERIFY_SCHED_DEADLINE: u16 = 1 << 4;
pub const VERIFY_PKU_BOUNDS: u16 = 1 << 5;

/// Strictly 16-byte (`128-bit`) cross-mind packet matching `sex-soma-abi::TelepathyPacket`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TelepathyPacket(pub [u8; 16]);

/// Strictly 64-byte cache-line-aligned event matching `sex-soma-abi::SurpriseEvent`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurpriseEvent {
    pub epoch: u64,
    pub domain: u16,
    pub tile_or_id: u16,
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

const _: () = assert!(size_of::<TelepathyPacket>() == 16);
const _: () = assert!(size_of::<SurpriseEvent>() == 64);
const _: () = assert!(align_of::<SurpriseEvent>() == 64);
const _: () = assert!(size_of::<JepaDomain>() == 2);

/// Companion blind-spot diagnostic flags matching `sex-ray-jepa::BLIND_SPOT_*`.
pub const BLIND_SPOT_FIREFLY: u32 = 1 << 0;
pub const BLIND_SPOT_CLAMPED: u32 = 1 << 1;
pub const BLIND_SPOT_DISOCCLUSION: u32 = 1 << 2;
pub const BLIND_SPOT_ENERGY_DRIFT: u32 = 1 << 3;
pub const BLIND_SPOT_LIGHT_PULSE_SURGE: u32 = 1 << 4;
pub const BLIND_SPOT_LIGHT_PULSE: u32 = BLIND_SPOT_LIGHT_PULSE_SURGE;
pub const BLIND_SPOT_LIGHT_PULSE_DECAY: u32 = 1 << 5;

/// Budget multipliers matching `sex-ray-jepa`.
pub const SURGE_BUDGET_MULT: f32 = 1.875;
pub const DECAY_BUDGET_MULT: f32 = 1.45;
pub const MAX_SUPPORTED_SPP: u32 = u16::MAX as u32;

/// Classification of sudden scene lighting changes matching `sex-ray-jepa::LightPulseKind`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LightPulseKind {
    #[default]
    None = 0,
    Surge = 1,
    Decay = 2,
}

impl LightPulseKind {
    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub const fn blind_spot_flag(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Surge => BLIND_SPOT_LIGHT_PULSE_SURGE,
            Self::Decay => BLIND_SPOT_LIGHT_PULSE_DECAY,
        }
    }

    #[inline]
    pub const fn budget_multiplier(self) -> f32 {
        match self {
            Self::None => 1.0,
            Self::Surge => SURGE_BUDGET_MULT,
            Self::Decay => DECAY_BUDGET_MULT,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Surge => "surge",
            Self::Decay => "decay",
        }
    }
}

#[inline]
pub const fn clamp_max_spp(max_spp: u32) -> u32 {
    if max_spp < 1 {
        1
    } else if max_spp > MAX_SUPPORTED_SPP {
        MAX_SUPPORTED_SPP
    } else {
        max_spp
    }
}

/// Compute the effective pulse-adjusted average SPP target clamped to `[1.0, clamp_max_spp(max_spp)]`.
#[inline]
pub fn effective_avg_spp(base_avg_spp: f32, max_spp: u32, pulse: LightPulseKind) -> f32 {
    let hi = clamp_max_spp(max_spp) as f32;
    let base = if base_avg_spp.is_finite() {
        base_avg_spp.clamp(1.0, hi)
    } else {
        1.0
    };
    (base * pulse.budget_multiplier()).clamp(1.0, hi)
}
