// SPDX-License-Identifier: Apache-2.0 OR MIT
//! ABI re-exports and standalone ray-jepa scheduler constants for `ray-jepa-bench`.
//!
//! Re-exports the canonical `#![no_std]` `sex-soma-abi` wire types (`JepaDomain`,
//! `TelepathyPacket`, `SurpriseEvent`, `VERIFY_*`, etc.) directly with zero duplication,
//! and retains `sex-ray-jepa` companion constants until that crate lands.

#![forbid(unsafe_code)]

pub use sex_soma_abi::*;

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
