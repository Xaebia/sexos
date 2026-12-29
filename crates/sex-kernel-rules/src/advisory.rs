// SPDX-License-Identifier: GPL-3.0-only
//! Minimal zero-AI Ring-0 advisory policy hook.
//!
//! Layout-mirrored against `sex_soma_abi::AdvisoryPolicySlot` without adding any Cargo
//! dependency so `sex-kernel-rules` stays pure `#![no_std]`, zero-alloc, zero-float,
//! zero-unsafe, and directly linkable from `kernel/`.
//!
//! Richer predictors and counterfactual regret trackers live in Ring 3
//! (`crates/sex-soma-abi` and `servers/soma`), outside `PRIVILEGED_CODE_BUDGET`.
#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::{AtomicU8, Ordering};

/// Exact byte size of [`AdvisorySlot`] / `sex_soma_abi::AdvisoryPolicySlot`.
pub const ADVISORY_SLOT_BYTES: usize = 64;
/// Maximum consecutive advisory overrides before forcing 1 baseline pick (`== URGENT_STREAK`).
pub const MAX_ADVISORY_STREAK: u32 = 16;
/// Default minimum Q0.16 confidence required by [`AdvisorySlot::validate_defaults`].
pub const DEFAULT_MIN_CONFIDENCE_Q16: u16 = 32_768;
/// Default maximum 4 KiB prefetch page count accepted by [`AdvisorySlot::validate_defaults`].
pub const DEFAULT_MAX_PREFETCH_PAGES: u16 = 64;
/// Default maximum ray-tracing SPP budget accepted by [`AdvisorySlot::validate_defaults`].
pub const DEFAULT_MAX_SPP: u16 = 16;
/// Consecutive regressions (`soma_ns > stock_ns`) that auto-kill `On` mode to `Off`.
pub const MAX_CONSECUTIVE_REGRESSIONS: u32 = 5;
/// Task burst class hint matching `sex_soma_abi::BurstClass` discriminants.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BurstClass {
    Unknown = 0,
    Interactive = 1,
    SteadyStream = 2,
    BatchCompute = 3,
    RealTimeMedia = 4,
}

/// Power/DVFS phase hint matching `sex_soma_abi::DvfsPhase` discriminants.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DvfsPhase {
    Idle = 0,
    Decode = 1,
    Prefill = 2,
    Burst = 3,
}

/// Upper valid discriminant matching `sex_soma_abi::BurstClass::RealTimeMedia`.
pub const MAX_BURST_CLASS: u8 = BurstClass::RealTimeMedia as u8;
/// Upper valid discriminant matching `sex_soma_abi::DvfsPhase::Burst`.
pub const MAX_DVFS_PHASE: u8 = DvfsPhase::Burst as u8;

/// Runtime tri-state kill-switch mode (`0`=Off, `1`=Shadow, `2`=On).
/// Unknown byte values always fail closed to [`AdvisoryMode::Off`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvisoryMode {
    Off = 0,
    Shadow = 1,
    On = 2,
}

impl AdvisoryMode {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Shadow,
            2 => Self::On,
            _ => Self::Off,
        }
    }
}

/// Lock-free `AtomicU8` (`Acquire`/`Release`) runtime kill-switch, default `Off`.
#[repr(transparent)]
pub struct AdvisorySwitch(AtomicU8);

const _: () = assert!(size_of::<AdvisorySwitch>() == 1);
const _: () = assert!(align_of::<AdvisorySwitch>() == 1);

impl AdvisorySwitch {
    #[inline]
    pub const fn new(mode: AdvisoryMode) -> Self {
        Self(AtomicU8::new(mode as u8))
    }

    #[inline]
    pub const fn off() -> Self {
        Self::new(AdvisoryMode::Off)
    }

    #[inline]
    pub fn mode(&self) -> AdvisoryMode {
        AdvisoryMode::from_u8(self.0.load(Ordering::Acquire))
    }

    #[inline]
    pub fn raw(&self) -> u8 {
        self.0.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_mode(&self, mode: AdvisoryMode) {
        self.0.store(mode as u8, Ordering::Release);
    }

    #[inline]
    pub fn store_raw(&self, raw: u8) {
        self.0.store(raw, Ordering::Release);
    }

    #[inline]
    pub fn kill(&self) {
        self.0.store(AdvisoryMode::Off as u8, Ordering::Release);
    }

    #[inline]
    pub fn transition(
        &self,
        expected: AdvisoryMode,
        next: AdvisoryMode,
    ) -> Result<AdvisoryMode, AdvisoryMode> {
        self.0
            .compare_exchange(expected as u8, next as u8, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| next)
            .map_err(AdvisoryMode::from_u8)
    }

    #[inline]
    pub fn is_on(&self) -> bool {
        self.mode() == AdvisoryMode::On
    }

    #[inline]
    pub fn should_evaluate(&self) -> bool {
        self.mode() != AdvisoryMode::Off
    }
}

impl Default for AdvisorySwitch {
    fn default() -> Self {
        Self::off()
    }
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
    StarvationGuard,
}

/// Exact 64-byte cache-line-aligned mirror of `sex_soma_abi::AdvisoryPolicySlot`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvisorySlot {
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

/// ABI-name alias matching `sex_soma_abi::AdvisoryPolicySlot`.
pub type AdvisoryPolicySlot = AdvisorySlot;

const _: () = assert!(size_of::<AdvisorySlot>() == ADVISORY_SLOT_BYTES);
const _: () = assert!(align_of::<AdvisorySlot>() == ADVISORY_SLOT_BYTES);
const _: () = assert!(offset_of!(AdvisorySlot, epoch) == 0);
const _: () = assert!(offset_of!(AdvisorySlot, prefetch_lba) == 8);
const _: () = assert!(offset_of!(AdvisorySlot, core_hint) == 16);
const _: () = assert!(offset_of!(AdvisorySlot, max_staleness) == 18);
const _: () = assert!(offset_of!(AdvisorySlot, prefetch_pages) == 20);
const _: () = assert!(offset_of!(AdvisorySlot, ray_spp_budget) == 22);
const _: () = assert!(offset_of!(AdvisorySlot, burst_class) == 24);
const _: () = assert!(offset_of!(AdvisorySlot, dvfs_phase) == 25);
const _: () = assert!(offset_of!(AdvisorySlot, confidence_q16) == 26);
const _: () = assert!(offset_of!(AdvisorySlot, flags) == 28);
const _: () = assert!(offset_of!(AdvisorySlot, checksum) == 32);
const _: () = assert!(offset_of!(AdvisorySlot, reserved) == 36);

impl AdvisorySlot {
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            epoch: 0,
            prefetch_lba: 0,
            core_hint: 0,
            max_staleness: 0,
            prefetch_pages: 0,
            ray_spp_budget: 0,
            burst_class: 0,
            dvfs_phase: 0,
            confidence_q16: 0,
            flags: 0,
            checksum: 0,
            reserved: [0u8; 28],
        }
    }

    /// Bit-exact O(1) integrity checksum matching `sex_soma_abi::AdvisoryPolicySlot`.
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
    pub const fn seal(mut self) -> Self {
        self.reserved = [0u8; 28];
        self.checksum = self.compute_checksum();
        self
    }

    /// O(1) integer-only integrity, epoch, enum, and bounds validator returning `core_hint`.
    #[inline]
    pub const fn validate_slot(
        &self,
        current_epoch: u64,
        max_cores: u16,
        min_confidence_q16: u16,
        max_prefetch_pages: u16,
        max_spp: u16,
    ) -> Result<u16, FallbackReason> {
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
        if self.burst_class > MAX_BURST_CLASS || self.dvfs_phase > MAX_DVFS_PHASE {
            return Err(FallbackReason::InvalidEnum);
        }
        if self.confidence_q16 < min_confidence_q16 {
            return Err(FallbackReason::LowConfidence);
        }
        if self.prefetch_pages > max_prefetch_pages {
            return Err(FallbackReason::PrefetchOutOfBounds);
        }
        if self.ray_spp_budget > max_spp {
            return Err(FallbackReason::InvalidSppBudget);
        }
        Ok(self.core_hint)
    }

    /// Convenience wrapper using default Ring-0 safety bounds.
    #[inline]
    pub const fn validate_defaults(
        &self,
        current_epoch: u64,
        max_cores: u16,
    ) -> Result<u16, FallbackReason> {
        self.validate_slot(
            current_epoch,
            max_cores,
            DEFAULT_MIN_CONFIDENCE_Q16,
            DEFAULT_MAX_PREFETCH_PAGES,
            DEFAULT_MAX_SPP,
        )
    }
}

/// Compact per-core advisory tracking state with bounded [`MAX_ADVISORY_STREAK`] fairness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreAdvisoryState {
    pub last_tick: u64,
    pub last_task_id: u64,
    pub accepted: u64,
    pub fallbacks: u64,
    pub streak: u32,
    pub has_last: bool,
    pub last_fallback: Option<FallbackReason>,
}

impl CoreAdvisoryState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            last_tick: 0,
            last_task_id: 0,
            accepted: 0,
            fallbacks: 0,
            streak: 0,
            has_last: false,
            last_fallback: None,
        }
    }

    /// Record a per-core dispatch tick and return the elapsed burst ticks when available.
    #[inline]
    pub fn record_tick(&mut self, now_tick: u64, task_id: u64) -> Option<u64> {
        let burst = self.has_last.then(|| now_tick.wrapping_sub(self.last_tick));
        self.last_tick = now_tick;
        self.last_task_id = task_id;
        self.has_last = true;
        burst
    }

    /// Validate `slot` against default bounds while enforcing [`MAX_ADVISORY_STREAK`].
    #[inline]
    pub fn evaluate_slot(
        &mut self,
        slot: &AdvisorySlot,
        current_epoch: u64,
        max_cores: u16,
    ) -> Result<u16, FallbackReason> {
        let err = match slot.validate_defaults(current_epoch, max_cores) {
            Ok(core) if self.streak < MAX_ADVISORY_STREAK => {
                self.streak += 1;
                self.accepted = self.accepted.saturating_add(1);
                return Ok(core);
            }
            Ok(_) => FallbackReason::StarvationGuard,
            Err(r) => r,
        };
        self.streak = 0;
        self.fallbacks = self.fallbacks.saturating_add(1);
        self.last_fallback = Some(err);
        Err(err)
    }
}
