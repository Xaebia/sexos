// SPDX-License-Identifier: GPL-3.0-only
//! Zero-AI Ring-0 advisory policy hook and circuit-breaker shadow burst predictor.
//!
//! Layout-mirrored against `sex_soma_abi::AdvisoryPolicySlot` without adding any Cargo
//! dependency so `sex-kernel-rules` remains pure `#![no_std]`, zero-allocation, zero-float,
//! zero-unsafe, and directly linkable from `kernel/`.
//!
//! Ring 0 never trusts advisory output unconditionally:
//! 1. Every slot passes O(1) integrity, epoch, bounds, enum, and confidence validation.
//! 2. [`MAX_ADVISORY_STREAK`] (matching `URGENT_STREAK = 16` in `kernel/src/scheduler.rs`)
//!    guarantees bounded fairness so advisory overrides can never starve the baseline.
//! 3. [`ShadowBurstPredictor`] tracks integer-only Q8 EWMA burst/stride statistics in `< 4 KiB`
//!    and trips an automatic circuit breaker when rolling misprediction exceeds threshold.
#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::{AtomicU8, Ordering};

/// Exact byte size of [`AdvisorySlot`] / `sex_soma_abi::AdvisoryPolicySlot`.
pub const ADVISORY_SLOT_BYTES: usize = 64;

/// Exact byte size of `sex_soma_abi::TelepathyPacket`.
pub const TELEPATHY_PACKET_BYTES: usize = 16;

/// Exact byte size of `sex_soma_abi::SurpriseEvent`.
pub const SURPRISE_EVENT_BYTES: usize = 64;

/// Domain identifier mirror matching `sex_soma_abi::JepaDomain` verbatim.
///
/// NOTE: `VoiceUrsula (4)` is strictly isolated from `AudioPms (3)` — data-only boundary.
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

/// Deterministic blind-spot verifier bitmask mirrors matching `sex_soma_abi` verbatim.
pub const VERIFY_NONE: u16 = 0;
pub const VERIFY_COMPILER_OR_KANI: u16 = 1 << 0;
pub const VERIFY_AUDIO_ECHOGRAM: u16 = 1 << 1;
pub const VERIFY_AUDIO_PHASE_PLV: u16 = 1 << 2;
pub const VERIFY_RAY_ENERGY_CONSERVED: u16 = 1 << 3;
pub const VERIFY_SCHED_DEADLINE: u16 = 1 << 4;
pub const VERIFY_PKU_BOUNDS: u16 = 1 << 5;

/// Zero-cost 16-byte layout mirror of `sex_soma_abi::TelepathyPacket` for 3-way ABI parity.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TelepathyPacket(pub [u8; TELEPATHY_PACKET_BYTES]);

/// Zero-cost 64-byte layout mirror of `sex_soma_abi::SurpriseEvent` for 3-way ABI parity.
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
    pub telepathy: [u8; TELEPATHY_PACKET_BYTES],
    pub tail_reserved: [u8; 8],
}

const _: () = assert!(size_of::<TelepathyPacket>() == 16);
const _: () = assert!(size_of::<TelepathyPacket>() == TELEPATHY_PACKET_BYTES);
const _: () = assert!(size_of::<SurpriseEvent>() == 64);
const _: () = assert!(size_of::<SurpriseEvent>() == SURPRISE_EVENT_BYTES);
const _: () = assert!(align_of::<SurpriseEvent>() == 64);
const _: () = assert!(offset_of!(SurpriseEvent, epoch) == 0);
const _: () = assert!(offset_of!(SurpriseEvent, domain) == 8);
const _: () = assert!(offset_of!(SurpriseEvent, tile_or_id) == 10);
const _: () = assert!(offset_of!(SurpriseEvent, surprise_q16) == 12);
const _: () = assert!(offset_of!(SurpriseEvent, energy_budget) == 16);
const _: () = assert!(offset_of!(SurpriseEvent, confidence_q16) == 20);
const _: () = assert!(offset_of!(SurpriseEvent, verifier_flags) == 22);
const _: () = assert!(offset_of!(SurpriseEvent, hyp_fp16) == 24);
const _: () = assert!(offset_of!(SurpriseEvent, pad) == 26);
const _: () = assert!(offset_of!(SurpriseEvent, reserved) == 28);
const _: () = assert!(offset_of!(SurpriseEvent, latent_hash) == 32);
const _: () = assert!(offset_of!(SurpriseEvent, telepathy) == 40);
const _: () = assert!(offset_of!(SurpriseEvent, tail_reserved) == 56);

/// Maximum consecutive accepted advisory overrides before forcing 1 deterministic baseline pick.
/// Matches `URGENT_STREAK = 16` in `kernel/src/scheduler.rs`.
pub const MAX_ADVISORY_STREAK: u32 = 16;

/// Default minimum Q0.16 confidence required by [`AdvisoryBounds::with_defaults`].
pub const DEFAULT_MIN_CONFIDENCE_Q16: u16 = 32_768;

/// Default maximum 4 KiB prefetch page count accepted by [`AdvisoryBounds::with_defaults`].
pub const DEFAULT_MAX_PREFETCH_PAGES: u16 = 64;

/// Default maximum ray-tracing SPP budget accepted by [`AdvisoryBounds::with_defaults`].
pub const DEFAULT_MAX_SPP: u16 = 16;

/// Number of hash-indexed buckets in [`ShadowBurstPredictor`] (power of two).
pub const PREDICTOR_BUCKETS: usize = 128;

/// Rolling error window length (bitmask width of `u32`).
pub const ERROR_WINDOW_LEN: u8 = 32;

/// Default rolling misprediction percentage that trips the circuit breaker (`> 40%`).
pub const DEFAULT_MAX_ERROR_PCT: u8 = 40;

/// Default post-cooldown shadow misprediction percentage required to recover (`<= 20%`).
pub const DEFAULT_RECOVERY_MAX_ERROR_PCT: u8 = 20;

/// Minimum post-cooldown shadow samples required before clearing a tripped breaker.
pub const RECOVERY_MIN_SAMPLES: u8 = 16;

/// Default cooldown duration in epochs after tripping.
pub const DEFAULT_COOLDOWN_EPOCHS: u64 = 64;

/// Maximum raw integer input that shifts left by 8 bits without overflowing `u32`.
const MAX_Q8_INPUT: u64 = (u32::MAX >> 8) as u64;

/// Power/DVFS phase hint matching `sex_soma_abi::DvfsPhase`.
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

/// Task burst class hint matching `sex_soma_abi::BurstClass` (`0` = unknown / fallback).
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

/// Exact 64-byte cache-line-aligned mirror of `sex_soma_abi::AdvisoryPolicySlot`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvisorySlot {
    /// Monotonic epoch when `servers/soma` produced this advice.
    pub epoch: u64,
    /// Hinting prefetch logical block address (0 = no prefetch).
    pub prefetch_lba: u64,
    /// Suggested core ID (validated `< max_cores`).
    pub core_hint: u16,
    /// Maximum epochs this advice stays valid (`0` = never valid / force fallback).
    pub max_staleness: u16,
    /// Number of 4 KiB pages to prefetch (capped by caller limit).
    pub prefetch_pages: u16,
    /// Recommended ray-tracing SPP budget (`0` = ignore / app default).
    pub ray_spp_budget: u16,
    /// Encoded [`BurstClass`].
    pub burst_class: u8,
    /// Encoded [`DvfsPhase`].
    pub dvfs_phase: u8,
    /// Confidence in Q0.16 (`0..=65535`).
    pub confidence_q16: u16,
    /// Caller capability / policy bitmask flags.
    pub flags: u32,
    /// O(1) structural integrity checksum (bit-exact parity with `sex_soma_abi`).
    pub checksum: u32,
    /// Reserved zero padding so `size_of::<AdvisorySlot>() == 64`.
    pub reserved: [u8; 28],
}

/// Alias matching `sex_soma_abi::AdvisoryPolicySlot` verbatim for 3-way ABI parity.
pub type AdvisoryPolicySlot = AdvisorySlot;

const _: () = assert!(DvfsPhase::Idle as u8 == 0);
const _: () = assert!(DvfsPhase::Decode as u8 == 1);
const _: () = assert!(DvfsPhase::Prefill as u8 == 2);
const _: () = assert!(DvfsPhase::Burst as u8 == 3);
const _: () = assert!(BurstClass::Unknown as u8 == 0);
const _: () = assert!(BurstClass::Interactive as u8 == 1);
const _: () = assert!(BurstClass::SteadyStream as u8 == 2);
const _: () = assert!(BurstClass::BatchCompute as u8 == 3);
const _: () = assert!(BurstClass::RealTimeMedia as u8 == 4);
const _: () = assert!(size_of::<AdvisoryPolicySlot>() == 64);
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

/// Validated, bounds-checked advisory decision returned to Ring 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvisoryDecision {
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
    /// Rejected after [`MAX_ADVISORY_STREAK`] consecutive accepted overrides.
    StarvationGuard,
    /// Rejected while [`ShadowBurstPredictor`] circuit breaker is tripped.
    CircuitTripped,
}

impl AdvisorySlot {
    /// Zeroed disabled slot (`max_staleness == 0`).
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

    /// Compute fast deterministic O(1) structural integrity checksum.
    /// Bit-exact mirror of `sex_soma_abi::AdvisoryPolicySlot::compute_checksum`.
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

    /// Zero reserved padding and populate `checksum`.
    #[inline]
    pub const fn seal(mut self) -> Self {
        self.reserved = [0u8; 28];
        self.checksum = self.compute_checksum();
        self
    }

    /// Pack into 8 little-endian `u64` words matching `sex_soma_abi::AdvisoryPolicySlot::to_words`.
    #[inline]
    pub const fn to_words(&self) -> [u64; 8] {
        [
            self.epoch,
            self.prefetch_lba,
            (self.core_hint as u64)
                | ((self.max_staleness as u64) << 16)
                | ((self.prefetch_pages as u64) << 32)
                | ((self.ray_spp_budget as u64) << 48),
            (self.burst_class as u64)
                | ((self.dvfs_phase as u64) << 8)
                | ((self.confidence_q16 as u64) << 16)
                | ((self.flags as u64) << 32),
            self.checksum as u64,
            0,
            0,
            0,
        ]
    }

    /// Unpack from 8 little-endian `u64` words matching `sex_soma_abi::AdvisoryPolicySlot::from_words`.
    #[inline]
    pub const fn from_words(w: [u64; 8]) -> Self {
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

    /// Validate all slot invariants in bounded O(1) integer operations.
    #[inline]
    pub const fn validate_or_fallback(
        &self,
        current_epoch: u64,
        max_cores: u16,
        min_confidence_q16: u16,
        max_prefetch_pages: u16,
        max_spp: u16,
    ) -> Result<AdvisoryDecision, FallbackReason> {
        if self.max_staleness == 0 {
            return Err(FallbackReason::Disabled);
        }
        if self.checksum != self.compute_checksum() {
            return Err(FallbackReason::ChecksumMismatch);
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
        let burst_class = match BurstClass::from_u8(self.burst_class) {
            Some(v) => v,
            None => return Err(FallbackReason::InvalidEnum),
        };
        let dvfs_phase = match DvfsPhase::from_u8(self.dvfs_phase) {
            Some(v) => v,
            None => return Err(FallbackReason::InvalidEnum),
        };
        if self.confidence_q16 < min_confidence_q16 {
            return Err(FallbackReason::LowConfidence);
        }
        if self.prefetch_pages > max_prefetch_pages {
            return Err(FallbackReason::PrefetchOutOfBounds);
        }
        if self.ray_spp_budget > max_spp {
            return Err(FallbackReason::InvalidSppBudget);
        }
        Ok(AdvisoryDecision {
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

/// Hard safety bounds enforced by [`AdvisoryConsumer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvisoryBounds {
    pub max_cores: u16,
    pub min_confidence_q16: u16,
    pub max_prefetch_pages: u16,
    pub max_spp: u16,
}

impl AdvisoryBounds {
    #[inline]
    pub const fn with_defaults(max_cores: u16) -> Self {
        Self {
            max_cores,
            min_confidence_q16: DEFAULT_MIN_CONFIDENCE_Q16,
            max_prefetch_pages: DEFAULT_MAX_PREFETCH_PAGES,
            max_spp: DEFAULT_MAX_SPP,
        }
    }
}

/// Pure stateless 0-cycle deterministic fallback helper for core selection.
///
/// Validates integrity, epoch freshness, enum validity, and `core_hint < max_cores`
/// without imposing policy confidence/prefetch/SPP thresholds. Returns
/// `(core_hint, true)` when valid, otherwise `(default_core, false)`.
#[inline]
pub const fn select_core(
    slot: &AdvisorySlot,
    current_epoch: u64,
    max_cores: u16,
    default_core: u16,
) -> (u16, bool) {
    match slot.validate_or_fallback(current_epoch, max_cores, 0, u16::MAX, u16::MAX) {
        Ok(decision) => (decision.core_hint, true),
        Err(_) => (default_core, false),
    }
}

/// Snapshot of [`AdvisoryConsumer`] counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsumerStats {
    pub streak: u32,
    pub accepted: u64,
    pub fallbacks: u64,
    pub starvation_yields: u64,
    pub last_fallback: Option<FallbackReason>,
}

/// Ring-0 advisory slot consumer enforcing validation bounds and [`MAX_ADVISORY_STREAK`] fairness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvisoryConsumer {
    bounds: AdvisoryBounds,
    streak: u32,
    accepted: u64,
    fallbacks: u64,
    starvation_yields: u64,
    last_fallback: Option<FallbackReason>,
}

impl AdvisoryConsumer {
    #[inline]
    pub const fn new(bounds: AdvisoryBounds) -> Self {
        Self {
            bounds,
            streak: 0,
            accepted: 0,
            fallbacks: 0,
            starvation_yields: 0,
            last_fallback: None,
        }
    }

    #[inline]
    pub const fn with_defaults(max_cores: u16) -> Self {
        Self::new(AdvisoryBounds::with_defaults(max_cores))
    }

    #[inline]
    pub const fn bounds(&self) -> AdvisoryBounds {
        self.bounds
    }

    #[inline]
    pub fn set_bounds(&mut self, bounds: AdvisoryBounds) {
        self.bounds = bounds;
    }

    #[inline]
    pub const fn stats(&self) -> ConsumerStats {
        ConsumerStats {
            streak: self.streak,
            accepted: self.accepted,
            fallbacks: self.fallbacks,
            starvation_yields: self.starvation_yields,
            last_fallback: self.last_fallback,
        }
    }

    #[inline]
    fn record_fallback(&mut self, reason: FallbackReason) -> FallbackReason {
        self.streak = 0;
        self.fallbacks = self.fallbacks.saturating_add(1);
        self.last_fallback = Some(reason);
        reason
    }

    #[inline]
    fn evaluate_inner(
        &mut self,
        slot: &AdvisorySlot,
        current_epoch: u64,
        max_cores: u16,
    ) -> Result<AdvisoryDecision, FallbackReason> {
        let decision = match slot.validate_or_fallback(
            current_epoch,
            max_cores,
            self.bounds.min_confidence_q16,
            self.bounds.max_prefetch_pages,
            self.bounds.max_spp,
        ) {
            Ok(d) => d,
            Err(reason) => return Err(self.record_fallback(reason)),
        };

        if self.streak >= MAX_ADVISORY_STREAK {
            self.starvation_yields = self.starvation_yields.saturating_add(1);
            return Err(self.record_fallback(FallbackReason::StarvationGuard));
        }

        self.streak += 1;
        self.accepted = self.accepted.saturating_add(1);
        Ok(decision)
    }

    /// Validate `slot` against configured bounds and [`MAX_ADVISORY_STREAK`].
    #[inline]
    pub fn evaluate(
        &mut self,
        slot: &AdvisorySlot,
        current_epoch: u64,
    ) -> Result<AdvisoryDecision, FallbackReason> {
        self.evaluate_inner(slot, current_epoch, self.bounds.max_cores)
    }

    /// Validate `slot`, checking the [`ShadowBurstPredictor`] circuit breaker first.
    #[inline]
    pub fn evaluate_guarded(
        &mut self,
        slot: &AdvisorySlot,
        current_epoch: u64,
        predictor: &ShadowBurstPredictor,
    ) -> Result<AdvisoryDecision, FallbackReason> {
        if predictor.is_tripped() {
            return Err(self.record_fallback(FallbackReason::CircuitTripped));
        }
        self.evaluate_inner(slot, current_epoch, self.bounds.max_cores)
    }

    /// Stateful core selection enforcing `self.bounds` (with `max_cores` override)
    /// and [`MAX_ADVISORY_STREAK`].
    #[inline]
    pub fn select_core(
        &mut self,
        slot: &AdvisorySlot,
        current_epoch: u64,
        max_cores: u16,
        default_core: u16,
    ) -> (u16, bool) {
        match self.evaluate_inner(slot, current_epoch, max_cores) {
            Ok(decision) => (decision.core_hint, true),
            Err(_) => (default_core, false),
        }
    }

    /// Stateful core selection guarded by [`ShadowBurstPredictor`]'s circuit breaker.
    #[inline]
    pub fn select_core_guarded(
        &mut self,
        slot: &AdvisorySlot,
        current_epoch: u64,
        max_cores: u16,
        default_core: u16,
        predictor: &ShadowBurstPredictor,
    ) -> (u16, bool) {
        if predictor.is_tripped() {
            let _ = self.record_fallback(FallbackReason::CircuitTripped);
            return (default_core, false);
        }
        self.select_core(slot, current_epoch, max_cores, default_core)
    }
}

/// Hash a task identifier into `0..PREDICTOR_BUCKETS` using SplitMix64 integer mixing.
#[inline]
pub const fn bucket_index(task_id: u64) -> usize {
    let mut x = task_id.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as usize) & (PREDICTOR_BUCKETS - 1)
}

/// Map observed burst duration in scheduler ticks to a [`BurstClass`].
#[inline]
pub const fn classify_burst_ticks(ticks: u64) -> BurstClass {
    if ticks <= 2 {
        BurstClass::Interactive
    } else if ticks <= 8 {
        BurstClass::RealTimeMedia
    } else if ticks <= 32 {
        BurstClass::SteadyStream
    } else {
        BurstClass::BatchCompute
    }
}

/// Map a Q8 fixed-point burst EWMA to a [`BurstClass`] with half-ULP rounding.
#[inline]
pub const fn classify_burst_q8(q8: u32) -> BurstClass {
    classify_burst_ticks(((q8 as u64) + 128) >> 8)
}

/// Update an integer Q8 EWMA with gain `alpha = 1/4`.
///
/// Uses directional rounding toward `sample_q8` so the filter converges with zero steady-state
/// bias from both below and above, never overshoots `[min(old, sample), max(old, sample)]`,
/// preserves exact fixed points (`old == sample_q8`), and cannot overflow because intermediate
/// arithmetic uses `u64`.
#[inline]
const fn ewma_q8_quarter(old: u32, sample_q8: u32) -> u32 {
    let sum = ((old as u64) * 3) + (sample_q8 as u64);
    let rounded = if sample_q8 > old { sum + 3 } else { sum };
    (rounded >> 2) as u32
}

/// Clamp an arbitrary `u64` sample into Q8 fixed point without overflow.
#[inline]
const fn to_q8_clamped(raw: u64) -> u32 {
    let clamped = if raw > MAX_Q8_INPUT {
        MAX_Q8_INPUT
    } else {
        raw
    };
    (clamped as u32) << 8
}

/// Per-bucket integer-only Q8 state (24 bytes; 128 buckets = 3072 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BurstBucket {
    last_page: u64,
    ewma_burst_q8: u32,
    ewma_stride_q8: u32,
    last_pred_class: u8,
    valid: u8,
    _pad: [u8; 6],
}

impl BurstBucket {
    const fn empty() -> Self {
        Self {
            last_page: 0,
            ewma_burst_q8: 0,
            ewma_stride_q8: 0,
            last_pred_class: BurstClass::Unknown as u8,
            valid: 0,
            _pad: [0u8; 6],
        }
    }
}

/// Prediction emitted by [`ShadowBurstPredictor::predict`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BurstPrediction {
    /// Active class prediction (`Unknown` while cold or circuit breaker is tripped).
    pub class: BurstClass,
    /// Shadow EWMA burst length in Q8 ticks.
    pub ewma_burst_q8: u32,
    /// Shadow EWMA absolute page-reuse stride in Q8 pages.
    pub ewma_stride_q8: u32,
    /// Whether this bucket has observed at least one sample.
    pub valid: bool,
    /// Whether the circuit breaker is currently forcing baseline fallback.
    pub tripped: bool,
}

/// Diagnostic snapshot of [`ShadowBurstPredictor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredictorStats {
    pub tripped: bool,
    pub trip_epoch: u64,
    pub cooldown_epochs: u64,
    pub window_count: u8,
    pub window_misses: u8,
    pub probe_count: u8,
    pub probe_misses: u8,
    pub trips: u32,
    pub recoveries: u32,
    pub total_samples: u64,
    pub total_misses: u64,
}

/// Fixed-size (`< 4 KiB`), integer-only Q8 burst/stride predictor with automatic circuit breaker.
///
/// Tracks per-task-bucket burst duration and page-reuse stride EWMAs alongside a 32-sample
/// rolling bitmask error tracker. When rolling mispredictions exceed `max_error_pct` (default
/// `40%`), the breaker trips into deterministic fallback for `cooldown_epochs` and recovers
/// only after at least [`RECOVERY_MIN_SAMPLES`] post-cooldown shadow samples stay at or below
/// `recovery_max_error_pct` (default `20%`).
#[derive(Clone, Copy, Debug)]
pub struct ShadowBurstPredictor {
    buckets: [BurstBucket; PREDICTOR_BUCKETS],
    trip_epoch: u64,
    cooldown_epochs: u64,
    total_samples: u64,
    total_misses: u64,
    error_window: u32,
    probe_window: u32,
    trips: u32,
    recoveries: u32,
    window_count: u8,
    probe_count: u8,
    max_error_pct: u8,
    recovery_max_error_pct: u8,
    tripped: bool,
}

const _: () = assert!(PREDICTOR_BUCKETS.is_power_of_two());
const _: () = assert!(size_of::<BurstBucket>() == 24);
const _: () = assert!(size_of::<ShadowBurstPredictor>() < 4096);

impl ShadowBurstPredictor {
    /// Construct a cold predictor with default thresholds (`>40%` trip, `<=20%` recovery).
    #[inline]
    pub const fn new(cooldown_epochs: u64) -> Self {
        Self::with_thresholds(
            cooldown_epochs,
            DEFAULT_MAX_ERROR_PCT,
            DEFAULT_RECOVERY_MAX_ERROR_PCT,
        )
    }

    /// Construct a cold predictor with explicit trip and recovery error percentages.
    /// Thresholds are clamped into `1..=100` with `recovery_max_error_pct <= max_error_pct`.
    #[inline]
    pub const fn with_thresholds(
        cooldown_epochs: u64,
        max_error_pct: u8,
        recovery_max_error_pct: u8,
    ) -> Self {
        let max_err = if max_error_pct == 0 {
            1
        } else if max_error_pct > 100 {
            100
        } else {
            max_error_pct
        };
        let rec_raw = if recovery_max_error_pct == 0 {
            1
        } else if recovery_max_error_pct > 100 {
            100
        } else {
            recovery_max_error_pct
        };
        let rec_err = if rec_raw > max_err { max_err } else { rec_raw };
        Self {
            buckets: [BurstBucket::empty(); PREDICTOR_BUCKETS],
            trip_epoch: 0,
            cooldown_epochs,
            total_samples: 0,
            total_misses: 0,
            error_window: 0,
            probe_window: 0,
            trips: 0,
            recoveries: 0,
            window_count: 0,
            probe_count: 0,
            max_error_pct: max_err,
            recovery_max_error_pct: rec_err,
            tripped: false,
        }
    }

    /// Clear all learned buckets, rolling error history, and breaker state.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::with_thresholds(
            self.cooldown_epochs,
            self.max_error_pct,
            self.recovery_max_error_pct,
        );
    }

    /// Whether the circuit breaker is currently open (forcing deterministic baseline).
    #[inline]
    pub const fn is_tripped(&self) -> bool {
        self.tripped
    }

    /// Whether the predictor is currently tripped and still within its cooldown window.
    #[inline]
    pub const fn is_in_cooldown(&self, current_epoch: u64) -> bool {
        self.tripped && current_epoch.saturating_sub(self.trip_epoch) < self.cooldown_epochs
    }

    /// Rolling misprediction percentage (`0..=100`) across the active window (`<= 32` samples).
    #[inline]
    pub const fn rolling_error_pct(&self) -> u8 {
        if self.window_count == 0 {
            return 0;
        }
        ((self.error_window.count_ones() * 100) / (self.window_count as u32)) as u8
    }

    #[inline]
    pub const fn stats(&self) -> PredictorStats {
        PredictorStats {
            tripped: self.tripped,
            trip_epoch: self.trip_epoch,
            cooldown_epochs: self.cooldown_epochs,
            window_count: self.window_count,
            window_misses: self.error_window.count_ones() as u8,
            probe_count: self.probe_count,
            probe_misses: self.probe_window.count_ones() as u8,
            trips: self.trips,
            recoveries: self.recoveries,
            total_samples: self.total_samples,
            total_misses: self.total_misses,
        }
    }

    /// Predict burst class and shadow Q8 metrics for `task_id` in O(1).
    #[inline]
    pub fn predict(&self, task_id: u64) -> BurstPrediction {
        let bucket = &self.buckets[bucket_index(task_id)];
        let valid = bucket.valid != 0;
        let class = if self.tripped || !valid {
            BurstClass::Unknown
        } else {
            classify_burst_q8(bucket.ewma_burst_q8)
        };
        BurstPrediction {
            class,
            ewma_burst_q8: bucket.ewma_burst_q8,
            ewma_stride_q8: bucket.ewma_stride_q8,
            valid,
            tripped: self.tripped,
        }
    }

    /// Return a safe, bounded Q8 page-stride hint for `task_bucket` only when the bucket is
    /// valid and the circuit breaker is healthy.
    ///
    /// Returns `None` whenever the circuit breaker is tripped, `task_bucket >= PREDICTOR_BUCKETS`,
    /// or the bucket has not yet observed a sample. Clamps unsigned `u32` Q8 strides into
    /// `0..=i32::MAX` so extreme (`u64::MAX`) page deltas never wrap negative.
    #[inline]
    pub const fn predict_stride_q8(&self, task_bucket: usize) -> Option<i32> {
        if self.tripped || task_bucket >= PREDICTOR_BUCKETS {
            return None;
        }
        let bucket = &self.buckets[task_bucket];
        if bucket.valid == 0 {
            return None;
        }
        let stride = bucket.ewma_stride_q8;
        if stride > i32::MAX as u32 {
            Some(i32::MAX)
        } else {
            Some(stride as i32)
        }
    }

    /// Observe an actual completed burst and update bucket EWMAs plus the circuit breaker.
    ///
    /// Returns `None` on a cold bucket's first observation, or `Some(hit)` comparing the
    /// bucket's previous prediction against the actual burst class.
    #[inline]
    pub fn observe(
        &mut self,
        task_id: u64,
        actual_burst_ticks: u64,
        page: u64,
        current_epoch: u64,
    ) -> Option<bool> {
        let idx = bucket_index(task_id);
        let sample_burst_q8 = to_q8_clamped(actual_burst_ticks);
        let actual_class = classify_burst_ticks(actual_burst_ticks);

        let bucket = &mut self.buckets[idx];
        if bucket.valid == 0 {
            bucket.last_page = page;
            bucket.ewma_burst_q8 = sample_burst_q8;
            bucket.ewma_stride_q8 = 0;
            bucket.last_pred_class = classify_burst_q8(sample_burst_q8) as u8;
            bucket.valid = 1;
            return None;
        }

        let is_miss = bucket.last_pred_class != actual_class as u8;
        let raw_stride = page.abs_diff(bucket.last_page);
        let sample_stride_q8 = to_q8_clamped(raw_stride);

        bucket.last_page = page;
        bucket.ewma_burst_q8 = ewma_q8_quarter(bucket.ewma_burst_q8, sample_burst_q8);
        bucket.ewma_stride_q8 = ewma_q8_quarter(bucket.ewma_stride_q8, sample_stride_q8);
        bucket.last_pred_class = classify_burst_q8(bucket.ewma_burst_q8) as u8;

        self.total_samples = self.total_samples.saturating_add(1);
        if is_miss {
            self.total_misses = self.total_misses.saturating_add(1);
        }

        self.error_window = (self.error_window << 1) | (is_miss as u32);
        if self.window_count < ERROR_WINDOW_LEN {
            self.window_count += 1;
        }

        if self.tripped {
            if current_epoch.saturating_sub(self.trip_epoch) >= self.cooldown_epochs {
                self.probe_window = (self.probe_window << 1) | (is_miss as u32);
                if self.probe_count < ERROR_WINDOW_LEN {
                    self.probe_count += 1;
                }
                if self.probe_count >= RECOVERY_MIN_SAMPLES {
                    let probe_misses = self.probe_window.count_ones();
                    let count_u32 = self.probe_count as u32;
                    if probe_misses * 100 <= count_u32 * (self.recovery_max_error_pct as u32) {
                        self.tripped = false;
                        self.error_window = self.probe_window;
                        self.window_count = self.probe_count;
                        self.probe_window = 0;
                        self.probe_count = 0;
                        self.recoveries = self.recoveries.saturating_add(1);
                    } else if probe_misses * 100 > count_u32 * (self.max_error_pct as u32)
                        || self.probe_count == ERROR_WINDOW_LEN
                    {
                        self.trip_epoch = current_epoch;
                        self.probe_window = 0;
                        self.probe_count = 0;
                        self.trips = self.trips.saturating_add(1);
                    }
                }
            } else {
                self.probe_window = 0;
                self.probe_count = 0;
            }
        } else if self.window_count == ERROR_WINDOW_LEN {
            let misses = self.error_window.count_ones();
            if misses * 100 > (ERROR_WINDOW_LEN as u32) * (self.max_error_pct as u32) {
                self.tripped = true;
                self.trip_epoch = current_epoch;
                self.probe_window = 0;
                self.probe_count = 0;
                self.trips = self.trips.saturating_add(1);
            }
        }

        Some(!is_miss)
    }
}

/// Runtime tri-state kill-switch mode mirrored against `sex_soma_abi::AdvisoryMode`.
///
/// Any unknown byte value fails closed to [`AdvisoryMode::Off`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvisoryMode {
    /// Advisory hints disabled; baseline stock path executes exclusively.
    Off = 0,
    /// Advisory hints evaluated counterfactually; baseline stock path still commits.
    Shadow = 1,
    /// Advisory hints actively committed; bounded by [`MAX_ADVISORY_STREAK`] and instant kill.
    On = 2,
}

impl AdvisoryMode {
    /// Decode a raw byte, failing closed to [`AdvisoryMode::Off`] on any invalid value.
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Shadow,
            2 => Self::On,
            _ => Self::Off,
        }
    }
}

/// Lock-free `AtomicU8` (`Acquire`/`Release`) runtime kill-switch mirrored against
/// `sex_soma_abi::AdvisorySwitch`. Always defaults fail-closed to [`AdvisoryMode::Off`].
#[repr(transparent)]
pub struct AdvisorySwitch(AtomicU8);

const _: () = assert!(size_of::<AdvisorySwitch>() == 1);
const _: () = assert!(align_of::<AdvisorySwitch>() == 1);

impl AdvisorySwitch {
    /// Construct a switch initialized to `mode`.
    #[inline]
    pub const fn new(mode: AdvisoryMode) -> Self {
        Self(AtomicU8::new(mode as u8))
    }

    /// Construct a switch initialized fail-closed to [`AdvisoryMode::Off`].
    #[inline]
    pub const fn off() -> Self {
        Self::new(AdvisoryMode::Off)
    }

    /// Load the current mode (`Acquire`), failing closed to [`AdvisoryMode::Off`]
    /// if memory holds any byte other than `0`, `1`, or `2`.
    #[inline]
    pub fn mode(&self) -> AdvisoryMode {
        AdvisoryMode::from_u8(self.0.load(Ordering::Acquire))
    }

    /// Read the raw underlying byte (`Acquire`).
    #[inline]
    pub fn raw(&self) -> u8 {
        self.0.load(Ordering::Acquire)
    }

    /// Store a validated [`AdvisoryMode`] (`Release`).
    #[inline]
    pub fn set_mode(&self, mode: AdvisoryMode) {
        self.0.store(mode as u8, Ordering::Release);
    }

    /// Store a raw byte (`Release`); invalid values read back as [`AdvisoryMode::Off`].
    #[inline]
    pub fn store_raw(&self, raw: u8) {
        self.0.store(raw, Ordering::Release);
    }

    /// Immediately revert the switch to [`AdvisoryMode::Off`] (`Release`).
    #[inline]
    pub fn kill(&self) {
        self.0.store(AdvisoryMode::Off as u8, Ordering::Release);
    }

    /// Attempt an atomic transition `expected -> next` (`AcqRel`/`Acquire`).
    /// Invalid raw states are normalized to `Off` in `Err(current)`.
    #[inline]
    pub fn transition(
        &self,
        expected: AdvisoryMode,
        next: AdvisoryMode,
    ) -> Result<AdvisoryMode, AdvisoryMode> {
        self.0
            .compare_exchange(
                expected as u8,
                next as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(|_| next)
            .map_err(AdvisoryMode::from_u8)
    }

    #[inline]
    pub fn is_off(&self) -> bool {
        self.mode() == AdvisoryMode::Off
    }

    #[inline]
    pub fn is_shadow(&self) -> bool {
        self.mode() == AdvisoryMode::Shadow
    }

    #[inline]
    pub fn is_on(&self) -> bool {
        self.mode() == AdvisoryMode::On
    }

    /// True when the advisory path should be evaluated (either `Shadow` or `On`).
    #[inline]
    pub fn should_evaluate(&self) -> bool {
        matches!(self.mode(), AdvisoryMode::Shadow | AdvisoryMode::On)
    }
}

impl Default for AdvisorySwitch {
    fn default() -> Self {
        Self::off()
    }
}

/// Reason a [`ShadowRegretTracker`] refused promotion from `Shadow` to `On`.
/// Layout-mirrored against `sex_soma_abi::PromoteBlock`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromoteBlock {
    /// Fewer than `config.min_pairs` counterfactual observations collected.
    Underpowered = 0,
    /// At least one `soma` safety/correctness violation was recorded.
    SomaViolation = 1,
    /// Consecutive regressions hit `config.max_consecutive_regressions`.
    KilledByRegressions = 2,
    /// Exact mean regret `(soma_cost - stock_cost)` is not strictly `< -required_margin`.
    InsufficientMargin = 3,
}

/// Fail-closed gate configuration mirrored against `sex_soma_abi::ShadowGateConfig`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowGateConfig {
    /// Minimum paired counterfactual observations required before promotion.
    pub min_pairs: u64,
    /// Required improvement margin per pair (magnitude >= 0).
    /// Promotion requires exact `sum(soma_cost - stock_cost) < -(required_margin * pairs)`.
    pub required_margin: u64,
    /// Consecutive regressions (`soma_cost > stock_cost`) that immediately trip `should_kill()`.
    pub max_consecutive_regressions: u32,
    /// Reserved zero padding for stable C ABI layout.
    pub reserved: u32,
}

const _: () = assert!(size_of::<ShadowGateConfig>() == 24);
const _: () = assert!(offset_of!(ShadowGateConfig, min_pairs) == 0);
const _: () = assert!(offset_of!(ShadowGateConfig, required_margin) == 8);
const _: () = assert!(offset_of!(ShadowGateConfig, max_consecutive_regressions) == 16);
const _: () = assert!(offset_of!(ShadowGateConfig, reserved) == 20);

impl ShadowGateConfig {
    #[inline]
    pub const fn new(
        min_pairs: u64,
        required_margin: u64,
        max_consecutive_regressions: u32,
    ) -> Self {
        Self {
            min_pairs,
            required_margin,
            max_consecutive_regressions,
            reserved: 0,
        }
    }

    /// Default gate for scheduler wake-to-run latency (cycles, lower is better).
    #[inline]
    pub const fn sched_default() -> Self {
        Self::new(64, 1, 5)
    }
}

/// Zero-heap, `Copy`-safe, `#[repr(C)]` counterfactual regret tracker mirrored against
/// `sex_soma_abi::ShadowRegretTracker`.
///
/// Uses a portable two's-complement 128-bit pair `(regret_sum_lo, regret_sum_hi)` and an
/// exact `u128` magnitude check in [`Self::promote_check`] so release builds can never
/// overflow `i128` even at extreme `(u64::MAX, u64::MAX, i128::MIN)` inputs.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowRegretTracker {
    pub config: ShadowGateConfig,
    /// Total paired observations recorded.
    pub pairs: u64,
    /// Total observations where `soma` beat `stock` (`regret < 0`).
    pub wins: u64,
    /// Total observations where `soma` regressed vs `stock` (`regret > 0`).
    pub regressions: u64,
    /// Total observations flagged with a `soma` invariant/safety violation.
    pub soma_violations: u64,
    /// Low 64 bits of exact two's-complement 128-bit cumulative regret.
    pub regret_sum_lo: u64,
    /// High 64 bits of exact two's-complement 128-bit cumulative regret.
    pub regret_sum_hi: i64,
    /// Current streak of consecutive regressions (`regret > 0`).
    pub consecutive_regressions: u32,
    /// Latched kill-switch flag (`0` = healthy, `1` = tripped).
    pub kill_tripped: u8,
    /// Latched overflow flag (`0` = exact, `1` = cumulative regret overflowed `i128`).
    pub regret_overflowed: u8,
    pub reserved: [u8; 2],
}

const _: () = assert!(size_of::<ShadowRegretTracker>() == 80);
const _: () = assert!(offset_of!(ShadowRegretTracker, config) == 0);
const _: () = assert!(offset_of!(ShadowRegretTracker, pairs) == 24);
const _: () = assert!(offset_of!(ShadowRegretTracker, wins) == 32);
const _: () = assert!(offset_of!(ShadowRegretTracker, regressions) == 40);
const _: () = assert!(offset_of!(ShadowRegretTracker, soma_violations) == 48);
const _: () = assert!(offset_of!(ShadowRegretTracker, regret_sum_lo) == 56);
const _: () = assert!(offset_of!(ShadowRegretTracker, regret_sum_hi) == 64);
const _: () = assert!(offset_of!(ShadowRegretTracker, consecutive_regressions) == 72);
const _: () = assert!(offset_of!(ShadowRegretTracker, kill_tripped) == 76);
const _: () = assert!(offset_of!(ShadowRegretTracker, regret_overflowed) == 77);
const _: () = assert!(offset_of!(ShadowRegretTracker, reserved) == 78);

impl ShadowRegretTracker {
    /// Construct a fresh tracker with zeroed counters.
    #[inline]
    pub const fn new(config: ShadowGateConfig) -> Self {
        Self {
            config,
            pairs: 0,
            wins: 0,
            regressions: 0,
            soma_violations: 0,
            regret_sum_lo: 0,
            regret_sum_hi: 0,
            consecutive_regressions: 0,
            kill_tripped: 0,
            regret_overflowed: 0,
            reserved: [0; 2],
        }
    }

    /// Reset all counters while retaining `config`.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new(self.config);
    }

    /// Exact 128-bit cumulative regret `sum(soma_cost - stock_cost)`.
    #[inline]
    pub const fn regret_sum(&self) -> i128 {
        ((self.regret_sum_hi as u128) << 64 | (self.regret_sum_lo as u128)) as i128
    }

    /// Record a paired counterfactual observation where **lower cost is better**.
    /// Computes `regret = soma_cost - stock_cost` in exact `i128` without overflow.
    #[inline]
    pub fn record(&mut self, stock_cost: i64, soma_cost: i64, violation: bool) {
        let regret = (soma_cost as i128) - (stock_cost as i128);
        self.record_regret_i128(regret, violation);
    }

    /// Record a paired counterfactual observation where **higher value is better**.
    /// Computes `regret = stock_val - soma_val` in exact `i128` without overflow.
    #[inline]
    pub fn record_higher_is_better(&mut self, stock_val: i64, soma_val: i64, violation: bool) {
        let regret = (stock_val as i128) - (soma_val as i128);
        self.record_regret_i128(regret, violation);
    }

    #[inline]
    fn record_regret_i128(&mut self, regret: i128, violation: bool) {
        self.pairs = self.pairs.saturating_add(1);
        match self.regret_sum().checked_add(regret) {
            Some(total) => {
                let bits = total as u128;
                self.regret_sum_lo = bits as u64;
                self.regret_sum_hi = (bits >> 64) as i64;
            }
            None => {
                // Latch overflow permanently until reset() so subsequent opposite-sign
                // observations can never mask a saturated sum and pass promote_check().
                self.regret_overflowed = 1;
                let sat = if regret < 0 { i128::MIN } else { i128::MAX };
                let bits = sat as u128;
                self.regret_sum_lo = bits as u64;
                self.regret_sum_hi = (bits >> 64) as i64;
            }
        }

        if violation {
            self.soma_violations = self.soma_violations.saturating_add(1);
        }

        if regret > 0 {
            self.regressions = self.regressions.saturating_add(1);
            self.consecutive_regressions = self.consecutive_regressions.saturating_add(1);
            if self.config.max_consecutive_regressions > 0
                && self.consecutive_regressions >= self.config.max_consecutive_regressions
            {
                self.kill_tripped = 1;
            }
        } else if regret < 0 {
            self.wins = self.wins.saturating_add(1);
            if !violation {
                self.consecutive_regressions = 0;
            }
        } else if !violation {
            self.consecutive_regressions = 0;
        }
    }

    /// Truncated mean regret `(soma_cost - stock_cost)` for telemetry/logging.
    /// Returns `None` if no pairs have been recorded or cumulative regret overflowed `i128`.
    #[inline]
    pub fn mean_regret(&self) -> Option<i64> {
        if self.pairs == 0 || self.regret_overflowed != 0 {
            return None;
        }
        let m = self.regret_sum() / (self.pairs as i128);
        Some(m.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
    }

    /// Manually latch the kill-switch (e.g. after a safety violation while in `On` mode).
    #[inline]
    pub fn trip_kill(&mut self) {
        self.kill_tripped = 1;
    }

    /// True once consecutive regressions (or an explicit kill latch) tripped the switch.
    #[inline]
    pub const fn should_kill(&self) -> bool {
        self.kill_tripped != 0
    }

    /// Enforce [`Self::should_kill`], zero-tolerance safety violations in `On` mode, and
    /// regret-overflow fail-closed safety against `switch`, flipping it to `Off` if tripped.
    ///
    /// In `Shadow` mode a single violation blocks promotion (`SomaViolation`) without
    /// disabling counterfactual telemetry; in `On` mode a single violation or overflowed
    /// regret accumulator immediately forces `switch` to `Off`.
    /// Returns `true` when `switch` was forced `Off`.
    #[inline]
    pub fn enforce_switch(&self, switch: &AdvisorySwitch) -> bool {
        let fail_closed_on =
            switch.is_on() && (self.soma_violations > 0 || self.regret_overflowed != 0);
        if self.should_kill() || fail_closed_on {
            switch.kill();
            true
        } else {
            false
        }
    }

    /// Fail-closed promotion gate check returning the exact blocker when refused.
    /// Uses exact `u128` magnitude comparison so `required_margin * pairs` and
    /// `total.unsigned_abs()` can never overflow `i128`. Fails closed when
    /// `regret_overflowed != 0`.
    #[inline]
    pub const fn promote_check(&self) -> Result<(), PromoteBlock> {
        if self.soma_violations > 0 {
            return Err(PromoteBlock::SomaViolation);
        }
        if self.should_kill() {
            return Err(PromoteBlock::KilledByRegressions);
        }
        if self.regret_overflowed != 0 {
            return Err(PromoteBlock::InsufficientMargin);
        }
        if self.pairs < self.config.min_pairs || self.pairs == 0 {
            return Err(PromoteBlock::Underpowered);
        }
        let total = self.regret_sum();
        let req_abs = (self.config.required_margin as u128) * (self.pairs as u128);
        if total < 0 && total.unsigned_abs() > req_abs {
            Ok(())
        } else {
            Err(PromoteBlock::InsufficientMargin)
        }
    }

    /// True iff all fail-closed promotion criteria pass (`pairs >= min_pairs`,
    /// `soma_violations == 0`, kill not tripped, and mean regret strictly `< -required_margin`).
    #[inline]
    pub const fn promote_ready(&self) -> bool {
        self.promote_check().is_ok()
    }
}
