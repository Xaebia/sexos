// SPDX-License-Identifier: GPL-3.0-only
//! Self-contained, `#![no_std]`-compatible Soma thermal/DVFS bridge and
//! fail-closed `O3` shadow gate for `sexacpi`.
//!
//! Pure zero-dependency, `#![forbid(unsafe_code)]`, zero-heap, zero-float integer
//! implementation host-testable directly via:
//! `rustc --edition=2021 --test -O servers/sexacpi/src/soma_hook.rs`
//!
//! Contains:
//! - [`DvfsPhase`] (`0..=3`, matching `sex-soma-abi::AdvisoryPolicySlot.dvfs_phase`)
//! - [`GreenLlmGovernor`] (`SIMPLE Law` phase-aware DVFS envelope, RTX 3070 Laptop baseline)
//! - [`AwccSomaGovernor`] (hysteresis-guarded AWCC profile + vapor-chamber fan floor)
//! - [`SomaThermalHook`] (unified advisory validation + emergency override bridge)
//! - [`AdvisorySwitch`] (tri-state `Off` / `Shadow` / `On`, fail-closed to `Off`)
//! - [`O3PowerShadowGate`] (overflow-safe `i128`/`u128` counterfactual regret gate with
//!   thermal violation tracking and automatic kill-switch reversion)

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicU8, Ordering};

// ── AWCC firmware profile bytes (mirrors crates/sex-laptop/src/awcc.rs) ────

/// AWCC USTT Balanced profile byte.
pub const PROFILE_USTT_BALANCED: u8 = 0xA0;
/// AWCC USTT Performance profile byte.
pub const PROFILE_USTT_PERFORMANCE: u8 = 0xA4;
/// AWCC G-Mode (max cooling) profile byte.
pub const PROFILE_GMODE: u8 = 0xAB;

// ── Thermal safety thresholds (Alienware x17 R1 baseline) ──────────────────

/// CPU emergency trip temperature in millidegrees Celsius (95.0°C).
pub const CPU_EMERGENCY_MC: i32 = 95_000;
/// GPU emergency trip temperature in millidegrees Celsius (85.0°C).
pub const GPU_EMERGENCY_MC: i32 = 85_000;
/// Safe lower clamp bound for custom emergency trip limits (50.0°C).
pub const MIN_EMERGENCY_MC: i32 = 50_000;
/// Safe upper clamp bound for custom emergency trip limits (105.0°C).
pub const MAX_EMERGENCY_MC: i32 = 105_000;
/// Default cooldown hysteresis required before recovering upward (5.0°C).
pub const DEFAULT_HYSTERESIS_MC: i32 = 5_000;
/// Pre-chill lookahead window below emergency trip limit (10.0°C).
pub const PRECHILL_WINDOW_MC: i32 = 10_000;
/// Minimum pre-chill fan floor boost at the outer edge of [`PRECHILL_WINDOW_MC`].
pub const PRECHILL_BONUS_MIN_PCT: u8 = 15;
/// Maximum pre-chill fan floor boost at the emergency trip threshold.
pub const PRECHILL_BONUS_MAX_PCT: u8 = 20;
/// Implausible lower temperature bound in mC; below this indicates a corrupt sensor.
pub const MIN_PLAUSIBLE_MC: i32 = -20_000;
/// Implausible upper temperature bound in mC; above this indicates a corrupt sensor.
pub const MAX_PLAUSIBLE_MC: i32 = 125_000;

// ── Tri-state fail-closed AdvisorySwitch ───────────────────────────────────

/// Runtime tri-state mode for [`AdvisorySwitch`].
///
/// Any unknown byte value fails closed to [`AdvisoryMode::Off`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvisoryMode {
    /// Advisory hints disabled; baseline stock path executes exclusively.
    Off = 0,
    /// Advisory hints evaluated counterfactually; stock path still commits.
    Shadow = 1,
    /// Bounded advisory hints actively committed; instant kill reverts to `Off`.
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

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Lock-free `AtomicU8` (`Acquire`/`Release`) runtime kill-switch defaulting to `Off`.
#[repr(transparent)]
pub struct AdvisorySwitch(AtomicU8);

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

    /// Attempt an atomic state transition `expected -> next` (`AcqRel`/`Acquire`).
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

    /// True when the advisory path should be evaluated (`Shadow` or `On`).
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

// ── Overflow-safe O3 power shadow gate ─────────────────────────────────────

/// Reason [`O3PowerShadowGate`] refused promotion from `Shadow` to `On`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromoteBlock {
    /// Fewer than `config.min_pairs` counterfactual observations collected.
    Underpowered = 0,
    /// At least one thermal/safety violation was recorded.
    ThermalViolation = 1,
    /// Consecutive regressions hit `config.max_consecutive_regressions`.
    KilledByRegressions = 2,
    /// Exact mean regret `(soma_mw - stock_mw)` is not strictly `< -required_margin_mw`
    /// (or cumulative regret overflowed `i128`).
    InsufficientMargin = 3,
}

/// Fail-closed gate configuration for [`O3PowerShadowGate`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct O3PowerGateConfig {
    /// Minimum paired counterfactual observations required before promotion.
    pub min_pairs: u64,
    /// Required power reduction margin per pair in milliwatts (magnitude >= 0).
    /// Promotion requires exact `sum(soma_mw - stock_mw) < -(required_margin_mw * pairs)`.
    /// Even when `0`, cumulative regret must be strictly negative.
    pub required_margin_mw: u64,
    /// Consecutive regressions (`soma_mw > stock_mw`) that trip `should_kill()`.
    pub max_consecutive_regressions: u32,
    /// Reserved zero padding for stable C ABI layout.
    pub reserved: u32,
}

impl O3PowerGateConfig {
    #[inline]
    pub const fn new(
        min_pairs: u64,
        required_margin_mw: u64,
        max_consecutive_regressions: u32,
    ) -> Self {
        Self {
            min_pairs,
            required_margin_mw,
            max_consecutive_regressions,
            reserved: 0,
        }
    }

    /// Default gate for Bet `O3` power draw (mW, lower is better).
    #[inline]
    pub const fn defaults() -> Self {
        Self::new(64, 1, 5)
    }
}

impl Default for O3PowerGateConfig {
    fn default() -> Self {
        Self::defaults()
    }
}

/// Zero-heap, `Copy`-safe, `#[repr(C)]` counterfactual power regret gate (`stock_mw` vs `soma_mw`).
///
/// Lower milliwatts is better: `regret = soma_mw - stock_mw`, so negative cumulative regret
/// means Soma saved power versus stock. Uses exact portable 128-bit two's-complement
/// accumulation and checked `u128` multiplication for promotion margin verification.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct O3PowerShadowGate {
    pub config: O3PowerGateConfig,
    /// Total paired counterfactual observations recorded.
    pub pairs: u64,
    /// Observations where Soma drew strictly less power than stock (`regret < 0`).
    pub wins: u64,
    /// Observations where Soma drew strictly more power than stock (`regret > 0`).
    pub regressions: u64,
    /// Observations flagged with a thermal/battery/sensor safety violation.
    pub thermal_violations: u64,
    /// Low 64 bits of exact two's-complement 128-bit cumulative regret (mW).
    pub regret_sum_lo: u64,
    /// High 64 bits of exact two's-complement 128-bit cumulative regret (mW).
    pub regret_sum_hi: i64,
    /// Current streak of consecutive regressions (`regret > 0`).
    pub consecutive_regressions: u32,
    /// Latched auto-kill flag (`0` = healthy, `1` = tripped).
    pub kill_tripped: u8,
    /// Fail-closed overflow latch (`1` if `i128` cumulative regret ever overflowed).
    pub regret_overflowed: u8,
    pub reserved: [u8; 2],
}

impl Default for O3PowerShadowGate {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl O3PowerShadowGate {
    /// Construct a fresh gate with zeroed counters.
    #[inline]
    pub const fn new(config: O3PowerGateConfig) -> Self {
        Self {
            config,
            pairs: 0,
            wins: 0,
            regressions: 0,
            thermal_violations: 0,
            regret_sum_lo: 0,
            regret_sum_hi: 0,
            consecutive_regressions: 0,
            kill_tripped: 0,
            regret_overflowed: 0,
            reserved: [0; 2],
        }
    }

    /// Construct a gate with default `O3` thresholds (`min_pairs = 64`, `margin = 1 mW`, `streak = 5`).
    #[inline]
    pub const fn with_defaults() -> Self {
        Self::new(O3PowerGateConfig::defaults())
    }

    /// Reset all counters and latches while retaining `config`.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new(self.config);
    }

    /// Exact 128-bit cumulative regret `sum(soma_mw - stock_mw)`.
    #[inline]
    pub const fn regret_sum(&self) -> i128 {
        ((self.regret_sum_hi as u128) << 64 | (self.regret_sum_lo as u128)) as i128
    }

    /// Record one paired counterfactual observation (`lower mW is better`).
    ///
    /// Computes `regret = soma_mw - stock_mw` in exact `i128` with checked accumulation.
    #[inline]
    pub fn record(&mut self, stock_mw: i64, soma_mw: i64, thermal_violation: bool) {
        let regret = (soma_mw as i128) - (stock_mw as i128);
        self.pairs = self.pairs.saturating_add(1);

        match self.regret_sum().checked_add(regret) {
            Some(total) => {
                let bits = total as u128;
                self.regret_sum_lo = bits as u64;
                self.regret_sum_hi = (bits >> 64) as i64;
            }
            None => {
                self.regret_overflowed = 1;
                let total = self.regret_sum().saturating_add(regret);
                let bits = total as u128;
                self.regret_sum_lo = bits as u64;
                self.regret_sum_hi = (bits >> 64) as i64;
            }
        }

        if thermal_violation {
            self.thermal_violations = self.thermal_violations.saturating_add(1);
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
            if !thermal_violation {
                self.consecutive_regressions = 0;
            }
        } else if !thermal_violation {
            self.consecutive_regressions = 0;
        }
    }

    /// Trip the thermal-safety counter and immediately enforce kill-switch reversion
    /// against `switch` without recording a synthetic power pair into `pairs`.
    #[inline]
    pub fn record_thermal_violation(&mut self, switch: &AdvisorySwitch) -> bool {
        self.thermal_violations = self.thermal_violations.saturating_add(1);
        self.enforce_switch(switch)
    }

    /// Record an observation and immediately enforce auto-kill against `switch`.
    /// Returns `true` if `switch` was forced to [`AdvisoryMode::Off`].
    #[inline]
    pub fn record_and_enforce(
        &mut self,
        stock_mw: i64,
        soma_mw: i64,
        thermal_violation: bool,
        switch: &AdvisorySwitch,
    ) -> bool {
        self.record(stock_mw, soma_mw, thermal_violation);
        self.enforce_switch(switch)
    }

    /// Truncated mean regret `(soma_mw - stock_mw)` for diagnostics/logging.
    #[inline]
    pub fn mean_regret_mw(&self) -> Option<i64> {
        if self.pairs == 0 {
            return None;
        }
        let m = self.regret_sum() / (self.pairs as i128);
        Some(m.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
    }

    /// True once consecutive regressions have hit `config.max_consecutive_regressions`.
    #[inline]
    pub const fn should_kill(&self) -> bool {
        self.kill_tripped != 0
    }

    /// Enforce [`Self::should_kill`] against `switch`, flipping it to `Off` if tripped.
    ///
    /// When any thermal safety violation has been recorded while `switch` is
    /// [`AdvisoryMode::On`], latches `kill_tripped = 1` and fails closed to `Off`
    /// immediately.
    #[inline]
    pub fn enforce_switch(&mut self, switch: &AdvisorySwitch) -> bool {
        if self.thermal_violations > 0 && switch.is_on() {
            self.kill_tripped = 1;
        }
        if self.should_kill() {
            switch.kill();
            true
        } else {
            false
        }
    }

    /// Exact `u128` margin check: `total < 0 && |total| > required_margin_mw * pairs`.
    #[inline]
    pub const fn margin_exceeded(regret_sum: i128, pairs: u64, required_margin_mw: u64) -> bool {
        if regret_sum >= 0 || pairs == 0 {
            return false;
        }
        match (required_margin_mw as u128).checked_mul(pairs as u128) {
            Some(req_abs) => regret_sum.unsigned_abs() > req_abs,
            None => false,
        }
    }

    /// Fail-closed promotion gate check returning the exact blocker when refused.
    #[inline]
    pub const fn promote_check(&self) -> Result<(), PromoteBlock> {
        if self.thermal_violations > 0 {
            return Err(PromoteBlock::ThermalViolation);
        }
        if self.should_kill() {
            return Err(PromoteBlock::KilledByRegressions);
        }
        if self.regret_overflowed != 0 {
            return Err(PromoteBlock::InsufficientMargin);
        }
        if self.pairs == 0 || self.pairs < self.config.min_pairs {
            return Err(PromoteBlock::Underpowered);
        }
        if Self::margin_exceeded(self.regret_sum(), self.pairs, self.config.required_margin_mw) {
            Ok(())
        } else {
            Err(PromoteBlock::InsufficientMargin)
        }
    }

    /// True iff all fail-closed promotion criteria pass.
    #[inline]
    pub const fn promote_ready(&self) -> bool {
        self.promote_check().is_ok()
    }
}

// ── Phase-aware DVFS model (mirrors sex-amd-pm::soma_dvfs) ─────────────────

/// Power/DVFS workload phase (`0..=3`, matching `sex-soma-abi::DvfsPhase`).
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

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Hardware energy envelope constants for [`GreenLlmGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwarePowerSpec {
    pub idle_mw: u32,
    pub max_tgp_mw: u32,
}

impl HardwarePowerSpec {
    /// Conservative reference spec for Alienware x17 R1 RTX 3070 Laptop (GA104M, 115 W TGP).
    pub const RTX_3070_LAPTOP: Self = Self {
        idle_mw: 12_000,
        max_tgp_mw: 115_000,
    };
}

/// Deterministic DVFS target emitted by [`GreenLlmGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerEnvelope {
    pub target_mw: u32,
    pub clock_cap_pct: u8,
    pub sm_partition_pct: u8,
}

/// Phase-aware `GreenLLM` DVFS governor (pure integer arithmetic).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GreenLlmGovernor {
    pub hw: HardwarePowerSpec,
    /// Energy-per-token threshold (mJ) above which decode targets the 35% cap.
    pub high_energy_mj: u32,
    /// TBT SLO (ms) at or above which decode sits at the lowest power point.
    pub relaxed_tbt_slo_ms: u32,
}

impl GreenLlmGovernor {
    #[inline]
    pub const fn new(hw: HardwarePowerSpec) -> Self {
        Self {
            hw,
            high_energy_mj: 150,
            relaxed_tbt_slo_ms: 30,
        }
    }

    #[inline]
    pub const fn rtx_3070_default() -> Self {
        Self::new(HardwarePowerSpec::RTX_3070_LAPTOP)
    }

    /// Select a deterministic [`PowerEnvelope`] for the active phase and constraints.
    pub fn decide(
        &self,
        phase: DvfsPhase,
        tbt_slo_ms: u32,
        j_per_token_mj: u32,
        thermal_headroom_mc: i32,
    ) -> PowerEnvelope {
        let max_mw = self.hw.max_tgp_mw;
        let idle_mw = if self.hw.idle_mw < max_mw {
            self.hw.idle_mw
        } else {
            max_mw
        };
        if max_mw == 0 {
            return PowerEnvelope {
                target_mw: 0,
                clock_cap_pct: 0,
                sm_partition_pct: 0,
            };
        }

        let (base_power_pct, base_clock_pct, base_sm_pct): (u32, u32, u32) = match phase {
            DvfsPhase::Idle => {
                return PowerEnvelope {
                    target_mw: idle_mw,
                    clock_cap_pct: 25,
                    sm_partition_pct: 25,
                };
            }
            DvfsPhase::Decode if tbt_slo_ms == 0 => (100, 100, 100),
            DvfsPhase::Decode => {
                let slack_savings = if tbt_slo_ms >= self.relaxed_tbt_slo_ms {
                    10
                } else {
                    let denom = self.relaxed_tbt_slo_ms.max(1);
                    ((tbt_slo_ms as u64).saturating_mul(10) / denom as u64) as u32
                };
                let energy_savings =
                    if self.high_energy_mj > 0 && j_per_token_mj >= self.high_energy_mj {
                        2
                    } else {
                        0
                    };
                let total_savings = (25 + slack_savings + energy_savings).min(35);
                let power_pct = 100 - total_savings;
                let clock_pct = 72 + (power_pct.saturating_sub(65) * 8) / 10;
                let sm_pct = 70 + (power_pct.saturating_sub(65) * 10) / 10;
                (power_pct, clock_pct, sm_pct)
            }
            DvfsPhase::Prefill | DvfsPhase::Burst => (100, 100, 100),
        };

        let scale = thermal_scale_pct(thermal_headroom_mc);
        let eff_power_pct = (base_power_pct.saturating_mul(scale) / 100).max(25);
        let eff_clock_pct = (base_clock_pct.saturating_mul(scale) / 100).max(25);
        let eff_sm_pct = (base_sm_pct.saturating_mul(scale) / 100).max(25);

        let scaled_mw = ((max_mw as u64).saturating_mul(eff_power_pct as u64) / 100) as u32;
        let target_mw = scaled_mw.clamp(idle_mw, max_mw);

        PowerEnvelope {
            target_mw,
            clock_cap_pct: eff_clock_pct.min(100) as u8,
            sm_partition_pct: eff_sm_pct.min(100) as u8,
        }
    }
}

/// Monotonic thermal headroom scale (`40..=100%`), overflow-safe across `i32`.
#[inline]
const fn thermal_scale_pct(headroom_mc: i32) -> u32 {
    if headroom_mc >= 10_000 {
        100
    } else if headroom_mc >= 5_000 {
        let delta = (headroom_mc as i64 - 5_000) as u32;
        85 + (delta * 15) / 5_000
    } else if headroom_mc >= 0 {
        let delta = headroom_mc as u32;
        55 + (delta * 30) / 5_000
    } else {
        40
    }
}

// ── AWCC thermal/profile governor (mirrors sex-laptop::awcc_soma) ──────────

/// Typed CPU/GPU thermal reading in millidegrees Celsius.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalSample {
    pub cpu_mc: i32,
    pub gpu_mc: i32,
}

/// Workload phase mirrored with [`DvfsPhase`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadPhase {
    Idle = 0,
    Decode = 1,
    Prefill = 2,
    Burst = 3,
}

/// Active AWCC thermal profile tier managed by [`AwccSomaGovernor`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AwccTier {
    Balanced = 0,
    Performance = 1,
    GMode = 2,
}

impl AwccTier {
    #[inline]
    pub const fn profile_id(self) -> u8 {
        match self {
            Self::Balanced => PROFILE_USTT_BALANCED,
            Self::Performance => PROFILE_USTT_PERFORMANCE,
            Self::GMode => PROFILE_GMODE,
        }
    }

    #[inline]
    const fn step_up(self) -> Self {
        match self {
            Self::Balanced => Self::Performance,
            Self::Performance | Self::GMode => Self::GMode,
        }
    }
}

/// Output emitted on every [`AwccSomaGovernor::update`] tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AwccDecision {
    pub tier: AwccTier,
    pub profile_id: u8,
    pub changed: bool,
    pub thermal_throttled: bool,
    pub fan_floor_pct: u8,
    pub fan_boost_u8: u8,
}

/// Hysteresis-guarded AWCC thermal & profile governor for Alienware x17 R1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AwccSomaGovernor {
    current: AwccTier,
    cpu_emergency_mc: i32,
    gpu_emergency_mc: i32,
    hysteresis_mc: i32,
    cooldown_locked: bool,
    trips: u32,
}

impl Default for AwccSomaGovernor {
    fn default() -> Self {
        Self::new()
    }
}

impl AwccSomaGovernor {
    #[inline]
    pub const fn new() -> Self {
        Self {
            current: AwccTier::Balanced,
            cpu_emergency_mc: CPU_EMERGENCY_MC,
            gpu_emergency_mc: GPU_EMERGENCY_MC,
            hysteresis_mc: DEFAULT_HYSTERESIS_MC,
            cooldown_locked: false,
            trips: 0,
        }
    }

    /// Construct with clamped emergency limits (`50°C..=105°C`) and hysteresis (`>= 5°C`).
    #[inline]
    pub const fn with_limits(
        cpu_emergency_mc: i32,
        gpu_emergency_mc: i32,
        hysteresis_mc: i32,
    ) -> Self {
        let cpu_em = clamp_i32(cpu_emergency_mc, MIN_EMERGENCY_MC, MAX_EMERGENCY_MC);
        let gpu_em = clamp_i32(gpu_emergency_mc, MIN_EMERGENCY_MC, MAX_EMERGENCY_MC);
        let max_hyst = if cpu_em < gpu_em { cpu_em } else { gpu_em };
        let hyst = clamp_i32(hysteresis_mc, DEFAULT_HYSTERESIS_MC, max_hyst);
        Self {
            current: AwccTier::Balanced,
            cpu_emergency_mc: cpu_em,
            gpu_emergency_mc: gpu_em,
            hysteresis_mc: hyst,
            cooldown_locked: false,
            trips: 0,
        }
    }

    #[inline]
    pub const fn cpu_emergency_mc(&self) -> i32 {
        self.cpu_emergency_mc
    }

    #[inline]
    pub const fn gpu_emergency_mc(&self) -> i32 {
        self.gpu_emergency_mc
    }

    #[inline]
    pub const fn current_tier(&self) -> AwccTier {
        self.current
    }

    #[inline]
    pub const fn is_cooldown_locked(&self) -> bool {
        self.cooldown_locked
    }

    #[inline]
    pub const fn thermal_trips(&self) -> u32 {
        self.trips
    }

    /// Step the governor state machine deterministically for `(sample, on_ac, workload_phase)`.
    pub fn update(
        &mut self,
        sample: ThermalSample,
        on_ac: bool,
        workload_phase: WorkloadPhase,
    ) -> AwccDecision {
        let prev = self.current;
        let sensor_fault = !is_plausible_mc(sample.cpu_mc) || !is_plausible_mc(sample.gpu_mc);
        let overheat =
            sample.cpu_mc >= self.cpu_emergency_mc || sample.gpu_mc >= self.gpu_emergency_mc;

        let cpu_recover_mc = self.cpu_emergency_mc.saturating_sub(self.hysteresis_mc);
        let gpu_recover_mc = self.gpu_emergency_mc.saturating_sub(self.hysteresis_mc);
        let cooled_down = !sensor_fault
            && sample.cpu_mc <= cpu_recover_mc
            && sample.gpu_mc <= gpu_recover_mc;

        if overheat || sensor_fault {
            if !self.cooldown_locked {
                self.trips = self.trips.saturating_add(1);
            }
            self.cooldown_locked = true;
            self.current = AwccTier::Balanced;
        } else if self.cooldown_locked && cooled_down {
            self.cooldown_locked = false;
        }

        if !overheat && !sensor_fault {
            let desired = match workload_phase {
                WorkloadPhase::Idle | WorkloadPhase::Decode => AwccTier::Balanced,
                WorkloadPhase::Prefill => AwccTier::Performance,
                WorkloadPhase::Burst => {
                    if on_ac {
                        AwccTier::GMode
                    } else {
                        AwccTier::Performance
                    }
                }
            };

            if desired < self.current {
                self.current = desired;
            } else if desired > self.current && !self.cooldown_locked {
                if cooled_down {
                    let next = self.current.step_up();
                    self.current = if next == AwccTier::GMode && !on_ac {
                        AwccTier::Performance
                    } else {
                        next
                    };
                }
            } else if self.current == AwccTier::GMode && !on_ac {
                self.current = AwccTier::Performance;
            }
        }

        let effective_phase = if self.cooldown_locked {
            WorkloadPhase::Idle
        } else {
            workload_phase
        };
        let floor = fan_floor_with_limits(
            sample,
            effective_phase,
            self.cpu_emergency_mc,
            self.gpu_emergency_mc,
        );
        let boost = ((floor as u16).saturating_mul(255) / 100) as u8;
        AwccDecision {
            tier: self.current,
            profile_id: self.current.profile_id(),
            changed: self.current != prev,
            thermal_throttled: self.cooldown_locked,
            fan_floor_pct: floor,
            fan_boost_u8: boost,
        }
    }
}

/// Returns `true` when `temp_mc` lies within the plausible sensor range.
#[inline]
pub const fn is_plausible_mc(temp_mc: i32) -> bool {
    temp_mc >= MIN_PLAUSIBLE_MC && temp_mc <= MAX_PLAUSIBLE_MC
}

/// Proactive fan floor safety curve (`25..=100%`) reaching `100%` at `92°C` CPU / `83°C` GPU.
pub const fn fan_floor_pct(sample: ThermalSample) -> u8 {
    if !is_plausible_mc(sample.cpu_mc) || !is_plausible_mc(sample.gpu_mc) {
        return 100;
    }
    let cpu_pct = lerp_curve(
        sample.cpu_mc,
        &[(50_000, 25), (70_000, 50), (85_000, 80), (92_000, 100)],
    );
    let gpu_pct = lerp_curve(
        sample.gpu_mc,
        &[(45_000, 25), (65_000, 55), (78_000, 85), (83_000, 100)],
    );
    if cpu_pct >= gpu_pct {
        cpu_pct
    } else {
        gpu_pct
    }
}

/// Pre-chill lookahead fan floor (`25..=100%`) for upcoming `Prefill` / `Burst` transitions.
pub const fn fan_floor_with_lookahead(sample: ThermalSample, upcoming_phase: WorkloadPhase) -> u8 {
    fan_floor_with_limits(sample, upcoming_phase, CPU_EMERGENCY_MC, GPU_EMERGENCY_MC)
}

const fn fan_floor_with_limits(
    sample: ThermalSample,
    upcoming_phase: WorkloadPhase,
    cpu_emergency_mc: i32,
    gpu_emergency_mc: i32,
) -> u8 {
    let base = fan_floor_pct(sample);
    if !matches!(upcoming_phase, WorkloadPhase::Prefill | WorkloadPhase::Burst) {
        return base;
    }
    let cpu_margin = cpu_emergency_mc.saturating_sub(sample.cpu_mc);
    let gpu_margin = gpu_emergency_mc.saturating_sub(sample.gpu_mc);
    let min_margin = if cpu_margin < gpu_margin {
        cpu_margin
    } else {
        gpu_margin
    };
    if min_margin > PRECHILL_WINDOW_MC {
        return base;
    }
    let clamped_margin = if min_margin < 0 { 0 } else { min_margin };
    let progress = (PRECHILL_WINDOW_MC - clamped_margin) as i64;
    let span = (PRECHILL_BONUS_MAX_PCT - PRECHILL_BONUS_MIN_PCT) as i64;
    let bonus =
        (PRECHILL_BONUS_MIN_PCT as i64 + (span * progress) / PRECHILL_WINDOW_MC as i64) as u8;
    let ramped = base.saturating_add(bonus);
    if ramped > 100 {
        100
    } else {
        ramped
    }
}

#[inline]
const fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

const fn lerp_curve(temp_mc: i32, pts: &[(i32, u8); 4]) -> u8 {
    if temp_mc <= pts[0].0 {
        return pts[0].1;
    }
    if temp_mc >= pts[3].0 {
        return pts[3].1;
    }
    let mut i = 0;
    while i < 3 {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[i + 1];
        if temp_mc <= x1 {
            let span = (x1 as i64) - (x0 as i64);
            if span <= 0 {
                return y1;
            }
            let pos = (temp_mc as i64) - (x0 as i64);
            let dy = (y1 as i64) - (y0 as i64);
            return ((y0 as i64) + (dy * pos) / span) as u8;
        }
        i += 1;
    }
    pts[3].1
}

// ── Unified Soma thermal/DVFS bridge ───────────────────────────────────────

/// Unified ACPI/AWCC + DVFS directive emitted by [`SomaThermalHook::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcpiSomaDirective {
    /// Firmware AWCC profile byte (`PROFILE_USTT_BALANCED`, `PROFILE_USTT_PERFORMANCE`, or `PROFILE_GMODE`).
    pub profile_code: u8,
    /// Mandatory minimum fan duty cycle (`25..=100%`), including pre-chill lookahead.
    pub fan_floor_pct: u8,
    /// Phase- and headroom-bounded power envelope from [`GreenLlmGovernor`].
    pub envelope: PowerEnvelope,
    /// True when thermal emergency step-down / sensor-fault cooldown lockout is active.
    pub emergency_stepdown: bool,
    /// True iff `(dvfs_phase_byte, advisory_epoch)` passed validation and freshness checks.
    pub advisory_valid: bool,
}

/// Input snapshot for one [`SomaThermalHook::evaluate`] step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SomaAdvisoryInput {
    /// Raw advisory phase byte (`0..=3` matching `sex-soma-abi::AdvisoryPolicySlot.dvfs_phase`).
    pub dvfs_phase_byte: u8,
    /// Monotonic epoch stamped when the advisory was published.
    pub advisory_epoch: u64,
    /// Caller's current monotonic epoch.
    pub current_epoch: u64,
    /// Maximum tolerated epoch age (`0` disables advisory acceptance -> fallback).
    pub max_staleness: u16,
    /// Current CPU/GPU temperatures in millidegrees Celsius.
    pub sample: ThermalSample,
    /// True when AC power is connected (`GMode` is locked out on battery).
    pub on_ac: bool,
    /// Active time-between-tokens SLO in milliseconds (`0` = zero slack).
    pub tbt_slo_ms: u32,
    /// Estimated energy per token in millijoules for [`GreenLlmGovernor::decide`].
    pub j_per_token_mj: u32,
    /// Lookahead workload phase for proactive vapor-chamber pre-chilling.
    pub upcoming_phase: WorkloadPhase,
}

/// Validates `(dvfs_phase_byte, advisory_epoch)` against `(current_epoch, max_staleness)`.
///
/// Returns `Some(phase)` only when the window is enabled, monotonic, fresh, and valid (`0..=3`).
#[inline]
pub const fn validate_advisory_phase(
    dvfs_phase_byte: u8,
    advisory_epoch: u64,
    current_epoch: u64,
    max_staleness: u16,
) -> Option<DvfsPhase> {
    if max_staleness == 0 || advisory_epoch > current_epoch {
        return None;
    }
    if current_epoch - advisory_epoch > max_staleness as u64 {
        return None;
    }
    DvfsPhase::from_u8(dvfs_phase_byte)
}

#[inline]
const fn to_workload_phase(phase: DvfsPhase) -> WorkloadPhase {
    match phase {
        DvfsPhase::Idle => WorkloadPhase::Idle,
        DvfsPhase::Decode => WorkloadPhase::Decode,
        DvfsPhase::Prefill => WorkloadPhase::Prefill,
        DvfsPhase::Burst => WorkloadPhase::Burst,
    }
}

/// Stateful bridge uniting [`GreenLlmGovernor`] and [`AwccSomaGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SomaThermalHook {
    green_llm: GreenLlmGovernor,
    awcc: AwccSomaGovernor,
}

impl Default for SomaThermalHook {
    fn default() -> Self {
        Self::rtx_3070_default()
    }
}

impl SomaThermalHook {
    #[inline]
    pub const fn new(green_llm: GreenLlmGovernor, awcc: AwccSomaGovernor) -> Self {
        Self { green_llm, awcc }
    }

    #[inline]
    pub const fn rtx_3070_default() -> Self {
        Self {
            green_llm: GreenLlmGovernor::rtx_3070_default(),
            awcc: AwccSomaGovernor::new(),
        }
    }

    #[inline]
    pub const fn green_llm(&self) -> &GreenLlmGovernor {
        &self.green_llm
    }

    #[inline]
    pub const fn awcc(&self) -> &AwccSomaGovernor {
        &self.awcc
    }

    /// Evaluate one validated advisory tick and emit a unified [`AcpiSomaDirective`].
    pub fn evaluate(&mut self, input: SomaAdvisoryInput) -> AcpiSomaDirective {
        let validated = validate_advisory_phase(
            input.dvfs_phase_byte,
            input.advisory_epoch,
            input.current_epoch,
            input.max_staleness,
        );
        let advisory_valid = validated.is_some();
        let advisory_phase = match validated {
            Some(phase) => phase,
            None => DvfsPhase::Idle,
        };
        let awcc_phase = to_workload_phase(advisory_phase);

        let decision = self.awcc.update(input.sample, input.on_ac, awcc_phase);
        let emergency_stepdown = decision.thermal_throttled;

        let cpu_margin = self.awcc.cpu_emergency_mc().saturating_sub(input.sample.cpu_mc);
        let gpu_margin = self.awcc.gpu_emergency_mc().saturating_sub(input.sample.gpu_mc);
        let raw_headroom_mc = if cpu_margin < gpu_margin {
            cpu_margin
        } else {
            gpu_margin
        };

        let (dvfs_phase, thermal_headroom_mc, effective_upcoming) = if emergency_stepdown {
            (
                DvfsPhase::Idle,
                if raw_headroom_mc < 0 {
                    raw_headroom_mc
                } else {
                    0
                },
                WorkloadPhase::Idle,
            )
        } else if !advisory_valid {
            (DvfsPhase::Idle, raw_headroom_mc, WorkloadPhase::Idle)
        } else {
            (advisory_phase, raw_headroom_mc, input.upcoming_phase)
        };

        let envelope = self.green_llm.decide(
            dvfs_phase,
            input.tbt_slo_ms,
            input.j_per_token_mj,
            thermal_headroom_mc,
        );
        let lookahead_floor = fan_floor_with_lookahead(input.sample, effective_upcoming);
        let fan_floor_pct = if lookahead_floor > decision.fan_floor_pct {
            lookahead_floor
        } else {
            decision.fan_floor_pct
        };

        AcpiSomaDirective {
            profile_code: decision.profile_id,
            fan_floor_pct,
            envelope,
            emergency_stepdown,
            advisory_valid,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(
        dvfs_phase_byte: u8,
        advisory_epoch: u64,
        current_epoch: u64,
        max_staleness: u16,
        cpu_mc: i32,
        gpu_mc: i32,
        on_ac: bool,
        tbt_slo_ms: u32,
        upcoming_phase: WorkloadPhase,
    ) -> SomaAdvisoryInput {
        SomaAdvisoryInput {
            dvfs_phase_byte,
            advisory_epoch,
            current_epoch,
            max_staleness,
            sample: ThermalSample { cpu_mc, gpu_mc },
            on_ac,
            tbt_slo_ms,
            j_per_token_mj: 150,
            upcoming_phase,
        }
    }

    #[test]
    fn advisory_switch_defaults_off_and_fails_closed() {
        let sw = AdvisorySwitch::default();
        assert_eq!(sw.mode(), AdvisoryMode::Off);
        assert!(sw.is_off());
        assert!(!sw.should_evaluate());

        for bad in [3u8, 4, 127, 255] {
            sw.store_raw(bad);
            assert_eq!(sw.raw(), bad);
            assert_eq!(sw.mode(), AdvisoryMode::Off);
            assert!(!sw.should_evaluate());
        }

        sw.store_raw(AdvisoryMode::Off as u8);
        assert_eq!(
            sw.transition(AdvisoryMode::Off, AdvisoryMode::Shadow),
            Ok(AdvisoryMode::Shadow)
        );
        assert!(sw.is_shadow());
        assert!(sw.should_evaluate());

        assert_eq!(
            sw.transition(AdvisoryMode::Off, AdvisoryMode::On),
            Err(AdvisoryMode::Shadow)
        );
        assert_eq!(
            sw.transition(AdvisoryMode::Shadow, AdvisoryMode::On),
            Ok(AdvisoryMode::On)
        );
        assert!(sw.is_on());
        assert!(sw.should_evaluate());

        sw.kill();
        assert_eq!(sw.mode(), AdvisoryMode::Off);
    }

    #[test]
    fn o3_power_shadow_gate_layout_overflow_and_kill_streak() {
        assert_eq!(core::mem::size_of::<O3PowerShadowGate>(), 80);

        let mut gate = O3PowerShadowGate::with_defaults();
        let sw = AdvisorySwitch::new(AdvisoryMode::Shadow);
        assert_eq!(gate.promote_check(), Err(PromoteBlock::Underpowered));

        // Exact u128 margin boundary test including i128::MIN and u64::MAX * u64::MAX.
        assert!(!O3PowerShadowGate::margin_exceeded(0, 64, 0));
        assert!(!O3PowerShadowGate::margin_exceeded(-64, 64, 1)); // tie: must be strictly greater
        assert!(O3PowerShadowGate::margin_exceeded(-65, 64, 1));
        assert!(O3PowerShadowGate::margin_exceeded(i128::MIN, 1, u64::MAX));
        assert!(!O3PowerShadowGate::margin_exceeded(
            -(u64::MAX as i128),
            u64::MAX,
            u64::MAX
        ));

        // Extreme i64::MIN/MAX subtraction must never panic or wrap.
        let mut extreme = O3PowerShadowGate::new(O3PowerGateConfig::new(2, 1, 5));
        extreme.record(i64::MAX, i64::MIN, false);
        assert_eq!(extreme.wins, 1);
        assert!(extreme.regret_sum() < 0);
        extreme.record(i64::MIN, i64::MAX, false);
        assert_eq!(extreme.regret_sum(), 0);
        assert_eq!(extreme.promote_check(), Err(PromoteBlock::InsufficientMargin));

        // 64 clean savings of 10 mW each -> promote ready.
        for _ in 0..64 {
            assert!(!gate.record_and_enforce(28_000, 27_990, false, &sw));
        }
        assert_eq!(gate.regret_sum(), -640);
        assert_eq!(gate.mean_regret_mw(), Some(-10));
        assert_eq!(gate.promote_check(), Ok(()));
        assert!(gate.promote_ready());

        // Single thermal violation blocks promotion permanently until reset.
        gate.record(28_000, 27_000, true);
        assert_eq!(gate.thermal_violations, 1);
        assert_eq!(gate.promote_check(), Err(PromoteBlock::ThermalViolation));
        assert!(!gate.promote_ready());

        // Reset and test consecutive regression auto-kill streak reversion.
        gate.reset();
        assert_eq!(gate.pairs, 0);
        for i in 0..4 {
            assert!(!gate.record_and_enforce(28_000, 29_000, false, &sw));
            assert_eq!(gate.consecutive_regressions, i + 1);
            assert_eq!(sw.mode(), AdvisoryMode::Shadow);
        }
        // 5th consecutive regression trips kill and flips switch to Off.
        assert!(gate.record_and_enforce(28_000, 29_000, false, &sw));
        assert!(gate.should_kill());
        assert_eq!(sw.mode(), AdvisoryMode::Off);
        assert_eq!(gate.promote_check(), Err(PromoteBlock::KilledByRegressions));
    }

    #[test]
    fn valid_phases_drive_awcc_and_green_llm() {
        let mut hook = SomaThermalHook::rtx_3070_default();

        let decode = hook.evaluate(input(1, 10, 12, 5, 60_000, 50_000, true, 30, WorkloadPhase::Decode));
        assert!(decode.advisory_valid);
        assert_eq!(decode.profile_code, PROFILE_USTT_BALANCED);
        assert!(!decode.emergency_stepdown);
        assert_eq!(decode.envelope.target_mw, 74_750);
        assert_eq!(decode.envelope.clock_cap_pct, 72);
        assert_eq!(decode.envelope.sm_partition_pct, 70);

        let step1 = hook.evaluate(input(3, 13, 13, 5, 60_000, 50_000, true, 0, WorkloadPhase::Burst));
        assert_eq!(step1.profile_code, PROFILE_USTT_PERFORMANCE);
        assert_eq!(step1.envelope.target_mw, 115_000);
        let step2 = hook.evaluate(input(3, 14, 14, 5, 60_000, 50_000, true, 0, WorkloadPhase::Burst));
        assert_eq!(step2.profile_code, PROFILE_GMODE);
        assert!(!step2.emergency_stepdown);

        // Unplugging AC locks out GMode immediately.
        let battery = hook.evaluate(input(3, 15, 15, 5, 60_000, 50_000, false, 0, WorkloadPhase::Burst));
        assert_eq!(battery.profile_code, PROFILE_USTT_PERFORMANCE);
    }

    #[test]
    fn invalid_stale_disabled_and_future_fall_back_safely() {
        let mut hook = SomaThermalHook::rtx_3070_default();
        let _ = hook.evaluate(input(3, 1, 1, 5, 60_000, 50_000, true, 0, WorkloadPhase::Burst));
        assert_eq!(hook.awcc().current_tier().profile_id(), PROFILE_USTT_PERFORMANCE);

        for bad in [4u8, 5, 127, 255] {
            let d = hook.evaluate(input(bad, 2, 2, 5, 86_000, 55_000, true, 30, WorkloadPhase::Burst));
            assert!(!d.advisory_valid);
            assert_eq!(d.profile_code, PROFILE_USTT_BALANCED);
            assert!(!d.emergency_stepdown);
            assert_eq!(d.envelope, PowerEnvelope { target_mw: 12_000, clock_cap_pct: 25, sm_partition_pct: 25 });
            assert_eq!(d.fan_floor_pct, fan_floor_pct(ThermalSample { cpu_mc: 86_000, gpu_mc: 55_000 }));
        }

        // Stale (age 6 > max_staleness 5).
        let stale = hook.evaluate(input(3, 10, 16, 5, 86_000, 55_000, true, 0, WorkloadPhase::Burst));
        assert!(!stale.advisory_valid);
        assert_eq!(stale.profile_code, PROFILE_USTT_BALANCED);

        // Exact boundary (age 5 == 5) valid.
        let fresh = hook.evaluate(input(2, 10, 15, 5, 60_000, 50_000, true, 0, WorkloadPhase::Prefill));
        assert!(fresh.advisory_valid);
        assert_eq!(fresh.profile_code, PROFILE_USTT_PERFORMANCE);

        // Disabled (max_staleness == 0).
        let disabled = hook.evaluate(input(3, 15, 15, 0, 60_000, 50_000, true, 0, WorkloadPhase::Burst));
        assert!(!disabled.advisory_valid);
        assert_eq!(disabled.profile_code, PROFILE_USTT_BALANCED);

        // Future epoch.
        let future = hook.evaluate(input(3, 20, 15, 10, 60_000, 50_000, true, 0, WorkloadPhase::Burst));
        assert!(!future.advisory_valid);
        assert_eq!(future.profile_code, PROFILE_USTT_BALANCED);
    }

    #[test]
    fn emergency_stepdown_and_sensor_fault_override_advisory() {
        let mut hook = SomaThermalHook::rtx_3070_default();
        let _ = hook.evaluate(input(3, 1, 1, 5, 60_000, 50_000, true, 0, WorkloadPhase::Burst));
        let _ = hook.evaluate(input(3, 2, 2, 5, 60_000, 50_000, true, 0, WorkloadPhase::Burst));
        assert_eq!(hook.awcc().current_tier().profile_id(), PROFILE_GMODE);

        let hot = hook.evaluate(input(3, 3, 3, 5, 95_000, 60_000, true, 0, WorkloadPhase::Burst));
        assert!(hot.emergency_stepdown);
        assert_eq!(hot.profile_code, PROFILE_USTT_BALANCED);
        assert_eq!(hot.fan_floor_pct, 100);
        assert_eq!(hot.envelope, PowerEnvelope { target_mw: 12_000, clock_cap_pct: 25, sm_partition_pct: 25 });

        let locked = hook.evaluate(input(3, 4, 4, 5, 91_000, 60_000, true, 0, WorkloadPhase::Burst));
        assert!(locked.emergency_stepdown);
        assert_eq!(locked.profile_code, PROFILE_USTT_BALANCED);

        let fault = hook.evaluate(input(3, 5, 5, 5, -50_000, 50_000, true, 0, WorkloadPhase::Burst));
        assert!(fault.emergency_stepdown);
        assert_eq!(fault.fan_floor_pct, 100);
    }

    #[test]
    fn prechill_and_thermal_derating_hold() {
        let mut hook = SomaThermalHook::rtx_3070_default();
        let sample = ThermalSample { cpu_mc: 86_000, gpu_mc: 55_000 };
        let base = fan_floor_pct(sample);
        let d = hook.evaluate(input(1, 1, 1, 5, sample.cpu_mc, sample.gpu_mc, true, 20, WorkloadPhase::Burst));
        assert!(!d.emergency_stepdown);
        assert!(d.fan_floor_pct > base);
        assert_eq!(d.fan_floor_pct, fan_floor_with_lookahead(sample, WorkloadPhase::Burst));

        let derate = hook.evaluate(input(2, 2, 2, 5, 90_000, 60_000, true, 0, WorkloadPhase::Prefill));
        assert!(!derate.emergency_stepdown);
        assert_eq!(derate.envelope.target_mw, 97_750);
    }

    #[test]
    fn thermal_violation_in_on_mode_immediately_kills_switch() {
        // 1. record_and_enforce with thermal_violation == true while On fails closed immediately.
        let mut gate = O3PowerShadowGate::with_defaults();
        let sw = AdvisorySwitch::new(AdvisoryMode::On);
        assert!(gate.record_and_enforce(28_000, 20_000, true, &sw));
        assert!(gate.should_kill());
        assert_eq!(gate.thermal_violations, 1);
        assert_eq!(gate.pairs, 1);
        assert_eq!(sw.mode(), AdvisoryMode::Off);
        assert_eq!(gate.promote_check(), Err(PromoteBlock::ThermalViolation));

        // 2. record(..., true) followed by enforce_switch while On also trips kill_tripped.
        let mut gate2 = O3PowerShadowGate::with_defaults();
        let sw2 = AdvisorySwitch::new(AdvisoryMode::On);
        gate2.record(28_000, 20_000, true);
        assert!(!gate2.should_kill());
        assert!(gate2.enforce_switch(&sw2));
        assert!(gate2.should_kill());
        assert_eq!(sw2.mode(), AdvisoryMode::Off);
        assert_eq!(gate2.promote_check(), Err(PromoteBlock::ThermalViolation));

        // 3. record_thermal_violation while On trips kill_tripped without forging power pairs.
        let mut gate3 = O3PowerShadowGate::with_defaults();
        let sw3 = AdvisorySwitch::new(AdvisoryMode::On);
        assert!(gate3.record_thermal_violation(&sw3));
        assert!(gate3.should_kill());
        assert_eq!(gate3.pairs, 0);
        assert_eq!(gate3.thermal_violations, 1);
        assert_eq!(sw3.mode(), AdvisoryMode::Off);
        assert_eq!(gate3.promote_check(), Err(PromoteBlock::ThermalViolation));
    }
}
