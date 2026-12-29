// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Runtime `OFF` / `Shadow` / `ON` advisory kill-switch and zero-heap paired
//! counterfactual regret tracker implementing Bets `O2`, `O3`, and `O4` promotion gates.
//!
//! All types are `#![no_std]`, `#![forbid(unsafe_code)]`, `#[repr(C)]`, and require zero
//! heap allocation or floating-point arithmetic.

use core::sync::atomic::{AtomicU8, Ordering};

/// Runtime tri-state mode for [`AdvisorySwitch`].
///
/// Any unknown byte value fails closed to [`AdvisoryMode::Off`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvisoryMode {
    /// Advisory hints disabled; baseline stock path executes exclusively.
    Off = 0,
    /// Advisory hints computed and logged counterfactually; stock path still commits.
    Shadow = 1,
    /// Advisory hints actively committed; instant kill reverts to `Off`.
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

/// Lock-free `AtomicU8` (`Acquire`/`Release`) runtime kill-switch shared across the
/// kernel and userspace services so the exact same `x17` binary flips
/// `OFF -> Shadow -> ON -> OFF` with zero rebuild or reboot.
#[repr(transparent)]
pub struct AdvisorySwitch(AtomicU8);

/// Process- or image-wide default advisory kill-switch, initialized fail-closed to `Off`.
pub static ADVISORY_SWITCH: AdvisorySwitch = AdvisorySwitch::off();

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
    /// Invalid raw states are normalized to `Off` when reported in `Err(current)`.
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

/// Reason a [`ShadowRegretTracker`] refused promotion from `Shadow` to `ON`.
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

/// Fail-closed gate configuration for a single paired counterfactual metric.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowGateConfig {
    /// Minimum paired counterfactual observations required before promotion.
    pub min_pairs: u64,
    /// Required improvement margin per pair (magnitude >= 0).
    /// Promotion requires exact `sum(soma_cost - stock_cost) < -(required_margin * pairs)`.
    /// Even when `0`, mean regret must be strictly negative.
    pub required_margin: u64,
    /// Consecutive regressions (`soma_cost > stock_cost`) that immediately trip `should_kill()`.
    pub max_consecutive_regressions: u32,
    /// Reserved zero padding for stable C ABI layout.
    pub reserved: u32,
}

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

    /// Default gate for Bet `O2` frame p99 latency (ns, lower is better).
    pub const fn o2_frame_p99_ns() -> Self {
        Self::new(64, 1, 5)
    }

    /// Default gate for Bet `O2` throughput (tok/s, higher is better).
    pub const fn o2_tok_per_sec() -> Self {
        Self::new(64, 1, 5)
    }

    /// Default gate for Bet `O3` battery power draw (mW, lower is better).
    pub const fn o3_battery_mw() -> Self {
        Self::new(64, 1, 5)
    }

    /// Default gate for Bet `O3` idle residency (basis points `0..=10_000`, higher is better).
    pub const fn o3_idle_bp() -> Self {
        Self::new(64, 1, 5)
    }

    /// Default gate for Bet `O4` free VRAM (bytes, higher is better).
    pub const fn o4_free_vram_bytes() -> Self {
        Self::new(32, 1, 3)
    }

    /// Default gate for Bet `O4` max context length (tokens, higher is better).
    pub const fn o4_max_ctx_tokens() -> Self {
        Self::new(32, 1, 3)
    }
}

/// Zero-heap, `Copy`-safe, `#[repr(C)]` tracker for paired counterfactual observations
/// `(stock_cost, soma_cost, violation_flag)`.
///
/// Cost convention for [`Self::record`]: **lower is better**. Regret is
/// `soma_cost - stock_cost`, so negative regret means `soma` beat stock.
/// For higher-is-better metrics (tok/s, idle%, free VRAM, max ctx), use
/// [`Self::record_higher_is_better`].
///
/// The cumulative regret is stored in a portable two's-complement 128-bit pair
/// `(regret_sum_lo, regret_sum_hi)` so `#[repr(C)]` layout stays C-ABI safe while
/// preventing overflow across billions of nanosecond or VRAM-byte observations.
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
    pub reserved: [u8; 3],
}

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
            reserved: [0; 3],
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
    ///
    /// Computes `regret = soma_cost - stock_cost` in exact `i128` without overflow.
    #[inline]
    pub fn record(&mut self, stock_cost: i64, soma_cost: i64, violation: bool) {
        let regret = (soma_cost as i128) - (stock_cost as i128);
        self.record_regret_i128(regret, violation);
    }

    /// Record a paired counterfactual observation where **higher value is better**
    /// (e.g., tok/s, idle%, free VRAM bytes, max ctx tokens).
    ///
    /// Computes `regret = stock_val - soma_val` in exact `i128` without overflow.
    #[inline]
    pub fn record_higher_is_better(&mut self, stock_val: i64, soma_val: i64, violation: bool) {
        let regret = (stock_val as i128) - (soma_val as i128);
        self.record_regret_i128(regret, violation);
    }

    #[inline]
    fn record_regret_i128(&mut self, regret: i128, violation: bool) {
        self.pairs = self.pairs.saturating_add(1);
        let total = self.regret_sum().saturating_add(regret);
        let bits = total as u128;
        self.regret_sum_lo = bits as u64;
        self.regret_sum_hi = (bits >> 64) as i64;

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
    ///
    /// Promotion checks use exact 128-bit multiplication in [`Self::promote_check`]
    /// rather than this truncated value.
    #[inline]
    pub fn mean_regret(&self) -> Option<i64> {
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
    /// Returns `true` when the kill-switch was tripped and `switch` is forced `Off`.
    #[inline]
    pub fn enforce_switch(&self, switch: &AdvisorySwitch) -> bool {
        if self.should_kill() {
            switch.kill();
            true
        } else {
            false
        }
    }

    /// Fail-closed promotion gate check returning the exact blocker when refused.
    #[inline]
    pub const fn promote_check(&self) -> Result<(), PromoteBlock> {
        if self.should_kill() {
            return Err(PromoteBlock::KilledByRegressions);
        }
        if self.soma_violations > 0 {
            return Err(PromoteBlock::SomaViolation);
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

/// Paired Bet `O2` promotion gate: frame p99 latency (ns) AND throughput (tok/s).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct O2ShadowGate {
    pub frame_p99_ns: ShadowRegretTracker,
    pub tok_per_sec: ShadowRegretTracker,
}

impl O2ShadowGate {
    #[inline]
    pub const fn new(frame_cfg: ShadowGateConfig, tok_cfg: ShadowGateConfig) -> Self {
        Self {
            frame_p99_ns: ShadowRegretTracker::new(frame_cfg),
            tok_per_sec: ShadowRegretTracker::new(tok_cfg),
        }
    }

    #[inline]
    pub const fn with_defaults() -> Self {
        Self::new(
            ShadowGateConfig::o2_frame_p99_ns(),
            ShadowGateConfig::o2_tok_per_sec(),
        )
    }

    #[inline]
    pub fn record(&mut self, stock_p99_ns: i64, soma_p99_ns: i64, stock_tps: i64, soma_tps: i64, violation: bool) {
        self.frame_p99_ns.record(stock_p99_ns, soma_p99_ns, violation);
        self.tok_per_sec.record_higher_is_better(stock_tps, soma_tps, violation);
    }

    #[inline]
    pub const fn should_kill(&self) -> bool {
        self.frame_p99_ns.should_kill() || self.tok_per_sec.should_kill()
    }

    #[inline]
    pub const fn promote_ready(&self) -> bool {
        self.frame_p99_ns.promote_ready() && self.tok_per_sec.promote_ready()
    }

    #[inline]
    pub fn enforce_switch(&self, switch: &AdvisorySwitch) -> bool {
        if self.should_kill() {
            switch.kill();
            true
        } else {
            false
        }
    }
}

/// Paired Bet `O3` promotion gate: battery draw (mW) AND idle residency (bp `0..=10_000`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct O3ShadowGate {
    pub battery_mw: ShadowRegretTracker,
    pub idle_bp: ShadowRegretTracker,
}

impl O3ShadowGate {
    #[inline]
    pub const fn new(power_cfg: ShadowGateConfig, idle_cfg: ShadowGateConfig) -> Self {
        Self {
            battery_mw: ShadowRegretTracker::new(power_cfg),
            idle_bp: ShadowRegretTracker::new(idle_cfg),
        }
    }

    #[inline]
    pub const fn with_defaults() -> Self {
        Self::new(
            ShadowGateConfig::o3_battery_mw(),
            ShadowGateConfig::o3_idle_bp(),
        )
    }

    #[inline]
    pub fn record(&mut self, stock_mw: i64, soma_mw: i64, stock_idle_bp: i64, soma_idle_bp: i64, violation: bool) {
        self.battery_mw.record(stock_mw, soma_mw, violation);
        self.idle_bp.record_higher_is_better(stock_idle_bp, soma_idle_bp, violation);
    }

    #[inline]
    pub const fn should_kill(&self) -> bool {
        self.battery_mw.should_kill() || self.idle_bp.should_kill()
    }

    #[inline]
    pub const fn promote_ready(&self) -> bool {
        self.battery_mw.promote_ready() && self.idle_bp.promote_ready()
    }

    #[inline]
    pub fn enforce_switch(&self, switch: &AdvisorySwitch) -> bool {
        if self.should_kill() {
            switch.kill();
            true
        } else {
            false
        }
    }
}

/// Paired Bet `O4` promotion gate: free VRAM bytes, max ctx tokens, AND eval pass count.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct O4ShadowGate {
    pub free_vram_bytes: ShadowRegretTracker,
    pub max_ctx_tokens: ShadowRegretTracker,
    pub eval_passes: u64,
    pub eval_failures: u64,
}

impl O4ShadowGate {
    #[inline]
    pub const fn new(vram_cfg: ShadowGateConfig, ctx_cfg: ShadowGateConfig) -> Self {
        Self {
            free_vram_bytes: ShadowRegretTracker::new(vram_cfg),
            max_ctx_tokens: ShadowRegretTracker::new(ctx_cfg),
            eval_passes: 0,
            eval_failures: 0,
        }
    }

    #[inline]
    pub const fn with_defaults() -> Self {
        Self::new(
            ShadowGateConfig::o4_free_vram_bytes(),
            ShadowGateConfig::o4_max_ctx_tokens(),
        )
    }

    #[inline]
    pub fn record(
        &mut self,
        stock_free_vram: i64,
        soma_free_vram: i64,
        stock_max_ctx: i64,
        soma_max_ctx: i64,
        eval_passed: bool,
    ) {
        let violation = !eval_passed;
        if eval_passed {
            self.eval_passes = self.eval_passes.saturating_add(1);
        } else {
            self.eval_failures = self.eval_failures.saturating_add(1);
        }
        self.free_vram_bytes
            .record_higher_is_better(stock_free_vram, soma_free_vram, violation);
        self.max_ctx_tokens
            .record_higher_is_better(stock_max_ctx, soma_max_ctx, violation);
    }

    #[inline]
    pub const fn should_kill(&self) -> bool {
        self.free_vram_bytes.should_kill() || self.max_ctx_tokens.should_kill()
    }

    #[inline]
    pub const fn promote_ready(&self) -> bool {
        self.eval_passes > 0
            && self.eval_failures == 0
            && self.free_vram_bytes.promote_ready()
            && self.max_ctx_tokens.promote_ready()
    }

    #[inline]
    pub fn enforce_switch(&self, switch: &AdvisorySwitch) -> bool {
        if self.should_kill() {
            switch.kill();
            true
        } else {
            false
        }
    }
}
