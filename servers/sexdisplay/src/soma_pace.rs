// SPDX-License-Identifier: GPL-3.0-only
//! Fail-closed predictive frame-budget advisory engine and O2 shadow gate
//! (`#![no_std]`-compatible, `#![forbid(unsafe_code)]`, zero deps, zero heap, zero float).
//!
//! Designed as a minimal, zero-overhead-when-`Off` companion to [`FramePacer`]
//! in `servers/sexdisplay/src/frame_pace.rs`:
//! - [`AdvisorySwitch`] is tri-state (`Off = 0`, `Shadow = 1`, `On = 2`),
//!   defaults to `Off`, and fails closed (any invalid byte maps to `Off`).
//! - [`O2FrameShadowGate`] accumulates paired `stock_us` vs `soma_us` durations
//!   in `u128` (saturating on extreme inputs), tracks dropped-frame / jank
//!   violations, performs an **exact 192-bit** magnitude margin check with zero
//!   overflow or floating-point math, and auto-reverts `switch` to `Off` after
//!   a configurable streak of consecutive regressions.
//! - [`FrameBudgetPredictor`] estimates the next frame duration using integer
//!   Q8 fixed-point EWMA plus positive burst slope, recommending a proactive
//!   `GlassQuality` step-down **only before** a missed VSync deadline.

#![forbid(unsafe_code)]

/// Fixed-point fractional shift for Q8 integer math (`1.0 == 256`).
pub const Q8_SHIFT: u32 = 8;
/// Fixed-point Q8 unit (`1.0`).
pub const Q8_ONE: u32 = 1 << Q8_SHIFT;
/// Basis-point denominator (`10_000 == 100.00%`).
pub const BPS_DENOM: u32 = 10_000;

/// Default EWMA smoothing factor in Q8 (`128 / 256 == 0.50`).
pub const DEFAULT_EWMA_ALPHA_Q8: u32 = 128;
/// Default burst-slope smoothing factor in Q8 (`128 / 256 == 0.50`).
pub const DEFAULT_SLOPE_ALPHA_Q8: u32 = 128;
/// Default positive burst-slope extrapolation gain in Q8 (`256 / 256 == 1.00`).
pub const DEFAULT_BURST_GAIN_Q8: u32 = 256;
/// Default proactive overrun warning threshold as percentage of budget (`95%`).
pub const DEFAULT_OVERRUN_THRESHOLD_PCT: u32 = 95;
/// Default consecutive rising frames required before predicting a burst overrun.
pub const DEFAULT_MIN_RISING_STREAK: u8 = 2;

/// Default consecutive paired regressions before auto-kill latches.
pub const DEFAULT_AUTO_KILL_STREAK: u32 = 8;
/// Default minimum paired samples before [`O2FrameShadowGate::passes_gate`] can be `true`.
pub const DEFAULT_MIN_GATE_SAMPLES: u64 = 16;

/// Tri-state fail-closed advisory control switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AdvisorySwitch {
    /// Disabled (default). Zero behavioral change.
    #[default]
    Off = 0,
    /// Counterfactual evaluation only. Never mutates quality tiers.
    Shadow = 1,
    /// Active proactive advisory within governor safety bounds.
    On = 2,
}

impl AdvisorySwitch {
    /// Decodes a raw mode byte, failing closed to [`AdvisorySwitch::Off`] for
    /// any value other than `1` or `2`.
    #[inline]
    pub const fn from_u8(byte: u8) -> Self {
        match byte {
            1 => Self::Shadow,
            2 => Self::On,
            _ => Self::Off,
        }
    }

    /// Encodes the switch as its canonical wire byte (`0 | 1 | 2`).
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns `true` when the switch is `Shadow` or `On`.
    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Returns `true` when the switch is `Shadow`.
    #[inline]
    pub const fn is_shadow(self) -> bool {
        matches!(self, Self::Shadow)
    }

    /// Returns `true` when the switch is `On`.
    #[inline]
    pub const fn is_on(self) -> bool {
        matches!(self, Self::On)
    }
}

/// Exact unsigned widening multiplication `a * b` returning `(lo, hi)` over
/// 192 bits (`a: u128`, `b: u32`). Never overflows or panics.
#[inline]
pub const fn mul_u128_u32_wide(a: u128, b: u32) -> (u128, u64) {
    let lo = a & (u64::MAX as u128);
    let hi = a >> 64;
    let b128 = b as u128;

    // Max term: (2^64 - 1) * (2^32 - 1) < 2^96 (fits easily in u128).
    let p0 = lo * b128;
    let p1 = hi * b128;

    // mid < 2^96 + 2^32 < 2^97 (fits easily in u128).
    let mid = p1 + (p0 >> 64);
    let res_lo = (p0 & (u64::MAX as u128)) | (mid << 64);
    let res_hi = (mid >> 64) as u64;
    (res_lo, res_hi)
}

/// Exact overflow-safe magnitude margin check:
/// returns `true` iff `soma * 10_000 <= stock * (10_000 - margin_bps)`.
///
/// - When `margin_bps == 0`, checks `soma <= stock`.
/// - When `margin_bps >= 10_000`, checks `soma == 0` (with `stock >= 0`).
/// - Uses exact 192-bit products so even `stock = u128::MAX`, `soma = u128::MAX`
///   never overflow or round incorrectly.
#[inline]
pub const fn check_magnitude_margin(stock: u128, soma: u128, margin_bps: u32) -> bool {
    let clamped_margin = if margin_bps > BPS_DENOM {
        BPS_DENOM
    } else {
        margin_bps
    };
    let rhs_scale = BPS_DENOM - clamped_margin;
    let (lhs_lo, lhs_hi) = mul_u128_u32_wide(soma, BPS_DENOM);
    let (rhs_lo, rhs_hi) = mul_u128_u32_wide(stock, rhs_scale);
    if lhs_hi != rhs_hi {
        lhs_hi < rhs_hi
    } else {
        lhs_lo <= rhs_lo
    }
}

/// Overflow-safe paired shadow gate comparing baseline (`stock`) vs advisory (`soma`)
/// frame durations and dropped-frame outcomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct O2FrameShadowGate {
    paired_samples: u64,
    stock_total_us: u128,
    soma_total_us: u128,
    stock_dropped: u64,
    soma_dropped: u64,
    jank_violations: u64,
    regressions: u64,
    regression_streak: u32,
    max_regression_streak: u32,
    min_samples: u64,
    margin_bps: u32,
    auto_killed: bool,
}

impl O2FrameShadowGate {
    /// Creates a new gate with conservative defaults.
    pub const fn new() -> Self {
        Self::with_config(DEFAULT_MIN_GATE_SAMPLES, 0, DEFAULT_AUTO_KILL_STREAK)
    }

    /// Creates a gate with explicit sample floor, improvement margin (bps), and
    /// consecutive-regression auto-kill threshold.
    pub const fn with_config(
        min_samples: u64,
        margin_bps: u32,
        max_regression_streak: u32,
    ) -> Self {
        Self {
            paired_samples: 0,
            stock_total_us: 0,
            soma_total_us: 0,
            stock_dropped: 0,
            soma_dropped: 0,
            jank_violations: 0,
            regressions: 0,
            regression_streak: 0,
            max_regression_streak: if max_regression_streak == 0 {
                1
            } else {
                max_regression_streak
            },
            min_samples,
            margin_bps: if margin_bps > BPS_DENOM {
                BPS_DENOM
            } else {
                margin_bps
            },
            auto_killed: false,
        }
    }

    /// Resets all accumulated telemetry and clears the `auto_killed` latch.
    pub fn reset(&mut self) {
        *self = Self::with_config(
            self.min_samples,
            self.margin_bps,
            self.max_regression_streak,
        );
    }

    /// Records a paired `u32` microsecond sample. Returns `true` if the pair
    /// counted as a regression.
    #[inline]
    pub fn record_pair(
        &mut self,
        stock_us: u32,
        soma_us: u32,
        stock_dropped: bool,
        soma_dropped: bool,
    ) -> bool {
        self.record_pair_u128(
            stock_us as u128,
            soma_us as u128,
            stock_dropped,
            soma_dropped,
        )
    }

    /// Records a paired `u128` microsecond sample with saturating accumulation.
    /// Returns `true` if the pair counted as a regression.
    pub fn record_pair_u128(
        &mut self,
        stock_us: u128,
        soma_us: u128,
        stock_dropped: bool,
        soma_dropped: bool,
    ) -> bool {
        self.paired_samples = self.paired_samples.saturating_add(1);
        self.stock_total_us = self.stock_total_us.saturating_add(stock_us);
        self.soma_total_us = self.soma_total_us.saturating_add(soma_us);
        if stock_dropped {
            self.stock_dropped = self.stock_dropped.saturating_add(1);
        }
        if soma_dropped {
            self.soma_dropped = self.soma_dropped.saturating_add(1);
        }

        let jank_violation = soma_dropped && !stock_dropped;
        if jank_violation {
            self.jank_violations = self.jank_violations.saturating_add(1);
        }

        let is_regression = jank_violation || soma_us > stock_us;
        if is_regression {
            self.regressions = self.regressions.saturating_add(1);
            self.regression_streak = self.regression_streak.saturating_add(1);
            if self.regression_streak >= self.max_regression_streak {
                self.auto_killed = true;
            }
        } else {
            self.regression_streak = 0;
        }
        is_regression
    }

    /// Returns `true` if cumulative totals satisfy the configured exact `u128`
    /// improvement margin (`margin_bps`) and minimum sample floor.
    #[inline]
    pub const fn margin_ok(&self) -> bool {
        if self.paired_samples < self.min_samples {
            return false;
        }
        if self.stock_total_us == 0 {
            return self.soma_total_us == 0 && self.margin_bps == 0;
        }
        check_magnitude_margin(self.stock_total_us, self.soma_total_us, self.margin_bps)
    }

    /// Returns `true` iff the gate has sufficient samples, zero jank violations,
    /// is not auto-killed, and satisfies the exact `u128` magnitude margin.
    #[inline]
    pub const fn passes_gate(&self) -> bool {
        !self.auto_killed && self.jank_violations == 0 && self.margin_ok()
    }

    /// Enforces auto-kill fail-closed reversion: if `auto_killed` is latched,
    /// forces `*switch = AdvisorySwitch::Off` and returns `true` if it changed.
    #[inline]
    pub fn enforce_switch(&self, switch: &mut AdvisorySwitch) -> bool {
        if self.auto_killed && *switch != AdvisorySwitch::Off {
            *switch = AdvisorySwitch::Off;
            true
        } else {
            false
        }
    }

    #[inline]
    pub const fn paired_samples(&self) -> u64 {
        self.paired_samples
    }

    #[inline]
    pub const fn stock_total_us(&self) -> u128 {
        self.stock_total_us
    }

    #[inline]
    pub const fn soma_total_us(&self) -> u128 {
        self.soma_total_us
    }

    #[inline]
    pub const fn stock_dropped(&self) -> u64 {
        self.stock_dropped
    }

    #[inline]
    pub const fn soma_dropped(&self) -> u64 {
        self.soma_dropped
    }

    #[inline]
    pub const fn jank_violations(&self) -> u64 {
        self.jank_violations
    }

    #[inline]
    pub const fn regressions(&self) -> u64 {
        self.regressions
    }

    #[inline]
    pub const fn regression_streak(&self) -> u32 {
        self.regression_streak
    }

    #[inline]
    pub const fn auto_killed(&self) -> bool {
        self.auto_killed
    }
}

impl Default for O2FrameShadowGate {
    fn default() -> Self {
        Self::new()
    }
}

/// Output of one [`FrameBudgetPredictor::update`] step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaceAdvice {
    /// Predicted next frame duration in microseconds.
    pub predicted_us: u32,
    /// Current EWMA frame duration in microseconds (`ewma_q8 >> 8`).
    pub ewma_us: u32,
    /// Current burst slope in microseconds per frame (`slope_q8 >> 8`).
    pub slope_us: i32,
    /// `true` iff a proactive `GlassQuality` step-down is recommended **before**
    /// a missed VSync deadline.
    pub recommend_step_down: bool,
}

/// Lightweight integer Q8 predictive frame-budget estimator (zero float, zero heap).
///
/// Tracks an exponentially weighted moving average (`ewma_q8`) and burst slope
/// (`slope_q8`) of frame durations. Recommends a proactive step-down only when:
/// 1. The current frame has **not** already missed `budget_us` (proactive, not reactive).
/// 2. Frame duration has been rising for at least `min_rising_streak` consecutive frames.
/// 3. The positive burst slope is non-zero.
/// 4. `predicted_us` strictly exceeds `budget_us * overrun_threshold_pct / 100`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameBudgetPredictor {
    ewma_q8: u64,
    slope_q8: i64,
    prev_us: u32,
    rising_streak: u8,
    min_rising_streak: u8,
    ewma_alpha_q8: u32,
    slope_alpha_q8: u32,
    burst_gain_q8: u32,
    overrun_threshold_pct: u32,
    initialized: bool,
}

impl FrameBudgetPredictor {
    /// Creates a new predictor with balanced Q8 defaults.
    pub const fn new() -> Self {
        Self::with_params(
            DEFAULT_EWMA_ALPHA_Q8,
            DEFAULT_SLOPE_ALPHA_Q8,
            DEFAULT_BURST_GAIN_Q8,
            DEFAULT_OVERRUN_THRESHOLD_PCT,
            DEFAULT_MIN_RISING_STREAK,
        )
    }

    /// Creates a predictor with explicit Q8 parameters (clamped safely).
    pub const fn with_params(
        ewma_alpha_q8: u32,
        slope_alpha_q8: u32,
        burst_gain_q8: u32,
        overrun_threshold_pct: u32,
        min_rising_streak: u8,
    ) -> Self {
        let ewma_alpha = if ewma_alpha_q8 == 0 {
            1
        } else if ewma_alpha_q8 > Q8_ONE {
            Q8_ONE
        } else {
            ewma_alpha_q8
        };
        let slope_alpha = if slope_alpha_q8 == 0 {
            1
        } else if slope_alpha_q8 > Q8_ONE {
            Q8_ONE
        } else {
            slope_alpha_q8
        };
        let threshold = if overrun_threshold_pct == 0 {
            1
        } else if overrun_threshold_pct > 100 {
            100
        } else {
            overrun_threshold_pct
        };
        Self {
            ewma_q8: 0,
            slope_q8: 0,
            prev_us: 0,
            rising_streak: 0,
            min_rising_streak: if min_rising_streak == 0 {
                1
            } else {
                min_rising_streak
            },
            ewma_alpha_q8: ewma_alpha,
            slope_alpha_q8: slope_alpha,
            burst_gain_q8,
            overrun_threshold_pct: threshold,
            initialized: false,
        }
    }

    /// Clears dynamic filter state while keeping tuning parameters intact.
    pub fn reset_state(&mut self) {
        self.ewma_q8 = 0;
        self.slope_q8 = 0;
        self.prev_us = 0;
        self.rising_streak = 0;
        self.initialized = false;
    }

    /// Current EWMA estimate in microseconds.
    #[inline]
    pub const fn ewma_us(&self) -> u32 {
        let v = self.ewma_q8 >> Q8_SHIFT;
        if v > u32::MAX as u64 {
            u32::MAX
        } else {
            v as u32
        }
    }

    /// Current smoothed burst slope in microseconds per frame.
    #[inline]
    pub const fn slope_us(&self) -> i32 {
        let v = self.slope_q8 >> Q8_SHIFT;
        if v > i32::MAX as i64 {
            i32::MAX
        } else if v < i32::MIN as i64 {
            i32::MIN
        } else {
            v as i32
        }
    }

    /// Updates the estimator with a completed frame duration and returns the
    /// next-frame prediction and proactive step-down recommendation.
    pub fn update(&mut self, duration_us: u32, budget_us: u32) -> PaceAdvice {
        let dur_q8 = (duration_us as u64) << Q8_SHIFT;

        if !self.initialized {
            self.ewma_q8 = dur_q8;
            self.slope_q8 = 0;
            self.prev_us = duration_us;
            self.rising_streak = 0;
            self.initialized = true;
            return PaceAdvice {
                predicted_us: duration_us,
                ewma_us: duration_us,
                slope_us: 0,
                recommend_step_down: false,
            };
        }

        // Track consecutive rising frames to ignore isolated 1-frame jitter spikes.
        if duration_us > self.prev_us {
            self.rising_streak = self.rising_streak.saturating_add(1);
        } else {
            self.rising_streak = 0;
        }

        // Update EWMA in Q8 using i128 intermediates (zero overflow).
        let diff = dur_q8 as i128 - self.ewma_q8 as i128;
        let next_ewma = (self.ewma_q8 as i128 + (diff * self.ewma_alpha_q8 as i128) / Q8_ONE as i128)
            .clamp(0, u64::MAX as i128) as u64;

        // Update burst slope EWMA in Q8.
        let delta_q8 = ((duration_us as i64 - self.prev_us as i64) as i128) << Q8_SHIFT;
        let slope_diff = delta_q8 - self.slope_q8 as i128;
        let next_slope = (self.slope_q8 as i128
            + (slope_diff * self.slope_alpha_q8 as i128) / Q8_ONE as i128)
            .clamp(i64::MIN as i128, i64::MAX as i128) as i64;

        // Only add upward pressure from positive burst slopes.
        let burst_q8: u128 = if next_slope > 0 {
            ((next_slope as u128) * (self.burst_gain_q8 as u128)) >> Q8_SHIFT
        } else {
            0
        };
        let pred_q8 = (next_ewma as u128).saturating_add(burst_q8);
        let pred_u64 = pred_q8 >> Q8_SHIFT;
        let predicted_us = if pred_u64 > u32::MAX as u128 {
            u32::MAX
        } else {
            pred_u64 as u32
        };

        self.ewma_q8 = next_ewma;
        self.slope_q8 = next_slope;
        self.prev_us = duration_us;

        let threshold_us = ((budget_us as u64) * (self.overrun_threshold_pct as u64)) / 100;
        let recommend_step_down = budget_us > 0
            && duration_us <= budget_us
            && next_slope > 0
            && self.rising_streak >= self.min_rising_streak
            && (predicted_us as u64) > threshold_us;

        PaceAdvice {
            predicted_us,
            ewma_us: self.ewma_us(),
            slope_us: self.slope_us(),
            recommend_step_down,
        }
    }
}

impl Default for FrameBudgetPredictor {
    fn default() -> Self {
        Self::new()
    }
}

/// Combined fail-closed hook state embedded by `FramePacer`.
///
/// Defaults to [`AdvisorySwitch::Off`]; when `Off`, callers take a single
/// predictable branch and mutate zero fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SomaPaceHook {
    switch: AdvisorySwitch,
    last_mode_byte: u8,
    predictor: FrameBudgetPredictor,
    gate: O2FrameShadowGate,
    has_pending: bool,
    pending_predicted_us: u32,
    pending_step_down: bool,
    shadow_evaluations: u64,
    true_positives: u64,
    false_positives: u64,
    true_negatives: u64,
    false_negatives: u64,
    abs_err_sum_us: u128,
}

impl SomaPaceHook {
    /// Creates a new hook defaulting to [`AdvisorySwitch::Off`].
    pub const fn new() -> Self {
        Self {
            switch: AdvisorySwitch::Off,
            last_mode_byte: 0,
            predictor: FrameBudgetPredictor::new(),
            gate: O2FrameShadowGate::new(),
            has_pending: false,
            pending_predicted_us: 0,
            pending_step_down: false,
            shadow_evaluations: 0,
            true_positives: 0,
            false_positives: 0,
            true_negatives: 0,
            false_negatives: 0,
            abs_err_sum_us: 0,
        }
    }

    /// Raw advisory mode byte (`0 = Off, 1 = Shadow, 2 = On`).
    #[inline]
    pub const fn mode_byte(&self) -> u8 {
        self.switch.as_u8()
    }

    /// Active [`AdvisorySwitch`].
    #[inline]
    pub const fn switch(&self) -> AdvisorySwitch {
        self.switch
    }

    /// Sets mode using fail-closed byte decoding, immediately enforcing any
    /// latched auto-kill state and clearing stale predictor/pending state on
    /// any transition into or out of [`AdvisorySwitch::Off`].
    #[inline]
    pub fn set_mode_byte(&mut self, mode: u8) -> u8 {
        let prev_switch_active = self.switch.is_active();
        self.switch = AdvisorySwitch::from_u8(mode);
        self.gate.enforce_switch(&mut self.switch);
        let next = self.switch.as_u8();
        if next == 0 {
            if self.last_mode_byte != 0 || prev_switch_active || self.has_pending {
                self.reset_predictor();
            }
        } else if self.last_mode_byte == 0 || !prev_switch_active {
            self.reset_predictor();
        }
        self.last_mode_byte = next;
        next
    }

    /// Clears dynamic predictor and pending counterfactual state while
    /// preserving the mode and any latched auto-kill guard.
    pub fn reset_predictor(&mut self) {
        self.predictor.reset_state();
        self.has_pending = false;
        self.pending_predicted_us = 0;
        self.pending_step_down = false;
    }

    /// Resets the shadow gate (clears `auto_killed`), predictor/pending state,
    /// and counterfactual counters.
    pub fn reset_gate(&mut self) {
        self.gate.reset();
        self.reset_predictor();
        self.shadow_evaluations = 0;
        self.true_positives = 0;
        self.false_positives = 0;
        self.true_negatives = 0;
        self.false_negatives = 0;
        self.abs_err_sum_us = 0;
    }

    /// Enforces auto-kill reversion on the embedded switch. Returns `true` if
    /// the switch reverted to `Off` (also wiping stale predictor/pending state).
    #[inline]
    pub fn enforce_switch(&mut self) -> bool {
        let reverted = self.gate.enforce_switch(&mut self.switch);
        if reverted {
            self.reset_predictor();
            self.last_mode_byte = AdvisorySwitch::Off.as_u8();
        }
        reverted
    }

    /// Records a paired `stock` vs `soma` outcome into the shadow gate and
    /// immediately enforces auto-kill reversion. Returns `true` if reverted.
    #[inline]
    pub fn record_paired(
        &mut self,
        stock_us: u32,
        soma_us: u32,
        stock_dropped: bool,
        soma_dropped: bool,
    ) -> bool {
        self.gate
            .record_pair(stock_us, soma_us, stock_dropped, soma_dropped);
        self.enforce_switch()
    }

    /// Observes one completed frame when the hook is `Shadow` or `On`.
    ///
    /// Returns `true` iff the switch is `On`, not auto-killed, and the
    /// predictor recommends a proactive `GlassQuality` step-down before a
    /// missed VSync deadline.
    pub fn observe_frame(&mut self, duration_us: u32, budget_us: u32) -> bool {
        let mode = self.switch.as_u8();
        if mode == 0 {
            if self.last_mode_byte != 0 {
                self.reset_predictor();
                self.last_mode_byte = 0;
            }
            return false;
        }
        if self.gate.enforce_switch(&mut self.switch) {
            self.reset_predictor();
            self.last_mode_byte = 0;
            return false;
        }
        if self.last_mode_byte == 0 {
            self.reset_predictor();
        }
        self.last_mode_byte = mode;

        // Score the previous frame's counterfactual prediction against reality.
        if self.has_pending {
            let realized_overrun = duration_us > budget_us;
            self.shadow_evaluations = self.shadow_evaluations.saturating_add(1);
            match (self.pending_step_down, realized_overrun) {
                (true, true) => self.true_positives = self.true_positives.saturating_add(1),
                (true, false) => self.false_positives = self.false_positives.saturating_add(1),
                (false, false) => self.true_negatives = self.true_negatives.saturating_add(1),
                (false, true) => self.false_negatives = self.false_negatives.saturating_add(1),
            }
            let err = if duration_us >= self.pending_predicted_us {
                duration_us - self.pending_predicted_us
            } else {
                self.pending_predicted_us - duration_us
            };
            self.abs_err_sum_us = self.abs_err_sum_us.saturating_add(err as u128);
        }

        let advice = self.predictor.update(duration_us, budget_us);
        self.has_pending = true;
        self.pending_predicted_us = advice.predicted_us;
        self.pending_step_down = advice.recommend_step_down;

        self.switch == AdvisorySwitch::On && advice.recommend_step_down
    }

    #[inline]
    pub const fn gate(&self) -> &O2FrameShadowGate {
        &self.gate
    }

    #[inline]
    pub const fn predictor(&self) -> &FrameBudgetPredictor {
        &self.predictor
    }

    #[inline]
    pub const fn shadow_evaluations(&self) -> u64 {
        self.shadow_evaluations
    }

    #[inline]
    pub const fn pending_predicted_us(&self) -> u32 {
        self.pending_predicted_us
    }

    #[inline]
    pub const fn pending_step_down(&self) -> bool {
        self.pending_step_down
    }

    /// `(true_positives, false_positives, true_negatives, false_negatives)`.
    #[inline]
    pub const fn confusion_counts(&self) -> (u64, u64, u64, u64) {
        (
            self.true_positives,
            self.false_positives,
            self.true_negatives,
            self.false_negatives,
        )
    }

    #[inline]
    pub const fn abs_err_sum_us(&self) -> u128 {
        self.abs_err_sum_us
    }
}

impl Default for SomaPaceHook {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn advisory_switch_defaults_off_and_fails_closed() {
        assert_eq!(AdvisorySwitch::default(), AdvisorySwitch::Off);
        assert_eq!(AdvisorySwitch::from_u8(0), AdvisorySwitch::Off);
        assert_eq!(AdvisorySwitch::from_u8(1), AdvisorySwitch::Shadow);
        assert_eq!(AdvisorySwitch::from_u8(2), AdvisorySwitch::On);
        for invalid in 3u8..=255 {
            assert_eq!(AdvisorySwitch::from_u8(invalid), AdvisorySwitch::Off);
        }
        assert!(!AdvisorySwitch::Off.is_active());
        assert!(AdvisorySwitch::Shadow.is_active());
        assert!(AdvisorySwitch::Shadow.is_shadow());
        assert!(AdvisorySwitch::On.is_active());
        assert!(AdvisorySwitch::On.is_on());
    }

    #[test]
    fn exact_u128_magnitude_margin_handles_extreme_values() {
        // Basic margin checks (500 bps = 5%).
        assert!(check_magnitude_margin(1000, 950, 500));
        assert!(!check_magnitude_margin(1000, 951, 500));
        assert!(check_magnitude_margin(1000, 1000, 0));
        assert!(!check_magnitude_margin(1000, 1001, 0));

        // 100% margin requires soma == 0; values > 10_000 clamp to 10_000.
        assert!(check_magnitude_margin(123, 0, 10_000));
        assert!(!check_magnitude_margin(123, 1, 10_000));
        assert!(!check_magnitude_margin(123, 1, u32::MAX));

        // Overflow torture: values that would overflow `val * 10_000` in u128!
        let max = u128::MAX;
        assert!(check_magnitude_margin(max, max, 0));
        assert!(!check_magnitude_margin(max - 1, max, 0));
        assert!(check_magnitude_margin(max, max - 1, 0));
        assert!(!check_magnitude_margin(max, max, 1));
        assert!(check_magnitude_margin(max, max / 2, 5_000));
        // Exact LSB boundary near u128::MAX computed directly without mental mod math.
        let rem = max % 100;
        assert_eq!(rem, 55);
        let floor_99pct = (max / 100) * 99 + (rem * 99) / 100;
        assert!(check_magnitude_margin(max, floor_99pct, 100));
        assert!(!check_magnitude_margin(max, floor_99pct + 1, 100));
        // Double-check 192-bit widening multiply carries directly.
        assert_eq!(mul_u128_u32_wide(max, 1), (max, 0));
        assert_eq!(mul_u128_u32_wide(max, 2), (max - 1, 1));
        assert_eq!(
            mul_u128_u32_wide(max, BPS_DENOM),
            (max.wrapping_mul(BPS_DENOM as u128), (BPS_DENOM - 1) as u64)
        );

        // Gate saturating u128 totals never wrap or panic.
        let mut gate = O2FrameShadowGate::with_config(1, 0, 4);
        gate.record_pair_u128(u128::MAX - 2, u128::MAX - 2, false, false);
        gate.record_pair_u128(100, 100, false, false);
        assert_eq!(gate.stock_total_us(), u128::MAX);
        assert_eq!(gate.soma_total_us(), u128::MAX);
        assert!(gate.passes_gate());
    }

    #[test]
    fn shadow_gate_tracks_jank_and_auto_kills_on_regression_streak() {
        let mut gate = O2FrameShadowGate::with_config(4, 200, 3); // 2% margin, kill at 3 streak
        let mut sw = AdvisorySwitch::On;

        // 4 winning pairs (soma faster by >2%).
        for _ in 0..4 {
            assert!(!gate.record_pair(10_000, 9_500, false, false));
        }
        assert!(gate.passes_gate());
        assert!(!gate.enforce_switch(&mut sw));
        assert_eq!(sw, AdvisorySwitch::On);

        // 2 consecutive regressions reset when a win arrives.
        assert!(gate.record_pair(10_000, 10_500, false, false));
        assert!(gate.record_pair(10_000, 10_200, false, false));
        assert_eq!(gate.regression_streak(), 2);
        assert!(!gate.auto_killed());
        assert!(!gate.record_pair(10_000, 9_000, false, false));
        assert_eq!(gate.regression_streak(), 0);

        // 3 consecutive regressions including a jank violation trigger auto-kill.
        assert!(gate.record_pair(10_000, 10_100, false, false));
        assert!(gate.record_pair(10_000, 10_100, false, false));
        assert!(gate.record_pair(16_000, 17_000, false, true)); // jank violation!
        assert_eq!(gate.jank_violations(), 1);
        assert!(gate.auto_killed());
        assert!(!gate.passes_gate());
        assert!(gate.enforce_switch(&mut sw));
        assert_eq!(sw, AdvisorySwitch::Off);

        // Calling enforce_switch again is idempotent.
        assert!(!gate.enforce_switch(&mut sw));
        assert_eq!(sw, AdvisorySwitch::Off);

        // Reset clears auto-kill and counters.
        gate.reset();
        assert!(!gate.auto_killed());
        assert_eq!(gate.paired_samples(), 0);
        assert_eq!(gate.jank_violations(), 0);
    }

    #[test]
    fn predictor_warns_only_before_missed_deadline_and_ignores_single_spike() {
        let budget = 16_667u32; // 60 Hz
        let mut pred = FrameBudgetPredictor::new();

        // Steady calm desktop: never recommends step-down.
        for _ in 0..20 {
            let a = pred.update(6_000, budget);
            assert!(!a.recommend_step_down);
        }

        // Single isolated spike after calm frames must NOT trigger (rising_streak == 1).
        let spike = pred.update(16_000, budget);
        assert!(!spike.recommend_step_down);
        let calm_again = pred.update(6_000, budget);
        assert!(!calm_again.recommend_step_down);

        // Rising burst ramp approaching 60 Hz deadline (still <= budget_us).
        pred.reset_state();
        let _ = pred.update(8_000, budget);
        let _ = pred.update(12_000, budget);
        let a3 = pred.update(16_000, budget);
        assert!(a3.slope_us > 0);
        assert!(a3.predicted_us > (budget * 95) / 100);
        assert!(a3.recommend_step_down);

        // Once frame already misses deadline (> budget_us), proactive flag is false.
        let late = pred.update(18_000, budget);
        assert!(!late.recommend_step_down);
    }

    #[test]
    fn hook_off_is_inert_and_shadow_records_confusion_matrix() {
        let budget = 16_667u32;
        let mut hook = SomaPaceHook::new();
        assert_eq!(hook.mode_byte(), 0);
        assert!(!hook.observe_frame(16_000, budget));
        assert_eq!(hook.shadow_evaluations(), 0);

        // Invalid byte fails closed to Off.
        assert_eq!(hook.set_mode_byte(99), 0);
        assert!(!hook.observe_frame(16_000, budget));

        // Shadow tracks counterfactual prediction vs realized overrun.
        assert_eq!(hook.set_mode_byte(1), 1);
        assert!(!hook.observe_frame(8_000, budget));
        assert!(!hook.observe_frame(12_000, budget));
        assert!(!hook.observe_frame(16_000, budget)); // predicts step-down, returns false in Shadow
        assert!(hook.pending_step_down());
        assert!(!hook.observe_frame(19_000, budget)); // realized overrun => true positive!
        let (tp, fp, tn, fn_cnt) = hook.confusion_counts();
        assert_eq!(tp, 1);
        assert_eq!(fp, 0);
        assert_eq!(tn, 2);
        assert_eq!(fn_cnt, 0);
        assert_eq!(hook.shadow_evaluations(), 3);
        assert!(hook.abs_err_sum_us() > 0);
    }

    #[test]
    fn shadow_off_shadow_transition_clears_stale_predictor_and_pending() {
        let budget = 16_667u32;
        let mut hook = SomaPaceHook::new();

        // Warm up predictor and pending state in Shadow with a low rising pair.
        assert_eq!(hook.set_mode_byte(1), 1);
        assert!(!hook.observe_frame(4_000, budget));
        assert!(!hook.observe_frame(6_000, budget));
        assert!(hook.has_pending);
        assert!(hook.predictor.initialized);
        assert!(hook.predictor.slope_us() > 0);
        assert_eq!(hook.shadow_evaluations(), 1);

        // Leaving Shadow -> Off must immediately wipe predictor and pending state.
        assert_eq!(hook.set_mode_byte(0), 0);
        assert!(!hook.has_pending);
        assert_eq!(hook.pending_predicted_us(), 0);
        assert!(!hook.pending_step_down());
        assert!(!hook.predictor.initialized);
        assert_eq!(hook.predictor.ewma_us(), 0);
        assert_eq!(hook.predictor.slope_us(), 0);

        // Re-entering Shadow and observing a much larger frame must NOT produce
        // a bogus positive delta_q8 slope, false step-down, or stale evaluation.
        assert_eq!(hook.set_mode_byte(1), 1);
        assert!(!hook.observe_frame(16_000, budget));
        assert_eq!(hook.predictor.ewma_us(), 16_000);
        assert_eq!(hook.predictor.slope_us(), 0);
        assert_eq!(hook.pending_predicted_us(), 16_000);
        assert!(!hook.pending_step_down());
        assert_eq!(hook.shadow_evaluations(), 1);

        // Same invariant if Off happens via auto-kill instead of set_mode_byte.
        assert!(!hook.observe_frame(16_500, budget));
        assert!(hook.has_pending);
        assert!(hook.predictor.slope_us() > 0);
        for _ in 0..7 {
            assert!(!hook.record_paired(10_000, 11_000, false, false));
        }
        assert!(hook.record_paired(10_000, 11_000, false, false));
        assert_eq!(hook.mode_byte(), 0);
        assert!(!hook.has_pending);
        assert!(!hook.predictor.initialized);
        assert_eq!(hook.predictor.slope_us(), 0);
    }

    #[test]
    fn direct_switch_toggle_through_off_resets_on_next_observe() {
        let budget = 16_667u32;
        let mut hook = SomaPaceHook::new();

        assert_eq!(hook.set_mode_byte(1), 1);
        assert!(!hook.observe_frame(4_000, budget));
        assert!(!hook.observe_frame(6_000, budget));
        assert!(hook.has_pending);
        assert!(hook.predictor.slope_us() > 0);

        // Simulate direct field transition to Off bypassing set_mode_byte.
        hook.switch = AdvisorySwitch::Off;
        assert!(!hook.observe_frame(16_000, budget));
        assert!(!hook.has_pending);
        assert!(!hook.predictor.initialized);
        assert_eq!(hook.predictor.slope_us(), 0);

        // Now re-enter Shadow directly and confirm clean baseline (no bogus delta_q8).
        hook.switch = AdvisorySwitch::Shadow;
        assert!(!hook.observe_frame(16_000, budget));
        assert_eq!(hook.predictor.ewma_us(), 16_000);
        assert_eq!(hook.predictor.slope_us(), 0);
        assert!(!hook.pending_step_down());
        assert_eq!(hook.shadow_evaluations(), 1);
    }

    #[test]
    fn reset_gate_clears_has_pending_and_predictor() {
        let budget = 16_667u32;
        let mut hook = SomaPaceHook::new();
        assert_eq!(hook.set_mode_byte(1), 1);
        assert!(!hook.observe_frame(8_000, budget));
        assert!(!hook.observe_frame(12_000, budget));
        assert!(!hook.observe_frame(16_000, budget));
        assert!(hook.has_pending);
        assert!(hook.pending_step_down());
        assert!(hook.predictor.initialized);
        assert!(hook.predictor.slope_us() > 0);
        assert!(hook.shadow_evaluations() > 0);

        hook.reset_gate();
        assert!(!hook.has_pending);
        assert_eq!(hook.pending_predicted_us(), 0);
        assert!(!hook.pending_step_down());
        assert!(!hook.predictor.initialized);
        assert_eq!(hook.predictor.ewma_us(), 0);
        assert_eq!(hook.predictor.slope_us(), 0);
        assert_eq!(hook.shadow_evaluations(), 0);
        assert_eq!(hook.confusion_counts(), (0, 0, 0, 0));
        assert_eq!(hook.abs_err_sum_us(), 0);

        // First frame after reset_gate initializes cleanly with zero slope.
        assert!(!hook.observe_frame(16_000, budget));
        assert_eq!(hook.predictor.ewma_us(), 16_000);
        assert_eq!(hook.predictor.slope_us(), 0);
        assert_eq!(hook.shadow_evaluations(), 0);
    }

    #[test]
    fn micro_bench_off_mode_fast_path() {
        let mut hook = SomaPaceHook::new();
        let start = Instant::now();
        let mut hits = 0u64;
        for i in 0..1_000_000u32 {
            if black_box(hook.observe_frame(black_box(6_000 + (i & 1023)), black_box(16_667))) {
                hits += 1;
            }
        }
        let elapsed = start.elapsed();
        assert_eq!(hits, 0);
        assert_eq!(hook.shadow_evaluations(), 0);
        // Sanity ceiling so test catches accidental heavy work on the Off path.
        assert!(
            elapsed.as_millis() < 500,
            "Off fast path too slow: {elapsed:?}"
        );
    }
}
