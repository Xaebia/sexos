// SPDX-License-Identifier: GPL-3.0-only
//! Trust-region online drift and surprise clamp (`HomeostasisGuard`).
//!
//! Pure `#![no_std]` + `#![forbid(unsafe_code)]` safety governor tracking rolling
//! surprise EWMA, consecutive instability ticks, cumulative L2 drift, and rollback
//! recommendations to prevent runaway plasticity or unstable `.craft` updates.

/// Default EWMA smoothing factor for incoming surprise values.
pub const DEFAULT_EWMA_ALPHA: f32 = 0.25;
/// Default surprise threshold above which updates are damped (`1.0` in Q16.16 = `65_536`).
pub const DEFAULT_DAMPEN_SURPRISE_THRESHOLD: f32 = 1.0;
/// Default surprise threshold signaling severe instability (`2.0` in Q16.16 = `131_072`).
pub const DEFAULT_ROLLBACK_SURPRISE_THRESHOLD: f32 = 2.0;
/// Default consecutive unstable ticks before escalating from `Dampen` to `Rollback`.
pub const DEFAULT_MAX_INSTABILITY_TICKS: u32 = 3;
/// Default per-update L2 trust-region ceiling on `.craft` / spectral deltas.
pub const DEFAULT_MAX_DELTA_L2: f32 = 4.0;
/// Default cumulative L2 drift budget before forcing rollback recommendation.
pub const DEFAULT_MAX_TOTAL_DRIFT_L2: f32 = 16.0;

/// Bit in [`sex_soma_abi::AdvisoryPolicySlot::flags`] indicating active damping.
pub const ADVISORY_FLAG_HOMEOSTASIS_DAMPEN: u32 = 1 << 24;
/// Bit in [`sex_soma_abi::AdvisoryPolicySlot::flags`] indicating rollback recommended.
pub const ADVISORY_FLAG_HOMEOSTASIS_ROLLBACK: u32 = 1 << 25;

/// Stability verdict emitted by [`HomeostasisGuard`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomeostasisAction {
    /// Surprise and cumulative drift are within the trust region; full updates allowed.
    Nominal = 0,
    /// Elevated surprise detected; scale down plasticity / `.craft` deltas.
    Dampen = 1,
    /// Sustained instability, non-finite signal, or drift budget exhausted; freeze & roll back.
    Rollback = 2,
}

impl HomeostasisAction {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Nominal),
            1 => Some(Self::Dampen),
            2 => Some(Self::Rollback),
            _ => None,
        }
    }

    #[inline]
    pub const fn advisory_flag(self) -> u32 {
        match self {
            Self::Nominal => 0,
            Self::Dampen => ADVISORY_FLAG_HOMEOSTASIS_DAMPEN,
            Self::Rollback => ADVISORY_FLAG_HOMEOSTASIS_ROLLBACK,
        }
    }
}

/// Trust-region thresholds governing [`HomeostasisGuard`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HomeostasisPolicy {
    pub ewma_alpha: f32,
    pub dampen_surprise_threshold: f32,
    pub rollback_surprise_threshold: f32,
    pub max_instability_ticks: u32,
    pub max_delta_l2: f32,
    pub max_total_drift_l2: f32,
}

impl Default for HomeostasisPolicy {
    fn default() -> Self {
        Self {
            ewma_alpha: DEFAULT_EWMA_ALPHA,
            dampen_surprise_threshold: DEFAULT_DAMPEN_SURPRISE_THRESHOLD,
            rollback_surprise_threshold: DEFAULT_ROLLBACK_SURPRISE_THRESHOLD,
            max_instability_ticks: DEFAULT_MAX_INSTABILITY_TICKS,
            max_delta_l2: DEFAULT_MAX_DELTA_L2,
            max_total_drift_l2: DEFAULT_MAX_TOTAL_DRIFT_L2,
        }
    }
}

/// Decision and telemetry snapshot produced by [`HomeostasisGuard::observe_surprise`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HomeostasisVerdict {
    pub action: HomeostasisAction,
    pub ewma_surprise: f32,
    pub consecutive_instability_ticks: u32,
    pub delta_scale: f32,
    pub cumulative_drift_l2: f32,
}

/// Stateful online trust-region governor guarding `SomaDaemon` plasticity and `.craft` updates.
#[derive(Clone, Debug, PartialEq)]
pub struct HomeostasisGuard {
    policy: HomeostasisPolicy,
    ewma_surprise: f32,
    consecutive_instability_ticks: u32,
    cumulative_drift_l2: f32,
    last_action: HomeostasisAction,
    total_ticks: u64,
    dampen_count: u64,
    rollback_recommendations: u64,
}

impl Default for HomeostasisGuard {
    fn default() -> Self {
        Self::new(HomeostasisPolicy::default())
    }
}

impl HomeostasisGuard {
    /// Create a new [`HomeostasisGuard`] configured with `policy`.
    pub fn new(policy: HomeostasisPolicy) -> Self {
        let ewma_alpha = if policy.ewma_alpha.is_finite() {
            policy.ewma_alpha.clamp(0.01, 1.0)
        } else {
            DEFAULT_EWMA_ALPHA
        };
        let dampen = if policy.dampen_surprise_threshold.is_finite() {
            policy.dampen_surprise_threshold.max(0.0)
        } else {
            DEFAULT_DAMPEN_SURPRISE_THRESHOLD
        };
        let rollback = if policy.rollback_surprise_threshold.is_finite() {
            policy.rollback_surprise_threshold.max(dampen)
        } else {
            DEFAULT_ROLLBACK_SURPRISE_THRESHOLD.max(dampen)
        };
        let max_delta_l2 = if policy.max_delta_l2.is_finite() {
            policy.max_delta_l2.max(0.0)
        } else {
            DEFAULT_MAX_DELTA_L2
        };
        let max_total_drift_l2 = if policy.max_total_drift_l2.is_finite() {
            policy.max_total_drift_l2.max(0.0)
        } else {
            DEFAULT_MAX_TOTAL_DRIFT_L2
        };
        let sanitized = HomeostasisPolicy {
            ewma_alpha,
            dampen_surprise_threshold: dampen,
            rollback_surprise_threshold: rollback,
            max_instability_ticks: policy.max_instability_ticks.max(1),
            max_delta_l2,
            max_total_drift_l2,
        };
        Self {
            policy: sanitized,
            ewma_surprise: 0.0,
            consecutive_instability_ticks: 0,
            cumulative_drift_l2: 0.0,
            last_action: HomeostasisAction::Nominal,
            total_ticks: 0,
            dampen_count: 0,
            rollback_recommendations: 0,
        }
    }

    #[inline]
    pub const fn policy(&self) -> HomeostasisPolicy {
        self.policy
    }

    #[inline]
    pub const fn ewma_surprise(&self) -> f32 {
        self.ewma_surprise
    }

    #[inline]
    pub const fn consecutive_instability_ticks(&self) -> u32 {
        self.consecutive_instability_ticks
    }

    #[inline]
    pub const fn cumulative_drift_l2(&self) -> f32 {
        self.cumulative_drift_l2
    }

    #[inline]
    pub const fn last_action(&self) -> HomeostasisAction {
        self.last_action
    }

    #[inline]
    pub const fn total_ticks(&self) -> u64 {
        self.total_ticks
    }

    #[inline]
    pub const fn dampen_count(&self) -> u64 {
        self.dampen_count
    }

    #[inline]
    pub const fn rollback_recommendations(&self) -> u64 {
        self.rollback_recommendations
    }

    /// Observe a floating-point surprise scalar and update EWMA + instability counters.
    ///
    /// Non-finite inputs never poison internal state and immediately recommend
    /// [`HomeostasisAction::Rollback`].
    pub fn observe_surprise(&mut self, surprise: f32) -> HomeostasisVerdict {
        if !surprise.is_finite() {
            self.total_ticks = self.total_ticks.saturating_add(1);
            self.consecutive_instability_ticks =
                self.consecutive_instability_ticks.saturating_add(1);
            self.last_action = HomeostasisAction::Rollback;
            self.rollback_recommendations = self.rollback_recommendations.saturating_add(1);
            return HomeostasisVerdict {
                action: HomeostasisAction::Rollback,
                ewma_surprise: self.ewma_surprise,
                consecutive_instability_ticks: self.consecutive_instability_ticks,
                delta_scale: 0.0,
                cumulative_drift_l2: self.cumulative_drift_l2,
            };
        }

        let s = surprise.max(0.0);
        if self.total_ticks == 0 {
            self.ewma_surprise = s;
        } else {
            let a = self.policy.ewma_alpha;
            self.ewma_surprise = a * s + (1.0 - a) * self.ewma_surprise;
        }
        self.total_ticks = self.total_ticks.saturating_add(1);

        let drift_exceeded = self.cumulative_drift_l2 > self.policy.max_total_drift_l2;
        let severe = s >= self.policy.rollback_surprise_threshold
            || self.ewma_surprise >= self.policy.rollback_surprise_threshold
            || drift_exceeded;
        let elevated = s >= self.policy.dampen_surprise_threshold
            || self.ewma_surprise >= self.policy.dampen_surprise_threshold;

        let (action, delta_scale) = if severe {
            self.consecutive_instability_ticks =
                self.consecutive_instability_ticks.saturating_add(1);
            if self.consecutive_instability_ticks >= self.policy.max_instability_ticks
                || drift_exceeded
            {
                self.rollback_recommendations = self.rollback_recommendations.saturating_add(1);
                (HomeostasisAction::Rollback, 0.0)
            } else {
                self.dampen_count = self.dampen_count.saturating_add(1);
                (HomeostasisAction::Dampen, 0.25)
            }
        } else if elevated {
            self.consecutive_instability_ticks =
                self.consecutive_instability_ticks.saturating_add(1);
            if self.consecutive_instability_ticks >= self.policy.max_instability_ticks {
                self.rollback_recommendations = self.rollback_recommendations.saturating_add(1);
                (HomeostasisAction::Rollback, 0.0)
            } else {
                self.dampen_count = self.dampen_count.saturating_add(1);
                (HomeostasisAction::Dampen, 0.5)
            }
        } else {
            self.consecutive_instability_ticks = 0;
            (HomeostasisAction::Nominal, 1.0)
        };

        self.last_action = action;
        HomeostasisVerdict {
            action,
            ewma_surprise: self.ewma_surprise,
            consecutive_instability_ticks: self.consecutive_instability_ticks,
            delta_scale,
            cumulative_drift_l2: self.cumulative_drift_l2,
        }
    }

    /// Observe a fixed-point Q16.16 surprise scalar from a [`sex_soma_abi::SurpriseEvent`].
    #[inline]
    pub fn observe_surprise_q16(&mut self, surprise_q16: u32) -> HomeostasisVerdict {
        self.observe_surprise((surprise_q16 as f32) / 65_536.0)
    }

    /// Clamp a candidate delta/coefficient slice inside the active trust region and
    /// accumulate its applied L2 norm into `cumulative_drift_l2`.
    ///
    /// Returns `(applied_l2_norm, was_clipped)`. Accumulates in `f64` to avoid `f32`
    /// overflow on extreme finite inputs; non-finite inputs or overflowing norms/drifts
    /// fail closed by zeroing `coeffs` and triggering [`HomeostasisAction::Rollback`].
    pub fn clamp_delta_l2(&mut self, coeffs: &mut [f32]) -> (f32, bool) {
        let mut sq = 0.0_f64;
        for &v in coeffs.iter() {
            if !v.is_finite() {
                return self.fail_closed_clamp(coeffs);
            }
            let vd = v as f64;
            sq += vd * vd;
        }
        let raw_norm = sqrt_f64(sq);
        if !raw_norm.is_finite() {
            return self.fail_closed_clamp(coeffs);
        }
        if raw_norm == 0.0 {
            return (0.0, false);
        }

        let mut scale = match self.last_action {
            HomeostasisAction::Nominal => 1.0_f64,
            HomeostasisAction::Dampen => 0.5_f64,
            HomeostasisAction::Rollback => 0.0_f64,
        };

        let max_delta = self.policy.max_delta_l2 as f64;
        let max_total = self.policy.max_total_drift_l2 as f64;
        let cur_drift = self.cumulative_drift_l2 as f64;
        if !max_delta.is_finite() || !max_total.is_finite() || !cur_drift.is_finite() {
            return self.fail_closed_clamp(coeffs);
        }

        if self.last_action != HomeostasisAction::Rollback && raw_norm > max_delta {
            let l2_scale = max_delta / raw_norm;
            if l2_scale < scale {
                scale = l2_scale;
            }
        }

        let remaining = (max_total - cur_drift).max(0.0);
        if raw_norm * scale > remaining {
            scale = remaining / raw_norm;
            if remaining == 0.0 {
                self.last_action = HomeostasisAction::Rollback;
                self.rollback_recommendations = self.rollback_recommendations.saturating_add(1);
            }
        }

        if !scale.is_finite() || scale < 0.0 {
            return self.fail_closed_clamp(coeffs);
        }

        let applied_norm = (raw_norm * scale) as f32;
        let next_drift = self.cumulative_drift_l2 + applied_norm;
        if !applied_norm.is_finite() || !next_drift.is_finite() {
            return self.fail_closed_clamp(coeffs);
        }

        let clipped = scale < 1.0;
        if clipped {
            for v in coeffs.iter_mut() {
                let scaled = ((*v as f64) * scale) as f32;
                if !scaled.is_finite() {
                    return self.fail_closed_clamp(coeffs);
                }
                *v = scaled;
            }
        }
        self.cumulative_drift_l2 = next_drift;
        (applied_norm, clipped)
    }

    #[cold]
    fn fail_closed_clamp(&mut self, coeffs: &mut [f32]) -> (f32, bool) {
        coeffs.fill(0.0);
        self.last_action = HomeostasisAction::Rollback;
        self.consecutive_instability_ticks = self.consecutive_instability_ticks.saturating_add(1);
        self.rollback_recommendations = self.rollback_recommendations.saturating_add(1);
        (0.0, true)
    }

    /// Decay EWMA surprise and cumulative drift toward baseline after a verified pass.
    pub fn decay_on_verified_pass(&mut self, factor: f32) {
        let f = if factor.is_finite() {
            factor.clamp(0.0, 1.0)
        } else {
            0.5
        };
        self.ewma_surprise *= f;
        self.cumulative_drift_l2 *= f;
        if self.last_action != HomeostasisAction::Rollback
            && self.ewma_surprise < self.policy.dampen_surprise_threshold
        {
            self.consecutive_instability_ticks = 0;
            self.last_action = HomeostasisAction::Nominal;
        }
    }

    /// Reset transient EWMA, instability streak, and drift accumulator after an epoch rollback.
    pub fn reset_after_rollback(&mut self) {
        self.ewma_surprise = 0.0;
        self.consecutive_instability_ticks = 0;
        self.cumulative_drift_l2 = 0.0;
        self.last_action = HomeostasisAction::Nominal;
    }
}

/// Pure-Rust `#![no_std]` IEEE-754 `f64` square root (handles subnormals via scaling).
#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if !x.is_finite() {
        return f64::INFINITY;
    }
    let (xs, scale) = if x < 2.225_073_858_507_201_4e-308_f64 {
        const TWO_POW_54: f64 = 1.801_439_850_948_198_4e16;
        (x * (TWO_POW_54 * TWO_POW_54), 1.0 / TWO_POW_54)
    } else {
        (x, 1.0)
    };
    let mut g = f64::from_bits((xs.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..6 {
        g = 0.5 * (g + xs / g);
    }
    g * scale
}
