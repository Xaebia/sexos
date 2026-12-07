// SPDX-License-Identifier: GPL-3.0-only
//! Thermal, Fan-Curve, RAPL/SMU Power-Cap, and Battery Charge-Limit Governor.
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero external dependencies,
//! and pure integer arithmetic (`+soft-float` safe) for SexOS laptop platforms
//! such as the Alienware x17 R1 (Intel RAPL) and ASUS TUF A14 (AMD SMU).
//!
//! ## Subsystems
//! - [`PowerProfile`] + [`PlatformPreset`]: `Quiet`, `Balanced`, and
//!   `Performance` power caps for Intel RAPL (`pl1_mw`, `pl2_mw`, `tau_ms`)
//!   and AMD SMU (`stapm_mw`, `fast_ppt_mw`, `slow_ppt_mw`).
//! - [`FanCurveController`]: 6-point piecewise-linear integer interpolation
//!   (`temp_mc` -> `pwm_permille`), 3°C (`3_000 m°C`) cooling hysteresis to
//!   prevent fan hunting, mandatory non-zero fail-safe floor at or above
//!   `passive_trip_mc`, and emergency `1000 permille` full-blast override at or
//!   above `critical_trip_mc`.
//! - [`BatteryChargeGovernor`]: configurable charge stop limit (`Limit80`,
//!   `Limit85`, `Full100`, or `CustomPct(u8)` clamped to `50..=100`), `5%`
//!   recharge hysteresis (`start_charge_pct = stop_pct - 5`), AC-disconnect
//!   reset, and wear-reduction telemetry.
//! - [`SystemPowerGovernor`]: deterministic combined control step producing a
//!   [`PowerDirective`].

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

/// Millidegrees Celsius per whole degree Celsius.
pub const MC_PER_C: i32 = 1_000;

/// Number of control points in a [`FanCurveController`] curve.
pub const FAN_CURVE_POINTS: usize = 6;

/// Maximum fan PWM duty cycle in permille (`1000` = 100.0%).
pub const MAX_PWM_PERMILLE: u16 = 1_000;

/// Default cooling hysteresis in millidegrees Celsius (`3.0°C`).
pub const DEFAULT_HYSTERESIS_MC: i32 = 3_000;

/// Default passive thermal trip temperature (`80.0°C`).
pub const DEFAULT_PASSIVE_TRIP_MC: i32 = 80_000;

/// Default critical thermal trip temperature (`95.0°C`).
pub const DEFAULT_CRITICAL_TRIP_MC: i32 = 95_000;

/// Default emergency shutdown temperature (`105.0°C`).
pub const DEFAULT_EMERGENCY_SHUTDOWN_MC: i32 = 105_000;

/// Default mandatory fail-safe fan PWM floor (`400 permille` = 40.0%) when
/// temperature reaches or exceeds `passive_trip_mc`.
pub const DEFAULT_FAILSAFE_FLOOR_PERMILLE: u16 = 400;

/// Minimum allowed fail-safe fan PWM floor (`100 permille` = 10.0%) so the
/// passive fail-safe floor can never be disabled to zero.
pub const MIN_FAILSAFE_FLOOR_PERMILLE: u16 = 100;

/// Default passive thermal power-cap scale (`800 permille` = 80% of profile cap).
pub const DEFAULT_PASSIVE_THROTTLE_PERMILLE: u16 = 800;

/// Default critical thermal power-cap scale (`500 permille` = 50% of profile cap).
pub const DEFAULT_CRITICAL_THROTTLE_PERMILLE: u16 = 500;

/// Minimum configurable battery charge stop percentage.
pub const BATTERY_MIN_LIMIT_PCT: u8 = 50;

/// Maximum configurable battery charge stop percentage.
pub const BATTERY_MAX_LIMIT_PCT: u8 = 100;

/// Recharge hysteresis band below the configured battery stop limit (`5%`).
pub const BATTERY_RECHARGE_HYSTERESIS_PCT: u8 = 5;

// ============================================================================
// Power Profiles & Per-Platform Limits (Intel RAPL / AMD SMU)
// ============================================================================

/// System power profile controlling CPU power caps and acoustics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PowerProfile {
    /// Whisper-quiet acoustics and cool surface temperatures.
    Quiet = 0,
    /// Everyday balance between responsiveness, battery life, and fan noise.
    Balanced = 1,
    /// Maximum sustained power budget and aggressive cooling.
    Performance = 2,
}

impl PowerProfile {
    /// Decodes a profile from its numeric wire/ACPI representation.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Quiet),
            1 => Some(Self::Balanced),
            2 => Some(Self::Performance),
            _ => None,
        }
    }

    /// Encodes this profile as a `u8`.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Human-readable profile name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Quiet => "quiet",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
        }
    }

    /// Intel HWP / AMD CPPC energy-performance preference (`0x00`..=`0xFF`),
    /// aligned with `crates/sex-laptop` and `servers/sexacpi`.
    pub const fn epp(self) -> u8 {
        match self {
            Self::Quiet => 0xC0,
            Self::Balanced => 0x80,
            Self::Performance => 0x00,
        }
    }
}

/// Intel RAPL package power limits (`MSR_PKG_POWER_LIMIT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaplLimits {
    /// Long-term sustained power limit (PL1) in milliwatts.
    pub pl1_mw: u32,
    /// Short-term turbo burst power limit (PL2) in milliwatts.
    pub pl2_mw: u32,
    /// PL1 averaging time window (`tau`) in milliseconds.
    pub tau_ms: u32,
}

impl RaplLimits {
    /// Constructs sanitized RAPL limits ensuring `pl1_mw <= pl2_mw` and
    /// `tau_ms >= 1_000`.
    pub const fn new(pl1_mw: u32, pl2_mw: u32, tau_ms: u32) -> Self {
        let pl2 = if pl2_mw < pl1_mw { pl1_mw } else { pl2_mw };
        let tau = if tau_ms < 1_000 { 1_000 } else { tau_ms };
        Self {
            pl1_mw,
            pl2_mw: pl2,
            tau_ms: tau,
        }
    }

    /// Scales PL1 and PL2 by `permille` (`0..=1000`) using pure integer math.
    /// If `disable_turbo` is true, `pl2_mw` is capped to the scaled `pl1_mw`.
    pub const fn scale_permille(self, permille: u16, disable_turbo: bool) -> Self {
        let p = if permille > 1_000 { 1_000 } else { permille } as u64;
        let pl1 = ((self.pl1_mw as u64 * p) / 1_000) as u32;
        let pl2 = if disable_turbo {
            pl1
        } else {
            let scaled = ((self.pl2_mw as u64 * p) / 1_000) as u32;
            if scaled < pl1 { pl1 } else { scaled }
        };
        Self {
            pl1_mw: pl1,
            pl2_mw: pl2,
            tau_ms: self.tau_ms,
        }
    }
}

/// AMD SMU package power limits (STAPM, slow PPT, fast PPT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmuLimits {
    /// Skin-Temperature-Aware Power Management sustained limit in milliwatts.
    pub stapm_mw: u32,
    /// Fast Package Power Tracking burst limit in milliwatts.
    pub fast_ppt_mw: u32,
    /// Slow Package Power Tracking sustained-boost limit in milliwatts.
    pub slow_ppt_mw: u32,
}

impl SmuLimits {
    /// Constructs sanitized SMU limits enforcing `stapm_mw <= slow_ppt_mw <= fast_ppt_mw`.
    pub const fn new(stapm_mw: u32, slow_ppt_mw: u32, fast_ppt_mw: u32) -> Self {
        let slow = if slow_ppt_mw < stapm_mw {
            stapm_mw
        } else {
            slow_ppt_mw
        };
        let fast = if fast_ppt_mw < slow {
            slow
        } else {
            fast_ppt_mw
        };
        Self {
            stapm_mw,
            fast_ppt_mw: fast,
            slow_ppt_mw: slow,
        }
    }

    /// Scales STAPM, slow PPT, and fast PPT by `permille` (`0..=1000`).
    /// If `disable_turbo` is true, `slow_ppt_mw` and `fast_ppt_mw` are capped
    /// to the scaled `stapm_mw`.
    pub const fn scale_permille(self, permille: u16, disable_turbo: bool) -> Self {
        let p = if permille > 1_000 { 1_000 } else { permille } as u64;
        let stapm = ((self.stapm_mw as u64 * p) / 1_000) as u32;
        if disable_turbo {
            Self {
                stapm_mw: stapm,
                fast_ppt_mw: stapm,
                slow_ppt_mw: stapm,
            }
        } else {
            let slow_raw = ((self.slow_ppt_mw as u64 * p) / 1_000) as u32;
            let slow = if slow_raw < stapm { stapm } else { slow_raw };
            let fast_raw = ((self.fast_ppt_mw as u64 * p) / 1_000) as u32;
            let fast = if fast_raw < slow { slow } else { fast_raw };
            Self {
                stapm_mw: stapm,
                fast_ppt_mw: fast,
                slow_ppt_mw: slow,
            }
        }
    }
}

/// Platform-specific CPU power cap representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlatformPowerLimits {
    IntelRapl(RaplLimits),
    AmdSmu(SmuLimits),
}

impl PlatformPowerLimits {
    /// Sustained package power cap in milliwatts (`pl1_mw` on Intel, `stapm_mw` on AMD).
    pub const fn sustained_mw(self) -> u32 {
        match self {
            Self::IntelRapl(r) => r.pl1_mw,
            Self::AmdSmu(s) => s.stapm_mw,
        }
    }

    /// Short-term peak package power cap in milliwatts (`pl2_mw` on Intel, `fast_ppt_mw` on AMD).
    pub const fn burst_mw(self) -> u32 {
        match self {
            Self::IntelRapl(r) => r.pl2_mw,
            Self::AmdSmu(s) => s.fast_ppt_mw,
        }
    }

    /// Scales the underlying platform limits by `permille` (`0..=1000`).
    pub const fn scale_permille(self, permille: u16, disable_turbo: bool) -> Self {
        match self {
            Self::IntelRapl(r) => Self::IntelRapl(r.scale_permille(permille, disable_turbo)),
            Self::AmdSmu(s) => Self::AmdSmu(s.scale_permille(permille, disable_turbo)),
        }
    }
}

/// Hardware platform preset supplying per-profile RAPL or SMU power budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlatformPreset {
    /// Alienware x17 R1 (Intel Core i7-11800H / i9-11980HK, RAPL).
    AlienwareX17R1,
    /// ASUS TUF A14 FA401 (AMD Ryzen AI Max+ / Strix, SMU).
    AsusTufA14,
    /// Custom per-profile platform limits.
    Custom {
        quiet: PlatformPowerLimits,
        balanced: PlatformPowerLimits,
        performance: PlatformPowerLimits,
    },
}

impl PlatformPreset {
    /// Returns the Intel RAPL limits for Alienware x17 R1 for a given profile.
    pub const fn x17_r1_rapl(profile: PowerProfile) -> RaplLimits {
        match profile {
            PowerProfile::Quiet => RaplLimits::new(25_000, 35_000, 28_000),
            PowerProfile::Balanced => RaplLimits::new(45_000, 75_000, 28_000),
            PowerProfile::Performance => RaplLimits::new(65_000, 109_000, 56_000),
        }
    }

    /// Returns the AMD SMU limits for ASUS TUF A14 for a given profile.
    pub const fn tuf_a14_smu(profile: PowerProfile) -> SmuLimits {
        match profile {
            PowerProfile::Quiet => SmuLimits::new(18_000, 22_000, 28_000),
            PowerProfile::Balanced => SmuLimits::new(35_000, 45_000, 54_000),
            PowerProfile::Performance => SmuLimits::new(55_000, 65_000, 80_000),
        }
    }

    /// Returns the platform power limits for the requested [`PowerProfile`].
    pub const fn limits_for(self, profile: PowerProfile) -> PlatformPowerLimits {
        match self {
            Self::AlienwareX17R1 => PlatformPowerLimits::IntelRapl(Self::x17_r1_rapl(profile)),
            Self::AsusTufA14 => PlatformPowerLimits::AmdSmu(Self::tuf_a14_smu(profile)),
            Self::Custom {
                quiet,
                balanced,
                performance,
            } => match profile {
                PowerProfile::Quiet => quiet,
                PowerProfile::Balanced => balanced,
                PowerProfile::Performance => performance,
            },
        }
    }

    /// Default 6-point fan curve tuned for this platform.
    pub const fn default_fan_config(self) -> FanCurveConfig {
        match self {
            Self::AlienwareX17R1 => FanCurveConfig::new(
                [
                    FanCurvePoint::from_celsius(40, 0),
                    FanCurvePoint::from_celsius(50, 250),
                    FanCurvePoint::from_celsius(60, 450),
                    FanCurvePoint::from_celsius(70, 650),
                    FanCurvePoint::from_celsius(80, 850),
                    FanCurvePoint::from_celsius(95, 1_000),
                ],
                DEFAULT_HYSTERESIS_MC,
                DEFAULT_PASSIVE_TRIP_MC,
                DEFAULT_CRITICAL_TRIP_MC,
                DEFAULT_FAILSAFE_FLOOR_PERMILLE,
            ),
            Self::AsusTufA14 => FanCurveConfig::new(
                [
                    FanCurvePoint::from_celsius(45, 0),
                    FanCurvePoint::from_celsius(55, 220),
                    FanCurvePoint::from_celsius(65, 420),
                    FanCurvePoint::from_celsius(75, 650),
                    FanCurvePoint::from_celsius(85, 860),
                    FanCurvePoint::from_celsius(95, 1_000),
                ],
                DEFAULT_HYSTERESIS_MC,
                DEFAULT_PASSIVE_TRIP_MC,
                DEFAULT_CRITICAL_TRIP_MC,
                DEFAULT_FAILSAFE_FLOOR_PERMILLE,
            ),
            Self::Custom { .. } => FanCurveConfig::default_balanced(),
        }
    }
}

// ============================================================================
// Piece-Wise Linear Fan-Curve Controller
// ============================================================================

/// A single `(temp_mc, pwm_permille)` point on a 6-point fan curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanCurvePoint {
    /// Temperature in millidegrees Celsius (e.g. `55_000` = 55.0°C).
    pub temp_mc: i32,
    /// Fan PWM duty cycle in permille (`0..=1000`).
    pub pwm_permille: u16,
}

impl FanCurvePoint {
    /// Creates a new curve point, clamping `pwm_permille` to `0..=1000`.
    pub const fn new(temp_mc: i32, pwm_permille: u16) -> Self {
        let pwm = if pwm_permille > MAX_PWM_PERMILLE {
            MAX_PWM_PERMILLE
        } else {
            pwm_permille
        };
        Self {
            temp_mc,
            pwm_permille: pwm,
        }
    }

    /// Convenience constructor taking whole degrees Celsius.
    pub const fn from_celsius(temp_c: i32, pwm_permille: u16) -> Self {
        Self::new(temp_c.saturating_mul(MC_PER_C), pwm_permille)
    }
}

/// Validated configuration for [`FanCurveController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanCurveConfig {
    /// Six monotonically ordered `(temp_mc, pwm_permille)` control points.
    pub points: [FanCurvePoint; FAN_CURVE_POINTS],
    /// Cooling hysteresis in millidegrees Celsius (default `3_000` = 3°C).
    pub hysteresis_mc: i32,
    /// Passive thermal trip point in millidegrees Celsius.
    pub passive_trip_mc: i32,
    /// Critical thermal trip point in millidegrees Celsius (always `> passive_trip_mc`).
    pub critical_trip_mc: i32,
    /// Mandatory non-zero fan PWM floor (`100..=1000`) when `temp >= passive_trip_mc`.
    pub failsafe_floor_permille: u16,
}

impl FanCurveConfig {
    /// Constructs a sanitized [`FanCurveConfig`], clamping invalid thresholds:
    /// - Each point's `pwm_permille` is clamped to `0..=1000`.
    /// - Point temperatures are forced non-decreasing (`points[i].temp_mc >= points[i-1].temp_mc`).
    /// - `hysteresis_mc` is clamped to `0..=20_000`.
    /// - `critical_trip_mc` is clamped to at least `passive_trip_mc + 1_000`.
    /// - `failsafe_floor_permille` is clamped to `100..=1000` (mandatory non-zero).
    pub const fn new(
        raw_points: [FanCurvePoint; FAN_CURVE_POINTS],
        hysteresis_mc: i32,
        passive_trip_mc: i32,
        critical_trip_mc: i32,
        failsafe_floor_permille: u16,
    ) -> Self {
        let mut points = [FanCurvePoint::new(0, 0); FAN_CURVE_POINTS];
        let mut i = 0;
        while i < FAN_CURVE_POINTS {
            let clamped_pwm = if raw_points[i].pwm_permille > MAX_PWM_PERMILLE {
                MAX_PWM_PERMILLE
            } else {
                raw_points[i].pwm_permille
            };
            let temp = if i > 0 && raw_points[i].temp_mc < points[i - 1].temp_mc {
                points[i - 1].temp_mc
            } else {
                raw_points[i].temp_mc
            };
            points[i] = FanCurvePoint {
                temp_mc: temp,
                pwm_permille: clamped_pwm,
            };
            i += 1;
        }

        let hyst = if hysteresis_mc < 0 {
            0
        } else if hysteresis_mc > 20_000 {
            20_000
        } else {
            hysteresis_mc
        };

        let min_crit = passive_trip_mc.saturating_add(MC_PER_C);
        let crit = if critical_trip_mc < min_crit {
            min_crit
        } else {
            critical_trip_mc
        };

        let floor = if failsafe_floor_permille < MIN_FAILSAFE_FLOOR_PERMILLE {
            MIN_FAILSAFE_FLOOR_PERMILLE
        } else if failsafe_floor_permille > MAX_PWM_PERMILLE {
            MAX_PWM_PERMILLE
        } else {
            failsafe_floor_permille
        };

        Self {
            points,
            hysteresis_mc: hyst,
            passive_trip_mc,
            critical_trip_mc: crit,
            failsafe_floor_permille: floor,
        }
    }

    /// Standard 6-point balanced fan curve with 3°C hysteresis.
    pub const fn default_balanced() -> Self {
        Self::new(
            [
                FanCurvePoint::from_celsius(40, 0),
                FanCurvePoint::from_celsius(50, 200),
                FanCurvePoint::from_celsius(60, 400),
                FanCurvePoint::from_celsius(70, 600),
                FanCurvePoint::from_celsius(80, 800),
                FanCurvePoint::from_celsius(95, 1_000),
            ],
            DEFAULT_HYSTERESIS_MC,
            DEFAULT_PASSIVE_TRIP_MC,
            DEFAULT_CRITICAL_TRIP_MC,
            DEFAULT_FAILSAFE_FLOOR_PERMILLE,
        )
    }
}

/// Output of a single [`FanCurveController::step`] evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanOutput {
    /// Commanded PWM duty cycle in permille (`0..=1000`).
    pub pwm_permille: u16,
    /// Effective latched temperature in millidegrees Celsius after hysteresis.
    pub effective_temp_mc: i32,
    /// True when effective temperature is at or above `passive_trip_mc`.
    pub passive_failsafe_active: bool,
    /// True when effective temperature is at or above `critical_trip_mc`.
    pub critical_override_active: bool,
}

/// Stateful 6-point piecewise-linear fan controller with cooling hysteresis,
/// mandatory passive fail-safe floor, and critical 100% emergency override.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanCurveController {
    config: FanCurveConfig,
    effective_temp_mc: Option<i32>,
}

impl FanCurveController {
    /// Creates a new [`FanCurveController`] from a validated [`FanCurveConfig`].
    pub const fn new(config: FanCurveConfig) -> Self {
        Self {
            config,
            effective_temp_mc: None,
        }
    }

    /// Returns the active [`FanCurveConfig`].
    pub const fn config(&self) -> &FanCurveConfig {
        &self.config
    }

    /// Resets internal hysteresis state.
    pub fn reset(&mut self) {
        self.effective_temp_mc = None;
    }

    /// Evaluates the 6-point piecewise-linear curve at `temp_mc` using pure
    /// 64-bit integer arithmetic (no floating point).
    pub const fn interpolate_raw(
        points: &[FanCurvePoint; FAN_CURVE_POINTS],
        temp_mc: i32,
    ) -> u16 {
        if temp_mc <= points[0].temp_mc {
            return points[0].pwm_permille;
        }
        if temp_mc >= points[FAN_CURVE_POINTS - 1].temp_mc {
            return points[FAN_CURVE_POINTS - 1].pwm_permille;
        }

        let mut i = 0;
        while i + 1 < FAN_CURVE_POINTS {
            let p0 = points[i];
            let p1 = points[i + 1];
            if temp_mc >= p0.temp_mc && temp_mc <= p1.temp_mc {
                let dt = (p1.temp_mc as i64) - (p0.temp_mc as i64);
                if dt <= 0 {
                    return p1.pwm_permille;
                }
                let dp = (p1.pwm_permille as i64) - (p0.pwm_permille as i64);
                let num = ((temp_mc as i64) - (p0.temp_mc as i64)) * dp;
                let rounded = if num >= 0 {
                    (num + dt / 2) / dt
                } else {
                    (num - dt / 2) / dt
                };
                let val = (p0.pwm_permille as i64) + rounded;
                if val < 0 {
                    return 0;
                }
                if val > MAX_PWM_PERMILLE as i64 {
                    return MAX_PWM_PERMILLE;
                }
                return val as u16;
            }
            i += 1;
        }

        points[FAN_CURVE_POINTS - 1].pwm_permille
    }

    /// Steps the fan controller with a new temperature sample (`temp_mc`).
    pub fn step(&mut self, temp_mc: i32) -> FanOutput {
        let eff = match self.effective_temp_mc {
            None => temp_mc,
            Some(prev) => {
                if temp_mc >= prev {
                    // Rising or steady: react immediately.
                    temp_mc
                } else {
                    // Cooling: only step down once cooled by at least hysteresis_mc.
                    let drop = prev.saturating_sub(temp_mc);
                    if drop >= self.config.hysteresis_mc {
                        temp_mc
                    } else {
                        prev
                    }
                }
            }
        };
        self.effective_temp_mc = Some(eff);

        let critical_override_active = eff >= self.config.critical_trip_mc;
        let passive_failsafe_active = eff >= self.config.passive_trip_mc;

        let pwm_permille = if critical_override_active {
            MAX_PWM_PERMILLE
        } else {
            let mut pwm = Self::interpolate_raw(&self.config.points, eff);
            if passive_failsafe_active && pwm < self.config.failsafe_floor_permille {
                pwm = self.config.failsafe_floor_permille;
            }
            pwm
        };

        FanOutput {
            pwm_permille,
            effective_temp_mc: eff,
            passive_failsafe_active,
            critical_override_active,
        }
    }
}

// ============================================================================
// Battery Charge-Limit Governor
// ============================================================================

/// Configurable battery charge stop threshold for cell longevity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatteryChargeLimit {
    /// Stop charging at 80% (recharge resumes at 75%). Default longevity cap.
    Limit80,
    /// Stop charging at 85% (recharge resumes at 80%).
    Limit85,
    /// Charge to 100% (recharge resumes at 95%).
    Full100,
    /// Custom stop percentage, clamped to `50..=100` (recharge resumes at `stop - 5`).
    CustomPct(u8),
}

impl BatteryChargeLimit {
    /// Effective stop-charging percentage (`50..=100`).
    pub const fn stop_pct(self) -> u8 {
        match self {
            Self::Limit80 => 80,
            Self::Limit85 => 85,
            Self::Full100 => 100,
            Self::CustomPct(p) => {
                if p < BATTERY_MIN_LIMIT_PCT {
                    BATTERY_MIN_LIMIT_PCT
                } else if p > BATTERY_MAX_LIMIT_PCT {
                    BATTERY_MAX_LIMIT_PCT
                } else {
                    p
                }
            }
        }
    }

    /// Effective start-recharging percentage (`stop_pct - 5`, i.e. `45..=95`).
    pub const fn start_charge_pct(self) -> u8 {
        self.stop_pct() - BATTERY_RECHARGE_HYSTERESIS_PCT
    }

    /// Estimated cell wear reduction in permille (`0..=750`) relative to
    /// holding a Li-ion pack continuously at 100% state-of-charge.
    ///
    /// Pure integer model: `25 permille` (2.5%) per percent below 100%,
    /// capped at `750 permille` (75.0%):
    /// - `Full100` -> `0` (0%)
    /// - `Limit85` -> `375` (37.5%)
    /// - `Limit80` -> `500` (50.0%)
    /// - `CustomPct(50)` -> `750` (75.0%)
    pub const fn estimated_wear_reduction_permille(self) -> u16 {
        let headroom = (BATTERY_MAX_LIMIT_PCT - self.stop_pct()) as u16;
        let reduction = headroom * 25;
        if reduction > 750 {
            750
        } else {
            reduction
        }
    }
}

/// Commanded battery charger action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChargeAction {
    /// AC adapter is disconnected; battery is discharging.
    Discharging,
    /// AC adapter is connected and charging is enabled toward `stop_pct`.
    Charge,
    /// AC adapter is connected, but charging is inhibited to preserve battery longevity.
    HoldAtLimit,
}

/// Longevity and wear-reduction telemetry reported by [`BatteryChargeGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryWearTelemetry {
    /// Active stop-charging limit (`50..=100`).
    pub stop_limit_pct: u8,
    /// Active recharge hysteresis threshold (`stop_limit_pct - 5`).
    pub start_charge_pct: u8,
    /// Estimated wear reduction in permille (`0..=750`) vs. continuous 100% float.
    pub estimated_wear_reduction_permille: u16,
    /// Number of governor steps spent holding at the charge limit on AC.
    pub hold_steps: u64,
    /// Number of AC-disconnect events that reset the hold latch.
    pub ac_disconnect_resets: u32,
    /// Whether the charger is currently latched in the hold band.
    pub holding: bool,
}

/// Stateful battery charge-limit governor with 5% recharge hysteresis,
/// AC-disconnect reset, and wear-reduction telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryChargeGovernor {
    limit: BatteryChargeLimit,
    holding: bool,
    was_on_ac: bool,
    hold_steps: u64,
    ac_disconnect_resets: u32,
}

impl BatteryChargeGovernor {
    /// Creates a new [`BatteryChargeGovernor`] with the specified charge limit.
    pub const fn new(limit: BatteryChargeLimit) -> Self {
        Self {
            limit,
            holding: false,
            was_on_ac: false,
            hold_steps: 0,
            ac_disconnect_resets: 0,
        }
    }

    /// Returns the configured [`BatteryChargeLimit`].
    pub const fn limit(&self) -> BatteryChargeLimit {
        self.limit
    }

    /// Updates the configured charge limit.
    pub fn set_limit(&mut self, limit: BatteryChargeLimit) {
        self.limit = limit;
    }

    /// Returns current longevity and wear-reduction telemetry.
    pub const fn telemetry(&self) -> BatteryWearTelemetry {
        BatteryWearTelemetry {
            stop_limit_pct: self.limit.stop_pct(),
            start_charge_pct: self.limit.start_charge_pct(),
            estimated_wear_reduction_permille: self.limit.estimated_wear_reduction_permille(),
            hold_steps: self.hold_steps,
            ac_disconnect_resets: self.ac_disconnect_resets,
            holding: self.holding,
        }
    }

    /// Evaluates one control step given `soc_pct` (`0..=100`, clamped) and `on_ac`.
    pub fn step(&mut self, soc_pct: u8, on_ac: bool) -> ChargeAction {
        let soc = if soc_pct > 100 { 100 } else { soc_pct };

        if !on_ac {
            if self.was_on_ac {
                self.ac_disconnect_resets = self.ac_disconnect_resets.saturating_add(1);
            }
            self.was_on_ac = false;
            self.holding = false;
            return ChargeAction::Discharging;
        }

        self.was_on_ac = true;
        let stop = self.limit.stop_pct();
        let start = self.limit.start_charge_pct();

        if soc >= stop {
            self.holding = true;
        } else if soc <= start {
            self.holding = false;
        }

        if self.holding {
            self.hold_steps = self.hold_steps.saturating_add(1);
            ChargeAction::HoldAtLimit
        } else {
            ChargeAction::Charge
        }
    }
}

// ============================================================================
// Combined System Power Governor
// ============================================================================

/// Instantaneous system telemetry fed into [`SystemPowerGovernor::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemTelemetry {
    /// CPU package temperature in millidegrees Celsius (e.g. `72_500` = 72.5°C).
    pub cpu_temp_mc: i32,
    /// Battery state-of-charge percentage (`0..=100`).
    pub battery_soc_pct: u8,
    /// Whether external AC power is connected.
    pub on_ac: bool,
}

/// Deterministic hardware control directive emitted by [`SystemPowerGovernor::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerDirective {
    /// Commanded sustained CPU power cap in milliwatts (Intel PL1 / AMD STAPM).
    pub cpu_pl1_mw: u32,
    /// Commanded short-term CPU power cap in milliwatts (Intel PL2 / AMD fast PPT).
    pub cpu_pl2_mw: u32,
    /// Commanded fan PWM duty cycle in permille (`0..=1000`).
    pub fan_pwm_permille: u16,
    /// Commanded battery charger state.
    pub charge_action: ChargeAction,
    /// True when CPU power caps are reduced due to passive or critical thermal state.
    pub thermal_throttled: bool,
    /// True when temperature reached or exceeded the emergency shutdown threshold.
    pub emergency_shutdown: bool,
}

/// Combined thermal, fan-curve, RAPL/SMU power-cap, and battery charge-limit governor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemPowerGovernor {
    platform: PlatformPreset,
    profile: PowerProfile,
    fan: FanCurveController,
    battery: BatteryChargeGovernor,
    emergency_shutdown_mc: i32,
    passive_throttle_permille: u16,
    critical_throttle_permille: u16,
    last_platform_limits: PlatformPowerLimits,
}

impl SystemPowerGovernor {
    /// Constructs a [`SystemPowerGovernor`] for a given platform preset, power
    /// profile, and battery charge limit using the platform's default fan curve.
    pub const fn new(
        platform: PlatformPreset,
        profile: PowerProfile,
        battery_limit: BatteryChargeLimit,
    ) -> Self {
        let fan_cfg = platform.default_fan_config();
        Self::with_config(
            platform,
            profile,
            fan_cfg,
            battery_limit,
            DEFAULT_EMERGENCY_SHUTDOWN_MC,
        )
    }

    /// Constructs a [`SystemPowerGovernor`] with explicit fan curve and
    /// emergency shutdown temperature (clamped to `> critical_trip_mc`).
    pub const fn with_config(
        platform: PlatformPreset,
        profile: PowerProfile,
        fan_config: FanCurveConfig,
        battery_limit: BatteryChargeLimit,
        emergency_shutdown_mc: i32,
    ) -> Self {
        let min_emerg = fan_config.critical_trip_mc.saturating_add(MC_PER_C);
        let emerg = if emergency_shutdown_mc < min_emerg {
            min_emerg
        } else {
            emergency_shutdown_mc
        };
        let base_limits = platform.limits_for(profile);
        Self {
            platform,
            profile,
            fan: FanCurveController::new(fan_config),
            battery: BatteryChargeGovernor::new(battery_limit),
            emergency_shutdown_mc: emerg,
            passive_throttle_permille: DEFAULT_PASSIVE_THROTTLE_PERMILLE,
            critical_throttle_permille: DEFAULT_CRITICAL_THROTTLE_PERMILLE,
            last_platform_limits: base_limits,
        }
    }

    /// Returns the active [`PowerProfile`].
    pub const fn profile(&self) -> PowerProfile {
        self.profile
    }

    /// Updates the active [`PowerProfile`].
    pub fn set_profile(&mut self, profile: PowerProfile) {
        self.profile = profile;
    }

    /// Updates the battery charge limit policy.
    pub fn set_battery_limit(&mut self, limit: BatteryChargeLimit) {
        self.battery.set_limit(limit);
    }

    /// Returns the most recently computed platform-specific limits (RAPL or SMU),
    /// including any active thermal power-cap throttling.
    pub const fn active_platform_limits(&self) -> PlatformPowerLimits {
        self.last_platform_limits
    }

    /// Returns battery wear-reduction and hold telemetry.
    pub const fn battery_telemetry(&self) -> BatteryWearTelemetry {
        self.battery.telemetry()
    }

    /// Returns the configured emergency shutdown threshold in millidegrees Celsius.
    pub const fn emergency_shutdown_mc(&self) -> i32 {
        self.emergency_shutdown_mc
    }

    /// Runs one deterministic control step across thermal/fan, RAPL/SMU power
    /// capping, and battery charge-limit governance.
    pub fn step(&mut self, telemetry: SystemTelemetry) -> PowerDirective {
        let fan_out = self.fan.step(telemetry.cpu_temp_mc);
        let charge_action = self
            .battery
            .step(telemetry.battery_soc_pct, telemetry.on_ac);

        let base_limits = self.platform.limits_for(self.profile);
        let emergency_shutdown = telemetry.cpu_temp_mc >= self.emergency_shutdown_mc;

        let (effective_limits, thermal_throttled, fan_pwm_permille) = if emergency_shutdown {
            (
                base_limits.scale_permille(self.critical_throttle_permille, true),
                true,
                MAX_PWM_PERMILLE,
            )
        } else if fan_out.critical_override_active {
            (
                base_limits.scale_permille(self.critical_throttle_permille, true),
                true,
                MAX_PWM_PERMILLE,
            )
        } else if fan_out.passive_failsafe_active {
            (
                base_limits.scale_permille(self.passive_throttle_permille, false),
                true,
                fan_out.pwm_permille,
            )
        } else {
            (base_limits, false, fan_out.pwm_permille)
        };

        self.last_platform_limits = effective_limits;

        PowerDirective {
            cpu_pl1_mw: effective_limits.sustained_mw(),
            cpu_pl2_mw: effective_limits.burst_mw(),
            fan_pwm_permille,
            charge_action,
            thermal_throttled,
            emergency_shutdown,
        }
    }
}

// ============================================================================
// Unit Tests (18 tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_01_intel_rapl_profiles_x17_r1() {
        let q = PlatformPreset::AlienwareX17R1.limits_for(PowerProfile::Quiet);
        let b = PlatformPreset::AlienwareX17R1.limits_for(PowerProfile::Balanced);
        let p = PlatformPreset::AlienwareX17R1.limits_for(PowerProfile::Performance);

        assert_eq!(
            q,
            PlatformPowerLimits::IntelRapl(RaplLimits {
                pl1_mw: 25_000,
                pl2_mw: 35_000,
                tau_ms: 28_000,
            })
        );
        assert_eq!(
            b,
            PlatformPowerLimits::IntelRapl(RaplLimits {
                pl1_mw: 45_000,
                pl2_mw: 75_000,
                tau_ms: 28_000,
            })
        );
        assert_eq!(
            p,
            PlatformPowerLimits::IntelRapl(RaplLimits {
                pl1_mw: 65_000,
                pl2_mw: 109_000,
                tau_ms: 56_000,
            })
        );
        assert!(q.sustained_mw() < b.sustained_mw());
        assert!(b.sustained_mw() < p.sustained_mw());
        assert!(q.burst_mw() < b.burst_mw());
        assert!(b.burst_mw() < p.burst_mw());
    }

    #[test]
    fn test_02_amd_smu_profiles_tuf_a14() {
        let q = PlatformPreset::AsusTufA14.limits_for(PowerProfile::Quiet);
        let b = PlatformPreset::AsusTufA14.limits_for(PowerProfile::Balanced);
        let p = PlatformPreset::AsusTufA14.limits_for(PowerProfile::Performance);

        assert_eq!(
            q,
            PlatformPowerLimits::AmdSmu(SmuLimits {
                stapm_mw: 18_000,
                slow_ppt_mw: 22_000,
                fast_ppt_mw: 28_000,
            })
        );
        assert_eq!(
            b,
            PlatformPowerLimits::AmdSmu(SmuLimits {
                stapm_mw: 35_000,
                slow_ppt_mw: 45_000,
                fast_ppt_mw: 54_000,
            })
        );
        assert_eq!(
            p,
            PlatformPowerLimits::AmdSmu(SmuLimits {
                stapm_mw: 55_000,
                slow_ppt_mw: 65_000,
                fast_ppt_mw: 80_000,
            })
        );
        assert!(q.sustained_mw() < b.sustained_mw());
        assert!(b.sustained_mw() < p.sustained_mw());
    }

    #[test]
    fn test_03_power_profile_encoding_and_epp() {
        assert_eq!(PowerProfile::from_u8(0), Some(PowerProfile::Quiet));
        assert_eq!(PowerProfile::from_u8(1), Some(PowerProfile::Balanced));
        assert_eq!(PowerProfile::from_u8(2), Some(PowerProfile::Performance));
        assert_eq!(PowerProfile::from_u8(3), None);

        assert_eq!(PowerProfile::Quiet.epp(), 0xC0);
        assert_eq!(PowerProfile::Balanced.epp(), 0x80);
        assert_eq!(PowerProfile::Performance.epp(), 0x00);
        assert_eq!(PowerProfile::Quiet.name(), "quiet");
        assert_eq!(PowerProfile::Balanced.name(), "balanced");
        assert_eq!(PowerProfile::Performance.name(), "performance");
    }

    #[test]
    fn test_04_fan_curve_piecewise_linear_interpolation() {
        let cfg = FanCurveConfig::default_balanced();
        // Points: (40C, 0), (50C, 200), (60C, 400), (70C, 600), (80C, 800), (95C, 1000)
        assert_eq!(FanCurveController::interpolate_raw(&cfg.points, 30_000), 0);
        assert_eq!(FanCurveController::interpolate_raw(&cfg.points, 40_000), 0);
        assert_eq!(FanCurveController::interpolate_raw(&cfg.points, 45_000), 100);
        assert_eq!(FanCurveController::interpolate_raw(&cfg.points, 50_000), 200);
        assert_eq!(FanCurveController::interpolate_raw(&cfg.points, 55_000), 300);
        assert_eq!(FanCurveController::interpolate_raw(&cfg.points, 62_500), 450);
        assert_eq!(FanCurveController::interpolate_raw(&cfg.points, 75_000), 700);
        assert_eq!(FanCurveController::interpolate_raw(&cfg.points, 87_500), 900);
        assert_eq!(
            FanCurveController::interpolate_raw(&cfg.points, 95_000),
            1_000
        );
        assert_eq!(
            FanCurveController::interpolate_raw(&cfg.points, 110_000),
            1_000
        );
    }

    #[test]
    fn test_05_fan_curve_3c_anti_hunting_hysteresis() {
        let mut fan = FanCurveController::new(FanCurveConfig::default_balanced());

        // Heat up to 60.0°C -> 400 permille
        let s1 = fan.step(60_000);
        assert_eq!(s1.pwm_permille, 400);
        assert_eq!(s1.effective_temp_mc, 60_000);

        // Oscillate within 3°C below 60°C: 59.0°C, 58.0°C, 57.001°C -> must hold 400 permille
        for t in [59_000, 58_000, 57_001, 59_500, 57_500] {
            let s = fan.step(t);
            assert_eq!(s.pwm_permille, 400, "fan hunted at temp_mc={}", t);
            assert_eq!(s.effective_temp_mc, 60_000);
        }

        // Cool by full 3.0°C to 57.0°C -> steps down to 340 permille
        let s2 = fan.step(57_000);
        assert_eq!(s2.effective_temp_mc, 57_000);
        assert_eq!(s2.pwm_permille, 340);

        // Immediate ramp-up when temperature rises again to 58.5°C -> 370 permille
        let s3 = fan.step(58_500);
        assert_eq!(s3.effective_temp_mc, 58_500);
        assert_eq!(s3.pwm_permille, 370);
    }

    #[test]
    fn test_06_fan_passive_failsafe_non_zero_floor() {
        // Deliberately configure an all-zero fan curve to prove the mandatory
        // fail-safe floor kicks in at >= passive_trip_mc (80°C).
        let zero_curve = FanCurveConfig::new(
            [
                FanCurvePoint::from_celsius(40, 0),
                FanCurvePoint::from_celsius(50, 0),
                FanCurvePoint::from_celsius(60, 0),
                FanCurvePoint::from_celsius(70, 0),
                FanCurvePoint::from_celsius(80, 0),
                FanCurvePoint::from_celsius(95, 0),
            ],
            DEFAULT_HYSTERESIS_MC,
            80_000,
            95_000,
            400,
        );
        let mut fan = FanCurveController::new(zero_curve);

        // Below passive trip: 0 permille is allowed.
        let cool = fan.step(79_999);
        assert_eq!(cool.pwm_permille, 0);
        assert!(!cool.passive_failsafe_active);

        // At passive trip (80°C): mandatory non-zero fail-safe floor (400 permille).
        let warm = fan.step(80_000);
        assert_eq!(warm.pwm_permille, 400);
        assert!(warm.passive_failsafe_active);
        assert!(!warm.critical_override_active);
    }

    #[test]
    fn test_07_fan_critical_emergency_1000_permille_and_hysteresis_release() {
        let mut fan = FanCurveController::new(FanCurveConfig::default_balanced());

        // Hit critical trip (95°C) -> 1000 permille full blast
        let crit = fan.step(95_000);
        assert_eq!(crit.pwm_permille, MAX_PWM_PERMILLE);
        assert!(crit.critical_override_active);
        assert!(crit.passive_failsafe_active);

        // Drop to 93°C (within 3°C hysteresis): remains at 1000 permille critical
        let still_crit = fan.step(93_000);
        assert_eq!(still_crit.pwm_permille, MAX_PWM_PERMILLE);
        assert!(still_crit.critical_override_active);

        // Drop to 92°C (full 3°C below 95°C): exits critical override
        let released = fan.step(92_000);
        assert!(!released.critical_override_active);
        assert!(released.passive_failsafe_active);
        assert!(released.pwm_permille < MAX_PWM_PERMILLE);
        assert!(released.pwm_permille >= DEFAULT_FAILSAFE_FLOOR_PERMILLE);
    }

    #[test]
    fn test_08_battery_limit_80_and_75_recharge_hysteresis() {
        let mut gov = BatteryChargeGovernor::new(BatteryChargeLimit::Limit80);
        assert_eq!(gov.limit().stop_pct(), 80);
        assert_eq!(gov.limit().start_charge_pct(), 75);

        // Plugged in at 60% -> Charge
        assert_eq!(gov.step(60, true), ChargeAction::Charge);
        assert_eq!(gov.step(79, true), ChargeAction::Charge);

        // Reaches 80% -> HoldAtLimit
        assert_eq!(gov.step(80, true), ChargeAction::HoldAtLimit);

        // Drifts down inside hysteresis band (79%, 77%, 76%) -> stays HoldAtLimit
        assert_eq!(gov.step(79, true), ChargeAction::HoldAtLimit);
        assert_eq!(gov.step(77, true), ChargeAction::HoldAtLimit);
        assert_eq!(gov.step(76, true), ChargeAction::HoldAtLimit);

        // Drops to 75% (start_charge_pct = 80 - 5) -> resumes Charge
        assert_eq!(gov.step(75, true), ChargeAction::Charge);
        assert_eq!(gov.step(78, true), ChargeAction::Charge);

        // Reaches 80% again -> HoldAtLimit
        assert_eq!(gov.step(80, true), ChargeAction::HoldAtLimit);
    }

    #[test]
    fn test_09_battery_limit_85_and_full_100() {
        let mut g85 = BatteryChargeGovernor::new(BatteryChargeLimit::Limit85);
        assert_eq!(g85.limit().stop_pct(), 85);
        assert_eq!(g85.limit().start_charge_pct(), 80);
        assert_eq!(g85.step(84, true), ChargeAction::Charge);
        assert_eq!(g85.step(85, true), ChargeAction::HoldAtLimit);
        assert_eq!(g85.step(81, true), ChargeAction::HoldAtLimit);
        assert_eq!(g85.step(80, true), ChargeAction::Charge);

        let mut g100 = BatteryChargeGovernor::new(BatteryChargeLimit::Full100);
        assert_eq!(g100.limit().stop_pct(), 100);
        assert_eq!(g100.limit().start_charge_pct(), 95);
        assert_eq!(g100.step(99, true), ChargeAction::Charge);
        assert_eq!(g100.step(100, true), ChargeAction::HoldAtLimit);
        assert_eq!(g100.step(96, true), ChargeAction::HoldAtLimit);
        assert_eq!(g100.step(95, true), ChargeAction::Charge);
    }

    #[test]
    fn test_10_battery_ac_disconnect_reset() {
        let mut gov = BatteryChargeGovernor::new(BatteryChargeLimit::Limit80);

        // Reach 80% on AC -> latched in HoldAtLimit
        assert_eq!(gov.step(80, true), ChargeAction::HoldAtLimit);
        assert_eq!(gov.step(77, true), ChargeAction::HoldAtLimit);
        assert_eq!(gov.telemetry().ac_disconnect_resets, 0);

        // Unplug AC -> Discharging, resets hold latch and increments reset counter
        assert_eq!(gov.step(77, false), ChargeAction::Discharging);
        assert_eq!(gov.telemetry().ac_disconnect_resets, 1);
        assert!(!gov.telemetry().holding);

        // Reconnect AC at 77% (inside 75..80 band): because latch was reset,
        // it now tops up cleanly to 80%.
        assert_eq!(gov.step(77, true), ChargeAction::Charge);
        assert_eq!(gov.step(80, true), ChargeAction::HoldAtLimit);
    }

    #[test]
    fn test_11_battery_wear_reduction_telemetry() {
        let mut gov = BatteryChargeGovernor::new(BatteryChargeLimit::Limit80);
        assert_eq!(gov.telemetry().estimated_wear_reduction_permille, 500);
        assert_eq!(
            BatteryChargeLimit::Limit85.estimated_wear_reduction_permille(),
            375
        );
        assert_eq!(
            BatteryChargeLimit::Full100.estimated_wear_reduction_permille(),
            0
        );
        assert_eq!(
            BatteryChargeLimit::CustomPct(50).estimated_wear_reduction_permille(),
            750
        );

        assert_eq!(gov.step(80, true), ChargeAction::HoldAtLimit);
        assert_eq!(gov.step(79, true), ChargeAction::HoldAtLimit);
        assert_eq!(gov.step(78, true), ChargeAction::HoldAtLimit);

        let tel = gov.telemetry();
        assert_eq!(tel.hold_steps, 3);
        assert!(tel.holding);
        assert_eq!(tel.stop_limit_pct, 80);
        assert_eq!(tel.start_charge_pct, 75);
    }

    #[test]
    fn test_12_invalid_battery_threshold_clamping() {
        // Below 50% clamped to 50%
        let low = BatteryChargeLimit::CustomPct(10);
        assert_eq!(low.stop_pct(), 50);
        assert_eq!(low.start_charge_pct(), 45);

        let zero = BatteryChargeLimit::CustomPct(0);
        assert_eq!(zero.stop_pct(), 50);
        assert_eq!(zero.start_charge_pct(), 45);

        // Above 100% clamped to 100%
        let high = BatteryChargeLimit::CustomPct(150);
        assert_eq!(high.stop_pct(), 100);
        assert_eq!(high.start_charge_pct(), 95);

        // Valid custom value preserved
        let mid = BatteryChargeLimit::CustomPct(70);
        assert_eq!(mid.stop_pct(), 70);
        assert_eq!(mid.start_charge_pct(), 65);

        // Out-of-range SoC reading (> 100) clamped safely
        let mut gov = BatteryChargeGovernor::new(BatteryChargeLimit::Full100);
        assert_eq!(gov.step(255, true), ChargeAction::HoldAtLimit);
    }

    #[test]
    fn test_13_invalid_fan_and_power_threshold_clamping() {
        // Unsorted temperatures, PWM > 1000, negative hysteresis,
        // critical < passive, failsafe floor == 0.
        let cfg = FanCurveConfig::new(
            [
                FanCurvePoint::new(60_000, 1_500),
                FanCurvePoint::new(50_000, 300),
                FanCurvePoint::new(70_000, 500),
                FanCurvePoint::new(65_000, 700),
                FanCurvePoint::new(80_000, 900),
                FanCurvePoint::new(90_000, 2_000),
            ],
            -5_000,
            85_000,
            70_000,
            0,
        );

        // Temperatures are non-decreasing
        for i in 1..FAN_CURVE_POINTS {
            assert!(cfg.points[i].temp_mc >= cfg.points[i - 1].temp_mc);
        }
        // PWMs clamped to <= 1000
        for pt in cfg.points {
            assert!(pt.pwm_permille <= MAX_PWM_PERMILLE);
        }
        // Negative hysteresis clamped to 0
        assert_eq!(cfg.hysteresis_mc, 0);
        // Critical clamped above passive
        assert_eq!(cfg.critical_trip_mc, 86_000);
        // Zero failsafe floor clamped to mandatory non-zero minimum
        assert_eq!(cfg.failsafe_floor_permille, MIN_FAILSAFE_FLOOR_PERMILLE);

        // Power limit inversions clamped
        let rapl = RaplLimits::new(65_000, 40_000, 0);
        assert_eq!(rapl.pl1_mw, 65_000);
        assert_eq!(rapl.pl2_mw, 65_000);
        assert_eq!(rapl.tau_ms, 1_000);

        let smu = SmuLimits::new(55_000, 40_000, 30_000);
        assert_eq!(smu.stapm_mw, 55_000);
        assert_eq!(smu.slow_ppt_mw, 55_000);
        assert_eq!(smu.fast_ppt_mw, 55_000);
    }

    #[test]
    fn test_14_system_governor_critical_thermal_throttle_and_emergency_shutdown() {
        let mut gov = SystemPowerGovernor::new(
            PlatformPreset::AlienwareX17R1,
            PowerProfile::Performance,
            BatteryChargeLimit::Limit80,
        );

        // Normal operating temperature (60°C) -> full Performance RAPL (65W / 109W)
        let normal = gov.step(SystemTelemetry {
            cpu_temp_mc: 60_000,
            battery_soc_pct: 70,
            on_ac: true,
        });
        assert_eq!(normal.cpu_pl1_mw, 65_000);
        assert_eq!(normal.cpu_pl2_mw, 109_000);
        assert!(!normal.thermal_throttled);
        assert!(!normal.emergency_shutdown);

        // Passive trip (82°C) -> 80% power cap (52W / 87.2W)
        let passive = gov.step(SystemTelemetry {
            cpu_temp_mc: 82_000,
            battery_soc_pct: 75,
            on_ac: true,
        });
        assert_eq!(passive.cpu_pl1_mw, 52_000);
        assert_eq!(passive.cpu_pl2_mw, 87_200);
        assert!(passive.thermal_throttled);
        assert!(!passive.emergency_shutdown);

        // Critical trip (96°C) -> 1000 permille full-blast + 50% PL1 & turbo disabled (32.5W / 32.5W)
        let crit = gov.step(SystemTelemetry {
            cpu_temp_mc: 96_000,
            battery_soc_pct: 80,
            on_ac: true,
        });
        assert_eq!(crit.fan_pwm_permille, MAX_PWM_PERMILLE);
        assert_eq!(crit.cpu_pl1_mw, 32_500);
        assert_eq!(crit.cpu_pl2_mw, 32_500);
        assert!(crit.thermal_throttled);
        assert!(!crit.emergency_shutdown);
        assert_eq!(crit.charge_action, ChargeAction::HoldAtLimit);

        // Emergency shutdown (105°C) -> emergency_shutdown = true
        let emerg = gov.step(SystemTelemetry {
            cpu_temp_mc: 105_000,
            battery_soc_pct: 80,
            on_ac: true,
        });
        assert_eq!(emerg.fan_pwm_permille, MAX_PWM_PERMILLE);
        assert!(emerg.thermal_throttled);
        assert!(emerg.emergency_shutdown);
    }

    #[test]
    fn test_15_integrated_alienware_x17_r1_plugged_in_gaming_scenario() {
        let mut gov = SystemPowerGovernor::new(
            PlatformPreset::AlienwareX17R1,
            PowerProfile::Balanced,
            BatteryChargeLimit::Limit80,
        );

        // 1. Warm-up on AC, battery at 72% -> charging, Balanced RAPL (45W / 75W)
        let d1 = gov.step(SystemTelemetry {
            cpu_temp_mc: 55_000,
            battery_soc_pct: 72,
            on_ac: true,
        });
        assert_eq!(d1.cpu_pl1_mw, 45_000);
        assert_eq!(d1.cpu_pl2_mw, 75_000);
        assert_eq!(d1.fan_pwm_permille, 350);
        assert_eq!(d1.charge_action, ChargeAction::Charge);
        assert!(!d1.thermal_throttled);

        // 2. Switch to Performance, battery hits 80%, CPU heats to 75°C
        gov.set_profile(PowerProfile::Performance);
        let d2 = gov.step(SystemTelemetry {
            cpu_temp_mc: 75_000,
            battery_soc_pct: 80,
            on_ac: true,
        });
        assert_eq!(d2.cpu_pl1_mw, 65_000);
        assert_eq!(d2.cpu_pl2_mw, 109_000);
        assert_eq!(d2.fan_pwm_permille, 750);
        assert_eq!(d2.charge_action, ChargeAction::HoldAtLimit);
        assert!(!d2.thermal_throttled);

        // 3. Temperature dips 2°C to 73°C -> fan holds at 750 permille (anti-hunting),
        //    battery drifts to 78% -> still holding at limit
        let d3 = gov.step(SystemTelemetry {
            cpu_temp_mc: 73_000,
            battery_soc_pct: 78,
            on_ac: true,
        });
        assert_eq!(d3.fan_pwm_permille, 750);
        assert_eq!(d3.charge_action, ChargeAction::HoldAtLimit);

        // 4. Verify RAPL tau_ms preserved in active_platform_limits
        assert_eq!(
            gov.active_platform_limits(),
            PlatformPowerLimits::IntelRapl(RaplLimits {
                pl1_mw: 65_000,
                pl2_mw: 109_000,
                tau_ms: 56_000,
            })
        );
        assert_eq!(gov.battery_telemetry().hold_steps, 2);
    }

    #[test]
    fn test_16_integrated_asus_tuf_a14_desk_to_mobile_scenario() {
        let mut gov = SystemPowerGovernor::new(
            PlatformPreset::AsusTufA14,
            PowerProfile::Balanced,
            BatteryChargeLimit::Limit80,
        );

        // 1. Docked on AC at 80% SoC, 65°C -> HoldAtLimit, 35W STAPM / 54W fast PPT
        let d1 = gov.step(SystemTelemetry {
            cpu_temp_mc: 65_000,
            battery_soc_pct: 80,
            on_ac: true,
        });
        assert_eq!(d1.cpu_pl1_mw, 35_000);
        assert_eq!(d1.cpu_pl2_mw, 54_000);
        assert_eq!(d1.fan_pwm_permille, 420);
        assert_eq!(d1.charge_action, ChargeAction::HoldAtLimit);
        assert_eq!(
            gov.active_platform_limits(),
            PlatformPowerLimits::AmdSmu(SmuLimits {
                stapm_mw: 35_000,
                slow_ppt_mw: 45_000,
                fast_ppt_mw: 54_000,
            })
        );

        // 2. Unplug AC and switch to Quiet on battery -> Discharging, 18W STAPM / 28W fast PPT
        gov.set_profile(PowerProfile::Quiet);
        let d2 = gov.step(SystemTelemetry {
            cpu_temp_mc: 50_000,
            battery_soc_pct: 77,
            on_ac: false,
        });
        assert_eq!(d2.cpu_pl1_mw, 18_000);
        assert_eq!(d2.cpu_pl2_mw, 28_000);
        assert_eq!(d2.fan_pwm_permille, 110);
        assert_eq!(d2.charge_action, ChargeAction::Discharging);
        assert_eq!(gov.battery_telemetry().ac_disconnect_resets, 1);

        // 3. Reconnect AC at 77% -> resumes charging back to 80% due to AC-disconnect reset
        let d3 = gov.step(SystemTelemetry {
            cpu_temp_mc: 50_000,
            battery_soc_pct: 77,
            on_ac: true,
        });
        assert_eq!(d3.charge_action, ChargeAction::Charge);
    }

    #[test]
    fn test_17_emergency_shutdown_threshold_clamped_above_critical() {
        let cfg = FanCurveConfig::default_balanced(); // critical = 95°C
        let gov = SystemPowerGovernor::with_config(
            PlatformPreset::AsusTufA14,
            PowerProfile::Balanced,
            cfg,
            BatteryChargeLimit::Limit80,
            80_000, // invalid: below critical 95°C
        );
        // Must be clamped to critical_trip_mc + 1°C = 96°C
        assert_eq!(gov.emergency_shutdown_mc(), 96_000);
    }

    #[test]
    fn test_18_custom_platform_preset_and_smu_critical_throttle() {
        let custom = PlatformPreset::Custom {
            quiet: PlatformPowerLimits::AmdSmu(SmuLimits::new(15_000, 20_000, 25_000)),
            balanced: PlatformPowerLimits::AmdSmu(SmuLimits::new(30_000, 40_000, 50_000)),
            performance: PlatformPowerLimits::AmdSmu(SmuLimits::new(50_000, 60_000, 70_000)),
        };
        let mut gov = SystemPowerGovernor::new(
            custom,
            PowerProfile::Performance,
            BatteryChargeLimit::Limit85,
        );

        // Critical overheat (98°C) -> 50% of 50W STAPM = 25W, turbo disabled across all SMU limits
        let d = gov.step(SystemTelemetry {
            cpu_temp_mc: 98_000,
            battery_soc_pct: 85,
            on_ac: true,
        });
        assert_eq!(d.cpu_pl1_mw, 25_000);
        assert_eq!(d.cpu_pl2_mw, 25_000);
        assert_eq!(d.fan_pwm_permille, MAX_PWM_PERMILLE);
        assert!(d.thermal_throttled);
        assert!(!d.emergency_shutdown);
        assert_eq!(d.charge_action, ChargeAction::HoldAtLimit);
        assert_eq!(
            gov.active_platform_limits(),
            PlatformPowerLimits::AmdSmu(SmuLimits {
                stapm_mw: 25_000,
                slow_ppt_mw: 25_000,
                fast_ppt_mw: 25_000,
            })
        );
    }
}
