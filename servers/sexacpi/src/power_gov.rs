// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic thermal, fan-curve, RAPL/SMU power-cap, and battery-charge
//! governor for `sexacpi`.
//!
//! Pure integer math, zero external dependencies, `#![forbid(unsafe_code)]`,
//! and `#![no_std]`-compatible. Host-testable directly via:
//! `rustc --edition=2021 --test -D warnings servers/sexacpi/src/power_gov.rs`

#![forbid(unsafe_code)]

/// Number of control points in every piecewise-linear fan curve.
pub const FAN_CURVE_POINTS: usize = 6;

/// Anti-hunting temperature hysteresis in degrees Celsius.
pub const FAN_HYSTERESIS_C: i16 = 3;

/// Mandatory passive fail-safe temperature threshold (°C).
/// At or above this temperature, fan duty may never drop below
/// [`PASSIVE_FAILSAFE_MIN_DUTY_PCT`] regardless of profile or custom curve.
pub const PASSIVE_FAILSAFE_TEMP_C: i16 = 75;

/// Minimum fan duty (%) enforced once [`PASSIVE_FAILSAFE_TEMP_C`] is reached.
pub const PASSIVE_FAILSAFE_MIN_DUTY_PCT: u8 = 40;

/// Critical thermal threshold (°C) that unconditionally forces 100% full-blast
/// fan duty and thermal power derating.
pub const CRITICAL_FULL_BLAST_TEMP_C: i16 = 95;

/// Recharge hysteresis (%) below the configured battery charge cap.
pub const CHARGE_RECHARGE_HYSTERESIS_PCT: u8 = 5;

/// Low-battery threshold (%) on DC below which the governor steps the
/// effective profile down to [`PowerProfile::Quiet`].
pub const LOW_BATTERY_QUIET_PCT: u8 = 15;

/// Convert an ACPI decikelvin temperature reading (0.1 K, where 0°C = 2732 dK)
/// into whole degrees Celsius using integer arithmetic.
#[inline]
pub const fn decikelvin_to_celsius(dk: u32) -> i16 {
    let diff = (dk as i32) - 2732;
    let c = diff / 10;
    if c < i16::MIN as i32 {
        i16::MIN
    } else if c > i16::MAX as i32 {
        i16::MAX
    } else {
        c as i16
    }
}

/// Hardware power-capping backend supported by `sexacpi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PlatformKind {
    /// Alienware x17 R1 (Intel Tiger Lake-H RAPL PL1/PL2 package limits).
    IntelRaplX17R1 = 0,
    /// ASUS TUF Gaming A14 (AMD Ryzen AI / Hawk Point SMU STAPM/PPT limits).
    AmdSmuTufA14 = 1,
}

/// User-facing system power profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PowerProfile {
    /// Acoustic-first and battery-saving profile.
    Quiet = 0,
    /// Default everyday performance/thermal balance.
    Balanced = 1,
    /// Maximum sustained thermal and power headroom.
    Performance = 2,
}

/// Package power limits in milliwatts.
///
/// - On [`PlatformKind::IntelRaplX17R1`]:
///   - `sustained_mw` = RAPL PL1 (long-term average power limit)
///   - `slow_or_pl2_mw` = RAPL PL2 (short-term turbo power limit)
///   - `fast_peak_mw` = RAPL PL2 peak ceiling (matches PL2 on Intel)
///   - `tau_seconds` = RAPL PL1 time window in seconds
/// - On [`PlatformKind::AmdSmuTufA14`]:
///   - `sustained_mw` = SMU STAPM (Skin Temperature Aware Power Management)
///   - `slow_or_pl2_mw` = SMU Slow PPT limit
///   - `fast_peak_mw` = SMU Fast PPT limit
///   - `tau_seconds` = SMU slow-PPT time constant in seconds
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerCapsMw {
    pub sustained_mw: u32,
    pub slow_or_pl2_mw: u32,
    pub fast_peak_mw: u32,
    pub tau_seconds: u16,
}

impl PowerProfile {
    /// Decode from wire/control byte (`0=Quiet, 1=Balanced, 2=Performance`).
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Quiet),
            1 => Some(Self::Balanced),
            2 => Some(Self::Performance),
            _ => None,
        }
    }

    /// Intel RAPL milliwatt caps for Alienware x17 R1 (Tiger Lake-H).
    pub const fn intel_rapl_x17_r1_caps(self) -> PowerCapsMw {
        match self {
            Self::Quiet => PowerCapsMw {
                sustained_mw: 25_000,
                slow_or_pl2_mw: 35_000,
                fast_peak_mw: 35_000,
                tau_seconds: 28,
            },
            Self::Balanced => PowerCapsMw {
                sustained_mw: 45_000,
                slow_or_pl2_mw: 75_000,
                fast_peak_mw: 75_000,
                tau_seconds: 28,
            },
            Self::Performance => PowerCapsMw {
                sustained_mw: 65_000,
                slow_or_pl2_mw: 109_000,
                fast_peak_mw: 109_000,
                tau_seconds: 56,
            },
        }
    }

    /// AMD SMU milliwatt caps for ASUS TUF Gaming A14 (Strix/Hawk Point).
    pub const fn amd_smu_tuf_a14_caps(self) -> PowerCapsMw {
        match self {
            Self::Quiet => PowerCapsMw {
                sustained_mw: 18_000,
                slow_or_pl2_mw: 22_000,
                fast_peak_mw: 28_000,
                tau_seconds: 15,
            },
            Self::Balanced => PowerCapsMw {
                sustained_mw: 35_000,
                slow_or_pl2_mw: 45_000,
                fast_peak_mw: 55_000,
                tau_seconds: 30,
            },
            Self::Performance => PowerCapsMw {
                sustained_mw: 54_000,
                slow_or_pl2_mw: 65_000,
                fast_peak_mw: 75_000,
                tau_seconds: 45,
            },
        }
    }

    /// Resolve platform-appropriate milliwatt caps for this profile.
    pub const fn caps_for(self, platform: PlatformKind) -> PowerCapsMw {
        match platform {
            PlatformKind::IntelRaplX17R1 => self.intel_rapl_x17_r1_caps(),
            PlatformKind::AmdSmuTufA14 => self.amd_smu_tuf_a14_caps(),
        }
    }

    /// Default 6-point fan curve paired with this profile.
    pub const fn fan_curve(self) -> [FanPoint; FAN_CURVE_POINTS] {
        match self {
            Self::Quiet => [
                FanPoint::new(40, 0),
                FanPoint::new(50, 15),
                FanPoint::new(60, 28),
                FanPoint::new(70, 42),
                FanPoint::new(80, 62),
                FanPoint::new(90, 85),
            ],
            Self::Balanced => [
                FanPoint::new(38, 0),
                FanPoint::new(48, 22),
                FanPoint::new(58, 38),
                FanPoint::new(68, 55),
                FanPoint::new(78, 76),
                FanPoint::new(88, 95),
            ],
            Self::Performance => [
                FanPoint::new(35, 15),
                FanPoint::new(45, 32),
                FanPoint::new(55, 50),
                FanPoint::new(65, 68),
                FanPoint::new(75, 86),
                FanPoint::new(85, 100),
            ],
        }
    }
}

/// A single `(temperature °C, duty %)` control point on a fan curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanPoint {
    pub temp_c: i16,
    pub duty_pct: u8,
}

impl FanPoint {
    pub const fn new(temp_c: i16, duty_pct: u8) -> Self {
        let clamped = if duty_pct > 100 { 100 } else { duty_pct };
        Self {
            temp_c,
            duty_pct: clamped,
        }
    }
}

/// Output of a single [`FanCurveController::update`] evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanDecision {
    /// Final fan PWM duty cycle (`0..=100`).
    pub duty_pct: u8,
    /// Effective temperature (°C) after anti-hunting hysteresis.
    pub effective_temp_c: i16,
    /// True when the mandatory passive fail-safe floor raised the duty.
    pub failsafe_floor_applied: bool,
    /// True when critical thermal full-blast (`100%`) is latched.
    pub critical_full_blast: bool,
}

/// 6-point piecewise-linear fan controller with 3°C anti-hunting hysteresis,
/// mandatory passive fail-safe floor, and critical 100% full-blast override.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanCurveController {
    points: [FanPoint; FAN_CURVE_POINTS],
    hysteresis_c: i16,
    failsafe_temp_c: i16,
    failsafe_min_duty_pct: u8,
    critical_temp_c: i16,
    effective_temp_c: Option<i16>,
}

impl FanCurveController {
    /// Construct a controller from a [`PowerProfile`] preset.
    pub const fn for_profile(profile: PowerProfile) -> Self {
        Self::from_points(profile.fan_curve())
    }

    /// Construct a controller from 6 custom control points.
    /// Non-monotonic temperatures are clamped upward and duties are clamped to
    /// `0..=100` so interpolation is always well-defined and panic-free.
    pub const fn from_points(mut points: [FanPoint; FAN_CURVE_POINTS]) -> Self {
        let mut i = 0;
        while i < FAN_CURVE_POINTS {
            if points[i].duty_pct > 100 {
                points[i].duty_pct = 100;
            }
            if i > 0 && points[i].temp_c < points[i - 1].temp_c {
                points[i].temp_c = points[i - 1].temp_c;
            }
            i += 1;
        }
        Self {
            points,
            hysteresis_c: FAN_HYSTERESIS_C,
            failsafe_temp_c: PASSIVE_FAILSAFE_TEMP_C,
            failsafe_min_duty_pct: PASSIVE_FAILSAFE_MIN_DUTY_PCT,
            critical_temp_c: CRITICAL_FULL_BLAST_TEMP_C,
            effective_temp_c: None,
        }
    }

    /// Switch to a new profile's 6-point curve while preserving the latched
    /// effective temperature so rapid profile changes do not drop thermal state.
    pub fn set_profile(&mut self, profile: PowerProfile) {
        self.points = profile.fan_curve();
    }

    /// Pure 6-point piecewise-linear interpolation without hysteresis or safety
    /// floors. Uses `i32` intermediates to prevent overflow.
    pub const fn interpolate_raw(&self, temp_c: i16) -> u8 {
        if temp_c <= self.points[0].temp_c {
            return self.points[0].duty_pct;
        }
        let last = FAN_CURVE_POINTS - 1;
        if temp_c >= self.points[last].temp_c {
            return self.points[last].duty_pct;
        }
        let mut i = 0;
        while i < last {
            let p0 = self.points[i];
            let p1 = self.points[i + 1];
            if temp_c >= p0.temp_c && temp_c <= p1.temp_c {
                let dt = (p1.temp_c as i32) - (p0.temp_c as i32);
                if dt <= 0 {
                    return p1.duty_pct;
                }
                let num = ((temp_c as i32) - (p0.temp_c as i32))
                    * ((p1.duty_pct as i32) - (p0.duty_pct as i32));
                let duty = (p0.duty_pct as i32) + (num / dt);
                return if duty < 0 {
                    0
                } else if duty > 100 {
                    100
                } else {
                    duty as u8
                };
            }
            i += 1;
        }
        self.points[last].duty_pct
    }

    /// Feed a new temperature sample (°C) and compute the deterministic fan
    /// decision.
    ///
    /// - Rising temperatures take effect immediately.
    /// - Falling temperatures must drop by at least `hysteresis_c` (3°C) below
    ///   the latched effective temperature before stepping down.
    /// - At or above `failsafe_temp_c` (75°C), duty is floored at
    ///   `failsafe_min_duty_pct` (40%).
    /// - At or above `critical_temp_c` (95°C), duty is forced to `100%` and
    ///   remains latched until the temperature falls at least 3°C below 95°C.
    pub fn update(&mut self, temp_c: i16) -> FanDecision {
        let effective = match self.effective_temp_c {
            None => temp_c,
            Some(prev) => {
                if temp_c > prev {
                    temp_c
                } else if prev.saturating_sub(temp_c) >= self.hysteresis_c {
                    temp_c
                } else {
                    prev
                }
            }
        };
        self.effective_temp_c = Some(effective);

        if effective >= self.critical_temp_c {
            return FanDecision {
                duty_pct: 100,
                effective_temp_c: effective,
                failsafe_floor_applied: false,
                critical_full_blast: true,
            };
        }

        let mut duty = self.interpolate_raw(effective);
        let mut failsafe_floor_applied = false;
        if effective >= self.failsafe_temp_c && duty < self.failsafe_min_duty_pct {
            duty = self.failsafe_min_duty_pct;
            failsafe_floor_applied = true;
        }

        FanDecision {
            duty_pct: duty,
            effective_temp_c: effective,
            failsafe_floor_applied,
            critical_full_blast: false,
        }
    }

    /// Current latched effective temperature, if at least one sample has been
    /// processed.
    pub const fn effective_temp_c(&self) -> Option<i16> {
        self.effective_temp_c
    }
}

/// Battery longevity charge-cap mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ChargeCapMode {
    /// Longevity mode: stop at 80%, resume at 75%.
    Cap80 = 80,
    /// Travel-balance mode: stop at 85%, resume at 80%.
    Cap85 = 85,
    /// Full charge mode: stop at 100%, resume at 95%.
    Cap100 = 100,
}

impl ChargeCapMode {
    /// Stop-charging threshold percentage (`80`, `85`, or `100`).
    pub const fn cap_pct(self) -> u8 {
        self as u8
    }

    /// Start/resume-charging threshold percentage (`cap - 5`).
    pub const fn recharge_pct(self) -> u8 {
        self.cap_pct().saturating_sub(CHARGE_RECHARGE_HYSTERESIS_PCT)
    }

    /// Decode from a requested percentage (`80`, `85`, `100`).
    pub const fn from_pct(pct: u8) -> Option<Self> {
        match pct {
            80 => Some(Self::Cap80),
            85 => Some(Self::Cap85),
            100 => Some(Self::Cap100),
            _ => None,
        }
    }
}

/// Action commanded by [`BatteryChargeGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ChargeAction {
    /// Running on battery (AC absent); charger disabled.
    Discharging = 0,
    /// AC present and battery below cap/hysteresis; charging enabled.
    AllowCharge = 1,
    /// AC present and battery latched at configured cap; charger inhibited.
    HoldAtCap = 2,
}

/// Battery charge-cap governor with 5% recharge hysteresis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryChargeGovernor {
    mode: ChargeCapMode,
    holding_at_cap: bool,
}

impl BatteryChargeGovernor {
    pub const fn new(mode: ChargeCapMode) -> Self {
        Self {
            mode,
            holding_at_cap: false,
        }
    }

    pub const fn mode(&self) -> ChargeCapMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: ChargeCapMode) {
        self.mode = mode;
    }

    pub const fn start_threshold_pct(&self) -> u8 {
        self.mode.recharge_pct()
    }

    pub const fn stop_threshold_pct(&self) -> u8 {
        self.mode.cap_pct()
    }

    /// Evaluate the charger action given current state-of-charge (`0..=100`)
    /// and AC presence.
    pub fn evaluate(&mut self, soc_pct: u8, on_ac: bool) -> ChargeAction {
        let soc = if soc_pct > 100 { 100 } else { soc_pct };
        if !on_ac {
            self.holding_at_cap = false;
            return ChargeAction::Discharging;
        }

        let stop = self.mode.cap_pct();
        let start = self.mode.recharge_pct();

        if soc >= stop {
            self.holding_at_cap = true;
            return ChargeAction::HoldAtCap;
        }

        if self.holding_at_cap {
            if soc <= start {
                self.holding_at_cap = false;
                ChargeAction::AllowCharge
            } else {
                ChargeAction::HoldAtCap
            }
        } else {
            ChargeAction::AllowCharge
        }
    }
}

/// Telemetry snapshot fed into [`SystemPowerGovernor::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerTelemetry {
    /// Hottest thermal zone / CPU / GPU reading in °C.
    pub temp_c: i16,
    /// Battery state-of-charge (`0..=100`).
    pub battery_soc_pct: u8,
    /// True when external AC power is connected.
    pub on_ac: bool,
}

/// Deterministic control directive produced by [`SystemPowerGovernor::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerDirective {
    pub platform: PlatformKind,
    pub requested_profile: PowerProfile,
    pub effective_profile: PowerProfile,
    pub power_caps_mw: PowerCapsMw,
    pub fan_duty_pct: u8,
    pub fan_effective_temp_c: i16,
    pub fan_failsafe_active: bool,
    pub thermal_critical: bool,
    pub charge_action: ChargeAction,
    pub charge_start_pct: u8,
    pub charge_stop_pct: u8,
    pub allow_dgpu_boost: bool,
}

/// Top-level unified governor combining profile selection, RAPL/SMU power caps,
/// 6-point fan-curve control, and 80%/85%/100% battery charge limiting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemPowerGovernor {
    platform: PlatformKind,
    profile: PowerProfile,
    fan: FanCurveController,
    battery: BatteryChargeGovernor,
    steps: u64,
}

impl SystemPowerGovernor {
    pub const fn new(
        platform: PlatformKind,
        profile: PowerProfile,
        charge_cap: ChargeCapMode,
    ) -> Self {
        Self {
            platform,
            profile,
            fan: FanCurveController::for_profile(profile),
            battery: BatteryChargeGovernor::new(charge_cap),
            steps: 0,
        }
    }

    pub const fn platform(&self) -> PlatformKind {
        self.platform
    }

    pub const fn profile(&self) -> PowerProfile {
        self.profile
    }

    pub const fn steps(&self) -> u64 {
        self.steps
    }

    pub fn set_profile(&mut self, profile: PowerProfile) {
        self.profile = profile;
        self.fan.set_profile(profile);
    }

    pub fn set_charge_cap(&mut self, mode: ChargeCapMode) {
        self.battery.set_mode(mode);
    }

    /// Run one deterministic control tick.
    pub fn step(&mut self, telemetry: PowerTelemetry) -> PowerDirective {
        self.steps = self.steps.saturating_add(1);

        let soc = if telemetry.battery_soc_pct > 100 {
            100
        } else {
            telemetry.battery_soc_pct
        };

        // Low battery on DC forces Quiet effective profile; otherwise honor user profile.
        let mut effective_profile = if !telemetry.on_ac && soc <= LOW_BATTERY_QUIET_PCT {
            PowerProfile::Quiet
        } else {
            self.profile
        };

        self.fan.set_profile(effective_profile);
        let fan_decision = self.fan.update(telemetry.temp_c);

        // Critical thermal override forces Quiet power caps to shed heat rapidly.
        if fan_decision.critical_full_blast {
            effective_profile = PowerProfile::Quiet;
        }

        let power_caps_mw = effective_profile.caps_for(self.platform);
        let charge_action = self.battery.evaluate(soc, telemetry.on_ac);
        let allow_dgpu_boost = telemetry.on_ac
            && !fan_decision.critical_full_blast
            && !matches!(effective_profile, PowerProfile::Quiet);

        PowerDirective {
            platform: self.platform,
            requested_profile: self.profile,
            effective_profile,
            power_caps_mw,
            fan_duty_pct: fan_decision.duty_pct,
            fan_effective_temp_c: fan_decision.effective_temp_c,
            fan_failsafe_active: fan_decision.failsafe_floor_applied,
            thermal_critical: fan_decision.critical_full_blast,
            charge_action,
            charge_start_pct: self.battery.start_threshold_pct(),
            charge_stop_pct: self.battery.stop_threshold_pct(),
            allow_dgpu_boost,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intel_rapl_x17_r1_caps_are_ordered_by_profile() {
        let q = PowerProfile::Quiet.caps_for(PlatformKind::IntelRaplX17R1);
        let b = PowerProfile::Balanced.caps_for(PlatformKind::IntelRaplX17R1);
        let p = PowerProfile::Performance.caps_for(PlatformKind::IntelRaplX17R1);

        assert_eq!((q.sustained_mw, q.slow_or_pl2_mw), (25_000, 35_000));
        assert_eq!((b.sustained_mw, b.slow_or_pl2_mw), (45_000, 75_000));
        assert_eq!((p.sustained_mw, p.slow_or_pl2_mw), (65_000, 109_000));
        assert!(q.sustained_mw < b.sustained_mw && b.sustained_mw < p.sustained_mw);
        assert!(q.slow_or_pl2_mw < b.slow_or_pl2_mw && b.slow_or_pl2_mw < p.slow_or_pl2_mw);
    }

    #[test]
    fn amd_smu_tuf_a14_caps_are_ordered_by_profile() {
        let q = PowerProfile::Quiet.caps_for(PlatformKind::AmdSmuTufA14);
        let b = PowerProfile::Balanced.caps_for(PlatformKind::AmdSmuTufA14);
        let p = PowerProfile::Performance.caps_for(PlatformKind::AmdSmuTufA14);

        assert_eq!((q.sustained_mw, q.slow_or_pl2_mw, q.fast_peak_mw), (18_000, 22_000, 28_000));
        assert_eq!((b.sustained_mw, b.slow_or_pl2_mw, b.fast_peak_mw), (35_000, 45_000, 55_000));
        assert_eq!((p.sustained_mw, p.slow_or_pl2_mw, p.fast_peak_mw), (54_000, 65_000, 75_000));
        assert!(q.sustained_mw < b.sustained_mw && b.sustained_mw < p.sustained_mw);
        assert!(q.fast_peak_mw < b.fast_peak_mw && b.fast_peak_mw < p.fast_peak_mw);
    }

    #[test]
    fn profile_u8_roundtrip_and_invalid() {
        assert_eq!(PowerProfile::from_u8(0), Some(PowerProfile::Quiet));
        assert_eq!(PowerProfile::from_u8(1), Some(PowerProfile::Balanced));
        assert_eq!(PowerProfile::from_u8(2), Some(PowerProfile::Performance));
        assert_eq!(PowerProfile::from_u8(3), None);
        assert_eq!(PowerProfile::from_u8(255), None);
    }

    #[test]
    fn decikelvin_conversion_handles_acpi_temps() {
        assert_eq!(decikelvin_to_celsius(2732), 0);
        assert_eq!(decikelvin_to_celsius(3182), 45);
        assert_eq!(decikelvin_to_celsius(3682), 95);
        assert_eq!(decikelvin_to_celsius(2632), -10);
    }

    #[test]
    fn fan_curve_piecewise_linear_interpolation_exact_points_and_midpoints() {
        let ctrl = FanCurveController::for_profile(PowerProfile::Balanced);
        // Exact endpoints and knots
        assert_eq!(ctrl.interpolate_raw(20), 0);
        assert_eq!(ctrl.interpolate_raw(38), 0);
        assert_eq!(ctrl.interpolate_raw(48), 22);
        assert_eq!(ctrl.interpolate_raw(58), 38);
        assert_eq!(ctrl.interpolate_raw(68), 55);
        assert_eq!(ctrl.interpolate_raw(78), 76);
        assert_eq!(ctrl.interpolate_raw(88), 95);
        assert_eq!(ctrl.interpolate_raw(94), 95);
        // Midpoint between (38, 0) and (48, 22) -> 43°C => 11%
        assert_eq!(ctrl.interpolate_raw(43), 11);
        // Midpoint between (48, 22) and (58, 38) -> 53°C => 30%
        assert_eq!(ctrl.interpolate_raw(53), 30);
    }

    #[test]
    fn fan_curve_anti_hunting_3c_hysteresis_prevents_oscillation() {
        let mut ctrl = FanCurveController::for_profile(PowerProfile::Balanced);
        let d0 = ctrl.update(68);
        assert_eq!(d0.duty_pct, 55);
        assert_eq!(d0.effective_temp_c, 68);

        // 1°C and 2°C dips must NOT reduce duty
        let d1 = ctrl.update(67);
        assert_eq!(d1.duty_pct, 55);
        assert_eq!(d1.effective_temp_c, 68);

        let d2 = ctrl.update(66);
        assert_eq!(d2.duty_pct, 55);
        assert_eq!(d2.effective_temp_c, 68);

        // 3°C dip releases hysteresis and steps down cleanly
        let d3 = ctrl.update(65);
        assert_eq!(d3.effective_temp_c, 65);
        assert!(d3.duty_pct < 55);

        // Rising temperature responds immediately with zero lag
        let d4 = ctrl.update(66);
        assert_eq!(d4.effective_temp_c, 66);
        assert!(d4.duty_pct > d3.duty_pct);
    }

    #[test]
    fn fan_curve_mandatory_passive_failsafe_floor_overrides_silent_curve() {
        // Custom ultra-passive curve that asks for 10% even at 80°C.
        let mut ctrl = FanCurveController::from_points([
            FanPoint::new(40, 0),
            FanPoint::new(50, 0),
            FanPoint::new(60, 5),
            FanPoint::new(70, 8),
            FanPoint::new(80, 10),
            FanPoint::new(90, 20),
        ]);

        let below = ctrl.update(74);
        assert_eq!(below.failsafe_floor_applied, false);
        assert!(below.duty_pct < PASSIVE_FAILSAFE_MIN_DUTY_PCT);

        let at_floor = ctrl.update(75);
        assert_eq!(at_floor.failsafe_floor_applied, true);
        assert_eq!(at_floor.duty_pct, PASSIVE_FAILSAFE_MIN_DUTY_PCT);

        let above_floor = ctrl.update(85);
        assert_eq!(above_floor.failsafe_floor_applied, true);
        assert_eq!(above_floor.duty_pct, PASSIVE_FAILSAFE_MIN_DUTY_PCT);
    }

    #[test]
    fn fan_curve_critical_full_blast_and_3c_release() {
        let mut ctrl = FanCurveController::for_profile(PowerProfile::Quiet);

        let crit = ctrl.update(95);
        assert_eq!(crit.duty_pct, 100);
        assert!(crit.critical_full_blast);

        // Dropping to 93°C (delta 2°C < 3°C) keeps 100% latched
        let hold = ctrl.update(93);
        assert_eq!(hold.duty_pct, 100);
        assert!(hold.critical_full_blast);

        // Dropping to 92°C (delta 3°C) exits critical full-blast
        let released = ctrl.update(92);
        assert!(!released.critical_full_blast);
        assert_eq!(released.duty_pct, 85);
    }

    #[test]
    fn fan_curve_sanitizes_non_monotonic_and_overflow_points() {
        let ctrl = FanCurveController::from_points([
            FanPoint::new(50, 120),
            FanPoint::new(40, 20), // non-monotonic -> clamped to 50°C
            FanPoint::new(60, 40),
            FanPoint::new(70, 60),
            FanPoint::new(80, 80),
            FanPoint::new(90, 200),
        ]);
        assert_eq!(ctrl.interpolate_raw(50), 100);
        assert_eq!(ctrl.interpolate_raw(95), 100);
    }

    #[test]
    fn battery_charge_governor_80_cap_with_5pct_hysteresis() {
        let mut bat = BatteryChargeGovernor::new(ChargeCapMode::Cap80);
        assert_eq!(bat.start_threshold_pct(), 75);
        assert_eq!(bat.stop_threshold_pct(), 80);

        assert_eq!(bat.evaluate(60, true), ChargeAction::AllowCharge);
        assert_eq!(bat.evaluate(79, true), ChargeAction::AllowCharge);
        // Hits 80% -> hold at cap
        assert_eq!(bat.evaluate(80, true), ChargeAction::HoldAtCap);
        // Slight self-discharge down to 76% -> still holding
        assert_eq!(bat.evaluate(79, true), ChargeAction::HoldAtCap);
        assert_eq!(bat.evaluate(76, true), ChargeAction::HoldAtCap);
        // Reaches 75% (80 - 5) -> resume charging
        assert_eq!(bat.evaluate(75, true), ChargeAction::AllowCharge);
        // Stays charging through 78% until 80% again
        assert_eq!(bat.evaluate(78, true), ChargeAction::AllowCharge);
        assert_eq!(bat.evaluate(80, true), ChargeAction::HoldAtCap);
    }

    #[test]
    fn battery_charge_governor_85_and_100_caps_and_ac_unplug() {
        let mut bat85 = BatteryChargeGovernor::new(ChargeCapMode::Cap85);
        assert_eq!((bat85.start_threshold_pct(), bat85.stop_threshold_pct()), (80, 85));
        assert_eq!(bat85.evaluate(85, true), ChargeAction::HoldAtCap);
        assert_eq!(bat85.evaluate(81, true), ChargeAction::HoldAtCap);
        assert_eq!(bat85.evaluate(80, true), ChargeAction::AllowCharge);

        // Unplugging AC clears latch and reports Discharging
        assert_eq!(bat85.evaluate(85, true), ChargeAction::HoldAtCap);
        assert_eq!(bat85.evaluate(84, false), ChargeAction::Discharging);
        assert_eq!(bat85.evaluate(82, true), ChargeAction::AllowCharge);

        let mut bat100 = BatteryChargeGovernor::new(ChargeCapMode::Cap100);
        assert_eq!((bat100.start_threshold_pct(), bat100.stop_threshold_pct()), (95, 100));
        assert_eq!(bat100.evaluate(100, true), ChargeAction::HoldAtCap);
        assert_eq!(bat100.evaluate(96, true), ChargeAction::HoldAtCap);
        assert_eq!(bat100.evaluate(95, true), ChargeAction::AllowCharge);
    }

    #[test]
    fn charge_cap_mode_from_pct_validation() {
        assert_eq!(ChargeCapMode::from_pct(80), Some(ChargeCapMode::Cap80));
        assert_eq!(ChargeCapMode::from_pct(85), Some(ChargeCapMode::Cap85));
        assert_eq!(ChargeCapMode::from_pct(100), Some(ChargeCapMode::Cap100));
        assert_eq!(ChargeCapMode::from_pct(90), None);
    }

    #[test]
    fn system_governor_step_intel_x17_r1_performance_nominal() {
        let mut gov = SystemPowerGovernor::new(
            PlatformKind::IntelRaplX17R1,
            PowerProfile::Performance,
            ChargeCapMode::Cap80,
        );
        let d = gov.step(PowerTelemetry {
            temp_c: 65,
            battery_soc_pct: 70,
            on_ac: true,
        });
        assert_eq!(gov.steps(), 1);
        assert_eq!(d.platform, PlatformKind::IntelRaplX17R1);
        assert_eq!(d.effective_profile, PowerProfile::Performance);
        assert_eq!(d.power_caps_mw.sustained_mw, 65_000);
        assert_eq!(d.power_caps_mw.slow_or_pl2_mw, 109_000);
        assert_eq!(d.fan_duty_pct, 68);
        assert!(!d.thermal_critical);
        assert_eq!(d.charge_action, ChargeAction::AllowCharge);
        assert!(d.allow_dgpu_boost);
    }

    #[test]
    fn system_governor_step_amd_tuf_a14_thermal_critical_derates_to_quiet() {
        let mut gov = SystemPowerGovernor::new(
            PlatformKind::AmdSmuTufA14,
            PowerProfile::Performance,
            ChargeCapMode::Cap85,
        );
        let d = gov.step(PowerTelemetry {
            temp_c: 96,
            battery_soc_pct: 85,
            on_ac: true,
        });
        assert!(d.thermal_critical);
        assert_eq!(d.fan_duty_pct, 100);
        assert_eq!(d.requested_profile, PowerProfile::Performance);
        assert_eq!(d.effective_profile, PowerProfile::Quiet);
        assert_eq!(d.power_caps_mw.sustained_mw, 18_000);
        assert_eq!(d.power_caps_mw.fast_peak_mw, 28_000);
        assert_eq!(d.charge_action, ChargeAction::HoldAtCap);
        assert!(!d.allow_dgpu_boost);
    }

    #[test]
    fn system_governor_low_battery_on_dc_forces_quiet_and_blocks_dgpu() {
        let mut gov = SystemPowerGovernor::new(
            PlatformKind::IntelRaplX17R1,
            PowerProfile::Performance,
            ChargeCapMode::Cap80,
        );
        let d = gov.step(PowerTelemetry {
            temp_c: 50,
            battery_soc_pct: 12,
            on_ac: false,
        });
        assert_eq!(d.requested_profile, PowerProfile::Performance);
        assert_eq!(d.effective_profile, PowerProfile::Quiet);
        assert_eq!(d.power_caps_mw.sustained_mw, 25_000);
        assert_eq!(d.fan_duty_pct, 15);
        assert_eq!(d.charge_action, ChargeAction::Discharging);
        assert!(!d.allow_dgpu_boost);
    }

    #[test]
    fn system_governor_step_is_deterministic_across_identical_sequences() {
        let seq = [
            PowerTelemetry { temp_c: 45, battery_soc_pct: 74, on_ac: true },
            PowerTelemetry { temp_c: 72, battery_soc_pct: 80, on_ac: true },
            PowerTelemetry { temp_c: 70, battery_soc_pct: 77, on_ac: true },
            PowerTelemetry { temp_c: 95, battery_soc_pct: 75, on_ac: true },
            PowerTelemetry { temp_c: 91, battery_soc_pct: 75, on_ac: false },
        ];
        let mut a = SystemPowerGovernor::new(
            PlatformKind::AmdSmuTufA14,
            PowerProfile::Balanced,
            ChargeCapMode::Cap80,
        );
        let mut b = SystemPowerGovernor::new(
            PlatformKind::AmdSmuTufA14,
            PowerProfile::Balanced,
            ChargeCapMode::Cap80,
        );
        for t in seq {
            assert_eq!(a.step(t), b.step(t));
        }
    }
}
