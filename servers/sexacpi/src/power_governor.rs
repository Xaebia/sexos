// SPDX-License-Identifier: GPL-3.0-only
//! Unified SexACPI Power & Thermal Governor.
//!
//! Zero-heap, `#![no_std]`-compatible, and host-testable
//! (`rustc --edition=2021 --test servers/sexacpi/src/power_governor.rs`).
//!
//! Coordinates four subsystems into a single deterministic control loop:
//! 1. [`FanController`] (`Silent` / `Balanced` / `Performance` curves with
//!    hysteresis, slew-rate limiting, and 100% PWM critical override).
//! 2. [`PowerStateMachine`] (`S0ix` / `S3` / `S4` topological device quiesce
//!    and strict reverse-order resume with wake masks and resume watchdog).
//! 3. [`EwmaRateEstimator`] (Q8 fixed-point `alpha = 1/8` battery drain/charge
//!    smoother with AC transition blanking and spike rejection).
//! 4. Thermal-budget [`PowerProfile`]s (`BatterySaver` / `Balanced` /
//!    `Performance`) governing fan preset, CPU turbo/P-state cap %, thermal
//!    power budget, display dim timeout, and idle-sleep timeout.
//!
//! Emits [`GovernorSnapshot`] for Silk-Shell `QuickSettingsCenter` & Monitor.

#[cfg(not(test))]
use crate::{fan_curve, power_profile, sleep_state, soma_hook};

#[cfg(test)]
#[path = "fan_curve.rs"]
#[allow(dead_code)]
mod fan_curve;
#[cfg(test)]
#[path = "power_profile.rs"]
#[allow(dead_code)]
mod power_profile;
#[cfg(test)]
#[path = "sleep_state.rs"]
#[allow(dead_code)]
mod sleep_state;
#[cfg(test)]
#[path = "soma_hook.rs"]
#[allow(dead_code)]
mod soma_hook;

pub use fan_curve::{FanController, FanControllerConfig, FanPreset, FanUpdate, MC_PER_C};
pub use power_profile::{
    ChargeState, EwmaRateEstimator, LOW_BATTERY_THRESHOLD_PCT, TurboMode,
};
pub use sleep_state::{
    PowerState, PowerStateMachine, ResumeReport, SleepDevice, SleepError, SleepTarget,
    SleepTelemetry, WakeSource, WatchdogStatus,
};
pub use soma_hook::{
    AcpiSomaDirective, AdvisoryMode, AdvisorySwitch, O3PowerGateConfig, O3PowerShadowGate,
    SomaAdvisoryInput, SomaThermalHook,
};

/// Counterfactual observation recorded by [`AcpiPowerGovernor::update`] in `Shadow` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SomaShadowSample {
    /// Stock power budget (mW) that committed without Soma mutation.
    pub stock_mw: i64,
    /// Counterfactual bounded power budget (mW) Soma would have selected.
    pub soma_mw: i64,
    /// Stock CPU P-state cap percentage (`1..=100`).
    pub stock_pstate_cap_pct: u8,
    /// Counterfactual bounded CPU P-state cap percentage (`1..=100`).
    pub advisory_pstate_cap_pct: u8,
    /// Stock fan duty cycle (`0..=100`%).
    pub stock_fan_duty_pct: u8,
    /// Counterfactual fan pre-chill floor (`0..=100`%).
    pub advisory_fan_floor_pct: u8,
    /// Full directive emitted by [`SomaThermalHook::evaluate`].
    pub directive: AcpiSomaDirective,
    /// True when critical thermal / battery / sensor-fault override fired.
    pub thermal_violation: bool,
    /// True when this observation tripped [`O3PowerShadowGate`] auto-kill reversion.
    pub gate_killed: bool,
}

/// Bounded advisory hint actively applied by [`AcpiPowerGovernor::update`] in `On` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SomaAppliedHint {
    /// Bounded CPU P-state cap percentage (`<= stock`).
    pub cpu_pstate_cap_pct: u8,
    /// Bounded sustained thermal power budget in mW (`<= stock`).
    pub thermal_budget_mw: u32,
    /// Bounded fan PWM duty cycle (`>= stock`, `<= 100`).
    pub fan_duty_pct: u8,
    /// Full directive emitted by [`SomaThermalHook::evaluate`].
    pub directive: AcpiSomaDirective,
}

/// Default minimum interval between periodic `[soma.acpi]` serial telemetry lines (ms).
pub const DEFAULT_BST_LOG_INTERVAL_MS: u64 = 10_000;

/// Outcome returned by [`BstPairTracker::observe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BstPairOutcome {
    /// Governor is in [`AdvisoryMode::Off`]; zero gate mutation and zero serial output.
    OffBaseline {
        /// Latest real stock discharging rate captured from `_BST`, if any.
        baseline_mw: Option<u32>,
    },
    /// Non-`Off` mode, but no real `(stock_mw, soma_mw)` pair was recorded
    /// (missing baseline, on AC, charging, or `rate_mw` is `None`/`0`/out-of-range).
    Skipped {
        mode: AdvisoryMode,
        thermal_tripped: bool,
    },
    /// A real discharging `(stock_mw, soma_mw)` pair was recorded into the gate.
    Recorded {
        stock_mw: u32,
        soma_mw: u32,
        mode_before: AdvisoryMode,
        mode_after: AdvisoryMode,
        thermal_violation: bool,
    },
}

/// Zero-heap `#![no_std]` live ACPI `_BST` battery-drain pair tracker.
///
/// Captures `soma_stock_baseline_mw` **only** from real discharging `_BST` readings
/// while the governor is in [`AdvisoryMode::Off`]. Never fabricates or synthetically
/// scales `stock_mw`: when `mode != Off`, it calls
/// [`AcpiPowerGovernor::record_soma_power_pair`] only when both a real `Off`
/// baseline and a real discharging `rate_mw > 0` exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BstPairTracker {
    /// Latest real stock baseline discharge rate (mW) observed in `AdvisoryMode::Off`.
    pub soma_stock_baseline_mw: Option<u32>,
    /// Minimum spacing between periodic `[soma.acpi]` serial telemetry lines (ms).
    pub log_interval_ms: u64,
    last_log_ms: Option<u64>,
}

impl Default for BstPairTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl BstPairTracker {
    /// Construct a fresh tracker with no baseline and the default 10s log interval.
    #[inline]
    pub const fn new() -> Self {
        Self::with_log_interval(DEFAULT_BST_LOG_INTERVAL_MS)
    }

    /// Construct a fresh tracker with an explicit serial telemetry interval (ms).
    #[inline]
    pub const fn with_log_interval(log_interval_ms: u64) -> Self {
        Self {
            soma_stock_baseline_mw: None,
            log_interval_ms,
            last_log_ms: None,
        }
    }

    /// Validate a live `_BST` rate reading (`Some(mw)` with `0 < mw <= u32::MAX`).
    #[inline]
    pub const fn valid_rate_mw(rate_mw: Option<u64>) -> Option<u32> {
        match rate_mw {
            Some(mw) if mw > 0 && mw <= u32::MAX as u64 => Some(mw as u32),
            _ => None,
        }
    }

    /// Observe one live ACPI `_BST` reading and feed `governor` without fabrication.
    pub fn observe(
        &mut self,
        governor: &mut AcpiPowerGovernor,
        rate_mw: Option<u64>,
        discharging: bool,
        thermal_violation: bool,
    ) -> BstPairOutcome {
        let mode_before = governor.soma_mode();
        let live_mw = if discharging {
            Self::valid_rate_mw(rate_mw)
        } else {
            None
        };

        if mode_before == AdvisoryMode::Off {
            if let Some(mw) = live_mw {
                self.soma_stock_baseline_mw = Some(mw);
            }
            return BstPairOutcome::OffBaseline {
                baseline_mw: self.soma_stock_baseline_mw,
            };
        }

        if let (Some(stock_mw), Some(soma_mw)) = (self.soma_stock_baseline_mw, live_mw) {
            let mode_after = governor.record_soma_power_pair(
                stock_mw as i64,
                soma_mw as i64,
                thermal_violation,
            );
            return BstPairOutcome::Recorded {
                stock_mw,
                soma_mw,
                mode_before,
                mode_after,
                thermal_violation,
            };
        }

        let mut thermal_tripped = false;
        if thermal_violation {
            let mode_after = governor.record_soma_thermal_violation();
            thermal_tripped = mode_after == AdvisoryMode::Off || governor.soma_gate().should_kill();
        }
        BstPairOutcome::Skipped {
            mode: governor.soma_mode(),
            thermal_tripped,
        }
    }

    /// Returns `true` when a `[soma.acpi]` serial line should be emitted at `now_ms`.
    /// Always returns `false` on [`BstPairOutcome::OffBaseline`] (zero noise when `Off`).
    /// Bypasses rate limiting on immediate reversion to [`AdvisoryMode::Off`].
    pub fn should_log(&mut self, now_ms: u64, outcome: BstPairOutcome) -> bool {
        let urgent = match outcome {
            BstPairOutcome::OffBaseline { .. } => return false,
            BstPairOutcome::Recorded {
                mode_before,
                mode_after,
                ..
            } => mode_before != AdvisoryMode::Off && mode_after == AdvisoryMode::Off,
            BstPairOutcome::Skipped {
                mode,
                thermal_tripped,
            } => thermal_tripped || mode == AdvisoryMode::Off,
        };

        let due = match self.last_log_ms {
            None => true,
            Some(prev) => now_ms.saturating_sub(prev) >= self.log_interval_ms,
        };
        if urgent || due {
            self.last_log_ms = Some(now_ms);
            true
        } else {
            false
        }
    }
}

/// Default critical thermal override threshold (`95.0°C` in millidegrees).
pub const DEFAULT_CRITICAL_TEMP_MC: i32 = 95 * MC_PER_C;

/// Default CPU P-state cap percentage during a critical thermal emergency.
pub const DEFAULT_THERMAL_THROTTLE_CAP_PCT: u8 = 50;

/// Default critical battery percentage at or below which discharging triggers
/// an automatic clean `S4` hibernate quiesce sequence.
pub const DEFAULT_CRITICAL_BATTERY_PCT: u8 = 3;

/// Default low-battery percentage at or below which discharging auto-drops
/// the effective profile to [`PowerProfile::BatterySaver`].
pub const DEFAULT_LOW_BATTERY_SAVER_PCT: u8 = LOW_BATTERY_THRESHOLD_PCT;

/// Unified thermal-budget power profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PowerProfile {
    /// Maximum battery life & whisper-quiet acoustics (`FanPreset::Silent`).
    BatterySaver = 0,
    /// Everyday acoustic/performance balance (`FanPreset::Balanced`).
    Balanced = 1,
    /// Sustained high performance & aggressive cooling (`FanPreset::Performance`).
    Performance = 2,
}

/// Hardware & UX policy budget bound to a [`PowerProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalPowerBudget {
    /// Fan curve preset paired with this profile.
    pub fan_preset: FanPreset,
    /// CPU turbo boost mode.
    pub turbo: TurboMode,
    /// Whether CPU turbo boost is enabled.
    pub turbo_enabled: bool,
    /// Maximum CPU turbo / P-state cap percentage (`1..=100`).
    pub cpu_pstate_cap_pct: u8,
    /// Sustained package thermal power budget in milliwatts.
    pub thermal_budget_mw: u32,
    /// Display dim timeout in seconds.
    pub dim_timeout_secs: u16,
    /// Idle-sleep timeout in seconds before entering `S0ix`.
    pub idle_sleep_timeout_secs: u16,
    /// Intel HWP / AMD CPPC energy-performance preference (`0x00`..=`0xFF`).
    pub epp: u8,
    /// Whether aggressive tickless idle scheduling is requested.
    pub aggressive_tickless: bool,
}

impl PowerProfile {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::BatterySaver),
            1 => Some(Self::Balanced),
            2 => Some(Self::Performance),
            _ => None,
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::BatterySaver => "battery_saver",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
        }
    }

    /// Maps this governor profile to its paired [`FanPreset`].
    pub const fn fan_preset(self) -> FanPreset {
        match self {
            Self::BatterySaver => FanPreset::Silent,
            Self::Balanced => FanPreset::Balanced,
            Self::Performance => FanPreset::Performance,
        }
    }

    /// Returns the thermal-budget & CPU/idle policy for this profile.
    pub const fn budget(self) -> ThermalPowerBudget {
        match self {
            Self::BatterySaver => ThermalPowerBudget {
                fan_preset: FanPreset::Silent,
                turbo: TurboMode::Capped,
                turbo_enabled: false,
                cpu_pstate_cap_pct: 65,
                thermal_budget_mw: 15_000,
                dim_timeout_secs: 120,
                idle_sleep_timeout_secs: 300,
                epp: 0xC0,
                aggressive_tickless: true,
            },
            Self::Balanced => ThermalPowerBudget {
                fan_preset: FanPreset::Balanced,
                turbo: TurboMode::Adaptive,
                turbo_enabled: true,
                cpu_pstate_cap_pct: 90,
                thermal_budget_mw: 28_000,
                dim_timeout_secs: 300,
                idle_sleep_timeout_secs: 600,
                epp: 0x80,
                aggressive_tickless: false,
            },
            Self::Performance => ThermalPowerBudget {
                fan_preset: FanPreset::Performance,
                turbo: TurboMode::Full,
                turbo_enabled: true,
                cpu_pstate_cap_pct: 100,
                thermal_budget_mw: 45_000,
                dim_timeout_secs: 600,
                idle_sleep_timeout_secs: 1_800,
                epp: 0x00,
                aggressive_tickless: false,
            },
        }
    }

    /// Converts from the legacy `power_profile::PowerProfile` enum.
    pub const fn from_laptop_profile(p: power_profile::PowerProfile) -> Self {
        match p {
            power_profile::PowerProfile::Quiet => Self::BatterySaver,
            power_profile::PowerProfile::Balanced => Self::Balanced,
            power_profile::PowerProfile::Performance => Self::Performance,
        }
    }

    /// Converts to the legacy `power_profile::PowerProfile` enum.
    pub const fn to_laptop_profile(self) -> power_profile::PowerProfile {
        match self {
            Self::BatterySaver => power_profile::PowerProfile::Quiet,
            Self::Balanced => power_profile::PowerProfile::Balanced,
            Self::Performance => power_profile::PowerProfile::Performance,
        }
    }
}

/// Configuration for [`AcpiPowerGovernor`] thresholds and sleep policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GovernorConfig {
    /// Critical thermal override threshold in millidegrees Celsius (default `95_000` = 95°C).
    pub critical_temp_mc: i32,
    /// Optional explicit hysteresis override (millidegrees). When `None`, uses
    /// the active [`FanPreset`]'s built-in cooling hysteresis band.
    pub critical_hysteresis_mc: Option<i32>,
    /// CPU P-state cap percentage enforced while critical thermal override is active.
    pub thermal_throttle_cap_pct: u8,
    /// Discharging battery percentage at or below which `BatterySaver` is forced.
    pub low_battery_saver_pct: u8,
    /// Discharging battery percentage at or below which automatic `S4` hibernate triggers.
    pub critical_battery_hibernate_pct: u8,
    /// Target sleep state entered when the laptop lid closes (`S0ix` or `S3`).
    pub lid_close_target: SleepTarget,
    /// Target sleep state entered on idle-sleep timeout (`S0ix` or `S3`).
    pub idle_sleep_target: SleepTarget,
    /// Whether automatic idle-sleep is enabled when `idle_secs >= idle_sleep_timeout_secs`.
    pub auto_idle_sleep: bool,
    /// Whether idle-sleep is allowed on AC power (first-boot default `false`: never idle-sleep on AC).
    pub auto_idle_sleep_on_ac: bool,
    /// Whether closing the lid initiates sleep (opt-in `false` until 100-cycle soak passes).
    pub lid_close_sleep: bool,
    /// Whether an attached external display inhibits lid-close sleep (clamshell mode).
    pub ignore_lid_when_docked: bool,
}

impl GovernorConfig {
    pub const fn default_config() -> Self {
        Self {
            critical_temp_mc: DEFAULT_CRITICAL_TEMP_MC,
            critical_hysteresis_mc: None,
            thermal_throttle_cap_pct: DEFAULT_THERMAL_THROTTLE_CAP_PCT,
            low_battery_saver_pct: DEFAULT_LOW_BATTERY_SAVER_PCT,
            critical_battery_hibernate_pct: DEFAULT_CRITICAL_BATTERY_PCT,
            lid_close_target: SleepTarget::S3,
            idle_sleep_target: SleepTarget::S0ix,
            auto_idle_sleep: true,
            auto_idle_sleep_on_ac: false,
            lid_close_sleep: false,
            ignore_lid_when_docked: true,
        }
    }
}

impl Default for GovernorConfig {
    fn default() -> Self {
        Self::default_config()
    }
}

/// Telemetry sample fed into [`AcpiPowerGovernor::update`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GovernorInput {
    /// Monotonic timestamp in milliseconds.
    pub now_ms: u64,
    /// Elapsed milliseconds since the previous tick (for fan slew-rate limiting).
    pub dt_ms: u32,
    /// Hottest thermal zone temperature in millidegrees Celsius (e.g., `62_000` = 62.0°C).
    pub temp_mc: i32,
    /// Whether AC adapter is connected (`None` if unknown).
    pub on_ac: Option<bool>,
    /// Whether laptop lid is open (`Some(true)` = open, `Some(false)` = closed, `None` = absent).
    pub lid_open: Option<bool>,
    /// Battery charge percentage (`0..=100`, `None` if no battery).
    pub battery_percent: Option<u8>,
    /// Whether battery is actively charging.
    pub charging: bool,
    /// Whether battery is actively discharging.
    pub discharging: bool,
    /// Instantaneous battery rate in mW (or mA).
    pub rate_mw: u64,
    /// Remaining battery energy in mWh (or mAh).
    pub remaining_mwh: u64,
    /// Last-full battery capacity in mWh (or mAh).
    pub full_mwh: u64,
    /// Continuous user-idle duration in seconds.
    pub idle_secs: u16,
    /// True when an external monitor is attached (docked clamshell mode).
    pub external_display_connected: bool,
    /// True when a Spindle/host Tether session is active (`INHIBIT_TETHER`).
    pub tether_connected: bool,
    /// Number of active program wake locks (downloads, builds, active GPU jobs).
    pub wake_lock_count: u16,
}

impl Default for GovernorInput {
    fn default() -> Self {
        Self {
            now_ms: 0,
            dt_ms: 1_000,
            temp_mc: 45 * MC_PER_C,
            on_ac: Some(true),
            lid_open: Some(true),
            battery_percent: Some(100),
            charging: false,
            discharging: false,
            rate_mw: 0,
            remaining_mwh: 60_000,
            full_mwh: 60_000,
            idle_secs: 0,
            external_display_connected: false,
            tether_connected: false,
            wake_lock_count: 0,
        }
    }
}

/// Active sleep-inhibition state evaluated per tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SleepInhibitors {
    pub tether_connected: bool,
    pub ac_external_display: bool,
    pub wake_lock: bool,
    pub docked_clamshell: bool,
    pub ac_idle_disabled: bool,
}

impl SleepInhibitors {
    pub const fn blocks_lid_sleep(&self) -> bool {
        self.tether_connected
            || self.ac_external_display
            || self.wake_lock
            || self.docked_clamshell
    }

    pub const fn blocks_idle_sleep(&self) -> bool {
        self.tether_connected
            || self.ac_external_display
            || self.wake_lock
            || self.ac_idle_disabled
    }

    pub const fn any(&self) -> bool {
        self.blocks_lid_sleep() || self.blocks_idle_sleep()
    }
}

/// Reason a sleep transition was initiated by the governor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepReason {
    /// Discharging battery reached `<= critical_battery_hibernate_pct` (`<= 3%`).
    CriticalBattery,
    /// Laptop lid transitioned from open to closed.
    LidClosed,
    /// User idle duration reached the active profile's `idle_sleep_timeout_secs`.
    IdleTimeout,
    /// Explicit caller/user sleep request.
    UserRequested,
}

/// High-level action taken during a governor tick or event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GovernorAction {
    /// Normal steady-state update in `Working` (or remained in current sleep state).
    None,
    /// Entered a sleep state cleanly after topological device quiesce.
    EnteredSleep {
        target: SleepTarget,
        reason: SleepReason,
        quiesced_devices: usize,
    },
    /// Sleep quiesce aborted due to a device failure; already-quiesced devices rolled back.
    SleepAborted {
        target: SleepTarget,
        reason: SleepReason,
        failed_device_id: u16,
        rolled_back: usize,
        /// Devices that refused to resume; the sleep machine stays in `Aborting`
        /// until `retry_rollback` brings them back.
        rollback_failed: usize,
    },
    /// Resumed cleanly to `Working` from a sleep state.
    Resumed(ResumeReport),
}

/// Immutable telemetry snapshot emitted for Silk-Shell `QuickSettingsCenter` & Monitor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GovernorSnapshot {
    /// User-requested power profile.
    pub requested_profile: PowerProfile,
    /// Effective power profile (may be `BatterySaver` if low-battery auto-drop is active).
    pub active_profile: PowerProfile,
    /// Active fan curve preset.
    pub fan_preset: FanPreset,
    /// Applied fan PWM duty cycle (`0..=100`%).
    pub fan_duty_pct: u8,
    /// Target fan PWM duty cycle (`0..=100`%) before slew-rate clamping.
    pub fan_target_duty_pct: u8,
    /// Latest raw sensor temperature in millidegrees Celsius.
    pub temp_mc: i32,
    /// Effective hysteresis-filtered temperature in millidegrees Celsius.
    pub effective_temp_mc: i32,
    /// `true` while critical thermal override (`>= 95°C` until cooled below hysteresis) is active.
    pub thermal_critical_override: bool,
    /// Effective CPU turbo boost enabled flag (`false` during `BatterySaver` or thermal override).
    pub cpu_turbo_enabled: bool,
    /// Effective CPU turbo / P-state cap percentage (`1..=100`).
    pub cpu_pstate_cap_pct: u8,
    /// Effective sustained package thermal power budget in mW.
    pub thermal_budget_mw: u32,
    /// Effective display dim timeout in seconds.
    pub dim_timeout_secs: u16,
    /// Effective idle-sleep timeout in seconds.
    pub idle_sleep_timeout_secs: u16,
    /// Effective energy-performance preference (`0x00`..=`0xFF`).
    pub epp: u8,
    /// AC adapter status.
    pub on_ac: Option<bool>,
    /// Lid switch status (`Some(true)` = open, `Some(false)` = closed).
    pub lid_open: Option<bool>,
    /// Battery charge percentage (`0..=100`).
    pub battery_percent: Option<u8>,
    /// Battery charge/discharge direction.
    pub charge_state: ChargeState,
    /// EWMA-smoothed power rate in mW (if converged).
    pub smoothed_rate_mw: Option<u32>,
    /// EWMA-smoothed minutes remaining (when discharging).
    pub minutes_remaining: Option<u16>,
    /// EWMA-smoothed minutes until full (when charging).
    pub time_to_full_min: Option<u16>,
    /// `true` when low-battery saver (`<= 15%` discharging) is forcing `BatterySaver`.
    pub low_battery_saver_active: bool,
    /// `true` when critical battery (`<= 3%` discharging) is active.
    pub critical_battery_active: bool,
    /// `true` when lid-close suspend is suppressed due to a docked display or inhibitor.
    pub lid_suspend_suppressed: bool,
    /// `true` when any automatic sleep inhibitor is active.
    pub sleep_inhibited: bool,
    /// Latest evaluated sleep inhibitors.
    pub inhibitors: SleepInhibitors,
    /// Current ACPI sleep state machine state.
    pub power_state: PowerState,
    /// Cumulative sleep/resume/abort/watchdog telemetry counters.
    pub sleep_telemetry: SleepTelemetry,
    /// Timestamp (ms) of this snapshot.
    pub timestamp_ms: u64,
}

/// Output returned by [`AcpiPowerGovernor::update`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GovernorTick {
    /// Action taken during this tick (e.g., sleep entry, abort, resume, or none).
    pub action: GovernorAction,
    /// Latest fan controller output.
    pub fan_update: FanUpdate,
    /// Fresh snapshot ready for Silk-Shell `QuickSettingsCenter` & Monitor.
    pub snapshot: GovernorSnapshot,
}

/// Unified SexACPI power, thermal, battery-ETA, and sleep-state governor.
pub struct AcpiPowerGovernor {
    config: GovernorConfig,
    requested_profile: PowerProfile,
    active_profile: PowerProfile,
    fan: FanController,
    sleep: PowerStateMachine,
    eta: EwmaRateEstimator,
    on_ac: Option<bool>,
    lid_open: Option<bool>,
    external_display_connected: bool,
    lid_suspend_suppressed: bool,
    last_inhibitors: SleepInhibitors,
    battery_percent: Option<u8>,
    low_battery_saver_active: bool,
    critical_battery_active: bool,
    last_temp_mc: i32,
    last_fan_update: FanUpdate,
    last_minutes_remaining: Option<u16>,
    last_time_to_full_min: Option<u16>,
    last_timestamp_ms: u64,
    soma_switch: AdvisorySwitch,
    soma_hook: SomaThermalHook,
    soma_gate: O3PowerShadowGate,
    pending_soma_advisory: Option<SomaAdvisoryInput>,
    last_soma_shadow: Option<SomaShadowSample>,
    last_soma_hint: Option<SomaAppliedHint>,
}

impl AcpiPowerGovernor {
    /// Creates a new governor initialized to [`PowerProfile::Balanced`] with
    /// default thermal and battery safety thresholds.
    pub fn new() -> Self {
        Self::with_config(PowerProfile::Balanced, GovernorConfig::default_config())
    }

    /// Creates a new governor with an explicit initial [`PowerProfile`] and [`GovernorConfig`].
    pub fn with_config(initial_profile: PowerProfile, config: GovernorConfig) -> Self {
        let preset = initial_profile.fan_preset();
        let fan_cfg = build_fan_config(preset, config);
        let fan = FanController::new(preset.curve(), fan_cfg);

        Self {
            config,
            requested_profile: initial_profile,
            active_profile: initial_profile,
            fan,
            sleep: PowerStateMachine::new(),
            eta: EwmaRateEstimator::new(),
            on_ac: None,
            lid_open: None,
            external_display_connected: false,
            lid_suspend_suppressed: false,
            last_inhibitors: SleepInhibitors::default(),
            battery_percent: None,
            low_battery_saver_active: false,
            critical_battery_active: false,
            last_temp_mc: 45 * MC_PER_C,
            last_fan_update: FanUpdate {
                duty_pct: 0,
                target_duty_pct: 0,
                effective_temp_mc: 45 * MC_PER_C,
                critical_override: false,
                slew_clamped: false,
            },
            last_minutes_remaining: None,
            last_time_to_full_min: None,
            last_timestamp_ms: 0,
            soma_switch: AdvisorySwitch::off(),
            soma_hook: SomaThermalHook::rtx_3070_default(),
            soma_gate: O3PowerShadowGate::with_defaults(),
            pending_soma_advisory: None,
            last_soma_shadow: None,
            last_soma_hint: None,
        }
    }

    pub const fn soma_switch(&self) -> &AdvisorySwitch {
        &self.soma_switch
    }

    pub fn soma_mode(&self) -> AdvisoryMode {
        self.soma_switch.mode()
    }

    pub fn set_soma_mode(&mut self, mode: AdvisoryMode) {
        self.soma_switch.set_mode(mode);
        if mode != AdvisoryMode::On {
            self.last_soma_hint = None;
        }
        if mode == AdvisoryMode::Off {
            self.last_soma_shadow = None;
        }
    }

    pub const fn soma_gate(&self) -> &O3PowerShadowGate {
        &self.soma_gate
    }

    pub fn set_soma_gate_config(&mut self, config: O3PowerGateConfig) {
        self.soma_gate = O3PowerShadowGate::new(config);
    }

    pub fn set_soma_advisory(&mut self, advisory: Option<SomaAdvisoryInput>) {
        self.pending_soma_advisory = advisory;
        if advisory.is_none() {
            self.last_soma_shadow = None;
            self.last_soma_hint = None;
        }
    }

    /// Records one **real paired power measurement** (e.g., from ACPI `_BST`,
    /// RAPL, or `score power`) into [`O3PowerShadowGate`] and enforces
    /// kill-switch reversion against [`AdvisorySwitch`].
    ///
    /// Clears cached shadow/applied state if enforcement reverts to `Off`.
    pub fn record_soma_power_pair(
        &mut self,
        stock_mw: i64,
        soma_mw: i64,
        thermal_violation: bool,
    ) -> AdvisoryMode {
        let killed = self.soma_gate.record_and_enforce(
            stock_mw,
            soma_mw,
            thermal_violation,
            &self.soma_switch,
        );
        self.sync_soma_caches(killed)
    }

    /// Trips thermal-safety enforcement without recording a synthetic power pair.
    ///
    /// Clears cached shadow/applied state if enforcement reverts to `Off`.
    pub fn record_soma_thermal_violation(&mut self) -> AdvisoryMode {
        let killed = self.soma_gate.record_thermal_violation(&self.soma_switch);
        self.sync_soma_caches(killed)
    }

    #[inline]
    fn sync_soma_caches(&mut self, killed: bool) -> AdvisoryMode {
        let mode = self.soma_switch.mode();
        if killed || mode == AdvisoryMode::Off {
            self.last_soma_shadow = None;
            self.last_soma_hint = None;
        } else if mode != AdvisoryMode::On {
            self.last_soma_hint = None;
        }
        mode
    }

    pub const fn last_soma_shadow(&self) -> Option<SomaShadowSample> {
        self.last_soma_shadow
    }

    pub const fn last_soma_hint(&self) -> Option<SomaAppliedHint> {
        self.last_soma_hint
    }

    pub const fn config(&self) -> GovernorConfig {
        self.config
    }

    /// Updates governor configuration and synchronizes fan thermal thresholds.
    pub fn set_config(&mut self, config: GovernorConfig) {
        self.config = config;
        let fan_cfg = build_fan_config(self.active_profile.fan_preset(), self.config);
        self.fan.set_config(fan_cfg);
    }

    pub const fn requested_profile(&self) -> PowerProfile {
        self.requested_profile
    }

    pub const fn active_profile(&self) -> PowerProfile {
        self.active_profile
    }

    pub const fn power_state(&self) -> PowerState {
        self.sleep.state()
    }

    pub const fn fan(&self) -> &FanController {
        &self.fan
    }

    pub const fn sleep_machine(&self) -> &PowerStateMachine {
        &self.sleep
    }

    pub fn sleep_machine_mut(&mut self) -> &mut PowerStateMachine {
        &mut self.sleep
    }

    pub const fn estimator(&self) -> &EwmaRateEstimator {
        &self.eta
    }

    /// Registers a device in the topological sleep quiesce/resume registry.
    pub fn register_sleep_device(&mut self, device: SleepDevice) -> Result<(), SleepError> {
        self.sleep.register_device(device)
    }

    /// Applies user sleep settings synced from `sex-config` (`SLEEP_ON_LID_CLOSE`,
    /// `SLEEP_DOCKED_LID_OVERRIDE`, `SLEEP_TARGET`).
    pub fn set_sleep_policy(
        &mut self,
        lid_close_sleep: bool,
        ignore_lid_when_docked: bool,
        preferred_target: u8,
        s3_ready: bool,
    ) {
        self.config.lid_close_sleep = lid_close_sleep;
        self.config.ignore_lid_when_docked = ignore_lid_when_docked;
        let target = match preferred_target {
            1 => SleepTarget::S0ix,
            2 => if s3_ready { SleepTarget::S3 } else { SleepTarget::S0ix },
            _ => if s3_ready { SleepTarget::S3 } else { SleepTarget::S0ix },
        };
        self.config.lid_close_target = target;
        self.config.idle_sleep_target = target;
    }

    /// Synchronizes tracked lid state after an external `CTL_SLEEP` cycle so the next
    /// periodic governor poll does not re-trigger a second suspend for the same closure.
    pub fn note_lid_state(&mut self, lid_open: Option<bool>) {
        self.lid_open = lid_open;
    }

    /// Switches the user-requested [`PowerProfile`], immediately coordinating
    /// the fan curve preset, CPU turbo/P-state cap %, and idle-sleep timeout.
    ///
    /// If low-battery saver (`<= 15%` discharging) is currently active, the
    /// user's requested profile is remembered for when AC returns while
    /// keeping `BatterySaver` active.
    pub fn set_profile(&mut self, profile: PowerProfile) {
        self.requested_profile = profile;
        if !self.low_battery_saver_active {
            self.apply_effective_profile(profile);
        }
    }

    /// Explicitly requests entry into `target` (`S0ix`, `S3`, or `S4`),
    /// quiescing registered devices in topological order.
    pub fn request_sleep<Q, R>(
        &mut self,
        target: SleepTarget,
        now_ms: u64,
        on_quiesce: Q,
        on_resume: R,
    ) -> GovernorAction
    where
        Q: FnMut(SleepDevice, SleepTarget) -> Result<(), ()>,
        R: FnMut(SleepDevice, SleepTarget) -> Result<(), ()>,
    {
        self.last_timestamp_ms = now_ms;
        self.initiate_sleep(target, SleepReason::UserRequested, now_ms, on_quiesce, on_resume)
    }

    /// Handles a hardware wake event and completes reverse-order device resume.
    pub fn wake_and_resume<R>(
        &mut self,
        source: WakeSource,
        now_ms: u64,
        on_resume: R,
    ) -> Result<ResumeReport, SleepError>
    where
        R: FnMut(SleepDevice, SleepTarget) -> Result<(), ()>,
    {
        self.last_timestamp_ms = now_ms;
        self.sleep.trigger_wake(source, now_ms)?;
        let report = self.sleep.complete_resume(now_ms, on_resume)?;
        if source == WakeSource::LidOpen {
            self.lid_open = Some(true);
        }
        Ok(report)
    }

    /// Checks the sleep resume watchdog at `now_ms`.
    pub fn check_resume_watchdog<F>(&mut self, now_ms: u64, on_recover: F) -> WatchdogStatus
    where
        F: FnMut(SleepDevice, SleepTarget),
    {
        self.last_timestamp_ms = now_ms;
        self.sleep.check_resume_watchdog(now_ms, on_recover)
    }

    /// Processes a new sensor/telemetry tick, coordinating:
    /// - EWMA battery drain/charge ETA estimation & AC transition blanking,
    /// - Low-battery auto-drop to `BatterySaver` (`<= 15%` discharging),
    /// - Fan curve evaluation & critical thermal override (`>= 95°C` -> 100% PWM
    ///   + CPU turbo/P-state throttle until cooled below hysteresis band),
    /// - Critical low-battery (`<= 3%` discharging) automatic clean `S4` hibernate,
    /// - Lid-close `S0ix`/`S3` suspend and lid-open wake+resume,
    /// - Profile-governed idle-sleep timeout.
    pub fn update<Q, R>(
        &mut self,
        input: GovernorInput,
        on_quiesce: Q,
        mut on_resume: R,
    ) -> GovernorTick
    where
        Q: FnMut(SleepDevice, SleepTarget) -> Result<(), ()>,
        R: FnMut(SleepDevice, SleepTarget) -> Result<(), ()>,
    {
        self.last_timestamp_ms = input.now_ms;
        self.last_temp_mc = input.temp_mc;
        self.battery_percent = input.battery_percent;

        // 1. Update EWMA battery estimator with AC plug/unplug transition blanking.
        let charge_state = if input.discharging {
            ChargeState::Discharging
        } else if input.charging {
            ChargeState::Charging
        } else {
            ChargeState::Idle
        };

        if let Some(ac_now) = input.on_ac {
            if let Some(ac_prev) = self.on_ac {
                if ac_now != ac_prev {
                    self.eta.on_power_transition(charge_state);
                }
            }
            self.on_ac = Some(ac_now);
        }

        let _ = self.eta.observe(charge_state, input.rate_mw);
        self.last_minutes_remaining = self.eta.minutes_remaining(input.remaining_mwh);
        self.last_time_to_full_min = self
            .eta
            .time_to_full_min(input.remaining_mwh, input.full_mwh);

        // 2. Evaluate low-battery saver (<= 15% discharging) and critical battery (<= 3% discharging).
        let on_battery_discharging =
            input.discharging && self.on_ac != Some(true);

        if self.on_ac == Some(true) || !input.discharging {
            self.low_battery_saver_active = false;
            self.critical_battery_active = false;
            if self.active_profile != self.requested_profile {
                self.apply_effective_profile(self.requested_profile);
            }
        } else if on_battery_discharging {
            let pct = input.battery_percent;
            self.critical_battery_active =
                pct.is_some_and(|p| p <= self.config.critical_battery_hibernate_pct);

            if pct.is_some_and(|p| p <= self.config.low_battery_saver_pct) {
                self.low_battery_saver_active = true;
                if self.active_profile != PowerProfile::BatterySaver {
                    self.apply_effective_profile(PowerProfile::BatterySaver);
                }
            } else {
                self.low_battery_saver_active = false;
                if self.active_profile != self.requested_profile {
                    self.apply_effective_profile(self.requested_profile);
                }
            }
        }

        // 3. Advance fan controller (piecewise curve + hysteresis + slew + >=95°C critical override).
        let mut fan_update = self.fan.update(input.temp_mc, input.dt_ms);
        self.last_fan_update = fan_update;

        // 4. Track lid transitions and coordinate sleep/resume state machine.
        let prev_lid_open = self.lid_open;
        if input.lid_open.is_some() {
            self.lid_open = input.lid_open;
        }
        self.external_display_connected = input.external_display_connected;

        let lid_just_closed = prev_lid_open != Some(false) && input.lid_open == Some(false);
        let lid_just_opened = prev_lid_open == Some(false) && input.lid_open == Some(true);
        let inhibitors = SleepInhibitors {
            tether_connected: input.tether_connected,
            ac_external_display: self.on_ac == Some(true) && input.external_display_connected,
            wake_lock: input.wake_lock_count > 0,
            docked_clamshell: self.config.ignore_lid_when_docked && input.external_display_connected,
            ac_idle_disabled: self.on_ac == Some(true) && !self.config.auto_idle_sleep_on_ac,
        };
        self.last_inhibitors = inhibitors;
        let lid_inhibited = inhibitors.blocks_lid_sleep();
        let idle_inhibited = inhibitors.blocks_idle_sleep();
        if lid_just_closed && lid_inhibited {
            self.lid_suspend_suppressed = true;
        } else if lid_just_opened || !lid_inhibited {
            self.lid_suspend_suppressed = false;
        }

        let mut action = GovernorAction::None;

        match self.sleep.state() {
            PowerState::Working => {
                // Priority 1: Critical battery (<= 3% discharging) -> automatic clean S4 hibernate.
                if self.critical_battery_active {
                    action = self.initiate_sleep(
                        SleepTarget::S4,
                        SleepReason::CriticalBattery,
                        input.now_ms,
                        on_quiesce,
                        on_resume,
                    );
                }
                // Priority 2: Lid closed -> S0ix / S3 suspend (opt-in and uninhibited).
                else if lid_just_closed && self.config.lid_close_sleep && !lid_inhibited {
                    action = self.initiate_sleep(
                        self.config.lid_close_target,
                        SleepReason::LidClosed,
                        input.now_ms,
                        on_quiesce,
                        on_resume,
                    );
                }
                // Priority 3: Profile idle-sleep timeout -> S0ix / S3 suspend (uninhibited & allowed on AC/battery).
                else if self.config.auto_idle_sleep
                    && !idle_inhibited
                    && input.idle_secs >= self.active_profile.budget().idle_sleep_timeout_secs
                {
                    action = self.initiate_sleep(
                        self.config.idle_sleep_target,
                        SleepReason::IdleTimeout,
                        input.now_ms,
                        on_quiesce,
                        on_resume,
                    );
                }
            }
            PowerState::Sleeping(_) => {
                if lid_just_opened {
                    if self.sleep.trigger_wake(WakeSource::LidOpen, input.now_ms).is_ok() {
                        if let Ok(report) = self.sleep.complete_resume(input.now_ms, &mut on_resume)
                        {
                            action = GovernorAction::Resumed(report);
                        }
                    }
                }
            }
            _ => {}
        }

        // 5. Default-Off Soma thermal/DVFS hook (zero change when Off or Shadow).
        self.apply_soma_hook(&mut fan_update, input.temp_mc);

        let snapshot = self.snapshot();
        GovernorTick {
            action,
            fan_update,
            snapshot,
        }
    }

    fn apply_soma_hook(&mut self, fan_update: &mut FanUpdate, input_temp_mc: i32) {
        let mode = self.soma_switch.mode();
        if mode == AdvisoryMode::Off {
            self.last_soma_shadow = None;
            self.last_soma_hint = None;
            return;
        }
        let Some(advisory) = self.pending_soma_advisory else {
            self.last_soma_shadow = None;
            self.last_soma_hint = None;
            return;
        };

        let stock_snap = self.stock_snapshot();
        let raw_sensor_fault = !soma_hook::is_plausible_mc(advisory.sample.cpu_mc)
            || !soma_hook::is_plausible_mc(advisory.sample.gpu_mc)
            || !soma_hook::is_plausible_mc(input_temp_mc);
        // Cross-check advisory CPU temp against the live governor sensor so a stale
        // advisory.sample below 95°C can never mask a real sensor spike, while
        // preserving implausible readings so sensor-fault safety checks still trip.
        let effective_cpu_mc = if !soma_hook::is_plausible_mc(advisory.sample.cpu_mc) {
            advisory.sample.cpu_mc
        } else if !soma_hook::is_plausible_mc(input_temp_mc) {
            input_temp_mc
        } else {
            advisory.sample.cpu_mc.max(input_temp_mc)
        };
        let effective_advisory = SomaAdvisoryInput {
            sample: soma_hook::ThermalSample {
                cpu_mc: effective_cpu_mc,
                gpu_mc: advisory.sample.gpu_mc,
            },
            ..advisory
        };

        let directive = self.soma_hook.evaluate(effective_advisory);
        let stock_mw = stock_snap.thermal_budget_mw as i64;
        let thermal_violation = stock_snap.thermal_critical_override
            || self.critical_battery_active
            || directive.emergency_stepdown
            || raw_sensor_fault;
        let safety_override = thermal_violation
            || self.low_battery_saver_active
            || self.sleep.state() != PowerState::Working;

        let bounded_cap = if !directive.advisory_valid || safety_override {
            stock_snap.cpu_pstate_cap_pct
        } else {
            stock_snap
                .cpu_pstate_cap_pct
                .min(directive.envelope.clock_cap_pct)
                .max(1)
        };
        let bounded_budget_mw = if bounded_cap == stock_snap.cpu_pstate_cap_pct {
            stock_snap.thermal_budget_mw
        } else {
            ((stock_snap.thermal_budget_mw as u64).saturating_mul(bounded_cap as u64)
                / (stock_snap.cpu_pstate_cap_pct.max(1) as u64)) as u32
        };
        let bounded_fan_floor = directive.fan_floor_pct.min(100);

        // Do NOT feed synthetic linearly-scaled stock_mw/soma_mw into soma_gate:
        // only record_soma_power_pair() accepts real paired power measurements.
        let gate_killed = if thermal_violation {
            self.soma_gate.record_thermal_violation(&self.soma_switch)
        } else {
            self.soma_gate.enforce_switch(&self.soma_switch)
        };

        match mode {
            AdvisoryMode::Shadow => {
                self.last_soma_hint = None;
                if gate_killed {
                    self.last_soma_shadow = None;
                    return;
                }
                self.last_soma_shadow = Some(SomaShadowSample {
                    stock_mw,
                    soma_mw: bounded_budget_mw as i64,
                    stock_pstate_cap_pct: stock_snap.cpu_pstate_cap_pct,
                    advisory_pstate_cap_pct: bounded_cap,
                    stock_fan_duty_pct: fan_update.duty_pct,
                    advisory_fan_floor_pct: bounded_fan_floor,
                    directive,
                    thermal_violation,
                    gate_killed,
                });
            }
            AdvisoryMode::On => {
                if gate_killed {
                    self.last_soma_shadow = None;
                    self.last_soma_hint = None;
                    return;
                }
                if !directive.advisory_valid || safety_override {
                    self.last_soma_hint = None;
                    return;
                }
                let applied_fan_duty = fan_update.duty_pct.max(bounded_fan_floor);
                fan_update.duty_pct = applied_fan_duty;
                fan_update.target_duty_pct = fan_update.target_duty_pct.max(bounded_fan_floor);
                self.last_soma_hint = Some(SomaAppliedHint {
                    cpu_pstate_cap_pct: bounded_cap,
                    thermal_budget_mw: bounded_budget_mw,
                    fan_duty_pct: applied_fan_duty,
                    directive,
                });
            }
            AdvisoryMode::Off => unreachable!(),
        }
    }

    /// Emits a [`GovernorSnapshot`] for Silk-Shell `QuickSettingsCenter` & Monitor.
    pub fn snapshot(&self) -> GovernorSnapshot {
        let mut snap = self.stock_snapshot();
        if self.soma_switch.is_on()
            && !snap.thermal_critical_override
            && !self.critical_battery_active
            && !self.low_battery_saver_active
            && self.sleep.state() == PowerState::Working
        {
            if let Some(hint) = self.last_soma_hint {
                snap.cpu_pstate_cap_pct = snap.cpu_pstate_cap_pct.min(hint.cpu_pstate_cap_pct);
                snap.thermal_budget_mw = snap.thermal_budget_mw.min(hint.thermal_budget_mw);
                snap.fan_duty_pct = snap.fan_duty_pct.max(hint.fan_duty_pct);
                snap.fan_target_duty_pct = snap.fan_target_duty_pct.max(hint.fan_duty_pct);
            }
        }
        snap
    }

    fn stock_snapshot(&self) -> GovernorSnapshot {
        let budget = self.active_profile.budget();
        let thermal_critical = self.fan.is_critical_override();

        let (cpu_turbo_enabled, cpu_pstate_cap_pct, thermal_budget_mw) = if thermal_critical {
            let throttled_cap = budget
                .cpu_pstate_cap_pct
                .min(self.config.thermal_throttle_cap_pct);
            let throttled_mw = budget.thermal_budget_mw / 2;
            (false, throttled_cap, throttled_mw)
        } else {
            (
                budget.turbo_enabled,
                budget.cpu_pstate_cap_pct,
                budget.thermal_budget_mw,
            )
        };

        GovernorSnapshot {
            requested_profile: self.requested_profile,
            active_profile: self.active_profile,
            fan_preset: budget.fan_preset,
            fan_duty_pct: self.last_fan_update.duty_pct,
            fan_target_duty_pct: self.last_fan_update.target_duty_pct,
            temp_mc: self.last_temp_mc,
            effective_temp_mc: self.last_fan_update.effective_temp_mc,
            thermal_critical_override: thermal_critical,
            cpu_turbo_enabled,
            cpu_pstate_cap_pct,
            thermal_budget_mw,
            dim_timeout_secs: budget.dim_timeout_secs,
            idle_sleep_timeout_secs: budget.idle_sleep_timeout_secs,
            epp: budget.epp,
            on_ac: self.on_ac,
            lid_open: self.lid_open,
            battery_percent: self.battery_percent,
            charge_state: self.eta.mode(),
            smoothed_rate_mw: self.eta.smoothed_rate_mw(),
            minutes_remaining: self.last_minutes_remaining,
            time_to_full_min: self.last_time_to_full_min,
            low_battery_saver_active: self.low_battery_saver_active,
            critical_battery_active: self.critical_battery_active,
            lid_suspend_suppressed: self.lid_suspend_suppressed,
            sleep_inhibited: self.last_inhibitors.any(),
            inhibitors: self.last_inhibitors,
            power_state: self.sleep.state(),
            sleep_telemetry: self.sleep.telemetry(),
            timestamp_ms: self.last_timestamp_ms,
        }
    }

    fn apply_effective_profile(&mut self, profile: PowerProfile) {
        self.active_profile = profile;
        let preset = profile.fan_preset();
        self.fan.set_preset(preset);
        self.fan.set_config(build_fan_config(preset, self.config));
    }

    fn initiate_sleep<Q, R>(
        &mut self,
        target: SleepTarget,
        reason: SleepReason,
        now_ms: u64,
        on_quiesce: Q,
        on_resume: R,
    ) -> GovernorAction
    where
        Q: FnMut(SleepDevice, SleepTarget) -> Result<(), ()>,
        R: FnMut(SleepDevice, SleepTarget) -> Result<(), ()>,
    {
        match self.sleep.enter_sleep(target, now_ms, on_quiesce, on_resume) {
            Ok(quiesced_devices) => GovernorAction::EnteredSleep {
                target,
                reason,
                quiesced_devices,
            },
            Err(SleepError::QuiesceAborted {
                target,
                failed_device_id,
                rolled_back,
                rollback_failed,
            }) => GovernorAction::SleepAborted {
                target,
                reason,
                failed_device_id,
                rolled_back,
                rollback_failed,
            },
            Err(_) => GovernorAction::None,
        }
    }
}

impl Default for AcpiPowerGovernor {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
const fn build_fan_config(preset: FanPreset, gov_cfg: GovernorConfig) -> FanControllerConfig {
    let mut cfg = preset.config();
    cfg.critical_temp_mc = gov_cfg.critical_temp_mc;
    if let Some(hyst) = gov_cfg.critical_hysteresis_mc {
        cfg.hysteresis_mc = hyst;
    }
    cfg
}

/// Resolves the sleep target honoring explicit soak/command request or `SLEEP_TARGET` policy.
/// Never silently downgrades an explicit S3 request to S0ix when firmware lacks S3 support.
pub fn resolve_sleep_target(
    explicit: Option<sleep_state::SleepTarget>,
    policy_target: u8,
    s3_ready: bool,
) -> Result<sleep_state::SleepTarget, &'static str> {
    use sleep_state::SleepTarget;
    match explicit {
        Some(SleepTarget::S3) => {
            if s3_ready { Ok(SleepTarget::S3) } else { Err("s3_unavailable") }
        }
        Some(other) => Ok(other),
        None => match policy_target {
            1 => Ok(SleepTarget::S0ix),
            2 => {
                if s3_ready { Ok(SleepTarget::S3) } else { Err("s3_unavailable") }
            }
            _ => Ok(if s3_ready { SleepTarget::S3 } else { SleepTarget::S0ix }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sleep_state::DeviceClass;

    fn sample_governor() -> AcpiPowerGovernor {
        let mut cfg = GovernorConfig::default_config();
        // Existing state-machine tests verify enabled lid/idle mechanics explicitly;
        // dedicated inhibitor tests construct `AcpiPowerGovernor::new()` directly.
        cfg.lid_close_sleep = true;
        cfg.auto_idle_sleep_on_ac = true;
        let mut gov = AcpiPowerGovernor::with_config(PowerProfile::Balanced, cfg);
        // Register out of topological order to verify Apps -> NetUsb -> Storage -> Display -> Platform.
        gov.register_sleep_device(SleepDevice::new(50, "acpi_platform", DeviceClass::Platform))
            .unwrap();
        gov.register_sleep_device(SleepDevice::new(30, "nvme0", DeviceClass::Storage))
            .unwrap();
        gov.register_sleep_device(SleepDevice::new(10, "silk_shell", DeviceClass::Apps))
            .unwrap();
        gov.register_sleep_device(SleepDevice::new(40, "sexgpu", DeviceClass::Display))
            .unwrap();
        gov.register_sleep_device(SleepDevice::new(20, "xhci_usb", DeviceClass::NetUsb))
            .unwrap();
        gov
    }

    #[test]
    fn profile_switching_coordinates_fan_preset_cpu_cap_and_idle_timeout() {
        let mut gov = sample_governor();

        // Start in Balanced.
        let s_bal = gov.snapshot();
        assert_eq!(s_bal.active_profile, PowerProfile::Balanced);
        assert_eq!(s_bal.fan_preset, FanPreset::Balanced);
        assert!(s_bal.cpu_turbo_enabled);
        assert_eq!(s_bal.cpu_pstate_cap_pct, 90);
        assert_eq!(s_bal.idle_sleep_timeout_secs, 600);

        // Switch to BatterySaver -> Silent fan, turbo off, 65% cap, 300s idle timeout.
        gov.set_profile(PowerProfile::BatterySaver);
        let t_saver = gov.update(
            GovernorInput {
                now_ms: 1_000,
                dt_ms: 1_000,
                temp_mc: 50 * MC_PER_C,
                on_ac: Some(false),
                battery_percent: Some(75),
                discharging: true,
                rate_mw: 10_000,
                remaining_mwh: 45_000,
                full_mwh: 60_000,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(t_saver.snapshot.active_profile, PowerProfile::BatterySaver);
        assert_eq!(t_saver.snapshot.fan_preset, FanPreset::Silent);
        assert_eq!(t_saver.snapshot.fan_duty_pct, 0); // Silent preset is 0 RPM at 50°C
        assert!(!t_saver.snapshot.cpu_turbo_enabled);
        assert_eq!(t_saver.snapshot.cpu_pstate_cap_pct, 65);
        assert_eq!(t_saver.snapshot.idle_sleep_timeout_secs, 300);
        assert_eq!(t_saver.snapshot.minutes_remaining, Some(270)); // 45Wh / 10W = 4.5h

        // Switch to Performance -> Performance fan, full turbo, 100% cap, 1800s idle timeout.
        gov.set_profile(PowerProfile::Performance);
        let t_perf = gov.update(
            GovernorInput {
                now_ms: 2_000,
                dt_ms: 1_000,
                temp_mc: 50 * MC_PER_C,
                on_ac: Some(true),
                battery_percent: Some(75),
                charging: true,
                discharging: false,
                rate_mw: 30_000,
                remaining_mwh: 45_000,
                full_mwh: 60_000,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(t_perf.snapshot.active_profile, PowerProfile::Performance);
        assert_eq!(t_perf.snapshot.fan_preset, FanPreset::Performance);
        assert_eq!(t_perf.snapshot.fan_target_duty_pct, 50); // Performance curve target at 50°C
        assert!(t_perf.snapshot.fan_duty_pct > 0); // Slew ramping up from 0%
        assert!(t_perf.snapshot.cpu_turbo_enabled);
        assert_eq!(t_perf.snapshot.cpu_pstate_cap_pct, 100);
        assert_eq!(t_perf.snapshot.idle_sleep_timeout_secs, 1_800);
    }

    #[test]
    fn thermal_emergency_forces_100_pct_fan_and_throttles_turbo_until_hysteresis_clears() {
        let mut gov = sample_governor();
        gov.set_profile(PowerProfile::Performance);

        // Normal warm load at 60°C: Performance fan target 70%, turbo enabled, 100% cap.
        let warm = gov.update(
            GovernorInput {
                now_ms: 1_000,
                dt_ms: 1_000,
                temp_mc: 60 * MC_PER_C,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(!warm.snapshot.thermal_critical_override);
        assert!(warm.snapshot.cpu_turbo_enabled);
        assert_eq!(warm.snapshot.cpu_pstate_cap_pct, 100);
        assert_eq!(warm.snapshot.fan_duty_pct, 70);

        // Sudden thermal spike to 95°C over 100ms: must immediately snap fan to 100% PWM
        // (bypassing slew limiter) AND throttle CPU turbo off + cap to 50%.
        let crit = gov.update(
            GovernorInput {
                now_ms: 1_100,
                dt_ms: 100,
                temp_mc: 95 * MC_PER_C,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(crit.snapshot.thermal_critical_override);
        assert_eq!(crit.snapshot.fan_duty_pct, 100);
        assert!(!crit.fan_update.slew_clamped);
        assert!(!crit.snapshot.cpu_turbo_enabled);
        assert_eq!(crit.snapshot.cpu_pstate_cap_pct, DEFAULT_THERMAL_THROTTLE_CAP_PCT);
        assert_eq!(
            crit.snapshot.thermal_budget_mw,
            PowerProfile::Performance.budget().thermal_budget_mw / 2
        );

        // Cool slightly to 94°C (within Performance 2°C hysteresis band: 95 - 2 = 93°C):
        // must remain in critical override with 100% PWM and throttled CPU.
        let still_hot = gov.update(
            GovernorInput {
                now_ms: 2_100,
                dt_ms: 1_000,
                temp_mc: 94 * MC_PER_C,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(still_hot.snapshot.thermal_critical_override);
        assert_eq!(still_hot.snapshot.fan_duty_pct, 100);
        assert!(!still_hot.snapshot.cpu_turbo_enabled);
        assert_eq!(still_hot.snapshot.cpu_pstate_cap_pct, DEFAULT_THERMAL_THROTTLE_CAP_PCT);

        // Cool to 93°C (<= 95°C - 2°C hysteresis): override clears, turbo & 100% cap restore.
        let cooled = gov.update(
            GovernorInput {
                now_ms: 3_100,
                dt_ms: 1_000,
                temp_mc: 93 * MC_PER_C,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(!cooled.snapshot.thermal_critical_override);
        assert!(cooled.snapshot.cpu_turbo_enabled);
        assert_eq!(cooled.snapshot.cpu_pstate_cap_pct, 100);
    }

    #[test]
    fn critical_battery_discharging_triggers_clean_s4_hibernate_quiesce() {
        let mut gov = sample_governor();
        gov.set_profile(PowerProfile::Performance);

        // At 10% discharging: low-battery saver drops effective profile to BatterySaver,
        // but does NOT hibernate yet.
        let low = gov.update(
            GovernorInput {
                now_ms: 1_000,
                dt_ms: 1_000,
                temp_mc: 45 * MC_PER_C,
                on_ac: Some(false),
                battery_percent: Some(10),
                charging: false,
                discharging: true,
                rate_mw: 12_000,
                remaining_mwh: 6_000,
                full_mwh: 60_000,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(low.action, GovernorAction::None);
        assert_eq!(low.snapshot.active_profile, PowerProfile::BatterySaver);
        assert!(low.snapshot.low_battery_saver_active);
        assert!(!low.snapshot.critical_battery_active);
        assert_eq!(low.snapshot.power_state, PowerState::Working);

        // At 3% while CHARGING on AC: must NOT trigger S4 hibernate.
        let charging_low = gov.update(
            GovernorInput {
                now_ms: 2_000,
                dt_ms: 1_000,
                temp_mc: 45 * MC_PER_C,
                on_ac: Some(true),
                battery_percent: Some(3),
                charging: true,
                discharging: false,
                rate_mw: 30_000,
                remaining_mwh: 1_800,
                full_mwh: 60_000,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(charging_low.action, GovernorAction::None);
        assert_eq!(charging_low.snapshot.power_state, PowerState::Working);
        assert_eq!(charging_low.snapshot.active_profile, PowerProfile::Performance);

        // Unplug at 3% discharging: must automatically initiate clean S4 hibernate
        // with strict topological quiesce order Apps -> NetUsb -> Storage -> Display -> Platform.
        let mut quiesce_order = [0u16; 5];
        let mut q_len = 0usize;
        let crit_bat = gov.update(
            GovernorInput {
                now_ms: 3_000,
                dt_ms: 1_000,
                temp_mc: 45 * MC_PER_C,
                on_ac: Some(false),
                battery_percent: Some(3),
                charging: false,
                discharging: true,
                rate_mw: 12_000,
                remaining_mwh: 1_800,
                full_mwh: 60_000,
                ..GovernorInput::default()
            },
            |dev, target| {
                assert_eq!(target, SleepTarget::S4);
                quiesce_order[q_len] = dev.id;
                q_len += 1;
                Ok(())
            },
            |_, _| Ok(()),
        );

        assert_eq!(
            crit_bat.action,
            GovernorAction::EnteredSleep {
                target: SleepTarget::S4,
                reason: SleepReason::CriticalBattery,
                quiesced_devices: 5,
            }
        );
        assert_eq!(quiesce_order, [10, 20, 30, 40, 50]);
        assert!(crit_bat.snapshot.critical_battery_active);
        assert_eq!(crit_bat.snapshot.power_state, PowerState::Sleeping(SleepTarget::S4));
        assert_eq!(crit_bat.snapshot.sleep_telemetry.s4_entries, 1);

        // LidOpen is masked in S4; PowerButton resumes in exact reverse topological order.
        assert_eq!(
            gov.wake_and_resume(WakeSource::LidOpen, 10_000, |_, _| Ok(())),
            Err(SleepError::WakeSourceMasked(WakeSource::LidOpen))
        );
        let mut resume_order = [0u16; 5];
        let mut r_len = 0usize;
        let report = gov
            .wake_and_resume(WakeSource::PowerButton, 10_500, |dev, target| {
                assert_eq!(target, SleepTarget::S4);
                resume_order[r_len] = dev.id;
                r_len += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(resume_order, [50, 40, 30, 20, 10]);
        assert_eq!(report.resumed_devices, 5);
        assert_eq!(gov.power_state(), PowerState::Working);
    }

    #[test]
    fn lid_close_triggers_s3_and_s0ix_suspend_and_lid_open_resumes() {
        let mut gov = sample_governor();

        // Establish initial lid-open state.
        let t0 = gov.update(
            GovernorInput {
                now_ms: 1_000,
                lid_open: Some(true),
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(t0.action, GovernorAction::None);
        assert_eq!(t0.snapshot.lid_open, Some(true));

        // 1. Default lid-close target is S3.
        let mut q_ids = [0u16; 5];
        let mut q_n = 0usize;
        let t_close = gov.update(
            GovernorInput {
                now_ms: 2_000,
                lid_open: Some(false),
                ..GovernorInput::default()
            },
            |dev, target| {
                assert_eq!(target, SleepTarget::S3);
                q_ids[q_n] = dev.id;
                q_n += 1;
                Ok(())
            },
            |_, _| Ok(()),
        );
        assert_eq!(
            t_close.action,
            GovernorAction::EnteredSleep {
                target: SleepTarget::S3,
                reason: SleepReason::LidClosed,
                quiesced_devices: 5,
            }
        );
        assert_eq!(q_ids, [10, 20, 30, 40, 50]);
        assert_eq!(t_close.snapshot.power_state, PowerState::Sleeping(SleepTarget::S3));

        // Opening the lid wakes and resumes S3 in exact reverse order.
        let mut r_ids = [0u16; 5];
        let mut r_n = 0usize;
        let t_open = gov.update(
            GovernorInput {
                now_ms: 12_000,
                lid_open: Some(true),
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |dev, target| {
                assert_eq!(target, SleepTarget::S3);
                r_ids[r_n] = dev.id;
                r_n += 1;
                Ok(())
            },
        );
        assert_eq!(r_ids, [50, 40, 30, 20, 10]);
        assert_eq!(t_open.snapshot.power_state, PowerState::Working);
        match t_open.action {
            GovernorAction::Resumed(report) => {
                assert_eq!(report.target, SleepTarget::S3);
                assert_eq!(report.wake_source, Some(WakeSource::LidOpen));
                assert_eq!(report.resumed_devices, 5);
                assert_eq!(report.sleep_duration_ms, 10_000);
            }
            other => panic!("expected Resumed(S3), got {:?}", other),
        }

        // 2. Reconfigure lid-close target to S0ix (Modern Standby) and repeat cycle.
        let mut cfg = gov.config();
        cfg.lid_close_target = SleepTarget::S0ix;
        gov.set_config(cfg);

        let t_s0ix = gov.update(
            GovernorInput {
                now_ms: 20_000,
                lid_open: Some(false),
                ..GovernorInput::default()
            },
            |_, target| {
                assert_eq!(target, SleepTarget::S0ix);
                Ok(())
            },
            |_, _| Ok(()),
        );
        assert_eq!(
            t_s0ix.action,
            GovernorAction::EnteredSleep {
                target: SleepTarget::S0ix,
                reason: SleepReason::LidClosed,
                quiesced_devices: 5,
            }
        );
        assert_eq!(t_s0ix.snapshot.power_state, PowerState::Sleeping(SleepTarget::S0ix));

        let t_s0ix_wake = gov.update(
            GovernorInput {
                now_ms: 25_000,
                lid_open: Some(true),
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, target| {
                assert_eq!(target, SleepTarget::S0ix);
                Ok(())
            },
        );
        assert_eq!(t_s0ix_wake.snapshot.power_state, PowerState::Working);
        assert_eq!(t_s0ix_wake.snapshot.sleep_telemetry.s3_entries, 1);
        assert_eq!(t_s0ix_wake.snapshot.sleep_telemetry.s0ix_entries, 1);
        assert_eq!(t_s0ix_wake.snapshot.sleep_telemetry.successful_resumes, 2);
    }

    #[test]
    fn docked_external_display_overrides_lid_close_suspend() {
        let mut gov = sample_governor();
        // Open lid with external display attached.
        let t0 = gov.update(
            GovernorInput {
                now_ms: 1_000,
                lid_open: Some(true),
                external_display_connected: true,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(t0.action, GovernorAction::None);
        assert!(!t0.snapshot.lid_suspend_suppressed);

        // Close lid while docked: stays Working and marks lid_suspend_suppressed.
        let t_closed = gov.update(
            GovernorInput {
                now_ms: 2_000,
                lid_open: Some(false),
                external_display_connected: true,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(t_closed.action, GovernorAction::None);
        assert_eq!(t_closed.snapshot.power_state, PowerState::Working);
        assert!(t_closed.snapshot.lid_suspend_suppressed);

        // Explicit sleep request still works even while docked.
        let explicit = gov.request_sleep(SleepTarget::S0ix, 3_000, |_, _| Ok(()), |_, _| Ok(()));
        assert!(matches!(explicit, GovernorAction::EnteredSleep { reason: SleepReason::UserRequested, .. }));
        let _ = gov.wake_and_resume(WakeSource::UsbHid, 4_000, |_, _| Ok(()));

        // Disconnecting external display + new lid close suspends normally.
        let _ = gov.update(
            GovernorInput { now_ms: 5_000, lid_open: Some(true), external_display_connected: false, ..GovernorInput::default() },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        let t_undocked = gov.update(
            GovernorInput { now_ms: 6_000, lid_open: Some(false), external_display_connected: false, ..GovernorInput::default() },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(matches!(t_undocked.action, GovernorAction::EnteredSleep { reason: SleepReason::LidClosed, .. }));
    }

    #[test]
    fn idle_timeout_respects_profile_and_aborted_quiesce_rolls_back_cleanly() {
        let mut gov = sample_governor();
        gov.set_profile(PowerProfile::BatterySaver); // 300s idle timeout

        // At 299s idle: still Working.
        let t_before = gov.update(
            GovernorInput {
                now_ms: 1_000,
                idle_secs: 299,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(t_before.action, GovernorAction::None);
        assert_eq!(t_before.snapshot.power_state, PowerState::Working);

        // At 300s idle: triggers S0ix; simulate nvme0 (id 30) failing quiesce ->
        // already-quiesced NetUsb (20) and Apps (10) roll back in reverse order.
        let mut rolled_back_ids = [0u16; 2];
        let mut rb_n = 0usize;
        let t_abort = gov.update(
            GovernorInput {
                now_ms: 2_000,
                idle_secs: 300,
                ..GovernorInput::default()
            },
            |dev, _| if dev.id == 30 { Err(()) } else { Ok(()) },
            |dev, _| {
                rolled_back_ids[rb_n] = dev.id;
                rb_n += 1;
                Ok(())
            },
        );
        assert_eq!(
            t_abort.action,
            GovernorAction::SleepAborted {
                target: SleepTarget::S0ix,
                reason: SleepReason::IdleTimeout,
                failed_device_id: 30,
                rolled_back: 2,
                rollback_failed: 0,
            }
        );
        assert_eq!(rolled_back_ids, [20, 10]);
        assert_eq!(t_abort.snapshot.power_state, PowerState::Working);
        assert_eq!(t_abort.snapshot.sleep_telemetry.quiesce_aborts, 1);
        assert_eq!(t_abort.snapshot.sleep_telemetry.rollback_resumes, 2);
    }

    #[test]
    fn snapshot_reflects_ewma_eta_and_profile_conversions() {
        let mut gov = sample_governor();

        // Feed steady 15 W discharge over 3 ticks -> 30 Wh remaining = 120 min ETA.
        for i in 0..3 {
            let tick = gov.update(
                GovernorInput {
                    now_ms: (i + 1) * 1_000,
                    dt_ms: 1_000,
                    temp_mc: 55 * MC_PER_C,
                    on_ac: Some(false),
                    lid_open: Some(true),
                    battery_percent: Some(50),
                    charging: false,
                    discharging: true,
                    rate_mw: 15_000,
                    remaining_mwh: 30_000,
                    full_mwh: 60_000,
                    idle_secs: 0,
                    external_display_connected: false,
                    tether_connected: false,
                    wake_lock_count: 0,
                },
                |_, _| Ok(()),
                |_, _| Ok(()),
            );
            assert_eq!(tick.snapshot.charge_state, ChargeState::Discharging);
            assert_eq!(tick.snapshot.smoothed_rate_mw, Some(15_000));
            assert_eq!(tick.snapshot.minutes_remaining, Some(120));
            assert_eq!(tick.snapshot.time_to_full_min, None);
            assert_eq!(tick.snapshot.battery_percent, Some(50));
            assert_eq!(tick.snapshot.on_ac, Some(false));
        }

        // Verify PowerProfile round-trips.
        for (idx, prof) in [
            PowerProfile::BatterySaver,
            PowerProfile::Balanced,
            PowerProfile::Performance,
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(PowerProfile::from_u8(idx as u8), Some(*prof));
            assert_eq!(prof.as_u8(), idx as u8);
            assert_eq!(
                PowerProfile::from_laptop_profile(prof.to_laptop_profile()),
                *prof
            );
        }
        assert_eq!(PowerProfile::from_u8(3), None);
    }

    #[test]
    fn soma_hook_default_off_shadow_on_and_safety_overrides() {
        let adv_decode = SomaAdvisoryInput {
            dvfs_phase_byte: 1, // Decode
            advisory_epoch: 10,
            current_epoch: 10,
            max_staleness: 5,
            sample: soma_hook::ThermalSample {
                cpu_mc: 86_000,
                gpu_mc: 55_000,
            },
            on_ac: true,
            tbt_slo_ms: 30,
            j_per_token_mj: 150,
            upcoming_phase: soma_hook::WorkloadPhase::Burst,
        };
        let input = GovernorInput {
            now_ms: 1_000,
            dt_ms: 1_000,
            temp_mc: 55 * MC_PER_C,
            on_ac: Some(true),
            lid_open: Some(true),
            battery_percent: Some(80),
            ..GovernorInput::default()
        };

        // 1. Default Off matches stock identically even with advisory staged.
        let stock_tick = sample_governor().update(input, |_, _| Ok(()), |_, _| Ok(()));
        let mut off_gov = sample_governor();
        assert_eq!(off_gov.soma_mode(), AdvisoryMode::Off);
        off_gov.set_soma_advisory(Some(adv_decode));
        let off_tick = off_gov.update(input, |_, _| Ok(()), |_, _| Ok(()));
        assert_eq!(off_tick, stock_tick);
        assert!(off_gov.last_soma_shadow().is_none());
        assert!(off_gov.last_soma_hint().is_none());
        assert_eq!(off_gov.soma_gate().pairs, 0);

        // 2. Shadow records counterfactual without mutating hardware output.
        let mut shadow_gov = sample_governor();
        shadow_gov.set_soma_mode(AdvisoryMode::Shadow);
        shadow_gov.set_soma_advisory(Some(adv_decode));
        let shadow_tick = shadow_gov.update(input, |_, _| Ok(()), |_, _| Ok(()));
        assert_eq!(shadow_tick, stock_tick);
        let sample = shadow_gov.last_soma_shadow().expect("shadow sample");
        assert_eq!(sample.stock_mw, 28_000);
        assert!(sample.soma_mw < sample.stock_mw);
        assert_eq!(sample.advisory_pstate_cap_pct, 69); // 72% * 97% thermal scale at 86C (9C headroom)
        assert!(sample.advisory_fan_floor_pct > shadow_tick.fan_update.duty_pct);
        assert!(!sample.thermal_violation);
        assert_eq!(shadow_gov.soma_gate().pairs, 0);
        assert_eq!(shadow_gov.soma_gate().wins, 0);
        assert!(!shadow_gov.soma_gate().promote_ready());

        // 3. On applies bounded P-state cap / power budget / fan pre-chill floor.
        let mut on_gov = sample_governor();
        on_gov.set_soma_mode(AdvisoryMode::On);
        on_gov.set_soma_advisory(Some(adv_decode));
        let on_tick = on_gov.update(input, |_, _| Ok(()), |_, _| Ok(()));
        assert_eq!(on_tick.snapshot.cpu_pstate_cap_pct, 69);
        assert_eq!(on_tick.snapshot.thermal_budget_mw, 21_466);
        assert!(on_tick.fan_update.duty_pct > stock_tick.fan_update.duty_pct);
        assert_eq!(on_tick.snapshot.fan_duty_pct, on_tick.fan_update.duty_pct);

        // Instant kill reverts snapshot immediately to stock values.
        on_gov.soma_switch().kill();
        let killed_snap = on_gov.snapshot();
        assert_eq!(killed_snap.cpu_pstate_cap_pct, stock_tick.snapshot.cpu_pstate_cap_pct);
        assert_eq!(killed_snap.thermal_budget_mw, stock_tick.snapshot.thermal_budget_mw);

        // 4. Stale advisory in On mode fails closed to stock (never clamps to 25% Idle).
        on_gov.set_soma_mode(AdvisoryMode::On);
        on_gov.set_soma_advisory(Some(SomaAdvisoryInput {
            current_epoch: 50,
            ..adv_decode
        }));
        let stale_tick = on_gov.update(input, |_, _| Ok(()), |_, _| Ok(()));
        assert_eq!(stale_tick, stock_tick);
        assert!(on_gov.last_soma_hint().is_none());

        // 5. Critical 95C thermal override ALWAYS wins over Soma.
        on_gov.set_soma_advisory(Some(adv_decode));
        let hot_tick = on_gov.update(
            GovernorInput {
                temp_mc: 95 * MC_PER_C,
                now_ms: 2_000,
                ..input
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(hot_tick.snapshot.thermal_critical_override);
        assert_eq!(hot_tick.fan_update.duty_pct, 100);
        assert!(!hot_tick.snapshot.cpu_turbo_enabled);
        assert_eq!(hot_tick.snapshot.cpu_pstate_cap_pct, DEFAULT_THERMAL_THROTTLE_CAP_PCT);
        assert!(on_gov.last_soma_hint().is_none());
        assert!(on_gov.last_soma_shadow().is_none());
        assert_eq!(on_gov.soma_mode(), AdvisoryMode::Off);
        assert!(on_gov.soma_gate().should_kill());
        assert_eq!(on_gov.soma_gate().thermal_violations, 1);

        // 6. Critical 3% low-battery discharging ALWAYS wins over Soma (triggers S4).
        let mut bat_gov = sample_governor();
        bat_gov.set_soma_mode(AdvisoryMode::On);
        bat_gov.set_soma_advisory(Some(SomaAdvisoryInput {
            on_ac: false,
            ..adv_decode
        }));
        let bat_tick = bat_gov.update(
            GovernorInput {
                now_ms: 3_000,
                on_ac: Some(false),
                battery_percent: Some(3),
                charging: false,
                discharging: true,
                ..input
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(
            bat_tick.action,
            GovernorAction::EnteredSleep {
                target: SleepTarget::S4,
                reason: SleepReason::CriticalBattery,
                quiesced_devices: 5,
            }
        );
        assert!(bat_gov.last_soma_hint().is_none());
        assert!(bat_gov.last_soma_shadow().is_none());
        assert_eq!(bat_gov.soma_mode(), AdvisoryMode::Off);
        assert!(bat_gov.soma_gate().should_kill());
        assert_eq!(bat_gov.soma_gate().thermal_violations, 1);
    }

    #[test]
    fn soma_shadow_100_ticks_without_measured_pairs_never_promotes() {
        let mut gov = sample_governor();
        gov.set_soma_mode(AdvisoryMode::Shadow);

        // 100 ticks alternating Idle (0) and Decode (1) with zero real power pairs.
        for i in 0..100u64 {
            let phase = (i % 2) as u8;
            gov.set_soma_advisory(Some(SomaAdvisoryInput {
                dvfs_phase_byte: phase,
                advisory_epoch: i,
                current_epoch: i,
                max_staleness: 5,
                sample: soma_hook::ThermalSample {
                    cpu_mc: 60_000,
                    gpu_mc: 50_000,
                },
                on_ac: true,
                tbt_slo_ms: 30,
                j_per_token_mj: 150,
                upcoming_phase: soma_hook::WorkloadPhase::Decode,
            }));
            let _ = gov.update(
                GovernorInput {
                    now_ms: (i + 1) * 1_000,
                    dt_ms: 1_000,
                    temp_mc: 55 * MC_PER_C,
                    ..GovernorInput::default()
                },
                |_, _| Ok(()),
                |_, _| Ok(()),
            );
            assert!(gov.last_soma_shadow().is_some());
        }

        // Synthetic advisory proposals MUST NOT populate soma_gate or allow promotion.
        assert_eq!(gov.soma_gate().pairs, 0);
        assert_eq!(gov.soma_gate().wins, 0);
        assert_eq!(gov.soma_gate().regressions, 0);
        assert!(!gov.soma_gate().promote_ready());

        // Real paired measurements via record_soma_power_pair advance the gate.
        for _ in 0..64 {
            assert_eq!(
                gov.record_soma_power_pair(28_000, 27_900, false),
                AdvisoryMode::Shadow
            );
        }
        assert_eq!(gov.soma_gate().pairs, 64);
        assert!(gov.soma_gate().promote_ready());

        // Switching to On and hitting a real thermal violation pair kills & clears caches.
        gov.set_soma_mode(AdvisoryMode::On);
        assert_eq!(
            gov.record_soma_power_pair(28_000, 27_900, true),
            AdvisoryMode::Off
        );
        assert!(gov.soma_gate().should_kill());
        assert!(gov.last_soma_shadow().is_none());
        assert!(gov.last_soma_hint().is_none());
    }

    #[test]
    fn soma_cross_checks_input_temp_and_clears_stale_shadow() {
        let cool_advisory = SomaAdvisoryInput {
            dvfs_phase_byte: 1, // Decode
            advisory_epoch: 1,
            current_epoch: 1,
            max_staleness: 5,
            sample: soma_hook::ThermalSample {
                cpu_mc: 55_000, // stale cool reading
                gpu_mc: 50_000,
            },
            on_ac: true,
            tbt_slo_ms: 30,
            j_per_token_mj: 150,
            upcoming_phase: soma_hook::WorkloadPhase::Burst,
        };

        // 1. Stale cool advisory in Shadow cannot mask a 90°C input.temp_mc spike.
        let mut gov = sample_governor();
        gov.set_soma_mode(AdvisoryMode::Shadow);
        gov.set_soma_advisory(Some(cool_advisory));
        let _ = gov.update(
            GovernorInput {
                now_ms: 1_000,
                temp_mc: 90 * MC_PER_C,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        let shadow = gov.last_soma_shadow().expect("shadow sample");
        // At 90°C CPU (5°C headroom), thermal_scale_pct = 85% -> clock_cap = 72*85/100 = 61%.
        assert_eq!(shadow.advisory_pstate_cap_pct, 61);
        assert_eq!(shadow.advisory_fan_floor_pct, 100);
        assert!(!shadow.thermal_violation);

        // Clearing pending_soma_advisory clears last_soma_shadow immediately.
        gov.set_soma_advisory(None);
        assert!(gov.last_soma_shadow().is_none());

        // 2. Real 95°C input.temp_mc spike with stale 55°C advisory trips kill in On mode.
        gov.set_soma_mode(AdvisoryMode::On);
        gov.set_soma_advisory(Some(cool_advisory));
        let hot_tick = gov.update(
            GovernorInput {
                now_ms: 2_000,
                temp_mc: 95 * MC_PER_C,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(hot_tick.snapshot.thermal_critical_override);
        assert_eq!(hot_tick.fan_update.duty_pct, 100);
        assert_eq!(gov.soma_mode(), AdvisoryMode::Off);
        assert!(gov.soma_gate().should_kill());
        assert_eq!(gov.soma_gate().pairs, 0);
        assert_eq!(gov.soma_gate().thermal_violations, 1);
        assert!(gov.last_soma_shadow().is_none());
        assert!(gov.last_soma_hint().is_none());

        // 3. Implausible input.temp_mc sensor fault with cool advisory also trips kill in On mode.
        let mut fault_gov = sample_governor();
        fault_gov.set_soma_mode(AdvisoryMode::On);
        fault_gov.set_soma_advisory(Some(cool_advisory));
        let _ = fault_gov.update(
            GovernorInput {
                now_ms: 3_000,
                temp_mc: -50_000,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(fault_gov.soma_mode(), AdvisoryMode::Off);
        assert!(fault_gov.soma_gate().should_kill());
        assert_eq!(fault_gov.soma_gate().thermal_violations, 1);
        assert!(fault_gov.last_soma_shadow().is_none());
        assert!(fault_gov.last_soma_hint().is_none());
    }

    #[test]
    fn bst_pair_tracker_no_synthetic_pairs_when_unqualified() {
        let mut gov = sample_governor();
        let mut tracker = BstPairTracker::new();

        // 1. Default Off mode: zero gate pairs and zero serial logs.
        let off_ac = tracker.observe(&mut gov, Some(15_000), false, false);
        assert_eq!(off_ac, BstPairOutcome::OffBaseline { baseline_mw: None });
        assert!(!tracker.should_log(1_000, off_ac));
        let off_zero = tracker.observe(&mut gov, Some(0), true, false);
        assert_eq!(off_zero, BstPairOutcome::OffBaseline { baseline_mw: None });
        let off_none = tracker.observe(&mut gov, None, true, false);
        assert_eq!(off_none, BstPairOutcome::OffBaseline { baseline_mw: None });
        assert_eq!(tracker.soma_stock_baseline_mw, None);
        assert_eq!(gov.soma_gate().pairs, 0);

        // 2. Shadow without any prior Off baseline: never fabricates a pair.
        gov.set_soma_mode(AdvisoryMode::Shadow);
        let no_base = tracker.observe(&mut gov, Some(14_000), true, false);
        assert_eq!(
            no_base,
            BstPairOutcome::Skipped {
                mode: AdvisoryMode::Shadow,
                thermal_tripped: false,
            }
        );
        assert_eq!(gov.soma_gate().pairs, 0);
        assert!(tracker.should_log(2_000, no_base));
        // Rate-limited within 10s window.
        assert!(!tracker.should_log(3_000, no_base));
        assert!(tracker.should_log(12_000, no_base));

        // 3. Establish real Off discharging baseline, then verify AC / charging / 0 / None / overflow skip.
        gov.set_soma_mode(AdvisoryMode::Off);
        let base = tracker.observe(&mut gov, Some(18_000), true, false);
        assert_eq!(
            base,
            BstPairOutcome::OffBaseline {
                baseline_mw: Some(18_000)
            }
        );
        assert!(!tracker.should_log(13_000, base));
        // Zero reading in Off must not clobber valid baseline.
        let keep = tracker.observe(&mut gov, Some(0), true, false);
        assert_eq!(
            keep,
            BstPairOutcome::OffBaseline {
                baseline_mw: Some(18_000)
            }
        );

        gov.set_soma_mode(AdvisoryMode::Shadow);
        for (rate, discharging) in [
            (Some(16_000), false),            // on AC or charging
            (Some(0), true),                  // zero rate
            (None, true),                     // absent rate
            (Some(u32::MAX as u64 + 1), true), // out of u32 range
        ] {
            let out = tracker.observe(&mut gov, rate, discharging, false);
            assert_eq!(
                out,
                BstPairOutcome::Skipped {
                    mode: AdvisoryMode::Shadow,
                    thermal_tripped: false,
                }
            );
        }
        assert_eq!(gov.soma_gate().pairs, 0);
    }

    #[test]
    fn bst_pair_tracker_records_real_pair_and_reverts_on_thermal_violation() {
        let mut gov = sample_governor();
        let mut tracker = BstPairTracker::new();

        // Capture real stock discharging baseline while Off.
        assert_eq!(
            tracker.observe(&mut gov, Some(20_000), true, false),
            BstPairOutcome::OffBaseline {
                baseline_mw: Some(20_000)
            }
        );

        // Switch to Shadow and record real discharging _BST sample -> real regret = -2_000 mW.
        gov.set_soma_mode(AdvisoryMode::Shadow);
        let rec = tracker.observe(&mut gov, Some(18_000), true, false);
        assert_eq!(
            rec,
            BstPairOutcome::Recorded {
                stock_mw: 20_000,
                soma_mw: 18_000,
                mode_before: AdvisoryMode::Shadow,
                mode_after: AdvisoryMode::Shadow,
                thermal_violation: false,
            }
        );
        assert_eq!(gov.soma_gate().pairs, 1);
        assert_eq!(gov.soma_gate().wins, 1);
        assert_eq!(gov.soma_gate().mean_regret_mw(), Some(-2_000));
        assert!(tracker.should_log(1_000, rec));
        assert!(!tracker.should_log(5_000, rec));

        // Switch to On and hit thermal_violation WITH a real discharging pair -> immediate kill + revert.
        gov.set_soma_mode(AdvisoryMode::On);
        let killed = tracker.observe(&mut gov, Some(19_000), true, true);
        assert_eq!(
            killed,
            BstPairOutcome::Recorded {
                stock_mw: 20_000,
                soma_mw: 19_000,
                mode_before: AdvisoryMode::On,
                mode_after: AdvisoryMode::Off,
                thermal_violation: true,
            }
        );
        assert_eq!(gov.soma_mode(), AdvisoryMode::Off);
        assert!(gov.soma_gate().should_kill());
        assert_eq!(gov.soma_gate().pairs, 2);
        assert_eq!(gov.soma_gate().thermal_violations, 1);
        // Immediate kill bypasses the 10s rate limit.
        assert!(tracker.should_log(6_000, killed));

        // Thermal violation while On with NO valid pair (on AC / no baseline) also reverts without fake pairs.
        let mut ac_gov = sample_governor();
        let mut ac_tracker = BstPairTracker::new();
        ac_gov.set_soma_mode(AdvisoryMode::On);
        let ac_kill = ac_tracker.observe(&mut ac_gov, Some(0), false, true);
        assert_eq!(
            ac_kill,
            BstPairOutcome::Skipped {
                mode: AdvisoryMode::Off,
                thermal_tripped: true,
            }
        );
        assert_eq!(ac_gov.soma_mode(), AdvisoryMode::Off);
        assert!(ac_gov.soma_gate().should_kill());
        assert_eq!(ac_gov.soma_gate().pairs, 0);
        assert_eq!(ac_gov.soma_gate().thermal_violations, 1);
        assert!(ac_tracker.should_log(7_000, ac_kill));
    }

    #[test]
    fn sleep_policy_disables_lid_close_suspend_and_respects_target() {
        let mut gov = sample_governor();
        // Start with lid open, then configure SLEEP_ON_LID_CLOSE = 0 and SLEEP_TARGET = 1 (s0ix).
        let _ = gov.update(
            GovernorInput {
                now_ms: 1_000,
                dt_ms: 1_000,
                temp_mc: 45 * MC_PER_C,
                on_ac: Some(true),
                lid_open: Some(true),
                battery_percent: Some(90),
                charging: false,
                discharging: false,
                rate_mw: 0,
                remaining_mwh: 0,
                full_mwh: 0,
                idle_secs: 0,
                external_display_connected: false,
                tether_connected: false,
                wake_lock_count: 0,
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );

        gov.set_sleep_policy(false, true, 1, true);
        assert_eq!(gov.config().lid_close_sleep, false);
        assert_eq!(gov.config().lid_close_target, SleepTarget::S0ix);

        // Lid closes while SLEEP_ON_LID_CLOSE == 0: governor must NOT enter sleep.
        let tick = gov.update(
            GovernorInput {
                now_ms: 2_000,
                dt_ms: 1_000,
                temp_mc: 45 * MC_PER_C,
                on_ac: Some(true),
                lid_open: Some(false),
                battery_percent: Some(90),
                charging: false,
                discharging: false,
                rate_mw: 0,
                remaining_mwh: 0,
                full_mwh: 0,
                idle_secs: 0,
                external_display_connected: false,
                tether_connected: false,
                wake_lock_count: 0,
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(tick.action, GovernorAction::None);
        assert_eq!(gov.power_state(), PowerState::Working);

        // Re-open lid, enable lid_close_sleep with preferred S0ix target, and close again.
        let _ = gov.update(
            GovernorInput {
                now_ms: 3_000,
                dt_ms: 1_000,
                temp_mc: 45 * MC_PER_C,
                on_ac: Some(true),
                lid_open: Some(true),
                battery_percent: Some(90),
                charging: false,
                discharging: false,
                rate_mw: 0,
                remaining_mwh: 0,
                full_mwh: 0,
                idle_secs: 0,
                external_display_connected: false,
                tether_connected: false,
                wake_lock_count: 0,
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        gov.set_sleep_policy(true, true, 1, true);
        let tick2 = gov.update(
            GovernorInput {
                now_ms: 4_000,
                dt_ms: 1_000,
                temp_mc: 45 * MC_PER_C,
                on_ac: Some(true),
                lid_open: Some(false),
                battery_percent: Some(90),
                charging: false,
                discharging: false,
                rate_mw: 0,
                remaining_mwh: 0,
                full_mwh: 0,
                idle_secs: 0,
                external_display_connected: false,
                tether_connected: false,
                wake_lock_count: 0,
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(matches!(
            tick2.action,
            GovernorAction::EnteredSleep {
                target: SleepTarget::S0ix,
                reason: SleepReason::LidClosed,
                ..
            }
        ));

        // Explicit target selection rejects S3 when s3_ready == false (no silent downgrade).
        assert_eq!(
            resolve_sleep_target(Some(SleepTarget::S3), 0, false),
            Err("s3_unavailable")
        );
        assert_eq!(
            resolve_sleep_target(None, 2, false),
            Err("s3_unavailable")
        );
        assert_eq!(
            resolve_sleep_target(None, 1, true),
            Ok(SleepTarget::S0ix)
        );
        assert_eq!(
            resolve_sleep_target(None, 0, true),
            Ok(SleepTarget::S3)
        );
    }

    #[test]
    fn inhibitor_ac_default_no_idle_sleep() {
        // Default first-boot governor: never idle-sleep on AC and opt-in lid sleep off.
        let mut gov = AcpiPowerGovernor::new();
        gov.register_sleep_device(SleepDevice::new(10, "silk_shell", DeviceClass::Apps))
            .unwrap();
        assert!(!gov.config().auto_idle_sleep_on_ac);
        assert!(!gov.config().lid_close_sleep);

        let ac_idle = gov.update(
            GovernorInput {
                now_ms: 1_000,
                on_ac: Some(true),
                idle_secs: 1800,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(ac_idle.action, GovernorAction::None);
        assert!(ac_idle.snapshot.inhibitors.ac_idle_disabled);
        assert_eq!(gov.power_state(), PowerState::Working);

        // Lid close on default first boot stays awake too (opt-in until 100-cycle soak passes).
        let _ = gov.update(
            GovernorInput { now_ms: 2_000, on_ac: Some(false), lid_open: Some(true), ..GovernorInput::default() },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        let lid_closed = gov.update(
            GovernorInput { now_ms: 3_000, on_ac: Some(false), lid_open: Some(false), ..GovernorInput::default() },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(lid_closed.action, GovernorAction::None);
        assert_eq!(gov.power_state(), PowerState::Working);

        // On battery (unplugged), idle timeout CAN trigger when uninhibited.
        let _ = gov.update(
            GovernorInput { now_ms: 4_000, on_ac: Some(false), lid_open: Some(true), ..GovernorInput::default() },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        let bat_idle = gov.update(
            GovernorInput {
                now_ms: 5_000,
                on_ac: Some(false),
                idle_secs: 600,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(matches!(
            bat_idle.action,
            GovernorAction::EnteredSleep { reason: SleepReason::IdleTimeout, .. }
        ));
    }

    #[test]
    fn inhibitor_tether_connected_blocks_idle_and_lid_sleep() {
        let mut gov = sample_governor();
        let _ = gov.update(
            GovernorInput {
                now_ms: 1_000,
                lid_open: Some(true),
                tether_connected: true,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );

        let idle = gov.update(
            GovernorInput {
                now_ms: 2_000,
                on_ac: Some(false),
                idle_secs: 3600,
                tether_connected: true,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(idle.action, GovernorAction::None);
        assert!(idle.snapshot.inhibitors.tether_connected);

        let lid = gov.update(
            GovernorInput {
                now_ms: 3_000,
                on_ac: Some(false),
                lid_open: Some(false),
                tether_connected: true,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(lid.action, GovernorAction::None);
        assert!(lid.snapshot.lid_suspend_suppressed);
        assert_eq!(gov.power_state(), PowerState::Working);
    }

    #[test]
    fn inhibitor_ac_external_display_blocks_idle_and_lid_sleep() {
        let mut gov = sample_governor();
        // Even if ignore_lid_when_docked is turned off, AC + external display inhibits both.
        let mut cfg = gov.config();
        cfg.ignore_lid_when_docked = false;
        gov.set_config(cfg);

        let _ = gov.update(
            GovernorInput {
                now_ms: 1_000,
                on_ac: Some(true),
                lid_open: Some(true),
                external_display_connected: true,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );

        let idle = gov.update(
            GovernorInput {
                now_ms: 2_000,
                on_ac: Some(true),
                idle_secs: 3600,
                external_display_connected: true,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(idle.action, GovernorAction::None);
        assert!(idle.snapshot.inhibitors.ac_external_display);

        let lid = gov.update(
            GovernorInput {
                now_ms: 3_000,
                on_ac: Some(true),
                lid_open: Some(false),
                external_display_connected: true,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(lid.action, GovernorAction::None);
        assert!(lid.snapshot.lid_suspend_suppressed);
        assert_eq!(gov.power_state(), PowerState::Working);
    }

    #[test]
    fn inhibitor_wake_lock_blocks_idle_and_lid_sleep() {
        let mut gov = sample_governor();
        let _ = gov.update(
            GovernorInput {
                now_ms: 1_000,
                lid_open: Some(true),
                wake_lock_count: 1,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );

        let idle = gov.update(
            GovernorInput {
                now_ms: 2_000,
                on_ac: Some(false),
                idle_secs: 3600,
                wake_lock_count: 2,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(idle.action, GovernorAction::None);
        assert!(idle.snapshot.inhibitors.wake_lock);

        let lid = gov.update(
            GovernorInput {
                now_ms: 3_000,
                on_ac: Some(false),
                lid_open: Some(false),
                wake_lock_count: 1,
                ..GovernorInput::default()
            },
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert_eq!(lid.action, GovernorAction::None);
        assert!(lid.snapshot.lid_suspend_suppressed);
        assert_eq!(gov.power_state(), PowerState::Working);
    }
}
