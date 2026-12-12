// SPDX-License-Identifier: GPL-3.0-only
//! Thermal-aware unattended nightly loop (`Fnords` & `EgmRecovery`) integrated
//! with `sexacpi` thermal/power budgets and immediate user-activity preemption.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::crypto::hash_uri_of;
use crate::error::SomaDaemonError;

/// Default thermal ceiling for unattended nightly Fnords/EGM jobs (`78.0 °C` in millidegrees C),
/// safely below `sexacpi`'s `95.0 °C` critical trip (`DEFAULT_CRITICAL_TEMP_MC`).
pub const DEFAULT_NIGHTLY_THERMAL_CEILING_MC: i32 = 78_000;
/// Default minimum user idle time before starting unattended nightly jobs (5 minutes).
pub const DEFAULT_MIN_IDLE_MS: u64 = 300_000;
/// Default minimum `sexacpi` thermal power budget required (20 W = 20_000 mW).
pub const DEFAULT_MIN_THERMAL_BUDGET_MW: u32 = 20_000;

/// Converts ACPI decikelvin (`sex_pdx::power::Sensors::hottest_decikelvin`) to millidegrees Celsius.
#[inline]
pub const fn decikelvin_to_mc(decikelvin: u32) -> i32 {
    (decikelvin as i32) * 100 - 273_150
}

/// Mirror of `servers/sexacpi/src/power_governor.rs::PowerProfile`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcpiPowerProfile {
    BatterySaver = 0,
    Balanced = 1,
    Performance = 2,
}

impl AcpiPowerProfile {
    pub const fn default_budget_mw(self) -> u32 {
        match self {
            Self::BatterySaver => 15_000,
            Self::Balanced => 28_000,
            Self::Performance => 45_000,
        }
    }
}

/// Live `sexacpi` thermal, power, and user-idle telemetry consumed by [`NightlyLoop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcpiThermalTelemetry {
    pub on_ac: bool,
    pub battery_percent: Option<u8>,
    pub user_active: bool,
    pub idle_ms: u64,
    pub hottest_temp_mc: i32,
    pub thermal_critical: bool,
    pub sleeping: bool,
    pub power_profile: AcpiPowerProfile,
    pub thermal_budget_mw: u32,
    pub current_package_mw: u32,
}

impl AcpiThermalTelemetry {
    /// Builds telemetry from `sex_pdx::power::Sensors`-style values plus idle/power counters.
    pub fn from_acpi_sensors(
        on_ac: bool,
        battery_percent: Option<u8>,
        hottest_decikelvin: u32,
        thermal_critical: bool,
        sleeping: bool,
        power_profile: AcpiPowerProfile,
        current_package_mw: u32,
        user_active: bool,
        idle_ms: u64,
    ) -> Self {
        Self {
            on_ac,
            battery_percent,
            user_active,
            idle_ms,
            hottest_temp_mc: decikelvin_to_mc(hottest_decikelvin),
            thermal_critical,
            sleeping,
            power_profile,
            thermal_budget_mw: power_profile.default_budget_mw(),
            current_package_mw,
        }
    }
}

/// Policy thresholds gating unattended nightly `Fnords` / `EgmRecovery` execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NightlyThermalPolicy {
    pub thermal_ceiling_mc: i32,
    pub min_idle_ms: u64,
    pub min_thermal_budget_mw: u32,
    pub min_headroom_mw: u32,
}

impl Default for NightlyThermalPolicy {
    fn default() -> Self {
        Self {
            thermal_ceiling_mc: DEFAULT_NIGHTLY_THERMAL_CEILING_MC,
            min_idle_ms: DEFAULT_MIN_IDLE_MS,
            min_thermal_budget_mw: DEFAULT_MIN_THERMAL_BUDGET_MW,
            min_headroom_mw: 5_000,
        }
    }
}

/// Kind of unattended nightly self-improvement job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NightlyJobKind {
    /// Failure/noise-directed contrastive refinement.
    Fnords,
    /// Episodic Gradient Memory consolidation & recovery.
    EgmRecovery,
}

impl NightlyJobKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fnords => "fnords",
            Self::EgmRecovery => "egm-recovery",
        }
    }
}

/// Reason a nightly job did not start or yielded mid-execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldReason {
    UserActivityDetected,
    UserNotIdleEnough,
    UnpluggedOnBattery,
    ThermalCeilingExceeded,
    ThermalCriticalTripped,
    ThermalBudgetInsufficient,
    SystemSleeping,
}

impl YieldReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserActivityDetected => "user-activity-detected",
            Self::UserNotIdleEnough => "idle-threshold-not-met",
            Self::UnpluggedOnBattery => "unplugged-on-battery",
            Self::ThermalCeilingExceeded => "thermal-ceiling-exceeded",
            Self::ThermalCriticalTripped => "thermal-critical-tripped",
            Self::ThermalBudgetInsufficient => "sexacpi-thermal-budget-insufficient",
            Self::SystemSleeping => "system-sleeping",
        }
    }
}

/// Active or suspended nightly job progress.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NightlyJob {
    pub job_id: u64,
    pub kind: NightlyJobKind,
    pub candidate_craft_id: String,
    pub step: u32,
    pub total_steps: u32,
}

/// Observable state of the nightly loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NightlyState {
    Idle,
    Running(NightlyJob),
    Yielded { job: NightlyJob, reason: YieldReason },
}

/// Result of a single [`NightlyLoop::tick`] evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NightlyTickOutcome {
    /// Nothing queued and system idle.
    NoPendingWork,
    /// Preconditions unmet before or during work; yielded immediately without advancing steps.
    Yielded(YieldReason),
    /// Advanced one bounded micro-step (`step` of `total_steps`).
    Stepped {
        job_id: u64,
        kind: NightlyJobKind,
        step: u32,
        total_steps: u32,
    },
    /// Nightly job finished and emitted a candidate `.craft` artifact digest for staging.
    Completed {
        job_id: u64,
        kind: NightlyJobKind,
        candidate_craft_id: String,
        artifact_hash_uri: String,
    },
}

/// Thermal-aware nightly Fnords / EGM recovery coordinator.
pub struct NightlyLoop {
    policy: NightlyThermalPolicy,
    queue: VecDeque<NightlyJob>,
    active: Option<NightlyJob>,
    yielded: Option<(NightlyJob, YieldReason)>,
    completed_artifacts: Vec<(u64, NightlyJobKind, String, String)>,
    steps_executed: u64,
    yield_count: u64,
    immediate_user_yields: u64,
}

impl NightlyLoop {
    pub fn new(policy: NightlyThermalPolicy) -> Self {
        Self {
            policy,
            queue: VecDeque::new(),
            active: None,
            yielded: None,
            completed_artifacts: Vec::new(),
            steps_executed: 0,
            yield_count: 0,
            immediate_user_yields: 0,
        }
    }

    pub fn policy(&self) -> &NightlyThermalPolicy {
        &self.policy
    }

    pub fn steps_executed(&self) -> u64 {
        self.steps_executed
    }

    pub fn yield_count(&self) -> u64 {
        self.yield_count
    }

    pub fn immediate_user_yields(&self) -> u64 {
        self.immediate_user_yields
    }

    pub fn completed_artifacts(&self) -> &[(u64, NightlyJobKind, String, String)] {
        &self.completed_artifacts
    }

    /// Returns the current [`NightlyState`].
    pub fn state(&self) -> NightlyState {
        if let Some(ref job) = self.active {
            NightlyState::Running(job.clone())
        } else if let Some((ref job, reason)) = self.yielded {
            NightlyState::Yielded {
                job: job.clone(),
                reason,
            }
        } else {
            NightlyState::Idle
        }
    }

    /// Queues an unattended `Fnords` or `EgmRecovery` job.
    pub fn enqueue_job(
        &mut self,
        job_id: u64,
        kind: NightlyJobKind,
        candidate_craft_id: impl Into<String>,
        total_steps: u32,
    ) -> Result<(), SomaDaemonError> {
        let candidate_craft_id = candidate_craft_id.into();
        if total_steps == 0 || candidate_craft_id.is_empty() {
            return Err(SomaDaemonError::ThermalOrActivityDenied(String::from(
                "nightly job requires non-empty craft_id and total_steps > 0",
            )));
        }
        self.queue.push_back(NightlyJob {
            job_id,
            kind,
            candidate_craft_id,
            step: 0,
            total_steps,
        });
        Ok(())
    }

    /// Evaluates `sexacpi` thermal/power/idle preconditions.
    pub fn check_preconditions(&self, t: &AcpiThermalTelemetry) -> Result<(), YieldReason> {
        if t.sleeping {
            return Err(YieldReason::SystemSleeping);
        }
        if !t.on_ac {
            return Err(YieldReason::UnpluggedOnBattery);
        }
        if t.user_active {
            return Err(YieldReason::UserActivityDetected);
        }
        if t.idle_ms < self.policy.min_idle_ms {
            return Err(YieldReason::UserNotIdleEnough);
        }
        if t.thermal_critical {
            return Err(YieldReason::ThermalCriticalTripped);
        }
        if t.hottest_temp_mc > self.policy.thermal_ceiling_mc {
            return Err(YieldReason::ThermalCeilingExceeded);
        }
        let headroom = t.thermal_budget_mw.saturating_sub(t.current_package_mw);
        if t.thermal_budget_mw < self.policy.min_thermal_budget_mw
            || headroom < self.policy.min_headroom_mw
        {
            return Err(YieldReason::ThermalBudgetInsufficient);
        }
        Ok(())
    }

    /// Immediately yields any running nightly job when user activity arrives (keyboard/mouse/IPC).
    pub fn notify_user_activity(&mut self) -> bool {
        if let Some(job) = self.active.take() {
            self.yielded = Some((job, YieldReason::UserActivityDetected));
            self.yield_count += 1;
            self.immediate_user_yields += 1;
            true
        } else {
            false
        }
    }

    /// Runs one bounded thermal-aware tick. Never executes work if preconditions fail.
    pub fn tick(&mut self, telemetry: &AcpiThermalTelemetry) -> NightlyTickOutcome {
        if let Err(reason) = self.check_preconditions(telemetry) {
            if let Some(job) = self.active.take() {
                self.yielded = Some((job, reason));
                self.yield_count += 1;
                if reason == YieldReason::UserActivityDetected {
                    self.immediate_user_yields += 1;
                }
                return NightlyTickOutcome::Yielded(reason);
            }
            if self.yielded.is_some() || !self.queue.is_empty() {
                return NightlyTickOutcome::Yielded(reason);
            }
            return NightlyTickOutcome::NoPendingWork;
        }

        if self.active.is_none() {
            if let Some((job, _)) = self.yielded.take() {
                self.active = Some(job);
            } else if let Some(job) = self.queue.pop_front() {
                self.active = Some(job);
            } else {
                return NightlyTickOutcome::NoPendingWork;
            }
        }

        let mut job = self.active.take().expect("just populated");
        job.step += 1;
        self.steps_executed += 1;

        if job.step >= job.total_steps {
            let artifact_seed = format!(
                "soma-nightly:{}:{}:{}:{}",
                job.kind.as_str(),
                job.job_id,
                job.candidate_craft_id,
                job.total_steps
            );
            let artifact_hash_uri = hash_uri_of(artifact_seed.as_bytes());
            self.completed_artifacts.push((
                job.job_id,
                job.kind,
                job.candidate_craft_id.clone(),
                artifact_hash_uri.clone(),
            ));
            NightlyTickOutcome::Completed {
                job_id: job.job_id,
                kind: job.kind,
                candidate_craft_id: job.candidate_craft_id,
                artifact_hash_uri,
            }
        } else {
            let outcome = NightlyTickOutcome::Stepped {
                job_id: job.job_id,
                kind: job.kind,
                step: job.step,
                total_steps: job.total_steps,
            };
            self.active = Some(job);
            outcome
        }
    }
}
