// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ring-3 ACPI & sleep policy extracted from ring 0 (Phase K-Ext 3).
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero external dependencies, and
//! integer-only arithmetic (`+soft-float` safe).
//!
//! Owns four policy surfaces intended to run in `servers/sexacpi` (ring 3) while
//! ring 0 retains only fixed-hardware mechanism (FADT reset/S5, SCI route,
//! filtered firmware window enforcement, and MONITOR/MWAIT execution):
//!
//! 1. [`CStateGovernor`]: Selects the deepest safe C-state (`C1`..`C10`) given
//!    predicted idle duration, exit-latency QoS budgets (e.g., 360 Hz display
//!    or 2.67 ms audio), and per-core residency telemetry.
//! 2. [`SleepWakeController`]: Deterministic S0ix / s2idle state machine built
//!    for 100-consecutive-cycle x17/A14 sleep-wake reliability, with wake
//!    reason tracking, sleep-inhibit leases, and critical-battery override.
//! 3. [`FirmwareWindowFilter`]: Pure allowlist/denylist validator ensuring
//!    ring-3 ACPI I/O port, MMIO, and PCI config requests refuse RAM,
//!    kernel-owned ports, and active device BARs (`docs/DESIGN_GUARDRAILS.md` §1).
//! 4. [`ButtonPolicy`]: Configurable lid-close, power-button, and AC adapter
//!    policy (including clamshell mode when an external display is connected).

#![no_std]
#![forbid(unsafe_code)]

// ═════════════════════════════════════════════════════════════════════════════
// 1. C-State & MWAIT Governor
// ═════════════════════════════════════════════════════════════════════════════

/// Maximum number of logical CPU cores tracked for residency telemetry.
pub const MAX_CORES: usize = 64;

/// Number of C-state levels modeled (`C1`, `C1E`, `C3`, `C6`, `C8`, `C10`).
pub const CSTATE_COUNT: usize = 6;

/// Rolling idle duration sample window per core.
pub const HISTORY_SAMPLES: usize = 8;

/// Recommended exit-latency ceiling (microseconds) for a 360 Hz display
/// (`2_777 us` frame period; keeps wake jitter well under 4% of a frame).
pub const QOS_DISPLAY_360HZ_LATENCY_US: u32 = 100;

/// Recommended exit-latency ceiling (microseconds) for 2.67 ms (`2_670 us`)
/// low-latency audio pipelines (e.g., 128 frames @ 48 kHz).
pub const QOS_AUDIO_2_67MS_LATENCY_US: u32 = 150;

/// Supported x86 C-state levels in increasing depth order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum CStateLevel {
    C1 = 0,
    C1E = 1,
    C3 = 2,
    C6 = 3,
    C8 = 4,
    C10 = 5,
}

impl CStateLevel {
    /// Converts a level to its fixed array index `0..CSTATE_COUNT`.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// All C-state levels from shallowest (`C1`) to deepest (`C10`).
    pub const ALL: [CStateLevel; CSTATE_COUNT] = [
        CStateLevel::C1,
        CStateLevel::C1E,
        CStateLevel::C3,
        CStateLevel::C6,
        CStateLevel::C8,
        CStateLevel::C10,
    ];
}

/// Static characteristics of a single C-state entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CStateDesc {
    pub level: CStateLevel,
    /// EAX hint passed to `MWAIT` (`0x00` for C1, `0x01` C1E, `0x10` C3, `0x20` C6, `0x40` C8, `0x60` C10).
    pub mwait_hint: u32,
    /// Worst-case exit latency in microseconds.
    pub exit_latency_us: u32,
    /// Minimum stay in microseconds required to break even on entry/exit energy.
    pub target_residency_us: u32,
    /// Whether firmware/policy permits entering this state.
    pub enabled: bool,
}

impl CStateDesc {
    pub const fn new(
        level: CStateLevel,
        mwait_hint: u32,
        exit_latency_us: u32,
        target_residency_us: u32,
        enabled: bool,
    ) -> Self {
        Self {
            level,
            mwait_hint,
            exit_latency_us,
            target_residency_us,
            enabled,
        }
    }
}

/// Active QoS latency constraints that bound C-state depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QoSBudget {
    /// Power-profile latency ceiling in microseconds (e.g., 100 / 500 / 1000 us).
    pub profile_limit_us: u32,
    /// Optional active 360 Hz display scanout / compositor latency ceiling.
    pub display_360hz_active: bool,
    /// Optional active 2.67 ms low-latency audio stream ceiling.
    pub audio_2_67ms_active: bool,
    /// Explicit caller override ceiling (e.g., from a realtime deadline task).
    pub explicit_limit_us: Option<u32>,
}

impl QoSBudget {
    pub const fn new(profile_limit_us: u32) -> Self {
        Self {
            profile_limit_us,
            display_360hz_active: false,
            audio_2_67ms_active: false,
            explicit_limit_us: None,
        }
    }

    /// Computes the tightest (minimum) allowed exit latency in microseconds.
    pub const fn effective_limit_us(&self) -> u32 {
        let mut limit = self.profile_limit_us;
        if self.display_360hz_active && QOS_DISPLAY_360HZ_LATENCY_US < limit {
            limit = QOS_DISPLAY_360HZ_LATENCY_US;
        }
        if self.audio_2_67ms_active && QOS_AUDIO_2_67MS_LATENCY_US < limit {
            limit = QOS_AUDIO_2_67MS_LATENCY_US;
        }
        if let Some(exp) = self.explicit_limit_us {
            if exp < limit {
                limit = exp;
            }
        }
        limit
    }
}

/// Rolling per-core idle duration history for integer typical-interval prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleHistory {
    samples: [u32; HISTORY_SAMPLES],
    cursor: usize,
    filled: usize,
}

impl IdleHistory {
    pub const fn new() -> Self {
        Self {
            samples: [0; HISTORY_SAMPLES],
            cursor: 0,
            filled: 0,
        }
    }

    /// Records an observed idle duration in microseconds.
    pub fn record(&mut self, duration_us: u32) {
        self.samples[self.cursor] = duration_us;
        self.cursor = (self.cursor + 1) % HISTORY_SAMPLES;
        if self.filled < HISTORY_SAMPLES {
            self.filled += 1;
        }
    }

    /// Computes the typical recent idle duration (microseconds) when samples
    /// cluster tightly, dropping up to 3 high outliers (integer-only menu heuristic).
    pub fn typical_us(&self) -> Option<u32> {
        if self.filled < HISTORY_SAMPLES {
            return None;
        }
        let mut cap = u32::MAX;
        for _ in 0..3 {
            let mut count = 0u64;
            let mut sum = 0u64;
            let mut max_val = 0u32;
            let mut i = 0;
            while i < HISTORY_SAMPLES {
                let v = self.samples[i];
                if v <= cap {
                    count += 1;
                    sum += v as u64;
                    if v > max_val {
                        max_val = v;
                    }
                }
                i += 1;
            }
            if count < (HISTORY_SAMPLES as u64 * 3) / 4 {
                return None;
            }
            let avg = sum / count;
            let mut var_sum = 0u64;
            i = 0;
            while i < HISTORY_SAMPLES {
                let v = self.samples[i];
                if v <= cap {
                    let diff = if (v as u64) >= avg {
                        (v as u64) - avg
                    } else {
                        avg - (v as u64)
                    };
                    var_sum = var_sum.saturating_add(diff.saturating_mul(diff));
                }
                i += 1;
            }
            let variance = var_sum / count;
            // Tight cluster: variance <= 400 us^2 (stddev <= 20 us), or stddev < mean / 6.
            if variance <= 400 || avg.saturating_mul(avg) > variance.saturating_mul(36) {
                return Some(avg as u32);
            }
            cap = max_val.saturating_sub(1);
        }
        None
    }
}

impl Default for IdleHistory {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-core C-state residency and misprediction telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreResidencyTelemetry {
    pub entries: [u64; CSTATE_COUNT],
    pub residency_us: [u64; CSTATE_COUNT],
    /// Count of times actual idle was shorter than the chosen state's target residency.
    pub early_wakes: u64,
    pub history: IdleHistory,
}

impl CoreResidencyTelemetry {
    pub const fn new() -> Self {
        Self {
            entries: [0; CSTATE_COUNT],
            residency_us: [0; CSTATE_COUNT],
            early_wakes: 0,
            history: IdleHistory::new(),
        }
    }

    /// Total idle entries across all C-states on this core.
    pub fn total_entries(&self) -> u64 {
        let mut total = 0u64;
        let mut i = 0;
        while i < CSTATE_COUNT {
            total = total.saturating_add(self.entries[i]);
            i += 1;
        }
        total
    }

    /// Total microseconds spent idle across all C-states on this core.
    pub fn total_residency_us(&self) -> u64 {
        let mut total = 0u64;
        let mut i = 0;
        while i < CSTATE_COUNT {
            total = total.saturating_add(self.residency_us[i]);
            i += 1;
        }
        total
    }
}

impl Default for CoreResidencyTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of a [`CStateGovernor::select`] decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CStateSelection {
    pub level: CStateLevel,
    pub mwait_hint: u32,
    pub exit_latency_us: u32,
    pub target_residency_us: u32,
    /// Effective idle prediction after combining timer horizon and core history.
    pub effective_idle_us: u32,
}

/// Ring-3 C-state and MWAIT selector with per-core telemetry.
pub struct CStateGovernor {
    states: [CStateDesc; CSTATE_COUNT],
    cores: [CoreResidencyTelemetry; MAX_CORES],
}

impl CStateGovernor {
    /// Creates a governor populated with standard x86 / Tiger Lake-H / Zen 4
    /// C1..C10 descriptors (`C1`, `C1E`, `C3`, `C6`, `C8`, `C10`).
    pub const fn new() -> Self {
        Self {
            states: [
                CStateDesc::new(CStateLevel::C1, 0x00, 2, 2, true),
                CStateDesc::new(CStateLevel::C1E, 0x01, 10, 20, true),
                CStateDesc::new(CStateLevel::C3, 0x10, 70, 140, true),
                CStateDesc::new(CStateLevel::C6, 0x20, 120, 250, true),
                CStateDesc::new(CStateLevel::C8, 0x40, 200, 450, true),
                CStateDesc::new(CStateLevel::C10, 0x60, 260, 600, true),
            ],
            cores: [CoreResidencyTelemetry::new(); MAX_CORES],
        }
    }

    /// Replaces the descriptor for `desc.level` (e.g., from firmware `_CST`).
    pub fn configure_state(&mut self, desc: CStateDesc) {
        self.states[desc.level.index()] = desc;
    }

    /// Enables or disables a specific C-state level (`C1` always remains available as fallback).
    pub fn set_enabled(&mut self, level: CStateLevel, enabled: bool) {
        if level == CStateLevel::C1 {
            self.states[0].enabled = true;
        } else {
            self.states[level.index()].enabled = enabled;
        }
    }

    /// Returns the descriptor for `level`.
    pub const fn descriptor(&self, level: CStateLevel) -> CStateDesc {
        self.states[level.index()]
    }

    /// Selects the deepest safe C-state for `core` given the predicted idle
    /// duration until the next timer (`predicted_idle_us`) and exit latency
    /// ceiling (`latency_budget_us`).
    pub fn select(
        &self,
        core: usize,
        predicted_idle_us: u32,
        latency_budget_us: u32,
    ) -> CStateSelection {
        let effective_idle_us = match self.cores.get(core).and_then(|c| c.history.typical_us()) {
            Some(typ) if typ < predicted_idle_us => typ,
            _ => predicted_idle_us,
        };

        let mut chosen = self.states[CStateLevel::C1.index()];
        let mut i = CSTATE_COUNT;
        while i > 0 {
            i -= 1;
            let desc = self.states[i];
            if desc.enabled
                && desc.exit_latency_us <= latency_budget_us
                && desc.target_residency_us <= effective_idle_us
            {
                chosen = desc;
                break;
            }
        }

        CStateSelection {
            level: chosen.level,
            mwait_hint: chosen.mwait_hint,
            exit_latency_us: chosen.exit_latency_us,
            target_residency_us: chosen.target_residency_us,
            effective_idle_us,
        }
    }

    /// Convenience wrapper that evaluates [`QoSBudget::effective_limit_us`].
    pub fn select_with_qos(
        &self,
        core: usize,
        predicted_idle_us: u32,
        qos: QoSBudget,
    ) -> CStateSelection {
        self.select(core, predicted_idle_us, qos.effective_limit_us())
    }

    /// Records the actual idle residency after a core wakes from `level`.
    pub fn record_residency(&mut self, core: usize, level: CStateLevel, actual_idle_us: u32) {
        let Some(tel) = self.cores.get_mut(core) else {
            return;
        };
        let idx = level.index();
        tel.entries[idx] = tel.entries[idx].saturating_add(1);
        tel.residency_us[idx] = tel.residency_us[idx].saturating_add(actual_idle_us as u64);
        if actual_idle_us < self.states[idx].target_residency_us {
            tel.early_wakes = tel.early_wakes.saturating_add(1);
        }
        tel.history.record(actual_idle_us);
    }

    /// Returns per-core residency telemetry, or `None` if `core >= MAX_CORES`.
    pub fn telemetry(&self, core: usize) -> Option<&CoreResidencyTelemetry> {
        self.cores.get(core)
    }

    /// Aggregates total entries for `level` across all cores.
    pub fn total_entries_for(&self, level: CStateLevel) -> u64 {
        let idx = level.index();
        let mut sum = 0u64;
        let mut c = 0;
        while c < MAX_CORES {
            sum = sum.saturating_add(self.cores[c].entries[idx]);
            c += 1;
        }
        sum
    }
}

impl Default for CStateGovernor {
    fn default() -> Self {
        Self::new()
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. S0ix / s2idle Sleep-Wake State Machine
// ═════════════════════════════════════════════════════════════════════════════

/// Maximum simultaneous sleep-inhibit leases tracked by [`SleepWakeController`].
pub const MAX_INHIBIT_LEASES: usize = 32;

/// Number of wake reason categories tracked in telemetry.
pub const WAKE_REASON_COUNT: usize = 6;

/// Deterministic states of the S0ix / s2idle lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepState {
    Awake,
    PreparingDevices,
    QuiescingDma,
    EnteringS0ix,
    ResumingDevices,
    Aborted,
}

/// Hardware or policy cause that woke the system from S0ix / s2idle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WakeReason {
    Lid = 0,
    PowerButton = 1,
    Keyboard = 2,
    Rtc = 3,
    Usb = 4,
    Unknown = 5,
}

impl WakeReason {
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Reason a sleep transition was aborted before returning to `Awake`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortReason {
    DevicePrepareTimeout,
    DmaQuiesceFailed,
    SpuriousWakeDuringEntry,
    DeviceResumeTimeout,
    CallerCancelled,
}

/// Errors returned by [`SleepWakeController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepError {
    /// Sleep refused because one or more sleep-inhibit leases are active and
    /// battery is not critical.
    Inhibited { active_leases: u32 },
    /// Operation is invalid in the current [`SleepState`].
    InvalidTransition { from: SleepState },
    /// All [`MAX_INHIBIT_LEASES`] lease slots are already in use.
    LeaseTableFull,
    /// Lease ID was not found or already released.
    UnknownLease,
}

/// Opaque handle for an active sleep-inhibit lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InhibitLeaseId(pub u32);

/// Context evaluated when requesting S0ix entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepRequest {
    /// Current battery charge percent (0..=100), if a battery is present.
    pub battery_percent: Option<u8>,
    /// True if firmware or policy flagged critical battery (overrides inhibit leases).
    pub critical_battery: bool,
}

impl SleepRequest {
    pub const fn normal() -> Self {
        Self {
            battery_percent: None,
            critical_battery: false,
        }
    }

    pub const fn critical(battery_percent: u8) -> Self {
        Self {
            battery_percent: Some(battery_percent),
            critical_battery: true,
        }
    }
}

/// Deterministic S0ix / s2idle sleep-wake state machine.
pub struct SleepWakeController {
    state: SleepState,
    leases: [Option<u32>; MAX_INHIBIT_LEASES],
    next_lease_id: u32,
    active_lease_count: u32,
    critical_battery_threshold_pct: u8,
    completed_cycles: u64,
    aborted_cycles: u64,
    critical_overrides: u64,
    last_wake_reason: Option<WakeReason>,
    last_abort_reason: Option<AbortReason>,
    wake_counts: [u64; WAKE_REASON_COUNT],
}

impl SleepWakeController {
    /// Default critical battery threshold (2%, matching `sex_pdx::power::Sensors`).
    pub const DEFAULT_CRITICAL_BATTERY_PCT: u8 = 2;

    pub const fn new() -> Self {
        Self {
            state: SleepState::Awake,
            leases: [None; MAX_INHIBIT_LEASES],
            next_lease_id: 1,
            active_lease_count: 0,
            critical_battery_threshold_pct: Self::DEFAULT_CRITICAL_BATTERY_PCT,
            completed_cycles: 0,
            aborted_cycles: 0,
            critical_overrides: 0,
            last_wake_reason: None,
            last_abort_reason: None,
            wake_counts: [0; WAKE_REASON_COUNT],
        }
    }

    /// Configures the battery percentage at or below which sleep-inhibit leases
    /// are overridden.
    pub fn set_critical_battery_threshold(&mut self, percent: u8) {
        self.critical_battery_threshold_pct = if percent > 100 { 100 } else { percent };
    }

    pub const fn state(&self) -> SleepState {
        self.state
    }

    pub const fn inhibit_count(&self) -> u32 {
        self.active_lease_count
    }

    pub const fn completed_cycles(&self) -> u64 {
        self.completed_cycles
    }

    pub const fn aborted_cycles(&self) -> u64 {
        self.aborted_cycles
    }

    pub const fn critical_overrides(&self) -> u64 {
        self.critical_overrides
    }

    pub const fn last_wake_reason(&self) -> Option<WakeReason> {
        self.last_wake_reason
    }

    pub const fn last_abort_reason(&self) -> Option<AbortReason> {
        self.last_abort_reason
    }

    pub const fn wake_count(&self, reason: WakeReason) -> u64 {
        self.wake_counts[reason.index()]
    }

    /// Acquires a sleep-inhibit lease (e.g., active audio/video playback,
    /// firmware update, or tether transfer).
    pub fn acquire_inhibit_lease(&mut self) -> Result<InhibitLeaseId, SleepError> {
        let mut i = 0;
        while i < MAX_INHIBIT_LEASES {
            if self.leases[i].is_none() {
                let id = self.next_lease_id;
                self.next_lease_id = self.next_lease_id.wrapping_add(1);
                if self.next_lease_id == 0 {
                    self.next_lease_id = 1;
                }
                self.leases[i] = Some(id);
                self.active_lease_count = self.active_lease_count.saturating_add(1);
                return Ok(InhibitLeaseId(id));
            }
            i += 1;
        }
        Err(SleepError::LeaseTableFull)
    }

    /// Releases a previously acquired sleep-inhibit lease.
    pub fn release_inhibit_lease(&mut self, lease: InhibitLeaseId) -> Result<(), SleepError> {
        let mut i = 0;
        while i < MAX_INHIBIT_LEASES {
            if self.leases[i] == Some(lease.0) {
                self.leases[i] = None;
                self.active_lease_count = self.active_lease_count.saturating_sub(1);
                return Ok(());
            }
            i += 1;
        }
        Err(SleepError::UnknownLease)
    }

    /// `Awake -> PreparingDevices`.
    ///
    /// Refuses sleep if `inhibit_count() > 0` unless `req.critical_battery` is
    /// set or `req.battery_percent` is at or below the critical threshold.
    pub fn begin_sleep(&mut self, req: SleepRequest) -> Result<SleepState, SleepError> {
        if self.state != SleepState::Awake {
            return Err(SleepError::InvalidTransition { from: self.state });
        }
        let is_critical = req.critical_battery
            || matches!(
                req.battery_percent,
                Some(pct) if pct <= self.critical_battery_threshold_pct
            );
        if self.active_lease_count > 0 {
            if !is_critical {
                return Err(SleepError::Inhibited {
                    active_leases: self.active_lease_count,
                });
            }
            self.critical_overrides = self.critical_overrides.saturating_add(1);
        }
        self.last_abort_reason = None;
        self.state = SleepState::PreparingDevices;
        Ok(self.state)
    }

    /// `PreparingDevices -> QuiescingDma`.
    pub fn devices_prepared(&mut self) -> Result<SleepState, SleepError> {
        if self.state != SleepState::PreparingDevices {
            return Err(SleepError::InvalidTransition { from: self.state });
        }
        self.state = SleepState::QuiescingDma;
        Ok(self.state)
    }

    /// `QuiescingDma -> EnteringS0ix`.
    pub fn dma_quiesced(&mut self) -> Result<SleepState, SleepError> {
        if self.state != SleepState::QuiescingDma {
            return Err(SleepError::InvalidTransition { from: self.state });
        }
        self.state = SleepState::EnteringS0ix;
        Ok(self.state)
    }

    /// `EnteringS0ix -> ResumingDevices`. Records the hardware wake reason.
    pub fn wake_triggered(&mut self, reason: WakeReason) -> Result<SleepState, SleepError> {
        if self.state != SleepState::EnteringS0ix {
            return Err(SleepError::InvalidTransition { from: self.state });
        }
        self.last_wake_reason = Some(reason);
        let idx = reason.index();
        self.wake_counts[idx] = self.wake_counts[idx].saturating_add(1);
        self.state = SleepState::ResumingDevices;
        Ok(self.state)
    }

    /// `ResumingDevices -> Awake`. Completes one full sleep-wake cycle.
    pub fn devices_resumed(&mut self) -> Result<SleepState, SleepError> {
        if self.state != SleepState::ResumingDevices {
            return Err(SleepError::InvalidTransition { from: self.state });
        }
        self.completed_cycles = self.completed_cycles.saturating_add(1);
        self.state = SleepState::Awake;
        Ok(self.state)
    }

    /// Aborts an in-progress sleep or resume transition (`-> Aborted`).
    pub fn abort(&mut self, reason: AbortReason) -> Result<SleepState, SleepError> {
        if self.state == SleepState::Awake || self.state == SleepState::Aborted {
            return Err(SleepError::InvalidTransition { from: self.state });
        }
        self.aborted_cycles = self.aborted_cycles.saturating_add(1);
        self.last_abort_reason = Some(reason);
        self.state = SleepState::Aborted;
        Ok(self.state)
    }

    /// Recovers from [`SleepState::Aborted`] back to [`SleepState::Awake`]
    /// once devices have been restored to D0.
    pub fn recover_to_awake(&mut self) -> Result<SleepState, SleepError> {
        if self.state != SleepState::Aborted {
            return Err(SleepError::InvalidTransition { from: self.state });
        }
        self.state = SleepState::Awake;
        Ok(self.state)
    }
}

impl Default for SleepWakeController {
    fn default() -> Self {
        Self::new()
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 3. Filtered Firmware Window Allowlist (`docs/DESIGN_GUARDRAILS.md` §1)
// ═════════════════════════════════════════════════════════════════════════════

/// Maximum memory-map entries tracked by [`FirmwareWindowFilter`].
pub const MAX_MEM_REGIONS: usize = 64;

/// Maximum active device BAR ranges tracked by [`FirmwareWindowFilter`].
pub const MAX_ACTIVE_BARS: usize = 64;

/// Maximum top-level PCIe hot-plug bridge bus ranges tracked.
pub const MAX_HOTPLUG_PORTS: usize = 16;

/// Physical memory classification mirroring Limine's memory map types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryRegionKind {
    /// Usable system RAM (Limine type 0): always denied.
    UsableRam,
    /// Firmware-reserved MMIO / chipset region (Limine type 1): allowed if not an active BAR.
    ReservedFirmware,
    /// ACPI reclaimable tables (Limine type 2): read-only allowed, writes denied.
    AcpiReclaimable,
    /// ACPI NVS (Limine type 3): read/write allowed for firmware AML.
    AcpiNvs,
    /// Bootloader reclaimable (Limine type 5): always denied.
    BootloaderReclaimable,
    /// Kernel image and modules (Limine type 6): always denied.
    KernelAndModules,
    /// Boot framebuffer (Limine type 7): always denied.
    Framebuffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryRegion {
    pub base: u64,
    pub length: u64,
    pub kind: MemoryRegionKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveBar {
    pub base: u64,
    pub length: u64,
}

/// Top-level hot-plug port bus range `(own_bus, first_subordinate, last_subordinate)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HotplugPortRange {
    pub own_bus: u8,
    pub first_bus: u8,
    pub last_bus: u8,
}

/// Reason a firmware window request was denied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenyReason {
    InvalidWidth,
    UnalignedAccess,
    AddressOverflow,
    KernelOwnedPort,
    UsableRam,
    BootloaderReclaimable,
    KernelMemory,
    Framebuffer,
    AcpiReclaimableWrite,
    ActiveDeviceBar,
    UnmappedFirmwareMemory,
    PciOffsetOutOfBounds,
    PciBarWriteOutsideHotplug,
}

/// Decision returned by [`FirmwareWindowFilter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowDecision {
    Allow,
    Deny(DenyReason),
}

/// Pure allowlist/denylist validator for ring-3 ACPI (`sexacpi`) hardware
/// window accesses (`FW_IO`, `FW_MEM`, `FW_PCI`).
pub struct FirmwareWindowFilter {
    regions: [Option<MemoryRegion>; MAX_MEM_REGIONS],
    region_count: usize,
    bars: [Option<ActiveBar>; MAX_ACTIVE_BARS],
    bar_count: usize,
    hotplug_ports: [Option<HotplugPortRange>; MAX_HOTPLUG_PORTS],
    hotplug_count: usize,
}

impl FirmwareWindowFilter {
    /// Kernel-owned legacy I/O port ranges (inclusive start, exclusive end)
    /// that ring-3 firmware AML must never touch:
    /// PIC1, PIC2, PIT, PS/2 data, PS/2 cmd, COM1 serial, PCI legacy CF8..D00.
    pub const KERNEL_OWNED_PORTS: [(u32, u32); 7] = [
        (0x0020, 0x0022), // Master PIC
        (0x00A0, 0x00A2), // Slave PIC
        (0x0040, 0x0044), // PIT
        (0x0060, 0x0061), // PS/2 keyboard/mouse data
        (0x0064, 0x0065), // PS/2 controller status/command
        (0x03F8, 0x0400), // COM1 serial console
        (0x0CF8, 0x0D00), // Legacy PCI config ports (must use FW_PCI)
    ];

    pub const fn new() -> Self {
        Self {
            regions: [None; MAX_MEM_REGIONS],
            region_count: 0,
            bars: [None; MAX_ACTIVE_BARS],
            bar_count: 0,
            hotplug_ports: [None; MAX_HOTPLUG_PORTS],
            hotplug_count: 0,
        }
    }

    /// Registers a physical memory map entry. Returns `false` if full or zero-length.
    pub fn add_memory_region(&mut self, region: MemoryRegion) -> bool {
        if region.length == 0
            || region.base.checked_add(region.length).is_none()
            || self.region_count >= MAX_MEM_REGIONS
        {
            return false;
        }
        self.regions[self.region_count] = Some(region);
        self.region_count += 1;
        true
    }

    /// Registers an active PCI device MMIO BAR that firmware must never access.
    pub fn add_active_bar(&mut self, base: u64, length: u64) -> bool {
        if length == 0
            || base.checked_add(length).is_none()
            || self.bar_count >= MAX_ACTIVE_BARS
        {
            return false;
        }
        self.bars[self.bar_count] = Some(ActiveBar { base, length });
        self.bar_count += 1;
        true
    }

    /// Registers a PCIe hot-plug bridge range recorded at BOOT.
    pub fn add_hotplug_port(&mut self, port: HotplugPortRange) -> bool {
        if port.first_bus > port.last_bus || self.hotplug_count >= MAX_HOTPLUG_PORTS {
            return false;
        }
        self.hotplug_ports[self.hotplug_count] = Some(port);
        self.hotplug_count += 1;
        true
    }

    /// Validates a ring-3 `FW_IO` port access (`width` must be 1, 2, or 4).
    pub fn check_io_port(&self, port: u16, width: u8) -> WindowDecision {
        if !matches!(width, 1 | 2 | 4) {
            return WindowDecision::Deny(DenyReason::InvalidWidth);
        }
        let start = port as u32;
        let end = start + width as u32;
        if end > 0x1_0000 {
            return WindowDecision::Deny(DenyReason::AddressOverflow);
        }
        let mut i = 0;
        while i < Self::KERNEL_OWNED_PORTS.len() {
            let (lo, hi) = Self::KERNEL_OWNED_PORTS[i];
            if start < hi && end > lo {
                return WindowDecision::Deny(DenyReason::KernelOwnedPort);
            }
            i += 1;
        }
        WindowDecision::Allow
    }

    /// Validates a ring-3 `FW_MEM` physical MMIO access (`width` must be 1, 2, 4, or 8).
    ///
    /// Deny always wins: any overlap with usable RAM, bootloader-reclaimable,
    /// kernel/modules, framebuffer, active device BARs, or writes to ACPI
    /// reclaimable tables is refused. Access must be fully covered by an
    /// allowed firmware region (`ReservedFirmware`, `AcpiNvs`, or read-only `AcpiReclaimable`).
    pub fn check_mmio(&self, address: u64, width: u8, write: bool) -> WindowDecision {
        if !matches!(width, 1 | 2 | 4 | 8) {
            return WindowDecision::Deny(DenyReason::InvalidWidth);
        }
        if address % (width as u64) != 0 {
            return WindowDecision::Deny(DenyReason::UnalignedAccess);
        }
        let Some(end) = address.checked_add(width as u64) else {
            return WindowDecision::Deny(DenyReason::AddressOverflow);
        };

        // 1. Refuse any overlap with active device BARs.
        let mut i = 0;
        while i < self.bar_count {
            if let Some(bar) = self.bars[i] {
                let bar_end = bar.base.saturating_add(bar.length);
                if address < bar_end && end > bar.base {
                    return WindowDecision::Deny(DenyReason::ActiveDeviceBar);
                }
            }
            i += 1;
        }

        // 2. Refuse any overlap with forbidden memory map regions and verify
        //    an explicit allowlist region covers the entire access.
        let mut covered_by_allowed = false;
        i = 0;
        while i < self.region_count {
            if let Some(r) = self.regions[i] {
                let r_end = r.base.saturating_add(r.length);
                if address < r_end && end > r.base {
                    match r.kind {
                        MemoryRegionKind::UsableRam => {
                            return WindowDecision::Deny(DenyReason::UsableRam);
                        }
                        MemoryRegionKind::BootloaderReclaimable => {
                            return WindowDecision::Deny(DenyReason::BootloaderReclaimable);
                        }
                        MemoryRegionKind::KernelAndModules => {
                            return WindowDecision::Deny(DenyReason::KernelMemory);
                        }
                        MemoryRegionKind::Framebuffer => {
                            return WindowDecision::Deny(DenyReason::Framebuffer);
                        }
                        MemoryRegionKind::AcpiReclaimable => {
                            if write {
                                return WindowDecision::Deny(DenyReason::AcpiReclaimableWrite);
                            }
                            if address >= r.base && end <= r_end {
                                covered_by_allowed = true;
                            }
                        }
                        MemoryRegionKind::ReservedFirmware | MemoryRegionKind::AcpiNvs => {
                            if address >= r.base && end <= r_end {
                                covered_by_allowed = true;
                            }
                        }
                    }
                }
            }
            i += 1;
        }

        if covered_by_allowed {
            WindowDecision::Allow
        } else {
            WindowDecision::Deny(DenyReason::UnmappedFirmwareMemory)
        }
    }

    /// Returns whether `bus` lies strictly below a top-level hot-plug port
    /// (a port whose own bus is not itself inside another hot-plug range).
    pub fn is_below_top_hotplug_port(&self, bus: u8) -> bool {
        let mut i = 0;
        while i < self.hotplug_count {
            if let Some(p) = self.hotplug_ports[i] {
                if bus >= p.first_bus && bus <= p.last_bus {
                    let mut own_nested = false;
                    let mut j = 0;
                    while j < self.hotplug_count {
                        if let Some(other) = self.hotplug_ports[j] {
                            if p.own_bus >= other.first_bus && p.own_bus <= other.last_bus {
                                own_nested = true;
                                break;
                            }
                        }
                        j += 1;
                    }
                    if !own_nested {
                        return true;
                    }
                }
            }
            i += 1;
        }
        false
    }

    /// Validates a ring-3 `FW_PCI` configuration space access.
    pub fn check_pci_config(
        &self,
        segment: u16,
        bus: u8,
        offset: u16,
        width: u8,
        write: bool,
    ) -> WindowDecision {
        if !matches!(width, 1 | 2 | 4) {
            return WindowDecision::Deny(DenyReason::InvalidWidth);
        }
        let end = offset as u32 + width as u32;
        if end > 4096 {
            return WindowDecision::Deny(DenyReason::PciOffsetOutOfBounds);
        }
        if offset % (width as u16) != 0 {
            return WindowDecision::Deny(DenyReason::UnalignedAccess);
        }
        if write {
            let start = offset as u32;
            // BARs, bridge buses/windows (0x10..0x34) and bridge ROM (0x38..0x3C).
            let reserved_bar_or_window = (start < 0x34 && end > 0x10) || (start < 0x3C && end > 0x38);
            if reserved_bar_or_window && !(segment == 0 && self.is_below_top_hotplug_port(bus)) {
                return WindowDecision::Deny(DenyReason::PciBarWriteOutsideHotplug);
            }
        }
        WindowDecision::Allow
    }
}

impl Default for FirmwareWindowFilter {
    fn default() -> Self {
        Self::new()
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// 4. Lid / Power-Button / AC Policy
// ═════════════════════════════════════════════════════════════════════════════

/// Action taken when the laptop lid closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LidCloseAction {
    Suspend,
    LockOnly,
    IgnoreWhenExternalDisplay,
}

/// Action taken on a short power-button press when claimed by the desktop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerButtonAction {
    ShowPowerDialog,
    Suspend,
    Shutdown,
    LockOnly,
}

/// Recommended CPU/system power profile on AC state transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerProfileHint {
    Performance,
    Balanced,
    Saver,
}

/// Outcome produced by [`ButtonPolicy`] for the ring-3 power daemon (`sexacpi` / Shell).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyOutcome {
    NoOp,
    LockScreen,
    EnterS0ix,
    ShowPowerDialog,
    Shutdown,
    WakeDisplay,
    SetProfile(PowerProfileHint),
}

/// Runtime system power context inspected by [`ButtonPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemPowerContext {
    pub external_display_connected: bool,
    pub on_ac: bool,
    pub battery_percent: Option<u8>,
    pub critical_battery: bool,
    pub sleep_inhibited: bool,
}

/// Configurable lid, power-button, and AC adapter policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ButtonPolicy {
    pub lid_close_on_battery: LidCloseAction,
    pub lid_close_on_ac: LidCloseAction,
    pub power_button: PowerButtonAction,
    pub ac_profile: PowerProfileHint,
    pub battery_profile: PowerProfileHint,
}

impl ButtonPolicy {
    /// Default laptop policy: suspend on battery lid-close, clamshell
    /// (`IgnoreWhenExternalDisplay`) on AC, power dialog on button press.
    pub const fn new() -> Self {
        Self {
            lid_close_on_battery: LidCloseAction::Suspend,
            lid_close_on_ac: LidCloseAction::IgnoreWhenExternalDisplay,
            power_button: PowerButtonAction::ShowPowerDialog,
            ac_profile: PowerProfileHint::Balanced,
            battery_profile: PowerProfileHint::Saver,
        }
    }

    /// Evaluates a lid-close event under the current [`SystemPowerContext`].
    pub const fn on_lid_close(&self, ctx: SystemPowerContext) -> PolicyOutcome {
        if ctx.critical_battery {
            return PolicyOutcome::Shutdown;
        }
        let action = if ctx.on_ac {
            self.lid_close_on_ac
        } else {
            self.lid_close_on_battery
        };
        match action {
            LidCloseAction::IgnoreWhenExternalDisplay => {
                if ctx.external_display_connected {
                    PolicyOutcome::NoOp
                } else if ctx.sleep_inhibited {
                    PolicyOutcome::LockScreen
                } else {
                    PolicyOutcome::EnterS0ix
                }
            }
            LidCloseAction::LockOnly => PolicyOutcome::LockScreen,
            LidCloseAction::Suspend => {
                if ctx.sleep_inhibited {
                    PolicyOutcome::LockScreen
                } else {
                    PolicyOutcome::EnterS0ix
                }
            }
        }
    }

    /// Evaluates a lid-open event: wakes the display when returning from dark/sleep.
    pub const fn on_lid_open(&self, was_sleeping: bool) -> PolicyOutcome {
        if was_sleeping {
            PolicyOutcome::WakeDisplay
        } else {
            PolicyOutcome::NoOp
        }
    }

    /// Evaluates a power-button press.
    ///
    /// Preserves the ring-0 safety fallback: if no desktop has claimed the
    /// button, or a second press arrives because the desktop did not consume
    /// the first, immediately requests [`PolicyOutcome::Shutdown`].
    pub const fn on_power_button(
        &self,
        desktop_claimed: bool,
        unconsumed_repeat_press: bool,
    ) -> PolicyOutcome {
        if !desktop_claimed || unconsumed_repeat_press {
            return PolicyOutcome::Shutdown;
        }
        match self.power_button {
            PowerButtonAction::ShowPowerDialog => PolicyOutcome::ShowPowerDialog,
            PowerButtonAction::Suspend => PolicyOutcome::EnterS0ix,
            PowerButtonAction::Shutdown => PolicyOutcome::Shutdown,
            PowerButtonAction::LockOnly => PolicyOutcome::LockScreen,
        }
    }

    /// Evaluates an AC adapter plug/unplug transition.
    pub const fn on_ac_change(&self, on_ac: bool) -> PolicyOutcome {
        if on_ac {
            PolicyOutcome::SetProfile(self.ac_profile)
        } else {
            PolicyOutcome::SetProfile(self.battery_profile)
        }
    }
}

impl Default for ButtonPolicy {
    fn default() -> Self {
        Self::new()
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Unit Tests
// ═════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cstate_selects_deepest_within_residency_and_budget() {
        let gov = CStateGovernor::new();
        // Long idle (10 ms) with generous budget (500 us) -> C10 (0x60).
        let sel = gov.select(0, 10_000, 500);
        assert_eq!(sel.level, CStateLevel::C10);
        assert_eq!(sel.mwait_hint, 0x60);

        // Short idle (30 us) -> C1E (target residency 20 us, C3 needs 140 us).
        let sel_short = gov.select(0, 30, 500);
        assert_eq!(sel_short.level, CStateLevel::C1E);
        assert_eq!(sel_short.mwait_hint, 0x01);

        // Ultra-short idle (5 us) -> C1 (0x00).
        let sel_tiny = gov.select(0, 5, 500);
        assert_eq!(sel_tiny.level, CStateLevel::C1);
        assert_eq!(sel_tiny.mwait_hint, 0x00);
    }

    #[test]
    fn cstate_respects_360hz_display_qos_budget() {
        let gov = CStateGovernor::new();
        let mut qos = QoSBudget::new(1_000);
        qos.display_360hz_active = true;
        assert_eq!(qos.effective_limit_us(), QOS_DISPLAY_360HZ_LATENCY_US);

        // Even with 50 ms idle, 360 Hz display caps exit latency at 100 us -> C3 (70 us), not C6 (120 us).
        let sel = gov.select_with_qos(0, 50_000, qos);
        assert_eq!(sel.level, CStateLevel::C3);
        assert!(sel.exit_latency_us <= QOS_DISPLAY_360HZ_LATENCY_US);
    }

    #[test]
    fn cstate_respects_audio_2_67ms_qos_budget() {
        let gov = CStateGovernor::new();
        let mut qos = QoSBudget::new(1_000);
        qos.audio_2_67ms_active = true;
        assert_eq!(qos.effective_limit_us(), QOS_AUDIO_2_67MS_LATENCY_US);

        // Audio QoS (150 us ceiling) allows C6 (120 us) but blocks C8 (200 us) and C10 (260 us).
        let sel = gov.select_with_qos(1, 50_000, qos);
        assert_eq!(sel.level, CStateLevel::C6);
        assert!(sel.exit_latency_us <= QOS_AUDIO_2_67MS_LATENCY_US);

        // Explicit tighter override wins over audio QoS.
        qos.explicit_limit_us = Some(15);
        let sel_tight = gov.select_with_qos(1, 50_000, qos);
        assert_eq!(sel_tight.level, CStateLevel::C1E);
    }

    #[test]
    fn cstate_early_wake_history_demotes_prediction() {
        let mut gov = CStateGovernor::new();
        // Record 8 consistent 40 us idle periods on core 2 (e.g., busy NVMe/NIC IRQ cadence).
        for _ in 0..HISTORY_SAMPLES {
            gov.record_residency(2, CStateLevel::C6, 40);
        }
        // Even if the next timer is 10 ms away, history predicts ~40 us -> C1E instead of C10.
        let sel = gov.select(2, 10_000, 1_000);
        assert_eq!(sel.effective_idle_us, 40);
        assert_eq!(sel.level, CStateLevel::C1E);
        assert_eq!(gov.telemetry(2).unwrap().early_wakes, HISTORY_SAMPLES as u64);
    }

    #[test]
    fn cstate_telemetry_tracks_per_core_entries_and_residency() {
        let mut gov = CStateGovernor::new();
        gov.record_residency(0, CStateLevel::C6, 400);
        gov.record_residency(0, CStateLevel::C10, 1_200);
        gov.record_residency(3, CStateLevel::C10, 800);

        let t0 = gov.telemetry(0).unwrap();
        assert_eq!(t0.total_entries(), 2);
        assert_eq!(t0.total_residency_us(), 1_600);
        assert_eq!(t0.early_wakes, 0);
        assert_eq!(gov.total_entries_for(CStateLevel::C10), 2);
        assert!(gov.telemetry(MAX_CORES).is_none());
    }

    #[test]
    fn cstate_disabled_state_is_skipped_and_c1_never_disabled() {
        let mut gov = CStateGovernor::new();
        gov.set_enabled(CStateLevel::C10, false);
        gov.set_enabled(CStateLevel::C8, false);
        let sel = gov.select(0, 10_000, 1_000);
        assert_eq!(sel.level, CStateLevel::C6);

        // Attempting to disable C1 is ignored so there is always a safe fallback.
        gov.set_enabled(CStateLevel::C1, false);
        assert!(gov.descriptor(CStateLevel::C1).enabled);
    }

    #[test]
    fn sleep_wake_100_consecutive_cycles_soak() {
        let mut ctrl = SleepWakeController::new();
        let reasons = [
            WakeReason::Lid,
            WakeReason::PowerButton,
            WakeReason::Keyboard,
            WakeReason::Rtc,
            WakeReason::Usb,
        ];

        for cycle in 0..100u64 {
            assert_eq!(ctrl.state(), SleepState::Awake);
            assert_eq!(
                ctrl.begin_sleep(SleepRequest::normal()),
                Ok(SleepState::PreparingDevices)
            );
            assert_eq!(ctrl.devices_prepared(), Ok(SleepState::QuiescingDma));
            assert_eq!(ctrl.dma_quiesced(), Ok(SleepState::EnteringS0ix));
            let reason = reasons[(cycle as usize) % reasons.len()];
            assert_eq!(ctrl.wake_triggered(reason), Ok(SleepState::ResumingDevices));
            assert_eq!(ctrl.devices_resumed(), Ok(SleepState::Awake));
            assert_eq!(ctrl.last_wake_reason(), Some(reason));
            assert_eq!(ctrl.completed_cycles(), cycle + 1);
        }

        assert_eq!(ctrl.completed_cycles(), 100);
        assert_eq!(ctrl.aborted_cycles(), 0);
        assert_eq!(ctrl.wake_count(WakeReason::Lid), 20);
        assert_eq!(ctrl.wake_count(WakeReason::PowerButton), 20);
        assert_eq!(ctrl.wake_count(WakeReason::Keyboard), 20);
        assert_eq!(ctrl.wake_count(WakeReason::Rtc), 20);
        assert_eq!(ctrl.wake_count(WakeReason::Usb), 20);
    }

    #[test]
    fn sleep_refused_when_inhibit_leases_active() {
        let mut ctrl = SleepWakeController::new();
        let l1 = ctrl.acquire_inhibit_lease().unwrap();
        let l2 = ctrl.acquire_inhibit_lease().unwrap();
        assert_eq!(ctrl.inhibit_count(), 2);

        let err = ctrl.begin_sleep(SleepRequest {
            battery_percent: Some(50),
            critical_battery: false,
        });
        assert_eq!(err, Err(SleepError::Inhibited { active_leases: 2 }));
        assert_eq!(ctrl.state(), SleepState::Awake);

        ctrl.release_inhibit_lease(l1).unwrap();
        ctrl.release_inhibit_lease(l2).unwrap();
        assert_eq!(ctrl.inhibit_count(), 0);
        assert_eq!(
            ctrl.begin_sleep(SleepRequest::normal()),
            Ok(SleepState::PreparingDevices)
        );
    }

    #[test]
    fn sleep_critical_battery_overrides_inhibit_leases() {
        let mut ctrl = SleepWakeController::new();
        let _lease = ctrl.acquire_inhibit_lease().unwrap();

        // Explicit critical flag overrides active inhibit lease.
        assert_eq!(
            ctrl.begin_sleep(SleepRequest::critical(2)),
            Ok(SleepState::PreparingDevices)
        );
        assert_eq!(ctrl.critical_overrides(), 1);
        assert_eq!(ctrl.devices_prepared(), Ok(SleepState::QuiescingDma));
        assert_eq!(ctrl.dma_quiesced(), Ok(SleepState::EnteringS0ix));
        assert_eq!(
            ctrl.wake_triggered(WakeReason::PowerButton),
            Ok(SleepState::ResumingDevices)
        );
        assert_eq!(ctrl.devices_resumed(), Ok(SleepState::Awake));

        // Battery percent <= threshold (2%) also overrides even if flag wasn't set.
        assert_eq!(
            ctrl.begin_sleep(SleepRequest {
                battery_percent: Some(1),
                critical_battery: false,
            }),
            Ok(SleepState::PreparingDevices)
        );
        assert_eq!(ctrl.critical_overrides(), 2);
    }

    #[test]
    fn sleep_invalid_state_transitions_rejected() {
        let mut ctrl = SleepWakeController::new();
        assert_eq!(
            ctrl.dma_quiesced(),
            Err(SleepError::InvalidTransition {
                from: SleepState::Awake
            })
        );
        assert_eq!(
            ctrl.wake_triggered(WakeReason::Lid),
            Err(SleepError::InvalidTransition {
                from: SleepState::Awake
            })
        );
        assert_eq!(
            ctrl.recover_to_awake(),
            Err(SleepError::InvalidTransition {
                from: SleepState::Awake
            })
        );
        assert_eq!(
            ctrl.release_inhibit_lease(InhibitLeaseId(999)),
            Err(SleepError::UnknownLease)
        );
    }

    #[test]
    fn sleep_abort_and_recover_allows_next_cycle() {
        let mut ctrl = SleepWakeController::new();
        assert_eq!(
            ctrl.begin_sleep(SleepRequest::normal()),
            Ok(SleepState::PreparingDevices)
        );
        assert_eq!(
            ctrl.abort(AbortReason::DevicePrepareTimeout),
            Ok(SleepState::Aborted)
        );
        assert_eq!(ctrl.aborted_cycles(), 1);
        assert_eq!(
            ctrl.last_abort_reason(),
            Some(AbortReason::DevicePrepareTimeout)
        );
        // Cannot begin sleep directly from Aborted.
        assert_eq!(
            ctrl.begin_sleep(SleepRequest::normal()),
            Err(SleepError::InvalidTransition {
                from: SleepState::Aborted
            })
        );
        // Recover to Awake, then run a clean cycle.
        assert_eq!(ctrl.recover_to_awake(), Ok(SleepState::Awake));
        assert_eq!(
            ctrl.begin_sleep(SleepRequest::normal()),
            Ok(SleepState::PreparingDevices)
        );
        assert_eq!(ctrl.devices_prepared(), Ok(SleepState::QuiescingDma));
        assert_eq!(ctrl.dma_quiesced(), Ok(SleepState::EnteringS0ix));
        assert_eq!(
            ctrl.wake_triggered(WakeReason::Keyboard),
            Ok(SleepState::ResumingDevices)
        );
        assert_eq!(ctrl.devices_resumed(), Ok(SleepState::Awake));
        assert_eq!(ctrl.completed_cycles(), 1);
    }

    #[test]
    fn fw_window_denies_usable_ram_kernel_and_framebuffer() {
        let mut fw = FirmwareWindowFilter::new();
        assert!(fw.add_memory_region(MemoryRegion {
            base: 0x0010_0000,
            length: 0x1000_0000,
            kind: MemoryRegionKind::UsableRam,
        }));
        assert!(fw.add_memory_region(MemoryRegion {
            base: 0x2000_0000,
            length: 0x0040_0000,
            kind: MemoryRegionKind::KernelAndModules,
        }));
        assert!(fw.add_memory_region(MemoryRegion {
            base: 0xE000_0000,
            length: 0x0100_0000,
            kind: MemoryRegionKind::Framebuffer,
        }));

        assert_eq!(
            fw.check_mmio(0x0010_0000, 4, false),
            WindowDecision::Deny(DenyReason::UsableRam)
        );
        assert_eq!(
            fw.check_mmio(0x2000_1000, 8, true),
            WindowDecision::Deny(DenyReason::KernelMemory)
        );
        assert_eq!(
            fw.check_mmio(0xE000_0000, 4, true),
            WindowDecision::Deny(DenyReason::Framebuffer)
        );
    }

    #[test]
    fn fw_window_denies_active_device_bars_even_inside_reserved_mmio() {
        let mut fw = FirmwareWindowFilter::new();
        assert!(fw.add_memory_region(MemoryRegion {
            base: 0xFE00_0000,
            length: 0x0100_0000,
            kind: MemoryRegionKind::ReservedFirmware,
        }));
        // NVMe controller BAR0 inside the reserved MMIO range.
        assert!(fw.add_active_bar(0xFE20_0000, 0x4000));

        // Firmware register outside the BAR is allowed.
        assert_eq!(fw.check_mmio(0xFE00_0100, 4, true), WindowDecision::Allow);
        // Any read or write overlapping the active BAR is denied.
        assert_eq!(
            fw.check_mmio(0xFE20_0000, 4, false),
            WindowDecision::Deny(DenyReason::ActiveDeviceBar)
        );
        assert_eq!(
            fw.check_mmio(0xFE20_3FF8, 8, true),
            WindowDecision::Deny(DenyReason::ActiveDeviceBar)
        );
    }

    #[test]
    fn fw_window_denies_kernel_owned_io_ports_and_allows_ec() {
        let fw = FirmwareWindowFilter::new();
        // Kernel-owned: PIC, PIT, PS/2, COM1, legacy PCI CF8/CFC.
        assert_eq!(
            fw.check_io_port(0x20, 1),
            WindowDecision::Deny(DenyReason::KernelOwnedPort)
        );
        assert_eq!(
            fw.check_io_port(0x43, 1),
            WindowDecision::Deny(DenyReason::KernelOwnedPort)
        );
        assert_eq!(
            fw.check_io_port(0x64, 1),
            WindowDecision::Deny(DenyReason::KernelOwnedPort)
        );
        assert_eq!(
            fw.check_io_port(0x3F8, 1),
            WindowDecision::Deny(DenyReason::KernelOwnedPort)
        );
        assert_eq!(
            fw.check_io_port(0xCFC, 4),
            WindowDecision::Deny(DenyReason::KernelOwnedPort)
        );
        // Straddling a kernel-owned range is also denied.
        assert_eq!(
            fw.check_io_port(0x1E, 4),
            WindowDecision::Deny(DenyReason::KernelOwnedPort)
        );

        // ACPI EC ports (0x62, 0x66) and SMI command (0xB2) are allowed.
        assert_eq!(fw.check_io_port(0x62, 1), WindowDecision::Allow);
        assert_eq!(fw.check_io_port(0x66, 1), WindowDecision::Allow);
        assert_eq!(fw.check_io_port(0xB2, 1), WindowDecision::Allow);
    }

    #[test]
    fn fw_window_allows_acpi_nvs_rw_and_reclaimable_ro() {
        let mut fw = FirmwareWindowFilter::new();
        assert!(fw.add_memory_region(MemoryRegion {
            base: 0x7A00_0000,
            length: 0x0010_0000,
            kind: MemoryRegionKind::AcpiReclaimable,
        }));
        assert!(fw.add_memory_region(MemoryRegion {
            base: 0x7B00_0000,
            length: 0x0010_0000,
            kind: MemoryRegionKind::AcpiNvs,
        }));

        assert_eq!(fw.check_mmio(0x7A00_0000, 4, false), WindowDecision::Allow);
        assert_eq!(
            fw.check_mmio(0x7A00_0000, 4, true),
            WindowDecision::Deny(DenyReason::AcpiReclaimableWrite)
        );
        assert_eq!(fw.check_mmio(0x7B00_0008, 8, true), WindowDecision::Allow);
        // Unmapped address is refused by default allowlist.
        assert_eq!(
            fw.check_mmio(0x9000_0000, 4, false),
            WindowDecision::Deny(DenyReason::UnmappedFirmwareMemory)
        );
    }

    #[test]
    fn fw_window_pci_bar_write_denied_except_below_top_hotplug_port() {
        let mut fw = FirmwareWindowFilter::new();
        // Top-level Thunderbolt root port on bus 0 owning buses 1..=9.
        assert!(fw.add_hotplug_port(HotplugPortRange {
            own_bus: 0,
            first_bus: 1,
            last_bus: 9,
        }));
        // Nested downstream dock port on bus 2 claiming 3..=200 must NOT widen trust past bus 9.
        assert!(fw.add_hotplug_port(HotplugPortRange {
            own_bus: 2,
            first_bus: 3,
            last_bus: 200,
        }));

        // BAR0 write on bus 0 (host bridge / internal devices) is denied.
        assert_eq!(
            fw.check_pci_config(0, 0, 0x10, 4, true),
            WindowDecision::Deny(DenyReason::PciBarWriteOutsideHotplug)
        );
        // BAR0 write on bus 4 (below top-level hotplug port) is allowed.
        assert_eq!(
            fw.check_pci_config(0, 4, 0x10, 4, true),
            WindowDecision::Allow
        );
        // BAR0 write on bus 50 (only claimed by nested port, outside 1..=9) is denied.
        assert_eq!(
            fw.check_pci_config(0, 50, 0x10, 4, true),
            WindowDecision::Deny(DenyReason::PciBarWriteOutsideHotplug)
        );
        // Non-BAR config register write (e.g., PMCSR at 0x84) is allowed on bus 0.
        assert_eq!(
            fw.check_pci_config(0, 0, 0x84, 4, true),
            WindowDecision::Allow
        );
        // BAR0 read on bus 0 is allowed.
        assert_eq!(
            fw.check_pci_config(0, 0, 0x10, 4, false),
            WindowDecision::Allow
        );
    }

    #[test]
    fn fw_window_rejects_unaligned_and_overflow_accesses() {
        let fw = FirmwareWindowFilter::new();
        assert_eq!(
            fw.check_mmio(0x1001, 4, false),
            WindowDecision::Deny(DenyReason::UnalignedAccess)
        );
        assert_eq!(
            fw.check_mmio(u64::MAX - 2, 4, false),
            WindowDecision::Deny(DenyReason::UnalignedAccess)
        );
        assert_eq!(
            fw.check_mmio(u64::MAX - 7, 8, false),
            WindowDecision::Deny(DenyReason::AddressOverflow)
        );
        assert_eq!(
            fw.check_mmio(0x1000, 3, false),
            WindowDecision::Deny(DenyReason::InvalidWidth)
        );
        assert_eq!(
            fw.check_io_port(0xFFFF, 2),
            WindowDecision::Deny(DenyReason::AddressOverflow)
        );
        assert_eq!(
            fw.check_pci_config(0, 0, 0xFFC, 4, false),
            WindowDecision::Allow
        );
        assert_eq!(
            fw.check_pci_config(0, 0, 0xFFE, 4, false),
            WindowDecision::Deny(DenyReason::PciOffsetOutOfBounds)
        );
    }

    #[test]
    fn button_policy_lid_close_with_external_hdmi_tv_ignores() {
        let mut policy = ButtonPolicy::new();
        policy.lid_close_on_battery = LidCloseAction::IgnoreWhenExternalDisplay;
        policy.lid_close_on_ac = LidCloseAction::IgnoreWhenExternalDisplay;

        // Laptop lid closed while connected to external HDMI TV -> stays awake (clamshell).
        let hdmi_ctx = SystemPowerContext {
            external_display_connected: true,
            on_ac: true,
            battery_percent: Some(95),
            critical_battery: false,
            sleep_inhibited: false,
        };
        assert_eq!(policy.on_lid_close(hdmi_ctx), PolicyOutcome::NoOp);

        // Unplug HDMI TV -> same lid-close now suspends.
        let portable_ctx = SystemPowerContext {
            external_display_connected: false,
            ..hdmi_ctx
        };
        assert_eq!(policy.on_lid_close(portable_ctx), PolicyOutcome::EnterS0ix);

        // Critical battery still forces shutdown even with external HDMI TV attached.
        let critical_ctx = SystemPowerContext {
            critical_battery: true,
            battery_percent: Some(1),
            ..hdmi_ctx
        };
        assert_eq!(policy.on_lid_close(critical_ctx), PolicyOutcome::Shutdown);
    }

    #[test]
    fn button_policy_lid_close_lock_only_and_sleep_inhibit() {
        let mut policy = ButtonPolicy::new();
        policy.lid_close_on_ac = LidCloseAction::LockOnly;
        let ctx_ac = SystemPowerContext {
            external_display_connected: false,
            on_ac: true,
            battery_percent: Some(80),
            critical_battery: false,
            sleep_inhibited: false,
        };
        assert_eq!(policy.on_lid_close(ctx_ac), PolicyOutcome::LockScreen);

        // On battery with Suspend configured, an active sleep inhibit falls back to LockScreen.
        let ctx_inhibited = SystemPowerContext {
            on_ac: false,
            sleep_inhibited: true,
            ..ctx_ac
        };
        assert_eq!(policy.on_lid_close(ctx_inhibited), PolicyOutcome::LockScreen);
        assert_eq!(policy.on_lid_open(true), PolicyOutcome::WakeDisplay);
        assert_eq!(policy.on_lid_open(false), PolicyOutcome::NoOp);
    }

    #[test]
    fn button_policy_power_button_and_ac_transitions() {
        let policy = ButtonPolicy::new();
        // Claimed by desktop -> shows power dialog.
        assert_eq!(
            policy.on_power_button(true, false),
            PolicyOutcome::ShowPowerDialog
        );
        // Unclaimed or unconsumed repeat press -> safety fallback shutdown.
        assert_eq!(policy.on_power_button(false, false), PolicyOutcome::Shutdown);
        assert_eq!(policy.on_power_button(true, true), PolicyOutcome::Shutdown);

        // AC plug/unplug transitions recommend configured power profiles.
        assert_eq!(
            policy.on_ac_change(true),
            PolicyOutcome::SetProfile(PowerProfileHint::Balanced)
        );
        assert_eq!(
            policy.on_ac_change(false),
            PolicyOutcome::SetProfile(PowerProfileHint::Saver)
        );
    }
}
