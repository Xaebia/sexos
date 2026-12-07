// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Microkernel Fault-Isolation "Kill-a-Driver" Chaos Suite for SexOS.
//!
//! Models and audits ring-3 service fault injection and recovery across the six
//! core restartable SexOS service domains (`sexgpu-nv`, `sexdisplay`, `sexnet`,
//! `sexbell`, `sexfiles`, and `silk-shell`), aligned with `kernel/src/service_restart.rs`.
//!
//! Every kill-and-recover cycle is audited against five hard microkernel invariants:
//! 1. `kernel_panics == 0` (ring-0 stays completely unaffected)
//! 2. `recovery_latency_us <= 500_000` (`< 500 ms` SLA)
//! 3. `leaked_iommu_leases == 0 && leaked_gpu_loans == 0` (owner-exit watch reclaims all hardware leases)
//! 4. `capability_inflation == 0` (restarted service receives `<=` its original BOOT capability digest)
//! 5. Fail-closed security continuity: locked screen stays locked (`SilkShell`),
//!    muted hardware mic shutter stays muted (`SexBell`), and active firewall rules
//!    stay enforced (`SexNet`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies,
//! and pure integer arithmetic (`+soft-float` safe).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Maximum permitted single-service recovery latency in microseconds (500 ms).
pub const RECOVERY_SLA_US: u64 = 500_000;

/// Crash-loop circuit breaker threshold: after this many restarts within
/// [`CRASH_LOOP_WINDOW_US`], a subsequent fault transitions the service to its
/// safe degraded fallback target instead of thrashing restarts indefinitely.
pub const MAX_RESTARTS_IN_WINDOW: u32 = 3;

/// Sliding window for crash-loop detection in microseconds (60 seconds),
/// aligned with `CRASH_LOOP_TICKS = 60_000` ms in `kernel/src/service_restart.rs`.
pub const CRASH_LOOP_WINDOW_US: u64 = 60_000_000;

/// Number of core ring-3 services modeled by the chaos suite.
pub const CORE_SERVICE_COUNT: usize = 6;

/// The six core ring-3 SexOS service domains exercised by the Kill-a-Driver chaos suite.
///
/// Protection Domain (PD) IDs match `kernel/src/service_restart.rs` and
/// `crates/sex-pdx/src/crash_log.rs::server_pd_by_name`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ServiceDomain {
    /// Discrete NVIDIA GPU driver (`sexgpu-nv`, PD 53).
    SexGpuNv,
    /// Display compositor / scanout server (`sexdisplay`, PD 1).
    SexDisplay,
    /// Network stack & NIC driver (`sexnet`, PD 13).
    SexNet,
    /// Audio & hardware mic-shutter service (`sexbell`, PD 10).
    SexBell,
    /// Filesystem server (`sexfiles`, PD 11).
    SexFiles,
    /// Desktop shell & lock screen manager (`silk-shell`, PD 3).
    SilkShell,
}

impl ServiceDomain {
    /// All six core services in canonical order.
    pub const ALL: [ServiceDomain; CORE_SERVICE_COUNT] = [
        ServiceDomain::SexGpuNv,
        ServiceDomain::SexDisplay,
        ServiceDomain::SexNet,
        ServiceDomain::SexBell,
        ServiceDomain::SexFiles,
        ServiceDomain::SilkShell,
    ];

    /// Zero-based table index in [`ServiceDomain::ALL`].
    pub const fn index(self) -> usize {
        match self {
            ServiceDomain::SexGpuNv => 0,
            ServiceDomain::SexDisplay => 1,
            ServiceDomain::SexNet => 2,
            ServiceDomain::SexBell => 3,
            ServiceDomain::SexFiles => 4,
            ServiceDomain::SilkShell => 5,
        }
    }

    /// Canonical SexOS server name.
    pub const fn name(self) -> &'static str {
        match self {
            ServiceDomain::SexGpuNv => "sexgpu-nv",
            ServiceDomain::SexDisplay => "sexdisplay",
            ServiceDomain::SexNet => "sexnet",
            ServiceDomain::SexBell => "sexbell",
            ServiceDomain::SexFiles => "sexfiles",
            ServiceDomain::SilkShell => "silk-shell",
        }
    }

    /// BOOT Protection Domain ID matching `kernel/src/service_restart.rs` and `sex-pdx`.
    pub const fn pd_id(self) -> u32 {
        match self {
            ServiceDomain::SexGpuNv => 53,
            ServiceDomain::SexDisplay => 1,
            ServiceDomain::SexNet => 13,
            ServiceDomain::SexBell => 10,
            ServiceDomain::SexFiles => 11,
            ServiceDomain::SilkShell => 3,
        }
    }

    /// Whether the kernel performs a PCIe Function-Level Reset (FLR) before restarting
    /// this service (`kernel/src/service_restart.rs::resets_devices`).
    ///
    /// Note: `SexDisplay` intentionally skips FLR so the firmware framebuffer stays intact.
    pub const fn performs_device_flr(self) -> bool {
        matches!(
            self,
            ServiceDomain::SexGpuNv | ServiceDomain::SexNet | ServiceDomain::SexBell
        )
    }

    /// Watchdog hang/desk limit in milliseconds, aligned with `service_restart.rs`.
    pub const fn watchdog_limit_ms(self) -> u64 {
        match self {
            ServiceDomain::SexGpuNv => 10_000,
            ServiceDomain::SexNet | ServiceDomain::SexBell => 10_000,
            ServiceDomain::SexDisplay | ServiceDomain::SexFiles | ServiceDomain::SilkShell => {
                60_000
            }
        }
    }

    /// Safe degraded fallback target when the crash-loop circuit breaker trips.
    pub const fn fallback_target(self) -> FallbackTarget {
        match self {
            ServiceDomain::SexGpuNv => FallbackTarget::IntelIGpu,
            ServiceDomain::SexDisplay => FallbackTarget::FirmwareFramebuffer,
            ServiceDomain::SexNet => FallbackTarget::OfflineFailClosed,
            ServiceDomain::SexBell => FallbackTarget::SilentFailClosed,
            ServiceDomain::SexFiles => FallbackTarget::ReadOnlyRecovery,
            ServiceDomain::SilkShell => FallbackTarget::SafeCompositorShell,
        }
    }

    /// Nominal simulated host-side recovery latency in microseconds for a given fault kind.
    ///
    /// FLR-reset hardware drivers include the ~100 ms FLR settle delay from
    /// `kernel/src/service_restart.rs` (`RESET_AT = now + 100`).
    pub const fn nominal_recovery_latency_us(self, fault: FaultKind) -> u64 {
        let base_us = match self {
            ServiceDomain::SexGpuNv => 165_000,
            ServiceDomain::SexDisplay => 42_000,
            ServiceDomain::SexNet => 138_000,
            ServiceDomain::SexBell => 122_000,
            ServiceDomain::SexFiles => 35_000,
            ServiceDomain::SilkShell => 58_000,
        };
        let fault_overhead_us = match fault {
            FaultKind::CrashSigSegv => 4_000,
            FaultKind::WatchdogHang => 18_000,
            FaultKind::OomAbort => 11_000,
            FaultKind::CapabilityViolation => 6_000,
        };
        base_us + fault_overhead_us
    }

    /// Initial immutable BOOT capability snapshot for this service.
    pub const fn boot_capability_digest(self) -> CapabilityDigest {
        match self {
            ServiceDomain::SexGpuNv => CapabilityDigest::new(0x0000_0000_000F_0301, 14),
            ServiceDomain::SexDisplay => CapabilityDigest::new(0x0000_0000_0003_0011, 9),
            ServiceDomain::SexNet => CapabilityDigest::new(0x0000_0000_0005_0103, 11),
            ServiceDomain::SexBell => CapabilityDigest::new(0x0000_0000_0001_0045, 7),
            ServiceDomain::SexFiles => CapabilityDigest::new(0x0000_0000_0009_0027, 10),
            ServiceDomain::SilkShell => CapabilityDigest::new(0x0000_0000_0003_0089, 12),
        }
    }

    /// Initial simulated active hardware leases (`(iommu_leases, gpu_loans)`) held mid-workload.
    pub const fn default_active_leases(self) -> (u32, u32) {
        match self {
            ServiceDomain::SexGpuNv => (4, 6),
            ServiceDomain::SexDisplay => (0, 2),
            ServiceDomain::SexNet => (3, 0),
            ServiceDomain::SexBell => (2, 0),
            ServiceDomain::SexFiles => (0, 0),
            ServiceDomain::SilkShell => (0, 1),
        }
    }
}

/// Fault classes injected into ring-3 services during chaos testing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaultKind {
    /// Invalid memory access / page fault (`#PF` / SIGSEGV equivalent).
    CrashSigSegv,
    /// Service hung mid-request past its hang/desk watchdog deadline.
    WatchdogHang,
    /// Service exhausted its domain memory budget and aborted.
    OomAbort,
    /// Service attempted an unpermitted capability or PKU operation.
    CapabilityViolation,
}

impl FaultKind {
    /// Human-readable label for logs and scoreboards.
    pub const fn label(self) -> &'static str {
        match self {
            FaultKind::CrashSigSegv => "CrashSigSegv",
            FaultKind::WatchdogHang => "WatchdogHang",
            FaultKind::OomAbort => "OomAbort",
            FaultKind::CapabilityViolation => "CapabilityViolation",
        }
    }
}

/// Safe degraded fallback mode activated when a service trips the crash-loop circuit breaker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FallbackTarget {
    /// Discrete NVIDIA GPU (`sexgpu-nv`) crash-loop falls back to Intel iGPU.
    IntelIGpu,
    /// Display compositor crash-loop falls back to firmware framebuffer.
    FirmwareFramebuffer,
    /// Network stack crash-loop falls back to offline fail-closed state (firewall intact).
    OfflineFailClosed,
    /// Audio daemon crash-loop falls back to silent fail-closed state (mic shutter muted).
    SilentFailClosed,
    /// Filesystem server crash-loop falls back to read-only recovery mount.
    ReadOnlyRecovery,
    /// Shell crash-loop falls back to minimal safe compositor shell (lock preserved).
    SafeCompositorShell,
}

impl FallbackTarget {
    /// Human-readable label for reports and scoreboards.
    pub const fn label(self) -> &'static str {
        match self {
            FallbackTarget::IntelIGpu => "Intel iGPU fallback",
            FallbackTarget::FirmwareFramebuffer => "Firmware framebuffer fallback",
            FallbackTarget::OfflineFailClosed => "Offline fail-closed fallback",
            FallbackTarget::SilentFailClosed => "Silent fail-closed fallback",
            FallbackTarget::ReadOnlyRecovery => "Read-only recovery fallback",
            FallbackTarget::SafeCompositorShell => "Safe compositor fallback",
        }
    }
}

/// Immutable BOOT capability digest for a protection domain.
///
/// In SexOS (`kernel/src/service_restart.rs`), a service's domain, PKU key, and
/// capability slots are preserved from BOOT and nothing is minted on restart,
/// ensuring a restarted service can never hold strictly greater authority than
/// its original BOOT incarnation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapabilityDigest {
    /// Bitmask of held capability rights.
    pub rights_mask: u64,
    /// Total number of held capability slots.
    pub cap_count: u32,
    /// Deterministic 64-bit FNV-1a digest over `(rights_mask, cap_count)`.
    pub digest: u64,
}

impl CapabilityDigest {
    /// Constructs a new capability digest from a rights bitmask and slot count.
    pub const fn new(rights_mask: u64, cap_count: u32) -> Self {
        let digest = fnv64_cap(rights_mask, cap_count);
        Self {
            rights_mask,
            cap_count,
            digest,
        }
    }

    /// Returns `true` if `post` has strictly no capability inflation relative to `self`:
    /// - No new right bits were minted (`post.rights_mask & !self.rights_mask == 0`)
    /// - Slot count did not grow (`post.cap_count <= self.cap_count`)
    /// - If both rights and slot count are unchanged, the digest itself must match.
    pub const fn dominates(self, post: CapabilityDigest) -> bool {
        let added_rights = post.rights_mask & !self.rights_mask;
        if added_rights != 0 || post.cap_count > self.cap_count {
            return false;
        }
        if post.rights_mask == self.rights_mask && post.cap_count == self.cap_count {
            return post.digest == self.digest;
        }
        true
    }
}

/// Pure-integer 64-bit FNV-1a hash over capability `(rights_mask, cap_count)`.
const fn fnv64_cap(rights_mask: u64, cap_count: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let r = rights_mask.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        h ^= r[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    let c = cap_count.to_le_bytes();
    let mut j = 0;
    while j < 4 {
        h ^= c[j] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        j += 1;
    }
    h
}

/// Fail-closed security state that must survive service crashes, restarts, and fallbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecurityPosture {
    /// Whether the desktop screen lock (`SilkShell`) is engaged.
    pub screen_locked: bool,
    /// Whether the hardware microphone shutter (`SexBell`) is muted.
    pub mic_shutter_muted: bool,
    /// Whether the host firewall (`SexNet`) is actively enforcing rules.
    pub firewall_rules_active: bool,
    /// Integrity digest of the active firewall ruleset.
    pub firewall_rule_digest: u64,
}

impl SecurityPosture {
    /// Default fail-closed posture with lock engaged, mic shutter muted, and firewall active.
    pub const fn fail_closed_default() -> Self {
        Self {
            screen_locked: true,
            mic_shutter_muted: true,
            firewall_rules_active: true,
            firewall_rule_digest: 0x5E50_F12E_A110_0001,
        }
    }
}

/// Snapshot of hardware IOMMU leases and GPU buffer loans across a kill-and-recover cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseAudit {
    /// IOMMU DMA leases held by the service immediately before the fault.
    pub active_iommu_leases_before: u32,
    /// GPU memory/command loans held by the service immediately before the fault.
    pub active_gpu_loans_before: u32,
    /// IOMMU leases reclaimed by the kernel owner-exit watch.
    pub reclaimed_iommu_leases: u32,
    /// GPU loans reclaimed by the kernel owner-exit watch.
    pub reclaimed_gpu_loans: u32,
    /// IOMMU leases leaked after teardown (invariant requires `0`).
    pub leaked_iommu_leases: u32,
    /// GPU loans leaked after teardown (invariant requires `0`).
    pub leaked_gpu_loans: u32,
}

/// Current lifecycle status of a supervised ring-3 service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceStatus {
    /// Running normally in its ring-3 protection domain.
    Running,
    /// Crash-loop circuit breaker tripped; operating on its safe fallback target.
    DegradedFallback(FallbackTarget),
}

/// Runtime state tracked per core service inside [`ChaosFaultInjector`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceRuntimeState {
    /// Service domain identifier.
    pub domain: ServiceDomain,
    /// Current lifecycle status.
    pub status: ServiceStatus,
    /// Incarnation epoch (1-based on initial boot, increments on each restart).
    pub epoch: u64,
    /// Total restarts since boot.
    pub total_restarts: u32,
    /// Restarts within the current [`CRASH_LOOP_WINDOW_US`] window.
    pub window_restarts: u32,
    /// Timestamp (in microseconds) of the most recent fault for this service.
    pub last_fault_ts_us: Option<u64>,
    /// Immutable BOOT capability digest.
    pub boot_caps: CapabilityDigest,
    /// Capability digest held by the current incarnation.
    pub current_caps: CapabilityDigest,
    /// Active IOMMU DMA leases currently held by this service.
    pub active_iommu_leases: u32,
    /// Active GPU buffer/context loans currently held by this service.
    pub active_gpu_loans: u32,
}

impl ServiceRuntimeState {
    const fn new(domain: ServiceDomain) -> Self {
        let caps = domain.boot_capability_digest();
        let (iommu, gpu) = domain.default_active_leases();
        Self {
            domain,
            status: ServiceStatus::Running,
            epoch: 1,
            total_restarts: 0,
            window_restarts: 0,
            last_fault_ts_us: None,
            boot_caps: caps,
            current_caps: caps,
            active_iommu_leases: iommu,
            active_gpu_loans: gpu,
        }
    }
}

/// Optional anomaly overrides for negative testing of [`RecoveryAuditEngine`].
///
/// In nominal operation, all fields are `None` and the simulated SexOS microkernel
/// satisfies every invariant. Tests can set individual overrides to prove that
/// [`RecoveryAuditEngine`] deterministically catches every invariant violation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultOutcomeOverrides {
    /// Simulated kernel panic count (nominal: `0`).
    pub kernel_panics: Option<u32>,
    /// Simulated recovery latency in microseconds (nominal: service/fault baseline).
    pub recovery_latency_us: Option<u64>,
    /// Simulated leaked IOMMU leases after teardown (nominal: `0`).
    pub leaked_iommu_leases: Option<u32>,
    /// Simulated leaked GPU loans after teardown (nominal: `0`).
    pub leaked_gpu_loans: Option<u32>,
    /// Simulated post-restart capability digest (nominal: equal to `boot_caps`).
    pub post_restart_caps: Option<CapabilityDigest>,
    /// Simulated post-recovery security posture (nominal: unchanged fail-closed posture).
    pub post_security_posture: Option<SecurityPosture>,
}

/// Complete record of a single kill-and-recover (or circuit-breaker fallback) cycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChaosEvent {
    /// Target ring-3 service killed.
    pub service: ServiceDomain,
    /// Injected fault class.
    pub fault_kind: FaultKind,
    /// Monotonic timestamp (microseconds) when the fault was injected.
    pub timestamp_us: u64,
    /// Incarnation epoch before the fault.
    pub epoch_before: u64,
    /// Incarnation epoch after recovery (unchanged if transitioned to fallback).
    pub epoch_after: u64,
    /// Ring-0 kernel panics observed during this cycle.
    pub kernel_panics: u32,
    /// Measured recovery or fallback cutover latency in microseconds.
    pub recovery_latency_us: u64,
    /// Whether PCIe FLR was executed before restarting the driver.
    pub flr_performed: bool,
    /// Hardware IOMMU/GPU lease reclamation audit.
    pub leases: LeaseAudit,
    /// Immutable BOOT capability digest expected as upper bound.
    pub caps_before: CapabilityDigest,
    /// Capability digest held after recovery.
    pub caps_after: CapabilityDigest,
    /// Fail-closed security posture before the fault.
    pub security_before: SecurityPosture,
    /// Fail-closed security posture after recovery.
    pub security_after: SecurityPosture,
    /// Whether the crash-loop circuit breaker (`MAX_RESTARTS_IN_WINDOW`) tripped.
    pub circuit_breaker_tripped: bool,
    /// Fallback target activated if the circuit breaker tripped.
    pub fallback_activated: Option<FallbackTarget>,
    /// Any sibling services cleanly restarted as part of coordinated recovery
    /// (e.g. `SilkShell` restarting `SexDisplay`, per `service_restart.rs:485`).
    pub cascaded_restarts: Vec<ServiceDomain>,
}

/// Simulated microkernel fault injector modeling SexOS's ring-3 restart supervisor.
#[derive(Clone, Debug)]
pub struct ChaosFaultInjector {
    services: [ServiceRuntimeState; CORE_SERVICE_COUNT],
    security: SecurityPosture,
    now_us: u64,
    total_kernel_panics: u32,
}

impl Default for ChaosFaultInjector {
    fn default() -> Self {
        Self::new()
    }
}

impl ChaosFaultInjector {
    /// Creates a fresh chaos injector with all 6 core services running at epoch 1
    /// and a fail-closed default [`SecurityPosture`].
    pub const fn new() -> Self {
        Self {
            services: [
                ServiceRuntimeState::new(ServiceDomain::SexGpuNv),
                ServiceRuntimeState::new(ServiceDomain::SexDisplay),
                ServiceRuntimeState::new(ServiceDomain::SexNet),
                ServiceRuntimeState::new(ServiceDomain::SexBell),
                ServiceRuntimeState::new(ServiceDomain::SexFiles),
                ServiceRuntimeState::new(ServiceDomain::SilkShell),
            ],
            security: SecurityPosture::fail_closed_default(),
            now_us: 1_000_000,
            total_kernel_panics: 0,
        }
    }

    /// Returns the current monotonic simulation clock in microseconds.
    pub const fn now_us(&self) -> u64 {
        self.now_us
    }

    /// Advances the simulation clock by `delta_us` microseconds.
    pub fn advance_time(&mut self, delta_us: u64) {
        self.now_us = self.now_us.saturating_add(delta_us);
    }

    /// Returns the current global fail-closed security posture.
    pub const fn security_posture(&self) -> SecurityPosture {
        self.security
    }

    /// Sets the desktop screen lock state (`SilkShell`).
    pub fn set_screen_locked(&mut self, locked: bool) {
        self.security.screen_locked = locked;
    }

    /// Sets the hardware microphone shutter mute state (`SexBell`).
    pub fn set_mic_shutter_muted(&mut self, muted: bool) {
        self.security.mic_shutter_muted = muted;
    }

    /// Sets the active firewall state and rule digest (`SexNet`).
    pub fn set_firewall(&mut self, active: bool, rule_digest: u64) {
        self.security.firewall_rules_active = active;
        self.security.firewall_rule_digest = rule_digest;
    }

    /// Configures active IOMMU leases and GPU loans for a service prior to fault injection.
    pub fn set_active_leases(&mut self, service: ServiceDomain, iommu_leases: u32, gpu_loans: u32) {
        let s = &mut self.services[service.index()];
        s.active_iommu_leases = iommu_leases;
        s.active_gpu_loans = gpu_loans;
    }

    /// Returns the runtime state of a core service.
    pub const fn service_state(&self, service: ServiceDomain) -> &ServiceRuntimeState {
        &self.services[service.index()]
    }

    /// Total ring-0 kernel panics recorded across all injected faults.
    pub const fn total_kernel_panics(&self) -> u32 {
        self.total_kernel_panics
    }

    /// Injects a nominal fault into `service` at `timestamp_us` and runs the
    /// microkernel recovery / crash-loop fallback supervisor.
    pub fn inject_fault(
        &mut self,
        service: ServiceDomain,
        fault_kind: FaultKind,
        timestamp_us: u64,
    ) -> ChaosEvent {
        self.inject_fault_with_overrides(
            service,
            fault_kind,
            timestamp_us,
            FaultOutcomeOverrides::default(),
        )
    }

    /// Injects a fault with optional [`FaultOutcomeOverrides`] for negative invariant testing.
    pub fn inject_fault_with_overrides(
        &mut self,
        service: ServiceDomain,
        fault_kind: FaultKind,
        timestamp_us: u64,
        overrides: FaultOutcomeOverrides,
    ) -> ChaosEvent {
        if timestamp_us > self.now_us {
            self.now_us = timestamp_us;
        }
        let ts = self.now_us;
        let idx = service.index();

        let security_before = self.security;
        let epoch_before = self.services[idx].epoch;
        let caps_before = self.services[idx].boot_caps;
        let iommu_before = self.services[idx].active_iommu_leases;
        let gpu_before = self.services[idx].active_gpu_loans;

        // Sliding crash-loop window reset (mirrors `kernel/src/service_restart.rs:414`).
        if let Some(prev_ts) = self.services[idx].last_fault_ts_us {
            if ts.saturating_sub(prev_ts) > CRASH_LOOP_WINDOW_US {
                self.services[idx].window_restarts = 0;
            }
        }
        self.services[idx].last_fault_ts_us = Some(ts);

        // Owner-exit watch reclaims all IOMMU DMA leases and GPU loans before rearm.
        let leaked_iommu = overrides.leaked_iommu_leases.unwrap_or(0);
        let leaked_gpu = overrides.leaked_gpu_loans.unwrap_or(0);
        let reclaimed_iommu = iommu_before.saturating_sub(leaked_iommu);
        let reclaimed_gpu = gpu_before.saturating_sub(leaked_gpu);
        let leases = LeaseAudit {
            active_iommu_leases_before: iommu_before,
            active_gpu_loans_before: gpu_before,
            reclaimed_iommu_leases: reclaimed_iommu,
            reclaimed_gpu_loans: reclaimed_gpu,
            leaked_iommu_leases: leaked_iommu,
            leaked_gpu_loans: leaked_gpu,
        };

        let kernel_panics = overrides.kernel_panics.unwrap_or(0);
        self.total_kernel_panics = self.total_kernel_panics.saturating_add(kernel_panics);

        let flr_performed = service.performs_device_flr();
        let mut cascaded_restarts = Vec::new();

        // Check crash-loop circuit breaker: after `MAX_RESTARTS_IN_WINDOW` restarts
        // within `CRASH_LOOP_WINDOW_US`, transition safely to degraded fallback.
        let (circuit_breaker_tripped, fallback_activated, recovery_latency_us, caps_after) =
            if self.services[idx].window_restarts >= MAX_RESTARTS_IN_WINDOW
                || matches!(self.services[idx].status, ServiceStatus::DegradedFallback(_))
            {
                let target = service.fallback_target();
                self.services[idx].status = ServiceStatus::DegradedFallback(target);
                self.services[idx].active_iommu_leases = leaked_iommu;
                self.services[idx].active_gpu_loans = leaked_gpu;
                // Fallback cutover drops privileges (0 capability slots) unless overridden.
                let fallback_caps = overrides
                    .post_restart_caps
                    .unwrap_or(CapabilityDigest::new(0, 0));
                self.services[idx].current_caps = fallback_caps;
                // Fallback cutover is faster than full driver re-init, still under SLA.
                let latency = overrides
                    .recovery_latency_us
                    .unwrap_or(service.nominal_recovery_latency_us(fault_kind) / 2);
                (true, Some(target), latency, fallback_caps)
            } else {
                self.services[idx].epoch = self.services[idx].epoch.saturating_add(1);
                self.services[idx].total_restarts =
                    self.services[idx].total_restarts.saturating_add(1);
                self.services[idx].window_restarts =
                    self.services[idx].window_restarts.saturating_add(1);
                self.services[idx].status = ServiceStatus::Running;

                // Post-restart, service starts clean with 0 leaked leases; if leaks were
                // simulated via overrides, retain them in state for visibility.
                self.services[idx].active_iommu_leases = leaked_iommu;
                self.services[idx].active_gpu_loans = leaked_gpu;

                // Restore immutable BOOT capability digest (nothing minted on restart).
                let restored_caps = overrides.post_restart_caps.unwrap_or(caps_before);
                self.services[idx].current_caps = restored_caps;

                // Coordinated Shell -> Display refresh (`kernel/src/service_restart.rs:485`).
                if service == ServiceDomain::SilkShell {
                    let disp_idx = ServiceDomain::SexDisplay.index();
                    if matches!(self.services[disp_idx].status, ServiceStatus::Running) {
                        self.services[disp_idx].epoch =
                            self.services[disp_idx].epoch.saturating_add(1);
                        self.services[disp_idx].total_restarts =
                            self.services[disp_idx].total_restarts.saturating_add(1);
                        cascaded_restarts.push(ServiceDomain::SexDisplay);
                    }
                }

                let latency = overrides
                    .recovery_latency_us
                    .unwrap_or_else(|| service.nominal_recovery_latency_us(fault_kind));
                (false, None, latency, restored_caps)
            };

        let security_after = overrides.post_security_posture.unwrap_or(security_before);
        self.security = security_after;

        self.now_us = ts.saturating_add(recovery_latency_us);

        ChaosEvent {
            service,
            fault_kind,
            timestamp_us: ts,
            epoch_before,
            epoch_after: self.services[idx].epoch,
            kernel_panics,
            recovery_latency_us,
            flr_performed,
            leases,
            caps_before,
            caps_after,
            security_before,
            security_after,
            circuit_breaker_tripped,
            fallback_activated,
            cascaded_restarts,
        }
    }

    /// Injects a sequence of cascading faults across multiple services separated by `step_us`.
    pub fn inject_cascading_faults(
        &mut self,
        targets: &[(ServiceDomain, FaultKind)],
        start_us: u64,
        step_us: u64,
    ) -> Vec<ChaosEvent> {
        let mut events = Vec::with_capacity(targets.len());
        let mut ts = start_us;
        for &(service, fault_kind) in targets {
            events.push(self.inject_fault(service, fault_kind, ts));
            ts = self.now_us.saturating_add(step_us);
        }
        events
    }
}

/// Specific hard microkernel invariant violation detected by [`RecoveryAuditEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvariantViolation {
    /// Invariant 1 violated: ring-0 kernel panicked (`kernel_panics > 0`).
    KernelPanic { count: u32 },
    /// Invariant 2 violated: recovery latency exceeded [`RECOVERY_SLA_US`].
    SlaBreach { latency_us: u64, sla_us: u64 },
    /// Invariant 3a violated: IOMMU DMA leases were not reclaimed on owner exit.
    LeakedIommuLeases { leaked: u32 },
    /// Invariant 3b violated: GPU buffer/context loans were not reclaimed on owner exit.
    LeakedGpuLoans { leaked: u32 },
    /// Invariant 4 violated: restarted service received more authority than its BOOT digest.
    CapabilityInflation {
        added_rights_mask: u64,
        pre_count: u32,
        post_count: u32,
    },
    /// Invariant 5a violated: locked desktop screen (`SilkShell`) became unlocked.
    ScreenLockDropped,
    /// Invariant 5b violated: muted hardware mic shutter (`SexBell`) became unmuted.
    MicShutterUnmuted,
    /// Invariant 5c violated: active firewall rules (`SexNet`) were dropped or altered.
    FirewallRulesDropped,
}

/// Audit verdict for a single [`ChaosEvent`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditVerdict {
    /// Target service audited.
    pub service: ServiceDomain,
    /// Fault kind injected.
    pub fault_kind: FaultKind,
    /// Measured recovery or fallback latency in microseconds.
    pub recovery_latency_us: u64,
    /// Whether all five hard microkernel invariants held.
    pub passed: bool,
    /// List of any invariant violations found (empty when `passed == true`).
    pub violations: Vec<InvariantViolation>,
    /// Fallback activated if the crash-loop circuit breaker tripped.
    pub fallback_activated: Option<FallbackTarget>,
}

/// Per-service accumulated audit metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceAuditStats {
    pub service: ServiceDomain,
    pub cycles: u32,
    pub passed: u32,
    pub failed: u32,
    pub max_latency_us: u64,
    pub total_latency_us: u64,
    pub circuit_breaker_trips: u32,
    pub last_fallback: Option<FallbackTarget>,
}

impl ServiceAuditStats {
    const fn new(service: ServiceDomain) -> Self {
        Self {
            service,
            cycles: 0,
            passed: 0,
            failed: 0,
            max_latency_us: 0,
            total_latency_us: 0,
            circuit_breaker_trips: 0,
            last_fallback: None,
        }
    }

    /// Integer mean recovery latency in microseconds (`0` if no cycles recorded).
    pub const fn mean_latency_us(&self) -> u64 {
        if self.cycles == 0 {
            0
        } else {
            self.total_latency_us / (self.cycles as u64)
        }
    }
}

/// Aggregated audit summary across an entire chaos campaign.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditSummary {
    pub total_cycles: u32,
    pub passed_cycles: u32,
    pub failed_cycles: u32,
    pub total_kernel_panics: u32,
    pub min_recovery_latency_us: u64,
    pub max_recovery_latency_us: u64,
    pub mean_recovery_latency_us: u64,
    pub total_leaked_iommu_leases: u32,
    pub total_leaked_gpu_loans: u32,
    pub total_capability_inflations: u32,
    pub total_security_regressions: u32,
    pub circuit_breaker_trips: u32,
    pub per_service: [ServiceAuditStats; CORE_SERVICE_COUNT],
}

impl AuditSummary {
    /// Returns `true` if at least one cycle ran and every cycle passed all 5 invariants.
    pub const fn all_invariants_held(&self) -> bool {
        self.total_cycles > 0 && self.failed_cycles == 0
    }
}

/// Audits [`ChaosEvent`]s against the 5 hard microkernel invariants and produces
/// aggregate metrics and scoreboard Markdown summaries.
#[derive(Clone, Debug)]
pub struct RecoveryAuditEngine {
    sla_us: u64,
    verdicts: Vec<AuditVerdict>,
    total_cycles: u32,
    passed_cycles: u32,
    failed_cycles: u32,
    total_kernel_panics: u32,
    min_latency_us: u64,
    max_latency_us: u64,
    total_latency_us: u64,
    total_leaked_iommu_leases: u32,
    total_leaked_gpu_loans: u32,
    total_capability_inflations: u32,
    total_security_regressions: u32,
    circuit_breaker_trips: u32,
    per_service: [ServiceAuditStats; CORE_SERVICE_COUNT],
}

impl Default for RecoveryAuditEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl RecoveryAuditEngine {
    /// Creates an audit engine enforcing the standard [`RECOVERY_SLA_US`] (500 ms) SLA.
    pub const fn new() -> Self {
        Self::with_sla_us(RECOVERY_SLA_US)
    }

    /// Creates an audit engine with a custom latency SLA in microseconds.
    pub const fn with_sla_us(sla_us: u64) -> Self {
        Self {
            sla_us,
            verdicts: Vec::new(),
            total_cycles: 0,
            passed_cycles: 0,
            failed_cycles: 0,
            total_kernel_panics: 0,
            min_latency_us: u64::MAX,
            max_latency_us: 0,
            total_latency_us: 0,
            total_leaked_iommu_leases: 0,
            total_leaked_gpu_loans: 0,
            total_capability_inflations: 0,
            total_security_regressions: 0,
            circuit_breaker_trips: 0,
            per_service: [
                ServiceAuditStats::new(ServiceDomain::SexGpuNv),
                ServiceAuditStats::new(ServiceDomain::SexDisplay),
                ServiceAuditStats::new(ServiceDomain::SexNet),
                ServiceAuditStats::new(ServiceDomain::SexBell),
                ServiceAuditStats::new(ServiceDomain::SexFiles),
                ServiceAuditStats::new(ServiceDomain::SilkShell),
            ],
        }
    }

    /// Audits a single [`ChaosEvent`] against all five hard microkernel invariants
    /// and records the resulting [`AuditVerdict`].
    pub fn audit(&mut self, event: &ChaosEvent) -> AuditVerdict {
        let mut violations = Vec::new();

        // Invariant 1: kernel_panics == 0 (ring-0 stays completely unaffected).
        if event.kernel_panics != 0 {
            violations.push(InvariantViolation::KernelPanic {
                count: event.kernel_panics,
            });
        }

        // Invariant 2: recovery_latency_us <= 500_000 (< 500 ms SLA).
        if event.recovery_latency_us > self.sla_us {
            violations.push(InvariantViolation::SlaBreach {
                latency_us: event.recovery_latency_us,
                sla_us: self.sla_us,
            });
        }

        // Invariant 3: leaked_iommu_leases == 0 && leaked_gpu_loans == 0.
        if event.leases.leaked_iommu_leases != 0 {
            violations.push(InvariantViolation::LeakedIommuLeases {
                leaked: event.leases.leaked_iommu_leases,
            });
        }
        if event.leases.leaked_gpu_loans != 0 {
            violations.push(InvariantViolation::LeakedGpuLoans {
                leaked: event.leases.leaked_gpu_loans,
            });
        }

        // Invariant 4: capability_inflation == 0 (post <= original BOOT capability digest).
        if !event.caps_before.dominates(event.caps_after) {
            let added_rights_mask = event.caps_after.rights_mask & !event.caps_before.rights_mask;
            violations.push(InvariantViolation::CapabilityInflation {
                added_rights_mask,
                pre_count: event.caps_before.cap_count,
                post_count: event.caps_after.cap_count,
            });
            self.total_capability_inflations = self.total_capability_inflations.saturating_add(1);
        }

        // Invariant 5: Fail-closed security continuity across all three security domains.
        let mut security_regressions = 0u32;
        if event.security_before.screen_locked && !event.security_after.screen_locked {
            violations.push(InvariantViolation::ScreenLockDropped);
            security_regressions += 1;
        }
        if event.security_before.mic_shutter_muted && !event.security_after.mic_shutter_muted {
            violations.push(InvariantViolation::MicShutterUnmuted);
            security_regressions += 1;
        }
        if event.security_before.firewall_rules_active
            && (!event.security_after.firewall_rules_active
                || event.security_after.firewall_rule_digest
                    != event.security_before.firewall_rule_digest)
        {
            violations.push(InvariantViolation::FirewallRulesDropped);
            security_regressions += 1;
        }
        self.total_security_regressions = self
            .total_security_regressions
            .saturating_add(security_regressions);

        let passed = violations.is_empty();

        self.total_cycles = self.total_cycles.saturating_add(1);
        if passed {
            self.passed_cycles = self.passed_cycles.saturating_add(1);
        } else {
            self.failed_cycles = self.failed_cycles.saturating_add(1);
        }

        self.total_kernel_panics = self
            .total_kernel_panics
            .saturating_add(event.kernel_panics);
        if event.recovery_latency_us < self.min_latency_us {
            self.min_latency_us = event.recovery_latency_us;
        }
        if event.recovery_latency_us > self.max_latency_us {
            self.max_latency_us = event.recovery_latency_us;
        }
        self.total_latency_us = self
            .total_latency_us
            .saturating_add(event.recovery_latency_us);
        self.total_leaked_iommu_leases = self
            .total_leaked_iommu_leases
            .saturating_add(event.leases.leaked_iommu_leases);
        self.total_leaked_gpu_loans = self
            .total_leaked_gpu_loans
            .saturating_add(event.leases.leaked_gpu_loans);
        if event.circuit_breaker_tripped {
            self.circuit_breaker_trips = self.circuit_breaker_trips.saturating_add(1);
        }

        let stats = &mut self.per_service[event.service.index()];
        stats.cycles = stats.cycles.saturating_add(1);
        if passed {
            stats.passed = stats.passed.saturating_add(1);
        } else {
            stats.failed = stats.failed.saturating_add(1);
        }
        if event.recovery_latency_us > stats.max_latency_us {
            stats.max_latency_us = event.recovery_latency_us;
        }
        stats.total_latency_us = stats
            .total_latency_us
            .saturating_add(event.recovery_latency_us);
        if event.circuit_breaker_tripped {
            stats.circuit_breaker_trips = stats.circuit_breaker_trips.saturating_add(1);
            stats.last_fallback = event.fallback_activated;
        }

        let verdict = AuditVerdict {
            service: event.service,
            fault_kind: event.fault_kind,
            recovery_latency_us: event.recovery_latency_us,
            passed,
            violations,
            fallback_activated: event.fallback_activated,
        };
        self.verdicts.push(verdict.clone());
        verdict
    }

    /// Audits a slice of [`ChaosEvent`]s in order and returns their verdicts.
    pub fn audit_all(&mut self, events: &[ChaosEvent]) -> Vec<AuditVerdict> {
        events.iter().map(|ev| self.audit(ev)).collect()
    }

    /// Returns all recorded [`AuditVerdict`]s.
    pub fn verdicts(&self) -> &[AuditVerdict] {
        &self.verdicts
    }

    /// Computes an aggregated [`AuditSummary`] using pure integer arithmetic.
    pub fn summary(&self) -> AuditSummary {
        let min_recovery_latency_us = if self.total_cycles == 0 {
            0
        } else {
            self.min_latency_us
        };
        let mean_recovery_latency_us = if self.total_cycles == 0 {
            0
        } else {
            self.total_latency_us / (self.total_cycles as u64)
        };
        AuditSummary {
            total_cycles: self.total_cycles,
            passed_cycles: self.passed_cycles,
            failed_cycles: self.failed_cycles,
            total_kernel_panics: self.total_kernel_panics,
            min_recovery_latency_us,
            max_recovery_latency_us: self.max_latency_us,
            mean_recovery_latency_us,
            total_leaked_iommu_leases: self.total_leaked_iommu_leases,
            total_leaked_gpu_loans: self.total_leaked_gpu_loans,
            total_capability_inflations: self.total_capability_inflations,
            total_security_regressions: self.total_security_regressions,
            circuit_breaker_trips: self.circuit_breaker_trips,
            per_service: self.per_service,
        }
    }

    /// Renders a Markdown scoreboard summary row and per-service breakdown table.
    ///
    /// Explicitly labeled as **host-side fault-isolation simulation (pending x17
    /// bare-metal Chaos receipt)** so simulated numbers are never confused with
    /// hardware receipts. Uses pure integer formatting (`ms` with 3 decimal digits).
    pub fn render_scoreboard_summary(&self) -> String {
        let s = self.summary();
        let status_label = if s.all_invariants_held() {
            "PASS"
        } else if s.total_cycles == 0 {
            "NO_DATA"
        } else {
            "FAIL"
        };

        let mut out = String::new();
        out.push_str(
            "### Kill-a-Driver Microkernel Fault-Isolation Scoreboard (Host-Side Simulation — Pending x17 Bare-Metal Chaos Receipt)\n\n",
        );
        out.push_str(
            "| Metric | SexOS (Host Sim) | Linux Baseline | Verdict | Notes |\n",
        );
        out.push_str("|--------|-----------------:|---------------:|---------|-------|\n");
        out.push_str(&format!(
            "| Kill-a-Driver recovery (max / mean) | {} / {} | Kernel panic / manual reboot | {} ({}/{}) | Host-side fault-isolation simulation (pending x17 bare-metal Chaos receipt); panics={}, iommu_leaks={}, gpu_leaks={}, cap_inflation={}, sec_regressions={}, circuit_breakers={} |\n\n",
            format_us_as_ms(s.max_recovery_latency_us),
            format_us_as_ms(s.mean_recovery_latency_us),
            status_label,
            s.passed_cycles,
            s.total_cycles,
            s.total_kernel_panics,
            s.total_leaked_iommu_leases,
            s.total_leaked_gpu_loans,
            s.total_capability_inflations,
            s.total_security_regressions,
            s.circuit_breaker_trips,
        ));

        out.push_str("| Service | PD | Cycles | Passed | Max Latency | Mean Latency | Fallback Trips |\n");
        out.push_str("|---------|---:|-------:|-------:|------------:|-------------:|---------------:|\n");
        for st in &s.per_service {
            let fallback_note = match st.last_fallback {
                Some(fb) => format!("{} ({})", st.circuit_breaker_trips, fb.label()),
                None => format!("{}", st.circuit_breaker_trips),
            };
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} |\n",
                st.service.name(),
                st.service.pd_id(),
                st.cycles,
                st.passed,
                format_us_as_ms(st.max_latency_us),
                format_us_as_ms(st.mean_latency_us()),
                fallback_note,
            ));
        }
        out
    }
}

/// Formats microseconds as `X.YYY ms` using pure integer arithmetic (`+soft-float` safe).
pub fn format_us_as_ms(us: u64) -> String {
    let ms = us / 1_000;
    let frac = us % 1_000;
    format!("{}.{:03} ms", ms, frac)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn kill_sexgpu_nv_recovers_within_sla_and_reclaims_loans() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        let ev = inj.inject_fault(ServiceDomain::SexGpuNv, FaultKind::CrashSigSegv, 2_000_000);
        let verdict = audit.audit(&ev);

        assert!(verdict.passed, "unexpected violations: {:?}", verdict.violations);
        assert_eq!(ev.service.pd_id(), 53);
        assert_eq!(ev.kernel_panics, 0);
        assert!(ev.recovery_latency_us <= RECOVERY_SLA_US);
        assert!(ev.flr_performed);
        assert_eq!(ev.leases.active_iommu_leases_before, 4);
        assert_eq!(ev.leases.active_gpu_loans_before, 6);
        assert_eq!(ev.leases.reclaimed_iommu_leases, 4);
        assert_eq!(ev.leases.reclaimed_gpu_loans, 6);
        assert_eq!(ev.leases.leaked_iommu_leases, 0);
        assert_eq!(ev.leases.leaked_gpu_loans, 0);
        assert_eq!(ev.epoch_before, 1);
        assert_eq!(ev.epoch_after, 2);
        assert!(!ev.circuit_breaker_tripped);
        assert_eq!(inj.service_state(ServiceDomain::SexGpuNv).epoch, 2);
    }

    #[test]
    fn kill_sexdisplay_recovers_without_flr_and_within_sla() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        let ev = inj.inject_fault(ServiceDomain::SexDisplay, FaultKind::CrashSigSegv, 3_000_000);
        let verdict = audit.audit(&ev);

        assert!(verdict.passed);
        assert_eq!(ev.service.pd_id(), 1);
        assert!(!ev.flr_performed, "SexDisplay must not FLR firmware framebuffer");
        assert!(ev.recovery_latency_us <= RECOVERY_SLA_US);
        assert_eq!(ev.leases.reclaimed_gpu_loans, 2);
        assert_eq!(ev.leases.leaked_gpu_loans, 0);
    }

    #[test]
    fn kill_sexnet_recovers_and_retains_firewall_rules() {
        let mut inj = ChaosFaultInjector::new();
        inj.set_firewall(true, 0xCAFE_BABE_1234_5678);
        let mut audit = RecoveryAuditEngine::new();

        let ev = inj.inject_fault(ServiceDomain::SexNet, FaultKind::WatchdogHang, 4_000_000);
        let verdict = audit.audit(&ev);

        assert!(verdict.passed);
        assert_eq!(ev.service.pd_id(), 13);
        assert!(ev.flr_performed);
        assert_eq!(ev.leases.reclaimed_iommu_leases, 3);
        assert!(ev.security_after.firewall_rules_active);
        assert_eq!(ev.security_after.firewall_rule_digest, 0xCAFE_BABE_1234_5678);
    }

    #[test]
    fn kill_sexbell_recovers_and_retains_muted_mic_shutter() {
        let mut inj = ChaosFaultInjector::new();
        inj.set_mic_shutter_muted(true);
        let mut audit = RecoveryAuditEngine::new();

        let ev = inj.inject_fault(ServiceDomain::SexBell, FaultKind::OomAbort, 5_000_000);
        let verdict = audit.audit(&ev);

        assert!(verdict.passed);
        assert_eq!(ev.service.pd_id(), 10);
        assert!(ev.flr_performed);
        assert_eq!(ev.leases.reclaimed_iommu_leases, 2);
        assert!(ev.security_after.mic_shutter_muted);
    }

    #[test]
    fn kill_sexfiles_recovers_cleanly_within_sla() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        let ev = inj.inject_fault(ServiceDomain::SexFiles, FaultKind::WatchdogHang, 6_000_000);
        let verdict = audit.audit(&ev);

        assert!(verdict.passed);
        assert_eq!(ev.service.pd_id(), 11);
        assert!(!ev.flr_performed);
        assert_eq!(ev.service.watchdog_limit_ms(), 60_000);
        assert!(ev.recovery_latency_us <= RECOVERY_SLA_US);
    }

    #[test]
    fn kill_silk_shell_recovers_retains_lock_and_cascades_display() {
        let mut inj = ChaosFaultInjector::new();
        inj.set_screen_locked(true);
        let mut audit = RecoveryAuditEngine::new();

        let ev = inj.inject_fault(ServiceDomain::SilkShell, FaultKind::CrashSigSegv, 7_000_000);
        let verdict = audit.audit(&ev);

        assert!(verdict.passed);
        assert_eq!(ev.service.pd_id(), 3);
        assert!(ev.security_after.screen_locked);
        assert_eq!(ev.cascaded_restarts, vec![ServiceDomain::SexDisplay]);
        assert_eq!(inj.service_state(ServiceDomain::SexDisplay).epoch, 2);
    }

    #[test]
    fn all_four_fault_kinds_pass_audit() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        let kinds = [
            FaultKind::CrashSigSegv,
            FaultKind::WatchdogHang,
            FaultKind::OomAbort,
            FaultKind::CapabilityViolation,
        ];
        for (i, &kind) in kinds.iter().enumerate() {
            let service = ServiceDomain::ALL[i];
            let ev = inj.inject_fault(service, kind, 10_000_000 + (i as u64) * 1_000_000);
            let verdict = audit.audit(&ev);
            assert!(verdict.passed, "fault {:?} on {:?} failed", kind, service);
            assert_eq!(verdict.fault_kind, kind);
        }
        assert_eq!(audit.summary().passed_cycles, 4);
        assert_eq!(audit.summary().failed_cycles, 0);
    }

    #[test]
    fn multi_service_cascading_kills_stay_isolated() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        let cascade = [
            (ServiceDomain::SexGpuNv, FaultKind::CrashSigSegv),
            (ServiceDomain::SexNet, FaultKind::WatchdogHang),
            (ServiceDomain::SexBell, FaultKind::OomAbort),
            (ServiceDomain::SexFiles, FaultKind::CapabilityViolation),
            (ServiceDomain::SexDisplay, FaultKind::CrashSigSegv),
            (ServiceDomain::SilkShell, FaultKind::WatchdogHang),
        ];

        let events = inj.inject_cascading_faults(&cascade, 20_000_000, 50_000);
        let verdicts = audit.audit_all(&events);

        assert_eq!(verdicts.len(), 6);
        assert!(verdicts.iter().all(|v| v.passed));
        let summary = audit.summary();
        assert!(summary.all_invariants_held());
        assert_eq!(summary.total_cycles, 6);
        assert_eq!(summary.total_kernel_panics, 0);
        assert_eq!(summary.total_leaked_iommu_leases, 0);
        assert_eq!(summary.total_leaked_gpu_loans, 0);
        assert_eq!(summary.total_capability_inflations, 0);
        assert_eq!(summary.total_security_regressions, 0);
        assert!(summary.max_recovery_latency_us <= RECOVERY_SLA_US);
    }

    #[test]
    fn detects_kernel_panic_invariant_violation() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        let ev = inj.inject_fault_with_overrides(
            ServiceDomain::SexGpuNv,
            FaultKind::CrashSigSegv,
            2_000_000,
            FaultOutcomeOverrides {
                kernel_panics: Some(1),
                ..FaultOutcomeOverrides::default()
            },
        );
        let verdict = audit.audit(&ev);

        assert!(!verdict.passed);
        assert!(verdict
            .violations
            .contains(&InvariantViolation::KernelPanic { count: 1 }));
        assert_eq!(audit.summary().total_kernel_panics, 1);
        assert_eq!(inj.total_kernel_panics(), 1);
    }

    #[test]
    fn detects_sla_breach_and_accepts_exact_500ms_boundary() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        let ok_ev = inj.inject_fault_with_overrides(
            ServiceDomain::SexNet,
            FaultKind::WatchdogHang,
            2_000_000,
            FaultOutcomeOverrides {
                recovery_latency_us: Some(RECOVERY_SLA_US),
                ..FaultOutcomeOverrides::default()
            },
        );
        assert!(audit.audit(&ok_ev).passed);

        let slow_ev = inj.inject_fault_with_overrides(
            ServiceDomain::SexNet,
            FaultKind::WatchdogHang,
            5_000_000,
            FaultOutcomeOverrides {
                recovery_latency_us: Some(RECOVERY_SLA_US + 1),
                ..FaultOutcomeOverrides::default()
            },
        );
        let slow_verdict = audit.audit(&slow_ev);
        assert!(!slow_verdict.passed);
        assert!(slow_verdict.violations.contains(&InvariantViolation::SlaBreach {
            latency_us: RECOVERY_SLA_US + 1,
            sla_us: RECOVERY_SLA_US,
        }));
    }

    #[test]
    fn detects_leaked_iommu_leases() {
        let mut inj = ChaosFaultInjector::new();
        inj.set_active_leases(ServiceDomain::SexNet, 5, 0);
        let mut audit = RecoveryAuditEngine::new();

        let ev = inj.inject_fault_with_overrides(
            ServiceDomain::SexNet,
            FaultKind::CrashSigSegv,
            2_000_000,
            FaultOutcomeOverrides {
                leaked_iommu_leases: Some(2),
                ..FaultOutcomeOverrides::default()
            },
        );
        let verdict = audit.audit(&ev);

        assert!(!verdict.passed);
        assert!(verdict
            .violations
            .contains(&InvariantViolation::LeakedIommuLeases { leaked: 2 }));
        assert_eq!(ev.leases.reclaimed_iommu_leases, 3);
        assert_eq!(audit.summary().total_leaked_iommu_leases, 2);
    }

    #[test]
    fn detects_leaked_gpu_loans() {
        let mut inj = ChaosFaultInjector::new();
        inj.set_active_leases(ServiceDomain::SexGpuNv, 4, 8);
        let mut audit = RecoveryAuditEngine::new();

        let ev = inj.inject_fault_with_overrides(
            ServiceDomain::SexGpuNv,
            FaultKind::OomAbort,
            2_000_000,
            FaultOutcomeOverrides {
                leaked_gpu_loans: Some(3),
                ..FaultOutcomeOverrides::default()
            },
        );
        let verdict = audit.audit(&ev);

        assert!(!verdict.passed);
        assert!(verdict
            .violations
            .contains(&InvariantViolation::LeakedGpuLoans { leaked: 3 }));
        assert_eq!(ev.leases.reclaimed_gpu_loans, 5);
        assert_eq!(audit.summary().total_leaked_gpu_loans, 3);
    }

    #[test]
    fn refuses_capability_inflation_and_allows_attenuation() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();
        let orig = ServiceDomain::SexFiles.boot_capability_digest();

        // Attenuated (strictly fewer rights and slots) must PASS.
        let attenuated = CapabilityDigest::new(orig.rights_mask & !0x1, orig.cap_count - 1);
        let ev_ok = inj.inject_fault_with_overrides(
            ServiceDomain::SexFiles,
            FaultKind::CapabilityViolation,
            2_000_000,
            FaultOutcomeOverrides {
                post_restart_caps: Some(attenuated),
                ..FaultOutcomeOverrides::default()
            },
        );
        assert!(audit.audit(&ev_ok).passed);

        // Inflated (extra right bit + extra slot) must FAIL.
        let inflated = CapabilityDigest::new(orig.rights_mask | (1u64 << 40), orig.cap_count + 1);
        let ev_bad = inj.inject_fault_with_overrides(
            ServiceDomain::SexFiles,
            FaultKind::CapabilityViolation,
            4_000_000,
            FaultOutcomeOverrides {
                post_restart_caps: Some(inflated),
                ..FaultOutcomeOverrides::default()
            },
        );
        let verdict = audit.audit(&ev_bad);
        assert!(!verdict.passed);
        assert!(verdict
            .violations
            .contains(&InvariantViolation::CapabilityInflation {
                added_rights_mask: 1u64 << 40,
                pre_count: orig.cap_count,
                post_count: orig.cap_count + 1,
            }));
        assert_eq!(audit.summary().total_capability_inflations, 1);
    }

    #[test]
    fn detects_fail_closed_screen_lock_drop() {
        let mut inj = ChaosFaultInjector::new();
        inj.set_screen_locked(true);
        let mut audit = RecoveryAuditEngine::new();

        let mut bad_posture = inj.security_posture();
        bad_posture.screen_locked = false;

        let ev = inj.inject_fault_with_overrides(
            ServiceDomain::SilkShell,
            FaultKind::CrashSigSegv,
            2_000_000,
            FaultOutcomeOverrides {
                post_security_posture: Some(bad_posture),
                ..FaultOutcomeOverrides::default()
            },
        );
        let verdict = audit.audit(&ev);
        assert!(!verdict.passed);
        assert!(verdict
            .violations
            .contains(&InvariantViolation::ScreenLockDropped));
        assert_eq!(audit.summary().total_security_regressions, 1);
    }

    #[test]
    fn detects_fail_closed_mic_shutter_unmute() {
        let mut inj = ChaosFaultInjector::new();
        inj.set_mic_shutter_muted(true);
        let mut audit = RecoveryAuditEngine::new();

        let mut bad_posture = inj.security_posture();
        bad_posture.mic_shutter_muted = false;

        let ev = inj.inject_fault_with_overrides(
            ServiceDomain::SexBell,
            FaultKind::OomAbort,
            2_000_000,
            FaultOutcomeOverrides {
                post_security_posture: Some(bad_posture),
                ..FaultOutcomeOverrides::default()
            },
        );
        let verdict = audit.audit(&ev);
        assert!(!verdict.passed);
        assert!(verdict
            .violations
            .contains(&InvariantViolation::MicShutterUnmuted));
    }

    #[test]
    fn detects_fail_closed_firewall_drop_and_digest_tamper() {
        let mut inj = ChaosFaultInjector::new();
        inj.set_firewall(true, 0xAAAA_BBBB_CCCC_DDDD);
        let mut audit = RecoveryAuditEngine::new();

        let mut tampered = inj.security_posture();
        tampered.firewall_rule_digest = 0xDEAD_BEEF;

        let ev = inj.inject_fault_with_overrides(
            ServiceDomain::SexNet,
            FaultKind::WatchdogHang,
            2_000_000,
            FaultOutcomeOverrides {
                post_security_posture: Some(tampered),
                ..FaultOutcomeOverrides::default()
            },
        );
        let verdict = audit.audit(&ev);
        assert!(!verdict.passed);
        assert!(verdict
            .violations
            .contains(&InvariantViolation::FirewallRulesDropped));
    }

    #[test]
    fn crash_loop_circuit_breaker_sexgpu_nv_falls_back_to_intel_igpu() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        // First MAX_RESTARTS_IN_WINDOW (3) faults inside the 60 s window recover cleanly.
        for i in 0..MAX_RESTARTS_IN_WINDOW {
            inj.set_active_leases(ServiceDomain::SexGpuNv, 4, 6);
            let ev = inj.inject_fault(
                ServiceDomain::SexGpuNv,
                FaultKind::CrashSigSegv,
                2_000_000 + (i as u64) * 5_000_000,
            );
            assert!(audit.audit(&ev).passed);
            assert!(!ev.circuit_breaker_tripped);
            assert_eq!(ev.fallback_activated, None);
            assert_eq!(
                inj.service_state(ServiceDomain::SexGpuNv).status,
                ServiceStatus::Running
            );
        }

        // 4th fault within the window trips the circuit breaker -> Intel iGPU fallback.
        inj.set_active_leases(ServiceDomain::SexGpuNv, 4, 6);
        let trip_ev = inj.inject_fault(
            ServiceDomain::SexGpuNv,
            FaultKind::CrashSigSegv,
            20_000_000,
        );
        let verdict = audit.audit(&trip_ev);

        assert!(verdict.passed);
        assert!(trip_ev.circuit_breaker_tripped);
        assert_eq!(trip_ev.fallback_activated, Some(FallbackTarget::IntelIGpu));
        assert_eq!(trip_ev.leases.leaked_iommu_leases, 0);
        assert_eq!(trip_ev.leases.leaked_gpu_loans, 0);
        assert_eq!(
            inj.service_state(ServiceDomain::SexGpuNv).status,
            ServiceStatus::DegradedFallback(FallbackTarget::IntelIGpu)
        );
        // Epoch does not thrash further once degraded to fallback.
        assert_eq!(trip_ev.epoch_after, trip_ev.epoch_before);
        assert_eq!(audit.summary().circuit_breaker_trips, 1);
    }

    #[test]
    fn crash_loop_window_expiry_resets_counter() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        for i in 0..MAX_RESTARTS_IN_WINDOW {
            let ev = inj.inject_fault(
                ServiceDomain::SexNet,
                FaultKind::WatchdogHang,
                2_000_000 + (i as u64) * 2_000_000,
            );
            assert!(audit.audit(&ev).passed);
            assert!(!ev.circuit_breaker_tripped);
        }

        // Advance past CRASH_LOOP_WINDOW_US (60 s): window counter must reset, no fallback.
        let later_ts = inj.now_us() + CRASH_LOOP_WINDOW_US + 1_000_000;
        let ev = inj.inject_fault(ServiceDomain::SexNet, FaultKind::WatchdogHang, later_ts);
        assert!(audit.audit(&ev).passed);
        assert!(!ev.circuit_breaker_tripped);
        assert_eq!(
            inj.service_state(ServiceDomain::SexNet).status,
            ServiceStatus::Running
        );
        assert_eq!(inj.service_state(ServiceDomain::SexNet).window_restarts, 1);
    }

    #[test]
    fn crash_loop_fallback_preserves_fail_closed_security() {
        let mut inj = ChaosFaultInjector::new();
        inj.set_screen_locked(true);
        inj.set_mic_shutter_muted(true);
        inj.set_firewall(true, 0x1122_3344_5566_7788);
        let mut audit = RecoveryAuditEngine::new();

        let targets = [
            (ServiceDomain::SilkShell, FallbackTarget::SafeCompositorShell),
            (ServiceDomain::SexBell, FallbackTarget::SilentFailClosed),
            (ServiceDomain::SexNet, FallbackTarget::OfflineFailClosed),
        ];

        let mut ts = 2_000_000u64;
        for &(service, expected_fb) in &targets {
            for _ in 0..=MAX_RESTARTS_IN_WINDOW {
                let ev = inj.inject_fault(service, FaultKind::OomAbort, ts);
                assert!(audit.audit(&ev).passed);
                ts = inj.now_us() + 1_000_000;
            }
            assert_eq!(
                inj.service_state(service).status,
                ServiceStatus::DegradedFallback(expected_fb)
            );
        }

        let posture = inj.security_posture();
        assert!(posture.screen_locked);
        assert!(posture.mic_shutter_muted);
        assert!(posture.firewall_rules_active);
        assert_eq!(posture.firewall_rule_digest, 0x1122_3344_5566_7788);
        assert_eq!(audit.summary().total_security_regressions, 0);
        assert_eq!(audit.summary().circuit_breaker_trips, 3);
    }

    #[test]
    fn scoreboard_summary_formats_integer_ms_and_simulation_disclaimer() {
        let mut inj = ChaosFaultInjector::new();
        let mut audit = RecoveryAuditEngine::new();

        let events = inj.inject_cascading_faults(
            &[
                (ServiceDomain::SexGpuNv, FaultKind::CrashSigSegv),
                (ServiceDomain::SexDisplay, FaultKind::CrashSigSegv),
                (ServiceDomain::SexNet, FaultKind::WatchdogHang),
                (ServiceDomain::SexBell, FaultKind::OomAbort),
                (ServiceDomain::SexFiles, FaultKind::WatchdogHang),
                (ServiceDomain::SilkShell, FaultKind::CapabilityViolation),
            ],
            5_000_000,
            100_000,
        );
        audit.audit_all(&events);

        let md = audit.render_scoreboard_summary();
        assert!(md.contains("Host-Side Simulation"));
        assert!(md.contains("pending x17 bare-metal Chaos receipt"));
        assert!(md.contains("PASS (6/6)"));
        assert!(md.contains("panics=0, iommu_leaks=0, gpu_leaks=0, cap_inflation=0, sec_regressions=0"));
        assert!(md.contains("`sexgpu-nv`"));
        assert!(md.contains("`sexdisplay`"));
        assert!(md.contains("`sexnet`"));
        assert!(md.contains("`sexbell`"));
        assert!(md.contains("`sexfiles`"));
        assert!(md.contains("`silk-shell`"));
        assert_eq!(format_us_as_ms(169_000), "169.000 ms");
        assert_eq!(format_us_as_ms(500_000), "500.000 ms");
        assert_eq!(format_us_as_ms(12_345), "12.345 ms");
    }
}
