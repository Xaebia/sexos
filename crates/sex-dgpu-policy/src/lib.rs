// SPDX-License-Identifier: GPL-3.0-only
//! Ring-3 discrete GPU power-state, Optimus RTD3 wake/park, ownership handover,
//! vendor/class classification, and thermal/fault fallback policy.
//!
//! Designed to be linked by ring-3 services (`servers/sexacpi` and `servers/sexgpu-nv`),
//! and NEVER by `kernel/`. Ring 0 retains only minimal hardware mechanism (PCI config
//! header save/restore, D0/D3hot register writes, IOMMU requester attach/detach, and
//! `FW_DGPU` capability dispatch).
//!
//! All timing and thermal arithmetic uses pure integer math (`u64` milliseconds and
//! `i32` degrees Celsius) with zero external dependencies and `#![forbid(unsafe_code)]`.

#![no_std]
#![forbid(unsafe_code)]

// ── PCI vendor & class constants ────────────────────────────────────────────

/// PCI Vendor ID: Intel Corporation.
pub const VENDOR_INTEL: u16 = 0x8086;
/// PCI Vendor ID: NVIDIA Corporation.
pub const VENDOR_NVIDIA: u16 = 0x10DE;
/// PCI Vendor ID: Advanced Micro Devices, Inc.
pub const VENDOR_AMD: u16 = 0x1002;
/// PCI Vendor ID: Red Hat / VirtIO.
pub const VENDOR_VIRTIO: u16 = 0x1AF4;

/// PCI base class for Display Controllers.
pub const CLASS_DISPLAY: u8 = 0x03;
/// PCI subclass: VGA Compatible Controller (`0x0300`).
pub const SUBCLASS_VGA: u8 = 0x00;
/// PCI subclass: 3D Controller (`0x0302`, typical muxless Optimus dGPU).
pub const SUBCLASS_3D: u8 = 0x02;
/// PCI subclass: Other Display Controller (`0x0380`).
pub const SUBCLASS_OTHER_DISPLAY: u8 = 0x80;

// ── Timing & thermal constants (pure integer) ───────────────────────────────

/// RTD3 idle timeout on the Balanced power profile (10 s).
pub const IDLE_BALANCED_MS: u64 = 10_000;
/// RTD3 idle timeout on the Performance / AC profile (30 s).
pub const IDLE_PERFORMANCE_MS: u64 = 30_000;
/// RTD3 idle timeout on the Battery Saver profile (3 s).
pub const IDLE_SAVER_MS: u64 = 3_000;

/// Minimum active dwell time on Balanced profile before RTD3 may park (3 s).
/// Prevents rapid D3cold power-cycle thrashing on bursty workloads.
pub const MIN_DWELL_BALANCED_MS: u64 = 3_000;
/// Minimum active dwell time on Performance profile (5 s).
pub const MIN_DWELL_PERFORMANCE_MS: u64 = 5_000;
/// Minimum active dwell time on Battery Saver profile (1.5 s).
pub const MIN_DWELL_SAVER_MS: u64 = 1_500;

/// Maximum time a holder gets to release its lease cleanly before revocation (5 s).
pub const RELEASE_TIMEOUT_MS: u64 = 5_000;
/// Maximum time a powered GPU waits for its target owner to claim it (15 s).
pub const CLAIM_TIMEOUT_MS: u64 = 15_000;
/// Backoff before retrying a failed wake or faulted GPU (30 s).
pub const FAULT_RETRY_BACKOFF_MS: u64 = 30_000;

/// Consecutive wake or link-train failures before tripping iGPU fallback.
pub const MAX_CONSECUTIVE_WAKE_FAULTS: u8 = 3;

/// GPU die temperature (degrees Celsius) at which thermal throttling begins.
pub const THERMAL_THROTTLE_C: i32 = 90;
/// GPU die temperature (degrees Celsius) at which emergency iGPU fallback trips.
pub const THERMAL_CRITICAL_C: i32 = 95;
/// GPU die temperature (degrees Celsius) required before clearing thermal fallback
/// (15 C hysteresis band below critical).
pub const THERMAL_RECOVERY_C: i32 = 80;

// ── Vendor, class, and chip classification ──────────────────────────────────

/// Classified GPU vendor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuVendor {
    Intel,
    Nvidia,
    Amd,
    Virtio,
    Other(u16),
}

impl GpuVendor {
    pub const fn from_pci_id(vendor_id: u16) -> Self {
        match vendor_id {
            VENDOR_INTEL => Self::Intel,
            VENDOR_NVIDIA => Self::Nvidia,
            VENDOR_AMD => Self::Amd,
            VENDOR_VIRTIO => Self::Virtio,
            other => Self::Other(other),
        }
    }
}

/// PCI topology placement of a GPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuTopology {
    /// On the PCI root bus (no upstream PCI-to-PCI bridge chain): integrated GPU.
    Integrated,
    /// Behind one or more PCIe bridges (discrete GPU).
    /// `root_port_alone` is true when no other device shares the GPU's bus.
    Discrete { root_port_alone: bool },
}

/// Architectural role assigned to a discovered PCI display device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuRole {
    /// Not a display controller (`base_class != 0x03`).
    NonDisplay,
    /// Owns the firmware/BIOS boot framebuffer (must remain powered).
    BootFramebuffer,
    /// Integrated GPU on the root bus (always kept powered).
    PrimaryIntegrated,
    /// Discrete GPU eligible for Optimus offload and RTD3 power management.
    DiscreteOffload,
}

/// NVIDIA GPU microarchitecture generation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NvidiaArch {
    Turing,
    Ampere,
    Ada,
    Blackwell,
    Unknown,
}

/// Decoded NVIDIA `PMC_BOOT_0` chip identity.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NvidiaChip {
    pub arch_id: u16,
    pub name: &'static str,
    pub arch: NvidiaArch,
    /// True on Turing+ architectures supporting PCIe RTD3 (D3cold).
    pub rtd3_capable: bool,
}

/// Decodes NVIDIA `PMC_BOOT_0` (BAR0 + 0x0) into a chip classification.
///
/// Returns `None` if `boot0` is `0` or `u32::MAX` (unmapped/powered-off device).
pub const fn decode_nvidia_pmc_boot0(boot0: u32) -> Option<NvidiaChip> {
    if boot0 == 0 || boot0 == u32::MAX {
        return None;
    }
    let arch_id = ((boot0 >> 20) & 0x1FF) as u16;
    let (name, arch, rtd3_capable) = match arch_id {
        0x162 => ("TU102", NvidiaArch::Turing, true),
        0x164 => ("TU104", NvidiaArch::Turing, true),
        0x166 => ("TU106", NvidiaArch::Turing, true),
        0x167 => ("TU117", NvidiaArch::Turing, true),
        0x168 => ("TU116", NvidiaArch::Turing, true),
        0x170 => ("GA100", NvidiaArch::Ampere, true),
        0x172 => ("GA102", NvidiaArch::Ampere, true),
        0x173 => ("GA103", NvidiaArch::Ampere, true),
        0x174 => ("GA104", NvidiaArch::Ampere, true),
        0x176 => ("GA106", NvidiaArch::Ampere, true),
        0x177 => ("GA107", NvidiaArch::Ampere, true),
        0x192 => ("AD102", NvidiaArch::Ada, true),
        0x193 => ("AD103", NvidiaArch::Ada, true),
        0x194 => ("AD104", NvidiaArch::Ada, true),
        0x196 => ("AD106", NvidiaArch::Ada, true),
        0x197 => ("AD107", NvidiaArch::Ada, true),
        0x1B2 => ("GB202", NvidiaArch::Blackwell, true),
        0x1B3 => ("GB203", NvidiaArch::Blackwell, true),
        0x1B5 => ("GB205", NvidiaArch::Blackwell, true),
        0x1B6 => ("GB206", NvidiaArch::Blackwell, true),
        0x1B7 => ("GB207", NvidiaArch::Blackwell, true),
        _ => ("unknown", NvidiaArch::Unknown, false),
    };
    Some(NvidiaChip {
        arch_id,
        name,
        arch,
        rtd3_capable,
    })
}

/// Static PCI descriptor of a GPU candidate, passed from enumeration to policy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GpuDescriptor {
    pub vendor_id: u16,
    pub device_id: u16,
    pub base_class: u8,
    pub sub_class: u8,
    pub topology: GpuTopology,
    pub holds_boot_framebuffer: bool,
}

impl GpuDescriptor {
    pub const fn vendor(&self) -> GpuVendor {
        GpuVendor::from_pci_id(self.vendor_id)
    }

    pub const fn is_display(&self) -> bool {
        self.base_class == CLASS_DISPLAY
    }

    pub const fn role(&self) -> GpuRole {
        if !self.is_display() {
            return GpuRole::NonDisplay;
        }
        if self.holds_boot_framebuffer {
            return GpuRole::BootFramebuffer;
        }
        match self.topology {
            GpuTopology::Integrated => GpuRole::PrimaryIntegrated,
            GpuTopology::Discrete { .. } => GpuRole::DiscreteOffload,
        }
    }
}

/// Reason a discrete GPU is kept powered at boot instead of parked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BootKeepReason {
    NotDisplay,
    Integrated,
    SafeStart,
    BootFramebuffer,
    DriverAssigned,
}

/// Boot-time power disposition for a discovered GPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BootPowerDisposition {
    /// Leave the device powered in D0.
    KeepOn(BootKeepReason),
    /// Save headers and park functions in D3hot; ACPI service finishes D3cold.
    ParkD3Hot,
}

/// Evaluates whether a discovered GPU should stay powered at boot or be parked.
///
/// Mirrors the ring-0 `hal/dgpu.rs::init` rules in pure, testable ring-3 policy.
pub const fn boot_power_disposition(
    desc: GpuDescriptor,
    safe_start: bool,
    nvidia_driver_booted: bool,
) -> BootPowerDisposition {
    if !desc.is_display() {
        return BootPowerDisposition::KeepOn(BootKeepReason::NotDisplay);
    }
    if matches!(desc.topology, GpuTopology::Integrated) {
        return BootPowerDisposition::KeepOn(BootKeepReason::Integrated);
    }
    if safe_start {
        return BootPowerDisposition::KeepOn(BootKeepReason::SafeStart);
    }
    if desc.holds_boot_framebuffer {
        return BootPowerDisposition::KeepOn(BootKeepReason::BootFramebuffer);
    }
    if nvidia_driver_booted && desc.vendor_id == VENDOR_NVIDIA {
        return BootPowerDisposition::KeepOn(BootKeepReason::DriverAssigned);
    }
    BootPowerDisposition::ParkD3Hot
}

/// Deterministic primary display GPU selection (replaces ring-0 `gpu_lease.rs`
/// vendor priority logic).
///
/// Priority:
/// 1. Boot framebuffer owner (if any)
/// 2. Integrated Intel iGPU
/// 3. Integrated AMD iGPU
/// 4. Discrete AMD GPU
/// 5. VirtIO GPU
/// 6. First remaining display controller
pub fn select_primary_gpu(candidates: &[GpuDescriptor]) -> Option<usize> {
    let mut best: Option<(u8, usize)> = None;
    for (idx, d) in candidates.iter().enumerate() {
        if !d.is_display() {
            continue;
        }
        let rank: u8 = if d.holds_boot_framebuffer {
            0
        } else {
            match (d.topology, d.vendor()) {
                (GpuTopology::Integrated, GpuVendor::Intel) => 1,
                (GpuTopology::Integrated, GpuVendor::Amd) => 2,
                (_, GpuVendor::Intel) => 3,
                (_, GpuVendor::Amd) => 4,
                (_, GpuVendor::Virtio) => 5,
                _ => 6,
            }
        };
        if best.map_or(true, |(best_rank, _)| rank < best_rank) {
            best = Some((rank, idx));
        }
    }
    best.map(|(_, idx)| idx)
}

// ── Optimus demand & power profile arbitration ──────────────────────────────

/// User-selected discrete GPU operating mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PowerMode {
    /// Optimus RTD3: wake on demand, park after idle hysteresis.
    Auto,
    /// Pinned powered (`--gpu=rtx` / `gpu nvidia on`).
    ForceOn,
    /// Integrated graphics only: never wake, park immediately.
    ForceOff,
}

/// System power profile controlling RTD3 idle and dwell hysteresis.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PowerProfile {
    Performance,
    Balanced,
    BatterySaver,
}

impl PowerProfile {
    pub const fn idle_timeout_ms(self) -> u64 {
        match self {
            Self::Performance => IDLE_PERFORMANCE_MS,
            Self::Balanced => IDLE_BALANCED_MS,
            Self::BatterySaver => IDLE_SAVER_MS,
        }
    }

    pub const fn min_dwell_ms(self) -> u64 {
        match self {
            Self::Performance => MIN_DWELL_PERFORMANCE_MS,
            Self::Balanced => MIN_DWELL_BALANCED_MS,
            Self::BatterySaver => MIN_DWELL_SAVER_MS,
        }
    }
}

/// Sources of demand that can wake the discrete GPU in `PowerMode::Auto`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DemandKind {
    /// External HDMI or DisplayPort monitor connected to dGPU outputs.
    HdmiDisplay = 0,
    /// Active Vulkan, 3D, or AI/compute client contexts.
    VulkanCompute = 1,
    /// Explicit `--gpu=rtx` / Sexport game launch request.
    ExplicitLaunch = 2,
    /// Open HDMI/DP audio stream on the dGPU's HDA function.
    HdmiAudio = 3,
    /// Virtual machine (Crossdress) requesting exclusive PCI passthrough.
    GuestPassthrough = 4,
}

/// Number of distinct demand channels.
pub const DEMAND_KINDS: usize = 5;

/// Absolute demand counters across all Optimus wake sources.
///
/// Reporters send absolute counts (not deltas), making IPC updates idempotent.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DemandVector {
    pub counts: [u8; DEMAND_KINDS],
    /// Optional VM domain ID when `GuestPassthrough` count > 0.
    pub guest_domain_id: u32,
}

impl Default for DemandVector {
    fn default() -> Self {
        Self::new()
    }
}

impl DemandVector {
    pub const fn new() -> Self {
        Self {
            counts: [0; DEMAND_KINDS],
            guest_domain_id: 0,
        }
    }

    pub const fn get(&self, kind: DemandKind) -> u8 {
        self.counts[kind as usize]
    }

    pub fn set(&mut self, kind: DemandKind, count: u8) {
        self.counts[kind as usize] = count;
        if matches!(kind, DemandKind::GuestPassthrough) && count == 0 {
            self.guest_domain_id = 0;
        }
    }

    pub const fn any_active(&self) -> bool {
        self.counts[0] != 0
            || self.counts[1] != 0
            || self.counts[2] != 0
            || self.counts[3] != 0
            || self.counts[4] != 0
    }

    /// True if any host-side graphics/compute/display demand is active.
    pub const fn host_active(&self) -> bool {
        self.counts[DemandKind::HdmiDisplay as usize] != 0
            || self.counts[DemandKind::VulkanCompute as usize] != 0
            || self.counts[DemandKind::ExplicitLaunch as usize] != 0
            || self.counts[DemandKind::HdmiAudio as usize] != 0
    }

    /// True if a guest VM is requesting exclusive passthrough.
    pub const fn guest_active(&self) -> bool {
        self.counts[DemandKind::GuestPassthrough as usize] != 0
    }
}

// ── Power-cycle safety checks before D3cold ─────────────────────────────────

/// Hardware & driver preconditions verified before entering D3cold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct D3ColdSafetyInput {
    /// NVIDIA FBHUB memory controller has been flushed and VRAM quiesced.
    pub fbhub_flushed: bool,
    /// IOMMU requester is detached and no DMA transactions are in flight.
    pub dma_idle: bool,
    /// PCI Command Bus Master Enable (BME) bit is cleared.
    pub bus_master_disabled: bool,
    /// Device interrupts (MSI/MSI-X/INTx) are masked and quiesced.
    pub irq_parked: bool,
    /// True if any ring-3 driver or VM still holds an active lease.
    pub lease_held: bool,
    /// True if this GPU currently owns the firmware boot framebuffer.
    pub holds_boot_framebuffer: bool,
    /// True if the GPU is the sole device behind its upstream PCIe root port.
    pub port_alone: bool,
}

/// Specific safety invariant blocking a D3cold transition.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum D3ColdBlocker {
    BootFramebufferProtected,
    LeaseStillHeld,
    FbhubNotFlushed,
    DmaActive,
    BusMasterEnabled,
    IrqActive,
}

/// Outcome of evaluating D3cold safety preconditions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum D3ColdSafetyVerdict {
    /// All invariants satisfied; safe to cut rail power (and optionally root port).
    AllowD3Cold { park_root_port: bool },
    /// Precondition violated; power rail MUST NOT be cut.
    Deny(D3ColdBlocker),
}

/// Validates all hardware safety preconditions required before cutting GPU power (D3cold).
///
/// Order of checks prioritizes non-negotiable ownership/safety invariants first:
/// boot framebuffer -> active lease -> FBHUB flush -> DMA idle -> BME off -> IRQ parked.
pub const fn check_d3cold_safety(input: D3ColdSafetyInput) -> D3ColdSafetyVerdict {
    if input.holds_boot_framebuffer {
        return D3ColdSafetyVerdict::Deny(D3ColdBlocker::BootFramebufferProtected);
    }
    if input.lease_held {
        return D3ColdSafetyVerdict::Deny(D3ColdBlocker::LeaseStillHeld);
    }
    if !input.fbhub_flushed {
        return D3ColdSafetyVerdict::Deny(D3ColdBlocker::FbhubNotFlushed);
    }
    if !input.dma_idle {
        return D3ColdSafetyVerdict::Deny(D3ColdBlocker::DmaActive);
    }
    if !input.bus_master_disabled {
        return D3ColdSafetyVerdict::Deny(D3ColdBlocker::BusMasterEnabled);
    }
    if !input.irq_parked {
        return D3ColdSafetyVerdict::Deny(D3ColdBlocker::IrqActive);
    }
    D3ColdSafetyVerdict::AllowD3Cold {
        park_root_port: input.port_alone,
    }
}

// ── Thermal & fault fallback to Intel iGPU ──────────────────────────────────

/// Reason workloads are routed to the integrated Intel iGPU instead of the dGPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FallbackReason {
    ForcedOff,
    ThermalCritical,
    WakeFaultLimit,
    LinkLost,
    ClaimTimeout,
}

/// Where a graphics/compute workload should be scheduled.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RenderTarget {
    /// Route to the discrete GPU (owner active or waking).
    DiscreteGpu,
    /// Route to the integrated Intel iGPU with an explicit reason.
    IntelIgpu(FallbackReason),
}

/// Thermal health status of the discrete GPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThermalStatus {
    Normal,
    Throttled,
    CriticalTrip,
}

// ── Exclusive ownership & RTD3 state machine ────────────────────────────────

/// Exclusive holder of the discrete GPU's hardware lease.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Owner {
    /// No holder.
    None,
    /// Native ring-3 NVIDIA driver (`servers/sexgpu-nv`).
    NvidiaDriver,
    /// Virtual machine domain (`apps/crossdress`) via PCI passthrough.
    GuestVm(u32),
}

/// Discrete GPU power and ownership lifecycle state.
///
/// Every owner transition crosses `D3Cold` so neither the host driver nor a guest VM
/// ever inherits dirty VRAM, GSP state, or DMA mappings from a prior owner.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PowerState {
    /// Rail off (D3cold).
    D3Cold,
    /// PCI PM D3hot (firmware has no ACPI `_OFF` resource).
    D3Hot,
    /// ACPI `_ON` + PCI header restore in progress.
    Waking { since_ms: u64, target_owner: Owner },
    /// Powered in D0; waiting for `target_owner` to claim its lease.
    D0Idle {
        since_ms: u64,
        target_owner: Owner,
        claim_requested: bool,
    },
    /// Owned exclusively by `owner` at reset `generation`.
    Active {
        owner: Owner,
        generation: u32,
        active_since_ms: u64,
    },
    /// Holder asked to release its lease (before parking or switching owners).
    Releasing {
        owner: Owner,
        generation: u32,
        since_ms: u64,
        revoked: bool,
        next_owner: Option<Owner>,
    },
    /// Lease released; verifying FBHUB flush and safety invariants before D3cold.
    Quiescing {
        generation: u32,
        fbhub_flush_requested: bool,
        next_owner: Option<Owner>,
    },
    /// Parked in D3cold/D3hot due to fault or thermal trip; workloads route to iGPU.
    FaultFallback {
        reason: FallbackReason,
        since_ms: u64,
    },
}

/// Concrete ring-3 action emitted by [`DgpuPolicy::next_action`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PolicyAction {
    /// Execute ACPI `_ON` and kernel `DGPU_RESTORE`. Report via `on_wake_result`.
    WakeRail,
    /// Notify target owner to claim its lease at `generation`. Report via `on_owner_claimed`.
    ClaimOwner { owner: Owner, generation: u32 },
    /// Ask current owner to stop work, flush, and release its lease. Report via `on_owner_released`.
    RequestRelease { owner: Owner, generation: u32 },
    /// Holder timed out: ask kernel to force-revoke lease (BME=0, IOMMU detach).
    RevokeLease { owner: Owner, generation: u32 },
    /// Ask driver/firmware to flush NVIDIA FBHUB before cutting rail power.
    FlushFbhub,
    /// Cut rail power (D3hot -> ACPI `_PS3` + `_OFF`). Report via `on_parked`.
    ParkD3Cold { park_root_port: bool },
    /// Fall back to D3hot when firmware lacks ACPI `_OFF` or safety blocks D3cold.
    ParkD3Hot,
    /// Notify compositor/launcher that workloads must fall back to Intel iGPU.
    RouteToIgpu(FallbackReason),
}

/// Ring-3 discrete GPU power & ownership arbitration engine.
#[derive(Clone, Debug)]
pub struct DgpuPolicy {
    pub mode: PowerMode,
    pub profile: PowerProfile,
    pub demand: DemandVector,
    pub state: PowerState,
    pub thermal: ThermalStatus,
    pub last_temp_c: i32,
    pub generation: u32,
    pub consecutive_wake_faults: u8,
    pub acpi_d3cold_supported: bool,
    pub safety: D3ColdSafetyInput,
    last_wanted_ms: u64,
    fallback_notified: bool,
}

impl DgpuPolicy {
    /// Creates a new policy for a discrete GPU parked in D3cold at boot.
    pub const fn new(port_alone: bool, acpi_d3cold_supported: bool) -> Self {
        Self {
            mode: PowerMode::Auto,
            profile: PowerProfile::Balanced,
            demand: DemandVector::new(),
            state: if acpi_d3cold_supported {
                PowerState::D3Cold
            } else {
                PowerState::D3Hot
            },
            thermal: ThermalStatus::Normal,
            last_temp_c: 40,
            generation: 1,
            consecutive_wake_faults: 0,
            acpi_d3cold_supported,
            safety: D3ColdSafetyInput {
                fbhub_flushed: true,
                dma_idle: true,
                bus_master_disabled: true,
                irq_parked: true,
                lease_held: false,
                holds_boot_framebuffer: false,
                port_alone,
            },
            last_wanted_ms: 0,
            fallback_notified: false,
        }
    }

    /// Sets the user power mode (`Auto`, `ForceOn` / `--gpu=rtx`, or `ForceOff`).
    pub fn set_mode(&mut self, mode: PowerMode, now_ms: u64) {
        if self.mode == PowerMode::ForceOn && mode != PowerMode::ForceOn {
            self.last_wanted_ms = now_ms;
        }
        self.mode = mode;
        if mode != PowerMode::ForceOff {
            self.fallback_notified = false;
        }
    }

    /// Sets the system power profile (`Performance`, `Balanced`, `BatterySaver`).
    pub fn set_profile(&mut self, profile: PowerProfile) {
        self.profile = profile;
    }

    /// Reports an absolute demand count for a wake source.
    pub fn report_demand(&mut self, kind: DemandKind, count: u8, now_ms: u64) {
        let was_active = self.demand.any_active();
        self.demand.set(kind, count);
        let is_active = self.demand.any_active();
        if is_active || (was_active && !is_active) {
            self.last_wanted_ms = now_ms;
        }
    }

    /// Reports a Guest VM passthrough demand with its domain ID.
    pub fn report_guest_demand(&mut self, domain_id: u32, active: bool, now_ms: u64) {
        if active {
            self.demand.guest_domain_id = domain_id;
            self.report_demand(DemandKind::GuestPassthrough, 1, now_ms);
        } else {
            self.report_demand(DemandKind::GuestPassthrough, 0, now_ms);
        }
    }

    /// Updates hardware safety observations (e.g. from `sexgpu-nv` and kernel `FW_DGPU`).
    pub fn update_safety(&mut self, safety: D3ColdSafetyInput) {
        self.safety = safety;
    }

    /// Marks FBHUB flush completed by `sexgpu-nv`.
    pub fn mark_fbhub_flushed(&mut self, flushed: bool) {
        self.safety.fbhub_flushed = flushed;
    }

    /// Reports GPU die temperature in integer degrees Celsius.
    ///
    /// Applies thermal hysteresis:
    /// - `>= THERMAL_CRITICAL_C` (95 C): trips `CriticalTrip` (forces iGPU fallback).
    /// - `>= THERMAL_THROTTLE_C` (90 C): sets `Throttled` (unless already in `CriticalTrip`).
    /// - `<= THERMAL_RECOVERY_C` (80 C): clears `CriticalTrip` / `Throttled` back to `Normal`.
    pub fn report_temperature(&mut self, temp_c: i32, now_ms: u64) {
        self.last_temp_c = temp_c;
        if temp_c >= THERMAL_CRITICAL_C {
            if self.thermal != ThermalStatus::CriticalTrip {
                self.thermal = ThermalStatus::CriticalTrip;
                self.fallback_notified = false;
                if matches!(self.state, PowerState::D3Cold | PowerState::D3Hot) {
                    self.state = PowerState::FaultFallback {
                        reason: FallbackReason::ThermalCritical,
                        since_ms: now_ms,
                    };
                }
            }
        } else if temp_c <= THERMAL_RECOVERY_C {
            self.thermal = ThermalStatus::Normal;
            if matches!(
                self.state,
                PowerState::FaultFallback {
                    reason: FallbackReason::ThermalCritical,
                    ..
                }
            ) {
                self.state = self.parked_state();
                self.fallback_notified = false;
            }
        } else if temp_c >= THERMAL_THROTTLE_C && self.thermal == ThermalStatus::Normal {
            self.thermal = ThermalStatus::Throttled;
        }
    }

    /// Reports an unexpected PCIe link loss or device no-answer while active.
    pub fn report_link_lost(&mut self, now_ms: u64) {
        self.fallback_notified = false;
        self.safety.lease_held = false;
        self.safety.dma_idle = true;
        self.safety.bus_master_disabled = true;
        self.safety.irq_parked = true;
        self.state = PowerState::FaultFallback {
            reason: FallbackReason::LinkLost,
            since_ms: now_ms,
        };
    }

    /// Manually clears a non-thermal fault fallback (e.g. after user resets GPU).
    pub fn clear_fault(&mut self) {
        if let PowerState::FaultFallback { reason, .. } = self.state {
            if reason != FallbackReason::ThermalCritical {
                self.consecutive_wake_faults = 0;
                self.fallback_notified = false;
                self.state = self.parked_state();
            }
        }
    }

    /// Determines which exclusive owner should hold the GPU given current demand.
    ///
    /// Guest VM passthrough takes precedence over host `sexgpu-nv` when explicitly
    /// requested and no boot framebuffer blocks handover.
    pub const fn desired_owner(&self) -> Owner {
        if matches!(self.thermal, ThermalStatus::CriticalTrip) {
            return Owner::None;
        }
        match self.mode {
            PowerMode::ForceOff => Owner::None,
            PowerMode::ForceOn => {
                if self.demand.guest_active() {
                    Owner::GuestVm(self.demand.guest_domain_id)
                } else {
                    Owner::NvidiaDriver
                }
            }
            PowerMode::Auto => {
                if self.demand.guest_active() {
                    Owner::GuestVm(self.demand.guest_domain_id)
                } else if self.demand.host_active() {
                    Owner::NvidiaDriver
                } else {
                    Owner::None
                }
            }
        }
    }

    /// Returns whether the dGPU is currently wanted powered.
    pub const fn is_wanted(&self) -> bool {
        !matches!(self.desired_owner(), Owner::None)
    }

    /// Arbitrates where a new graphics/compute workload should render right now.
    pub const fn render_target(&self) -> RenderTarget {
        if matches!(self.mode, PowerMode::ForceOff) {
            return RenderTarget::IntelIgpu(FallbackReason::ForcedOff);
        }
        if matches!(self.thermal, ThermalStatus::CriticalTrip) {
            return RenderTarget::IntelIgpu(FallbackReason::ThermalCritical);
        }
        if let PowerState::FaultFallback { reason, .. } = self.state {
            return RenderTarget::IntelIgpu(reason);
        }
        if self.is_wanted() || matches!(self.state, PowerState::Active { .. }) {
            RenderTarget::DiscreteGpu
        } else {
            RenderTarget::IntelIgpu(FallbackReason::ForcedOff)
        }
    }

    const fn parked_state(&self) -> PowerState {
        if self.acpi_d3cold_supported {
            PowerState::D3Cold
        } else {
            PowerState::D3Hot
        }
    }

    /// True if idle hysteresis (both idle timeout and minimum active dwell) has elapsed.
    fn idle_hysteresis_elapsed(&self, now_ms: u64, active_since_ms: u64) -> bool {
        if self.thermal == ThermalStatus::CriticalTrip || self.mode == PowerMode::ForceOff {
            return true;
        }
        if self.is_wanted() {
            return false;
        }
        let idle_elapsed = now_ms.saturating_sub(self.last_wanted_ms) >= self.profile.idle_timeout_ms();
        let dwell_elapsed = now_ms.saturating_sub(active_since_ms) >= self.profile.min_dwell_ms();
        idle_elapsed && dwell_elapsed
    }

    /// Advances the state machine and returns the next ring-3 action to execute, if any.
    pub fn next_action(&mut self, now_ms: u64) -> Option<PolicyAction> {
        let desired = self.desired_owner();
        if !matches!(desired, Owner::None) {
            self.last_wanted_ms = now_ms;
        }

        match self.state {
            PowerState::D3Cold | PowerState::D3Hot => {
                if self.mode == PowerMode::ForceOff {
                    return None;
                }
                if !matches!(desired, Owner::None) {
                    self.state = PowerState::Waking {
                        since_ms: now_ms,
                        target_owner: desired,
                    };
                    Some(PolicyAction::WakeRail)
                } else {
                    None
                }
            }

            PowerState::Waking { .. } => None,

            PowerState::D0Idle {
                since_ms,
                target_owner,
                claim_requested: false,
            } => {
                if self.thermal == ThermalStatus::CriticalTrip || self.mode == PowerMode::ForceOff {
                    self.state = PowerState::Quiescing {
                        generation: self.generation,
                        fbhub_flush_requested: false,
                        next_owner: None,
                    };
                    return self.next_action(now_ms);
                }
                self.state = PowerState::D0Idle {
                    since_ms,
                    target_owner,
                    claim_requested: true,
                };
                Some(PolicyAction::ClaimOwner {
                    owner: target_owner,
                    generation: self.generation,
                })
            }

            PowerState::D0Idle {
                since_ms,
                claim_requested: true,
                ..
            } => {
                if self.idle_hysteresis_elapsed(now_ms, since_ms) {
                    self.state = PowerState::Quiescing {
                        generation: self.generation,
                        fbhub_flush_requested: false,
                        next_owner: None,
                    };
                    return self.next_action(now_ms);
                }
                if self.mode == PowerMode::Auto
                    && !matches!(desired, Owner::None)
                    && now_ms.saturating_sub(since_ms) >= CLAIM_TIMEOUT_MS
                {
                    self.fallback_notified = false;
                    self.state = PowerState::FaultFallback {
                        reason: FallbackReason::ClaimTimeout,
                        since_ms: now_ms,
                    };
                    return Some(PolicyAction::RouteToIgpu(FallbackReason::ClaimTimeout));
                }
                None
            }

            PowerState::Active {
                owner,
                generation,
                active_since_ms,
            } => {
                // Emergency thermal trip forces immediate release.
                if self.thermal == ThermalStatus::CriticalTrip {
                    self.state = PowerState::Releasing {
                        owner,
                        generation,
                        since_ms: now_ms,
                        revoked: false,
                        next_owner: None,
                    };
                    return Some(PolicyAction::RequestRelease { owner, generation });
                }

                // Exclusive ownership handover: switching owners MUST cross D3cold.
                if !matches!(desired, Owner::None) && desired != owner {
                    self.state = PowerState::Releasing {
                        owner,
                        generation,
                        since_ms: now_ms,
                        revoked: false,
                        next_owner: Some(desired),
                    };
                    return Some(PolicyAction::RequestRelease { owner, generation });
                }

                // Normal RTD3 idle park after hysteresis.
                if self.idle_hysteresis_elapsed(now_ms, active_since_ms) {
                    self.state = PowerState::Releasing {
                        owner,
                        generation,
                        since_ms: now_ms,
                        revoked: false,
                        next_owner: None,
                    };
                    return Some(PolicyAction::RequestRelease { owner, generation });
                }

                None
            }

            PowerState::Releasing {
                owner,
                generation,
                since_ms,
                revoked: false,
                next_owner,
            } => {
                if now_ms.saturating_sub(since_ms) >= RELEASE_TIMEOUT_MS {
                    self.state = PowerState::Releasing {
                        owner,
                        generation,
                        since_ms,
                        revoked: true,
                        next_owner,
                    };
                    return Some(PolicyAction::RevokeLease { owner, generation });
                }
                None
            }

            PowerState::Releasing { revoked: true, .. } => None,

            PowerState::Quiescing {
                generation,
                fbhub_flush_requested,
                next_owner,
            } => {
                match check_d3cold_safety(self.safety) {
                    D3ColdSafetyVerdict::AllowD3Cold { park_root_port } => {
                        if self.acpi_d3cold_supported {
                            Some(PolicyAction::ParkD3Cold { park_root_port })
                        } else {
                            Some(PolicyAction::ParkD3Hot)
                        }
                    }
                    D3ColdSafetyVerdict::Deny(D3ColdBlocker::FbhubNotFlushed) => {
                        if !fbhub_flush_requested {
                            self.state = PowerState::Quiescing {
                                generation,
                                fbhub_flush_requested: true,
                                next_owner,
                            };
                            Some(PolicyAction::FlushFbhub)
                        } else {
                            None
                        }
                    }
                    D3ColdSafetyVerdict::Deny(_) => None,
                }
            }

            PowerState::FaultFallback { reason, since_ms } => {
                if !self.fallback_notified {
                    self.fallback_notified = true;
                    return Some(PolicyAction::RouteToIgpu(reason));
                }
                // Thermal critical never auto-retries until temperature drops <= RECOVERY_C.
                if reason == FallbackReason::ThermalCritical {
                    return None;
                }
                // Transient wake/claim/link faults may retry after backoff if demand persists.
                if !matches!(desired, Owner::None)
                    && now_ms.saturating_sub(since_ms) >= FAULT_RETRY_BACKOFF_MS
                {
                    self.consecutive_wake_faults = 0;
                    self.fallback_notified = false;
                    self.state = PowerState::Waking {
                        since_ms: now_ms,
                        target_owner: desired,
                    };
                    return Some(PolicyAction::WakeRail);
                }
                None
            }
        }
    }

    /// Reports the outcome of [`PolicyAction::WakeRail`].
    pub fn on_wake_result(&mut self, ok: bool, now_ms: u64) {
        let target_owner = match self.state {
            PowerState::Waking { target_owner, .. } => target_owner,
            _ => return,
        };
        if ok {
            self.consecutive_wake_faults = 0;
            self.safety.fbhub_flushed = false;
            self.state = PowerState::D0Idle {
                since_ms: now_ms,
                target_owner,
                claim_requested: false,
            };
        } else {
            self.consecutive_wake_faults = self.consecutive_wake_faults.saturating_add(1);
            if self.consecutive_wake_faults >= MAX_CONSECUTIVE_WAKE_FAULTS {
                self.fallback_notified = false;
                self.state = PowerState::FaultFallback {
                    reason: FallbackReason::WakeFaultLimit,
                    since_ms: now_ms,
                };
            } else {
                self.state = self.parked_state();
            }
        }
    }

    /// Reports that the target owner successfully claimed its lease.
    pub fn on_owner_claimed(&mut self, owner: Owner, now_ms: u64) -> bool {
        match self.state {
            PowerState::D0Idle { target_owner, .. } if target_owner == owner => {
                self.safety.lease_held = true;
                self.safety.fbhub_flushed = false;
                self.safety.dma_idle = false;
                self.safety.bus_master_disabled = false;
                self.safety.irq_parked = false;
                self.state = PowerState::Active {
                    owner,
                    generation: self.generation,
                    active_since_ms: now_ms,
                };
                true
            }
            _ => false,
        }
    }

    /// Reports that the current owner released (or had revoked) its lease.
    ///
    /// Transitions to `Quiescing`, where `check_d3cold_safety` enforces FBHUB flush
    /// and DMA/BME/IRQ quiesce before entering D3cold.
    pub fn on_owner_released(&mut self, now_ms: u64) {
        let (generation, next_owner) = match self.state {
            PowerState::Releasing {
                generation,
                next_owner,
                ..
            } => (generation, next_owner),
            PowerState::Active { generation, .. } => (generation, None),
            _ => return,
        };
        self.safety.lease_held = false;
        self.safety.dma_idle = true;
        self.safety.bus_master_disabled = true;
        self.safety.irq_parked = true;
        self.last_wanted_ms = now_ms;
        self.state = PowerState::Quiescing {
            generation,
            fbhub_flush_requested: false,
            next_owner,
        };
    }

    /// Reports that [`PolicyAction::ParkD3Cold`] or [`PolicyAction::ParkD3Hot`] completed.
    ///
    /// Increments the reset generation so the next owner observes a fresh D3cold boundary.
    pub fn on_parked(&mut self, cold: bool, now_ms: u64) {
        let next_owner = match self.state {
            PowerState::Quiescing { next_owner, .. } => next_owner,
            _ => None,
        };
        self.generation = self.generation.wrapping_add(1).max(1);
        if self.thermal == ThermalStatus::CriticalTrip {
            self.fallback_notified = false;
            self.state = PowerState::FaultFallback {
                reason: FallbackReason::ThermalCritical,
                since_ms: now_ms,
            };
            return;
        }
        self.state = if cold {
            PowerState::D3Cold
        } else {
            PowerState::D3Hot
        };
        // If an ownership handover was pending, immediately re-wake on next_action().
        if let Some(target) = next_owner {
            if self.desired_owner() == target {
                self.last_wanted_ms = now_ms;
            }
        }
    }
}

// ── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: drives a clean wake + claim sequence from parked state.
    fn wake_and_claim(p: &mut DgpuPolicy, now_ms: u64, expected_owner: Owner) {
        assert_eq!(p.next_action(now_ms), Some(PolicyAction::WakeRail));
        p.on_wake_result(true, now_ms + 50);
        let gen = p.generation;
        assert_eq!(
            p.next_action(now_ms + 50),
            Some(PolicyAction::ClaimOwner {
                owner: expected_owner,
                generation: gen
            })
        );
        assert!(p.on_owner_claimed(expected_owner, now_ms + 200));
        assert_eq!(
            p.state,
            PowerState::Active {
                owner: expected_owner,
                generation: gen,
                active_since_ms: now_ms + 200
            }
        );
    }

    #[test]
    fn test_01_stays_parked_with_no_demand() {
        let mut p = DgpuPolicy::new(true, true);
        assert_eq!(p.state, PowerState::D3Cold);
        assert_eq!(p.next_action(0), None);
        assert_eq!(p.next_action(60_000), None);
        assert_eq!(p.state, PowerState::D3Cold);
    }

    #[test]
    fn test_02_optimus_wake_on_hdmi_plugin() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::HdmiDisplay, 1, 1_000);
        assert_eq!(p.render_target(), RenderTarget::DiscreteGpu);
        wake_and_claim(&mut p, 1_000, Owner::NvidiaDriver);
        assert_eq!(p.next_action(50_000), None);
    }

    #[test]
    fn test_03_optimus_wake_on_vulkan_ai_workload() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::VulkanCompute, 2, 500);
        wake_and_claim(&mut p, 500, Owner::NvidiaDriver);
        // Dropping from 2 -> 1 client keeps GPU active.
        p.report_demand(DemandKind::VulkanCompute, 1, 5_000);
        assert_eq!(p.next_action(30_000), None);
        assert!(matches!(p.state, PowerState::Active { .. }));
    }

    #[test]
    fn test_04_explicit_gpu_rtx_force_on_and_launch() {
        let mut p = DgpuPolicy::new(true, true);
        // Explicit `--gpu=rtx` via ForceOn wakes even with zero demand counters.
        p.set_mode(PowerMode::ForceOn, 100);
        wake_and_claim(&mut p, 100, Owner::NvidiaDriver);
        // Stays on indefinitely while ForceOn.
        assert_eq!(p.next_action(1_000_000), None);
        // Switching back to Auto starts the idle window from now.
        p.set_mode(PowerMode::Auto, 1_000_000);
        assert_eq!(p.next_action(1_000_000 + IDLE_BALANCED_MS - 1), None);
        assert_eq!(
            p.next_action(1_000_000 + IDLE_BALANCED_MS),
            Some(PolicyAction::RequestRelease {
                owner: Owner::NvidiaDriver,
                generation: 1
            })
        );
    }

    #[test]
    fn test_05_rtd3_idle_hysteresis_balanced_vs_battery_saver() {
        // Balanced profile: 10 s idle timeout.
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::ExplicitLaunch, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver);
        p.report_demand(DemandKind::ExplicitLaunch, 0, 10_000);
        assert_eq!(p.next_action(10_000 + IDLE_BALANCED_MS - 1), None);
        assert!(matches!(
            p.next_action(10_000 + IDLE_BALANCED_MS),
            Some(PolicyAction::RequestRelease { .. })
        ));

        // Battery Saver profile: 3 s idle timeout.
        let mut saver = DgpuPolicy::new(true, true);
        saver.set_profile(PowerProfile::BatterySaver);
        saver.report_demand(DemandKind::ExplicitLaunch, 1, 0);
        wake_and_claim(&mut saver, 0, Owner::NvidiaDriver);
        saver.report_demand(DemandKind::ExplicitLaunch, 0, 10_000);
        assert_eq!(saver.next_action(10_000 + IDLE_SAVER_MS - 1), None);
        assert!(matches!(
            saver.next_action(10_000 + IDLE_SAVER_MS),
            Some(PolicyAction::RequestRelease { .. })
        ));
    }

    #[test]
    fn test_06_rtd3_min_dwell_prevents_thrashing() {
        let mut p = DgpuPolicy::new(true, true);
        p.set_profile(PowerProfile::BatterySaver); // idle=3000ms, min_dwell=1500ms
        p.report_demand(DemandKind::VulkanCompute, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver); // active_since_ms = 200
        // Demand drops immediately at t=250.
        p.report_demand(DemandKind::VulkanCompute, 0, 250);
        // Even if idle were shorter, min_dwell requires t >= 200 + 1500 = 1700.
        assert_eq!(p.next_action(1_699), None);
        // Full idle window completes at 250 + 3000 = 3250.
        assert_eq!(p.next_action(3_249), None);
        assert!(matches!(
            p.next_action(3_250),
            Some(PolicyAction::RequestRelease { .. })
        ));
    }

    #[test]
    fn test_07_demand_returning_inside_idle_window_cancels_park() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::VulkanCompute, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver);
        p.report_demand(DemandKind::VulkanCompute, 0, 5_000);
        assert_eq!(p.next_action(14_000), None);
        // New workload arrives 1 s before park timeout.
        p.report_demand(DemandKind::HdmiAudio, 1, 14_500);
        assert_eq!(p.next_action(25_000), None);
        assert!(matches!(p.state, PowerState::Active { .. }));
    }

    #[test]
    fn test_08_fbhub_flush_required_before_d3cold() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::VulkanCompute, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver);
        p.report_demand(DemandKind::VulkanCompute, 0, 5_000);

        assert_eq!(
            p.next_action(5_000 + IDLE_BALANCED_MS),
            Some(PolicyAction::RequestRelease {
                owner: Owner::NvidiaDriver,
                generation: 1
            })
        );
        // Owner releases lease, but FBHUB is NOT flushed yet.
        p.on_owner_released(15_100);
        assert_eq!(p.next_action(15_100), Some(PolicyAction::FlushFbhub));
        // Repeated polls while flush is in progress must NOT cut power.
        assert_eq!(p.next_action(15_200), None);
        // Once FBHUB flush completes, D3cold is permitted.
        p.mark_fbhub_flushed(true);
        assert_eq!(
            p.next_action(15_250),
            Some(PolicyAction::ParkD3Cold {
                park_root_port: true
            })
        );
        p.on_parked(true, 15_300);
        assert_eq!(p.state, PowerState::D3Cold);
        assert_eq!(p.generation, 2);
    }

    #[test]
    fn test_09_d3cold_safety_verdicts_all_blockers() {
        let safe = D3ColdSafetyInput {
            fbhub_flushed: true,
            dma_idle: true,
            bus_master_disabled: true,
            irq_parked: true,
            lease_held: false,
            holds_boot_framebuffer: false,
            port_alone: true,
        };
        assert_eq!(
            check_d3cold_safety(safe),
            D3ColdSafetyVerdict::AllowD3Cold {
                park_root_port: true
            }
        );

        let mut shared_port = safe;
        shared_port.port_alone = false;
        assert_eq!(
            check_d3cold_safety(shared_port),
            D3ColdSafetyVerdict::AllowD3Cold {
                park_root_port: false
            }
        );

        let mut fb = safe;
        fb.holds_boot_framebuffer = true;
        assert_eq!(
            check_d3cold_safety(fb),
            D3ColdSafetyVerdict::Deny(D3ColdBlocker::BootFramebufferProtected)
        );

        let mut held = safe;
        held.lease_held = true;
        assert_eq!(
            check_d3cold_safety(held),
            D3ColdSafetyVerdict::Deny(D3ColdBlocker::LeaseStillHeld)
        );

        let mut no_flush = safe;
        no_flush.fbhub_flushed = false;
        assert_eq!(
            check_d3cold_safety(no_flush),
            D3ColdSafetyVerdict::Deny(D3ColdBlocker::FbhubNotFlushed)
        );

        let mut dma = safe;
        dma.dma_idle = false;
        assert_eq!(
            check_d3cold_safety(dma),
            D3ColdSafetyVerdict::Deny(D3ColdBlocker::DmaActive)
        );

        let mut bme = safe;
        bme.bus_master_disabled = false;
        assert_eq!(
            check_d3cold_safety(bme),
            D3ColdSafetyVerdict::Deny(D3ColdBlocker::BusMasterEnabled)
        );

        let mut irq = safe;
        irq.irq_parked = false;
        assert_eq!(
            check_d3cold_safety(irq),
            D3ColdSafetyVerdict::Deny(D3ColdBlocker::IrqActive)
        );
    }

    #[test]
    fn test_10_exclusive_ownership_handover_crosses_d3cold_and_bumps_generation() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::VulkanCompute, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver);
        assert_eq!(p.generation, 1);

        // Crossdress VM (domain 42) requests exclusive passthrough.
        p.report_guest_demand(42, true, 2_000);
        // Must release NvidiaDriver first.
        assert_eq!(
            p.next_action(2_000),
            Some(PolicyAction::RequestRelease {
                owner: Owner::NvidiaDriver,
                generation: 1
            })
        );
        p.on_owner_released(2_100);
        assert_eq!(p.next_action(2_100), Some(PolicyAction::FlushFbhub));
        p.mark_fbhub_flushed(true);
        // Must cross D3cold before VM can claim.
        assert_eq!(
            p.next_action(2_150),
            Some(PolicyAction::ParkD3Cold {
                park_root_port: true
            })
        );
        p.on_parked(true, 2_200);
        assert_eq!(p.generation, 2);

        // Now wakes for GuestVm(42) at generation 2.
        wake_and_claim(&mut p, 2_200, Owner::GuestVm(42));
        assert_eq!(p.generation, 2);
    }

    #[test]
    fn test_11_unresponsive_holder_revoked_once_after_timeout() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::HdmiDisplay, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver);
        p.report_demand(DemandKind::HdmiDisplay, 0, 5_000);

        let t_rel = 5_000 + IDLE_BALANCED_MS;
        assert_eq!(
            p.next_action(t_rel),
            Some(PolicyAction::RequestRelease {
                owner: Owner::NvidiaDriver,
                generation: 1
            })
        );
        assert_eq!(p.next_action(t_rel + RELEASE_TIMEOUT_MS - 1), None);
        assert_eq!(
            p.next_action(t_rel + RELEASE_TIMEOUT_MS),
            Some(PolicyAction::RevokeLease {
                owner: Owner::NvidiaDriver,
                generation: 1
            })
        );
        // Revoke is emitted only once.
        assert_eq!(p.next_action(t_rel + RELEASE_TIMEOUT_MS + 10_000), None);
    }

    #[test]
    fn test_12_thermal_critical_fallback_to_igpu_with_hysteresis() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::VulkanCompute, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver);

        // 90 C throttles but stays active.
        p.report_temperature(THERMAL_THROTTLE_C, 5_000);
        assert_eq!(p.thermal, ThermalStatus::Throttled);
        assert_eq!(p.next_action(5_000), None);

        // 95 C trips critical thermal fallback -> forces release + park + iGPU route.
        p.report_temperature(THERMAL_CRITICAL_C, 6_000);
        assert_eq!(p.thermal, ThermalStatus::CriticalTrip);
        assert_eq!(
            p.render_target(),
            RenderTarget::IntelIgpu(FallbackReason::ThermalCritical)
        );
        assert_eq!(
            p.next_action(6_000),
            Some(PolicyAction::RequestRelease {
                owner: Owner::NvidiaDriver,
                generation: 1
            })
        );
        p.on_owner_released(6_100);
        p.mark_fbhub_flushed(true);
        assert_eq!(
            p.next_action(6_100),
            Some(PolicyAction::ParkD3Cold {
                park_root_port: true
            })
        );
        p.on_parked(true, 6_200);
        assert_eq!(
            p.next_action(6_200),
            Some(PolicyAction::RouteToIgpu(FallbackReason::ThermalCritical))
        );

        // Cooling to 85 C is still inside hysteresis band (> 80 C): stays in fallback.
        p.report_temperature(85, 20_000);
        assert_eq!(p.thermal, ThermalStatus::CriticalTrip);
        assert_eq!(p.next_action(100_000), None);

        // Cooling to 80 C clears thermal trip and allows demand-wake again.
        p.report_temperature(THERMAL_RECOVERY_C, 120_000);
        assert_eq!(p.thermal, ThermalStatus::Normal);
        assert_eq!(p.next_action(120_000), Some(PolicyAction::WakeRail));
    }

    #[test]
    fn test_13_consecutive_wake_faults_trip_igpu_fallback_then_backoff_retry() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::VulkanCompute, 1, 0);

        for attempt in 0..MAX_CONSECUTIVE_WAKE_FAULTS {
            let t = attempt as u64 * 1_000;
            assert_eq!(p.next_action(t), Some(PolicyAction::WakeRail));
            p.on_wake_result(false, t + 100);
        }
        assert_eq!(
            p.render_target(),
            RenderTarget::IntelIgpu(FallbackReason::WakeFaultLimit)
        );
        assert_eq!(
            p.next_action(2_200),
            Some(PolicyAction::RouteToIgpu(FallbackReason::WakeFaultLimit))
        );
        // Backoff prevents immediate retry.
        assert_eq!(p.next_action(2_100 + FAULT_RETRY_BACKOFF_MS - 1), None);
        // After backoff elapses, retries wake once.
        assert_eq!(
            p.next_action(2_100 + FAULT_RETRY_BACKOFF_MS),
            Some(PolicyAction::WakeRail)
        );
    }

    #[test]
    fn test_14_link_loss_fallback_and_manual_clear() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::HdmiDisplay, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver);

        p.report_link_lost(5_000);
        assert_eq!(
            p.render_target(),
            RenderTarget::IntelIgpu(FallbackReason::LinkLost)
        );
        assert_eq!(
            p.next_action(5_000),
            Some(PolicyAction::RouteToIgpu(FallbackReason::LinkLost))
        );
        p.clear_fault();
        assert_eq!(p.next_action(5_100), Some(PolicyAction::WakeRail));
    }

    #[test]
    fn test_15_nvidia_pmc_boot0_classification() {
        // GA104 (Alienware x17 R1 RTX 3070 Laptop)
        let ga104 = decode_nvidia_pmc_boot0(0x1740_00A1).expect("GA104");
        assert_eq!(ga104.name, "GA104");
        assert_eq!(ga104.arch, NvidiaArch::Ampere);
        assert!(ga104.rtd3_capable);

        let ad102 = decode_nvidia_pmc_boot0(0x1920_00A1).expect("AD102");
        assert_eq!(ad102.name, "AD102");
        assert_eq!(ad102.arch, NvidiaArch::Ada);

        let gb202 = decode_nvidia_pmc_boot0(0x1B20_00A1).expect("GB202");
        assert_eq!(gb202.name, "GB202");
        assert_eq!(gb202.arch, NvidiaArch::Blackwell);

        assert_eq!(decode_nvidia_pmc_boot0(0), None);
        assert_eq!(decode_nvidia_pmc_boot0(u32::MAX), None);
    }

    #[test]
    fn test_16_boot_disposition_and_primary_gpu_selection() {
        let intel_igpu = GpuDescriptor {
            vendor_id: VENDOR_INTEL,
            device_id: 0x9A60,
            base_class: CLASS_DISPLAY,
            sub_class: SUBCLASS_VGA,
            topology: GpuTopology::Integrated,
            holds_boot_framebuffer: false,
        };
        let rtx_dgpu = GpuDescriptor {
            vendor_id: VENDOR_NVIDIA,
            device_id: 0x249D,
            base_class: CLASS_DISPLAY,
            sub_class: SUBCLASS_3D,
            topology: GpuTopology::Discrete {
                root_port_alone: true,
            },
            holds_boot_framebuffer: false,
        };
        assert_eq!(
            boot_power_disposition(intel_igpu, false, false),
            BootPowerDisposition::KeepOn(BootKeepReason::Integrated)
        );
        assert_eq!(
            boot_power_disposition(rtx_dgpu, false, false),
            BootPowerDisposition::ParkD3Hot
        );
        assert_eq!(
            boot_power_disposition(rtx_dgpu, false, true),
            BootPowerDisposition::KeepOn(BootKeepReason::DriverAssigned)
        );
        assert_eq!(
            boot_power_disposition(rtx_dgpu, true, false),
            BootPowerDisposition::KeepOn(BootKeepReason::SafeStart)
        );

        // Primary GPU prefers Intel iGPU over muxless NVIDIA dGPU.
        assert_eq!(select_primary_gpu(&[rtx_dgpu, intel_igpu]), Some(1));

        // If BIOS discrete-only mode gives dGPU the boot framebuffer, dGPU wins.
        let mut muxed_rtx = rtx_dgpu;
        muxed_rtx.holds_boot_framebuffer = true;
        assert_eq!(select_primary_gpu(&[intel_igpu, muxed_rtx]), Some(1));
    }

    #[test]
    fn test_17_force_off_parks_immediately_and_blocks_demand() {
        let mut p = DgpuPolicy::new(true, true);
        p.report_demand(DemandKind::HdmiDisplay, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver);

        // ForceOff ignores idle timeout and min_dwell, releasing immediately.
        p.set_mode(PowerMode::ForceOff, 250);
        assert_eq!(
            p.render_target(),
            RenderTarget::IntelIgpu(FallbackReason::ForcedOff)
        );
        assert_eq!(
            p.next_action(250),
            Some(PolicyAction::RequestRelease {
                owner: Owner::NvidiaDriver,
                generation: 1
            })
        );
        p.on_owner_released(300);
        p.mark_fbhub_flushed(true);
        assert_eq!(
            p.next_action(300),
            Some(PolicyAction::ParkD3Cold {
                park_root_port: true
            })
        );
        p.on_parked(true, 350);
        // Demand while ForceOff never wakes.
        p.report_demand(DemandKind::VulkanCompute, 3, 400);
        assert_eq!(p.next_action(400), None);
        assert_eq!(p.state, PowerState::D3Cold);
    }

    #[test]
    fn test_18_d3hot_fallback_when_acpi_d3cold_unavailable() {
        let mut p = DgpuPolicy::new(false, false);
        assert_eq!(p.state, PowerState::D3Hot);
        p.report_demand(DemandKind::HdmiAudio, 1, 0);
        wake_and_claim(&mut p, 0, Owner::NvidiaDriver);
        p.report_demand(DemandKind::HdmiAudio, 0, 5_000);
        assert!(matches!(
            p.next_action(5_000 + IDLE_BALANCED_MS),
            Some(PolicyAction::RequestRelease { .. })
        ));
        p.on_owner_released(15_100);
        p.mark_fbhub_flushed(true);
        assert_eq!(p.next_action(15_100), Some(PolicyAction::ParkD3Hot));
        p.on_parked(false, 15_200);
        assert_eq!(p.state, PowerState::D3Hot);
    }
}
