// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! NVIDIA GPU Telemetry (`NVML` / `nvidia-smi`), PMU Hardware Shader Profiling
//! Counters, and Zero-Copy Cross-Engine Capability Interop (`no_std` + `alloc`).
//!
//! Provides two tightly coupled runtime planes for GA104 / RTX 3070 Laptop:
//! 1. **GPU Telemetry & PMU Profiling (`GpuTelemetrySnapshot`, `PmuCounters`):**
//!    - Core / memory clocks (MHz), performance state (`P0`..`P8`), GPU die and
//!      hotspot temperatures (°C), board power draw and power cap (mW),
//!      fan speed (RPM and %), per-engine utilization (SM, Copy, NVDEC, NVENC),
//!      GDDR6 VRAM used/free/total, and hardware PMU shader counters.
//!    - Renders an `nvidia-smi` compatible summary report in `no_std` + `alloc`.
//! 2. **Zero-Copy Cross-Engine Capability Interop (`InteropRegistry`,
//!    `GpuCapHandle`, `EngineDomain`):**
//!    - Shares the exact same physical GDDR6 [`VramAllocation`] across
//!      `Vulkan`, `Cuda` (`sex-cuda`), `Nvdec`, `Nvenc`, and `Display`
//!      (`sexdisplay`) with **0 copies**, **0 syscalls**, deterministic
//!      reference-counted lifetimes, right attenuation, and **instant
//!      revocation** of all derived handles when an owning Protection Domain
//!      exits or faults.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::vram_alloc::{VramAlloc, VramStats};

/// Canonical GDDR6 physical allocation type shared across engines.
pub type VramAllocation = VramAlloc;

// ---------------------------------------------------------------------------
// 1. GPU Telemetry (`NVML` / `nvidia-smi`) & PMU Counters
// ---------------------------------------------------------------------------

/// NVIDIA GPU performance state (`P0` maximum performance .. `P8` idle).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum PState {
    P0 = 0,
    P1 = 1,
    P2 = 2,
    P3 = 3,
    P4 = 4,
    P5 = 5,
    P6 = 6,
    P7 = 7,
    P8 = 8,
}

impl PState {
    /// Numeric P-state index (`0..=8`).
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decode a numeric P-state index (`0..=8`).
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::P0),
            1 => Some(Self::P1),
            2 => Some(Self::P2),
            3 => Some(Self::P3),
            4 => Some(Self::P4),
            5 => Some(Self::P5),
            6 => Some(Self::P6),
            7 => Some(Self::P7),
            8 => Some(Self::P8),
            _ => None,
        }
    }
}

impl fmt::Display for PState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "P{}", self.as_u8())
    }
}

/// Per-engine hardware utilization percentages (`0..=100`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct EngineUtilization {
    /// Streaming Multiprocessor (3D / Compute) utilization %.
    pub sm_pct: u8,
    /// Async Copy Engine (DMA) utilization %.
    pub copy_pct: u8,
    /// Hardware Video Decoder (NVDEC) utilization %.
    pub nvdec_pct: u8,
    /// Hardware Video Encoder (NVENC) utilization %.
    pub nvenc_pct: u8,
}

impl EngineUtilization {
    /// Construct utilization clamped to `0..=100`.
    pub const fn new(sm_pct: u8, copy_pct: u8, nvdec_pct: u8, nvenc_pct: u8) -> Self {
        Self {
            sm_pct: if sm_pct > 100 { 100 } else { sm_pct },
            copy_pct: if copy_pct > 100 { 100 } else { copy_pct },
            nvdec_pct: if nvdec_pct > 100 { 100 } else { nvdec_pct },
            nvenc_pct: if nvenc_pct > 100 { 100 } else { nvenc_pct },
        }
    }
}

/// Hardware PMU shader & memory-hierarchy profiling counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PmuCounters {
    /// Cycles during which at least one warp was active on an SM.
    pub sm_active_cycles: u64,
    /// Total elapsed SM clock cycles over the sampling window.
    pub sm_elapsed_cycles: u64,
    /// Total warps launched across all SMs.
    pub warps_launched: u64,
    /// Total retired shader instructions.
    pub instructions_executed: u64,
    /// L1 / TEX cache hits.
    pub l1_cache_hits: u64,
    /// L1 / TEX cache misses.
    pub l1_cache_misses: u64,
    /// L2 cache hits.
    pub l2_cache_hits: u64,
    /// L2 cache misses.
    pub l2_cache_misses: u64,
    /// GDDR6 DRAM bytes read.
    pub dram_read_bytes: u64,
    /// GDDR6 DRAM bytes written.
    pub dram_write_bytes: u64,
    /// Tensor Core active cycles (FP16 / BF16 / TF32 / INT8 MMA).
    pub tensor_core_cycles: u64,
}

impl PmuCounters {
    /// SM active occupancy in basis points (`0..=10_000`, where `10_000` = 100.00%).
    pub const fn sm_active_bps(&self) -> u32 {
        if self.sm_elapsed_cycles == 0 {
            return 0;
        }
        let bps = ((self.sm_active_cycles as u128) * 10_000) / (self.sm_elapsed_cycles as u128);
        if bps > 10_000 {
            10_000
        } else {
            bps as u32
        }
    }

    /// L1 cache hit rate in basis points (`0..=10_000`).
    pub const fn l1_hit_rate_bps(&self) -> u32 {
        let total = self.l1_cache_hits.saturating_add(self.l1_cache_misses);
        if total == 0 {
            return 0;
        }
        (((self.l1_cache_hits as u128) * 10_000) / (total as u128)) as u32
    }

    /// L2 cache hit rate in basis points (`0..=10_000`).
    pub const fn l2_hit_rate_bps(&self) -> u32 {
        let total = self.l2_cache_hits.saturating_add(self.l2_cache_misses);
        if total == 0 {
            return 0;
        }
        (((self.l2_cache_hits as u128) * 10_000) / (total as u128)) as u32
    }

    /// Executed instructions per active SM cycle scaled by 1000 (`IPC * 1000`).
    pub const fn ipc_x1000(&self) -> u32 {
        if self.sm_active_cycles == 0 {
            return 0;
        }
        let v = ((self.instructions_executed as u128) * 1_000) / (self.sm_active_cycles as u128);
        if v > u32::MAX as u128 {
            u32::MAX
        } else {
            v as u32
        }
    }

    /// Compute the wrapping/saturating counter delta `self - prev` between two samples.
    pub const fn delta(&self, prev: &Self) -> Self {
        Self {
            sm_active_cycles: self.sm_active_cycles.saturating_sub(prev.sm_active_cycles),
            sm_elapsed_cycles: self.sm_elapsed_cycles.saturating_sub(prev.sm_elapsed_cycles),
            warps_launched: self.warps_launched.saturating_sub(prev.warps_launched),
            instructions_executed: self
                .instructions_executed
                .saturating_sub(prev.instructions_executed),
            l1_cache_hits: self.l1_cache_hits.saturating_sub(prev.l1_cache_hits),
            l1_cache_misses: self.l1_cache_misses.saturating_sub(prev.l1_cache_misses),
            l2_cache_hits: self.l2_cache_hits.saturating_sub(prev.l2_cache_hits),
            l2_cache_misses: self.l2_cache_misses.saturating_sub(prev.l2_cache_misses),
            dram_read_bytes: self.dram_read_bytes.saturating_sub(prev.dram_read_bytes),
            dram_write_bytes: self.dram_write_bytes.saturating_sub(prev.dram_write_bytes),
            tensor_core_cycles: self
                .tensor_core_cycles
                .saturating_sub(prev.tensor_core_cycles),
        }
    }
}

/// Complete `NVML` / `nvidia-smi` telemetry snapshot for an NVIDIA GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTelemetrySnapshot {
    /// Human-readable GPU product name.
    pub gpu_name: &'static str,
    /// PCI Bus:Device.Function address (e.g., `"01:00.0"`).
    pub pci_bdf: &'static str,
    /// Current graphics / SM core clock in MHz.
    pub core_clock_mhz: u32,
    /// Current GDDR6 memory clock in MHz.
    pub memory_clock_mhz: u32,
    /// Current performance state (`P0`..`P8`).
    pub pstate: PState,
    /// GPU die edge temperature in °C.
    pub gpu_temp_c: i16,
    /// GPU silicon hotspot (junction) temperature in °C.
    pub hotspot_temp_c: i16,
    /// Current board power draw in milliwatts (mW).
    pub board_power_mw: u32,
    /// Active board power limit / cap in milliwatts (mW).
    pub power_cap_mw: u32,
    /// Cooling fan speed in RPM.
    pub fan_rpm: u32,
    /// Cooling fan duty cycle in percent (`0..=100`).
    pub fan_pct: u8,
    /// Per-engine utilization (SM, Copy, NVDEC, NVENC %).
    pub utilization: EngineUtilization,
    /// Used GDDR6 VRAM in bytes.
    pub vram_used_bytes: u64,
    /// Free GDDR6 VRAM in bytes.
    pub vram_free_bytes: u64,
    /// Total managed GDDR6 VRAM in bytes.
    pub vram_total_bytes: u64,
    /// Hardware PMU shader & memory-hierarchy profiling counters.
    pub pmu: PmuCounters,
}

impl GpuTelemetrySnapshot {
    /// Construct a snapshot populated with live [`VramStats`] from [`crate::vram_alloc::VramAllocator`].
    #[allow(clippy::too_many_arguments)]
    pub const fn from_vram_stats(
        gpu_name: &'static str,
        pci_bdf: &'static str,
        core_clock_mhz: u32,
        memory_clock_mhz: u32,
        pstate: PState,
        gpu_temp_c: i16,
        hotspot_temp_c: i16,
        board_power_mw: u32,
        power_cap_mw: u32,
        fan_rpm: u32,
        fan_pct: u8,
        utilization: EngineUtilization,
        vram: VramStats,
        pmu: PmuCounters,
    ) -> Self {
        Self {
            gpu_name,
            pci_bdf,
            core_clock_mhz,
            memory_clock_mhz,
            pstate,
            gpu_temp_c,
            hotspot_temp_c,
            board_power_mw,
            power_cap_mw,
            fan_rpm,
            fan_pct: if fan_pct > 100 { 100 } else { fan_pct },
            utilization,
            vram_used_bytes: vram.allocated_bytes,
            vram_free_bytes: vram.free_bytes,
            vram_total_bytes: vram.total_bytes,
            pmu,
        }
    }

    /// Used GDDR6 VRAM in MiB.
    #[inline]
    pub const fn vram_used_mib(&self) -> u64 {
        self.vram_used_bytes / (1024 * 1024)
    }

    /// Free GDDR6 VRAM in MiB.
    #[inline]
    pub const fn vram_free_mib(&self) -> u64 {
        self.vram_free_bytes / (1024 * 1024)
    }

    /// Total GDDR6 VRAM in MiB.
    #[inline]
    pub const fn vram_total_mib(&self) -> u64 {
        self.vram_total_bytes / (1024 * 1024)
    }

    /// True if board power draw has reached or exceeded the configured power cap.
    #[inline]
    pub const fn is_power_capped(&self) -> bool {
        self.power_cap_mw > 0 && self.board_power_mw >= self.power_cap_mw
    }

    /// True if either die or hotspot temperature is at or above `throttle_temp_c`.
    #[inline]
    pub const fn is_thermal_throttling(&self, throttle_temp_c: i16) -> bool {
        self.gpu_temp_c >= throttle_temp_c || self.hotspot_temp_c >= throttle_temp_c
    }

    /// Format an `nvidia-smi` style telemetry report string (`no_std` + `alloc`).
    pub fn format_nvidia_smi(&self) -> String {
        let pwr_w = self.board_power_mw / 1_000;
        let pwr_d = (self.board_power_mw % 1_000) / 100;
        let cap_w = self.power_cap_mw / 1_000;
        let cap_d = (self.power_cap_mw % 1_000) / 100;
        let sm_occ = self.pmu.sm_active_bps();
        let l2_hit = self.pmu.l2_hit_rate_bps();
        format!(
            "GPU 0: {name} ({bdf})\n\
             Perf: {pstate} | Clocks: SM {core} MHz, MEM {mem} MHz\n\
             Temp: GPU {temp}C, Hotspot {hot}C | Fan: {fan_pct}% ({fan_rpm} RPM)\n\
             Power: {pwr_w}.{pwr_d}W / {cap_w}.{cap_d}W\n\
             VRAM: {used}MiB / {total}MiB ({free}MiB free)\n\
             Util: SM {sm}%, Copy {copy}%, NVDEC {dec}%, NVENC {enc}%\n\
             PMU: SM-Active {occ_i}.{occ_f:02}%, L2-Hit {l2_i}.{l2_f:02}%, Warps {warps}, Inst {inst}",
            name = self.gpu_name,
            bdf = self.pci_bdf,
            pstate = self.pstate,
            core = self.core_clock_mhz,
            mem = self.memory_clock_mhz,
            temp = self.gpu_temp_c,
            hot = self.hotspot_temp_c,
            fan_pct = self.fan_pct,
            fan_rpm = self.fan_rpm,
            pwr_w = pwr_w,
            pwr_d = pwr_d,
            cap_w = cap_w,
            cap_d = cap_d,
            used = self.vram_used_mib(),
            total = self.vram_total_mib(),
            free = self.vram_free_mib(),
            sm = self.utilization.sm_pct,
            copy = self.utilization.copy_pct,
            dec = self.utilization.nvdec_pct,
            enc = self.utilization.nvenc_pct,
            occ_i = sm_occ / 100,
            occ_f = sm_occ % 100,
            l2_i = l2_hit / 100,
            l2_f = l2_hit % 100,
            warps = self.pmu.warps_launched,
            inst = self.pmu.instructions_executed,
        )
    }
}

impl fmt::Display for GpuTelemetrySnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_nvidia_smi())
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-Copy Cross-Engine Capability Interop
// ---------------------------------------------------------------------------

/// Hardware engine domain participating in zero-copy GDDR6 capability sharing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EngineDomain {
    Vulkan,
    Cuda,
    Nvdec,
    Nvenc,
    Display,
}

/// Bitmask of access rights attached to a [`GpuCapHandle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CapRights(u8);

impl CapRights {
    pub const NONE: Self = Self(0);
    pub const READ: Self = Self(1 << 0);
    pub const WRITE: Self = Self(1 << 1);
    pub const SCANOUT: Self = Self(1 << 2);
    pub const TRANSFER: Self = Self(1 << 3);
    pub const ALL: Self = Self(0x0F);

    /// Combine two right masks.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Intersect two right masks (attenuation).
    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// True if `self` holds every right bit present in `required`.
    #[inline]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    /// Raw bitmask representation.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }
}

/// Zero-copy capability token granting an [`EngineDomain`] access to a shared
/// physical GDDR6 [`VramAllocation`] with 0 copies and 0 syscalls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuCapHandle {
    /// Unique capability handle ID.
    pub id: u64,
    /// Monotonic generation tag preventing stale/forged token reuse.
    pub generation: u64,
    /// Owning Protection Domain that allocated the underlying GDDR6 surface.
    pub owner_pd: u32,
    /// Protection Domain currently holding this capability token.
    pub holder_pd: u32,
    /// Target hardware engine domain authorized to use this token.
    pub domain: EngineDomain,
    /// Attenuated access rights permitted through this token.
    pub rights: CapRights,
    /// Exact physical GDDR6 byte address (zero-copy identity).
    pub vram_addr: u64,
    /// Exact physical GDDR6 byte size.
    pub vram_size: u64,
}

/// Errors returned by [`InteropRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InteropError {
    /// Handle ID or generation does not match any issued capability.
    InvalidHandle,
    /// Capability or its underlying owner allocation has been revoked.
    Revoked { handle_id: u64, owner_pd: u32 },
    /// Caller attempted to resolve a handle under the wrong [`EngineDomain`].
    DomainMismatch {
        expected: EngineDomain,
        actual: EngineDomain,
    },
    /// Caller requested rights not held by the source or target capability.
    InsufficientRights {
        required: CapRights,
        held: CapRights,
    },
    /// Reference count overflow on a shared GDDR6 allocation.
    RefCountOverflow,
}

/// Summary returned by [`InteropRegistry::revoke_owner`] upon owner exit/fault.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RevocationReport {
    /// Owning Protection Domain that exited or faulted.
    pub owner_pd: u32,
    /// Number of shared GDDR6 allocations instantly invalidated.
    pub revoked_allocations: usize,
    /// Total capability handles across all engines/PDs instantly revoked.
    pub revoked_handles: usize,
    /// Total GDDR6 bytes represented by the revoked allocations.
    pub reclaimed_vram_bytes: u64,
    /// Exact [`VramAllocation`] descriptors ready for immediate `VramAllocator::free`.
    pub allocations_to_free: Vec<VramAllocation>,
}

#[derive(Clone, Debug)]
struct SharedAllocationEntry {
    allocation: VramAllocation,
    ref_count: u32,
    revoked: bool,
}

#[derive(Clone, Copy, Debug)]
struct CapSlot {
    alloc_id: u64,
    generation: u64,
    owner_pd: u32,
    holder_pd: u32,
    domain: EngineDomain,
    rights: CapRights,
    revoked: bool,
}

/// Zero-copy cross-engine capability registry sharing GDDR6 [`VramAllocation`]s
/// across `Vulkan`, `Cuda`, `Nvdec`, `Nvenc`, and `Display` with 0 copies,
/// 0 syscalls, reference-counted lifetimes, and instant owner revocation.
#[derive(Debug, Default)]
pub struct InteropRegistry {
    next_alloc_id: u64,
    next_handle_id: u64,
    next_generation: u64,
    allocations: BTreeMap<u64, SharedAllocationEntry>,
    handles: BTreeMap<u64, CapSlot>,
    copies_performed: u64,
    syscalls_performed: u64,
    total_exports: u64,
    total_grants: u64,
    total_revocations: u64,
}

impl InteropRegistry {
    /// Create an empty zero-copy interop registry.
    pub const fn new() -> Self {
        Self {
            next_alloc_id: 1,
            next_handle_id: 1,
            next_generation: 1,
            allocations: BTreeMap::new(),
            handles: BTreeMap::new(),
            copies_performed: 0,
            syscalls_performed: 0,
            total_exports: 0,
            total_grants: 0,
            total_revocations: 0,
        }
    }

    /// Export a physical GDDR6 [`VramAllocation`] for zero-copy sharing,
    /// returning the initial root [`GpuCapHandle`] for `domain`.
    pub fn export(
        &mut self,
        allocation: VramAllocation,
        domain: EngineDomain,
        rights: CapRights,
    ) -> GpuCapHandle {
        let alloc_id = self.next_alloc_id;
        self.next_alloc_id += 1;
        let handle_id = self.next_handle_id;
        self.next_handle_id += 1;
        let generation = self.next_generation;
        self.next_generation += 1;

        self.allocations.insert(
            alloc_id,
            SharedAllocationEntry {
                allocation,
                ref_count: 1,
                revoked: false,
            },
        );
        self.handles.insert(
            handle_id,
            CapSlot {
                alloc_id,
                generation,
                owner_pd: allocation.owner_pd,
                holder_pd: allocation.owner_pd,
                domain,
                rights,
                revoked: false,
            },
        );
        self.total_exports += 1;

        GpuCapHandle {
            id: handle_id,
            generation,
            owner_pd: allocation.owner_pd,
            holder_pd: allocation.owner_pd,
            domain,
            rights,
            vram_addr: allocation.addr,
            vram_size: allocation.size,
        }
    }

    /// Grant a derived zero-copy [`GpuCapHandle`] to `target_domain` (and
    /// optionally another `target_pd`), sharing the exact same GDDR6
    /// [`VramAllocation`] with attenuated `rights`, 0 copies, and 0 syscalls.
    pub fn grant(
        &mut self,
        source: GpuCapHandle,
        target_domain: EngineDomain,
        target_pd: u32,
        rights: CapRights,
    ) -> Result<GpuCapHandle, InteropError> {
        let slot = self.validate_handle_slot(source)?;
        if !slot.rights.contains(rights) {
            return Err(InteropError::InsufficientRights {
                required: rights,
                held: slot.rights,
            });
        }
        let alloc_id = slot.alloc_id;
        let owner_pd = slot.owner_pd;

        let entry = self
            .allocations
            .get_mut(&alloc_id)
            .ok_or(InteropError::InvalidHandle)?;
        if entry.revoked {
            return Err(InteropError::Revoked {
                handle_id: source.id,
                owner_pd,
            });
        }
        entry.ref_count = entry
            .ref_count
            .checked_add(1)
            .ok_or(InteropError::RefCountOverflow)?;
        let allocation = entry.allocation;

        let handle_id = self.next_handle_id;
        self.next_handle_id += 1;
        let generation = self.next_generation;
        self.next_generation += 1;

        self.handles.insert(
            handle_id,
            CapSlot {
                alloc_id,
                generation,
                owner_pd,
                holder_pd: target_pd,
                domain: target_domain,
                rights,
                revoked: false,
            },
        );
        self.total_grants += 1;

        Ok(GpuCapHandle {
            id: handle_id,
            generation,
            owner_pd,
            holder_pd: target_pd,
            domain: target_domain,
            rights,
            vram_addr: allocation.addr,
            vram_size: allocation.size,
        })
    }

    /// Resolve a [`GpuCapHandle`] for `expected_domain` and `required_rights`
    /// with 0 syscalls and 0 copies, returning the exact shared GDDR6 [`VramAllocation`].
    pub fn resolve(
        &self,
        handle: GpuCapHandle,
        expected_domain: EngineDomain,
        required_rights: CapRights,
    ) -> Result<VramAllocation, InteropError> {
        let slot = self.validate_handle_slot(handle)?;
        if slot.domain != expected_domain {
            return Err(InteropError::DomainMismatch {
                expected: expected_domain,
                actual: slot.domain,
            });
        }
        if !slot.rights.contains(required_rights) {
            return Err(InteropError::InsufficientRights {
                required: required_rights,
                held: slot.rights,
            });
        }
        let entry = self
            .allocations
            .get(&slot.alloc_id)
            .ok_or(InteropError::InvalidHandle)?;
        if entry.revoked {
            return Err(InteropError::Revoked {
                handle_id: handle.id,
                owner_pd: slot.owner_pd,
            });
        }
        Ok(entry.allocation)
    }

    /// Release one capability handle and decrement the shared allocation's
    /// reference count.
    ///
    /// Returns `Ok(Some(allocation))` when the final reference drops to 0 (so
    /// the caller can return the physical GDDR6 extent to `VramAllocator::free`),
    /// or `Ok(None)` while other engines still hold active handles.
    pub fn release(
        &mut self,
        handle: GpuCapHandle,
    ) -> Result<Option<VramAllocation>, InteropError> {
        let slot = self.validate_handle_slot(handle)?;
        let alloc_id = slot.alloc_id;
        let owner_pd = slot.owner_pd;

        // Mark handle revoked so it can never be reused.
        if let Some(h) = self.handles.get_mut(&handle.id) {
            h.revoked = true;
        }

        let entry = self
            .allocations
            .get_mut(&alloc_id)
            .ok_or(InteropError::InvalidHandle)?;
        if entry.revoked {
            return Err(InteropError::Revoked {
                handle_id: handle.id,
                owner_pd,
            });
        }

        entry.ref_count = entry.ref_count.saturating_sub(1);
        if entry.ref_count == 0 {
            entry.revoked = true;
            Ok(Some(entry.allocation))
        } else {
            Ok(None)
        }
    }

    /// Instantly revoke EVERY shared GDDR6 allocation owned by `owner_pd` and
    /// EVERY derived [`GpuCapHandle`] across all engines (`Vulkan`, `Cuda`,
    /// `Nvdec`, `Nvenc`, `Display`) and all peer Protection Domains.
    pub fn revoke_owner(&mut self, owner_pd: u32) -> RevocationReport {
        let mut revoked_allocations = 0usize;
        let mut reclaimed_vram_bytes = 0u64;
        let mut allocations_to_free = Vec::new();

        for entry in self.allocations.values_mut() {
            if entry.allocation.owner_pd == owner_pd && !entry.revoked {
                entry.revoked = true;
                entry.ref_count = 0;
                revoked_allocations += 1;
                reclaimed_vram_bytes =
                    reclaimed_vram_bytes.saturating_add(entry.allocation.size);
                allocations_to_free.push(entry.allocation);
            }
        }

        let mut revoked_handles = 0usize;
        for slot in self.handles.values_mut() {
            if slot.owner_pd == owner_pd && !slot.revoked {
                slot.revoked = true;
                revoked_handles += 1;
            }
        }

        self.total_revocations += revoked_handles as u64;

        RevocationReport {
            owner_pd,
            revoked_allocations,
            revoked_handles,
            reclaimed_vram_bytes,
            allocations_to_free,
        }
    }

    /// Current live reference count for the GDDR6 allocation behind `handle`.
    pub fn ref_count(&self, handle: GpuCapHandle) -> Result<u32, InteropError> {
        let slot = self.validate_handle_slot(handle)?;
        let entry = self
            .allocations
            .get(&slot.alloc_id)
            .ok_or(InteropError::InvalidHandle)?;
        if entry.revoked {
            return Err(InteropError::Revoked {
                handle_id: handle.id,
                owner_pd: slot.owner_pd,
            });
        }
        Ok(entry.ref_count)
    }

    /// List all [`EngineDomain`]s currently holding live (non-revoked) handles
    /// to the same GDDR6 allocation as `handle`.
    pub fn active_domains(&self, handle: GpuCapHandle) -> Result<Vec<EngineDomain>, InteropError> {
        let slot = self.validate_handle_slot(handle)?;
        let alloc_id = slot.alloc_id;
        let mut domains = Vec::new();
        for h in self.handles.values() {
            if h.alloc_id == alloc_id && !h.revoked && !domains.contains(&h.domain) {
                domains.push(h.domain);
            }
        }
        Ok(domains)
    }

    /// True if `handle` is currently live and unrevoked.
    pub fn is_live(&self, handle: GpuCapHandle) -> bool {
        self.validate_handle_slot(handle).is_ok()
    }

    /// Number of memory copies performed by the registry (always `0`).
    #[inline]
    pub const fn copies_performed(&self) -> u64 {
        self.copies_performed
    }

    /// Number of kernel syscalls performed by the registry (always `0`).
    #[inline]
    pub const fn syscalls_performed(&self) -> u64 {
        self.syscalls_performed
    }

    /// Cumulative export / grant / revocation counters.
    #[inline]
    pub const fn counters(&self) -> (u64, u64, u64) {
        (self.total_exports, self.total_grants, self.total_revocations)
    }

    fn validate_handle_slot(&self, handle: GpuCapHandle) -> Result<CapSlot, InteropError> {
        let slot = self
            .handles
            .get(&handle.id)
            .copied()
            .ok_or(InteropError::InvalidHandle)?;
        if slot.generation != handle.generation
            || slot.owner_pd != handle.owner_pd
            || slot.holder_pd != handle.holder_pd
        {
            return Err(InteropError::InvalidHandle);
        }
        if slot.revoked {
            return Err(InteropError::Revoked {
                handle_id: handle.id,
                owner_pd: slot.owner_pd,
            });
        }
        Ok(slot)
    }
}
