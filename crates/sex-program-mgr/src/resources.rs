// SPDX-License-Identifier: GPL-3.0-only
//! Per-program resource quota admission, network policy (`#1187`), GPU preference
//! (`#1172` H2 rules), and zero-leak reclaim-on-exit accounting.
//!
//! Replaces the resource quota and frame/loan accounting policy in
//! `kernel/src/app_resources.rs`.

use alloc::vec::Vec;

use crate::records::ProgramInstanceId;

/// Default cap on service-lent pages per program (matches `app_resources::LOANS`).
pub const DEFAULT_MAX_SERVICE_LOANS: u32 = 16;

/// Per-application network access switch (matches `#1187` per-app network policy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetworkPolicy {
    /// All outbound and inbound sockets are refused.
    Denied,
    /// Loopback / local IPC-bridged endpoints only; external network refused.
    LocalOnly,
    /// Full network access permitted.
    Allowed,
}

/// Per-application GPU selection preference (matches `#1172` H2 hybrid-GPU rules).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuPreference {
    /// Prefer integrated Intel GPU (low power / desktop).
    Intel,
    /// Prefer discrete NVIDIA RTX GPU (compute / 3D / heavy workloads).
    Rtx,
    /// Let the compositor / scheduler pick based on power state and workload.
    Auto,
}

/// Per-program resource limits and capability switches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramQuotaPolicy {
    pub max_frames: u64,
    pub max_surfaces: u32,
    pub max_ipc_endpoints: u32,
    pub max_service_loans: u32,
    pub network: NetworkPolicy,
    pub gpu: GpuPreference,
}

impl ProgramQuotaPolicy {
    /// Conservative default policy for an unprivileged desktop program.
    pub const fn standard_desktop() -> Self {
        Self {
            max_frames: 65_536, // 256 MiB in 4 KiB frames
            max_surfaces: 8,
            max_ipc_endpoints: 32,
            max_service_loans: DEFAULT_MAX_SERVICE_LOANS,
            network: NetworkPolicy::Denied,
            gpu: GpuPreference::Auto,
        }
    }
}

/// Machine-wide resource ceiling enforced across all live programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalResourceBudget {
    pub total_frames: u64,
    pub total_surfaces: u32,
    pub total_ipc_endpoints: u32,
    pub total_service_loans: u32,
}

/// Aggregate resources currently committed across all live programs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalResourceUsage {
    pub frames_used: u64,
    pub surfaces_used: u32,
    pub ipc_endpoints_used: u32,
    pub service_loans_used: u32,
}

/// Live resource consumption of a single program incarnation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProgramUsage {
    pub frames_used: u64,
    pub denim_packed_frames: u64,
    pub surfaces_used: u32,
    pub ipc_endpoints_used: u32,
    pub service_loans_used: u32,
}

/// Receipt returned by `ResourceQuotaLedger::reclaim_on_exit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimReceipt {
    pub reclaimed: bool,
    pub frames_reclaimed: u64,
    pub denim_packed_discarded: u64,
    pub surfaces_reclaimed: u32,
    pub ipc_endpoints_reclaimed: u32,
    pub service_loans_reclaimed: u32,
}

/// Errors returned by `ResourceQuotaLedger`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceError {
    AlreadyRegistered,
    NotRegistered,
    FrameQuotaExceeded,
    GlobalFramesExhausted,
    SurfaceQuotaExceeded,
    GlobalSurfacesExhausted,
    EndpointQuotaExceeded,
    GlobalEndpointsExhausted,
    ServiceLoanQuotaExceeded,
    GlobalServiceLoansExhausted,
    Underflow,
    NetworkDenied,
}

struct LedgerEntry {
    id: ProgramInstanceId,
    policy: ProgramQuotaPolicy,
    usage: ProgramUsage,
}

/// Strict admission and reclaim-on-exit accounting ledger for ring-3 programs.
pub struct ResourceQuotaLedger {
    global_budget: GlobalResourceBudget,
    global_used: GlobalResourceUsage,
    entries: Vec<LedgerEntry>,
}

impl ResourceQuotaLedger {
    pub fn new(global_budget: GlobalResourceBudget) -> Self {
        Self {
            global_budget,
            global_used: GlobalResourceUsage::default(),
            entries: Vec::new(),
        }
    }

    pub fn global_budget(&self) -> GlobalResourceBudget {
        self.global_budget
    }

    pub fn global_used(&self) -> GlobalResourceUsage {
        self.global_used
    }

    pub fn global_available(&self) -> GlobalResourceBudget {
        GlobalResourceBudget {
            total_frames: self
                .global_budget
                .total_frames
                .saturating_sub(self.global_used.frames_used),
            total_surfaces: self
                .global_budget
                .total_surfaces
                .saturating_sub(self.global_used.surfaces_used),
            total_ipc_endpoints: self
                .global_budget
                .total_ipc_endpoints
                .saturating_sub(self.global_used.ipc_endpoints_used),
            total_service_loans: self
                .global_budget
                .total_service_loans
                .saturating_sub(self.global_used.service_loans_used),
        }
    }

    pub fn tracked_programs(&self) -> usize {
        self.entries.len()
    }

    pub fn register(
        &mut self,
        id: ProgramInstanceId,
        policy: ProgramQuotaPolicy,
    ) -> Result<(), ResourceError> {
        if self.entries.iter().any(|e| e.id == id) {
            return Err(ResourceError::AlreadyRegistered);
        }
        self.entries.push(LedgerEntry {
            id,
            policy,
            usage: ProgramUsage::default(),
        });
        Ok(())
    }

    pub fn usage(&self, id: ProgramInstanceId) -> Option<ProgramUsage> {
        self.entries.iter().find(|e| e.id == id).map(|e| e.usage)
    }

    pub fn policy(&self, id: ProgramInstanceId) -> Option<ProgramQuotaPolicy> {
        self.entries.iter().find(|e| e.id == id).map(|e| e.policy)
    }

    /// Admits `count` physical 4 KiB frames for `id`. All-or-none on quota exhaustion.
    pub fn admit_frames(&mut self, id: ProgramInstanceId, count: u64) -> Result<u64, ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_prog = entry
            .usage
            .frames_used
            .checked_add(count)
            .ok_or(ResourceError::FrameQuotaExceeded)?;
        if next_prog > entry.policy.max_frames {
            return Err(ResourceError::FrameQuotaExceeded);
        }
        let next_global = self
            .global_used
            .frames_used
            .checked_add(count)
            .ok_or(ResourceError::GlobalFramesExhausted)?;
        if next_global > self.global_budget.total_frames {
            return Err(ResourceError::GlobalFramesExhausted);
        }
        entry.usage.frames_used = next_prog;
        self.global_used.frames_used = next_global;
        Ok(next_prog)
    }

    /// Releases `count` physical frames back to both the program and global pool.
    pub fn release_frames(
        &mut self,
        id: ProgramInstanceId,
        count: u64,
    ) -> Result<u64, ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_prog = entry
            .usage
            .frames_used
            .checked_sub(count)
            .ok_or(ResourceError::Underflow)?;
        let next_global = self
            .global_used
            .frames_used
            .checked_sub(count)
            .ok_or(ResourceError::Underflow)?;
        entry.usage.frames_used = next_prog;
        self.global_used.frames_used = next_global;
        Ok(next_prog)
    }

    /// Accounts for Denim compressing `count` resident frames out of physical RAM.
    pub fn mark_denim_out(
        &mut self,
        id: ProgramInstanceId,
        count: u64,
    ) -> Result<(), ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_prog = entry
            .usage
            .frames_used
            .checked_sub(count)
            .ok_or(ResourceError::Underflow)?;
        let next_global = self
            .global_used
            .frames_used
            .checked_sub(count)
            .ok_or(ResourceError::Underflow)?;
        let next_packed = entry
            .usage
            .denim_packed_frames
            .checked_add(count)
            .ok_or(ResourceError::FrameQuotaExceeded)?;
        entry.usage.frames_used = next_prog;
        entry.usage.denim_packed_frames = next_packed;
        self.global_used.frames_used = next_global;
        Ok(())
    }

    /// Accounts for Denim decompressing `count` frames back into physical RAM.
    pub fn mark_denim_in(
        &mut self,
        id: ProgramInstanceId,
        count: u64,
    ) -> Result<(), ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_packed = entry
            .usage
            .denim_packed_frames
            .checked_sub(count)
            .ok_or(ResourceError::Underflow)?;
        let next_prog = entry
            .usage
            .frames_used
            .checked_add(count)
            .ok_or(ResourceError::FrameQuotaExceeded)?;
        if next_prog > entry.policy.max_frames {
            return Err(ResourceError::FrameQuotaExceeded);
        }
        let next_global = self
            .global_used
            .frames_used
            .checked_add(count)
            .ok_or(ResourceError::GlobalFramesExhausted)?;
        if next_global > self.global_budget.total_frames {
            return Err(ResourceError::GlobalFramesExhausted);
        }
        entry.usage.denim_packed_frames = next_packed;
        entry.usage.frames_used = next_prog;
        self.global_used.frames_used = next_global;
        Ok(())
    }

    /// Admits one window/surface for `id`.
    pub fn admit_surface(&mut self, id: ProgramInstanceId) -> Result<u32, ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_prog = entry
            .usage
            .surfaces_used
            .checked_add(1)
            .ok_or(ResourceError::SurfaceQuotaExceeded)?;
        if next_prog > entry.policy.max_surfaces {
            return Err(ResourceError::SurfaceQuotaExceeded);
        }
        let next_global = self
            .global_used
            .surfaces_used
            .checked_add(1)
            .ok_or(ResourceError::GlobalSurfacesExhausted)?;
        if next_global > self.global_budget.total_surfaces {
            return Err(ResourceError::GlobalSurfacesExhausted);
        }
        entry.usage.surfaces_used = next_prog;
        self.global_used.surfaces_used = next_global;
        Ok(next_prog)
    }

    pub fn release_surface(&mut self, id: ProgramInstanceId) -> Result<u32, ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_prog = entry
            .usage
            .surfaces_used
            .checked_sub(1)
            .ok_or(ResourceError::Underflow)?;
        let next_global = self
            .global_used
            .surfaces_used
            .checked_sub(1)
            .ok_or(ResourceError::Underflow)?;
        entry.usage.surfaces_used = next_prog;
        self.global_used.surfaces_used = next_global;
        Ok(next_prog)
    }

    /// Admits one IPC endpoint for `id`.
    pub fn admit_ipc_endpoint(&mut self, id: ProgramInstanceId) -> Result<u32, ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_prog = entry
            .usage
            .ipc_endpoints_used
            .checked_add(1)
            .ok_or(ResourceError::EndpointQuotaExceeded)?;
        if next_prog > entry.policy.max_ipc_endpoints {
            return Err(ResourceError::EndpointQuotaExceeded);
        }
        let next_global = self
            .global_used
            .ipc_endpoints_used
            .checked_add(1)
            .ok_or(ResourceError::GlobalEndpointsExhausted)?;
        if next_global > self.global_budget.total_ipc_endpoints {
            return Err(ResourceError::GlobalEndpointsExhausted);
        }
        entry.usage.ipc_endpoints_used = next_prog;
        self.global_used.ipc_endpoints_used = next_global;
        Ok(next_prog)
    }

    pub fn release_ipc_endpoint(&mut self, id: ProgramInstanceId) -> Result<u32, ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_prog = entry
            .usage
            .ipc_endpoints_used
            .checked_sub(1)
            .ok_or(ResourceError::Underflow)?;
        let next_global = self
            .global_used
            .ipc_endpoints_used
            .checked_sub(1)
            .ok_or(ResourceError::Underflow)?;
        entry.usage.ipc_endpoints_used = next_prog;
        self.global_used.ipc_endpoints_used = next_global;
        Ok(next_prog)
    }

    /// Admits one service-lent page (e.g. GPU/display shared page) for `id`.
    pub fn admit_service_loan(&mut self, id: ProgramInstanceId) -> Result<u32, ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_prog = entry
            .usage
            .service_loans_used
            .checked_add(1)
            .ok_or(ResourceError::ServiceLoanQuotaExceeded)?;
        if next_prog > entry.policy.max_service_loans {
            return Err(ResourceError::ServiceLoanQuotaExceeded);
        }
        let next_global = self
            .global_used
            .service_loans_used
            .checked_add(1)
            .ok_or(ResourceError::GlobalServiceLoansExhausted)?;
        if next_global > self.global_budget.total_service_loans {
            return Err(ResourceError::GlobalServiceLoansExhausted);
        }
        entry.usage.service_loans_used = next_prog;
        self.global_used.service_loans_used = next_global;
        Ok(next_prog)
    }

    pub fn release_service_loan(&mut self, id: ProgramInstanceId) -> Result<u32, ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        let next_prog = entry
            .usage
            .service_loans_used
            .checked_sub(1)
            .ok_or(ResourceError::Underflow)?;
        let next_global = self
            .global_used
            .service_loans_used
            .checked_sub(1)
            .ok_or(ResourceError::Underflow)?;
        entry.usage.service_loans_used = next_prog;
        self.global_used.service_loans_used = next_global;
        Ok(next_prog)
    }

    /// Evaluates per-app network access policy (`#1187`).
    pub fn check_network(
        &self,
        id: ProgramInstanceId,
        is_local: bool,
    ) -> Result<(), ResourceError> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        match entry.policy.network {
            NetworkPolicy::Allowed => Ok(()),
            NetworkPolicy::LocalOnly if is_local => Ok(()),
            NetworkPolicy::LocalOnly | NetworkPolicy::Denied => Err(ResourceError::NetworkDenied),
        }
    }

    pub fn set_network_policy(
        &mut self,
        id: ProgramInstanceId,
        policy: NetworkPolicy,
    ) -> Result<(), ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        entry.policy.network = policy;
        Ok(())
    }

    /// Queries the H2 GPU preference (`#1172`) for `id`.
    pub fn gpu_preference(&self, id: ProgramInstanceId) -> Result<GpuPreference, ResourceError> {
        self.entries
            .iter()
            .find(|e| e.id == id)
            .map(|e| e.policy.gpu)
            .ok_or(ResourceError::NotRegistered)
    }

    pub fn set_gpu_preference(
        &mut self,
        id: ProgramInstanceId,
        pref: GpuPreference,
    ) -> Result<(), ResourceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(ResourceError::NotRegistered)?;
        entry.policy.gpu = pref;
        Ok(())
    }

    /// Reclaims every frame, surface, endpoint, and service loan held by `id`.
    ///
    /// Idempotent: calling twice for the same `id` returns `ReclaimReceipt { reclaimed: false, .. }`
    /// without double-subtracting global counters.
    pub fn reclaim_on_exit(&mut self, id: ProgramInstanceId) -> ReclaimReceipt {
        let Some(pos) = self.entries.iter().position(|e| e.id == id) else {
            return ReclaimReceipt::default();
        };
        let entry = self.entries.swap_remove(pos);
        let u = entry.usage;

        self.global_used.frames_used -= u.frames_used;
        self.global_used.surfaces_used -= u.surfaces_used;
        self.global_used.ipc_endpoints_used -= u.ipc_endpoints_used;
        self.global_used.service_loans_used -= u.service_loans_used;

        ReclaimReceipt {
            reclaimed: true,
            frames_reclaimed: u.frames_used,
            denim_packed_discarded: u.denim_packed_frames,
            surfaces_reclaimed: u.surfaces_used,
            ipc_endpoints_reclaimed: u.ipc_endpoints_used,
            service_loans_reclaimed: u.service_loans_used,
        }
    }
}
