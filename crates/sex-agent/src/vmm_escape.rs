// SPDX-License-Identifier: GPL-3.0-only
//! `drag-vmm` DeepFreeze microVM lifecycle controller: on-demand wake on
//! HTTP/TCP hit for XMeta, Dresby staging, or legacy Linux workloads,
//! idle timer -> `Denim DeepFreeze` hibernate, and healthcheck status.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::json_escape;

/// Workload class running inside a `drag-vmm` microVM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VmWorkload {
    XMeta,
    DresbyStaging,
    LegacyLinux,
    Custom(String),
}

impl VmWorkload {
    pub fn as_str(&self) -> &str {
        match self {
            Self::XMeta => "xmeta",
            Self::DresbyStaging => "dresby-staging",
            Self::LegacyLinux => "legacy-linux",
            Self::Custom(s) => s.as_str(),
        }
    }
}

/// Lifecycle state of a `drag-vmm` microVM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmState {
    DeepFrozen,
    Waking,
    Running,
    Freezing,
    Unhealthy,
    Stopped,
}

impl VmState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeepFrozen => "deep-frozen",
            Self::Waking => "waking",
            Self::Running => "running",
            Self::Freezing => "freezing",
            Self::Unhealthy => "unhealthy",
            Self::Stopped => "stopped",
        }
    }
}

/// Healthcheck probe result for a microVM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HealthStatus {
    Unknown,
    Healthy { latency_ms: u32, checked_ms: u64 },
    Degraded { reason: String, checked_ms: u64 },
    Unreachable { checked_ms: u64 },
}

impl HealthStatus {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Healthy { .. } => "healthy",
            Self::Degraded { .. } => "degraded",
            Self::Unreachable { .. } => "unreachable",
        }
    }
}

/// Denim DeepFreeze page compression & wake telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FreezeStats {
    pub frozen_pages: u64,
    pub compressed_bytes: u64,
    pub wake_count: u64,
    pub freeze_count: u64,
    pub last_wake_ms: Option<u64>,
    pub last_freeze_ms: Option<u64>,
}

/// Static specification of a managed `drag-vmm` microVM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicroVmSpec {
    pub id: String,
    pub name: String,
    pub workload: VmWorkload,
    pub listen_host: String,
    pub listen_port: u16,
    pub memory_mb: u32,
    pub vcpus: u8,
    pub idle_timeout_ms: u64,
}

/// Runtime instance of a managed `drag-vmm` microVM.
#[derive(Clone, Debug)]
pub struct MicroVm {
    pub spec: MicroVmSpec,
    pub state: VmState,
    pub health: HealthStatus,
    pub last_hit_ms: u64,
    pub total_hits: u64,
    pub freeze_stats: FreezeStats,
}

/// Outcome of an HTTP/TCP traffic hit against a microVM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WakeAction {
    AlreadyRunning,
    WokeFromDeepFreeze { estimated_wake_ms: u32 },
    BootedCold { estimated_wake_ms: u32 },
}

/// Errors from the `drag-vmm` DeepFreeze controller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VmmError {
    VmNotFound,
}

/// `drag-vmm` DeepFreeze microVM lifecycle controller.
#[derive(Clone, Debug, Default)]
pub struct VmmEscapeController {
    vms: BTreeMap<String, MicroVm>,
}

impl VmmEscapeController {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a microVM, starting in `initial_state` (commonly `VmState::DeepFrozen`).
    pub fn register_vm(&mut self, spec: MicroVmSpec, initial_state: VmState, now_ms: u64) {
        let mut freeze_stats = FreezeStats::default();
        if initial_state == VmState::DeepFrozen {
            let pages = (spec.memory_mb as u64) * 256; // 4 KiB pages
            freeze_stats.frozen_pages = pages;
            // Typical Denim LZ4+Zero+Fill compression yields ~4:1 reduction.
            freeze_stats.compressed_bytes = (pages * 4096) / 4;
            freeze_stats.freeze_count = 1;
            freeze_stats.last_freeze_ms = Some(now_ms);
        }
        let id = spec.id.clone();
        self.vms.insert(
            id,
            MicroVm {
                spec,
                state: initial_state,
                health: HealthStatus::Unknown,
                last_hit_ms: now_ms,
                total_hits: 0,
                freeze_stats,
            },
        );
    }

    /// Handles an incoming HTTP/TCP hit for a specific VM ID, waking it from `Denim DeepFreeze` if needed.
    pub fn on_traffic_hit(&mut self, vm_id: &str, now_ms: u64) -> Result<WakeAction, VmmError> {
        let vm = self.vms.get_mut(vm_id).ok_or(VmmError::VmNotFound)?;
        vm.last_hit_ms = now_ms;
        vm.total_hits += 1;

        match vm.state {
            VmState::Running => Ok(WakeAction::AlreadyRunning),
            VmState::DeepFrozen | VmState::Freezing => {
                vm.state = VmState::Running;
                vm.freeze_stats.wake_count += 1;
                vm.freeze_stats.last_wake_ms = Some(now_ms);
                vm.freeze_stats.frozen_pages = 0;
                vm.freeze_stats.compressed_bytes = 0;
                vm.health = HealthStatus::Healthy {
                    latency_ms: 18,
                    checked_ms: now_ms,
                };
                Ok(WakeAction::WokeFromDeepFreeze {
                    estimated_wake_ms: 35,
                })
            }
            VmState::Stopped | VmState::Unhealthy | VmState::Waking => {
                vm.state = VmState::Running;
                vm.freeze_stats.wake_count += 1;
                vm.freeze_stats.last_wake_ms = Some(now_ms);
                vm.health = HealthStatus::Healthy {
                    latency_ms: 45,
                    checked_ms: now_ms,
                };
                Ok(WakeAction::BootedCold {
                    estimated_wake_ms: 180,
                })
            }
        }
    }

    /// Resolves a microVM by incoming HTTP `Host` header or TCP `port` and wakes it on demand.
    pub fn on_endpoint_hit(
        &mut self,
        host: &str,
        port: u16,
        now_ms: u64,
    ) -> Result<(String, WakeAction), VmmError> {
        let vm_id = self
            .vms
            .values()
            .find(|v| v.spec.listen_host == host || v.spec.listen_port == port)
            .map(|v| v.spec.id.clone())
            .ok_or(VmmError::VmNotFound)?;
        let action = self.on_traffic_hit(&vm_id, now_ms)?;
        Ok((vm_id, action))
    }

    /// Explicitly hibernates a microVM into `Denim DeepFreeze`.
    pub fn deep_freeze(&mut self, vm_id: &str, now_ms: u64) -> Result<(), VmmError> {
        let vm = self.vms.get_mut(vm_id).ok_or(VmmError::VmNotFound)?;
        let pages = (vm.spec.memory_mb as u64) * 256;
        vm.state = VmState::DeepFrozen;
        vm.freeze_stats.frozen_pages = pages;
        vm.freeze_stats.compressed_bytes = (pages * 4096) / 4;
        vm.freeze_stats.freeze_count += 1;
        vm.freeze_stats.last_freeze_ms = Some(now_ms);
        Ok(())
    }

    /// Sweeps all `Running` microVMs and transitions idle ones into `Denim DeepFreeze`.
    /// Returns the IDs of VMs that were frozen during this tick.
    pub fn tick_idle_timers(&mut self, now_ms: u64) -> Vec<String> {
        let mut to_freeze = Vec::new();
        for (id, vm) in &self.vms {
            if vm.state == VmState::Running
                && now_ms.saturating_sub(vm.last_hit_ms) >= vm.spec.idle_timeout_ms
            {
                to_freeze.push(id.clone());
            }
        }
        for id in &to_freeze {
            let _ = self.deep_freeze(id, now_ms);
        }
        to_freeze
    }

    /// Records a healthcheck probe result; marks VM `Unhealthy` if unreachable.
    pub fn record_healthcheck(
        &mut self,
        vm_id: &str,
        status: HealthStatus,
    ) -> Result<(), VmmError> {
        let vm = self.vms.get_mut(vm_id).ok_or(VmmError::VmNotFound)?;
        if matches!(status, HealthStatus::Unreachable { .. }) && vm.state == VmState::Running {
            vm.state = VmState::Unhealthy;
        }
        vm.health = status;
        Ok(())
    }

    pub fn get(&self, vm_id: &str) -> Option<&MicroVm> {
        self.vms.get(vm_id)
    }

    pub fn running_count(&self) -> usize {
        self.vms
            .values()
            .filter(|v| v.state == VmState::Running)
            .count()
    }

    pub fn frozen_count(&self) -> usize {
        self.vms
            .values()
            .filter(|v| v.state == VmState::DeepFrozen)
            .count()
    }

    pub fn to_json(&self) -> String {
        let mut out = format!(
            "{{\"running\":{},\"deep_frozen\":{},\"vms\":[",
            self.running_count(),
            self.frozen_count()
        );
        for (i, v) in self.vms.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"id\":\"{}\",\"name\":\"{}\",\"workload\":\"{}\",\"host\":\"{}\",\"port\":{},\"memory_mb\":{},\"vcpus\":{},\"state\":\"{}\",\"health\":\"{}\",\"hits\":{},\"frozen_pages\":{},\"compressed_kb\":{},\"wakes\":{},\"freezes\":{}}}",
                json_escape(&v.spec.id),
                json_escape(&v.spec.name),
                json_escape(v.spec.workload.as_str()),
                json_escape(&v.spec.listen_host),
                v.spec.listen_port,
                v.spec.memory_mb,
                v.spec.vcpus,
                v.state.as_str(),
                v.health.as_str(),
                v.total_hits,
                v.freeze_stats.frozen_pages,
                v.freeze_stats.compressed_bytes / 1024,
                v.freeze_stats.wake_count,
                v.freeze_stats.freeze_count
            ));
        }
        out.push_str("]}");
        out
    }
}
