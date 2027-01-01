// SPDX-License-Identifier: GPL-3.0-only
//! `drag-vmm` DeepFreeze microVM lifecycle controller: on-demand wake on
//! HTTP/TCP hit for XMeta, Dresby staging, or legacy Linux workloads,
//! idle timer -> `Denim DeepFreeze` hibernate, and healthcheck status.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use crate::{push_json_escaped, push_u16, push_u32, push_u64, push_u8, push_usize};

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
    by_host: BTreeMap<String, BTreeSet<String>>,
    by_port: BTreeMap<u16, BTreeSet<String>>,
    /// `(effective_idle_deadline_ms, vm_id)` for all `VmState::Running` VMs whose
    /// idle timeout is reachable within `u64::MAX`.
    running_deadlines: BTreeSet<(u64, String)>,
    running_vms: usize,
    frozen_vms: usize,
}

impl VmmEscapeController {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn effective_deadline(last_hit_ms: u64, idle_timeout_ms: u64) -> Option<u64> {
        if idle_timeout_ms == 0 {
            Some(0)
        } else {
            last_hit_ms.checked_add(idle_timeout_ms)
        }
    }

    fn remove_endpoint_index(&mut self, host: &str, port: u16, id: &str) {
        if let Some(set) = self.by_host.get_mut(host) {
            set.remove(id);
            if set.is_empty() {
                self.by_host.remove(host);
            }
        }
        if let Some(set) = self.by_port.get_mut(&port) {
            set.remove(id);
            if set.is_empty() {
                self.by_port.remove(&port);
            }
        }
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
        let host = spec.listen_host.clone();
        let port = spec.listen_port;
        let idle_timeout_ms = spec.idle_timeout_ms;

        if let Some(old) = self.vms.insert(
            id.clone(),
            MicroVm {
                spec,
                state: initial_state,
                health: HealthStatus::Unknown,
                last_hit_ms: now_ms,
                total_hits: 0,
                freeze_stats,
            },
        ) {
            self.remove_endpoint_index(&old.spec.listen_host, old.spec.listen_port, &old.spec.id);
            if old.state == VmState::Running {
                self.running_vms = self.running_vms.saturating_sub(1);
                if let Some(d) = Self::effective_deadline(old.last_hit_ms, old.spec.idle_timeout_ms) {
                    self.running_deadlines.remove(&(d, old.spec.id));
                }
            } else if old.state == VmState::DeepFrozen {
                self.frozen_vms = self.frozen_vms.saturating_sub(1);
            }
        }

        self.by_host.entry(host).or_default().insert(id.clone());
        self.by_port.entry(port).or_default().insert(id.clone());

        if initial_state == VmState::Running {
            self.running_vms += 1;
            if let Some(d) = Self::effective_deadline(now_ms, idle_timeout_ms) {
                self.running_deadlines.insert((d, id));
            }
        } else if initial_state == VmState::DeepFrozen {
            self.frozen_vms += 1;
        }
    }

    /// Handles an incoming HTTP/TCP hit for a specific VM ID, waking it from `Denim DeepFreeze` if needed.
    pub fn on_traffic_hit(&mut self, vm_id: &str, now_ms: u64) -> Result<WakeAction, VmmError> {
        let (old_state, old_deadline, new_deadline, action) = {
            let vm = self.vms.get_mut(vm_id).ok_or(VmmError::VmNotFound)?;
            let old_state = vm.state;
            let old_deadline = if old_state == VmState::Running {
                Self::effective_deadline(vm.last_hit_ms, vm.spec.idle_timeout_ms)
            } else {
                None
            };
            let new_deadline = Self::effective_deadline(now_ms, vm.spec.idle_timeout_ms);
            vm.last_hit_ms = now_ms;
            vm.total_hits += 1;

            let action = match vm.state {
                VmState::Running => WakeAction::AlreadyRunning,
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
                    WakeAction::WokeFromDeepFreeze {
                        estimated_wake_ms: 35,
                    }
                }
                VmState::Stopped | VmState::Unhealthy | VmState::Waking => {
                    vm.state = VmState::Running;
                    vm.freeze_stats.wake_count += 1;
                    vm.freeze_stats.last_wake_ms = Some(now_ms);
                    vm.health = HealthStatus::Healthy {
                        latency_ms: 45,
                        checked_ms: now_ms,
                    };
                    WakeAction::BootedCold {
                        estimated_wake_ms: 180,
                    }
                }
            };
            (old_state, old_deadline, new_deadline, action)
        };

        if old_state != VmState::Running {
            if old_state == VmState::DeepFrozen {
                self.frozen_vms = self.frozen_vms.saturating_sub(1);
            }
            self.running_vms += 1;
        }
        if old_deadline != new_deadline {
            let owned_id = String::from(vm_id);
            if let Some(d) = old_deadline {
                self.running_deadlines.remove(&(d, owned_id.clone()));
            }
            if let Some(d) = new_deadline {
                self.running_deadlines.insert((d, owned_id));
            }
        }
        Ok(action)
    }

    /// Resolves a microVM by incoming HTTP `Host` header or TCP `port` and wakes it on demand.
    pub fn on_endpoint_hit(
        &mut self,
        host: &str,
        port: u16,
        now_ms: u64,
    ) -> Result<(String, WakeAction), VmmError> {
        let host_best = self.by_host.get(host).and_then(|s| s.first());
        let port_best = self.by_port.get(&port).and_then(|s| s.first());
        let vm_id = match (host_best, port_best) {
            (Some(h), Some(p)) => {
                if h <= p {
                    h.clone()
                } else {
                    p.clone()
                }
            }
            (Some(h), None) => h.clone(),
            (None, Some(p)) => p.clone(),
            (None, None) => return Err(VmmError::VmNotFound),
        };
        let action = self.on_traffic_hit(&vm_id, now_ms)?;
        Ok((vm_id, action))
    }

    /// Explicitly hibernates a microVM into `Denim DeepFreeze`.
    pub fn deep_freeze(&mut self, vm_id: &str, now_ms: u64) -> Result<(), VmmError> {
        let (old_state, old_deadline) = {
            let vm = self.vms.get_mut(vm_id).ok_or(VmmError::VmNotFound)?;
            let old_state = vm.state;
            let old_deadline = if old_state == VmState::Running {
                Self::effective_deadline(vm.last_hit_ms, vm.spec.idle_timeout_ms)
            } else {
                None
            };
            let pages = (vm.spec.memory_mb as u64) * 256;
            vm.state = VmState::DeepFrozen;
            vm.freeze_stats.frozen_pages = pages;
            vm.freeze_stats.compressed_bytes = (pages * 4096) / 4;
            vm.freeze_stats.freeze_count += 1;
            vm.freeze_stats.last_freeze_ms = Some(now_ms);
            (old_state, old_deadline)
        };
        if old_state == VmState::Running {
            self.running_vms = self.running_vms.saturating_sub(1);
            if let Some(d) = old_deadline {
                self.running_deadlines.remove(&(d, String::from(vm_id)));
            }
        }
        if old_state != VmState::DeepFrozen {
            self.frozen_vms += 1;
        }
        Ok(())
    }

    /// Sweeps all `Running` microVMs and transitions idle ones into `Denim DeepFreeze`.
    /// Returns the IDs of VMs that were frozen during this tick.
    pub fn tick_idle_timers(&mut self, now_ms: u64) -> Vec<String> {
        let mut to_freeze = Vec::new();
        while let Some((deadline, _)) = self.running_deadlines.first() {
            if *deadline > now_ms {
                break;
            }
            if let Some((_, id)) = self.running_deadlines.pop_first() {
                to_freeze.push(id);
            }
        }
        if to_freeze.len() > 1 {
            to_freeze.sort_unstable();
        }
        for id in &to_freeze {
            if let Some(vm) = self.vms.get_mut(id) {
                let pages = (vm.spec.memory_mb as u64) * 256;
                vm.state = VmState::DeepFrozen;
                vm.freeze_stats.frozen_pages = pages;
                vm.freeze_stats.compressed_bytes = (pages * 4096) / 4;
                vm.freeze_stats.freeze_count += 1;
                vm.freeze_stats.last_freeze_ms = Some(now_ms);
                self.running_vms = self.running_vms.saturating_sub(1);
                self.frozen_vms += 1;
            }
        }
        to_freeze
    }

    /// Records a healthcheck probe result; marks VM `Unhealthy` if unreachable.
    pub fn record_healthcheck(
        &mut self,
        vm_id: &str,
        status: HealthStatus,
    ) -> Result<(), VmmError> {
        let remove_deadline = {
            let vm = self.vms.get_mut(vm_id).ok_or(VmmError::VmNotFound)?;
            let dead = if matches!(status, HealthStatus::Unreachable { .. })
                && vm.state == VmState::Running
            {
                vm.state = VmState::Unhealthy;
                Some(Self::effective_deadline(vm.last_hit_ms, vm.spec.idle_timeout_ms))
            } else {
                None
            };
            vm.health = status;
            dead
        };
        if let Some(maybe_d) = remove_deadline {
            self.running_vms = self.running_vms.saturating_sub(1);
            if let Some(d) = maybe_d {
                self.running_deadlines.remove(&(d, String::from(vm_id)));
            }
        }
        Ok(())
    }

    pub fn get(&self, vm_id: &str) -> Option<&MicroVm> {
        self.vms.get(vm_id)
    }

    pub fn running_count(&self) -> usize {
        self.running_vms
    }

    pub fn frozen_count(&self) -> usize {
        self.frozen_vms
    }

    pub(crate) fn estimated_json_len(&self) -> usize {
        48 + self.vms.len() * 256
    }

    pub(crate) fn write_json(&self, out: &mut String) {
        out.push_str("{\"running\":");
        push_usize(out, self.running_vms);
        out.push_str(",\"deep_frozen\":");
        push_usize(out, self.frozen_vms);
        out.push_str(",\"vms\":[");
        for (i, v) in self.vms.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":\"");
            push_json_escaped(out, &v.spec.id);
            out.push_str("\",\"name\":\"");
            push_json_escaped(out, &v.spec.name);
            out.push_str("\",\"workload\":\"");
            push_json_escaped(out, v.spec.workload.as_str());
            out.push_str("\",\"host\":\"");
            push_json_escaped(out, &v.spec.listen_host);
            out.push_str("\",\"port\":");
            push_u16(out, v.spec.listen_port);
            out.push_str(",\"memory_mb\":");
            push_u32(out, v.spec.memory_mb);
            out.push_str(",\"vcpus\":");
            push_u8(out, v.spec.vcpus);
            out.push_str(",\"state\":\"");
            out.push_str(v.state.as_str());
            out.push_str("\",\"health\":\"");
            out.push_str(v.health.as_str());
            out.push_str("\",\"hits\":");
            push_u64(out, v.total_hits);
            out.push_str(",\"frozen_pages\":");
            push_u64(out, v.freeze_stats.frozen_pages);
            out.push_str(",\"compressed_kb\":");
            push_u64(out, v.freeze_stats.compressed_bytes / 1024);
            out.push_str(",\"wakes\":");
            push_u64(out, v.freeze_stats.wake_count);
            out.push_str(",\"freezes\":");
            push_u64(out, v.freeze_stats.freeze_count);
            out.push('}');
        }
        out.push_str("]}");
    }

    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(self.estimated_json_len());
        self.write_json(&mut out);
        out
    }
}
