//! SexOS Zero-Container Capability Pod Orchestrator (`sex-pod`).
//!
//! A SexOS Pod is a native hardware PKU protection domain (`1..=15`) paired with a
//! generation-tagged capability bundle, explicit port allowlist (default deny), and
//! read-only VFS mount table.
//!
//! Canonical lifecycle verbs: `graft`, `prune`, `hotswap`, `Reboot`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Architectural page size in bytes (4 KiB).
pub const PAGE_SIZE_BYTES: u64 = 4_096;

/// Strict exclusive binary ceiling for `NanoAppliance` pods (2 MiB = 2,097,152 bytes).
/// A NanoAppliance pod binary must be strictly `< NANO_MAX_BINARY_BYTES` (sub-2 MiB).
pub const NANO_MAX_BINARY_BYTES: u64 = 2 * 1024 * 1024;

/// Strict per-pod bounded RAM ceiling for `NanoAppliance` (4,096 pages = 16 MiB).
pub const NANO_MAX_POD_MEMORY_PAGES: u32 = 4_096;

/// Strict host-wide RAM ceiling for `NanoAppliance` (16,384 pages = 64 MiB).
pub const NANO_MAX_TOTAL_MEMORY_PAGES: u32 = 16_384;

/// Maximum concurrent pods on `NanoAppliance`.
pub const NANO_MAX_PODS: usize = 8;

/// Maximum listening ports per `NanoAppliance` pod.
pub const NANO_MAX_PORTS_PER_POD: usize = 4;

/// Maximum read-only VFS mounts per `NanoAppliance` pod.
pub const NANO_MAX_RO_MOUNTS_PER_POD: usize = 8;

/// Exclusive binary ceiling for `ServerHeadless` pods (256 MiB).
pub const SERVER_MAX_BINARY_BYTES: u64 = 256 * 1024 * 1024;

/// Per-pod RAM ceiling for `ServerHeadless` (1,048,576 pages = 4 GiB).
pub const SERVER_MAX_POD_MEMORY_PAGES: u32 = 1_048_576;

/// Host-wide RAM ceiling for `ServerHeadless` (4,194,304 pages = 16 GiB).
pub const SERVER_MAX_TOTAL_MEMORY_PAGES: u32 = 4_194_304;

/// Maximum concurrent pods on `ServerHeadless` (bounded by hardware PKU keys `1..=15`).
pub const SERVER_MAX_PODS: usize = 15;

/// Maximum listening ports per `ServerHeadless` pod.
pub const SERVER_MAX_PORTS_PER_POD: usize = 32;

/// Maximum read-only VFS mounts per `ServerHeadless` pod.
pub const SERVER_MAX_RO_MOUNTS_PER_POD: usize = 64;

/// Lowest assignable hardware PKU key (key `0` is reserved for the kernel domain).
pub const PKU_KEY_MIN: u8 = 1;

/// Highest assignable hardware PKU key on x86-64.
pub const PKU_KEY_MAX: u8 = 15;

/// Strict exclusive quiesce budget for zero-downtime live `hotswap` in microseconds (`< 4_000 us`).
pub const MAX_HOTSWAP_QUIESCE_US: u64 = 4_000;

/// Minimum allowed health-probe interval in milliseconds.
pub const MIN_HEALTH_INTERVAL_MS: u64 = 50;

/// Base exponential backoff delay on pod crash in milliseconds.
pub const DEFAULT_BACKOFF_BASE_MS: u64 = 250;

/// Maximum exponential backoff cap in milliseconds (30 seconds).
pub const DEFAULT_BACKOFF_MAX_MS: u64 = 30_000;

/// Consecutive crashes required to enter `PodState::CrashLoopBackoff`.
pub const CRASH_LOOP_THRESHOLD: u32 = 5;

/// Canonical SexOS lifecycle vocabulary.
pub const CANONICAL_VERBS: &[&str] = &["graft", "prune", "hotswap", "Reboot"];

/// Non-canonical legacy terms forbidden in SexOS pod telemetry and status output.
pub const FORBIDDEN_LEGACY_TERMS: &[&str] = &[
    "docker",
    "kubernetes",
    "cgroup",
    "overlayfs",
    "container",
    "install",
    "uninstall",
];

/// Capability bit definitions for SexOS pods.
pub mod cap {
    /// Bind explicitly allowlisted listening ports.
    pub const NET_BIND: u64 = 1 << 0;
    /// Read from explicitly mounted read-only VFS trees.
    pub const VFS_READ: u64 = 1 << 1;
    /// Send IPC messages over granted channels.
    pub const IPC_SEND: u64 = 1 << 2;
    /// Receive IPC messages over granted channels.
    pub const IPC_RECV: u64 = 1 << 3;
    /// Arm bounded timer wakeups.
    pub const TIMER_WAKE: u64 = 1 << 4;
    /// Emit structured telemetry frames.
    pub const TELEMETRY_EMIT: u64 = 1 << 5;
    /// Access hardware cryptographic acceleration queues.
    pub const CRYPTO_ACCEL: u64 = 1 << 6;
    /// Serialize/deserialize live `hotswap` state capsules.
    pub const HOTSWAP_STATE: u64 = 1 << 7;
    /// Request a coordinated system `Reboot` (ServerHeadless privileged capability).
    pub const REBOOT_SIGNAL: u64 = 1 << 8;
    /// Read host-wide pod audit streams (ServerHeadless privileged capability).
    pub const ADMIN_AUDIT: u64 = 1 << 9;

    /// Capability ceiling permitted for `NanoAppliance` pods.
    pub const NANO_ALLOWED_MASK: u64 =
        NET_BIND | VFS_READ | IPC_SEND | IPC_RECV | TIMER_WAKE | TELEMETRY_EMIT | CRYPTO_ACCEL | HOTSWAP_STATE;

    /// Capability ceiling permitted for `ServerHeadless` pods.
    pub const SERVER_ALLOWED_MASK: u64 = NANO_ALLOWED_MASK | REBOOT_SIGNAL | ADMIN_AUDIT;
}

/// Target SexOS deployment edition with hard compile-time resource ceilings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PodEdition {
    /// Headless multi-pod server edition.
    ServerHeadless,
    /// Sub-2 MiB minimal appliance edition with strict bounded RAM.
    NanoAppliance,
}

/// Hard edition ceilings enforced on every `graft` and `hotswap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditionLimits {
    /// Strict exclusive upper bound on pod binary size in bytes (`binary_bytes < max_binary_bytes_exclusive`).
    pub max_binary_bytes_exclusive: u64,
    /// Maximum 4 KiB memory pages a single pod may claim.
    pub max_pod_memory_pages: u32,
    /// Maximum aggregate 4 KiB memory pages across all active pods in this edition.
    pub max_total_memory_pages: u32,
    /// Maximum concurrently grafted pods.
    pub max_pods: usize,
    /// Maximum listening ports in a single pod's allowlist.
    pub max_ports_per_pod: usize,
    /// Maximum read-only VFS mount points per pod.
    pub max_ro_mounts_per_pod: usize,
    /// Bitmask of capabilities permitted on this edition.
    pub allowed_capabilities_mask: u64,
}

impl PodEdition {
    /// Returns the hard resource and capability ceilings for this edition.
    pub const fn limits(self) -> EditionLimits {
        match self {
            PodEdition::ServerHeadless => EditionLimits {
                max_binary_bytes_exclusive: SERVER_MAX_BINARY_BYTES,
                max_pod_memory_pages: SERVER_MAX_POD_MEMORY_PAGES,
                max_total_memory_pages: SERVER_MAX_TOTAL_MEMORY_PAGES,
                max_pods: SERVER_MAX_PODS,
                max_ports_per_pod: SERVER_MAX_PORTS_PER_POD,
                max_ro_mounts_per_pod: SERVER_MAX_RO_MOUNTS_PER_POD,
                allowed_capabilities_mask: cap::SERVER_ALLOWED_MASK,
            },
            PodEdition::NanoAppliance => EditionLimits {
                max_binary_bytes_exclusive: NANO_MAX_BINARY_BYTES,
                max_pod_memory_pages: NANO_MAX_POD_MEMORY_PAGES,
                max_total_memory_pages: NANO_MAX_TOTAL_MEMORY_PAGES,
                max_pods: NANO_MAX_PODS,
                max_ports_per_pod: NANO_MAX_PORTS_PER_POD,
                max_ro_mounts_per_pod: NANO_MAX_RO_MOUNTS_PER_POD,
                allowed_capabilities_mask: cap::NANO_ALLOWED_MASK,
            },
        }
    }

    /// Canonical display label for this edition.
    pub const fn label(self) -> &'static str {
        match self {
            PodEdition::ServerHeadless => "ServerHeadless",
            PodEdition::NanoAppliance => "NanoAppliance",
        }
    }
}

/// CPU scheduling class assigned to a pod's execution threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuClass {
    Realtime,
    Normal,
    Efficiency,
}

/// Restart supervision policy applied after pod exit or fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RestartPolicy {
    Always,
    OnFailure,
    Never,
}

/// Declarative specification for grafting or hotswapping a SexOS Pod.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PodSpec {
    pub pod_id: u64,
    pub name: String,
    pub edition: PodEdition,
    pub binary_bytes: u64,
    pub memory_quota_pages: u32,
    pub cpu_class: CpuClass,
    /// Explicit listening port allowlist (default deny for all unlisted ports).
    pub allowed_ports: Vec<u16>,
    /// Read-only VFS mount paths exposed to the pod.
    pub ro_vfs_mounts: Vec<String>,
    pub restart_policy: RestartPolicy,
    pub health_interval_ms: u64,
    pub capability_mask: u64,
}

/// Generation-tagged capability handle + hardware PKU key (`1..=15`) for an active pod.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PodHandle {
    pub pod_id: u64,
    pub generation: u64,
    pub pku_key: u8,
}

/// Operational lifecycle state of a grafted pod.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PodState {
    Running,
    Degraded,
    CrashLoopBackoff,
    Pruned,
}

impl PodState {
    /// Canonical status string.
    pub const fn label(self) -> &'static str {
        match self {
            PodState::Running => "running",
            PodState::Degraded => "degraded",
            PodState::CrashLoopBackoff => "crash-loop-backoff",
            PodState::Pruned => "pruned",
        }
    }
}

/// Outcome of a zero-downtime live `hotswap_pod` transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotswapOutcome {
    /// New generation passed readiness inside the `< 4_000 us` quiesce budget and committed.
    Committed {
        handle: PodHandle,
        quiesce_us: u64,
    },
    /// Readiness probe failed; previous generation restored automatically with zero dropped traffic.
    RolledBack {
        restored_handle: PodHandle,
        quiesce_us: u64,
    },
}

/// Supervision action determined after a pod crash event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrashAction {
    /// Pod will be restarted after the computed exponential backoff delay.
    RestartAfterBackoff {
        backoff_ms: u64,
        consecutive_crashes: u32,
        in_crash_loop: bool,
    },
    /// Restart policy forbids restarting this pod.
    Halted {
        consecutive_crashes: u32,
    },
}

/// Point-in-time snapshot of an individual pod's runtime status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PodStatus {
    pub handle: PodHandle,
    pub name: String,
    pub state: PodState,
    pub memory_quota_pages: u32,
    pub cpu_class: CpuClass,
    pub capability_mask: u64,
    pub consecutive_crashes: u32,
    pub total_crashes: u64,
    pub next_restart_eligible_ms: u64,
    pub last_healthy_ms: u64,
}

/// Edition-wide health and resource telemetry summary (pure integer math, `+soft-float` safe).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditionHealthSummary {
    pub edition: PodEdition,
    pub active_pods: usize,
    pub running_pods: usize,
    pub degraded_pods: usize,
    pub crash_loop_pods: usize,
    pub allocated_memory_pages: u32,
    pub total_memory_quota_pages: u32,
    /// Memory utilization in permille (`0..=1000`), computed with integer arithmetic only.
    pub memory_utilization_permille: u32,
    pub allocated_pku_keys: usize,
    pub reserved_ports: usize,
    pub total_grafts: u64,
    pub total_prunes: u64,
    pub total_hotswaps_committed: u64,
    pub total_hotswaps_rolled_back: u64,
    pub total_crashes: u64,
    pub max_observed_quiesce_us: u64,
    pub dropped_traffic_events: u64,
    /// True if critical pods are wedged and operator should schedule a coordinated `Reboot`.
    pub reboot_recommended: bool,
}

/// Errors returned by `PodOrchestrator` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PodError {
    EditionMismatch {
        orchestrator: PodEdition,
        spec: PodEdition,
    },
    InvalidPodId,
    DuplicatePodId(u64),
    EmptyPodName,
    BinarySizeExceeded {
        binary_bytes: u64,
        max_exclusive_bytes: u64,
    },
    ZeroMemoryQuota,
    PodMemoryQuotaExceeded {
        requested_pages: u32,
        max_pages: u32,
    },
    EditionMemoryQuotaExhausted {
        requested_pages: u32,
        available_pages: u32,
    },
    MaxPodsReached {
        max_pods: usize,
    },
    NoPkuKeyAvailable,
    InvalidPortZero,
    DuplicatePortInSpec(u16),
    PortConflict {
        port: u16,
        owner_pod_id: u64,
    },
    TooManyPorts {
        count: usize,
        max: usize,
    },
    TooManyRoMounts {
        count: usize,
        max: usize,
    },
    InvalidRoMountPath(String),
    InvalidHealthInterval {
        interval_ms: u64,
        min_ms: u64,
    },
    CapabilityForbiddenByEdition {
        forbidden_caps: u64,
    },
    PodNotFound(u64),
    PodIdMismatch {
        expected: u64,
        got: u64,
    },
    QuiesceBudgetExceeded {
        quiesce_us: u64,
        budget_us: u64,
    },
    CapabilityInflationDenied {
        added_caps: u64,
    },
}

impl fmt::Display for PodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PodError::EditionMismatch { orchestrator, spec } => write!(
                f,
                "graft rejected: spec edition {} does not match orchestrator edition {}",
                spec.label(),
                orchestrator.label()
            ),
            PodError::InvalidPodId => write!(f, "graft rejected: pod_id must be non-zero"),
            PodError::DuplicatePodId(id) => write!(f, "graft rejected: pod {id} is already grafted"),
            PodError::EmptyPodName => write!(f, "graft rejected: pod name must be non-empty"),
            PodError::BinarySizeExceeded {
                binary_bytes,
                max_exclusive_bytes,
            } => write!(
                f,
                "graft rejected: binary size {binary_bytes} bytes must be strictly less than {max_exclusive_bytes} bytes"
            ),
            PodError::ZeroMemoryQuota => write!(f, "graft rejected: memory_quota_pages must be non-zero"),
            PodError::PodMemoryQuotaExceeded {
                requested_pages,
                max_pages,
            } => write!(
                f,
                "graft rejected: requested {requested_pages} pages exceeds per-pod ceiling {max_pages}"
            ),
            PodError::EditionMemoryQuotaExhausted {
                requested_pages,
                available_pages,
            } => write!(
                f,
                "graft rejected: requested {requested_pages} pages exceeds available edition quota {available_pages}"
            ),
            PodError::MaxPodsReached { max_pods } => {
                write!(f, "graft rejected: edition pod limit {max_pods} reached")
            }
            PodError::NoPkuKeyAvailable => {
                write!(f, "graft rejected: all hardware PKU keys 1..=15 are in use")
            }
            PodError::InvalidPortZero => write!(f, "graft rejected: listening port 0 is forbidden"),
            PodError::DuplicatePortInSpec(port) => {
                write!(f, "graft rejected: duplicate port {port} in allowlist")
            }
            PodError::PortConflict { port, owner_pod_id } => write!(
                f,
                "graft rejected: port {port} is already owned by pod {owner_pod_id}"
            ),
            PodError::TooManyPorts { count, max } => {
                write!(f, "graft rejected: {count} ports exceeds edition limit {max}")
            }
            PodError::TooManyRoMounts { count, max } => {
                write!(f, "graft rejected: {count} read-only VFS mounts exceeds edition limit {max}")
            }
            PodError::InvalidRoMountPath(path) => {
                write!(f, "graft rejected: invalid read-only VFS mount path '{path}'")
            }
            PodError::InvalidHealthInterval { interval_ms, min_ms } => write!(
                f,
                "graft rejected: health_interval_ms {interval_ms} is below minimum {min_ms}"
            ),
            PodError::CapabilityForbiddenByEdition { forbidden_caps } => write!(
                f,
                "graft rejected: capability mask contains edition-forbidden bits {forbidden_caps:#x}"
            ),
            PodError::PodNotFound(id) => write!(f, "pod {id} not found"),
            PodError::PodIdMismatch { expected, got } => write!(
                f,
                "hotswap rejected: spec pod_id {got} does not match target pod {expected}"
            ),
            PodError::QuiesceBudgetExceeded {
                quiesce_us,
                budget_us,
            } => write!(
                f,
                "hotswap rejected: quiesce {quiesce_us} us exceeds strict < {budget_us} us budget"
            ),
            PodError::CapabilityInflationDenied { added_caps } => write!(
                f,
                "hotswap rejected: unauthorized capability inflation {added_caps:#x}"
            ),
        }
    }
}

/// Internal runtime record for a grafted pod.
#[derive(Debug, Clone)]
struct PodRecord {
    handle: PodHandle,
    spec: PodSpec,
    port_set: BTreeSet<u16>,
    state: PodState,
    consecutive_crashes: u32,
    total_crashes: u64,
    next_restart_eligible_ms: u64,
    last_healthy_ms: u64,
}

/// Zero-container native PKU capability pod orchestrator for SexOS.
#[derive(Debug, Clone)]
pub struct PodOrchestrator {
    edition: PodEdition,
    pods: BTreeMap<u64, PodRecord>,
    /// Global listening port ownership map (`port -> pod_id`).
    port_owners: BTreeMap<u16, u64>,
    /// Hardware PKU key allocation bitmap (bits `1..=15` correspond to keys `1..=15`).
    pku_in_use_mask: u16,
    /// Monotonic capability generation table keyed by `pod_id` for O(1) revocation.
    generation_table: BTreeMap<u64, u64>,
    /// Total 4 KiB pages currently allocated across active pods.
    allocated_memory_pages: u32,
    total_grafts: u64,
    total_prunes: u64,
    total_hotswaps_committed: u64,
    total_hotswaps_rolled_back: u64,
    total_crashes: u64,
    max_observed_quiesce_us: u64,
    dropped_traffic_events: u64,
}

impl PodOrchestrator {
    /// Creates a new `PodOrchestrator` bound to the given `PodEdition`.
    pub fn new(edition: PodEdition) -> Self {
        Self {
            edition,
            pods: BTreeMap::new(),
            port_owners: BTreeMap::new(),
            pku_in_use_mask: 0,
            generation_table: BTreeMap::new(),
            allocated_memory_pages: 0,
            total_grafts: 0,
            total_prunes: 0,
            total_hotswaps_committed: 0,
            total_hotswaps_rolled_back: 0,
            total_crashes: 0,
            max_observed_quiesce_us: 0,
            dropped_traffic_events: 0,
        }
    }

    /// Returns the edition enforced by this orchestrator.
    pub const fn edition(&self) -> PodEdition {
        self.edition
    }

    /// Returns the hard edition limits enforced by this orchestrator.
    pub const fn limits(&self) -> EditionLimits {
        self.edition.limits()
    }

    /// Grafts a new pod into the orchestrator after validating edition quotas,
    /// binary size ceilings, capabilities, read-only VFS mounts, and listening port exclusivity.
    ///
    /// Assigns a generation-tagged `PodHandle` and an exclusive hardware PKU key (`1..=15`).
    pub fn graft_pod(&mut self, spec: PodSpec) -> Result<PodHandle, PodError> {
        let limits = self.edition.limits();

        if spec.pod_id == 0 {
            return Err(PodError::InvalidPodId);
        }
        if self.pods.contains_key(&spec.pod_id) {
            return Err(PodError::DuplicatePodId(spec.pod_id));
        }
        if self.pods.len() >= limits.max_pods {
            return Err(PodError::MaxPodsReached {
                max_pods: limits.max_pods,
            });
        }

        let port_set = self.validate_spec(&spec, None)?;

        let available_pages = limits
            .max_total_memory_pages
            .saturating_sub(self.allocated_memory_pages);
        if spec.memory_quota_pages > available_pages {
            return Err(PodError::EditionMemoryQuotaExhausted {
                requested_pages: spec.memory_quota_pages,
                available_pages,
            });
        }

        let pku_key = self.allocate_pku_key().ok_or(PodError::NoPkuKeyAvailable)?;
        let generation = self.bump_generation(spec.pod_id);
        let handle = PodHandle {
            pod_id: spec.pod_id,
            generation,
            pku_key,
        };

        for &port in &port_set {
            self.port_owners.insert(port, spec.pod_id);
        }
        self.allocated_memory_pages = self
            .allocated_memory_pages
            .saturating_add(spec.memory_quota_pages);
        self.total_grafts = self.total_grafts.saturating_add(1);

        let record = PodRecord {
            handle,
            spec,
            port_set,
            state: PodState::Running,
            consecutive_crashes: 0,
            total_crashes: 0,
            next_restart_eligible_ms: 0,
            last_healthy_ms: 0,
        };
        self.pods.insert(handle.pod_id, record);

        Ok(handle)
    }

    /// Performs a zero-downtime live rolling `hotswap` of an existing pod.
    ///
    /// Enforces:
    /// - strict `< 4_000 us` quiesce budget,
    /// - zero capability inflation (`(new_spec.capability_mask & !old_spec.capability_mask) == 0`),
    /// - all edition resource, binary size, and port exclusivity invariants.
    ///
    /// If `readiness_ok == false`, automatically rolls back to the previous generation
    /// with zero dropped traffic.
    pub fn hotswap_pod(
        &mut self,
        pod_id: u64,
        new_spec: PodSpec,
        quiesce_us: u64,
        readiness_ok: bool,
    ) -> Result<HotswapOutcome, PodError> {
        self.hotswap_pod_with_auth(pod_id, new_spec, quiesce_us, readiness_ok, false)
    }

    /// Performs a live rolling `hotswap` with an explicit authorization flag for capability escalation.
    pub fn hotswap_pod_with_auth(
        &mut self,
        pod_id: u64,
        new_spec: PodSpec,
        quiesce_us: u64,
        readiness_ok: bool,
        allow_capability_escalation: bool,
    ) -> Result<HotswapOutcome, PodError> {
        if new_spec.pod_id != pod_id {
            return Err(PodError::PodIdMismatch {
                expected: pod_id,
                got: new_spec.pod_id,
            });
        }
        if quiesce_us >= MAX_HOTSWAP_QUIESCE_US {
            return Err(PodError::QuiesceBudgetExceeded {
                quiesce_us,
                budget_us: MAX_HOTSWAP_QUIESCE_US,
            });
        }

        let (old_handle, old_pages, old_caps, old_ports) = {
            let existing = self.pods.get(&pod_id).ok_or(PodError::PodNotFound(pod_id))?;
            (
                existing.handle,
                existing.spec.memory_quota_pages,
                existing.spec.capability_mask,
                existing.port_set.clone(),
            )
        };

        let added_caps = new_spec.capability_mask & !old_caps;
        if added_caps != 0 && !allow_capability_escalation {
            return Err(PodError::CapabilityInflationDenied { added_caps });
        }

        let new_port_set = self.validate_spec(&new_spec, Some(pod_id))?;

        let limits = self.edition.limits();
        let allocated_without_pod = self.allocated_memory_pages.saturating_sub(old_pages);
        let available_pages = limits
            .max_total_memory_pages
            .saturating_sub(allocated_without_pod);
        if new_spec.memory_quota_pages > available_pages {
            return Err(PodError::EditionMemoryQuotaExhausted {
                requested_pages: new_spec.memory_quota_pages,
                available_pages,
            });
        }

        if quiesce_us > self.max_observed_quiesce_us {
            self.max_observed_quiesce_us = quiesce_us;
        }

        if !readiness_ok {
            // Automatic rollback: previous generation remains live with zero dropped traffic.
            self.total_hotswaps_rolled_back = self.total_hotswaps_rolled_back.saturating_add(1);
            return Ok(HotswapOutcome::RolledBack {
                restored_handle: old_handle,
                quiesce_us,
            });
        }

        // Atomic commit: swap port ownership, memory accounting, and bump capability generation.
        for &port in &old_ports {
            if !new_port_set.contains(&port) {
                self.port_owners.remove(&port);
            }
        }
        for &port in &new_port_set {
            self.port_owners.insert(port, pod_id);
        }

        self.allocated_memory_pages =
            allocated_without_pod.saturating_add(new_spec.memory_quota_pages);

        let new_generation = self.bump_generation(pod_id);
        let new_handle = PodHandle {
            pod_id,
            generation: new_generation,
            pku_key: old_handle.pku_key,
        };

        if let Some(record) = self.pods.get_mut(&pod_id) {
            record.handle = new_handle;
            record.spec = new_spec;
            record.port_set = new_port_set;
            record.state = PodState::Running;
            record.consecutive_crashes = 0;
            record.next_restart_eligible_ms = 0;
        }
        self.total_hotswaps_committed = self.total_hotswaps_committed.saturating_add(1);

        Ok(HotswapOutcome::Committed {
            handle: new_handle,
            quiesce_us,
        })
    }

    /// Prunes a pod: revokes its capability generation in O(1) and releases its
    /// PKU key, memory quota, and listening ports with zero leaks.
    pub fn prune_pod(&mut self, pod_id: u64) -> Result<PodHandle, PodError> {
        let record = self.pods.remove(&pod_id).ok_or(PodError::PodNotFound(pod_id))?;

        // O(1) capability generation revocation: bumping generation immediately invalidates
        // any cached `PodHandle` held by callers or kernel capability tables.
        let _revoked_epoch = self.bump_generation(pod_id);

        // O(1) hardware PKU key reclamation.
        self.release_pku_key(record.handle.pku_key);

        // Clean memory quota reclamation.
        self.allocated_memory_pages = self
            .allocated_memory_pages
            .saturating_sub(record.spec.memory_quota_pages);

        // Clean port ownership reclamation.
        for port in &record.port_set {
            if self.port_owners.get(port).copied() == Some(pod_id) {
                self.port_owners.remove(port);
            }
        }

        self.total_prunes = self.total_prunes.saturating_add(1);
        Ok(record.handle)
    }

    /// O(1) verification that a `PodHandle` matches the currently live pod and capability generation.
    pub fn verify_handle(&self, handle: PodHandle) -> bool {
        let Some(record) = self.pods.get(&handle.pod_id) else {
            return false;
        };
        let current_gen = self
            .generation_table
            .get(&handle.pod_id)
            .copied()
            .unwrap_or(0);
        record.handle == handle && current_gen == handle.generation
    }

    /// Default-deny port check: returns `true` only if `port` is in the pod's explicit allowlist.
    pub fn is_port_allowed(&self, pod_id: u64, port: u16) -> bool {
        self.pods
            .get(&pod_id)
            .map(|record| record.port_set.contains(&port))
            .unwrap_or(false)
    }

    /// Returns the owner `pod_id` of a listening port, if reserved.
    pub fn port_owner(&self, port: u16) -> Option<u64> {
        self.port_owners.get(&port).copied()
    }

    /// Records a pod exit/crash and computes exponential crash-loop backoff according to its `RestartPolicy`.
    pub fn record_crash(
        &mut self,
        pod_id: u64,
        exit_code: i32,
        now_ms: u64,
    ) -> Result<CrashAction, PodError> {
        let record = self.pods.get_mut(&pod_id).ok_or(PodError::PodNotFound(pod_id))?;

        record.total_crashes = record.total_crashes.saturating_add(1);
        record.consecutive_crashes = record.consecutive_crashes.saturating_add(1);
        self.total_crashes = self.total_crashes.saturating_add(1);

        let should_restart = match record.spec.restart_policy {
            RestartPolicy::Always => true,
            RestartPolicy::OnFailure => exit_code != 0,
            RestartPolicy::Never => false,
        };

        if !should_restart {
            record.state = PodState::Degraded;
            record.next_restart_eligible_ms = u64::MAX;
            return Ok(CrashAction::Halted {
                consecutive_crashes: record.consecutive_crashes,
            });
        }

        let backoff_ms = compute_backoff_ms(record.consecutive_crashes);
        let in_crash_loop = record.consecutive_crashes >= CRASH_LOOP_THRESHOLD;
        record.state = if in_crash_loop {
            PodState::CrashLoopBackoff
        } else {
            PodState::Degraded
        };
        record.next_restart_eligible_ms = now_ms.saturating_add(backoff_ms);

        Ok(CrashAction::RestartAfterBackoff {
            backoff_ms,
            consecutive_crashes: record.consecutive_crashes,
            in_crash_loop,
        })
    }

    /// Returns whether a crashed pod's backoff window has elapsed at `now_ms`.
    pub fn is_restart_eligible(&self, pod_id: u64, now_ms: u64) -> Result<bool, PodError> {
        let record = self.pods.get(&pod_id).ok_or(PodError::PodNotFound(pod_id))?;
        Ok(now_ms >= record.next_restart_eligible_ms)
    }

    /// Marks a pod healthy, clearing any crash-loop streak and returning it to `PodState::Running`.
    pub fn record_health_ok(&mut self, pod_id: u64, now_ms: u64) -> Result<(), PodError> {
        let record = self.pods.get_mut(&pod_id).ok_or(PodError::PodNotFound(pod_id))?;
        record.consecutive_crashes = 0;
        record.state = PodState::Running;
        record.last_healthy_ms = now_ms;
        record.next_restart_eligible_ms = 0;
        Ok(())
    }

    /// Returns a point-in-time status snapshot for a grafted pod.
    pub fn pod_status(&self, pod_id: u64) -> Option<PodStatus> {
        self.pods.get(&pod_id).map(|record| PodStatus {
            handle: record.handle,
            name: record.spec.name.clone(),
            state: record.state,
            memory_quota_pages: record.spec.memory_quota_pages,
            cpu_class: record.spec.cpu_class,
            capability_mask: record.spec.capability_mask,
            consecutive_crashes: record.consecutive_crashes,
            total_crashes: record.total_crashes,
            next_restart_eligible_ms: record.next_restart_eligible_ms,
            last_healthy_ms: record.last_healthy_ms,
        })
    }

    /// Computes an `EditionHealthSummary` telemetry snapshot using pure integer math.
    pub fn health_summary(&self) -> EditionHealthSummary {
        let limits = self.edition.limits();
        let mut running_pods = 0usize;
        let mut degraded_pods = 0usize;
        let mut crash_loop_pods = 0usize;

        for record in self.pods.values() {
            match record.state {
                PodState::Running => running_pods += 1,
                PodState::Degraded => degraded_pods += 1,
                PodState::CrashLoopBackoff => crash_loop_pods += 1,
                PodState::Pruned => {}
            }
        }

        let memory_utilization_permille = if limits.max_total_memory_pages == 0 {
            0
        } else {
            ((self.allocated_memory_pages as u64)
                .saturating_mul(1_000)
                / (limits.max_total_memory_pages as u64)) as u32
        };

        let allocated_pku_keys = self.pku_in_use_mask.count_ones() as usize;
        let reboot_recommended = crash_loop_pods > 0 && running_pods == 0;

        EditionHealthSummary {
            edition: self.edition,
            active_pods: self.pods.len(),
            running_pods,
            degraded_pods,
            crash_loop_pods,
            allocated_memory_pages: self.allocated_memory_pages,
            total_memory_quota_pages: limits.max_total_memory_pages,
            memory_utilization_permille,
            allocated_pku_keys,
            reserved_ports: self.port_owners.len(),
            total_grafts: self.total_grafts,
            total_prunes: self.total_prunes,
            total_hotswaps_committed: self.total_hotswaps_committed,
            total_hotswaps_rolled_back: self.total_hotswaps_rolled_back,
            total_crashes: self.total_crashes,
            max_observed_quiesce_us: self.max_observed_quiesce_us,
            dropped_traffic_events: self.dropped_traffic_events,
            reboot_recommended,
        }
    }

    /// Validates a `PodSpec` against edition ceilings, capability masks, VFS mounts, and port conflicts.
    fn validate_spec(
        &self,
        spec: &PodSpec,
        exempt_pod_id: Option<u64>,
    ) -> Result<BTreeSet<u16>, PodError> {
        let limits = self.edition.limits();

        if spec.edition != self.edition {
            return Err(PodError::EditionMismatch {
                orchestrator: self.edition,
                spec: spec.edition,
            });
        }
        if spec.name.trim().is_empty() {
            return Err(PodError::EmptyPodName);
        }
        if spec.binary_bytes >= limits.max_binary_bytes_exclusive {
            return Err(PodError::BinarySizeExceeded {
                binary_bytes: spec.binary_bytes,
                max_exclusive_bytes: limits.max_binary_bytes_exclusive,
            });
        }
        if spec.memory_quota_pages == 0 {
            return Err(PodError::ZeroMemoryQuota);
        }
        if spec.memory_quota_pages > limits.max_pod_memory_pages {
            return Err(PodError::PodMemoryQuotaExceeded {
                requested_pages: spec.memory_quota_pages,
                max_pages: limits.max_pod_memory_pages,
            });
        }
        if spec.health_interval_ms < MIN_HEALTH_INTERVAL_MS {
            return Err(PodError::InvalidHealthInterval {
                interval_ms: spec.health_interval_ms,
                min_ms: MIN_HEALTH_INTERVAL_MS,
            });
        }

        let forbidden_caps = spec.capability_mask & !limits.allowed_capabilities_mask;
        if forbidden_caps != 0 {
            return Err(PodError::CapabilityForbiddenByEdition { forbidden_caps });
        }

        if spec.ro_vfs_mounts.len() > limits.max_ro_mounts_per_pod {
            return Err(PodError::TooManyRoMounts {
                count: spec.ro_vfs_mounts.len(),
                max: limits.max_ro_mounts_per_pod,
            });
        }
        for mount in &spec.ro_vfs_mounts {
            if !is_valid_ro_mount_path(mount) {
                return Err(PodError::InvalidRoMountPath(mount.clone()));
            }
        }

        if spec.allowed_ports.len() > limits.max_ports_per_pod {
            return Err(PodError::TooManyPorts {
                count: spec.allowed_ports.len(),
                max: limits.max_ports_per_pod,
            });
        }

        let mut port_set = BTreeSet::new();
        for &port in &spec.allowed_ports {
            if port == 0 {
                return Err(PodError::InvalidPortZero);
            }
            if !port_set.insert(port) {
                return Err(PodError::DuplicatePortInSpec(port));
            }
            if let Some(&owner_pod_id) = self.port_owners.get(&port) {
                if exempt_pod_id != Some(owner_pod_id) {
                    return Err(PodError::PortConflict { port, owner_pod_id });
                }
            }
        }

        Ok(port_set)
    }

    fn allocate_pku_key(&mut self) -> Option<u8> {
        for key in PKU_KEY_MIN..=PKU_KEY_MAX {
            let bit = 1u16 << key;
            if (self.pku_in_use_mask & bit) == 0 {
                self.pku_in_use_mask |= bit;
                return Some(key);
            }
        }
        None
    }

    fn release_pku_key(&mut self, key: u8) {
        if (PKU_KEY_MIN..=PKU_KEY_MAX).contains(&key) {
            self.pku_in_use_mask &= !(1u16 << key);
        }
    }

    fn bump_generation(&mut self, pod_id: u64) -> u64 {
        let entry = self.generation_table.entry(pod_id).or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }
}

/// Computes pure-integer exponential crash-loop backoff in milliseconds.
pub const fn compute_backoff_ms(consecutive_crashes: u32) -> u64 {
    if consecutive_crashes == 0 {
        return 0;
    }
    let shift = if consecutive_crashes > 10 {
        10
    } else {
        consecutive_crashes - 1
    };
    let scaled = DEFAULT_BACKOFF_BASE_MS.saturating_mul(1u64 << shift);
    if scaled > DEFAULT_BACKOFF_MAX_MS {
        DEFAULT_BACKOFF_MAX_MS
    } else {
        scaled
    }
}

/// Validates that a read-only VFS mount path is absolute and contains no `..` traversal segments.
fn is_valid_ro_mount_path(path: &str) -> bool {
    if !path.starts_with('/') || path.len() < 2 {
        return false;
    }
    for segment in path.split('/') {
        if segment == ".." {
            return false;
        }
    }
    true
}

/// Audits a diagnostic or user-facing string against forbidden legacy non-SexOS terms.
///
/// Returns `Err(term)` if a forbidden term is found (ASCII case-insensitive).
pub fn audit_canonical_terminology(text: &str) -> Result<(), &'static str> {
    let lower = text.to_ascii_lowercase();
    for &forbidden in FORBIDDEN_LEGACY_TERMS {
        if lower.contains(forbidden) {
            return Err(forbidden);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::vec;

    fn sample_server_spec(pod_id: u64, name: &str, ports: Vec<u16>) -> PodSpec {
        PodSpec {
            pod_id,
            name: String::from(name),
            edition: PodEdition::ServerHeadless,
            binary_bytes: 8 * 1024 * 1024, // 8 MiB
            memory_quota_pages: 1_024,     // 4 MiB
            cpu_class: CpuClass::Normal,
            allowed_ports: ports,
            ro_vfs_mounts: vec![String::from("/etc/ssl"), String::from("/usr/share/tz")],
            restart_policy: RestartPolicy::Always,
            health_interval_ms: 500,
            capability_mask: cap::NET_BIND | cap::VFS_READ | cap::TELEMETRY_EMIT | cap::HOTSWAP_STATE,
        }
    }

    fn sample_nano_spec(pod_id: u64, name: &str, ports: Vec<u16>) -> PodSpec {
        PodSpec {
            pod_id,
            name: String::from(name),
            edition: PodEdition::NanoAppliance,
            binary_bytes: NANO_MAX_BINARY_BYTES - 1, // strictly sub-2 MiB
            memory_quota_pages: 512,                 // 2 MiB
            cpu_class: CpuClass::Efficiency,
            allowed_ports: ports,
            ro_vfs_mounts: vec![String::from("/etc/appliance")],
            restart_policy: RestartPolicy::OnFailure,
            health_interval_ms: 250,
            capability_mask: cap::NET_BIND | cap::VFS_READ | cap::TIMER_WAKE,
        }
    }

    #[test]
    fn test_01_server_headless_graft_assigns_handle_and_pku_key() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        let handle = orch
            .graft_pod(sample_server_spec(100, "ingress-gw", vec![80, 443]))
            .expect("server graft must succeed");

        assert_eq!(handle.pod_id, 100);
        assert_eq!(handle.generation, 1);
        assert!((PKU_KEY_MIN..=PKU_KEY_MAX).contains(&handle.pku_key));
        assert!(orch.verify_handle(handle));
        assert_eq!(orch.port_owner(80), Some(100));
        assert_eq!(orch.port_owner(443), Some(100));
    }

    #[test]
    fn test_02_nano_appliance_enforces_strict_sub_2mib_binary_ceiling() {
        let mut orch = PodOrchestrator::new(PodEdition::NanoAppliance);

        // Exactly 2 MiB must be rejected (must be strictly sub-2 MiB).
        let mut exact_2mib = sample_nano_spec(1, "too-big", vec![8080]);
        exact_2mib.binary_bytes = NANO_MAX_BINARY_BYTES;
        assert_eq!(
            orch.graft_pod(exact_2mib),
            Err(PodError::BinarySizeExceeded {
                binary_bytes: NANO_MAX_BINARY_BYTES,
                max_exclusive_bytes: NANO_MAX_BINARY_BYTES,
            })
        );

        // 2 MiB - 1 byte must succeed.
        let ok_sub_2mib = sample_nano_spec(2, "nano-dns", vec![53]);
        let handle = orch.graft_pod(ok_sub_2mib).expect("sub-2 MiB nano graft must succeed");
        assert_eq!(handle.pod_id, 2);
    }

    #[test]
    fn test_03_nano_appliance_enforces_strict_bounded_ram_ceiling() {
        let mut orch = PodOrchestrator::new(PodEdition::NanoAppliance);

        // Exceeds per-pod ceiling (4,096 pages = 16 MiB).
        let mut over_pod = sample_nano_spec(1, "ram-hog", vec![]);
        over_pod.memory_quota_pages = NANO_MAX_POD_MEMORY_PAGES + 1;
        assert_eq!(
            orch.graft_pod(over_pod),
            Err(PodError::PodMemoryQuotaExceeded {
                requested_pages: NANO_MAX_POD_MEMORY_PAGES + 1,
                max_pages: NANO_MAX_POD_MEMORY_PAGES,
            })
        );

        // Fill host-wide NanoAppliance RAM ceiling (4 pods * 4,096 pages = 16,384 pages = 64 MiB).
        for id in 1..=4 {
            let mut spec = sample_nano_spec(id, "nano-worker", vec![]);
            spec.memory_quota_pages = NANO_MAX_POD_MEMORY_PAGES;
            orch.graft_pod(spec).expect("within host RAM ceiling");
        }

        // 5th pod requesting even 1 page must be rejected.
        let mut overflow = sample_nano_spec(5, "overflow", vec![]);
        overflow.memory_quota_pages = 1;
        assert_eq!(
            orch.graft_pod(overflow),
            Err(PodError::EditionMemoryQuotaExhausted {
                requested_pages: 1,
                available_pages: 0,
            })
        );
    }

    #[test]
    fn test_04_edition_mismatch_refused() {
        let mut orch = PodOrchestrator::new(PodEdition::NanoAppliance);
        let server_spec = sample_server_spec(10, "wrong-edition", vec![443]);
        assert_eq!(
            orch.graft_pod(server_spec),
            Err(PodError::EditionMismatch {
                orchestrator: PodEdition::NanoAppliance,
                spec: PodEdition::ServerHeadless,
            })
        );
    }

    #[test]
    fn test_05_port_conflict_refused_on_graft() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        orch.graft_pod(sample_server_spec(1, "web-a", vec![80, 443]))
            .expect("first graft");

        let conflict = orch.graft_pod(sample_server_spec(2, "web-b", vec![443, 8443]));
        assert_eq!(
            conflict,
            Err(PodError::PortConflict {
                port: 443,
                owner_pod_id: 1,
            })
        );
        // Ensure rejected graft did not leak port 8443.
        assert_eq!(orch.port_owner(8443), None);
    }

    #[test]
    fn test_06_default_deny_port_allowlist() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        orch.graft_pod(sample_server_spec(7, "api", vec![8443]))
            .expect("graft api");

        assert!(orch.is_port_allowed(7, 8443));
        assert!(!orch.is_port_allowed(7, 80));
        assert!(!orch.is_port_allowed(7, 22));
        assert!(!orch.is_port_allowed(999, 8443));
    }

    #[test]
    fn test_07_live_hotswap_commits_within_quiesce_budget_and_rotates_generation() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        let h1 = orch
            .graft_pod(sample_server_spec(42, "edge-proxy", vec![80, 443]))
            .expect("initial graft");

        let mut v2 = sample_server_spec(42, "edge-proxy-v2", vec![443, 8443]);
        v2.memory_quota_pages = 2_048;
        v2.cpu_class = CpuClass::Realtime;

        let outcome = orch
            .hotswap_pod(42, v2, 1_250, true)
            .expect("hotswap must commit");

        match outcome {
            HotswapOutcome::Committed { handle, quiesce_us } => {
                assert_eq!(handle.pod_id, 42);
                assert_eq!(handle.generation, h1.generation + 1);
                assert_eq!(handle.pku_key, h1.pku_key);
                assert_eq!(quiesce_us, 1_250);
                assert!(orch.verify_handle(handle));
                assert!(!orch.verify_handle(h1));
            }
            HotswapOutcome::RolledBack { .. } => panic!("expected commit"),
        }

        // Old port 80 reclaimed, 443 retained, 8443 added.
        assert_eq!(orch.port_owner(80), None);
        assert_eq!(orch.port_owner(443), Some(42));
        assert_eq!(orch.port_owner(8443), Some(42));
        assert_eq!(orch.health_summary().allocated_memory_pages, 2_048);
    }

    #[test]
    fn test_08_hotswap_failed_readiness_rolls_back_with_zero_dropped_traffic() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        let h1 = orch
            .graft_pod(sample_server_spec(50, "ledger", vec![9000]))
            .expect("initial graft");

        let mut v2 = sample_server_spec(50, "ledger-bad", vec![9001]);
        v2.memory_quota_pages = 4_096;

        let outcome = orch
            .hotswap_pod(50, v2, 2_100, false)
            .expect("failed readiness triggers clean rollback");

        assert_eq!(
            outcome,
            HotswapOutcome::RolledBack {
                restored_handle: h1,
                quiesce_us: 2_100,
            }
        );

        // Previous generation, ports, and memory quota remain completely intact.
        assert!(orch.verify_handle(h1));
        assert_eq!(orch.port_owner(9000), Some(50));
        assert_eq!(orch.port_owner(9001), None);

        let summary = orch.health_summary();
        assert_eq!(summary.allocated_memory_pages, 1_024);
        assert_eq!(summary.total_hotswaps_rolled_back, 1);
        assert_eq!(summary.dropped_traffic_events, 0);
    }

    #[test]
    fn test_09_hotswap_quiesce_budget_enforces_strict_under_4000_us() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        orch.graft_pod(sample_server_spec(11, "router", vec![8080]))
            .expect("graft");

        // Exactly 4_000 us must be rejected.
        let err = orch.hotswap_pod(11, sample_server_spec(11, "router-v2", vec![8080]), 4_000, true);
        assert_eq!(
            err,
            Err(PodError::QuiesceBudgetExceeded {
                quiesce_us: 4_000,
                budget_us: MAX_HOTSWAP_QUIESCE_US,
            })
        );

        // 3_999 us must succeed.
        let ok = orch.hotswap_pod(11, sample_server_spec(11, "router-v2", vec![8080]), 3_999, true);
        assert!(matches!(ok, Ok(HotswapOutcome::Committed { quiesce_us: 3_999, .. })));
    }

    #[test]
    fn test_10_hotswap_refuses_capability_inflation_unless_authorized() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        let h1 = orch
            .graft_pod(sample_server_spec(20, "worker", vec![7000]))
            .expect("graft");

        let mut inflated = sample_server_spec(20, "worker-v2", vec![7000]);
        inflated.capability_mask |= cap::REBOOT_SIGNAL | cap::ADMIN_AUDIT;

        // Default hotswap refuses capability inflation.
        assert_eq!(
            orch.hotswap_pod(20, inflated.clone(), 500, true),
            Err(PodError::CapabilityInflationDenied {
                added_caps: cap::REBOOT_SIGNAL | cap::ADMIN_AUDIT,
            })
        );
        assert!(orch.verify_handle(h1));

        // Explicitly authorized escalation succeeds.
        let outcome = orch
            .hotswap_pod_with_auth(20, inflated, 500, true, true)
            .expect("authorized escalation");
        assert!(matches!(outcome, HotswapOutcome::Committed { .. }));
    }

    #[test]
    fn test_11_hotswap_allows_capability_attenuation_without_special_auth() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        orch.graft_pod(sample_server_spec(21, "slim", vec![7001]))
            .expect("graft");

        let mut attenuated = sample_server_spec(21, "slim-v2", vec![7001]);
        attenuated.capability_mask = cap::NET_BIND | cap::VFS_READ; // strict subset

        let outcome = orch
            .hotswap_pod(21, attenuated, 300, true)
            .expect("capability attenuation must succeed");
        assert!(matches!(outcome, HotswapOutcome::Committed { .. }));
    }

    #[test]
    fn test_12_hotswap_refuses_port_stealing_from_another_pod() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        orch.graft_pod(sample_server_spec(1, "svc-a", vec![8080]))
            .expect("graft a");
        orch.graft_pod(sample_server_spec(2, "svc-b", vec![9090]))
            .expect("graft b");

        let hijack = sample_server_spec(2, "svc-b-v2", vec![8080]);
        assert_eq!(
            orch.hotswap_pod(2, hijack, 400, true),
            Err(PodError::PortConflict {
                port: 8080,
                owner_pod_id: 1,
            })
        );
    }

    #[test]
    fn test_13_prune_pod_o1_revokes_handle_and_reclaims_quota_ports_and_pku() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        let h1 = orch
            .graft_pod(sample_server_spec(77, "ephemeral", vec![3000, 3001]))
            .expect("graft");

        let pruned = orch.prune_pod(77).expect("prune");
        assert_eq!(pruned, h1);
        assert!(!orch.verify_handle(h1));
        assert_eq!(orch.port_owner(3000), None);
        assert_eq!(orch.port_owner(3001), None);

        let summary = orch.health_summary();
        assert_eq!(summary.active_pods, 0);
        assert_eq!(summary.allocated_memory_pages, 0);
        assert_eq!(summary.allocated_pku_keys, 0);
        assert_eq!(summary.reserved_ports, 0);
        assert_eq!(summary.total_prunes, 1);

        // Re-grafting same pod_id gets a strictly higher generation so old handle remains invalid.
        let h2 = orch
            .graft_pod(sample_server_spec(77, "ephemeral-reborn", vec![3000]))
            .expect("re-graft");
        assert!(h2.generation > h1.generation);
        assert!(!orch.verify_handle(h1));
        assert!(orch.verify_handle(h2));
    }

    #[test]
    fn test_14_pku_key_exhaustion_at_15_pods_and_reclamation() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        let mut keys = BTreeSet::new();

        for id in 1..=15 {
            let h = orch
                .graft_pod(sample_server_spec(id, "node", vec![10_000 + id as u16]))
                .expect("graft within 15 PKU keys");
            assert!((PKU_KEY_MIN..=PKU_KEY_MAX).contains(&h.pku_key));
            assert!(keys.insert(h.pku_key), "PKU keys must be unique");
        }

        // 16th pod hits max pods / PKU ceiling.
        assert_eq!(
            orch.graft_pod(sample_server_spec(16, "overflow", vec![10_016])),
            Err(PodError::MaxPodsReached { max_pods: 15 })
        );

        // Prune pod 7 and verify PKU key is immediately reusable.
        let freed = orch.prune_pod(7).expect("prune pod 7");
        let h16 = orch
            .graft_pod(sample_server_spec(16, "replacement", vec![10_016]))
            .expect("graft after prune");
        assert_eq!(h16.pku_key, freed.pku_key);
    }

    #[test]
    fn test_15_crash_loop_exponential_backoff_and_health_recovery() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);
        orch.graft_pod(sample_server_spec(88, "flaky", vec![5000]))
            .expect("graft");

        let expected_delays = [250u64, 500, 1_000, 2_000, 4_000, 8_000, 16_000, 30_000, 30_000];
        let mut now_ms = 1_000u64;

        for (idx, &expected_delay) in expected_delays.iter().enumerate() {
            let crash_num = (idx + 1) as u32;
            let action = orch.record_crash(88, 137, now_ms).expect("record crash");
            assert_eq!(
                action,
                CrashAction::RestartAfterBackoff {
                    backoff_ms: expected_delay,
                    consecutive_crashes: crash_num,
                    in_crash_loop: crash_num >= CRASH_LOOP_THRESHOLD,
                }
            );
            assert!(!orch.is_restart_eligible(88, now_ms + expected_delay - 1).unwrap());
            assert!(orch.is_restart_eligible(88, now_ms + expected_delay).unwrap());
            now_ms += expected_delay;
        }

        let status = orch.pod_status(88).unwrap();
        assert_eq!(status.state, PodState::CrashLoopBackoff);
        assert!(orch.health_summary().reboot_recommended);

        // Health probe passes -> clears crash loop.
        orch.record_health_ok(88, now_ms + 500).expect("health ok");
        let recovered = orch.pod_status(88).unwrap();
        assert_eq!(recovered.state, PodState::Running);
        assert_eq!(recovered.consecutive_crashes, 0);
        assert!(!orch.health_summary().reboot_recommended);
    }

    #[test]
    fn test_16_restart_policies_on_failure_and_never() {
        let mut orch = PodOrchestrator::new(PodEdition::NanoAppliance);

        // OnFailure: exit_code == 0 halts, exit_code != 0 restarts.
        orch.graft_pod(sample_nano_spec(1, "oneshot-ok", vec![]))
            .expect("graft");
        assert_eq!(
            orch.record_crash(1, 0, 100),
            Ok(CrashAction::Halted { consecutive_crashes: 1 })
        );
        assert_eq!(
            orch.record_crash(1, 1, 200),
            Ok(CrashAction::RestartAfterBackoff {
                backoff_ms: 500,
                consecutive_crashes: 2,
                in_crash_loop: false,
            })
        );

        // Never: always halts regardless of exit code.
        let mut never_spec = sample_nano_spec(2, "never-restart", vec![]);
        never_spec.restart_policy = RestartPolicy::Never;
        orch.graft_pod(never_spec).expect("graft");
        assert_eq!(
            orch.record_crash(2, -1, 300),
            Ok(CrashAction::Halted { consecutive_crashes: 1 })
        );
    }

    #[test]
    fn test_17_edition_capability_boundaries() {
        let mut nano = PodOrchestrator::new(PodEdition::NanoAppliance);
        let mut spec = sample_nano_spec(9, "priv-nano", vec![]);
        spec.capability_mask |= cap::REBOOT_SIGNAL;

        assert_eq!(
            nano.graft_pod(spec),
            Err(PodError::CapabilityForbiddenByEdition {
                forbidden_caps: cap::REBOOT_SIGNAL,
            })
        );
    }

    #[test]
    fn test_18_ro_vfs_mount_path_validation() {
        let mut orch = PodOrchestrator::new(PodEdition::ServerHeadless);

        let mut traversal = sample_server_spec(30, "bad-mount", vec![]);
        traversal.ro_vfs_mounts = vec![String::from("/etc/../shadow")];
        assert!(matches!(
            orch.graft_pod(traversal),
            Err(PodError::InvalidRoMountPath(_))
        ));

        let mut relative = sample_server_spec(31, "rel-mount", vec![]);
        relative.ro_vfs_mounts = vec![String::from("etc/config")];
        assert!(matches!(
            orch.graft_pod(relative),
            Err(PodError::InvalidRoMountPath(_))
        ));
    }

    #[test]
    fn test_19_edition_health_summary_integer_telemetry() {
        let mut orch = PodOrchestrator::new(PodEdition::NanoAppliance);
        let mut s1 = sample_nano_spec(1, "sensor-a", vec![8001]);
        s1.memory_quota_pages = 4_096; // 25% of 16,384 = 250 permille
        let mut s2 = sample_nano_spec(2, "sensor-b", vec![8002, 8003]);
        s2.memory_quota_pages = 4_096; // +25% => 500 permille

        orch.graft_pod(s1).expect("graft 1");
        orch.graft_pod(s2).expect("graft 2");
        orch.record_crash(2, 1, 500).expect("crash 2");

        let summary = orch.health_summary();
        assert_eq!(summary.edition, PodEdition::NanoAppliance);
        assert_eq!(summary.active_pods, 2);
        assert_eq!(summary.running_pods, 1);
        assert_eq!(summary.degraded_pods, 1);
        assert_eq!(summary.crash_loop_pods, 0);
        assert_eq!(summary.allocated_memory_pages, 8_192);
        assert_eq!(summary.total_memory_quota_pages, NANO_MAX_TOTAL_MEMORY_PAGES);
        assert_eq!(summary.memory_utilization_permille, 500);
        assert_eq!(summary.allocated_pku_keys, 2);
        assert_eq!(summary.reserved_ports, 3);
        assert_eq!(summary.total_grafts, 2);
        assert_eq!(summary.total_crashes, 1);
        assert!(!summary.reboot_recommended);
    }

    #[test]
    fn test_20_canonical_terminology_audit() {
        // Verify canonical verbs are present and clean.
        assert_eq!(CANONICAL_VERBS, &["graft", "prune", "hotswap", "Reboot"]);
        for &verb in CANONICAL_VERBS {
            assert_eq!(audit_canonical_terminology(verb), Ok(()));
        }

        // Verify all PodError Display strings contain zero forbidden legacy terms.
        let sample_errors = [
            PodError::EditionMismatch {
                orchestrator: PodEdition::NanoAppliance,
                spec: PodEdition::ServerHeadless,
            },
            PodError::InvalidPodId,
            PodError::DuplicatePodId(1),
            PodError::EmptyPodName,
            PodError::BinarySizeExceeded {
                binary_bytes: NANO_MAX_BINARY_BYTES,
                max_exclusive_bytes: NANO_MAX_BINARY_BYTES,
            },
            PodError::ZeroMemoryQuota,
            PodError::PodMemoryQuotaExceeded {
                requested_pages: 5000,
                max_pages: 4096,
            },
            PodError::EditionMemoryQuotaExhausted {
                requested_pages: 100,
                available_pages: 0,
            },
            PodError::MaxPodsReached { max_pods: 8 },
            PodError::NoPkuKeyAvailable,
            PodError::InvalidPortZero,
            PodError::DuplicatePortInSpec(80),
            PodError::PortConflict {
                port: 80,
                owner_pod_id: 1,
            },
            PodError::TooManyPorts { count: 5, max: 4 },
            PodError::TooManyRoMounts { count: 9, max: 8 },
            PodError::InvalidRoMountPath(String::from("../bad")),
            PodError::InvalidHealthInterval {
                interval_ms: 10,
                min_ms: 50,
            },
            PodError::CapabilityForbiddenByEdition { forbidden_caps: 1 },
            PodError::PodNotFound(99),
            PodError::PodIdMismatch {
                expected: 1,
                got: 2,
            },
            PodError::QuiesceBudgetExceeded {
                quiesce_us: 4000,
                budget_us: 4000,
            },
            PodError::CapabilityInflationDenied { added_caps: 2 },
        ];

        for err in &sample_errors {
            let msg = format!("{err}");
            assert_eq!(
                audit_canonical_terminology(&msg),
                Ok(()),
                "non-canonical term found in error display: {msg}"
            );
        }

        // Verify forbidden legacy terms are caught by the auditor.
        assert_eq!(
            audit_canonical_terminology("Failed to install Docker container"),
            Err("docker")
        );
        assert_eq!(
            audit_canonical_terminology("overlayfs cgroup mount"),
            Err("cgroup")
        );
    }
}
