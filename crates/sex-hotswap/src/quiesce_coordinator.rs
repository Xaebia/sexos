// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Multi-server, dependency-ordered hotswap transaction coordinator (a model:
//! the swap, export and probe steps are callbacks; nothing in SexOS drives it yet).
//!
//! Coordinates atomic live `hotswap` transactions across SexOS system servers
//! in strict topological `boot_dag` order (e.g., `collar` -> `sexdrive` ->
//! `sexfiles` -> `sexnet` -> `sexbell` -> `sexdisplay` -> `silk-shell`):
//!
//! 1. Computes exact topological ordering over the server dependency DAG with
//!    cycle and missing-dependency refusal.
//! 2. For each target server in topological order:
//!    - `Quiesce`, refusing the swap if the reported quiesce time exceeds the
//!      budget (default `4_000 us`) or the reported client count changed.
//!    - Export and verify an `SXSX` live-state capsule.
//!    - Record the prior generation, binary digest, and `SXSX` capsule into
//!      the reverse-order [`RollbackJournal`].
//!    - Swap the server binary and `Hydrate` the exported `SXSX` capsule.
//!    - Execute a shadow [`CanaryHealthProbe`] verifying latency, client
//!      continuity, and runtime invariants.
//! 3. If any server exceeds the quiesce budget, fails capsule export, fails
//!    hydration, or fails its canary probe, atomically rolls back every
//!    already-swapped server in reverse topological order through the
//!    rollback callback, without a reboot.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate
//! dependencies, and pure integer arithmetic (`+soft-float` safe).

#[cfg(test)]
extern crate alloc;

use alloc::collections::{BTreeMap, BinaryHeap};
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt;

/// Magic header for serialized SexOS live-state handoff capsules (`SXSX`).
pub const SXSX_MAGIC: [u8; 4] = *b"SXSX";

/// Current `SXSX` capsule wire-format version.
pub const SXSX_VERSION: u16 = 1;

/// Maximum permitted `server_id` byte length for a coordinator `ServerNode` / `SxsxCapsule`.
pub const MAX_SERVER_ID_BYTES: usize = 4_096;

/// Maximum number of servers tracked by one [`HotswapCoordinator`].
pub const MAX_SERVERS: usize = 4_096;

/// Default strict upper bound on per-server quiesce duration in microseconds (`< 4 ms`).
pub const DEFAULT_QUIESCE_BUDGET_US: u64 = 4_000;

/// Default maximum permitted shadow canary probe latency in microseconds (`2 ms`).
pub const DEFAULT_CANARY_LATENCY_BUDGET_US: u64 = 2_000;

/// Canary invariant bit: IPC dispatch loop responds to ping within budget.
pub const INVARIANT_IPC_RESPONSIVE: u64 = 1 << 0;

/// Canary invariant bit: Collar capability epoch and handles remain valid.
pub const INVARIANT_CAPS_VALID: u64 = 1 << 1;

/// Canary invariant bit: Hydrated `SXSX` capsule state checksum matches live state.
pub const INVARIANT_STATE_HYDRATED: u64 = 1 << 2;

/// Default required canary invariant mask (all core invariants).
pub const DEFAULT_REQUIRED_INVARIANTS: u64 =
    INVARIANT_IPC_RESPONSIVE | INVARIANT_CAPS_VALID | INVARIANT_STATE_HYDRATED;

/// Constant-time comparison of two 32-bit digests/checksums.
#[inline(never)]
fn ct_eq_u32(a: u32, b: u32) -> bool {
    core::hint::black_box(a ^ b) == 0
}

/// Serialized live-state handoff capsule (`SXSX`) exported during quiesce and
/// hydrated into the swapped server binary (or restored on rollback).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SxsxCapsule {
    /// Fixed `b"SXSX"` magic bytes.
    pub magic: [u8; 4],
    /// Capsule schema version.
    pub version: u16,
    /// Server identifier that owns this capsule.
    pub server_id: String,
    /// Generation number at the time of export.
    pub generation: u64,
    /// SHA-256 (or 32-byte content digest) of the exporting binary.
    pub binary_digest: [u8; 32],
    /// Number of active client handles preserved inside the capsule.
    pub active_clients: u32,
    /// Opaque serialized server state bytes.
    pub payload: Vec<u8>,
    /// CRC-32 integrity checksum over header fields and payload.
    pub checksum: u32,
}

impl SxsxCapsule {
    /// Constructs a new `SXSX` capsule and computes its integrity checksum.
    pub fn new(
        server_id: impl Into<String>,
        generation: u64,
        binary_digest: [u8; 32],
        active_clients: u32,
        payload: Vec<u8>,
    ) -> Self {
        let server_id = server_id.into();
        let checksum = Self::compute_checksum(
            SXSX_MAGIC,
            SXSX_VERSION,
            &server_id,
            generation,
            &binary_digest,
            active_clients,
            &payload,
        );
        Self {
            magic: SXSX_MAGIC,
            version: SXSX_VERSION,
            server_id,
            generation,
            binary_digest,
            active_clients,
            payload,
            checksum,
        }
    }

    /// Computes the deterministic CRC-32 checksum over all capsule fields.
    pub fn compute_checksum(
        magic: [u8; 4],
        version: u16,
        server_id: &str,
        generation: u64,
        binary_digest: &[u8; 32],
        active_clients: u32,
        payload: &[u8],
    ) -> u32 {
        let mut h = crc32fast::Hasher::new();
        h.update(&magic);
        h.update(&version.to_le_bytes());
        h.update(&(server_id.len() as u32).to_le_bytes());
        h.update(server_id.as_bytes());
        h.update(&generation.to_le_bytes());
        h.update(binary_digest);
        h.update(&active_clients.to_le_bytes());
        h.update(&(payload.len() as u32).to_le_bytes());
        h.update(payload);
        h.finalize()
    }

    /// Verifies the capsule magic, version, bounds, and CRC-32 checksum.
    pub fn verify(&self) -> bool {
        if self.magic != SXSX_MAGIC || self.version != SXSX_VERSION {
            return false;
        }
        if self.server_id.is_empty()
            || self.server_id.len() > MAX_SERVER_ID_BYTES
            || self.payload.len() > crate::sxsx_capsule::MAX_CAPSULE_BYTES
        {
            return false;
        }
        let expected = Self::compute_checksum(
            self.magic,
            self.version,
            &self.server_id,
            self.generation,
            &self.binary_digest,
            self.active_clients,
            &self.payload,
        );
        ct_eq_u32(self.checksum, expected)
    }

    /// Approximate serialized wire size in bytes (header + server ID + payload).
    pub fn wire_bytes(&self) -> usize {
        // 4 (magic) + 2 (version) + 8 (generation) + 32 (digest) + 4 (clients) + 4 (checksum)
        54usize
            .saturating_add(self.server_id.len())
            .saturating_add(self.payload.len())
    }
}

/// A live system server registered in the SexOS `boot_dag` dependency graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerNode {
    /// Unique canonical server identifier (e.g., `"collar"`, `"sexdrive"`).
    pub id: String,
    /// Upstream servers that must be live (and swapped) before this server.
    pub dependencies: Vec<String>,
    /// Current monotonically increasing binary generation.
    pub generation: u64,
    /// Digest of the currently running server binary.
    pub binary_digest: [u8; 32],
    /// Number of currently connected live clients.
    pub active_clients: u32,
    /// Current live server state payload for `SXSX` capsule export.
    pub state_payload: Vec<u8>,
    /// Whether the server is currently quiesced.
    pub quiesced: bool,
}

impl ServerNode {
    /// Creates a new active [`ServerNode`].
    pub fn new(
        id: impl Into<String>,
        dependencies: Vec<String>,
        generation: u64,
        binary_digest: [u8; 32],
        active_clients: u32,
        state_payload: Vec<u8>,
    ) -> Self {
        Self {
            id: id.into(),
            dependencies,
            generation,
            binary_digest,
            active_clients,
            state_payload,
            quiesced: false,
        }
    }
}

/// Observed metrics returned by a shadow canary probe execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanarySample {
    /// Observed round-trip probe latency in microseconds.
    pub latency_us: u64,
    /// Observed active client count after hydration.
    pub observed_clients: u32,
    /// Bitmask of invariants that passed during the shadow probe.
    pub passed_invariants_mask: u64,
}

/// Specific reason why a [`CanaryHealthProbe`] rejected a swapped server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanaryFailureReason {
    /// Probe latency exceeded `max_latency_us`.
    LatencyBudgetExceeded {
        observed_us: u64,
        budget_us: u64,
    },
    /// Active client count changed during swap/hydration.
    ClientCountMismatch {
        expected_clients: u32,
        observed_clients: u32,
    },
    /// One or more required invariant bits were missing.
    InvariantViolation {
        required_mask: u64,
        observed_mask: u64,
    },
}

/// Evaluation report produced by [`CanaryHealthProbe::evaluate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanaryProbeReport {
    pub server_id: String,
    pub latency_us: u64,
    pub expected_clients: u32,
    pub observed_clients: u32,
    pub passed_invariants_mask: u64,
    pub passed: bool,
    pub failure_reason: Option<CanaryFailureReason>,
}

/// Policy for running a shadow canary health probe after binary swap + hydration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanaryHealthProbe {
    /// Maximum permitted probe latency in microseconds.
    pub max_latency_us: u64,
    /// Require `observed_clients == expected_clients` (zero dropped clients).
    pub require_zero_dropped_clients: bool,
    /// Bitmask of required runtime invariants.
    pub required_invariants_mask: u64,
}

impl Default for CanaryHealthProbe {
    fn default() -> Self {
        Self {
            max_latency_us: DEFAULT_CANARY_LATENCY_BUDGET_US,
            require_zero_dropped_clients: true,
            required_invariants_mask: DEFAULT_REQUIRED_INVARIANTS,
        }
    }
}

impl CanaryHealthProbe {
    /// Creates a custom [`CanaryHealthProbe`].
    pub const fn new(
        max_latency_us: u64,
        require_zero_dropped_clients: bool,
        required_invariants_mask: u64,
    ) -> Self {
        Self {
            max_latency_us,
            require_zero_dropped_clients,
            required_invariants_mask,
        }
    }

    /// Checks a [`CanarySample`] without allocating a report.
    fn check(&self, expected_clients: u32, sample: CanarySample) -> Option<CanaryFailureReason> {
        if sample.latency_us > self.max_latency_us {
            Some(CanaryFailureReason::LatencyBudgetExceeded {
                observed_us: sample.latency_us,
                budget_us: self.max_latency_us,
            })
        } else if self.require_zero_dropped_clients && sample.observed_clients != expected_clients {
            Some(CanaryFailureReason::ClientCountMismatch {
                expected_clients,
                observed_clients: sample.observed_clients,
            })
        } else if (sample.passed_invariants_mask & self.required_invariants_mask)
            != self.required_invariants_mask
        {
            Some(CanaryFailureReason::InvariantViolation {
                required_mask: self.required_invariants_mask,
                observed_mask: sample.passed_invariants_mask,
            })
        } else {
            None
        }
    }

    /// Evaluates a [`CanarySample`] against this probe's latency, client-continuity,
    /// and invariant requirements.
    pub fn evaluate(
        &self,
        server_id: &str,
        expected_clients: u32,
        sample: CanarySample,
    ) -> CanaryProbeReport {
        let failure_reason = self.check(expected_clients, sample);
        CanaryProbeReport {
            server_id: server_id.to_string(),
            latency_us: sample.latency_us,
            expected_clients,
            observed_clients: sample.observed_clients,
            passed_invariants_mask: sample.passed_invariants_mask,
            passed: failure_reason.is_none(),
            failure_reason,
        }
    }
}

/// Target binary specification for one server within a [`HotswapTransaction`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerSwapTarget {
    /// Server identifier to `hotswap`.
    pub server_id: String,
    /// New generation number to install.
    pub target_generation: u64,
    /// Digest of the new binary image.
    pub target_binary_digest: [u8; 32],
    /// Shadow canary health probe configuration for this server.
    pub canary_probe: CanaryHealthProbe,
}

impl ServerSwapTarget {
    /// Creates a new [`ServerSwapTarget`] with the default [`CanaryHealthProbe`].
    pub fn new(
        server_id: impl Into<String>,
        target_generation: u64,
        target_binary_digest: [u8; 32],
    ) -> Self {
        Self {
            server_id: server_id.into(),
            target_generation,
            target_binary_digest,
            canary_probe: CanaryHealthProbe::default(),
        }
    }

    /// Overrides the [`CanaryHealthProbe`] for this target.
    pub fn with_canary_probe(mut self, probe: CanaryHealthProbe) -> Self {
        self.canary_probe = probe;
        self
    }
}

/// Atomic multi-server live `hotswap` transaction specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotswapTransaction {
    /// Monotonic transaction identifier.
    pub tx_id: u64,
    /// Strict per-server quiesce budget in microseconds (`quiesce_us < quiesce_budget_us`).
    pub quiesce_budget_us: u64,
    /// Set of servers to `hotswap` (automatically ordered topologically by the coordinator).
    pub targets: Vec<ServerSwapTarget>,
}

impl HotswapTransaction {
    /// Creates an empty transaction with the default `< 4 ms` quiesce budget.
    pub fn new(tx_id: u64) -> Self {
        Self {
            tx_id,
            quiesce_budget_us: DEFAULT_QUIESCE_BUDGET_US,
            targets: Vec::new(),
        }
    }

    /// Sets a custom strict quiesce budget in microseconds.
    pub fn with_quiesce_budget_us(mut self, quiesce_budget_us: u64) -> Self {
        self.quiesce_budget_us = quiesce_budget_us;
        self
    }

    /// Appends a [`ServerSwapTarget`] to the transaction.
    pub fn add_target(mut self, target: ServerSwapTarget) -> Self {
        self.targets.push(target);
        self
    }
}

/// One server's pre-swap checkpoint stored in the [`RollbackJournal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RollbackEntry {
    pub server_id: String,
    pub prior_generation: u64,
    pub prior_binary_digest: [u8; 32],
    pub prior_capsule: SxsxCapsule,
    pub swapped_to_generation: u64,
}

/// Append-only journal of swapped servers that replays in reverse topological order
/// on any mid-transaction failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RollbackJournal {
    pub tx_id: u64,
    entries: Vec<RollbackEntry>,
}

impl RollbackJournal {
    /// Creates an empty rollback journal for `tx_id`.
    pub fn new(tx_id: u64) -> Self {
        Self {
            tx_id,
            entries: Vec::new(),
        }
    }

    /// Records a server's prior state and `SXSX` capsule before/at swap time.
    pub fn record(&mut self, entry: RollbackEntry) {
        self.entries.push(entry);
    }

    /// Returns the number of recorded entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no servers have been recorded in this journal.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns entries in forward topological swap order.
    pub fn entries(&self) -> &[RollbackEntry] {
        &self.entries
    }

    /// Iterates entries in strict reverse topological order (LIFO) for rollback.
    pub fn reverse_iter(&self) -> core::iter::Rev<core::slice::Iter<'_, RollbackEntry>> {
        self.entries.iter().rev()
    }

    /// Returns the server IDs in reverse rollback order.
    pub fn rollback_order(&self) -> Vec<String> {
        self.reverse_iter()
            .map(|entry| entry.server_id.clone())
            .collect()
    }
}

/// Quiesce phase measurement returned by the backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuiesceResult {
    /// Elapsed time to drain in-flight IPC and quiesce the server, in microseconds.
    pub quiesce_us: u64,
    /// Number of client connections dropped during quiesce (must be `0`).
    pub dropped_clients: u32,
}

/// Hydration phase measurement returned by the backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HydrateResult {
    /// Elapsed time to hydrate the `SXSX` capsule into the new binary, in microseconds.
    pub hydrate_us: u64,
    /// Active clients restored after hydration.
    pub restored_clients: u32,
    /// Number of clients dropped during hydration (must be `0`).
    pub dropped_clients: u32,
}

/// Per-server telemetry collected during a committed `hotswap` step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerSwapTelemetry {
    pub server_id: String,
    pub prior_generation: u64,
    pub new_generation: u64,
    pub quiesce_us: u64,
    pub capsule_bytes: usize,
    pub hydrate_us: u64,
    pub canary_latency_us: u64,
    pub active_clients: u32,
    pub dropped_clients: u32,
}

/// Low-level error reported by a [`HotswapBackend`] step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotswapStepError {
    QuiesceFailed(&'static str),
    CapsuleExportFailed(&'static str),
    BinarySwapFailed(&'static str),
    HydrationFailed(&'static str),
    CanaryExecutionFailed(&'static str),
    RollbackStepFailed(&'static str),
    ResumeFailed(&'static str),
}

impl fmt::Display for HotswapStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QuiesceFailed(msg) => write!(f, "quiesce failed: {msg}"),
            Self::CapsuleExportFailed(msg) => write!(f, "SXSX capsule export failed: {msg}"),
            Self::BinarySwapFailed(msg) => write!(f, "binary swap failed: {msg}"),
            Self::HydrationFailed(msg) => write!(f, "SXSX hydration failed: {msg}"),
            Self::CanaryExecutionFailed(msg) => write!(f, "canary probe execution failed: {msg}"),
            Self::RollbackStepFailed(msg) => write!(f, "rollback step failed: {msg}"),
            Self::ResumeFailed(msg) => write!(f, "resume failed: {msg}"),
        }
    }
}

/// Reason a live `hotswap` transaction aborted and triggered atomic rollback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotswapFailure {
    /// Server quiesce duration met or exceeded the strict `< budget_us` threshold.
    QuiesceBudgetExceeded {
        observed_us: u64,
        budget_us: u64,
    },
    /// One or more clients were dropped during quiesce or hydration.
    ClientsDropped {
        dropped_clients: u32,
    },
    /// Exported `SXSX` capsule failed magic/version/checksum or ownership verification.
    InvalidSxsxCapsule,
    /// Shadow canary health probe rejected the swapped server.
    CanaryProbeFailed(CanaryProbeReport),
    /// Backend reported a step error during quiesce, export, swap, hydrate, or probe.
    BackendError(HotswapStepError),
}

/// Structural or validation error raised by [`HotswapCoordinator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoordinatorError {
    /// Empty server ID is not permitted.
    InvalidServerId,
    /// Attempted to register a server ID that already exists in the DAG.
    DuplicateServerId(String),
    /// Server registry reached [`MAX_SERVERS`].
    TooManyServers { max: usize },
    /// A server declared a dependency that is not registered in the DAG.
    UnknownDependency {
        server: String,
        missing_dependency: String,
    },
    /// The dependency graph contains at least one cycle.
    DependencyCycle {
        involved_servers: Vec<String>,
    },
    /// Transaction contained zero swap targets.
    EmptyTransaction,
    /// Transaction listed the same server ID more than once.
    DuplicateTransactionTarget(String),
    /// Transaction targeted a server ID not registered in the DAG.
    UnknownTransactionTarget(String),
    /// Target generation did not strictly advance past current generation (blocks downgrades and `u64::MAX` wraparound).
    NonMonotonicGeneration {
        server_id: String,
        current_generation: u64,
        target_generation: u64,
    },
    /// Target server is already quiesced from an unfinished or failed operation.
    ServerAlreadyQuiesced(String),
    /// Transaction specified a zero quiesce budget.
    InvalidQuiesceBudget,
    /// A rollback step itself failed while unwinding the journal.
    RollbackFailed {
        server_id: String,
        reason: HotswapStepError,
    },
}

impl fmt::Display for CoordinatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidServerId => write!(f, "server id must not be empty"),
            Self::DuplicateServerId(id) => write!(f, "duplicate server id: {id}"),
            Self::TooManyServers { max } => write!(f, "server registry capacity exceeded (max {max})"),
            Self::UnknownDependency {
                server,
                missing_dependency,
            } => write!(
                f,
                "server '{server}' depends on unknown server '{missing_dependency}'"
            ),
            Self::DependencyCycle { involved_servers } => {
                write!(f, "dependency cycle involving {} servers", involved_servers.len())
            }
            Self::EmptyTransaction => write!(f, "hotswap transaction has no targets"),
            Self::DuplicateTransactionTarget(id) => {
                write!(f, "duplicate target server in transaction: {id}")
            }
            Self::UnknownTransactionTarget(id) => {
                write!(f, "unknown target server in transaction: {id}")
            }
            Self::NonMonotonicGeneration {
                server_id,
                current_generation,
                target_generation,
            } => write!(
                f,
                "non-monotonic target generation {target_generation} for '{server_id}' (current {current_generation})"
            ),
            Self::ServerAlreadyQuiesced(id) => {
                write!(f, "server '{id}' is already quiesced")
            }
            Self::InvalidQuiesceBudget => write!(f, "quiesce budget must be > 0 us"),
            Self::RollbackFailed { server_id, reason } => {
                write!(f, "rollback failed for '{server_id}': {reason}")
            }
        }
    }
}

/// Final outcome of [`HotswapCoordinator::execute_transaction`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransactionOutcome {
    /// Every target server swapped, hydrated, and passed its canary probe, with
    /// the reported client counts unchanged and no reboot.
    Committed {
        tx_id: u64,
        execution_order: Vec<String>,
        telemetry: Vec<ServerSwapTelemetry>,
        total_quiesce_us: u64,
        max_server_quiesce_us: u64,
        total_dropped_clients: u32,
        reboot_required: bool,
    },
    /// A target server failed; every already-swapped server was atomically rolled
    /// back in reverse topological order with zero `Reboot`.
    RolledBack {
        tx_id: u64,
        failed_server: String,
        failure: HotswapFailure,
        attempted_order: Vec<String>,
        rollback_order: Vec<String>,
        rolled_back_count: usize,
        journal: RollbackJournal,
        total_dropped_clients: u32,
        reboot_required: bool,
    },
}

impl TransactionOutcome {
    /// Returns `true` if the transaction committed across all targets.
    pub fn is_committed(&self) -> bool {
        matches!(self, Self::Committed { .. })
    }

    /// Returns `true` if the transaction aborted and rolled back cleanly.
    pub fn is_rolled_back(&self) -> bool {
        matches!(self, Self::RolledBack { .. })
    }

    /// Returns whether a `Reboot` is required (always `false`: commit and rollback both avoid a reboot).
    pub fn reboot_required(&self) -> bool {
        match self {
            Self::Committed {
                reboot_required, ..
            }
            | Self::RolledBack {
                reboot_required, ..
            } => *reboot_required,
        }
    }

    /// Returns total dropped clients observed across the transaction.
    pub fn total_dropped_clients(&self) -> u32 {
        match self {
            Self::Committed {
                total_dropped_clients,
                ..
            }
            | Self::RolledBack {
                total_dropped_clients,
                ..
            } => *total_dropped_clients,
        }
    }
}

/// Backend interface executed by [`HotswapCoordinator`] for each lifecycle phase.
pub trait HotswapBackend {
    /// Quiesces the server and drains in-flight requests within the `< 4 ms` budget.
    fn quiesce(&mut self, server: &ServerNode) -> Result<QuiesceResult, HotswapStepError>;

    /// Resumes normal request dispatch on a quiesced server.
    fn resume(&mut self, server_id: &str) -> Result<(), HotswapStepError>;

    /// Exports a verified `SXSX` live-state capsule from the quiesced server.
    fn export_capsule(&mut self, server: &ServerNode) -> Result<SxsxCapsule, HotswapStepError>;

    /// Atomically swaps the server's executable image to `(new_generation, new_digest)`.
    fn swap_binary(
        &mut self,
        server_id: &str,
        new_generation: u64,
        new_digest: [u8; 32],
    ) -> Result<(), HotswapStepError>;

    /// Hydrates the exported `SXSX` capsule into the newly swapped server instance.
    fn hydrate(
        &mut self,
        server_id: &str,
        capsule: &SxsxCapsule,
        target_generation: u64,
    ) -> Result<HydrateResult, HotswapStepError>;

    /// Executes a shadow canary health probe against the hydrated server.
    fn run_canary_probe(
        &mut self,
        server_id: &str,
        expected_clients: u32,
    ) -> Result<CanarySample, HotswapStepError>;

    /// Restores a server to its exact prior generation, binary digest, and `SXSX` capsule.
    fn rollback_server(&mut self, entry: &RollbackEntry) -> Result<(), HotswapStepError>;
}

/// Stack-allocated bitset covering up to [`MAX_SERVERS`] dense node slots.
const TARGET_BITSET_WORDS: usize = (MAX_SERVERS + 63) / 64;

/// Cached dense topological order and inverse rank map for a [`HotswapCoordinator`].
/// Invalidated whenever a new server is registered.
#[derive(Clone, Debug)]
struct TopoCache {
    /// Dense node slot indices in exact lexicographical Kahn order.
    order: Vec<usize>,
    /// Maps dense node slot index -> position in `order`.
    rank: Vec<usize>,
}

/// Multi-server dependency-ordered `hotswap` transaction coordinator.
#[derive(Clone, Debug, Default)]
pub struct HotswapCoordinator {
    servers: BTreeMap<String, usize>,
    nodes: Vec<ServerNode>,
    topo_cache: Option<TopoCache>,
}

impl HotswapCoordinator {
    /// Creates an empty [`HotswapCoordinator`].
    pub fn new() -> Self {
        Self {
            servers: BTreeMap::new(),
            nodes: Vec::new(),
            topo_cache: None,
        }
    }

    /// Registers a [`ServerNode`] in the dependency DAG.
    ///
    /// Rejects empty, oversized, and duplicate server IDs.
    pub fn register_server(&mut self, node: ServerNode) -> Result<(), CoordinatorError> {
        if node.id.is_empty() || node.id.len() > MAX_SERVER_ID_BYTES {
            return Err(CoordinatorError::InvalidServerId);
        }
        if self.servers.contains_key(&node.id) {
            return Err(CoordinatorError::DuplicateServerId(node.id));
        }
        if self.nodes.len() >= MAX_SERVERS {
            return Err(CoordinatorError::TooManyServers { max: MAX_SERVERS });
        }
        let slot = self.nodes.len();
        self.servers.insert(node.id.clone(), slot);
        self.nodes.push(node);
        self.topo_cache = None;
        Ok(())
    }

    /// Returns a reference to a registered server by ID.
    pub fn server(&self, id: &str) -> Option<&ServerNode> {
        self.servers.get(id).and_then(|&slot| self.nodes.get(slot))
    }

    /// Returns the number of registered servers.
    pub fn server_count(&self) -> usize {
        self.nodes.len()
    }

    /// Computes exact deterministic Kahn topological order over dense `u16`
    /// indices in lexicographical `server_id` order, using a flat CSR adjacency
    /// list and generation-stamped edge deduplication (zero per-node map/set
    /// allocations, zero `String` clones on the valid path).
    fn compute_topo_cache(&self) -> Result<TopoCache, CoordinatorError> {
        let n = self.nodes.len();
        if n == 0 {
            return Ok(TopoCache {
                order: Vec::new(),
                rank: Vec::new(),
            });
        }

        // `self.servers` iterates in exact lexicographical `server_id` order.
        let mut lex_to_slot: Vec<usize> = Vec::with_capacity(n);
        let mut slot_to_lex: Vec<u16> = vec![0; n];
        for (lex, &slot) in self.servers.values().enumerate() {
            lex_to_slot.push(slot);
            slot_to_lex[slot] = lex as u16;
        }

        // 1. Validate dependencies once and collect deduplicated (parent, child) edges.
        let mut in_degree: Vec<u16> = vec![0; n];
        let mut out_degree: Vec<u16> = vec![0; n];
        let mut dep_seen: Vec<u16> = vec![0; n];
        let mut raw_edges: Vec<(u16, u16)> = Vec::with_capacity(n);

        for (child_lex, &child_slot) in lex_to_slot.iter().enumerate() {
            // `n <= MAX_SERVERS (4_096) < u16::MAX`, so `stamp` is unique and non-zero.
            let stamp = (child_lex as u16) + 1;
            let node = &self.nodes[child_slot];
            for dep in &node.dependencies {
                let Some(&dep_slot) = self.servers.get(dep.as_str()) else {
                    return Err(CoordinatorError::UnknownDependency {
                        server: node.id.clone(),
                        missing_dependency: dep.clone(),
                    });
                };
                let parent_lex = slot_to_lex[dep_slot];
                let parent_idx = parent_lex as usize;
                // Deduplicate repeated dependency edges while preserving self-loop detection.
                if dep_seen[parent_idx] != stamp {
                    dep_seen[parent_idx] = stamp;
                    in_degree[child_lex] += 1;
                    out_degree[parent_idx] += 1;
                    raw_edges.push((parent_lex, child_lex as u16));
                }
            }
        }

        // 2. Pack flat CSR adjacency array in one prefix-sum pass.
        let mut offsets: Vec<usize> = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut running = 0usize;
        for &deg in &out_degree {
            running += deg as usize;
            offsets.push(running);
        }
        let mut cursor: Vec<usize> = offsets[..n].to_vec();
        let mut children: Vec<u16> = vec![0; raw_edges.len()];
        for (parent_lex, child_lex) in raw_edges {
            let p = parent_lex as usize;
            let pos = cursor[p];
            children[pos] = child_lex;
            cursor[p] = pos + 1;
        }

        // 3. Seed min-heap with all zero-in-degree roots (exact lex tie-breaking).
        let mut ready: BinaryHeap<Reverse<u16>> = BinaryHeap::new();
        for (lex, &deg) in in_degree.iter().enumerate() {
            if deg == 0 {
                ready.push(Reverse(lex as u16));
            }
        }

        // 4. Pop lexicographically smallest ready node, decrementing dependents.
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut rank: Vec<usize> = vec![0; n];
        while let Some(Reverse(parent_lex)) = ready.pop() {
            let p = parent_lex as usize;
            let slot = lex_to_slot[p];
            rank[slot] = order.len();
            order.push(slot);

            for &child_lex in &children[offsets[p]..offsets[p + 1]] {
                let c = child_lex as usize;
                in_degree[c] = in_degree[c].saturating_sub(1);
                if in_degree[c] == 0 {
                    ready.push(Reverse(child_lex));
                }
            }
        }

        // 5. Any unvisited node implies a cycle in the dependency graph.
        if order.len() != n {
            let mut visited = vec![false; n];
            for &slot in &order {
                visited[slot] = true;
            }
            let mut involved_servers = Vec::with_capacity(n - order.len());
            for &slot in &lex_to_slot {
                if !visited[slot] {
                    involved_servers.push(self.nodes[slot].id.clone());
                }
            }
            return Err(CoordinatorError::DependencyCycle { involved_servers });
        }

        Ok(TopoCache { order, rank })
    }

    /// Computes the exact deterministic topological order over all registered
    /// servers using Kahn's algorithm with lexicographical tie-breaking.
    ///
    /// Refuses missing dependencies and any dependency cycle (including self-loops).
    pub fn topological_order(&self) -> Result<Vec<String>, CoordinatorError> {
        let computed;
        let cache = match self.topo_cache.as_ref() {
            Some(c) => c,
            None => {
                computed = self.compute_topo_cache()?;
                &computed
            }
        };
        Ok(cache
            .order
            .iter()
            .map(|&slot| self.nodes[slot].id.clone())
            .collect())
    }

    /// Validates transaction targets in input order using a zero-alloc stack bitset
    /// for duplicate detection, returning `(slot, target_idx)` pairs.
    fn validate_transaction_targets(
        &self,
        tx: &HotswapTransaction,
    ) -> Result<Vec<(usize, usize)>, CoordinatorError> {
        if tx.quiesce_budget_us == 0 {
            return Err(CoordinatorError::InvalidQuiesceBudget);
        }
        if tx.targets.is_empty() {
            return Err(CoordinatorError::EmptyTransaction);
        }

        let mut seen_bits = [0u64; TARGET_BITSET_WORDS];
        let mut planned: Vec<(usize, usize)> = Vec::with_capacity(tx.targets.len());
        for (target_idx, target) in tx.targets.iter().enumerate() {
            let Some(&slot) = self.servers.get(target.server_id.as_str()) else {
                return Err(CoordinatorError::UnknownTransactionTarget(
                    target.server_id.clone(),
                ));
            };
            let word = slot >> 6;
            let mask = 1u64 << (slot & 63);
            if seen_bits[word] & mask != 0 {
                return Err(CoordinatorError::DuplicateTransactionTarget(
                    target.server_id.clone(),
                ));
            }
            seen_bits[word] |= mask;

            let node = &self.nodes[slot];
            if node.quiesced {
                return Err(CoordinatorError::ServerAlreadyQuiesced(
                    target.server_id.clone(),
                ));
            }
            if target.target_generation <= node.generation {
                return Err(CoordinatorError::NonMonotonicGeneration {
                    server_id: target.server_id.clone(),
                    current_generation: node.generation,
                    target_generation: target.target_generation,
                });
            }
            planned.push((slot, target_idx));
        }

        Ok(planned)
    }

    /// Validates a [`HotswapTransaction`] and returns its target server IDs in
    /// exact `boot_dag` topological order.
    pub fn plan_transaction_order(
        &self,
        tx: &HotswapTransaction,
    ) -> Result<Vec<String>, CoordinatorError> {
        let mut planned = self.validate_transaction_targets(tx)?;
        let computed;
        let cache = match self.topo_cache.as_ref() {
            Some(c) => c,
            None => {
                computed = self.compute_topo_cache()?;
                &computed
            }
        };
        planned.sort_unstable_by_key(|&(slot, _)| cache.rank[slot]);
        Ok(planned
            .into_iter()
            .map(|(slot, _)| self.nodes[slot].id.clone())
            .collect())
    }

    /// Executes an atomic multi-server live `hotswap` transaction.
    ///
    /// On any failure (quiesce budget overrun, dropped clients, invalid `SXSX`
    /// capsule, binary swap error, hydration error, or shadow canary probe
    /// rejection), atomically rolls back all already-swapped servers in reverse
    /// topological order using the [`RollbackJournal`].
    pub fn execute_transaction<B: HotswapBackend>(
        &mut self,
        tx: &HotswapTransaction,
        backend: &mut B,
    ) -> Result<TransactionOutcome, CoordinatorError> {
        let mut planned = self.validate_transaction_targets(tx)?;
        if self.topo_cache.is_none() {
            self.topo_cache = Some(self.compute_topo_cache()?);
        }
        if let Some(cache) = self.topo_cache.as_ref() {
            planned.sort_unstable_by_key(|&(slot, _)| cache.rank[slot]);
        }

        let count = planned.len();
        let mut journal = RollbackJournal::new(tx.tx_id);
        let mut journal_slots: Vec<usize> = Vec::with_capacity(count);
        let mut telemetry: Vec<ServerSwapTelemetry> = Vec::with_capacity(count);
        let mut attempted_order: Vec<String> = Vec::with_capacity(count);
        let mut total_quiesce_us: u64 = 0;
        let mut max_server_quiesce_us: u64 = 0;
        // Servers that passed every check, still quiesced: (slot, target_idx,
        // restored clients, journal_idx). They resume only once the whole
        // transaction has passed, so a later failure cannot roll back work a
        // resumed server already acknowledged.
        let mut passed: Vec<(usize, usize, u32, usize)> = Vec::with_capacity(count);

        for &(slot, target_idx) in &planned {
            let target = &tx.targets[target_idx];
            let server_id = target.server_id.as_str();
            attempted_order.push(target.server_id.clone());

            let prior_generation = self.nodes[slot].generation;
            let prior_binary_digest = self.nodes[slot].binary_digest;
            let prior_active_clients = self.nodes[slot].active_clients;

            // Step 1: Quiesce (within budget_us, client count unchanged).
            let quiesce_res = match backend.quiesce(&self.nodes[slot]) {
                Ok(res) => res,
                Err(err) => {
                    return self.abort_and_rollback(
                        tx.tx_id,
                        target.server_id.clone(),
                        HotswapFailure::BackendError(err),
                        attempted_order,
                        journal,
                        &journal_slots,
                        0,
                        backend,
                    );
                }
            };

            self.nodes[slot].quiesced = true;

            if quiesce_res.dropped_clients > 0 {
                return self.resume_and_abort(
                    tx.tx_id,
                    slot,
                    target.server_id.clone(),
                    HotswapFailure::ClientsDropped {
                        dropped_clients: quiesce_res.dropped_clients,
                    },
                    attempted_order,
                    journal,
                    &journal_slots,
                    quiesce_res.dropped_clients,
                    backend,
                );
            }

            if quiesce_res.quiesce_us >= tx.quiesce_budget_us {
                return self.resume_and_abort(
                    tx.tx_id,
                    slot,
                    target.server_id.clone(),
                    HotswapFailure::QuiesceBudgetExceeded {
                        observed_us: quiesce_res.quiesce_us,
                        budget_us: tx.quiesce_budget_us,
                    },
                    attempted_order,
                    journal,
                    &journal_slots,
                    0,
                    backend,
                );
            }

            // Step 2: Export and verify SXSX capsule.
            let capsule = match backend.export_capsule(&self.nodes[slot]) {
                Ok(cap) => cap,
                Err(err) => {
                    return self.resume_and_abort(
                        tx.tx_id,
                        slot,
                        target.server_id.clone(),
                        HotswapFailure::BackendError(err),
                        attempted_order,
                        journal,
                        &journal_slots,
                        0,
                        backend,
                    );
                }
            };

            if !capsule.verify()
                || capsule.server_id != server_id
                || capsule.generation != prior_generation
                || !crate::sxsx_capsule::ct_eq_32(
                    &capsule.binary_digest,
                    &prior_binary_digest,
                )
                || capsule.active_clients != prior_active_clients
            {
                return self.resume_and_abort(
                    tx.tx_id,
                    slot,
                    target.server_id.clone(),
                    HotswapFailure::InvalidSxsxCapsule,
                    attempted_order,
                    journal,
                    &journal_slots,
                    0,
                    backend,
                );
            }

            let capsule_bytes = capsule.wire_bytes();

            // Record rollback entry BEFORE mutating the binary so any failure in
            // swap, hydrate, or canary probe unwinds this server first. Moving
            // `capsule` directly into the journal avoids cloning the payload.
            let journal_idx = journal.len();
            journal.record(RollbackEntry {
                server_id: target.server_id.clone(),
                prior_generation,
                prior_binary_digest,
                prior_capsule: capsule,
                swapped_to_generation: target.target_generation,
            });
            journal_slots.push(slot);

            // Step 3: Swap binary.
            if let Err(err) = backend.swap_binary(
                server_id,
                target.target_generation,
                target.target_binary_digest,
            ) {
                return self.abort_and_rollback(
                    tx.tx_id,
                    target.server_id.clone(),
                    HotswapFailure::BackendError(err),
                    attempted_order,
                    journal,
                    &journal_slots,
                    0,
                    backend,
                );
            }

            // Step 4: Hydrate SXSX capsule into new binary.
            let hydrate_res = match backend.hydrate(
                server_id,
                &journal.entries[journal_idx].prior_capsule,
                target.target_generation,
            ) {
                Ok(res) => res,
                Err(err) => {
                    return self.abort_and_rollback(
                        tx.tx_id,
                        target.server_id.clone(),
                        HotswapFailure::BackendError(err),
                        attempted_order,
                        journal,
                        &journal_slots,
                        0,
                        backend,
                    );
                }
            };

            if hydrate_res.dropped_clients > 0
                || hydrate_res.restored_clients != prior_active_clients
            {
                let dropped = if hydrate_res.dropped_clients > 0 {
                    hydrate_res.dropped_clients
                } else {
                    prior_active_clients.abs_diff(hydrate_res.restored_clients)
                };
                return self.abort_and_rollback(
                    tx.tx_id,
                    target.server_id.clone(),
                    HotswapFailure::ClientsDropped {
                        dropped_clients: dropped,
                    },
                    attempted_order,
                    journal,
                    &journal_slots,
                    dropped,
                    backend,
                );
            }

            // Step 5: Run shadow canary health probe.
            let canary_sample = match backend.run_canary_probe(server_id, prior_active_clients) {
                Ok(sample) => sample,
                Err(err) => {
                    return self.abort_and_rollback(
                        tx.tx_id,
                        target.server_id.clone(),
                        HotswapFailure::BackendError(err),
                        attempted_order,
                        journal,
                        &journal_slots,
                        0,
                        backend,
                    );
                }
            };

            if target
                .canary_probe
                .check(prior_active_clients, canary_sample)
                .is_some()
            {
                let canary_report =
                    target
                        .canary_probe
                        .evaluate(server_id, prior_active_clients, canary_sample);
                return self.abort_and_rollback(
                    tx.tx_id,
                    target.server_id.clone(),
                    HotswapFailure::CanaryProbeFailed(canary_report),
                    attempted_order,
                    journal,
                    &journal_slots,
                    0,
                    backend,
                );
            }

            // This server passed; keep it quiesced until every target has.
            passed.push((slot, target_idx, hydrate_res.restored_clients, journal_idx));

            total_quiesce_us = total_quiesce_us.saturating_add(quiesce_res.quiesce_us);
            if quiesce_res.quiesce_us > max_server_quiesce_us {
                max_server_quiesce_us = quiesce_res.quiesce_us;
            }

            telemetry.push(ServerSwapTelemetry {
                server_id: target.server_id.clone(),
                prior_generation,
                new_generation: target.target_generation,
                quiesce_us: quiesce_res.quiesce_us,
                capsule_bytes,
                hydrate_us: hydrate_res.hydrate_us,
                canary_latency_us: canary_sample.latency_us,
                active_clients: hydrate_res.restored_clients,
                dropped_clients: 0,
            });
        }

        // Every target passed: commit and resume normal dispatch, in order.
        // Payloads remain inside `journal` until every `resume` succeeds so a
        // commit-time resume failure can roll back with intact capsules.
        for &(slot, target_idx, clients, _) in &passed {
            let target = &tx.targets[target_idx];
            if let Err(err) = backend.resume(target.server_id.as_str()) {
                return self.abort_and_rollback(
                    tx.tx_id,
                    target.server_id.clone(),
                    HotswapFailure::BackendError(err),
                    attempted_order,
                    journal,
                    &journal_slots,
                    0,
                    backend,
                );
            }
            let node = &mut self.nodes[slot];
            node.generation = target.target_generation;
            node.binary_digest = target.target_binary_digest;
            node.active_clients = clients;
            node.quiesced = false;
        }

        // Infallible commit point: move capsule payloads without cloning.
        for (slot, _, _, journal_idx) in passed {
            self.nodes[slot].state_payload =
                core::mem::take(&mut journal.entries[journal_idx].prior_capsule.payload);
        }

        Ok(TransactionOutcome::Committed {
            tx_id: tx.tx_id,
            execution_order: attempted_order,
            telemetry,
            total_quiesce_us,
            max_server_quiesce_us,
            total_dropped_clients: 0,
            reboot_required: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn resume_and_abort<B: HotswapBackend>(
        &mut self,
        tx_id: u64,
        slot: usize,
        server_id: String,
        failure: HotswapFailure,
        attempted_order: Vec<String>,
        journal: RollbackJournal,
        journal_slots: &[usize],
        total_dropped_clients: u32,
        backend: &mut B,
    ) -> Result<TransactionOutcome, CoordinatorError> {
        let resume_res = backend.resume(&server_id);
        if resume_res.is_ok() {
            self.nodes[slot].quiesced = false;
        }
        let outcome = self.abort_and_rollback(
            tx_id,
            server_id.clone(),
            failure,
            attempted_order,
            journal,
            journal_slots,
            total_dropped_clients,
            backend,
        )?;
        if let Err(reason) = resume_res {
            return Err(CoordinatorError::RollbackFailed { server_id, reason });
        }
        Ok(outcome)
    }

    #[allow(clippy::too_many_arguments)]
    fn abort_and_rollback<B: HotswapBackend>(
        &mut self,
        tx_id: u64,
        failed_server: String,
        failure: HotswapFailure,
        attempted_order: Vec<String>,
        journal: RollbackJournal,
        journal_slots: &[usize],
        total_dropped_clients: u32,
        backend: &mut B,
    ) -> Result<TransactionOutcome, CoordinatorError> {
        let mut rollback_order: Vec<String> = Vec::with_capacity(journal.len());

        for (entry, &slot) in journal.reverse_iter().zip(journal_slots.iter().rev()) {
            let failed = |reason| CoordinatorError::RollbackFailed {
                server_id: entry.server_id.clone(),
                reason,
            };
            // A server that already resumed (only possible when a later resume
            // failed at commit) is quiesced again before its state is restored.
            if !self.nodes[slot].quiesced {
                backend.quiesce(&self.nodes[slot]).map_err(&failed)?;
                self.nodes[slot].quiesced = true;
            }
            backend.rollback_server(entry).map_err(&failed)?;
            {
                let node = &mut self.nodes[slot];
                node.generation = entry.prior_generation;
                node.binary_digest = entry.prior_binary_digest;
                node.active_clients = entry.prior_capsule.active_clients;
                node.state_payload = entry.prior_capsule.payload.clone();
            }
            backend.resume(&entry.server_id).map_err(&failed)?;
            self.nodes[slot].quiesced = false;

            rollback_order.push(entry.server_id.clone());
        }

        let rolled_back_count = rollback_order.len();
        Ok(TransactionOutcome::RolledBack {
            tx_id,
            failed_server,
            failure,
            attempted_order,
            rollback_order,
            rolled_back_count,
            journal,
            total_dropped_clients,
            reboot_required: false,
        })
    }
}

/// Fault-injection hook for [`SimulatedHotswapBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimulatedFault {
    /// Override quiesce latency (e.g. `>= 4_000 us` to trigger budget overrun).
    QuiesceLatencyUs(u64),
    /// Flip a bit in the exported `SXSX` capsule payload to simulate corruption.
    CorruptExportedCapsule,
    /// Fail binary swap with an error.
    BinarySwapFailure,
    /// Fail `SXSX` capsule hydration with an error.
    HydrationFailure,
    /// Return a failing shadow canary sample (latency spike, client drop, or invariant bit loss).
    CanarySampleOverride(CanarySample),
    /// Fail the first `resume` of this server (later resumes succeed).
    ResumeFailureOnce,
}

/// Deterministic in-memory [`HotswapBackend`] for dry-runs, telemetry verification,
/// and fault-injection testing.
#[derive(Clone, Debug, Default)]
pub struct SimulatedHotswapBackend {
    pub default_quiesce_us: u64,
    pub default_hydrate_us: u64,
    pub default_canary_latency_us: u64,
    quiesce_overrides: BTreeMap<String, u64>,
    faults: BTreeMap<String, SimulatedFault>,
    pub event_log: Vec<String>,
}

impl SimulatedHotswapBackend {
    /// Creates a healthy simulated backend with sub-millisecond defaults (`850 us` quiesce).
    pub fn new() -> Self {
        Self {
            default_quiesce_us: 850,
            default_hydrate_us: 420,
            default_canary_latency_us: 310,
            quiesce_overrides: BTreeMap::new(),
            faults: BTreeMap::new(),
            event_log: Vec::new(),
        }
    }

    /// Sets a deterministic per-server quiesce duration in microseconds.
    pub fn set_quiesce_us(&mut self, server_id: impl Into<String>, quiesce_us: u64) {
        self.quiesce_overrides.insert(server_id.into(), quiesce_us);
    }

    /// Injects a deterministic fault for a specific server.
    pub fn inject_fault(&mut self, server_id: impl Into<String>, fault: SimulatedFault) {
        self.faults.insert(server_id.into(), fault);
    }
}

impl HotswapBackend for SimulatedHotswapBackend {
    fn quiesce(&mut self, server: &ServerNode) -> Result<QuiesceResult, HotswapStepError> {
        let mut quiesce_us = self
            .quiesce_overrides
            .get(&server.id)
            .copied()
            .unwrap_or(self.default_quiesce_us);
        if let Some(SimulatedFault::QuiesceLatencyUs(override_us)) = self.faults.get(&server.id) {
            quiesce_us = *override_us;
        }
        self.event_log
            .push(alloc::format!("quiesce:{}:{}us", server.id, quiesce_us));
        Ok(QuiesceResult {
            quiesce_us,
            dropped_clients: 0,
        })
    }

    fn resume(&mut self, server_id: &str) -> Result<(), HotswapStepError> {
        if let Some(SimulatedFault::ResumeFailureOnce) = self.faults.get(server_id) {
            self.faults.remove(server_id);
            self.event_log.push(alloc::format!("resume-failed:{server_id}"));
            return Err(HotswapStepError::ResumeFailed("injected resume failure"));
        }
        self.event_log.push(alloc::format!("resume:{server_id}"));
        Ok(())
    }

    fn export_capsule(&mut self, server: &ServerNode) -> Result<SxsxCapsule, HotswapStepError> {
        let mut capsule = SxsxCapsule::new(
            server.id.clone(),
            server.generation,
            server.binary_digest,
            server.active_clients,
            server.state_payload.clone(),
        );
        if let Some(SimulatedFault::CorruptExportedCapsule) = self.faults.get(&server.id) {
            if let Some(first) = capsule.payload.first_mut() {
                *first ^= 0x01;
            } else {
                capsule.checksum ^= 0x01;
            }
        }
        self.event_log
            .push(alloc::format!("export:{}:gen{}", server.id, server.generation));
        Ok(capsule)
    }

    fn swap_binary(
        &mut self,
        server_id: &str,
        new_generation: u64,
        _new_digest: [u8; 32],
    ) -> Result<(), HotswapStepError> {
        self.event_log
            .push(alloc::format!("swap:{server_id}:gen{new_generation}"));
        if let Some(SimulatedFault::BinarySwapFailure) = self.faults.get(server_id) {
            return Err(HotswapStepError::BinarySwapFailed(
                "injected binary swap failure",
            ));
        }
        Ok(())
    }

    fn hydrate(
        &mut self,
        server_id: &str,
        capsule: &SxsxCapsule,
        target_generation: u64,
    ) -> Result<HydrateResult, HotswapStepError> {
        self.event_log.push(alloc::format!(
            "hydrate:{server_id}:gen{target_generation}"
        ));
        if let Some(SimulatedFault::HydrationFailure) = self.faults.get(server_id) {
            return Err(HotswapStepError::HydrationFailed(
                "injected SXSX hydration failure",
            ));
        }
        Ok(HydrateResult {
            hydrate_us: self.default_hydrate_us,
            restored_clients: capsule.active_clients,
            dropped_clients: 0,
        })
    }

    fn run_canary_probe(
        &mut self,
        server_id: &str,
        expected_clients: u32,
    ) -> Result<CanarySample, HotswapStepError> {
        self.event_log.push(alloc::format!("canary:{server_id}"));
        if let Some(SimulatedFault::CanarySampleOverride(sample)) = self.faults.get(server_id) {
            return Ok(*sample);
        }
        Ok(CanarySample {
            latency_us: self.default_canary_latency_us,
            observed_clients: expected_clients,
            passed_invariants_mask: DEFAULT_REQUIRED_INVARIANTS,
        })
    }

    fn rollback_server(&mut self, entry: &RollbackEntry) -> Result<(), HotswapStepError> {
        self.event_log.push(alloc::format!(
            "rollback:{}:gen{}",
            entry.server_id, entry.prior_generation
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn digest(seed: u8) -> [u8; 32] {
        let mut out = [0u8; 32];
        let mut i = 0usize;
        while i < 32 {
            out[i] = seed.wrapping_add(i as u8);
            i += 1;
        }
        out
    }

    fn build_seven_server_boot_dag() -> HotswapCoordinator {
        let mut coord = HotswapCoordinator::new();
        // Register intentionally out of order to prove topological sorting.
        let nodes = vec![
            ServerNode::new(
                "silk-shell",
                vec!["sexdisplay".to_string()],
                10,
                digest(0x70),
                24,
                b"shell-state-v10".to_vec(),
            ),
            ServerNode::new(
                "sexnet",
                vec!["sexfiles".to_string()],
                10,
                digest(0x40),
                64,
                b"net-sockets-v10".to_vec(),
            ),
            ServerNode::new(
                "collar",
                vec![],
                10,
                digest(0x10),
                128,
                b"collar-caps-v10".to_vec(),
            ),
            ServerNode::new(
                "sexdisplay",
                vec!["sexbell".to_string()],
                10,
                digest(0x60),
                16,
                b"display-surfaces-v10".to_vec(),
            ),
            ServerNode::new(
                "sexfiles",
                vec!["sexdrive".to_string()],
                10,
                digest(0x30),
                48,
                b"vfs-inodes-v10".to_vec(),
            ),
            ServerNode::new(
                "sexbell",
                vec!["sexnet".to_string()],
                10,
                digest(0x50),
                32,
                b"bell-queues-v10".to_vec(),
            ),
            ServerNode::new(
                "sexdrive",
                vec!["collar".to_string()],
                10,
                digest(0x20),
                12,
                b"blk-cache-v10".to_vec(),
            ),
        ];
        for node in nodes {
            coord.register_server(node).expect("valid server node");
        }
        coord
    }

    #[test]
    fn test_seven_server_boot_dag_topological_order() {
        let coord = build_seven_server_boot_dag();
        assert_eq!(coord.server_count(), 7);

        let order = coord
            .topological_order()
            .expect("acyclic 7-server boot_dag must sort cleanly");
        assert_eq!(
            order,
            vec![
                "collar",
                "sexdrive",
                "sexfiles",
                "sexnet",
                "sexbell",
                "sexdisplay",
                "silk-shell",
            ]
        );
    }

    #[test]
    fn test_diamond_dag_deterministic_topological_order() {
        let mut coord = HotswapCoordinator::new();
        coord
            .register_server(ServerNode::new("collar", vec![], 1, digest(1), 10, vec![1]))
            .unwrap();
        coord
            .register_server(ServerNode::new(
                "sexnet",
                vec!["collar".to_string()],
                1,
                digest(2),
                10,
                vec![2],
            ))
            .unwrap();
        coord
            .register_server(ServerNode::new(
                "sexdrive",
                vec!["collar".to_string()],
                1,
                digest(3),
                10,
                vec![3],
            ))
            .unwrap();
        coord
            .register_server(ServerNode::new(
                "silk-shell",
                vec!["sexnet".to_string(), "sexdrive".to_string()],
                1,
                digest(4),
                10,
                vec![4],
            ))
            .unwrap();

        let order = coord.topological_order().unwrap();
        assert_eq!(order, vec!["collar", "sexdrive", "sexnet", "silk-shell"]);
    }

    #[test]
    fn test_cycle_detection_refusal_three_node_cycle() {
        let mut coord = HotswapCoordinator::new();
        coord
            .register_server(ServerNode::new(
                "alpha",
                vec!["gamma".to_string()],
                1,
                digest(1),
                4,
                vec![],
            ))
            .unwrap();
        coord
            .register_server(ServerNode::new(
                "beta",
                vec!["alpha".to_string()],
                1,
                digest(2),
                4,
                vec![],
            ))
            .unwrap();
        coord
            .register_server(ServerNode::new(
                "gamma",
                vec!["beta".to_string()],
                1,
                digest(3),
                4,
                vec![],
            ))
            .unwrap();

        let err = coord
            .topological_order()
            .expect_err("3-node cycle must be refused");
        assert_eq!(
            err,
            CoordinatorError::DependencyCycle {
                involved_servers: vec![
                    "alpha".to_string(),
                    "beta".to_string(),
                    "gamma".to_string(),
                ],
            }
        );
    }

    #[test]
    fn test_cycle_detection_refusal_self_loop() {
        let mut coord = HotswapCoordinator::new();
        coord
            .register_server(ServerNode::new(
                "collar",
                vec!["collar".to_string()],
                1,
                digest(1),
                10,
                vec![],
            ))
            .unwrap();

        let err = coord
            .topological_order()
            .expect_err("self-loop must be refused");
        assert_eq!(
            err,
            CoordinatorError::DependencyCycle {
                involved_servers: vec!["collar".to_string()],
            }
        );
    }

    #[test]
    fn test_duplicate_server_id_rejection() {
        let mut coord = HotswapCoordinator::new();
        coord
            .register_server(ServerNode::new(
                "collar",
                vec![],
                1,
                digest(1),
                10,
                b"orig".to_vec(),
            ))
            .unwrap();

        let err = coord
            .register_server(ServerNode::new(
                "collar",
                vec![],
                2,
                digest(2),
                99,
                b"dup".to_vec(),
            ))
            .expect_err("duplicate server ID must be rejected");
        assert_eq!(err, CoordinatorError::DuplicateServerId("collar".to_string()));
        assert_eq!(coord.server("collar").unwrap().generation, 1);
        assert_eq!(coord.server("collar").unwrap().active_clients, 10);
    }

    #[test]
    fn test_unknown_dependency_refusal() {
        let mut coord = HotswapCoordinator::new();
        coord
            .register_server(ServerNode::new(
                "sexfiles",
                vec!["sexdrive".to_string()],
                1,
                digest(1),
                5,
                vec![],
            ))
            .unwrap();

        let err = coord
            .topological_order()
            .expect_err("missing dependency must be refused");
        assert_eq!(
            err,
            CoordinatorError::UnknownDependency {
                server: "sexfiles".to_string(),
                missing_dependency: "sexdrive".to_string(),
            }
        );
    }

    #[test]
    fn test_successful_zero_drop_four_server_hotswap_transaction() {
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();
        backend.set_quiesce_us("collar", 620);
        backend.set_quiesce_us("sexdrive", 1_150);
        backend.set_quiesce_us("sexfiles", 1_480);
        backend.set_quiesce_us("sexnet", 910);

        // Add targets in scrambled order to verify coordinator enforces DAG order.
        let tx = HotswapTransaction::new(4001)
            .add_target(ServerSwapTarget::new("sexnet", 11, digest(0xA4)))
            .add_target(ServerSwapTarget::new("sexdrive", 11, digest(0xA2)))
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xA1)))
            .add_target(ServerSwapTarget::new("sexfiles", 11, digest(0xA3)));

        let outcome = coord
            .execute_transaction(&tx, &mut backend)
            .expect("transaction should execute cleanly");

        match outcome {
            TransactionOutcome::Committed {
                tx_id,
                execution_order,
                telemetry,
                total_quiesce_us,
                max_server_quiesce_us,
                total_dropped_clients,
                reboot_required,
            } => {
                assert_eq!(tx_id, 4001);
                assert_eq!(
                    execution_order,
                    vec!["collar", "sexdrive", "sexfiles", "sexnet"]
                );
                assert_eq!(telemetry.len(), 4);
                for entry in &telemetry {
                    assert!(
                        entry.quiesce_us < DEFAULT_QUIESCE_BUDGET_US,
                        "quiesce {}us must be < 4000us",
                        entry.quiesce_us
                    );
                    assert_eq!(entry.dropped_clients, 0);
                    assert_eq!(entry.prior_generation, 10);
                    assert_eq!(entry.new_generation, 11);
                }
                assert_eq!(total_quiesce_us, 620 + 1_150 + 1_480 + 910);
                assert_eq!(max_server_quiesce_us, 1_480);
                assert_eq!(total_dropped_clients, 0);
                assert!(!reboot_required);
            }
            other => panic!("expected Committed, got {other:?}"),
        }

        // Verify updated generations and untouched downstream servers.
        assert_eq!(coord.server("collar").unwrap().generation, 11);
        assert_eq!(coord.server("sexdrive").unwrap().generation, 11);
        assert_eq!(coord.server("sexfiles").unwrap().generation, 11);
        assert_eq!(coord.server("sexnet").unwrap().generation, 11);
        assert_eq!(coord.server("sexbell").unwrap().generation, 10);
        assert_eq!(coord.server("sexdisplay").unwrap().generation, 10);
        assert_eq!(coord.server("silk-shell").unwrap().generation, 10);
    }

    #[test]
    fn test_mid_transaction_canary_failure_triggers_reverse_order_rollback() {
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();

        // Inject an invariant violation during the 3rd server's canary probe.
        backend.inject_fault(
            "sexfiles",
            SimulatedFault::CanarySampleOverride(CanarySample {
                latency_us: 450,
                observed_clients: 48,
                passed_invariants_mask: INVARIANT_IPC_RESPONSIVE, // missing CAPS + STATE
            }),
        );

        let tx = HotswapTransaction::new(4002)
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xB1)))
            .add_target(ServerSwapTarget::new("sexdrive", 11, digest(0xB2)))
            .add_target(ServerSwapTarget::new("sexfiles", 11, digest(0xB3)))
            .add_target(ServerSwapTarget::new("sexnet", 11, digest(0xB4)));

        let outcome = coord
            .execute_transaction(&tx, &mut backend)
            .expect("rollback must succeed cleanly");

        match outcome {
            TransactionOutcome::RolledBack {
                tx_id,
                failed_server,
                failure,
                attempted_order,
                rollback_order,
                rolled_back_count,
                journal,
                total_dropped_clients,
                reboot_required,
            } => {
                assert_eq!(tx_id, 4002);
                assert_eq!(failed_server, "sexfiles");
                assert!(matches!(failure, HotswapFailure::CanaryProbeFailed(_)));
                assert_eq!(attempted_order, vec!["collar", "sexdrive", "sexfiles"]);
                // Strict reverse topological order!
                assert_eq!(rollback_order, vec!["sexfiles", "sexdrive", "collar"]);
                assert_eq!(rolled_back_count, 3);
                assert_eq!(journal.rollback_order(), rollback_order);
                assert_eq!(total_dropped_clients, 0);
                assert!(!reboot_required);
            }
            other => panic!("expected RolledBack, got {other:?}"),
        }

        // Verify exact pre-transaction restoration across every server.
        assert_eq!(coord.server("collar").unwrap().generation, 10);
        assert_eq!(coord.server("collar").unwrap().binary_digest, digest(0x10));
        assert_eq!(coord.server("collar").unwrap().active_clients, 128);
        assert_eq!(coord.server("sexdrive").unwrap().generation, 10);
        assert_eq!(coord.server("sexdrive").unwrap().binary_digest, digest(0x20));
        assert_eq!(coord.server("sexfiles").unwrap().generation, 10);
        assert_eq!(coord.server("sexfiles").unwrap().binary_digest, digest(0x30));
        assert_eq!(coord.server("sexnet").unwrap().generation, 10);
    }

    fn log_pos(log: &[String], entry: &str) -> usize {
        log.iter()
            .position(|e| e == entry)
            .unwrap_or_else(|| panic!("missing event {entry} in {log:?}"))
    }

    #[test]
    fn test_no_server_resumes_before_every_target_passes() {
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();
        backend.inject_fault(
            "sexdrive",
            SimulatedFault::CanarySampleOverride(CanarySample {
                latency_us: 450,
                observed_clients: 0,
                passed_invariants_mask: 0,
            }),
        );
        let tx = HotswapTransaction::new(4100)
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xD1)))
            .add_target(ServerSwapTarget::new("sexdrive", 11, digest(0xD2)));
        let outcome = coord.execute_transaction(&tx, &mut backend).unwrap();
        assert!(outcome.is_rolled_back());

        // collar passed but never served requests on the new generation: its
        // only resume comes after its rollback.
        let log = &backend.event_log;
        assert_eq!(log.iter().filter(|e| *e == "resume:collar").count(), 1);
        assert!(log_pos(log, "rollback:collar:gen10") < log_pos(log, "resume:collar"));
        assert!(log_pos(log, "rollback:sexdrive:gen10") < log_pos(log, "resume:sexdrive"));
        assert!(!coord.server("collar").unwrap().quiesced);

        // On success, resumes happen only after the last canary.
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();
        let outcome = coord.execute_transaction(&tx, &mut backend).unwrap();
        assert!(outcome.is_committed());
        let log = &backend.event_log;
        assert!(log_pos(log, "canary:sexdrive") < log_pos(log, "resume:collar"));
        assert_eq!(coord.server("collar").unwrap().generation, 11);
    }

    #[test]
    fn test_resume_failure_at_commit_requiesces_before_rollback() {
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();
        backend.inject_fault("sexdrive", SimulatedFault::ResumeFailureOnce);
        let tx = HotswapTransaction::new(4101)
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xE1)))
            .add_target(ServerSwapTarget::new("sexdrive", 11, digest(0xE2)));
        let outcome = coord.execute_transaction(&tx, &mut backend).unwrap();
        assert!(outcome.is_rolled_back());

        // collar had resumed on the new generation; it is quiesced again before
        // its prior state is restored, then resumed.
        let log = &backend.event_log;
        let first_resume = log_pos(log, "resume:collar");
        let requiesce = log[first_resume..]
            .iter()
            .position(|e| e.starts_with("quiesce:collar:"))
            .map(|i| i + first_resume)
            .expect("collar re-quiesced");
        assert!(requiesce < log_pos(log, "rollback:collar:gen10"));
        assert_eq!(coord.server("collar").unwrap().generation, 10);
        assert_eq!(coord.server("sexdrive").unwrap().generation, 10);
        assert!(!coord.server("collar").unwrap().quiesced);
    }

    #[test]
    fn test_quiesce_budget_overrun_refusal_and_rollback() {
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();

        // Exact 4_000 us violates the strict < 4 ms (< 4_000 us) quiesce budget.
        backend.inject_fault("sexfiles", SimulatedFault::QuiesceLatencyUs(4_000));

        let tx = HotswapTransaction::new(4003)
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xC1)))
            .add_target(ServerSwapTarget::new("sexdrive", 11, digest(0xC2)))
            .add_target(ServerSwapTarget::new("sexfiles", 11, digest(0xC3)));

        let outcome = coord
            .execute_transaction(&tx, &mut backend)
            .expect("budget overrun should trigger clean rollback");

        match outcome {
            TransactionOutcome::RolledBack {
                failed_server,
                failure,
                rollback_order,
                rolled_back_count,
                total_dropped_clients,
                reboot_required,
                ..
            } => {
                assert_eq!(failed_server, "sexfiles");
                assert_eq!(
                    failure,
                    HotswapFailure::QuiesceBudgetExceeded {
                        observed_us: 4_000,
                        budget_us: DEFAULT_QUIESCE_BUDGET_US,
                    }
                );
                // sexfiles was never swapped; only sexdrive -> collar rolled back.
                assert_eq!(rollback_order, vec!["sexdrive", "collar"]);
                assert_eq!(rolled_back_count, 2);
                assert_eq!(total_dropped_clients, 0);
                assert!(!reboot_required);
            }
            other => panic!("expected RolledBack, got {other:?}"),
        }

        assert_eq!(coord.server("collar").unwrap().generation, 10);
        assert_eq!(coord.server("sexdrive").unwrap().generation, 10);
        assert_eq!(coord.server("sexfiles").unwrap().generation, 10);
        assert!(!coord.server("sexfiles").unwrap().quiesced);
    }

    #[test]
    fn test_hydration_failure_triggers_reverse_order_rollback() {
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();
        backend.inject_fault("sexdrive", SimulatedFault::HydrationFailure);

        let tx = HotswapTransaction::new(4004)
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xD1)))
            .add_target(ServerSwapTarget::new("sexdrive", 11, digest(0xD2)));

        let outcome = coord.execute_transaction(&tx, &mut backend).unwrap();
        assert!(outcome.is_rolled_back());
        assert!(!outcome.reboot_required());
        assert_eq!(outcome.total_dropped_clients(), 0);

        if let TransactionOutcome::RolledBack {
            failed_server,
            rollback_order,
            ..
        } = outcome
        {
            assert_eq!(failed_server, "sexdrive");
            assert_eq!(rollback_order, vec!["sexdrive", "collar"]);
        }

        assert_eq!(coord.server("collar").unwrap().generation, 10);
        assert_eq!(coord.server("sexdrive").unwrap().generation, 10);
    }

    #[test]
    fn test_sxsx_capsule_checksum_integrity_and_tamper_detection() {
        let mut cap = SxsxCapsule::new("collar", 10, digest(0x10), 128, b"live-caps".to_vec());
        assert!(cap.verify());
        assert_eq!(cap.magic, SXSX_MAGIC);

        // Single-bit tamper must invalidate checksum.
        cap.payload[0] ^= 0x80;
        assert!(!cap.verify());

        // End-to-end: corrupted capsule export aborts transaction and rolls back prior servers.
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();
        backend.inject_fault("sexdrive", SimulatedFault::CorruptExportedCapsule);

        let tx = HotswapTransaction::new(4005)
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xE1)))
            .add_target(ServerSwapTarget::new("sexdrive", 11, digest(0xE2)));

        let outcome = coord.execute_transaction(&tx, &mut backend).unwrap();
        match outcome {
            TransactionOutcome::RolledBack {
                failed_server,
                failure,
                rollback_order,
                ..
            } => {
                assert_eq!(failed_server, "sexdrive");
                assert_eq!(failure, HotswapFailure::InvalidSxsxCapsule);
                assert_eq!(rollback_order, vec!["collar"]);
            }
            other => panic!("expected RolledBack, got {other:?}"),
        }
        assert_eq!(coord.server("collar").unwrap().generation, 10);
    }

    #[test]
    fn test_subset_hotswap_order_and_invalid_transaction_rejections() {
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();

        // Empty transaction rejected.
        assert_eq!(
            coord.execute_transaction(&HotswapTransaction::new(1), &mut backend),
            Err(CoordinatorError::EmptyTransaction)
        );

        // Duplicate target rejected.
        let dup_tx = HotswapTransaction::new(2)
            .add_target(ServerSwapTarget::new("collar", 11, digest(1)))
            .add_target(ServerSwapTarget::new("collar", 12, digest(2)));
        assert_eq!(
            coord.execute_transaction(&dup_tx, &mut backend),
            Err(CoordinatorError::DuplicateTransactionTarget(
                "collar".to_string()
            ))
        );

        // Unknown target rejected.
        let unknown_tx = HotswapTransaction::new(3)
            .add_target(ServerSwapTarget::new("nonexistent", 11, digest(1)));
        assert_eq!(
            coord.execute_transaction(&unknown_tx, &mut backend),
            Err(CoordinatorError::UnknownTransactionTarget(
                "nonexistent".to_string()
            ))
        );

        // Non-contiguous subset executes in exact full-DAG topological order.
        let subset_tx = HotswapTransaction::new(4006)
            .add_target(ServerSwapTarget::new("silk-shell", 11, digest(0xF3)))
            .add_target(ServerSwapTarget::new("sexnet", 11, digest(0xF2)))
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xF1)));

        let outcome = coord.execute_transaction(&subset_tx, &mut backend).unwrap();
        match outcome {
            TransactionOutcome::Committed {
                execution_order, ..
            } => {
                assert_eq!(execution_order, vec!["collar", "sexnet", "silk-shell"]);
            }
            other => panic!("expected Committed, got {other:?}"),
        }
    }

    #[test]
    fn test_sxsx_capsule_rejects_unbounded_payload_and_mismatched_binary_digest() {
        // Empty server_id rejected by verify().
        let empty_id = SxsxCapsule::new("", 1, digest(1), 0, vec![1, 2]);
        assert!(!empty_id.verify());

        // Oversized payload (> MAX_CAPSULE_BYTES) rejected by verify().
        let oversized = SxsxCapsule::new(
            "collar",
            1,
            digest(1),
            0,
            vec![0u8; crate::sxsx_capsule::MAX_CAPSULE_BYTES + 1],
        );
        assert!(!oversized.verify());

        // Mismatched binary_digest in exported capsule triggers clean rollback.
        struct SpoofedDigestBackend(SimulatedHotswapBackend);
        impl HotswapBackend for SpoofedDigestBackend {
            fn quiesce(&mut self, server: &ServerNode) -> Result<QuiesceResult, HotswapStepError> {
                self.0.quiesce(server)
            }
            fn resume(&mut self, server_id: &str) -> Result<(), HotswapStepError> {
                self.0.resume(server_id)
            }
            fn export_capsule(
                &mut self,
                server: &ServerNode,
            ) -> Result<SxsxCapsule, HotswapStepError> {
                if server.id == "sexdrive" {
                    Ok(SxsxCapsule::new(
                        server.id.clone(),
                        server.generation,
                        digest(0xFE), // wrong binary digest!
                        server.active_clients,
                        server.state_payload.clone(),
                    ))
                } else {
                    self.0.export_capsule(server)
                }
            }
            fn swap_binary(
                &mut self,
                server_id: &str,
                new_generation: u64,
                new_digest: [u8; 32],
            ) -> Result<(), HotswapStepError> {
                self.0.swap_binary(server_id, new_generation, new_digest)
            }
            fn hydrate(
                &mut self,
                server_id: &str,
                capsule: &SxsxCapsule,
                target_generation: u64,
            ) -> Result<HydrateResult, HotswapStepError> {
                self.0.hydrate(server_id, capsule, target_generation)
            }
            fn run_canary_probe(
                &mut self,
                server_id: &str,
                expected_clients: u32,
            ) -> Result<CanarySample, HotswapStepError> {
                self.0.run_canary_probe(server_id, expected_clients)
            }
            fn rollback_server(&mut self, entry: &RollbackEntry) -> Result<(), HotswapStepError> {
                self.0.rollback_server(entry)
            }
        }

        let mut coord = build_seven_server_boot_dag();
        let mut backend = SpoofedDigestBackend(SimulatedHotswapBackend::new());
        let tx = HotswapTransaction::new(4007)
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xF1)))
            .add_target(ServerSwapTarget::new("sexdrive", 11, digest(0xF2)));
        let outcome = coord.execute_transaction(&tx, &mut backend).unwrap();
        match outcome {
            TransactionOutcome::RolledBack {
                failed_server,
                failure,
                rollback_order,
                ..
            } => {
                assert_eq!(failed_server, "sexdrive");
                assert_eq!(failure, HotswapFailure::InvalidSxsxCapsule);
                assert_eq!(rollback_order, vec!["collar"]);
            }
            other => panic!("expected RolledBack, got {other:?}"),
        }
        assert_eq!(coord.server("collar").unwrap().generation, 10);
    }

    #[test]
    fn test_generation_wraparound_and_downgrade_refused() {
        let mut coord = build_seven_server_boot_dag();
        let mut backend = SimulatedHotswapBackend::new();

        // Same-generation and downgrade swaps must be refused before quiescing anything.
        let same_tx = HotswapTransaction::new(5001)
            .add_target(ServerSwapTarget::new("collar", 10, digest(0xA1)));
        assert_eq!(
            coord.execute_transaction(&same_tx, &mut backend),
            Err(CoordinatorError::NonMonotonicGeneration {
                server_id: "collar".to_string(),
                current_generation: 10,
                target_generation: 10,
            })
        );
        assert!(backend.event_log.is_empty());

        let downgrade_tx = HotswapTransaction::new(5002)
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xA1)))
            .add_target(ServerSwapTarget::new("sexdrive", 9, digest(0xA2)));
        assert_eq!(
            coord.execute_transaction(&downgrade_tx, &mut backend),
            Err(CoordinatorError::NonMonotonicGeneration {
                server_id: "sexdrive".to_string(),
                current_generation: 10,
                target_generation: 9,
            })
        );
        assert!(backend.event_log.is_empty());

        // u64::MAX server retires instead of wrapping around to 0.
        coord
            .register_server(ServerNode::new(
                "retired",
                vec![],
                u64::MAX,
                digest(0x88),
                1,
                vec![],
            ))
            .unwrap();
        let wrap_tx = HotswapTransaction::new(5003)
            .add_target(ServerSwapTarget::new("retired", 0, digest(0x89)));
        assert_eq!(
            coord.execute_transaction(&wrap_tx, &mut backend),
            Err(CoordinatorError::NonMonotonicGeneration {
                server_id: "retired".to_string(),
                current_generation: u64::MAX,
                target_generation: 0,
            })
        );
    }

    #[test]
    fn test_resume_failure_on_abort_is_not_swallowed_and_unwinds_journal() {
        struct ResumeFailOnSecondBackend(SimulatedHotswapBackend);
        impl HotswapBackend for ResumeFailOnSecondBackend {
            fn quiesce(&mut self, server: &ServerNode) -> Result<QuiesceResult, HotswapStepError> {
                if server.id == "sexdrive" {
                    return Ok(QuiesceResult {
                        quiesce_us: DEFAULT_QUIESCE_BUDGET_US,
                        dropped_clients: 0,
                    });
                }
                self.0.quiesce(server)
            }
            fn resume(&mut self, server_id: &str) -> Result<(), HotswapStepError> {
                if server_id == "sexdrive" {
                    return Err(HotswapStepError::ResumeFailed("stuck quiesced"));
                }
                self.0.resume(server_id)
            }
            fn export_capsule(&mut self, server: &ServerNode) -> Result<SxsxCapsule, HotswapStepError> {
                self.0.export_capsule(server)
            }
            fn swap_binary(
                &mut self,
                server_id: &str,
                new_generation: u64,
                new_digest: [u8; 32],
            ) -> Result<(), HotswapStepError> {
                self.0.swap_binary(server_id, new_generation, new_digest)
            }
            fn hydrate(
                &mut self,
                server_id: &str,
                capsule: &SxsxCapsule,
                target_generation: u64,
            ) -> Result<HydrateResult, HotswapStepError> {
                self.0.hydrate(server_id, capsule, target_generation)
            }
            fn run_canary_probe(
                &mut self,
                server_id: &str,
                expected_clients: u32,
            ) -> Result<CanarySample, HotswapStepError> {
                self.0.run_canary_probe(server_id, expected_clients)
            }
            fn rollback_server(&mut self, entry: &RollbackEntry) -> Result<(), HotswapStepError> {
                self.0.rollback_server(entry)
            }
        }

        let mut coord = build_seven_server_boot_dag();
        let mut backend = ResumeFailOnSecondBackend(SimulatedHotswapBackend::new());
        let tx = HotswapTransaction::new(5004)
            .add_target(ServerSwapTarget::new("collar", 11, digest(0xF1)))
            .add_target(ServerSwapTarget::new("sexdrive", 11, digest(0xF2)));

        let err = coord.execute_transaction(&tx, &mut backend).unwrap_err();
        assert_eq!(
            err,
            CoordinatorError::RollbackFailed {
                server_id: "sexdrive".to_string(),
                reason: HotswapStepError::ResumeFailed("stuck quiesced"),
            }
        );
        // Prior swapped server ("collar") was still rolled back cleanly.
        assert_eq!(coord.server("collar").unwrap().generation, 10);
        assert!(!coord.server("collar").unwrap().quiesced);
        // Failed-to-resume server truthfully stays quiesced and cannot be re-entered.
        assert!(coord.server("sexdrive").unwrap().quiesced);
        assert_eq!(
            coord.execute_transaction(&tx, &mut backend),
            Err(CoordinatorError::ServerAlreadyQuiesced("sexdrive".to_string()))
        );
    }

    #[test]
    fn test_server_registry_capped_at_max_servers() {
        let mut coord = HotswapCoordinator::new();
        for i in 0..MAX_SERVERS {
            coord
                .register_server(ServerNode::new(
                    alloc::format!("srv-{i}"),
                    vec![],
                    1,
                    digest(1),
                    0,
                    vec![],
                ))
                .unwrap();
        }
        assert_eq!(
            coord.register_server(ServerNode::new("overflow", vec![], 1, digest(1), 0, vec![])),
            Err(CoordinatorError::TooManyServers { max: MAX_SERVERS })
        );
    }
}
