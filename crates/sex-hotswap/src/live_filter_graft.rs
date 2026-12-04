// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Hot-Pluggable Live Server Filters (`graft_filter` / `prune_filter`).
//!
//! Manages a live [`FilterPipeline`] of up to [`MAX_FILTERS`] (`16`) ordered
//! filters spliced between a client Protection Domain (PD) and a backend SexOS
//! system server. Filters can be dynamically grafted (`graft_filter`),
//! pruned (`prune_filter`), or generation-upgraded (`hotswap_filter`) on an
//! active IPC channel with **zero restarts** and **zero dropped messages**.
//!
//! ## Safety & Capability Invariants
//!
//! - **Strict capability non-amplification:** Every `graft_filter` and
//!   `hotswap_filter` enforces `(filter.rights_mask & !effective_rights_mask) == 0`,
//!   where `effective_rights_mask = pipeline.channel_rights_mask & channel_rights_mask`.
//!   A filter can never gain capability rights that the underlying live channel
//!   does not already hold.
//! - **Bounded chain & latency budget:** At most [`MAX_FILTERS`] (`16`) filters
//!   may be active on a channel, and the cumulative `latency_budget_us` across
//!   all active filters must never exceed `max_cumulative_latency_us` (checked
//!   with overflow-safe integer arithmetic).
//! - **Deterministic fault isolation:**
//!   - [`FailPolicy::FailClosedDeny`]: Security-critical filters (e.g.,
//!     [`FilterKind::PacketInspector`], [`FilterKind::FsEncryption`]) deny the
//!     message immediately on fault and remain attached so security policy is
//!     never silently bypassed.
//!   - [`FailPolicy::FailOpenBypass`]: Non-critical telemetry or DSP filters
//!     (e.g., [`FilterKind::AudioEqVst`], [`FilterKind::AuditTap`]) bypass the
//!     faulted stage with the pre-filter payload, automatically `prune` the
//!     faulted filter, reconnect `upstream -> downstream` directly, and continue
//!     delivering to downstream stages with zero dropped messages.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate
//! dependencies, and pure integer arithmetic (`+soft-float` safe).

#[cfg(test)]
extern crate alloc;

use alloc::vec::Vec;
use core::fmt;

/// Maximum number of live filters spliced into a single [`FilterPipeline`].
pub const MAX_FILTERS: usize = 16;

/// Maximum number of audit events retained in the bounded pipeline log.
pub const MAX_AUDIT_EVENTS: usize = 64;

/// Default cumulative latency budget across a live filter pipeline (`2_000 us` = `2 ms`).
pub const DEFAULT_MAX_CUMULATIVE_LATENCY_US: u32 = 2_000;

/// Canonical capability right bits for SexOS live channel filters.
pub mod rights {
    /// Read/inspect message payload bytes.
    pub const READ_PAYLOAD: u64 = 1 << 0;
    /// Transform/mutate message payload bytes in-flight.
    pub const WRITE_PAYLOAD: u64 = 1 << 1;
    /// Deny/drop a message according to security policy.
    pub const DENY_MESSAGE: u64 = 1 << 2;
    /// Emit read-only telemetry/audit records.
    pub const EMIT_AUDIT: u64 = 1 << 3;
    /// Access cryptographic keyslot handle bound to the channel.
    pub const CRYPTO_KEYSLOT: u64 = 1 << 4;
    /// Access realtime audio/DSP scratch buffers.
    pub const DSP_SCRATCH: u64 = 1 << 5;
}

/// Functional classification of a live server filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterKind {
    /// Deep packet / IPC frame inspector (security boundary).
    PacketInspector,
    /// Realtime audio EQ / VST DSP processor.
    AudioEqVst,
    /// Filesystem stream compression / decompression filter.
    FsCompression,
    /// Filesystem transparent encryption / decryption filter.
    FsEncryption,
    /// Read-only audit / telemetry tap.
    AuditTap,
    /// User-defined or server-specific custom filter.
    Custom,
}

impl FilterKind {
    /// Recommended default [`FailPolicy`] for this filter class.
    ///
    /// Security and framing-critical filters default to
    /// [`FailPolicy::FailClosedDeny`]; non-critical DSP and telemetry filters
    /// default to [`FailPolicy::FailOpenBypass`].
    #[must_use]
    pub const fn default_fail_policy(self) -> FailPolicy {
        match self {
            Self::PacketInspector | Self::FsEncryption | Self::FsCompression | Self::Custom => {
                FailPolicy::FailClosedDeny
            }
            Self::AudioEqVst | Self::AuditTap => FailPolicy::FailOpenBypass,
        }
    }

    /// Short canonical label for diagnostics and audit records.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PacketInspector => "packet-inspector",
            Self::AudioEqVst => "audio-eq-vst",
            Self::FsCompression => "fs-compression",
            Self::FsEncryption => "fs-encryption",
            Self::AuditTap => "audit-tap",
            Self::Custom => "custom",
        }
    }
}

/// Fault handling policy applied when a live filter faults during message execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailPolicy {
    /// Security/integrity critical: deny the message and keep the filter attached.
    FailClosedDeny,
    /// Non-critical: bypass with the pre-filter payload and auto-`prune` the faulted filter.
    FailOpenBypass,
}

/// Endpoint node in the live IPC filter chain topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainEndpoint {
    /// Originating client Protection Domain (PD).
    ClientPd(u64),
    /// Active live filter identified by `filter_id`.
    Filter(u64),
    /// Destination backend SexOS server.
    BackendServer(u64),
}

/// Built-in deterministic behavior executed by [`FilterPipeline::process_message`].
///
/// Callers with an external IPC runtime dispatcher can alternatively invoke
/// [`FilterPipeline::process_message_with`] to supply a custom evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterBehavior {
    /// Inspect payload bytes without modifying them.
    InspectOnly,
    /// XOR every byte in the payload with `key` (symmetric transform / test cipher).
    XorTransform { key: u8 },
    /// Prepend a fixed 4-byte tag before the payload.
    PrefixTag { tag: [u8; 4] },
    /// Append a fixed 4-byte tag after the payload.
    AppendTag { tag: [u8; 4] },
    /// Deny the message if any byte equals `forbidden_byte`.
    DenyIfContains {
        forbidden_byte: u8,
        reason_code: u32,
    },
    /// Always deny the message with `reason_code`.
    DenyAlways { reason_code: u32 },
    /// Simulate a filter runtime fault (e.g., PD crash, IPC timeout, budget overrun).
    InjectFault { fault_code: u32 },
}

/// Outcome of executing a single filter stage on a message payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FilterStepOutcome {
    /// Payload passed inspection unchanged.
    Pass,
    /// Filter produced a transformed payload for downstream stages.
    Transform(Vec<u8>),
    /// Filter explicitly denied the message under normal policy.
    Deny { reason_code: u32 },
    /// Filter faulted (crash, timeout, invariant failure).
    Fault { fault_code: u32 },
}

/// Descriptor and live runtime state for a single spliced filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveFilter {
    /// Unique identifier within the [`FilterPipeline`].
    pub filter_id: u64,
    /// Functional class of this filter.
    pub kind: FilterKind,
    /// Bounded capability rights mask granted to this filter.
    pub rights_mask: u64,
    /// Maximum per-message latency budget in microseconds.
    pub latency_budget_us: u32,
    /// Policy enforced if this filter faults during message processing.
    pub fail_policy: FailPolicy,
    /// Monotonic hotswap generation of this filter instance.
    pub generation: u64,
    /// Built-in deterministic behavior used by [`FilterPipeline::process_message`].
    pub behavior: FilterBehavior,
    /// Upstream endpoint wired into this filter's input port.
    pub upstream: ChainEndpoint,
    /// Downstream endpoint wired to this filter's output port.
    pub downstream: ChainEndpoint,
    /// Total messages handed to this filter.
    pub messages_processed: u64,
    /// Total messages transformed by this filter.
    pub messages_transformed: u64,
    /// Total messages denied by this filter.
    pub messages_denied: u64,
    /// Total faults observed on this filter.
    pub faults: u64,
}

impl LiveFilter {
    /// Construct a new [`LiveFilter`] ready to be grafted into a [`FilterPipeline`].
    #[must_use]
    pub const fn new(
        filter_id: u64,
        kind: FilterKind,
        rights_mask: u64,
        latency_budget_us: u32,
        fail_policy: FailPolicy,
        generation: u64,
        behavior: FilterBehavior,
    ) -> Self {
        Self {
            filter_id,
            kind,
            rights_mask,
            latency_budget_us,
            fail_policy,
            generation,
            behavior,
            upstream: ChainEndpoint::ClientPd(0),
            downstream: ChainEndpoint::BackendServer(0),
            messages_processed: 0,
            messages_transformed: 0,
            messages_denied: 0,
            faults: 0,
        }
    }

    /// Execute this filter's built-in [`FilterBehavior`] against `payload`.
    #[must_use]
    pub fn execute_behavior(&self, payload: &[u8]) -> FilterStepOutcome {
        match self.behavior {
            FilterBehavior::InspectOnly => FilterStepOutcome::Pass,
            FilterBehavior::XorTransform { key } => {
                let mut out = Vec::with_capacity(payload.len());
                for &b in payload {
                    out.push(b ^ key);
                }
                FilterStepOutcome::Transform(out)
            }
            FilterBehavior::PrefixTag { tag } => {
                let mut out = Vec::with_capacity(tag.len().saturating_add(payload.len()));
                out.extend_from_slice(&tag);
                out.extend_from_slice(payload);
                FilterStepOutcome::Transform(out)
            }
            FilterBehavior::AppendTag { tag } => {
                let mut out = Vec::with_capacity(payload.len().saturating_add(tag.len()));
                out.extend_from_slice(payload);
                out.extend_from_slice(&tag);
                FilterStepOutcome::Transform(out)
            }
            FilterBehavior::DenyIfContains {
                forbidden_byte,
                reason_code,
            } => {
                if payload.contains(&forbidden_byte) {
                    FilterStepOutcome::Deny { reason_code }
                } else {
                    FilterStepOutcome::Pass
                }
            }
            FilterBehavior::DenyAlways { reason_code } => FilterStepOutcome::Deny { reason_code },
            FilterBehavior::InjectFault { fault_code } => FilterStepOutcome::Fault { fault_code },
        }
    }
}

/// Errors returned by [`FilterPipeline`] control-plane operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterError {
    /// Pipeline already holds [`MAX_FILTERS`] active filters.
    PipelineFull { max_filters: usize },
    /// Requested splice position exceeds `filters.len()`.
    InvalidPosition { position: usize, current_len: usize },
    /// A filter with the same `filter_id` is already spliced into the pipeline.
    DuplicateFilterId { filter_id: u64 },
    /// No active filter with `filter_id` exists in the pipeline.
    FilterNotFound { filter_id: u64 },
    /// Filter requested capability rights not permitted by the live channel.
    CapabilityAmplification {
        filter_id: u64,
        requested_rights: u64,
        allowed_rights: u64,
        excess_rights: u64,
    },
    /// Grafting or hotswapping the filter would exceed `max_cumulative_latency_us`.
    LatencyBudgetExceeded {
        filter_id: u64,
        current_budget_us: u32,
        requested_budget_us: u32,
        max_budget_us: u32,
    },
    /// Hotswap replacement generation is not strictly greater than the active filter's generation.
    StaleGeneration {
        filter_id: u64,
        current_generation: u64,
        proposed_generation: u64,
    },
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::PipelineFull { max_filters } => {
                write!(f, "filter pipeline full (max {max_filters} filters)")
            }
            Self::InvalidPosition {
                position,
                current_len,
            } => write!(
                f,
                "invalid graft position {position} for pipeline length {current_len}"
            ),
            Self::DuplicateFilterId { filter_id } => {
                write!(f, "duplicate filter_id {filter_id} already grafted")
            }
            Self::FilterNotFound { filter_id } => {
                write!(f, "filter_id {filter_id} not found in pipeline")
            }
            Self::CapabilityAmplification {
                filter_id,
                requested_rights,
                allowed_rights,
                excess_rights,
            } => write!(
                f,
                "capability amplification refused for filter {filter_id}: requested=0x{requested_rights:x}, allowed=0x{allowed_rights:x}, excess=0x{excess_rights:x}"
            ),
            Self::LatencyBudgetExceeded {
                filter_id,
                current_budget_us,
                requested_budget_us,
                max_budget_us,
            } => write!(
                f,
                "latency budget exceeded for filter {filter_id}: current={current_budget_us}us + requested={requested_budget_us}us > max={max_budget_us}us"
            ),
            Self::StaleGeneration {
                filter_id,
                current_generation,
                proposed_generation,
            } => write!(
                f,
                "stale hotswap generation for filter {filter_id}: proposed={proposed_generation} <= current={current_generation}"
            ),
        }
    }
}

/// Receipt returned after a successful live [`FilterPipeline::graft_filter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraftReceipt {
    pub filter_id: u64,
    pub position: usize,
    pub epoch: u64,
    pub upstream: ChainEndpoint,
    pub downstream: ChainEndpoint,
    pub cumulative_latency_us: u32,
}

/// Receipt returned after a successful live [`FilterPipeline::prune_filter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PruneReceipt {
    pub pruned_filter: LiveFilter,
    pub epoch: u64,
    pub reconnected_upstream: ChainEndpoint,
    pub reconnected_downstream: ChainEndpoint,
    pub cumulative_latency_us: u32,
    pub auto_pruned: bool,
}

/// Receipt returned after a successful live [`FilterPipeline::hotswap_filter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HotswapReceipt {
    pub filter_id: u64,
    pub old_generation: u64,
    pub new_generation: u64,
    pub epoch: u64,
    pub cumulative_latency_us: u32,
}

/// Final verdict returned by [`FilterPipeline::process_message`] and
/// [`FilterPipeline::process_message_with`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MessageVerdict {
    /// Message traversed the live pipeline and is ready for backend delivery.
    Delivered {
        payload: Vec<u8>,
        filters_traversed: usize,
        auto_pruned_filters: Vec<u64>,
        total_budget_us: u32,
    },
    /// Message was explicitly denied by a filter's normal policy.
    Denied {
        by_filter_id: u64,
        reason_code: u32,
        filters_traversed: usize,
        auto_pruned_filters: Vec<u64>,
    },
    /// Message was denied because a [`FailPolicy::FailClosedDeny`] filter faulted.
    FaultDenied {
        by_filter_id: u64,
        fault_code: u32,
        filters_traversed: usize,
        auto_pruned_filters: Vec<u64>,
    },
}

/// Structured audit event emitted on control-plane and fault transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineEvent {
    Grafted {
        epoch: u64,
        filter_id: u64,
        position: usize,
        generation: u64,
    },
    Pruned {
        epoch: u64,
        filter_id: u64,
        auto_pruned: bool,
    },
    Hotswapped {
        epoch: u64,
        filter_id: u64,
        old_generation: u64,
        new_generation: u64,
    },
    FaultClosedDeny {
        epoch: u64,
        filter_id: u64,
        fault_code: u32,
    },
    FaultOpenBypassAndPrune {
        epoch: u64,
        filter_id: u64,
        fault_code: u32,
    },
}

/// Ordered chain of up to [`MAX_FILTERS`] (`16`) hot-pluggable live filters
/// spliced between a client PD and a backend SexOS server.
#[derive(Clone, Debug)]
pub struct FilterPipeline {
    channel_id: u64,
    client_pd_id: u64,
    backend_server_id: u64,
    channel_rights_mask: u64,
    max_cumulative_latency_us: u32,
    filters: Vec<LiveFilter>,
    epoch: u64,
    graft_count: u64,
    prune_count: u64,
    auto_prune_count: u64,
    hotswap_count: u64,
    restarts: u64,
    messages_processed: u64,
    messages_delivered: u64,
    messages_denied: u64,
    dropped_messages: u64,
    audit_log: Vec<PipelineEvent>,
}

impl FilterPipeline {
    /// Create a new live [`FilterPipeline`] connecting `client_pd_id` directly
    /// to `backend_server_id` with zero active filters.
    #[must_use]
    pub fn new(
        channel_id: u64,
        client_pd_id: u64,
        backend_server_id: u64,
        channel_rights_mask: u64,
        max_cumulative_latency_us: u32,
    ) -> Self {
        Self {
            channel_id,
            client_pd_id,
            backend_server_id,
            channel_rights_mask,
            max_cumulative_latency_us,
            filters: Vec::new(),
            epoch: 0,
            graft_count: 0,
            prune_count: 0,
            auto_prune_count: 0,
            hotswap_count: 0,
            restarts: 0,
            messages_processed: 0,
            messages_delivered: 0,
            messages_denied: 0,
            dropped_messages: 0,
            audit_log: Vec::new(),
        }
    }

    /// Channel identifier.
    #[must_use]
    pub const fn channel_id(&self) -> u64 {
        self.channel_id
    }

    /// Client Protection Domain (PD) identifier.
    #[must_use]
    pub const fn client_pd_id(&self) -> u64 {
        self.client_pd_id
    }

    /// Backend server identifier.
    #[must_use]
    pub const fn backend_server_id(&self) -> u64 {
        self.backend_server_id
    }

    /// Baseline capability rights mask held by this live channel.
    #[must_use]
    pub const fn channel_rights_mask(&self) -> u64 {
        self.channel_rights_mask
    }

    /// Maximum permitted cumulative latency budget in microseconds.
    #[must_use]
    pub const fn max_cumulative_latency_us(&self) -> u32 {
        self.max_cumulative_latency_us
    }

    /// Current control-plane epoch (incremented on every `graft`, `prune`, or `hotswap`).
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Number of currently active filters.
    #[must_use]
    pub fn len(&self) -> usize {
        self.filters.len()
    }

    /// Returns `true` when no filters are spliced between client PD and backend server.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.filters.is_empty()
    }

    /// Read-only slice of active filters in execution order (head -> tail).
    #[must_use]
    pub fn filters(&self) -> &[LiveFilter] {
        &self.filters
    }

    /// Look up an active filter by `filter_id`.
    #[must_use]
    pub fn get_filter(&self, filter_id: u64) -> Option<&LiveFilter> {
        self.filters.iter().find(|f| f.filter_id == filter_id)
    }

    /// Sum of `latency_budget_us` across all currently grafted filters.
    #[must_use]
    pub fn cumulative_latency_us(&self) -> u32 {
        let mut total: u32 = 0;
        for f in &self.filters {
            total = total.saturating_add(f.latency_budget_us);
        }
        total
    }

    /// Total successful `graft_filter` operations.
    #[must_use]
    pub const fn graft_count(&self) -> u64 {
        self.graft_count
    }

    /// Total successful `prune_filter` operations (manual + automatic).
    #[must_use]
    pub const fn prune_count(&self) -> u64 {
        self.prune_count
    }

    /// Total automatic `prune` operations triggered by [`FailPolicy::FailOpenBypass`].
    #[must_use]
    pub const fn auto_prune_count(&self) -> u64 {
        self.auto_prune_count
    }

    /// Total successful in-place `hotswap_filter` operations.
    #[must_use]
    pub const fn hotswap_count(&self) -> u64 {
        self.hotswap_count
    }

    /// Total channel/server restarts incurred (always `0` for live filter operations).
    #[must_use]
    pub const fn restarts(&self) -> u64 {
        self.restarts
    }

    /// Total messages submitted to [`Self::process_message`] / [`Self::process_message_with`].
    #[must_use]
    pub const fn messages_processed(&self) -> u64 {
        self.messages_processed
    }

    /// Total messages delivered to the backend server.
    #[must_use]
    pub const fn messages_delivered(&self) -> u64 {
        self.messages_delivered
    }

    /// Total messages denied (normal policy deny + fail-closed fault deny).
    #[must_use]
    pub const fn messages_denied(&self) -> u64 {
        self.messages_denied
    }

    /// Total messages dropped due to pipeline topology changes (always `0`).
    #[must_use]
    pub const fn dropped_messages(&self) -> u64 {
        self.dropped_messages
    }

    /// Bounded audit event log.
    #[must_use]
    pub fn audit_log(&self) -> &[PipelineEvent] {
        &self.audit_log
    }

    /// Dynamically splice `filter` into the live channel at `position` (`0` = head
    /// closest to client PD, `self.len()` = tail closest to backend server) with
    /// **zero restarts**.
    ///
    /// Enforces:
    /// 1. Chain capacity (`self.len() < MAX_FILTERS`).
    /// 2. Valid splice position (`position <= self.len()`).
    /// 3. Unique `filter_id`.
    /// 4. Strict capability non-amplification:
    ///    `(filter.rights_mask & !effective_mask) == 0`, where
    ///    `effective_mask = self.channel_rights_mask & channel_rights_mask`.
    /// 5. Cumulative latency budget check (`current + filter.latency_budget_us <= max`).
    pub fn graft_filter(
        &mut self,
        position: usize,
        mut filter: LiveFilter,
        channel_rights_mask: u64,
    ) -> Result<GraftReceipt, FilterError> {
        if self.filters.len() >= MAX_FILTERS {
            return Err(FilterError::PipelineFull {
                max_filters: MAX_FILTERS,
            });
        }
        if position > self.filters.len() {
            return Err(FilterError::InvalidPosition {
                position,
                current_len: self.filters.len(),
            });
        }
        if self.filters.iter().any(|f| f.filter_id == filter.filter_id) {
            return Err(FilterError::DuplicateFilterId {
                filter_id: filter.filter_id,
            });
        }

        let effective_rights = self.channel_rights_mask & channel_rights_mask;
        let excess_rights = filter.rights_mask & !effective_rights;
        if excess_rights != 0 {
            return Err(FilterError::CapabilityAmplification {
                filter_id: filter.filter_id,
                requested_rights: filter.rights_mask,
                allowed_rights: effective_rights,
                excess_rights,
            });
        }

        let current_budget = self.cumulative_latency_us();
        let next_budget = match current_budget.checked_add(filter.latency_budget_us) {
            Some(sum) if sum <= self.max_cumulative_latency_us => sum,
            _ => {
                return Err(FilterError::LatencyBudgetExceeded {
                    filter_id: filter.filter_id,
                    current_budget_us: current_budget,
                    requested_budget_us: filter.latency_budget_us,
                    max_budget_us: self.max_cumulative_latency_us,
                });
            }
        };

        let upstream = if position == 0 {
            ChainEndpoint::ClientPd(self.client_pd_id)
        } else {
            ChainEndpoint::Filter(self.filters[position - 1].filter_id)
        };
        let downstream = if position == self.filters.len() {
            ChainEndpoint::BackendServer(self.backend_server_id)
        } else {
            ChainEndpoint::Filter(self.filters[position].filter_id)
        };

        filter.upstream = upstream;
        filter.downstream = downstream;

        let filter_id = filter.filter_id;
        let generation = filter.generation;
        self.filters.insert(position, filter);
        self.rewire_neighbors_around(position);

        self.epoch = self.epoch.saturating_add(1);
        self.graft_count = self.graft_count.saturating_add(1);
        self.record_event(PipelineEvent::Grafted {
            epoch: self.epoch,
            filter_id,
            position,
            generation,
        });

        Ok(GraftReceipt {
            filter_id,
            position,
            epoch: self.epoch,
            upstream,
            downstream,
            cumulative_latency_us: next_budget,
        })
    }

    /// Cleanly detach the filter identified by `filter_id` from the live
    /// pipeline and reconnect `upstream -> downstream` directly with **zero
    /// restarts** and **zero dropped messages**.
    pub fn prune_filter(&mut self, filter_id: u64) -> Result<PruneReceipt, FilterError> {
        self.prune_filter_internal(filter_id, false)
    }

    /// Atomically hotswap an already-grafted filter in place with a strictly
    /// newer `generation` (`replacement.generation > active.generation`),
    /// enforcing capability non-amplification and cumulative latency budget
    /// with **zero restarts**.
    pub fn hotswap_filter(
        &mut self,
        mut replacement: LiveFilter,
        channel_rights_mask: u64,
    ) -> Result<HotswapReceipt, FilterError> {
        let Some(pos) = self
            .filters
            .iter()
            .position(|f| f.filter_id == replacement.filter_id)
        else {
            return Err(FilterError::FilterNotFound {
                filter_id: replacement.filter_id,
            });
        };

        let old_generation = self.filters[pos].generation;
        if replacement.generation <= old_generation {
            return Err(FilterError::StaleGeneration {
                filter_id: replacement.filter_id,
                current_generation: old_generation,
                proposed_generation: replacement.generation,
            });
        }

        let effective_rights = self.channel_rights_mask & channel_rights_mask;
        let excess_rights = replacement.rights_mask & !effective_rights;
        if excess_rights != 0 {
            return Err(FilterError::CapabilityAmplification {
                filter_id: replacement.filter_id,
                requested_rights: replacement.rights_mask,
                allowed_rights: effective_rights,
                excess_rights,
            });
        }

        let current_without_old = self
            .cumulative_latency_us()
            .saturating_sub(self.filters[pos].latency_budget_us);
        let next_budget = match current_without_old.checked_add(replacement.latency_budget_us) {
            Some(sum) if sum <= self.max_cumulative_latency_us => sum,
            _ => {
                return Err(FilterError::LatencyBudgetExceeded {
                    filter_id: replacement.filter_id,
                    current_budget_us: current_without_old,
                    requested_budget_us: replacement.latency_budget_us,
                    max_budget_us: self.max_cumulative_latency_us,
                });
            }
        };

        replacement.upstream = self.filters[pos].upstream;
        replacement.downstream = self.filters[pos].downstream;
        let filter_id = replacement.filter_id;
        let new_generation = replacement.generation;
        self.filters[pos] = replacement;

        self.epoch = self.epoch.saturating_add(1);
        self.hotswap_count = self.hotswap_count.saturating_add(1);
        self.record_event(PipelineEvent::Hotswapped {
            epoch: self.epoch,
            filter_id,
            old_generation,
            new_generation,
        });

        Ok(HotswapReceipt {
            filter_id,
            old_generation,
            new_generation,
            epoch: self.epoch,
            cumulative_latency_us: next_budget,
        })
    }

    /// Execute the live filter pipeline in order (head -> tail) on `payload`
    /// using each filter's built-in [`FilterBehavior`].
    ///
    /// On filter fault:
    /// - [`FailPolicy::FailClosedDeny`]: immediately returns
    ///   [`MessageVerdict::FaultDenied`] and leaves the filter attached.
    /// - [`FailPolicy::FailOpenBypass`]: bypasses the faulted filter with the
    ///   pre-filter payload, automatically `prune`s it, reconnects
    ///   `upstream -> downstream` directly, and continues executing downstream
    ///   stages with zero dropped messages.
    pub fn process_message(&mut self, payload: &[u8]) -> MessageVerdict {
        self.process_message_with(payload, |filter, buf| filter.execute_behavior(buf))
    }

    /// Execute the live filter pipeline in order (head -> tail) on `payload`
    /// using a caller-supplied stage evaluator `eval`.
    pub fn process_message_with<F>(&mut self, payload: &[u8], mut eval: F) -> MessageVerdict
    where
        F: FnMut(&LiveFilter, &[u8]) -> FilterStepOutcome,
    {
        self.messages_processed = self.messages_processed.saturating_add(1);
        let mut current = payload.to_vec();
        let mut filters_traversed: usize = 0;
        let mut auto_pruned_filters: Vec<u64> = Vec::new();
        let mut idx: usize = 0;

        while idx < self.filters.len() {
            let outcome = {
                let filter = &mut self.filters[idx];
                filter.messages_processed = filter.messages_processed.saturating_add(1);
                eval(filter, &current)
            };
            filters_traversed = filters_traversed.saturating_add(1);

            match outcome {
                FilterStepOutcome::Pass => {
                    idx += 1;
                }
                FilterStepOutcome::Transform(next_payload) => {
                    self.filters[idx].messages_transformed =
                        self.filters[idx].messages_transformed.saturating_add(1);
                    current = next_payload;
                    idx += 1;
                }
                FilterStepOutcome::Deny { reason_code } => {
                    let by_filter_id = self.filters[idx].filter_id;
                    self.filters[idx].messages_denied =
                        self.filters[idx].messages_denied.saturating_add(1);
                    self.messages_denied = self.messages_denied.saturating_add(1);
                    return MessageVerdict::Denied {
                        by_filter_id,
                        reason_code,
                        filters_traversed,
                        auto_pruned_filters,
                    };
                }
                FilterStepOutcome::Fault { fault_code } => {
                    let filter_id = self.filters[idx].filter_id;
                    let fail_policy = self.filters[idx].fail_policy;
                    self.filters[idx].faults = self.filters[idx].faults.saturating_add(1);

                    match fail_policy {
                        FailPolicy::FailClosedDeny => {
                            self.filters[idx].messages_denied =
                                self.filters[idx].messages_denied.saturating_add(1);
                            self.messages_denied = self.messages_denied.saturating_add(1);
                            self.record_event(PipelineEvent::FaultClosedDeny {
                                epoch: self.epoch,
                                filter_id,
                                fault_code,
                            });
                            return MessageVerdict::FaultDenied {
                                by_filter_id: filter_id,
                                fault_code,
                                filters_traversed,
                                auto_pruned_filters,
                            };
                        }
                        FailPolicy::FailOpenBypass => {
                            self.record_event(PipelineEvent::FaultOpenBypassAndPrune {
                                epoch: self.epoch,
                                filter_id,
                                fault_code,
                            });
                            let _ = self.prune_filter_internal(filter_id, true);
                            auto_pruned_filters.push(filter_id);
                            // Do not increment `idx`: the former downstream filter
                            // now occupies `idx` and will receive the bypassed `current` payload.
                        }
                    }
                }
            }
        }

        self.messages_delivered = self.messages_delivered.saturating_add(1);
        MessageVerdict::Delivered {
            payload: current,
            filters_traversed,
            auto_pruned_filters,
            total_budget_us: self.cumulative_latency_us(),
        }
    }

    /// Return the ordered list of directed `(upstream, downstream)` links from
    /// `ClientPd` through every active filter to `BackendServer`.
    #[must_use]
    pub fn topology_links(&self) -> Vec<(ChainEndpoint, ChainEndpoint)> {
        let mut links = Vec::with_capacity(self.filters.len().saturating_add(1));
        let mut prev = ChainEndpoint::ClientPd(self.client_pd_id);
        for f in &self.filters {
            let node = ChainEndpoint::Filter(f.filter_id);
            links.push((prev, node));
            prev = node;
        }
        links.push((prev, ChainEndpoint::BackendServer(self.backend_server_id)));
        links
    }

    /// Verify that every active filter's `upstream` and `downstream` pointers
    /// form an unbroken doubly-linked chain from `ClientPd` to `BackendServer`.
    #[must_use]
    pub fn verify_chain_continuity(&self) -> bool {
        if self.filters.is_empty() {
            return true;
        }
        let len = self.filters.len();
        for (i, filter) in self.filters.iter().enumerate() {
            let expected_up = if i == 0 {
                ChainEndpoint::ClientPd(self.client_pd_id)
            } else {
                ChainEndpoint::Filter(self.filters[i - 1].filter_id)
            };
            let expected_down = if i + 1 == len {
                ChainEndpoint::BackendServer(self.backend_server_id)
            } else {
                ChainEndpoint::Filter(self.filters[i + 1].filter_id)
            };
            if filter.upstream != expected_up || filter.downstream != expected_down {
                return false;
            }
        }
        true
    }

    fn prune_filter_internal(
        &mut self,
        filter_id: u64,
        auto_pruned: bool,
    ) -> Result<PruneReceipt, FilterError> {
        let Some(pos) = self.filters.iter().position(|f| f.filter_id == filter_id) else {
            return Err(FilterError::FilterNotFound { filter_id });
        };

        let pruned_filter = self.filters.remove(pos);
        let reconnected_upstream = if pos == 0 {
            ChainEndpoint::ClientPd(self.client_pd_id)
        } else {
            ChainEndpoint::Filter(self.filters[pos - 1].filter_id)
        };
        let reconnected_downstream = if pos == self.filters.len() {
            ChainEndpoint::BackendServer(self.backend_server_id)
        } else {
            ChainEndpoint::Filter(self.filters[pos].filter_id)
        };

        if pos > 0 {
            self.filters[pos - 1].downstream = reconnected_downstream;
        }
        if pos < self.filters.len() {
            self.filters[pos].upstream = reconnected_upstream;
        }

        self.epoch = self.epoch.saturating_add(1);
        self.prune_count = self.prune_count.saturating_add(1);
        if auto_pruned {
            self.auto_prune_count = self.auto_prune_count.saturating_add(1);
        }
        self.record_event(PipelineEvent::Pruned {
            epoch: self.epoch,
            filter_id,
            auto_pruned,
        });

        Ok(PruneReceipt {
            pruned_filter,
            epoch: self.epoch,
            reconnected_upstream,
            reconnected_downstream,
            cumulative_latency_us: self.cumulative_latency_us(),
            auto_pruned,
        })
    }

    fn rewire_neighbors_around(&mut self, pos: usize) {
        let node = ChainEndpoint::Filter(self.filters[pos].filter_id);
        if pos > 0 {
            self.filters[pos - 1].downstream = node;
        }
        if pos + 1 < self.filters.len() {
            self.filters[pos + 1].upstream = node;
        }
    }

    fn record_event(&mut self, event: PipelineEvent) {
        if self.audit_log.len() >= MAX_AUDIT_EVENTS {
            self.audit_log.remove(0);
        }
        self.audit_log.push(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    const FULL_CHANNEL_RIGHTS: u64 = rights::READ_PAYLOAD
        | rights::WRITE_PAYLOAD
        | rights::DENY_MESSAGE
        | rights::EMIT_AUDIT
        | rights::CRYPTO_KEYSLOT
        | rights::DSP_SCRATCH;

    fn make_pipeline() -> FilterPipeline {
        FilterPipeline::new(
            42,
            1001,
            2002,
            FULL_CHANNEL_RIGHTS,
            DEFAULT_MAX_CUMULATIVE_LATENCY_US,
        )
    }

    fn sample_filter(id: u64, kind: FilterKind, rights_mask: u64, latency_us: u32) -> LiveFilter {
        LiveFilter::new(
            id,
            kind,
            rights_mask,
            latency_us,
            kind.default_fail_policy(),
            1,
            FilterBehavior::InspectOnly,
        )
    }

    #[test]
    fn test_01_graft_head_middle_tail_zero_restarts() {
        let mut pipe = make_pipeline();
        assert!(pipe.is_empty());
        assert!(pipe.verify_chain_continuity());

        // Graft at head (empty pipeline).
        let r_tail = pipe
            .graft_filter(
                0,
                sample_filter(30, FilterKind::FsCompression, rights::READ_PAYLOAD, 120),
                FULL_CHANNEL_RIGHTS,
            )
            .expect("graft initial filter");
        assert_eq!(r_tail.upstream, ChainEndpoint::ClientPd(1001));
        assert_eq!(r_tail.downstream, ChainEndpoint::BackendServer(2002));

        // Graft at head before filter 30.
        let r_head = pipe
            .graft_filter(
                0,
                sample_filter(10, FilterKind::PacketInspector, rights::READ_PAYLOAD, 80),
                FULL_CHANNEL_RIGHTS,
            )
            .expect("graft head filter");
        assert_eq!(r_head.upstream, ChainEndpoint::ClientPd(1001));
        assert_eq!(r_head.downstream, ChainEndpoint::Filter(30));

        // Graft in the middle between 10 and 30.
        let r_mid = pipe
            .graft_filter(
                1,
                sample_filter(20, FilterKind::FsEncryption, rights::READ_PAYLOAD, 150),
                FULL_CHANNEL_RIGHTS,
            )
            .expect("graft middle filter");
        assert_eq!(r_mid.upstream, ChainEndpoint::Filter(10));
        assert_eq!(r_mid.downstream, ChainEndpoint::Filter(30));

        // Graft at tail after 30.
        let r_end = pipe
            .graft_filter(
                3,
                sample_filter(40, FilterKind::AuditTap, rights::EMIT_AUDIT, 50),
                FULL_CHANNEL_RIGHTS,
            )
            .expect("graft tail filter");
        assert_eq!(r_end.upstream, ChainEndpoint::Filter(30));
        assert_eq!(r_end.downstream, ChainEndpoint::BackendServer(2002));

        let ids: Vec<u64> = pipe.filters().iter().map(|f| f.filter_id).collect();
        assert_eq!(ids, vec![10, 20, 30, 40]);
        assert!(pipe.verify_chain_continuity());
        assert_eq!(pipe.cumulative_latency_us(), 400);
        assert_eq!(pipe.graft_count(), 4);
        assert_eq!(pipe.restarts(), 0);
        assert_eq!(pipe.dropped_messages(), 0);
    }

    #[test]
    fn test_02_prune_reconnects_upstream_to_downstream_head_mid_tail() {
        let mut pipe = make_pipeline();
        for (pos, id) in [10u64, 20, 30].into_iter().enumerate() {
            pipe.graft_filter(
                pos,
                sample_filter(id, FilterKind::AuditTap, rights::EMIT_AUDIT, 100),
                FULL_CHANNEL_RIGHTS,
            )
            .expect("graft");
        }

        // Prune middle filter 20: 10 must reconnect directly to 30.
        let p_mid = pipe.prune_filter(20).expect("prune middle");
        assert_eq!(p_mid.reconnected_upstream, ChainEndpoint::Filter(10));
        assert_eq!(p_mid.reconnected_downstream, ChainEndpoint::Filter(30));
        assert!(!p_mid.auto_pruned);
        assert_eq!(p_mid.cumulative_latency_us, 200);
        assert!(pipe.verify_chain_continuity());

        // Prune head filter 10: ClientPd(1001) must reconnect directly to 30.
        let p_head = pipe.prune_filter(10).expect("prune head");
        assert_eq!(p_head.reconnected_upstream, ChainEndpoint::ClientPd(1001));
        assert_eq!(p_head.reconnected_downstream, ChainEndpoint::Filter(30));
        assert!(pipe.verify_chain_continuity());

        // Prune last filter 30: ClientPd(1001) reconnects directly to BackendServer(2002).
        let p_tail = pipe.prune_filter(30).expect("prune last");
        assert_eq!(p_tail.reconnected_upstream, ChainEndpoint::ClientPd(1001));
        assert_eq!(
            p_tail.reconnected_downstream,
            ChainEndpoint::BackendServer(2002)
        );
        assert!(pipe.is_empty());
        assert!(pipe.verify_chain_continuity());
        assert_eq!(
            pipe.topology_links(),
            vec![(
                ChainEndpoint::ClientPd(1001),
                ChainEndpoint::BackendServer(2002)
            )]
        );
        assert_eq!(pipe.prune_count(), 3);
        assert_eq!(pipe.dropped_messages(), 0);
        assert_eq!(pipe.restarts(), 0);
    }

    #[test]
    fn test_03_prune_unknown_filter_returns_not_found() {
        let mut pipe = make_pipeline();
        assert_eq!(
            pipe.prune_filter(999),
            Err(FilterError::FilterNotFound { filter_id: 999 })
        );
        assert_eq!(pipe.epoch(), 0);
    }

    #[test]
    fn test_04_capability_amplification_refused() {
        let readonly_channel = rights::READ_PAYLOAD | rights::EMIT_AUDIT;
        let mut pipe = FilterPipeline::new(
            7,
            100,
            200,
            readonly_channel,
            DEFAULT_MAX_CUMULATIVE_LATENCY_US,
        );

        let escalated = sample_filter(
            1,
            FilterKind::FsEncryption,
            rights::READ_PAYLOAD | rights::WRITE_PAYLOAD | rights::CRYPTO_KEYSLOT,
            100,
        );
        let err = pipe
            .graft_filter(0, escalated, readonly_channel)
            .expect_err("must refuse capability amplification");
        assert_eq!(
            err,
            FilterError::CapabilityAmplification {
                filter_id: 1,
                requested_rights: rights::READ_PAYLOAD
                    | rights::WRITE_PAYLOAD
                    | rights::CRYPTO_KEYSLOT,
                allowed_rights: readonly_channel,
                excess_rights: rights::WRITE_PAYLOAD | rights::CRYPTO_KEYSLOT,
            }
        );
        assert!(pipe.is_empty());
        assert_eq!(pipe.epoch(), 0);

        // Even if caller passes a wider mask to graft_filter, pipeline baseline rights still clamp it.
        let sneaky = sample_filter(2, FilterKind::Custom, rights::WRITE_PAYLOAD, 50);
        let err2 = pipe
            .graft_filter(0, sneaky, FULL_CHANNEL_RIGHTS)
            .expect_err("cannot exceed baseline channel rights");
        assert_eq!(
            err2,
            FilterError::CapabilityAmplification {
                filter_id: 2,
                requested_rights: rights::WRITE_PAYLOAD,
                allowed_rights: readonly_channel,
                excess_rights: rights::WRITE_PAYLOAD,
            }
        );

        // Passing a strictly narrower per-graft mask also enforces non-amplification.
        let mut full_pipe = make_pipeline();
        let audit_only = rights::EMIT_AUDIT;
        let too_wide = sample_filter(3, FilterKind::AuditTap, rights::READ_PAYLOAD, 50);
        assert_eq!(
            full_pipe.graft_filter(0, too_wide, audit_only),
            Err(FilterError::CapabilityAmplification {
                filter_id: 3,
                requested_rights: rights::READ_PAYLOAD,
                allowed_rights: audit_only,
                excess_rights: rights::READ_PAYLOAD,
            })
        );
    }

    #[test]
    fn test_05_duplicate_filter_id_and_invalid_position_rejected() {
        let mut pipe = make_pipeline();
        pipe.graft_filter(
            0,
            sample_filter(77, FilterKind::AuditTap, rights::EMIT_AUDIT, 50),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("initial graft");

        assert_eq!(
            pipe.graft_filter(
                1,
                sample_filter(77, FilterKind::AudioEqVst, rights::DSP_SCRATCH, 50),
                FULL_CHANNEL_RIGHTS,
            ),
            Err(FilterError::DuplicateFilterId { filter_id: 77 })
        );

        assert_eq!(
            pipe.graft_filter(
                2,
                sample_filter(78, FilterKind::AudioEqVst, rights::DSP_SCRATCH, 50),
                FULL_CHANNEL_RIGHTS,
            ),
            Err(FilterError::InvalidPosition {
                position: 2,
                current_len: 1,
            })
        );
        assert_eq!(pipe.len(), 1);
    }

    #[test]
    fn test_06_max_filters_chain_limit_enforced() {
        let mut pipe = make_pipeline();
        for i in 0..MAX_FILTERS {
            pipe.graft_filter(
                i,
                sample_filter((i as u64) + 1, FilterKind::AuditTap, rights::EMIT_AUDIT, 10),
                FULL_CHANNEL_RIGHTS,
            )
            .expect("graft within MAX_FILTERS");
        }
        assert_eq!(pipe.len(), MAX_FILTERS);
        assert!(pipe.verify_chain_continuity());

        let overflow = pipe.graft_filter(
            MAX_FILTERS,
            sample_filter(999, FilterKind::AuditTap, rights::EMIT_AUDIT, 10),
            FULL_CHANNEL_RIGHTS,
        );
        assert_eq!(
            overflow,
            Err(FilterError::PipelineFull {
                max_filters: MAX_FILTERS,
            })
        );
    }

    #[test]
    fn test_07_cumulative_latency_budget_and_overflow_enforced() {
        let mut pipe = FilterPipeline::new(9, 10, 20, FULL_CHANNEL_RIGHTS, 500);
        pipe.graft_filter(
            0,
            sample_filter(1, FilterKind::FsEncryption, rights::CRYPTO_KEYSLOT, 300),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("300 <= 500");

        // 300 + 250 = 550 > 500 -> rejected.
        assert_eq!(
            pipe.graft_filter(
                1,
                sample_filter(2, FilterKind::FsCompression, rights::WRITE_PAYLOAD, 250),
                FULL_CHANNEL_RIGHTS,
            ),
            Err(FilterError::LatencyBudgetExceeded {
                filter_id: 2,
                current_budget_us: 300,
                requested_budget_us: 250,
                max_budget_us: 500,
            })
        );

        // u32::MAX must not wrap around and bypass budget check.
        assert_eq!(
            pipe.graft_filter(
                1,
                sample_filter(3, FilterKind::Custom, rights::READ_PAYLOAD, u32::MAX),
                FULL_CHANNEL_RIGHTS,
            ),
            Err(FilterError::LatencyBudgetExceeded {
                filter_id: 3,
                current_budget_us: 300,
                requested_budget_us: u32::MAX,
                max_budget_us: 500,
            })
        );

        // Exact fit 300 + 200 = 500 succeeds.
        pipe.graft_filter(
            1,
            sample_filter(4, FilterKind::AudioEqVst, rights::DSP_SCRATCH, 200),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("exact budget fit");
        assert_eq!(pipe.cumulative_latency_us(), 500);

        // Pruning reclaims latency budget for a new filter.
        pipe.prune_filter(1).expect("prune 300us filter");
        assert_eq!(pipe.cumulative_latency_us(), 200);
        pipe.graft_filter(
            1,
            sample_filter(5, FilterKind::PacketInspector, rights::READ_PAYLOAD, 300),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("reclaimed budget");
        assert_eq!(pipe.cumulative_latency_us(), 500);
    }

    #[test]
    fn test_08_process_message_ordered_transforms() {
        let mut pipe = make_pipeline();
        pipe.graft_filter(
            0,
            LiveFilter::new(
                1,
                FilterKind::Custom,
                rights::WRITE_PAYLOAD,
                50,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::PrefixTag { tag: *b"HDR:" },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft prefix");
        pipe.graft_filter(
            1,
            LiveFilter::new(
                2,
                FilterKind::FsEncryption,
                rights::WRITE_PAYLOAD | rights::CRYPTO_KEYSLOT,
                100,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::XorTransform { key: 0x5A },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft xor");
        pipe.graft_filter(
            2,
            LiveFilter::new(
                3,
                FilterKind::FsCompression,
                rights::WRITE_PAYLOAD,
                75,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::AppendTag { tag: *b":END" },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft append");

        let verdict = pipe.process_message(b"hi");
        let mut expected: Vec<u8> = b"HDR:hi".iter().map(|b| b ^ 0x5A).collect();
        expected.extend_from_slice(b":END");

        assert_eq!(
            verdict,
            MessageVerdict::Delivered {
                payload: expected,
                filters_traversed: 3,
                auto_pruned_filters: vec![],
                total_budget_us: 225,
            }
        );
        assert_eq!(pipe.messages_delivered(), 1);
        assert_eq!(pipe.get_filter(2).unwrap().messages_transformed, 1);
    }

    #[test]
    fn test_09_process_message_policy_deny_short_circuits_downstream() {
        let mut pipe = make_pipeline();
        pipe.graft_filter(
            0,
            LiveFilter::new(
                10,
                FilterKind::PacketInspector,
                rights::READ_PAYLOAD | rights::DENY_MESSAGE,
                60,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::DenyIfContains {
                    forbidden_byte: b'X',
                    reason_code: 403,
                },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft inspector");
        pipe.graft_filter(
            1,
            LiveFilter::new(
                20,
                FilterKind::AuditTap,
                rights::EMIT_AUDIT,
                20,
                FailPolicy::FailOpenBypass,
                1,
                FilterBehavior::InspectOnly,
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft audit");

        let denied = pipe.process_message(b"bad-X-frame");
        assert_eq!(
            denied,
            MessageVerdict::Denied {
                by_filter_id: 10,
                reason_code: 403,
                filters_traversed: 1,
                auto_pruned_filters: vec![],
            }
        );
        // Downstream filter 20 must not have been invoked.
        assert_eq!(pipe.get_filter(20).unwrap().messages_processed, 0);
        assert_eq!(pipe.messages_denied(), 1);

        // Clean message passes both filters.
        let ok = pipe.process_message(b"clean-frame");
        assert_eq!(
            ok,
            MessageVerdict::Delivered {
                payload: b"clean-frame".to_vec(),
                filters_traversed: 2,
                auto_pruned_filters: vec![],
                total_budget_us: 80,
            }
        );
        assert_eq!(pipe.get_filter(20).unwrap().messages_processed, 1);
    }

    #[test]
    fn test_10_fail_closed_deny_fault_keeps_security_filter_attached() {
        let mut pipe = make_pipeline();
        pipe.graft_filter(
            0,
            LiveFilter::new(
                100,
                FilterKind::AuditTap,
                rights::EMIT_AUDIT,
                25,
                FailPolicy::FailOpenBypass,
                1,
                FilterBehavior::InspectOnly,
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft audit");
        pipe.graft_filter(
            1,
            LiveFilter::new(
                200,
                FilterKind::FsEncryption,
                rights::WRITE_PAYLOAD | rights::CRYPTO_KEYSLOT,
                120,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::InjectFault { fault_code: 9001 },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft faulting encryption filter");
        pipe.graft_filter(
            2,
            LiveFilter::new(
                300,
                FilterKind::FsCompression,
                rights::WRITE_PAYLOAD,
                80,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::AppendTag { tag: *b"CMP!" },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft compression");

        let verdict = pipe.process_message(b"secret-block");
        assert_eq!(
            verdict,
            MessageVerdict::FaultDenied {
                by_filter_id: 200,
                fault_code: 9001,
                filters_traversed: 2,
                auto_pruned_filters: vec![],
            }
        );
        // Security filter must NOT be pruned or bypassed.
        assert_eq!(pipe.len(), 3);
        assert_eq!(pipe.auto_prune_count(), 0);
        assert_eq!(pipe.get_filter(200).unwrap().faults, 1);
        assert_eq!(pipe.get_filter(300).unwrap().messages_processed, 0);
        assert!(pipe.verify_chain_continuity());
    }

    #[test]
    fn test_11_fail_open_bypass_fault_auto_prunes_and_delivers_zero_drop() {
        let mut pipe = make_pipeline();
        pipe.graft_filter(
            0,
            LiveFilter::new(
                11,
                FilterKind::Custom,
                rights::WRITE_PAYLOAD,
                40,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::PrefixTag { tag: *b"PCM:" },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft upstream");
        pipe.graft_filter(
            1,
            LiveFilter::new(
                22,
                FilterKind::AudioEqVst,
                rights::DSP_SCRATCH | rights::WRITE_PAYLOAD,
                90,
                FailPolicy::FailOpenBypass,
                1,
                FilterBehavior::InjectFault { fault_code: 77 },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft faulting audio EQ");
        pipe.graft_filter(
            2,
            LiveFilter::new(
                33,
                FilterKind::AuditTap,
                rights::EMIT_AUDIT,
                30,
                FailPolicy::FailOpenBypass,
                1,
                FilterBehavior::AppendTag { tag: *b":LOG" },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft downstream audit");

        let verdict = pipe.process_message(b"audio");
        assert_eq!(
            verdict,
            MessageVerdict::Delivered {
                payload: b"PCM:audio:LOG".to_vec(),
                filters_traversed: 3,
                auto_pruned_filters: vec![22],
                total_budget_us: 70,
            }
        );
        // Filter 22 was auto-pruned; 11 is now wired directly to 33.
        assert_eq!(pipe.len(), 2);
        assert_eq!(pipe.auto_prune_count(), 1);
        assert_eq!(pipe.prune_count(), 1);
        assert_eq!(pipe.dropped_messages(), 0);
        assert_eq!(pipe.restarts(), 0);
        assert!(pipe.get_filter(22).is_none());
        assert_eq!(
            pipe.get_filter(11).unwrap().downstream,
            ChainEndpoint::Filter(33)
        );
        assert_eq!(
            pipe.get_filter(33).unwrap().upstream,
            ChainEndpoint::Filter(11)
        );
        assert!(pipe.verify_chain_continuity());
    }

    #[test]
    fn test_12_multiple_consecutive_fail_open_faults_auto_prune_cleanly() {
        let mut pipe = make_pipeline();
        pipe.graft_filter(
            0,
            LiveFilter::new(
                1,
                FilterKind::AudioEqVst,
                rights::DSP_SCRATCH,
                50,
                FailPolicy::FailOpenBypass,
                1,
                FilterBehavior::InjectFault { fault_code: 1 },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft 1");
        pipe.graft_filter(
            1,
            LiveFilter::new(
                2,
                FilterKind::AuditTap,
                rights::EMIT_AUDIT,
                50,
                FailPolicy::FailOpenBypass,
                1,
                FilterBehavior::InjectFault { fault_code: 2 },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft 2");
        pipe.graft_filter(
            2,
            LiveFilter::new(
                3,
                FilterKind::Custom,
                rights::WRITE_PAYLOAD,
                50,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::XorTransform { key: 0xFF },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft 3");

        let verdict = pipe.process_message(&[0x00, 0xFF]);
        assert_eq!(
            verdict,
            MessageVerdict::Delivered {
                payload: vec![0xFF, 0x00],
                filters_traversed: 3,
                auto_pruned_filters: vec![1, 2],
                total_budget_us: 50,
            }
        );
        assert_eq!(pipe.len(), 1);
        assert_eq!(pipe.auto_prune_count(), 2);
        assert!(pipe.verify_chain_continuity());
        assert_eq!(
            pipe.get_filter(3).unwrap().upstream,
            ChainEndpoint::ClientPd(1001)
        );

        // Next message sees only the surviving filter 3.
        let verdict2 = pipe.process_message(&[0x0F]);
        assert_eq!(
            verdict2,
            MessageVerdict::Delivered {
                payload: vec![0xF0],
                filters_traversed: 1,
                auto_pruned_filters: vec![],
                total_budget_us: 50,
            }
        );
    }

    #[test]
    fn test_13_hotswap_filter_in_place_generation_and_guards() {
        let mut pipe = FilterPipeline::new(5, 10, 20, FULL_CHANNEL_RIGHTS, 300);
        pipe.graft_filter(
            0,
            LiveFilter::new(
                50,
                FilterKind::FsEncryption,
                rights::WRITE_PAYLOAD | rights::CRYPTO_KEYSLOT,
                150,
                FailPolicy::FailClosedDeny,
                1,
                FilterBehavior::XorTransform { key: 0x11 },
            ),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft v1");

        // Stale generation (<= 1) refused.
        let stale = LiveFilter::new(
            50,
            FilterKind::FsEncryption,
            rights::WRITE_PAYLOAD | rights::CRYPTO_KEYSLOT,
            150,
            FailPolicy::FailClosedDeny,
            1,
            FilterBehavior::XorTransform { key: 0x22 },
        );
        assert_eq!(
            pipe.hotswap_filter(stale, FULL_CHANNEL_RIGHTS),
            Err(FilterError::StaleGeneration {
                filter_id: 50,
                current_generation: 1,
                proposed_generation: 1,
            })
        );

        // Latency budget overrun (> 300) refused.
        let too_slow = LiveFilter::new(
            50,
            FilterKind::FsEncryption,
            rights::WRITE_PAYLOAD | rights::CRYPTO_KEYSLOT,
            301,
            FailPolicy::FailClosedDeny,
            2,
            FilterBehavior::XorTransform { key: 0x22 },
        );
        assert_eq!(
            pipe.hotswap_filter(too_slow, FULL_CHANNEL_RIGHTS),
            Err(FilterError::LatencyBudgetExceeded {
                filter_id: 50,
                current_budget_us: 0,
                requested_budget_us: 301,
                max_budget_us: 300,
            })
        );

        // Valid generation 2 hotswap succeeds with zero restarts.
        let v2 = LiveFilter::new(
            50,
            FilterKind::FsEncryption,
            rights::WRITE_PAYLOAD | rights::CRYPTO_KEYSLOT,
            200,
            FailPolicy::FailClosedDeny,
            2,
            FilterBehavior::XorTransform { key: 0x22 },
        );
        let receipt = pipe
            .hotswap_filter(v2, FULL_CHANNEL_RIGHTS)
            .expect("hotswap v1 -> v2");
        assert_eq!(receipt.old_generation, 1);
        assert_eq!(receipt.new_generation, 2);
        assert_eq!(receipt.cumulative_latency_us, 200);
        assert_eq!(pipe.hotswap_count(), 1);
        assert_eq!(pipe.restarts(), 0);
        assert!(pipe.verify_chain_continuity());

        assert_eq!(
            pipe.process_message(&[0x00]),
            MessageVerdict::Delivered {
                payload: vec![0x22],
                filters_traversed: 1,
                auto_pruned_filters: vec![],
                total_budget_us: 200,
            }
        );
    }

    #[test]
    fn test_14_process_message_with_custom_evaluator_and_filter_kind_defaults() {
        assert_eq!(
            FilterKind::PacketInspector.default_fail_policy(),
            FailPolicy::FailClosedDeny
        );
        assert_eq!(
            FilterKind::FsEncryption.default_fail_policy(),
            FailPolicy::FailClosedDeny
        );
        assert_eq!(
            FilterKind::FsCompression.default_fail_policy(),
            FailPolicy::FailClosedDeny
        );
        assert_eq!(
            FilterKind::Custom.default_fail_policy(),
            FailPolicy::FailClosedDeny
        );
        assert_eq!(
            FilterKind::AudioEqVst.default_fail_policy(),
            FailPolicy::FailOpenBypass
        );
        assert_eq!(
            FilterKind::AuditTap.default_fail_policy(),
            FailPolicy::FailOpenBypass
        );

        let mut pipe = make_pipeline();
        pipe.graft_filter(
            0,
            sample_filter(1, FilterKind::AuditTap, rights::EMIT_AUDIT, 10),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft");
        pipe.graft_filter(
            1,
            sample_filter(2, FilterKind::Custom, rights::WRITE_PAYLOAD, 20),
            FULL_CHANNEL_RIGHTS,
        )
        .expect("graft");

        let mut observed_kinds = Vec::new();
        let verdict = pipe.process_message_with(b"abc", |filter, buf| {
            observed_kinds.push(filter.kind.as_str());
            if filter.filter_id == 2 {
                let mut rev = buf.to_vec();
                rev.reverse();
                FilterStepOutcome::Transform(rev)
            } else {
                FilterStepOutcome::Pass
            }
        });

        assert_eq!(observed_kinds, vec!["audit-tap", "custom"]);
        assert_eq!(
            verdict,
            MessageVerdict::Delivered {
                payload: b"cba".to_vec(),
                filters_traversed: 2,
                auto_pruned_filters: vec![],
                total_budget_us: 30,
            }
        );
    }
}
