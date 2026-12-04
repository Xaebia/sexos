// SPDX-License-Identifier: GPL-3.0-only
//! Spindle Live Server Superpowers Inspector UI Controller.
//!
//! Designed for `#![no_std]` + `alloc` targets with `#![forbid(unsafe_code)]`,
//! zero external dependencies, and pure integer arithmetic:
//! - **TimeTravel tab**: inspects server checkpoints, byte usage, rewind epoch,
//!   and dispatches `CaptureCheckpoint`, `RewindToCheckpoint` (`< 2 ms` SLA
//!   badge), and `StepForward`.
//! - **FilterPipeline tab**: inspects grafted filters per channel
//!   (`PacketInspector`, `AudioEqVst`, `FsCompression`, `FsEncryption`,
//!   `AuditTap`), rights masks, and latency budgets, and dispatches
//!   `GraftFilter`, `PruneFilter`, and `HotswapFilter` with a strict capability
//!   non-amplification guard.
//! - **ShadowAb tab**: inspects live primary vs shadow driver parity, mismatch
//!   count, and exact p99 speedup/regression in basis points (bps), and
//!   dispatches `StartShadowAb`, `RecordShadowTelemetry`, `PromoteViaHotswap`,
//!   and `PruneShadow`.
//! - Enforces canonical SexOS terminology ONLY (`graft`, `prune`, `hotswap`,
//!   `Reboot`) via `audit_canonical_terminology(&self)`.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Rewind latency SLA threshold: strictly under 2 ms (`2_000 us`).
pub const REWIND_SLA_US: u64 = 2_000;

/// Maximum checkpoints retained per server in the TimeTravel tab.
pub const MAX_CHECKPOINTS_PER_SERVER: usize = 64;

/// Default per-server checkpoint memory cap (32 MiB).
pub const DEFAULT_CHECKPOINT_MEMORY_CAP_BYTES: u64 = 32 * 1024 * 1024;

/// Maximum filters grafted concurrently onto a single channel.
pub const MAX_FILTERS_PER_CHANNEL: usize = 16;

/// Default per-channel filter latency budget (`500 us`).
pub const DEFAULT_FILTER_LATENCY_BUDGET_US: u64 = 500;

/// Maximum retained inspector audit log entries.
pub const MAX_EVENT_LOG_ENTRIES: usize = 128;

/// Basis points scale (`10_000 bps = 100.00%`).
pub const BPS_SCALE: i64 = 10_000;

/// Capability right bit: read channel frames/buffers.
pub const RIGHT_READ: u64 = 1 << 0;
/// Capability right bit: write/mutate channel frames/buffers.
pub const RIGHT_WRITE: u64 = 1 << 1;
/// Capability right bit: inspect metadata/headers without mutation.
pub const RIGHT_INSPECT: u64 = 1 << 2;
/// Capability right bit: transform payload (DSP, compression, etc.).
pub const RIGHT_TRANSFORM: u64 = 1 << 3;
/// Capability right bit: emit immutable audit tap records.
pub const RIGHT_AUDIT: u64 = 1 << 4;
/// Capability right bit: cryptographic key/cipher operations.
pub const RIGHT_CRYPTO: u64 = 1 << 5;

/// Forbidden non-canonical terms rejected by `audit_canonical_terminology`.
pub const FORBIDDEN_TERMINOLOGY: [&str; 4] = ["sudo", "uid 0", "hotwire", "inject"];

/// Active tab in the Spindle Live Server Superpowers Inspector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    TimeTravel,
    FilterPipeline,
    ShadowAb,
}

impl InspectorTab {
    /// Human-readable canonical tab title.
    pub const fn label(self) -> &'static str {
        match self {
            Self::TimeTravel => "TimeTravel",
            Self::FilterPipeline => "FilterPipeline",
            Self::ShadowAb => "ShadowAb",
        }
    }

    /// Cycles to the next inspector tab.
    pub const fn next(self) -> Self {
        match self {
            Self::TimeTravel => Self::FilterPipeline,
            Self::FilterPipeline => Self::ShadowAb,
            Self::ShadowAb => Self::TimeTravel,
        }
    }

    /// Cycles to the previous inspector tab.
    pub const fn prev(self) -> Self {
        match self {
            Self::TimeTravel => Self::ShadowAb,
            Self::FilterPipeline => Self::TimeTravel,
            Self::ShadowAb => Self::FilterPipeline,
        }
    }
}

/// SLA badge for server checkpoint rewinds (`< 2 ms` target).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RewindSlaBadge {
    Idle,
    WithinSla,
    ExceededSla,
}

impl RewindSlaBadge {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "IDLE (< 2 ms SLA)",
            Self::WithinSla => "< 2 ms SLA OK",
            Self::ExceededSla => ">= 2 ms SLA BREACH",
        }
    }
}

/// A single captured server state checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerCheckpoint {
    pub checkpoint_id: u64,
    pub epoch: u64,
    pub state_bytes: u64,
    pub captured_at_us: u64,
    pub label: String,
    pub state_digest: u64,
}

/// Per-server TimeTravel state tracked by the inspector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimeTravelServerState {
    pub server_name: String,
    pub current_epoch: u64,
    pub rewind_epoch: Option<u64>,
    pub active_cursor: Option<usize>,
    pub checkpoints: Vec<ServerCheckpoint>,
    pub total_bytes_used: u64,
    pub memory_cap_bytes: u64,
    pub last_rewind_us: Option<u64>,
    pub rewind_count: u64,
    pub step_forward_count: u64,
    next_checkpoint_id: u64,
}

impl TimeTravelServerState {
    /// Creates a new TimeTravel tracker for `server_name`.
    pub fn new(server_name: impl Into<String>, memory_cap_bytes: u64) -> Self {
        Self {
            server_name: server_name.into(),
            current_epoch: 0,
            rewind_epoch: None,
            active_cursor: None,
            checkpoints: Vec::new(),
            total_bytes_used: 0,
            memory_cap_bytes,
            last_rewind_us: None,
            rewind_count: 0,
            step_forward_count: 0,
            next_checkpoint_id: 1,
        }
    }

    /// Evaluates the `< 2 ms` rewind SLA badge for this server.
    pub fn sla_badge(&self) -> RewindSlaBadge {
        match self.last_rewind_us {
            None => RewindSlaBadge::Idle,
            Some(us) if us < REWIND_SLA_US => RewindSlaBadge::WithinSla,
            Some(_) => RewindSlaBadge::ExceededSla,
        }
    }

    /// Returns true if the server is rewound to an earlier checkpoint and can step forward.
    pub fn can_step_forward(&self) -> bool {
        match self.active_cursor {
            Some(idx) => idx + 1 < self.checkpoints.len(),
            None => false,
        }
    }

    /// Memory utilization in basis points (`0..=10_000`), pure integer math.
    pub fn memory_usage_bps(&self) -> u64 {
        if self.memory_cap_bytes == 0 {
            return 0;
        }
        let num = (self.total_bytes_used as u128).saturating_mul(BPS_SCALE as u128);
        let pct = num / (self.memory_cap_bytes as u128);
        if pct > BPS_SCALE as u128 {
            BPS_SCALE as u64
        } else {
            pct as u64
        }
    }
}

/// Supported grafted filter kinds on SexOS IPC/data channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterKind {
    PacketInspector,
    AudioEqVst,
    FsCompression,
    FsEncryption,
    AuditTap,
}

impl FilterKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::PacketInspector => "PacketInspector",
            Self::AudioEqVst => "AudioEqVst",
            Self::FsCompression => "FsCompression",
            Self::FsEncryption => "FsEncryption",
            Self::AuditTap => "AuditTap",
        }
    }
}

/// An active filter grafted onto a channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraftedFilter {
    pub filter_id: u64,
    pub name: String,
    pub kind: FilterKind,
    pub generation: u32,
    pub rights_mask: u64,
    pub latency_us: u64,
    pub packets_processed: u64,
}

/// Per-channel filter pipeline state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterChannelState {
    pub channel_name: String,
    pub channel_rights_mask: u64,
    pub latency_budget_us: u64,
    pub filters: Vec<GraftedFilter>,
    next_filter_id: u64,
}

impl FilterChannelState {
    /// Creates a new filter pipeline channel with a capability ceiling and latency budget.
    pub fn new(
        channel_name: impl Into<String>,
        channel_rights_mask: u64,
        latency_budget_us: u64,
    ) -> Self {
        Self {
            channel_name: channel_name.into(),
            channel_rights_mask,
            latency_budget_us,
            filters: Vec::new(),
            next_filter_id: 1,
        }
    }

    /// Total latency across all currently grafted filters in microseconds.
    pub fn total_latency_us(&self) -> u64 {
        let mut total: u64 = 0;
        for f in &self.filters {
            total = total.saturating_add(f.latency_us);
        }
        total
    }

    /// Remaining latency budget in microseconds.
    pub fn remaining_latency_budget_us(&self) -> u64 {
        self.latency_budget_us
            .saturating_sub(self.total_latency_us())
    }
}

/// Lifecycle state of a Shadow A/B driver comparison session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowAbStatus {
    Idle,
    Running,
    Promoted,
    Pruned,
}

impl ShadowAbStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Running => "Running",
            Self::Promoted => "Promoted",
            Self::Pruned => "Pruned",
        }
    }
}

/// Live primary vs shadow driver comparison session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowAbSession {
    pub session_id: u64,
    pub service_name: String,
    pub primary_driver: String,
    pub shadow_driver: String,
    pub status: ShadowAbStatus,
    pub samples_compared: u64,
    pub mismatch_count: u64,
    pub primary_p99_us: u64,
    pub shadow_p99_us: u64,
    pub min_samples_for_promote: u64,
    pub max_regression_bps_for_promote: i64,
    pub promotions_count: u64,
}

impl ShadowAbSession {
    /// Exact parity in basis points (`0..=10_000`, where `10_000 = 100.00%`).
    /// Returns `0` when no samples have been compared yet.
    pub fn parity_bps(&self) -> u64 {
        if self.samples_compared == 0 {
            return 0;
        }
        let matched = self.samples_compared.saturating_sub(self.mismatch_count);
        let num = (matched as u128).saturating_mul(BPS_SCALE as u128);
        (num / (self.samples_compared as u128)) as u64
    }

    /// Exact p99 speedup/regression in basis points using pure integer math.
    ///
    /// Positive values indicate a **speedup** (shadow p99 < primary p99).
    /// Negative values indicate a **regression** (shadow p99 > primary p99).
    /// Returns `0` if `primary_p99_us == 0`.
    pub fn p99_speedup_bps(&self) -> i64 {
        if self.primary_p99_us == 0 {
            return 0;
        }
        let diff = (self.primary_p99_us as i128) - (self.shadow_p99_us as i128);
        let scaled = diff.saturating_mul(BPS_SCALE as i128);
        let bps = scaled / (self.primary_p99_us as i128);
        if bps > i64::MAX as i128 {
            i64::MAX
        } else if bps < i64::MIN as i128 {
            i64::MIN
        } else {
            bps as i64
        }
    }
}

/// Interactive actions dispatched by the Spindle Live Inspector UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InspectorAction {
    SelectTab(InspectorTab),
    CaptureCheckpoint {
        server: String,
        state_bytes: u64,
        captured_at_us: u64,
        label: String,
        state_digest: u64,
    },
    RewindToCheckpoint {
        server: String,
        checkpoint_id: u64,
        rewind_duration_us: u64,
    },
    StepForward {
        server: String,
    },
    GraftFilter {
        channel: String,
        name: String,
        kind: FilterKind,
        rights_mask: u64,
        latency_us: u64,
    },
    PruneFilter {
        channel: String,
        filter_id: u64,
    },
    HotswapFilter {
        channel: String,
        filter_id: u64,
        new_name: String,
        new_kind: FilterKind,
        new_rights_mask: u64,
        new_latency_us: u64,
    },
    StartShadowAb {
        service: String,
        primary_driver: String,
        shadow_driver: String,
        min_samples_for_promote: u64,
        max_regression_bps_for_promote: i64,
    },
    RecordShadowTelemetry {
        service: String,
        samples_delta: u64,
        mismatches_delta: u64,
        primary_p99_us: u64,
        shadow_p99_us: u64,
    },
    PromoteViaHotswap {
        service: String,
    },
    PruneShadow {
        service: String,
    },
}

/// Outcome returned when an `InspectorAction` succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InspectorOutcome {
    TabSelected(InspectorTab),
    CheckpointCaptured {
        server: String,
        checkpoint_id: u64,
        epoch: u64,
    },
    Rewound {
        server: String,
        checkpoint_id: u64,
        target_epoch: u64,
        duration_us: u64,
        sla_badge: RewindSlaBadge,
    },
    SteppedForward {
        server: String,
        checkpoint_id: u64,
        epoch: u64,
    },
    FilterGrafted {
        channel: String,
        filter_id: u64,
    },
    FilterPruned {
        channel: String,
        filter_id: u64,
    },
    FilterHotswapped {
        channel: String,
        filter_id: u64,
        generation: u32,
    },
    ShadowAbStarted {
        service: String,
        session_id: u64,
    },
    ShadowTelemetryRecorded {
        service: String,
        samples_compared: u64,
        mismatch_count: u64,
        p99_speedup_bps: i64,
    },
    ShadowPromotedViaHotswap {
        service: String,
        new_primary_driver: String,
        p99_speedup_bps: i64,
    },
    ShadowPruned {
        service: String,
        pruned_driver: String,
    },
}

/// Guard and validation errors returned when an `InspectorAction` is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InspectorError {
    UnknownServer(String),
    UnknownCheckpoint {
        server: String,
        checkpoint_id: u64,
    },
    CheckpointMemoryCapExceeded {
        server: String,
        requested_bytes: u64,
        available_bytes: u64,
    },
    CheckpointLimitReached {
        server: String,
        max_checkpoints: usize,
    },
    AlreadyAtLatestCheckpoint {
        server: String,
    },
    UnknownChannel(String),
    UnknownFilter {
        channel: String,
        filter_id: u64,
    },
    FilterLimitReached {
        channel: String,
        max_filters: usize,
    },
    CapabilityAmplificationRefused {
        channel: String,
        allowed_mask: u64,
        requested_mask: u64,
    },
    FilterLatencyBudgetExceeded {
        channel: String,
        projected_us: u64,
        budget_us: u64,
    },
    UnknownShadowService(String),
    ShadowAlreadyRunning(String),
    ShadowNotRunning(String),
    ShadowParityMismatchRefused {
        service: String,
        mismatch_count: u64,
    },
    ShadowInsufficientSamples {
        service: String,
        samples: u64,
        required: u64,
    },
    ShadowLatencyRegressionRefused {
        service: String,
        speedup_bps: i64,
        max_regression_bps: i64,
    },
}

/// Root UI controller state for the Spindle Live Server Superpowers Inspector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveInspectorState {
    pub active_tab: InspectorTab,
    pub time_travel_servers: Vec<TimeTravelServerState>,
    pub filter_channels: Vec<FilterChannelState>,
    pub shadow_sessions: Vec<ShadowAbSession>,
    pub event_log: Vec<String>,
    next_shadow_session_id: u64,
}

impl Default for LiveInspectorState {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveInspectorState {
    /// Creates an empty inspector state starting on `InspectorTab::TimeTravel`.
    pub fn new() -> Self {
        Self {
            active_tab: InspectorTab::TimeTravel,
            time_travel_servers: Vec::new(),
            filter_channels: Vec::new(),
            shadow_sessions: Vec::new(),
            event_log: Vec::new(),
            next_shadow_session_id: 1,
        }
    }

    /// Creates an inspector pre-populated with canonical SexOS servers and channels.
    pub fn with_default_topology() -> Self {
        let mut state = Self::new();
        state.register_server("sexnet", DEFAULT_CHECKPOINT_MEMORY_CAP_BYTES);
        state.register_server("sexaudio", DEFAULT_CHECKPOINT_MEMORY_CAP_BYTES);
        state.register_server("sexfs", DEFAULT_CHECKPOINT_MEMORY_CAP_BYTES);

        state.register_channel(
            "net.ingress",
            RIGHT_READ | RIGHT_INSPECT | RIGHT_AUDIT,
            DEFAULT_FILTER_LATENCY_BUDGET_US,
        );
        state.register_channel(
            "audio.dsp",
            RIGHT_READ | RIGHT_WRITE | RIGHT_TRANSFORM | RIGHT_AUDIT,
            DEFAULT_FILTER_LATENCY_BUDGET_US,
        );
        state.register_channel(
            "fs.block",
            RIGHT_READ | RIGHT_WRITE | RIGHT_TRANSFORM | RIGHT_CRYPTO | RIGHT_AUDIT,
            DEFAULT_FILTER_LATENCY_BUDGET_US,
        );
        state
    }

    /// Registers a server for TimeTravel checkpoint inspection.
    pub fn register_server(&mut self, server_name: impl Into<String>, memory_cap_bytes: u64) {
        let name = server_name.into();
        if self
            .time_travel_servers
            .iter()
            .any(|s| s.server_name == name)
        {
            return;
        }
        self.time_travel_servers
            .push(TimeTravelServerState::new(name, memory_cap_bytes));
    }

    /// Registers a channel for FilterPipeline graft/prune/hotswap management.
    pub fn register_channel(
        &mut self,
        channel_name: impl Into<String>,
        channel_rights_mask: u64,
        latency_budget_us: u64,
    ) {
        let name = channel_name.into();
        if self.filter_channels.iter().any(|c| c.channel_name == name) {
            return;
        }
        self.filter_channels.push(FilterChannelState::new(
            name,
            channel_rights_mask,
            latency_budget_us,
        ));
    }

    /// Returns the currently active tab.
    pub const fn active_tab(&self) -> InspectorTab {
        self.active_tab
    }

    /// Looks up a TimeTravel server by name.
    pub fn server(&self, name: &str) -> Option<&TimeTravelServerState> {
        self.time_travel_servers
            .iter()
            .find(|s| s.server_name == name)
    }

    /// Looks up a FilterPipeline channel by name.
    pub fn channel(&self, name: &str) -> Option<&FilterChannelState> {
        self.filter_channels
            .iter()
            .find(|c| c.channel_name == name)
    }

    /// Looks up a Shadow A/B session by service name.
    pub fn shadow_session(&self, service: &str) -> Option<&ShadowAbSession> {
        self.shadow_sessions
            .iter()
            .find(|s| s.service_name == service)
    }

    /// Appends a bounded audit entry to the inspector event log.
    fn push_log(&mut self, entry: String) {
        if self.event_log.len() >= MAX_EVENT_LOG_ENTRIES {
            self.event_log.remove(0);
        }
        self.event_log.push(entry);
    }

    /// Dispatches an interactive UI action with strict safety guards.
    pub fn dispatch(&mut self, action: InspectorAction) -> Result<InspectorOutcome, InspectorError> {
        match action {
            InspectorAction::SelectTab(tab) => {
                self.active_tab = tab;
                self.push_log(format!("tab -> {}", tab.label()));
                Ok(InspectorOutcome::TabSelected(tab))
            }
            InspectorAction::CaptureCheckpoint {
                server,
                state_bytes,
                captured_at_us,
                label,
                state_digest,
            } => self.handle_capture_checkpoint(
                server,
                state_bytes,
                captured_at_us,
                label,
                state_digest,
            ),
            InspectorAction::RewindToCheckpoint {
                server,
                checkpoint_id,
                rewind_duration_us,
            } => self.handle_rewind_to_checkpoint(server, checkpoint_id, rewind_duration_us),
            InspectorAction::StepForward { server } => self.handle_step_forward(server),
            InspectorAction::GraftFilter {
                channel,
                name,
                kind,
                rights_mask,
                latency_us,
            } => self.handle_graft_filter(channel, name, kind, rights_mask, latency_us),
            InspectorAction::PruneFilter { channel, filter_id } => {
                self.handle_prune_filter(channel, filter_id)
            }
            InspectorAction::HotswapFilter {
                channel,
                filter_id,
                new_name,
                new_kind,
                new_rights_mask,
                new_latency_us,
            } => self.handle_hotswap_filter(
                channel,
                filter_id,
                new_name,
                new_kind,
                new_rights_mask,
                new_latency_us,
            ),
            InspectorAction::StartShadowAb {
                service,
                primary_driver,
                shadow_driver,
                min_samples_for_promote,
                max_regression_bps_for_promote,
            } => self.handle_start_shadow_ab(
                service,
                primary_driver,
                shadow_driver,
                min_samples_for_promote,
                max_regression_bps_for_promote,
            ),
            InspectorAction::RecordShadowTelemetry {
                service,
                samples_delta,
                mismatches_delta,
                primary_p99_us,
                shadow_p99_us,
            } => self.handle_record_shadow_telemetry(
                service,
                samples_delta,
                mismatches_delta,
                primary_p99_us,
                shadow_p99_us,
            ),
            InspectorAction::PromoteViaHotswap { service } => {
                self.handle_promote_via_hotswap(service)
            }
            InspectorAction::PruneShadow { service } => self.handle_prune_shadow(service),
        }
    }

    fn handle_capture_checkpoint(
        &mut self,
        server: String,
        state_bytes: u64,
        captured_at_us: u64,
        label: String,
        state_digest: u64,
    ) -> Result<InspectorOutcome, InspectorError> {
        let srv = self
            .time_travel_servers
            .iter_mut()
            .find(|s| s.server_name == server)
            .ok_or_else(|| InspectorError::UnknownServer(server.clone()))?;

        if srv.checkpoints.len() >= MAX_CHECKPOINTS_PER_SERVER {
            return Err(InspectorError::CheckpointLimitReached {
                server,
                max_checkpoints: MAX_CHECKPOINTS_PER_SERVER,
            });
        }

        let available = srv.memory_cap_bytes.saturating_sub(srv.total_bytes_used);
        if state_bytes > available {
            return Err(InspectorError::CheckpointMemoryCapExceeded {
                server,
                requested_bytes: state_bytes,
                available_bytes: available,
            });
        }

        let checkpoint_id = srv.next_checkpoint_id;
        srv.next_checkpoint_id = srv.next_checkpoint_id.saturating_add(1);
        srv.current_epoch = srv.current_epoch.saturating_add(1);
        let epoch = srv.current_epoch;

        srv.checkpoints.push(ServerCheckpoint {
            checkpoint_id,
            epoch,
            state_bytes,
            captured_at_us,
            label,
            state_digest,
        });
        srv.total_bytes_used = srv.total_bytes_used.saturating_add(state_bytes);
        srv.active_cursor = Some(srv.checkpoints.len() - 1);
        srv.rewind_epoch = None;

        self.push_log(format!(
            "TimeTravel capture {} cp#{} epoch={} ({} B)",
            server, checkpoint_id, epoch, state_bytes
        ));

        Ok(InspectorOutcome::CheckpointCaptured {
            server,
            checkpoint_id,
            epoch,
        })
    }

    fn handle_rewind_to_checkpoint(
        &mut self,
        server: String,
        checkpoint_id: u64,
        rewind_duration_us: u64,
    ) -> Result<InspectorOutcome, InspectorError> {
        let srv = self
            .time_travel_servers
            .iter_mut()
            .find(|s| s.server_name == server)
            .ok_or_else(|| InspectorError::UnknownServer(server.clone()))?;

        let idx = srv
            .checkpoints
            .iter()
            .position(|cp| cp.checkpoint_id == checkpoint_id)
            .ok_or_else(|| InspectorError::UnknownCheckpoint {
                server: server.clone(),
                checkpoint_id,
            })?;

        let target_epoch = srv.checkpoints[idx].epoch;
        srv.active_cursor = Some(idx);
        srv.rewind_epoch = Some(target_epoch);
        srv.last_rewind_us = Some(rewind_duration_us);
        srv.rewind_count = srv.rewind_count.saturating_add(1);
        let sla_badge = srv.sla_badge();

        self.push_log(format!(
            "TimeTravel rewind {} -> cp#{} epoch={} in {} us [{}]",
            server,
            checkpoint_id,
            target_epoch,
            rewind_duration_us,
            sla_badge.label()
        ));

        Ok(InspectorOutcome::Rewound {
            server,
            checkpoint_id,
            target_epoch,
            duration_us: rewind_duration_us,
            sla_badge,
        })
    }

    fn handle_step_forward(&mut self, server: String) -> Result<InspectorOutcome, InspectorError> {
        let srv = self
            .time_travel_servers
            .iter_mut()
            .find(|s| s.server_name == server)
            .ok_or_else(|| InspectorError::UnknownServer(server.clone()))?;

        let next_idx = match srv.active_cursor {
            Some(idx) if idx + 1 < srv.checkpoints.len() => idx + 1,
            _ => {
                return Err(InspectorError::AlreadyAtLatestCheckpoint { server });
            }
        };

        srv.active_cursor = Some(next_idx);
        let cp_id = srv.checkpoints[next_idx].checkpoint_id;
        let epoch = srv.checkpoints[next_idx].epoch;
        if next_idx + 1 == srv.checkpoints.len() {
            srv.rewind_epoch = None;
        } else {
            srv.rewind_epoch = Some(epoch);
        }
        srv.step_forward_count = srv.step_forward_count.saturating_add(1);

        self.push_log(format!(
            "TimeTravel step-forward {} -> cp#{} epoch={}",
            server, cp_id, epoch
        ));

        Ok(InspectorOutcome::SteppedForward {
            server,
            checkpoint_id: cp_id,
            epoch,
        })
    }

    fn handle_graft_filter(
        &mut self,
        channel: String,
        name: String,
        kind: FilterKind,
        rights_mask: u64,
        latency_us: u64,
    ) -> Result<InspectorOutcome, InspectorError> {
        let ch = self
            .filter_channels
            .iter_mut()
            .find(|c| c.channel_name == channel)
            .ok_or_else(|| InspectorError::UnknownChannel(channel.clone()))?;

        if ch.filters.len() >= MAX_FILTERS_PER_CHANNEL {
            return Err(InspectorError::FilterLimitReached {
                channel,
                max_filters: MAX_FILTERS_PER_CHANNEL,
            });
        }

        // Capability non-amplification guard: filter rights must be a subset of channel rights.
        if (rights_mask & !ch.channel_rights_mask) != 0 {
            return Err(InspectorError::CapabilityAmplificationRefused {
                channel,
                allowed_mask: ch.channel_rights_mask,
                requested_mask: rights_mask,
            });
        }

        let projected_us = ch.total_latency_us().saturating_add(latency_us);
        if projected_us > ch.latency_budget_us {
            return Err(InspectorError::FilterLatencyBudgetExceeded {
                channel,
                projected_us,
                budget_us: ch.latency_budget_us,
            });
        }

        let filter_id = ch.next_filter_id;
        ch.next_filter_id = ch.next_filter_id.saturating_add(1);
        ch.filters.push(GraftedFilter {
            filter_id,
            name: name.clone(),
            kind,
            generation: 1,
            rights_mask,
            latency_us,
            packets_processed: 0,
        });

        self.push_log(format!(
            "FilterPipeline graft {}#{} ({} / {}) rights=0x{:x} lat={} us",
            channel,
            filter_id,
            name,
            kind.label(),
            rights_mask,
            latency_us
        ));

        Ok(InspectorOutcome::FilterGrafted { channel, filter_id })
    }

    fn handle_prune_filter(
        &mut self,
        channel: String,
        filter_id: u64,
    ) -> Result<InspectorOutcome, InspectorError> {
        let ch = self
            .filter_channels
            .iter_mut()
            .find(|c| c.channel_name == channel)
            .ok_or_else(|| InspectorError::UnknownChannel(channel.clone()))?;

        let pos = ch
            .filters
            .iter()
            .position(|f| f.filter_id == filter_id)
            .ok_or_else(|| InspectorError::UnknownFilter {
                channel: channel.clone(),
                filter_id,
            })?;

        let removed = ch.filters.remove(pos);
        self.push_log(format!(
            "FilterPipeline prune {}#{} ({})",
            channel, filter_id, removed.name
        ));

        Ok(InspectorOutcome::FilterPruned { channel, filter_id })
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_hotswap_filter(
        &mut self,
        channel: String,
        filter_id: u64,
        new_name: String,
        new_kind: FilterKind,
        new_rights_mask: u64,
        new_latency_us: u64,
    ) -> Result<InspectorOutcome, InspectorError> {
        let ch = self
            .filter_channels
            .iter_mut()
            .find(|c| c.channel_name == channel)
            .ok_or_else(|| InspectorError::UnknownChannel(channel.clone()))?;

        let pos = ch
            .filters
            .iter()
            .position(|f| f.filter_id == filter_id)
            .ok_or_else(|| InspectorError::UnknownFilter {
                channel: channel.clone(),
                filter_id,
            })?;

        // Capability non-amplification guard: new rights must not exceed either
        // the channel ceiling OR the existing filter's granted rights.
        let allowed_mask = ch.channel_rights_mask & ch.filters[pos].rights_mask;
        if (new_rights_mask & !allowed_mask) != 0 {
            return Err(InspectorError::CapabilityAmplificationRefused {
                channel,
                allowed_mask,
                requested_mask: new_rights_mask,
            });
        }

        let current_without = ch
            .total_latency_us()
            .saturating_sub(ch.filters[pos].latency_us);
        let projected_us = current_without.saturating_add(new_latency_us);
        if projected_us > ch.latency_budget_us {
            return Err(InspectorError::FilterLatencyBudgetExceeded {
                channel,
                projected_us,
                budget_us: ch.latency_budget_us,
            });
        }

        let filter = &mut ch.filters[pos];
        filter.name = new_name.clone();
        filter.kind = new_kind;
        filter.rights_mask = new_rights_mask;
        filter.latency_us = new_latency_us;
        filter.generation = filter.generation.saturating_add(1);
        let generation = filter.generation;

        self.push_log(format!(
            "FilterPipeline hotswap {}#{} -> {} ({}) gen={} rights=0x{:x} lat={} us",
            channel,
            filter_id,
            new_name,
            new_kind.label(),
            generation,
            new_rights_mask,
            new_latency_us
        ));

        Ok(InspectorOutcome::FilterHotswapped {
            channel,
            filter_id,
            generation,
        })
    }

    fn handle_start_shadow_ab(
        &mut self,
        service: String,
        primary_driver: String,
        shadow_driver: String,
        min_samples_for_promote: u64,
        max_regression_bps_for_promote: i64,
    ) -> Result<InspectorOutcome, InspectorError> {
        if let Some(existing) = self
            .shadow_sessions
            .iter()
            .find(|s| s.service_name == service)
        {
            if existing.status == ShadowAbStatus::Running {
                return Err(InspectorError::ShadowAlreadyRunning(service));
            }
        }

        let session_id = self.next_shadow_session_id;
        self.next_shadow_session_id = self.next_shadow_session_id.saturating_add(1);

        let new_session = ShadowAbSession {
            session_id,
            service_name: service.clone(),
            primary_driver: primary_driver.clone(),
            shadow_driver: shadow_driver.clone(),
            status: ShadowAbStatus::Running,
            samples_compared: 0,
            mismatch_count: 0,
            primary_p99_us: 0,
            shadow_p99_us: 0,
            min_samples_for_promote,
            max_regression_bps_for_promote,
            promotions_count: 0,
        };

        if let Some(existing) = self
            .shadow_sessions
            .iter_mut()
            .find(|s| s.service_name == service)
        {
            let prev_promotions = existing.promotions_count;
            *existing = new_session;
            existing.promotions_count = prev_promotions;
        } else {
            self.shadow_sessions.push(new_session);
        }

        self.push_log(format!(
            "ShadowAb start {} ({} vs {}) session#{}",
            service, primary_driver, shadow_driver, session_id
        ));

        Ok(InspectorOutcome::ShadowAbStarted {
            service,
            session_id,
        })
    }

    fn handle_record_shadow_telemetry(
        &mut self,
        service: String,
        samples_delta: u64,
        mismatches_delta: u64,
        primary_p99_us: u64,
        shadow_p99_us: u64,
    ) -> Result<InspectorOutcome, InspectorError> {
        let sess = self
            .shadow_sessions
            .iter_mut()
            .find(|s| s.service_name == service)
            .ok_or_else(|| InspectorError::UnknownShadowService(service.clone()))?;

        if sess.status != ShadowAbStatus::Running {
            return Err(InspectorError::ShadowNotRunning(service));
        }

        sess.samples_compared = sess.samples_compared.saturating_add(samples_delta);
        sess.mismatch_count = sess.mismatch_count.saturating_add(mismatches_delta);
        if sess.mismatch_count > sess.samples_compared {
            sess.mismatch_count = sess.samples_compared;
        }
        sess.primary_p99_us = primary_p99_us;
        sess.shadow_p99_us = shadow_p99_us;

        let samples_compared = sess.samples_compared;
        let mismatch_count = sess.mismatch_count;
        let p99_speedup_bps = sess.p99_speedup_bps();

        Ok(InspectorOutcome::ShadowTelemetryRecorded {
            service,
            samples_compared,
            mismatch_count,
            p99_speedup_bps,
        })
    }

    fn handle_promote_via_hotswap(
        &mut self,
        service: String,
    ) -> Result<InspectorOutcome, InspectorError> {
        let sess = self
            .shadow_sessions
            .iter_mut()
            .find(|s| s.service_name == service)
            .ok_or_else(|| InspectorError::UnknownShadowService(service.clone()))?;

        if sess.status != ShadowAbStatus::Running {
            return Err(InspectorError::ShadowNotRunning(service));
        }

        if sess.samples_compared < sess.min_samples_for_promote {
            return Err(InspectorError::ShadowInsufficientSamples {
                service,
                samples: sess.samples_compared,
                required: sess.min_samples_for_promote,
            });
        }

        if sess.mismatch_count > 0 {
            return Err(InspectorError::ShadowParityMismatchRefused {
                service,
                mismatch_count: sess.mismatch_count,
            });
        }

        let speedup_bps = sess.p99_speedup_bps();
        let allowed_floor = -sess.max_regression_bps_for_promote.abs();
        if speedup_bps < allowed_floor {
            return Err(InspectorError::ShadowLatencyRegressionRefused {
                service,
                speedup_bps,
                max_regression_bps: sess.max_regression_bps_for_promote.abs(),
            });
        }

        let new_primary = sess.shadow_driver.clone();
        sess.primary_driver = new_primary.clone();
        sess.status = ShadowAbStatus::Promoted;
        sess.promotions_count = sess.promotions_count.saturating_add(1);

        self.push_log(format!(
            "ShadowAb hotswap promote {} -> {} (p99 {}, zero Reboot)",
            service,
            new_primary,
            format_speedup_bps(speedup_bps)
        ));

        Ok(InspectorOutcome::ShadowPromotedViaHotswap {
            service,
            new_primary_driver: new_primary,
            p99_speedup_bps: speedup_bps,
        })
    }

    fn handle_prune_shadow(&mut self, service: String) -> Result<InspectorOutcome, InspectorError> {
        let sess = self
            .shadow_sessions
            .iter_mut()
            .find(|s| s.service_name == service)
            .ok_or_else(|| InspectorError::UnknownShadowService(service.clone()))?;

        if sess.status != ShadowAbStatus::Running {
            return Err(InspectorError::ShadowNotRunning(service));
        }

        let pruned_driver = sess.shadow_driver.clone();
        sess.status = ShadowAbStatus::Pruned;

        self.push_log(format!("ShadowAb prune {} ({})", service, pruned_driver));

        Ok(InspectorOutcome::ShadowPruned {
            service,
            pruned_driver,
        })
    }

    /// Renders human-readable terminal panel lines for the currently active tab.
    pub fn render_panel_lines(&self) -> Vec<String> {
        self.render_tab_lines(self.active_tab)
    }

    /// Renders panel lines for a specific `InspectorTab`.
    pub fn render_tab_lines(&self, tab: InspectorTab) -> Vec<String> {
        let mut lines = Vec::new();
        lines.push("Spindle Live Server Superpowers Inspector (Zero-Reboot)".to_string());
        lines.push(format!(
            "Tabs: {} | {} | {}",
            format_tab_pill(InspectorTab::TimeTravel, tab),
            format_tab_pill(InspectorTab::FilterPipeline, tab),
            format_tab_pill(InspectorTab::ShadowAb, tab),
        ));
        lines.push(
            "Canonical Actions: graft | prune | hotswap | zero Reboot required".to_string(),
        );

        match tab {
            InspectorTab::TimeTravel => self.render_time_travel_body(&mut lines),
            InspectorTab::FilterPipeline => self.render_filter_pipeline_body(&mut lines),
            InspectorTab::ShadowAb => self.render_shadow_ab_body(&mut lines),
        }

        if let Some(latest) = self.event_log.last() {
            lines.push(format!("Last action: {}", latest));
        }
        lines
    }

    fn render_time_travel_body(&self, lines: &mut Vec<String>) {
        lines.push("--- TimeTravel Checkpoints (< 2 ms Rewind SLA) ---".to_string());
        if self.time_travel_servers.is_empty() {
            lines.push("No servers registered.".to_string());
            return;
        }
        for srv in &self.time_travel_servers {
            let rewind_str = match srv.rewind_epoch {
                Some(ep) => format!("rewind_epoch={}", ep),
                None => "live".to_string(),
            };
            let last_rewind_str = match srv.last_rewind_us {
                Some(us) => format!("{} us", us),
                None => "n/a".to_string(),
            };
            lines.push(format!(
                "Server {}: epoch={} ({}) | checkpoints={} | mem={}/{} B ({}) | last_rewind={} [{}]",
                srv.server_name,
                srv.current_epoch,
                rewind_str,
                srv.checkpoints.len(),
                srv.total_bytes_used,
                srv.memory_cap_bytes,
                format_bps_pct(srv.memory_usage_bps()),
                last_rewind_str,
                srv.sla_badge().label(),
            ));
            for (idx, cp) in srv.checkpoints.iter().enumerate() {
                let marker = if srv.active_cursor == Some(idx) {
                    "*"
                } else {
                    " "
                };
                lines.push(format!(
                    "  {} cp#{} epoch={} {} B digest=0x{:016x} label={}",
                    marker, cp.checkpoint_id, cp.epoch, cp.state_bytes, cp.state_digest, cp.label
                ));
            }
        }
    }

    fn render_filter_pipeline_body(&self, lines: &mut Vec<String>) {
        lines.push("--- FilterPipeline (Graft / Prune / Hotswap) ---".to_string());
        if self.filter_channels.is_empty() {
            lines.push("No channels registered.".to_string());
            return;
        }
        for ch in &self.filter_channels {
            lines.push(format!(
                "Channel {}: rights_cap=0x{:x} | latency={}/{} us | filters={}",
                ch.channel_name,
                ch.channel_rights_mask,
                ch.total_latency_us(),
                ch.latency_budget_us,
                ch.filters.len(),
            ));
            for f in &ch.filters {
                lines.push(format!(
                    "  filter#{} [{}] {} gen={} rights=0x{:x} lat={} us pkts={}",
                    f.filter_id,
                    f.kind.label(),
                    f.name,
                    f.generation,
                    f.rights_mask,
                    f.latency_us,
                    f.packets_processed,
                ));
            }
        }
    }

    fn render_shadow_ab_body(&self, lines: &mut Vec<String>) {
        lines.push("--- ShadowAb Driver Parity (Promote via Hotswap / Prune) ---".to_string());
        if self.shadow_sessions.is_empty() {
            lines.push("No Shadow A/B sessions active.".to_string());
            return;
        }
        for sess in &self.shadow_sessions {
            let speedup_bps = sess.p99_speedup_bps();
            lines.push(format!(
                "Service {} [{}]: primary={} vs shadow={} | samples={} mismatches={} parity={} | p99 primary={} us shadow={} us ({})",
                sess.service_name,
                sess.status.label(),
                sess.primary_driver,
                sess.shadow_driver,
                sess.samples_compared,
                sess.mismatch_count,
                format_bps_pct(sess.parity_bps()),
                sess.primary_p99_us,
                sess.shadow_p99_us,
                format_speedup_bps(speedup_bps),
            ));
        }
    }

    /// Audits rendered panel lines across ALL 3 inspector tabs and the event log
    /// to guarantee zero non-canonical terms (`sudo`, `uid 0`, `hotwire`, `inject`).
    pub fn audit_canonical_terminology(&self) -> Result<(), &'static str> {
        for tab in [
            InspectorTab::TimeTravel,
            InspectorTab::FilterPipeline,
            InspectorTab::ShadowAb,
        ] {
            let lines = self.render_tab_lines(tab);
            audit_lines_canonical_terminology(&lines)?;
        }
        audit_lines_canonical_terminology(&self.event_log)?;
        Ok(())
    }
}

/// Audits a slice of rendered lines for forbidden non-canonical terminology.
pub fn audit_lines_canonical_terminology(lines: &[String]) -> Result<(), &'static str> {
    for line in lines {
        let lower = line.to_ascii_lowercase();
        for term in FORBIDDEN_TERMINOLOGY {
            if lower.contains(term) {
                return Err(term);
            }
        }
    }
    Ok(())
}

fn format_tab_pill(tab: InspectorTab, active: InspectorTab) -> String {
    if tab == active {
        format!("[{}]", tab.label())
    } else {
        tab.label().to_string()
    }
}

/// Pure integer formatter for basis points as percentage (`9950 -> "99.50%"`).
pub fn format_bps_pct(bps: u64) -> String {
    let whole = bps / 100;
    let frac = bps % 100;
    format!("{}.{:02}%", whole, frac)
}

/// Pure integer formatter for signed p99 speedup/regression bps.
pub fn format_speedup_bps(speedup_bps: i64) -> String {
    if speedup_bps > 0 {
        let mag = speedup_bps as u64;
        format!("+{} bps speedup ({})", mag, format_bps_pct(mag))
    } else if speedup_bps < 0 {
        let mag = speedup_bps.unsigned_abs();
        format!("-{} bps regression ({})", mag, format_bps_pct(mag))
    } else {
        "0 bps parity (0.00%)".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_01_tab_navigation_and_selection() {
        let mut state = LiveInspectorState::with_default_topology();
        assert_eq!(state.active_tab(), InspectorTab::TimeTravel);
        assert_eq!(InspectorTab::TimeTravel.next(), InspectorTab::FilterPipeline);
        assert_eq!(InspectorTab::FilterPipeline.next(), InspectorTab::ShadowAb);
        assert_eq!(InspectorTab::ShadowAb.next(), InspectorTab::TimeTravel);
        assert_eq!(InspectorTab::TimeTravel.prev(), InspectorTab::ShadowAb);

        let out = state
            .dispatch(InspectorAction::SelectTab(InspectorTab::FilterPipeline))
            .unwrap();
        assert_eq!(out, InspectorOutcome::TabSelected(InspectorTab::FilterPipeline));
        assert_eq!(state.active_tab(), InspectorTab::FilterPipeline);

        let lines = state.render_panel_lines();
        assert!(lines.iter().any(|l| l.contains("[FilterPipeline]")));
    }

    #[test]
    fn test_02_time_travel_capture_rewind_within_sla_and_step_forward() {
        let mut state = LiveInspectorState::with_default_topology();

        let cp1 = state
            .dispatch(InspectorAction::CaptureCheckpoint {
                server: "sexnet".to_string(),
                state_bytes: 65_536,
                captured_at_us: 10_000,
                label: "pre-route-update".to_string(),
                state_digest: 0xAA01,
            })
            .unwrap();
        assert_eq!(
            cp1,
            InspectorOutcome::CheckpointCaptured {
                server: "sexnet".to_string(),
                checkpoint_id: 1,
                epoch: 1,
            }
        );

        let cp2 = state
            .dispatch(InspectorAction::CaptureCheckpoint {
                server: "sexnet".to_string(),
                state_bytes: 131_072,
                captured_at_us: 20_000,
                label: "post-route-update".to_string(),
                state_digest: 0xBB02,
            })
            .unwrap();
        assert_eq!(
            cp2,
            InspectorOutcome::CheckpointCaptured {
                server: "sexnet".to_string(),
                checkpoint_id: 2,
                epoch: 2,
            }
        );

        let rew = state
            .dispatch(InspectorAction::RewindToCheckpoint {
                server: "sexnet".to_string(),
                checkpoint_id: 1,
                rewind_duration_us: 1_250,
            })
            .unwrap();
        assert_eq!(
            rew,
            InspectorOutcome::Rewound {
                server: "sexnet".to_string(),
                checkpoint_id: 1,
                target_epoch: 1,
                duration_us: 1_250,
                sla_badge: RewindSlaBadge::WithinSla,
            }
        );

        let srv = state.server("sexnet").unwrap();
        assert_eq!(srv.rewind_epoch, Some(1));
        assert_eq!(srv.total_bytes_used, 65_536 + 131_072);
        assert_eq!(srv.sla_badge(), RewindSlaBadge::WithinSla);
        assert!(srv.can_step_forward());

        let lines = state.render_panel_lines();
        assert!(lines.iter().any(|l| l.contains("< 2 ms SLA OK")));
        assert!(lines.iter().any(|l| l.contains("rewind_epoch=1")));

        let step = state
            .dispatch(InspectorAction::StepForward {
                server: "sexnet".to_string(),
            })
            .unwrap();
        assert_eq!(
            step,
            InspectorOutcome::SteppedForward {
                server: "sexnet".to_string(),
                checkpoint_id: 2,
                epoch: 2,
            }
        );
        let srv = state.server("sexnet").unwrap();
        assert_eq!(srv.rewind_epoch, None);
        assert!(!srv.can_step_forward());
    }

    #[test]
    fn test_03_time_travel_sla_breach_badge_and_guards() {
        let mut state = LiveInspectorState::new();
        state.register_server("sexfs", 100_000);

        // Memory cap guard refusal.
        let cap_err = state.dispatch(InspectorAction::CaptureCheckpoint {
            server: "sexfs".to_string(),
            state_bytes: 120_000,
            captured_at_us: 500,
            label: "too-big".to_string(),
            state_digest: 0x01,
        });
        assert_eq!(
            cap_err,
            Err(InspectorError::CheckpointMemoryCapExceeded {
                server: "sexfs".to_string(),
                requested_bytes: 120_000,
                available_bytes: 100_000,
            })
        );

        state
            .dispatch(InspectorAction::CaptureCheckpoint {
                server: "sexfs".to_string(),
                state_bytes: 40_000,
                captured_at_us: 1_000,
                label: "clean-fs".to_string(),
                state_digest: 0x02,
            })
            .unwrap();

        // Already at latest checkpoint cannot step forward.
        assert_eq!(
            state.dispatch(InspectorAction::StepForward {
                server: "sexfs".to_string(),
            }),
            Err(InspectorError::AlreadyAtLatestCheckpoint {
                server: "sexfs".to_string(),
            })
        );

        // Rewind taking >= 2000 us triggers ExceededSla badge.
        let rew = state
            .dispatch(InspectorAction::RewindToCheckpoint {
                server: "sexfs".to_string(),
                checkpoint_id: 1,
                rewind_duration_us: 2_450,
            })
            .unwrap();
        assert_eq!(
            rew,
            InspectorOutcome::Rewound {
                server: "sexfs".to_string(),
                checkpoint_id: 1,
                target_epoch: 1,
                duration_us: 2_450,
                sla_badge: RewindSlaBadge::ExceededSla,
            }
        );
        assert_eq!(
            state.server("sexfs").unwrap().sla_badge(),
            RewindSlaBadge::ExceededSla
        );

        // Unknown checkpoint refused.
        assert_eq!(
            state.dispatch(InspectorAction::RewindToCheckpoint {
                server: "sexfs".to_string(),
                checkpoint_id: 99,
                rewind_duration_us: 500,
            }),
            Err(InspectorError::UnknownCheckpoint {
                server: "sexfs".to_string(),
                checkpoint_id: 99,
            })
        );
    }

    #[test]
    fn test_04_filter_pipeline_graft_all_five_filter_kinds() {
        let mut state = LiveInspectorState::new();
        let all_rights = RIGHT_READ
            | RIGHT_WRITE
            | RIGHT_INSPECT
            | RIGHT_TRANSFORM
            | RIGHT_AUDIT
            | RIGHT_CRYPTO;
        state.register_channel("unified.bus", all_rights, 1_000);

        let kinds = [
            ("pkt-tap", FilterKind::PacketInspector, RIGHT_READ | RIGHT_INSPECT, 80),
            ("eq-vst", FilterKind::AudioEqVst, RIGHT_READ | RIGHT_TRANSFORM, 120),
            ("zstd-fs", FilterKind::FsCompression, RIGHT_READ | RIGHT_WRITE | RIGHT_TRANSFORM, 150),
            ("aead-fs", FilterKind::FsEncryption, RIGHT_READ | RIGHT_WRITE | RIGHT_CRYPTO, 200),
            ("audit-log", FilterKind::AuditTap, RIGHT_AUDIT, 50),
        ];

        for (i, (name, kind, rights, lat)) in kinds.iter().enumerate() {
            let out = state
                .dispatch(InspectorAction::GraftFilter {
                    channel: "unified.bus".to_string(),
                    name: (*name).to_string(),
                    kind: *kind,
                    rights_mask: *rights,
                    latency_us: *lat,
                })
                .unwrap();
            assert_eq!(
                out,
                InspectorOutcome::FilterGrafted {
                    channel: "unified.bus".to_string(),
                    filter_id: (i as u64) + 1,
                }
            );
        }

        let ch = state.channel("unified.bus").unwrap();
        assert_eq!(ch.filters.len(), 5);
        assert_eq!(ch.total_latency_us(), 600);
        assert_eq!(ch.remaining_latency_budget_us(), 400);

        state
            .dispatch(InspectorAction::SelectTab(InspectorTab::FilterPipeline))
            .unwrap();
        let lines = state.render_panel_lines();
        assert!(lines.iter().any(|l| l.contains("PacketInspector")));
        assert!(lines.iter().any(|l| l.contains("AudioEqVst")));
        assert!(lines.iter().any(|l| l.contains("FsCompression")));
        assert!(lines.iter().any(|l| l.contains("FsEncryption")));
        assert!(lines.iter().any(|l| l.contains("AuditTap")));
    }

    #[test]
    fn test_05_filter_pipeline_capability_non_amplification_on_graft() {
        let mut state = LiveInspectorState::with_default_topology();
        // `net.ingress` has RIGHT_READ | RIGHT_INSPECT | RIGHT_AUDIT (NO RIGHT_WRITE / RIGHT_CRYPTO).
        let err = state.dispatch(InspectorAction::GraftFilter {
            channel: "net.ingress".to_string(),
            name: "rogue-writer".to_string(),
            kind: FilterKind::PacketInspector,
            rights_mask: RIGHT_READ | RIGHT_WRITE,
            latency_us: 40,
        });
        assert_eq!(
            err,
            Err(InspectorError::CapabilityAmplificationRefused {
                channel: "net.ingress".to_string(),
                allowed_mask: RIGHT_READ | RIGHT_INSPECT | RIGHT_AUDIT,
                requested_mask: RIGHT_READ | RIGHT_WRITE,
            })
        );
        assert!(state.channel("net.ingress").unwrap().filters.is_empty());
    }

    #[test]
    fn test_06_filter_pipeline_hotswap_and_prune_with_non_amplification() {
        let mut state = LiveInspectorState::with_default_topology();
        state
            .dispatch(InspectorAction::GraftFilter {
                channel: "fs.block".to_string(),
                name: "lz4-v1".to_string(),
                kind: FilterKind::FsCompression,
                rights_mask: RIGHT_READ | RIGHT_TRANSFORM,
                latency_us: 180,
            })
            .unwrap();

        // Attempting to amplify filter's rights to include RIGHT_CRYPTO on hotswap must be refused
        // even though `fs.block` channel itself permits RIGHT_CRYPTO.
        let amp_err = state.dispatch(InspectorAction::HotswapFilter {
            channel: "fs.block".to_string(),
            filter_id: 1,
            new_name: "lz4-escalated".to_string(),
            new_kind: FilterKind::FsEncryption,
            new_rights_mask: RIGHT_READ | RIGHT_TRANSFORM | RIGHT_CRYPTO,
            new_latency_us: 150,
        });
        assert_eq!(
            amp_err,
            Err(InspectorError::CapabilityAmplificationRefused {
                channel: "fs.block".to_string(),
                allowed_mask: RIGHT_READ | RIGHT_TRANSFORM,
                requested_mask: RIGHT_READ | RIGHT_TRANSFORM | RIGHT_CRYPTO,
            })
        );

        // Valid hotswap preserving or attenuating rights succeeds and increments generation.
        let swap = state
            .dispatch(InspectorAction::HotswapFilter {
                channel: "fs.block".to_string(),
                filter_id: 1,
                new_name: "lz4-v2-fast".to_string(),
                new_kind: FilterKind::FsCompression,
                new_rights_mask: RIGHT_READ | RIGHT_TRANSFORM,
                new_latency_us: 110,
            })
            .unwrap();
        assert_eq!(
            swap,
            InspectorOutcome::FilterHotswapped {
                channel: "fs.block".to_string(),
                filter_id: 1,
                generation: 2,
            }
        );
        assert_eq!(state.channel("fs.block").unwrap().total_latency_us(), 110);

        // Prune removes the filter cleanly.
        let pruned = state
            .dispatch(InspectorAction::PruneFilter {
                channel: "fs.block".to_string(),
                filter_id: 1,
            })
            .unwrap();
        assert_eq!(
            pruned,
            InspectorOutcome::FilterPruned {
                channel: "fs.block".to_string(),
                filter_id: 1,
            }
        );
        assert!(state.channel("fs.block").unwrap().filters.is_empty());
    }

    #[test]
    fn test_07_filter_pipeline_latency_budget_guard() {
        let mut state = LiveInspectorState::new();
        state.register_channel("audio.lowlat", RIGHT_READ | RIGHT_TRANSFORM, 200);

        state
            .dispatch(InspectorAction::GraftFilter {
                channel: "audio.lowlat".to_string(),
                name: "eq-stage-1".to_string(),
                kind: FilterKind::AudioEqVst,
                rights_mask: RIGHT_READ | RIGHT_TRANSFORM,
                latency_us: 140,
            })
            .unwrap();

        let err = state.dispatch(InspectorAction::GraftFilter {
            channel: "audio.lowlat".to_string(),
            name: "eq-stage-2".to_string(),
            kind: FilterKind::AudioEqVst,
            rights_mask: RIGHT_READ | RIGHT_TRANSFORM,
            latency_us: 90,
        });
        assert_eq!(
            err,
            Err(InspectorError::FilterLatencyBudgetExceeded {
                channel: "audio.lowlat".to_string(),
                projected_us: 230,
                budget_us: 200,
            })
        );
    }

    #[test]
    fn test_08_shadow_ab_parity_speedup_and_promote_via_hotswap() {
        let mut state = LiveInspectorState::with_default_topology();
        state
            .dispatch(InspectorAction::StartShadowAb {
                service: "sexnet".to_string(),
                primary_driver: "nic-v1".to_string(),
                shadow_driver: "nic-v2-poll".to_string(),
                min_samples_for_promote: 1_000,
                max_regression_bps_for_promote: 200,
            })
            .unwrap();

        let tel = state
            .dispatch(InspectorAction::RecordShadowTelemetry {
                service: "sexnet".to_string(),
                samples_delta: 2_000,
                mismatches_delta: 0,
                primary_p99_us: 800,
                shadow_p99_us: 600,
            })
            .unwrap();
        assert_eq!(
            tel,
            InspectorOutcome::ShadowTelemetryRecorded {
                service: "sexnet".to_string(),
                samples_compared: 2_000,
                mismatch_count: 0,
                p99_speedup_bps: 2_500, // 25.00% speedup
            }
        );

        let sess = state.shadow_session("sexnet").unwrap();
        assert_eq!(sess.parity_bps(), 10_000);
        assert_eq!(sess.p99_speedup_bps(), 2_500);

        let promoted = state
            .dispatch(InspectorAction::PromoteViaHotswap {
                service: "sexnet".to_string(),
            })
            .unwrap();
        assert_eq!(
            promoted,
            InspectorOutcome::ShadowPromotedViaHotswap {
                service: "sexnet".to_string(),
                new_primary_driver: "nic-v2-poll".to_string(),
                p99_speedup_bps: 2_500,
            }
        );

        let sess = state.shadow_session("sexnet").unwrap();
        assert_eq!(sess.status, ShadowAbStatus::Promoted);
        assert_eq!(sess.primary_driver, "nic-v2-poll");
        assert_eq!(sess.promotions_count, 1);

        state
            .dispatch(InspectorAction::SelectTab(InspectorTab::ShadowAb))
            .unwrap();
        let lines = state.render_panel_lines();
        assert!(lines.iter().any(|l| l.contains("+2500 bps speedup")));
        assert!(lines.iter().any(|l| l.contains("100.00%")));
    }

    #[test]
    fn test_09_shadow_ab_refuses_promote_on_mismatch_and_prunes_cleanly() {
        let mut state = LiveInspectorState::with_default_topology();
        state
            .dispatch(InspectorAction::StartShadowAb {
                service: "sexfs".to_string(),
                primary_driver: "nvme-v1".to_string(),
                shadow_driver: "nvme-v2-exp".to_string(),
                min_samples_for_promote: 500,
                max_regression_bps_for_promote: 300,
            })
            .unwrap();

        state
            .dispatch(InspectorAction::RecordShadowTelemetry {
                service: "sexfs".to_string(),
                samples_delta: 1_000,
                mismatches_delta: 3,
                primary_p99_us: 400,
                shadow_p99_us: 350,
            })
            .unwrap();

        let sess = state.shadow_session("sexfs").unwrap();
        assert_eq!(sess.parity_bps(), 9_970); // 99.70%

        let refuse = state.dispatch(InspectorAction::PromoteViaHotswap {
            service: "sexfs".to_string(),
        });
        assert_eq!(
            refuse,
            Err(InspectorError::ShadowParityMismatchRefused {
                service: "sexfs".to_string(),
                mismatch_count: 3,
            })
        );

        let pruned = state
            .dispatch(InspectorAction::PruneShadow {
                service: "sexfs".to_string(),
            })
            .unwrap();
        assert_eq!(
            pruned,
            InspectorOutcome::ShadowPruned {
                service: "sexfs".to_string(),
                pruned_driver: "nvme-v2-exp".to_string(),
            }
        );
        assert_eq!(
            state.shadow_session("sexfs").unwrap().status,
            ShadowAbStatus::Pruned
        );
    }

    #[test]
    fn test_10_shadow_ab_refuses_promote_on_regression_and_insufficient_samples() {
        let mut state = LiveInspectorState::with_default_topology();
        state
            .dispatch(InspectorAction::StartShadowAb {
                service: "sexaudio".to_string(),
                primary_driver: "hda-v1".to_string(),
                shadow_driver: "hda-v2-slow".to_string(),
                min_samples_for_promote: 1_000,
                max_regression_bps_for_promote: 500, // max 5.00% regression
            })
            .unwrap();

        // Insufficient samples guard.
        state
            .dispatch(InspectorAction::RecordShadowTelemetry {
                service: "sexaudio".to_string(),
                samples_delta: 200,
                mismatches_delta: 0,
                primary_p99_us: 1_000,
                shadow_p99_us: 1_000,
            })
            .unwrap();
        assert_eq!(
            state.dispatch(InspectorAction::PromoteViaHotswap {
                service: "sexaudio".to_string(),
            }),
            Err(InspectorError::ShadowInsufficientSamples {
                service: "sexaudio".to_string(),
                samples: 200,
                required: 1_000,
            })
        );

        // Reach sample count but with 20.00% p99 regression (-2000 bps).
        state
            .dispatch(InspectorAction::RecordShadowTelemetry {
                service: "sexaudio".to_string(),
                samples_delta: 800,
                mismatches_delta: 0,
                primary_p99_us: 1_000,
                shadow_p99_us: 1_200,
            })
            .unwrap();
        assert_eq!(
            state.dispatch(InspectorAction::PromoteViaHotswap {
                service: "sexaudio".to_string(),
            }),
            Err(InspectorError::ShadowLatencyRegressionRefused {
                service: "sexaudio".to_string(),
                speedup_bps: -2_000,
                max_regression_bps: 500,
            })
        );
    }

    #[test]
    fn test_11_shadow_ab_duplicate_start_and_unknown_service_guards() {
        let mut state = LiveInspectorState::new();
        assert_eq!(
            state.dispatch(InspectorAction::PruneShadow {
                service: "missing".to_string(),
            }),
            Err(InspectorError::UnknownShadowService("missing".to_string()))
        );

        state
            .dispatch(InspectorAction::StartShadowAb {
                service: "sexnet".to_string(),
                primary_driver: "v1".to_string(),
                shadow_driver: "v2".to_string(),
                min_samples_for_promote: 10,
                max_regression_bps_for_promote: 100,
            })
            .unwrap();

        assert_eq!(
            state.dispatch(InspectorAction::StartShadowAb {
                service: "sexnet".to_string(),
                primary_driver: "v1".to_string(),
                shadow_driver: "v3".to_string(),
                min_samples_for_promote: 10,
                max_regression_bps_for_promote: 100,
            }),
            Err(InspectorError::ShadowAlreadyRunning("sexnet".to_string()))
        );
    }

    #[test]
    fn test_12_canonical_terminology_audit_passes_clean_and_rejects_forbidden() {
        let mut state = LiveInspectorState::with_default_topology();
        state
            .dispatch(InspectorAction::CaptureCheckpoint {
                server: "sexnet".to_string(),
                state_bytes: 4_096,
                captured_at_us: 1_000,
                label: "baseline".to_string(),
                state_digest: 0xDEAD_BEEF,
            })
            .unwrap();
        state
            .dispatch(InspectorAction::GraftFilter {
                channel: "net.ingress".to_string(),
                name: "pcap-audit".to_string(),
                kind: FilterKind::AuditTap,
                rights_mask: RIGHT_AUDIT,
                latency_us: 25,
            })
            .unwrap();
        state
            .dispatch(InspectorAction::StartShadowAb {
                service: "sexnet".to_string(),
                primary_driver: "drv-a".to_string(),
                shadow_driver: "drv-b".to_string(),
                min_samples_for_promote: 10,
                max_regression_bps_for_promote: 100,
            })
            .unwrap();

        assert_eq!(state.audit_canonical_terminology(), Ok(()));

        // Direct line audit rejects all 4 forbidden terms (case-insensitively).
        assert_eq!(
            audit_lines_canonical_terminology(&["run SUDO now".to_string()]),
            Err("sudo")
        );
        assert_eq!(
            audit_lines_canonical_terminology(&["elevate to UID 0".to_string()]),
            Err("uid 0")
        );
        assert_eq!(
            audit_lines_canonical_terminology(&["hotwire the bus".to_string()]),
            Err("hotwire")
        );
        assert_eq!(
            audit_lines_canonical_terminology(&["inject packet filter".to_string()]),
            Err("inject")
        );

        // State-level audit catches forbidden terminology injected into any tab's data.
        state
            .dispatch(InspectorAction::CaptureCheckpoint {
                server: "sexnet".to_string(),
                state_bytes: 1_024,
                captured_at_us: 2_000,
                label: "bad-hotwire-attempt".to_string(),
                state_digest: 0x1234,
            })
            .unwrap();
        assert_eq!(state.audit_canonical_terminology(), Err("hotwire"));
    }

    #[test]
    fn test_13_unknown_server_and_channel_and_filter_guards() {
        let mut state = LiveInspectorState::new();
        assert_eq!(
            state.dispatch(InspectorAction::CaptureCheckpoint {
                server: "ghost".to_string(),
                state_bytes: 64,
                captured_at_us: 1,
                label: "x".to_string(),
                state_digest: 0,
            }),
            Err(InspectorError::UnknownServer("ghost".to_string()))
        );
        assert_eq!(
            state.dispatch(InspectorAction::GraftFilter {
                channel: "no.chan".to_string(),
                name: "f".to_string(),
                kind: FilterKind::AuditTap,
                rights_mask: RIGHT_AUDIT,
                latency_us: 10,
            }),
            Err(InspectorError::UnknownChannel("no.chan".to_string()))
        );

        state.register_channel("c1", RIGHT_AUDIT, 100);
        assert_eq!(
            state.dispatch(InspectorAction::PruneFilter {
                channel: "c1".to_string(),
                filter_id: 42,
            }),
            Err(InspectorError::UnknownFilter {
                channel: "c1".to_string(),
                filter_id: 42,
            })
        );
    }

    #[test]
    fn test_14_integer_formatters_and_zero_division_safety() {
        assert_eq!(format_bps_pct(0), "0.00%");
        assert_eq!(format_bps_pct(9_975), "99.75%");
        assert_eq!(format_bps_pct(10_000), "100.00%");
        assert_eq!(format_speedup_bps(0), "0 bps parity (0.00%)");
        assert_eq!(format_speedup_bps(1_250), "+1250 bps speedup (12.50%)");
        assert_eq!(format_speedup_bps(-375), "-375 bps regression (3.75%)");

        let zero_sess = ShadowAbSession {
            session_id: 1,
            service_name: "s".to_string(),
            primary_driver: "a".to_string(),
            shadow_driver: "b".to_string(),
            status: ShadowAbStatus::Idle,
            samples_compared: 0,
            mismatch_count: 0,
            primary_p99_us: 0,
            shadow_p99_us: 0,
            min_samples_for_promote: 1,
            max_regression_bps_for_promote: 0,
            promotions_count: 0,
        };
        assert_eq!(zero_sess.parity_bps(), 0);
        assert_eq!(zero_sess.p99_speedup_bps(), 0);
    }
}
