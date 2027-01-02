// SPDX-License-Identifier: GPL-3.0-only
//! Engine Workspace Controller, Kahn DAG Boot Planner, Lifecycle State Machine,
//! `doctor()` / `fix()` Self-Healing Diagnostics, and `SXSX` v1 Hotswap +
//! `SEXFS2` CoW Snapshot Rollback Coordinator.

extern crate alloc;

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::backend::{BackendSummary, OpsBackend, SimulatedBackend};
use crate::fleet::FleetManager;
use crate::manifest::{
    is_base_os_service, DenimPolicy, KillSwitchMode, RestartPolicy, ServerManifest,
};
use crate::network_admin::NetworkAdminState;
use crate::telemetry::TelemetryStore;

/// Maximum cap for exponential restart backoff (60 seconds).
pub const MAX_BACKOFF_MS: u64 = 60_000;

/// Maximum events retained in the live SSE ring buffer.
pub const MAX_EVENT_LOG: usize = 256;

/// `SXSX` v1 hotswap capsule wire magic.
pub const SXSX_MAGIC: [u8; 4] = *b"SXSX";

/// `SXSX` v1 hotswap capsule version.
pub const SXSX_VERSION_V1: u16 = 1;

/// Engine runtime lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineState {
    Stopped,
    Starting,
    Healthy,
    Degraded,
    Backoff,
    Quarantined,
    Hotswapping,
}

impl EngineState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stopped => "Stopped",
            Self::Starting => "Starting",
            Self::Healthy => "Healthy",
            Self::Degraded => "Degraded",
            Self::Backoff => "Backoff",
            Self::Quarantined => "Quarantined",
            Self::Hotswapping => "Hotswapping",
        }
    }

    pub fn is_running(self) -> bool {
        matches!(
            self,
            Self::Starting | Self::Healthy | Self::Degraded | Self::Hotswapping
        )
    }
}

/// One parallel boot wave produced by Kahn's topological sort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootWave {
    pub wave_index: usize,
    pub engines: Vec<String>,
}

/// Supervisor operation error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SupervisorError {
    EngineNotFound(String),
    SnapshotNotFound(String),
    DependencyCycle(Vec<String>),
    MissingDependency { engine: String, dependency: String },
    InvalidState { engine: String, state: EngineState, expected: &'static str },
}

impl fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EngineNotFound(e) => write!(f, "engine '{}' not found", e),
            Self::SnapshotNotFound(id) => write!(f, "snapshot '{}' not found", id),
            Self::DependencyCycle(nodes) => {
                write!(f, "dependency cycle detected involving: {}", nodes.join(", "))
            }
            Self::MissingDependency { engine, dependency } => {
                write!(f, "engine '{}' depends on unknown '{}'", engine, dependency)
            }
            Self::InvalidState {
                engine,
                state,
                expected,
            } => write!(
                f,
                "engine '{}' is in state '{}' (expected {})",
                engine,
                state.as_str(),
                expected
            ),
        }
    }
}

/// Per-engine runtime state managed by the supervisor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineRuntime {
    pub name: String,
    pub state: EngineState,
    pub pd_id: u32,
    pub generation: u32,
    pub restart_count: u32,
    pub current_backoff_ms: u64,
    pub next_retry_ms: u64,
    pub started_at_ms: u64,
    pub uptime_secs: u64,
    pub last_health_ok_ms: u64,
    pub consecutive_failures: u32,
    pub last_error: Option<String>,
    pub active_capsule: Option<SxsxCapsuleSummary>,
    pub timer_runs: u64,
}

/// `SXSX` v1 hotswap capsule metadata tracked during live upgrade.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SxsxCapsuleSummary {
    pub magic: [u8; 4],
    pub version: u16,
    pub capsule_id: String,
    pub engine: String,
    pub from_generation: u32,
    pub to_generation: u32,
    pub capability_hash: u64,
    pub pre_snapshot_id: String,
    pub phase: HotswapPhase,
}

/// Deterministic phase of a `SXSX` v1 live hotswap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotswapPhase {
    Quiescing,
    Draining,
    Hydrating,
    Committed,
    RolledBack,
}

impl HotswapPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Quiescing => "Quiescing",
            Self::Draining => "Draining",
            Self::Hydrating => "Hydrating",
            Self::Committed => "Committed",
            Self::RolledBack => "RolledBack",
        }
    }
}

/// `SEXFS2` zero-cost CoW B+tree root snapshot record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotRecord {
    pub id: String,
    pub created_at_ms: u64,
    pub reason: String,
    pub root_txg: u64,
    pub manifest_hash: u64,
    pub engine_generations: BTreeMap<String, u32>,
    pub engine_enabled: BTreeMap<String, bool>,
    pub cow_bytes_saved: u64,
}

/// Outcome of rolling back to a `SEXFS2` CoW snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollbackResult {
    pub snapshot_id: String,
    pub restored_txg: u64,
    pub engines_restored: usize,
}

/// Diagnostic finding severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FindingSeverity {
    Info,
    Warn,
    Critical,
}

impl FindingSeverity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Critical => "critical",
        }
    }
}

/// Single diagnostic issue emitted by `doctor()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticFinding {
    pub severity: FindingSeverity,
    pub engine: Option<String>,
    pub code: String,
    pub message: String,
    pub auto_fixable: bool,
}

/// Result of `doctor()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorReport {
    pub healthy: bool,
    pub findings: Vec<DiagnosticFinding>,
}

/// Result of `fix()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixReport {
    pub actions_taken: Vec<String>,
    pub remaining_issues: usize,
}

/// Live workspace event emitted into the SSE ring buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpsEvent {
    pub id: u64,
    pub timestamp_ms: u64,
    pub kind: String,
    pub engine: Option<String>,
    pub message: String,
}

/// Complete SexOS Server Dashboard Workspace state (manifest + supervisor + telemetry + snapshots + events + fleet + network).
#[derive(Debug, Clone)]
pub struct OpsWorkspace {
    pub manifest: ServerManifest,
    pub runtimes: BTreeMap<String, EngineRuntime>,
    pub telemetry: TelemetryStore,
    pub snapshots: Vec<SnapshotRecord>,
    pub events: VecDeque<OpsEvent>,
    pub fleet: FleetManager,
    pub network: NetworkAdminState,
    pub backend: BackendSummary,
    next_event_id: u64,
    next_txg: u64,
    next_pd_id: u32,
}

impl OpsWorkspace {
    /// Create a workspace from a parsed `ServerManifest`, initializing runtime
    /// records, telemetry, fleet manager, network admin model, and backend summary.
    pub fn new(manifest: ServerManifest) -> Self {
        let telemetry = TelemetryStore::from_manifest(&manifest);
        let fleet = FleetManager::for_host(&manifest.server.hostname, 0);
        let network = NetworkAdminState::default_fleet(0);
        let backend = SimulatedBackend::new().summary();
        let mut runtimes = BTreeMap::new();
        let mut next_pd_id = 100u32;

        for eng in &manifest.engines {
            let pd_id = next_pd_id;
            next_pd_id = next_pd_id.saturating_add(1);
            runtimes.insert(
                eng.name.clone(),
                EngineRuntime {
                    name: eng.name.clone(),
                    state: EngineState::Stopped,
                    pd_id,
                    generation: 1,
                    restart_count: 0,
                    current_backoff_ms: eng.backoff_ms as u64,
                    next_retry_ms: 0,
                    started_at_ms: 0,
                    uptime_secs: 0,
                    last_health_ok_ms: 0,
                    consecutive_failures: 0,
                    last_error: None,
                    active_capsule: None,
                    timer_runs: 0,
                },
            );
        }

        let mut ws = Self {
            manifest,
            runtimes,
            telemetry,
            snapshots: Vec::new(),
            events: VecDeque::with_capacity(MAX_EVENT_LOG),
            fleet,
            network,
            backend,
            next_event_id: 1,
            next_txg: 1000,
            next_pd_id,
        };
        ws.push_event(
            0,
            "workspace.init",
            None,
            format!(
                "Initialized SexOS Server Workspace for host '{}'",
                ws.manifest.server.hostname
            ),
        );
        ws
    }

    /// Create and boot a workspace using the `zima` NAS preset.
    pub fn preset_zima(now_ms: u64) -> Self {
        let mut ws = Self::new(ServerManifest::preset_zima());
        let _ = ws.boot_all(now_ms);
        ws.create_snapshot("initial-zima-boot", now_ms);
        ws
    }

    /// Create and boot a workspace using the `narwal` VPS preset.
    pub fn preset_narwal(now_ms: u64) -> Self {
        let mut ws = Self::new(ServerManifest::preset_narwal());
        let _ = ws.boot_all(now_ms);
        ws.create_snapshot("initial-narwal-boot", now_ms);
        ws
    }

    /// Replace the active workspace with a named preset (`"zima"` or `"narwal"`).
    pub fn load_preset(&mut self, preset: &str, now_ms: u64) -> Result<(), SupervisorError> {
        let trimmed = preset.trim();
        let manifest = if trimmed.eq_ignore_ascii_case("zima") {
            ServerManifest::preset_zima()
        } else if trimmed.eq_ignore_ascii_case("narwal") {
            ServerManifest::preset_narwal()
        } else {
            return Err(SupervisorError::EngineNotFound(format!(
                "unknown preset '{}' (expected 'zima' or 'narwal')",
                trimmed
            )));
        };
        let mut fresh = Self::new(manifest);
        fresh.boot_all(now_ms)?;
        fresh.create_snapshot(&format!("preset-{}-boot", preset), now_ms);
        *self = fresh;
        Ok(())
    }

    /// Compute parallel boot waves over all enabled engines using a dense flat-CSR
    /// Kahn topological sort (`O(V log V + E)`). Detects cycles and missing dependencies.
    pub fn boot_plan(&self) -> Result<Vec<BootWave>, SupervisorError> {
        let total_engines = self.manifest.engines.len();
        if total_engines == 0 {
            return Ok(Vec::new());
        }

        // Stack bitmask fast path for <= 64 engines (zero intermediate graph heap allocations).
        if total_engines <= 64 {
            let mut all_declared = [""; 64];
            let mut enabled = [("", 0usize); 64];
            let mut enabled_len = 0usize;
            for (idx, eng) in self.manifest.engines.iter().enumerate() {
                all_declared[idx] = eng.name.as_str();
                if eng.enabled {
                    enabled[enabled_len] = (eng.name.as_str(), idx);
                    enabled_len += 1;
                }
            }
            let decl_slice = &mut all_declared[..total_engines];
            decl_slice.sort_unstable();
            let mut decl_uniq = 0usize;
            for i in 0..total_engines {
                if decl_uniq == 0 || decl_slice[i] != decl_slice[decl_uniq - 1] {
                    decl_slice[decl_uniq] = decl_slice[i];
                    decl_uniq += 1;
                }
            }
            let decl_slice = &decl_slice[..decl_uniq];

            let en_slice = &mut enabled[..enabled_len];
            en_slice.sort_unstable_by_key(|&(name, _)| name);
            let mut v = 0usize;
            for i in 0..enabled_len {
                if v == 0 || en_slice[i].0 != en_slice[v - 1].0 {
                    en_slice[v] = en_slice[i];
                    v += 1;
                }
            }
            if v == 0 {
                return Ok(Vec::new());
            }
            let en_slice = &en_slice[..v];

            let mut adj = [0u64; 64];
            let mut indeg = [0u32; 64];
            for (u, &(eng_name, orig_idx)) in en_slice.iter().enumerate() {
                let mut seen_mask = 0u64;
                for dep in &self.manifest.engines[orig_idx].depends_on {
                    let dep_s = dep.as_str();
                    if is_base_os_service(dep_s) {
                        continue;
                    }
                    match en_slice.binary_search_by_key(&dep_s, |&(n, _)| n) {
                        Ok(dep_u) => {
                            let bit = 1u64 << dep_u;
                            if (seen_mask & bit) == 0 {
                                seen_mask |= bit;
                                adj[dep_u] |= 1u64 << u;
                                indeg[u] += 1;
                            }
                        }
                        Err(_) => {
                            if decl_slice.binary_search(&dep_s).is_err() {
                                return Err(SupervisorError::MissingDependency {
                                    engine: eng_name.to_string(),
                                    dependency: dep.clone(),
                                });
                            }
                        }
                    }
                }
            }

            let mut ready = 0u64;
            for u in 0..v {
                if indeg[u] == 0 {
                    ready |= 1u64 << u;
                }
            }
            let mut waves = Vec::with_capacity(4);
            let mut processed = 0usize;
            while processed < v {
                if ready == 0 {
                    let mut cycle_nodes = Vec::new();
                    for u in 0..v {
                        if indeg[u] > 0 {
                            cycle_nodes.push(en_slice[u].0.to_string());
                        }
                    }
                    return Err(SupervisorError::DependencyCycle(cycle_nodes));
                }
                let mut wave_names = Vec::with_capacity(ready.count_ones() as usize);
                let mut next_ready = 0u64;
                let mut cur = ready;
                while cur != 0 {
                    let u = cur.trailing_zeros() as usize;
                    cur &= cur - 1;
                    processed += 1;
                    wave_names.push(String::from(en_slice[u].0));
                    let mut children = adj[u];
                    while children != 0 {
                        let c = children.trailing_zeros() as usize;
                        children &= children - 1;
                        indeg[c] -= 1;
                        if indeg[c] == 0 {
                            next_ready |= 1u64 << c;
                        }
                    }
                }
                waves.push(BootWave {
                    wave_index: waves.len(),
                    engines: wave_names,
                });
                ready = next_ready;
            }
            return Ok(waves);
        }

        let mut all_declared: Vec<&str> = Vec::with_capacity(total_engines);
        let mut enabled: Vec<(&str, usize)> = Vec::with_capacity(total_engines);
        for (idx, eng) in self.manifest.engines.iter().enumerate() {
            all_declared.push(eng.name.as_str());
            if eng.enabled {
                enabled.push((eng.name.as_str(), idx));
            }
        }
        all_declared.sort_unstable();
        all_declared.dedup();

        // Sort enabled engines lexicographically so dense ID `u` preserves sorted wave order.
        enabled.sort_unstable_by_key(|&(name, _)| name);
        enabled.dedup_by_key(|&mut (name, _)| name);

        let v = enabled.len();
        if v == 0 {
            return Ok(Vec::new());
        }

        let mut indegree = vec![0u32; v];
        let mut out_deg = vec![0u32; v];
        let mut seen_stamp = vec![0u32; v];
        let mut edge_pairs: Vec<(u32, u32)> = Vec::with_capacity(v * 2);

        for (u, &(eng_name, orig_idx)) in enabled.iter().enumerate() {
            let stamp = (u + 1) as u32;
            for dep in &self.manifest.engines[orig_idx].depends_on {
                let dep_s = dep.as_str();
                if is_base_os_service(dep_s) {
                    continue;
                }
                match enabled.binary_search_by_key(&dep_s, |&(n, _)| n) {
                    Ok(dep_u) => {
                        if seen_stamp[dep_u] != stamp {
                            seen_stamp[dep_u] = stamp;
                            indegree[u] += 1;
                            out_deg[dep_u] += 1;
                            edge_pairs.push((dep_u as u32, u as u32));
                        }
                    }
                    Err(_) => {
                        if all_declared.binary_search(&dep_s).is_err() {
                            return Err(SupervisorError::MissingDependency {
                                engine: eng_name.to_string(),
                                dependency: dep.clone(),
                            });
                        }
                    }
                }
            }
        }

        // Build flat CSR adjacency list in O(V + E).
        let mut offsets = vec![0usize; v + 1];
        for i in 0..v {
            offsets[i + 1] = offsets[i] + out_deg[i] as usize;
        }
        let mut cursor = offsets[..v].to_vec();
        let mut edges = vec![0u32; edge_pairs.len()];
        for (src, dst) in edge_pairs {
            let pos = cursor[src as usize];
            edges[pos] = dst;
            cursor[src as usize] = pos + 1;
        }

        let mut current_wave: Vec<u32> = Vec::with_capacity(v);
        for (u, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                current_wave.push(u as u32);
            }
        }
        let mut next_wave: Vec<u32> = Vec::with_capacity(v);
        let mut waves: Vec<BootWave> = Vec::new();
        let mut processed = 0usize;

        while processed < v {
            if current_wave.is_empty() {
                let mut cycle_nodes = Vec::new();
                for (u, &deg) in indegree.iter().enumerate() {
                    if deg > 0 {
                        cycle_nodes.push(enabled[u].0.to_string());
                    }
                }
                return Err(SupervisorError::DependencyCycle(cycle_nodes));
            }

            next_wave.clear();
            let mut wave_names = Vec::with_capacity(current_wave.len());
            for &u in &current_wave {
                processed += 1;
                wave_names.push(String::from(enabled[u as usize].0));
                let start = offsets[u as usize];
                let end = offsets[u as usize + 1];
                for &child in &edges[start..end] {
                    let deg = &mut indegree[child as usize];
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        next_wave.push(child);
                    }
                }
            }

            waves.push(BootWave {
                wave_index: waves.len(),
                engines: wave_names,
            });
            next_wave.sort_unstable();
            core::mem::swap(&mut current_wave, &mut next_wave);
        }

        Ok(waves)
    }

    /// Zero-string-alloc DAG validity check (exact parity with `boot_plan().is_err()`).
    /// Completely zero-allocation stack bitmask Kahn for `<= 64` engines.
    pub(crate) fn boot_plan_has_error(&self) -> bool {
        let total_engines = self.manifest.engines.len();
        if total_engines == 0 {
            return false;
        }
        if total_engines <= 64 {
            let mut all_declared = [""; 64];
            let mut enabled = [("", 0usize); 64];
            let mut enabled_len = 0usize;
            for (idx, eng) in self.manifest.engines.iter().enumerate() {
                all_declared[idx] = eng.name.as_str();
                if eng.enabled {
                    enabled[enabled_len] = (eng.name.as_str(), idx);
                    enabled_len += 1;
                }
            }
            let decl_slice = &mut all_declared[..total_engines];
            decl_slice.sort_unstable();
            let mut decl_uniq = 0usize;
            for i in 0..total_engines {
                if decl_uniq == 0 || decl_slice[i] != decl_slice[decl_uniq - 1] {
                    decl_slice[decl_uniq] = decl_slice[i];
                    decl_uniq += 1;
                }
            }
            let decl_slice = &decl_slice[..decl_uniq];

            let en_slice = &mut enabled[..enabled_len];
            en_slice.sort_unstable_by_key(|&(name, _)| name);
            let mut v = 0usize;
            for i in 0..enabled_len {
                if v == 0 || en_slice[i].0 != en_slice[v - 1].0 {
                    en_slice[v] = en_slice[i];
                    v += 1;
                }
            }
            if v == 0 {
                return false;
            }
            let en_slice = &en_slice[..v];

            let mut adj = [0u64; 64];
            let mut indeg = [0u32; 64];
            for (u, &(_, orig_idx)) in en_slice.iter().enumerate() {
                let mut seen_mask = 0u64;
                for dep in &self.manifest.engines[orig_idx].depends_on {
                    let dep_s = dep.as_str();
                    if is_base_os_service(dep_s) {
                        continue;
                    }
                    match en_slice.binary_search_by_key(&dep_s, |&(n, _)| n) {
                        Ok(dep_u) => {
                            let bit = 1u64 << dep_u;
                            if (seen_mask & bit) == 0 {
                                seen_mask |= bit;
                                adj[dep_u] |= 1u64 << u;
                                indeg[u] += 1;
                            }
                        }
                        Err(_) => {
                            if decl_slice.binary_search(&dep_s).is_err() {
                                return true;
                            }
                        }
                    }
                }
            }

            let mut ready = 0u64;
            for u in 0..v {
                if indeg[u] == 0 {
                    ready |= 1u64 << u;
                }
            }
            let mut processed = 0usize;
            while ready != 0 {
                let u = ready.trailing_zeros() as usize;
                ready &= ready - 1;
                processed += 1;
                let mut children = adj[u];
                while children != 0 {
                    let c = children.trailing_zeros() as usize;
                    children &= children - 1;
                    indeg[c] -= 1;
                    if indeg[c] == 0 {
                        ready |= 1u64 << c;
                    }
                }
            }
            return processed < v;
        }
        let mut all_declared: Vec<&str> = Vec::with_capacity(total_engines);
        let mut enabled: Vec<(&str, usize)> = Vec::with_capacity(total_engines);
        for (idx, eng) in self.manifest.engines.iter().enumerate() {
            all_declared.push(eng.name.as_str());
            if eng.enabled {
                enabled.push((eng.name.as_str(), idx));
            }
        }
        all_declared.sort_unstable();
        all_declared.dedup();
        enabled.sort_unstable_by_key(|&(name, _)| name);
        enabled.dedup_by_key(|&mut (name, _)| name);

        let v = enabled.len();
        if v == 0 {
            return false;
        }

        let mut indegree = vec![0u32; v];
        let mut out_deg = vec![0u32; v];
        let mut seen_stamp = vec![0u32; v];
        let mut edge_pairs: Vec<(u32, u32)> = Vec::with_capacity(v * 2);

        for (u, &(_, orig_idx)) in enabled.iter().enumerate() {
            let stamp = (u + 1) as u32;
            for dep in &self.manifest.engines[orig_idx].depends_on {
                let dep_s = dep.as_str();
                if is_base_os_service(dep_s) {
                    continue;
                }
                match enabled.binary_search_by_key(&dep_s, |&(n, _)| n) {
                    Ok(dep_u) => {
                        if seen_stamp[dep_u] != stamp {
                            seen_stamp[dep_u] = stamp;
                            indegree[u] += 1;
                            out_deg[dep_u] += 1;
                            edge_pairs.push((dep_u as u32, u as u32));
                        }
                    }
                    Err(_) => {
                        if all_declared.binary_search(&dep_s).is_err() {
                            return true;
                        }
                    }
                }
            }
        }

        let mut offsets = vec![0usize; v + 1];
        for i in 0..v {
            offsets[i + 1] = offsets[i] + out_deg[i] as usize;
        }
        let mut cursor = offsets[..v].to_vec();
        let mut edges = vec![0u32; edge_pairs.len()];
        for (src, dst) in edge_pairs {
            let pos = cursor[src as usize];
            edges[pos] = dst;
            cursor[src as usize] = pos + 1;
        }

        let mut queue: Vec<u32> = Vec::with_capacity(v);
        for (u, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                queue.push(u as u32);
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            for &child in &edges[offsets[u]..offsets[u + 1]] {
                let deg = &mut indegree[child as usize];
                *deg = deg.saturating_sub(1);
                if *deg == 0 {
                    queue.push(child);
                }
            }
        }
        head < v
    }

    /// Boot all enabled engines in Kahn topological wave order.
    pub fn boot_all(&mut self, now_ms: u64) -> Result<Vec<BootWave>, SupervisorError> {
        let waves = self.boot_plan()?;
        for wave in &waves {
            for eng in &wave.engines {
                self.start_engine(eng, now_ms)?;
                self.report_health(eng, true, "boot healthcheck passed", now_ms)?;
            }
        }
        self.sync_fleet_local(now_ms);
        self.push_event(
            now_ms,
            "supervisor.boot",
            None,
            format!("Booted {} parallel DAG wave(s)", waves.len()),
        );
        Ok(waves)
    }

    /// Synchronize the local node's live telemetry into the multi-node [`FleetManager`].
    pub fn sync_fleet_local(&mut self, now_ms: u64) {
        let denim = self.telemetry.denim_summary();
        let healthy = self
            .runtimes
            .values()
            .filter(|r| r.state == EngineState::Healthy)
            .count();
        self.fleet.sync_local_node(
            &self.manifest.server.hostname,
            self.telemetry.host.cpu_usage_pct_x10,
            (denim.total_resident_kib / 1024) as u32,
            self.telemetry.host.ram_total_mib,
            healthy,
            self.manifest.engines.len(),
            now_ms,
        );
    }

    /// Allocate the next monotonic `SEXFS2` transaction group ID.
    pub fn allocate_txg(&mut self) -> u64 {
        let txg = self.next_txg;
        self.next_txg = self.next_txg.saturating_add(1);
        txg
    }

    /// Synchronize live hardware/IPC state with an [`OpsBackend`] implementation
    /// (probes `sexdrive` SMART disks, audits `collar`, and refreshes subsystem IPC status).
    pub fn sync_with_backend<B: OpsBackend>(
        &mut self,
        backend: &mut B,
        now_ms: u64,
    ) -> Result<(), String> {
        self.backend = backend.summary();
        if let Ok(disks) = backend.probe_smart() {
            if !disks.is_empty() {
                self.telemetry.host.disks = disks;
            }
        }
        for eng in &self.manifest.engines {
            let _ = backend.audit_collar(&eng.name, eng.pku_key, &eng.caps);
        }
        self.sync_fleet_local(now_ms);
        self.push_event(
            now_ms,
            "backend.sync",
            None,
            format!(
                "Synchronized workspace with backend '{}' ({})",
                self.backend.name,
                self.backend.kind.as_str()
            ),
        );
        Ok(())
    }

    /// Start a single engine (`Stopped|Quarantined|Backoff -> Starting`).
    pub fn start_engine(&mut self, name: &str, now_ms: u64) -> Result<(), SupervisorError> {
        let backoff_ms = self
            .manifest
            .engine(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?
            .backoff_ms as u64;
        let profile = self.manifest.server.profile;

        let rt = self
            .runtimes
            .get_mut(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
        rt.state = EngineState::Starting;
        rt.started_at_ms = now_ms;
        rt.consecutive_failures = 0;
        rt.current_backoff_ms = backoff_ms;
        rt.next_retry_ms = 0;
        rt.last_error = None;
        let pd_id = rt.pd_id;

        self.telemetry.set_engine_running(name, true, profile);
        self.push_event(
            now_ms,
            "engine.start",
            Some(name.to_string()),
            format!("Engine '{}' entering Starting (PD {})", name, pd_id),
        );
        Ok(())
    }

    /// Stop a single engine (`* -> Stopped`).
    pub fn stop_engine(&mut self, name: &str, now_ms: u64) -> Result<(), SupervisorError> {
        let profile = self.manifest.server.profile;
        let rt = self
            .runtimes
            .get_mut(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
        rt.state = EngineState::Stopped;
        rt.uptime_secs = 0;
        rt.next_retry_ms = 0;
        rt.active_capsule = None;

        self.telemetry.set_engine_running(name, false, profile);
        self.push_event(
            now_ms,
            "engine.stop",
            Some(name.to_string()),
            format!("Engine '{}' stopped", name),
        );
        Ok(())
    }

    /// Restart an engine cleanly and mark healthy on immediate check.
    pub fn restart_engine(&mut self, name: &str, now_ms: u64) -> Result<(), SupervisorError> {
        self.stop_engine(name, now_ms)?;
        self.start_engine(name, now_ms)?;
        if let Some(rt) = self.runtimes.get_mut(name) {
            rt.restart_count = rt.restart_count.saturating_add(1);
        }
        self.report_health(name, true, "restart healthcheck passed", now_ms)?;
        Ok(())
    }

    /// Enable an engine in the declarative manifest and start it.
    pub fn enable_engine(&mut self, name: &str, now_ms: u64) -> Result<(), SupervisorError> {
        let eng = self
            .manifest
            .engine_mut(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
        eng.enabled = true;
        self.start_engine(name, now_ms)?;
        self.report_health(name, true, "enabled and healthy", now_ms)?;
        Ok(())
    }

    /// Disable an engine in the declarative manifest and stop it.
    pub fn disable_engine(&mut self, name: &str, now_ms: u64) -> Result<(), SupervisorError> {
        let eng = self
            .manifest
            .engine_mut(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
        eng.enabled = false;
        self.stop_engine(name, now_ms)?;
        Ok(())
    }

    /// Toggle an engine's enabled state. Returns the new `enabled` boolean.
    pub fn toggle_engine(&mut self, name: &str, now_ms: u64) -> Result<bool, SupervisorError> {
        let currently_enabled = self
            .manifest
            .engine(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?
            .enabled;
        if currently_enabled {
            self.disable_engine(name, now_ms)?;
            Ok(false)
        } else {
            self.enable_engine(name, now_ms)?;
            Ok(true)
        }
    }

    /// Update an engine's `Denim` compression policy and optionally trigger an immediate sweep.
    pub fn set_denim_policy(
        &mut self,
        name: &str,
        policy: DenimPolicy,
        sweep_now: bool,
        now_ms: u64,
    ) -> Result<u64, SupervisorError> {
        let eng = self
            .manifest
            .engine_mut(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
        eng.denim_policy = policy;

        let mut reclaimed_kib = 0u64;
        if let Some(st) = self.telemetry.engines.get_mut(name) {
            st.policy = policy;
            if sweep_now {
                reclaimed_kib = st.sweep_denim();
            }
        }
        self.push_event(
            now_ms,
            "denim.policy",
            Some(name.to_string()),
            format!(
                "Engine '{}' Denim policy set to {} (reclaimed {} KiB)",
                name,
                policy.as_str(),
                reclaimed_kib
            ),
        );
        Ok(reclaimed_kib)
    }

    /// Trigger a `Denim` sweep for one engine or all running engines.
    pub fn sweep_denim(&mut self, target: Option<&str>, now_ms: u64) -> Result<u64, SupervisorError> {
        let mut total = 0u64;
        if let Some(name) = target {
            let st = self
                .telemetry
                .engines
                .get_mut(name)
                .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
            total = st.sweep_denim();
            self.push_event(
                now_ms,
                "denim.sweep",
                Some(name.to_string()),
                format!("Swept '{}' via Denim (reclaimed {} KiB)", name, total),
            );
        } else {
            for st in self.telemetry.engines.values_mut() {
                total = total.saturating_add(st.sweep_denim());
            }
            self.push_event(
                now_ms,
                "denim.sweep",
                None,
                format!("Global Denim sweep complete (reclaimed {} KiB)", total),
            );
        }
        Ok(total)
    }

    /// Update an engine's VPN kill-switch / egress region / DNS leak guard.
    pub fn update_vpn_policy(
        &mut self,
        name: &str,
        kill_switch: Option<KillSwitchMode>,
        vpn_egress: Option<Option<String>>,
        dns_leak_guard: Option<bool>,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let eng = self
            .manifest
            .engine_mut(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
        if let Some(ks) = kill_switch {
            eng.kill_switch = ks;
        }
        if let Some(reg) = vpn_egress {
            eng.vpn_egress = reg;
        }
        if let Some(guard) = dns_leak_guard {
            eng.dns_leak_guard = guard;
        }
        let msg = format!(
            "Updated VPN policy for '{}': kill_switch={}, region={}, dns_leak_guard={}",
            eng.name,
            eng.kill_switch.as_str(),
            eng.vpn_egress.as_deref().unwrap_or("none"),
            eng.dns_leak_guard
        );
        self.push_event(now_ms, "collar.vpn", Some(name.to_string()), msg);
        Ok(())
    }

    /// Report a healthcheck probe result for an engine, driving the lifecycle
    /// state machine (`Starting -> Healthy`, `Healthy -> Degraded -> Backoff -> Quarantined`).
    pub fn report_health(
        &mut self,
        name: &str,
        ok: bool,
        detail: &str,
        now_ms: u64,
    ) -> Result<EngineState, SupervisorError> {
        let (spec_backoff_ms, spec_restart, spec_max_restarts, max_retries) = {
            let spec = self
                .manifest
                .engine(name)
                .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
            (
                spec.backoff_ms as u64,
                spec.restart,
                spec.max_restarts,
                spec.healthcheck
                    .as_ref()
                    .map(|h| h.retries as u32)
                    .unwrap_or(3)
                    .max(1),
            )
        };

        let rt = self
            .runtimes
            .get_mut(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;

        if ok {
            rt.state = EngineState::Healthy;
            rt.last_health_ok_ms = now_ms;
            rt.consecutive_failures = 0;
            rt.current_backoff_ms = spec_backoff_ms;
            rt.last_error = None;
            return Ok(rt.state);
        }

        rt.consecutive_failures = rt.consecutive_failures.saturating_add(1);
        rt.last_error = Some(detail.to_string());

        if rt.consecutive_failures < max_retries {
            rt.state = EngineState::Degraded;
            let state = rt.state;
            let failures = rt.consecutive_failures;
            self.push_event(
                now_ms,
                "engine.degraded",
                Some(name.to_string()),
                format!(
                    "Engine '{}' degraded ({}/{}): {}",
                    name, failures, max_retries, detail
                ),
            );
            return Ok(state);
        }

        // Failure threshold reached -> apply restart policy & exponential backoff.
        if spec_restart == RestartPolicy::Never {
            rt.state = EngineState::Stopped;
            let state = rt.state;
            self.push_event(
                now_ms,
                "engine.stopped",
                Some(name.to_string()),
                format!("Engine '{}' failed with restart=never: {}", name, detail),
            );
            return Ok(state);
        }

        rt.restart_count = rt.restart_count.saturating_add(1);
        let restarts = rt.restart_count;
        if restarts >= spec_max_restarts {
            rt.state = EngineState::Quarantined;
            rt.next_retry_ms = 0;
            let state = rt.state;
            self.push_event(
                now_ms,
                "engine.quarantined",
                Some(name.to_string()),
                format!(
                    "Engine '{}' quarantined after {} restarts: {}",
                    name, restarts, detail
                ),
            );
            return Ok(state);
        }

        let shift = (restarts.saturating_sub(1)).min(10);
        let backoff = spec_backoff_ms
            .saturating_mul(1u64 << shift)
            .min(MAX_BACKOFF_MS);
        rt.current_backoff_ms = backoff;
        rt.next_retry_ms = now_ms.saturating_add(backoff);
        rt.state = EngineState::Backoff;
        let state = rt.state;

        self.push_event(
            now_ms,
            "engine.backoff",
            Some(name.to_string()),
            format!(
                "Engine '{}' in Backoff ({} ms, attempt {}/{}): {}",
                name, backoff, restarts, spec_max_restarts, detail
            ),
        );
        Ok(state)
    }

    /// Advance supervisor clock: retry due `Backoff` engines, advance uptimes,
    /// and fire interval timers.
    pub fn tick(&mut self, now_ms: u64, delta_secs: u64) {
        self.telemetry.host.uptime_secs =
            self.telemetry.host.uptime_secs.saturating_add(delta_secs);

        let mut to_retry = Vec::new();
        for (name, rt) in &mut self.runtimes {
            if rt.state == EngineState::Healthy {
                rt.uptime_secs = rt.uptime_secs.saturating_add(delta_secs);
            } else if rt.state == EngineState::Backoff && now_ms >= rt.next_retry_ms {
                to_retry.push(name.clone());
            }
        }

        for name in to_retry {
            let _ = self.start_engine(&name, now_ms);
        }

        // Fire interval timers that are due.
        let mut timer_events = Vec::new();
        for eng in &self.manifest.engines {
            if !eng.enabled {
                continue;
            }
            if let Some(rt) = self.runtimes.get_mut(&eng.name) {
                if rt.state != EngineState::Healthy {
                    continue;
                }
                for timer in &eng.timers {
                    if !timer.enabled {
                        continue;
                    }
                    if let crate::manifest::TimerSchedule::IntervalSecs(interval) = timer.schedule {
                        if interval > 0 && rt.uptime_secs > 0 && rt.uptime_secs % interval == 0 {
                            rt.timer_runs = rt.timer_runs.saturating_add(1);
                            timer_events.push((eng.name.clone(), timer.name.clone()));
                        }
                    }
                }
            }
        }

        for (eng, tname) in timer_events {
            self.push_event(
                now_ms,
                "timer.fired",
                Some(eng.clone()),
                format!("Timer '{}.{}' executed", eng, tname),
            );
        }
    }

    /// Commit a zero-cost `SEXFS2` CoW B+tree root snapshot of the current OS + engine state.
    pub fn create_snapshot(&mut self, reason: &str, now_ms: u64) -> SnapshotRecord {
        let txg = self.next_txg;
        self.next_txg = self.next_txg.saturating_add(1);
        let id = format!("snap-txg-{}", txg);
        let manifest_hash = self.manifest.fingerprint();
        let mut engine_generations = BTreeMap::new();
        let mut engine_enabled = BTreeMap::new();
        for eng in &self.manifest.engines {
            engine_enabled.insert(eng.name.clone(), eng.enabled);
            if let Some(rt) = self.runtimes.get(&eng.name) {
                engine_generations.insert(eng.name.clone(), rt.generation);
            }
        }
        let cow_bytes_saved = self
            .telemetry
            .denim_summary()
            .total_resident_kib
            .saturating_mul(1024);

        let rec = SnapshotRecord {
            id: id.clone(),
            created_at_ms: now_ms,
            reason: reason.to_string(),
            root_txg: txg,
            manifest_hash,
            engine_generations,
            engine_enabled,
            cow_bytes_saved,
        };
        self.snapshots.push(rec.clone());
        self.push_event(
            now_ms,
            "sexfs2.snapshot",
            None,
            format!("Committed SEXFS2 CoW snapshot '{}' ({})", id, reason),
        );
        rec
    }

    /// Atomically roll back engine generations and enabled states to a `SEXFS2` CoW snapshot.
    pub fn rollback_snapshot(
        &mut self,
        snapshot_id: &str,
        now_ms: u64,
    ) -> Result<RollbackResult, SupervisorError> {
        let snap = self
            .snapshots
            .iter()
            .find(|s| s.id == snapshot_id)
            .cloned()
            .ok_or_else(|| SupervisorError::SnapshotNotFound(snapshot_id.to_string()))?;

        let mut restored = 0usize;
        for (name, &gen) in &snap.engine_generations {
            if let Some(rt) = self.runtimes.get_mut(name) {
                rt.generation = gen;
                rt.active_capsule = None;
                rt.consecutive_failures = 0;
                rt.last_error = None;
                restored += 1;
            }
        }
        for (name, &enabled) in &snap.engine_enabled {
            if let Some(eng) = self.manifest.engine_mut(name) {
                eng.enabled = enabled;
            }
            if enabled {
                let _ = self.start_engine(name, now_ms);
                let _ = self.report_health(name, true, "restored from SEXFS2 snapshot", now_ms);
            } else {
                let _ = self.stop_engine(name, now_ms);
            }
        }

        self.push_event(
            now_ms,
            "sexfs2.rollback",
            None,
            format!(
                "Rolled back {} engines to SEXFS2 snapshot '{}' (txg {})",
                restored, snap.id, snap.root_txg
            ),
        );

        Ok(RollbackResult {
            snapshot_id: snap.id,
            restored_txg: snap.root_txg,
            engines_restored: restored,
        })
    }

    /// Initiate a zero-downtime `SXSX` v1 live hotswap for an engine.
    /// Automatically commits a pre-upgrade `SEXFS2` CoW snapshot first.
    pub fn begin_hotswap(
        &mut self,
        name: &str,
        now_ms: u64,
    ) -> Result<SxsxCapsuleSummary, SupervisorError> {
        let cap_hash = {
            let eng = self
                .manifest
                .engine(name)
                .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
            hash_capabilities(&eng.caps, eng.pku_key)
        };
        let current_state = self
            .runtimes
            .get(name)
            .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?
            .state;
        if current_state == EngineState::Hotswapping {
            return Err(SupervisorError::InvalidState {
                engine: name.to_string(),
                state: current_state,
                expected: "not already Hotswapping",
            });
        }

        let snap = self.create_snapshot(&format!("pre-hotswap-{}", name), now_ms);

        let rt = self.runtimes.get_mut(name).unwrap();
        let from_gen = rt.generation;
        let to_gen = from_gen.saturating_add(1);
        let capsule = SxsxCapsuleSummary {
            magic: SXSX_MAGIC,
            version: SXSX_VERSION_V1,
            capsule_id: format!("sxsx-{}-g{}", name, to_gen),
            engine: name.to_string(),
            from_generation: from_gen,
            to_generation: to_gen,
            capability_hash: cap_hash,
            pre_snapshot_id: snap.id.clone(),
            phase: HotswapPhase::Hydrating,
        };
        rt.state = EngineState::Hotswapping;
        rt.active_capsule = Some(capsule.clone());

        self.push_event(
            now_ms,
            "hotswap.begin",
            Some(name.to_string()),
            format!(
                "SXSX v1 hotswap '{}' (gen {} -> {}, cap_hash={:016x}, snap={})",
                name, from_gen, to_gen, cap_hash, snap.id
            ),
        );
        Ok(capsule)
    }

    /// Complete a `SXSX` v1 hotswap: commit on `health_ok == true`, or
    /// automatically roll back to the pre-upgrade `SEXFS2` CoW snapshot on failure.
    pub fn complete_hotswap(
        &mut self,
        name: &str,
        health_ok: bool,
        now_ms: u64,
    ) -> Result<SxsxCapsuleSummary, SupervisorError> {
        let mut capsule = {
            let rt = self
                .runtimes
                .get(name)
                .ok_or_else(|| SupervisorError::EngineNotFound(name.to_string()))?;
            let state = rt.state;
            rt.active_capsule.clone().ok_or_else(|| {
                SupervisorError::InvalidState {
                    engine: name.to_string(),
                    state,
                    expected: "Hotswapping with active SXSX capsule",
                }
            })?
        };

        if health_ok {
            capsule.phase = HotswapPhase::Committed;
            let new_pd = self.next_pd_id;
            self.next_pd_id = self.next_pd_id.saturating_add(1);
            let rt = self.runtimes.get_mut(name).unwrap();
            rt.generation = capsule.to_generation;
            rt.pd_id = new_pd;
            rt.state = EngineState::Healthy;
            rt.last_health_ok_ms = now_ms;
            rt.consecutive_failures = 0;
            rt.last_error = None;
            rt.active_capsule = None;

            self.push_event(
                now_ms,
                "hotswap.commit",
                Some(name.to_string()),
                format!(
                    "Committed SXSX v1 hotswap '{}' -> gen {} (PD {})",
                    name, capsule.to_generation, new_pd
                ),
            );
            Ok(capsule)
        } else {
            capsule.phase = HotswapPhase::RolledBack;
            let snap_id = capsule.pre_snapshot_id.clone();
            let _ = self.rollback_snapshot(&snap_id, now_ms);
            self.push_event(
                now_ms,
                "hotswap.rollback",
                Some(name.to_string()),
                format!(
                    "SXSX v1 hotswap '{}' failed healthcheck -> rolled back to {}",
                    name, snap_id
                ),
            );
            Ok(capsule)
        }
    }

    /// Fast allocation-light summary `(healthy, findings_count)` with exact parity
    /// to [`Self::doctor()`]. Used on the `/api/v1/status` hot path.
    pub(crate) fn doctor_summary(&self) -> (bool, usize) {
        let mut findings = self.manifest.validation_error_count();
        if self.boot_plan_has_error() {
            findings += 1;
        }

        for eng in &self.manifest.engines {
            if let Some(rt) = self.runtimes.get(&eng.name) {
                match rt.state {
                    EngineState::Quarantined | EngineState::Backoff | EngineState::Degraded => {
                        findings += 1;
                    }
                    EngineState::Stopped if eng.enabled => {
                        findings += 1;
                    }
                    state if !eng.enabled && state.is_running() => {
                        findings += 1;
                    }
                    _ => {}
                }
            }
            if eng.vpn_egress.is_some()
                && (eng.kill_switch != KillSwitchMode::Strict || !eng.dns_leak_guard)
            {
                findings += 1;
            }
            if let Some(mem) = self.telemetry.engines.get(&eng.name) {
                if mem.exceeds_cap() {
                    findings += 1;
                }
            }
        }

        for disk in &self.telemetry.host.disks {
            if !disk.smart_healthy {
                findings += 1;
            }
        }

        // All current doctor findings are Warn or Critical, so healthy iff findings == 0.
        (findings == 0, findings)
    }

    /// Run comprehensive self-healing diagnostics (`sv doctor`).
    pub fn doctor(&self) -> DoctorReport {
        let mut findings = Vec::new();

        // 1. Manifest validation & DAG check.
        if let Err(errs) = self.manifest.validate() {
            for err in errs {
                findings.push(DiagnosticFinding {
                    severity: FindingSeverity::Critical,
                    engine: None,
                    code: String::from("MANIFEST_INVALID"),
                    message: err.to_string(),
                    auto_fixable: false,
                });
            }
        }
        if let Err(err) = self.boot_plan() {
            findings.push(DiagnosticFinding {
                severity: FindingSeverity::Critical,
                engine: None,
                code: String::from("DAG_ERROR"),
                message: err.to_string(),
                auto_fixable: false,
            });
        }

        // 2. Runtime vs declarative drift, backoff, quarantine, degradation.
        for eng in &self.manifest.engines {
            if let Some(rt) = self.runtimes.get(&eng.name) {
                match rt.state {
                    EngineState::Quarantined => {
                        findings.push(DiagnosticFinding {
                            severity: FindingSeverity::Critical,
                            engine: Some(eng.name.clone()),
                            code: String::from("ENGINE_QUARANTINED"),
                            message: format!(
                                "Engine '{}' is Quarantined after {} restarts",
                                eng.name, rt.restart_count
                            ),
                            auto_fixable: true,
                        });
                    }
                    EngineState::Backoff => {
                        findings.push(DiagnosticFinding {
                            severity: FindingSeverity::Warn,
                            engine: Some(eng.name.clone()),
                            code: String::from("ENGINE_BACKOFF"),
                            message: format!(
                                "Engine '{}' is in crash-loop Backoff ({} ms)",
                                eng.name, rt.current_backoff_ms
                            ),
                            auto_fixable: true,
                        });
                    }
                    EngineState::Degraded => {
                        findings.push(DiagnosticFinding {
                            severity: FindingSeverity::Warn,
                            engine: Some(eng.name.clone()),
                            code: String::from("ENGINE_DEGRADED"),
                            message: format!(
                                "Engine '{}' is Degraded ({} consecutive failures)",
                                eng.name, rt.consecutive_failures
                            ),
                            auto_fixable: true,
                        });
                    }
                    EngineState::Stopped if eng.enabled => {
                        findings.push(DiagnosticFinding {
                            severity: FindingSeverity::Warn,
                            engine: Some(eng.name.clone()),
                            code: String::from("DRIFT_STOPPED"),
                            message: format!(
                                "Enabled engine '{}' is Stopped (drifted from /system/server.toml)",
                                eng.name
                            ),
                            auto_fixable: true,
                        });
                    }
                    state if !eng.enabled && state.is_running() => {
                        findings.push(DiagnosticFinding {
                            severity: FindingSeverity::Warn,
                            engine: Some(eng.name.clone()),
                            code: String::from("DRIFT_RUNNING"),
                            message: format!(
                                "Disabled engine '{}' is still running ({})",
                                eng.name,
                                state.as_str()
                            ),
                            auto_fixable: true,
                        });
                    }
                    _ => {}
                }
            }

            // 3. Collar / VPN kill-switch compliance.
            if eng.vpn_egress.is_some()
                && (eng.kill_switch != KillSwitchMode::Strict || !eng.dns_leak_guard)
            {
                findings.push(DiagnosticFinding {
                    severity: FindingSeverity::Critical,
                    engine: Some(eng.name.clone()),
                    code: String::from("VPN_KILLSWITCH_WEAK"),
                    message: format!(
                        "Engine '{}' uses VPN egress without Strict kill_switch + dns_leak_guard",
                        eng.name
                    ),
                    auto_fixable: true,
                });
            }

            // 4. Denim RAM cap check.
            if let Some(mem) = self.telemetry.engines.get(&eng.name) {
                if mem.exceeds_cap() {
                    findings.push(DiagnosticFinding {
                        severity: FindingSeverity::Warn,
                        engine: Some(eng.name.clone()),
                        code: String::from("RAM_CAP_EXCEEDED"),
                        message: format!(
                            "Engine '{}' resident {} MiB exceeds ram_cap_mib {} MiB",
                            eng.name,
                            mem.total_resident_kib() / 1024,
                            eng.ram_cap_mib
                        ),
                        auto_fixable: true,
                    });
                }
            }
        }

        // 5. Disk SMART health check.
        for disk in &self.telemetry.host.disks {
            if !disk.smart_healthy {
                findings.push(DiagnosticFinding {
                    severity: FindingSeverity::Critical,
                    engine: None,
                    code: String::from("DISK_SMART_FAIL"),
                    message: format!("Disk '{}' ({}) reports SMART failure", disk.device, disk.model),
                    auto_fixable: false,
                });
            }
        }

        let healthy = !findings
            .iter()
            .any(|f| matches!(f.severity, FindingSeverity::Warn | FindingSeverity::Critical));
        DoctorReport { healthy, findings }
    }

    /// Automatically repair all auto-fixable findings reported by `doctor()` (`sv fix`).
    pub fn fix(&mut self, now_ms: u64) -> FixReport {
        let report = self.doctor();
        let mut actions = Vec::new();

        for f in report.findings {
            if !f.auto_fixable {
                continue;
            }
            let Some(eng) = f.engine.as_deref() else {
                continue;
            };
            match f.code.as_str() {
                "ENGINE_QUARANTINED" | "ENGINE_BACKOFF" | "ENGINE_DEGRADED" => {
                    if let Some(rt) = self.runtimes.get_mut(eng) {
                        rt.restart_count = 0;
                    }
                    if self.restart_engine(eng, now_ms).is_ok() {
                        actions.push(format!("Reset & restarted engine '{}'", eng));
                    }
                }
                "DRIFT_STOPPED" => {
                    if self.start_engine(eng, now_ms).is_ok() {
                        let _ = self.report_health(eng, true, "auto-healed by sv fix", now_ms);
                        actions.push(format!("Started drifted enabled engine '{}'", eng));
                    }
                }
                "DRIFT_RUNNING" => {
                    if self.stop_engine(eng, now_ms).is_ok() {
                        actions.push(format!("Stopped drifted disabled engine '{}'", eng));
                    }
                }
                "VPN_KILLSWITCH_WEAK" => {
                    if self
                        .update_vpn_policy(
                            eng,
                            Some(KillSwitchMode::Strict),
                            None,
                            Some(true),
                            now_ms,
                        )
                        .is_ok()
                    {
                        actions.push(format!(
                            "Enforced KillSwitch::Strict + dns_leak_guard on '{}'",
                            eng
                        ));
                    }
                }
                "RAM_CAP_EXCEEDED" => {
                    if let Ok(reclaimed) = self.sweep_denim(Some(eng), now_ms) {
                        actions.push(format!(
                            "Triggered Denim sweep on '{}' (reclaimed {} KiB)",
                            eng, reclaimed
                        ));
                    }
                }
                _ => {}
            }
        }

        if !actions.is_empty() {
            self.push_event(
                now_ms,
                "supervisor.fix",
                None,
                format!("sv fix completed {} remediation action(s)", actions.len()),
            );
        }

        let remaining_issues = self.doctor().findings.len();
        FixReport {
            actions_taken: actions,
            remaining_issues,
        }
    }

    pub(crate) fn push_event(
        &mut self,
        timestamp_ms: u64,
        kind: &str,
        engine: Option<String>,
        message: String,
    ) {
        let id = self.next_event_id;
        self.next_event_id = self.next_event_id.saturating_add(1);
        if self.events.len() >= MAX_EVENT_LOG {
            self.events.pop_front();
        }
        self.events.push_back(OpsEvent {
            id,
            timestamp_ms,
            kind: kind.to_string(),
            engine,
            message,
        });
    }
}

fn hash_capabilities(caps: &[String], pku_key: u8) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (pku_key as u64);
    for c in caps {
        for b in c.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
