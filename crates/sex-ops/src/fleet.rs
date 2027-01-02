// SPDX-License-Identifier: GPL-3.0-only
//! Multi-Node Fleet Control Plane (`zima` Home NAS <-> `narwal` Public VPS).
//!
//! Manages:
//! - Peer node health & heartbeat telemetry (`zima` + `narwal`)
//! - Cross-node X9 distributed filesystem mounts (`zima:/srv/*` <-> `narwal:/mnt/*`)
//! - Automated `SEXFS2` send/receive incremental CoW replication schedules
//! - `Patchwork` signed OTA channel rollout state (`stable` | `beta` | `canary`)

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

/// Fleet node role in the SexOS Server Edition topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FleetRole {
    HomeNas,
    PublicVps,
    EdgeNode,
}

impl FleetRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HomeNas => "home-nas",
            Self::PublicVps => "public-vps",
            Self::EdgeNode => "edge-node",
        }
    }
}

/// Live reachability / health state of a fleet peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeStatus {
    Online,
    Degraded,
    Draining,
    Unreachable,
}

impl NodeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Online => "Online",
            Self::Degraded => "Degraded",
            Self::Draining => "Draining",
            Self::Unreachable => "Unreachable",
        }
    }
}

/// Unified health & telemetry record for one fleet node (`zima` or `narwal`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FleetNode {
    pub hostname: String,
    pub role: FleetRole,
    pub is_local: bool,
    pub tailnet_ip: String,
    pub public_or_lan_addr: String,
    pub status: NodeStatus,
    pub latency_ms: u32,
    pub cpu_usage_pct_x10: u16,
    pub ram_resident_mib: u32,
    pub ram_total_mib: u32,
    pub engines_healthy: usize,
    pub engines_total: usize,
    pub os_version: String,
    pub last_heartbeat_ms: u64,
}

/// State of an X9 distributed mount between `zima` and `narwal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X9MountState {
    Mounted,
    Degraded,
    Reconnecting,
    Unmounted,
}

impl X9MountState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mounted => "Mounted",
            Self::Degraded => "Degraded",
            Self::Reconnecting => "Reconnecting",
            Self::Unmounted => "Unmounted",
        }
    }
}

/// Cross-node X9 mount descriptor (`zima` <-> `narwal`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct X9Mount {
    pub id: String,
    pub source_node: String,
    pub source_export: String,
    pub target_node: String,
    pub mount_point: String,
    pub state: X9MountState,
    pub read_only: bool,
    pub latency_us: u32,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub last_probe_ms: u64,
}

/// State of an automated `SEXFS2` send/receive replication job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplicationState {
    Idle,
    Transferring,
    Succeeded,
    Failed,
}

impl ReplicationState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Transferring => "Transferring",
            Self::Succeeded => "Succeeded",
            Self::Failed => "Failed",
        }
    }
}

/// Automated `SEXFS2` CoW incremental send/receive replication schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicationJob {
    pub id: String,
    pub source_node: String,
    pub source_dataset: String,
    pub target_node: String,
    pub target_dataset: String,
    pub schedule: String,
    pub enabled: bool,
    pub state: ReplicationState,
    pub last_txg: u64,
    pub last_snapshot_id: String,
    pub last_run_ms: u64,
    pub bytes_transferred: u64,
    pub transfer_rate_kib_s: u32,
    pub progress_pct: u8,
    pub consecutive_failures: u32,
}

/// `Patchwork` signed OTA release channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchworkChannel {
    Stable,
    Beta,
    Canary,
}

impl PatchworkChannel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Beta => "beta",
            Self::Canary => "canary",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("stable") {
            Some(Self::Stable)
        } else if t.eq_ignore_ascii_case("beta") {
            Some(Self::Beta)
        } else if t.eq_ignore_ascii_case("canary") {
            Some(Self::Canary)
        } else {
            None
        }
    }

    pub fn latest_version(self) -> &'static str {
        match self {
            Self::Stable => "0.9.4-sexos-stable",
            Self::Beta => "0.9.5-beta.2",
            Self::Canary => "0.10.0-canary.20261209",
        }
    }
}

/// Lifecycle phase of a `Patchwork` signed OTA fleet rollout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtaPhase {
    Idle,
    Staged,
    RollingOut,
    Verified,
    RolledBack,
}

impl OtaPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Staged => "Staged",
            Self::RollingOut => "RollingOut",
            Self::Verified => "Verified",
            Self::RolledBack => "RolledBack",
        }
    }
}

/// Per-node `Patchwork` OTA rollout state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeOtaStatus {
    pub hostname: String,
    pub current_version: String,
    pub staged_version: Option<String>,
    pub phase: OtaPhase,
    pub pre_ota_snapshot: Option<String>,
}

/// Fleet-wide `Patchwork` signed OTA channel rollout coordinator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchworkOtaState {
    pub channel: PatchworkChannel,
    pub current_version: String,
    pub available_version: String,
    pub signature_verified: bool,
    pub signing_key_fingerprint: String,
    pub phase: OtaPhase,
    pub last_updated_ms: u64,
    pub nodes: BTreeMap<String, NodeOtaStatus>,
}

/// Summary metrics for fleet health checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FleetHealthSummary {
    pub nodes_online: usize,
    pub nodes_total: usize,
    pub mounts_healthy: usize,
    pub mounts_total: usize,
    pub replications_healthy: usize,
    pub replications_total: usize,
}

/// Multi-node `zima` + `narwal` fleet manager.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FleetManager {
    pub local_hostname: String,
    pub nodes: Vec<FleetNode>,
    pub x9_mounts: Vec<X9Mount>,
    pub replications: Vec<ReplicationJob>,
    pub ota: PatchworkOtaState,
}

impl FleetManager {
    /// Initialize the default dual-node `zima` (Home NAS) + `narwal` (Public VPS) fleet.
    pub fn for_host(local_hostname: &str, now_ms: u64) -> Self {
        let is_zima = !local_hostname.trim().eq_ignore_ascii_case("narwal");
        let base_ver = String::from("0.9.4-sexos-stable");

        let nodes = vec![
            FleetNode {
                hostname: String::from("zima"),
                role: FleetRole::HomeNas,
                is_local: is_zima,
                tailnet_ip: String::from("100.64.0.10"),
                public_or_lan_addr: String::from("192.168.1.40"),
                status: NodeStatus::Online,
                latency_ms: if is_zima { 0 } else { 18 },
                cpu_usage_pct_x10: 42,
                ram_resident_mib: 612,
                ram_total_mib: 32_768,
                engines_healthy: 7,
                engines_total: 8,
                os_version: base_ver.clone(),
                last_heartbeat_ms: now_ms,
            },
            FleetNode {
                hostname: String::from("narwal"),
                role: FleetRole::PublicVps,
                is_local: !is_zima,
                tailnet_ip: String::from("100.64.0.20"),
                public_or_lan_addr: String::from("203.0.113.42"),
                status: NodeStatus::Online,
                latency_ms: if is_zima { 18 } else { 0 },
                cpu_usage_pct_x10: 68,
                ram_resident_mib: 498,
                ram_total_mib: 15_360,
                engines_healthy: 7,
                engines_total: 8,
                os_version: base_ver.clone(),
                last_heartbeat_ms: now_ms,
            },
        ];

        let x9_mounts = vec![
            X9Mount {
                id: String::from("x9-zima-media"),
                source_node: String::from("zima"),
                source_export: String::from("/srv/media"),
                target_node: String::from("narwal"),
                mount_point: String::from("/mnt/zima-media"),
                state: X9MountState::Mounted,
                read_only: true,
                latency_us: 9_400,
                bytes_read: 42_949_672_960,
                bytes_written: 0,
                last_probe_ms: now_ms,
            },
            X9Mount {
                id: String::from("x9-zima-cloud"),
                source_node: String::from("zima"),
                source_export: String::from("/srv/cloud"),
                target_node: String::from("narwal"),
                mount_point: String::from("/mnt/zima-cloud"),
                state: X9MountState::Mounted,
                read_only: false,
                latency_us: 10_200,
                bytes_read: 8_589_934_592,
                bytes_written: 1_073_741_824,
                last_probe_ms: now_ms,
            },
            X9Mount {
                id: String::from("x9-narwal-logs"),
                source_node: String::from("narwal"),
                source_export: String::from("/var/log/edge"),
                target_node: String::from("zima"),
                mount_point: String::from("/srv/backups/narwal-logs"),
                state: X9MountState::Mounted,
                read_only: true,
                latency_us: 11_100,
                bytes_read: 536_870_912,
                bytes_written: 0,
                last_probe_ms: now_ms,
            },
        ];

        let replications = vec![
            ReplicationJob {
                id: String::from("rep-vault-offsite"),
                source_node: String::from("zima"),
                source_dataset: String::from("tank/vault"),
                target_node: String::from("narwal"),
                target_dataset: String::from("vps/replicas/zima-vault"),
                schedule: String::from("every:15m"),
                enabled: true,
                state: ReplicationState::Succeeded,
                last_txg: 1042,
                last_snapshot_id: String::from("snap-txg-1042"),
                last_run_ms: now_ms,
                bytes_transferred: 3_489_660_928,
                transfer_rate_kib_s: 42_500,
                progress_pct: 100,
                consecutive_failures: 0,
            },
            ReplicationJob {
                id: String::from("rep-media-meta"),
                source_node: String::from("zima"),
                source_dataset: String::from("tank/media-meta"),
                target_node: String::from("narwal"),
                target_dataset: String::from("vps/replicas/media-meta"),
                schedule: String::from("every:1h"),
                enabled: true,
                state: ReplicationState::Succeeded,
                last_txg: 1039,
                last_snapshot_id: String::from("snap-txg-1039"),
                last_run_ms: now_ms,
                bytes_transferred: 892_311_552,
                transfer_rate_kib_s: 38_100,
                progress_pct: 100,
                consecutive_failures: 0,
            },
            ReplicationJob {
                id: String::from("rep-narwal-config"),
                source_node: String::from("narwal"),
                source_dataset: String::from("vps/system-config"),
                target_node: String::from("zima"),
                target_dataset: String::from("tank/backups/narwal-config"),
                schedule: String::from("cron:0 3 * * *"),
                enabled: true,
                state: ReplicationState::Idle,
                last_txg: 1020,
                last_snapshot_id: String::from("snap-txg-1020"),
                last_run_ms: now_ms,
                bytes_transferred: 41_943_040,
                transfer_rate_kib_s: 29_400,
                progress_pct: 100,
                consecutive_failures: 0,
            },
        ];

        let mut ota_nodes = BTreeMap::new();
        for n in &nodes {
            ota_nodes.insert(
                n.hostname.clone(),
                NodeOtaStatus {
                    hostname: n.hostname.clone(),
                    current_version: base_ver.clone(),
                    staged_version: None,
                    phase: OtaPhase::Idle,
                    pre_ota_snapshot: None,
                },
            );
        }

        let ota = PatchworkOtaState {
            channel: PatchworkChannel::Stable,
            current_version: base_ver.clone(),
            available_version: base_ver,
            signature_verified: true,
            signing_key_fingerprint: String::from("ed25519:pwk-7f4e91c0b3a28d51"),
            phase: OtaPhase::Idle,
            last_updated_ms: now_ms,
            nodes: ota_nodes,
        };

        Self {
            local_hostname: local_hostname.to_string(),
            nodes,
            x9_mounts,
            replications,
            ota,
        }
    }

    /// Synchronize local node KPIs from the active `OpsWorkspace`.
    pub fn sync_local_node(
        &mut self,
        hostname: &str,
        cpu_usage_pct_x10: u16,
        ram_resident_mib: u32,
        ram_total_mib: u32,
        engines_healthy: usize,
        engines_total: usize,
        now_ms: u64,
    ) {
        if self.local_hostname != hostname {
            self.local_hostname.clear();
            self.local_hostname.push_str(hostname);
        }
        for node in &mut self.nodes {
            if node.hostname == hostname {
                node.is_local = true;
                node.latency_ms = 0;
                node.cpu_usage_pct_x10 = cpu_usage_pct_x10;
                node.ram_resident_mib = ram_resident_mib;
                node.ram_total_mib = ram_total_mib;
                node.engines_healthy = engines_healthy;
                node.engines_total = engines_total;
                node.last_heartbeat_ms = now_ms;
                node.status = if engines_healthy == 0 && engines_total > 0 {
                    NodeStatus::Degraded
                } else {
                    NodeStatus::Online
                };
            } else {
                node.is_local = false;
                if node.latency_ms == 0 {
                    node.latency_ms = 18;
                }
                node.last_heartbeat_ms = now_ms;
            }
        }
    }

    /// Remount an X9 distributed mount by ID.
    pub fn remount_x9(&mut self, id: &str, now_ms: u64) -> Result<&X9Mount, String> {
        let m = self
            .x9_mounts
            .iter_mut()
            .find(|m| m.id == id)
            .ok_or_else(|| format!("x9 mount '{}' not found", id))?;
        m.state = X9MountState::Mounted;
        m.last_probe_ms = now_ms;
        if m.latency_us == 0 {
            m.latency_us = 9_800;
        }
        Ok(m)
    }

    /// Unmount an X9 distributed mount by ID.
    pub fn unmount_x9(&mut self, id: &str, now_ms: u64) -> Result<&X9Mount, String> {
        let m = self
            .x9_mounts
            .iter_mut()
            .find(|m| m.id == id)
            .ok_or_else(|| format!("x9 mount '{}' not found", id))?;
        m.state = X9MountState::Unmounted;
        m.last_probe_ms = now_ms;
        Ok(m)
    }

    /// Trigger an immediate incremental `SEXFS2` send/receive replication transfer.
    pub fn trigger_replication(
        &mut self,
        id: &str,
        next_txg: u64,
        now_ms: u64,
    ) -> Result<&ReplicationJob, String> {
        let job = self
            .replications
            .iter_mut()
            .find(|j| j.id == id)
            .ok_or_else(|| format!("replication job '{}' not found", id))?;
        let txg = next_txg.max(job.last_txg.saturating_add(1));
        job.last_txg = txg;
        job.last_snapshot_id = format!("snap-txg-{}", txg);
        job.last_run_ms = now_ms;
        job.bytes_transferred = job.bytes_transferred.saturating_add(64 * 1024 * 1024);
        job.progress_pct = 100;
        job.consecutive_failures = 0;
        job.state = ReplicationState::Succeeded;
        Ok(job)
    }

    /// Enable or disable an automated `SEXFS2` replication schedule.
    pub fn toggle_replication(&mut self, id: &str) -> Result<bool, String> {
        let job = self
            .replications
            .iter_mut()
            .find(|j| j.id == id)
            .ok_or_else(|| format!("replication job '{}' not found", id))?;
        job.enabled = !job.enabled;
        if !job.enabled {
            job.state = ReplicationState::Idle;
        }
        Ok(job.enabled)
    }

    /// Switch the `Patchwork` OTA release channel and refresh available version.
    pub fn set_ota_channel(&mut self, channel: PatchworkChannel, now_ms: u64) {
        self.ota.channel = channel;
        self.ota.available_version = channel.latest_version().to_string();
        self.ota.signature_verified = true;
        self.ota.last_updated_ms = now_ms;
    }

    /// Stage a signed `Patchwork` OTA release across all fleet nodes.
    pub fn stage_ota(&mut self, version: Option<&str>, now_ms: u64) -> String {
        let target = version
            .map(|v| v.to_string())
            .unwrap_or_else(|| self.ota.available_version.clone());
        self.ota.available_version = target.clone();
        self.ota.signature_verified = true;
        self.ota.phase = OtaPhase::Staged;
        self.ota.last_updated_ms = now_ms;
        for st in self.ota.nodes.values_mut() {
            st.staged_version = Some(target.clone());
            st.phase = OtaPhase::Staged;
        }
        target
    }

    /// Apply the staged `Patchwork` OTA release across `zima` and `narwal`.
    pub fn apply_ota(&mut self, pre_snapshot_id: &str, now_ms: u64) -> Result<String, String> {
        let target = self.ota.available_version.clone();
        if !self.ota.signature_verified {
            return Err(String::from("cannot apply unverified Patchwork OTA bundle"));
        }
        self.ota.current_version = target.clone();
        self.ota.phase = OtaPhase::Verified;
        self.ota.last_updated_ms = now_ms;
        for st in self.ota.nodes.values_mut() {
            st.current_version = target.clone();
            st.staged_version = None;
            st.phase = OtaPhase::Verified;
            st.pre_ota_snapshot = Some(pre_snapshot_id.to_string());
        }
        for node in &mut self.nodes {
            node.os_version = target.clone();
        }
        Ok(target)
    }

    /// Roll back `Patchwork` OTA rollout to the previous stable baseline.
    pub fn rollback_ota(&mut self, now_ms: u64) -> String {
        let fallback = String::from("0.9.4-sexos-stable");
        self.ota.current_version = fallback.clone();
        self.ota.phase = OtaPhase::RolledBack;
        self.ota.last_updated_ms = now_ms;
        for st in self.ota.nodes.values_mut() {
            st.current_version = fallback.clone();
            st.staged_version = None;
            st.phase = OtaPhase::RolledBack;
        }
        for node in &mut self.nodes {
            node.os_version = fallback.clone();
        }
        fallback
    }

    /// Compute fleet-wide health counts.
    pub fn health_summary(&self) -> FleetHealthSummary {
        FleetHealthSummary {
            nodes_online: self
                .nodes
                .iter()
                .filter(|n| n.status == NodeStatus::Online)
                .count(),
            nodes_total: self.nodes.len(),
            mounts_healthy: self
                .x9_mounts
                .iter()
                .filter(|m| m.state == X9MountState::Mounted)
                .count(),
            mounts_total: self.x9_mounts.len(),
            replications_healthy: self
                .replications
                .iter()
                .filter(|r| !r.enabled || r.state != ReplicationState::Failed)
                .count(),
            replications_total: self.replications.len(),
        }
    }
}
