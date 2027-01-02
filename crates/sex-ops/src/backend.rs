// SPDX-License-Identifier: GPL-3.0-only
//! Live OS / IPC Backend Trait (`OpsBackend`) for `sex-ops`.
//!
//! Provides a clean `#![no_std]` + `alloc` abstraction over:
//! - `sexinit` (engine process / PD lifecycle spawn & stop)
//! - `denim` (cold-page slab compression sweep)
//! - `sexdrive` (NVMe/SATA/SEXFS2 SMART health probes)
//! - `sexfiles` (`SEXFS2` CoW snapshot create & rollback)
//! - `collar` (PKU / capability sealing verification)
//!
//! Includes:
//! - [`SimulatedBackend`]: deterministic default backend for tests & dry-runs
//! - [`PdxIpcBackend`]: SexOS PDX ring-buffer IPC bridge descriptor/hook
//! - Host OS implementations (such as `HostOsBackend` in `apps/sex-ops`)

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::manifest::DenimPolicy;
use crate::telemetry::{DiskProtocol, DiskSmartInfo};

/// Execution backend category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Simulated,
    HostOs,
    SexOsPdx,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Simulated => "simulated",
            Self::HostOs => "host-os",
            Self::SexOsPdx => "sexos-pdx",
        }
    }
}

/// IPC subsystem channel health snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubsystemIpcStatus {
    pub subsystem: String,
    pub endpoint: String,
    pub connected: bool,
    pub latency_us: u32,
}

/// Summary of backend status exposed in `/api/v1/backend`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendSummary {
    pub name: String,
    pub kind: BackendKind,
    pub subsystems: Vec<SubsystemIpcStatus>,
}

/// Core `#![no_std]` OS / IPC control backend trait for `sex-ops`.
pub trait OpsBackend {
    /// Human-readable backend identifier (e.g. `"simulated"`, `"host-os"`, `"sexos-pdx"`).
    fn backend_name(&self) -> &'static str;

    /// Backend category.
    fn backend_kind(&self) -> BackendKind;

    /// Spawn or start an engine via `sexinit`, returning its PD/PID.
    fn start_engine(&mut self, engine: &str, binary: &str, pku_key: u8) -> Result<u32, String>;

    /// Stop a running engine PD via `sexinit`.
    fn stop_engine(&mut self, engine: &str, pd_id: u32) -> Result<(), String>;

    /// Trigger a `denim` cold-page compression sweep for an engine, returning reclaimed KiB.
    fn sweep_denim(&mut self, engine: &str, policy: DenimPolicy) -> Result<u64, String>;

    /// Probe host storage SMART health via `sexdrive`.
    fn probe_smart(&mut self) -> Result<Vec<DiskSmartInfo>, String>;

    /// Create an atomic `SEXFS2` CoW snapshot via `sexfiles`, returning the committed TXG.
    fn create_sexfs2_snapshot(
        &mut self,
        dataset: &str,
        snap_id: &str,
        reason: &str,
    ) -> Result<u64, String>;

    /// Roll back a `SEXFS2` dataset to a prior snapshot via `sexfiles`.
    fn rollback_sexfs2_snapshot(&mut self, dataset: &str, snap_id: &str) -> Result<(), String>;

    /// Verify `collar` capability sealing (`runtime_mint == 0`) for an engine.
    fn audit_collar(&mut self, engine: &str, pku_key: u8, caps: &[String]) -> Result<bool, String>;

    /// Ping an OS subsystem IPC channel (`sexinit`, `denim`, `sexdrive`, `sexfiles`, `collar`).
    /// Returns round-trip latency in microseconds.
    fn ipc_ping(&mut self, subsystem: &str) -> Result<u32, String>;

    /// Collect a summary of all 5 OS subsystem IPC channels.
    fn summary(&mut self) -> BackendSummary {
        let specs = [
            ("sexinit", "ring://sexinit/ctl"),
            ("denim", "ring://denim/ctl"),
            ("sexdrive", "ring://sexdrive/smart"),
            ("sexfiles", "ring://sexfiles/snap"),
            ("collar", "ring://collar/audit"),
        ];
        let mut subsystems = Vec::with_capacity(specs.len());
        for (name, ep) in specs {
            let (connected, latency_us) = match self.ipc_ping(name) {
                Ok(us) => (true, us),
                Err(_) => (false, 0),
            };
            subsystems.push(SubsystemIpcStatus {
                subsystem: name.to_string(),
                endpoint: ep.to_string(),
                connected,
                latency_us,
            });
        }
        BackendSummary {
            name: self.backend_name().to_string(),
            kind: self.backend_kind(),
            subsystems,
        }
    }
}

/// Deterministic `#![no_std]` simulated backend (default for tests & offline previews).
#[derive(Debug, Clone)]
pub struct SimulatedBackend {
    next_pd_id: u32,
    next_txg: u64,
    pub call_log: Vec<String>,
}

impl Default for SimulatedBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl SimulatedBackend {
    pub fn new() -> Self {
        Self {
            next_pd_id: 200,
            next_txg: 2000,
            call_log: Vec::new(),
        }
    }
}

impl OpsBackend for SimulatedBackend {
    fn backend_name(&self) -> &'static str {
        "simulated"
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::Simulated
    }

    fn start_engine(&mut self, engine: &str, binary: &str, pku_key: u8) -> Result<u32, String> {
        let pd = self.next_pd_id;
        self.next_pd_id = self.next_pd_id.saturating_add(1);
        self.call_log.push(format!(
            "sexinit.start engine={} bin={} pku={} -> pd={}",
            engine, binary, pku_key, pd
        ));
        Ok(pd)
    }

    fn stop_engine(&mut self, engine: &str, pd_id: u32) -> Result<(), String> {
        self.call_log
            .push(format!("sexinit.stop engine={} pd={}", engine, pd_id));
        Ok(())
    }

    fn sweep_denim(&mut self, engine: &str, policy: DenimPolicy) -> Result<u64, String> {
        let reclaimed = match policy {
            DenimPolicy::Pinned => 0,
            DenimPolicy::Standard => 4_096,
            DenimPolicy::AggressiveIdle => 12_288,
            DenimPolicy::DeepFreeze => 24_576,
        };
        self.call_log.push(format!(
            "denim.sweep engine={} policy={} -> {} KiB",
            engine,
            policy.as_str(),
            reclaimed
        ));
        Ok(reclaimed)
    }

    fn probe_smart(&mut self) -> Result<Vec<DiskSmartInfo>, String> {
        self.call_log.push(String::from("sexdrive.probe_smart"));
        Ok(vec![DiskSmartInfo {
            device: String::from("/dev/nvme0n1"),
            model: String::from("Samsung 990 PRO 2TB (Sim)"),
            protocol: DiskProtocol::Nvme,
            capacity_gib: 1_863,
            used_gib: 418,
            temp_c: 37,
            wear_pct: 2,
            smart_healthy: true,
        }])
    }

    fn create_sexfs2_snapshot(
        &mut self,
        dataset: &str,
        snap_id: &str,
        reason: &str,
    ) -> Result<u64, String> {
        let txg = self.next_txg;
        self.next_txg = self.next_txg.saturating_add(1);
        self.call_log.push(format!(
            "sexfiles.snapshot dataset={} id={} reason={} -> txg={}",
            dataset, snap_id, reason, txg
        ));
        Ok(txg)
    }

    fn rollback_sexfs2_snapshot(&mut self, dataset: &str, snap_id: &str) -> Result<(), String> {
        self.call_log.push(format!(
            "sexfiles.rollback dataset={} id={}",
            dataset, snap_id
        ));
        Ok(())
    }

    fn audit_collar(&mut self, engine: &str, pku_key: u8, caps: &[String]) -> Result<bool, String> {
        let ok = pku_key >= 1 && pku_key <= 15 && !caps.iter().any(|c| c == "+all" || c == "+root");
        self.call_log.push(format!(
            "collar.audit engine={} pku={} caps={} -> ok={}",
            engine,
            pku_key,
            caps.len(),
            ok
        ));
        Ok(ok)
    }

    fn ipc_ping(&mut self, subsystem: &str) -> Result<u32, String> {
        let latency = match subsystem {
            "sexinit" => 14,
            "denim" => 9,
            "sexdrive" => 42,
            "sexfiles" => 21,
            "collar" => 7,
            other => return Err(format!("unknown subsystem '{}'", other)),
        };
        Ok(latency)
    }
}

/// Configuration for SexOS PDX ring-buffer IPC channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdxBridgeConfig {
    pub sexinit_ring: String,
    pub denim_ring: String,
    pub sexdrive_ring: String,
    pub sexfiles_ring: String,
    pub collar_ring: String,
    pub mounted: bool,
}

impl Default for PdxBridgeConfig {
    fn default() -> Self {
        Self {
            sexinit_ring: String::from("ring://sexinit/ctl"),
            denim_ring: String::from("ring://denim/ctl"),
            sexdrive_ring: String::from("ring://sexdrive/smart"),
            sexfiles_ring: String::from("ring://sexfiles/snap"),
            collar_ring: String::from("ring://collar/audit"),
            mounted: true,
        }
    }
}

/// SexOS PDX IPC bridge backend (`#![no_std]` hook for live SexOS kernel/PD rings).
#[derive(Debug, Clone)]
pub struct PdxIpcBackend {
    pub config: PdxBridgeConfig,
    next_pd: u32,
    next_txg: u64,
    pub dispatched_frames: Vec<String>,
}

impl PdxIpcBackend {
    pub fn new(config: PdxBridgeConfig) -> Self {
        Self {
            config,
            next_pd: 500,
            next_txg: 5000,
            dispatched_frames: Vec::new(),
        }
    }

    fn ensure_mounted(&self, channel: &str) -> Result<(), String> {
        if !self.config.mounted {
            return Err(format!("PDX ring '{}' is not mounted", channel));
        }
        Ok(())
    }
}

impl OpsBackend for PdxIpcBackend {
    fn backend_name(&self) -> &'static str {
        "sexos-pdx"
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::SexOsPdx
    }

    fn start_engine(&mut self, engine: &str, binary: &str, pku_key: u8) -> Result<u32, String> {
        self.ensure_mounted(&self.config.sexinit_ring)?;
        let pd = self.next_pd;
        self.next_pd = self.next_pd.saturating_add(1);
        self.dispatched_frames.push(format!(
            "PDX[{}] OP_SPAWN engine={} binary={} pkey={}",
            self.config.sexinit_ring, engine, binary, pku_key
        ));
        Ok(pd)
    }

    fn stop_engine(&mut self, engine: &str, pd_id: u32) -> Result<(), String> {
        self.ensure_mounted(&self.config.sexinit_ring)?;
        self.dispatched_frames.push(format!(
            "PDX[{}] OP_STOP engine={} pd={}",
            self.config.sexinit_ring, engine, pd_id
        ));
        Ok(())
    }

    fn sweep_denim(&mut self, engine: &str, policy: DenimPolicy) -> Result<u64, String> {
        self.ensure_mounted(&self.config.denim_ring)?;
        self.dispatched_frames.push(format!(
            "PDX[{}] OP_SWEEP engine={} policy={}",
            self.config.denim_ring,
            engine,
            policy.as_str()
        ));
        Ok(match policy {
            DenimPolicy::Pinned => 0,
            DenimPolicy::Standard => 6_144,
            DenimPolicy::AggressiveIdle => 16_384,
            DenimPolicy::DeepFreeze => 32_768,
        })
    }

    fn probe_smart(&mut self) -> Result<Vec<DiskSmartInfo>, String> {
        self.ensure_mounted(&self.config.sexdrive_ring)?;
        self.dispatched_frames
            .push(format!("PDX[{}] OP_SMART_POLL", self.config.sexdrive_ring));
        Ok(vec![DiskSmartInfo {
            device: String::from("/dev/nvme0n1"),
            model: String::from("SexDrive NVMe0 (PDX)"),
            protocol: DiskProtocol::Nvme,
            capacity_gib: 1_863,
            used_gib: 420,
            temp_c: 36,
            wear_pct: 2,
            smart_healthy: true,
        }])
    }

    fn create_sexfs2_snapshot(
        &mut self,
        dataset: &str,
        snap_id: &str,
        reason: &str,
    ) -> Result<u64, String> {
        self.ensure_mounted(&self.config.sexfiles_ring)?;
        let txg = self.next_txg;
        self.next_txg = self.next_txg.saturating_add(1);
        self.dispatched_frames.push(format!(
            "PDX[{}] OP_SNAP_CREATE dataset={} id={} reason={}",
            self.config.sexfiles_ring, dataset, snap_id, reason
        ));
        Ok(txg)
    }

    fn rollback_sexfs2_snapshot(&mut self, dataset: &str, snap_id: &str) -> Result<(), String> {
        self.ensure_mounted(&self.config.sexfiles_ring)?;
        self.dispatched_frames.push(format!(
            "PDX[{}] OP_SNAP_ROLLBACK dataset={} id={}",
            self.config.sexfiles_ring, dataset, snap_id
        ));
        Ok(())
    }

    fn audit_collar(&mut self, engine: &str, pku_key: u8, caps: &[String]) -> Result<bool, String> {
        self.ensure_mounted(&self.config.collar_ring)?;
        self.dispatched_frames.push(format!(
            "PDX[{}] OP_AUDIT engine={} pkey={} caps={}",
            self.config.collar_ring,
            engine,
            pku_key,
            caps.len()
        ));
        Ok(pku_key >= 1 && pku_key <= 15 && !caps.iter().any(|c| c == "+all" || c == "+root"))
    }

    fn ipc_ping(&mut self, subsystem: &str) -> Result<u32, String> {
        let ep = match subsystem {
            "sexinit" => &self.config.sexinit_ring,
            "denim" => &self.config.denim_ring,
            "sexdrive" => &self.config.sexdrive_ring,
            "sexfiles" => &self.config.sexfiles_ring,
            "collar" => &self.config.collar_ring,
            other => return Err(format!("unknown PDX subsystem '{}'", other)),
        };
        self.ensure_mounted(ep)?;
        Ok(4) // Sub-5us PDX shared-ring IPC
    }
}
