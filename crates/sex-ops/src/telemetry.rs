// SPDX-License-Identifier: GPL-3.0-only
//! Live RAM, `Denim` compressed-slab accounting, host CPU/disk/NVMe/SMART
//! telemetry, `collar` capability grant audit, and `vpn_policy` kill-switch
//! inspector.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::manifest::{DenimPolicy, KillSwitchMode, ServerManifest, ServerProfile};

/// Storage transport / filesystem protocol for host SMART summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskProtocol {
    Nvme,
    Sata,
    SexFs2,
}

impl DiskProtocol {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nvme => "nvme",
            Self::Sata => "sata",
            Self::SexFs2 => "sexfs2",
        }
    }
}

/// Host NVMe/SATA/SEXFS2 disk & SMART health entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskSmartInfo {
    pub device: String,
    pub model: String,
    pub protocol: DiskProtocol,
    pub capacity_gib: u64,
    pub used_gib: u64,
    pub temp_c: u8,
    pub wear_pct: u8,
    pub smart_healthy: bool,
}

/// Per-engine active working-set vs. `Denim` compressed-slab accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineMemoryStats {
    pub engine: String,
    pub policy: DenimPolicy,
    pub ram_cap_mib: u32,
    /// Hot active working set resident in uncompressed 4 KiB pages (KiB).
    pub active_working_set_kib: u64,
    /// Cold pages logically owned by the engine and compressed into Denim slabs (KiB).
    pub denim_uncompressed_kib: u64,
    /// Actual physical RAM consumed by Denim LZ4/Zero/Fill slabs (KiB).
    pub denim_slab_kib: u64,
    /// Count of 4 KiB pages packed as `Packed::Zero`.
    pub zero_pages: u64,
    /// Count of 4 KiB pages packed as `Packed::Fill(word)`.
    pub fill_pages: u64,
    /// Count of 4 KiB pages packed as `Packed::Lz` (LZ4).
    pub lz4_pages: u64,
    /// Total sweep passes executed for this engine.
    pub sweep_count: u64,
}

impl EngineMemoryStats {
    /// Total physical resident RAM = active working set + compressed Denim slab footprint.
    pub fn total_resident_kib(&self) -> u64 {
        self.active_working_set_kib
            .saturating_add(self.denim_slab_kib)
    }

    /// Logical memory before Denim compression.
    pub fn logical_total_kib(&self) -> u64 {
        self.active_working_set_kib
            .saturating_add(self.denim_uncompressed_kib)
    }

    /// Physical RAM saved by Denim compression (KiB).
    pub fn ram_saved_kib(&self) -> u64 {
        self.denim_uncompressed_kib
            .saturating_sub(self.denim_slab_kib)
    }

    /// Fixed-point compression ratio multiplied by 100 (e.g., `430` = `4.30x`).
    /// Returns `100` (`1.00x`) when no pages are compressed.
    pub fn compression_ratio_x100(&self) -> u32 {
        if self.denim_slab_kib == 0 || self.denim_uncompressed_kib == 0 {
            return 100;
        }
        let ratio = ((self.denim_uncompressed_kib as u128) * 100) / (self.denim_slab_kib as u128);
        ratio.min(u32::MAX as u128) as u32
    }

    /// True if total physical resident memory exceeds the declared `ram_cap_mib`.
    pub fn exceeds_cap(&self) -> bool {
        self.total_resident_kib() > ((self.ram_cap_mib as u64) << 10)
    }

    /// Execute a `Denim` clock-hand cold-page sweep according to `self.policy`.
    /// Returns the number of KiB newly reclaimed.
    pub fn sweep_denim(&mut self) -> u64 {
        self.sweep_count = self.sweep_count.saturating_add(1);
        let before = self.total_resident_kib();
        let logical = self.logical_total_kib();
        if logical == 0 {
            return 0;
        }

        let (cold_pct, ratio_x100) = match self.policy {
            DenimPolicy::Pinned => {
                // Pinned engines keep all pages uncompressed.
                self.active_working_set_kib = logical;
                self.denim_uncompressed_kib = 0;
                self.denim_slab_kib = 0;
                self.zero_pages = 0;
                self.fill_pages = 0;
                self.lz4_pages = 0;
                return 0;
            }
            DenimPolicy::Standard => (55u128, 320u128),
            DenimPolicy::AggressiveIdle => (75u128, 420u128),
            DenimPolicy::DeepFreeze => (88u128, 450u128),
        };

        let cold_kib = (((logical as u128) * cold_pct) / 100) as u64;
        let active_kib = logical.saturating_sub(cold_kib);
        let slab_kib = if cold_kib == 0 {
            0
        } else {
            ((((cold_kib as u128) * 100) / ratio_x100) as u64)
                .max(4)
                .min(cold_kib)
        };
        let total_cold_pages = cold_kib >> 2;
        let zero_pages = total_cold_pages / 5;
        let fill_pages = total_cold_pages / 10;
        let lz4_pages = total_cold_pages.saturating_sub(zero_pages.saturating_add(fill_pages));

        self.active_working_set_kib = active_kib;
        self.denim_uncompressed_kib = cold_kib;
        self.denim_slab_kib = slab_kib;
        self.zero_pages = zero_pages;
        self.fill_pages = fill_pages;
        self.lz4_pages = lz4_pages;

        before.saturating_sub(self.total_resident_kib())
    }
}

/// Host-level hardware & OS telemetry summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTelemetry {
    pub hostname: String,
    pub uptime_secs: u64,
    pub cpu_cores: u16,
    /// CPU utilization in tenths of a percent (`34` = `3.4%`).
    pub cpu_usage_pct_x10: u16,
    /// In-stack WireGuard (`sex-wg` in `sexnet`) CPU usage in tenths of a percent.
    pub vpn_cpu_pct_x10: u16,
    pub ram_total_mib: u32,
    pub swap_total_mib: u32,
    pub swap_used_mib: u32,
    /// 1m / 5m / 15m load averages multiplied by 100.
    pub load_avg_x100: [u32; 3],
    pub disks: Vec<DiskSmartInfo>,
}

/// `collar` capability grant audit entry for one engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollarAuditEntry {
    pub engine: String,
    pub pku_key: u8,
    /// Always `false` (`runtime_mint=0`) under SexOS capability sealing.
    pub runtime_mint: bool,
    pub capabilities: Vec<String>,
    pub vpn_egress: Option<String>,
    pub kill_switch: KillSwitchMode,
    pub dns_leak_guard: bool,
    pub audit_ok: bool,
    pub warnings: Vec<String>,
}

/// Aggregated `sexnet/vpn_policy.rs` kill-switch status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VpnPolicyStatus {
    pub active_egress_region: Option<String>,
    pub strict_engines: Vec<String>,
    pub dns_leak_guard_enabled: bool,
    pub blocked_leaks: u64,
    pub wg_rx_mib: u64,
    pub wg_tx_mib: u64,
}

/// Aggregate Denim + RAM summary across all engines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenimSummary {
    pub active_working_set_kib: u64,
    pub denim_uncompressed_kib: u64,
    pub denim_slab_kib: u64,
    pub total_resident_kib: u64,
    pub total_saved_kib: u64,
    pub aggregate_ratio_x100: u32,
}

/// Telemetry collector holding host stats, per-engine memory/Denim stats, and VPN counters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TelemetryStore {
    pub host: HostTelemetry,
    pub engines: BTreeMap<String, EngineMemoryStats>,
    pub blocked_leaks: u64,
    pub wg_rx_mib: u64,
    pub wg_tx_mib: u64,
}

impl TelemetryStore {
    /// Build realistic baseline telemetry aligned with `manifest` (including
    /// `zima` and `narwal` budgets from the SexOS Server Edition architecture).
    pub fn from_manifest(manifest: &ServerManifest) -> Self {
        let (cpu_cores, cpu_usage_pct_x10, vpn_cpu_pct_x10, load_avg_x100, disks, rx, tx) =
            match manifest.server.profile {
                ServerProfile::Nas => (
                    12,
                    42,
                    26, // <4% VPN CPU vs 18.6% Linux tailscaled
                    [28, 34, 31],
                    vec![
                        DiskSmartInfo {
                            device: String::from("/dev/nvme0n1"),
                            model: String::from("Samsung 990 PRO 2TB"),
                            protocol: DiskProtocol::Nvme,
                            capacity_gib: 1_863,
                            used_gib: 412,
                            temp_c: 38,
                            wear_pct: 2,
                            smart_healthy: true,
                        },
                        DiskSmartInfo {
                            device: String::from("/dev/sda"),
                            model: String::from("Seagate Exos X20 19TB (SEXFS2)"),
                            protocol: DiskProtocol::SexFs2,
                            capacity_gib: 18_626,
                            used_gib: 11_420,
                            temp_c: 34,
                            wear_pct: 4,
                            smart_healthy: true,
                        },
                        DiskSmartInfo {
                            device: String::from("/dev/sdb"),
                            model: String::from("Seagate Exos X20 19TB (SEXFS2)"),
                            protocol: DiskProtocol::SexFs2,
                            capacity_gib: 18_626,
                            used_gib: 11_420,
                            temp_c: 35,
                            wear_pct: 4,
                            smart_healthy: true,
                        },
                    ],
                    328_410,
                    94_215,
                ),
                ServerProfile::Vps => (
                    4,
                    68,
                    19,
                    [42, 39, 36],
                    vec![DiskSmartInfo {
                        device: String::from("/dev/vda"),
                        model: String::from("VirtIO NVMe Root (SEXFS2 CoW)"),
                        protocol: DiskProtocol::SexFs2,
                        capacity_gib: 240,
                        used_gib: 64,
                        temp_c: 31,
                        wear_pct: 1,
                        smart_healthy: true,
                    }],
                    512_900,
                    487_320,
                ),
                _ => (
                    4,
                    25,
                    10,
                    [15, 18, 16],
                    vec![DiskSmartInfo {
                        device: String::from("/dev/nvme0n1"),
                        model: String::from("SexOS System Volume (SEXFS2)"),
                        protocol: DiskProtocol::SexFs2,
                        capacity_gib: 512,
                        used_gib: 48,
                        temp_c: 33,
                        wear_pct: 1,
                        smart_healthy: true,
                    }],
                    12_400,
                    8_100,
                ),
            };

        let host = HostTelemetry {
            hostname: manifest.server.hostname.clone(),
            uptime_secs: 86_400 * 7 + 4_320,
            cpu_cores,
            cpu_usage_pct_x10,
            vpn_cpu_pct_x10,
            ram_total_mib: manifest.server.ram_total_mib,
            swap_total_mib: manifest.server.swap_total_mib,
            swap_used_mib: 0,
            load_avg_x100,
            disks,
        };

        let mut engines = BTreeMap::new();
        for eng in &manifest.engines {
            let stats = baseline_engine_memory(
                &eng.name,
                eng.enabled,
                eng.denim_policy,
                eng.ram_cap_mib,
                manifest.server.profile,
            );
            engines.insert(eng.name.clone(), stats);
        }

        Self {
            host,
            engines,
            blocked_leaks: 0,
            wg_rx_mib: rx,
            wg_tx_mib: tx,
        }
    }

    /// Aggregate Denim & RAM usage across all engines.
    pub fn denim_summary(&self) -> DenimSummary {
        let mut active = 0u64;
        let mut uncomp = 0u64;
        let mut slab = 0u64;
        for st in self.engines.values() {
            active = active.saturating_add(st.active_working_set_kib);
            uncomp = uncomp.saturating_add(st.denim_uncompressed_kib);
            slab = slab.saturating_add(st.denim_slab_kib);
        }
        let ratio = if slab == 0 || uncomp == 0 {
            100
        } else {
            (((uncomp as u128) * 100) / (slab as u128)).min(u32::MAX as u128) as u32
        };
        DenimSummary {
            active_working_set_kib: active,
            denim_uncompressed_kib: uncomp,
            denim_slab_kib: slab,
            total_resident_kib: active.saturating_add(slab),
            total_saved_kib: uncomp.saturating_sub(slab),
            aggregate_ratio_x100: ratio,
        }
    }

    /// Audit `collar` capability grants and VPN kill-switch compliance for all engines.
    pub fn audit_collar(&self, manifest: &ServerManifest) -> Vec<CollarAuditEntry> {
        let mut entries = Vec::with_capacity(manifest.engines.len());
        for eng in &manifest.engines {
            let mut warnings = Vec::new();
            if eng.vpn_egress.is_some() && eng.kill_switch != KillSwitchMode::Strict {
                warnings.push(format!(
                    "engine '{}' has vpn_egress '{}' but kill_switch is '{}' (expected 'strict')",
                    eng.name,
                    eng.vpn_egress.as_deref().unwrap_or(""),
                    eng.kill_switch.as_str()
                ));
            }
            if eng.vpn_egress.is_some() && !eng.dns_leak_guard {
                warnings.push(format!(
                    "engine '{}' has vpn_egress without dns_leak_guard enabled",
                    eng.name
                ));
            }
            if eng.caps.iter().any(|c| c == "+all" || c == "+root") {
                warnings.push(format!(
                    "engine '{}' requests overly broad capability",
                    eng.name
                ));
            }
            entries.push(CollarAuditEntry {
                engine: eng.name.clone(),
                pku_key: eng.pku_key,
                runtime_mint: false,
                capabilities: eng.caps.clone(),
                vpn_egress: eng.vpn_egress.clone(),
                kill_switch: eng.kill_switch,
                dns_leak_guard: eng.dns_leak_guard,
                audit_ok: warnings.is_empty(),
                warnings,
            });
        }
        entries
    }

    /// Summarize `sexnet/vpn_policy.rs` kill-switch enforcement across engines.
    pub fn vpn_policy_status(&self, manifest: &ServerManifest) -> VpnPolicyStatus {
        let mut strict_engines = Vec::new();
        let mut active_region = None;
        let mut dns_guard = true;

        for eng in &manifest.engines {
            if eng.vpn_egress.is_some() {
                if active_region.is_none() {
                    active_region = eng.vpn_egress.clone();
                }
                if !eng.dns_leak_guard {
                    dns_guard = false;
                }
            }
            if eng.kill_switch == KillSwitchMode::Strict {
                strict_engines.push(eng.name.clone());
            }
        }

        VpnPolicyStatus {
            active_egress_region: active_region,
            strict_engines,
            dns_leak_guard_enabled: dns_guard,
            blocked_leaks: self.blocked_leaks,
            wg_rx_mib: self.wg_rx_mib,
            wg_tx_mib: self.wg_tx_mib,
        }
    }

    /// Update an engine's memory stats to zero when stopped, or restore baseline when started.
    pub fn set_engine_running(&mut self, name: &str, running: bool, profile: ServerProfile) {
        if let Some(st) = self.engines.get_mut(name) {
            if !running {
                st.active_working_set_kib = 0;
                st.denim_uncompressed_kib = 0;
                st.denim_slab_kib = 0;
                st.zero_pages = 0;
                st.fill_pages = 0;
                st.lz4_pages = 0;
            } else if st.total_resident_kib() == 0 {
                *st = baseline_engine_memory(name, true, st.policy, st.ram_cap_mib, profile);
            }
        }
    }
}

fn baseline_engine_memory(
    name: &str,
    enabled: bool,
    policy: DenimPolicy,
    ram_cap_mib: u32,
    profile: ServerProfile,
) -> EngineMemoryStats {
    if !enabled {
        return EngineMemoryStats {
            engine: name.to_string(),
            policy,
            ram_cap_mib,
            active_working_set_kib: 0,
            denim_uncompressed_kib: 0,
            denim_slab_kib: 0,
            zero_pages: 0,
            fill_pages: 0,
            lz4_pages: 0,
            sweep_count: 0,
        };
    }

    // Logical baseline KiB grounded in server_edition_engines_report.md §2.2
    let logical_kib: u64 = match (name, profile) {
        ("sex-edge", ServerProfile::Vps) => 54 * 1024,
        ("sex-edge", _) => 32 * 1024,
        ("sex-ops", _) => 14 * 1024,
        ("sex-vault", ServerProfile::Nas) => 54 * 1024,
        ("sex-vault", _) => 46 * 1024,
        ("sex-media-srv", _) => 66 * 1024,
        ("sex-acquire", ServerProfile::Vps) => 46 * 1024,
        ("sex-acquire", _) => 36 * 1024,
        ("sex-agent", _) => 18 * 1024,
        ("sex-comms", _) => 28 * 1024,
        ("drag-vmm", ServerProfile::Vps) => 590 * 1024,
        ("drag-vmm", _) => 220 * 1024,
        _ => 16 * 1024,
    };

    let mut stats = EngineMemoryStats {
        engine: name.to_string(),
        policy,
        ram_cap_mib,
        active_working_set_kib: logical_kib,
        denim_uncompressed_kib: 0,
        denim_slab_kib: 0,
        zero_pages: 0,
        fill_pages: 0,
        lz4_pages: 0,
        sweep_count: 0,
    };
    if policy != DenimPolicy::Pinned {
        stats.sweep_denim();
    }
    stats
}
