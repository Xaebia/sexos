// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Every-driver restartability audit matrix for SexOS services and drivers.
//!
//! Grounds every service/driver entry in the real kernel capture list
//! (`kernel/src/init.rs`, `kernel/src/service_restart.rs`) and the ring-3
//! server implementations under `servers/*` and `apps/sexdrive`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::config::{ServiceKind, ServiceTable};

/// Restartability profile for one SexOS system service or device driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestartCapability {
    pub name: &'static str,
    pub pd_id: u32,
    /// Captured in `kernel/src/service_restart.rs` (`SERVICE` table, `SERVICES = 13`).
    pub kernel_captured: bool,
    /// Kernel performs PCI quiesce, IOMMU revoke, and FLR reset before restart.
    pub flr_device_reset: bool,
    /// Kernel synthesizes `PEER_RESTARTED` for callers whose in-flight call was interrupted.
    pub answers_every_call: bool,
    /// Service retains session/ledger pages across restarts via `SYS_CRASH_LOG OP_KEEP`.
    pub uses_op_keep: bool,
    /// Service fences clients/leases with `self_epoch()`, `restarts()`, or epoch-seeded handles.
    pub epoch_fenced: bool,
    /// Safe to hot-restart in place without wedging the desktop or losing invariants.
    pub hot_restartable: bool,
    /// Exact architectural notes or reason if not safely hot-restartable.
    pub notes: &'static str,
}

/// Complete audit matrix for all SexOS drivers and system services.
pub const DRIVER_RESTART_MATRIX: &[RestartCapability] = &[
    RestartCapability {
        name: "sexdisplay",
        pd_id: 1,
        kernel_captured: true,
        flr_device_reset: false,
        answers_every_call: false,
        uses_op_keep: true,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "Skips FLR to preserve firmware scanout; cascades restart on silk-shell restart; restricted.rs uses OP_KEEP and self_epoch fences capture.",
    },
    RestartCapability {
        name: "sexdrive",
        pd_id: 2,
        kernel_captured: true,
        flr_device_reset: true,
        answers_every_call: true,
        uses_op_keep: false,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "FLR + IOMMU revoke on restart; answers in-flight callers with PEER_RESTARTED; re-probes NVMe/AHCI/virtio-blk.",
    },
    RestartCapability {
        name: "silk-shell",
        pd_id: 3,
        kernel_captured: true,
        flr_device_reset: false,
        answers_every_call: false,
        uses_op_keep: true,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "Retains session via OP_KEEP, adopts running apps, re-registers WM, cascades sexdisplay restart.",
    },
    RestartCapability {
        name: "sexinput",
        pd_id: 4,
        kernel_captured: true,
        flr_device_reset: false,
        answers_every_call: false,
        uses_op_keep: false,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "Checks crash_log::restarts() > 0 to bypass one-shot startup_inbox wait; re-arms PS/2 & touchpad.",
    },
    RestartCapability {
        name: "sexusb",
        pd_id: 5,
        kernel_captured: true,
        flr_device_reset: true,
        answers_every_call: true,
        uses_op_keep: false,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "FLR + IOMMU revoke; answers in-flight callers with PEER_RESTARTED; re-initializes xHCI & shared routes.",
    },
    RestartCapability {
        name: "silkbar",
        pd_id: 6,
        kernel_captured: false,
        flr_device_reset: false,
        answers_every_call: false,
        uses_op_keep: false,
        epoch_fenced: false,
        hot_restartable: false,
        notes: "NOT hot-restartable: omitted from kernel service_restart::capture (SERVICES=13) and blocks unconditionally on one-shot startup_inbox.wait_for_display().",
    },
    RestartCapability {
        name: "sexbell",
        pd_id: 10,
        kernel_captured: true,
        flr_device_reset: true,
        answers_every_call: false,
        uses_op_keep: true,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "FLR on HDA codec; skips boot paging_probe when restarts() > 0; self_epoch + OP_KEEP for restricted provider.",
    },
    RestartCapability {
        name: "sexfiles",
        pd_id: 11,
        kernel_captured: true,
        flr_device_reset: false,
        answers_every_call: false,
        uses_op_keep: true,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "OP_KEEP recording journal; epoch_seed(restarts, ticks) invalidates stale client FDs across restarts.",
    },
    RestartCapability {
        name: "sexnet",
        pd_id: 13,
        kernel_captured: true,
        flr_device_reset: true,
        answers_every_call: false,
        uses_op_keep: true,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "FLR + IOMMU revoke; self_epoch + OP_KEEP for restricted provider; re-initializes NIC/Wi-Fi.",
    },
    RestartCapability {
        name: "sexacpi",
        pd_id: 50,
        kernel_captured: true,
        flr_device_reset: false,
        answers_every_call: false,
        uses_op_keep: false,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "Idempotent FW_INVENTORY/FW_IDLE/FW_SENSORS syscalls on restart; AML panic parks safely with AML set aside.",
    },
    RestartCapability {
        name: "denim",
        pd_id: 51,
        kernel_captured: true,
        flr_device_reset: false,
        answers_every_call: false,
        uses_op_keep: false,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "Kernel reclaims old store arena on restart; store.keep() is internal LZ page packing, not SYS_CRASH_LOG OP_KEEP.",
    },
    RestartCapability {
        name: "cufflinks",
        pd_id: 52,
        kernel_captured: true,
        flr_device_reset: false,
        answers_every_call: false,
        uses_op_keep: false,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "Re-attaches bt_hci/bt_audio/bt_ui regions and reloads bonds; active Bluetooth ACL/SCO links drop until reconnect.",
    },
    RestartCapability {
        name: "sexgpu-nv",
        pd_id: 53,
        kernel_captured: true,
        flr_device_reset: false,
        answers_every_call: false,
        uses_op_keep: false,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "Re-claims GPU lease after power-broker D3cold cycle on dirty fault; diagnostic fresh_vas build enforces epoch == 1.",
    },
    RestartCapability {
        name: "saddle",
        pd_id: 54,
        kernel_captured: true,
        flr_device_reset: true,
        answers_every_call: false,
        uses_op_keep: false,
        epoch_fenced: true,
        hot_restartable: true,
        notes: "FLR + IOMMU revoke; re-claims parked Harness device leases at new generation.",
    },
];

/// Look up restart capability metadata by service name.
pub fn capability_for(name: &str) -> Option<&'static RestartCapability> {
    DRIVER_RESTART_MATRIX.iter().find(|c| c.name == name)
}

/// Iterator over all drivers/services that are safely hot-restartable.
pub fn restartable_drivers() -> impl Iterator<Item = &'static RestartCapability> {
    DRIVER_RESTART_MATRIX.iter().filter(|c| c.hot_restartable)
}

/// Iterator over drivers/services that are NOT safely hot-restartable yet.
pub fn non_restartable_drivers() -> impl Iterator<Item = &'static RestartCapability> {
    DRIVER_RESTART_MATRIX.iter().filter(|c| !c.hot_restartable)
}

/// Audit result comparing a [`ServiceTable`] against [`DRIVER_RESTART_MATRIX`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixGap {
    pub service: String,
    pub reason: String,
}

/// Audits every enabled [`ServiceKind::Service`] entry in `table` against the matrix.
pub fn audit_table(table: &ServiceTable) -> Vec<MatrixGap> {
    let mut gaps = Vec::new();
    for entry in table.enabled_entries() {
        if entry.kind != ServiceKind::Service {
            continue;
        }
        match capability_for(&entry.name) {
            None => gaps.push(MatrixGap {
                service: entry.name.clone(),
                reason: "enabled service missing from DRIVER_RESTART_MATRIX".into(),
            }),
            Some(cap) if !cap.hot_restartable => gaps.push(MatrixGap {
                service: entry.name.clone(),
                reason: format!("not hot-restartable: {}", cap.notes),
            }),
            Some(_) => {}
        }
    }
    gaps
}

/// Format a human-readable driver restartability matrix report.
pub fn format_matrix_report(table: &ServiceTable) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<13} {:<4} {:<8} {:<5} {:<7} {:<5} {:<11} {}\n",
        "SERVICE", "PD", "CAPTURED", "FLR", "KEEP", "EPOCH", "RESTARTABLE", "NOTES"
    ));
    for cap in DRIVER_RESTART_MATRIX {
        out.push_str(&format!(
            "{:<13} {:<4} {:<8} {:<5} {:<7} {:<5} {:<11} {}\n",
            cap.name,
            cap.pd_id,
            if cap.kernel_captured { "yes" } else { "no" },
            if cap.flr_device_reset { "yes" } else { "no" },
            if cap.uses_op_keep { "yes" } else { "no" },
            if cap.epoch_fenced { "yes" } else { "no" },
            if cap.hot_restartable { "yes" } else { "NO" },
            cap.notes,
        ));
    }
    let gaps = audit_table(table);
    if !gaps.is_empty() {
        out.push_str("\nAudit caveats:\n");
        for g in gaps {
            out.push_str(&format!("  - {}: {}\n", g.service, g.reason));
        }
    }
    out
}
