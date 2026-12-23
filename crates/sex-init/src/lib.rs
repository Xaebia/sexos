// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `sex-init`: Runit-style declarative init supervisor, parallel boot-wave DAG
//! planner, and automated `sv doctor` / `sv fix` repair engine for SexOS.
//!
//! Philosophy: zero systemd blackbox. Every boot service and login startup app
//! lives in a single plain-text, human-readable manifest at [`SV_CONFIG_PATH`]
//! (`/system/sv.cfg`), one line per entry:
//!
//! ```text
//! name kind=<service|app> enabled=<1|0> restart=<always|on-failure|never> after=<deps> max_restarts=<N> backoff_ms=<M>
//! ```
//!
//! Because SexOS runs on a capability-sealed microkernel, `sex-init` is pure
//! `#![no_std]` + `alloc` with zero host or syscall dependencies: the kernel,
//! `silk-shell`, `spindle`, and host tests all share the exact same parser,
//! dependency validator, crash-loop backoff supervisor, and auto-repair engine.

#![no_std]

extern crate alloc;

pub mod cli;
pub mod config;
pub mod dag;
pub mod doctor;
pub mod restart_matrix;
pub mod soak_gate;
pub mod supervisor;

/// Canonical path of the declarative runit-style service & startup manifest.
pub const SV_CONFIG_PATH: &str = "/system/sv.cfg";

/// Critical boot services that must remain enabled so the desktop and storage
/// stack cannot be bricked by an accidental `sv disable` or corrupted config.
pub const CRITICAL_BOOT_SERVICES: &[&str] = &[
    "sexdisplay",
    "sexfiles",
    "sexdrive",
    "silk-shell",
];

/// Legacy BOOT text-app placeholders that are kept dormant on a quiet physical
/// desktop (`display_boot::quiet_desktop()`), where their modern program-store
/// counterparts run on demand instead.
pub const LEGACY_PLACEHOLDER_APPS: &[&str] = &[
    "quil",
    "linen",
    "kaleidoscope",
];

/// Returns `true` if `name` is a critical boot service.
pub fn is_critical_service(name: &str) -> bool {
    CRITICAL_BOOT_SERVICES.contains(&name)
}

/// Returns `true` if `name` is a legacy BOOT placeholder app.
pub fn is_legacy_placeholder(name: &str) -> bool {
    LEGACY_PLACEHOLDER_APPS.contains(&name)
}

pub use cli::{execute, parse_command, SvCommand, SvError};
pub use config::{
    default_sexos_table, ParseError, ParseWarning, RestartPolicy, ServiceEntry, ServiceKind,
    ServiceTable,
};
pub use dag::{plan_boot_waves, validate_table, BootPlan, BootWave, ValidationError};
pub use doctor::{Diagnostic, Doctor, DoctorReport, IssueKind, RepairAction, Severity};
pub use restart_matrix::{
    audit_table, capability_for, format_matrix_report, non_restartable_drivers,
    restartable_drivers, MatrixGap, RestartCapability, DRIVER_RESTART_MATRIX,
};
pub use soak_gate::{
    LeakGate, LeakMetric, LeakReport, LeakSample, LeakThresholds, LeakViolation, MetricTrend,
};
pub use supervisor::{
    RuntimeRecord, ServiceState, Supervisor, SupervisorAction, DEFAULT_BACKOFF_MS,
    HEALTHY_UPTIME_RESET_MS, MAX_BACKOFF_MS,
};
