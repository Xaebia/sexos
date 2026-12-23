// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Human-friendly `sv` CLI command parser, executor, and tabular formatter.
//!
//! Supported commands:
//! - `sv status [name]`
//! - `sv enable <name>`
//! - `sv disable <name> [--force]`
//! - `sv up <name>`
//! - `sv down <name> [--force]`
//! - `sv restart <name>`
//! - `sv boot-plan`
//! - `sv doctor`
//! - `sv fix`
//! - `sv matrix`
//! - `sv config`

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::config::ServiceTable;
use crate::dag::validate_table;
use crate::doctor::Doctor;
use crate::supervisor::{ServiceState, Supervisor};
use crate::is_critical_service;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SvCommand {
    Status { name: Option<String> },
    Enable { name: String },
    Disable { name: String, force: bool },
    Up { name: String },
    Down { name: String, force: bool },
    Restart { name: String },
    BootPlan,
    Doctor,
    Fix,
    Matrix,
    Config,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SvError {
    Usage(String),
    NotFound(String),
    ProtectedCriticalService(String),
    InvalidBootPlan(String),
}

impl fmt::Display for SvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SvError::Usage(msg) => write!(f, "usage: {}", msg),
            SvError::NotFound(name) => write!(f, "service or app '{}' not found in /system/sv.cfg", name),
            SvError::ProtectedCriticalService(name) => write!(
                f,
                "refusing to stop/disable critical boot service '{}' (pass --force to override)",
                name
            ),
            SvError::InvalidBootPlan(msg) => write!(f, "boot-plan invalid:\n{}", msg),
        }
    }
}

/// Parse a command line (with or without leading `sv`) into an [`SvCommand`].
pub fn parse_command(input: &str) -> Result<SvCommand, SvError> {
    let mut parts: Vec<&str> = input.split_whitespace().collect();
    if parts.first().copied() == Some("sv") {
        parts.remove(0);
    }
    let Some(&sub) = parts.first() else {
        return Err(SvError::Usage(
            "sv <status|enable|disable|up|down|restart|boot-plan|doctor|fix|matrix|config> [name]".to_string(),
        ));
    };

    let force = parts.iter().any(|&p| p == "--force" || p == "-f");
    let positional: Vec<&str> = parts[1..]
        .iter()
        .copied()
        .filter(|p| !p.starts_with('-'))
        .collect();

    match sub {
        "status" | "st" => Ok(SvCommand::Status {
            name: positional.first().map(|s| (*s).to_string()),
        }),
        "enable" => {
            let name = positional
                .first()
                .ok_or_else(|| SvError::Usage("sv enable <name>".to_string()))?;
            Ok(SvCommand::Enable {
                name: (*name).to_string(),
            })
        }
        "disable" => {
            let name = positional
                .first()
                .ok_or_else(|| SvError::Usage("sv disable <name> [--force]".to_string()))?;
            Ok(SvCommand::Disable {
                name: (*name).to_string(),
                force,
            })
        }
        "up" | "start" => {
            let name = positional
                .first()
                .ok_or_else(|| SvError::Usage("sv up <name>".to_string()))?;
            Ok(SvCommand::Up {
                name: (*name).to_string(),
            })
        }
        "down" | "stop" => {
            let name = positional
                .first()
                .ok_or_else(|| SvError::Usage("sv down <name> [--force]".to_string()))?;
            Ok(SvCommand::Down {
                name: (*name).to_string(),
                force,
            })
        }
        "restart" => {
            let name = positional
                .first()
                .ok_or_else(|| SvError::Usage("sv restart <name>".to_string()))?;
            Ok(SvCommand::Restart {
                name: (*name).to_string(),
            })
        }
        "boot-plan" | "plan" => Ok(SvCommand::BootPlan),
        "doctor" | "check" => Ok(SvCommand::Doctor),
        "fix" | "repair" => Ok(SvCommand::Fix),
        "matrix" | "restart-matrix" => Ok(SvCommand::Matrix),
        "config" | "dump" => Ok(SvCommand::Config),
        other => Err(SvError::Usage(format!(
            "unknown subcommand '{}' (expected status|enable|disable|up|down|restart|boot-plan|doctor|fix|matrix|config)",
            other
        ))),
    }
}

/// Execute an [`SvCommand`] against `table` and `supervisor`, returning formatted output.
pub fn execute(
    table: &mut ServiceTable,
    supervisor: &mut Supervisor,
    cmd: SvCommand,
    now_ms: u64,
    quiet_desktop: bool,
) -> Result<String, SvError> {
    match cmd {
        SvCommand::Status { name } => {
            if let Some(ref target) = name {
                if !table.contains(target) {
                    return Err(SvError::NotFound(target.clone()));
                }
            }
            Ok(format_status_table(table, supervisor, name.as_deref(), now_ms))
        }
        SvCommand::Enable { name } => {
            if !table.set_enabled(&name, true) {
                return Err(SvError::NotFound(name));
            }
            supervisor.sync_from_table(table);
            Ok(format!("enabled '{}' in /system/sv.cfg\n", name))
        }
        SvCommand::Disable { name, force } => {
            if !table.contains(&name) {
                return Err(SvError::NotFound(name));
            }
            if is_critical_service(&name) && !force {
                return Err(SvError::ProtectedCriticalService(name));
            }
            table.set_enabled(&name, false);
            Ok(format!("disabled '{}' in /system/sv.cfg\n", name))
        }
        SvCommand::Up { name } => {
            if !table.contains(&name) {
                return Err(SvError::NotFound(name));
            }
            supervisor.request_up(&name);
            Ok(format!("ok: starting '{}'\n", name))
        }
        SvCommand::Down { name, force } => {
            if !table.contains(&name) {
                return Err(SvError::NotFound(name));
            }
            if is_critical_service(&name) && !force {
                return Err(SvError::ProtectedCriticalService(name));
            }
            supervisor.request_down(&name);
            Ok(format!("ok: stopped '{}'\n", name))
        }
        SvCommand::Restart { name } => {
            if !table.contains(&name) {
                return Err(SvError::NotFound(name));
            }
            supervisor.request_restart(&name);
            Ok(format!("ok: restarting '{}'\n", name))
        }
        SvCommand::BootPlan => match validate_table(table) {
            Ok(plan) => Ok(plan.format_plan()),
            Err(errs) => {
                let mut msg = String::new();
                for e in errs {
                    msg.push_str(&format!("  - {}\n", e));
                }
                Err(SvError::InvalidBootPlan(msg))
            }
        },
        SvCommand::Doctor => {
            let report = Doctor::diagnose(table, supervisor, quiet_desktop);
            Ok(report.format_diagnostics())
        }
        SvCommand::Fix => {
            let report = Doctor::fix(table, supervisor, quiet_desktop);
            Ok(report.format_repairs())
        }
        SvCommand::Matrix => Ok(crate::restart_matrix::format_matrix_report(table)),
        SvCommand::Config => Ok(table.to_cfg_string()),
    }
}

/// Format a clean runit-inspired tabular status view.
pub fn format_status_table(
    table: &ServiceTable,
    supervisor: &Supervisor,
    filter: Option<&str>,
    now_ms: u64,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<15} {:<8} {:<8} {:<12} {:<6} {:<10} {:<8} {}\n",
        "NAME", "KIND", "ENABLED", "STATE", "PD", "UPTIME", "RESTARTS", "AFTER"
    ));
    out.push_str(&format!(
        "{:<15} {:<8} {:<8} {:<12} {:<6} {:<10} {:<8} {}\n",
        "----", "----", "-------", "-----", "--", "------", "--------", "-----"
    ));

    for entry in &table.entries {
        if let Some(f) = filter {
            if entry.name != f {
                continue;
            }
        }
        let rec = supervisor.record(&entry.name);
        let state_str = match rec.map(|r| &r.state) {
            Some(s) => s.short_label(),
            None if entry.enabled => "down",
            None => "dormant",
        };
        let pd_str = match rec.and_then(|r| r.pd_id) {
            Some(pd) => format!("{}", pd),
            None => "-".to_string(),
        };
        let uptime_str = match rec {
            Some(r) if matches!(r.state, ServiceState::Running) => {
                format_uptime(r.uptime_ms(now_ms))
            }
            _ => "-".to_string(),
        };
        let restarts = rec.map(|r| r.total_restarts).unwrap_or(0);
        let after_str = if entry.after.is_empty() {
            "-".to_string()
        } else {
            entry.after.join(",")
        };
        out.push_str(&format!(
            "{:<15} {:<8} {:<8} {:<12} {:<6} {:<10} {:<8} {}\n",
            entry.name,
            entry.kind.as_str(),
            if entry.enabled { "yes" } else { "no" },
            state_str,
            pd_str,
            uptime_str,
            restarts,
            after_str,
        ));
    }

    out
}

fn format_uptime(ms: u64) -> String {
    let secs = ms / 1000;
    if secs < 60 {
        format!("{}s", secs)
    } else if secs < 3600 {
        format!("{}m{}s", secs / 60, secs % 60)
    } else {
        format!("{}h{}m", secs / 3600, (secs % 3600) / 60)
    }
}
