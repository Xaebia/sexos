// SPDX-License-Identifier: GPL-3.0-only
//! Headless `sexgate` SSH / Serial Command Shell (`sv status`, `sv boot-plan`,
//! `sv enable/disable`, `sv denim`, `sv doctor`, `sv fix`, `sv snapshot`,
//! `sv routes`, `sv collar`, `sv preset zima|narwal`).

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::manifest::DenimPolicy;
use crate::supervisor::{EngineState, FindingSeverity, OpsWorkspace};

/// Result of executing one interactive or CLI `sv` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    pub ok: bool,
    pub exit_requested: bool,
    pub text: String,
}

impl CommandOutput {
    pub fn ok(text: String) -> Self {
        Self {
            ok: true,
            exit_requested: false,
            text,
        }
    }

    pub fn err(text: String) -> Self {
        Self {
            ok: false,
            exit_requested: false,
            text,
        }
    }
}

/// ANSI styling helper that gracefully becomes a no-op when `color == false`.
struct Style {
    color: bool,
}

impl Style {
    fn paint(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{}m{}\x1b[0m", code, text)
        } else {
            text.to_string()
        }
    }
    fn bold(&self, text: &str) -> String {
        self.paint("1", text)
    }
    fn green(&self, text: &str) -> String {
        self.paint("32", text)
    }
    fn yellow(&self, text: &str) -> String {
        self.paint("33", text)
    }
    fn red(&self, text: &str) -> String {
        self.paint("31", text)
    }
    fn cyan(&self, text: &str) -> String {
        self.paint("36", text)
    }
    fn magenta(&self, text: &str) -> String {
        self.paint("35", text)
    }
}

/// Parse and execute a `sexgate` SSH / serial `sv` command against `ws`.
pub fn execute_command(
    ws: &mut OpsWorkspace,
    line: &str,
    now_ms: u64,
    color: bool,
) -> CommandOutput {
    let st = Style { color };
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return CommandOutput::ok(String::new());
    }

    // Allow optional leading "sv" prefix so both `sv status` and `status` work.
    let args: &[&str] = if tokens[0] == "sv" {
        &tokens[1..]
    } else {
        &tokens[..]
    };

    if args.is_empty() {
        return CommandOutput::ok(render_help(&st));
    }

    match args[0] {
        "help" | "-h" | "--help" => CommandOutput::ok(render_help(&st)),
        "quit" | "exit" => CommandOutput {
            ok: true,
            exit_requested: true,
            text: String::from("Closing sex-ops shell.\n"),
        },
        "status" => CommandOutput::ok(render_status(ws, &st)),
        "boot-plan" | "plan" => match ws.boot_plan() {
            Ok(waves) => CommandOutput::ok(render_boot_plan(&waves, &st)),
            Err(e) => CommandOutput::err(format!("boot-plan error: {}\n", e)),
        },
        "enable" => match args.get(1) {
            Some(&eng) => match ws.enable_engine(eng, now_ms) {
                Ok(()) => CommandOutput::ok(format!("Enabled and started engine '{}'.\n", eng)),
                Err(e) => CommandOutput::err(format!("enable error: {}\n", e)),
            },
            None => CommandOutput::err(String::from("usage: sv enable <engine>\n")),
        },
        "disable" => match args.get(1) {
            Some(&eng) => match ws.disable_engine(eng, now_ms) {
                Ok(()) => CommandOutput::ok(format!("Disabled and stopped engine '{}'.\n", eng)),
                Err(e) => CommandOutput::err(format!("disable error: {}\n", e)),
            },
            None => CommandOutput::err(String::from("usage: sv disable <engine>\n")),
        },
        "start" => match args.get(1) {
            Some(&eng) => match ws.start_engine(eng, now_ms) {
                Ok(()) => {
                    let _ = ws.report_health(eng, true, "started via sv CLI", now_ms);
                    CommandOutput::ok(format!("Started engine '{}'.\n", eng))
                }
                Err(e) => CommandOutput::err(format!("start error: {}\n", e)),
            },
            None => CommandOutput::err(String::from("usage: sv start <engine>\n")),
        },
        "stop" => match args.get(1) {
            Some(&eng) => match ws.stop_engine(eng, now_ms) {
                Ok(()) => CommandOutput::ok(format!("Stopped engine '{}'.\n", eng)),
                Err(e) => CommandOutput::err(format!("stop error: {}\n", e)),
            },
            None => CommandOutput::err(String::from("usage: sv stop <engine>\n")),
        },
        "restart" => match args.get(1) {
            Some(&eng) => match ws.restart_engine(eng, now_ms) {
                Ok(()) => CommandOutput::ok(format!("Restarted engine '{}'.\n", eng)),
                Err(e) => CommandOutput::err(format!("restart error: {}\n", e)),
            },
            None => CommandOutput::err(String::from("usage: sv restart <engine>\n")),
        },
        "denim" => match args.get(1).copied() {
            None => CommandOutput::ok(render_denim(ws, &st)),
            Some("sweep") => {
                let target = args.get(2).copied();
                match ws.sweep_denim(target, now_ms) {
                    Ok(kib) => CommandOutput::ok(format!(
                        "Denim sweep complete (reclaimed {} KiB).\n",
                        kib
                    )),
                    Err(e) => CommandOutput::err(format!("denim sweep error: {}\n", e)),
                }
            }
            Some("policy") => match (args.get(2), args.get(3)) {
                (Some(&eng), Some(&pol_str)) => match DenimPolicy::parse(pol_str) {
                    Some(pol) => match ws.set_denim_policy(eng, pol, true, now_ms) {
                        Ok(kib) => CommandOutput::ok(format!(
                            "Set '{}' Denim policy -> {} (reclaimed {} KiB).\n",
                            eng,
                            pol.as_str(),
                            kib
                        )),
                        Err(e) => CommandOutput::err(format!("denim policy error: {}\n", e)),
                    },
                    None => CommandOutput::err(format!(
                        "invalid Denim policy '{}' (expected Pinned|Standard|AggressiveIdle|DeepFreeze)\n",
                        pol_str
                    )),
                },
                _ => CommandOutput::err(String::from(
                    "usage: sv denim policy <engine> <Pinned|Standard|AggressiveIdle|DeepFreeze>\n",
                )),
            },
            Some(other) => CommandOutput::err(format!(
                "unknown denim subcommand '{}' (try: sv denim | sv denim sweep [eng] | sv denim policy <eng> <policy>)\n",
                other
            )),
        },
        "doctor" => CommandOutput::ok(render_doctor(ws, &st)),
        "fix" => {
            let rep = ws.fix(now_ms);
            let mut out = String::new();
            if rep.actions_taken.is_empty() {
                out.push_str(&st.green("sv fix: nothing to repair; workspace is healthy.\n"));
            } else {
                out.push_str(&st.bold("sv fix remediation actions:\n"));
                for a in &rep.actions_taken {
                    out.push_str(&format!("  + {}\n", a));
                }
                out.push_str(&format!(
                    "Remaining issues: {}\n",
                    rep.remaining_issues
                ));
            }
            CommandOutput::ok(out)
        }
        "snapshot" => match args.get(1).copied() {
            None | Some("list") => CommandOutput::ok(render_snapshots(ws, &st)),
            Some("create") => {
                let reason = if args.len() > 2 {
                    args[2..].join(" ")
                } else {
                    String::from("sv-cli-manual")
                };
                let snap = ws.create_snapshot(&reason, now_ms);
                CommandOutput::ok(format!(
                    "Created SEXFS2 CoW snapshot '{}' (txg {}, reason: {}).\n",
                    snap.id, snap.root_txg, snap.reason
                ))
            }
            Some("rollback") => match args.get(2) {
                Some(&id) => match ws.rollback_snapshot(id, now_ms) {
                    Ok(res) => CommandOutput::ok(format!(
                        "Rolled back {} engines to '{}' (txg {}).\n",
                        res.engines_restored, res.snapshot_id, res.restored_txg
                    )),
                    Err(e) => CommandOutput::err(format!("snapshot rollback error: {}\n", e)),
                },
                None => CommandOutput::err(String::from("usage: sv snapshot rollback <id>\n")),
            },
            Some(other) => CommandOutput::err(format!(
                "unknown snapshot subcommand '{}' (try: list|create|rollback)\n",
                other
            )),
        },
        "hotswap" => match args.get(1) {
            Some(&eng) => match ws.begin_hotswap(eng, now_ms) {
                Ok(_) => match ws.complete_hotswap(eng, true, now_ms) {
                    Ok(cap) => CommandOutput::ok(format!(
                        "SXSX v1 hotswap committed for '{}': gen {} -> {} (capsule {}, pre-snap {}).\n",
                        cap.engine,
                        cap.from_generation,
                        cap.to_generation,
                        cap.capsule_id,
                        cap.pre_snapshot_id
                    )),
                    Err(e) => CommandOutput::err(format!("hotswap commit error: {}\n", e)),
                },
                Err(e) => CommandOutput::err(format!("hotswap error: {}\n", e)),
            },
            None => CommandOutput::err(String::from("usage: sv hotswap <engine>\n")),
        },
        "routes" => CommandOutput::ok(render_routes(ws, &st)),
        "collar" => CommandOutput::ok(render_collar(ws, &st)),
        "manifest" => CommandOutput::ok(ws.manifest.to_toml()),
        "preset" => match args.get(1) {
            Some(&name) => match ws.load_preset(name, now_ms) {
                Ok(()) => CommandOutput::ok(format!(
                    "Loaded and booted '{}' preset ({} engines).\n",
                    name,
                    ws.manifest.engines.len()
                )),
                Err(e) => CommandOutput::err(format!("preset error: {}\n", e)),
            },
            None => CommandOutput::err(String::from("usage: sv preset zima|narwal\n")),
        },
        other => CommandOutput::err(format!(
            "unknown command '{}' (type 'help' for available commands)\n",
            other
        )),
    }
}

fn render_help(st: &Style) -> String {
    let mut out = String::new();
    out.push_str(&st.bold("SexOS Server Workspace Shell (sex-ops / sv)\n"));
    out.push_str("  sv status                        Host KPIs + engine lifecycle table\n");
    out.push_str("  sv boot-plan                     Kahn DAG parallel boot waves\n");
    out.push_str("  sv enable|disable <engine>       Toggle declarative engine & apply\n");
    out.push_str("  sv start|stop|restart <engine>   Control engine runtime state\n");
    out.push_str("  sv denim [sweep|policy ...]      Inspect/sweep Denim compressed RAM\n");
    out.push_str("  sv doctor                        Run self-healing diagnostics\n");
    out.push_str("  sv fix                           Auto-remediate fixable findings\n");
    out.push_str("  sv snapshot [create|rollback]    Manage SEXFS2 CoW snapshots\n");
    out.push_str("  sv hotswap <engine>              Run SXSX v1 live hotswap\n");
    out.push_str("  sv routes                        Show reverse-proxy / TLS / DNS table\n");
    out.push_str("  sv collar                        Audit PKU, capabilities & VPN kill-switch\n");
    out.push_str("  sv preset zima|narwal            Load built-in server preset\n");
    out.push_str("  sv manifest                      Dump /system/server.toml\n");
    out
}

fn render_status(ws: &OpsWorkspace, st: &Style) -> String {
    let denim = ws.telemetry.denim_summary();
    let mut out = String::new();
    out.push_str(&st.bold(&format!(
        "SexOS Server Workspace — {} ({})\n",
        ws.manifest.server.hostname,
        ws.manifest.server.profile.as_str()
    )));
    out.push_str(&format!(
        "CPU: {}.{}% ({} cores, VPN WG {}.{}%) | RAM: {} MiB resident / {} MiB total | Denim Saved: {} MiB ({}.{:02}x) | Swap: {} MiB\n\n",
        ws.telemetry.host.cpu_usage_pct_x10 / 10,
        ws.telemetry.host.cpu_usage_pct_x10 % 10,
        ws.telemetry.host.cpu_cores,
        ws.telemetry.host.vpn_cpu_pct_x10 / 10,
        ws.telemetry.host.vpn_cpu_pct_x10 % 10,
        denim.total_resident_kib / 1024,
        ws.telemetry.host.ram_total_mib,
        denim.total_saved_kib / 1024,
        denim.aggregate_ratio_x100 / 100,
        denim.aggregate_ratio_x100 % 100,
        ws.telemetry.host.swap_used_mib
    ));
    out.push_str(&st.bold(&format!(
        "{:<16} {:<12} {:<7} {:<15} {:<10} {:<10} {:<6}\n",
        "ENGINE", "STATE", "PKU", "DENIM POLICY", "RESIDENT", "RATIO", "GEN"
    )));
    for eng in &ws.manifest.engines {
        let rt = &ws.runtimes[&eng.name];
        let mem = &ws.telemetry.engines[&eng.name];
        let state_str = match rt.state {
            EngineState::Healthy => st.green(rt.state.as_str()),
            EngineState::Degraded | EngineState::Backoff | EngineState::Hotswapping => {
                st.yellow(rt.state.as_str())
            }
            EngineState::Quarantined => st.red(rt.state.as_str()),
            EngineState::Stopped | EngineState::Starting => st.cyan(rt.state.as_str()),
        };
        let ratio = mem.compression_ratio_x100();
        let resident_mib = mem.total_resident_kib() / 1024;
        out.push_str(&format!(
            "{:<16} {:<12} PKEY_{:<2} {:<15} {:>5} MiB  {}.{:02}x      g{}\n",
            eng.name,
            state_str,
            eng.pku_key,
            eng.denim_policy.as_str(),
            resident_mib,
            ratio / 100,
            ratio % 100,
            rt.generation
        ));
    }
    out
}

fn render_boot_plan(waves: &[crate::supervisor::BootWave], st: &Style) -> String {
    let mut out = st.bold("Kahn DAG Parallel Boot Plan:\n");
    for w in waves {
        out.push_str(&format!(
            "  {} -> {}\n",
            st.magenta(&format!("Wave {}", w.wave_index)),
            w.engines.join(", ")
        ));
    }
    out
}

fn render_denim(ws: &OpsWorkspace, st: &Style) -> String {
    let sum = ws.telemetry.denim_summary();
    let mut out = st.bold("Denim Cold-Page RAM Compression Telemetry:\n");
    out.push_str(&st.bold(&format!(
        "{:<16} {:<15} {:>10} {:>10} {:>10} {:>8}\n",
        "ENGINE", "POLICY", "ACTIVE", "COLD", "SLAB", "RATIO"
    )));
    for eng in &ws.manifest.engines {
        if let Some(m) = ws.telemetry.engines.get(&eng.name) {
            let r = m.compression_ratio_x100();
            out.push_str(&format!(
                "{:<16} {:<15} {:>7} KiB {:>7} KiB {:>7} KiB  {}.{:02}x\n",
                m.engine,
                m.policy.as_str(),
                m.active_working_set_kib,
                m.denim_uncompressed_kib,
                m.denim_slab_kib,
                r / 100,
                r % 100
            ));
        }
    }
    out.push_str(&format!(
        "\nTotal Resident: {} MiB | Saved by Denim: {} MiB | Aggregate Ratio: {}.{:02}x\n",
        sum.total_resident_kib / 1024,
        sum.total_saved_kib / 1024,
        sum.aggregate_ratio_x100 / 100,
        sum.aggregate_ratio_x100 % 100
    ));
    out
}

fn render_doctor(ws: &OpsWorkspace, st: &Style) -> String {
    let rep = ws.doctor();
    if rep.findings.is_empty() {
        return st.green("sv doctor: ALL CHECKS PASSED (0 findings).\n");
    }
    let mut out = st.bold(&format!("sv doctor: {} finding(s)\n", rep.findings.len()));
    for f in &rep.findings {
        let sev = match f.severity {
            FindingSeverity::Critical => st.red("CRITICAL"),
            FindingSeverity::Warn => st.yellow("WARN"),
            FindingSeverity::Info => st.cyan("INFO"),
        };
        let fixable = if f.auto_fixable { " [auto-fixable]" } else { "" };
        out.push_str(&format!("  [{}] {}: {}{}\n", sev, f.code, f.message, fixable));
    }
    out
}

fn render_snapshots(ws: &OpsWorkspace, st: &Style) -> String {
    let mut out = st.bold("SEXFS2 CoW Snapshots:\n");
    if ws.snapshots.is_empty() {
        out.push_str("  (none)\n");
        return out;
    }
    out.push_str(&format!(
        "{:<18} {:<8} {:<18} {}\n",
        "ID", "TXG", "MANIFEST HASH", "REASON"
    ));
    for s in &ws.snapshots {
        out.push_str(&format!(
            "{:<18} {:<8} {:016x}   {}\n",
            s.id, s.root_txg, s.manifest_hash, s.reason
        ));
    }
    out
}

fn render_routes(ws: &OpsWorkspace, st: &Style) -> String {
    let mut out = st.bold("Declarative Routes / TLS / Auth Table:\n");
    out.push_str(&format!(
        "{:<28} {:<15} {:<26} {:<9} {}\n",
        "HOST", "ENGINE", "UPSTREAM", "TLS", "AUTH"
    ));
    for eng in &ws.manifest.engines {
        for r in &eng.routes {
            out.push_str(&format!(
                "{:<28} {:<15} {:<26} {:<9} {}\n",
                r.host,
                eng.name,
                r.upstream,
                r.tls.as_str(),
                r.auth.as_str()
            ));
        }
    }
    out
}

fn render_collar(ws: &OpsWorkspace, st: &Style) -> String {
    let entries = ws.telemetry.audit_collar(&ws.manifest);
    let mut out = st.bold("collar Capability & VPN Kill-Switch Audit (runtime_mint=0):\n");
    out.push_str(&format!(
        "{:<16} {:<7} {:<16} {:<14} {:<6} {}\n",
        "ENGINE", "PKU", "VPN EGRESS", "KILL-SWITCH", "DNS", "AUDIT"
    ));
    for e in &entries {
        let audit_str = if e.audit_ok {
            st.green("OK")
        } else {
            st.red("WARN")
        };
        out.push_str(&format!(
            "{:<16} PKEY_{:<2} {:<16} {:<14} {:<6} {}\n",
            e.engine,
            e.pku_key,
            e.vpn_egress.as_deref().unwrap_or("direct"),
            e.kill_switch.as_str(),
            if e.dns_leak_guard { "guard" } else { "-" },
            audit_str
        ));
    }
    out
}
