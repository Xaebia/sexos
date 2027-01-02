// SPDX-License-Identifier: GPL-3.0-only
//! Headless `sexgate` SSH / Serial Command Shell (`sv status`, `sv boot-plan`,
//! `sv enable/disable`, `sv denim`, `sv doctor`, `sv fix`, `sv snapshot`,
//! `sv routes`, `sv collar`, `sv preset zima|narwal`).

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write as _;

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
        "fleet" => CommandOutput::ok(render_fleet(ws, &st)),
        "net" | "network" => CommandOutput::ok(render_network(ws, &st)),
        "logs" | "journal" => CommandOutput::ok(render_logs(ws, &st)),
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
    out.push_str("  sv fleet                         Multi-node zima<->narwal fleet, X9 & OTA\n");
    out.push_str("  sv net                           Leeloo/Headscale nodes & sexdns AdBlock\n");
    out.push_str("  sv logs                          Recent workspace journal entries\n");
    out.push_str("  sv preset zima|narwal            Load built-in server preset\n");
    out.push_str("  sv manifest                      Dump /system/server.toml\n");
    out
}

fn render_status(ws: &OpsWorkspace, st: &Style) -> String {
    let denim = ws.telemetry.denim_summary();
    let mut out = String::with_capacity(256 + ws.manifest.engines.len() * 96);
    out.push_str(&st.bold(&format!(
        "SexOS Server Workspace — {} ({})\n",
        ws.manifest.server.hostname,
        ws.manifest.server.profile.as_str()
    )));
    let _ = writeln!(
        out,
        "CPU: {}.{}% ({} cores, VPN WG {}.{}%) | RAM: {} MiB resident / {} MiB total | Denim Saved: {} MiB ({}.{:02}x) | Swap: {} MiB\n",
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
    );
    out.push_str(&st.bold(&format!(
        "{:<16} {:<12} {:<7} {:<15} {:<10} {:<10} {:<6}\n",
        "ENGINE", "STATE", "PKU", "DENIM POLICY", "RESIDENT", "RATIO", "GEN"
    )));
    for eng in &ws.manifest.engines {
        let Some(rt) = ws.runtimes.get(&eng.name) else {
            continue;
        };
        let state_str = match rt.state {
            EngineState::Healthy => st.green(rt.state.as_str()),
            EngineState::Degraded | EngineState::Backoff | EngineState::Hotswapping => {
                st.yellow(rt.state.as_str())
            }
            EngineState::Quarantined => st.red(rt.state.as_str()),
            EngineState::Stopped | EngineState::Starting => st.cyan(rt.state.as_str()),
        };
        let (resident_mib, ratio) = match ws.telemetry.engines.get(&eng.name) {
            Some(mem) => (mem.total_resident_kib() / 1024, mem.compression_ratio_x100()),
            None => (0, 100),
        };
        let _ = writeln!(
            out,
            "{:<16} {:<12} PKEY_{:<2} {:<15} {:>5} MiB  {}.{:02}x      g{}",
            eng.name,
            state_str,
            eng.pku_key,
            eng.denim_policy.as_str(),
            resident_mib,
            ratio / 100,
            ratio % 100,
            rt.generation
        );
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

fn render_fleet(ws: &OpsWorkspace, st: &Style) -> String {
    let mut out = st.bold("SexOS Multi-Node Fleet (zima <-> narwal):\n");
    out.push_str(&format!(
        "{:<10} {:<11} {:<15} {:<9} {:<9} {:<10} {}\n",
        "NODE", "ROLE", "TAILNET IP", "STATUS", "LATENCY", "ENGINES", "OS VERSION"
    ));
    for n in &ws.fleet.nodes {
        let label = if n.is_local {
            format!("{}*", n.hostname)
        } else {
            n.hostname.clone()
        };
        out.push_str(&format!(
            "{:<10} {:<11} {:<15} {:<9} {:<9} {}/{:<8} {}\n",
            label,
            n.role.as_str(),
            n.tailnet_ip,
            n.status.as_str(),
            format!("{}ms", n.latency_ms),
            n.engines_healthy,
            n.engines_total,
            n.os_version
        ));
    }
    out.push_str(&st.bold("\nX9 Cross-Node Mounts:\n"));
    for m in &ws.fleet.x9_mounts {
        out.push_str(&format!(
            "  {:<16} {}:{} -> {}:{} [{}] ({} us)\n",
            m.id,
            m.source_node,
            m.source_export,
            m.target_node,
            m.mount_point,
            m.state.as_str(),
            m.latency_us
        ));
    }
    out.push_str(&st.bold("\nSEXFS2 Send/Receive Replications:\n"));
    for r in &ws.fleet.replications {
        out.push_str(&format!(
            "  {:<18} {}:{} -> {}:{} [{}] sched={} txg={}\n",
            r.id,
            r.source_node,
            r.source_dataset,
            r.target_node,
            r.target_dataset,
            r.state.as_str(),
            r.schedule,
            r.last_txg
        ));
    }
    out.push_str(&format!(
        "\nPatchwork OTA: channel={} current={} available={} phase={} sig_ok={}\n",
        ws.fleet.ota.channel.as_str(),
        ws.fleet.ota.current_version,
        ws.fleet.ota.available_version,
        ws.fleet.ota.phase.as_str(),
        ws.fleet.ota.signature_verified
    ));
    out
}

fn render_network(ws: &OpsWorkspace, st: &Style) -> String {
    let mut out = st.bold(&format!(
        "Leeloo / Headscale Tailnet ({}):\n",
        ws.network.headscale_url
    ));
    out.push_str(&format!(
        "{:<18} {:<15} {:<8} {:<9} {}\n",
        "HOSTNAME", "TAILNET IP", "ONLINE", "EXIT", "APPROVED ROUTES"
    ));
    for n in &ws.network.nodes {
        let routes = if n.approved_routes.is_empty() {
            String::from("-")
        } else {
            n.approved_routes.join(", ")
        };
        out.push_str(&format!(
            "{:<18} {:<15} {:<8} {:<9} {}\n",
            n.hostname,
            n.tailnet_ip,
            if n.online { "yes" } else { "no" },
            if n.exit_node_approved { "approved" } else { "off" },
            routes
        ));
    }
    let dns = &ws.network.dns_stats;
    out.push_str(&st.bold("\nsexdns AdBlock & Rewrites:\n"));
    out.push_str(&format!(
        "  AdBlock: {} | Queries: {} | Blocked: {} ({}.{}%) | Latency: {} us\n",
        if dns.adblock_enabled { "ON" } else { "OFF" },
        dns.total_queries,
        dns.blocked_queries,
        dns.block_rate_pct_x10() / 10,
        dns.block_rate_pct_x10() % 10,
        dns.avg_latency_us
    ));
    for rw in &ws.network.rewrites {
        out.push_str(&format!(
            "  rewrite {:<22} -> {} ({})\n",
            rw.pattern, rw.target, rw.record_type
        ));
    }
    out
}

fn render_logs(ws: &OpsWorkspace, st: &Style) -> String {
    let mut out = st.bold("Recent Workspace Journal Events:\n");
    let total = ws.events.len();
    let skip = total.saturating_sub(25);
    for ev in ws.events.iter().skip(skip) {
        let eng = ev.engine.as_deref().unwrap_or("system");
        out.push_str(&format!(
            "  #{} [{}] ({}) {}\n",
            ev.id, ev.kind, eng, ev.message
        ));
    }
    out
}

/// Strip ANSI escape sequences (CSI `ESC [ ...`, OSC `ESC ] ...`, 2-byte ESC,
/// 8-bit C1 CSI `U+009B`, DEL `0x7F`, and C0/C1 control codes) so terminal
/// output is safe for WebUI rendering. Uses bulk slice copies on clean runs.
pub fn strip_ansi(input: &str) -> String {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut start = 0usize;
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        // Fast path: printable ASCII, LF, TAB.
        if (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\t' {
            i += 1;
            continue;
        }
        // Fast path: non-C1 UTF-8 multibyte bytes (C1 controls are 0xC2 0x80..=0x9F).
        if b >= 0x80 && !(b == 0xC2 && i + 1 < len && (0x80..=0x9F).contains(&bytes[i + 1])) {
            i += 1;
            continue;
        }

        if start < i {
            out.push_str(&input[start..i]);
        }

        if b == 0x1B {
            i += 1;
            if i < len {
                match bytes[i] {
                    b'[' => {
                        // CSI: ESC [ params intermediates final(0x40..=0x7E)
                        i += 1;
                        while i < len {
                            let cb = bytes[i];
                            i += 1;
                            if (0x40..=0x7E).contains(&cb) {
                                break;
                            }
                        }
                    }
                    b']' => {
                        // OSC: ESC ] ... (BEL | ST `ESC \`)
                        i += 1;
                        while i < len {
                            if bytes[i] == 0x07 {
                                i += 1;
                                break;
                            }
                            if bytes[i] == 0x1B && i + 1 < len && bytes[i + 1] == b'\\' {
                                i += 2;
                                break;
                            }
                            i += 1;
                        }
                    }
                    b'(' | b')' | b'*' | b'+' => {
                        // Charset designate: ESC ( X (only consume ASCII designator 0x20..=0x7E
                        // so `start` never lands inside a multi-byte UTF-8 character).
                        i += 1;
                        if i < len && (0x20..=0x7E).contains(&bytes[i]) {
                            i += 1;
                        }
                    }
                    0x30..=0x7E => {
                        // 2-byte ESC sequence (e.g., ESC =, ESC >, ESC 7, ESC 8, ESC M)
                        i += 1;
                    }
                    _ => {}
                }
            }
        } else if b == 0xC2 && i + 1 < len && (0x80..=0x9F).contains(&bytes[i + 1]) {
            let c1 = bytes[i + 1];
            i += 2;
            if c1 == 0x9B {
                // 8-bit CSI sequence: U+009B ... final(0x40..=0x7E)
                while i < len {
                    let cb = bytes[i];
                    i += 1;
                    if (0x40..=0x7E).contains(&cb) {
                        break;
                    }
                }
            }
        } else {
            // C0 control (< 0x20, not \n or \t) or DEL (0x7F)
            i += 1;
        }
        start = i;
    }

    if start < len {
        out.push_str(&input[start..]);
    }
    out
}
