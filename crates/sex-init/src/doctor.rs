// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `sv doctor` & `sv fix` automated diagnostic and self-healing repair engine.
//!
//! Catches and automatically repairs the failure modes that make manual init
//! maintenance painful:
//! 1. Broken/corrupted `/system/sv.cfg` (salvages valid user choices, restores safe defaults).
//! 2. Accidentally disabled or missing critical boot services (`sexdisplay`, `sexfiles`, `sexdrive`, `silk-shell`).
//! 3. Unwanted legacy BOOT placeholder apps (`quil`, `linen`, `kaleidoscope`) enabled on a quiet desktop.
//! 4. Crash-looping / quarantined services or unsafe zero-backoff `restart=always` policies.
//! 5. Duplicate entries, orphaned runtime records, dangling dependencies, and dependency cycles.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::config::{default_sexos_table, ParseWarning, RestartPolicy, ServiceTable};
use crate::dag::find_cycle;
use crate::supervisor::{ServiceState, Supervisor, DEFAULT_BACKOFF_MS};
use crate::{is_critical_service, is_legacy_placeholder, CRITICAL_BOOT_SERVICES};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Warning,
    Error,
    Critical,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Warning => "WARN",
            Severity::Error => "ERROR",
            Severity::Critical => "CRIT",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IssueKind {
    CorruptConfigLine,
    CriticalServiceMissing,
    CriticalServiceDisabled,
    LegacyPlaceholderEnabled,
    DuplicateEntry,
    OrphanedRuntimeRecord,
    MissingDependency,
    DisabledDependency,
    DependencyCycle,
    UnsafeRestartPolicy,
    ServiceQuarantined,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub kind: IssueKind,
    pub subject: String,
    pub message: String,
    pub suggestion: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepairAction {
    pub kind: IssueKind,
    pub subject: String,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct DoctorReport {
    pub diagnostics: Vec<Diagnostic>,
    pub repairs: Vec<RepairAction>,
    pub parse_warnings: Vec<ParseWarning>,
}

impl DoctorReport {
    pub fn is_healthy(&self) -> bool {
        self.diagnostics.is_empty() && self.parse_warnings.is_empty()
    }

    pub fn format_diagnostics(&self) -> String {
        let mut out = String::new();
        out.push_str("sv doctor report\n");
        out.push_str("================\n");
        if self.is_healthy() {
            out.push_str("OK: /system/sv.cfg and supervisor state are healthy.\n");
            return out;
        }
        for w in &self.parse_warnings {
            out.push_str(&format!(
                "[ERROR] line {}: corrupt config line ({})\n",
                w.line, w.message
            ));
        }
        for d in &self.diagnostics {
            out.push_str(&format!(
                "[{}] {}: {} (fix: {})\n",
                d.severity.as_str(),
                d.subject,
                d.message,
                d.suggestion
            ));
        }
        out
    }

    pub fn format_repairs(&self) -> String {
        let mut out = String::new();
        out.push_str("sv fix report\n");
        out.push_str("=============\n");
        if self.repairs.is_empty() {
            out.push_str("No repairs needed — system is already healthy.\n");
            return out;
        }
        for r in &self.repairs {
            out.push_str(&format!("[FIXED] {}: {}\n", r.subject, r.description));
        }
        out
    }
}

/// Automated diagnostic and self-healing repair engine for SexOS init.
pub struct Doctor;

impl Doctor {
    /// Inspect `table` and `supervisor` without mutating them.
    pub fn diagnose(
        table: &ServiceTable,
        supervisor: &Supervisor,
        quiet_desktop: bool,
    ) -> DoctorReport {
        let mut report = DoctorReport::default();
        let mut seen = BTreeSet::new();
        let mut by_name: BTreeMap<&str, &crate::config::ServiceEntry> = BTreeMap::new();

        for entry in &table.entries {
            if !seen.insert(entry.name.as_str()) {
                report.diagnostics.push(Diagnostic {
                    severity: Severity::Error,
                    kind: IssueKind::DuplicateEntry,
                    subject: entry.name.clone(),
                    message: "duplicate entry in /system/sv.cfg".to_string(),
                    suggestion: "deduplicate entries".to_string(),
                });
            } else {
                by_name.insert(entry.name.as_str(), entry);
            }
        }

        // 1. Critical boot services must exist and be enabled.
        for &crit in CRITICAL_BOOT_SERVICES {
            match by_name.get(crit) {
                None => report.diagnostics.push(Diagnostic {
                    severity: Severity::Critical,
                    kind: IssueKind::CriticalServiceMissing,
                    subject: crit.to_string(),
                    message: "critical boot service is missing".to_string(),
                    suggestion: "restore from SexOS defaults".to_string(),
                }),
                Some(entry) if !entry.enabled => report.diagnostics.push(Diagnostic {
                    severity: Severity::Critical,
                    kind: IssueKind::CriticalServiceDisabled,
                    subject: crit.to_string(),
                    message: "critical boot service is disabled (would brick desktop boot)"
                        .to_string(),
                    suggestion: format!("sv enable {}", crit),
                }),
                Some(_) => {}
            }
        }

        // 2. Per-entry policy, legacy placeholder, and dependency checks.
        for entry in &table.entries {
            if quiet_desktop && is_legacy_placeholder(&entry.name) && entry.enabled {
                report.diagnostics.push(Diagnostic {
                    severity: Severity::Warning,
                    kind: IssueKind::LegacyPlaceholderEnabled,
                    subject: entry.name.clone(),
                    message: "legacy BOOT placeholder app is enabled on quiet desktop".to_string(),
                    suggestion: format!("sv disable {}", entry.name),
                });
            }

            if entry.restart == RestartPolicy::Always
                && (entry.backoff_ms == 0 || entry.max_restarts == 0)
            {
                report.diagnostics.push(Diagnostic {
                    severity: Severity::Error,
                    kind: IssueKind::UnsafeRestartPolicy,
                    subject: entry.name.clone(),
                    message: format!(
                        "restart=always with backoff_ms={} max_restarts={} risks a tight crash loop",
                        entry.backoff_ms, entry.max_restarts
                    ),
                    suggestion: "apply safe exponential backoff (>=250ms) and restart limit"
                        .to_string(),
                });
            }

            for dep in &entry.after {
                match by_name.get(dep.as_str()) {
                    None => report.diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        kind: IssueKind::MissingDependency,
                        subject: entry.name.clone(),
                        message: format!("depends on missing service '{}'", dep),
                        suggestion: format!("remove dangling dependency '{}'", dep),
                    }),
                    Some(dep_entry) if entry.enabled && !dep_entry.enabled => {
                        report.diagnostics.push(Diagnostic {
                            severity: Severity::Error,
                            kind: IssueKind::DisabledDependency,
                            subject: entry.name.clone(),
                            message: format!(
                                "enabled entry depends on disabled service '{}'",
                                dep
                            ),
                            suggestion: format!("enable '{}' or disable '{}'", dep, entry.name),
                        });
                    }
                    Some(_) => {}
                }
            }
        }

        // 3. Dependency cycles.
        if let Some(cycle) = find_cycle(&by_name) {
            report.diagnostics.push(Diagnostic {
                severity: Severity::Critical,
                kind: IssueKind::DependencyCycle,
                subject: cycle[0].clone(),
                message: format!("circular dependency: {}", cycle.join(" -> ")),
                suggestion: "break cycle edge in /system/sv.cfg".to_string(),
            });
        }

        // 4. Supervisor runtime checks (orphans & crash-loop quarantine).
        for (name, rec) in &supervisor.records {
            if !by_name.contains_key(name.as_str()) {
                report.diagnostics.push(Diagnostic {
                    severity: Severity::Warning,
                    kind: IssueKind::OrphanedRuntimeRecord,
                    subject: name.clone(),
                    message: "orphaned runtime record not present in /system/sv.cfg".to_string(),
                    suggestion: "prune orphaned record".to_string(),
                });
            }
            if let ServiceState::Quarantined { reason } = &rec.state {
                report.diagnostics.push(Diagnostic {
                    severity: Severity::Error,
                    kind: IssueKind::ServiceQuarantined,
                    subject: name.clone(),
                    message: format!("service is quarantined: {}", reason),
                    suggestion: format!("sv fix or sv restart {}", name),
                });
            }
        }

        report
    }

    /// Automatically repair all detected issues in `table` and `supervisor`.
    /// Returns a [`DoctorReport`] listing every repair applied.
    pub fn fix(
        table: &mut ServiceTable,
        supervisor: &mut Supervisor,
        quiet_desktop: bool,
    ) -> DoctorReport {
        let mut report = Self::diagnose(table, supervisor, quiet_desktop);
        let defaults = default_sexos_table();

        // 1. Deduplicate entries (last occurrence wins so user edits at bottom survive).
        let mut seen = BTreeSet::new();
        let mut deduped = Vec::new();
        let mut dup_names = Vec::new();
        for entry in table.entries.iter().rev() {
            if seen.insert(entry.name.clone()) {
                deduped.push(entry.clone());
            } else {
                dup_names.push(entry.name.clone());
            }
        }
        deduped.reverse();
        if !dup_names.is_empty() {
            table.entries = deduped;
            for name in dup_names {
                report.repairs.push(RepairAction {
                    kind: IssueKind::DuplicateEntry,
                    subject: name,
                    description: "removed duplicate entry (kept latest definition)".to_string(),
                });
            }
        }

        // 2. Restore missing or disabled critical boot services.
        for &crit in CRITICAL_BOOT_SERVICES {
            match table.get_mut(crit) {
                None => {
                    if let Some(def) = defaults.get(crit) {
                        table.entries.insert(0, def.clone());
                        report.repairs.push(RepairAction {
                            kind: IssueKind::CriticalServiceMissing,
                            subject: crit.to_string(),
                            description: "restored missing critical boot service from defaults"
                                .to_string(),
                        });
                    }
                }
                Some(entry) => {
                    if !entry.enabled {
                        entry.enabled = true;
                        report.repairs.push(RepairAction {
                            kind: IssueKind::CriticalServiceDisabled,
                            subject: crit.to_string(),
                            description: "re-enabled critical boot service".to_string(),
                        });
                    }
                    if entry.restart == RestartPolicy::Never {
                        entry.restart = RestartPolicy::Always;
                    }
                }
            }
        }

        // 3. Disable unwanted legacy placeholder apps on quiet desktop.
        if quiet_desktop {
            for entry in &mut table.entries {
                if is_legacy_placeholder(&entry.name) && entry.enabled {
                    entry.enabled = false;
                    report.repairs.push(RepairAction {
                        kind: IssueKind::LegacyPlaceholderEnabled,
                        subject: entry.name.clone(),
                        description:
                            "disabled legacy BOOT placeholder app on quiet desktop".to_string(),
                    });
                }
            }
        }

        // 4. Fix unsafe restart policies (zero backoff or zero max_restarts on restart=always).
        for entry in &mut table.entries {
            if entry.restart == RestartPolicy::Always
                && (entry.backoff_ms == 0 || entry.max_restarts == 0)
            {
                if entry.backoff_ms == 0 {
                    entry.backoff_ms = DEFAULT_BACKOFF_MS;
                }
                if entry.max_restarts == 0 {
                    entry.max_restarts = 8;
                }
                report.repairs.push(RepairAction {
                    kind: IssueKind::UnsafeRestartPolicy,
                    subject: entry.name.clone(),
                    description: format!(
                        "set safe backoff_ms={} and max_restarts={}",
                        entry.backoff_ms, entry.max_restarts
                    ),
                });
            }
        }

        // 5. Remove dangling (missing) dependency references.
        let valid_names: BTreeSet<String> = table.entries.iter().map(|e| e.name.clone()).collect();
        for entry in &mut table.entries {
            let mut removed = Vec::new();
            entry.after.retain(|dep| {
                if valid_names.contains(dep) {
                    true
                } else {
                    removed.push(dep.clone());
                    false
                }
            });
            for dep in removed {
                report.repairs.push(RepairAction {
                    kind: IssueKind::MissingDependency,
                    subject: entry.name.clone(),
                    description: format!("removed dangling dependency '{}'", dep),
                });
            }
        }

        // 6. Re-enable disabled dependencies of enabled services (unless legacy placeholder on quiet desktop).
        let mut deps_to_enable: Vec<String> = Vec::new();
        for entry in &table.entries {
            if !entry.enabled {
                continue;
            }
            for dep in &entry.after {
                if let Some(dep_entry) = table.get(dep) {
                    if !dep_entry.enabled
                        && !(quiet_desktop && is_legacy_placeholder(&dep_entry.name))
                    {
                        if !deps_to_enable.contains(dep) {
                            deps_to_enable.push(dep.clone());
                        }
                    }
                }
            }
        }
        for dep in deps_to_enable {
            if let Some(dep_entry) = table.get_mut(&dep) {
                dep_entry.enabled = true;
                report.repairs.push(RepairAction {
                    kind: IssueKind::DisabledDependency,
                    subject: dep.clone(),
                    description: "enabled required dependency of an active service".to_string(),
                });
            }
        }

        // 7. Break any remaining dependency cycles by removing the back-edge.
        loop {
            let cycle = {
                let by_name: BTreeMap<&str, &crate::config::ServiceEntry> = table
                    .entries
                    .iter()
                    .map(|e| (e.name.as_str(), e))
                    .collect();
                find_cycle(&by_name)
            };
            let Some(cycle) = cycle else { break };
            // cycle is [a, b, ..., x, a]: edge x -> a closes the cycle.
            if cycle.len() >= 2 {
                let from = cycle[cycle.len() - 2].clone();
                let to = cycle[cycle.len() - 1].clone();
                if let Some(entry) = table.get_mut(&from) {
                    entry.after.retain(|d| d != &to);
                    report.repairs.push(RepairAction {
                        kind: IssueKind::DependencyCycle,
                        subject: from.clone(),
                        description: format!(
                            "broke circular dependency by removing edge '{} -> {}'",
                            from, to
                        ),
                    });
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        // 8. Prune orphaned runtime records from supervisor.
        let table_names: BTreeSet<String> = table.entries.iter().map(|e| e.name.clone()).collect();
        let orphans: Vec<String> = supervisor
            .records
            .keys()
            .filter(|k| !table_names.contains(*k))
            .cloned()
            .collect();
        for orphan in orphans {
            supervisor.records.remove(&orphan);
            report.repairs.push(RepairAction {
                kind: IssueKind::OrphanedRuntimeRecord,
                subject: orphan,
                description: "pruned orphaned runtime record".to_string(),
            });
        }

        // 9. Reset quarantined services with safe backoff so they can recover cleanly.
        let quarantined: Vec<String> = supervisor
            .records
            .iter()
            .filter_map(|(k, r)| {
                if matches!(r.state, ServiceState::Quarantined { .. }) {
                    Some(k.clone())
                } else {
                    None
                }
            })
            .collect();
        for name in quarantined {
            if let Some(entry) = table.get_mut(&name) {
                if entry.backoff_ms < DEFAULT_BACKOFF_MS {
                    entry.backoff_ms = DEFAULT_BACKOFF_MS;
                }
                if is_critical_service(&name) && entry.max_restarts < 8 {
                    entry.max_restarts = 8;
                }
            }
            supervisor.unquarantine(&name);
            report.repairs.push(RepairAction {
                kind: IssueKind::ServiceQuarantined,
                subject: name,
                description: "cleared crash-loop quarantine and ensured safe exponential backoff"
                    .to_string(),
            });
        }

        // Sync any newly restored entries into supervisor.
        supervisor.sync_from_table(table);

        report
    }

    /// Recover a potentially corrupted raw `/system/sv.cfg` string:
    /// - Salvages every syntactically valid user entry (preserving user enable/disable choices).
    /// - Restores missing critical boot services from [`default_sexos_table`].
    /// - Runs [`Doctor::fix`] to guarantee a valid, bootable [`ServiceTable`].
    pub fn recover_config(
        raw_cfg: &str,
        quiet_desktop: bool,
    ) -> (ServiceTable, Supervisor, DoctorReport) {
        let (mut table, parse_warnings) = ServiceTable::parse_lossy(raw_cfg);
        let mut supervisor = Supervisor::from_table(&table);
        let mut report = Self::fix(&mut table, &mut supervisor, quiet_desktop);

        for w in &parse_warnings {
            report.repairs.push(RepairAction {
                kind: IssueKind::CorruptConfigLine,
                subject: format!("line {}", w.line),
                description: format!("discarded corrupt config line ({})", w.message),
            });
        }
        report.parse_warnings = parse_warnings;

        (table, supervisor, report)
    }
}
