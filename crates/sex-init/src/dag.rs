// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Dependency DAG validator and topological parallel boot-wave planner.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::config::ServiceTable;
use crate::CRITICAL_BOOT_SERVICES;

/// One parallel wave of services/apps that can be started concurrently once all
/// earlier waves have reported ready.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootWave {
    pub wave: usize,
    pub entries: Vec<String>,
}

/// Complete parallel boot schedule derived from a validated [`ServiceTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootPlan {
    pub waves: Vec<BootWave>,
    pub disabled: Vec<String>,
}

impl BootPlan {
    /// Human-readable representation of the boot plan (`sv boot-plan`).
    pub fn format_plan(&self) -> String {
        let mut out = String::new();
        out.push_str("SexOS Parallel Boot Plan\n");
        out.push_str("========================\n");
        for wave in &self.waves {
            out.push_str(&format!("Wave {}: {}\n", wave.wave, wave.entries.join(", ")));
        }
        if !self.disabled.is_empty() {
            out.push_str(&format!("Disabled: {}\n", self.disabled.join(", ")));
        }
        out
    }
}

/// Structural or policy validation error in a [`ServiceTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidationError {
    DuplicateEntry { name: String },
    MissingDependency { entry: String, dependency: String },
    DisabledDependency { entry: String, dependency: String },
    CriticalServiceMissing { name: String },
    CriticalServiceDisabled { name: String },
    DependencyCycle { cycle: Vec<String> },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValidationError::DuplicateEntry { name } => {
                write!(f, "duplicate service entry '{}'", name)
            }
            ValidationError::MissingDependency { entry, dependency } => {
                write!(f, "'{}' depends on missing service '{}'", entry, dependency)
            }
            ValidationError::DisabledDependency { entry, dependency } => {
                write!(
                    f,
                    "enabled '{}' depends on disabled service '{}'",
                    entry, dependency
                )
            }
            ValidationError::CriticalServiceMissing { name } => {
                write!(f, "critical boot service '{}' is missing from table", name)
            }
            ValidationError::CriticalServiceDisabled { name } => {
                write!(f, "critical boot service '{}' is disabled", name)
            }
            ValidationError::DependencyCycle { cycle } => {
                write!(f, "circular dependency detected: {}", cycle.join(" -> "))
            }
        }
    }
}

/// Validate `table` against all structural and critical-boot invariants, and
/// return the topological parallel [`BootPlan`] if valid.
pub fn validate_table(table: &ServiceTable) -> Result<BootPlan, Vec<ValidationError>> {
    let mut errors = Vec::new();
    let mut seen = BTreeSet::new();
    let mut by_name: BTreeMap<&str, &crate::config::ServiceEntry> = BTreeMap::new();

    for entry in &table.entries {
        if !seen.insert(entry.name.as_str()) {
            errors.push(ValidationError::DuplicateEntry {
                name: entry.name.clone(),
            });
        } else {
            by_name.insert(entry.name.as_str(), entry);
        }
    }

    // Critical boot services must exist and be enabled.
    for &crit in CRITICAL_BOOT_SERVICES {
        match by_name.get(crit) {
            None => errors.push(ValidationError::CriticalServiceMissing {
                name: crit.to_string(),
            }),
            Some(entry) if !entry.enabled => {
                errors.push(ValidationError::CriticalServiceDisabled {
                    name: crit.to_string(),
                });
            }
            Some(_) => {}
        }
    }

    // Dependency existence and enabled consistency.
    for entry in &table.entries {
        for dep in &entry.after {
            match by_name.get(dep.as_str()) {
                None => errors.push(ValidationError::MissingDependency {
                    entry: entry.name.clone(),
                    dependency: dep.clone(),
                }),
                Some(dep_entry) if entry.enabled && !dep_entry.enabled => {
                    errors.push(ValidationError::DisabledDependency {
                        entry: entry.name.clone(),
                        dependency: dep.clone(),
                    });
                }
                Some(_) => {}
            }
        }
    }

    // Cycle detection over the full dependency graph (even if an entry is disabled,
    // a cycle in /system/sv.cfg is a latent trap when re-enabled).
    if let Some(cycle) = find_cycle(&by_name) {
        errors.push(ValidationError::DependencyCycle { cycle });
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    Ok(compute_waves(table))
}

/// Convenience alias for [`validate_table`] that returns the parallel [`BootPlan`].
pub fn plan_boot_waves(table: &ServiceTable) -> Result<BootPlan, Vec<ValidationError>> {
    validate_table(table)
}

/// Compute Kahn-style parallel boot waves over enabled entries.
/// Precondition: `table` has no cycles and no missing/disabled deps on enabled entries.
pub(crate) fn compute_waves(table: &ServiceTable) -> BootPlan {
    let mut enabled_names: BTreeSet<String> = BTreeSet::new();
    let mut disabled: Vec<String> = Vec::new();
    let mut indegree: BTreeMap<String, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for entry in &table.entries {
        if entry.enabled {
            enabled_names.insert(entry.name.clone());
        } else {
            disabled.push(entry.name.clone());
        }
    }
    disabled.sort();

    for entry in &table.entries {
        if !entry.enabled {
            continue;
        }
        let mut count = 0usize;
        for dep in &entry.after {
            if enabled_names.contains(dep) {
                count += 1;
                dependents
                    .entry(dep.clone())
                    .or_default()
                    .push(entry.name.clone());
            }
        }
        indegree.insert(entry.name.clone(), count);
    }

    let mut waves = Vec::new();
    let mut remaining = indegree.len();
    let mut wave_idx = 0usize;

    while remaining > 0 {
        let mut ready: Vec<String> = indegree
            .iter()
            .filter_map(|(name, &deg)| if deg == 0 { Some(name.clone()) } else { None })
            .collect();
        ready.sort();

        if ready.is_empty() {
            // Defensive break if called directly on a cyclic graph.
            break;
        }

        for name in &ready {
            indegree.remove(name);
            remaining -= 1;
        }
        for name in &ready {
            if let Some(children) = dependents.get(name) {
                for child in children {
                    if let Some(deg) = indegree.get_mut(child) {
                        *deg = deg.saturating_sub(1);
                    }
                }
            }
        }

        waves.push(BootWave {
            wave: wave_idx,
            entries: ready,
        });
        wave_idx += 1;
    }

    BootPlan { waves, disabled }
}

/// DFS cycle finder returning the first cycle path (e.g. `["a", "b", "a"]`).
pub(crate) fn find_cycle(
    by_name: &BTreeMap<&str, &crate::config::ServiceEntry>,
) -> Option<Vec<String>> {
    // 0 = unvisited, 1 = visiting (on stack), 2 = visited
    let mut color: BTreeMap<&str, u8> = BTreeMap::new();
    let mut stack: Vec<&str> = Vec::new();

    for &node in by_name.keys() {
        if color.get(node).copied().unwrap_or(0) == 0 {
            if let Some(cycle) = dfs_cycle(node, by_name, &mut color, &mut stack) {
                return Some(cycle);
            }
        }
    }
    None
}

fn dfs_cycle<'a>(
    node: &'a str,
    by_name: &BTreeMap<&'a str, &'a crate::config::ServiceEntry>,
    color: &mut BTreeMap<&'a str, u8>,
    stack: &mut Vec<&'a str>,
) -> Option<Vec<String>> {
    color.insert(node, 1);
    stack.push(node);

    if let Some(entry) = by_name.get(node) {
        for dep in &entry.after {
            let dep_str = dep.as_str();
            if !by_name.contains_key(dep_str) {
                continue;
            }
            match color.get(dep_str).copied().unwrap_or(0) {
                1 => {
                    // Found back-edge to `dep_str`.
                    let start = stack.iter().position(|&n| n == dep_str).unwrap_or(0);
                    let mut cycle: Vec<String> =
                        stack[start..].iter().map(|s| (*s).to_string()).collect();
                    cycle.push(dep_str.to_string());
                    return Some(cycle);
                }
                0 => {
                    if let Some(cycle) = dfs_cycle(dep_str, by_name, color, stack) {
                        return Some(cycle);
                    }
                }
                _ => {}
            }
        }
    }

    stack.pop();
    color.insert(node, 2);
    None
}
