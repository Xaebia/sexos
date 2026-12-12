// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Declarative `/system/sv.cfg` service & login-app table parser and serializer.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Whether an entry is a long-running system service or a login/startup app.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceKind {
    Service,
    App,
}

impl ServiceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ServiceKind::Service => "service",
            ServiceKind::App => "app",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "service" => Some(ServiceKind::Service),
            "app" => Some(ServiceKind::App),
            _ => None,
        }
    }
}

/// Runit-style restart policy for a supervised service or startup app.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestartPolicy {
    /// Always restart when the task exits (subject to backoff & max_restarts).
    Always,
    /// Restart only when exit code != 0 (fault/crash).
    OnFailure,
    /// Run once; do not automatically restart on exit.
    Never,
}

impl RestartPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            RestartPolicy::Always => "always",
            RestartPolicy::OnFailure => "on-failure",
            RestartPolicy::Never => "never",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "always" => Some(RestartPolicy::Always),
            "on-failure" => Some(RestartPolicy::OnFailure),
            "never" => Some(RestartPolicy::Never),
            _ => None,
        }
    }
}

/// One row in `/system/sv.cfg`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceEntry {
    pub name: String,
    pub kind: ServiceKind,
    pub enabled: bool,
    pub restart: RestartPolicy,
    pub after: Vec<String>,
    pub max_restarts: u32,
    pub backoff_ms: u64,
}

impl ServiceEntry {
    /// Construct a new entry with explicit fields.
    pub fn new(
        name: &str,
        kind: ServiceKind,
        enabled: bool,
        restart: RestartPolicy,
        after: &[&str],
        max_restarts: u32,
        backoff_ms: u64,
    ) -> Self {
        Self {
            name: name.to_string(),
            kind,
            enabled,
            restart,
            after: after.iter().map(|s| (*s).to_string()).collect(),
            max_restarts,
            backoff_ms,
        }
    }

    /// Format this entry as one canonical `/system/sv.cfg` line.
    pub fn to_cfg_line(&self) -> String {
        let after = if self.after.is_empty() {
            "-".to_string()
        } else {
            self.after.join(",")
        };
        format!(
            "{} kind={} enabled={} restart={} after={} max_restarts={} backoff_ms={}",
            self.name,
            self.kind.as_str(),
            if self.enabled { 1 } else { 0 },
            self.restart.as_str(),
            after,
            self.max_restarts,
            self.backoff_ms,
        )
    }
}

/// Strict parse failure on a specific 1-based line number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

/// Non-fatal parse warning collected during lossy recovery (`parse_lossy`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseWarning {
    pub line: usize,
    pub raw: String,
    pub message: String,
}

/// Declarative table of all SexOS services and startup applications.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ServiceTable {
    pub entries: Vec<ServiceEntry>,
}

impl ServiceTable {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    /// Strict parser for `/system/sv.cfg`. Fails on any malformed line.
    pub fn parse(input: &str) -> Result<Self, ParseError> {
        let mut entries = Vec::new();
        for (idx, raw_line) in input.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = strip_inline_comment(raw_line).trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry = parse_entry_line(trimmed).map_err(|msg| ParseError {
                line: line_no,
                message: msg,
            })?;
            entries.push(entry);
        }
        Ok(Self { entries })
    }

    /// Lossy parser for `/system/sv.cfg` used by `sv doctor` / `sv fix`.
    /// Salvages every valid entry while recording malformed lines as warnings.
    pub fn parse_lossy(input: &str) -> (Self, Vec<ParseWarning>) {
        let mut entries = Vec::new();
        let mut warnings = Vec::new();
        for (idx, raw_line) in input.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = strip_inline_comment(raw_line).trim();
            if trimmed.is_empty() {
                continue;
            }
            match parse_entry_line(trimmed) {
                Ok(entry) => entries.push(entry),
                Err(message) => warnings.push(ParseWarning {
                    line: line_no,
                    raw: raw_line.to_string(),
                    message,
                }),
            }
        }
        (Self { entries }, warnings)
    }

    /// Deterministically serialize the table to `/system/sv.cfg` plain text.
    /// Round-trips losslessly with [`ServiceTable::parse`].
    pub fn to_cfg_string(&self) -> String {
        let mut out = String::new();
        out.push_str("# SexOS /system/sv.cfg — declarative runit-style service & startup manifest\n");
        out.push_str("# Format: name kind=<service|app> enabled=<1|0> restart=<always|on-failure|never> after=<deps|-> max_restarts=<N> backoff_ms=<M>\n");
        for entry in &self.entries {
            out.push_str(&entry.to_cfg_line());
            out.push('\n');
        }
        out
    }

    pub fn get(&self, name: &str) -> Option<&ServiceEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut ServiceEntry> {
        self.entries.iter_mut().find(|e| e.name == name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Insert or replace an entry by name (preserving order if already present).
    pub fn upsert(&mut self, entry: ServiceEntry) {
        if let Some(existing) = self.get_mut(&entry.name) {
            *existing = entry;
        } else {
            self.entries.push(entry);
        }
    }

    /// Remove all entries matching `name`. Returns `true` if any were removed.
    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.name != name);
        self.entries.len() != before
    }

    /// Enable or disable an entry by name. Returns `true` if found.
    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> bool {
        if let Some(entry) = self.get_mut(name) {
            entry.enabled = enabled;
            true
        } else {
            false
        }
    }

    /// Iterate over all enabled entries.
    pub fn enabled_entries(&self) -> impl Iterator<Item = &ServiceEntry> {
        self.entries.iter().filter(|e| e.enabled)
    }
}

fn strip_inline_comment(line: &str) -> &str {
    match line.find('#') {
        Some(pos) => &line[..pos],
        None => line,
    }
}

fn is_valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}

fn parse_entry_line(line: &str) -> Result<ServiceEntry, String> {
    let mut tokens = line.split_whitespace();
    let name = tokens
        .next()
        .ok_or_else(|| "missing service name".to_string())?;
    if !is_valid_name(name) {
        return Err(format!("invalid service name '{}'", name));
    }

    let mut kind: Option<ServiceKind> = None;
    let mut enabled: Option<bool> = None;
    let mut restart: Option<RestartPolicy> = None;
    let mut after: Vec<String> = Vec::new();
    let mut max_restarts: Option<u32> = None;
    let mut backoff_ms: Option<u64> = None;

    for tok in tokens {
        let Some((k, v)) = tok.split_once('=') else {
            return Err(format!("expected key=value token, got '{}'", tok));
        };
        match k {
            "kind" => {
                kind = Some(
                    ServiceKind::parse(v)
                        .ok_or_else(|| format!("invalid kind '{}' (expected service|app)", v))?,
                );
            }
            "enabled" => {
                enabled = Some(match v {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(format!("invalid enabled '{}' (expected 1|0)", v)),
                });
            }
            "restart" => {
                restart = Some(RestartPolicy::parse(v).ok_or_else(|| {
                    format!("invalid restart '{}' (expected always|on-failure|never)", v)
                })?);
            }
            "after" => {
                after.clear();
                if v != "-" && v != "none" && !v.is_empty() {
                    for dep in v.split(',') {
                        let dep = dep.trim();
                        if !is_valid_name(dep) {
                            return Err(format!("invalid dependency name '{}'", dep));
                        }
                        if !after.iter().any(|d| d == dep) {
                            after.push(dep.to_string());
                        }
                    }
                }
            }
            "max_restarts" => {
                max_restarts = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("invalid max_restarts '{}'", v))?,
                );
            }
            "backoff_ms" => {
                backoff_ms = Some(
                    v.parse::<u64>()
                        .map_err(|_| format!("invalid backoff_ms '{}'", v))?,
                );
            }
            other => {
                return Err(format!("unknown field '{}'", other));
            }
        }
    }

    let kind = kind.ok_or_else(|| format!("entry '{}' missing required field 'kind'", name))?;
    let enabled =
        enabled.ok_or_else(|| format!("entry '{}' missing required field 'enabled'", name))?;
    let restart = restart.unwrap_or(match kind {
        ServiceKind::Service => RestartPolicy::Always,
        ServiceKind::App => RestartPolicy::Never,
    });
    let max_restarts = max_restarts.unwrap_or(match restart {
        RestartPolicy::Always => 8,
        RestartPolicy::OnFailure => 3,
        RestartPolicy::Never => 0,
    });
    let backoff_ms = backoff_ms.unwrap_or(match restart {
        RestartPolicy::Always => 250,
        RestartPolicy::OnFailure => 500,
        RestartPolicy::Never => 0,
    });

    Ok(ServiceEntry {
        name: name.to_string(),
        kind,
        enabled,
        restart,
        after,
        max_restarts,
        backoff_ms,
    })
}

/// Safe default `/system/sv.cfg` reflecting SexOS's quiet-desktop boot architecture:
/// - Wave 0 core hardware/display/storage/network services start in parallel.
/// - Wave 1 filesystem (`sexfiles`) and audio (`sexbell`) start once block/USB are up.
/// - Wave 2 `silk-shell` starts once display, files, and input are ready.
/// - Wave 3 `silkbar` and `spindle` start once `silk-shell` is ready.
/// - Legacy BOOT placeholders (`quil`, `linen`, `kaleidoscope`) and optional apps
///   (`tether`) are declared cleanly with `enabled=0` so toggling them is one `sv` call.
pub fn default_sexos_table() -> ServiceTable {
    ServiceTable {
        entries: vec![
            // Wave 0 — root hardware, display, storage, input, network, memory
            ServiceEntry::new("sexdisplay", ServiceKind::Service, true, RestartPolicy::Always, &[], 8, 250),
            ServiceEntry::new("sexdrive", ServiceKind::Service, true, RestartPolicy::Always, &[], 8, 250),
            ServiceEntry::new("sexinput", ServiceKind::Service, true, RestartPolicy::Always, &[], 8, 250),
            ServiceEntry::new("sexusb", ServiceKind::Service, true, RestartPolicy::Always, &[], 8, 500),
            ServiceEntry::new("sexnet", ServiceKind::Service, true, RestartPolicy::Always, &[], 8, 500),
            ServiceEntry::new("sexacpi", ServiceKind::Service, true, RestartPolicy::Always, &[], 5, 500),
            ServiceEntry::new("denim", ServiceKind::Service, true, RestartPolicy::Always, &[], 5, 500),
            ServiceEntry::new("saddle", ServiceKind::Service, true, RestartPolicy::Always, &[], 5, 500),
            // Wave 1 — filesystem, audio, bluetooth
            ServiceEntry::new("sexfiles", ServiceKind::Service, true, RestartPolicy::Always, &["sexdrive"], 8, 250),
            ServiceEntry::new("sexbell", ServiceKind::Service, true, RestartPolicy::Always, &["sexusb"], 8, 500),
            ServiceEntry::new("cufflinks", ServiceKind::Service, true, RestartPolicy::OnFailure, &["sexusb"], 5, 500),
            // Wave 2 — window manager / shell
            ServiceEntry::new("silk-shell", ServiceKind::Service, true, RestartPolicy::Always, &["sexdisplay", "sexfiles", "sexinput"], 8, 250),
            // Wave 3 — status bar and default login terminal
            ServiceEntry::new("silkbar", ServiceKind::Service, true, RestartPolicy::Always, &["sexdisplay", "silk-shell"], 8, 500),
            ServiceEntry::new("spindle", ServiceKind::App, true, RestartPolicy::OnFailure, &["silk-shell"], 3, 500),
            // Legacy BOOT placeholders (dormant / disabled by default on quiet desktop)
            ServiceEntry::new("quil", ServiceKind::App, false, RestartPolicy::Never, &["silk-shell", "sexfiles"], 0, 0),
            ServiceEntry::new("linen", ServiceKind::App, false, RestartPolicy::Never, &["silk-shell", "sexfiles"], 0, 0),
            ServiceEntry::new("kaleidoscope", ServiceKind::App, false, RestartPolicy::Never, &["silk-shell", "sexnet"], 0, 0),
            // Optional user startup apps
            ServiceEntry::new("tether", ServiceKind::App, false, RestartPolicy::OnFailure, &["silk-shell", "sexnet"], 3, 1000),
        ],
    }
}
