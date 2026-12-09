// SPDX-License-Identifier: GPL-3.0-only
//! Declarative `/system/server.toml` manifest parser, serializer, validator,
//! and built-in `zima` / `narwal` Server Edition presets.
//!
//! Zero-dependency `#![no_std]` + `alloc` implementation.

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Hardware PKU protection key maximum (x86_64 MPK provides 16 keys: 0..=15).
pub const MAX_PKU_KEY: u8 = 15;

/// Well-known base OS servers provided by the kernel/early-boot layer that
/// engines may list in `depends_on` / `after` without declaring them as
/// `[engine.<name>]` blocks.
pub const BASE_OS_SERVICES: &[&str] = &[
    "sexnet",
    "sexfiles",
    "sexstore",
    "collar",
    "denim",
    "sexinit",
    "shibari",
];

/// Server deployment profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerProfile {
    Nas,
    Vps,
    Edge,
    Custom,
}

impl ServerProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nas => "nas",
            Self::Vps => "vps",
            Self::Edge => "edge",
            Self::Custom => "custom",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nas" => Some(Self::Nas),
            "vps" => Some(Self::Vps),
            "edge" => Some(Self::Edge),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }
}

/// `Denim` in-RAM cold-page compression policy per engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenimPolicy {
    /// Hot path: pages stay pinned in RAM, never swept.
    Pinned,
    /// Standard: idle working-set pages compressed after normal aging.
    Standard,
    /// Aggressive idle: sweep cold pages after 2 clock-hand passes.
    AggressiveIdle,
    /// Deep freeze: compress nearly entire heap/VM guest pages on idle.
    DeepFreeze,
}

impl DenimPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pinned => "Pinned",
            Self::Standard => "Standard",
            Self::AggressiveIdle => "AggressiveIdle",
            Self::DeepFreeze => "DeepFreeze",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let norm: String = s
            .trim()
            .chars()
            .filter(|c| *c != '-' && *c != '_' && *c != ' ')
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match norm.as_str() {
            "pinned" => Some(Self::Pinned),
            "standard" => Some(Self::Standard),
            "aggressiveidle" => Some(Self::AggressiveIdle),
            "deepfreeze" => Some(Self::DeepFreeze),
            _ => None,
        }
    }
}

/// Engine restart policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestartPolicy {
    Always,
    OnFailure,
    Never,
}

impl RestartPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Always => "always",
            Self::OnFailure => "on-failure",
            Self::Never => "never",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "always" => Some(Self::Always),
            "on-failure" | "on_failure" | "onfailure" => Some(Self::OnFailure),
            "never" | "no" => Some(Self::Never),
            _ => None,
        }
    }
}

/// `sexnet/vpn_policy.rs` kill-switch enforcement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KillSwitchMode {
    Off,
    Strict,
    SplitAppBypass,
}

impl KillSwitchMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Strict => "strict",
            Self::SplitAppBypass => "split-app-bypass",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let norm: String = s
            .trim()
            .chars()
            .filter(|c| *c != '-' && *c != '_' && *c != ' ')
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match norm.as_str() {
            "off" | "none" | "false" => Some(Self::Off),
            "strict" | "true" => Some(Self::Strict),
            "splitappbypass" | "split" => Some(Self::SplitAppBypass),
            _ => None,
        }
    }
}

/// Healthcheck probe kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthCheckKind {
    Http,
    Tcp,
    Ring,
}

impl HealthCheckKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Tcp => "tcp",
            Self::Ring => "ring",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "http" | "https" => Some(Self::Http),
            "tcp" => Some(Self::Tcp),
            "ring" | "pdx" => Some(Self::Ring),
            _ => None,
        }
    }
}

/// Declarative healthcheck specification for an engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthCheckSpec {
    pub kind: HealthCheckKind,
    pub target: String,
    pub interval_secs: u32,
    pub timeout_ms: u32,
    pub retries: u8,
}

impl Default for HealthCheckSpec {
    fn default() -> Self {
        Self {
            kind: HealthCheckKind::Ring,
            target: String::from("ring://self/health"),
            interval_secs: 15,
            timeout_ms: 1500,
            retries: 3,
        }
    }
}

/// Timer schedule (cron expression or fixed interval in seconds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TimerSchedule {
    Cron(String),
    IntervalSecs(u64),
}

impl TimerSchedule {
    pub fn as_toml_value(&self) -> String {
        match self {
            Self::Cron(expr) => format!("cron:{}", expr),
            Self::IntervalSecs(secs) => format!("every:{}s", secs),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim();
        if let Some(rest) = t.strip_prefix("cron:") {
            let expr = rest.trim();
            if expr.split_whitespace().count() == 5 {
                return Some(Self::Cron(expr.to_string()));
            }
            return None;
        }
        if let Some(rest) = t.strip_prefix("every:") {
            let num_str = rest.trim().trim_end_matches('s');
            if let Ok(secs) = num_str.parse::<u64>() {
                if secs > 0 {
                    return Some(Self::IntervalSecs(secs));
                }
            }
            return None;
        }
        if let Ok(secs) = t.trim_end_matches('s').parse::<u64>() {
            if secs > 0 {
                return Some(Self::IntervalSecs(secs));
            }
        }
        if t.split_whitespace().count() == 5 {
            return Some(Self::Cron(t.to_string()));
        }
        None
    }
}

/// Declarative periodic timer bound to an engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimerSpec {
    pub name: String,
    pub schedule: TimerSchedule,
    pub command: String,
    pub enabled: bool,
}

/// Route TLS termination mode in `sex-edge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsMode {
    Acme,
    Internal,
    Off,
}

impl TlsMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Acme => "acme",
            Self::Internal => "internal",
            Self::Off => "off",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "acme" => Some(Self::Acme),
            "internal" | "tailnet" => Some(Self::Internal),
            "off" | "none" => Some(Self::Off),
            _ => None,
        }
    }
}

/// Route authentication mode in `sex-edge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthMode {
    Shibari,
    Basic,
    None,
}

impl AuthMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Shibari => "shibari",
            Self::Basic => "basic",
            Self::None => "none",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "shibari" => Some(Self::Shibari),
            "basic" => Some(Self::Basic),
            "none" | "off" | "public" => Some(Self::None),
            _ => None,
        }
    }
}

/// Declarative reverse-proxy / TLS / DNS route entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteSpec {
    pub host: String,
    pub upstream: String,
    pub tls: TlsMode,
    pub auth: AuthMode,
    pub css_inject: Option<String>,
}

/// `[server]` section of `/system/server.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    pub hostname: String,
    pub profile: ServerProfile,
    pub edition: String,
    pub ota_channel: String,
    pub listen_addr: String,
    pub ram_total_mib: u32,
    pub swap_total_mib: u32,
    pub mesh_tailnet: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            hostname: String::from("sexos-server"),
            profile: ServerProfile::Custom,
            edition: String::from("server"),
            ota_channel: String::from("server"),
            listen_addr: String::from("127.0.0.1:8080"),
            ram_total_mib: 15360,
            swap_total_mib: 0,
            mesh_tailnet: None,
        }
    }
}

/// `[denim]` global cold-page compression settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenimConfig {
    pub enabled: bool,
    pub sweep_interval_ms: u32,
    pub default_policy: DenimPolicy,
    pub target_ratio_x10: u16,
    pub max_slab_mib: u32,
}

impl Default for DenimConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sweep_interval_ms: 5_000,
            default_policy: DenimPolicy::Standard,
            target_ratio_x10: 35,
            max_slab_mib: 2048,
        }
    }
}

/// `[engine.<name>]` declarative server engine unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineSpec {
    pub name: String,
    pub description: String,
    pub enabled: bool,
    pub binary: String,
    pub pku_key: u8,
    pub denim_policy: DenimPolicy,
    pub ram_cap_mib: u32,
    pub restart: RestartPolicy,
    pub backoff_ms: u32,
    pub max_restarts: u32,
    pub caps: Vec<String>,
    pub vpn_egress: Option<String>,
    pub kill_switch: KillSwitchMode,
    pub dns_leak_guard: bool,
    pub depends_on: Vec<String>,
    pub healthcheck: Option<HealthCheckSpec>,
    pub timers: Vec<TimerSpec>,
    pub routes: Vec<RouteSpec>,
}

impl EngineSpec {
    pub fn new(name: impl Into<String>, binary: impl Into<String>, pku_key: u8) -> Self {
        let name = name.into();
        Self {
            name,
            description: String::new(),
            enabled: true,
            binary: binary.into(),
            pku_key,
            denim_policy: DenimPolicy::Standard,
            ram_cap_mib: 64,
            restart: RestartPolicy::Always,
            backoff_ms: 500,
            max_restarts: 8,
            caps: Vec::new(),
            vpn_egress: None,
            kill_switch: KillSwitchMode::Off,
            dns_leak_guard: false,
            depends_on: Vec::new(),
            healthcheck: None,
            timers: Vec::new(),
            routes: Vec::new(),
        }
    }
}

/// Complete parsed `/system/server.toml` manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerManifest {
    pub server: ServerConfig,
    pub denim: DenimConfig,
    pub engines: Vec<EngineSpec>,
}

/// Parse or validation error for `/system/server.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestError {
    pub line: usize,
    pub message: String,
}

impl ManifestError {
    pub fn new(line: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(f, "line {}: {}", self.line, self.message)
        } else {
            write!(f, "{}", self.message)
        }
    }
}

impl ServerManifest {
    /// Look up an engine spec by name.
    pub fn engine(&self, name: &str) -> Option<&EngineSpec> {
        self.engines.iter().find(|e| e.name == name)
    }

    /// Mutable lookup of an engine spec by name.
    pub fn engine_mut(&mut self, name: &str) -> Option<&mut EngineSpec> {
        self.engines.iter_mut().find(|e| e.name == name)
    }

    /// Compute a deterministic 64-bit FNV-1a fingerprint of the serialized manifest.
    pub fn fingerprint(&self) -> u64 {
        let text = self.to_toml();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in text.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Validate structural, dependency, PKU, capability, and route invariants.
    pub fn validate(&self) -> Result<(), Vec<ManifestError>> {
        let mut errors = Vec::new();
        if self.server.hostname.trim().is_empty() {
            errors.push(ManifestError::new(0, "[server].hostname must not be empty"));
        } else if self
            .server
            .hostname
            .chars()
            .any(|c| matches!(c, '<' | '>' | '\'' | '"' | '&') || c.is_control())
        {
            errors.push(ManifestError::new(
                0,
                "[server].hostname contains disallowed HTML/control characters",
            ));
        }
        if self.server.ram_total_mib == 0 {
            errors.push(ManifestError::new(0, "[server].ram_total_mib must be > 0"));
        }
        if self.denim.enabled && self.denim.sweep_interval_ms == 0 {
            errors.push(ManifestError::new(
                0,
                "[denim].sweep_interval_ms must be > 0 when enabled",
            ));
        }

        let mut seen_engines = BTreeSet::new();
        let mut seen_routes = BTreeMap::<String, String>::new();

        for eng in &self.engines {
            if eng.name.trim().is_empty() {
                errors.push(ManifestError::new(0, "engine name must not be empty"));
                continue;
            }
            if !seen_engines.insert(eng.name.clone()) {
                errors.push(ManifestError::new(
                    0,
                    format!("duplicate engine declaration '{}'", eng.name),
                ));
            }
            if eng.binary.trim().is_empty() {
                errors.push(ManifestError::new(
                    0,
                    format!("engine '{}' has empty binary path", eng.name),
                ));
            }
            if eng.pku_key > MAX_PKU_KEY {
                errors.push(ManifestError::new(
                    0,
                    format!(
                        "engine '{}' pku_key {} exceeds hardware max {}",
                        eng.name, eng.pku_key, MAX_PKU_KEY
                    ),
                ));
            }
            if eng.ram_cap_mib == 0 {
                errors.push(ManifestError::new(
                    0,
                    format!("engine '{}' ram_cap_mib must be > 0", eng.name),
                ));
            }
            if eng.depends_on.iter().any(|d| d == &eng.name) {
                errors.push(ManifestError::new(
                    0,
                    format!("engine '{}' cannot depend on itself", eng.name),
                ));
            }
            if eng.kill_switch == KillSwitchMode::Strict
                && eng.vpn_egress.is_none()
                && !eng.caps.iter().any(|c| c.contains("vpn"))
            {
                errors.push(ManifestError::new(
                    0,
                    format!(
                        "engine '{}' has strict kill_switch without vpn_egress or vpn capability",
                        eng.name
                    ),
                ));
            }
            if let Some(hc) = &eng.healthcheck {
                if hc.target.trim().is_empty() || hc.interval_secs == 0 || hc.timeout_ms == 0 {
                    errors.push(ManifestError::new(
                        0,
                        format!("engine '{}' has invalid healthcheck parameters", eng.name),
                    ));
                }
            }
            for route in &eng.routes {
                if route.host.trim().is_empty() || route.upstream.trim().is_empty() {
                    errors.push(ManifestError::new(
                        0,
                        format!("engine '{}' has incomplete route entry", eng.name),
                    ));
                } else if let Some(prev) = seen_routes.insert(route.host.clone(), eng.name.clone())
                {
                    errors.push(ManifestError::new(
                        0,
                        format!(
                            "duplicate route host '{}' declared by both '{}' and '{}'",
                            route.host, prev, eng.name
                        ),
                    ));
                }
            }
        }

        // Validate that every dependency refers to either a declared engine or a base OS service.
        for eng in &self.engines {
            for dep in &eng.depends_on {
                if !seen_engines.contains(dep) && !BASE_OS_SERVICES.contains(&dep.as_str()) {
                    errors.push(ManifestError::new(
                        0,
                        format!(
                            "engine '{}' depends_on unknown engine/service '{}'",
                            eng.name, dep
                        ),
                    ));
                }
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Parse `/system/server.toml` text into a `ServerManifest`.
    pub fn parse(input: &str) -> Result<Self, ManifestError> {
        let mut server = ServerConfig::default();
        let mut denim = DenimConfig::default();
        let mut engines: Vec<EngineSpec> = Vec::new();
        let mut engine_indices: BTreeMap<String, usize> = BTreeMap::new();

        #[derive(Debug, Clone, PartialEq, Eq)]
        enum Section {
            Root,
            Server,
            Denim,
            Engine(usize),
            EngineCollar(usize),
            EngineHealthcheck(usize),
            EngineRoutes(usize),
            EngineTimers(usize),
        }

        let mut section = Section::Root;

        let ensure_engine = |name: &str,
                             engines: &mut Vec<EngineSpec>,
                             indices: &mut BTreeMap<String, usize>|
         -> usize {
            if let Some(&idx) = indices.get(name) {
                idx
            } else {
                let idx = engines.len();
                let default_pku = ((idx % 14) + 1) as u8;
                engines.push(EngineSpec::new(
                    name,
                    format!("/programs/{}", name),
                    default_pku,
                ));
                indices.insert(name.to_string(), idx);
                idx
            }
        };

        for (zero_idx, raw_line) in input.lines().enumerate() {
            let line_no = zero_idx + 1;
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }

            if line.starts_with('[') && line.ends_with(']') {
                let header = line[1..line.len() - 1].trim();
                if header == "server" {
                    section = Section::Server;
                } else if header == "denim" {
                    section = Section::Denim;
                } else if let Some(rest) = header.strip_prefix("engine.") {
                    let parts: Vec<&str> = rest.split('.').collect();
                    match parts.as_slice() {
                        [name] if !name.is_empty() => {
                            let idx = ensure_engine(name, &mut engines, &mut engine_indices);
                            section = Section::Engine(idx);
                        }
                        [name, "collar"] if !name.is_empty() => {
                            let idx = ensure_engine(name, &mut engines, &mut engine_indices);
                            section = Section::EngineCollar(idx);
                        }
                        [name, "healthcheck"] if !name.is_empty() => {
                            let idx = ensure_engine(name, &mut engines, &mut engine_indices);
                            section = Section::EngineHealthcheck(idx);
                        }
                        [name, "routes"] if !name.is_empty() => {
                            let idx = ensure_engine(name, &mut engines, &mut engine_indices);
                            section = Section::EngineRoutes(idx);
                        }
                        [name, "timers"] if !name.is_empty() => {
                            let idx = ensure_engine(name, &mut engines, &mut engine_indices);
                            section = Section::EngineTimers(idx);
                        }
                        _ => {
                            return Err(ManifestError::new(
                                line_no,
                                format!("unsupported table header '[{}]'", header),
                            ));
                        }
                    }
                } else {
                    return Err(ManifestError::new(
                        line_no,
                        format!("unknown table header '[{}]'", header),
                    ));
                }
                continue;
            }

            let (raw_key, raw_val) = split_key_value(line).ok_or_else(|| {
                ManifestError::new(line_no, format!("expected key = value, got '{}'", line))
            })?;
            let key = unquote_key(raw_key)?;
            let val = raw_val.trim();

            match &section {
                Section::Root => {
                    return Err(ManifestError::new(
                        line_no,
                        format!("key '{}' outside of any [table]", key),
                    ));
                }
                Section::Server => match key.as_str() {
                    "hostname" => server.hostname = parse_string(val, line_no)?,
                    "profile" => {
                        let s = parse_string(val, line_no)?;
                        server.profile = ServerProfile::parse(&s).ok_or_else(|| {
                            ManifestError::new(line_no, format!("invalid profile '{}'", s))
                        })?;
                    }
                    "edition" => server.edition = parse_string(val, line_no)?,
                    "ota_channel" => server.ota_channel = parse_string(val, line_no)?,
                    "listen_addr" => server.listen_addr = parse_string(val, line_no)?,
                    "ram_total_mib" => server.ram_total_mib = parse_u32(val, line_no)?,
                    "swap_total_mib" => server.swap_total_mib = parse_u32(val, line_no)?,
                    "mesh_tailnet" => {
                        let s = parse_string(val, line_no)?;
                        server.mesh_tailnet = if s.is_empty() { None } else { Some(s) };
                    }
                    other => {
                        return Err(ManifestError::new(
                            line_no,
                            format!("unknown [server] key '{}'", other),
                        ));
                    }
                },
                Section::Denim => match key.as_str() {
                    "enabled" => denim.enabled = parse_bool(val, line_no)?,
                    "sweep_interval_ms" => denim.sweep_interval_ms = parse_u32(val, line_no)?,
                    "default_policy" => {
                        let s = parse_string(val, line_no)?;
                        denim.default_policy = DenimPolicy::parse(&s).ok_or_else(|| {
                            ManifestError::new(line_no, format!("invalid denim policy '{}'", s))
                        })?;
                    }
                    "target_ratio_x10" => denim.target_ratio_x10 = parse_u32(val, line_no)? as u16,
                    "max_slab_mib" => denim.max_slab_mib = parse_u32(val, line_no)?,
                    other => {
                        return Err(ManifestError::new(
                            line_no,
                            format!("unknown [denim] key '{}'", other),
                        ));
                    }
                },
                Section::Engine(idx) => {
                    let eng = &mut engines[*idx];
                    match key.as_str() {
                        "description" => eng.description = parse_string(val, line_no)?,
                        "enabled" => eng.enabled = parse_bool(val, line_no)?,
                        "binary" => eng.binary = parse_string(val, line_no)?,
                        "pku_key" => {
                            let n = parse_u32(val, line_no)?;
                            if n > MAX_PKU_KEY as u32 {
                                return Err(ManifestError::new(
                                    line_no,
                                    format!("pku_key {} out of range 0..=15", n),
                                ));
                            }
                            eng.pku_key = n as u8;
                        }
                        "denim_policy" => {
                            let s = parse_string(val, line_no)?;
                            eng.denim_policy = DenimPolicy::parse(&s).ok_or_else(|| {
                                ManifestError::new(
                                    line_no,
                                    format!("invalid denim_policy '{}'", s),
                                )
                            })?;
                        }
                        "ram_cap_mib" => eng.ram_cap_mib = parse_u32(val, line_no)?,
                        "restart" => {
                            let s = parse_string(val, line_no)?;
                            eng.restart = RestartPolicy::parse(&s).ok_or_else(|| {
                                ManifestError::new(line_no, format!("invalid restart '{}'", s))
                            })?;
                        }
                        "backoff_ms" => eng.backoff_ms = parse_u32(val, line_no)?,
                        "max_restarts" => eng.max_restarts = parse_u32(val, line_no)?,
                        "caps" | "capabilities" => eng.caps = parse_string_array(val, line_no)?,
                        "vpn_egress" => {
                            let s = parse_string(val, line_no)?;
                            eng.vpn_egress = if s.is_empty() { None } else { Some(s) };
                        }
                        "kill_switch" | "vpn_killswitch" => {
                            let s = parse_string(val, line_no)?;
                            eng.kill_switch = KillSwitchMode::parse(&s).ok_or_else(|| {
                                ManifestError::new(line_no, format!("invalid kill_switch '{}'", s))
                            })?;
                        }
                        "dns_leak_guard" => eng.dns_leak_guard = parse_bool(val, line_no)?,
                        "depends_on" | "after" => {
                            eng.depends_on = parse_string_array(val, line_no)?;
                        }
                        other => {
                            return Err(ManifestError::new(
                                line_no,
                                format!("unknown [engine.{}] key '{}'", eng.name, other),
                            ));
                        }
                    }
                }
                Section::EngineCollar(idx) => {
                    let eng = &mut engines[*idx];
                    match key.as_str() {
                        "caps" | "capabilities" => eng.caps = parse_string_array(val, line_no)?,
                        "vpn_egress" => {
                            let s = parse_string(val, line_no)?;
                            eng.vpn_egress = if s.is_empty() { None } else { Some(s) };
                        }
                        "kill_switch" | "vpn_killswitch" => {
                            let s = parse_string(val, line_no)?;
                            eng.kill_switch = KillSwitchMode::parse(&s).ok_or_else(|| {
                                ManifestError::new(
                                    line_no,
                                    format!("invalid vpn_killswitch '{}'", s),
                                )
                            })?;
                        }
                        "dns_leak_guard" => eng.dns_leak_guard = parse_bool(val, line_no)?,
                        other => {
                            return Err(ManifestError::new(
                                line_no,
                                format!("unknown [engine.{}.collar] key '{}'", eng.name, other),
                            ));
                        }
                    }
                }
                Section::EngineHealthcheck(idx) => {
                    let eng = &mut engines[*idx];
                    let hc = eng.healthcheck.get_or_insert_with(HealthCheckSpec::default);
                    match key.as_str() {
                        "kind" => {
                            let s = parse_string(val, line_no)?;
                            hc.kind = HealthCheckKind::parse(&s).ok_or_else(|| {
                                ManifestError::new(
                                    line_no,
                                    format!("invalid healthcheck kind '{}'", s),
                                )
                            })?;
                        }
                        "target" => hc.target = parse_string(val, line_no)?,
                        "interval_secs" => hc.interval_secs = parse_u32(val, line_no)?,
                        "timeout_ms" => hc.timeout_ms = parse_u32(val, line_no)?,
                        "retries" => hc.retries = parse_u32(val, line_no)? as u8,
                        other => {
                            return Err(ManifestError::new(
                                line_no,
                                format!(
                                    "unknown [engine.{}.healthcheck] key '{}'",
                                    eng.name, other
                                ),
                            ));
                        }
                    }
                }
                Section::EngineRoutes(idx) => {
                    let eng = &mut engines[*idx];
                    let tbl = parse_inline_table(val, line_no)?;
                    let upstream = tbl
                        .get("upstream")
                        .ok_or_else(|| {
                            ManifestError::new(line_no, "route inline table missing 'upstream'")
                        })?
                        .clone();
                    let tls = match tbl.get("tls") {
                        Some(s) => TlsMode::parse(s).ok_or_else(|| {
                            ManifestError::new(line_no, format!("invalid tls mode '{}'", s))
                        })?,
                        None => TlsMode::Acme,
                    };
                    let auth = match tbl.get("auth") {
                        Some(s) => AuthMode::parse(s).ok_or_else(|| {
                            ManifestError::new(line_no, format!("invalid auth mode '{}'", s))
                        })?,
                        None => AuthMode::Shibari,
                    };
                    let css_inject = tbl.get("css_inject").cloned().filter(|s| !s.is_empty());
                    eng.routes.push(RouteSpec {
                        host: key,
                        upstream,
                        tls,
                        auth,
                        css_inject,
                    });
                }
                Section::EngineTimers(idx) => {
                    let eng = &mut engines[*idx];
                    let tbl = parse_inline_table(val, line_no)?;
                    let sched_str = tbl.get("schedule").ok_or_else(|| {
                        ManifestError::new(line_no, "timer inline table missing 'schedule'")
                    })?;
                    let schedule = TimerSchedule::parse(sched_str).ok_or_else(|| {
                        ManifestError::new(
                            line_no,
                            format!("invalid timer schedule '{}'", sched_str),
                        )
                    })?;
                    let command = tbl
                        .get("command")
                        .ok_or_else(|| {
                            ManifestError::new(line_no, "timer inline table missing 'command'")
                        })?
                        .clone();
                    let enabled = match tbl.get("enabled") {
                        Some(s) => parse_bool(s, line_no)?,
                        None => true,
                    };
                    eng.timers.push(TimerSpec {
                        name: key,
                        schedule,
                        command,
                        enabled,
                    });
                }
            }
        }

        Ok(Self {
            server,
            denim,
            engines,
        })
    }

    /// Serialize this manifest into canonical `/system/server.toml` format.
    pub fn to_toml(&self) -> String {
        let mut out = String::new();
        out.push_str("# /system/server.toml — SexOS Server Edition Declarative Control Plane\n\n");
        out.push_str("[server]\n");
        out.push_str(&format!(
            "hostname = \"{}\"\n",
            escape_toml(&self.server.hostname)
        ));
        out.push_str(&format!(
            "profile = \"{}\"\n",
            self.server.profile.as_str()
        ));
        out.push_str(&format!(
            "edition = \"{}\"\n",
            escape_toml(&self.server.edition)
        ));
        out.push_str(&format!(
            "ota_channel = \"{}\"\n",
            escape_toml(&self.server.ota_channel)
        ));
        out.push_str(&format!(
            "listen_addr = \"{}\"\n",
            escape_toml(&self.server.listen_addr)
        ));
        out.push_str(&format!("ram_total_mib = {}\n", self.server.ram_total_mib));
        out.push_str(&format!("swap_total_mib = {}\n", self.server.swap_total_mib));
        if let Some(ref tn) = self.server.mesh_tailnet {
            out.push_str(&format!("mesh_tailnet = \"{}\"\n", escape_toml(tn)));
        }

        out.push_str("\n[denim]\n");
        out.push_str(&format!("enabled = {}\n", self.denim.enabled));
        out.push_str(&format!(
            "sweep_interval_ms = {}\n",
            self.denim.sweep_interval_ms
        ));
        out.push_str(&format!(
            "default_policy = \"{}\"\n",
            self.denim.default_policy.as_str()
        ));
        out.push_str(&format!(
            "target_ratio_x10 = {}\n",
            self.denim.target_ratio_x10
        ));
        out.push_str(&format!("max_slab_mib = {}\n", self.denim.max_slab_mib));

        for eng in &self.engines {
            out.push_str(&format!("\n[engine.{}]\n", eng.name));
            if !eng.description.is_empty() {
                out.push_str(&format!(
                    "description = \"{}\"\n",
                    escape_toml(&eng.description)
                ));
            }
            out.push_str(&format!("enabled = {}\n", eng.enabled));
            out.push_str(&format!("binary = \"{}\"\n", escape_toml(&eng.binary)));
            out.push_str(&format!("pku_key = {}\n", eng.pku_key));
            out.push_str(&format!(
                "denim_policy = \"{}\"\n",
                eng.denim_policy.as_str()
            ));
            out.push_str(&format!("ram_cap_mib = {}\n", eng.ram_cap_mib));
            out.push_str(&format!("restart = \"{}\"\n", eng.restart.as_str()));
            out.push_str(&format!("backoff_ms = {}\n", eng.backoff_ms));
            out.push_str(&format!("max_restarts = {}\n", eng.max_restarts));
            if !eng.depends_on.is_empty() {
                out.push_str(&format!(
                    "depends_on = {}\n",
                    format_string_array(&eng.depends_on)
                ));
            }

            // [engine.<name>.collar]
            if !eng.caps.is_empty()
                || eng.vpn_egress.is_some()
                || eng.kill_switch != KillSwitchMode::Off
                || eng.dns_leak_guard
            {
                out.push_str(&format!("\n[engine.{}.collar]\n", eng.name));
                if !eng.caps.is_empty() {
                    out.push_str(&format!(
                        "capabilities = {}\n",
                        format_string_array(&eng.caps)
                    ));
                }
                if let Some(ref region) = eng.vpn_egress {
                    out.push_str(&format!("vpn_egress = \"{}\"\n", escape_toml(region)));
                }
                out.push_str(&format!(
                    "vpn_killswitch = \"{}\"\n",
                    eng.kill_switch.as_str()
                ));
                out.push_str(&format!("dns_leak_guard = {}\n", eng.dns_leak_guard));
            }

            // [engine.<name>.healthcheck]
            if let Some(ref hc) = eng.healthcheck {
                out.push_str(&format!("\n[engine.{}.healthcheck]\n", eng.name));
                out.push_str(&format!("kind = \"{}\"\n", hc.kind.as_str()));
                out.push_str(&format!("target = \"{}\"\n", escape_toml(&hc.target)));
                out.push_str(&format!("interval_secs = {}\n", hc.interval_secs));
                out.push_str(&format!("timeout_ms = {}\n", hc.timeout_ms));
                out.push_str(&format!("retries = {}\n", hc.retries));
            }

            // [engine.<name>.timers]
            if !eng.timers.is_empty() {
                out.push_str(&format!("\n[engine.{}.timers]\n", eng.name));
                for t in &eng.timers {
                    out.push_str(&format!(
                        "\"{}\" = {{ schedule = \"{}\", command = \"{}\", enabled = {} }}\n",
                        escape_toml(&t.name),
                        escape_toml(&t.schedule.as_toml_value()),
                        escape_toml(&t.command),
                        t.enabled
                    ));
                }
            }

            // [engine.<name>.routes]
            if !eng.routes.is_empty() {
                out.push_str(&format!("\n[engine.{}.routes]\n", eng.name));
                for r in &eng.routes {
                    let mut fields = vec![
                        format!("upstream = \"{}\"", escape_toml(&r.upstream)),
                        format!("tls = \"{}\"", r.tls.as_str()),
                        format!("auth = \"{}\"", r.auth.as_str()),
                    ];
                    if let Some(ref css) = r.css_inject {
                        fields.push(format!("css_inject = \"{}\"", escape_toml(css)));
                    }
                    out.push_str(&format!(
                        "\"{}\" = {{ {} }}\n",
                        escape_toml(&r.host),
                        fields.join(", ")
                    ));
                }
            }
        }
        out
    }

    /// Built-in preset for **`zima`** (Home NAS: 12-thread i5-1235U, 15 GiB RAM, 38 TB).
    /// Re-enables Gaze/Immich photos, MinIO S3, local `*Arr`/torrent, and Eliza/Agent.
    pub fn preset_zima() -> Self {
        let server = ServerConfig {
            hostname: String::from("zima"),
            profile: ServerProfile::Nas,
            edition: String::from("server"),
            ota_channel: String::from("server"),
            listen_addr: String::from("0.0.0.0:8080"),
            ram_total_mib: 15_360,
            swap_total_mib: 0,
            mesh_tailnet: Some(String::from("sexos.ts.net")),
        };
        let denim = DenimConfig {
            enabled: true,
            sweep_interval_ms: 4_000,
            default_policy: DenimPolicy::Standard,
            target_ratio_x10: 38,
            max_slab_mib: 2_048,
        };

        let mut edge = EngineSpec::new("sex-edge", "/programs/sex-edge", 1);
        edge.description =
            String::from("TLS 1.3/ACME/H3 reverse proxy, DNS adblock, WG mesh, mDNS & STUN/TURN");
        edge.denim_policy = DenimPolicy::Pinned;
        edge.ram_cap_mib = 48;
        edge.depends_on = vec![String::from("sexnet"), String::from("shibari")];
        edge.caps = vec![
            String::from("+net:bind:53,80,443,853,3478,41641"),
            String::from("+net:wg-mesh"),
            String::from("+fs:/system/certs:rw"),
        ];
        edge.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Http,
            target: String::from("http://127.0.0.1:8082/health"),
            interval_secs: 10,
            timeout_ms: 1000,
            retries: 3,
        });
        edge.routes = vec![RouteSpec {
            host: String::from("dns.zima.lan"),
            upstream: String::from("ring://sex-edge/dns-admin"),
            tls: TlsMode::Internal,
            auth: AuthMode::Shibari,
            css_inject: None,
        }];

        let mut ops = EngineSpec::new("sex-ops", "/programs/sex-ops", 5);
        ops.description =
            String::from("Unified Server Dashboard Workspace, DAG supervisor, telemetry & OTA");
        ops.denim_policy = DenimPolicy::Pinned;
        ops.ram_cap_mib = 24;
        ops.depends_on = vec![
            String::from("sexinit"),
            String::from("collar"),
            String::from("denim"),
            String::from("sex-edge"),
        ];
        ops.caps = vec![
            String::from("+sv:control"),
            String::from("+collar:audit"),
            String::from("+denim:stats"),
            String::from("+fs:/system/server.toml:rw"),
        ];
        ops.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Http,
            target: String::from("http://127.0.0.1:8080/api/v1/status"),
            interval_secs: 10,
            timeout_ms: 1000,
            retries: 3,
        });
        ops.routes = vec![RouteSpec {
            host: String::from("dash.zima.lan"),
            upstream: String::from("ring://sex-ops/webui"),
            tls: TlsMode::Internal,
            auth: AuthMode::Shibari,
            css_inject: None,
        }];

        let mut vault = EngineSpec::new("sex-vault", "/programs/sex-vault", 4);
        vault.description =
            String::from("SEXFS2 NAS (X9/SMB3), Gaze Photos (Immich), MinIO S3 & SMART/RAID");
        vault.denim_policy = DenimPolicy::Pinned;
        vault.ram_cap_mib = 96;
        vault.depends_on = vec![
            String::from("sexfiles"),
            String::from("sexstore"),
            String::from("sex-edge"),
        ];
        vault.caps = vec![
            String::from("+fs:/srv:rw"),
            String::from("+disk:smart"),
            String::from("+net:smb,x9,s3"),
            String::from("+gpu:vaapi"),
        ];
        vault.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Ring,
            target: String::from("ring://sex-vault/health"),
            interval_secs: 15,
            timeout_ms: 2000,
            retries: 3,
        });
        vault.timers = vec![TimerSpec {
            name: String::from("smart-poll"),
            schedule: TimerSchedule::IntervalSecs(300),
            command: String::from("sexdrive smart --all"),
            enabled: true,
        }];
        vault.routes = vec![
            RouteSpec {
                host: String::from("photos.zima.lan"),
                upstream: String::from("ring://sex-vault/gaze"),
                tls: TlsMode::Internal,
                auth: AuthMode::Shibari,
                css_inject: None,
            },
            RouteSpec {
                host: String::from("s3.zima.lan"),
                upstream: String::from("ring://sex-vault/s3"),
                tls: TlsMode::Internal,
                auth: AuthMode::None,
                css_inject: None,
            },
        ];

        let mut media = EngineSpec::new("sex-media-srv", "/programs/sex-media-srv", 2);
        media.description =
            String::from("Jellyfin/Subsonic/OPDS/Audiobookshelf + Intel QSV/VAAPI transcode");
        media.denim_policy = DenimPolicy::Standard;
        media.ram_cap_mib = 192;
        media.depends_on = vec![
            String::from("sex-vault"),
            String::from("sex-edge"),
            String::from("sexstore"),
        ];
        media.caps = vec![
            String::from("+fs:/srv/media:ro"),
            String::from("+gpu:vaapi,qsv"),
            String::from("+store:media"),
        ];
        media.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Http,
            target: String::from("http://127.0.0.1:8096/System/Info/Public"),
            interval_secs: 20,
            timeout_ms: 2000,
            retries: 3,
        });
        media.routes = vec![
            RouteSpec {
                host: String::from("media.zima.lan"),
                upstream: String::from("ring://sex-media-srv/jellyfin"),
                tls: TlsMode::Internal,
                auth: AuthMode::None,
                css_inject: Some(String::from("catppuccin-mocha.css")),
            },
            RouteSpec {
                host: String::from("music.zima.lan"),
                upstream: String::from("ring://sex-media-srv/subsonic"),
                tls: TlsMode::Internal,
                auth: AuthMode::None,
                css_inject: None,
            },
            RouteSpec {
                host: String::from("books.zima.lan"),
                upstream: String::from("ring://sex-media-srv/opds"),
                tls: TlsMode::Internal,
                auth: AuthMode::Shibari,
                css_inject: None,
            },
        ];

        let mut acquire = EngineSpec::new("sex-acquire", "/programs/sex-acquire", 3);
        acquire.description =
            String::from("Re-enabled local Torrent, Torznab, RSS & *Arr automation over VPN");
        acquire.denim_policy = DenimPolicy::AggressiveIdle;
        acquire.ram_cap_mib = 64;
        acquire.depends_on = vec![
            String::from("sexnet"),
            String::from("sex-vault"),
            String::from("sex-edge"),
        ];
        acquire.caps = vec![
            String::from("+net:vpn-egress"),
            String::from("+fs:/srv/media:rw"),
            String::from("+store:acquire"),
        ];
        acquire.vpn_egress = Some(String::from("ch-zurich"));
        acquire.kill_switch = KillSwitchMode::Strict;
        acquire.dns_leak_guard = true;
        acquire.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Ring,
            target: String::from("ring://sex-acquire/health"),
            interval_secs: 30,
            timeout_ms: 2000,
            retries: 4,
        });
        acquire.timers = vec![TimerSpec {
            name: String::from("rss-sync"),
            schedule: TimerSchedule::IntervalSecs(900),
            command: String::from("swingers rss-sync"),
            enabled: true,
        }];
        acquire.routes = vec![RouteSpec {
            host: String::from("acquire.zima.lan"),
            upstream: String::from("ring://sex-acquire/webui"),
            tls: TlsMode::Internal,
            auth: AuthMode::Shibari,
            css_inject: None,
        }];

        let mut agent = EngineSpec::new("sex-agent", "/programs/sex-agent", 6);
        agent.description =
            String::from("Re-enabled Eliza/Tether gateway, voice API & automation pollers");
        agent.denim_policy = DenimPolicy::AggressiveIdle;
        agent.ram_cap_mib = 48;
        agent.depends_on = vec![String::from("sex-edge"), String::from("sexstore")];
        agent.caps = vec![String::from("+net:outbound"), String::from("+store:agent")];
        agent.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Ring,
            target: String::from("ring://sex-agent/health"),
            interval_secs: 30,
            timeout_ms: 1500,
            retries: 3,
        });

        let mut comms = EngineSpec::new("sex-comms", "/programs/sex-comms", 7);
        comms.description = String::from("Native Rust Matrix homeserver (Phase 4)");
        comms.enabled = false;
        comms.denim_policy = DenimPolicy::Standard;
        comms.ram_cap_mib = 48;
        comms.depends_on = vec![String::from("sex-edge"), String::from("sexstore")];
        comms.caps = vec![String::from("+net:federation"), String::from("+store:comms")];

        let mut vmm = EngineSpec::new("drag-vmm", "/programs/drag", 8);
        vmm.description = String::from("Denim-compressed microVM escape hatch (Dispatcharr IPTV)");
        vmm.denim_policy = DenimPolicy::DeepFreeze;
        vmm.ram_cap_mib = 256;
        vmm.depends_on = vec![String::from("sex-vault"), String::from("sex-edge")];
        vmm.caps = vec![
            String::from("+vmm:vmx"),
            String::from("+fs:/srv/iptv:rw"),
            String::from("+net:virtio"),
        ];
        vmm.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Tcp,
            target: String::from("127.0.0.1:9191"),
            interval_secs: 30,
            timeout_ms: 3000,
            retries: 3,
        });
        vmm.routes = vec![RouteSpec {
            host: String::from("tv.zima.lan"),
            upstream: String::from("tcp://127.0.0.1:9191"),
            tls: TlsMode::Internal,
            auth: AuthMode::Shibari,
            css_inject: None,
        }];

        Self {
            server,
            denim,
            engines: vec![edge, ops, vault, media, acquire, agent, comms, vmm],
        }
    }

    /// Built-in preset for **`narwal`** (Public VPS: 4 vCPU, 15 GiB RAM, 0 MiB swap).
    /// Replaces 38 active + 13 dormant Podman containers with 8 native engines.
    pub fn preset_narwal() -> Self {
        let server = ServerConfig {
            hostname: String::from("narwal"),
            profile: ServerProfile::Vps,
            edition: String::from("server"),
            ota_channel: String::from("server"),
            listen_addr: String::from("0.0.0.0:8080"),
            ram_total_mib: 15_360,
            swap_total_mib: 0,
            mesh_tailnet: Some(String::from("narwallagram.com")),
        };
        let denim = DenimConfig {
            enabled: true,
            sweep_interval_ms: 3_000,
            default_policy: DenimPolicy::Standard,
            target_ratio_x10: 40,
            max_slab_mib: 2_048,
        };

        let mut edge = EngineSpec::new("sex-edge", "/programs/sex-edge", 1);
        edge.description =
            String::from("Public TLS1.3/ACME/H3 ingress, AdGuard DNS, Headscale, WG, coturn, RustDesk");
        edge.denim_policy = DenimPolicy::Pinned;
        edge.ram_cap_mib = 96;
        edge.depends_on = vec![String::from("sexnet"), String::from("shibari")];
        edge.caps = vec![
            String::from("+net:bind:53,80,443,853,3478,21115-21119,41641"),
            String::from("+net:wg-mesh"),
            String::from("+fs:/system/certs:rw"),
        ];
        edge.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Http,
            target: String::from("http://127.0.0.1:8082/health"),
            interval_secs: 10,
            timeout_ms: 1000,
            retries: 3,
        });
        edge.routes = vec![RouteSpec {
            host: String::from("mesh.narwallagram.com"),
            upstream: String::from("ring://sex-edge/headscale"),
            tls: TlsMode::Acme,
            auth: AuthMode::Shibari,
            css_inject: None,
        }];

        let mut ops = EngineSpec::new("sex-ops", "/programs/sex-ops", 5);
        ops.description =
            String::from("Server Dashboard Workspace (replaces Homarr, Dashdot, Glances, Cockpit)");
        ops.denim_policy = DenimPolicy::Pinned;
        ops.ram_cap_mib = 28;
        ops.depends_on = vec![
            String::from("sexinit"),
            String::from("collar"),
            String::from("denim"),
            String::from("sex-edge"),
        ];
        ops.caps = vec![
            String::from("+sv:control"),
            String::from("+collar:audit"),
            String::from("+denim:stats"),
            String::from("+fs:/system/server.toml:rw"),
        ];
        ops.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Http,
            target: String::from("http://127.0.0.1:8080/api/v1/status"),
            interval_secs: 10,
            timeout_ms: 1000,
            retries: 3,
        });
        ops.routes = vec![RouteSpec {
            host: String::from("dash.narwallagram.com"),
            upstream: String::from("ring://sex-ops/webui"),
            tls: TlsMode::Acme,
            auth: AuthMode::Shibari,
            css_inject: None,
        }];

        let mut vault = EngineSpec::new("sex-vault", "/programs/sex-vault", 4);
        vault.description =
            String::from("Nextcloud WebDAV/CalDAV/CardDAV, MinIO S3 & X9 remote mount to zima");
        vault.denim_policy = DenimPolicy::Pinned;
        vault.ram_cap_mib = 96;
        vault.depends_on = vec![
            String::from("sexfiles"),
            String::from("sexstore"),
            String::from("sex-edge"),
        ];
        vault.caps = vec![
            String::from("+fs:/srv/cloud:rw"),
            String::from("+net:x9-client,s3,dav"),
            String::from("+store:vault"),
        ];
        vault.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Ring,
            target: String::from("ring://sex-vault/health"),
            interval_secs: 15,
            timeout_ms: 1500,
            retries: 3,
        });
        vault.routes = vec![
            RouteSpec {
                host: String::from("cloud.narwallagram.com"),
                upstream: String::from("ring://sex-vault/dav"),
                tls: TlsMode::Acme,
                auth: AuthMode::Shibari,
                css_inject: None,
            },
            RouteSpec {
                host: String::from("s3.narwallagram.com"),
                upstream: String::from("ring://sex-vault/s3"),
                tls: TlsMode::Acme,
                auth: AuthMode::None,
                css_inject: None,
            },
        ];

        let mut media = EngineSpec::new("sex-media-srv", "/programs/sex-media-srv", 2);
        media.description =
            String::from("Jellyfin, Tracearr, Navidrome/Koito, Kavita & Audiobookshelf");
        media.denim_policy = DenimPolicy::Standard;
        media.ram_cap_mib = 160;
        media.depends_on = vec![
            String::from("sex-vault"),
            String::from("sex-edge"),
            String::from("sexstore"),
        ];
        media.caps = vec![String::from("+fs:/srv/media:ro"), String::from("+store:media")];
        media.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Http,
            target: String::from("http://127.0.0.1:8096/System/Info/Public"),
            interval_secs: 20,
            timeout_ms: 2000,
            retries: 3,
        });
        media.routes = vec![
            RouteSpec {
                host: String::from("watch.narwallagram.com"),
                upstream: String::from("ring://sex-media-srv/jellyfin"),
                tls: TlsMode::Acme,
                auth: AuthMode::None,
                css_inject: Some(String::from("narwal-theme.css")),
            },
            RouteSpec {
                host: String::from("listen.narwallagram.com"),
                upstream: String::from("ring://sex-media-srv/subsonic"),
                tls: TlsMode::Acme,
                auth: AuthMode::None,
                css_inject: None,
            },
        ];

        let mut acquire = EngineSpec::new("sex-acquire", "/programs/sex-acquire", 3);
        acquire.description =
            String::from("qBittorrent/Qui, Prowlarr/Jackett, *Arrs, Bazarr & Seerr over VPN");
        acquire.denim_policy = DenimPolicy::AggressiveIdle;
        acquire.ram_cap_mib = 96;
        acquire.depends_on = vec![
            String::from("sexnet"),
            String::from("sexfiles"),
            String::from("sexstore"),
            String::from("sex-edge"),
        ];
        acquire.caps = vec![
            String::from("+net:vpn-egress"),
            String::from("+fs:/srv/media:rw"),
            String::from("+store:acquire"),
        ];
        acquire.vpn_egress = Some(String::from("nl-amsterdam"));
        acquire.kill_switch = KillSwitchMode::Strict;
        acquire.dns_leak_guard = true;
        acquire.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Ring,
            target: String::from("ring://sex-acquire/health"),
            interval_secs: 20,
            timeout_ms: 2000,
            retries: 4,
        });
        acquire.timers = vec![TimerSpec {
            name: String::from("arr-wanted-sync"),
            schedule: TimerSchedule::Cron(String::from("*/15 * * * *")),
            command: String::from("swingers arr-poll"),
            enabled: true,
        }];
        acquire.routes = vec![
            RouteSpec {
                host: String::from("torrent.narwallagram.com"),
                upstream: String::from("ring://sex-acquire/rpc"),
                tls: TlsMode::Acme,
                auth: AuthMode::Shibari,
                css_inject: None,
            },
            RouteSpec {
                host: String::from("arr.narwallagram.com"),
                upstream: String::from("ring://sex-acquire/arr"),
                tls: TlsMode::Acme,
                auth: AuthMode::Shibari,
                css_inject: None,
            },
        ];

        let mut agent = EngineSpec::new("sex-agent", "/programs/sex-agent", 6);
        agent.description =
            String::from("narhorn-bridge WS, Dograh voice API & 4 native HTTP cron pollers");
        agent.denim_policy = DenimPolicy::AggressiveIdle;
        agent.ram_cap_mib = 48;
        agent.depends_on = vec![String::from("sex-edge"), String::from("sexstore")];
        agent.caps = vec![
            String::from("+net:outbound"),
            String::from("+store:agent"),
            String::from("+audio:speech"),
        ];
        agent.timers = vec![
            TimerSpec {
                name: String::from("tweet-fetcher"),
                schedule: TimerSchedule::Cron(String::from("*/10 * * * *")),
                command: String::from("sex-agent poll tweet"),
                enabled: true,
            },
            TimerSpec {
                name: String::from("iss-proxy"),
                schedule: TimerSchedule::IntervalSecs(60),
                command: String::from("sex-agent poll iss"),
                enabled: true,
            },
        ];
        agent.routes = vec![RouteSpec {
            host: String::from("agent.narwallagram.com"),
            upstream: String::from("ring://sex-agent/ws"),
            tls: TlsMode::Acme,
            auth: AuthMode::Shibari,
            css_inject: None,
        }];

        let mut comms = EngineSpec::new("sex-comms", "/programs/sex-comms", 7);
        comms.description = String::from("Native Rust Matrix homeserver (Phase 4)");
        comms.enabled = false;
        comms.denim_policy = DenimPolicy::Standard;
        comms.ram_cap_mib = 64;
        comms.depends_on = vec![String::from("sex-edge"), String::from("sexstore")];
        comms.caps = vec![String::from("+net:federation"), String::from("+store:comms")];

        let mut vmm = EngineSpec::new("drag-vmm", "/programs/drag", 8);
        vmm.description = String::from(
            "Denim DeepFreeze microVM escape hatch (Collabora, XMeta, Dresby staging)",
        );
        vmm.denim_policy = DenimPolicy::DeepFreeze;
        vmm.ram_cap_mib = 1024;
        vmm.depends_on = vec![String::from("sex-vault"), String::from("sex-edge")];
        vmm.caps = vec![
            String::from("+vmm:vmx"),
            String::from("+fs:/srv/vmm:rw"),
            String::from("+net:virtio"),
        ];
        vmm.healthcheck = Some(HealthCheckSpec {
            kind: HealthCheckKind::Tcp,
            target: String::from("127.0.0.1:9980"),
            interval_secs: 30,
            timeout_ms: 3000,
            retries: 3,
        });
        vmm.routes = vec![RouteSpec {
            host: String::from("office.narwallagram.com"),
            upstream: String::from("tcp://127.0.0.1:9980"),
            tls: TlsMode::Acme,
            auth: AuthMode::Shibari,
            css_inject: None,
        }];

        Self {
            server,
            denim,
            engines: vec![edge, ops, vault, media, acquire, agent, comms, vmm],
        }
    }
}

// ============================================================================
// Minimal zero-dep TOML lexical helpers (`no_std` + `alloc`)
// ============================================================================

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..i],
            _ => {}
        }
    }
    line
}

fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '=' if !in_quotes => return Some((line[..i].trim(), line[i + 1..].trim())),
            _ => {}
        }
    }
    None
}

fn unquote_key(raw: &str) -> Result<String, ManifestError> {
    let t = raw.trim();
    if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        parse_string(t, 0)
    } else {
        Ok(t.to_string())
    }
}

fn parse_string(raw: &str, line_no: usize) -> Result<String, ManifestError> {
    let t = raw.trim();
    if !(t.starts_with('"') && t.ends_with('"') && t.len() >= 2) {
        return Err(ManifestError::new(
            line_no,
            format!("expected quoted string, got '{}'", t),
        ));
    }
    let inner = &t[1..t.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => out.push(other),
                None => {
                    return Err(ManifestError::new(line_no, "trailing backslash in string"));
                }
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn parse_bool(raw: &str, line_no: usize) -> Result<bool, ManifestError> {
    match raw.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(ManifestError::new(
            line_no,
            format!("expected boolean, got '{}'", other),
        )),
    }
}

fn parse_u32(raw: &str, line_no: usize) -> Result<u32, ManifestError> {
    let cleaned: String = raw.trim().chars().filter(|&c| c != '_').collect();
    cleaned.parse::<u32>().map_err(|_| {
        ManifestError::new(line_no, format!("expected unsigned integer, got '{}'", raw))
    })
}

fn parse_string_array(raw: &str, line_no: usize) -> Result<Vec<String>, ManifestError> {
    let t = raw.trim();
    if !(t.starts_with('[') && t.ends_with(']')) {
        return Err(ManifestError::new(
            line_no,
            format!("expected array [...], got '{}'", t),
        ));
    }
    let inner = t[1..t.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut items = Vec::new();
    for part in split_top_level(inner, ',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        items.push(parse_string(p, line_no)?);
    }
    Ok(items)
}

fn parse_inline_table(
    raw: &str,
    line_no: usize,
) -> Result<BTreeMap<String, String>, ManifestError> {
    let t = raw.trim();
    if !(t.starts_with('{') && t.ends_with('}')) {
        return Err(ManifestError::new(
            line_no,
            format!("expected inline table {{ ... }}, got '{}'", t),
        ));
    }
    let inner = t[1..t.len() - 1].trim();
    let mut map = BTreeMap::new();
    if inner.is_empty() {
        return Ok(map);
    }
    for part in split_top_level(inner, ',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (k, v) = split_key_value(p).ok_or_else(|| {
            ManifestError::new(line_no, format!("invalid inline table field '{}'", p))
        })?;
        let key = unquote_key(k)?;
        let val = if v.starts_with('"') && v.ends_with('"') {
            parse_string(v, line_no)?
        } else {
            v.trim().to_string()
        };
        map.insert(key, val);
    }
    Ok(map)
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut in_quotes = false;
    let mut escaped = false;
    let mut depth = 0usize;
    for (i, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '[' | '{' if !in_quotes => depth += 1,
            ']' | '}' if !in_quotes => depth = depth.saturating_sub(1),
            c if c == sep && !in_quotes && depth == 0 => {
                out.push(&s[start..i]);
                start = i + ch.len_utf8();
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

fn escape_toml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn format_string_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('"');
        out.push_str(&escape_toml(item));
        out.push('"');
    }
    out.push(']');
    out
}
