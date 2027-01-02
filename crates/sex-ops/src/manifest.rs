// SPDX-License-Identifier: GPL-3.0-only
//! Declarative `/system/server.toml` manifest parser, serializer, validator,
//! and built-in `zima` / `narwal` Server Edition presets.
//!
//! Zero-dependency `#![no_std]` + `alloc` implementation.

extern crate alloc;

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::fmt_fast::{has_control_or_c1, norm_ident_stack, ByteSink, Fnv1aSink};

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

#[inline]
pub(crate) fn is_base_os_service(name: &str) -> bool {
    matches!(
        name,
        "sexnet" | "sexfiles" | "sexstore" | "collar" | "denim" | "sexinit" | "shibari"
    )
}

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
        let t = s.trim();
        if t.eq_ignore_ascii_case("nas") {
            Some(Self::Nas)
        } else if t.eq_ignore_ascii_case("vps") {
            Some(Self::Vps)
        } else if t.eq_ignore_ascii_case("edge") {
            Some(Self::Edge)
        } else if t.eq_ignore_ascii_case("custom") {
            Some(Self::Custom)
        } else {
            None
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
        let mut buf = [0u8; 32];
        match norm_ident_stack(s, &mut buf)? {
            b"pinned" => Some(Self::Pinned),
            b"standard" => Some(Self::Standard),
            b"aggressiveidle" => Some(Self::AggressiveIdle),
            b"deepfreeze" => Some(Self::DeepFreeze),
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
        let t = s.trim();
        if t.eq_ignore_ascii_case("always") {
            Some(Self::Always)
        } else if t.eq_ignore_ascii_case("on-failure")
            || t.eq_ignore_ascii_case("on_failure")
            || t.eq_ignore_ascii_case("onfailure")
        {
            Some(Self::OnFailure)
        } else if t.eq_ignore_ascii_case("never") || t.eq_ignore_ascii_case("no") {
            Some(Self::Never)
        } else {
            None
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
        let mut buf = [0u8; 32];
        match norm_ident_stack(s, &mut buf)? {
            b"off" | b"none" | b"false" => Some(Self::Off),
            b"strict" | b"true" => Some(Self::Strict),
            b"splitappbypass" | b"split" => Some(Self::SplitAppBypass),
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
        let t = s.trim();
        if t.eq_ignore_ascii_case("http") || t.eq_ignore_ascii_case("https") {
            Some(Self::Http)
        } else if t.eq_ignore_ascii_case("tcp") {
            Some(Self::Tcp)
        } else if t.eq_ignore_ascii_case("ring") || t.eq_ignore_ascii_case("pdx") {
            Some(Self::Ring)
        } else {
            None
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
        if has_control_or_c1(t) {
            return None;
        }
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
        let t = s.trim();
        if t.eq_ignore_ascii_case("acme") {
            Some(Self::Acme)
        } else if t.eq_ignore_ascii_case("internal") || t.eq_ignore_ascii_case("tailnet") {
            Some(Self::Internal)
        } else if t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("none") {
            Some(Self::Off)
        } else {
            None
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
        let t = s.trim();
        if t.eq_ignore_ascii_case("shibari") {
            Some(Self::Shibari)
        } else if t.eq_ignore_ascii_case("basic") {
            Some(Self::Basic)
        } else if t.eq_ignore_ascii_case("none")
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("public")
        {
            Some(Self::None)
        } else {
            None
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

    /// Compute a deterministic 64-bit FNV-1a fingerprint of the serialized manifest
    /// without allocating an intermediate TOML string.
    pub fn fingerprint(&self) -> u64 {
        let mut sink = Fnv1aSink::new();
        self.write_toml_to(&mut sink);
        sink.finish()
    }

    /// Count structural validation errors without allocating error messages.
    /// Guaranteed to equal `self.validate().err().map_or(0, |v| v.len())`.
    /// Zero heap allocations when `engines.len() <= 64` and total routes `<= 64`.
    pub(crate) fn validation_error_count(&self) -> usize {
        let mut count = 0usize;
        if self.server.hostname.trim().is_empty() {
            count += 1;
        }
        if self.server.ram_total_mib == 0 {
            count += 1;
        }
        if self.denim.enabled && self.denim.sweep_interval_ms == 0 {
            count += 1;
        }

        let n = self.engines.len();
        if n <= 64 {
            let mut eng_names = [""; 64];
            let mut eng_count = 0usize;
            let mut route_stack = [""; 64];
            let mut route_count = 0usize;
            let mut route_overflow: Option<Vec<&str>> = None;

            for eng in &self.engines {
                if eng.name.trim().is_empty() {
                    count += 1;
                    continue;
                }
                eng_names[eng_count] = eng.name.as_str();
                eng_count += 1;
                if eng.binary.trim().is_empty() {
                    count += 1;
                }
                if eng.pku_key > MAX_PKU_KEY {
                    count += 1;
                }
                if eng.ram_cap_mib == 0 {
                    count += 1;
                }
                if eng.depends_on.iter().any(|d| d == &eng.name) {
                    count += 1;
                }
                if eng.kill_switch == KillSwitchMode::Strict
                    && eng.vpn_egress.is_none()
                    && !eng.caps.iter().any(|c| c.contains("vpn"))
                {
                    count += 1;
                }
                if let Some(hc) = &eng.healthcheck {
                    if hc.target.trim().is_empty() || hc.interval_secs == 0 || hc.timeout_ms == 0 {
                        count += 1;
                    }
                }
                for route in &eng.routes {
                    if route.host.trim().is_empty() || route.upstream.trim().is_empty() {
                        count += 1;
                    } else if let Some(ref mut v) = route_overflow {
                        v.push(route.host.as_str());
                    } else if route_count < 64 {
                        route_stack[route_count] = route.host.as_str();
                        route_count += 1;
                    } else {
                        let mut v = Vec::with_capacity(96);
                        v.extend_from_slice(&route_stack);
                        v.push(route.host.as_str());
                        route_overflow = Some(v);
                    }
                }
            }

            let eng_slice = &mut eng_names[..eng_count];
            eng_slice.sort_unstable();
            let mut uniq_len = 0usize;
            for i in 0..eng_count {
                if uniq_len > 0 && eng_slice[i] == eng_slice[uniq_len - 1] {
                    count += 1;
                } else {
                    eng_slice[uniq_len] = eng_slice[i];
                    uniq_len += 1;
                }
            }
            let uniq_eng = &eng_slice[..uniq_len];

            if let Some(mut rv) = route_overflow {
                rv.sort_unstable();
                for w in rv.windows(2) {
                    if w[0] == w[1] {
                        count += 1;
                    }
                }
            } else {
                let rs = &mut route_stack[..route_count];
                rs.sort_unstable();
                for w in rs.windows(2) {
                    if w[0] == w[1] {
                        count += 1;
                    }
                }
            }

            for eng in &self.engines {
                for dep in &eng.depends_on {
                    if !is_base_os_service(dep) && uniq_eng.binary_search(&dep.as_str()).is_err() {
                        count += 1;
                    }
                }
            }
            return count;
        }

        let mut engine_names: Vec<&str> = Vec::with_capacity(n);
        let mut route_hosts: Vec<&str> = Vec::new();

        for eng in &self.engines {
            if eng.name.trim().is_empty() {
                count += 1;
                continue;
            }
            engine_names.push(eng.name.as_str());
            if eng.binary.trim().is_empty() {
                count += 1;
            }
            if eng.pku_key > MAX_PKU_KEY {
                count += 1;
            }
            if eng.ram_cap_mib == 0 {
                count += 1;
            }
            if eng.depends_on.iter().any(|d| d == &eng.name) {
                count += 1;
            }
            if eng.kill_switch == KillSwitchMode::Strict
                && eng.vpn_egress.is_none()
                && !eng.caps.iter().any(|c| c.contains("vpn"))
            {
                count += 1;
            }
            if let Some(hc) = &eng.healthcheck {
                if hc.target.trim().is_empty() || hc.interval_secs == 0 || hc.timeout_ms == 0 {
                    count += 1;
                }
            }
            for route in &eng.routes {
                if route.host.trim().is_empty() || route.upstream.trim().is_empty() {
                    count += 1;
                } else {
                    route_hosts.push(route.host.as_str());
                }
            }
        }

        engine_names.sort_unstable();
        for w in engine_names.windows(2) {
            if w[0] == w[1] {
                count += 1;
            }
        }
        engine_names.dedup();

        route_hosts.sort_unstable();
        for w in route_hosts.windows(2) {
            if w[0] == w[1] {
                count += 1;
            }
        }

        for eng in &self.engines {
            for dep in &eng.depends_on {
                if !is_base_os_service(dep) && engine_names.binary_search(&dep.as_str()).is_err() {
                    count += 1;
                }
            }
        }
        count
    }

    /// Validate structural, dependency, PKU, capability, and route invariants.
    pub fn validate(&self) -> Result<(), Vec<ManifestError>> {
        // Fast zero-alloc check for valid small manifests (99%+ common path).
        if self.validation_error_count() == 0 {
            return Ok(());
        }
        let mut errors = Vec::new();
        if self.server.hostname.trim().is_empty() {
            errors.push(ManifestError::new(0, "[server].hostname must not be empty"));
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

        let mut engine_names: Vec<&str> = Vec::with_capacity(self.engines.len());
        let mut routes: Vec<(&str, &str)> = Vec::new();

        for eng in &self.engines {
            if eng.name.trim().is_empty() {
                errors.push(ManifestError::new(0, "engine name must not be empty"));
                continue;
            }
            engine_names.push(eng.name.as_str());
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
                } else {
                    routes.push((route.host.as_str(), eng.name.as_str()));
                }
            }
        }

        engine_names.sort_unstable();
        for w in engine_names.windows(2) {
            if w[0] == w[1] {
                errors.push(ManifestError::new(
                    0,
                    format!("duplicate engine declaration '{}'", w[0]),
                ));
            }
        }
        engine_names.dedup();

        // Stable sort preserves declaration order for duplicate diagnostics.
        routes.sort_by_key(|&(host, _)| host);
        for w in routes.windows(2) {
            if w[0].0 == w[1].0 {
                errors.push(ManifestError::new(
                    0,
                    format!(
                        "duplicate route host '{}' declared by both '{}' and '{}'",
                        w[1].0, w[0].1, w[1].1
                    ),
                ));
            }
        }

        // Validate that every dependency refers to either a declared engine or a base OS service.
        for eng in &self.engines {
            for dep in &eng.depends_on {
                if !is_base_os_service(dep) && engine_names.binary_search(&dep.as_str()).is_err() {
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
        let mut engines: Vec<EngineSpec> = Vec::with_capacity(8);
        let mut engine_names: Vec<&str> = Vec::with_capacity(8);
        let mut has_explicit_binary: Vec<bool> = Vec::with_capacity(8);
        let mut engine_indices: Option<BTreeMap<&str, usize>> = None;

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

        for (zero_idx, raw_line) in input.lines().enumerate() {
            let line_no = zero_idx + 1;
            let trimmed_raw = raw_line.trim();
            if trimmed_raw.is_empty() || trimmed_raw.as_bytes()[0] == b'#' {
                continue;
            }
            let line = strip_comment(trimmed_raw).trim();
            if line.is_empty() {
                continue;
            }

            if line.as_bytes()[0] == b'[' && line.as_bytes()[line.len() - 1] == b']' {
                let header = line[1..line.len() - 1].trim();
                if header == "server" {
                    section = Section::Server;
                } else if header == "denim" {
                    section = Section::Denim;
                } else if let Some(rest) = header.strip_prefix("engine.") {
                    let (name, sub) = match rest.split_once('.') {
                        Some((n, s)) => (n, Some(s)),
                        None => (rest, None),
                    };
                    if name.is_empty() || has_control_or_c1(name) || name.bytes().any(|b| b == b' ' || b == b'\t') {
                        return Err(ManifestError::new(
                            line_no,
                            format!("unsupported table header '[{}]'", header),
                        ));
                    }
                    let existing = if let Some(ref map) = engine_indices {
                        map.get(name).copied()
                    } else {
                        engine_names.iter().position(|&n| n == name)
                    };
                    let idx = if let Some(idx) = existing {
                        idx
                    } else {
                        let idx = engines.len();
                        let default_pku = ((idx % 14) + 1) as u8;
                        engines.push(EngineSpec::new(name, String::new(), default_pku));
                        engine_names.push(name);
                        has_explicit_binary.push(false);
                        if let Some(ref mut map) = engine_indices {
                            map.insert(name, idx);
                        } else if engines.len() >= 32 {
                            let mut map = BTreeMap::new();
                            for (i, &en) in engine_names.iter().enumerate() {
                                map.insert(en, i);
                            }
                            engine_indices = Some(map);
                        }
                        idx
                    };
                    section = match sub {
                        None => Section::Engine(idx),
                        Some("collar") => Section::EngineCollar(idx),
                        Some("healthcheck") => Section::EngineHealthcheck(idx),
                        Some("routes") => Section::EngineRoutes(idx),
                        Some("timers") => Section::EngineTimers(idx),
                        Some(_) => {
                            return Err(ManifestError::new(
                                line_no,
                                format!("unsupported table header '[{}]'", header),
                            ));
                        }
                    };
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
            let key = unquote_key(raw_key, line_no)?;
            let val = raw_val.trim();

            match section {
                Section::Root => {
                    return Err(ManifestError::new(
                        line_no,
                        format!("key '{}' outside of any [table]", key),
                    ));
                }
                Section::Server => match key.as_ref() {
                    "hostname" => server.hostname = parse_string(val, line_no)?,
                    "profile" => {
                        let s = parse_string_cow(val, line_no)?;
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
                Section::Denim => match key.as_ref() {
                    "enabled" => denim.enabled = parse_bool(val, line_no)?,
                    "sweep_interval_ms" => denim.sweep_interval_ms = parse_u32(val, line_no)?,
                    "default_policy" => {
                        let s = parse_string_cow(val, line_no)?;
                        denim.default_policy = DenimPolicy::parse(&s).ok_or_else(|| {
                            ManifestError::new(line_no, format!("invalid denim policy '{}'", s))
                        })?;
                    }
                    "target_ratio_x10" => {
                        let n = parse_u32(val, line_no)?;
                        denim.target_ratio_x10 = u16::try_from(n).map_err(|_| {
                            ManifestError::new(
                                line_no,
                                format!("target_ratio_x10 {} exceeds u16::MAX", n),
                            )
                        })?;
                    }
                    "max_slab_mib" => denim.max_slab_mib = parse_u32(val, line_no)?,
                    other => {
                        return Err(ManifestError::new(
                            line_no,
                            format!("unknown [denim] key '{}'", other),
                        ));
                    }
                },
                Section::Engine(idx) => {
                    let eng = &mut engines[idx];
                    match key.as_ref() {
                        "description" => eng.description = parse_string(val, line_no)?,
                        "enabled" => eng.enabled = parse_bool(val, line_no)?,
                        "binary" => {
                            eng.binary = parse_string(val, line_no)?;
                            has_explicit_binary[idx] = true;
                        }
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
                            let s = parse_string_cow(val, line_no)?;
                            eng.denim_policy = DenimPolicy::parse(&s).ok_or_else(|| {
                                ManifestError::new(
                                    line_no,
                                    format!("invalid denim_policy '{}'", s),
                                )
                            })?;
                        }
                        "ram_cap_mib" => eng.ram_cap_mib = parse_u32(val, line_no)?,
                        "restart" => {
                            let s = parse_string_cow(val, line_no)?;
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
                            let s = parse_string_cow(val, line_no)?;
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
                    let eng = &mut engines[idx];
                    match key.as_ref() {
                        "caps" | "capabilities" => eng.caps = parse_string_array(val, line_no)?,
                        "vpn_egress" => {
                            let s = parse_string(val, line_no)?;
                            eng.vpn_egress = if s.is_empty() { None } else { Some(s) };
                        }
                        "kill_switch" | "vpn_killswitch" => {
                            let s = parse_string_cow(val, line_no)?;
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
                    let eng = &mut engines[idx];
                    let hc = eng.healthcheck.get_or_insert_with(HealthCheckSpec::default);
                    match key.as_ref() {
                        "kind" => {
                            let s = parse_string_cow(val, line_no)?;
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
                        "retries" => {
                            let n = parse_u32(val, line_no)?;
                            hc.retries = u8::try_from(n).map_err(|_| {
                                ManifestError::new(
                                    line_no,
                                    format!("healthcheck retries {} exceeds u8::MAX", n),
                                )
                            })?;
                        }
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
                    let eng = &mut engines[idx];
                    let mut upstream: Option<String> = None;
                    let mut tls = TlsMode::Acme;
                    let mut auth = AuthMode::Shibari;
                    let mut css_inject: Option<String> = None;
                    visit_inline_table(val, line_no, |k, v| {
                        match k {
                            "upstream" => upstream = Some(v.into_owned()),
                            "tls" => {
                                tls = TlsMode::parse(&v).ok_or_else(|| {
                                    ManifestError::new(line_no, format!("invalid tls mode '{}'", v))
                                })?;
                            }
                            "auth" => {
                                auth = AuthMode::parse(&v).ok_or_else(|| {
                                    ManifestError::new(
                                        line_no,
                                        format!("invalid auth mode '{}'", v),
                                    )
                                })?;
                            }
                            "css_inject" => {
                                css_inject = if v.is_empty() {
                                    None
                                } else {
                                    Some(v.into_owned())
                                };
                            }
                            _ => {}
                        }
                        Ok(())
                    })?;
                    let upstream = upstream.ok_or_else(|| {
                        ManifestError::new(line_no, "route inline table missing 'upstream'")
                    })?;
                    eng.routes.push(RouteSpec {
                        host: key.into_owned(),
                        upstream,
                        tls,
                        auth,
                        css_inject,
                    });
                }
                Section::EngineTimers(idx) => {
                    let eng = &mut engines[idx];
                    let mut schedule: Option<TimerSchedule> = None;
                    let mut command: Option<String> = None;
                    let mut enabled = true;
                    visit_inline_table(val, line_no, |k, v| {
                        match k {
                            "schedule" => {
                                schedule = Some(TimerSchedule::parse(&v).ok_or_else(|| {
                                    ManifestError::new(
                                        line_no,
                                        format!("invalid timer schedule '{}'", v),
                                    )
                                })?);
                            }
                            "command" => command = Some(v.into_owned()),
                            "enabled" => enabled = parse_bool(&v, line_no)?,
                            _ => {}
                        }
                        Ok(())
                    })?;
                    let schedule = schedule.ok_or_else(|| {
                        ManifestError::new(line_no, "timer inline table missing 'schedule'")
                    })?;
                    let command = command.ok_or_else(|| {
                        ManifestError::new(line_no, "timer inline table missing 'command'")
                    })?;
                    eng.timers.push(TimerSpec {
                        name: key.into_owned(),
                        schedule,
                        command,
                        enabled,
                    });
                }
            }
        }

        // Fill default `/programs/<name>` binary path only for engines that omitted `binary`
        // (preserve explicit `binary = ""` so `validate()` rejects it).
        for (eng, explicit) in engines.iter_mut().zip(has_explicit_binary.iter().copied()) {
            if !explicit {
                eng.binary.reserve("/programs/".len() + eng.name.len());
                eng.binary.push_str("/programs/");
                eng.binary.push_str(&eng.name);
            }
        }

        Ok(Self {
            server,
            denim,
            engines,
        })
    }

    fn write_toml_to<S: ByteSink>(&self, out: &mut S) {
        out.write_str("# /system/server.toml — SexOS Server Edition Declarative Control Plane\n\n");
        out.write_str("[server]\nhostname = \"");
        out.write_toml_escaped(&self.server.hostname);
        out.write_str("\"\nprofile = \"");
        out.write_str(self.server.profile.as_str());
        out.write_str("\"\nedition = \"");
        out.write_toml_escaped(&self.server.edition);
        out.write_str("\"\nota_channel = \"");
        out.write_toml_escaped(&self.server.ota_channel);
        out.write_str("\"\nlisten_addr = \"");
        out.write_toml_escaped(&self.server.listen_addr);
        out.write_str("\"\nram_total_mib = ");
        out.write_u64(self.server.ram_total_mib as u64);
        out.write_str("\nswap_total_mib = ");
        out.write_u64(self.server.swap_total_mib as u64);
        out.write_byte(b'\n');
        if let Some(ref tn) = self.server.mesh_tailnet {
            out.write_str("mesh_tailnet = \"");
            out.write_toml_escaped(tn);
            out.write_str("\"\n");
        }

        out.write_str("\n[denim]\nenabled = ");
        out.write_bool(self.denim.enabled);
        out.write_str("\nsweep_interval_ms = ");
        out.write_u64(self.denim.sweep_interval_ms as u64);
        out.write_str("\ndefault_policy = \"");
        out.write_str(self.denim.default_policy.as_str());
        out.write_str("\"\ntarget_ratio_x10 = ");
        out.write_u64(self.denim.target_ratio_x10 as u64);
        out.write_str("\nmax_slab_mib = ");
        out.write_u64(self.denim.max_slab_mib as u64);
        out.write_byte(b'\n');

        for eng in &self.engines {
            out.write_str("\n[engine.");
            out.write_str(&eng.name);
            out.write_str("]\n");
            if !eng.description.is_empty() {
                out.write_str("description = \"");
                out.write_toml_escaped(&eng.description);
                out.write_str("\"\n");
            }
            out.write_str("enabled = ");
            out.write_bool(eng.enabled);
            out.write_str("\nbinary = \"");
            out.write_toml_escaped(&eng.binary);
            out.write_str("\"\npku_key = ");
            out.write_u64(eng.pku_key as u64);
            out.write_str("\ndenim_policy = \"");
            out.write_str(eng.denim_policy.as_str());
            out.write_str("\"\nram_cap_mib = ");
            out.write_u64(eng.ram_cap_mib as u64);
            out.write_str("\nrestart = \"");
            out.write_str(eng.restart.as_str());
            out.write_str("\"\nbackoff_ms = ");
            out.write_u64(eng.backoff_ms as u64);
            out.write_str("\nmax_restarts = ");
            out.write_u64(eng.max_restarts as u64);
            out.write_byte(b'\n');
            if !eng.depends_on.is_empty() {
                out.write_str("depends_on = ");
                out.write_toml_str_array(&eng.depends_on);
                out.write_byte(b'\n');
            }

            // [engine.<name>.collar]
            if !eng.caps.is_empty()
                || eng.vpn_egress.is_some()
                || eng.kill_switch != KillSwitchMode::Off
                || eng.dns_leak_guard
            {
                out.write_str("\n[engine.");
                out.write_str(&eng.name);
                out.write_str(".collar]\n");
                if !eng.caps.is_empty() {
                    out.write_str("capabilities = ");
                    out.write_toml_str_array(&eng.caps);
                    out.write_byte(b'\n');
                }
                if let Some(ref region) = eng.vpn_egress {
                    out.write_str("vpn_egress = \"");
                    out.write_toml_escaped(region);
                    out.write_str("\"\n");
                }
                out.write_str("vpn_killswitch = \"");
                out.write_str(eng.kill_switch.as_str());
                out.write_str("\"\ndns_leak_guard = ");
                out.write_bool(eng.dns_leak_guard);
                out.write_byte(b'\n');
            }

            // [engine.<name>.healthcheck]
            if let Some(ref hc) = eng.healthcheck {
                out.write_str("\n[engine.");
                out.write_str(&eng.name);
                out.write_str(".healthcheck]\nkind = \"");
                out.write_str(hc.kind.as_str());
                out.write_str("\"\ntarget = \"");
                out.write_toml_escaped(&hc.target);
                out.write_str("\"\ninterval_secs = ");
                out.write_u64(hc.interval_secs as u64);
                out.write_str("\ntimeout_ms = ");
                out.write_u64(hc.timeout_ms as u64);
                out.write_str("\nretries = ");
                out.write_u64(hc.retries as u64);
                out.write_byte(b'\n');
            }

            // [engine.<name>.timers]
            if !eng.timers.is_empty() {
                out.write_str("\n[engine.");
                out.write_str(&eng.name);
                out.write_str(".timers]\n");
                for t in &eng.timers {
                    out.write_byte(b'"');
                    out.write_toml_escaped(&t.name);
                    out.write_str("\" = { schedule = \"");
                    match &t.schedule {
                        TimerSchedule::Cron(expr) => {
                            out.write_str("cron:");
                            out.write_toml_escaped(expr);
                        }
                        TimerSchedule::IntervalSecs(secs) => {
                            out.write_str("every:");
                            out.write_u64(*secs);
                            out.write_byte(b's');
                        }
                    }
                    out.write_str("\", command = \"");
                    out.write_toml_escaped(&t.command);
                    out.write_str("\", enabled = ");
                    out.write_bool(t.enabled);
                    out.write_str(" }\n");
                }
            }

            // [engine.<name>.routes]
            if !eng.routes.is_empty() {
                out.write_str("\n[engine.");
                out.write_str(&eng.name);
                out.write_str(".routes]\n");
                for r in &eng.routes {
                    out.write_byte(b'"');
                    out.write_toml_escaped(&r.host);
                    out.write_str("\" = { upstream = \"");
                    out.write_toml_escaped(&r.upstream);
                    out.write_str("\", tls = \"");
                    out.write_str(r.tls.as_str());
                    out.write_str("\", auth = \"");
                    out.write_str(r.auth.as_str());
                    out.write_byte(b'"');
                    if let Some(ref css) = r.css_inject {
                        out.write_str(", css_inject = \"");
                        out.write_toml_escaped(css);
                        out.write_byte(b'"');
                    }
                    out.write_str(" }\n");
                }
            }
        }
    }

    /// Serialize this manifest into canonical `/system/server.toml` format.
    pub fn to_toml(&self) -> String {
        let mut out = String::with_capacity(512 + self.engines.len() * 640);
        self.write_toml_to(&mut out);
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
            target: String::from("http://127.0.0.1:8081/healthz"),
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
            target: String::from("http://127.0.0.1:8096/health"),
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
            target: String::from("http://127.0.0.1:8081/healthz"),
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
            target: String::from("http://127.0.0.1:8096/health"),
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

#[inline]
fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
        } else if b == b'\\' && in_quotes {
            escaped = true;
        } else if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == b'#' && !in_quotes {
            return &line[..i];
        }
        i += 1;
    }
    line
}

#[inline]
fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
        } else if b == b'\\' && in_quotes {
            escaped = true;
        } else if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == b'=' && !in_quotes {
            return Some((line[..i].trim(), line[i + 1..].trim()));
        }
        i += 1;
    }
    None
}

#[inline]
fn unquote_key<'a>(raw: &'a str, line_no: usize) -> Result<Cow<'a, str>, ManifestError> {
    let t = raw.trim();
    let b = t.as_bytes();
    if b.len() >= 2 && b[0] == b'"' && b[b.len() - 1] == b'"' {
        parse_string_cow(t, line_no)
    } else {
        Ok(Cow::Borrowed(t))
    }
}

#[inline]
fn hex_val(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'a'..=b'f' => Some((b - b'a' + 10) as u32),
        b'A'..=b'F' => Some((b - b'A' + 10) as u32),
        _ => None,
    }
}

fn parse_string_cow<'a>(raw: &'a str, line_no: usize) -> Result<Cow<'a, str>, ManifestError> {
    let t = raw.trim();
    let tb = t.as_bytes();
    if !(tb.len() >= 2 && tb[0] == b'"' && tb[tb.len() - 1] == b'"') {
        return Err(ManifestError::new(
            line_no,
            format!("expected quoted string, got '{}'", t),
        ));
    }
    let inner = &t[1..t.len() - 1];
    let ib = inner.as_bytes();

    // Fast path: scan for backslashes or forbidden raw control characters.
    let mut has_escape = false;
    for &b in ib {
        if b == b'\\' {
            has_escape = true;
            break;
        }
        if (b < 0x20 && b != b'\t') || b == 0x7F {
            return Err(ManifestError::new(
                line_no,
                format!("unescaped control character 0x{:02x} in string", b),
            ));
        }
    }
    if !has_escape {
        return Ok(Cow::Borrowed(inner));
    }

    let mut out = String::with_capacity(inner.len());
    let mut i = 0usize;
    let mut chunk_start = 0usize;
    while i < ib.len() {
        let b = ib[i];
        if (b < 0x20 && b != b'\t') || b == 0x7F {
            return Err(ManifestError::new(
                line_no,
                format!("unescaped control character 0x{:02x} in string", b),
            ));
        }
        if b == b'\\' {
            if chunk_start < i {
                out.push_str(&inner[chunk_start..i]);
            }
            i += 1;
            if i >= ib.len() {
                return Err(ManifestError::new(line_no, "trailing backslash in string"));
            }
            match ib[i] {
                b'"' => {
                    out.push('"');
                    i += 1;
                }
                b'\\' => {
                    out.push('\\');
                    i += 1;
                }
                b'n' => {
                    out.push('\n');
                    i += 1;
                }
                b'r' => {
                    out.push('\r');
                    i += 1;
                }
                b't' => {
                    out.push('\t');
                    i += 1;
                }
                b'u' => {
                    if i + 4 >= ib.len() {
                        return Err(ManifestError::new(line_no, "truncated \\uXXXX escape"));
                    }
                    let cp = (hex_val(ib[i + 1])
                        .zip(hex_val(ib[i + 2]))
                        .zip(hex_val(ib[i + 3]))
                        .zip(hex_val(ib[i + 4])))
                    .map(|(((h0, h1), h2), h3)| (h0 << 12) | (h1 << 8) | (h2 << 4) | h3)
                    .and_then(char::from_u32)
                    .ok_or_else(|| {
                        ManifestError::new(line_no, "invalid \\uXXXX unicode escape in string")
                    })?;
                    out.push(cp);
                    i += 5;
                }
                _ => {
                    let ch = inner[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
            chunk_start = i;
        } else {
            i += 1;
        }
    }
    if chunk_start < ib.len() {
        out.push_str(&inner[chunk_start..]);
    }
    Ok(Cow::Owned(out))
}

#[inline]
fn parse_string(raw: &str, line_no: usize) -> Result<String, ManifestError> {
    parse_string_cow(raw, line_no).map(Cow::into_owned)
}

#[inline]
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
    let bytes = raw.trim().as_bytes();
    if bytes.is_empty() || bytes[0] == b'_' || bytes[bytes.len() - 1] == b'_' {
        return Err(ManifestError::new(
            line_no,
            format!("expected unsigned integer, got '{}'", raw),
        ));
    }
    let mut acc = 0u32;
    let mut prev_underscore = false;
    for &b in bytes {
        if b == b'_' {
            if prev_underscore {
                return Err(ManifestError::new(
                    line_no,
                    format!("expected unsigned integer, got '{}'", raw),
                ));
            }
            prev_underscore = true;
            continue;
        }
        prev_underscore = false;
        if !b.is_ascii_digit() {
            return Err(ManifestError::new(
                line_no,
                format!("expected unsigned integer, got '{}'", raw),
            ));
        }
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as u32))
            .ok_or_else(|| {
                ManifestError::new(line_no, format!("unsigned integer overflow '{}'", raw))
            })?;
    }
    Ok(acc)
}

fn parse_string_array(raw: &str, line_no: usize) -> Result<Vec<String>, ManifestError> {
    let t = raw.trim();
    let tb = t.as_bytes();
    if !(tb.len() >= 2 && tb[0] == b'[' && tb[tb.len() - 1] == b']') {
        return Err(ManifestError::new(
            line_no,
            format!("expected array [...], got '{}'", t),
        ));
    }
    let inner = t[1..t.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut items = Vec::with_capacity(4);
    for part in SplitTopLevel::new(inner, b',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        items.push(parse_string(p, line_no)?);
    }
    Ok(items)
}

fn visit_inline_table<'a, F>(raw: &'a str, line_no: usize, mut f: F) -> Result<(), ManifestError>
where
    F: FnMut(&str, Cow<'a, str>) -> Result<(), ManifestError>,
{
    let t = raw.trim();
    let tb = t.as_bytes();
    if !(tb.len() >= 2 && tb[0] == b'{' && tb[tb.len() - 1] == b'}') {
        return Err(ManifestError::new(
            line_no,
            format!("expected inline table {{ ... }}, got '{}'", t),
        ));
    }
    let inner = t[1..t.len() - 1].trim();
    if inner.is_empty() {
        return Ok(());
    }
    for part in SplitTopLevel::new(inner, b',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (k, v) = split_key_value(p).ok_or_else(|| {
            ManifestError::new(line_no, format!("invalid inline table field '{}'", p))
        })?;
        let key = unquote_key(k, line_no)?;
        let vb = v.as_bytes();
        let val = if vb.len() >= 2 && vb[0] == b'"' && vb[vb.len() - 1] == b'"' {
            parse_string_cow(v, line_no)?
        } else {
            Cow::Borrowed(v.trim())
        };
        f(key.as_ref(), val)?;
    }
    Ok(())
}

struct SplitTopLevel<'a> {
    s: &'a str,
    pos: usize,
    sep: u8,
    done: bool,
}

impl<'a> SplitTopLevel<'a> {
    #[inline]
    fn new(s: &'a str, sep: u8) -> Self {
        Self {
            s,
            pos: 0,
            sep,
            done: false,
        }
    }
}

impl<'a> Iterator for SplitTopLevel<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let bytes = self.s.as_bytes();
        let start = self.pos;
        let mut i = start;
        let mut in_quotes = false;
        let mut escaped = false;
        let mut depth = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if escaped {
                escaped = false;
            } else if b == b'\\' && in_quotes {
                escaped = true;
            } else if b == b'"' {
                in_quotes = !in_quotes;
            } else if !in_quotes && (b == b'[' || b == b'{') {
                depth += 1;
            } else if !in_quotes && (b == b']' || b == b'}') {
                depth = depth.saturating_sub(1);
            } else if b == self.sep && !in_quotes && depth == 0 {
                self.pos = i + 1;
                return Some(&self.s[start..i]);
            }
            i += 1;
        }
        self.done = true;
        Some(&self.s[start..])
    }
}
