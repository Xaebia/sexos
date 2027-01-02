// SPDX-License-Identifier: GPL-3.0-only
//! Declarative zero-trust app capability profile engine (`#![no_std]` + `alloc`).
//!
//! Enforces three isolated capability boundaries per application:
//! 1. **Filesystem path-jail rules** (`ReadOnly`, `ReadWrite`, `Deny`) with
//!    canonical `..` traversal normalization, component-boundary matching,
//!    and longest-prefix precedence (default-deny).
//! 2. **Network domain/port allowlists** supporting exact hostnames and
//!    single-prefix subdomain wildcards (`*.example.com`, which never matches
//!    the bare apex `example.com` or sibling suffixes like `evil-example.com`).
//! 3. **One-shot and time-bounded device leases** (`Camera`, `Microphone`,
//!    `Clipboard`, `ScreenCapture`, `UsbRaw`) with explicit expiry, single-use
//!    consumption, and immediate revocation.

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

const IDX_EMPTY: u32 = u32::MAX;

#[inline]
fn hash_bytes_fast(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0x517c_c1b7_2722_0a95 ^ (bytes.len() as u64);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let word = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = (h.rotate_left(5) ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 32)
}

#[inline]
const fn hash_u32(v: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B1)) as usize
}

#[inline]
const fn hash_u64(v: u64) -> usize {
    let x = v ^ (v >> 30);
    let x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = x ^ (x >> 27);
    x.wrapping_mul(0x94d0_49bb_1331_11eb) as usize
}

/// Filesystem access level granted by a path-jail rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FsAccess {
    /// Explicitly block all reads and writes under this path prefix.
    Deny,
    /// Permit reads only; writes are denied.
    ReadOnly,
    /// Permit both reads and writes.
    ReadWrite,
}

impl FsAccess {
    /// Restriction rank used to break ties when two rules share an identical
    /// normalized path: higher rank is more restrictive (`Deny` > `ReadOnly` > `ReadWrite`).
    const fn restrictiveness(self) -> u8 {
        match self {
            Self::ReadWrite => 0,
            Self::ReadOnly => 1,
            Self::Deny => 2,
        }
    }
}

/// Requested filesystem operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FsOp {
    Read,
    Write,
}

/// Reason a path failed canonicalization before rule matching.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PathError {
    Empty,
    NotAbsolute,
    NullByte,
    TraversalEscape,
}

/// Outcome of evaluating a filesystem or network policy check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AccessDecision {
    Allow,
    Deny(AccessDenyReason),
}

impl AccessDecision {
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::Allow)
    }
}

/// Detailed reason a zero-trust capability check returned `Deny`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AccessDenyReason {
    UnknownApp,
    InvalidPath(PathError),
    NoMatchingRule,
    ExplicitDeny,
    ReadOnlyPath,
    InvalidDomain,
    DomainNotAllowed,
    PortNotAllowed,
}

/// A single filesystem path-jail rule bound to a canonicalized absolute prefix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FsRule {
    pub path: String,
    pub access: FsAccess,
}

impl FsRule {
    /// Construct a validated filesystem rule by canonicalizing `path`.
    pub fn new(path: &str, access: FsAccess) -> Result<Self, PathError> {
        let normalized = normalize_path(path)?;
        Ok(Self {
            path: normalized,
            access,
        })
    }
}

/// Allowed destination port specification for a network allowlist rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortSpec {
    /// Only one exact TCP/UDP port is allowed.
    Exact(u16),
    /// Inclusive port range `[start, end]`.
    Range { start: u16, end: u16 },
}

impl PortSpec {
    pub const fn matches(self, port: u16) -> bool {
        match self {
            Self::Exact(p) => port == p,
            Self::Range { start, end } => start <= end && port >= start && port <= end,
        }
    }
}

/// Domain pattern matcher for a network allowlist rule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DomainPattern {
    /// Exact lowercase hostname (e.g. `api.example.com`).
    Exact(String),
    /// Subdomain wildcard `*.<suffix>` (e.g. `*.example.com`).
    /// Matches `a.example.com` and `a.b.example.com`, but NOT `example.com`.
    Wildcard(String),
}

impl DomainPattern {
    /// Parse a domain pattern (`example.com` or `*.example.com`).
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.strip_suffix('.').unwrap_or(raw);
        if let Some(suffix) = trimmed.strip_prefix("*.") {
            let norm = normalize_domain(suffix)?;
            // Require at least two labels in wildcard suffix (reject `*.com` or `*`).
            if !norm.contains('.') {
                return None;
            }
            Some(Self::Wildcard(norm))
        } else {
            let norm = normalize_domain(trimmed)?;
            Some(Self::Exact(norm))
        }
    }

    /// Returns `true` if `normalized_domain` matches this pattern.
    pub fn matches_normalized(&self, normalized_domain: &str) -> bool {
        match self {
            Self::Exact(exact) => normalized_domain == exact.as_str(),
            Self::Wildcard(suffix) => {
                // Must have at least one subdomain label followed by '.' + suffix.
                if normalized_domain.len() <= suffix.len() + 1 {
                    return false;
                }
                if !normalized_domain.ends_with(suffix.as_str()) {
                    return false;
                }
                let boundary = normalized_domain.len() - suffix.len() - 1;
                normalized_domain.as_bytes()[boundary] == b'.'
            }
        }
    }
}

/// A single network domain/port allowlist entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NetRule {
    pub domain: DomainPattern,
    pub port: PortSpec,
}

impl NetRule {
    /// Create a network allowlist rule from a pattern (`api.example.com` or
    /// `*.example.com`) and exact port.
    pub fn exact_port(pattern: &str, port: u16) -> Option<Self> {
        if port == 0 {
            return None;
        }
        Some(Self {
            domain: DomainPattern::parse(pattern)?,
            port: PortSpec::Exact(port),
        })
    }

    /// Create a network allowlist rule from a pattern and inclusive port range.
    pub fn port_range(pattern: &str, start: u16, end: u16) -> Option<Self> {
        if start == 0 || start > end {
            return None;
        }
        Some(Self {
            domain: DomainPattern::parse(pattern)?,
            port: PortSpec::Range { start, end },
        })
    }
}

/// Sensitive hardware/session device classes gated by explicit Collar leases.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum DeviceKind {
    Camera = 1,
    Microphone = 2,
    Clipboard = 3,
    ScreenCapture = 4,
    UsbRaw = 5,
}

impl DeviceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Microphone => "microphone",
            Self::Clipboard => "clipboard",
            Self::ScreenCapture => "screen_capture",
            Self::UsbRaw => "usb_raw",
        }
    }

    #[inline]
    const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Per-device lease policy declared in an `AppProfile`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DevicePolicy {
    pub device: DeviceKind,
    /// Maximum allowed lease TTL in seconds (must be > 0).
    pub max_ttl_secs: u64,
    /// When `true`, only one-shot leases may be issued for this device.
    pub require_one_shot: bool,
}

/// Active or historical device lease issued by `ProfileRegistry`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceLease {
    pub lease_id: u64,
    pub app_id: u32,
    pub device: DeviceKind,
    pub one_shot: bool,
    pub issued_at: u64,
    pub expires_at: u64,
    pub consumed: bool,
    pub revoked: bool,
}

impl DeviceLease {
    /// Returns `true` if the lease is currently usable at `now_secs`.
    pub const fn is_active(&self, now_secs: u64) -> bool {
        !self.revoked && !self.consumed && now_secs >= self.issued_at && now_secs < self.expires_at
    }
}

/// Error returned when granting or using a device lease fails.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LeaseError {
    UnknownApp,
    DeviceNotPermitted,
    OneShotRequired,
    InvalidTtl,
    LeaseNotFound,
    WrongApp,
    WrongDevice,
    AlreadyConsumed,
    Revoked,
    Expired,
    SessionLocked,
}

/// Declarative zero-trust capability profile for one application.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AppProfile {
    pub app_id: u32,
    pub name: String,
    pub fs_rules: Vec<FsRule>,
    pub net_rules: Vec<NetRule>,
    pub device_policies: Vec<DevicePolicy>,
}

impl AppProfile {
    /// Create a zero-trust (default-deny everything) profile for `app_id`.
    pub fn new(app_id: u32, name: &str) -> Self {
        Self {
            app_id,
            name: String::from(name),
            fs_rules: Vec::new(),
            net_rules: Vec::new(),
            device_policies: Vec::new(),
        }
    }

    /// Add a validated filesystem path-jail rule.
    pub fn add_fs_rule(&mut self, path: &str, access: FsAccess) -> Result<&mut Self, PathError> {
        self.fs_rules.push(FsRule::new(path, access)?);
        Ok(self)
    }

    /// Add a network domain/port allowlist rule.
    pub fn add_net_rule(&mut self, rule: NetRule) -> &mut Self {
        self.net_rules.push(rule);
        self
    }

    /// Permit an application to request leases for `device` up to `max_ttl_secs`.
    pub fn allow_device(
        &mut self,
        device: DeviceKind,
        max_ttl_secs: u64,
        require_one_shot: bool,
    ) -> &mut Self {
        if let Some(existing) = self.device_policies.iter_mut().find(|p| p.device == device) {
            existing.max_ttl_secs = max_ttl_secs;
            existing.require_one_shot = require_one_shot;
        } else {
            self.device_policies.push(DevicePolicy {
                device,
                max_ttl_secs,
                require_one_shot,
            });
        }
        self
    }

    /// Evaluate a filesystem access request against this profile's path-jail rules.
    ///
    /// Canonicalizes `raw_path` (rejecting relative paths, NUL bytes, and root
    /// traversal escapes), then applies component-boundary longest-prefix
    /// matching. Ties break in favor of the most restrictive rule.
    pub fn check_fs(&self, raw_path: &str, op: FsOp) -> AccessDecision {
        match normalize_path_with(raw_path, |normalized| {
            let mut best: Option<(usize, FsAccess)> = None;
            for rule in &self.fs_rules {
                if path_matches_prefix(normalized, &rule.path) {
                    let len = rule.path.len();
                    match best {
                        None => best = Some((len, rule.access)),
                        Some((best_len, best_access)) => {
                            if len > best_len
                                || (len == best_len
                                    && rule.access.restrictiveness() > best_access.restrictiveness())
                            {
                                best = Some((len, rule.access));
                            }
                        }
                    }
                }
            }
            decide_fs(best.map(|(_, a)| a), op)
        }) {
            Ok(decision) => decision,
            Err(err) => AccessDecision::Deny(AccessDenyReason::InvalidPath(err)),
        }
    }

    /// Evaluate a network connection request against this profile's allowlist.
    pub fn check_net(&self, domain: &str, port: u16) -> AccessDecision {
        let trimmed = domain.strip_suffix('.').unwrap_or(domain);
        let Some(decision) = normalize_domain_with(trimmed, |norm_domain| {
            if port == 0 {
                return AccessDecision::Deny(AccessDenyReason::PortNotAllowed);
            }
            let mut domain_matched = false;
            for rule in &self.net_rules {
                if rule.domain.matches_normalized(norm_domain) {
                    domain_matched = true;
                    if rule.port.matches(port) {
                        return AccessDecision::Allow;
                    }
                }
            }
            if domain_matched {
                AccessDecision::Deny(AccessDenyReason::PortNotAllowed)
            } else {
                AccessDecision::Deny(AccessDenyReason::DomainNotAllowed)
            }
        }) else {
            return AccessDecision::Deny(AccessDenyReason::InvalidDomain);
        };
        decision
    }
}

#[inline]
const fn decide_fs(access: Option<FsAccess>, op: FsOp) -> AccessDecision {
    match access {
        None => AccessDecision::Deny(AccessDenyReason::NoMatchingRule),
        Some(FsAccess::Deny) => AccessDecision::Deny(AccessDenyReason::ExplicitDeny),
        Some(FsAccess::ReadOnly) => match op {
            FsOp::Read => AccessDecision::Allow,
            FsOp::Write => AccessDecision::Deny(AccessDenyReason::ReadOnlyPath),
        },
        Some(FsAccess::ReadWrite) => AccessDecision::Allow,
    }
}

/// Pre-indexed representation of an [`AppProfile`] stored inside [`ProfileRegistry`].
/// Provides O(path_depth) FS checks, O(domain_labels) network checks, and O(1) device policy lookups.
#[derive(Clone, Debug)]
struct CompiledProfile {
    profile: AppProfile,
    device_policies: [Option<DevicePolicy>; 6],
    fs_root: Option<FsAccess>,
    /// Bit `d` (1..=63) is set if any rule has `d` path components (bit 63 for `>= 63`).
    fs_depth_mask: u64,
    /// Maximum component depth across non-root FS rules.
    fs_max_depth: usize,
    /// Deduplicated non-root FS rules `(hash, path_idx_in_profile, access)`.
    fs_entries: Vec<(u64, u32, FsAccess)>,
    fs_index: Vec<u32>,
    /// Deduplicated exact network rules `(hash, path_string_idx, ports)`.
    net_exact_entries: Vec<(u64, String, Vec<PortSpec>)>,
    net_exact_index: Vec<u32>,
    /// Deduplicated wildcard network rules `(hash, suffix, ports)`.
    net_wild_entries: Vec<(u64, String, Vec<PortSpec>)>,
    net_wild_index: Vec<u32>,
}

impl CompiledProfile {
    fn from_profile(profile: AppProfile) -> Self {
        let mut device_policies = [None; 6];
        for &p in &profile.device_policies {
            let idx = p.device as usize;
            if idx < device_policies.len() {
                device_policies[idx] = Some(p);
            }
        }

        // Index FS rules by normalized path, keeping highest restrictiveness per path.
        let mut fs_root: Option<FsAccess> = None;
        let mut fs_depth_mask: u64 = 0;
        let mut fs_max_depth: usize = 0;
        let mut fs_entries: Vec<(u64, u32, FsAccess)> = Vec::new();
        let mut fs_index: Vec<u32> = Vec::new();

        if !profile.fs_rules.is_empty() {
            let cap = (profile.fs_rules.len().saturating_mul(2))
                .next_power_of_two()
                .max(8);
            fs_index = alloc::vec![IDX_EMPTY; cap];
            let mask = cap - 1;

            for (rule_idx, rule) in profile.fs_rules.iter().enumerate() {
                let p = rule.path.as_str();
                if p == "/" {
                    fs_root = Some(match fs_root {
                        Some(prev) if prev.restrictiveness() >= rule.access.restrictiveness() => {
                            prev
                        }
                        _ => rule.access,
                    });
                    continue;
                }
                let depth = count_slashes(p);
                fs_depth_mask |= 1u64 << depth.min(63);
                if depth > fs_max_depth {
                    fs_max_depth = depth;
                }
                let h = hash_bytes_fast(p.as_bytes());
                let mut slot = (h as usize) & mask;
                loop {
                    let cur = fs_index[slot];
                    if cur == IDX_EMPTY {
                        let new_idx = fs_entries.len() as u32;
                        fs_entries.push((h, rule_idx as u32, rule.access));
                        fs_index[slot] = new_idx;
                        break;
                    }
                    let entry = &mut fs_entries[cur as usize];
                    if entry.0 == h && profile.fs_rules[entry.1 as usize].path == p {
                        if rule.access.restrictiveness() > entry.2.restrictiveness() {
                            entry.2 = rule.access;
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }

        // Index Net rules into exact & wildcard hash tables.
        let mut exact_count = 0usize;
        let mut wild_count = 0usize;
        for rule in &profile.net_rules {
            match &rule.domain {
                DomainPattern::Exact(_) => exact_count += 1,
                DomainPattern::Wildcard(_) => wild_count += 1,
            }
        }

        let mut net_exact_entries: Vec<(u64, String, Vec<PortSpec>)> = Vec::new();
        let mut net_exact_index: Vec<u32> = if exact_count > 0 {
            alloc::vec![IDX_EMPTY; (exact_count.saturating_mul(2)).next_power_of_two().max(8)]
        } else {
            Vec::new()
        };
        let mut net_wild_entries: Vec<(u64, String, Vec<PortSpec>)> = Vec::new();
        let mut net_wild_index: Vec<u32> = if wild_count > 0 {
            alloc::vec![IDX_EMPTY; (wild_count.saturating_mul(2)).next_power_of_two().max(8)]
        } else {
            Vec::new()
        };

        for rule in &profile.net_rules {
            match &rule.domain {
                DomainPattern::Exact(dom) => {
                    insert_net_entry(
                        &mut net_exact_entries,
                        &mut net_exact_index,
                        dom,
                        rule.port,
                    );
                }
                DomainPattern::Wildcard(suf) => {
                    insert_net_entry(
                        &mut net_wild_entries,
                        &mut net_wild_index,
                        suf,
                        rule.port,
                    );
                }
            }
        }

        Self {
            profile,
            device_policies,
            fs_root,
            fs_depth_mask,
            fs_max_depth,
            fs_entries,
            fs_index,
            net_exact_entries,
            net_exact_index,
            net_wild_entries,
            net_wild_index,
        }
    }

    #[inline]
    fn device_policy(&self, device: DeviceKind) -> Option<DevicePolicy> {
        let idx = device as usize;
        if idx < self.device_policies.len() {
            self.device_policies[idx]
        } else {
            None
        }
    }

    #[inline]
    fn lookup_fs_exact(&self, prefix: &str) -> Option<FsAccess> {
        if self.fs_index.is_empty() {
            return None;
        }
        let mask = self.fs_index.len() - 1;
        let h = hash_bytes_fast(prefix.as_bytes());
        let mut slot = (h as usize) & mask;
        loop {
            let idx = self.fs_index[slot];
            if idx == IDX_EMPTY {
                return None;
            }
            let &(eh, rule_idx, access) = &self.fs_entries[idx as usize];
            if eh == h && self.profile.fs_rules[rule_idx as usize].path == prefix {
                return Some(access);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn check_fs(&self, raw_path: &str, op: FsOp) -> AccessDecision {
        match normalize_path_with(raw_path, |normalized| {
            if normalized == "/" {
                return decide_fs(self.fs_root, op);
            }
            if self.fs_depth_mask != 0 {
                let bytes = normalized.as_bytes();
                let mut depth = count_slashes(normalized);
                if depth <= self.fs_max_depth
                    && (self.fs_depth_mask & (1u64 << depth.min(63))) != 0
                {
                    if let Some(access) = self.lookup_fs_exact(normalized) {
                        return decide_fs(Some(access), op);
                    }
                }
                // Walk backwards over `/` boundaries with ZERO stack array allocation/memset.
                let mut pos = bytes.len();
                while pos > 1 {
                    pos -= 1;
                    if bytes[pos] == b'/' {
                        depth -= 1;
                        if depth <= self.fs_max_depth
                            && (self.fs_depth_mask & (1u64 << depth.min(63))) != 0
                        {
                            if let Some(access) = self.lookup_fs_exact(&normalized[..pos]) {
                                return decide_fs(Some(access), op);
                            }
                        }
                    }
                }
            }
            decide_fs(self.fs_root, op)
        }) {
            Ok(decision) => decision,
            Err(err) => AccessDecision::Deny(AccessDenyReason::InvalidPath(err)),
        }
    }

    fn check_net(&self, domain: &str, port: u16) -> AccessDecision {
        let trimmed = domain.strip_suffix('.').unwrap_or(domain);
        let Some(decision) = normalize_domain_with(trimmed, |norm| {
            if port == 0 {
                return AccessDecision::Deny(AccessDenyReason::PortNotAllowed);
            }
            let mut domain_matched = false;
            if let Some(ports) =
                lookup_net_ports(&self.net_exact_entries, &self.net_exact_index, norm)
            {
                domain_matched = true;
                if ports.iter().any(|p| p.matches(port)) {
                    return AccessDecision::Allow;
                }
            }

            if !self.net_wild_index.is_empty() {
                let bytes = norm.as_bytes();
                let len = bytes.len();
                let mut i = 0usize;
                while i < len {
                    if bytes[i] == b'.' {
                        let suffix = &norm[i + 1..];
                        // Wildcard suffixes always contain at least one dot (2+ labels).
                        if !suffix.as_bytes().contains(&b'.') {
                            break;
                        }
                        if let Some(ports) =
                            lookup_net_ports(&self.net_wild_entries, &self.net_wild_index, suffix)
                        {
                            domain_matched = true;
                            if ports.iter().any(|p| p.matches(port)) {
                                return AccessDecision::Allow;
                            }
                        }
                    }
                    i += 1;
                }
            }

            if domain_matched {
                AccessDecision::Deny(AccessDenyReason::PortNotAllowed)
            } else {
                AccessDecision::Deny(AccessDenyReason::DomainNotAllowed)
            }
        }) else {
            return AccessDecision::Deny(AccessDenyReason::InvalidDomain);
        };
        decision
    }
}

fn insert_net_entry(
    entries: &mut Vec<(u64, String, Vec<PortSpec>)>,
    index: &mut [u32],
    key: &str,
    port: PortSpec,
) {
    let mask = index.len() - 1;
    let h = hash_bytes_fast(key.as_bytes());
    let mut slot = (h as usize) & mask;
    loop {
        let cur = index[slot];
        if cur == IDX_EMPTY {
            let new_idx = entries.len() as u32;
            let mut ports = Vec::with_capacity(2);
            ports.push(port);
            entries.push((h, String::from(key), ports));
            index[slot] = new_idx;
            return;
        }
        let entry = &mut entries[cur as usize];
        if entry.0 == h && entry.1 == key {
            entry.2.push(port);
            return;
        }
        slot = (slot + 1) & mask;
    }
}

#[inline]
fn lookup_net_ports<'a>(
    entries: &'a [(u64, String, Vec<PortSpec>)],
    index: &[u32],
    key: &str,
) -> Option<&'a [PortSpec]> {
    if index.is_empty() {
        return None;
    }
    let mask = index.len() - 1;
    let h = hash_bytes_fast(key.as_bytes());
    let mut slot = (h as usize) & mask;
    loop {
        let idx = index[slot];
        if idx == IDX_EMPTY {
            return None;
        }
        let entry = &entries[idx as usize];
        if entry.0 == h && entry.1 == key {
            return Some(&entry.2);
        }
        slot = (slot + 1) & mask;
    }
}

#[inline]
fn count_slashes(s: &str) -> usize {
    let mut count = 0usize;
    for &b in s.as_bytes() {
        if b == b'/' {
            count += 1;
        }
    }
    count
}

/// Registry holding declarative zero-trust profiles and active device leases.
#[derive(Clone, Debug, Default)]
pub struct ProfileRegistry {
    profiles: Vec<CompiledProfile>,
    /// Open-addressed hash index: `app_id -> index in self.profiles`.
    profile_index: Vec<u32>,
    leases: Vec<DeviceLease>,
    /// Open-addressed hash index: `lease_id -> index in self.leases`.
    lease_index: Vec<u32>,
    next_lease_id: u64,
}

impl ProfileRegistry {
    pub const fn new() -> Self {
        Self {
            profiles: Vec::new(),
            profile_index: Vec::new(),
            leases: Vec::new(),
            lease_index: Vec::new(),
            next_lease_id: 1,
        }
    }

    #[inline]
    fn find_profile_idx(&self, app_id: u32) -> Option<usize> {
        if self.profile_index.is_empty() {
            return None;
        }
        let mask = self.profile_index.len() - 1;
        let mut slot = hash_u32(app_id) & mask;
        loop {
            let idx = self.profile_index[slot];
            if idx == IDX_EMPTY {
                return None;
            }
            let i = idx as usize;
            if self.profiles[i].profile.app_id == app_id {
                return Some(i);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn rebuild_profile_index(&mut self, min_cap: usize) {
        if self.profiles.is_empty() {
            self.profile_index.clear();
            return;
        }
        let cap = (self.profiles.len().saturating_mul(2))
            .max(min_cap)
            .next_power_of_two()
            .max(8);
        self.profile_index.clear();
        self.profile_index.resize(cap, IDX_EMPTY);
        let mask = cap - 1;
        for (i, cp) in self.profiles.iter().enumerate() {
            let mut slot = hash_u32(cp.profile.app_id) & mask;
            while self.profile_index[slot] != IDX_EMPTY {
                slot = (slot + 1) & mask;
            }
            self.profile_index[slot] = i as u32;
        }
    }

    fn insert_profile_index(&mut self, app_id: u32, idx: usize) {
        if self.profile_index.is_empty() || (self.profiles.len() * 2) > self.profile_index.len() {
            self.rebuild_profile_index(self.profiles.len().saturating_mul(2));
            return;
        }
        let mask = self.profile_index.len() - 1;
        let mut slot = hash_u32(app_id) & mask;
        while self.profile_index[slot] != IDX_EMPTY {
            slot = (slot + 1) & mask;
        }
        self.profile_index[slot] = idx as u32;
    }

    #[inline]
    fn find_lease_idx(&self, lease_id: u64) -> Option<usize> {
        if self.lease_index.is_empty() {
            return None;
        }
        let mask = self.lease_index.len() - 1;
        let mut slot = hash_u64(lease_id) & mask;
        loop {
            let idx = self.lease_index[slot];
            if idx == IDX_EMPTY {
                return None;
            }
            let i = idx as usize;
            if self.leases[i].lease_id == lease_id {
                return Some(i);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn rebuild_lease_index(&mut self, min_cap: usize) {
        if self.leases.is_empty() {
            self.lease_index.clear();
            return;
        }
        let cap = (self.leases.len().saturating_mul(2))
            .max(min_cap)
            .next_power_of_two()
            .max(8);
        self.lease_index.clear();
        self.lease_index.resize(cap, IDX_EMPTY);
        let mask = cap - 1;
        for (i, l) in self.leases.iter().enumerate() {
            let mut slot = hash_u64(l.lease_id) & mask;
            while self.lease_index[slot] != IDX_EMPTY {
                slot = (slot + 1) & mask;
            }
            self.lease_index[slot] = i as u32;
        }
    }

    fn insert_lease_index(&mut self, lease_id: u64, idx: usize) {
        if self.lease_index.is_empty() || (self.leases.len() * 2) > self.lease_index.len() {
            self.rebuild_lease_index(self.leases.len().saturating_mul(2));
            return;
        }
        let mask = self.lease_index.len() - 1;
        let mut slot = hash_u64(lease_id) & mask;
        while self.lease_index[slot] != IDX_EMPTY {
            slot = (slot + 1) & mask;
        }
        self.lease_index[slot] = idx as u32;
    }

    /// Register or replace an application's zero-trust profile.
    pub fn register_profile(&mut self, profile: AppProfile) {
        let app_id = profile.app_id;
        let compiled = CompiledProfile::from_profile(profile);
        if let Some(idx) = self.find_profile_idx(app_id) {
            self.profiles[idx] = compiled;
        } else {
            let idx = self.profiles.len();
            self.profiles.push(compiled);
            self.insert_profile_index(app_id, idx);
        }
    }

    /// Prune an application's profile and revoke all of its active device leases.
    pub fn prune_profile(&mut self, app_id: u32) -> bool {
        let removed = if let Some(idx) = self.find_profile_idx(app_id) {
            self.profiles.swap_remove(idx);
            self.rebuild_profile_index(0);
            true
        } else {
            false
        };
        self.revoke_app_leases(app_id);
        removed
    }

    #[inline]
    pub fn get_profile(&self, app_id: u32) -> Option<&AppProfile> {
        self.find_profile_idx(app_id)
            .map(|idx| &self.profiles[idx].profile)
    }

    pub fn profile_count(&self) -> usize {
        self.profiles.len()
    }

    /// Evaluate filesystem access for `app_id`. Unknown apps fail closed.
    #[inline]
    pub fn check_fs(&self, app_id: u32, path: &str, op: FsOp) -> AccessDecision {
        match self.find_profile_idx(app_id) {
            Some(idx) => self.profiles[idx].check_fs(path, op),
            None => AccessDecision::Deny(AccessDenyReason::UnknownApp),
        }
    }

    /// Evaluate network access for `app_id`. Unknown apps fail closed.
    #[inline]
    pub fn check_net(&self, app_id: u32, domain: &str, port: u16) -> AccessDecision {
        match self.find_profile_idx(app_id) {
            Some(idx) => self.profiles[idx].check_net(domain, port),
            None => AccessDecision::Deny(AccessDenyReason::UnknownApp),
        }
    }

    /// Mint a one-shot or time-bounded device lease for `app_id` if its profile
    /// permits `device` and `ttl_secs` is within bounds.
    pub fn grant_device_lease(
        &mut self,
        app_id: u32,
        device: DeviceKind,
        one_shot: bool,
        ttl_secs: u64,
        now_secs: u64,
    ) -> Result<DeviceLease, LeaseError> {
        let idx = self.find_profile_idx(app_id).ok_or(LeaseError::UnknownApp)?;
        let policy = self.profiles[idx]
            .device_policy(device)
            .ok_or(LeaseError::DeviceNotPermitted)?;
        if policy.require_one_shot && !one_shot {
            return Err(LeaseError::OneShotRequired);
        }
        if ttl_secs == 0 || ttl_secs > policy.max_ttl_secs {
            return Err(LeaseError::InvalidTtl);
        }

        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        let lease = DeviceLease {
            lease_id,
            app_id,
            device,
            one_shot,
            issued_at: now_secs,
            expires_at: now_secs.saturating_add(ttl_secs),
            consumed: false,
            revoked: false,
        };
        let lease_idx = self.leases.len();
        self.leases.push(lease);
        self.insert_lease_index(lease_id, lease_idx);
        Ok(lease)
    }

    /// Exercise an issued device lease. If the lease is `one_shot`, it is
    /// atomically marked consumed so any subsequent use fails with `AlreadyConsumed`.
    #[inline]
    pub fn use_device_lease(
        &mut self,
        app_id: u32,
        lease_id: u64,
        device: DeviceKind,
        now_secs: u64,
    ) -> Result<(), LeaseError> {
        let idx = self
            .find_lease_idx(lease_id)
            .ok_or(LeaseError::LeaseNotFound)?;
        let lease = &mut self.leases[idx];

        if lease.app_id != app_id {
            return Err(LeaseError::WrongApp);
        }
        if lease.device != device {
            return Err(LeaseError::WrongDevice);
        }
        if lease.revoked {
            return Err(LeaseError::Revoked);
        }
        if lease.consumed {
            return Err(LeaseError::AlreadyConsumed);
        }
        if now_secs < lease.issued_at || now_secs >= lease.expires_at {
            return Err(LeaseError::Expired);
        }

        if lease.one_shot {
            lease.consumed = true;
        }
        Ok(())
    }

    /// Non-consuming check whether `app_id` currently holds at least one active
    /// lease for `device` at `now_secs`.
    pub fn has_active_lease(&self, app_id: u32, device: DeviceKind, now_secs: u64) -> bool {
        self.leases
            .iter()
            .any(|l| l.app_id == app_id && l.device == device && l.is_active(now_secs))
    }

    /// Explicitly revoke one lease by ID. Returns `true` if an active lease was revoked.
    #[inline]
    pub fn revoke_lease(&mut self, lease_id: u64) -> bool {
        if let Some(idx) = self.find_lease_idx(lease_id) {
            let lease = &mut self.leases[idx];
            if !lease.revoked {
                lease.revoked = true;
                return true;
            }
        }
        false
    }

    /// Revoke all leases belonging to `app_id`. Returns count newly revoked.
    pub fn revoke_app_leases(&mut self, app_id: u32) -> usize {
        let mut count = 0;
        for lease in &mut self.leases {
            if lease.app_id == app_id && !lease.revoked {
                lease.revoked = true;
                count += 1;
            }
        }
        count
    }

    /// Revoke all leases for `(app_id, device)`. Returns count newly revoked.
    pub fn revoke_device_leases(&mut self, app_id: u32, device: DeviceKind) -> usize {
        let mut count = 0;
        for lease in &mut self.leases {
            if lease.app_id == app_id && lease.device == device && !lease.revoked {
                lease.revoked = true;
                count += 1;
            }
        }
        count
    }

    /// Prune expired, consumed, or revoked leases from memory. Returns count removed.
    pub fn prune_inactive_leases(&mut self, now_secs: u64) -> usize {
        let before = self.leases.len();
        self.leases.retain(|l| l.is_active(now_secs));
        let removed = before - self.leases.len();
        if removed > 0 {
            self.rebuild_lease_index(0);
        }
        removed
    }

    pub fn lease_count(&self) -> usize {
        self.leases.len()
    }

    /// Inspect all tracked device leases (active and historical).
    pub fn leases(&self) -> &[DeviceLease] {
        &self.leases
    }

    /// Count currently active (unrevoked, unconsumed, unexpired) device leases at `now_secs`.
    pub fn active_lease_count(&self, now_secs: u64) -> usize {
        self.leases.iter().filter(|l| l.is_active(now_secs)).count()
    }

    /// Immediately revoke all active leases whose `device` is in `devices` at `now_secs`.
    /// Returns the list of newly revoked leases for audit logging.
    pub fn revoke_active_leases_for_devices(
        &mut self,
        devices: &[DeviceKind],
        now_secs: u64,
    ) -> Vec<DeviceLease> {
        let mut dev_mask = 0u8;
        for &d in devices {
            dev_mask |= d.bit();
        }
        let mut revoked = Vec::new();
        if dev_mask == 0 {
            return revoked;
        }
        for lease in &mut self.leases {
            if (dev_mask & lease.device.bit()) != 0 && lease.is_active(now_secs) {
                lease.revoked = true;
                revoked.push(*lease);
            }
        }
        revoked
    }
}

/// Zero-allocation canonicalizer that borrows `raw` directly if already canonical,
/// or resolves dot/dotdot/duplicate-slash segments on the stack (spilling to heap
/// only for paths > 512 bytes or > 64 segments).
fn normalize_path_with<R>(raw: &str, f: impl FnOnce(&str) -> R) -> Result<R, PathError> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() {
        return Err(PathError::Empty);
    }

    // Single pass: reject embedded NUL (always highest precedence) and check canonicality.
    let len = bytes.len();
    let mut is_canonical = bytes[0] == b'/';
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b == 0 {
            return Err(PathError::NullByte);
        }
        if is_canonical && b == b'/' {
            if i + 1 == len {
                if len > 1 {
                    is_canonical = false;
                }
            } else {
                let next = bytes[i + 1];
                if next == b'/' {
                    is_canonical = false;
                } else if next == b'.' {
                    if i + 2 == len || bytes[i + 2] == b'/' {
                        is_canonical = false;
                    } else if bytes[i + 2] == b'.' && (i + 3 == len || bytes[i + 3] == b'/') {
                        is_canonical = false;
                    }
                }
            }
        }
        i += 1;
    }

    if bytes[0] != b'/' {
        return Err(PathError::NotAbsolute);
    }
    if is_canonical {
        return Ok(f(raw));
    }

    // Stack fast path for non-canonical paths using compact (start, len) spans (no 1KB zero-init).
    let mut stack_segs: [(usize, usize); 16] = [(0, 0); 16];
    let mut depth = 0usize;
    let mut out_len = 0usize;
    let mut overflowed = false;

    let mut pos = 0usize;
    while pos < len {
        while pos < len && bytes[pos] == b'/' {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let seg_start = pos;
        while pos < len && bytes[pos] != b'/' {
            pos += 1;
        }
        let seg_len = pos - seg_start;
        if seg_len == 1 && bytes[seg_start] == b'.' {
            continue;
        }
        if seg_len == 2 && bytes[seg_start] == b'.' && bytes[seg_start + 1] == b'.' {
            if depth == 0 {
                return Err(PathError::TraversalEscape);
            }
            depth -= 1;
            out_len -= 1 + stack_segs[depth].1;
            continue;
        }
        if depth == stack_segs.len() {
            overflowed = true;
            break;
        }
        stack_segs[depth] = (seg_start, seg_len);
        depth += 1;
        out_len += 1 + seg_len;
    }

    if !overflowed {
        if depth == 0 {
            return Ok(f("/"));
        }
        if out_len <= 128 {
            let mut buf = [0u8; 128];
            let mut wpos = 0usize;
            for &(s_start, s_len) in &stack_segs[..depth] {
                buf[wpos] = b'/';
                wpos += 1;
                buf[wpos..wpos + s_len].copy_from_slice(&bytes[s_start..s_start + s_len]);
                wpos += s_len;
            }
            let norm = core::str::from_utf8(&buf[..wpos]).map_err(|_| PathError::NullByte)?;
            return Ok(f(norm));
        }
    }

    // Heap fallback for unusually deep (> 64 segments) or long (> 512 bytes) non-canonical paths.
    let mut segments: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        match seg {
            "" | "." => continue,
            ".." => {
                if segments.pop().is_none() {
                    return Err(PathError::TraversalEscape);
                }
            }
            other => segments.push(other),
        }
    }
    if segments.is_empty() {
        return Ok(f("/"));
    }
    let total: usize = segments.iter().map(|s| 1 + s.len()).sum();
    let mut out = String::with_capacity(total);
    for seg in segments {
        out.push('/');
        out.push_str(seg);
    }
    Ok(f(&out))
}

/// Canonicalize an absolute POSIX path.
///
/// - Rejects empty strings, relative paths, and embedded NUL bytes.
/// - Collapses repeated `/` and `.` segments.
/// - Resolves `..` segments in-bounds, and fails closed with
///   `PathError::TraversalEscape` if `..` attempts to climb above `/`.
pub fn normalize_path(raw: &str) -> Result<String, PathError> {
    normalize_path_with(raw, |s| String::from(s))
}

/// Component-boundary-aware prefix match on two already-normalized absolute paths.
#[inline]
fn path_matches_prefix(path: &str, prefix: &str) -> bool {
    if prefix == "/" {
        return true;
    }
    if path == prefix {
        return true;
    }
    if path.len() > prefix.len() && path.starts_with(prefix) {
        return path.as_bytes()[prefix.len()] == b'/';
    }
    false
}

/// Zero-allocation stack DNS hostname validator and ASCII lowercaser (RFC 1035: <= 253 bytes).
/// Borrows `raw` directly with zero copies if already valid lowercase ASCII; otherwise uses a
/// compact 64-byte stack buffer (or 256-byte fallback) so heap allocation never occurs.
#[inline]
fn normalize_domain_with<R>(raw: &str, f: impl FnOnce(&str) -> R) -> Option<R> {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    if len == 0 || len > 253 {
        return None;
    }

    let mut label_len = 0usize;
    let mut has_upper = false;
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b == b'.' {
            if label_len == 0 || label_len > 63 || bytes[i - 1] == b'-' {
                return None;
            }
            label_len = 0;
        } else if b.is_ascii_lowercase() || b.is_ascii_digit() {
            label_len += 1;
            if label_len > 63 {
                return None;
            }
        } else if b.is_ascii_uppercase() {
            has_upper = true;
            label_len += 1;
            if label_len > 63 {
                return None;
            }
        } else if b == b'-' {
            if label_len == 0 {
                return None;
            }
            label_len += 1;
            if label_len > 63 {
                return None;
            }
        } else {
            return None;
        }
        i += 1;
    }

    if label_len == 0 || bytes[len - 1] == b'-' {
        return None;
    }
    if !has_upper {
        return Some(f(raw));
    }
    if len <= 64 {
        let mut buf = [0u8; 64];
        for (dst, &b) in buf[..len].iter_mut().zip(bytes) {
            *dst = b.to_ascii_lowercase();
        }
        let s = core::str::from_utf8(&buf[..len]).ok()?;
        Some(f(s))
    } else {
        let mut buf = [0u8; 256];
        for (dst, &b) in buf[..len].iter_mut().zip(bytes) {
            *dst = b.to_ascii_lowercase();
        }
        let s = core::str::from_utf8(&buf[..len]).ok()?;
        Some(f(s))
    }
}

/// Validate and ASCII-lowercase a DNS hostname (no leading/trailing dots).
pub fn normalize_domain(raw: &str) -> Option<String> {
    normalize_domain_with(raw, |s| String::from(s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_normalization_handles_dot_segments_and_rejects_root_escape() {
        assert_eq!(normalize_path("/"), Ok(String::from("/")));
        assert_eq!(normalize_path("///a//./b/"), Ok(String::from("/a/b")));
        assert_eq!(
            normalize_path("/app/data/sub/../file.txt"),
            Ok(String::from("/app/data/file.txt"))
        );
        assert_eq!(normalize_path(""), Err(PathError::Empty));
        assert_eq!(normalize_path("relative/path"), Err(PathError::NotAbsolute));
        assert_eq!(normalize_path("/app/\0secret"), Err(PathError::NullByte));
        assert_eq!(
            normalize_path("/app/../../etc/passwd"),
            Err(PathError::TraversalEscape)
        );
        assert_eq!(normalize_path("/.."), Err(PathError::TraversalEscape));
    }

    #[test]
    fn fs_path_jail_enforces_longest_prefix_component_boundary_and_traversal_rejection() {
        let mut reg = ProfileRegistry::new();
        let mut profile = AppProfile::new(42, "photo-editor");
        profile.add_fs_rule("/home/user", FsAccess::ReadOnly).unwrap();
        profile
            .add_fs_rule("/home/user/photos", FsAccess::ReadWrite)
            .unwrap();
        profile
            .add_fs_rule("/home/user/photos/private", FsAccess::Deny)
            .unwrap();
        reg.register_profile(profile);

        // Longest prefix: ReadWrite under /home/user/photos
        assert_eq!(
            reg.check_fs(42, "/home/user/photos/cat.png", FsOp::Write),
            AccessDecision::Allow
        );
        // Longest prefix: explicit Deny under /home/user/photos/private overrides ReadWrite
        assert_eq!(
            reg.check_fs(42, "/home/user/photos/private/id.png", FsOp::Read),
            AccessDecision::Deny(AccessDenyReason::ExplicitDeny)
        );
        // ReadOnly parent permits read, denies write
        assert_eq!(
            reg.check_fs(42, "/home/user/notes.txt", FsOp::Read),
            AccessDecision::Allow
        );
        assert_eq!(
            reg.check_fs(42, "/home/user/notes.txt", FsOp::Write),
            AccessDecision::Deny(AccessDenyReason::ReadOnlyPath)
        );
        // Component boundary: /home/user/photos_backup must NOT match /home/user/photos
        assert_eq!(
            reg.check_fs(42, "/home/user/photos_backup/a.png", FsOp::Write),
            AccessDecision::Deny(AccessDenyReason::ReadOnlyPath)
        );
        // Traversal out of jail to /etc/shadow is denied (NoMatchingRule)
        assert_eq!(
            reg.check_fs(42, "/home/user/photos/../../../etc/shadow", FsOp::Read),
            AccessDecision::Deny(AccessDenyReason::NoMatchingRule)
        );
        // Traversal past root is rejected as InvalidPath(TraversalEscape)
        assert_eq!(
            reg.check_fs(42, "/home/user/../../../../etc/shadow", FsOp::Read),
            AccessDecision::Deny(AccessDenyReason::InvalidPath(PathError::TraversalEscape))
        );
        // Traversal from allowed subdir into denied subdir is caught after normalization
        assert_eq!(
            reg.check_fs(42, "/home/user/photos/pub/../private/id.png", FsOp::Read),
            AccessDecision::Deny(AccessDenyReason::ExplicitDeny)
        );
        // Unknown app fails closed
        assert_eq!(
            reg.check_fs(999, "/home/user/photos/cat.png", FsOp::Read),
            AccessDecision::Deny(AccessDenyReason::UnknownApp)
        );
    }

    #[test]
    fn fs_identical_path_tie_breaks_to_most_restrictive() {
        let mut profile = AppProfile::new(7, "tie-app");
        profile.add_fs_rule("/data", FsAccess::ReadWrite).unwrap();
        profile.add_fs_rule("/data/", FsAccess::ReadOnly).unwrap();
        assert_eq!(
            profile.check_fs("/data/file", FsOp::Write),
            AccessDecision::Deny(AccessDenyReason::ReadOnlyPath)
        );
        profile.add_fs_rule("/data/.", FsAccess::Deny).unwrap();
        assert_eq!(
            profile.check_fs("/data/file", FsOp::Read),
            AccessDecision::Deny(AccessDenyReason::ExplicitDeny)
        );
    }

    #[test]
    fn net_allowlist_supports_exact_and_wildcard_domains_with_strict_boundaries() {
        let mut reg = ProfileRegistry::new();
        let mut profile = AppProfile::new(10, "mail-client");
        profile
            .add_net_rule(NetRule::exact_port("api.sexos.org", 443).unwrap())
            .add_net_rule(NetRule::port_range("*.cdn.sexos.org", 8000, 8443).unwrap());
        reg.register_profile(profile);

        // Exact match (case-insensitive + optional trailing dot)
        assert_eq!(
            reg.check_net(10, "API.SexOS.org.", 443),
            AccessDecision::Allow
        );
        // Wrong port on exact match
        assert_eq!(
            reg.check_net(10, "api.sexos.org", 80),
            AccessDecision::Deny(AccessDenyReason::PortNotAllowed)
        );
        // Wildcard matches single and nested subdomains within port range
        assert_eq!(
            reg.check_net(10, "eu.cdn.sexos.org", 8443),
            AccessDecision::Allow
        );
        assert_eq!(
            reg.check_net(10, "a.b.cdn.sexos.org", 8000),
            AccessDecision::Allow
        );
        // Wildcard MUST NOT match bare apex or sibling suffix
        assert_eq!(
            reg.check_net(10, "cdn.sexos.org", 8443),
            AccessDecision::Deny(AccessDenyReason::DomainNotAllowed)
        );
        assert_eq!(
            reg.check_net(10, "evil-cdn.sexos.org", 8443),
            AccessDecision::Deny(AccessDenyReason::DomainNotAllowed)
        );
        // Single-label wildcard like *.org is rejected at parse time
        assert!(DomainPattern::parse("*.org").is_none());
        assert!(DomainPattern::parse("a.*.sexos.org").is_none());
        // Invalid domain fails closed
        assert_eq!(
            reg.check_net(10, "-bad.sexos.org", 443),
            AccessDecision::Deny(AccessDenyReason::InvalidDomain)
        );
    }

    #[test]
    fn one_shot_and_time_bounded_device_leases_enforce_consumption_expiry_and_revocation() {
        let mut reg = ProfileRegistry::new();
        let mut profile = AppProfile::new(20, "video-call");
        profile
            .allow_device(DeviceKind::Clipboard, 30, true) // one-shot required
            .allow_device(DeviceKind::Camera, 300, false)
            .allow_device(DeviceKind::Microphone, 300, false);
        reg.register_profile(profile);

        // Unpermitted device (UsbRaw, ScreenCapture) cannot be leased
        assert_eq!(
            reg.grant_device_lease(20, DeviceKind::UsbRaw, true, 10, 1000),
            Err(LeaseError::DeviceNotPermitted)
        );
        assert_eq!(
            reg.grant_device_lease(20, DeviceKind::ScreenCapture, true, 10, 1000),
            Err(LeaseError::DeviceNotPermitted)
        );

        // Clipboard requires one-shot
        assert_eq!(
            reg.grant_device_lease(20, DeviceKind::Clipboard, false, 10, 1000),
            Err(LeaseError::OneShotRequired)
        );
        // TTL bounds enforced
        assert_eq!(
            reg.grant_device_lease(20, DeviceKind::Clipboard, true, 0, 1000),
            Err(LeaseError::InvalidTtl)
        );
        assert_eq!(
            reg.grant_device_lease(20, DeviceKind::Clipboard, true, 31, 1000),
            Err(LeaseError::InvalidTtl)
        );

        // One-shot lease succeeds once, then immediately returns AlreadyConsumed
        let clip = reg
            .grant_device_lease(20, DeviceKind::Clipboard, true, 15, 1000)
            .unwrap();
        assert!(reg.has_active_lease(20, DeviceKind::Clipboard, 1005));
        assert_eq!(
            reg.use_device_lease(20, clip.lease_id, DeviceKind::Clipboard, 1005),
            Ok(())
        );
        assert!(!reg.has_active_lease(20, DeviceKind::Clipboard, 1005));
        assert_eq!(
            reg.use_device_lease(20, clip.lease_id, DeviceKind::Clipboard, 1006),
            Err(LeaseError::AlreadyConsumed)
        );

        // Time-bounded Camera lease works repeatedly until expiry
        let cam = reg
            .grant_device_lease(20, DeviceKind::Camera, false, 60, 1000)
            .unwrap();
        assert_eq!(
            reg.use_device_lease(20, cam.lease_id, DeviceKind::Camera, 1010),
            Ok(())
        );
        assert_eq!(
            reg.use_device_lease(20, cam.lease_id, DeviceKind::Camera, 1059),
            Ok(())
        );
        // Wrong app / wrong device rejected
        assert_eq!(
            reg.use_device_lease(99, cam.lease_id, DeviceKind::Camera, 1059),
            Err(LeaseError::WrongApp)
        );
        assert_eq!(
            reg.use_device_lease(20, cam.lease_id, DeviceKind::Microphone, 1059),
            Err(LeaseError::WrongDevice)
        );
        // At exact expiry timestamp (1060), lease is expired
        assert_eq!(
            reg.use_device_lease(20, cam.lease_id, DeviceKind::Camera, 1060),
            Err(LeaseError::Expired)
        );

        // Explicit revocation invalidates lease immediately
        let mic = reg
            .grant_device_lease(20, DeviceKind::Microphone, false, 120, 1000)
            .unwrap();
        assert!(reg.revoke_lease(mic.lease_id));
        assert!(!reg.revoke_lease(mic.lease_id));
        assert_eq!(
            reg.use_device_lease(20, mic.lease_id, DeviceKind::Microphone, 1005),
            Err(LeaseError::Revoked)
        );

        // Pruning inactive leases clears consumed/expired/revoked entries
        assert_eq!(reg.prune_inactive_leases(1060), 3);
        assert_eq!(reg.lease_count(), 0);
    }

    #[test]
    fn pruning_profile_revokes_all_outstanding_leases() {
        let mut reg = ProfileRegistry::new();
        let mut profile = AppProfile::new(55, "temp-app");
        profile.allow_device(DeviceKind::Camera, 60, false);
        reg.register_profile(profile);

        let lease = reg
            .grant_device_lease(55, DeviceKind::Camera, false, 60, 100)
            .unwrap();
        assert!(reg.has_active_lease(55, DeviceKind::Camera, 110));

        assert!(reg.prune_profile(55));
        assert!(!reg.has_active_lease(55, DeviceKind::Camera, 110));
        assert_eq!(
            reg.use_device_lease(55, lease.lease_id, DeviceKind::Camera, 110),
            Err(LeaseError::Revoked)
        );
    }
}
