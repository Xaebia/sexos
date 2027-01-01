// SPDX-License-Identifier: GPL-3.0-only
//! User-Agent Client Hints, `Permissions-Policy`, and Deterministic Anti-Fingerprinting Shields
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) for Kaleidoscope.
//!
//! Provides:
//! - **UA Client Hints** ([`UserAgentHints`], [`ClientHint`], [`AcceptChStore`]):
//!   low-entropy hints (`Sec-CH-UA`, `Sec-CH-UA-Mobile`, `Sec-CH-UA-Platform`) with
//!   RFC 8941 GREASE brand rotation (`"Not(A:Brand";v="99"`), and high-entropy hints
//!   (`Sec-CH-UA-Full-Version-List`, `Sec-CH-UA-Arch`, `Sec-CH-UA-Bitness`, `Sec-CH-UA-Model`,
//!   `Sec-CH-UA-Platform-Version`) gated strictly on HTTPS origins with explicit `Accept-CH`
//!   opt-in and never leaked to third-party subresources without `Permissions-Policy` delegation.
//! - **`Permissions-Policy` Engine** ([`PermissionsPolicy`], [`PolicyFeature`], [`Allowlist`]):
//!   RFC 8941 structured-header parser (`camera=()`, `geolocation=(self "https://maps.example.com")`,
//!   `fullscreen=*`) and ancestor-chain evaluator for top-level documents and nested iframes.
//! - **Deterministic Anti-Fingerprinting Shields** ([`FingerprintShield`], [`ShieldLevel`]):
//!   per-origin + per-session keyed PRNG (FNV-1a + SplitMix64) injecting sub-perceptual `±1` LSB
//!   deterministic noise into Canvas2D/WebGL RGBA readbacks and `AudioBuffer` probes, plus
//!   `navigator.hardwareConcurrency` (`4`/`8`), `navigator.deviceMemory` (`4`/`8` GiB), and
//!   standard system font enumeration capping.

#![forbid(unsafe_code)]

#[cfg(test)]
extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Default maximum number of origins tracked in [`AcceptChStore`].
pub const DEFAULT_MAX_ACCEPT_CH_ORIGINS: usize = 512;

/// Sub-perceptual 1-LSB IEEE-754 `f32` audio perturbation magnitude (`2^-23`, ~`-138 dB`).
pub const AUDIO_LSB_EPSILON: f32 = 1.0 / 8_388_608.0;

/// Standard system font allowlist exposed under [`ShieldLevel::Standard`].
pub const STANDARD_SYSTEM_FONTS: &[&str] = &[
    "Arial",
    "Courier New",
    "Geist",
    "Geist Mono",
    "Georgia",
    "Helvetica",
    "Liberation Mono",
    "Liberation Sans",
    "Liberation Serif",
    "Times New Roman",
    "Trebuchet MS",
    "Verdana",
    "monospace",
    "sans-serif",
    "serif",
];

/// Minimal system font allowlist exposed under [`ShieldLevel::Strict`].
pub const STRICT_SYSTEM_FONTS: &[&str] = &[
    "Arial",
    "Courier New",
    "Georgia",
    "Times New Roman",
    "Verdana",
    "monospace",
    "sans-serif",
    "serif",
];

/// Chromium GREASE delimiter characters rotated deterministically by major browser version.
const GREASE_CHARS: &[char] = &[' ', '(', ':', '-', '.', '/', ')', ';', '=', '?', '_'];

/// Chromium GREASE version strings rotated deterministically by major browser version.
const GREASE_VERSIONS: &[&str] = &["8", "99", "24"];

// ===========================================================================
// 0. Origin & Structured-Field Helpers
// ===========================================================================

/// Normalized web origin (`scheme://host[:port]`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Origin {
    /// Lowercase URL scheme (`"https"`, `"http"`, etc.).
    pub scheme: String,
    /// Lowercase hostname (without trailing dot, IPv6 brackets preserved).
    pub host: String,
    /// Explicit or default port number (`443` for `https`, `80` for `http`).
    pub port: u16,
}

impl Origin {
    /// Parse a URL or origin string (e.g. `"https://maps.example.com:443/tiles"`).
    ///
    /// Returns `None` if the input lacks a valid scheme, host, or port.
    pub fn parse(input: &str) -> Option<Self> {
        let trimmed = input.trim();
        let scheme_end = trimmed.find("://")?;
        let scheme_raw = &trimmed[..scheme_end];
        if scheme_raw.is_empty()
            || !scheme_raw
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
        {
            return None;
        }
        let rest = &trimmed[scheme_end + 3..];
        let authority_end = rest
            .as_bytes()
            .iter()
            .position(|&b| matches!(b, b'/' | b'?' | b'#'))
            .unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        if authority.is_empty()
            || authority
                .bytes()
                .any(|b| b == b'\\' || b <= b' ' || b == 0x7f)
        {
            return None;
        }
        // Strip optional userinfo (`user:pass@`).
        let hostport = match authority.rfind('@') {
            Some(at) => &authority[at + 1..],
            None => authority,
        };
        if hostport.is_empty() {
            return None;
        }

        let (host_raw, port_opt) = if hostport.starts_with('[') {
            let close = hostport.find(']')?;
            let host_part = &hostport[..=close];
            let inner = &host_part[1..host_part.len() - 1];
            if inner.is_empty()
                || !inner
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
            {
                return None;
            }
            let tail = &hostport[close + 1..];
            if tail.is_empty() {
                (host_part, None)
            } else if let Some(port_str) = tail.strip_prefix(':') {
                let p = port_str.parse::<u16>().ok().filter(|&p| p > 0)?;
                (host_part, Some(p))
            } else {
                return None;
            }
        } else if let Some(colon) = hostport.rfind(':') {
            let host_part = &hostport[..colon];
            let port_str = &hostport[colon + 1..];
            let p = port_str.parse::<u16>().ok().filter(|&p| p > 0)?;
            (host_part, Some(p))
        } else {
            (hostport, None)
        };

        if host_raw.is_empty()
            || host_raw.starts_with('.')
            || host_raw.contains("..")
            || (!host_raw.starts_with('[')
                && host_raw
                    .bytes()
                    .any(|b| !(b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')))
        {
            return None;
        }
        // Allow at most one trailing DNS root dot and canonicalize it away.
        let host_canon = if let Some(stripped) = host_raw.strip_suffix('.') {
            if stripped.is_empty() || stripped.ends_with('.') {
                return None;
            }
            stripped
        } else {
            host_raw
        };

        let default_port = if scheme_raw.eq_ignore_ascii_case("https")
            || scheme_raw.eq_ignore_ascii_case("wss")
        {
            443
        } else if scheme_raw.eq_ignore_ascii_case("http")
            || scheme_raw.eq_ignore_ascii_case("ws")
        {
            80
        } else {
            0
        };
        let port = port_opt.unwrap_or(default_port);
        if port == 0 {
            return None;
        }

        Some(Self {
            scheme: scheme_raw.to_ascii_lowercase(),
            host: host_canon.to_ascii_lowercase(),
            port,
        })
    }

    /// Returns `true` if this origin uses the `https` scheme.
    pub fn is_https(&self) -> bool {
        self.scheme == "https"
    }

    /// Returns `true` if this origin is potentially trustworthy (W3C Secure Contexts):
    /// `https://`, or `http://` targeting `localhost`, `*.localhost`, `127.0.0.1`, or `[::1]`.
    pub fn is_trustworthy(&self) -> bool {
        if self.is_https() {
            return true;
        }
        if self.scheme != "http" {
            return false;
        }
        let host = self.host.strip_suffix('.').unwrap_or(&self.host);
        host == "localhost"
            || host.ends_with(".localhost")
            || host == "127.0.0.1"
            || host == "[::1]"
    }

    /// Returns `true` if `self` and `other` share the exact same `(scheme, host, port)`.
    pub fn same_origin(&self, other: &Self) -> bool {
        self == other
    }

    /// Canonical serialized origin string, omitting default ports (`443` for `https`, `80` for `http`).
    pub fn serialize(&self) -> String {
        let is_default = (self.scheme == "https" && self.port == 443)
            || (self.scheme == "http" && self.port == 80);
        let extra = if is_default { 3 } else { 9 };
        let mut out = String::with_capacity(self.scheme.len() + self.host.len() + extra);
        out.push_str(&self.scheme);
        out.push_str("://");
        out.push_str(&self.host);
        if !is_default {
            out.push(':');
            push_u32(&mut out, self.port as u32);
        }
        out
    }
}

/// Append a decimal `u32` into `out` without `core::fmt` overhead.
#[inline]
fn push_u32(out: &mut String, mut n: u32) {
    let mut buf = [0u8; 10];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Append `value` escaped as an RFC 8941 Structured Fields quoted string (`"..."`) into `out`.
#[inline]
fn push_sf_quoted(out: &mut String, value: &str) {
    out.push('"');
    let bytes = value.as_bytes();
    let mut start = 0;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'"' || b == b'\\' {
            if idx > start {
                out.push_str(&value[start..idx]);
            }
            out.push('\\');
            out.push(b as char);
            start = idx + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&value[start..]);
    }
    out.push('"');
}

/// Escape a string as an RFC 8941 Structured Fields quoted string (`"..."`).
fn sf_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    push_sf_quoted(&mut out, value);
    out
}

/// Append `"Brand";v="Version"` directly into `out`.
#[inline]
fn push_brand_sf(out: &mut String, brand: &str, version: &str) {
    push_sf_quoted(out, brand);
    out.push_str(";v=");
    push_sf_quoted(out, version);
}

/// Append `"Brand";v="<major>"` directly into `out` without intermediate string allocation.
#[inline]
fn push_brand_major_sf(out: &mut String, brand: &str, major: u32) {
    push_sf_quoted(out, brand);
    out.push_str(";v=\"");
    push_u32(out, major);
    out.push('"');
}

/// Append the GREASE brand directly into `out`, with optional `.0.0.0` suffix.
#[inline]
fn push_grease_brand_sf(out: &mut String, seed: u32, full: bool) {
    let idx = seed as usize;
    let c1 = GREASE_CHARS[idx % GREASE_CHARS.len()];
    let c2 = GREASE_CHARS[(idx + 1) % GREASE_CHARS.len()];
    let ver = GREASE_VERSIONS[idx % GREASE_VERSIONS.len()];
    // None of GREASE_CHARS contain `"` or `\`, so direct append is RFC 8941 exact.
    out.push_str("\"Not");
    out.push(c1);
    out.push('A');
    out.push(c2);
    out.push_str("Brand\";v=\"");
    out.push_str(ver);
    if full {
        out.push_str(".0.0.0");
    }
    out.push('"');
}

// ===========================================================================
// 1. User-Agent Client Hints
// ===========================================================================

/// A brand/version pair formatted in `Sec-CH-UA` and `Sec-CH-UA-Full-Version-List`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrandVersion {
    /// Brand display name (e.g. `"Chromium"`, `"Google Chrome"`, or GREASE `"Not/A)Brand"`).
    pub brand: String,
    /// Significant (major) or full version string (e.g. `"159"` or `"159.0.8154.112"`).
    pub version: String,
}

impl BrandVersion {
    /// Construct a new brand/version pair.
    pub fn new(brand: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            brand: brand.into(),
            version: version.into(),
        }
    }

    /// Format as an RFC 8941 parameterized string item (`"Brand";v="Version"`).
    pub fn format_sf(&self) -> String {
        let mut out = String::with_capacity(self.brand.len() + self.version.len() + 7);
        push_brand_sf(&mut out, &self.brand, &self.version);
        out
    }
}

/// Supported User-Agent Client Hint header tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClientHint {
    /// Low-entropy: brand & major version list (`Sec-CH-UA`).
    SecChUa,
    /// Low-entropy: mobile device indicator (`Sec-CH-UA-Mobile`).
    SecChUaMobile,
    /// Low-entropy: operating system platform (`Sec-CH-UA-Platform`).
    SecChUaPlatform,
    /// High-entropy: full brand version list (`Sec-CH-UA-Full-Version-List`).
    SecChUaFullVersionList,
    /// High-entropy: CPU architecture (`Sec-CH-UA-Arch`).
    SecChUaArch,
    /// High-entropy: CPU bitness (`Sec-CH-UA-Bitness`).
    SecChUaBitness,
    /// High-entropy: device model (`Sec-CH-UA-Model`).
    SecChUaModel,
    /// High-entropy: OS platform version (`Sec-CH-UA-Platform-Version`).
    SecChUaPlatformVersion,
    /// High-entropy: 32-bit emulation on 64-bit OS (`Sec-CH-UA-WoW64`).
    SecChUaWow64,
    /// High-entropy: device form factors (`Sec-CH-UA-Form-Factors`).
    SecChUaFormFactors,
}

impl ClientHint {
    /// All low-entropy hints always safe to send.
    pub const LOW_ENTROPY: [ClientHint; 3] = [
        ClientHint::SecChUa,
        ClientHint::SecChUaMobile,
        ClientHint::SecChUaPlatform,
    ];

    /// All high-entropy hints requiring HTTPS + `Accept-CH` opt-in.
    pub const HIGH_ENTROPY: [ClientHint; 7] = [
        ClientHint::SecChUaFullVersionList,
        ClientHint::SecChUaArch,
        ClientHint::SecChUaBitness,
        ClientHint::SecChUaModel,
        ClientHint::SecChUaPlatformVersion,
        ClientHint::SecChUaWow64,
        ClientHint::SecChUaFormFactors,
    ];

    /// All hints indexed by discriminant bit position (`0..10`).
    const ALL_BY_BIT: [ClientHint; 10] = [
        ClientHint::SecChUa,
        ClientHint::SecChUaMobile,
        ClientHint::SecChUaPlatform,
        ClientHint::SecChUaFullVersionList,
        ClientHint::SecChUaArch,
        ClientHint::SecChUaBitness,
        ClientHint::SecChUaModel,
        ClientHint::SecChUaPlatformVersion,
        ClientHint::SecChUaWow64,
        ClientHint::SecChUaFormFactors,
    ];

    /// Bitmask covering all high-entropy hints (bits `3..10`).
    const HIGH_ENTROPY_MASK: u16 = 0b11_1111_1000;

    /// Single-bit representation of this hint (`1u16 << idx`).
    #[inline(always)]
    const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    /// Canonical HTTP header name for this hint.
    pub const fn header_name(self) -> &'static str {
        match self {
            Self::SecChUa => "Sec-CH-UA",
            Self::SecChUaMobile => "Sec-CH-UA-Mobile",
            Self::SecChUaPlatform => "Sec-CH-UA-Platform",
            Self::SecChUaFullVersionList => "Sec-CH-UA-Full-Version-List",
            Self::SecChUaArch => "Sec-CH-UA-Arch",
            Self::SecChUaBitness => "Sec-CH-UA-Bitness",
            Self::SecChUaModel => "Sec-CH-UA-Model",
            Self::SecChUaPlatformVersion => "Sec-CH-UA-Platform-Version",
            Self::SecChUaWow64 => "Sec-CH-UA-WoW64",
            Self::SecChUaFormFactors => "Sec-CH-UA-Form-Factors",
        }
    }

    /// Parse an HTTP `Accept-CH` token (case-insensitive) into a [`ClientHint`].
    pub fn from_header_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        match trimmed.len() {
            9 if trimmed.eq_ignore_ascii_case("sec-ch-ua") => Some(Self::SecChUa),
            14 if trimmed.eq_ignore_ascii_case("sec-ch-ua-arch") => Some(Self::SecChUaArch),
            15 => {
                if trimmed.eq_ignore_ascii_case("sec-ch-ua-model") {
                    Some(Self::SecChUaModel)
                } else if trimmed.eq_ignore_ascii_case("sec-ch-ua-wow64") {
                    Some(Self::SecChUaWow64)
                } else {
                    None
                }
            }
            16 if trimmed.eq_ignore_ascii_case("sec-ch-ua-mobile") => Some(Self::SecChUaMobile),
            17 if trimmed.eq_ignore_ascii_case("sec-ch-ua-bitness") => Some(Self::SecChUaBitness),
            18 if trimmed.eq_ignore_ascii_case("sec-ch-ua-platform") => Some(Self::SecChUaPlatform),
            22 if trimmed.eq_ignore_ascii_case("sec-ch-ua-form-factors") => {
                Some(Self::SecChUaFormFactors)
            }
            26 if trimmed.eq_ignore_ascii_case("sec-ch-ua-platform-version") => {
                Some(Self::SecChUaPlatformVersion)
            }
            27 if trimmed.eq_ignore_ascii_case("sec-ch-ua-full-version-list") => {
                Some(Self::SecChUaFullVersionList)
            }
            _ => None,
        }
    }

    /// Returns `true` if this is a low-entropy hint always safe to transmit.
    pub const fn is_low_entropy(self) -> bool {
        matches!(
            self,
            Self::SecChUa | Self::SecChUaMobile | Self::SecChUaPlatform
        )
    }

    /// Returns `true` if this is a high-entropy hint gated on HTTPS and `Accept-CH`.
    pub const fn is_high_entropy(self) -> bool {
        !self.is_low_entropy()
    }

    /// Corresponding `Permissions-Policy` feature required to delegate this high-entropy
    /// hint to third-party subresources.
    pub const fn permissions_policy_feature(self) -> Option<PolicyFeature> {
        match self {
            Self::SecChUaFullVersionList => Some(PolicyFeature::ChUaFullVersionList),
            Self::SecChUaArch => Some(PolicyFeature::ChUaArch),
            Self::SecChUaBitness => Some(PolicyFeature::ChUaBitness),
            Self::SecChUaModel => Some(PolicyFeature::ChUaModel),
            Self::SecChUaPlatformVersion => Some(PolicyFeature::ChUaPlatformVersion),
            Self::SecChUaWow64 => Some(PolicyFeature::ChUaWow64),
            Self::SecChUaFormFactors => Some(PolicyFeature::ChUaFormFactors),
            Self::SecChUa | Self::SecChUaMobile | Self::SecChUaPlatform => None,
        }
    }
}

/// Per-origin store for HTTPS `Accept-CH` opt-in preferences.
#[derive(Debug, Clone)]
pub struct AcceptChStore {
    entries: BTreeMap<Origin, u16>,
    max_origins: usize,
}

impl Default for AcceptChStore {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_ACCEPT_CH_ORIGINS)
    }
}

impl AcceptChStore {
    /// Create a new `Accept-CH` store bounded to `max_origins` origins.
    pub fn new(max_origins: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            max_origins: max_origins.max(1),
        }
    }

    /// Record an `Accept-CH` response header for `origin`.
    ///
    /// Enforces HTTPS-only opt-in: non-HTTPS origins are rejected and return `false`.
    /// An empty `Accept-CH` header clears previously stored preferences for `origin`.
    pub fn record_accept_ch(&mut self, origin: &Origin, header_value: &str) -> bool {
        if !origin.is_https() {
            return false;
        }

        let mut mask = 0u16;
        for token in header_value.split(',') {
            let trimmed = token.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(hint) = ClientHint::from_header_name(trimmed) {
                mask |= hint.bit();
            }
        }

        if mask == 0 {
            self.entries.remove(origin);
            return true;
        }

        if let Some(slot) = self.entries.get_mut(origin) {
            *slot = mask;
            return true;
        }

        if self.entries.len() >= self.max_origins {
            let _ = self.entries.pop_first();
        }

        self.entries.insert(origin.clone(), mask);
        true
    }

    /// Return the raw bitmask of opted-in hints for `origin` (0 for non-HTTPS origins).
    #[inline]
    fn opted_in_mask(&self, origin: &Origin) -> u16 {
        if !origin.is_https() {
            return 0;
        }
        self.entries.get(origin).copied().unwrap_or(0)
    }

    /// Return the set of opted-in [`ClientHint`]s for `origin` (empty for non-HTTPS origins).
    pub fn opted_in_hints(&self, origin: &Origin) -> BTreeSet<ClientHint> {
        let mut mask = self.opted_in_mask(origin);
        let mut out = BTreeSet::new();
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            out.insert(ClientHint::ALL_BY_BIT[idx]);
            mask &= mask - 1;
        }
        out
    }

    /// Check whether `origin` has explicitly opted in to `hint` over HTTPS.
    pub fn is_opted_in(&self, origin: &Origin, hint: ClientHint) -> bool {
        (self.opted_in_mask(origin) & hint.bit()) != 0
    }

    /// Remove stored `Accept-CH` preferences for `origin`.
    pub fn clear_origin(&mut self, origin: &Origin) {
        self.entries.remove(origin);
    }

    /// Clear all stored `Accept-CH` preferences.
    pub fn clear_all(&mut self) {
        self.entries.clear();
    }

    /// Number of origins currently stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no origins are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// User-Agent Client Hints generator with Chromium GREASE brand rotation and privacy gating.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserAgentHints {
    /// Primary browser brand name (e.g. `"Google Chrome"`).
    pub brand: String,
    /// Browser major version (e.g. [`crate::identity::CHROME_MAJOR`]).
    pub major_version: u32,
    /// Full browser version string (e.g. [`crate::identity::CHROME_FULL`]).
    pub full_version: String,
    /// Compatibility engine brand (e.g. `"Chromium"`).
    pub engine_brand: String,
    /// Whether the device is mobile (`?1` vs `?0`).
    pub mobile: bool,
    /// Operating system platform (`"Linux"` for Linux-compat profiles).
    pub platform: String,
    /// Operating system platform version (`""` on Linux desktop per Chromium spec).
    pub platform_version: String,
    /// CPU architecture (`"x86"` on `x86_64`).
    pub arch: String,
    /// CPU bitness (`"64"` or `"32"`).
    pub bitness: String,
    /// Device model (`""` on desktop).
    pub model: String,
    /// Rotation seed controlling deterministic Chromium GREASE brand & permutation order.
    pub grease_seed: u32,
    /// Whether running 32-bit emulation on 64-bit OS (`?0` on Linux desktop).
    pub wow64: bool,
    /// Device form factors (e.g. `["Desktop"]`).
    pub form_factors: Vec<String>,
}

impl Default for UserAgentHints {
    fn default() -> Self {
        crate::identity::IdentityProfile::LinuxCompat
            .user_agent_hints()
            .expect("LinuxCompat always provides coherent Client Hints")
    }
}

impl UserAgentHints {
    /// Coherent reduced Linux x86 64-bit defaults derived from [`crate::identity`] constants.
    pub(crate) fn linux_compat_defaults() -> Self {
        Self {
            brand: "Google Chrome".to_string(),
            major_version: crate::identity::CHROME_MAJOR,
            full_version: crate::identity::CHROME_FULL.to_string(),
            engine_brand: "Chromium".to_string(),
            mobile: false,
            platform: "Linux".to_string(),
            platform_version: String::new(),
            arch: "x86".to_string(),
            bitness: "64".to_string(),
            model: String::new(),
            grease_seed: crate::identity::CHROME_MAJOR,
            wow64: false,
            form_factors: alloc::vec!["Desktop".to_string()],
        }
    }

    /// Emit only the 3 low-entropy Client Hint headers (`Sec-CH-UA`, `-Mobile`, `-Platform`).
    pub fn low_entropy_headers(&self) -> Vec<(String, String)> {
        ClientHint::LOW_ENTROPY
            .iter()
            .copied()
            .map(|hint| (hint.header_name().to_string(), self.format_hint_value(hint)))
            .collect()
    }

    /// Compute the deterministic Chromium GREASE brand/version pair for this configuration.
    pub fn grease_brand(&self) -> BrandVersion {
        let idx = self.grease_seed as usize;
        let c1 = GREASE_CHARS[idx % GREASE_CHARS.len()];
        let c2 = GREASE_CHARS[(idx + 1) % GREASE_CHARS.len()];
        let brand = format!("Not{}A{}Brand", c1, c2);
        let version = GREASE_VERSIONS[idx % GREASE_VERSIONS.len()];
        BrandVersion::new(brand, version)
    }

    /// Build the ordered 3-brand list for `Sec-CH-UA` with GREASE rotation.
    pub fn brand_list(&self) -> Vec<BrandVersion> {
        let grease = self.grease_brand();
        let engine = BrandVersion::new(&self.engine_brand, self.major_version.to_string());
        let primary = BrandVersion::new(&self.brand, self.major_version.to_string());
        Self::permute_brands(self.grease_seed, grease, engine, primary)
    }

    /// Build the ordered 3-brand list for `Sec-CH-UA-Full-Version-List`.
    pub fn full_version_brand_list(&self) -> Vec<BrandVersion> {
        let mut grease = self.grease_brand();
        grease.version = format!("{}.0.0.0", grease.version);
        let engine = BrandVersion::new(&self.engine_brand, &self.full_version);
        let primary = BrandVersion::new(&self.brand, &self.full_version);
        Self::permute_brands(self.grease_seed, grease, engine, primary)
    }

    /// Chromium's deterministic 3-brand permutation order (`seed % 6`).
    fn permute_brands(
        seed: u32,
        grease: BrandVersion,
        engine: BrandVersion,
        primary: BrandVersion,
    ) -> Vec<BrandVersion> {
        match seed % 6 {
            0 => alloc::vec![grease, engine, primary],
            1 => alloc::vec![grease, primary, engine],
            2 => alloc::vec![engine, grease, primary],
            3 => alloc::vec![engine, primary, grease],
            4 => alloc::vec![primary, grease, engine],
            _ => alloc::vec![primary, engine, grease],
        }
    }

    /// Format a single [`ClientHint`] value according to RFC 8941 Structured Fields.
    pub fn format_hint_value(&self, hint: ClientHint) -> String {
        match hint {
            ClientHint::SecChUa => {
                let mut out =
                    String::with_capacity(self.engine_brand.len() + self.brand.len() + 48);
                let order: [u8; 3] = match self.grease_seed % 6 {
                    0 => [0, 1, 2],
                    1 => [0, 2, 1],
                    2 => [1, 0, 2],
                    3 => [1, 2, 0],
                    4 => [2, 0, 1],
                    _ => [2, 1, 0],
                };
                for (pos, &slot) in order.iter().enumerate() {
                    if pos > 0 {
                        out.push_str(", ");
                    }
                    match slot {
                        0 => push_grease_brand_sf(&mut out, self.grease_seed, false),
                        1 => push_brand_major_sf(&mut out, &self.engine_brand, self.major_version),
                        _ => push_brand_major_sf(&mut out, &self.brand, self.major_version),
                    }
                }
                out
            }
            ClientHint::SecChUaMobile => {
                if self.mobile {
                    "?1".to_string()
                } else {
                    "?0".to_string()
                }
            }
            ClientHint::SecChUaPlatform => sf_quote(&self.platform),
            ClientHint::SecChUaFullVersionList => {
                let mut out = String::with_capacity(
                    self.engine_brand.len() + self.brand.len() + self.full_version.len() * 2 + 48,
                );
                let order: [u8; 3] = match self.grease_seed % 6 {
                    0 => [0, 1, 2],
                    1 => [0, 2, 1],
                    2 => [1, 0, 2],
                    3 => [1, 2, 0],
                    4 => [2, 0, 1],
                    _ => [2, 1, 0],
                };
                for (pos, &slot) in order.iter().enumerate() {
                    if pos > 0 {
                        out.push_str(", ");
                    }
                    match slot {
                        0 => push_grease_brand_sf(&mut out, self.grease_seed, true),
                        1 => push_brand_sf(&mut out, &self.engine_brand, &self.full_version),
                        _ => push_brand_sf(&mut out, &self.brand, &self.full_version),
                    }
                }
                out
            }
            ClientHint::SecChUaArch => sf_quote(&self.arch),
            ClientHint::SecChUaBitness => sf_quote(&self.bitness),
            ClientHint::SecChUaModel => sf_quote(&self.model),
            ClientHint::SecChUaPlatformVersion => sf_quote(&self.platform_version),
            ClientHint::SecChUaWow64 => {
                if self.wow64 {
                    "?1".to_string()
                } else {
                    "?0".to_string()
                }
            }
            ClientHint::SecChUaFormFactors => {
                let cap: usize = self.form_factors.iter().map(|f| f.len() + 4).sum();
                let mut out = String::with_capacity(cap);
                for (idx, factor) in self.form_factors.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    push_sf_quoted(&mut out, factor);
                }
                out
            }
        }
    }

    /// Build the outgoing `Sec-CH-UA*` HTTP request headers for a request from
    /// `document_origin` to `request_origin`.
    ///
    /// Rules enforced:
    /// 1. Low-entropy hints (`Sec-CH-UA`, `Sec-CH-UA-Mobile`, `Sec-CH-UA-Platform`) are
    ///    always included.
    /// 2. High-entropy hints are ONLY sent when `request_origin.is_https()` is `true`.
    /// 3. For first-party requests (`request_origin == document_origin`), a high-entropy
    ///    hint is sent only if `request_origin` opted in via `Accept-CH`.
    /// 4. For third-party subresources (`request_origin != document_origin`), a high-entropy
    ///    hint is NEVER leaked unless BOTH:
    ///    - `document_policy` explicitly delegates the hint's `ch-ua-*` feature to
    ///      `request_origin`, AND
    ///    - the hint is opted in via `Accept-CH` (for `document_origin` or `request_origin`).
    pub fn build_request_headers(
        &self,
        document_origin: &Origin,
        request_origin: &Origin,
        accept_ch: &AcceptChStore,
        document_policy: Option<&PermissionsPolicy>,
    ) -> Vec<(String, String)> {
        self.build_request_headers_with_shield(
            document_origin,
            request_origin,
            accept_ch,
            document_policy,
            ShieldLevel::Standard,
        )
    }

    /// Build outgoing `Sec-CH-UA*` request headers with [`ShieldLevel`] enforcement.
    ///
    /// Under [`ShieldLevel::Strict`], all high-entropy hints are withheld regardless of
    /// `Accept-CH` or `Permissions-Policy`.
    pub fn build_request_headers_with_shield(
        &self,
        document_origin: &Origin,
        request_origin: &Origin,
        accept_ch: &AcceptChStore,
        document_policy: Option<&PermissionsPolicy>,
        shield_level: ShieldLevel,
    ) -> Vec<(String, String)> {
        if !request_origin.is_trustworthy() {
            return Vec::new();
        }

        if shield_level == ShieldLevel::Strict || !request_origin.is_https() {
            let mut headers = Vec::with_capacity(3);
            for hint in ClientHint::LOW_ENTROPY {
                headers.push((hint.header_name().to_string(), self.format_hint_value(hint)));
            }
            return headers;
        }

        let is_same_origin = document_origin.same_origin(request_origin);
        let candidate_mask = if is_same_origin {
            accept_ch.opted_in_mask(request_origin) & ClientHint::HIGH_ENTROPY_MASK
        } else if document_policy.is_some() {
            (accept_ch.opted_in_mask(document_origin) | accept_ch.opted_in_mask(request_origin))
                & ClientHint::HIGH_ENTROPY_MASK
        } else {
            0
        };

        let mut headers = Vec::with_capacity(3 + candidate_mask.count_ones() as usize);
        for hint in ClientHint::LOW_ENTROPY {
            headers.push((hint.header_name().to_string(), self.format_hint_value(hint)));
        }

        let mut bits = candidate_mask;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let hint = ClientHint::ALL_BY_BIT[idx];
            let allowed = if is_same_origin {
                true
            } else {
                match (document_policy, hint.permissions_policy_feature()) {
                    (Some(policy), Some(feature)) => {
                        policy.is_explicitly_delegated(feature, document_origin, request_origin)
                    }
                    _ => false,
                }
            };
            if allowed {
                headers.push((hint.header_name().to_string(), self.format_hint_value(hint)));
            }
        }

        headers
    }
}

// ===========================================================================
// 2. Permissions-Policy Engine
// ===========================================================================

/// Policy-controlled browser features governed by `Permissions-Policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PolicyFeature {
    /// `camera`
    Camera,
    /// `microphone`
    Microphone,
    /// `geolocation`
    Geolocation,
    /// `fullscreen`
    Fullscreen,
    /// `payment`
    Payment,
    /// `usb`
    Usb,
    /// `midi`
    Midi,
    /// `xr-spatial-tracking` (also accepts `webxr` alias)
    WebXr,
    /// `clipboard-write`
    ClipboardWrite,
    /// `ch-ua-full-version-list`
    ChUaFullVersionList,
    /// `ch-ua-arch`
    ChUaArch,
    /// `ch-ua-bitness`
    ChUaBitness,
    /// `ch-ua-model`
    ChUaModel,
    /// `ch-ua-platform-version`
    ChUaPlatformVersion,
    /// `ch-ua-wow64`
    ChUaWow64,
    /// `ch-ua-form-factors`
    ChUaFormFactors,
}

impl PolicyFeature {
    /// Canonical `Permissions-Policy` directive token name.
    pub const fn token_name(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Microphone => "microphone",
            Self::Geolocation => "geolocation",
            Self::Fullscreen => "fullscreen",
            Self::Payment => "payment",
            Self::Usb => "usb",
            Self::Midi => "midi",
            Self::WebXr => "xr-spatial-tracking",
            Self::ClipboardWrite => "clipboard-write",
            Self::ChUaFullVersionList => "ch-ua-full-version-list",
            Self::ChUaArch => "ch-ua-arch",
            Self::ChUaBitness => "ch-ua-bitness",
            Self::ChUaModel => "ch-ua-model",
            Self::ChUaPlatformVersion => "ch-ua-platform-version",
            Self::ChUaWow64 => "ch-ua-wow64",
            Self::ChUaFormFactors => "ch-ua-form-factors",
        }
    }

    /// Compact 0..16 index for inline nibble-packed [`PermissionsPolicy`] storage.
    #[inline(always)]
    const fn idx(self) -> usize {
        self as usize
    }

    /// Parse a `Permissions-Policy` feature token (case-insensitive).
    pub fn parse(token: &str) -> Option<Self> {
        let trimmed = token.trim();
        match trimmed.len() {
            3 if trimmed.eq_ignore_ascii_case("usb") => Some(Self::Usb),
            4 if trimmed.eq_ignore_ascii_case("midi") => Some(Self::Midi),
            5 if trimmed.eq_ignore_ascii_case("webxr") => Some(Self::WebXr),
            6 if trimmed.eq_ignore_ascii_case("camera") => Some(Self::Camera),
            7 if trimmed.eq_ignore_ascii_case("payment") => Some(Self::Payment),
            10 => {
                if trimmed.eq_ignore_ascii_case("microphone") {
                    Some(Self::Microphone)
                } else if trimmed.eq_ignore_ascii_case("fullscreen") {
                    Some(Self::Fullscreen)
                } else if trimmed.eq_ignore_ascii_case("ch-ua-arch") {
                    Some(Self::ChUaArch)
                } else {
                    None
                }
            }
            11 => {
                if trimmed.eq_ignore_ascii_case("geolocation") {
                    Some(Self::Geolocation)
                } else if trimmed.eq_ignore_ascii_case("ch-ua-model") {
                    Some(Self::ChUaModel)
                } else if trimmed.eq_ignore_ascii_case("ch-ua-wow64") {
                    Some(Self::ChUaWow64)
                } else {
                    None
                }
            }
            13 if trimmed.eq_ignore_ascii_case("ch-ua-bitness") => Some(Self::ChUaBitness),
            15 if trimmed.eq_ignore_ascii_case("clipboard-write") => Some(Self::ClipboardWrite),
            18 if trimmed.eq_ignore_ascii_case("ch-ua-form-factors") => {
                Some(Self::ChUaFormFactors)
            }
            19 if trimmed.eq_ignore_ascii_case("xr-spatial-tracking") => Some(Self::WebXr),
            22 if trimmed.eq_ignore_ascii_case("ch-ua-platform-version") => {
                Some(Self::ChUaPlatformVersion)
            }
            23 if trimmed.eq_ignore_ascii_case("ch-ua-full-version-list") => {
                Some(Self::ChUaFullVersionList)
            }
            _ => None,
        }
    }
}

/// Parsed allowlist for a single [`PolicyFeature`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Allowlist {
    /// `*` — allowed for all origins.
    All,
    /// `()` — disabled for all origins, including `self`.
    None,
    /// Explicit set of allowed origins and optional `self` keyword.
    Origins {
        /// Whether `self` (the policy-owning document's origin) is allowed.
        allow_self: bool,
        /// Additional explicitly listed origins.
        origins: BTreeSet<Origin>,
    },
}

impl Allowlist {
    /// Construct an allowlist permitting only `self`.
    pub fn self_only() -> Self {
        Self::Origins {
            allow_self: true,
            origins: BTreeSet::new(),
        }
    }

    /// Evaluate whether `target_origin` is permitted when this allowlist belongs to `owner_origin`.
    pub fn allows(&self, owner_origin: &Origin, target_origin: &Origin) -> bool {
        match self {
            Self::All => true,
            Self::None => false,
            Self::Origins {
                allow_self,
                origins,
            } => {
                (*allow_self && owner_origin.same_origin(target_origin))
                    || origins.contains(target_origin)
            }
        }
    }
}

/// Inline 4-bit state encodings for [`PermissionsPolicy::states`] (16 features × 4 bits).
const POLICY_UNSET: u64 = 0;
const POLICY_ALL: u64 = 1;
const POLICY_NONE: u64 = 2;
const POLICY_SELF_ONLY: u64 = 3;
const POLICY_CUSTOM: u64 = 4;
const POLICY_EMPTY_ORIGINS: u64 = 5;

static ALLOWLIST_ALL: Allowlist = Allowlist::All;
static ALLOWLIST_NONE: Allowlist = Allowlist::None;
static ALLOWLIST_SELF_ONLY: Allowlist = Allowlist::Origins {
    allow_self: true,
    origins: BTreeSet::new(),
};
static ALLOWLIST_EMPTY_ORIGINS: Allowlist = Allowlist::Origins {
    allow_self: false,
    origins: BTreeSet::new(),
};

/// Parsed `Permissions-Policy` HTTP header map.
///
/// All 16 [`PolicyFeature`] directives store their common states (`*`, `()`, `(self)`)
/// inline in a single 64-bit word (`states`), avoiding heap allocations for standard
/// policies; only directives with explicit third-party origins allocate in `custom`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PermissionsPolicy {
    states: u64,
    custom: Vec<(PolicyFeature, Allowlist)>,
}

impl PermissionsPolicy {
    /// Create an empty policy (all features fall back to their default `self` allowlist).
    pub fn new() -> Self {
        Self {
            states: 0,
            custom: Vec::new(),
        }
    }

    #[inline(always)]
    fn state_of(&self, feature: PolicyFeature) -> u64 {
        (self.states >> (feature.idx() * 4)) & 0xF
    }

    #[inline(always)]
    fn set_state(&mut self, feature: PolicyFeature, state: u64) {
        let shift = feature.idx() * 4;
        self.states = (self.states & !(0xFu64 << shift)) | ((state & 0xF) << shift);
    }

    #[inline]
    fn custom_get(&self, feature: PolicyFeature) -> Option<&Allowlist> {
        self.custom
            .binary_search_by_key(&feature, |(f, _)| *f)
            .ok()
            .map(|idx| &self.custom[idx].1)
    }

    /// Parse an RFC 8941 `Permissions-Policy` structured dictionary header.
    ///
    /// Examples:
    /// - `camera=()`
    /// - `geolocation=(self "https://maps.example.com"), fullscreen=*`
    /// - `payment=self, usb=(), ch-ua-arch=(self "https://cdn.example.com")`
    pub fn parse(header: &str) -> Self {
        let mut policy = Self::new();
        for member in TopLevelCommaIter::new(header) {
            let member = member.trim();
            if member.is_empty() {
                continue;
            }
            let Some(eq_pos) = member.find('=') else {
                continue;
            };
            let key = member[..eq_pos].trim();
            let raw_val = member[eq_pos + 1..].trim();
            let Some(feature) = PolicyFeature::parse(key) else {
                continue;
            };
            if let Some(allowlist) = parse_allowlist_value(raw_val) {
                policy.set_directive(feature, allowlist);
            }
        }
        policy
    }

    /// Insert or replace the allowlist for `feature`.
    pub fn set_directive(&mut self, feature: PolicyFeature, allowlist: Allowlist) {
        let prev = self.state_of(feature);
        match allowlist {
            Allowlist::All => {
                self.set_state(feature, POLICY_ALL);
                if prev == POLICY_CUSTOM {
                    if let Ok(idx) = self.custom.binary_search_by_key(&feature, |(f, _)| *f) {
                        self.custom.remove(idx);
                    }
                }
            }
            Allowlist::None => {
                self.set_state(feature, POLICY_NONE);
                if prev == POLICY_CUSTOM {
                    if let Ok(idx) = self.custom.binary_search_by_key(&feature, |(f, _)| *f) {
                        self.custom.remove(idx);
                    }
                }
            }
            Allowlist::Origins {
                allow_self: true,
                ref origins,
            } if origins.is_empty() => {
                self.set_state(feature, POLICY_SELF_ONLY);
                if prev == POLICY_CUSTOM {
                    if let Ok(idx) = self.custom.binary_search_by_key(&feature, |(f, _)| *f) {
                        self.custom.remove(idx);
                    }
                }
            }
            Allowlist::Origins {
                allow_self: false,
                ref origins,
            } if origins.is_empty() => {
                self.set_state(feature, POLICY_EMPTY_ORIGINS);
                if prev == POLICY_CUSTOM {
                    if let Ok(idx) = self.custom.binary_search_by_key(&feature, |(f, _)| *f) {
                        self.custom.remove(idx);
                    }
                }
            }
            other => {
                self.set_state(feature, POLICY_CUSTOM);
                match self.custom.binary_search_by_key(&feature, |(f, _)| *f) {
                    Ok(idx) => self.custom[idx].1 = other,
                    Err(idx) => self.custom.insert(idx, (feature, other)),
                }
            }
        }
    }

    /// Look up the explicit allowlist for `feature`, if declared in the header.
    pub fn directive(&self, feature: PolicyFeature) -> Option<&Allowlist> {
        match self.state_of(feature) {
            POLICY_UNSET => None,
            POLICY_ALL => Some(&ALLOWLIST_ALL),
            POLICY_NONE => Some(&ALLOWLIST_NONE),
            POLICY_SELF_ONLY => Some(&ALLOWLIST_SELF_ONLY),
            POLICY_EMPTY_ORIGINS => Some(&ALLOWLIST_EMPTY_ORIGINS),
            _ => self.custom_get(feature),
        }
    }

    /// Evaluate whether `feature` is allowed for `target_origin` under a document owned by
    /// `document_origin`.
    ///
    /// Features absent from the header default to `(self)` per W3C Permissions Policy.
    pub fn is_allowed(
        &self,
        feature: PolicyFeature,
        document_origin: &Origin,
        target_origin: &Origin,
    ) -> bool {
        match self.state_of(feature) {
            POLICY_UNSET | POLICY_SELF_ONLY => document_origin.same_origin(target_origin),
            POLICY_ALL => true,
            POLICY_NONE | POLICY_EMPTY_ORIGINS => false,
            _ => self
                .custom_get(feature)
                .map(|a| a.allows(document_origin, target_origin))
                .unwrap_or(false),
        }
    }

    /// Returns `true` only if `feature` has an explicit directive delegating permission to
    /// `target_origin` (used for cross-origin Client Hint delegation).
    pub fn is_explicitly_delegated(
        &self,
        feature: PolicyFeature,
        document_origin: &Origin,
        target_origin: &Origin,
    ) -> bool {
        match self.state_of(feature) {
            POLICY_UNSET | POLICY_NONE | POLICY_EMPTY_ORIGINS => false,
            POLICY_ALL => true,
            POLICY_SELF_ONLY => document_origin.same_origin(target_origin),
            _ => self
                .custom_get(feature)
                .map(|a| a.allows(document_origin, target_origin))
                .unwrap_or(false),
        }
    }

    /// Evaluate `feature` across an ancestor frame chain (`chain[0]` is the top-level document,
    /// `chain[chain.len() - 1]` is the target document/iframe).
    ///
    /// At every frame boundary from parent to child:
    /// 1. The parent's HTTP `Permissions-Policy` must allow `child.origin`.
    /// 2. If the child frame carries an explicit container `allow` policy (`container_allow`),
    ///    it must also permit `child.origin` (with `self` resolved against the parent origin).
    ///    If `container_allow` is absent for a cross-origin iframe, permission is denied unless
    ///    the parent's HTTP policy explicitly delegates `*` or `child.origin`.
    /// 3. The child's own HTTP `Permissions-Policy` must allow `child.origin`.
    pub fn evaluate_ancestor_chain(feature: PolicyFeature, chain: &[FramePolicyContext]) -> bool {
        if chain.is_empty() {
            return false;
        }

        // Top-level document must allow the feature for itself.
        let top = &chain[0];
        if !top.http_policy.is_allowed(feature, &top.origin, &top.origin) {
            return false;
        }

        // Walk each parent -> child iframe hop.
        for window in chain.windows(2) {
            let parent = &window[0];
            let child = &window[1];

            // Parent HTTP policy must delegate to child origin.
            if !parent
                .http_policy
                .is_allowed(feature, &parent.origin, &child.origin)
            {
                return false;
            }

            // Container `allow` attribute check (if present on the <iframe> element).
            if let Some(container_policy) = &child.container_allow {
                if !container_policy.is_allowed(feature, &parent.origin, &child.origin) {
                    return false;
                }
            }

            // Child's own HTTP policy must allow the feature for itself.
            if !child
                .http_policy
                .is_allowed(feature, &child.origin, &child.origin)
            {
                return false;
            }
        }

        true
    }
}

/// Frame node in a document / iframe ancestor chain for [`PermissionsPolicy::evaluate_ancestor_chain`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FramePolicyContext {
    /// Origin of this frame's document.
    pub origin: Origin,
    /// HTTP `Permissions-Policy` response header delivered with this frame.
    pub http_policy: PermissionsPolicy,
    /// Optional container policy from the embedding `<iframe allow="...">` attribute.
    pub container_allow: Option<PermissionsPolicy>,
}

impl FramePolicyContext {
    /// Construct a frame context with an HTTP policy and no container `allow` restriction.
    pub fn new(origin: Origin, http_policy: PermissionsPolicy) -> Self {
        Self {
            origin,
            http_policy,
            container_allow: None,
        }
    }

    /// Attach a container `allow` policy to this frame context.
    pub fn with_container_allow(mut self, container_allow: PermissionsPolicy) -> Self {
        self.container_allow = Some(container_allow);
        self
    }
}

/// Zero-allocation iterator splitting a structured-header dictionary on top-level commas
/// (ignoring commas inside parentheses or double-quoted strings).
struct TopLevelCommaIter<'a> {
    input: &'a str,
    pos: usize,
    done: bool,
}

impl<'a> TopLevelCommaIter<'a> {
    #[inline]
    fn new(input: &'a str) -> Self {
        Self {
            input,
            pos: 0,
            done: false,
        }
    }
}

impl<'a> Iterator for TopLevelCommaIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let bytes = self.input.as_bytes();
        let start = self.pos;
        let mut i = start;
        let mut in_quotes = false;
        let mut escaped = false;
        let mut paren_depth: usize = 0;

        while i < bytes.len() {
            let b = bytes[i];
            if in_quotes {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_quotes = false;
                }
            } else {
                match b {
                    b'"' => in_quotes = true,
                    b'(' => paren_depth = paren_depth.saturating_add(1),
                    b')' => paren_depth = paren_depth.saturating_sub(1),
                    b',' if paren_depth == 0 => {
                        self.pos = i + 1;
                        return Some(&self.input[start..i]);
                    }
                    _ => {}
                }
            }
            i += 1;
        }

        self.done = true;
        Some(&self.input[start..])
    }
}

/// Strip trailing RFC 8941 parameters (`;key=val`) outside quoted strings/parentheses.
#[inline]
fn strip_sf_parameters(val: &str) -> &str {
    let bytes = val.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut paren_depth: usize = 0;
    for (idx, &b) in bytes.iter().enumerate() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
            continue;
        }
        match b {
            b'"' => in_quotes = true,
            b'(' => paren_depth = paren_depth.saturating_add(1),
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b';' if paren_depth == 0 => return val[..idx].trim(),
            _ => {}
        }
    }
    val.trim()
}

/// Parse an allowlist value (`*`, `()`, `self`, `"https://..."`, or `(self "https://...")`).
fn parse_allowlist_value(raw: &str) -> Option<Allowlist> {
    let val = strip_sf_parameters(raw);
    if val.is_empty() {
        return None;
    }
    if val == "*" {
        return Some(Allowlist::All);
    }
    if val == "()" {
        return Some(Allowlist::None);
    }
    if val.eq_ignore_ascii_case("self") || val.eq_ignore_ascii_case("(self)") {
        return Some(Allowlist::self_only());
    }

    // Inner list: `(...)`
    if val.starts_with('(') {
        let close = val.rfind(')')?;
        let inner = val[1..close].trim();
        if inner.is_empty() {
            return Some(Allowlist::None);
        }
        if inner.eq_ignore_ascii_case("self") {
            return Some(Allowlist::self_only());
        }
        return parse_allowlist_items(inner);
    }

    // Single bare item: `self` or `"https://example.com"`
    parse_allowlist_items(val)
}

/// Parse space-separated allowlist items (`self`, `*`, or quoted origin strings).
fn parse_allowlist_items(inner: &str) -> Option<Allowlist> {
    let mut allow_self = false;
    let mut origins = BTreeSet::new();
    let bytes = inner.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        if bytes[i] == b'"' {
            i += 1;
            let content_start = i;
            let mut has_escape = false;
            let mut closed = false;
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'\\' && i + 1 < bytes.len() {
                    has_escape = true;
                    i += 2;
                } else if b == b'"' {
                    closed = true;
                    break;
                } else {
                    i += 1;
                }
            }
            if !closed {
                return None;
            }
            let content_end = i;
            i += 1; // skip closing quote

            if !has_escape {
                let slice = &inner[content_start..content_end];
                if slice == "*" {
                    return Some(Allowlist::All);
                }
                if let Some(origin) = Origin::parse(slice) {
                    origins.insert(origin);
                }
            } else {
                let mut unescaped = String::with_capacity(content_end - content_start);
                let mut chars = inner[content_start..content_end].chars();
                while let Some(ch) = chars.next() {
                    if ch == '\\' {
                        if let Some(next_ch) = chars.next() {
                            unescaped.push(next_ch);
                        }
                    } else {
                        unescaped.push(ch);
                    }
                }
                if unescaped == "*" {
                    return Some(Allowlist::All);
                }
                if let Some(origin) = Origin::parse(&unescaped) {
                    origins.insert(origin);
                }
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let tok = strip_sf_parameters(&inner[start..i]);
            if tok == "*" {
                return Some(Allowlist::All);
            } else if tok.eq_ignore_ascii_case("self") {
                allow_self = true;
            } else if let Some(origin) = Origin::parse(tok) {
                origins.insert(origin);
            }
        }
    }

    if !allow_self && origins.is_empty() {
        Some(Allowlist::None)
    } else {
        Some(Allowlist::Origins {
            allow_self,
            origins,
        })
    }
}

// ===========================================================================
// 3. Deterministic Anti-Fingerprinting Shields
// ===========================================================================

/// Anti-fingerprinting protection level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShieldLevel {
    /// Shields disabled: no readback perturbation, exact hardware & font values exposed.
    Off,
    /// Balanced protection: deterministic `±1` LSB noise, `4`/`8` hardware bucketing,
    /// and standard system font capping.
    #[default]
    Standard,
    /// Aggressive protection: higher-density deterministic `±1` LSB noise, single-bucket
    /// hardware values (`4` cores / `4` GiB), minimal font set, and high-entropy CH suppression.
    Strict,
}

/// FNV-1a 64-bit offset basis.
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

/// Compute a deterministic 64-bit FNV-1a hash over `bytes`.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

/// SplitMix64 Weyl increment constant.
const SPLITMIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline(always)]
const fn splitmix_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// SplitMix64 deterministic PRNG keyed by `(session_seed, domain, origin)`.
#[derive(Debug, Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn from_origin(session_seed: u64, domain_tag: &[u8], origin: &str, salt: u64) -> Self {
        let mut h = FNV1A_OFFSET_BASIS;
        for &b in &session_seed.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV1A_PRIME);
        }
        for &b in domain_tag {
            h ^= b as u64;
            h = h.wrapping_mul(FNV1A_PRIME);
        }
        h ^= 0xff;
        h = h.wrapping_mul(FNV1A_PRIME);
        for &b in origin.as_bytes() {
            h ^= b.to_ascii_lowercase() as u64;
            h = h.wrapping_mul(FNV1A_PRIME);
        }
        for &b in &salt.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV1A_PRIME);
        }
        Self { state: h }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_GAMMA);
        splitmix_mix(self.state)
    }

    /// Advance 4 independent SplitMix64 steps in parallel (breaks loop-carried dependency).
    #[inline(always)]
    fn next_u64x4(&mut self) -> [u64; 4] {
        let s1 = self.state.wrapping_add(SPLITMIX_GAMMA);
        let s2 = self.state.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(2));
        let s3 = self.state.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(3));
        let s4 = self.state.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(4));
        self.state = s4;
        [
            splitmix_mix(s1),
            splitmix_mix(s2),
            splitmix_mix(s3),
            splitmix_mix(s4),
        ]
    }
}

/// Deterministic per-origin + per-session anti-fingerprinting shield.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FingerprintShield {
    /// Active protection tier.
    pub level: ShieldLevel,
    /// Ephemeral per-browser-session 64-bit key (rotated on new session / private window).
    pub session_seed: u64,
}

impl FingerprintShield {
    /// Construct a shield with the given [`ShieldLevel`] and ephemeral `session_seed`.
    pub const fn new(level: ShieldLevel, session_seed: u64) -> Self {
        Self {
            level,
            session_seed,
        }
    }

    /// Derive the deterministic 64-bit origin key for a given subsystem `domain_tag`.
    pub fn origin_key(&self, domain_tag: &str, origin: &str) -> u64 {
        let mut rng = SplitMix64::from_origin(self.session_seed, domain_tag.as_bytes(), origin, 0);
        rng.next_u64()
    }

    /// Inject deterministic sub-perceptual `±1` LSB noise into an RGBA8 pixel buffer
    /// (Canvas2D `getImageData` / `toDataURL` or WebGL `readPixels`).
    ///
    /// - Under [`ShieldLevel::Off`], `rgba` is untouched and `0` is returned.
    /// - Fully transparent pixels (`alpha == 0`) are skipped, and alpha channels are never modified.
    /// - Every modified RGB channel changes by at most `1` (`|new - old| <= 1`).
    /// - Same `(session_seed, origin)` produces identical readbacks; different origins or
    ///   sessions produce unlinkable hashes.
    ///
    /// Returns the number of RGB channel samples perturbed.
    pub fn perturb_canvas_rgba(&self, origin: &str, width: u32, height: u32, rgba: &mut [u8]) -> usize {
        if self.level == ShieldLevel::Off || rgba.len() < 4 {
            return 0;
        }

        let dims_salt = ((width as u64) << 32) | (height as u64);
        let mut rng = SplitMix64::from_origin(self.session_seed, b"canvas-rgba", origin, dims_salt);
        let mut modified = 0usize;

        let mut chunks4 = rgba.chunks_exact_mut(16);
        match self.level {
            ShieldLevel::Off => return 0,
            ShieldLevel::Standard => {
                for chunk in chunks4.by_ref() {
                    let (a0, a1, a2, a3) = (chunk[3], chunk[7], chunk[11], chunk[15]);
                    if (a0 | a1 | a2 | a3) == 0 {
                        continue;
                    }
                    if a0 != 0 && a1 != 0 && a2 != 0 && a3 != 0 {
                        let rs = rng.next_u64x4();
                        modified += perturb_pixel_standard(&mut chunk[0..4], rs[0]);
                        modified += perturb_pixel_standard(&mut chunk[4..8], rs[1]);
                        modified += perturb_pixel_standard(&mut chunk[8..12], rs[2]);
                        modified += perturb_pixel_standard(&mut chunk[12..16], rs[3]);
                    } else {
                        for pixel in chunk.chunks_exact_mut(4) {
                            if pixel[3] != 0 {
                                modified += perturb_pixel_standard(pixel, rng.next_u64());
                            }
                        }
                    }
                }
                for pixel in chunks4.into_remainder().chunks_exact_mut(4) {
                    if pixel[3] != 0 {
                        modified += perturb_pixel_standard(pixel, rng.next_u64());
                    }
                }
            }
            ShieldLevel::Strict => {
                for chunk in chunks4.by_ref() {
                    let (a0, a1, a2, a3) = (chunk[3], chunk[7], chunk[11], chunk[15]);
                    if (a0 | a1 | a2 | a3) == 0 {
                        continue;
                    }
                    if a0 != 0 && a1 != 0 && a2 != 0 && a3 != 0 {
                        let rs = rng.next_u64x4();
                        modified += perturb_pixel_strict(&mut chunk[0..4], rs[0]);
                        modified += perturb_pixel_strict(&mut chunk[4..8], rs[1]);
                        modified += perturb_pixel_strict(&mut chunk[8..12], rs[2]);
                        modified += perturb_pixel_strict(&mut chunk[12..16], rs[3]);
                    } else {
                        for pixel in chunk.chunks_exact_mut(4) {
                            if pixel[3] != 0 {
                                modified += perturb_pixel_strict(pixel, rng.next_u64());
                            }
                        }
                    }
                }
                for pixel in chunks4.into_remainder().chunks_exact_mut(4) {
                    if pixel[3] != 0 {
                        modified += perturb_pixel_strict(pixel, rng.next_u64());
                    }
                }
            }
        }
        modified
    }

    /// Inject deterministic sub-perceptual `±1` LSB (`AUDIO_LSB_EPSILON`) noise into an
    /// `AudioBuffer` / `AnalyserNode` float32 sample slice.
    ///
    /// - Under [`ShieldLevel::Off`], `samples` is untouched and `0` is returned.
    /// - Non-finite samples (`NaN` / `±Inf`) are preserved untouched.
    /// - Every modified sample changes by at most [`AUDIO_LSB_EPSILON`] and remains in `[-1.0, 1.0]`
    ///   when originally within `[-1.0, 1.0]`.
    ///
    /// Returns the number of samples perturbed.
    pub fn perturb_audio_buffer(&self, origin: &str, channel: u32, samples: &mut [f32]) -> usize {
        if self.level == ShieldLevel::Off || samples.is_empty() {
            return 0;
        }

        let mut rng = SplitMix64::from_origin(
            self.session_seed,
            b"audio-buffer",
            origin,
            channel as u64,
        );
        let sample_mask: u64 = match self.level {
            ShieldLevel::Off => return 0,
            ShieldLevel::Standard => 0x03,
            ShieldLevel::Strict => 0x01,
        };

        let mut modified = 0usize;
        let mut chunks4 = samples.chunks_exact_mut(4);
        for chunk in chunks4.by_ref() {
            let all_finite = chunk[0].is_finite()
                & chunk[1].is_finite()
                & chunk[2].is_finite()
                & chunk[3].is_finite();
            if all_finite {
                let rs = rng.next_u64x4();
                modified += perturb_audio_sample(&mut chunk[0], rs[0], sample_mask);
                modified += perturb_audio_sample(&mut chunk[1], rs[1], sample_mask);
                modified += perturb_audio_sample(&mut chunk[2], rs[2], sample_mask);
                modified += perturb_audio_sample(&mut chunk[3], rs[3], sample_mask);
            } else {
                for sample in chunk.iter_mut() {
                    if sample.is_finite() {
                        modified += perturb_audio_sample(sample, rng.next_u64(), sample_mask);
                    }
                }
            }
        }
        for sample in chunks4.into_remainder().iter_mut() {
            if sample.is_finite() {
                modified += perturb_audio_sample(sample, rng.next_u64(), sample_mask);
            }
        }
        modified
    }

    /// Bucketize `navigator.hardwareConcurrency` to `4` or `8` under `Standard`/`Strict`.
    pub const fn bucket_hardware_concurrency(&self, actual_cores: u32) -> u32 {
        match self.level {
            ShieldLevel::Off => {
                if actual_cores == 0 {
                    1
                } else {
                    actual_cores
                }
            }
            ShieldLevel::Standard => {
                if actual_cores <= 4 {
                    4
                } else {
                    8
                }
            }
            ShieldLevel::Strict => 4,
        }
    }

    /// Bucketize `navigator.deviceMemory` (GiB) to `4` or `8` under `Standard`/`Strict`.
    pub const fn bucket_device_memory_gib(&self, actual_gib: u32) -> u32 {
        match self.level {
            ShieldLevel::Off => {
                if actual_gib == 0 {
                    1
                } else {
                    actual_gib
                }
            }
            ShieldLevel::Standard => {
                if actual_gib <= 4 {
                    4
                } else {
                    8
                }
            }
            ShieldLevel::Strict => 4,
        }
    }

    /// Cap local font enumeration to the standard system font set under `Standard`/`Strict`.
    pub fn filter_local_fonts<'a>(&self, installed_fonts: &[&'a str]) -> Vec<&'a str> {
        let strict = match self.level {
            ShieldLevel::Off => return installed_fonts.to_vec(),
            ShieldLevel::Standard => false,
            ShieldLevel::Strict => true,
        };

        let mut out = Vec::with_capacity(installed_fonts.len().min(STANDARD_SYSTEM_FONTS.len()));
        for &font in installed_fonts {
            if is_allowed_system_font(font.trim(), strict) {
                out.push(font);
            }
        }
        out
    }
}

/// O(1) length + first-byte dispatch against [`STANDARD_SYSTEM_FONTS`] / [`STRICT_SYSTEM_FONTS`].
#[inline]
fn is_allowed_system_font(candidate: &str, strict: bool) -> bool {
    let bytes = candidate.as_bytes();
    let first = match bytes.first() {
        Some(&b) => b | 0x20,
        None => return false,
    };
    match (bytes.len(), first) {
        (5, b'a') => candidate.eq_ignore_ascii_case("Arial"),
        (5, b's') => candidate.eq_ignore_ascii_case("serif"),
        (5, b'g') => !strict && candidate.eq_ignore_ascii_case("Geist"),
        (7, b'g') => candidate.eq_ignore_ascii_case("Georgia"),
        (7, b'v') => candidate.eq_ignore_ascii_case("Verdana"),
        (9, b'm') => candidate.eq_ignore_ascii_case("monospace"),
        (9, b'h') => !strict && candidate.eq_ignore_ascii_case("Helvetica"),
        (10, b's') => candidate.eq_ignore_ascii_case("sans-serif"),
        (10, b'g') => !strict && candidate.eq_ignore_ascii_case("Geist Mono"),
        (11, b'c') => candidate.eq_ignore_ascii_case("Courier New"),
        (12, b't') => !strict && candidate.eq_ignore_ascii_case("Trebuchet MS"),
        (15, b't') => candidate.eq_ignore_ascii_case("Times New Roman"),
        (15, b'l') if !strict => {
            if (bytes[11] | 0x20) == b'm' {
                candidate.eq_ignore_ascii_case("Liberation Mono")
            } else {
                candidate.eq_ignore_ascii_case("Liberation Sans")
            }
        }
        (16, b'l') => !strict && candidate.eq_ignore_ascii_case("Liberation Serif"),
        _ => false,
    }
}

/// Branchless conditional ±1 LSB perturbation for an opaque pixel under [`ShieldLevel::Standard`].
#[inline(always)]
fn perturb_pixel_standard(pixel: &mut [u8], r: u64) -> usize {
    let enable = ((r & 0x03) == 0) as u8;
    let mask = enable.wrapping_neg();
    let ch = ((r >> 8) as usize) % 3;
    let sign_pos = ((r >> 16) & 1) == 0;
    let v = pixel[ch];
    let delta: u8 = if sign_pos {
        if v == 255 { 0xFF } else { 1 }
    } else if v == 0 {
        1
    } else {
        0xFF
    };
    pixel[ch] = v.wrapping_add(delta & mask);
    enable as usize
}

/// Branchless conditional ±1 LSB perturbation for two channels under [`ShieldLevel::Strict`].
#[inline(always)]
fn perturb_pixel_strict(pixel: &mut [u8], r: u64) -> usize {
    let enable = ((r & 0x01) == 0) as u8;
    let mask = enable.wrapping_neg();
    let ch = ((r >> 8) as usize) % 3;
    let ch2 = if ch == 2 { 0 } else { ch + 1 };
    let sign_pos = ((r >> 16) & 1) == 0;
    let sign_pos2 = ((r >> 17) & 1) == 0;

    let v1 = pixel[ch];
    let d1: u8 = if sign_pos {
        if v1 == 255 { 0xFF } else { 1 }
    } else if v1 == 0 {
        1
    } else {
        0xFF
    };
    pixel[ch] = v1.wrapping_add(d1 & mask);

    let v2 = pixel[ch2];
    let d2: u8 = if sign_pos2 {
        if v2 == 255 { 0xFF } else { 1 }
    } else if v2 == 0 {
        1
    } else {
        0xFF
    };
    pixel[ch2] = v2.wrapping_add(d2 & mask);
    (enable as usize) << 1
}

/// Branchless conditional `±AUDIO_LSB_EPSILON` perturbation for a finite audio sample.
#[inline(always)]
fn perturb_audio_sample(sample: &mut f32, r: u64, sample_mask: u64) -> usize {
    let enable = (r & sample_mask) == 0;
    let x = *sample;
    let sign_bit = (((r >> 8) & 1) as u32) << 31;
    let delta = f32::from_bits(AUDIO_LSB_EPSILON.to_bits() | sign_bit);
    let next = x + delta;
    let clamped = if x >= -1.0 && x <= 1.0 {
        next.clamp(-1.0, 1.0)
    } else {
        next
    };
    *sample = if enable { clamped } else { x };
    enable as usize
}

// ===========================================================================
// 4. Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn grease_sec_ch_ua_formatting_and_rotation() {
        let mut hints = UserAgentHints::default();
        // Default delegates to IdentityProfile::LinuxCompat (CHROME_MAJOR = 159).
        assert_eq!(hints.grease_brand(), BrandVersion::new("Not/A)Brand", "8"));

        let sec_ch_ua = hints.format_hint_value(ClientHint::SecChUa);
        assert_eq!(
            sec_ch_ua,
            "\"Chromium\";v=\"159\", \"Google Chrome\";v=\"159\", \"Not/A)Brand\";v=\"8\""
        );
        assert_eq!(hints.format_hint_value(ClientHint::SecChUaMobile), "?0");
        assert_eq!(
            hints.format_hint_value(ClientHint::SecChUaPlatform),
            "\"Linux\""
        );
        assert_eq!(
            hints.format_hint_value(ClientHint::SecChUaPlatformVersion),
            "\"\""
        );

        // Rotating grease_seed changes both GREASE brand/version and permutation order.
        hints.grease_seed = 160;
        assert_eq!(hints.grease_brand(), BrandVersion::new("Not)A;Brand", "99"));
        let rotated = hints.format_hint_value(ClientHint::SecChUa);
        assert_eq!(
            rotated,
            "\"Google Chrome\";v=\"159\", \"Not)A;Brand\";v=\"99\", \"Chromium\";v=\"159\""
        );
    }

    #[test]
    fn high_entropy_hints_require_https_and_accept_ch_opt_in() {
        let hints = UserAgentHints::default();
        let mut store = AcceptChStore::default();

        let https_origin = Origin::parse("https://app.example.com").unwrap();
        let http_origin = Origin::parse("http://insecure.example.com").unwrap();

        // Non-HTTPS origins are rejected from Accept-CH opt-in.
        assert!(!store.record_accept_ch(
            &http_origin,
            "Sec-CH-UA-Arch, Sec-CH-UA-Bitness, Sec-CH-UA-Full-Version-List"
        ));
        assert!(store.is_empty());

        // Without Accept-CH opt-in, only the 3 low-entropy hints are sent over HTTPS.
        let initial = hints.build_request_headers(&https_origin, &https_origin, &store, None);
        assert_eq!(initial.len(), 3);
        assert!(find_header(&initial, "Sec-CH-UA").is_some());
        assert!(find_header(&initial, "Sec-CH-UA-Mobile").is_some());
        assert!(find_header(&initial, "Sec-CH-UA-Platform").is_some());
        assert!(find_header(&initial, "Sec-CH-UA-Arch").is_none());

        // After HTTPS Accept-CH opt-in, requested high-entropy hints are included.
        assert!(store.record_accept_ch(
            &https_origin,
            "Sec-CH-UA-Arch, Sec-CH-UA-Bitness, Sec-CH-UA-Full-Version-List, Sec-CH-UA-Model, Sec-CH-UA-WoW64, Sec-CH-UA-Form-Factors"
        ));
        let opted = hints.build_request_headers(&https_origin, &https_origin, &store, None);
        assert_eq!(find_header(&opted, "Sec-CH-UA-Arch"), Some("\"x86\""));
        assert_eq!(find_header(&opted, "Sec-CH-UA-Bitness"), Some("\"64\""));
        assert_eq!(find_header(&opted, "Sec-CH-UA-Model"), Some("\"\""));
        assert_eq!(find_header(&opted, "Sec-CH-UA-WoW64"), Some("?0"));
        assert_eq!(
            find_header(&opted, "Sec-CH-UA-Form-Factors"),
            Some("\"Desktop\"")
        );
        assert!(find_header(&opted, "Sec-CH-UA-Full-Version-List")
            .unwrap()
            .contains(&format!("\"Google Chrome\";v=\"{}\"", crate::identity::CHROME_FULL)));

        // Plain remote HTTP requests never receive Client Hints.
        let insecure = hints.build_request_headers(&http_origin, &http_origin, &store, None);
        assert!(insecure.is_empty());

        // Potentially trustworthy loopback HTTP receives low-entropy hints only.
        let loopback = Origin::parse("http://localhost:3000").unwrap();
        let loopback_headers = hints.build_request_headers(&loopback, &loopback, &store, None);
        assert_eq!(loopback_headers.len(), 3);
        assert!(find_header(&loopback_headers, "Sec-CH-UA-Arch").is_none());
    }

    #[test]
    fn third_party_subresources_never_receive_high_entropy_without_delegation() {
        let hints = UserAgentHints::default();
        let mut store = AcceptChStore::default();

        let doc = Origin::parse("https://publisher.example.com").unwrap();
        let cdn = Origin::parse("https://cdn.thirdparty.net").unwrap();
        let tracker = Origin::parse("https://tracker.thirdparty.net").unwrap();

        // Both doc and third-party recorded Accept-CH.
        assert!(store.record_accept_ch(&doc, "Sec-CH-UA-Arch, Sec-CH-UA-Bitness"));
        assert!(store.record_accept_ch(&cdn, "Sec-CH-UA-Arch, Sec-CH-UA-Bitness"));
        assert!(store.record_accept_ch(&tracker, "Sec-CH-UA-Arch, Sec-CH-UA-Bitness"));

        // Without Permissions-Policy delegation, third-party gets ONLY low-entropy hints.
        let blocked = hints.build_request_headers(&doc, &cdn, &store, None);
        assert_eq!(blocked.len(), 3);
        assert!(find_header(&blocked, "Sec-CH-UA-Arch").is_none());

        // With Permissions-Policy delegating only ch-ua-arch to cdn, cdn gets ONLY ch-ua-arch,
        // and tracker still gets nothing high-entropy.
        let policy = PermissionsPolicy::parse(
            "ch-ua-arch=(self \"https://cdn.thirdparty.net\"), ch-ua-bitness=(self)",
        );
        let cdn_headers = hints.build_request_headers(&doc, &cdn, &store, Some(&policy));
        assert_eq!(find_header(&cdn_headers, "Sec-CH-UA-Arch"), Some("\"x86\""));
        assert!(find_header(&cdn_headers, "Sec-CH-UA-Bitness").is_none());

        let tracker_headers = hints.build_request_headers(&doc, &tracker, &store, Some(&policy));
        assert_eq!(tracker_headers.len(), 3);
        assert!(find_header(&tracker_headers, "Sec-CH-UA-Arch").is_none());
    }

    #[test]
    fn strict_shield_suppresses_high_entropy_client_hints() {
        let hints = UserAgentHints::default();
        let mut store = AcceptChStore::default();
        let origin = Origin::parse("https://app.example.com").unwrap();
        assert!(store.record_accept_ch(&origin, "Sec-CH-UA-Arch, Sec-CH-UA-Bitness"));

        let strict_headers = hints.build_request_headers_with_shield(
            &origin,
            &origin,
            &store,
            None,
            ShieldLevel::Strict,
        );
        assert_eq!(strict_headers.len(), 3);
        assert!(find_header(&strict_headers, "Sec-CH-UA-Arch").is_none());
    }

    #[test]
    fn permissions_policy_parses_empty_self_wildcard_and_explicit_origins() {
        let header = "camera=(), microphone=(self), geolocation=(self \"https://maps.example.com\"), fullscreen=*, payment=(\"https://pay.example.com\"), usb=(), midi=(self), xr-spatial-tracking=(), clipboard-write=(self)";
        let policy = PermissionsPolicy::parse(header);

        let doc = Origin::parse("https://site.example.com").unwrap();
        let maps = Origin::parse("https://maps.example.com").unwrap();
        let pay = Origin::parse("https://pay.example.com").unwrap();
        let other = Origin::parse("https://other.example.net").unwrap();

        // camera=() blocks everyone including self.
        assert!(!policy.is_allowed(PolicyFeature::Camera, &doc, &doc));
        assert!(!policy.is_allowed(PolicyFeature::Camera, &doc, &maps));

        // microphone=(self) allows doc only.
        assert!(policy.is_allowed(PolicyFeature::Microphone, &doc, &doc));
        assert!(!policy.is_allowed(PolicyFeature::Microphone, &doc, &maps));

        // geolocation=(self "https://maps.example.com") allows doc and maps, blocks other.
        assert!(policy.is_allowed(PolicyFeature::Geolocation, &doc, &doc));
        assert!(policy.is_allowed(PolicyFeature::Geolocation, &doc, &maps));
        assert!(!policy.is_allowed(PolicyFeature::Geolocation, &doc, &other));

        // fullscreen=* allows everyone.
        assert!(policy.is_allowed(PolicyFeature::Fullscreen, &doc, &doc));
        assert!(policy.is_allowed(PolicyFeature::Fullscreen, &doc, &other));

        // payment=("https://pay.example.com") excludes self, allows pay.
        assert!(!policy.is_allowed(PolicyFeature::Payment, &doc, &doc));
        assert!(policy.is_allowed(PolicyFeature::Payment, &doc, &pay));

        // usb=(), xr-spatial-tracking=(), midi=(self), clipboard-write=(self)
        assert!(!policy.is_allowed(PolicyFeature::Usb, &doc, &doc));
        assert!(!policy.is_allowed(PolicyFeature::WebXr, &doc, &doc));
        assert!(policy.is_allowed(PolicyFeature::Midi, &doc, &doc));
        assert!(policy.is_allowed(PolicyFeature::ClipboardWrite, &doc, &doc));
    }

    #[test]
    fn permissions_policy_iframe_ancestor_chain_delegation_and_revocation() {
        let top_origin = Origin::parse("https://news.example.com").unwrap();
        let maps_origin = Origin::parse("https://maps.example.com").unwrap();
        let widget_origin = Origin::parse("https://widget.maps.example.com").unwrap();
        let evil_origin = Origin::parse("https://evil.example.net").unwrap();

        let top_policy =
            PermissionsPolicy::parse("geolocation=(self \"https://maps.example.com\"), camera=()");
        let maps_policy =
            PermissionsPolicy::parse("geolocation=(self \"https://widget.maps.example.com\")");
        let maps_restrictive = PermissionsPolicy::parse("geolocation=()");
        let widget_policy = PermissionsPolicy::parse("geolocation=(self)");

        // 2-level chain: news -> maps (allowed by both HTTP policy and iframe allow attr).
        let allowed_chain = vec![
            FramePolicyContext::new(top_origin.clone(), top_policy.clone()),
            FramePolicyContext::new(maps_origin.clone(), maps_policy.clone()).with_container_allow(
                PermissionsPolicy::parse("geolocation=(\"https://maps.example.com\")"),
            ),
        ];
        assert!(PermissionsPolicy::evaluate_ancestor_chain(
            PolicyFeature::Geolocation,
            &allowed_chain
        ));
        // Camera is disabled at top-level, so child cannot regain it.
        assert!(!PermissionsPolicy::evaluate_ancestor_chain(
            PolicyFeature::Camera,
            &allowed_chain
        ));

        // 2-level chain: news -> evil (blocked by top-level policy).
        let evil_chain = vec![
            FramePolicyContext::new(top_origin.clone(), top_policy.clone()),
            FramePolicyContext::new(evil_origin, PermissionsPolicy::parse("geolocation=*")),
        ];
        assert!(!PermissionsPolicy::evaluate_ancestor_chain(
            PolicyFeature::Geolocation,
            &evil_chain
        ));

        // 3-level chain: news -> maps -> widget (all hops allow geolocation).
        let three_hop = vec![
            FramePolicyContext::new(top_origin.clone(), top_policy.clone()),
            FramePolicyContext::new(maps_origin.clone(), maps_policy),
            FramePolicyContext::new(widget_origin.clone(), widget_policy.clone()),
        ];
        assert!(PermissionsPolicy::evaluate_ancestor_chain(
            PolicyFeature::Geolocation,
            &three_hop
        ));

        // 3-level chain where middle iframe revokes geolocation=() -> leaf denied.
        let revoked_mid = vec![
            FramePolicyContext::new(top_origin, top_policy),
            FramePolicyContext::new(maps_origin, maps_restrictive),
            FramePolicyContext::new(widget_origin, widget_policy),
        ];
        assert!(!PermissionsPolicy::evaluate_ancestor_chain(
            PolicyFeature::Geolocation,
            &revoked_mid
        ));
    }

    #[test]
    fn canvas_noise_is_sub_perceptual_consistent_within_origin_and_unlinkable_across_origins() {
        let shield = FingerprintShield::new(ShieldLevel::Standard, 0xCAFE_BABE_1234_5678);
        let base: Vec<u8> = (0..64)
            .flat_map(|i| {
                let v = (i * 3) as u8;
                [v, v.wrapping_add(40), v.wrapping_add(80), 255]
            })
            .collect();

        let mut origin_a_1 = base.clone();
        let mut origin_a_2 = base.clone();
        let mut origin_b = base.clone();

        let count_a1 = shield.perturb_canvas_rgba("https://alpha.example", 8, 8, &mut origin_a_1);
        let count_a2 = shield.perturb_canvas_rgba("https://alpha.example", 8, 8, &mut origin_a_2);
        let count_b = shield.perturb_canvas_rgba("https://beta.example", 8, 8, &mut origin_b);

        assert!(count_a1 > 0);
        assert_eq!(count_a1, count_a2);
        assert!(count_b > 0);

        // Same origin within same session -> byte-for-byte identical.
        assert_eq!(origin_a_1, origin_a_2);
        // Different origins -> distinct hashes.
        assert_ne!(fnv1a_64(&origin_a_1), fnv1a_64(&origin_b));
        assert_ne!(fnv1a_64(&origin_a_1), fnv1a_64(&base));

        // Every channel differs by at most ±1 and alpha is untouched.
        for (orig, pert) in base.chunks_exact(4).zip(origin_a_1.chunks_exact(4)) {
            for ch in 0..3 {
                assert!(orig[ch].abs_diff(pert[ch]) <= 1);
            }
            assert_eq!(orig[3], pert[3]);
        }

        // Different session seed -> unlinkable even for the exact same origin.
        let next_session = FingerprintShield::new(ShieldLevel::Standard, 0xDEAD_BEEF_9999_0001);
        let mut origin_a_new_session = base.clone();
        next_session.perturb_canvas_rgba("https://alpha.example", 8, 8, &mut origin_a_new_session);
        assert_ne!(fnv1a_64(&origin_a_1), fnv1a_64(&origin_a_new_session));
    }

    #[test]
    fn canvas_noise_off_and_transparent_pixels_preserved() {
        let off = FingerprintShield::new(ShieldLevel::Off, 0x1234);
        let mut buf = vec![10, 20, 30, 255, 40, 50, 60, 255];
        let orig = buf.clone();
        assert_eq!(off.perturb_canvas_rgba("https://a.example", 2, 1, &mut buf), 0);
        assert_eq!(buf, orig);

        // Fully transparent pixels are never modified even under Strict.
        let strict = FingerprintShield::new(ShieldLevel::Strict, 0x1234);
        let mut transparent = vec![0, 0, 0, 0, 128, 128, 128, 0];
        let transparent_orig = transparent.clone();
        assert_eq!(
            strict.perturb_canvas_rgba("https://a.example", 2, 1, &mut transparent),
            0
        );
        assert_eq!(transparent, transparent_orig);
    }

    #[test]
    fn audio_buffer_noise_is_deterministic_per_origin_and_unlinkable_across_sessions() {
        let shield_s1 = FingerprintShield::new(ShieldLevel::Standard, 0x1111_2222_3333_4444);
        let shield_s2 = FingerprintShield::new(ShieldLevel::Standard, 0x5555_6666_7777_8888);

        let base: Vec<f32> = (0..128).map(|i| (i as f32 / 128.0) - 0.5).collect();
        let mut a1 = base.clone();
        let mut a2 = base.clone();
        let mut b1 = base.clone();
        let mut a_s2 = base.clone();

        assert!(shield_s1.perturb_audio_buffer("https://audio-a.example", 0, &mut a1) > 0);
        assert!(shield_s1.perturb_audio_buffer("https://audio-a.example", 0, &mut a2) > 0);
        assert!(shield_s1.perturb_audio_buffer("https://audio-b.example", 0, &mut b1) > 0);
        assert!(shield_s2.perturb_audio_buffer("https://audio-a.example", 0, &mut a_s2) > 0);

        let hash_f32 = |slice: &[f32]| -> u64 {
            let mut bytes = Vec::with_capacity(slice.len() * 4);
            for s in slice {
                bytes.extend_from_slice(&s.to_bits().to_le_bytes());
            }
            fnv1a_64(&bytes)
        };

        assert_eq!(hash_f32(&a1), hash_f32(&a2));
        assert_ne!(hash_f32(&a1), hash_f32(&b1));
        assert_ne!(hash_f32(&a1), hash_f32(&a_s2));

        // Perturbation magnitude is bounded by AUDIO_LSB_EPSILON.
        for (&orig, &pert) in base.iter().zip(a1.iter()) {
            assert!((orig - pert).abs() <= AUDIO_LSB_EPSILON * 1.01);
        }
    }

    #[test]
    fn hardware_concurrency_and_device_memory_bucketization() {
        let off = FingerprintShield::new(ShieldLevel::Off, 1);
        let std = FingerprintShield::new(ShieldLevel::Standard, 1);
        let strict = FingerprintShield::new(ShieldLevel::Strict, 1);

        // Off preserves actual values (clamped >= 1).
        assert_eq!(off.bucket_hardware_concurrency(16), 16);
        assert_eq!(off.bucket_device_memory_gib(32), 32);

        // Standard buckets to 4 or 8.
        assert_eq!(std.bucket_hardware_concurrency(2), 4);
        assert_eq!(std.bucket_hardware_concurrency(4), 4);
        assert_eq!(std.bucket_hardware_concurrency(12), 8);
        assert_eq!(std.bucket_hardware_concurrency(64), 8);

        assert_eq!(std.bucket_device_memory_gib(2), 4);
        assert_eq!(std.bucket_device_memory_gib(4), 4);
        assert_eq!(std.bucket_device_memory_gib(16), 8);
        assert_eq!(std.bucket_device_memory_gib(128), 8);

        // Strict collapses both to 4.
        assert_eq!(strict.bucket_hardware_concurrency(32), 4);
        assert_eq!(strict.bucket_device_memory_gib(64), 4);
    }

    #[test]
    fn local_font_enumeration_capped_under_standard_and_strict() {
        let installed = [
            "Arial",
            "Geist",
            "MyCustomCorporateFont",
            "Times New Roman",
            "RareDesignerScript",
            "Liberation Sans",
            "Verdana",
        ];

        let off = FingerprintShield::new(ShieldLevel::Off, 7);
        let std = FingerprintShield::new(ShieldLevel::Standard, 7);
        let strict = FingerprintShield::new(ShieldLevel::Strict, 7);

        assert_eq!(off.filter_local_fonts(&installed), installed.to_vec());
        assert_eq!(
            std.filter_local_fonts(&installed),
            vec!["Arial", "Geist", "Times New Roman", "Liberation Sans", "Verdana"]
        );
        assert_eq!(
            strict.filter_local_fonts(&installed),
            vec!["Arial", "Times New Roman", "Verdana"]
        );
    }

    #[test]
    fn accept_ch_empty_header_clears_origin_and_origin_normalizes_default_ports() {
        let o1 = Origin::parse("HTTPS://Example.COM:443/path?x=1").unwrap();
        let o2 = Origin::parse("https://example.com").unwrap();
        assert_eq!(o1, o2);
        assert_eq!(o1.serialize(), "https://example.com");

        let mut store = AcceptChStore::new(2);
        assert!(store.record_accept_ch(&o1, "sec-ch-ua-arch"));
        assert!(store.is_opted_in(&o2, ClientHint::SecChUaArch));

        // Empty Accept-CH clears stored opt-in per RFC 8942.
        assert!(store.record_accept_ch(&o2, ""));
        assert!(!store.is_opted_in(&o1, ClientHint::SecChUaArch));
        assert!(store.is_empty());
    }
}
