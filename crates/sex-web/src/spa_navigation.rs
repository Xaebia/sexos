// SPDX-License-Identifier: GPL-3.0-only
//! HTML Session History, SPA Router, W3C Navigation API, URLPattern & Back-Forward Cache (BFCache)
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) for Kaleidoscope.
//!
//! Provides:
//! - **URL & Origin Parser** ([`ParsedUrl`], [`Origin`]): strict same-origin enforcement
//!   (`scheme`, ASCII-lowercased `host`, normalized default `port`), relative URL resolution
//!   with RFC 3986 dot-segment normalization, and same-document fragment-change detection.
//! - **ReDoS-Proof URLPattern & Indexed SPA Router** ([`UrlPattern`], [`UrlPatternRouter`]):
//!   pre-compiled linear-time O(N+M) wildcard/param route matching and first-segment/static
//!   indexed dispatch with zero-allocation match fast paths.
//! - **HTML Session History Stack** ([`SessionHistory`], [`HistoryEntry`],
//!   [`ScrollRestoration`], [`PopStateEvent`], [`HashChangeEvent`]): `push_state`/`replace_state`
//!   with strict same-origin checks (`NavError::SecurityError` on cross-origin), forward-stack
//!   truncation, `back()`/`forward()`/`go(delta)`, `can_go_back()`/`can_go_forward()`, O(1)/O(log N)
//!   entry lookup by key, per-entry scroll coordinates, and `popstate`/`hashchange` events.
//! - **W3C Navigation API** ([`NavigationController`], [`NavigateEvent`], [`NavigationType`]):
//!   cancelable `NavigateEvent` with `intercept()` (same-origin SPA soft navigation without full
//!   document reload) and `prevent_default()`, tracking `current_entry` key/id/index and scroll.
//! - **Back-Forward Cache** ([`BfCache`], [`BfCacheEligibility`], [`BfCacheSignals`]):
//!   eligibility evaluation (blocks `Cache-Control: no-store`, active `WebSocket`/`WebRTC`, or
//!   `unload` listeners), bounded O(1)-LRU snapshots (`MAX_BFCACHE_ENTRIES`), restore without
//!   reloading, and wraparound-free LRU eviction on capacity or memory pressure.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Default maximum number of page snapshots retained in the Back-Forward Cache.
pub const MAX_BFCACHE_ENTRIES: usize = 6;

/// Default maximum memory budget (in bytes) for BFCache snapshots (64 MiB).
pub const DEFAULT_BFCACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

// ===========================================================================
// Zero-Alloc Formatting & ASCII Helpers
// ===========================================================================

#[inline]
fn push_u16(out: &mut String, mut val: u16) {
    let mut buf = [0u8; 5];
    let mut i = 5;
    loop {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn ascii_lowercase_string(s: &str) -> String {
    if !s.bytes().any(|b| b.is_ascii_uppercase()) {
        return String::from(s);
    }
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        out.push(b.to_ascii_lowercase() as char);
    }
    out
}

#[inline]
fn has_control_byte(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

#[inline]
fn has_disallowed_authority_byte(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'\\')
}

#[inline]
fn split_query_fragment(s: &str) -> (&str, Option<&str>, Option<&str>) {
    let bytes = s.as_bytes();
    let mut q_pos: Option<usize> = None;
    let mut f_pos: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'?' && q_pos.is_none() {
            q_pos = Some(i);
        } else if b == b'#' {
            f_pos = Some(i);
            break;
        }
    }
    match (q_pos, f_pos) {
        (Some(q), Some(f)) => (&s[..q], Some(&s[q + 1..f]), Some(&s[f + 1..])),
        (Some(q), None) => (&s[..q], Some(&s[q + 1..]), None),
        (None, Some(f)) => (&s[..f], None, Some(&s[f + 1..])),
        (None, None) => (s, None, None),
    }
}

// ===========================================================================
// Errors
// ===========================================================================

/// Errors returned by Session History, W3C Navigation API, and URL operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NavError {
    /// Cross-origin `pushState`, `replaceState`, or `NavigateEvent::intercept()`.
    SecurityError {
        current_origin: String,
        target_origin: String,
    },
    /// Malformed or unparseable URL input.
    SyntaxError(String),
    /// Operation is invalid in the current navigation or event state.
    InvalidStateError(String),
    /// Navigation was aborted before committing.
    Aborted,
    /// Target history entry key was not found in the session history stack.
    EntryNotFound(u64),
}

impl fmt::Display for NavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NavError::SecurityError { current_origin, target_origin } => write!(
                f,
                "SecurityError: cross-origin navigation/pushState from '{}' to '{}'",
                current_origin, target_origin
            ),
            NavError::SyntaxError(msg) => write!(f, "SyntaxError: {}", msg),
            NavError::InvalidStateError(msg) => write!(f, "InvalidStateError: {}", msg),
            NavError::Aborted => write!(f, "AbortError: navigation aborted"),
            NavError::EntryNotFound(key) => write!(f, "InvalidStateError: entry key {} not found", key),
        }
    }
}

// ===========================================================================
// URL & Origin Parsing (no_std, zero external deps)
// ===========================================================================

/// WHATWG HTML Origin representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Origin {
    /// Standard tuple origin `(scheme, lowercase_host, effective_port)`.
    Tuple {
        scheme: String,
        host: String,
        port: Option<u16>,
    },
    /// Opaque origin (e.g. `about:blank`, `data:`, `file:`).
    Opaque,
}

impl Origin {
    /// Returns `true` iff both origins are identical tuple origins.
    #[inline]
    pub fn is_same_origin(&self, other: &Origin) -> bool {
        match (self, other) {
            (
                Origin::Tuple { scheme: s1, host: h1, port: p1 },
                Origin::Tuple { scheme: s2, host: h2, port: p2 },
            ) => p1 == p2 && s1 == s2 && h1 == h2,
            _ => false,
        }
    }

    /// Returns `true` if this origin uses `http` or `https`.
    #[inline]
    pub fn is_http_or_https(&self) -> bool {
        matches!(self, Origin::Tuple { scheme, .. } if scheme == "http" || scheme == "https")
    }

    /// Serializes the origin per WHATWG HTML (`"null"` for opaque origins).
    pub fn serialize(&self) -> String {
        match self {
            Origin::Opaque => String::from("null"),
            Origin::Tuple { scheme, host, port } => {
                let include_port = match (*port, default_port_for_scheme(scheme)) {
                    (Some(p), Some(dp)) if p == dp => None,
                    (Some(p), _) => Some(p),
                    (None, _) => None,
                };
                let cap = scheme.len() + 3 + host.len() + if include_port.is_some() { 6 } else { 0 };
                let mut out = String::with_capacity(cap);
                out.push_str(scheme);
                out.push_str("://");
                out.push_str(host);
                if let Some(p) = include_port {
                    out.push(':');
                    push_u16(&mut out, p);
                }
                out
            }
        }
    }
}

/// Returns the default port for well-known web schemes.
#[inline]
pub fn default_port_for_scheme(scheme: &str) -> Option<u16> {
    match scheme {
        "http" | "ws" => Some(80),
        "https" | "wss" => Some(443),
        "ftp" => Some(21),
        _ => None,
    }
}

/// Parsed URL with normalized origin and path/query/fragment components.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedUrl {
    pub scheme: String,
    pub host: String,
    pub explicit_port: Option<u16>,
    pub origin: Origin,
    pub path: String,
    pub query: Option<String>,
    pub fragment: Option<String>,
}

impl ParsedUrl {
    /// Parses an absolute URL (must include a scheme such as `https://...` or `about:blank`).
    pub fn parse_absolute(input: &str) -> Result<Self, NavError> {
        if has_control_byte(input) {
            return Err(NavError::SyntaxError(String::from("control character in URL")));
        }
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(NavError::SyntaxError(String::from("empty URL")));
        }
        let colon_pos = trimmed
            .find(':')
            .ok_or_else(|| NavError::SyntaxError(format!("missing scheme in URL '{}'", trimmed)))?;
        let raw_scheme = &trimmed[..colon_pos];
        if !is_valid_scheme(raw_scheme) {
            return Err(NavError::SyntaxError(format!("invalid scheme '{}'", raw_scheme)));
        }
        let scheme = ascii_lowercase_string(raw_scheme);
        let after_colon = &trimmed[colon_pos + 1..];
        Self::parse_after_scheme(scheme, after_colon, trimmed)
    }

    fn parse_after_scheme(scheme: String, after_colon: &str, raw_for_err: &str) -> Result<Self, NavError> {
        let (before_query, query_opt, frag_opt) = split_query_fragment(after_colon);
        let query = query_opt.map(String::from);
        let fragment = frag_opt.map(String::from);

        if let Some(rest) = before_query.strip_prefix("//") {
            let (authority, raw_path) = match rest.find('/') {
                Some(i) => (&rest[..i], &rest[i..]),
                None => (rest, "/"),
            };
            if authority.is_empty() && scheme != "file" {
                return Err(NavError::SyntaxError(format!("missing host in URL '{}'", raw_for_err)));
            }
            let (host, explicit_port) = parse_authority(authority, scheme == "file")?;
            let effective_port = explicit_port.or_else(|| default_port_for_scheme(&scheme));
            let origin = if scheme == "file" {
                Origin::Opaque
            } else {
                Origin::Tuple { scheme: scheme.clone(), host: host.clone(), port: effective_port }
            };
            Ok(ParsedUrl {
                scheme,
                host,
                explicit_port,
                origin,
                path: normalize_path(raw_path),
                query,
                fragment,
            })
        } else {
            Ok(ParsedUrl {
                scheme,
                host: String::new(),
                explicit_port: None,
                origin: Origin::Opaque,
                path: String::from(before_query),
                query,
                fragment,
            })
        }
    }

    /// Resolves a relative or absolute URL reference against `self` as the base URL.
    pub fn resolve(&self, reference: &str) -> Result<Self, NavError> {
        if has_control_byte(reference) {
            return Err(NavError::SyntaxError(String::from("control character in URL reference")));
        }
        let trimmed = reference.trim();
        if trimmed.is_empty() {
            return Ok(self.clone());
        }
        if has_scheme_prefix(trimmed) {
            return Self::parse_absolute(trimmed);
        }
        if trimmed.starts_with("//") {
            return Self::parse_after_scheme(self.scheme.clone(), trimmed, trimmed);
        }
        if let Some(frag) = trimmed.strip_prefix('#') {
            return Ok(ParsedUrl {
                scheme: self.scheme.clone(),
                host: self.host.clone(),
                explicit_port: self.explicit_port,
                origin: self.origin.clone(),
                path: self.path.clone(),
                query: self.query.clone(),
                fragment: Some(String::from(frag)),
            });
        }

        let (rel_path, query_opt, frag_opt) = split_query_fragment(trimmed);
        let query = query_opt.map(String::from);
        let fragment = frag_opt.map(String::from);

        let path = if rel_path.is_empty() {
            self.path.clone()
        } else if rel_path.starts_with('/') {
            normalize_path(rel_path)
        } else {
            let base_dir = match self.path.rfind('/') {
                Some(i) => &self.path[..=i],
                None => "/",
            };
            normalize_joined_path(base_dir, rel_path)
        };

        Ok(ParsedUrl {
            scheme: self.scheme.clone(),
            host: self.host.clone(),
            explicit_port: self.explicit_port,
            origin: self.origin.clone(),
            path,
            query,
            fragment,
        })
    }

    /// Returns the canonical serialized URL string.
    pub fn serialize(&self) -> String {
        let has_authority = matches!(self.origin, Origin::Tuple { .. }) || self.scheme == "file";
        let emit_port = if has_authority {
            self.explicit_port
                .filter(|&p| default_port_for_scheme(&self.scheme) != Some(p))
        } else {
            None
        };
        let cap = self.scheme.len()
            + if has_authority { 3 + self.host.len() } else { 1 }
            + if emit_port.is_some() { 6 } else { 0 }
            + self.path.len()
            + self.query.as_ref().map_or(0, |q| 1 + q.len())
            + self.fragment.as_ref().map_or(0, |f| 1 + f.len());
        let mut out = String::with_capacity(cap);
        out.push_str(&self.scheme);
        if has_authority {
            out.push_str("://");
            out.push_str(&self.host);
            if let Some(p) = emit_port {
                out.push(':');
                push_u16(&mut out, p);
            }
        } else {
            out.push(':');
        }
        out.push_str(&self.path);
        if let Some(ref q) = self.query {
            out.push('?');
            out.push_str(q);
        }
        if let Some(ref f) = self.fragment {
            out.push('#');
            out.push_str(f);
        }
        out
    }

    /// Returns the hash string formatted like `location.hash` (`"#foo"` or `""`).
    pub fn hash_string(&self) -> String {
        match &self.fragment {
            Some(f) if !f.is_empty() => {
                let mut out = String::with_capacity(1 + f.len());
                out.push('#');
                out.push_str(f);
                out
            }
            _ => String::new(),
        }
    }

    /// Returns `true` if `self` and `other` differ only in their fragment (`#...`).
    #[inline]
    pub fn is_hash_only_change(&self, other: &ParsedUrl) -> bool {
        self.origin.is_same_origin(&other.origin)
            && self.path == other.path
            && self.query == other.query
            && self.fragment != other.fragment
    }
}

fn is_valid_scheme(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else { return false };
    first.is_ascii_alphabetic()
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
}

fn has_scheme_prefix(s: &str) -> bool {
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b':' {
            return i > 0 && is_valid_scheme(&s[..i]);
        }
        if b == b'/' || b == b'?' || b == b'#' {
            return false;
        }
    }
    false
}

fn parse_authority(authority: &str, allow_empty_host: bool) -> Result<(String, Option<u16>), NavError> {
    if has_disallowed_authority_byte(authority) {
        return Err(NavError::SyntaxError(format!("invalid character in authority '{}'", authority)));
    }
    let hostport = match authority.rfind('@') {
        Some(i) => &authority[i + 1..],
        None => authority,
    };
    if hostport.is_empty() {
        if allow_empty_host {
            return Ok((String::new(), None));
        }
        return Err(NavError::SyntaxError(format!("empty host in authority '{}'", authority)));
    }
    if hostport.starts_with('[') {
        let close = hostport
            .find(']')
            .ok_or_else(|| NavError::SyntaxError(format!("unclosed IPv6 host '{}'", hostport)))?;
        let inner = &hostport[1..close];
        if inner.is_empty()
            || !inner
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        {
            return Err(NavError::SyntaxError(format!("invalid IPv6 host '{}'", hostport)));
        }
        let host = ascii_lowercase_string(&hostport[..=close]);
        let rest = &hostport[close + 1..];
        if rest.is_empty() {
            return Ok((host, None));
        }
        let port_str = rest
            .strip_prefix(':')
            .ok_or_else(|| NavError::SyntaxError(format!("invalid authority '{}'", hostport)))?;
        if port_str.is_empty() {
            return Ok((host, None));
        }
        return Ok((host, Some(parse_port(port_str)?)));
    }
    if hostport.contains('[') || hostport.contains(']') {
        return Err(NavError::SyntaxError(format!("invalid brackets in host '{}'", hostport)));
    }
    match hostport.rfind(':') {
        Some(i) => {
            let raw_host = &hostport[..i];
            let port_str = &hostport[i + 1..];
            if raw_host.is_empty() || raw_host.contains(':') {
                return Err(NavError::SyntaxError(format!("invalid host in '{}'", hostport)));
            }
            let host = ascii_lowercase_string(raw_host);
            if port_str.is_empty() {
                return Ok((host, None));
            }
            Ok((host, Some(parse_port(port_str)?)))
        }
        None => Ok((ascii_lowercase_string(hostport), None)),
    }
}

fn parse_port(port_str: &str) -> Result<u16, NavError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(NavError::SyntaxError(format!("invalid port '{}'", port_str)));
    }
    port_str
        .parse::<u16>()
        .map_err(|_| NavError::SyntaxError(format!("port out of range '{}'", port_str)))
}

#[inline]
fn is_path_already_normalized(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    if bytes.is_empty() || bytes[0] != b'/' {
        return false;
    }
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if bytes[i] == b'/' {
            if i + 1 < len {
                let next = bytes[i + 1];
                if next == b'/' {
                    return false;
                }
                if next == b'.' {
                    if i + 2 == len || bytes[i + 2] == b'/' {
                        return false;
                    }
                    if bytes[i + 2] == b'.' && (i + 3 == len || bytes[i + 3] == b'/') {
                        return false;
                    }
                }
            }
        }
        i += 1;
    }
    true
}

fn normalize_segments<'a, I>(segments: I, trailing_slash: bool, cap_hint: usize) -> String
where
    I: Iterator<Item = &'a str>,
{
    const INLINE_CAP: usize = 32;
    let mut inline: [&'a str; INLINE_CAP] = [""; INLINE_CAP];
    let mut inline_len = 0usize;
    let mut heap_stack: Option<Vec<&'a str>> = None;

    for seg in segments {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(ref mut v) = heap_stack {
                    let _ = v.pop();
                } else if inline_len > 0 {
                    inline_len -= 1;
                }
            }
            other => {
                if let Some(ref mut v) = heap_stack {
                    v.push(other);
                } else if inline_len < INLINE_CAP {
                    inline[inline_len] = other;
                    inline_len += 1;
                } else {
                    let mut v = Vec::with_capacity(INLINE_CAP * 2);
                    v.extend_from_slice(&inline);
                    v.push(other);
                    heap_stack = Some(v);
                }
            }
        }
    }

    let slice: &[&str] = match heap_stack {
        Some(ref v) => v.as_slice(),
        None => &inline[..inline_len],
    };

    if slice.is_empty() {
        return String::from("/");
    }
    let mut out = String::with_capacity(cap_hint.max(2));
    for seg in slice {
        out.push('/');
        out.push_str(seg);
    }
    if trailing_slash {
        out.push('/');
    }
    out
}

fn normalize_path(raw: &str) -> String {
    if raw.is_empty() {
        return String::from("/");
    }
    if is_path_already_normalized(raw) {
        return String::from(raw);
    }
    let trailing_slash = raw.ends_with('/') || raw.ends_with("/.") || raw.ends_with("/..");
    normalize_segments(raw.split('/'), trailing_slash, raw.len() + 1)
}

fn normalize_joined_path(base_dir: &str, rel_path: &str) -> String {
    // Fast path: base_dir is normalized ending with '/', and rel_path has no dot segments or '//'
    if base_dir.ends_with('/')
        && is_path_already_normalized(base_dir)
        && !rel_path.is_empty()
        && !rel_path.starts_with('.')
        && !rel_path.contains("//")
        && !rel_path.contains("/.")
    {
        let mut out = String::with_capacity(base_dir.len() + rel_path.len());
        out.push_str(base_dir);
        out.push_str(rel_path);
        return out;
    }
    let trailing_slash = rel_path.ends_with('/')
        || rel_path == "."
        || rel_path == ".."
        || rel_path.ends_with("/.")
        || rel_path.ends_with("/..");
    normalize_segments(
        base_dir.split('/').chain(rel_path.split('/')),
        trailing_slash,
        base_dir.len() + rel_path.len() + 1,
    )
}

// ===========================================================================
// ReDoS-Proof URLPattern & Indexed SPA Route Table
// ===========================================================================

/// Compiled origin filter for a [`UrlPattern`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum PatternOrigin {
    /// Matches any origin (used for path-only patterns such as `"/users/:id"`).
    Any,
    /// Exact scheme/host/effective-port match.
    Exact {
        scheme: String,
        host: String,
        port: Option<u16>,
    },
    /// Subdomain wildcard match (e.g., `https://*.example.com`).
    SubdomainWildcard {
        scheme: String,
        suffix: String,
        port: Option<u16>,
    },
}

/// Compiled pathname segment matcher inside a [`UrlPattern`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum PathSegment {
    Literal(String),
    Param { name: String, optional: bool },
    WildcardSingle,
    WildcardMulti,
    Glob(String),
}

/// Pre-compiled, zero-allocation, ReDoS-proof W3C-inspired URL pattern.
///
/// Supports optional origin matching (`https://app.example.com/...`, `https://*.example.com/...`)
/// and pathname segments with literals, named parameters (`:id`), optional parameters (`:id?`),
/// single-segment wildcards (`*`), multi-segment catch-alls (`**`), and inline globs (`chunk-*.js`).
/// All matching runs in guaranteed bounded O(N * M) time with zero recursive backtracking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UrlPattern {
    origin: PatternOrigin,
    segments: Vec<PathSegment>,
    is_exact_static_path: bool,
    static_path: Option<String>,
    first_static_segment: Option<String>,
}

impl UrlPattern {
    /// Compiles a URL pattern (absolute `scheme://host/path` or path-only `/path`).
    pub fn compile(pattern: &str) -> Result<Self, NavError> {
        let trimmed = pattern.trim();
        if trimmed.is_empty() {
            return Err(NavError::SyntaxError(String::from("empty URLPattern")));
        }

        let (origin, raw_path) = if let Some(scheme_sep) = trimmed.find("://") {
            let raw_scheme = &trimmed[..scheme_sep];
            if !is_valid_scheme(raw_scheme) {
                return Err(NavError::SyntaxError(format!("invalid pattern scheme '{}'", raw_scheme)));
            }
            let scheme = ascii_lowercase_string(raw_scheme);
            let rest = &trimmed[scheme_sep + 3..];
            let (authority, path_part) = match rest.find('/') {
                Some(i) => (&rest[..i], &rest[i..]),
                None => (rest, "/"),
            };
            if authority.is_empty() || has_disallowed_authority_byte(authority) {
                return Err(NavError::SyntaxError(format!("invalid pattern authority '{}'", authority)));
            }
            let origin = if let Some(sub_rest) = authority.strip_prefix("*.") {
                let (host, port) = parse_authority(sub_rest, false)?;
                let eff_port = port.or_else(|| default_port_for_scheme(&scheme));
                let mut suffix = String::with_capacity(1 + host.len());
                suffix.push('.');
                suffix.push_str(&host);
                PatternOrigin::SubdomainWildcard { scheme, suffix, port: eff_port }
            } else {
                let (host, port) = parse_authority(authority, false)?;
                let eff_port = port.or_else(|| default_port_for_scheme(&scheme));
                PatternOrigin::Exact { scheme, host, port: eff_port }
            };
            (origin, path_part)
        } else {
            if !trimmed.starts_with('/') {
                return Err(NavError::SyntaxError(format!(
                    "path-only URLPattern must start with '/': '{}'",
                    trimmed
                )));
            }
            (PatternOrigin::Any, trimmed)
        };

        // Strip fragment (`#...`), and strip a query string (`?k=v`) without stripping
        // optional-parameter suffixes (`:name?` followed by `/` or end-of-pattern).
        let without_frag = match raw_path.find('#') {
            Some(i) => &raw_path[..i],
            None => raw_path,
        };
        let path_only = strip_pattern_query(without_frag);

        let mut segments = Vec::new();
        let mut all_literal = true;
        for seg in path_only.split('/') {
            if seg.is_empty() {
                continue;
            }
            if seg == "**" {
                all_literal = false;
                if !matches!(segments.last(), Some(PathSegment::WildcardMulti)) {
                    segments.push(PathSegment::WildcardMulti);
                }
            } else if seg == "*" {
                all_literal = false;
                segments.push(PathSegment::WildcardSingle);
            } else if let Some(param_raw) = seg.strip_prefix(':') {
                let (name, optional) = match param_raw.strip_suffix('?') {
                    Some(n) => (n, true),
                    None => (param_raw, false),
                };
                if name.is_empty() {
                    return Err(NavError::SyntaxError(String::from("empty parameter name in URLPattern")));
                }
                all_literal = false;
                segments.push(PathSegment::Param { name: String::from(name), optional });
            } else if seg.contains('*') {
                all_literal = false;
                segments.push(PathSegment::Glob(String::from(seg)));
            } else {
                segments.push(PathSegment::Literal(String::from(seg)));
            }
        }

        let first_static_segment = match segments.first() {
            Some(PathSegment::Literal(lit)) => Some(lit.clone()),
            _ => None,
        };
        let is_exact_static_path = all_literal && matches!(origin, PatternOrigin::Any);
        let static_path = if is_exact_static_path {
            let mut norm = normalize_path(path_only);
            if norm.len() > 1 && norm.ends_with('/') {
                norm.pop();
            }
            Some(norm)
        } else {
            None
        };

        Ok(Self {
            origin,
            segments,
            is_exact_static_path,
            static_path,
            first_static_segment,
        })
    }

    /// Returns `true` if `url` matches this pattern (zero heap allocations).
    pub fn matches_url(&self, url: &ParsedUrl) -> bool {
        if !self.matches_origin(&url.origin) {
            return false;
        }
        self.matches_path(&url.path)
    }

    /// Returns `true` if `path` matches the pathname component of this pattern (zero heap allocations).
    pub fn matches_path(&self, path: &str) -> bool {
        if let Some(ref exact) = self.static_path {
            let trimmed = if path.len() > 1 && path.ends_with('/') {
                &path[..path.len() - 1]
            } else {
                path
            };
            return trimmed == exact.as_str();
        }
        match_segments_linear(&self.segments, path, None)
    }

    /// Matches `url` and extracts borrowed `(param_name, value)` pairs without allocating Strings.
    pub fn exec_url<'a>(&'a self, url: &'a ParsedUrl) -> Option<Vec<(&'a str, &'a str)>> {
        if !self.matches_origin(&url.origin) {
            return None;
        }
        self.exec_path(&url.path)
    }

    /// Matches `path` and extracts borrowed `(param_name, value)` pairs without allocating Strings.
    pub fn exec_path<'a>(&'a self, path: &'a str) -> Option<Vec<(&'a str, &'a str)>> {
        let mut captures = Vec::new();
        if match_segments_linear(&self.segments, path, Some(&mut captures)) {
            Some(captures)
        } else {
            None
        }
    }

    #[inline]
    fn matches_origin(&self, origin: &Origin) -> bool {
        match (&self.origin, origin) {
            (PatternOrigin::Any, _) => true,
            (
                PatternOrigin::Exact { scheme: ps, host: ph, port: pp },
                Origin::Tuple { scheme: os, host: oh, port: op },
            ) => pp == op && ps == os && ph == oh,
            (
                PatternOrigin::SubdomainWildcard { scheme: ps, suffix, port: pp },
                Origin::Tuple { scheme: os, host: oh, port: op },
            ) => pp == op && ps == os && oh.len() > suffix.len() && oh.ends_with(suffix.as_str()),
            _ => false,
        }
    }
}

/// Linear-time two-pointer glob matcher (`*` matches 0+ bytes). Immune to ReDoS.
#[inline]
fn glob_match_linear(pattern: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < text.len() {
        if pi < pattern.len() && pattern[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if pi < pattern.len() && pattern[pi] == text[ti] {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pattern.len() && pattern[pi] == b'*' {
        pi += 1;
    }
    pi == pattern.len()
}

/// Extracts path segments into an inline stack array (zero heap alloc for <= 32 segments).
fn match_segments_linear<'a>(
    pat: &'a [PathSegment],
    path: &'a str,
    mut captures: Option<&mut Vec<(&'a str, &'a str)>>,
) -> bool {
    const INLINE_SEGS: usize = 32;
    let mut inline: [&'a str; INLINE_SEGS] = [""; INLINE_SEGS];
    let mut seg_len = 0usize;
    let mut heap_segs: Option<Vec<&'a str>> = None;

    for seg in path.split('/') {
        if seg.is_empty() {
            continue;
        }
        if let Some(ref mut v) = heap_segs {
            v.push(seg);
        } else if seg_len < INLINE_SEGS {
            inline[seg_len] = seg;
            seg_len += 1;
        } else {
            let mut v = Vec::with_capacity(INLINE_SEGS * 2);
            v.extend_from_slice(&inline);
            v.push(seg);
            heap_segs = Some(v);
        }
    }

    let segs: &[&'a str] = match heap_segs {
        Some(ref v) => v.as_slice(),
        None => &inline[..seg_len],
    };

    let (mut pi, mut si) = (0usize, 0usize);
    let mut multi_pi: Option<usize> = None;
    let mut multi_si = 0usize;
    let mut multi_cap_len = 0usize;

    while si < segs.len() {
        if pi < pat.len() {
            match &pat[pi] {
                PathSegment::WildcardMulti => {
                    multi_pi = Some(pi);
                    pi += 1;
                    multi_si = si;
                    multi_cap_len = captures.as_ref().map_or(0, |c| c.len());
                    continue;
                }
                PathSegment::Literal(lit) if lit.as_str() == segs[si] => {
                    pi += 1;
                    si += 1;
                    continue;
                }
                PathSegment::WildcardSingle => {
                    pi += 1;
                    si += 1;
                    continue;
                }
                PathSegment::Param { name, optional } => {
                    if *optional {
                        let req_after = pat[pi + 1..]
                            .iter()
                            .filter(|s| !matches!(s, PathSegment::WildcardMulti | PathSegment::Param { optional: true, .. }))
                            .count();
                        if segs.len() - si <= req_after {
                            pi += 1;
                            continue;
                        }
                    }
                    if let Some(ref mut c) = captures {
                        c.push((name.as_str(), segs[si]));
                    }
                    pi += 1;
                    si += 1;
                    continue;
                }
                PathSegment::Glob(g) if glob_match_linear(g.as_bytes(), segs[si].as_bytes()) => {
                    pi += 1;
                    si += 1;
                    continue;
                }
                _ => {}
            }
        }
        if let Some(mp) = multi_pi {
            pi = mp + 1;
            multi_si += 1;
            si = multi_si;
            if let Some(ref mut c) = captures {
                c.truncate(multi_cap_len);
            }
        } else {
            return false;
        }
    }

    while pi < pat.len() {
        match &pat[pi] {
            PathSegment::WildcardMulti | PathSegment::Param { optional: true, .. } => pi += 1,
            _ => return false,
        }
    }
    true
}

/// Pre-indexed SPA route table preserving exact registration-order match priority.
#[derive(Clone, Debug)]
pub struct UrlPatternRouter<T> {
    routes: Vec<(UrlPattern, T)>,
    static_routes: BTreeMap<String, usize>,
    by_first_segment: BTreeMap<String, Vec<usize>>,
    fallback_routes: Vec<usize>,
}

impl<T> UrlPatternRouter<T> {
    pub fn new() -> Self {
        Self {
            routes: Vec::new(),
            static_routes: BTreeMap::new(),
            by_first_segment: BTreeMap::new(),
            fallback_routes: Vec::new(),
        }
    }

    /// Compiles and registers a route pattern with associated handler metadata `value`.
    pub fn add(&mut self, pattern: &str, value: T) -> Result<usize, NavError> {
        let compiled = UrlPattern::compile(pattern)?;
        Ok(self.add_compiled(compiled, value))
    }

    /// Registers a pre-compiled [`UrlPattern`].
    pub fn add_compiled(&mut self, pattern: UrlPattern, value: T) -> usize {
        let idx = self.routes.len();
        if let Some(ref exact) = pattern.static_path {
            self.static_routes.entry(exact.clone()).or_insert(idx);
        } else if let Some(ref first) = pattern.first_static_segment {
            self.by_first_segment.entry(first.clone()).or_default().push(idx);
        } else {
            self.fallback_routes.push(idx);
        }
        self.routes.push((pattern, value));
        idx
    }

    /// Matches a [`ParsedUrl`] against the indexed route table with zero heap allocations.
    pub fn match_url(&self, url: &ParsedUrl) -> Option<&T> {
        let mut best: Option<usize> = None;

        // 1. Exact static path lookup: O(log R)
        let trimmed_path = if url.path.len() > 1 && url.path.ends_with('/') {
            &url.path[..url.path.len() - 1]
        } else {
            url.path.as_str()
        };
        if let Some(&idx) = self.static_routes.get(trimmed_path) {
            best = Some(idx);
        }

        // 2. First-literal-segment bucket: only probe routes with higher priority (< best)
        if let Some(first_seg) = first_path_segment(&url.path) {
            if let Some(bucket) = self.by_first_segment.get(first_seg) {
                for &idx in bucket {
                    if best.is_some_and(|b| idx >= b) {
                        break;
                    }
                    if self.routes[idx].0.matches_url(url) {
                        best = Some(idx);
                        break;
                    }
                }
            }
        }

        // 3. Fallback routes (leading param / wildcard / glob) with higher priority (< best)
        for &idx in &self.fallback_routes {
            if best.is_some_and(|b| idx >= b) {
                break;
            }
            if self.routes[idx].0.matches_url(url) {
                best = Some(idx);
                break;
            }
        }

        best.map(|idx| &self.routes[idx].1)
    }

    pub fn len(&self) -> usize {
        self.routes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.routes.is_empty()
    }
}

impl<T> Default for UrlPatternRouter<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn first_path_segment(path: &str) -> Option<&str> {
    path.split('/').find(|s| !s.is_empty())
}

fn strip_pattern_query(path: &str) -> &str {
    let bytes = path.as_bytes();
    let mut seg_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'/' {
            seg_start = i + 1;
        } else if b == b'?' {
            let is_optional_param =
                seg_start < i && bytes[seg_start] == b':' && (i + 1 == bytes.len() || bytes[i + 1] == b'/');
            if !is_optional_param {
                return &path[..i];
            }
        }
    }
    path
}

// ===========================================================================
// Session History Stack, Scroll Restoration & Events
// ===========================================================================

/// Structured-cloneable state payload stored on a [`HistoryEntry`].
#[derive(Clone, Debug, Default, PartialEq)]
pub enum HistoryState {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    Json(String),
    Bytes(Vec<u8>),
}

/// Viewport scroll coordinates `(scroll_x, scroll_y)` saved per history entry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScrollPosition {
    pub x: f64,
    pub y: f64,
}

impl ScrollPosition {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// HTML `history.scrollRestoration` mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScrollRestoration {
    /// Browser automatically restores the entry's saved `(scroll_x, scroll_y)` on traversal.
    #[default]
    Auto,
    /// Page / SPA router is responsible for restoring scroll position manually.
    Manual,
}

/// A single entry in the session history stack.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryEntry {
    /// Slot key (persists across `replaceState` / `replace`, changes on `push`).
    pub key: u64,
    /// Unique entry identifier (changes on both `push` and `replace`).
    pub id: u64,
    /// Zero-based index in the session history stack.
    pub index: usize,
    /// Canonical serialized URL.
    pub url: String,
    /// Parsed URL for origin and fragment checks.
    pub parsed_url: ParsedUrl,
    /// Associated history state object.
    pub state: HistoryState,
    /// Saved viewport scroll offset `(scroll_x, scroll_y)`.
    pub scroll_position: ScrollPosition,
    /// Document instance identifier (preserved across same-document navigations).
    pub document_id: u64,
}

/// DOM `popstate` event emitted on same-document session history traversal.
#[derive(Clone, Debug, PartialEq)]
pub struct PopStateEvent {
    pub state: HistoryState,
    pub url: String,
    pub entry_index: usize,
    pub has_ua_visual_transition: bool,
}

/// DOM `hashchange` event emitted when a same-document navigation changes the URL fragment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashChangeEvent {
    pub old_url: String,
    pub new_url: String,
    pub old_hash: String,
    pub new_hash: String,
}

/// Unified event queued by [`SessionHistory`].
#[derive(Clone, Debug, PartialEq)]
pub enum HistoryEvent {
    PopState(PopStateEvent),
    HashChange(HashChangeEvent),
}

/// Result of a session history traversal (`back`, `forward`, or `go`).
#[derive(Clone, Debug, PartialEq)]
pub struct TraversalOutcome {
    pub from_index: usize,
    pub to_index: usize,
    pub entry: HistoryEntry,
    pub same_document: bool,
    pub restored_scroll: Option<ScrollPosition>,
    pub popstate: Option<PopStateEvent>,
    pub hashchange: Option<HashChangeEvent>,
}

/// HTML Session History Stack (`window.history` backing model).
#[derive(Clone, Debug)]
pub struct SessionHistory {
    entries: Vec<HistoryEntry>,
    current_index: usize,
    scroll_restoration: ScrollRestoration,
    next_key: u64,
    next_id: u64,
    next_document_id: u64,
    keys_monotonic: bool,
    event_queue: VecDeque<HistoryEvent>,
}

impl SessionHistory {
    /// Creates a new session history initialized with a single entry at `initial_url`.
    pub fn new(initial_url: &str) -> Result<Self, NavError> {
        Self::with_state(initial_url, HistoryState::Null)
    }

    /// Creates a new session history initialized with `initial_url` and `state`.
    pub fn with_state(initial_url: &str, state: HistoryState) -> Result<Self, NavError> {
        let parsed = ParsedUrl::parse_absolute(initial_url)?;
        let entry = HistoryEntry {
            key: 1,
            id: 1,
            index: 0,
            url: parsed.serialize(),
            parsed_url: parsed,
            state,
            scroll_position: ScrollPosition::ZERO,
            document_id: 1,
        };
        Ok(Self {
            entries: vec![entry],
            current_index: 0,
            scroll_restoration: ScrollRestoration::Auto,
            next_key: 2,
            next_id: 2,
            next_document_id: 2,
            keys_monotonic: true,
            event_queue: VecDeque::new(),
        })
    }

    #[inline]
    pub fn current(&self) -> &HistoryEntry {
        &self.entries[self.current_index]
    }
    #[inline]
    pub fn current_index(&self) -> usize {
        self.current_index
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    #[inline]
    pub fn entries(&self) -> &[HistoryEntry] {
        &self.entries
    }
    #[inline]
    pub fn entry_at(&self, index: usize) -> Option<&HistoryEntry> {
        self.entries.get(index)
    }

    /// O(1) fast-path / O(log N) binary-search lookup of an entry index by its slot `key`.
    #[inline]
    pub fn index_of_key(&self, key: u64) -> Option<usize> {
        let first = self.entries.first()?;
        if self.keys_monotonic {
            if key >= first.key {
                let guess = (key - first.key) as usize;
                if let Some(e) = self.entries.get(guess) {
                    if e.key == key {
                        return Some(guess);
                    }
                }
            }
            self.entries.binary_search_by_key(&key, |e| e.key).ok()
        } else {
            self.entries.iter().position(|e| e.key == key)
        }
    }

    pub fn scroll_restoration(&self) -> ScrollRestoration {
        self.scroll_restoration
    }
    pub fn set_scroll_restoration(&mut self, mode: ScrollRestoration) {
        self.scroll_restoration = mode;
    }
    pub fn set_current_scroll(&mut self, x: f64, y: f64) {
        self.entries[self.current_index].scroll_position = ScrollPosition::new(x, y);
    }
    pub fn can_go_back(&self) -> bool {
        self.current_index > 0
    }
    pub fn can_go_forward(&self) -> bool {
        self.current_index + 1 < self.entries.len()
    }
    pub fn can_go(&self, delta: isize) -> bool {
        self.compute_target_index(delta).is_some()
    }
    pub fn drain_events(&mut self) -> Vec<HistoryEvent> {
        self.event_queue.drain(..).collect()
    }

    /// HTML `history.pushState(state, "", url)` with strict same-origin enforcement and
    /// forward-stack truncation.
    pub fn push_state(
        &mut self,
        state: HistoryState,
        url: Option<&str>,
    ) -> Result<&HistoryEntry, NavError> {
        let (target, target_url) = {
            let current = &self.entries[self.current_index];
            match url {
                Some(u) if !u.trim().is_empty() => {
                    let parsed = current.parsed_url.resolve(u)?;
                    enforce_same_origin(&current.parsed_url.origin, &parsed.origin)?;
                    let serialized = parsed.serialize();
                    (parsed, serialized)
                }
                _ => (current.parsed_url.clone(), current.url.clone()),
            }
        };
        Ok(self.push_state_parsed_unchecked(state, target, target_url))
    }

    pub(crate) fn push_state_parsed(
        &mut self,
        state: HistoryState,
        target: ParsedUrl,
        target_url: String,
    ) -> Result<&HistoryEntry, NavError> {
        enforce_same_origin(&self.entries[self.current_index].parsed_url.origin, &target.origin)?;
        Ok(self.push_state_parsed_unchecked(state, target, target_url))
    }

    fn push_state_parsed_unchecked(
        &mut self,
        state: HistoryState,
        target: ParsedUrl,
        target_url: String,
    ) -> &HistoryEntry {
        let doc_id = self.entries[self.current_index].document_id;
        self.entries.truncate(self.current_index + 1);
        let key = self.alloc_key();
        if let Some(last) = self.entries.last() {
            if key <= last.key {
                self.keys_monotonic = false;
            }
        }
        let id = self.alloc_id();
        let new_index = self.entries.len();
        self.entries.push(HistoryEntry {
            key,
            id,
            index: new_index,
            url: target_url,
            parsed_url: target,
            state,
            scroll_position: ScrollPosition::ZERO,
            document_id: doc_id,
        });
        self.current_index = new_index;
        &self.entries[self.current_index]
    }

    /// HTML `history.replaceState(state, "", url)` with strict same-origin enforcement.
    /// Preserves `key`, `document_id`, and forward entries; allocates a new `id`.
    pub fn replace_state(
        &mut self,
        state: HistoryState,
        url: Option<&str>,
    ) -> Result<&HistoryEntry, NavError> {
        let (target, target_url) = {
            let current = &self.entries[self.current_index];
            match url {
                Some(u) if !u.trim().is_empty() => {
                    let parsed = current.parsed_url.resolve(u)?;
                    enforce_same_origin(&current.parsed_url.origin, &parsed.origin)?;
                    let serialized = parsed.serialize();
                    (parsed, serialized)
                }
                _ => (current.parsed_url.clone(), current.url.clone()),
            }
        };
        Ok(self.replace_state_parsed_unchecked(state, target, target_url))
    }

    pub(crate) fn replace_state_parsed(
        &mut self,
        state: HistoryState,
        target: ParsedUrl,
        target_url: String,
    ) -> Result<&HistoryEntry, NavError> {
        enforce_same_origin(&self.entries[self.current_index].parsed_url.origin, &target.origin)?;
        Ok(self.replace_state_parsed_unchecked(state, target, target_url))
    }

    fn replace_state_parsed_unchecked(
        &mut self,
        state: HistoryState,
        target: ParsedUrl,
        target_url: String,
    ) -> &HistoryEntry {
        let id = self.alloc_id();
        let entry = &mut self.entries[self.current_index];
        entry.id = id;
        entry.url = target_url;
        entry.parsed_url = target;
        entry.state = state;
        &self.entries[self.current_index]
    }

    /// Pushes a new full-document navigation entry (truncates forward stack, new `document_id`).
    pub fn push_document(&mut self, url: &str, state: HistoryState) -> Result<&HistoryEntry, NavError> {
        let target = self.entries[self.current_index].parsed_url.resolve(url)?;
        let target_url = target.serialize();
        Ok(self.push_document_parsed(target, target_url, state))
    }

    pub(crate) fn push_document_parsed(
        &mut self,
        target: ParsedUrl,
        target_url: String,
        state: HistoryState,
    ) -> &HistoryEntry {
        self.entries.truncate(self.current_index + 1);
        let key = self.alloc_key();
        if let Some(last) = self.entries.last() {
            if key <= last.key {
                self.keys_monotonic = false;
            }
        }
        let id = self.alloc_id();
        let doc_id = self.alloc_document_id();
        let new_index = self.entries.len();
        self.entries.push(HistoryEntry {
            key,
            id,
            index: new_index,
            url: target_url,
            parsed_url: target,
            state,
            scroll_position: ScrollPosition::ZERO,
            document_id: doc_id,
        });
        self.current_index = new_index;
        &self.entries[self.current_index]
    }

    /// Replaces the current entry with a new full-document navigation (preserves `key`).
    pub fn replace_document(
        &mut self,
        url: &str,
        state: HistoryState,
    ) -> Result<&HistoryEntry, NavError> {
        let target = self.entries[self.current_index].parsed_url.resolve(url)?;
        let target_url = target.serialize();
        Ok(self.replace_document_parsed(target, target_url, state))
    }

    pub(crate) fn replace_document_parsed(
        &mut self,
        target: ParsedUrl,
        target_url: String,
        state: HistoryState,
    ) -> &HistoryEntry {
        let id = self.alloc_id();
        let doc_id = self.alloc_document_id();
        let entry = &mut self.entries[self.current_index];
        entry.id = id;
        entry.url = target_url;
        entry.parsed_url = target;
        entry.state = state;
        entry.scroll_position = ScrollPosition::ZERO;
        entry.document_id = doc_id;
        &self.entries[self.current_index]
    }

    pub fn back(&mut self) -> Option<TraversalOutcome> {
        self.go(-1)
    }
    pub fn forward(&mut self) -> Option<TraversalOutcome> {
        self.go(1)
    }

    /// Traverses the session history by `delta`, emitting `PopStateEvent` and `HashChangeEvent`.
    pub fn go(&mut self, delta: isize) -> Option<TraversalOutcome> {
        if delta == 0 {
            return None;
        }
        let target_index = self.compute_target_index(delta)?;
        let from_index = self.current_index;
        self.current_index = target_index;

        let (same_document, restored_scroll, popstate, hashchange, new_entry) = {
            let old = &self.entries[from_index];
            let new = &self.entries[target_index];
            let same_document = old.document_id == new.document_id;
            let restored_scroll = match self.scroll_restoration {
                ScrollRestoration::Auto => Some(new.scroll_position),
                ScrollRestoration::Manual => None,
            };
            let popstate = if same_document {
                Some(PopStateEvent {
                    state: new.state.clone(),
                    url: new.url.clone(),
                    entry_index: target_index,
                    has_ua_visual_transition: false,
                })
            } else {
                None
            };
            let hashchange = if same_document && old.parsed_url.is_hash_only_change(&new.parsed_url) {
                Some(HashChangeEvent {
                    old_url: old.url.clone(),
                    new_url: new.url.clone(),
                    old_hash: old.parsed_url.hash_string(),
                    new_hash: new.parsed_url.hash_string(),
                })
            } else {
                None
            };
            (same_document, restored_scroll, popstate, hashchange, new.clone())
        };

        if let Some(ref ev) = popstate {
            self.event_queue.push_back(HistoryEvent::PopState(ev.clone()));
        }
        if let Some(ref ev) = hashchange {
            self.event_queue.push_back(HistoryEvent::HashChange(ev.clone()));
        }

        Some(TraversalOutcome {
            from_index,
            to_index: target_index,
            entry: new_entry,
            same_document,
            restored_scroll,
            popstate,
            hashchange,
        })
    }

    pub(crate) fn enqueue_hashchange(&mut self, ev: HashChangeEvent) {
        self.event_queue.push_back(HistoryEvent::HashChange(ev));
    }

    pub(crate) fn compute_target_index(&self, delta: isize) -> Option<usize> {
        let target = (self.current_index as isize).checked_add(delta)?;
        if target < 0 || (target as usize) >= self.entries.len() {
            None
        } else {
            Some(target as usize)
        }
    }

    fn alloc_key(&mut self) -> u64 {
        let k = self.next_key;
        self.next_key = self.next_key.wrapping_add(1);
        k
    }
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        id
    }
    fn alloc_document_id(&mut self) -> u64 {
        let d = self.next_document_id;
        self.next_document_id = self.next_document_id.wrapping_add(1);
        d
    }
}

fn enforce_same_origin(current: &Origin, target: &Origin) -> Result<(), NavError> {
    if current.is_same_origin(target) {
        Ok(())
    } else {
        Err(NavError::SecurityError {
            current_origin: current.serialize(),
            target_origin: target.serialize(),
        })
    }
}

// ===========================================================================
// Back-Forward Cache (BFCache)
// ===========================================================================

/// Specific reason a page is disqualified from entering the Back-Forward Cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BfCacheBlockReason {
    CacheControlNoStore,
    ActiveWebSocket,
    ActiveWebRtc,
    UnloadListener,
    NonHttpScheme,
}

/// Result of evaluating a page's BFCache eligibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BfCacheEligibility {
    /// Page is clean and eligible for Back/Forward restore without reloading.
    Eligible,
    /// Page cannot be stored in BFCache due to one or more blocking conditions.
    Blocked(Vec<BfCacheBlockReason>),
}

impl BfCacheEligibility {
    pub fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible)
    }
    pub fn reasons(&self) -> &[BfCacheBlockReason] {
        match self {
            Self::Eligible => &[],
            Self::Blocked(reasons) => reasons,
        }
    }
}

/// Page lifecycle and network signals inspected to determine BFCache eligibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BfCacheSignals {
    pub cache_control_no_store: bool,
    pub open_websocket_count: u32,
    pub open_webrtc_count: u32,
    pub has_unload_listener: bool,
    pub is_http_or_https: bool,
}

impl BfCacheSignals {
    /// Returns signals for a clean, BFCache-eligible HTTP(S) page.
    pub const fn clean() -> Self {
        Self {
            cache_control_no_store: false,
            open_websocket_count: 0,
            open_webrtc_count: 0,
            has_unload_listener: false,
            is_http_or_https: true,
        }
    }

    /// Returns `true` if `header_value` contains the `no-store` directive (RFC 9111),
    /// ignoring commas inside quoted parameter values.
    pub fn header_has_no_store(header_value: &str) -> bool {
        let bytes = header_value.as_bytes();
        let len = bytes.len();
        let mut i = 0;
        while i < len {
            // Skip leading whitespace and commas
            while i < len && (bytes[i] == b',' || bytes[i].is_ascii_whitespace()) {
                i += 1;
            }
            let start = i;
            let mut eq_pos = None;
            let mut in_quotes = false;
            while i < len {
                let b = bytes[i];
                if in_quotes {
                    if b == b'\\' && i + 1 < len {
                        i += 2;
                        continue;
                    }
                    if b == b'"' {
                        in_quotes = false;
                    }
                } else if b == b'"' {
                    in_quotes = true;
                } else if b == b',' {
                    break;
                } else if b == b'=' && eq_pos.is_none() {
                    eq_pos = Some(i);
                }
                i += 1;
            }
            let token_end = eq_pos.unwrap_or(i);
            let token = header_value[start..token_end].trim();
            if token.eq_ignore_ascii_case("no-store") {
                return true;
            }
        }
        false
    }

    /// Builds signals from a `Cache-Control` header value (clean defaults otherwise).
    pub fn from_cache_control(header_value: &str) -> Self {
        let mut s = Self::clean();
        s.cache_control_no_store = Self::header_has_no_store(header_value);
        s
    }
}

impl Default for BfCacheSignals {
    fn default() -> Self {
        Self::clean()
    }
}

/// Frozen page snapshot stored in the Back-Forward Cache.
#[derive(Clone, Debug, PartialEq)]
pub struct BfCacheSnapshot {
    pub entry_id: u64,
    pub document_id: u64,
    pub url: String,
    pub state_bytes: Vec<u8>,
    pub scroll_position: ScrollPosition,
    pub estimated_bytes: usize,
}

impl BfCacheSnapshot {
    pub fn new(
        entry_id: u64,
        document_id: u64,
        url: impl Into<String>,
        state_bytes: Vec<u8>,
        scroll_position: ScrollPosition,
    ) -> Self {
        let estimated_bytes = state_bytes.len();
        Self { entry_id, document_id, url: url.into(), state_bytes, scroll_position, estimated_bytes }
    }

    pub fn with_estimated_bytes(mut self, bytes: usize) -> Self {
        self.estimated_bytes = bytes.max(self.state_bytes.len());
        self
    }
}

#[derive(Clone, Debug)]
struct BfCacheNode {
    snapshot: BfCacheSnapshot,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Diagnostic counters for [`BfCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BfCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub blocked_stores: u64,
}

/// Bounded O(1)-LRU Back-Forward Cache for Back/Forward page restores without reloading.
///
/// Uses an intrusive slab doubly-linked list (head = LRU, tail = MRU) indexed by `entry_id`
/// for wraparound-free O(1) LRU eviction and O(log N) lookup.
#[derive(Clone, Debug)]
pub struct BfCache {
    slots: Vec<Option<BfCacheNode>>,
    free_slots: Vec<usize>,
    index: BTreeMap<u64, usize>,
    head: Option<usize>,
    tail: Option<usize>,
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    stats: BfCacheStats,
}

impl BfCache {
    pub fn new() -> Self {
        Self::with_limits(MAX_BFCACHE_ENTRIES, DEFAULT_BFCACHE_MAX_BYTES)
    }
    pub fn with_capacity(max_entries: usize) -> Self {
        Self::with_limits(max_entries, DEFAULT_BFCACHE_MAX_BYTES)
    }
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            index: BTreeMap::new(),
            head: None,
            tail: None,
            max_entries,
            max_bytes,
            total_bytes: 0,
            stats: BfCacheStats::default(),
        }
    }

    /// Evaluates whether a page with `signals` is eligible for BFCache storage.
    pub fn evaluate_eligibility(signals: &BfCacheSignals) -> BfCacheEligibility {
        let mut reasons = Vec::new();
        if !signals.is_http_or_https {
            reasons.push(BfCacheBlockReason::NonHttpScheme);
        }
        if signals.cache_control_no_store {
            reasons.push(BfCacheBlockReason::CacheControlNoStore);
        }
        if signals.open_websocket_count > 0 {
            reasons.push(BfCacheBlockReason::ActiveWebSocket);
        }
        if signals.open_webrtc_count > 0 {
            reasons.push(BfCacheBlockReason::ActiveWebRtc);
        }
        if signals.has_unload_listener {
            reasons.push(BfCacheBlockReason::UnloadListener);
        }
        if reasons.is_empty() {
            BfCacheEligibility::Eligible
        } else {
            BfCacheEligibility::Blocked(reasons)
        }
    }

    /// Stores a page snapshot if eligible, evicting LRU entries to stay within limits.
    pub fn store(
        &mut self,
        snapshot: BfCacheSnapshot,
        signals: &BfCacheSignals,
    ) -> Result<Vec<u64>, BfCacheEligibility> {
        let eligibility = Self::evaluate_eligibility(signals);
        if !eligibility.is_eligible() {
            self.stats.blocked_stores += 1;
            return Err(eligibility);
        }
        if self.max_entries == 0 || snapshot.estimated_bytes > self.max_bytes {
            return Ok(Vec::new());
        }
        if let Some(slot_idx) = self.index.remove(&snapshot.entry_id) {
            if let Some(old) = self.unlink_and_take(slot_idx) {
                self.total_bytes = self.total_bytes.saturating_sub(old.estimated_bytes);
            }
        }

        let mut evicted = Vec::new();
        while self.index.len() >= self.max_entries
            || self.total_bytes.saturating_add(snapshot.estimated_bytes) > self.max_bytes
        {
            match self.evict_lru() {
                Some(snap) => evicted.push(snap.entry_id),
                None => break,
            }
        }

        let entry_id = snapshot.entry_id;
        self.total_bytes = self.total_bytes.saturating_add(snapshot.estimated_bytes);
        let slot_idx = self.push_back_node(snapshot);
        self.index.insert(entry_id, slot_idx);
        Ok(evicted)
    }

    /// Removes and returns the cached snapshot for `entry_id` (0 ms instant restore).
    pub fn restore(&mut self, entry_id: u64) -> Option<BfCacheSnapshot> {
        let Some(slot_idx) = self.index.remove(&entry_id) else {
            self.stats.misses += 1;
            return None;
        };
        if let Some(snap) = self.unlink_and_take(slot_idx) {
            self.total_bytes = self.total_bytes.saturating_sub(snap.estimated_bytes);
            self.stats.hits += 1;
            Some(snap)
        } else {
            self.stats.misses += 1;
            None
        }
    }

    /// Marks `entry_id` as most-recently-used and borrows its snapshot.
    pub fn peek_mut_touch(&mut self, entry_id: u64) -> Option<&BfCacheSnapshot> {
        let &slot_idx = self.index.get(&entry_id)?;
        self.move_to_tail(slot_idx);
        self.slots.get(slot_idx).and_then(|s| s.as_ref()).map(|n| &n.snapshot)
    }

    pub fn contains(&self, entry_id: u64) -> bool {
        self.index.contains_key(&entry_id)
    }

    /// Evicts the least-recently-used snapshot in O(1) list time.
    pub fn evict_lru(&mut self) -> Option<BfCacheSnapshot> {
        let lru_idx = self.head?;
        let snap = self.unlink_and_take(lru_idx)?;
        self.index.remove(&snap.entry_id);
        self.total_bytes = self.total_bytes.saturating_sub(snap.estimated_bytes);
        self.stats.evictions += 1;
        Some(snap)
    }

    /// Evicts LRU snapshots under memory pressure until `total_bytes <= target_bytes`.
    pub fn evict_under_memory_pressure(&mut self, target_bytes: usize) -> Vec<u64> {
        let mut evicted = Vec::new();
        while self.total_bytes > target_bytes {
            match self.evict_lru() {
                Some(snap) => evicted.push(snap.entry_id),
                None => break,
            }
        }
        evicted
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.free_slots.clear();
        self.index.clear();
        self.head = None;
        self.tail = None;
        self.total_bytes = 0;
    }
    pub fn len(&self) -> usize {
        self.index.len()
    }
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }
    pub fn stats(&self) -> BfCacheStats {
        self.stats
    }

    fn push_back_node(&mut self, snapshot: BfCacheSnapshot) -> usize {
        let prev_tail = self.tail;
        let node = BfCacheNode { snapshot, prev: prev_tail, next: None };
        let idx = if let Some(free) = self.free_slots.pop() {
            self.slots[free] = Some(node);
            free
        } else {
            let i = self.slots.len();
            self.slots.push(Some(node));
            i
        };
        if let Some(t) = prev_tail {
            if let Some(tail_node) = self.slots.get_mut(t).and_then(|s| s.as_mut()) {
                tail_node.next = Some(idx);
            }
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
        idx
    }

    fn unlink_and_take(&mut self, idx: usize) -> Option<BfCacheSnapshot> {
        let node = self.slots.get_mut(idx)?.take()?;
        match node.prev {
            Some(p) => {
                if let Some(pn) = self.slots.get_mut(p).and_then(|s| s.as_mut()) {
                    pn.next = node.next;
                }
            }
            None => self.head = node.next,
        }
        match node.next {
            Some(n) => {
                if let Some(nn) = self.slots.get_mut(n).and_then(|s| s.as_mut()) {
                    nn.prev = node.prev;
                }
            }
            None => self.tail = node.prev,
        }
        self.free_slots.push(idx);
        Some(node.snapshot)
    }

    fn move_to_tail(&mut self, idx: usize) {
        if self.tail == Some(idx) {
            return;
        }
        let Some((prev, next)) = self.slots.get(idx).and_then(|s| s.as_ref()).map(|n| (n.prev, n.next)) else {
            return;
        };
        match prev {
            Some(p) => {
                if let Some(pn) = self.slots.get_mut(p).and_then(|s| s.as_mut()) {
                    pn.next = next;
                }
            }
            None => self.head = next,
        }
        match next {
            Some(n) => {
                if let Some(nn) = self.slots.get_mut(n).and_then(|s| s.as_mut()) {
                    nn.prev = prev;
                }
            }
            None => self.tail = prev,
        }
        let old_tail = self.tail;
        if let Some(t) = old_tail {
            if let Some(tn) = self.slots.get_mut(t).and_then(|s| s.as_mut()) {
                tn.next = Some(idx);
            }
        } else {
            self.head = Some(idx);
        }
        if let Some(node) = self.slots.get_mut(idx).and_then(|s| s.as_mut()) {
            node.prev = old_tail;
            node.next = None;
        }
        self.tail = Some(idx);
    }
}

impl Default for BfCache {
    fn default() -> Self {
        Self::new()
    }
}

// ===========================================================================
// W3C Navigation API
// ===========================================================================

/// W3C Navigation API `NavigationType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavigationType {
    Push,
    Replace,
    Reload,
    Traverse,
}

/// History behavior option for [`NavigateOptions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HistoryBehavior {
    #[default]
    Auto,
    Push,
    Replace,
}

/// Options passed to [`NavigationController::navigate`] or [`NavigationController::reload`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NavigateOptions {
    pub state: HistoryState,
    pub history: HistoryBehavior,
    pub info: Option<String>,
    pub user_initiated: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FocusReset {
    #[default]
    AfterTransition,
    Manual,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScrollBehavior {
    #[default]
    AfterTransition,
    Manual,
}

/// Options passed to [`NavigateEvent::intercept_with`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterceptOptions {
    pub focus_reset: FocusReset,
    pub scroll: ScrollBehavior,
}

/// Target destination metadata exposed on [`NavigateEvent`].
#[derive(Clone, Debug, PartialEq)]
pub struct NavigationDestination {
    pub url: String,
    pub key: Option<u64>,
    pub id: Option<u64>,
    pub index: Option<usize>,
    pub state: HistoryState,
    pub same_document: bool,
}

/// W3C Navigation API `NavigateEvent`.
#[derive(Clone, Debug)]
pub struct NavigateEvent {
    pub navigation_type: NavigationType,
    pub destination: NavigationDestination,
    pub can_intercept: bool,
    pub user_initiated: bool,
    pub hash_change: bool,
    pub cancelable: bool,
    pub info: Option<String>,
    current_origin: Origin,
    target_origin: Origin,
    intercepted: bool,
    default_prevented: bool,
    intercept_options: Option<InterceptOptions>,
}

impl NavigateEvent {
    /// Intercepts this navigation as a same-origin SPA soft navigation (no full reload).
    pub fn intercept(&mut self) -> Result<(), NavError> {
        self.intercept_with(InterceptOptions::default())
    }

    /// Intercepts this navigation with explicit [`InterceptOptions`].
    pub fn intercept_with(&mut self, options: InterceptOptions) -> Result<(), NavError> {
        if !self.can_intercept {
            return Err(NavError::SecurityError {
                current_origin: self.current_origin.serialize(),
                target_origin: self.target_origin.serialize(),
            });
        }
        if self.default_prevented {
            return Err(NavError::InvalidStateError(String::from(
                "cannot intercept a cancelled NavigateEvent",
            )));
        }
        self.intercepted = true;
        self.destination.same_document = true;
        self.intercept_options = Some(options);
        Ok(())
    }

    /// Cancels this navigation if `self.cancelable` is `true`.
    pub fn prevent_default(&mut self) -> bool {
        if self.cancelable {
            self.default_prevented = true;
            true
        } else {
            false
        }
    }

    pub fn is_intercepted(&self) -> bool {
        self.intercepted
    }
    pub fn is_default_prevented(&self) -> bool {
        self.default_prevented
    }
    pub fn intercept_options(&self) -> Option<InterceptOptions> {
        self.intercept_options
    }
}

/// Outcome returned by [`NavigationController`] operations.
#[derive(Clone, Debug, PartialEq)]
pub enum NavigationOutcome {
    /// Same-document SPA soft navigation (no full document reload).
    SoftNavigation {
        entry: HistoryEntry,
        navigation_type: NavigationType,
        restored_scroll: Option<ScrollPosition>,
        popstate: Option<PopStateEvent>,
        hashchange: Option<HashChangeEvent>,
    },
    /// Full document navigation (or BFCache restore on traversal).
    FullDocumentNavigation {
        entry: HistoryEntry,
        navigation_type: NavigationType,
        restored_from_bfcache: bool,
        bfcache_snapshot: Option<BfCacheSnapshot>,
        restored_scroll: Option<ScrollPosition>,
    },
    /// Navigation was cancelled via [`NavigateEvent::prevent_default`].
    Cancelled,
}

/// W3C Navigation API controller (`window.navigation`), integrating [`SessionHistory`]
/// and [`BfCache`].
#[derive(Clone, Debug)]
pub struct NavigationController {
    history: SessionHistory,
    bfcache: BfCache,
}

impl NavigationController {
    pub fn new(initial_url: &str) -> Result<Self, NavError> {
        Ok(Self { history: SessionHistory::new(initial_url)?, bfcache: BfCache::new() })
    }

    pub fn with_bfcache_capacity(initial_url: &str, max_entries: usize) -> Result<Self, NavError> {
        Ok(Self {
            history: SessionHistory::new(initial_url)?,
            bfcache: BfCache::with_capacity(max_entries),
        })
    }

    pub fn current_entry(&self) -> &HistoryEntry {
        self.history.current()
    }
    pub fn entries(&self) -> &[HistoryEntry] {
        self.history.entries()
    }
    pub fn can_go_back(&self) -> bool {
        self.history.can_go_back()
    }
    pub fn can_go_forward(&self) -> bool {
        self.history.can_go_forward()
    }
    pub fn scroll_restoration(&self) -> ScrollRestoration {
        self.history.scroll_restoration()
    }
    pub fn set_scroll_restoration(&mut self, mode: ScrollRestoration) {
        self.history.set_scroll_restoration(mode);
    }
    pub fn update_scroll(&mut self, x: f64, y: f64) {
        self.history.set_current_scroll(x, y);
    }
    pub fn history(&self) -> &SessionHistory {
        &self.history
    }
    pub fn history_mut(&mut self) -> &mut SessionHistory {
        &mut self.history
    }
    pub fn bfcache(&self) -> &BfCache {
        &self.bfcache
    }
    pub fn bfcache_mut(&mut self) -> &mut BfCache {
        &mut self.bfcache
    }

    /// Snapshots the currently active page into the integrated [`BfCache`] if eligible.
    pub fn cache_current_page(
        &mut self,
        state_bytes: Vec<u8>,
        signals: &BfCacheSignals,
    ) -> Result<Vec<u64>, BfCacheEligibility> {
        let cur = self.history.current();
        let snap = BfCacheSnapshot::new(
            cur.id,
            cur.document_id,
            cur.url.clone(),
            state_bytes,
            cur.scroll_position,
        );
        self.bfcache.store(snap, signals)
    }

    /// W3C `navigation.navigate(url, options)`.
    pub fn navigate<F>(
        &mut self,
        url: &str,
        options: NavigateOptions,
        on_navigate: F,
    ) -> Result<NavigationOutcome, NavError>
    where
        F: FnOnce(&mut NavigateEvent),
    {
        let (target, target_url, nav_type, can_intercept, hash_change, current_origin, old_hash_info) = {
            let current = self.history.current();
            let target = current.parsed_url.resolve(url)?;
            let target_url = target.serialize();

            let nav_type = match options.history {
                HistoryBehavior::Push => NavigationType::Push,
                HistoryBehavior::Replace => NavigationType::Replace,
                HistoryBehavior::Auto => {
                    if target_url == current.url { NavigationType::Replace } else { NavigationType::Push }
                }
            };

            let can_intercept = current.parsed_url.origin.is_same_origin(&target.origin);
            let hash_change = current.parsed_url.is_hash_only_change(&target);
            let old_hash_info = if hash_change {
                Some((current.url.clone(), current.parsed_url.hash_string()))
            } else {
                None
            };
            (
                target,
                target_url,
                nav_type,
                can_intercept,
                hash_change,
                current.parsed_url.origin.clone(),
                old_hash_info,
            )
        };

        let mut event = NavigateEvent {
            navigation_type: nav_type,
            destination: NavigationDestination {
                url: target_url.clone(),
                key: None,
                id: None,
                index: None,
                state: options.state.clone(),
                same_document: hash_change,
            },
            can_intercept,
            user_initiated: options.user_initiated,
            hash_change,
            cancelable: true,
            info: options.info,
            current_origin,
            target_origin: target.origin.clone(),
            intercepted: false,
            default_prevented: false,
            intercept_options: None,
        };

        on_navigate(&mut event);
        if event.is_default_prevented() {
            return Ok(NavigationOutcome::Cancelled);
        }

        if event.is_intercepted() || hash_change {
            let entry = match nav_type {
                NavigationType::Replace => {
                    self.history.replace_state_parsed(options.state, target, target_url)?.clone()
                }
                _ => self.history.push_state_parsed(options.state, target, target_url)?.clone(),
            };
            let hashchange = if let Some((old_url, old_hash)) = old_hash_info {
                let ev = HashChangeEvent {
                    old_url,
                    new_url: entry.url.clone(),
                    old_hash,
                    new_hash: entry.parsed_url.hash_string(),
                };
                self.history.enqueue_hashchange(ev.clone());
                Some(ev)
            } else {
                None
            };
            Ok(NavigationOutcome::SoftNavigation {
                entry,
                navigation_type: nav_type,
                restored_scroll: None,
                popstate: None,
                hashchange,
            })
        } else {
            let entry = match nav_type {
                NavigationType::Replace => {
                    self.history.replace_document_parsed(target, target_url, options.state).clone()
                }
                _ => self.history.push_document_parsed(target, target_url, options.state).clone(),
            };
            Ok(NavigationOutcome::FullDocumentNavigation {
                entry,
                navigation_type: nav_type,
                restored_from_bfcache: false,
                bfcache_snapshot: None,
                restored_scroll: None,
            })
        }
    }

    /// W3C `navigation.reload(options)`.
    pub fn reload<F>(
        &mut self,
        options: NavigateOptions,
        on_navigate: F,
    ) -> Result<NavigationOutcome, NavError>
    where
        F: FnOnce(&mut NavigateEvent),
    {
        let (url, key, id, index, origin) = {
            let current = self.history.current();
            (
                current.url.clone(),
                current.key,
                current.id,
                current.index,
                current.parsed_url.origin.clone(),
            )
        };
        let mut event = NavigateEvent {
            navigation_type: NavigationType::Reload,
            destination: NavigationDestination {
                url: url.clone(),
                key: Some(key),
                id: Some(id),
                index: Some(index),
                state: options.state.clone(),
                same_document: false,
            },
            can_intercept: true,
            user_initiated: options.user_initiated,
            hash_change: false,
            cancelable: true,
            info: options.info,
            current_origin: origin.clone(),
            target_origin: origin,
            intercepted: false,
            default_prevented: false,
            intercept_options: None,
        };

        on_navigate(&mut event);
        if event.is_default_prevented() {
            return Ok(NavigationOutcome::Cancelled);
        }

        let parsed = self.history.current().parsed_url.clone();
        if event.is_intercepted() {
            let entry = self.history.replace_state_parsed(options.state, parsed, url)?.clone();
            Ok(NavigationOutcome::SoftNavigation {
                entry,
                navigation_type: NavigationType::Reload,
                restored_scroll: None,
                popstate: None,
                hashchange: None,
            })
        } else {
            let entry = self.history.replace_document_parsed(parsed, url, options.state).clone();
            Ok(NavigationOutcome::FullDocumentNavigation {
                entry,
                navigation_type: NavigationType::Reload,
                restored_from_bfcache: false,
                bfcache_snapshot: None,
                restored_scroll: None,
            })
        }
    }

    pub fn back<F>(&mut self, on_navigate: F) -> Result<Option<NavigationOutcome>, NavError>
    where
        F: FnOnce(&mut NavigateEvent),
    {
        self.go(-1, on_navigate)
    }

    pub fn forward<F>(&mut self, on_navigate: F) -> Result<Option<NavigationOutcome>, NavError>
    where
        F: FnOnce(&mut NavigateEvent),
    {
        self.go(1, on_navigate)
    }

    /// W3C `navigation.traverseTo(key)`.
    pub fn traverse_to<F>(&mut self, key: u64, on_navigate: F) -> Result<NavigationOutcome, NavError>
    where
        F: FnOnce(&mut NavigateEvent),
    {
        let target_idx = self.history.index_of_key(key).ok_or(NavError::EntryNotFound(key))?;
        let delta = (target_idx as isize) - (self.history.current_index() as isize);
        if delta == 0 {
            return Ok(NavigationOutcome::SoftNavigation {
                entry: self.history.current().clone(),
                navigation_type: NavigationType::Traverse,
                restored_scroll: None,
                popstate: None,
                hashchange: None,
            });
        }
        Ok(self.go(delta, on_navigate)?.unwrap_or(NavigationOutcome::Cancelled))
    }

    /// Traverses by `delta`, firing `NavigateEvent` (`Traverse`) and checking [`BfCache`].
    pub fn go<F>(&mut self, delta: isize, on_navigate: F) -> Result<Option<NavigationOutcome>, NavError>
    where
        F: FnOnce(&mut NavigateEvent),
    {
        if delta == 0 {
            return Ok(None);
        }
        let Some(target_idx) = self.history.compute_target_index(delta) else {
            return Ok(None);
        };
        let mut event = {
            let current = self.history.current();
            let target = &self.history.entries()[target_idx];
            let same_document = current.document_id == target.document_id;
            let can_intercept = current.parsed_url.origin.is_same_origin(&target.parsed_url.origin);
            let hash_change = same_document && current.parsed_url.is_hash_only_change(&target.parsed_url);
            NavigateEvent {
                navigation_type: NavigationType::Traverse,
                destination: NavigationDestination {
                    url: target.url.clone(),
                    key: Some(target.key),
                    id: Some(target.id),
                    index: Some(target.index),
                    state: target.state.clone(),
                    same_document,
                },
                can_intercept,
                user_initiated: false,
                hash_change,
                cancelable: true,
                info: None,
                current_origin: current.parsed_url.origin.clone(),
                target_origin: target.parsed_url.origin.clone(),
                intercepted: false,
                default_prevented: false,
                intercept_options: None,
            }
        };

        on_navigate(&mut event);
        if event.is_default_prevented() {
            return Ok(Some(NavigationOutcome::Cancelled));
        }

        let Some(outcome) = self.history.go(delta) else { return Ok(None) };
        if outcome.same_document || event.is_intercepted() {
            Ok(Some(NavigationOutcome::SoftNavigation {
                entry: outcome.entry,
                navigation_type: NavigationType::Traverse,
                restored_scroll: outcome.restored_scroll,
                popstate: outcome.popstate,
                hashchange: outcome.hashchange,
            }))
        } else {
            let bfcache_snapshot = self.bfcache.restore(outcome.entry.id);
            let restored_from_bfcache = bfcache_snapshot.is_some();
            let restored_scroll = match self.history.scroll_restoration() {
                ScrollRestoration::Auto => bfcache_snapshot
                    .as_ref()
                    .map(|s| s.scroll_position)
                    .or(outcome.restored_scroll),
                ScrollRestoration::Manual => None,
            };
            Ok(Some(NavigationOutcome::FullDocumentNavigation {
                entry: outcome.entry,
                navigation_type: NavigationType::Traverse,
                restored_from_bfcache,
                bfcache_snapshot,
                restored_scroll,
            }))
        }
    }
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_state_and_replace_state_same_origin_succeed() {
        let mut hist = SessionHistory::new("https://app.example.com/home").unwrap();
        let initial_key = hist.current().key;
        let initial_id = hist.current().id;
        let initial_doc = hist.current().document_id;

        let pushed = hist.push_state(HistoryState::Int(42), Some("/dashboard?tab=1")).unwrap().clone();
        assert_eq!(hist.len(), 2);
        assert_eq!(hist.current_index(), 1);
        assert_eq!(pushed.url, "https://app.example.com/dashboard?tab=1");
        assert_eq!(pushed.state, HistoryState::Int(42));
        assert_ne!(pushed.key, initial_key);
        assert_ne!(pushed.id, initial_id);
        assert_eq!(pushed.document_id, initial_doc);

        let replaced = hist
            .replace_state(
                HistoryState::Text(String::from("updated")),
                Some("https://APP.EXAMPLE.COM:443/dashboard?tab=2"),
            )
            .unwrap()
            .clone();
        assert_eq!(hist.len(), 2);
        assert_eq!(replaced.url, "https://app.example.com/dashboard?tab=2");
        assert_eq!(replaced.key, pushed.key);
        assert_ne!(replaced.id, pushed.id);
        assert_eq!(replaced.document_id, initial_doc);
    }

    #[test]
    fn push_state_and_replace_state_cross_origin_return_security_error() {
        let mut hist = SessionHistory::new("https://app.example.com/home").unwrap();
        assert!(matches!(
            hist.push_state(HistoryState::Null, Some("https://evil.example.org/phish")),
            Err(NavError::SecurityError { .. })
        ));
        assert!(matches!(
            hist.push_state(HistoryState::Null, Some("http://app.example.com/home")),
            Err(NavError::SecurityError { .. })
        ));
        assert!(matches!(
            hist.replace_state(HistoryState::Null, Some("https://app.example.com:8443/home")),
            Err(NavError::SecurityError { .. })
        ));
        assert!(matches!(
            hist.push_state(HistoryState::Null, Some("//other.example.com/x")),
            Err(NavError::SecurityError { .. })
        ));
        assert_eq!(hist.len(), 1);
        assert_eq!(hist.current().url, "https://app.example.com/home");
    }

    #[test]
    fn push_state_truncates_forward_history_entries() {
        let mut hist = SessionHistory::new("https://spa.test/a").unwrap();
        hist.push_state(HistoryState::Int(1), Some("/b")).unwrap();
        hist.push_state(HistoryState::Int(2), Some("/c")).unwrap();
        hist.push_state(HistoryState::Int(3), Some("/d")).unwrap();
        assert_eq!(hist.len(), 4);

        let out = hist.go(-2).unwrap();
        assert_eq!(out.to_index, 1);
        assert!(hist.can_go_back());
        assert!(hist.can_go_forward());

        hist.push_state(HistoryState::Int(99), Some("/e")).unwrap();
        assert_eq!(hist.len(), 3);
        assert!(!hist.can_go_forward());
        assert_eq!(hist.entries()[2].url, "https://spa.test/e");
    }

    #[test]
    fn back_forward_go_emit_popstate_and_hashchange_events() {
        let mut hist = SessionHistory::new("https://docs.test/guide").unwrap();
        hist.push_state(HistoryState::Text(String::from("intro")), Some("#intro")).unwrap();
        hist.push_state(HistoryState::Text(String::from("api")), Some("#api")).unwrap();
        hist.push_state(HistoryState::Text(String::from("faq")), Some("/faq")).unwrap();

        let t1 = hist.back().unwrap();
        assert!(t1.popstate.is_some());
        assert!(t1.hashchange.is_none());

        let t2 = hist.back().unwrap();
        assert_eq!(t2.popstate.as_ref().unwrap().state, HistoryState::Text(String::from("intro")));
        let hc = t2.hashchange.as_ref().unwrap();
        assert_eq!(hc.old_hash, "#api");
        assert_eq!(hc.new_hash, "#intro");

        let t3 = hist.forward().unwrap();
        assert_eq!(t3.hashchange.as_ref().unwrap().new_hash, "#api");

        assert!(hist.go(10).is_none());
        assert!(hist.go(-10).is_none());
        assert!(hist.go(0).is_none());

        let events = hist.drain_events();
        assert_eq!(events.len(), 5);
        assert!(matches!(events[0], HistoryEvent::PopState(_)));
        assert!(matches!(events[1], HistoryEvent::PopState(_)));
        assert!(matches!(events[2], HistoryEvent::HashChange(_)));
        assert!(matches!(events[3], HistoryEvent::PopState(_)));
        assert!(matches!(events[4], HistoryEvent::HashChange(_)));
    }

    #[test]
    fn navigation_api_intercept_performs_spa_soft_navigation() {
        let mut nav = NavigationController::new("https://spa.example.com/").unwrap();
        let initial_doc = nav.current_entry().document_id;

        let outcome = nav
            .navigate(
                "/products/42",
                NavigateOptions {
                    state: HistoryState::Json(String::from("{\"id\":42}")),
                    history: HistoryBehavior::Push,
                    info: Some(String::from("card-click")),
                    user_initiated: true,
                },
                |ev| {
                    assert_eq!(ev.navigation_type, NavigationType::Push);
                    assert!(ev.can_intercept);
                    assert!(ev.user_initiated);
                    assert_eq!(ev.info.as_deref(), Some("card-click"));
                    ev.intercept().unwrap();
                },
            )
            .unwrap();

        match outcome {
            NavigationOutcome::SoftNavigation { entry, navigation_type, .. } => {
                assert_eq!(navigation_type, NavigationType::Push);
                assert_eq!(entry.url, "https://spa.example.com/products/42");
                assert_eq!(entry.document_id, initial_doc);
            }
            other => panic!("expected SoftNavigation, got {:?}", other),
        }
    }

    #[test]
    fn navigation_api_prevent_default_cancels_without_mutating_history() {
        let mut nav = NavigationController::new("https://spa.example.com/editor").unwrap();
        let before = nav.current_entry().clone();

        let outcome = nav
            .navigate("/leave", NavigateOptions::default(), |ev| {
                assert!(ev.prevent_default());
                assert!(matches!(ev.intercept(), Err(NavError::InvalidStateError(_))));
            })
            .unwrap();

        assert_eq!(outcome, NavigationOutcome::Cancelled);
        assert_eq!(nav.entries().len(), 1);
        assert_eq!(nav.current_entry(), &before);
    }

    #[test]
    fn navigation_api_cross_origin_cannot_intercept() {
        let mut nav = NavigationController::new("https://site-a.test/page").unwrap();
        let initial_doc = nav.current_entry().document_id;

        let outcome = nav
            .navigate("https://site-b.test/landing", NavigateOptions::default(), |ev| {
                assert!(!ev.can_intercept);
                assert!(matches!(ev.intercept(), Err(NavError::SecurityError { .. })));
            })
            .unwrap();

        match outcome {
            NavigationOutcome::FullDocumentNavigation { entry, restored_from_bfcache, .. } => {
                assert_eq!(entry.url, "https://site-b.test/landing");
                assert_ne!(entry.document_id, initial_doc);
                assert!(!restored_from_bfcache);
            }
            other => panic!("expected FullDocumentNavigation, got {:?}", other),
        }
    }

    #[test]
    fn scroll_restoration_auto_vs_manual() {
        let mut nav = NavigationController::new("https://blog.test/feed").unwrap();
        nav.update_scroll(0.0, 1280.5);
        nav.navigate("/article/1", NavigateOptions::default(), |ev| ev.intercept().unwrap()).unwrap();
        nav.update_scroll(12.0, 400.0);

        match nav.back(|_| {}).unwrap().unwrap() {
            NavigationOutcome::SoftNavigation { restored_scroll, .. } => {
                assert_eq!(restored_scroll, Some(ScrollPosition::new(0.0, 1280.5)));
            }
            other => panic!("expected SoftNavigation, got {:?}", other),
        }

        nav.set_scroll_restoration(ScrollRestoration::Manual);
        match nav.forward(|_| {}).unwrap().unwrap() {
            NavigationOutcome::SoftNavigation { restored_scroll, entry, .. } => {
                assert_eq!(restored_scroll, None);
                assert_eq!(entry.scroll_position, ScrollPosition::new(12.0, 400.0));
            }
            other => panic!("expected SoftNavigation, got {:?}", other),
        }
    }

    #[test]
    fn bfcache_eligibility_blocks_no_store_websocket_webrtc_and_unload() {
        assert_eq!(BfCache::evaluate_eligibility(&BfCacheSignals::clean()), BfCacheEligibility::Eligible);

        let no_store_sig = BfCacheSignals::from_cache_control("private, max-age=0, No-Store");
        assert_eq!(
            BfCache::evaluate_eligibility(&no_store_sig),
            BfCacheEligibility::Blocked(vec![BfCacheBlockReason::CacheControlNoStore])
        );

        let dirty = BfCacheSignals {
            cache_control_no_store: false,
            open_websocket_count: 1,
            open_webrtc_count: 2,
            has_unload_listener: true,
            is_http_or_https: true,
        };
        assert_eq!(
            BfCache::evaluate_eligibility(&dirty).reasons(),
            &[
                BfCacheBlockReason::ActiveWebSocket,
                BfCacheBlockReason::ActiveWebRtc,
                BfCacheBlockReason::UnloadListener,
            ]
        );

        let mut cache = BfCache::new();
        let snap = BfCacheSnapshot::new(1, 1, "https://bank.test/account", vec![1, 2, 3], ScrollPosition::ZERO);
        assert!(cache.store(snap, &no_store_sig).is_err());
        assert!(cache.is_empty());
        assert_eq!(cache.stats().blocked_stores, 1);
    }

    #[test]
    fn bfcache_instant_restore_on_back_navigation() {
        let mut nav = NavigationController::new("https://news.test/front").unwrap();
        nav.update_scroll(0.0, 640.0);
        assert!(nav.cache_current_page(b"frozen-dom-front".to_vec(), &BfCacheSignals::clean()).unwrap().is_empty());

        let nav2 = nav.navigate("/story/99", NavigateOptions::default(), |_| {}).unwrap();
        assert!(matches!(nav2, NavigationOutcome::FullDocumentNavigation { restored_from_bfcache: false, .. }));

        match nav.back(|_| {}).unwrap().unwrap() {
            NavigationOutcome::FullDocumentNavigation {
                entry,
                restored_from_bfcache,
                bfcache_snapshot,
                restored_scroll,
                ..
            } => {
                assert!(restored_from_bfcache);
                assert_eq!(entry.url, "https://news.test/front");
                assert_eq!(bfcache_snapshot.unwrap().state_bytes, b"frozen-dom-front");
                assert_eq!(restored_scroll, Some(ScrollPosition::new(0.0, 640.0)));
            }
            other => panic!("expected BFCache restore, got {:?}", other),
        }
        assert_eq!(nav.bfcache().stats().hits, 1);
        assert!(nav.bfcache().is_empty());
    }

    #[test]
    fn bfcache_lru_eviction_on_capacity_and_memory_pressure() {
        let mut cache = BfCache::with_limits(3, 1024);
        let clean = BfCacheSignals::clean();

        for id in 1..=3u64 {
            let snap = BfCacheSnapshot::new(id, id, format!("https://site.test/{}", id), vec![0u8; 200], ScrollPosition::ZERO);
            assert!(cache.store(snap, &clean).unwrap().is_empty());
        }
        assert!(cache.peek_mut_touch(1).is_some());

        let snap4 = BfCacheSnapshot::new(4, 4, "https://site.test/4", vec![0u8; 200], ScrollPosition::ZERO);
        assert_eq!(cache.store(snap4, &clean).unwrap(), vec![2]);
        assert!(!cache.contains(2));

        assert_eq!(cache.evict_under_memory_pressure(250), vec![3, 1]);
        assert_eq!(cache.len(), 1);
        assert!(cache.contains(4));
        assert_eq!(cache.stats().evictions, 3);
    }

    #[test]
    fn navigation_traverse_to_and_reload_behavior() {
        let mut nav = NavigationController::new("https://app.test/step1").unwrap();
        let key1 = nav.current_entry().key;

        nav.navigate("/step2", NavigateOptions::default(), |ev| ev.intercept().unwrap()).unwrap();
        nav.navigate("/step3", NavigateOptions::default(), |ev| ev.intercept().unwrap()).unwrap();
        let key3 = nav.current_entry().key;

        let jumped = nav.traverse_to(key1, |ev| {
            assert_eq!(ev.navigation_type, NavigationType::Traverse);
            assert_eq!(ev.destination.key, Some(key1));
        }).unwrap();
        assert!(matches!(jumped, NavigationOutcome::SoftNavigation { .. }));
        assert!(matches!(nav.traverse_to(9999, |_| {}), Err(NavError::EntryNotFound(9999))));

        let doc_before = nav.current_entry().document_id;
        let reloaded = nav
            .reload(
                NavigateOptions { state: HistoryState::Bool(true), ..NavigateOptions::default() },
                |ev| {
                    assert_eq!(ev.navigation_type, NavigationType::Reload);
                    ev.intercept().unwrap();
                },
            )
            .unwrap();
        match reloaded {
            NavigationOutcome::SoftNavigation { entry, .. } => {
                assert_eq!(entry.key, key1);
                assert_eq!(entry.document_id, doc_before);
                assert_eq!(entry.state, HistoryState::Bool(true));
            }
            other => panic!("expected SoftNavigation, got {:?}", other),
        }

        assert!(matches!(nav.traverse_to(key3, |_| {}).unwrap(), NavigationOutcome::SoftNavigation { .. }));
        assert_eq!(nav.current_entry().url, "https://app.test/step3");
    }

    #[test]
    fn url_resolution_handles_dot_segments_query_and_hash() {
        let base = ParsedUrl::parse_absolute("https://example.com/a/b/c?x=1#old").unwrap();
        assert_eq!(base.resolve("../d/./e?y=2#new").unwrap().serialize(), "https://example.com/a/d/e?y=2#new");

        let hash_only = base.resolve("#section-3").unwrap();
        assert_eq!(hash_only.serialize(), "https://example.com/a/b/c?x=1#section-3");
        assert!(base.is_hash_only_change(&hash_only));

        let query_only = base.resolve("?page=2").unwrap();
        assert_eq!(query_only.serialize(), "https://example.com/a/b/c?page=2");
        assert!(!base.is_hash_only_change(&query_only));

        let proto_rel = base.resolve("//cdn.example.com/app.js").unwrap();
        assert!(!base.origin.is_same_origin(&proto_rel.origin));
    }
}
