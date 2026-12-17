// SPDX-License-Identifier: GPL-3.0-only
//! Leeloo Multipass (`passport.xirtus.com`) SSO & Shibari Session Verifier.
//!
//! Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) implementation of [`ShibariVerifier`]
//! for `sex-edge`:
//! - Validates stateless HMAC-SHA256 signed Multipass session cookies/headers
//!   (`multipass_session=<token>`, `X-Multipass-Session`, `X-Shibari-Token`, `Authorization: Bearer`).
//! - Validates scoped per-device app tokens for native/third-party clients
//!   (Jellyfin, Subsonic, Immich, S3, WebDAV) stored as SHA-256 digests with constant-time compare.
//! - Validates expiring, usage-bounded guest-pass links (`?guest_pass=...` or `X-Guest-Pass`).
//! - Enforces policy, role (`Admin`, `Member`, `Service`, `Guest`), and scope checks.

use crate::router::{HttpRequest, ShibariVerifier};
use crate::util::{base64url_decode, base64url_encode};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use sex_http::tls13_trust_hsts::{ct_eq, hmac_sha256, sha256};

/// Default Leeloo Multipass issuer domain.
pub const DEFAULT_MULTIPASS_ISSUER: &str = "passport.xirtus.com";

/// Cookie name used by Leeloo Multipass SSO sessions.
pub const MULTIPASS_SESSION_COOKIE: &str = "multipass_session";

/// Alternate Shibari session cookie name.
pub const SHIBARI_SESSION_COOKIE: &str = "shibari_session";

/// Token prefixes distinguishing the three Multipass credential classes.
pub const SESSION_TOKEN_PREFIX: &str = "mp_sess.";
pub const APP_TOKEN_PREFIX: &str = "mp_app_";
pub const GUEST_PASS_PREFIX: &str = "mp_guest_";

/// Role assigned to a Multipass principal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MultipassRole {
    Guest,
    Service,
    Member,
    Admin,
}

impl MultipassRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Guest => "guest",
            Self::Service => "service",
            Self::Member => "member",
            Self::Admin => "admin",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "admin" => Some(Self::Admin),
            "member" | "user" => Some(Self::Member),
            "service" | "app" => Some(Self::Service),
            "guest" => Some(Self::Guest),
            _ => None,
        }
    }
}

/// Client application class for scoped per-device app tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AppClientKind {
    Jellyfin,
    Subsonic,
    Immich,
    S3,
    Dav,
    Custom(String),
}

impl AppClientKind {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Jellyfin => "jellyfin",
            Self::Subsonic => "subsonic",
            Self::Immich => "immich",
            Self::S3 => "s3",
            Self::Dav => "dav",
            Self::Custom(s) => s.as_str(),
        }
    }

    /// Default scope string granted to this client kind when none is explicitly provided.
    pub fn default_scope(&self) -> String {
        format!("app:{}", self.as_str())
    }
}

/// Decoded and verified Multipass credential claims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultipassClaims {
    pub issuer: String,
    pub session_id: String,
    pub subject: String,
    pub role: MultipassRole,
    pub policy: String,
    pub scopes: Vec<String>,
    pub device_id: Option<String>,
    pub app: Option<AppClientKind>,
    pub expires_at_ms: u64,
    pub is_guest_pass: bool,
}

impl MultipassClaims {
    /// Checks whether these claims satisfy `(policy, required_scope)`.
    ///
    /// - `policy` must match exactly or be `"*"` (wildcard policy on Admin sessions).
    /// - If `required_scope` is `Some(req)`, either `scopes` contains `"*"` or `req` (or a
    ///   prefix wildcard `foo:*`), or `req` starts with `"role:"` matching a minimum role level
    ///   (`role:admin`, `role:member`, `role:service`, `role:guest`).
    pub fn satisfies(&self, policy: &str, required_scope: Option<&str>) -> bool {
        if self.policy != policy && !(self.role == MultipassRole::Admin && self.policy == "*") {
            return false;
        }
        let Some(req) = required_scope else {
            return true;
        };
        if let Some(role_req) = req.strip_prefix("role:") {
            if let Some(min_role) = MultipassRole::parse(role_req) {
                return self.role >= min_role;
            }
            return false;
        }
        self.scopes
            .iter()
            .any(|s| s == "*" || s == req || scope_prefix_matches(s, req))
    }
}

fn scope_prefix_matches(granted: &str, required: &str) -> bool {
    if let Some(prefix) = granted.strip_suffix(":*") {
        required == prefix
            || (required.starts_with(prefix) && required.as_bytes().get(prefix.len()) == Some(&b':'))
    } else {
        false
    }
}

/// Stored metadata for a scoped per-device application token (secret stored as SHA-256 digest).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppTokenRecord {
    pub token_id: String,
    pub token_sha256: [u8; 32],
    pub user: String,
    pub device_id: String,
    pub app: AppClientKind,
    pub policy: String,
    pub scopes: Vec<String>,
    /// Optional expiry timestamp in epoch ms (`None` = non-expiring until revoked).
    pub expires_at_ms: Option<u64>,
    pub revoked: bool,
}

/// Expiring guest-pass share link record.
#[derive(Debug)]
pub struct GuestPassRecord {
    pub pass_id: String,
    pub token_sha256: [u8; 32],
    pub issuer_user: String,
    pub policy: String,
    pub scopes: Vec<String>,
    pub expires_at_ms: u64,
    /// Optional maximum number of successful verifications (`None` = unlimited until expiry).
    pub max_uses: Option<u32>,
    uses: AtomicU32,
    pub revoked: bool,
}

impl GuestPassRecord {
    pub fn uses(&self) -> u32 {
        self.uses.load(Ordering::Relaxed)
    }
}

/// Production Leeloo Multipass (`passport.xirtus.com`) verifier implementing [`ShibariVerifier`].
///
/// Supports three credential flows in one `#![no_std]` engine:
/// 1. Signed Multipass SSO sessions (`mp_sess.<b64url_claims>.<hmac_hex>`) from cookies or headers.
/// 2. Scoped per-device app tokens (`mp_app_<id>.<secret>`) for Jellyfin/Subsonic/Immich/S3/DAV.
/// 3. Expiring guest-pass links (`mp_guest_<id>.<secret>`) with optional use-count caps.
pub struct MultipassShibariVerifier {
    issuer: String,
    signing_key: Vec<u8>,
    now_ms: AtomicU64,
    revoked_sessions: BTreeSet<String>,
    app_tokens: BTreeMap<String, AppTokenRecord>,
    guest_passes: BTreeMap<String, GuestPassRecord>,
    next_seq: AtomicU64,
}

impl MultipassShibariVerifier {
    /// Creates a new verifier bound to `issuer` (typically [`DEFAULT_MULTIPASS_ISSUER`])
    /// and HMAC-SHA256 `signing_key`.
    pub fn new(issuer: impl Into<String>, signing_key: impl Into<Vec<u8>>) -> Self {
        Self {
            issuer: issuer.into(),
            signing_key: signing_key.into(),
            now_ms: AtomicU64::new(0),
            revoked_sessions: BTreeSet::new(),
            app_tokens: BTreeMap::new(),
            guest_passes: BTreeMap::new(),
            next_seq: AtomicU64::new(1),
        }
    }

    /// Creates a verifier with the default `passport.xirtus.com` issuer.
    pub fn for_passport_xirtus(signing_key: impl Into<Vec<u8>>) -> Self {
        Self::new(DEFAULT_MULTIPASS_ISSUER, signing_key)
    }

    pub fn issuer(&self) -> &str {
        &self.issuer
    }

    /// Updates the verifier's current wall-clock timestamp (ms) used by [`ShibariVerifier::verify`].
    pub fn set_now_ms(&self, now_ms: u64) {
        self.now_ms.store(now_ms, Ordering::Relaxed);
    }

    pub fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Relaxed)
    }

    /// Mints a signed Multipass SSO session token (`mp_sess.<b64url>.<hmac_hex>`).
    ///
    /// Wire payload format (pipe-delimited before base64url):
    /// `iss|sid|sub|role|policy|scope1,scope2|exp_ms`
    pub fn mint_session(
        &self,
        session_id: &str,
        subject: &str,
        role: MultipassRole,
        policy: &str,
        scopes: &[&str],
        expires_at_ms: u64,
    ) -> String {
        let scopes_csv = scopes.join(",");
        let raw = format!(
            "{}|{}|{}|{}|{}|{}|{}",
            self.issuer,
            session_id,
            subject,
            role.as_str(),
            policy,
            scopes_csv,
            expires_at_ms
        );
        let b64 = base64url_encode(raw.as_bytes());
        let mac = hmac_sha256(&self.signing_key, b64.as_bytes());
        let mac_hex = encode_hex(&mac);
        format!("{SESSION_TOKEN_PREFIX}{b64}.{mac_hex}")
    }

    /// Revokes a previously minted session by `session_id`.
    pub fn revoke_session(&mut self, session_id: impl Into<String>) {
        self.revoked_sessions.insert(session_id.into());
    }

    /// Issues and stores a scoped per-device app token (returns `(token_id, raw_token)` once).
    #[allow(clippy::too_many_arguments)]
    pub fn issue_app_token(
        &mut self,
        user: impl Into<String>,
        device_id: impl Into<String>,
        app: AppClientKind,
        policy: impl Into<String>,
        scopes: Vec<String>,
        expires_at_ms: Option<u64>,
    ) -> (String, String) {
        let user = user.into();
        let device_id = device_id.into();
        let policy = policy.into();
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let token_id = format!("{}-{}-{seq}", app.as_str(), sanitize_id(&device_id));
        let seed = format!(
            "app|{}|{}|{}|{}|{}",
            self.issuer, user, device_id, token_id, seq
        );
        let secret_bytes = hmac_sha256(&self.signing_key, seed.as_bytes());
        let secret = base64url_encode(&secret_bytes[..24]);
        let raw_token = format!("{APP_TOKEN_PREFIX}{token_id}.{secret}");
        let digest = sha256(raw_token.as_bytes());

        let effective_scopes = if scopes.is_empty() {
            vec![app.default_scope()]
        } else {
            scopes
        };

        self.app_tokens.insert(
            token_id.clone(),
            AppTokenRecord {
                token_id: token_id.clone(),
                token_sha256: digest,
                user,
                device_id,
                app,
                policy,
                scopes: effective_scopes,
                expires_at_ms,
                revoked: false,
            },
        );
        (token_id, raw_token)
    }

    /// Revokes a per-device app token by `token_id`.
    pub fn revoke_app_token(&mut self, token_id: &str) -> bool {
        if let Some(rec) = self.app_tokens.get_mut(token_id) {
            rec.revoked = true;
            true
        } else {
            false
        }
    }

    /// Lists all registered app tokens (metadata only; raw secrets are never stored).
    pub fn app_tokens(&self) -> Vec<&AppTokenRecord> {
        self.app_tokens.values().collect()
    }

    /// Issues an expiring guest-pass link token (`mp_guest_<id>.<secret>`).
    pub fn issue_guest_pass(
        &mut self,
        issuer_user: impl Into<String>,
        policy: impl Into<String>,
        scopes: Vec<String>,
        expires_at_ms: u64,
        max_uses: Option<u32>,
    ) -> (String, String) {
        let issuer_user = issuer_user.into();
        let policy = policy.into();
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let pass_id = format!("gp{seq}");
        let seed = format!(
            "guest|{}|{}|{}|{}|{}",
            self.issuer, issuer_user, policy, expires_at_ms, seq
        );
        let secret_bytes = hmac_sha256(&self.signing_key, seed.as_bytes());
        let secret = base64url_encode(&secret_bytes[..24]);
        let raw_token = format!("{GUEST_PASS_PREFIX}{pass_id}.{secret}");
        let digest = sha256(raw_token.as_bytes());

        self.guest_passes.insert(
            pass_id.clone(),
            GuestPassRecord {
                pass_id: pass_id.clone(),
                token_sha256: digest,
                issuer_user,
                policy,
                scopes,
                expires_at_ms,
                max_uses,
                uses: AtomicU32::new(0),
                revoked: false,
            },
        );
        (pass_id, raw_token)
    }

    /// Revokes an active guest pass by `pass_id`.
    pub fn revoke_guest_pass(&mut self, pass_id: &str) -> bool {
        if let Some(gp) = self.guest_passes.get_mut(pass_id) {
            gp.revoked = true;
            true
        } else {
            false
        }
    }

    /// Reclaims expired guest passes and expired app tokens.
    pub fn gc_expired(&mut self, now_ms: u64) -> usize {
        let before = self.guest_passes.len() + self.app_tokens.len();
        self.guest_passes
            .retain(|_, gp| !gp.revoked && gp.expires_at_ms > now_ms);
        self.app_tokens.retain(|_, tok| {
            !tok.revoked && tok.expires_at_ms.is_none_or(|exp| exp > now_ms)
        });
        before.saturating_sub(self.guest_passes.len() + self.app_tokens.len())
    }

    /// Inspects and validates `token` at `now_ms` without incrementing guest-pass usage counters.
    pub fn inspect_token(&self, token: &str, now_ms: u64) -> Option<MultipassClaims> {
        let tok = token.trim();
        if let Some(rest) = tok.strip_prefix(SESSION_TOKEN_PREFIX) {
            return self.verify_session_token(rest, now_ms);
        }
        if let Some(rest) = tok.strip_prefix(APP_TOKEN_PREFIX) {
            return self.verify_app_token(tok, rest, now_ms);
        }
        if let Some(rest) = tok.strip_prefix(GUEST_PASS_PREFIX) {
            return self.verify_guest_pass(tok, rest, now_ms, false);
        }
        None
    }

    /// Verifies `token` against `(policy, required_scope)` at an explicit `now_ms`.
    /// Increments guest-pass usage counter when a guest pass is successfully accepted.
    pub fn verify_at(
        &self,
        policy: &str,
        required_scope: Option<&str>,
        token: &str,
        now_ms: u64,
    ) -> bool {
        let tok = token.trim();
        if let Some(rest) = tok.strip_prefix(SESSION_TOKEN_PREFIX) {
            return self
                .verify_session_token(rest, now_ms)
                .is_some_and(|c| c.satisfies(policy, required_scope));
        }
        if let Some(rest) = tok.strip_prefix(APP_TOKEN_PREFIX) {
            return self
                .verify_app_token(tok, rest, now_ms)
                .is_some_and(|c| c.satisfies(policy, required_scope));
        }
        if let Some(rest) = tok.strip_prefix(GUEST_PASS_PREFIX) {
            let Some(claims) = self.verify_guest_pass(tok, rest, now_ms, false) else {
                return false;
            };
            if !claims.satisfies(policy, required_scope) {
                return false;
            }
            return self.verify_guest_pass(tok, rest, now_ms, true).is_some();
        }
        false
    }

    fn verify_session_token(&self, rest: &str, now_ms: u64) -> Option<MultipassClaims> {
        let (b64_payload, mac_hex) = rest.split_once('.')?;
        let provided_mac = decode_hex_32(mac_hex)?;
        let expected_mac = hmac_sha256(&self.signing_key, b64_payload.as_bytes());
        if !ct_eq(&provided_mac, &expected_mac) {
            return None;
        }
        let payload_bytes = base64url_decode(b64_payload)?;
        let payload = core::str::from_utf8(&payload_bytes).ok()?;
        let mut parts = payload.split('|');
        let issuer = parts.next()?;
        let session_id = parts.next()?;
        let subject = parts.next()?;
        let role_str = parts.next()?;
        let policy = parts.next()?;
        let scopes_csv = parts.next()?;
        let exp_str = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        if issuer != self.issuer {
            return None;
        }
        if self.revoked_sessions.contains(session_id) {
            return None;
        }
        let expires_at_ms: u64 = exp_str.parse().ok()?;
        if now_ms >= expires_at_ms {
            return None;
        }
        let role = MultipassRole::parse(role_str)?;
        let scopes: Vec<String> = scopes_csv
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();

        Some(MultipassClaims {
            issuer: issuer.to_string(),
            session_id: session_id.to_string(),
            subject: subject.to_string(),
            role,
            policy: policy.to_string(),
            scopes,
            device_id: None,
            app: None,
            expires_at_ms,
            is_guest_pass: false,
        })
    }

    fn verify_app_token(
        &self,
        full_token: &str,
        rest: &str,
        now_ms: u64,
    ) -> Option<MultipassClaims> {
        let (token_id, _secret) = rest.split_once('.')?;
        let rec = self.app_tokens.get(token_id)?;
        if rec.revoked {
            return None;
        }
        if let Some(exp) = rec.expires_at_ms {
            if now_ms >= exp {
                return None;
            }
        }
        let digest = sha256(full_token.as_bytes());
        if !ct_eq(&digest, &rec.token_sha256) {
            return None;
        }
        Some(MultipassClaims {
            issuer: self.issuer.clone(),
            session_id: rec.token_id.clone(),
            subject: rec.user.clone(),
            role: MultipassRole::Service,
            policy: rec.policy.clone(),
            scopes: rec.scopes.clone(),
            device_id: Some(rec.device_id.clone()),
            app: Some(rec.app.clone()),
            expires_at_ms: rec.expires_at_ms.unwrap_or(u64::MAX),
            is_guest_pass: false,
        })
    }

    fn verify_guest_pass(
        &self,
        full_token: &str,
        rest: &str,
        now_ms: u64,
        consume: bool,
    ) -> Option<MultipassClaims> {
        let (pass_id, _secret) = rest.split_once('.')?;
        let gp = self.guest_passes.get(pass_id)?;
        if gp.revoked || now_ms >= gp.expires_at_ms {
            return None;
        }
        let digest = sha256(full_token.as_bytes());
        if !ct_eq(&digest, &gp.token_sha256) {
            return None;
        }
        if let Some(max) = gp.max_uses {
            if consume {
                let prev = gp.uses.fetch_add(1, Ordering::AcqRel);
                if prev >= max {
                    gp.uses.fetch_sub(1, Ordering::Relaxed);
                    return None;
                }
            } else if gp.uses.load(Ordering::Acquire) >= max {
                return None;
            }
        } else if consume {
            gp.uses.fetch_add(1, Ordering::Relaxed);
        }
        Some(MultipassClaims {
            issuer: self.issuer.clone(),
            session_id: gp.pass_id.clone(),
            subject: format!("guest:{}", gp.issuer_user),
            role: MultipassRole::Guest,
            policy: gp.policy.clone(),
            scopes: gp.scopes.clone(),
            device_id: None,
            app: None,
            expires_at_ms: gp.expires_at_ms,
            is_guest_pass: true,
        })
    }
}

impl ShibariVerifier for MultipassShibariVerifier {
    fn verify(&self, policy: &str, required_scope: Option<&str>, token: &str) -> bool {
        self.verify_at(policy, required_scope, token, self.now_ms())
    }
}

/// Extracts a Multipass / Shibari credential from an incoming [`HttpRequest`].
///
/// Lookup order:
/// 1. `X-Shibari-Token` header
/// 2. `X-Multipass-Session` / `X-Multipass-Token` / `X-Guest-Pass` headers
/// 3. `X-MediaBrowser-Token` / `X-Emby-Token` / `X-Api-Key` (Jellyfin / Immich clients)
/// 4. `Authorization: Shibari <tok>` or `Authorization: Bearer <tok>`
/// 5. `Cookie: multipass_session=<tok>` or `shibari_session=<tok>`
/// 6. Query parameters `?guest_pass=<tok>` or `?api_key=<tok>` or `?token=<tok>`
pub fn extract_request_credential(req: &HttpRequest) -> Option<&str> {
    if let Some(v) = req.header("X-Shibari-Token") {
        let t = v.trim();
        if !t.is_empty() {
            return Some(t);
        }
    }
    for hdr in [
        "X-Multipass-Session",
        "X-Multipass-Token",
        "X-Guest-Pass",
        "X-MediaBrowser-Token",
        "X-Emby-Token",
        "X-Api-Key",
    ] {
        if let Some(v) = req.header(hdr) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    if let Some(auth) = req.header("Authorization") {
        if let Some(tok) = auth
            .strip_prefix("Shibari ")
            .or_else(|| auth.strip_prefix("Bearer "))
            .or_else(|| auth.strip_prefix("bearer "))
        {
            let t = tok.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    if let Some(cookie_hdr) = req.header("Cookie") {
        if let Some(val) = extract_cookie(cookie_hdr, MULTIPASS_SESSION_COOKIE)
            .or_else(|| extract_cookie(cookie_hdr, SHIBARI_SESSION_COOKIE))
        {
            return Some(val);
        }
    }
    if let Some((_, query)) = req.path.split_once('?') {
        for key in ["guest_pass", "api_key", "token"] {
            if let Some(val) = extract_query_param(query, key) {
                return Some(val);
            }
        }
    }
    None
}

/// Extracts a named cookie value from an HTTP `Cookie` header.
pub fn extract_cookie<'a>(cookie_header: &'a str, name: &str) -> Option<&'a str> {
    for part in cookie_header.split(';') {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim() == name {
                let val = v.trim().trim_matches('"');
                if !val.is_empty() {
                    return Some(val);
                }
            }
        }
    }
    None
}

/// Extracts a named query parameter value from a raw query string (after `?`).
pub fn extract_query_param<'a>(query: &'a str, name: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == name && !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

fn sanitize_id(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars().take(24) {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        }
    }
    if out.is_empty() {
        out.push_str("dev");
    }
    out
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn decode_hex_32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
