// SPDX-License-Identifier: GPL-3.0-only
//! OAuth 2.0 Authorization Code with PKCE (RFC 7636, S256) for mail accounts.
//!
//! Pure `#![no_std]` + `alloc`: generates code verifier, S256 challenge, and CSRF
//! state from caller-supplied entropy, builds provider authorization URLs (Google,
//! Microsoft, or custom), parses loopback/redirect callback URLs or pasted codes,
//! formats form-urlencoded token exchange/refresh bodies, and parses JSON token replies.

//! - Redirect modes supported on SexOS:
//!   - **loopback** (default): `http://127.0.0.1:48123/callback` (user signs in inside
//!     Kaleidoscope and pastes back the final redirect URL carrying `?code=...&state=...`).
//!   - **oob**: user copies the raw authorization code shown by the provider and pastes
//!     it directly when no query string / callback URL is available.
//! - **Client IDs**: never hardcoded in source; callers supply the configured OAuth2
//!   client ID (e.g. from `/data/valentine/oauth_clients.cfg` or Leeloo Keychain metadata).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;

/// Loopback redirect URI used for interactive browser sign-in (`loopback` mode).
pub const LOOPBACK_REDIRECT_URI: &str = "http://127.0.0.1:48123/callback";
/// Out-of-band / manual copy-paste redirect URI (`oob` mode).
pub const OOB_REDIRECT_URI: &str = "urn:ietf:wg:oauth:2.0:oob";
/// Upper bound on OAuth HTTP token responses to prevent OOM from hostile servers.
pub const MAX_OAUTH_RESPONSE_BYTES: usize = 1 << 20;
/// Upper bound on tokens loaded from a serialized `OAuthTokenStore`.
const MAX_OAUTH_TOKENS: usize = 256;

fn has_ctl(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OAuthProvider {
    pub id: &'static str,
    pub label: &'static str,
    pub auth_url: &'static str,
    pub token_url: &'static str,
    pub scope: &'static str,
    pub default_client_id: &'static str,
}

pub const GOOGLE_OAUTH: OAuthProvider = OAuthProvider {
    id: "google",
    label: "Google (Gmail)",
    auth_url: "https://accounts.google.com/o/oauth2/v2/auth",
    token_url: "https://oauth2.googleapis.com/token",
    scope: "https://mail.google.com/",
    default_client_id: "",
};

pub const MICROSOFT_OAUTH: OAuthProvider = OAuthProvider {
    id: "microsoft",
    label: "Microsoft (Outlook / Office 365)",
    auth_url: "https://login.microsoftonline.com/common/oauth2/v2.0/authorize",
    token_url: "https://login.microsoftonline.com/common/oauth2/v2.0/token",
    scope: "https://outlook.office.com/IMAP.AccessAsUser.All https://outlook.office.com/SMTP.Send offline_access",
    default_client_id: "",
};

pub fn provider_for_email(email: &str) -> Option<&'static OAuthProvider> {
    let domain = email.rsplit('@').next()?.trim().to_ascii_lowercase();
    match domain.as_str() {
        "gmail.com" | "googlemail.com" => Some(&GOOGLE_OAUTH),
        "outlook.com" | "hotmail.com" | "live.com" | "msn.com" => Some(&MICROSOFT_OAUTH),
        _ => None,
    }
}

/// Active PKCE authorization session.
#[derive(Clone, PartialEq, Eq)]
pub struct PkceSession {
    pub verifier: String,
    pub challenge: String,
    pub state: String,
    pub redirect_uri: String,
    pub client_id: String,
    pub auth_url: String,
    pub token_url: String,
    pub scope: String,
    pub login_hint: String,
}

impl core::fmt::Debug for PkceSession {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PkceSession")
            .field("verifier", &"[REDACTED]")
            .field("challenge", &self.challenge)
            .field("state", &self.state)
            .field("redirect_uri", &self.redirect_uri)
            .field("client_id", &self.client_id)
            .field("auth_url", &self.auth_url)
            .field("token_url", &self.token_url)
            .field("scope", &self.scope)
            .field("login_hint", &self.login_hint)
            .finish()
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct TokenResponse {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_in: Option<u64>,
    pub token_type: String,
}

impl core::fmt::Debug for TokenResponse {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TokenResponse")
            .field("access_token", &"[REDACTED]")
            .field("refresh_token", &self.refresh_token.as_ref().map(|_| "[REDACTED]"))
            .field("expires_in", &self.expires_in)
            .field("token_type", &self.token_type)
            .finish()
    }
}

/// Persisted OAuth2 token bundle for a single account (sealed inside Valentine's vault).
#[derive(Clone, PartialEq, Eq)]
pub struct StoredOAuthToken {
    pub account_id: String,
    pub token_url: String,
    pub client_id: String,
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_at_ms: u64,
}

impl core::fmt::Debug for StoredOAuthToken {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StoredOAuthToken")
            .field("account_id", &self.account_id)
            .field("token_url", &self.token_url)
            .field("client_id", &self.client_id)
            .field("access_token", &"[REDACTED]")
            .field("refresh_token", &self.refresh_token.as_ref().map(|_| "[REDACTED]"))
            .field("expires_at_ms", &self.expires_at_ms)
            .finish()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OAuthTokenStore {
    pub tokens: Vec<StoredOAuthToken>,
}

impl OAuthTokenStore {
    pub fn get(&self, account_id: &str) -> Option<&StoredOAuthToken> {
        self.tokens.iter().find(|t| t.account_id == account_id)
    }

    pub fn upsert(&mut self, mut tok: StoredOAuthToken) {
        if let Some(existing) = self.tokens.iter_mut().find(|t| t.account_id == tok.account_id) {
            if tok.refresh_token.is_none() {
                tok.refresh_token = existing.refresh_token.clone();
            }
            *existing = tok;
        } else {
            self.tokens.push(tok);
        }
    }

    /// True if the account has a refreshable token expiring within `60` seconds.
    pub fn needs_refresh(&self, account_id: &str, now_ms: u64) -> bool {
        let Some(tok) = self.get(account_id) else { return false };
        tok.refresh_token.is_some()
            && tok.expires_at_ms > 0
            && now_ms.saturating_add(60_000) >= tok.expires_at_ms
    }

    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for t in &self.tokens {
            out.push_str(&pct_encode(&t.account_id));
            out.push('\t');
            out.push_str(&pct_encode(&t.token_url));
            out.push('\t');
            out.push_str(&pct_encode(&t.client_id));
            out.push('\t');
            out.push_str(&pct_encode(&t.access_token));
            out.push('\t');
            out.push_str(&pct_encode(t.refresh_token.as_deref().unwrap_or("")));
            out.push('\t');
            out.push_str(&format!("{}", t.expires_at_ms));
            out.push('\n');
        }
        out
    }

    pub fn parse(text: &str) -> Self {
        let mut tokens = Vec::new();
        for line in text.lines() {
            if tokens.len() >= MAX_OAUTH_TOKENS {
                break;
            }
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 6 {
                continue;
            }
            let access_token = pct_decode(cols[3]);
            if access_token.is_empty() || has_ctl(&access_token) {
                continue;
            }
            let rt = pct_decode(cols[4]);
            if has_ctl(&rt) {
                continue;
            }
            let account_id = pct_decode(cols[0]);
            let token_url = pct_decode(cols[1]);
            let client_id = pct_decode(cols[2]);
            if has_ctl(&account_id) || has_ctl(&token_url) || has_ctl(&client_id) {
                continue;
            }
            tokens.push(StoredOAuthToken {
                account_id,
                token_url,
                client_id,
                access_token,
                refresh_token: if rt.is_empty() { None } else { Some(rt) },
                expires_at_ms: cols[5].parse::<u64>().unwrap_or(0),
            });
        }
        Self { tokens }
    }
}

/// Parses an HTTP/1.x response into its decoded body bytes (supporting `Transfer-Encoding: chunked`
/// and `Content-Length`). Preserves JSON OAuth error payloads for [`parse_token_response`].
pub fn parse_http_response(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.len() > MAX_OAUTH_RESPONSE_BYTES {
        return Err(String::from("HTTP response too large"));
    }
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| String::from("Malformed HTTP response (missing header separator)"))?;
    let head = core::str::from_utf8(&raw[..split])
        .map_err(|_| String::from("Invalid UTF-8 in HTTP headers"))?;
    let body = &raw[split + 4..];

    let mut lines = head.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| String::from("Empty HTTP status line"))?;
    let status_code = status_line
        .split_ascii_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);

    let mut is_chunked = false;
    let mut content_len: Option<usize> = None;
    for h in lines {
        let Some((name, val)) = h.split_once(':') else { continue };
        let key = name.trim();
        let val = val.trim();
        if key.eq_ignore_ascii_case("transfer-encoding") {
            if val
                .split(',')
                .any(|t| t.trim().eq_ignore_ascii_case("chunked"))
            {
                is_chunked = true;
            }
        } else if key.eq_ignore_ascii_case("content-length") {
            let parsed = val
                .parse::<usize>()
                .map_err(|_| String::from("Invalid Content-Length header"))?;
            if let Some(prev) = content_len {
                if prev != parsed {
                    return Err(String::from("Conflicting Content-Length headers"));
                }
            }
            content_len = Some(parsed);
        }
    }

    let decoded = if is_chunked {
        decode_chunked(body)?
    } else if let Some(len) = content_len {
        if len > MAX_OAUTH_RESPONSE_BYTES {
            return Err(String::from("HTTP Content-Length too large"));
        }
        if body.len() < len {
            return Err(String::from("Truncated HTTP response body"));
        }
        body[..len].to_vec()
    } else {
        body.to_vec()
    };

    if !(200..300).contains(&status_code) {
        let looks_json = core::str::from_utf8(&decoded)
            .is_ok_and(|s| s.trim_start().starts_with('{'));
        if !looks_json {
            return Err(format!("HTTP {status_code}"));
        }
    }
    Ok(decoded)
}

/// Decodes an HTTP/1.1 `Transfer-Encoding: chunked` body (RFC 9112 §7.1).
pub fn decode_chunked(mut body: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let crlf = body
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| String::from("Truncated HTTP chunk header"))?;
        let line = core::str::from_utf8(&body[..crlf])
            .map_err(|_| String::from("Invalid chunk size line"))?;
        let size_hex = line.split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("Invalid chunk hex size: {size_hex}"));
        }
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("Invalid chunk hex size: {size_hex}"))?;
        body = &body[crlf + 2..];
        if size == 0 {
            break;
        }
        let next_total = out
            .len()
            .checked_add(size)
            .ok_or_else(|| String::from("HTTP chunked body too large"))?;
        if next_total > MAX_OAUTH_RESPONSE_BYTES {
            return Err(String::from("HTTP chunked body too large"));
        }
        let needed = size
            .checked_add(2)
            .ok_or_else(|| String::from("Truncated or invalid HTTP chunk payload"))?;
        if body.len() < needed || &body[size..needed] != b"\r\n" {
            return Err(String::from("Truncated or invalid HTTP chunk payload"));
        }
        out.extend_from_slice(&body[..size]);
        body = &body[needed..];
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OAuthError {
    MissingClientId,
    MissingCode,
    StateMismatch,
    ProviderError { error: String, description: Option<String> },
    InvalidJson,
}

impl PkceSession {
    /// Creates a new PKCE session from 48 random bytes (`entropy[..32]` for verifier,
    /// `entropy[32..48]` for CSRF state). Refuses empty `client_id`.
    pub fn try_start(
        provider: &OAuthProvider,
        email: &str,
        redirect_uri: &str,
        client_id: Option<&str>,
        entropy: [u8; 48],
    ) -> Result<Self, OAuthError> {
        let cid = client_id
            .filter(|s| !s.trim().is_empty())
            .or_else(|| (!provider.default_client_id.trim().is_empty()).then_some(provider.default_client_id))
            .ok_or(OAuthError::MissingClientId)?
            .trim();
        if has_ctl(cid) || cid.contains('|') {
            return Err(OAuthError::MissingClientId);
        }
        let redirect_clean: String = redirect_uri.trim().chars().filter(|c| !c.is_control()).collect();
        let hint_clean: String = email.trim().chars().filter(|c| !c.is_control()).collect();
        let verifier = URL_SAFE_NO_PAD.encode(&entropy[..32]);
        let challenge = s256_challenge(&verifier);
        let state = URL_SAFE_NO_PAD.encode(&entropy[32..48]);
        Ok(Self {
            verifier,
            challenge,
            state,
            redirect_uri: redirect_clean,
            client_id: cid.into(),
            auth_url: provider.auth_url.into(),
            token_url: provider.token_url.into(),
            scope: provider.scope.into(),
            login_hint: hint_clean,
        })
    }

    /// Creates a new PKCE session; panics if `client_id` is absent. Prefer [`Self::try_start`].
    pub fn start(
        provider: &OAuthProvider,
        email: &str,
        redirect_uri: &str,
        client_id: Option<&str>,
        entropy: [u8; 48],
    ) -> Self {
        Self::try_start(provider, email, redirect_uri, client_id, entropy)
            .expect("OAuth client_id must be configured")
    }

    /// Builds the interactive browser authorization URL (RFC 7636 S256).
    pub fn authorization_url(&self) -> String {
        let sep = if self.auth_url.contains('?') { '&' } else { '?' };
        let mut out = format!(
            "{}{}response_type=code&client_id={}&redirect_uri={}&scope={}&state={}&code_challenge={}&code_challenge_method=S256",
            self.auth_url,
            sep,
            pct_encode(&self.client_id),
            pct_encode(&self.redirect_uri),
            pct_encode(&self.scope),
            pct_encode(&self.state),
            pct_encode(&self.challenge),
        );
        if !self.login_hint.is_empty() {
            out.push_str("&login_hint=");
            out.push_str(&pct_encode(&self.login_hint));
        }
        if self.auth_url.contains("accounts.google.com") {
            out.push_str("&access_type=offline&prompt=consent");
        }
        out
    }

    /// Parses either a full callback URL (`http://127.0.0.1:.../callback?code=...&state=...`)
    /// or a raw pasted authorization code (when no query string is present).
    /// When a callback URL or query string is supplied, a matching `state` parameter is required.
    pub fn extract_code(&self, pasted: &str) -> Result<String, OAuthError> {
        let trimmed = pasted.trim();
        if trimmed.is_empty() {
            return Err(OAuthError::MissingCode);
        }
        if !trimmed.contains("://") && !trimmed.contains('?') && !trimmed.contains('&') && !trimmed.contains('=') {
            if has_ctl(trimmed) {
                return Err(OAuthError::MissingCode);
            }
            return Ok(trimmed.to_string());
        }
        let query = trimmed
            .split('#')
            .next()
            .unwrap_or(trimmed)
            .split_once('?')
            .map(|(_, q)| q)
            .unwrap_or(trimmed);

        let mut code = None;
        let mut state = None;
        let mut err = None;
        let mut err_desc = None;
        for pair in query.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            let v = pct_decode(v);
            match k {
                "code" => code = Some(v),
                "state" => state = Some(v),
                "error" => err = Some(v),
                "error_description" => err_desc = Some(v),
                _ => {}
            }
        }
        if let Some(error) = err {
            return Err(OAuthError::ProviderError { error, description: err_desc });
        }
        let Some(got_state) = state else {
            return Err(OAuthError::StateMismatch);
        };
        if !ct_eq(got_state.as_bytes(), self.state.as_bytes()) {
            return Err(OAuthError::StateMismatch);
        }
        code.filter(|c| !c.is_empty() && !has_ctl(c)).ok_or(OAuthError::MissingCode)
    }

    /// Builds the `application/x-www-form-urlencoded` body for the authorization-code
    /// token exchange (`POST token_url`).
    pub fn token_exchange_body(&self, code: &str) -> String {
        format!(
            "grant_type=authorization_code&code={}&redirect_uri={}&client_id={}&code_verifier={}",
            pct_encode(code.trim()),
            pct_encode(&self.redirect_uri),
            pct_encode(&self.client_id),
            pct_encode(&self.verifier),
        )
    }

    /// Builds the `application/x-www-form-urlencoded` body for refreshing an access token.
    pub fn refresh_token_body(client_id: &str, refresh_token: &str) -> String {
        format!(
            "grant_type=refresh_token&refresh_token={}&client_id={}",
            pct_encode(refresh_token.trim()),
            pct_encode(client_id),
        )
    }

    /// Builds the form body for refreshing via Leeloo Keychain (`sexnet` fills
    /// `{{secret <refresh_entry> url}}` on the checked TLS wire so the refresh token
    /// never enters the application's request buffer).
    pub fn refresh_token_keychain_body(client_id: &str, refresh_entry: &str) -> String {
        let safe_entry: String = refresh_entry
            .bytes()
            .take(64)
            .filter(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            .map(|b| b as char)
            .collect();
        format!(
            "grant_type=refresh_token&refresh_token={{{{secret {} url}}}}&client_id={}",
            safe_entry,
            pct_encode(client_id),
        )
    }
}

/// Sanitized Leeloo Keychain entry name for an account's OAuth2 access token (`<= 64` bytes).
pub fn access_entry_name(account_id: &str) -> String {
    keychain_entry("valentine.oauth.access.", account_id)
}

/// Sanitized Leeloo Keychain entry name for an account's OAuth2 refresh token (`<= 64` bytes).
pub fn refresh_entry_name(account_id: &str) -> String {
    keychain_entry("valentine.oauth.refresh.", account_id)
}

fn keychain_entry(prefix: &str, account_id: &str) -> String {
    let mut s = String::from(prefix);
    for b in account_id.bytes() {
        if s.len() >= 64 {
            break;
        }
        let c = if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-') {
            b as char
        } else {
            '_'
        };
        s.push(c);
    }
    s
}

/// Extracts and validates the HTTPS host from an OAuth token URL
/// (`https://oauth2.googleapis.com/token` -> `oauth2.googleapis.com`).
/// Rejects userinfo (`@`), commas (keychain host-list delimiter), control characters,
/// whitespace, and invalid port numbers.
pub fn token_host(token_url: &str) -> Option<&str> {
    if has_ctl(token_url) || token_url.bytes().any(|b| b.is_ascii_whitespace()) {
        return None;
    }
    let rest = token_url.strip_prefix("https://")?;
    let authority = rest.split(['/', '?', '#']).next()?;
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    let host = match authority.split_once(':') {
        Some((h, port)) => {
            if port.is_empty()
                || !port.bytes().all(|b| b.is_ascii_digit())
                || port.parse::<u16>().ok().filter(|&p| p > 0).is_none()
            {
                return None;
            }
            h
        }
        None => authority,
    };
    if host.is_empty()
        || host.starts_with('.')
        || host.ends_with('.')
        || host.starts_with('-')
        || host.ends_with('-')
        || host.contains("..")
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
    {
        return None;
    }
    Some(host)
}

/// Non-secret OAuth2 metadata kept in memory / Leeloo Keychain `note` field (`<= 200` bytes).
/// Actual `access_token` and `refresh_token` secrets live **only** in Leeloo Keychain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OAuthMeta {
    pub account_id: String,
    pub token_url: String,
    pub client_id: String,
    pub expires_at_ms: u64,
    pub has_refresh: bool,
}

impl OAuthMeta {
    pub fn to_note(&self) -> String {
        let clean = |v: &str| -> String {
            v.chars().filter(|&c| !c.is_control() && c != '|').collect()
        };
        let mut s = format!(
            "{}|{}|{}|{}",
            self.expires_at_ms,
            self.has_refresh as u8,
            clean(&self.client_id),
            clean(&self.token_url)
        );
        if s.len() > 200 {
            let mut end = 200;
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            s.truncate(end);
        }
        s
    }

    pub fn from_note(account_id: &str, note: &str) -> Option<Self> {
        if has_ctl(note) {
            return None;
        }
        let mut p = note.splitn(4, '|');
        let expires_at_ms = p.next()?.parse::<u64>().ok()?;
        let has_refresh = p.next()? == "1";
        let client_id = p.next()?.to_string();
        let token_url = p.next()?.to_string();
        if client_id.is_empty() || token_url.is_empty() {
            return None;
        }
        Some(Self {
            account_id: account_id.into(),
            token_url,
            client_id,
            expires_at_ms,
            has_refresh,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OAuthMetaStore {
    pub accounts: Vec<OAuthMeta>,
}

impl OAuthMetaStore {
    pub fn get(&self, account_id: &str) -> Option<&OAuthMeta> {
        self.accounts.iter().find(|a| a.account_id == account_id)
    }

    pub fn upsert(&mut self, meta: OAuthMeta) {
        if let Some(cur) = self.accounts.iter_mut().find(|a| a.account_id == meta.account_id) {
            *cur = meta;
        } else {
            self.accounts.push(meta);
        }
    }

    pub fn needs_refresh(&self, account_id: &str, now_ms: u64) -> bool {
        let Some(m) = self.get(account_id) else { return false };
        m.has_refresh && m.expires_at_ms > 0 && now_ms.saturating_add(60_000) >= m.expires_at_ms
    }

    pub fn ids(&self) -> Vec<String> {
        self.accounts.iter().map(|a| a.account_id.clone()).collect()
    }
}

/// True if an IMAP/SMTP error indicates an expired/rejected XOAUTH2 bearer token.
pub fn is_xoauth2_auth_error(err: &crate::Error) -> bool {
    let crate::Error::Refused(msg) = err else { return false };
    let u = msg.to_ascii_uppercase();
    u.contains("AUTHENTICATIONFAILED")
        || u.contains("XOAUTH2")
        || u.contains("INVALID CREDENTIALS")
        || u.contains("BEARER")
        || msg.contains("\"401\"")
        || msg.contains("\"400\"")
}

/// Storage and HTTP transport interface for OAuth2 PKCE + refresh-token rotation
/// backed by Leeloo Keychain (`apps/valentine` on SexOS, in-memory Keychain in host tests).
pub trait OAuthVault {
    fn store_secret(&mut self, name: &str, hosts: &str, note: &str, value: &str) -> Result<(), String>;
    fn post_form(&mut self, url: &str, form_body: &str) -> Result<Vec<u8>, String>;
    fn post_form_secret(&mut self, url: &str, form_body: &str, secret_entry: &str) -> Result<Vec<u8>, String>;
}

/// Exchanges an authorization code or rotates a refresh token, persisting secrets ONLY
/// via `vault` (Leeloo Keychain) and returning only non-secret [`OAuthMeta`].
pub fn exchange_code_into_vault(
    vault: &mut dyn OAuthVault,
    account_id: &str,
    mail_hosts: &str,
    sess: &PkceSession,
    code: &str,
    now_ms: u64,
) -> Result<OAuthMeta, String> {
    let body = sess.token_exchange_body(code);
    let raw = vault.post_form(&sess.token_url, &body)?;
    let tok = parse_token_response(&raw).map_err(|e| format!("{e:?}"))?;
    persist_token_pair(
        vault,
        account_id,
        mail_hosts,
        &sess.token_url,
        &sess.client_id,
        tok,
        now_ms,
        false,
    )
}

/// Refreshes an expired/expiring access token using the Leeloo Keychain-stored
/// refresh token (`{{secret <refresh_entry> url}}`) and rotates both entries in Keychain.
pub fn refresh_into_vault(
    vault: &mut dyn OAuthVault,
    meta: &OAuthMeta,
    mail_hosts: &str,
    now_ms: u64,
) -> Result<OAuthMeta, String> {
    if !meta.has_refresh {
        return Err(String::from("No refresh token available"));
    }
    let refresh_entry = refresh_entry_name(&meta.account_id);
    let body = PkceSession::refresh_token_keychain_body(&meta.client_id, &refresh_entry);
    let raw = vault.post_form_secret(&meta.token_url, &body, &refresh_entry)?;
    let tok = parse_token_response(&raw).map_err(|e| format!("{e:?}"))?;
    persist_token_pair(
        vault,
        &meta.account_id,
        mail_hosts,
        &meta.token_url,
        &meta.client_id,
        tok,
        now_ms,
        meta.has_refresh,
    )
}

#[allow(clippy::too_many_arguments)]
fn persist_token_pair(
    vault: &mut dyn OAuthVault,
    account_id: &str,
    mail_hosts: &str,
    token_url: &str,
    client_id: &str,
    tok: TokenResponse,
    now_ms: u64,
    had_refresh: bool,
) -> Result<OAuthMeta, String> {
    let expires_at_ms = tok
        .expires_in
        .map(|s| now_ms.saturating_add(s.saturating_mul(1000)))
        .unwrap_or(0);
    let has_refresh = tok.refresh_token.is_some() || had_refresh;
    let meta = OAuthMeta {
        account_id: account_id.into(),
        token_url: token_url.into(),
        client_id: client_id.into(),
        expires_at_ms,
        has_refresh,
    };
    let note = meta.to_note();
    let access_entry = access_entry_name(account_id);
    vault.store_secret(&access_entry, mail_hosts, &note, &tok.access_token)?;
    if let Some(rt) = tok.refresh_token.as_deref() {
        let thost = token_host(token_url).ok_or_else(|| String::from("Invalid OAuth token URL"))?;
        let refresh_entry = refresh_entry_name(account_id);
        vault.store_secret(&refresh_entry, thost, &note, rt)?;
    }
    Ok(meta)
}

/// Migrates legacy `oauth.sealed` tokens into Leeloo Keychain via `put_secret`.
/// Returns `true` ONLY when every token (and any refresh token) was stored cleanly;
/// callers must NOT delete the legacy sealed file when this returns `false`.
pub fn migrate_legacy_tokens<F>(
    legacy: &OAuthTokenStore,
    store: &mut OAuthMetaStore,
    mut put_secret: F,
) -> bool
where
    F: FnMut(&str, &str, &str, &str) -> Result<(), String>,
{
    let mut all_ok = true;
    for tok in &legacy.tokens {
        let hosts = provider_for_email(&tok.account_id)
            .map(|p| {
                if p.id == "google" {
                    "imap.gmail.com,smtp.gmail.com"
                } else {
                    "outlook.office365.com,smtp-mail.outlook.com"
                }
            })
            .unwrap_or("localhost");
        let meta = OAuthMeta {
            account_id: tok.account_id.clone(),
            token_url: tok.token_url.clone(),
            client_id: tok.client_id.clone(),
            expires_at_ms: tok.expires_at_ms,
            has_refresh: tok.refresh_token.is_some(),
        };
        let note = meta.to_note();
        let access_ok = put_secret(
            &access_entry_name(&tok.account_id),
            hosts,
            &note,
            &tok.access_token,
        )
        .is_ok();
        let refresh_ok = match tok.refresh_token.as_deref() {
            Some(rt) => match token_host(&tok.token_url) {
                Some(thost) => put_secret(&refresh_entry_name(&tok.account_id), thost, &note, rt).is_ok(),
                None => false,
            },
            None => true,
        };
        if access_ok && refresh_ok {
            store.upsert(meta);
        } else {
            all_ok = false;
        }
    }
    all_ok
}

/// Computes `BASE64URL-ENCODE(SHA256(ASCII(verifier)))` per RFC 7636 §4.2.
pub fn s256_challenge(verifier: &str) -> String {
    let hash = sha256(verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(hash)
}

/// Parses a standard RFC 6749 JSON token response without external JSON deps.
pub fn parse_token_response(json_bytes: &[u8]) -> Result<TokenResponse, OAuthError> {
    if json_bytes.len() > MAX_OAUTH_RESPONSE_BYTES {
        return Err(OAuthError::InvalidJson);
    }
    let text = core::str::from_utf8(json_bytes).map_err(|_| OAuthError::InvalidJson)?;
    let trimmed = text.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(OAuthError::InvalidJson);
    }
    let fields = parse_top_level_object(trimmed).ok_or(OAuthError::InvalidJson)?;
    let str_field = |k: &str| -> Option<String> {
        fields.iter().find_map(|(key, val)| match val {
            JsonVal::Str(s) if key == k => Some(s.clone()),
            _ => None,
        })
    };
    let u64_field = |k: &str| -> Option<u64> {
        fields.iter().find_map(|(key, val)| match val {
            JsonVal::Num(n) if key == k => *n,
            _ => None,
        })
    };
    if let Some(error) = str_field("error") {
        let description = str_field("error_description");
        return Err(OAuthError::ProviderError { error, description });
    }
    let access_token = str_field("access_token").ok_or(OAuthError::InvalidJson)?;
    if access_token.is_empty() || has_ctl(&access_token) {
        return Err(OAuthError::InvalidJson);
    }
    let refresh_token = match str_field("refresh_token") {
        Some(rt) if !rt.is_empty() => {
            if has_ctl(&rt) {
                return Err(OAuthError::InvalidJson);
            }
            Some(rt)
        }
        _ => None,
    };
    let token_type = str_field("token_type").unwrap_or_else(|| String::from("Bearer"));
    if has_ctl(&token_type) {
        return Err(OAuthError::InvalidJson);
    }
    let expires_in = u64_field("expires_in");
    Ok(TokenResponse { access_token, refresh_token, expires_in, token_type })
}

pub fn pct_encode(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0xF) as usize] as char);
        }
    }
    out
}

pub fn pct_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

enum JsonVal {
    Str(String),
    Num(Option<u64>),
    Other,
}

fn parse_json_str<'a>(mut s: &'a str) -> Option<(String, &'a str)> {
    s = s.strip_prefix('"')?;
    let mut out = String::new();
    while let Some(ch) = s.chars().next() {
        s = &s[ch.len_utf8()..];
        match ch {
            '"' => return Some((out, s)),
            '\\' => {
                let esc = s.chars().next()?;
                s = &s[esc.len_utf8()..];
                match esc {
                    '"' | '\\' | '/' => out.push(esc),
                    'b' => out.push('\x08'),
                    'f' => out.push('\x0c'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let hex = s.get(..4)?;
                        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                            return None;
                        }
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(uc) = char::from_u32(cp) {
                                out.push(uc);
                            }
                        }
                        s = &s[4..];
                    }
                    _ => return None,
                }
            }
            _ => out.push(ch),
        }
    }
    None
}

fn skip_json_value(mut s: &str, depth: usize) -> Option<(JsonVal, &str)> {
    if depth > 32 {
        return None;
    }
    s = s.trim_start();
    let first = s.as_bytes().first().copied()?;
    match first {
        b'"' => {
            let (v, rest) = parse_json_str(s)?;
            Some((JsonVal::Str(v), rest))
        }
        b'{' | b'[' => {
            let mut stack = [0u8; 32];
            let mut top = 1usize;
            stack[0] = if first == b'{' { b'}' } else { b']' };
            s = &s[1..];
            while !s.is_empty() {
                let b = s.as_bytes()[0];
                if b == b'"' {
                    let (_, rest) = parse_json_str(s)?;
                    s = rest;
                    continue;
                }
                if !b.is_ascii() {
                    return None;
                }
                s = &s[1..];
                if b == b'{' || b == b'[' {
                    if top >= stack.len() {
                        return None;
                    }
                    stack[top] = if b == b'{' { b'}' } else { b']' };
                    top += 1;
                } else if b == b'}' || b == b']' {
                    if top == 0 || stack[top - 1] != b {
                        return None;
                    }
                    top -= 1;
                    if top == 0 {
                        return Some((JsonVal::Other, s));
                    }
                }
            }
            None
        }
        b'0'..=b'9' | b'-' => {
            let end = s
                .bytes()
                .position(|b| matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'))
                .unwrap_or(s.len());
            let token = &s[..end];
            let parsed = token.parse::<u64>().ok();
            Some((JsonVal::Num(parsed), &s[end..]))
        }
        _ => {
            let end = s
                .bytes()
                .position(|b| matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'))
                .unwrap_or(s.len());
            if end == 0 {
                return None;
            }
            Some((JsonVal::Other, &s[end..]))
        }
    }
}

fn parse_top_level_object(json: &str) -> Option<Vec<(String, JsonVal)>> {
    let mut s = json.trim().strip_prefix('{')?.trim_start();
    let mut out = Vec::new();
    if let Some(rest) = s.strip_prefix('}') {
        return rest.trim().is_empty().then_some(out);
    }
    loop {
        s = s.trim_start();
        let (key, rest) = parse_json_str(s)?;
        s = rest.trim_start().strip_prefix(':')?.trim_start();
        let (val, rest) = skip_json_value(s, 0)?;
        out.push((key, val));
        s = rest.trim_start();
        if let Some(rest) = s.strip_prefix(',') {
            s = rest;
            continue;
        }
        let rest = s.strip_prefix('}')?;
        return rest.trim().is_empty().then_some(out);
    }
}

/// Compact FIPS 180-4 SHA-256 (`no_std`).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::from(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (hv, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(add);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc7636_appendix_b_pkce_vector() {
        // RFC 7636 Appendix B test vector:
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let challenge = s256_challenge(verifier);
        assert_eq!(challenge, "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM");
    }

    #[test]
    fn auth_url_callback_and_token_round_trip() {
        assert_eq!(
            PkceSession::try_start(&MICROSOFT_OAUTH, "alice@outlook.com", LOOPBACK_REDIRECT_URI, None, [7u8; 48]),
            Err(OAuthError::MissingClientId)
        );
        let sess = PkceSession::try_start(
            &MICROSOFT_OAUTH,
            "alice@outlook.com",
            LOOPBACK_REDIRECT_URI,
            Some("test-ms-client-id"),
            [7u8; 48],
        ).unwrap();
        let url = sess.authorization_url();
        assert!(url.starts_with("https://login.microsoftonline.com/common/oauth2/v2.0/authorize?"));
        assert!(url.contains("client_id=test-ms-client-id"));
        assert!(url.contains("code_challenge_method=S256"));
        assert!(url.contains("login_hint=alice%40outlook.com"));

        let cb = format!("http://127.0.0.1:48123/callback?code=auth_code_123&state={}", sess.state);
        assert_eq!(sess.extract_code(&cb).unwrap(), "auth_code_123");

        let bad_state = "http://127.0.0.1:48123/callback?code=auth_code_123&state=wrong";
        assert_eq!(sess.extract_code(bad_state), Err(OAuthError::StateMismatch));

        let body = sess.token_exchange_body("auth_code_123");
        assert!(body.contains("grant_type=authorization_code"));
        assert!(body.contains(&format!("code_verifier={}", sess.verifier)));

        let tok = parse_token_response(br#"{"access_token":"ya29.abc","refresh_token":"1//ref","expires_in":3600,"token_type":"Bearer"}"#).unwrap();
        assert_eq!(tok.access_token, "ya29.abc");
        assert_eq!(tok.refresh_token.as_deref(), Some("1//ref"));
        assert_eq!(tok.expires_in, Some(3600));
    }

    #[test]
    fn http_chunked_response_and_oauth_token_store_round_trip() {
        let p1 = b"{\"access_token\":\"";
        let p2 = b"tok_123\",\"refresh_token\":\"ref_1\",";
        let p3 = b"\"expires_in\":3600}";
        let mut chunked = Vec::new();
        chunked.extend_from_slice(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n");
        chunked.extend_from_slice(format!("{:x};ext=1\r\n", p1.len()).as_bytes());
        chunked.extend_from_slice(p1);
        chunked.extend_from_slice(b"\r\n");
        chunked.extend_from_slice(format!("{:x}\r\n", p2.len()).as_bytes());
        chunked.extend_from_slice(p2);
        chunked.extend_from_slice(b"\r\n");
        chunked.extend_from_slice(format!("{:x}\r\n", p3.len()).as_bytes());
        chunked.extend_from_slice(p3);
        chunked.extend_from_slice(b"\r\n0\r\nX-Trailer: ok\r\n\r\n");
        let body = parse_http_response(&chunked).unwrap();
        let tok = parse_token_response(&body).unwrap();
        assert_eq!(tok.access_token, "tok_123");
        assert_eq!(tok.refresh_token.as_deref(), Some("ref_1"));

        let mut store = OAuthTokenStore::default();
        store.upsert(StoredOAuthToken {
            account_id: "work@gmail.com".into(),
            token_url: GOOGLE_OAUTH.token_url.into(),
            client_id: GOOGLE_OAUTH.default_client_id.into(),
            access_token: tok.access_token,
            refresh_token: tok.refresh_token,
            expires_at_ms: 100_000,
        });
        assert!(!store.needs_refresh("work@gmail.com", 10_000));
        assert!(store.needs_refresh("work@gmail.com", 45_000));

        // Upserting a refresh reply without a new refresh_token preserves the existing one.
        store.upsert(StoredOAuthToken {
            account_id: "work@gmail.com".into(),
            token_url: GOOGLE_OAUTH.token_url.into(),
            client_id: GOOGLE_OAUTH.default_client_id.into(),
            access_token: "tok_456".into(),
            refresh_token: None,
            expires_at_ms: 200_000,
        });
        let encoded = store.to_text();
        let parsed = OAuthTokenStore::parse(&encoded);
        let got = parsed.get("work@gmail.com").unwrap();
        assert_eq!(got.access_token, "tok_456");
        assert_eq!(got.refresh_token.as_deref(), Some("ref_1"));
        assert_eq!(got.expires_at_ms, 200_000);
    }

    #[test]
    fn legacy_migration_preserves_sealed_store_when_keychain_put_fails() {
        let mut legacy = OAuthTokenStore::default();
        legacy.upsert(StoredOAuthToken {
            account_id: "alice@gmail.com".into(),
            token_url: GOOGLE_OAUTH.token_url.into(),
            client_id: "cid-1".into(),
            access_token: "acc-1".into(),
            refresh_token: Some("ref-1".into()),
            expires_at_ms: 100_000,
        });
        legacy.upsert(StoredOAuthToken {
            account_id: "bob@outlook.com".into(),
            token_url: MICROSOFT_OAUTH.token_url.into(),
            client_id: "cid-2".into(),
            access_token: "acc-2".into(),
            refresh_token: Some("ref-2".into()),
            expires_at_ms: 200_000,
        });

        // Simulate Keychain rejecting Bob's refresh token (e.g. full keychain / denied).
        let bob_refresh = refresh_entry_name("bob@outlook.com");
        let mut meta = OAuthMetaStore::default();
        let all_ok = migrate_legacy_tokens(&legacy, &mut meta, |name, _, _, _| {
            if name == bob_refresh {
                Err(String::from("keychain full"))
            } else {
                Ok(())
            }
        });
        assert!(!all_ok, "caller must NOT delete oauth.sealed on partial failure");
        assert!(meta.get("alice@gmail.com").is_some());
        assert!(meta.get("bob@outlook.com").is_none());

        // Succeeds cleanly when Keychain accepts every entry.
        let mut meta_ok = OAuthMetaStore::default();
        assert!(migrate_legacy_tokens(&legacy, &mut meta_ok, |_, _, _, _| Ok(())));
        assert!(meta_ok.get("alice@gmail.com").is_some());
        assert!(meta_ok.get("bob@outlook.com").is_some());
    }
}
