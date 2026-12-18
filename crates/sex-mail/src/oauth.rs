// SPDX-License-Identifier: GPL-3.0-only
//! OAuth 2.0 Authorization Code with PKCE (RFC 7636, S256) for mail accounts.
//!
//! Pure `#![no_std]` + `alloc`: generates code verifier, S256 challenge, and CSRF
//! state from caller-supplied entropy, builds provider authorization URLs (Google,
//! Microsoft, or custom), parses loopback/redirect callback URLs or pasted codes,
//! formats form-urlencoded token exchange/refresh bodies, and parses JSON token replies.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;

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
    default_client_id: "valentine-sexos-mail",
};

pub const MICROSOFT_OAUTH: OAuthProvider = OAuthProvider {
    id: "microsoft",
    label: "Microsoft (Outlook / Office 365)",
    auth_url: "https://login.microsoftonline.com/common/oauth2/v2.0/authorize",
    token_url: "https://login.microsoftonline.com/common/oauth2/v2.0/token",
    scope: "https://outlook.office.com/IMAP.AccessAsUser.All https://outlook.office.com/SMTP.Send offline_access",
    default_client_id: "valentine-sexos-mail",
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
#[derive(Clone, Debug, PartialEq, Eq)]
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenResponse {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_in: Option<u64>,
    pub token_type: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OAuthError {
    MissingCode,
    StateMismatch,
    ProviderError { error: String, description: Option<String> },
    InvalidJson,
}

impl PkceSession {
    /// Creates a new PKCE session from 48 random bytes (`entropy[..32]` for verifier,
    /// `entropy[32..48]` for CSRF state).
    pub fn start(
        provider: &OAuthProvider,
        email: &str,
        redirect_uri: &str,
        client_id: Option<&str>,
        entropy: [u8; 48],
    ) -> Self {
        let verifier = URL_SAFE_NO_PAD.encode(&entropy[..32]);
        let challenge = s256_challenge(&verifier);
        let state = URL_SAFE_NO_PAD.encode(&entropy[32..48]);
        Self {
            verifier,
            challenge,
            state,
            redirect_uri: redirect_uri.into(),
            client_id: client_id.unwrap_or(provider.default_client_id).into(),
            auth_url: provider.auth_url.into(),
            token_url: provider.token_url.into(),
            scope: provider.scope.into(),
            login_hint: email.trim().into(),
        }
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
    pub fn extract_code(&self, pasted: &str) -> Result<String, OAuthError> {
        let trimmed = pasted.trim();
        if trimmed.is_empty() {
            return Err(OAuthError::MissingCode);
        }
        if !trimmed.contains("://") && !trimmed.contains('?') && !trimmed.contains('&') && !trimmed.contains('=') {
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
        if let Some(got_state) = state {
            if got_state != self.state {
                return Err(OAuthError::StateMismatch);
            }
        }
        code.filter(|c| !c.is_empty()).ok_or(OAuthError::MissingCode)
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
}

/// Computes `BASE64URL-ENCODE(SHA256(ASCII(verifier)))` per RFC 7636 §4.2.
pub fn s256_challenge(verifier: &str) -> String {
    let hash = sha256(verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(hash)
}

/// Parses a standard RFC 6749 JSON token response without external JSON deps.
pub fn parse_token_response(json_bytes: &[u8]) -> Result<TokenResponse, OAuthError> {
    let text = core::str::from_utf8(json_bytes).map_err(|_| OAuthError::InvalidJson)?;
    let trimmed = text.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(OAuthError::InvalidJson);
    }
    if let Some(error) = json_string_field(trimmed, "error") {
        let description = json_string_field(trimmed, "error_description");
        return Err(OAuthError::ProviderError { error, description });
    }
    let access_token = json_string_field(trimmed, "access_token").ok_or(OAuthError::InvalidJson)?;
    if access_token.is_empty() {
        return Err(OAuthError::InvalidJson);
    }
    let refresh_token = json_string_field(trimmed, "refresh_token").filter(|s| !s.is_empty());
    let token_type = json_string_field(trimmed, "token_type").unwrap_or_else(|| String::from("Bearer"));
    let expires_in = json_u64_field(trimmed, "expires_in");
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

fn json_string_field(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut pos = 0;
    while let Some(idx) = json[pos..].find(&needle) {
        let after_key = &json[pos + idx + needle.len()..];
        let after_ws = after_key.trim_start();
        if let Some(rest) = after_ws.strip_prefix(':') {
            let val = rest.trim_start();
            if let Some(mut s) = val.strip_prefix('"') {
                let mut out = String::new();
                while let Some(ch) = s.chars().next() {
                    s = &s[ch.len_utf8()..];
                    match ch {
                        '"' => return Some(out),
                        '\\' => {
                            let esc = s.chars().next()?;
                            s = &s[esc.len_utf8()..];
                            match esc {
                                '"' | '\\' | '/' => out.push(esc),
                                'n' => out.push('\n'),
                                'r' => out.push('\r'),
                                't' => out.push('\t'),
                                'u' if s.len() >= 4 => {
                                    if let Ok(cp) = u32::from_str_radix(&s[..4], 16) {
                                        if let Some(uc) = char::from_u32(cp) { out.push(uc); }
                                    }
                                    s = &s[4..];
                                }
                                _ => out.push(esc),
                            }
                        }
                        _ => out.push(ch),
                    }
                }
            }
        }
        pos += idx + needle.len();
    }
    None
}

fn json_u64_field(json: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"");
    let idx = json.find(&needle)?;
    let rest = json[idx + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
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
        let sess = PkceSession::start(
            &MICROSOFT_OAUTH,
            "alice@outlook.com",
            "http://127.0.0.1:48123/callback",
            None,
            [7u8; 48],
        );
        let url = sess.authorization_url();
        assert!(url.starts_with("https://login.microsoftonline.com/common/oauth2/v2.0/authorize?"));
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
}
