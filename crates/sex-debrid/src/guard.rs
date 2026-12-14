// SPDX-License-Identifier: GPL-3.0-only
//! Fail-closed VPN kill-switch and Multipass / Shibari bearer token authentication.
//!
//! When `VpnKillSwitch::strict` is enabled, any attempt to contact BitTorrent peers,
//! trackers, or DHT while the VPN tunnel is not confirmed `Up` is refused immediately
//! and recorded as a blocked leak attempt. Cached local files remain streamable over
//! LAN even while the VPN is down.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::http::HttpRequest;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GuardError {
    MissingToken,
    InvalidToken,
    ExpiredToken,
    VpnTunnelDown { action: String, reason: String },
}

impl GuardError {
    pub fn http_status(&self) -> u16 {
        match self {
            Self::MissingToken | Self::InvalidToken | Self::ExpiredToken => 401,
            Self::VpnTunnelDown { .. } => 503,
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::MissingToken => String::from("bad_token"),
            Self::InvalidToken => String::from("bad_token"),
            Self::ExpiredToken => String::from("token_expired"),
            Self::VpnTunnelDown { action, reason } => {
                format!("vpn_killswitch_blocked: {} refused ({})", action, reason)
            }
        }
    }
}

/// Live state of the WireGuard / VPN egress tunnel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VpnTunnelState {
    Up { interface: String, exit_ip: String },
    Down { reason: String },
    Unknown,
}

impl VpnTunnelState {
    pub fn is_up(&self) -> bool {
        matches!(self, Self::Up { .. })
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Up { .. } => "UP",
            Self::Down { .. } => "DOWN",
            Self::Unknown => "UNKNOWN",
        }
    }
}

/// Fail-closed VPN kill-switch guarding all peer, tracker, and DHT swarm egress.
#[derive(Clone, Debug)]
pub struct VpnKillSwitch {
    pub strict: bool,
    pub state: VpnTunnelState,
    pub blocked_attempts: u64,
    pub last_blocked_action: Option<String>,
    pub last_blocked_reason: Option<String>,
}

impl VpnKillSwitch {
    pub fn new(strict: bool, state: VpnTunnelState) -> Self {
        Self {
            strict,
            state,
            blocked_attempts: 0,
            last_blocked_action: None,
            last_blocked_reason: None,
        }
    }

    pub fn set_state(&mut self, state: VpnTunnelState) {
        self.state = state;
    }

    pub fn is_protected(&self) -> bool {
        self.state.is_up()
    }

    /// Gate every peer, tracker, or DHT operation through this check.
    /// In strict mode, anything other than `VpnTunnelState::Up` fails closed.
    pub fn check_swarm_allowed(&mut self, action: &str) -> Result<(), GuardError> {
        if !self.strict || self.state.is_up() {
            return Ok(());
        }
        let reason = match &self.state {
            VpnTunnelState::Up { .. } => unreachable!(),
            VpnTunnelState::Down { reason } => reason.clone(),
            VpnTunnelState::Unknown => String::from("VPN tunnel state unverified (fail-closed)"),
        };
        self.blocked_attempts = self.blocked_attempts.saturating_add(1);
        self.last_blocked_action = Some(action.to_string());
        self.last_blocked_reason = Some(reason.clone());
        Err(GuardError::VpnTunnelDown {
            action: action.to_string(),
            reason,
        })
    }
}

/// A Multipass / Shibari bearer token mapped to a virtual Real-Debrid premium user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultipassToken {
    pub token: String,
    pub user_id: u64,
    pub username: String,
    pub email: String,
    pub locale: String,
    pub points: u64,
    /// Expiration timestamp in ms since Unix epoch (`0` = never expires).
    pub expires_at_ms: u64,
    pub shibari_realm: String,
}

impl MultipassToken {
    pub fn new(token: &str, username: &str, email: &str) -> Self {
        Self {
            token: token.to_string(),
            user_id: 1,
            username: username.to_string(),
            email: email.to_string(),
            locale: String::from("en"),
            points: 999_999,
            expires_at_ms: 0,
            shibari_realm: String::from("sexos.local"),
        }
    }
}

/// Validates bearer / API tokens across Real-Debrid, TorBox, AllDebrid, and Stremio routes.
#[derive(Clone, Debug)]
pub struct AuthGuard {
    tokens: Vec<MultipassToken>,
}

impl AuthGuard {
    pub fn new(initial: MultipassToken) -> Self {
        Self {
            tokens: alloc::vec![initial],
        }
    }

    pub fn register_token(&mut self, token: MultipassToken) {
        if let Some(existing) = self.tokens.iter_mut().find(|t| t.token == token.token) {
            *existing = token;
        } else {
            self.tokens.push(token);
        }
    }

    pub fn revoke_token(&mut self, token: &str) -> bool {
        let before = self.tokens.len();
        self.tokens.retain(|t| !ct_eq(t.token.as_bytes(), token.as_bytes()));
        self.tokens.len() != before
    }

    pub fn primary_token(&self) -> Option<&MultipassToken> {
        self.tokens.first()
    }

    pub fn authenticate_token(
        &self,
        candidate: &str,
        now_ms: u64,
    ) -> Result<&MultipassToken, GuardError> {
        if candidate.is_empty() {
            return Err(GuardError::MissingToken);
        }
        for tok in &self.tokens {
            if ct_eq(tok.token.as_bytes(), candidate.as_bytes()) {
                if tok.expires_at_ms != 0 && now_ms > tok.expires_at_ms {
                    return Err(GuardError::ExpiredToken);
                }
                return Ok(tok);
            }
        }
        Err(GuardError::InvalidToken)
    }

    /// Extracts token from `Authorization: Bearer`, `X-API-Key`, or query parameters
    /// (`auth_token`, `apikey`, `token`).
    pub fn authenticate_request(
        &self,
        req: &HttpRequest,
        now_ms: u64,
    ) -> Result<&MultipassToken, GuardError> {
        if let Some(bearer) = req.bearer_token() {
            return self.authenticate_token(bearer, now_ms);
        }
        if let Some(key) = req.header("x-api-key") {
            return self.authenticate_token(key.trim(), now_ms);
        }
        for qk in ["auth_token", "apikey", "token"] {
            if let Some(val) = req.query_param(qk) {
                if !val.is_empty() {
                    return self.authenticate_token(&val, now_ms);
                }
            }
        }
        Err(GuardError::MissingToken)
    }
}

/// Constant-time byte-slice equality to prevent token timing leaks.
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
