// SPDX-License-Identifier: GPL-3.0-only
//! Unified Eliza / Tether / Vegavis Soma agent gateway and `narhorn-bridge`
//! WebSocket session multiplexer with Multipass/Shibari capability scoping
//! and rate/token budgets.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::{push_json_escaped, push_u64, push_usize};

/// Supported agent backends routed through the gateway.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AgentBackend {
    Eliza,
    Tether,
    VegavisSoma,
    NarhornBridge,
}

impl AgentBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eliza => "eliza",
            Self::Tether => "tether",
            Self::VegavisSoma => "vegavis-soma",
            Self::NarhornBridge => "narhorn-bridge",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "eliza" => Some(Self::Eliza),
            "tether" => Some(Self::Tether),
            "vegavis-soma" | "soma" => Some(Self::VegavisSoma),
            "narhorn-bridge" | "narhorn" => Some(Self::NarhornBridge),
            _ => None,
        }
    }
}

/// Bitmask of Shibari / Multipass capabilities granted to a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CapabilitySet(pub u32);

impl CapabilitySet {
    pub const NONE: Self = Self(0);
    pub const READ_FILES: Self = Self(1 << 0);
    pub const WRITE_FILES: Self = Self(1 << 1);
    pub const NET_EGRESS: Self = Self(1 << 2);
    pub const VOICE_STREAM: Self = Self(1 << 3);
    pub const GPU_INFERENCE: Self = Self(1 << 4);
    pub const GIT_READ: Self = Self(1 << 5);
    pub const GIT_PUSH: Self = Self(1 << 6);
    pub const VMM_CONTROL: Self = Self(1 << 7);
    pub const CRON_MANAGE: Self = Self(1 << 8);
    pub const ADMIN: Self = Self(1 << 31);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, required: Self) -> bool {
        (self.0 & Self::ADMIN.0) != 0 || (self.0 & required.0) == required.0
    }

    const CAP_TABLE: [(Self, &'static str); 10] = [
        (Self::READ_FILES, "read:files"),
        (Self::WRITE_FILES, "write:files"),
        (Self::NET_EGRESS, "net:egress"),
        (Self::VOICE_STREAM, "voice:stream"),
        (Self::GPU_INFERENCE, "gpu:inference"),
        (Self::GIT_READ, "git:read"),
        (Self::GIT_PUSH, "git:push"),
        (Self::VMM_CONTROL, "vmm:control"),
        (Self::CRON_MANAGE, "cron:manage"),
        (Self::ADMIN, "admin"),
    ];

    pub fn names(self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(self.0.count_ones() as usize);
        for (flag, name) in Self::CAP_TABLE {
            if (self.0 & flag.0) != 0 {
                out.push(name);
            }
        }
        out
    }

    fn write_json_array(self, out: &mut String) {
        out.push('[');
        let mut first = true;
        for (flag, name) in Self::CAP_TABLE {
            if (self.0 & flag.0) != 0 {
                if !first {
                    out.push(',');
                }
                first = false;
                out.push('"');
                out.push_str(name);
                out.push('"');
            }
        }
        out.push(']');
    }
}

/// Multipass identity and Shibari capability scoping for an agent session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityScope {
    pub principal: String,
    pub multipass_token_id: String,
    pub shibari_policy: String,
    pub capabilities: CapabilitySet,
    pub allowed_prefixes: Vec<String>,
}

impl CapabilityScope {
    pub fn new(
        principal: impl Into<String>,
        multipass_token_id: impl Into<String>,
        shibari_policy: impl Into<String>,
        capabilities: CapabilitySet,
    ) -> Self {
        Self {
            principal: principal.into(),
            multipass_token_id: multipass_token_id.into(),
            shibari_policy: shibari_policy.into(),
            capabilities,
            allowed_prefixes: Vec::new(),
        }
    }

    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.allowed_prefixes.push(prefix.into());
        self
    }

    pub fn permits(&self, required: CapabilitySet, resource: Option<&str>) -> bool {
        if !self.capabilities.contains(required) {
            return false;
        }
        if let Some(res) = resource {
            if !self.allowed_prefixes.is_empty()
                && !self.capabilities.contains(CapabilitySet::ADMIN)
                && !self.allowed_prefixes.iter().any(|p| res.starts_with(p.as_str()))
            {
                return false;
            }
        }
        true
    }
}

/// Rate and token budget enforced per session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RateBudget {
    pub max_tokens: u64,
    pub used_tokens: u64,
    pub max_requests_per_window: u32,
    pub window_ms: u64,
    pub window_start_ms: u64,
    pub requests_in_window: u32,
}

impl RateBudget {
    pub fn new(max_tokens: u64, max_requests_per_window: u32, window_ms: u64, now_ms: u64) -> Self {
        Self {
            max_tokens,
            used_tokens: 0,
            max_requests_per_window,
            window_ms: window_ms.max(1),
            window_start_ms: now_ms,
            requests_in_window: 0,
        }
    }

    pub fn remaining_tokens(&self) -> u64 {
        self.max_tokens.saturating_sub(self.used_tokens)
    }

    /// Consumes `tokens` and 1 request slot at `now_ms`.
    pub fn try_consume(&mut self, tokens: u64, now_ms: u64) -> Result<(), GatewayError> {
        if now_ms.saturating_sub(self.window_start_ms) >= self.window_ms {
            self.window_start_ms = now_ms;
            self.requests_in_window = 0;
        }
        if self.requests_in_window >= self.max_requests_per_window {
            return Err(GatewayError::RateLimitExceeded);
        }
        if self.used_tokens.saturating_add(tokens) > self.max_tokens {
            return Err(GatewayError::TokenBudgetExhausted);
        }
        self.requests_in_window += 1;
        self.used_tokens += tokens;
        Ok(())
    }
}

/// Lifecycle state of an agent gateway session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionState {
    Active,
    Idle,
    Throttled,
    Revoked,
}

impl SessionState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Idle => "idle",
            Self::Throttled => "throttled",
            Self::Revoked => "revoked",
        }
    }
}

/// Logical channel multiplexed over a `narhorn-bridge` WebSocket session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuxChannel {
    pub channel_id: u16,
    pub target_backend: AgentBackend,
    pub topic: String,
    pub frames_rx: u64,
    pub frames_tx: u64,
}

/// Minimal RFC 6455 WebSocket opcode subset for `narhorn-bridge`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WsOpcode {
    Text = 0x1,
    Binary = 0x2,
    Close = 0x8,
    Ping = 0x9,
    Pong = 0xA,
}

impl WsOpcode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v & 0x0F {
            0x1 => Some(Self::Text),
            0x2 => Some(Self::Binary),
            0x8 => Some(Self::Close),
            0x9 => Some(Self::Ping),
            0xA => Some(Self::Pong),
            _ => None,
        }
    }
}

/// Decoded WebSocket frame for `narhorn-bridge` session multiplexing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WsFrame {
    pub fin: bool,
    pub opcode: WsOpcode,
    pub payload: Vec<u8>,
}

/// SWAR 8-byte XOR unmasking for RFC 6455 WebSocket payloads (zero `unsafe`).
#[inline]
fn xor_mask_in_place(buf: &mut [u8], key: [u8; 4]) {
    let key8 = u64::from_ne_bytes([
        key[0], key[1], key[2], key[3], key[0], key[1], key[2], key[3],
    ]);
    let mut chunks = buf.chunks_exact_mut(8);
    for chunk in &mut chunks {
        let v = u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]) ^ key8;
        chunk.copy_from_slice(&v.to_ne_bytes());
    }
    for (i, byte) in chunks.into_remainder().iter_mut().enumerate() {
        *byte ^= key[i & 3];
    }
}

/// Parses an RFC 6455 WebSocket frame header and validates bounds without allocating.
#[inline]
fn parse_ws_header(input: &[u8]) -> Result<(bool, WsOpcode, Option<[u8; 4]>, usize, usize), GatewayError> {
    if input.len() < 2 {
        return Err(GatewayError::MalformedWsFrame);
    }
    let fin = (input[0] & 0x80) != 0;
    let opcode = WsOpcode::from_u8(input[0]).ok_or(GatewayError::MalformedWsFrame)?;
    let masked = (input[1] & 0x80) != 0;
    let len7 = (input[1] & 0x7F) as usize;

    let mut pos = 2usize;
    let payload_len = match len7 {
        0..=125 => len7,
        126 => {
            if input.len() < pos + 2 {
                return Err(GatewayError::MalformedWsFrame);
            }
            let n = u16::from_be_bytes([input[pos], input[pos + 1]]) as usize;
            pos += 2;
            n
        }
        127 => {
            if input.len() < pos + 8 {
                return Err(GatewayError::MalformedWsFrame);
            }
            let n64 = u64::from_be_bytes([
                input[pos],
                input[pos + 1],
                input[pos + 2],
                input[pos + 3],
                input[pos + 4],
                input[pos + 5],
                input[pos + 6],
                input[pos + 7],
            ]);
            let n = usize::try_from(n64).map_err(|_| GatewayError::MalformedWsFrame)?;
            pos += 8;
            n
        }
        _ => return Err(GatewayError::MalformedWsFrame),
    };

    let mask_key = if masked {
        if input.len() < pos + 4 {
            return Err(GatewayError::MalformedWsFrame);
        }
        let k = [input[pos], input[pos + 1], input[pos + 2], input[pos + 3]];
        pos += 4;
        Some(k)
    } else {
        None
    };

    let end = pos
        .checked_add(payload_len)
        .ok_or(GatewayError::MalformedWsFrame)?;
    if input.len() < end {
        return Err(GatewayError::MalformedWsFrame);
    }

    Ok((fin, opcode, mask_key, pos, end))
}

#[inline]
fn write_ws_header(out: &mut Vec<u8>, fin: bool, opcode: WsOpcode, len: usize) {
    let b0 = (if fin { 0x80 } else { 0x00 }) | (opcode as u8);
    out.push(b0);
    if len <= 125 {
        out.push(len as u8);
    } else if len <= 65_535 {
        out.push(126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
}

/// Encodes a server-to-client (unmasked) RFC 6455 WebSocket frame.
pub fn encode_ws_frame(frame: &WsFrame) -> Vec<u8> {
    let len = frame.payload.len();
    let hdr_len = if len <= 125 {
        2
    } else if len <= 65_535 {
        4
    } else {
        10
    };
    let mut out = Vec::with_capacity(hdr_len + len);
    write_ws_header(&mut out, frame.fin, frame.opcode, len);
    out.extend_from_slice(&frame.payload);
    out
}

/// Decodes a single RFC 6455 WebSocket frame (masked or unmasked), returning `(frame, bytes_consumed)`.
pub fn decode_ws_frame(input: &[u8]) -> Result<(WsFrame, usize), GatewayError> {
    let (fin, opcode, mask_key, pos, end) = parse_ws_header(input)?;
    let mut payload = input[pos..end].to_vec();
    if let Some(k) = mask_key {
        xor_mask_in_place(&mut payload, k);
    }
    Ok((
        WsFrame {
            fin,
            opcode,
            payload,
        },
        end,
    ))
}

/// Encodes a `narhorn-bridge` multiplexed binary frame: `[channel_id: u16 BE][body...]`.
pub fn encode_mux_frame(channel_id: u16, body: &[u8]) -> Vec<u8> {
    let payload_len = body.len().saturating_add(2);
    let hdr_len = if payload_len <= 125 {
        2
    } else if payload_len <= 65_535 {
        4
    } else {
        10
    };
    let mut out = Vec::with_capacity(hdr_len + payload_len);
    write_ws_header(&mut out, true, WsOpcode::Binary, payload_len);
    out.extend_from_slice(&channel_id.to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// Decodes a `narhorn-bridge` multiplexed binary frame into `(channel_id, body)`.
pub fn decode_mux_frame(raw_ws: &[u8]) -> Result<(u16, Vec<u8>), GatewayError> {
    let (_, opcode, mask_key, pos, end) = parse_ws_header(raw_ws)?;
    if opcode != WsOpcode::Binary || end - pos < 2 {
        return Err(GatewayError::MalformedWsFrame);
    }
    let (b0, b1) = if let Some(k) = mask_key {
        (raw_ws[pos] ^ k[0], raw_ws[pos + 1] ^ k[1])
    } else {
        (raw_ws[pos], raw_ws[pos + 1])
    };
    let ch = u16::from_be_bytes([b0, b1]);
    let mut body = raw_ws[pos + 2..end].to_vec();
    if let Some(k) = mask_key {
        xor_mask_in_place(&mut body, [k[2], k[3], k[0], k[1]]);
    }
    Ok((ch, body))
}

/// An active or historical agent gateway session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentSession {
    pub id: String,
    pub backend: AgentBackend,
    pub scope: CapabilityScope,
    pub budget: RateBudget,
    pub state: SessionState,
    pub channels: BTreeMap<u16, MuxChannel>,
    pub created_ms: u64,
    pub last_activity_ms: u64,
    pub messages_processed: u64,
}

/// Gateway errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GatewayError {
    SessionNotFound,
    SessionRevoked,
    CapabilityDenied,
    RateLimitExceeded,
    TokenBudgetExhausted,
    ChannelNotFound,
    MalformedWsFrame,
}

/// Unified agent gateway managing Eliza, Tether, Vegavis Soma, and `narhorn-bridge`.
#[derive(Clone, Debug, Default)]
pub struct AgentGateway {
    sessions: BTreeMap<String, AgentSession>,
    active_sessions: usize,
    next_seq: u64,
}

impl AgentGateway {
    pub fn new() -> Self {
        Self::default()
    }

    /// Opens a new scoped agent session.
    pub fn open_session(
        &mut self,
        backend: AgentBackend,
        scope: CapabilityScope,
        budget: RateBudget,
        now_ms: u64,
    ) -> String {
        self.next_seq += 1;
        let bstr = backend.as_str();
        let mut id = String::with_capacity(bstr.len() + 26);
        id.push_str(bstr);
        id.push_str("-sess-");
        push_u64(&mut id, self.next_seq);
        let session = AgentSession {
            id: id.clone(),
            backend,
            scope,
            budget,
            state: SessionState::Active,
            channels: BTreeMap::new(),
            created_ms: now_ms,
            last_activity_ms: now_ms,
            messages_processed: 0,
        };
        if let Some(prev) = self.sessions.insert(id.clone(), session) {
            if prev.state != SessionState::Active {
                self.active_sessions += 1;
            }
        } else {
            self.active_sessions += 1;
        }
        id
    }

    /// Attaches a multiplexed logical channel to a session (used by `narhorn-bridge`).
    pub fn attach_channel(
        &mut self,
        session_id: &str,
        channel_id: u16,
        target_backend: AgentBackend,
        topic: impl Into<String>,
    ) -> Result<(), GatewayError> {
        let sess = self
            .sessions
            .get_mut(session_id)
            .ok_or(GatewayError::SessionNotFound)?;
        if sess.state == SessionState::Revoked {
            return Err(GatewayError::SessionRevoked);
        }
        sess.channels.insert(
            channel_id,
            MuxChannel {
                channel_id,
                target_backend,
                topic: topic.into(),
                frames_rx: 0,
                frames_tx: 0,
            },
        );
        Ok(())
    }

    #[inline]
    fn authorize_and_charge_session(
        sess: &mut AgentSession,
        active_sessions: &mut usize,
        required: CapabilitySet,
        resource: Option<&str>,
        token_cost: u64,
        now_ms: u64,
    ) -> Result<(), GatewayError> {
        if sess.state == SessionState::Revoked {
            return Err(GatewayError::SessionRevoked);
        }
        if !sess.scope.permits(required, resource) {
            return Err(GatewayError::CapabilityDenied);
        }
        match sess.budget.try_consume(token_cost, now_ms) {
            Ok(()) => {
                if sess.state != SessionState::Active {
                    *active_sessions += 1;
                }
                sess.state = SessionState::Active;
                sess.last_activity_ms = now_ms;
                sess.messages_processed += 1;
                Ok(())
            }
            Err(e) => {
                if sess.state == SessionState::Active {
                    *active_sessions = active_sessions.saturating_sub(1);
                }
                sess.state = SessionState::Throttled;
                Err(e)
            }
        }
    }

    /// Verifies Multipass/Shibari capability and consumes rate/token budget for an operation.
    pub fn authorize_and_charge(
        &mut self,
        session_id: &str,
        required: CapabilitySet,
        resource: Option<&str>,
        token_cost: u64,
        now_ms: u64,
    ) -> Result<(), GatewayError> {
        let sess = self
            .sessions
            .get_mut(session_id)
            .ok_or(GatewayError::SessionNotFound)?;
        Self::authorize_and_charge_session(
            sess,
            &mut self.active_sessions,
            required,
            resource,
            token_cost,
            now_ms,
        )
    }

    /// Routes an incoming `narhorn-bridge` multiplexed WebSocket frame to its target backend channel.
    pub fn route_mux_frame(
        &mut self,
        session_id: &str,
        raw_ws: &[u8],
        required_cap: CapabilitySet,
        token_cost: u64,
        now_ms: u64,
    ) -> Result<(AgentBackend, u16, Vec<u8>), GatewayError> {
        let (channel_id, body) = decode_mux_frame(raw_ws)?;
        let sess = self
            .sessions
            .get_mut(session_id)
            .ok_or(GatewayError::SessionNotFound)?;
        Self::authorize_and_charge_session(
            sess,
            &mut self.active_sessions,
            required_cap,
            None,
            token_cost,
            now_ms,
        )?;
        let ch = sess
            .channels
            .get_mut(&channel_id)
            .ok_or(GatewayError::ChannelNotFound)?;
        ch.frames_rx += 1;
        Ok((ch.target_backend, channel_id, body))
    }

    /// Revokes a session immediately.
    pub fn revoke_session(&mut self, session_id: &str) -> Result<(), GatewayError> {
        let sess = self
            .sessions
            .get_mut(session_id)
            .ok_or(GatewayError::SessionNotFound)?;
        if sess.state == SessionState::Active {
            self.active_sessions = self.active_sessions.saturating_sub(1);
        }
        sess.state = SessionState::Revoked;
        Ok(())
    }

    pub fn get(&self, session_id: &str) -> Option<&AgentSession> {
        self.sessions.get(session_id)
    }

    pub fn sessions(&self) -> impl Iterator<Item = &AgentSession> {
        self.sessions.values()
    }

    pub fn active_count(&self) -> usize {
        self.active_sessions
    }

    pub(crate) fn estimated_json_len(&self) -> usize {
        48 + self.sessions.len() * 224
    }

    pub(crate) fn write_json(&self, out: &mut String) {
        out.push_str("{\"active\":");
        push_usize(out, self.active_sessions);
        out.push_str(",\"total\":");
        push_usize(out, self.sessions.len());
        out.push_str(",\"sessions\":[");
        for (idx, s) in self.sessions.values().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":\"");
            push_json_escaped(out, &s.id);
            out.push_str("\",\"backend\":\"");
            out.push_str(s.backend.as_str());
            out.push_str("\",\"principal\":\"");
            push_json_escaped(out, &s.scope.principal);
            out.push_str("\",\"policy\":\"");
            push_json_escaped(out, &s.scope.shibari_policy);
            out.push_str("\",\"state\":\"");
            out.push_str(s.state.as_str());
            out.push_str("\",\"used_tokens\":");
            push_u64(out, s.budget.used_tokens);
            out.push_str(",\"max_tokens\":");
            push_u64(out, s.budget.max_tokens);
            out.push_str(",\"channels\":");
            push_usize(out, s.channels.len());
            out.push_str(",\"messages\":");
            push_u64(out, s.messages_processed);
            out.push_str(",\"capabilities\":");
            s.scope.capabilities.write_json_array(out);
            out.push('}');
        }
        out.push_str("]}");
    }

    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(self.estimated_json_len());
        self.write_json(&mut out);
        out
    }
}
