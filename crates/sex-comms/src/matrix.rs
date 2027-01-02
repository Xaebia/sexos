// SPDX-License-Identifier: GPL-3.0-only
//! Native Rust Matrix Client-Server v1.11 + Federation core.
//!
//! Covers:
//! - Users, devices, and Multipass SSO login (`m.login.sso` / `m.login.token` / Shibari token)
//! - Rooms and state DAG (`m.room.create`, `m.room.member`, `m.room.power_levels`, `m.room.encryption`)
//! - Timeline events (`m.room.message`, `m.room.member`, `m.room.encrypted`, MatrixRTC / VoIP events)
//! - Incremental `/_matrix/client/v3/sync` with monotonic sync tokens
//! - E2EE Olm/Megolm device keys (`/keys/upload`, `/keys/query`, `/keys/claim`)
//! - Push notifications, typing indicators, and read receipts
//! - Federation transaction ingestion and well-known discovery

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use shibari::{Keeper, Knot, Owner};

use crate::storage::{
    CommsStorage, DeviceKeysRecord, DeviceRecord, FederationOutboxItem, MatrixEvent, Membership,
    PusherRecord, ReadReceipt, RoomRecord, UserRecord,
};

/// Matrix protocol error with standard `errcode` (e.g., `M_FORBIDDEN`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatrixError {
    pub status: u16,
    pub errcode: String,
    pub error: String,
}

impl MatrixError {
    pub fn new(status: u16, errcode: &str, error: impl Into<String>) -> Self {
        Self {
            status,
            errcode: errcode.to_string(),
            error: error.into(),
        }
    }

    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self::new(403, "M_FORBIDDEN", msg)
    }

    pub fn unknown_token(msg: impl Into<String>) -> Self {
        Self::new(401, "M_UNKNOWN_TOKEN", msg)
    }

    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::new(404, "M_NOT_FOUND", msg)
    }

    pub fn bad_json(msg: impl Into<String>) -> Self {
        Self::new(400, "M_BAD_JSON", msg)
    }

    pub fn user_in_use(msg: impl Into<String>) -> Self {
        Self::new(400, "M_USER_IN_USE", msg)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "errcode": self.errcode,
            "error": self.error,
        })
    }
}

/// Matrix homeserver configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixConfig {
    pub server_name: String,
    pub public_base_url: String,
    pub federation_enabled: bool,
    pub server_software_name: String,
    pub server_software_version: String,
}

impl Default for MatrixConfig {
    fn default() -> Self {
        Self {
            server_name: "comms.sexos.local".to_string(),
            public_base_url: "https://comms.sexos.local".to_string(),
            federation_enabled: true,
            server_software_name: "sex-comms".to_string(),
            server_software_version: "0.1.0".to_string(),
        }
    }
}

/// Authenticated caller context resolved from a Bearer access token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthSession {
    pub user_id: String,
    pub device_id: String,
    pub access_token: String,
}

/// Issued Multipass SSO login token (stored in Shibari RAM keeper until exchanged).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultipassSsoTicket {
    pub login_token: String,
    pub user_id: String,
    pub multipass_handle: String,
    pub expires_at_ms: u64,
}

struct PendingSso {
    user_id: String,
    multipass_handle: String,
    display_name: Option<String>,
    shibari_knot: Knot,
    expires_at_ms: u64,
}

/// Login request body for `POST /_matrix/client/v3/login`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoginRequest {
    #[serde(rename = "type")]
    pub login_type: String,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub identifier: Option<Value>,
    #[serde(default)]
    pub password: Option<String>,
    #[serde(default)]
    pub token: Option<String>,
    #[serde(default)]
    pub device_id: Option<String>,
    #[serde(default)]
    pub initial_device_display_name: Option<String>,
}

/// Login response for `POST /_matrix/client/v3/login`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoginResponse {
    pub user_id: String,
    pub access_token: String,
    pub device_id: String,
    pub home_server: String,
    pub well_known: Value,
}

/// Room creation options (`POST /_matrix/client/v3/createRoom`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateRoomRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub topic: Option<String>,
    #[serde(default)]
    pub room_alias_name: Option<String>,
    #[serde(default)]
    pub visibility: Option<String>,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub invite: Vec<String>,
    #[serde(default)]
    pub is_direct: bool,
    #[serde(default)]
    pub enable_e2ee: Option<bool>,
    #[serde(default)]
    pub initial_state: Vec<Value>,
}

/// E2EE `/keys/upload` request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KeysUploadRequest {
    #[serde(default)]
    pub device_keys: Option<DeviceKeysRecord>,
    #[serde(default)]
    pub one_time_keys: BTreeMap<String, Value>,
    #[serde(default)]
    pub fallback_keys: BTreeMap<String, Value>,
}

/// E2EE `/keys/query` request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KeysQueryRequest {
    #[serde(default)]
    pub device_keys: BTreeMap<String, Vec<String>>,
}

/// E2EE `/keys/claim` request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KeysClaimRequest {
    /// `user_id -> device_id -> algorithm` (e.g., `"signed_curve25519"`).
    #[serde(default)]
    pub one_time_keys: BTreeMap<String, BTreeMap<String, String>>,
}

/// Federation transaction payload (`PUT /_matrix/federation/v1/send/{txnId}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FederationTransaction {
    pub origin: String,
    pub origin_server_ts: u64,
    #[serde(default)]
    pub pdus: Vec<MatrixEvent>,
}

const SHIBARI_MATRIX_OWNER: Owner = Owner(0x4D54_5258); // "MTRX"
const MAX_LOCALPART_LEN: usize = 200;
const MAX_ID_LEN: usize = 255;
const MAX_TOKEN_LEN: usize = 512;
const MAX_PASSWORD_LEN: usize = 4096;
const MAX_KEYS_PER_UPLOAD: usize = 10_000;
const MAX_FED_PDUS_PER_TXN: usize = 4_096;
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_hex_lower(out: &mut String, bytes: &[u8]) {
    let mut buf = [0u8; 64];
    let mut offset = 0;
    while offset < bytes.len() {
        let chunk = (bytes.len() - offset).min(32);
        for i in 0..chunk {
            let b = bytes[offset + i];
            buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
            buf[i * 2 + 1] = HEX_LOWER[(b & 0x0f) as usize];
        }
        if let Ok(s) = core::str::from_utf8(&buf[..chunk * 2]) {
            out.push_str(s);
        }
        offset += chunk;
    }
}

/// Zero-alloc `core::fmt::Write` sink directly feeding a SHA-256 hasher.
struct HashWriter<'a>(&'a mut Sha256);

impl core::fmt::Write for HashWriter<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.0.update(s.as_bytes());
        Ok(())
    }
}

#[inline]
fn key_matches_algo(key_id: &str, algo: &str) -> bool {
    key_id.len() > algo.len()
        && key_id.starts_with(algo)
        && key_id.as_bytes()[algo.len()] == b':'
}

/// Constant-time byte-slice equality comparison.
///
/// Prevents content-dependent short-circuiting and panics via `core::hint::black_box`,
/// and always returns `false` on length mismatch. Execution time scales with
/// `min(a.len(), b.len())`, which is appropriate for the fixed-length tokens and
/// digest strings compared at all authentication call sites in this module.
#[inline(never)]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff: usize = a.len() ^ b.len();
    let len = a.len().min(b.len());
    for i in 0..len {
        diff |= core::hint::black_box(a[i] ^ b[i]) as usize;
    }
    core::hint::black_box(diff) == 0
}

fn has_ascii_control(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn has_ascii_control_or_space(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x20 || b == 0x7f)
}

fn sso_token_digest(token: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sex-comms-sso-lookup-v1:");
    hasher.update(token.as_bytes());
    hasher.finalize().into()
}

/// Core Matrix v1.11 + Federation engine parameterized by [`CommsStorage`].
pub struct MatrixCore<S: CommsStorage> {
    pub config: MatrixConfig,
    pub storage: S,
    shibari: Keeper,
    pending_sso: BTreeMap<[u8; 32], PendingSso>,
    /// Ephemeral typing state: `room_id -> (user_id -> expires_at_ms)`.
    typing: BTreeMap<String, BTreeMap<String, u64>>,
    /// Deterministic nonce counter for tokens, IDs, and devices.
    nonce: u64,
    /// Hoisted scratch key for zero-alloc `BTreeMap<(String, String), String>` probes.
    scratch_pair: (String, String),
}

impl<S: CommsStorage> MatrixCore<S> {
    pub fn new(config: MatrixConfig, storage: S) -> Self {
        Self {
            config,
            storage,
            shibari: Keeper::new(0x5E7C_0AA5_1122_3344, 4096),
            pending_sso: BTreeMap::new(),
            typing: BTreeMap::new(),
            nonce: 1,
            scratch_pair: (String::new(), String::new()),
        }
    }

    /// Supported Client-Server spec versions (`GET /_matrix/client/versions`).
    pub fn client_versions(&self) -> Value {
        json!({
            "versions": [
                "r0.6.1",
                "v1.1", "v1.2", "v1.3", "v1.4", "v1.5",
                "v1.6", "v1.7", "v1.8", "v1.9", "v1.10", "v1.11"
            ],
            "unstable_features": {
                "org.matrix.msc3401": true,
                "org.matrix.msc4143": true,
                "org.sexos.multipass.sso": true,
                "org.sexos.rtc.sfu": true
            }
        })
    }

    /// Client well-known discovery (`GET /.well-known/matrix/client`).
    pub fn well_known_client(&self) -> Value {
        json!({
            "m.homeserver": {
                "base_url": self.config.public_base_url
            },
            "org.matrix.msc2965.authentication": {
                "issuer": format!("{}/_sex/multipass/v1", self.config.public_base_url)
            },
            "org.matrix.msc4143.rtc_foci": [
                {
                    "type": "sex_comms_sfu",
                    "sfu_service_url": format!("{}/_sex/rtc/v1", self.config.public_base_url)
                }
            ]
        })
    }

    /// Federation well-known discovery (`GET /.well-known/matrix/server`).
    pub fn well_known_server(&self) -> Value {
        json!({
            "m.server": format!("{}:8448", self.config.server_name)
        })
    }

    /// Supported login flows (`GET /_matrix/client/v3/login`).
    pub fn login_flows(&self) -> Value {
        json!({
            "flows": [
                {
                    "type": "m.login.sso",
                    "identity_providers": [
                        {
                            "id": "sexos-multipass",
                            "name": "SexOS Multipass (Shibari)",
                            "brand": "sexos.multipass"
                        }
                    ]
                },
                { "type": "m.login.token" },
                { "type": "org.sexos.multipass.shibari" },
                { "type": "m.login.password" }
            ]
        })
    }

    /// Register a local user account and mint an initial device + access token.
    pub fn register_user(
        &mut self,
        localpart: &str,
        password: Option<&str>,
        display_name: Option<&str>,
        multipass_handle: Option<&str>,
        now_ms: u64,
    ) -> Result<LoginResponse, MatrixError> {
        if localpart.len() > MAX_ID_LEN {
            return Err(MatrixError::bad_json("invalid username"));
        }
        let clean = sanitize_localpart(localpart);
        if clean.is_empty() || clean.len() > MAX_LOCALPART_LEN {
            return Err(MatrixError::bad_json("invalid username"));
        }
        if password.is_some_and(|p| p.len() > MAX_PASSWORD_LEN) {
            return Err(MatrixError::bad_json("password too long"));
        }
        if multipass_handle.is_some_and(|h| h.len() > MAX_ID_LEN || has_ascii_control(h)) {
            return Err(MatrixError::bad_json("invalid multipass_handle"));
        }
        let user_id = format!("@{}:{}", clean, self.config.server_name);
        if self.storage.get_user(&user_id).is_some() {
            return Err(MatrixError::user_in_use("User ID already taken"));
        }

        let password_hash = password.map(|p| hash_secret(&user_id, p));
        let user = UserRecord {
            user_id: user_id.clone(),
            localpart: clean,
            display_name: display_name.map(ToString::to_string),
            avatar_url: None,
            multipass_handle: multipass_handle.map(ToString::to_string),
            password_hash,
            created_at_ms: now_ms,
            devices: BTreeMap::new(),
        };
        self.storage
            .put_user(user)
            .map_err(|e| MatrixError::new(500, "M_UNKNOWN", e.to_string()))?;

        self.issue_device_session(&user_id, None, Some("SexOS Comms"), now_ms)
    }

    /// Mint a short-lived Multipass SSO login token protected by `shibari::Keeper`.
    ///
    /// If the user does not exist yet on this homeserver, it is automatically provisioned
    /// when the SSO token is exchanged via `POST /_matrix/client/v3/login`.
    pub fn create_multipass_sso_token(
        &mut self,
        localpart: &str,
        multipass_handle: &str,
        display_name: Option<&str>,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<MultipassSsoTicket, MatrixError> {
        if localpart.len() > MAX_ID_LEN {
            return Err(MatrixError::bad_json("invalid Multipass localpart"));
        }
        let clean = sanitize_localpart(localpart);
        if clean.is_empty() || clean.len() > MAX_LOCALPART_LEN {
            return Err(MatrixError::bad_json("invalid Multipass localpart"));
        }
        if multipass_handle.len() > MAX_ID_LEN || has_ascii_control(multipass_handle) {
            return Err(MatrixError::bad_json("invalid Multipass handle"));
        }

        self.prune_expired_sso(now_ms);

        let user_id = format!("@{}:{}", clean, self.config.server_name);
        let token = self.next_token("mpx_sso");
        let knot = self
            .shibari
            .tie(SHIBARI_MATRIX_OWNER, "multipass-sso", token.as_bytes())
            .map_err(|_| MatrixError::new(503, "M_LIMIT_EXCEEDED", "Shibari keeper full"))?;

        let expires_at_ms = now_ms.saturating_add(ttl_ms.max(10_000));
        self.pending_sso.insert(
            sso_token_digest(&token),
            PendingSso {
                user_id: user_id.clone(),
                multipass_handle: multipass_handle.to_string(),
                display_name: display_name.map(ToString::to_string),
                shibari_knot: knot,
                expires_at_ms,
            },
        );

        Ok(MultipassSsoTicket {
            login_token: token,
            user_id,
            multipass_handle: multipass_handle.to_string(),
            expires_at_ms,
        })
    }

    /// Authenticate via `m.login.token`, `m.login.sso`, `org.sexos.multipass.shibari`, or `m.login.password`.
    pub fn login(&mut self, req: &LoginRequest, now_ms: u64) -> Result<LoginResponse, MatrixError> {
        match req.login_type.as_str() {
            "m.login.token" | "m.login.sso" | "org.sexos.multipass.shibari" => {
                let token = req
                    .token
                    .as_deref()
                    .ok_or_else(|| MatrixError::bad_json("missing login token"))?;
                if token.is_empty()
                    || token.len() > MAX_TOKEN_LEN
                    || has_ascii_control_or_space(token)
                {
                    return Err(MatrixError::forbidden("invalid or already-used SSO token"));
                }

                let digest = sso_token_digest(token);
                let pending = self
                    .pending_sso
                    .remove(&digest)
                    .ok_or_else(|| MatrixError::forbidden("invalid or already-used SSO token"))?;

                // Verify secret inside Shibari RAM keeper in constant time and wipe immediately.
                let verified = self
                    .shibari
                    .with(SHIBARI_MATRIX_OWNER, pending.shibari_knot, |bytes| {
                        ct_eq(bytes, token.as_bytes())
                    })
                    .unwrap_or(false);
                let _ = self.shibari.untie(SHIBARI_MATRIX_OWNER, pending.shibari_knot);

                if !verified || now_ms > pending.expires_at_ms {
                    return Err(MatrixError::forbidden("Multipass SSO token expired or invalid"));
                }

                // Provision user if first SSO login.
                if self.storage.get_user(&pending.user_id).is_none() {
                    let localpart = pending
                        .user_id
                        .trim_start_matches('@')
                        .split(':')
                        .next()
                        .unwrap_or("user")
                        .to_string();
                    let user = UserRecord {
                        user_id: pending.user_id.clone(),
                        localpart,
                        display_name: pending.display_name.clone(),
                        avatar_url: None,
                        multipass_handle: Some(pending.multipass_handle.clone()),
                        password_hash: None,
                        created_at_ms: now_ms,
                        devices: BTreeMap::new(),
                    };
                    self.storage
                        .put_user(user)
                        .map_err(|e| MatrixError::new(500, "M_UNKNOWN", e.to_string()))?;
                }

                self.issue_device_session(
                    &pending.user_id,
                    req.device_id.as_deref(),
                    req.initial_device_display_name.as_deref(),
                    now_ms,
                )
            }
            "m.login.password" => {
                let raw_user = req
                    .user
                    .as_deref()
                    .or_else(|| {
                        req.identifier
                            .as_ref()
                            .and_then(|v| v.get("user"))
                            .and_then(|v| v.as_str())
                    })
                    .ok_or_else(|| MatrixError::bad_json("missing user"))?;
                let password = req
                    .password
                    .as_deref()
                    .ok_or_else(|| MatrixError::bad_json("missing password"))?;
                if raw_user.len() > MAX_ID_LEN || password.len() > MAX_PASSWORD_LEN {
                    return Err(MatrixError::forbidden("invalid credentials"));
                }

                let user_id = self.normalize_user_id(raw_user);
                let expected = self
                    .storage
                    .get_user(&user_id)
                    .and_then(|u| u.password_hash.clone());
                let candidate = hash_secret(&user_id, password);
                let valid = match expected.as_deref() {
                    Some(exp) => ct_eq(candidate.as_bytes(), exp.as_bytes()),
                    None => false,
                };
                if !valid {
                    return Err(MatrixError::forbidden("invalid credentials"));
                }

                self.issue_device_session(
                    &user_id,
                    req.device_id.as_deref(),
                    req.initial_device_display_name.as_deref(),
                    now_ms,
                )
            }
            other => Err(MatrixError::bad_json(format!(
                "unsupported login type: {other}"
            ))),
        }
    }

    /// Resolve a Bearer access token into an [`AuthSession`].
    pub fn authenticate(&self, token: &str) -> Result<AuthSession, MatrixError> {
        if token.is_empty() || token.len() > MAX_TOKEN_LEN || has_ascii_control_or_space(token) {
            return Err(MatrixError::unknown_token("Unrecognized access token"));
        }
        let (user_id, device_id) = self
            .storage
            .resolve_token(token)
            .ok_or_else(|| MatrixError::unknown_token("Unrecognized access token"))?;
        let device = self
            .storage
            .get_user(user_id)
            .and_then(|u| u.devices.get(device_id))
            .ok_or_else(|| MatrixError::unknown_token("Unrecognized access token"))?;
        if !ct_eq(device.access_token.as_bytes(), token.as_bytes()) {
            return Err(MatrixError::unknown_token("Unrecognized access token"));
        }
        Ok(AuthSession {
            user_id: user_id.to_string(),
            device_id: device_id.to_string(),
            access_token: token.to_string(),
        })
    }

    /// Invalidate the caller's access token (`POST /_matrix/client/v3/logout`).
    pub fn logout(&mut self, session: &AuthSession) -> Result<(), MatrixError> {
        self.storage.remove_token(&session.access_token);
        if let Some(user) = self.storage.get_user_mut(&session.user_id) {
            user.devices.remove(&session.device_id);
        }
        Ok(())
    }

    /// Create a Matrix room with initial state DAG (`POST /_matrix/client/v3/createRoom`).
    pub fn create_room(
        &mut self,
        session: &AuthSession,
        req: &CreateRoomRequest,
        now_ms: u64,
    ) -> Result<String, MatrixError> {
        let room_id = format!("!{}:{}", self.next_short_id("rm"), self.config.server_name);
        let is_public = matches!(
            req.visibility.as_deref().or(req.preset.as_deref()),
            Some("public") | Some("public_chat")
        );
        let is_encrypted = req.enable_e2ee.unwrap_or(!is_public);
        let canonical_alias = match req.room_alias_name.as_deref().filter(|a| !a.is_empty()) {
            Some(alias) => {
                if alias.len() > MAX_LOCALPART_LEN
                    || alias.contains(':')
                    || has_ascii_control_or_space(alias)
                {
                    return Err(MatrixError::bad_json("invalid room_alias_name"));
                }
                Some(format!("#{}:{}", alias, self.config.server_name))
            }
            None => None,
        };

        let room = RoomRecord {
            room_id: room_id.clone(),
            creator: session.user_id.clone(),
            room_version: "11".to_string(),
            name: req.name.clone(),
            topic: req.topic.clone(),
            canonical_alias: canonical_alias.clone(),
            is_encrypted,
            is_public,
            created_at_ms: now_ms,
            current_state: BTreeMap::new(),
            timeline: Vec::new(),
            members: BTreeMap::new(),
            txn_dedup: BTreeMap::new(),
            receipts: BTreeMap::new(),
        };
        self.storage
            .put_room(room)
            .map_err(|e| MatrixError::new(500, "M_UNKNOWN", e.to_string()))?;

        if let Some(alias) = canonical_alias {
            self.storage.set_room_alias(alias, room_id.clone());
        }

        // 1. m.room.create
        self.append_event_internal(
            &room_id,
            &session.user_id,
            "m.room.create",
            Some(""),
            json!({
                "creator": session.user_id,
                "room_version": "11"
            }),
            now_ms,
            None,
        )?;

        // 2. Creator m.room.member = join
        let display_name = self
            .storage
            .get_user(&session.user_id)
            .and_then(|u| u.display_name.clone());
        self.append_event_internal(
            &room_id,
            &session.user_id,
            "m.room.member",
            Some(&session.user_id),
            json!({
                "membership": "join",
                "displayname": display_name,
            }),
            now_ms,
            None,
        )?;
        if let Some(r) = self.storage.get_room_mut(&room_id) {
            r.members.insert(session.user_id.clone(), Membership::Join);
        }

        // 3. m.room.power_levels
        self.append_event_internal(
            &room_id,
            &session.user_id,
            "m.room.power_levels",
            Some(""),
            json!({
                "users": { &session.user_id: 100 },
                "users_default": 0,
                "events_default": 0,
                "state_default": 50,
                "ban": 50,
                "kick": 50,
                "invite": 0
            }),
            now_ms,
            None,
        )?;

        // 4. m.room.join_rules
        self.append_event_internal(
            &room_id,
            &session.user_id,
            "m.room.join_rules",
            Some(""),
            json!({
                "join_rule": if is_public { "public" } else { "invite" }
            }),
            now_ms,
            None,
        )?;

        // 5. Optional m.room.name & m.room.topic
        if let Some(name) = &req.name {
            self.append_event_internal(
                &room_id,
                &session.user_id,
                "m.room.name",
                Some(""),
                json!({ "name": name }),
                now_ms,
                None,
            )?;
        }
        if let Some(topic) = &req.topic {
            self.append_event_internal(
                &room_id,
                &session.user_id,
                "m.room.topic",
                Some(""),
                json!({ "topic": topic }),
                now_ms,
                None,
            )?;
        }

        // 6. E2EE Megolm room encryption state event
        if is_encrypted {
            self.append_event_internal(
                &room_id,
                &session.user_id,
                "m.room.encryption",
                Some(""),
                json!({
                    "algorithm": "m.megolm.v1.aes-sha2",
                    "rotation_period_ms": 604800000u64,
                    "rotation_period_msgs": 100u32
                }),
                now_ms,
                None,
            )?;
        }

        // 7. Invites
        for invitee in &req.invite {
            let _ = self.invite_user(session, &room_id, invitee, now_ms);
        }

        Ok(room_id)
    }

    /// Invite a user to a room (`POST /_matrix/client/v3/rooms/{roomId}/invite`).
    pub fn invite_user(
        &mut self,
        session: &AuthSession,
        room_id: &str,
        invitee: &str,
        now_ms: u64,
    ) -> Result<String, MatrixError> {
        self.ensure_member(room_id, &session.user_id, Membership::Join)?;
        let target = self.normalize_user_id(invitee);
        let ev = self.append_event_internal(
            room_id,
            &session.user_id,
            "m.room.member",
            Some(&target),
            json!({ "membership": "invite" }),
            now_ms,
            None,
        )?;
        if let Some(r) = self.storage.get_room_mut(room_id) {
            r.members.insert(target, Membership::Invite);
        }
        Ok(ev.event_id)
    }

    /// Join a room (`POST /_matrix/client/v3/rooms/{roomId}/join`).
    pub fn join_room(
        &mut self,
        session: &AuthSession,
        room_id_or_alias: &str,
        now_ms: u64,
    ) -> Result<String, MatrixError> {
        let room_id = self.resolve_room_id(room_id_or_alias)?;
        let (is_public, current_membership) = {
            let room = self
                .storage
                .get_room(&room_id)
                .ok_or_else(|| MatrixError::not_found("Room not found"))?;
            (room.is_public, room.members.get(&session.user_id).copied())
        };

        if matches!(current_membership, Some(Membership::Ban)) {
            return Err(MatrixError::forbidden("User is banned from this room"));
        }
        if !is_public && !matches!(current_membership, Some(Membership::Invite | Membership::Join))
        {
            return Err(MatrixError::forbidden("Room is invite-only"));
        }

        let display_name = self
            .storage
            .get_user(&session.user_id)
            .and_then(|u| u.display_name.clone());
        self.append_event_internal(
            &room_id,
            &session.user_id,
            "m.room.member",
            Some(&session.user_id),
            json!({
                "membership": "join",
                "displayname": display_name,
            }),
            now_ms,
            None,
        )?;
        if let Some(r) = self.storage.get_room_mut(&room_id) {
            r.members.insert(session.user_id.clone(), Membership::Join);
        }
        Ok(room_id)
    }

    /// Leave a room (`POST /_matrix/client/v3/rooms/{roomId}/leave`).
    pub fn leave_room(
        &mut self,
        session: &AuthSession,
        room_id: &str,
        now_ms: u64,
    ) -> Result<(), MatrixError> {
        let _ = self.storage.get_room(room_id).ok_or_else(|| MatrixError::not_found("Room not found"))?;
        self.append_event_internal(
            room_id,
            &session.user_id,
            "m.room.member",
            Some(&session.user_id),
            json!({ "membership": "leave" }),
            now_ms,
            None,
        )?;
        if let Some(r) = self.storage.get_room_mut(room_id) {
            r.members.insert(session.user_id.clone(), Membership::Leave);
        }
        Ok(())
    }

    /// Send a timeline event (`PUT /_matrix/client/v3/rooms/{roomId}/send/{eventType}/{txnId}`).
    pub fn send_event(
        &mut self,
        session: &AuthSession,
        room_id: &str,
        event_type: &str,
        txn_id: &str,
        content: Value,
        now_ms: u64,
    ) -> Result<MatrixEvent, MatrixError> {
        self.ensure_member(room_id, &session.user_id, Membership::Join)?;

        // Idempotency by (sender, txn_id) using hoisted scratch key (0 allocs).
        if let Some(room) = self.storage.get_room(room_id) {
            self.scratch_pair.0.clear();
            self.scratch_pair.0.push_str(&session.user_id);
            self.scratch_pair.1.clear();
            self.scratch_pair.1.push_str(txn_id);
            if let Some(existing_id) = room.txn_dedup.get(&self.scratch_pair) {
                if let Some(ev) = room.timeline.iter().find(|e| &e.event_id == existing_id) {
                    return Ok(ev.clone());
                }
            }
        }

        let ev = self.append_event_internal(
            room_id,
            &session.user_id,
            event_type,
            None,
            content,
            now_ms,
            Some(txn_id),
        )?;
        Ok(ev)
    }

    /// Send a state event (`PUT /_matrix/client/v3/rooms/{roomId}/state/{eventType}/{stateKey}`).
    pub fn send_state_event(
        &mut self,
        session: &AuthSession,
        room_id: &str,
        event_type: &str,
        state_key: &str,
        content: Value,
        now_ms: u64,
    ) -> Result<MatrixEvent, MatrixError> {
        self.ensure_member(room_id, &session.user_id, Membership::Join)?;
        self.append_event_internal(
            room_id,
            &session.user_id,
            event_type,
            Some(state_key),
            content,
            now_ms,
            None,
        )
    }

    /// Fetch timeline messages (`GET /_matrix/client/v3/rooms/{roomId}/messages`).
    pub fn get_messages(
        &self,
        session: &AuthSession,
        room_id: &str,
        limit: usize,
    ) -> Result<Value, MatrixError> {
        self.ensure_member(room_id, &session.user_id, Membership::Join)?;
        let room = self
            .storage
            .get_room(room_id)
            .ok_or_else(|| MatrixError::not_found("Room not found"))?;

        let cap = limit.clamp(1, 200);
        let start = room.timeline.len().saturating_sub(cap);
        let chunk: Vec<Value> = room.timeline[start..]
            .iter()
            .map(event_to_client_json)
            .collect();
        let end_tok = format!("s{}", self.storage.current_stream_pos());
        Ok(json!({
            "start": format!("s{}", start),
            "end": end_tok,
            "chunk": chunk
        }))
    }

    /// Incremental sync (`GET /_matrix/client/v3/sync`).
    pub fn sync(
        &mut self,
        session: &AuthSession,
        since: Option<&str>,
        now_ms: u64,
    ) -> Result<Value, MatrixError> {
        let since_pos = since
            .and_then(|s| s.strip_prefix('s'))
            .and_then(|n| n.parse::<u64>().ok())
            .unwrap_or(0);
        let next_pos = self.storage.current_stream_pos();

        // Prune expired typing notifications and drop empty room entries.
        self.typing.retain(|_, room_typing| {
            room_typing.retain(|_, exp| *exp > now_ms);
            !room_typing.is_empty()
        });

        let prev_batch = format!("s{since_pos}");
        let mut join_map = serde_json::Map::new();
        let mut invite_map = serde_json::Map::new();
        let mut leave_map = serde_json::Map::new();

        for room in self.storage.list_rooms() {
            let Some(&membership) = room.members.get(&session.user_id) else {
                continue;
            };

            match membership {
                Membership::Join => {
                    let mut state_events = Vec::new();
                    let mut timeline_events = Vec::new();
                    for ev in &room.timeline {
                        if since_pos == 0 || ev.stream_pos > since_pos {
                            let ev_json = event_to_client_json(ev);
                            if ev.state_key.is_some() {
                                state_events.push(ev_json.clone());
                            }
                            timeline_events.push(ev_json);
                        }
                    }

                    // Ephemeral events: typing + read receipts
                    let mut ephemeral_events = Vec::new();
                    if let Some(typers) = self.typing.get(&room.room_id) {
                        if !typers.is_empty() {
                            let users: Vec<Value> = typers
                                .keys()
                                .map(|u| Value::String(u.clone()))
                                .collect();
                            let mut content = serde_json::Map::new();
                            content.insert("user_ids".to_string(), Value::Array(users));
                            let mut ev = serde_json::Map::new();
                            ev.insert("type".to_string(), Value::String("m.typing".to_string()));
                            ev.insert("content".to_string(), Value::Object(content));
                            ephemeral_events.push(Value::Object(ev));
                        }
                    }
                    if !room.receipts.is_empty() {
                        let mut receipt_content = serde_json::Map::new();
                        for r in room.receipts.values() {
                            let entry = receipt_content
                                .entry(r.event_id.clone())
                                .or_insert_with(|| Value::Object(serde_json::Map::new()));
                            if let Value::Object(obj) = entry {
                                let rt = obj
                                    .entry(r.receipt_type.clone())
                                    .or_insert_with(|| Value::Object(serde_json::Map::new()));
                                if let Value::Object(rt_obj) = rt {
                                    let mut ts_obj = serde_json::Map::new();
                                    ts_obj.insert("ts".to_string(), Value::Number(r.ts_ms.into()));
                                    rt_obj.insert(r.user_id.clone(), Value::Object(ts_obj));
                                }
                            }
                        }
                        let mut ev = serde_json::Map::new();
                        ev.insert("type".to_string(), Value::String("m.receipt".to_string()));
                        ev.insert("content".to_string(), Value::Object(receipt_content));
                        ephemeral_events.push(Value::Object(ev));
                    }

                    if since_pos == 0 || !timeline_events.is_empty() || !ephemeral_events.is_empty()
                    {
                        let mut joined_count = 0usize;
                        let mut invited_count = 0usize;
                        for &m in room.members.values() {
                            match m {
                                Membership::Join => joined_count += 1,
                                Membership::Invite => invited_count += 1,
                                _ => {}
                            }
                        }
                        let mut state_obj = serde_json::Map::new();
                        state_obj.insert("events".to_string(), Value::Array(state_events));

                        let mut tl_obj = serde_json::Map::new();
                        tl_obj.insert("events".to_string(), Value::Array(timeline_events));
                        tl_obj.insert("limited".to_string(), Value::Bool(false));
                        tl_obj.insert("prev_batch".to_string(), Value::String(prev_batch.clone()));

                        let mut eph_obj = serde_json::Map::new();
                        eph_obj.insert("events".to_string(), Value::Array(ephemeral_events));

                        let mut sum_obj = serde_json::Map::new();
                        sum_obj.insert(
                            "m.joined_member_count".to_string(),
                            Value::Number((joined_count as u64).into()),
                        );
                        sum_obj.insert(
                            "m.invited_member_count".to_string(),
                            Value::Number((invited_count as u64).into()),
                        );

                        let mut room_obj = serde_json::Map::new();
                        room_obj.insert("state".to_string(), Value::Object(state_obj));
                        room_obj.insert("timeline".to_string(), Value::Object(tl_obj));
                        room_obj.insert("ephemeral".to_string(), Value::Object(eph_obj));
                        room_obj.insert("summary".to_string(), Value::Object(sum_obj));
                        join_map.insert(room.room_id.clone(), Value::Object(room_obj));
                    }
                }
                Membership::Invite => {
                    let invite_state: Vec<Value> = room
                        .timeline
                        .iter()
                        .filter(|e| e.state_key.is_some())
                        .map(event_to_client_json)
                        .collect();
                    let mut st_obj = serde_json::Map::new();
                    st_obj.insert("events".to_string(), Value::Array(invite_state));
                    let mut room_obj = serde_json::Map::new();
                    room_obj.insert("invite_state".to_string(), Value::Object(st_obj));
                    invite_map.insert(room.room_id.clone(), Value::Object(room_obj));
                }
                Membership::Leave | Membership::Ban => {
                    let mut new_events = Vec::new();
                    for ev in &room.timeline {
                        if ev.stream_pos > since_pos {
                            new_events.push(event_to_client_json(ev));
                        }
                    }
                    if !new_events.is_empty() {
                        let mut tl_obj = serde_json::Map::new();
                        tl_obj.insert("events".to_string(), Value::Array(new_events));
                        let mut room_obj = serde_json::Map::new();
                        room_obj.insert("timeline".to_string(), Value::Object(tl_obj));
                        leave_map.insert(room.room_id.clone(), Value::Object(room_obj));
                    }
                }
            }
        }

        let otk_counts = self.count_one_time_keys(&session.user_id, &session.device_id);

        Ok(json!({
            "next_batch": format!("s{}", next_pos),
            "rooms": {
                "join": Value::Object(join_map),
                "invite": Value::Object(invite_map),
                "leave": Value::Object(leave_map)
            },
            "presence": { "events": [] },
            "to_device": { "events": [] },
            "device_one_time_keys_count": otk_counts
        }))
    }

    /// Set typing status (`PUT /_matrix/client/v3/rooms/{roomId}/typing/{userId}`).
    pub fn set_typing(
        &mut self,
        session: &AuthSession,
        room_id: &str,
        typing: bool,
        timeout_ms: u64,
        now_ms: u64,
    ) -> Result<(), MatrixError> {
        self.ensure_member(room_id, &session.user_id, Membership::Join)?;
        let entry = self.typing.entry(room_id.to_string()).or_default();
        if typing {
            let ttl = timeout_ms.clamp(1_000, 120_000);
            entry.insert(session.user_id.clone(), now_ms.saturating_add(ttl));
        } else {
            entry.remove(&session.user_id);
        }
        Ok(())
    }

    /// Record a read receipt (`POST /_matrix/client/v3/rooms/{roomId}/receipt/{receiptType}/{eventId}`).
    pub fn send_receipt(
        &mut self,
        session: &AuthSession,
        room_id: &str,
        receipt_type: &str,
        event_id: &str,
        now_ms: u64,
    ) -> Result<(), MatrixError> {
        self.ensure_member(room_id, &session.user_id, Membership::Join)?;
        let room = self
            .storage
            .get_room_mut(room_id)
            .ok_or_else(|| MatrixError::not_found("Room not found"))?;
        room.receipts.insert(
            session.user_id.clone(),
            ReadReceipt {
                user_id: session.user_id.clone(),
                event_id: event_id.to_string(),
                receipt_type: receipt_type.to_string(),
                ts_ms: now_ms,
            },
        );
        Ok(())
    }

    /// Upload E2EE device keys and one-time keys (`POST /_matrix/client/v3/keys/upload`).
    pub fn keys_upload(
        &mut self,
        session: &AuthSession,
        req: &KeysUploadRequest,
    ) -> Result<Value, MatrixError> {
        if req.one_time_keys.len() > MAX_KEYS_PER_UPLOAD
            || req.fallback_keys.len() > MAX_KEYS_PER_UPLOAD
        {
            return Err(MatrixError::bad_json("too many keys in upload"));
        }
        if let Some(dk) = &req.device_keys {
            if dk.user_id != session.user_id || dk.device_id != session.device_id {
                return Err(MatrixError::forbidden(
                    "device_keys user_id/device_id must match authenticated session",
                ));
            }
        }
        let bundle = self
            .storage
            .get_key_bundle_mut(&session.user_id, &session.device_id);
        if let Some(dk) = &req.device_keys {
            bundle.device_keys = Some(dk.clone());
        }
        for (k, v) in &req.one_time_keys {
            bundle.one_time_keys.insert(k.clone(), v.clone());
        }
        for (k, v) in &req.fallback_keys {
            bundle.fallback_keys.insert(k.clone(), v.clone());
        }

        let counts = self.count_one_time_keys(&session.user_id, &session.device_id);
        Ok(json!({ "one_time_key_counts": counts }))
    }

    /// Query E2EE device keys (`POST /_matrix/client/v3/keys/query`).
    pub fn keys_query(&self, req: &KeysQueryRequest) -> Result<Value, MatrixError> {
        let mut device_keys_out = serde_json::Map::new();
        for (user_id, filter_devices) in &req.device_keys {
            let mut user_devices = serde_json::Map::new();
            for (device_id, bundle) in self.storage.list_user_key_bundles(user_id) {
                if !filter_devices.is_empty() && !filter_devices.iter().any(|d| d == device_id) {
                    continue;
                }
                if let Some(dk) = &bundle.device_keys {
                    if let Ok(val) = serde_json::to_value(dk) {
                        user_devices.insert(device_id.to_string(), val);
                    }
                }
            }
            device_keys_out.insert(user_id.clone(), Value::Object(user_devices));
        }
        let mut resp = serde_json::Map::new();
        resp.insert("device_keys".to_string(), Value::Object(device_keys_out));
        resp.insert("failures".to_string(), Value::Object(serde_json::Map::new()));
        Ok(Value::Object(resp))
    }

    /// Claim one-time keys for Olm session establishment (`POST /_matrix/client/v3/keys/claim`).
    pub fn keys_claim(&mut self, req: &KeysClaimRequest) -> Result<Value, MatrixError> {
        let mut claimed = serde_json::Map::new();
        for (user_id, dev_map) in &req.one_time_keys {
            let mut user_out = serde_json::Map::new();
            for (device_id, algo) in dev_map {
                // Probe immutably first so unknown (user_id, device_id) never insert empty bundles.
                let (otk_to_pop, fallback_copy) = {
                    let Some(bundle) = self.storage.get_key_bundle(user_id, device_id) else {
                        continue;
                    };
                    if let Some(key_id) = bundle
                        .one_time_keys
                        .keys()
                        .find(|k| key_matches_algo(k, algo))
                    {
                        (Some(key_id.clone()), None)
                    } else if let Some((fb_id, fb_val)) = bundle
                        .fallback_keys
                        .iter()
                        .find(|(k, _)| key_matches_algo(k, algo))
                    {
                        (None, Some((fb_id.clone(), fb_val.clone())))
                    } else {
                        continue;
                    }
                };

                let mut dev_out = serde_json::Map::new();
                if let Some(key_id) = otk_to_pop {
                    let bundle = self.storage.get_key_bundle_mut(user_id, device_id);
                    if let Some(val) = bundle.one_time_keys.remove(&key_id) {
                        dev_out.insert(key_id, val);
                    }
                } else if let Some((fb_id, fb_val)) = fallback_copy {
                    dev_out.insert(fb_id, fb_val);
                }

                if !dev_out.is_empty() {
                    user_out.insert(device_id.clone(), Value::Object(dev_out));
                }
            }
            if !user_out.is_empty() {
                claimed.insert(user_id.clone(), Value::Object(user_out));
            }
        }
        let mut resp = serde_json::Map::new();
        resp.insert("one_time_keys".to_string(), Value::Object(claimed));
        resp.insert("failures".to_string(), Value::Object(serde_json::Map::new()));
        Ok(Value::Object(resp))
    }

    /// Register or remove a pusher (`POST /_matrix/client/v3/pushers/set`).
    pub fn set_pusher(
        &mut self,
        session: &AuthSession,
        mut pusher: PusherRecord,
    ) -> Result<(), MatrixError> {
        pusher.user_id = session.user_id.clone();
        if pusher.kind.is_empty() {
            self.storage.remove_pusher(&session.user_id, &pusher.pushkey);
        } else {
            self.storage.set_pusher(pusher);
        }
        Ok(())
    }

    /// List pushers (`GET /_matrix/client/v3/pushers`).
    pub fn list_pushers(&self, session: &AuthSession) -> Value {
        let pushers: Vec<Value> = self
            .storage
            .list_pushers(&session.user_id)
            .into_iter()
            .filter_map(|p| serde_json::to_value(p).ok())
            .collect();
        json!({ "pushers": pushers })
    }

    /// Federation version endpoint (`GET /_matrix/federation/v1/version`).
    pub fn federation_version(&self) -> Value {
        json!({
            "server": {
                "name": self.config.server_software_name,
                "version": self.config.server_software_version
            }
        })
    }

    /// Ingest an inbound Matrix Federation transaction (`PUT /_matrix/federation/v1/send/{txnId}`).
    pub fn receive_federation_transaction(
        &mut self,
        txn_id: &str,
        txn: &FederationTransaction,
    ) -> Result<Value, MatrixError> {
        if !self.config.federation_enabled {
            return Err(MatrixError::forbidden("Federation disabled"));
        }
        if txn_id.is_empty() || txn_id.len() > MAX_ID_LEN || has_ascii_control(txn_id) {
            return Err(MatrixError::bad_json("invalid federation txn_id"));
        }
        if txn.origin.is_empty()
            || txn.origin.len() > MAX_ID_LEN
            || has_ascii_control(&txn.origin)
        {
            return Err(MatrixError::bad_json("invalid federation origin"));
        }
        if txn.pdus.len() > MAX_FED_PDUS_PER_TXN {
            return Err(MatrixError::bad_json("too many PDUs in federation transaction"));
        }
        let dedup_key = format!("{}:{}:{}", txn.origin.len(), txn.origin, txn_id);
        let mut results = serde_json::Map::new();
        if !self.storage.mark_federation_txn_seen(dedup_key) {
            return Ok(json!({ "pdus": {} }));
        }
        if txn.pdus.is_empty() {
            return Ok(json!({ "pdus": {} }));
        }

        // Fast O(N log M) dedup per room for multi-PDU batches, including intra-batch duplicates.
        if txn.pdus.len() >= 4 {
            let mut by_room: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
            for (idx, pdu) in txn.pdus.iter().enumerate() {
                if pdu.event_id.is_empty()
                    || pdu.event_id.len() > MAX_ID_LEN
                    || has_ascii_control(&pdu.event_id)
                {
                    let mut err = serde_json::Map::new();
                    err.insert("error".to_string(), Value::String("Invalid event_id".to_string()));
                    results.insert(pdu.event_id.clone(), Value::Object(err));
                    continue;
                }
                by_room.entry(pdu.room_id.as_str()).or_default().push(idx);
            }
            for (room_id, indices) in by_room {
                let Some(room) = self.storage.get_room(room_id) else {
                    for idx in indices {
                        let mut err = serde_json::Map::new();
                        err.insert(
                            "error".to_string(),
                            Value::String("Unknown room on local homeserver".to_string()),
                        );
                        results.insert(txn.pdus[idx].event_id.clone(), Value::Object(err));
                    }
                    continue;
                };
                let mut known: BTreeSet<&str> =
                    room.timeline.iter().map(|e| e.event_id.as_str()).collect();
                let mut to_insert = Vec::new();
                for idx in indices {
                    let eid = txn.pdus[idx].event_id.as_str();
                    if known.insert(eid) {
                        to_insert.push(idx);
                    }
                    results.insert(txn.pdus[idx].event_id.clone(), Value::Object(serde_json::Map::new()));
                }
                let mut assigned = Vec::with_capacity(to_insert.len());
                for idx in to_insert {
                    let mut incoming = txn.pdus[idx].clone();
                    incoming.stream_pos = self.storage.next_stream_pos();
                    assigned.push(incoming);
                }
                if let Some(room_mut) = self.storage.get_room_mut(room_id) {
                    room_mut.timeline.reserve(assigned.len());
                    for incoming in assigned {
                        if let Some(sk) = &incoming.state_key {
                            room_mut
                                .current_state
                                .insert((incoming.event_type.clone(), sk.clone()), incoming.event_id.clone());
                        }
                        room_mut.timeline.push(incoming);
                    }
                }
            }
            let mut resp = serde_json::Map::new();
            resp.insert("pdus".to_string(), Value::Object(results));
            return Ok(Value::Object(resp));
        }

        for pdu in &txn.pdus {
            if pdu.event_id.is_empty()
                || pdu.event_id.len() > MAX_ID_LEN
                || has_ascii_control(&pdu.event_id)
            {
                let mut err = serde_json::Map::new();
                err.insert("error".to_string(), Value::String("Invalid event_id".to_string()));
                results.insert(pdu.event_id.clone(), Value::Object(err));
                continue;
            }
            let should_insert = match self.storage.get_room(&pdu.room_id) {
                Some(room) => Some(!room.timeline.iter().any(|e| e.event_id == pdu.event_id)),
                None => None,
            };
            match should_insert {
                Some(true) => {
                    let mut incoming = pdu.clone();
                    incoming.stream_pos = self.storage.next_stream_pos();
                    if let Some(room_mut) = self.storage.get_room_mut(&pdu.room_id) {
                        if let Some(sk) = &incoming.state_key {
                            room_mut
                                .current_state
                                .insert((incoming.event_type.clone(), sk.clone()), incoming.event_id.clone());
                        }
                        room_mut.timeline.push(incoming);
                    }
                    results.insert(pdu.event_id.clone(), Value::Object(serde_json::Map::new()));
                }
                Some(false) => {
                    results.insert(pdu.event_id.clone(), Value::Object(serde_json::Map::new()));
                }
                None => {
                    let mut err = serde_json::Map::new();
                    err.insert(
                        "error".to_string(),
                        Value::String("Unknown room on local homeserver".to_string()),
                    );
                    results.insert(pdu.event_id.clone(), Value::Object(err));
                }
            }
        }
        let mut resp = serde_json::Map::new();
        resp.insert("pdus".to_string(), Value::Object(results));
        Ok(Value::Object(resp))
    }

    /// Queue an outbound federation event to a remote server.
    pub fn queue_federation_event(
        &mut self,
        destination: &str,
        event: MatrixEvent,
        now_ms: u64,
    ) -> String {
        let txn_id = self.next_short_id("ftxn");
        self.storage.push_federation_outbox(FederationOutboxItem {
            destination: destination.to_string(),
            txn_id: txn_id.clone(),
            event,
            queued_at_ms: now_ms,
        });
        txn_id
    }

    // --- Internal helpers ---

    fn prune_expired_sso(&mut self, now_ms: u64) {
        let mut expired = Vec::new();
        for (&digest, pending) in &self.pending_sso {
            if now_ms > pending.expires_at_ms {
                expired.push((digest, pending.shibari_knot));
            }
        }
        for (digest, knot) in expired {
            self.pending_sso.remove(&digest);
            let _ = self.shibari.untie(SHIBARI_MATRIX_OWNER, knot);
        }
    }

    fn issue_device_session(
        &mut self,
        user_id: &str,
        requested_device_id: Option<&str>,
        display_name: Option<&str>,
        now_ms: u64,
    ) -> Result<LoginResponse, MatrixError> {
        let device_id = match requested_device_id.filter(|d| !d.is_empty()) {
            Some(d) => {
                if d.len() > MAX_ID_LEN || has_ascii_control(d) {
                    return Err(MatrixError::bad_json("invalid device_id"));
                }
                d.to_string()
            }
            None => self.next_short_id("DEV").to_uppercase(),
        };
        let access_token = self.next_token("syt_sex");

        let device = DeviceRecord {
            device_id: device_id.clone(),
            display_name: display_name.map(ToString::to_string),
            created_at_ms: now_ms,
            last_seen_ms: now_ms,
            access_token: access_token.clone(),
        };

        let user = self
            .storage
            .get_user_mut(user_id)
            .ok_or_else(|| MatrixError::not_found("User not found"))?;
        if let Some(old) = user.devices.insert(device_id.clone(), device) {
            self.storage.remove_token(&old.access_token);
        }
        self.storage
            .index_token(access_token.clone(), user_id.to_string(), device_id.clone());

        Ok(LoginResponse {
            user_id: user_id.to_string(),
            access_token,
            device_id,
            home_server: self.config.server_name.clone(),
            well_known: self.well_known_client(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn append_event_internal(
        &mut self,
        room_id: &str,
        sender: &str,
        event_type: &str,
        state_key: Option<&str>,
        content: Value,
        now_ms: u64,
        txn_id: Option<&str>,
    ) -> Result<MatrixEvent, MatrixError> {
        let (prev_events, auth_events, depth) = {
            let room = self
                .storage
                .get_room(room_id)
                .ok_or_else(|| MatrixError::not_found("Room not found"))?;
            let prev = room
                .timeline
                .last()
                .map(|e| vec![e.event_id.clone()])
                .unwrap_or_default();
            let mut auth = Vec::with_capacity(3);
            for (ev_type, state_key) in [
                ("m.room.create", ""),
                ("m.room.power_levels", ""),
                ("m.room.member", sender),
            ] {
                self.scratch_pair.0.clear();
                self.scratch_pair.0.push_str(ev_type);
                self.scratch_pair.1.clear();
                self.scratch_pair.1.push_str(state_key);
                if let Some(eid) = room.current_state.get(&self.scratch_pair) {
                    auth.push(eid.clone());
                }
            }
            let next_depth = room
                .timeline
                .last()
                .map(|e| e.depth.saturating_add(1))
                .unwrap_or(1);
            (prev, auth, next_depth)
        };

        let stream_pos = self.storage.next_stream_pos();
        let event_id = compute_event_id(
            room_id,
            sender,
            event_type,
            state_key,
            &content,
            now_ms,
            stream_pos,
        );

        let unsigned = txn_id.map(|t| json!({ "transaction_id": t }));
        let ev = MatrixEvent {
            event_id: event_id.clone(),
            room_id: room_id.to_string(),
            sender: sender.to_string(),
            event_type: event_type.to_string(),
            state_key: state_key.map(ToString::to_string),
            content,
            origin_server_ts: now_ms,
            depth,
            prev_events,
            auth_events,
            stream_pos,
            unsigned,
        };

        let room = self
            .storage
            .get_room_mut(room_id)
            .ok_or_else(|| MatrixError::not_found("Room not found"))?;
        if let Some(sk) = state_key {
            room.current_state
                .insert((event_type.to_string(), sk.to_string()), event_id.clone());
            if event_type == "m.room.name" {
                room.name = ev
                    .content
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
            } else if event_type == "m.room.topic" {
                room.topic = ev
                    .content
                    .get("topic")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
            }
        }
        if let Some(tid) = txn_id {
            room.txn_dedup
                .insert((sender.to_string(), tid.to_string()), event_id);
        }
        room.timeline.push(ev.clone());
        Ok(ev)
    }

    fn ensure_member(
        &self,
        room_id: &str,
        user_id: &str,
        required: Membership,
    ) -> Result<(), MatrixError> {
        let room = self
            .storage
            .get_room(room_id)
            .ok_or_else(|| MatrixError::not_found("Room not found"))?;
        match room.members.get(user_id) {
            Some(m) if *m == required => Ok(()),
            _ => Err(MatrixError::forbidden("User is not a member of this room")),
        }
    }

    fn resolve_room_id(&self, room_id_or_alias: &str) -> Result<String, MatrixError> {
        if room_id_or_alias.starts_with('#') {
            self.storage
                .resolve_room_alias(room_id_or_alias)
                .map(ToString::to_string)
                .ok_or_else(|| MatrixError::not_found("Room alias not found"))
        } else {
            Ok(room_id_or_alias.to_string())
        }
    }

    fn normalize_user_id(&self, raw: &str) -> String {
        if raw.starts_with('@') && raw.contains(':') {
            raw.to_string()
        } else {
            format!(
                "@{}:{}",
                sanitize_localpart(raw.trim_start_matches('@')),
                self.config.server_name
            )
        }
    }

    fn count_one_time_keys(&self, user_id: &str, device_id: &str) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        if let Some(bundle) = self.storage.get_key_bundle(user_id, device_id) {
            for key_id in bundle.one_time_keys.keys() {
                let algo = key_id.split(':').next().unwrap_or("unknown");
                if let Some(c) = counts.get_mut(algo) {
                    *c += 1;
                } else {
                    counts.insert(algo.to_string(), 1);
                }
            }
        }
        counts
    }

    fn next_short_id(&mut self, prefix: &str) -> String {
        let n = self.nonce;
        self.nonce = self.nonce.wrapping_add(1);
        let mut hasher = Sha256::new();
        hasher.update(prefix.as_bytes());
        hasher.update(self.config.server_name.as_bytes());
        hasher.update(n.to_le_bytes());
        let digest = hasher.finalize();
        let mut out = String::with_capacity(prefix.len() + 1 + 12);
        out.push_str(prefix);
        out.push('_');
        push_hex_lower(&mut out, &digest[..6]);
        out
    }

    fn next_token(&mut self, prefix: &str) -> String {
        let n = self.nonce;
        self.nonce = self.nonce.wrapping_add(1);
        let mut hasher = Sha256::new();
        hasher.update(prefix.as_bytes());
        hasher.update(self.config.server_name.as_bytes());
        hasher.update(n.to_le_bytes());
        hasher.update(b":sex-comms-v1");
        let digest = hasher.finalize();
        let mut b64 = [0u8; 32];
        let b64_len = URL_SAFE_NO_PAD
            .encode_slice(&digest[..24], &mut b64)
            .unwrap_or(0);
        let mut out = String::with_capacity(prefix.len() + 1 + b64_len);
        out.push_str(prefix);
        out.push('_');
        if let Ok(s) = core::str::from_utf8(&b64[..b64_len]) {
            out.push_str(s);
        }
        out
    }
}

fn sanitize_localpart(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'=' | b'/') {
            out.push(b.to_ascii_lowercase() as char);
        }
    }
    out
}

fn hash_secret(salt: &str, secret: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"sex-comms-pw-v1:");
    hasher.update(salt.as_bytes());
    hasher.update(b":");
    hasher.update(secret.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    push_hex_lower(&mut out, &digest);
    out
}

fn compute_event_id(
    room_id: &str,
    sender: &str,
    event_type: &str,
    state_key: Option<&str>,
    content: &Value,
    origin_server_ts: u64,
    stream_pos: u64,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(room_id.as_bytes());
    hasher.update(sender.as_bytes());
    hasher.update(event_type.as_bytes());
    if let Some(sk) = state_key {
        hasher.update(sk.as_bytes());
    }
    let _ = write!(HashWriter(&mut hasher), "{content}");
    hasher.update(origin_server_ts.to_le_bytes());
    hasher.update(stream_pos.to_le_bytes());
    let digest = hasher.finalize();
    let mut b64 = [0u8; 32];
    let b64_len = URL_SAFE_NO_PAD
        .encode_slice(&digest[..24], &mut b64)
        .unwrap_or(0);
    let mut out = String::with_capacity(1 + b64_len);
    out.push('$');
    if let Ok(s) = core::str::from_utf8(&b64[..b64_len]) {
        out.push_str(s);
    }
    out
}

pub fn event_to_client_json(ev: &MatrixEvent) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("event_id".to_string(), Value::String(ev.event_id.clone()));
    obj.insert("room_id".to_string(), Value::String(ev.room_id.clone()));
    obj.insert("sender".to_string(), Value::String(ev.sender.clone()));
    obj.insert("type".to_string(), Value::String(ev.event_type.clone()));
    obj.insert("content".to_string(), ev.content.clone());
    obj.insert(
        "origin_server_ts".to_string(),
        Value::Number(ev.origin_server_ts.into()),
    );
    if let Some(sk) = &ev.state_key {
        obj.insert("state_key".to_string(), Value::String(sk.clone()));
    }
    if let Some(u) = &ev.unsigned {
        obj.insert("unsigned".to_string(), u.clone());
    }
    Value::Object(obj)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemoryCommsStorage;

    fn test_core() -> MatrixCore<MemoryCommsStorage> {
        MatrixCore::new(MatrixConfig::default(), MemoryCommsStorage::new())
    }

    #[test]
    fn ct_eq_correctness_equal_single_bit_length_and_empty() {
        assert!(ct_eq(b"", b""));
        assert!(!ct_eq(b"", b"a"));
        assert!(!ct_eq(b"a", b""));
        assert!(ct_eq(b"mpx_sso_secret_token_0123456789", b"mpx_sso_secret_token_0123456789"));

        // Single-bit differences at every byte and bit offset.
        let base = b"syt_sex_0123456789abcdef_ABCDEF";
        for idx in 0..base.len() {
            for bit in 0..8 {
                let mut mutated = *base;
                mutated[idx] ^= 1 << bit;
                assert!(!ct_eq(base, &mutated));
                assert!(!ct_eq(&mutated, base));
            }
        }

        // Prefix and length mismatches.
        assert!(!ct_eq(b"prefix", b"prefix_extra"));
        assert!(!ct_eq(b"prefix_extra", b"prefix"));
    }

    #[test]
    fn sso_token_verification_accepts_valid_and_rejects_forged_injected_or_expired() {
        let mut core = test_core();

        for login_type in ["m.login.sso", "m.login.token", "org.sexos.multipass.shibari"] {
            let ticket = core
                .create_multipass_sso_token("alice", "alice.sexos.local", Some("Alice"), 30_000, 1_000)
                .unwrap();

            // Single-bit tampering fails without consuming the valid ticket.
            let mut tampered = ticket.login_token.clone().into_bytes();
            let last = tampered.len() - 1;
            tampered[last] ^= 1;
            let tampered_str = String::from_utf8(tampered).unwrap_or_else(|_| "bad".to_string());
            let bad_req = LoginRequest {
                login_type: login_type.to_string(),
                user: None,
                identifier: None,
                password: None,
                token: Some(tampered_str),
                device_id: None,
                initial_device_display_name: None,
            };
            assert_eq!(core.login(&bad_req, 1_100).unwrap_err().errcode, "M_FORBIDDEN");

            // Control/CRLF injection, empty, and oversized tokens fail cleanly.
            for bad_tok in [
                String::new(),
                format!("{}\r\nX-Injected: 1", ticket.login_token),
                "x".repeat(MAX_TOKEN_LEN + 1),
            ] {
                let inj_req = LoginRequest {
                    login_type: login_type.to_string(),
                    user: None,
                    identifier: None,
                    password: None,
                    token: Some(bad_tok),
                    device_id: None,
                    initial_device_display_name: None,
                };
                assert_eq!(core.login(&inj_req, 1_100).unwrap_err().errcode, "M_FORBIDDEN");
            }

            // Valid token succeeds once, then replay fails.
            let ok_req = LoginRequest {
                login_type: login_type.to_string(),
                user: None,
                identifier: None,
                password: None,
                token: Some(ticket.login_token.clone()),
                device_id: Some("DEV_OK".to_string()),
                initial_device_display_name: None,
            };
            let resp = core.login(&ok_req, 1_200).unwrap();
            assert_eq!(resp.user_id, "@alice:comms.sexos.local");
            assert!(core.authenticate(&resp.access_token).is_ok());
            assert_eq!(core.login(&ok_req, 1_250).unwrap_err().errcode, "M_FORBIDDEN");
        }

        // Expired token is rejected and its Shibari knot is wiped.
        let exp_ticket = core
            .create_multipass_sso_token("bob", "bob.sexos.local", None, 10_000, 10_000)
            .unwrap();
        let exp_req = LoginRequest {
            login_type: "m.login.sso".to_string(),
            user: None,
            identifier: None,
            password: None,
            token: Some(exp_ticket.login_token),
            device_id: None,
            initial_device_display_name: None,
        };
        assert_eq!(core.login(&exp_req, 25_000).unwrap_err().errcode, "M_FORBIDDEN");
    }

    #[test]
    fn expired_sso_tickets_prune_and_input_injection_guards_hold() {
        let mut core = test_core();

        // Mint 4,200 short-lived tickets across advancing timestamps; pruning prevents
        // Shibari keeper (limit 4096) exhaustion.
        for i in 0..4_200u64 {
            core.create_multipass_sso_token(
                "carol",
                "carol.sexos.local",
                None,
                10_000,
                i * 20_000,
            )
            .unwrap();
        }

        // Password verification uses CT compare and rejects single-bit/unknown/oversized.
        let reg = core
            .register_user("dave", Some("hunter2-secret"), Some("Dave"), None, 100_000)
            .unwrap();
        assert!(core.authenticate(&reg.access_token).is_ok());
        assert!(core.authenticate("bad\r\ntoken").is_err());
        assert!(core.authenticate(&"a".repeat(MAX_TOKEN_LEN + 1)).is_err());

        let bad_pw = LoginRequest {
            login_type: "m.login.password".to_string(),
            user: Some("dave".to_string()),
            identifier: None,
            password: Some("hunter2-secreu".to_string()),
            token: None,
            device_id: None,
            initial_device_display_name: None,
        };
        assert_eq!(core.login(&bad_pw, 100_100).unwrap_err().errcode, "M_FORBIDDEN");

        let bad_dev = LoginRequest {
            login_type: "m.login.password".to_string(),
            user: Some("dave".to_string()),
            identifier: None,
            password: Some("hunter2-secret".to_string()),
            token: None,
            device_id: Some("BAD\r\nDEV".to_string()),
            initial_device_display_name: None,
        };
        assert_eq!(core.login(&bad_dev, 100_100).unwrap_err().errcode, "M_BAD_JSON");

        let session = core.authenticate(&reg.access_token).unwrap();
        let bad_alias = CreateRoomRequest {
            room_alias_name: Some("evil:other.org".to_string()),
            ..CreateRoomRequest::default()
        };
        assert_eq!(
            core.create_room(&session, &bad_alias, 100_200)
                .unwrap_err()
                .errcode,
            "M_BAD_JSON"
        );
    }

    #[test]
    fn reissuing_same_device_revokes_superseded_token_and_authenticate_fails_closed() {
        let mut core = test_core();
        let login1 = core
            .register_user("erin", Some("secret-pass"), Some("Erin"), None, 1_000)
            .unwrap();
        let tok1 = login1.access_token.clone();
        let dev = login1.device_id.clone();

        // Re-login using the same device_id mints tok2 and revokes tok1.
        let login2 = core
            .login(
                &LoginRequest {
                    login_type: "m.login.password".to_string(),
                    user: Some("erin".to_string()),
                    identifier: None,
                    password: Some("secret-pass".to_string()),
                    token: None,
                    device_id: Some(dev.clone()),
                    initial_device_display_name: None,
                },
                2_000,
            )
            .unwrap();
        let tok2 = login2.access_token.clone();
        assert_ne!(tok1, tok2);
        assert!(core.storage.resolve_token(&tok1).is_none());
        assert_eq!(core.authenticate(&tok1).unwrap_err().errcode, "M_UNKNOWN_TOKEN");

        let sess2 = core.authenticate(&tok2).unwrap();
        core.logout(&sess2).unwrap();

        // Even if a stale index entry existed after device removal, authenticate fails closed.
        assert_eq!(core.authenticate(&tok1).unwrap_err().errcode, "M_UNKNOWN_TOKEN");
        assert_eq!(core.authenticate(&tok2).unwrap_err().errcode, "M_UNKNOWN_TOKEN");
        core.storage
            .index_token(tok1.clone(), login1.user_id, dev);
        assert_eq!(core.authenticate(&tok1).unwrap_err().errcode, "M_UNKNOWN_TOKEN");
    }
}
