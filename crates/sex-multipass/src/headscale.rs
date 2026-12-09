// SPDX-License-Identifier: GPL-3.0-only
//! Multipass Headscale Admin, Device Token Minting, and Expiring Guest Passes.
//!
//! Provides a `#![no_std]` + `alloc` Leeloo-native control plane for:
//! - Headscale / Tailnet users, nodes, CGNAT IPv4 allocation (`100.64.0.0/10`),
//!   preauth keys, subnet routes, exit nodes, and ACL policies;
//! - Scoped, revocable per-device app tokens for external clients
//!   (Infuse, Swiftfin, Symfonium, Immich mobile, S3, DAV);
//! - Expiring Multipass Guest Pass tokens for sharing Quil Cloud documents,
//!   Gaze photo albums, Brootlite watch parties, and Matrix video rooms.
//!
//! All minted raw secrets (preauth keys, device app tokens, guest passes) are stored
//! in a RAM-only [`shibari::Keeper`] under Multipass's protection domain and untied
//! immediately upon revocation or expiration pruning. Verification compares salted
//! SHA-256 digests in constant time so callers never retrieve raw tokens from storage.

use crate::server_trousseau::hex_encode;
use crate::{ApiError, Result};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use shibari::{Keeper, Knot, Owner};

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let d = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

fn ct_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn token_digest(salt: &[u8; 32], raw_token: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"sexos-multipass-token-v1:");
    h.update(salt);
    h.update(raw_token.as_bytes());
    let d = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

fn format_ipv4(ip: [u8; 4]) -> String {
    format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3])
}

// ============================================================================
// Headscale / Tailnet Control Plane
// ============================================================================

/// A Tailnet user bound to a Leeloo Multipass principal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailnetUser {
    pub id: u64,
    pub name: String,
    pub multipass_principal: String,
    pub created_at: u64,
    pub disabled: bool,
}

/// A Tailnet node registered under a user.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailnetNode {
    pub id: u64,
    pub user_id: u64,
    pub name: String,
    pub given_name: String,
    pub node_key: String,
    pub ipv4: [u8; 4],
    pub tags: Vec<String>,
    pub advertised_routes: Vec<String>,
    pub approved_routes: Vec<String>,
    pub advertises_exit_node: bool,
    pub exit_node_approved: bool,
    pub online: bool,
    pub last_seen: u64,
    pub created_at: u64,
}

impl TailnetNode {
    pub fn ipv4_string(&self) -> String {
        format_ipv4(self.ipv4)
    }

    pub fn is_active_exit_node(&self) -> bool {
        self.advertises_exit_node && self.exit_node_approved
    }
}

/// Pre-authentication key metadata (the raw secret lives in Shibari).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreauthKeyRecord {
    pub id: u64,
    pub user_id: u64,
    pub key_prefix: String,
    pub key_hash: [u8; 32],
    #[serde(skip)]
    pub shibari_knot: Option<Knot>,
    pub reusable: bool,
    pub ephemeral: bool,
    pub used_count: u32,
    pub expires_at: u64,
    pub revoked: bool,
    pub acl_tags: Vec<String>,
    pub created_at: u64,
}

/// ACL rule action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AclAction {
    Accept,
    Deny,
}

/// One Tailnet ACL rule (`src` -> `dst`, where `dst` entries are `target:port` or `target:*`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AclRule {
    pub action: AclAction,
    pub src: Vec<String>,
    pub dst: Vec<String>,
    pub note: String,
}

/// Tailnet ACL policy document (compatible with Headscale JSON policy semantics).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AclPolicy {
    pub groups: BTreeMap<String, Vec<String>>,
    pub tag_owners: BTreeMap<String, Vec<String>>,
    /// Map of CIDR route (e.g. `"192.168.1.0/24"`) -> list of tags/groups/users auto-approved.
    pub auto_approvers_routes: BTreeMap<String, Vec<String>>,
    /// List of tags/groups/users auto-approved as exit nodes.
    pub auto_approvers_exit_node: Vec<String>,
    pub rules: Vec<AclRule>,
}

// ============================================================================
// Scoped Revocable Per-Device App Tokens
// ============================================================================

/// External client / protocol scope for a revocable per-device app token.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AppTokenScope {
    /// Infuse video player (Apple TV / iOS / macOS) — media library & direct streaming.
    Infuse,
    /// Swiftfin native Jellyfin client — playback & watch progress.
    Swiftfin,
    /// Symfonium Android music client — OpenSubsonic / Navidrome streaming.
    Symfonium,
    /// Immich mobile photo backup & album sync client.
    ImmichMobile,
    /// Scoped S3-compatible object storage client.
    S3,
    /// CalDAV / CardDAV / WebDAV sync client.
    Dav,
    /// Custom application scope.
    Custom(String),
}

impl AppTokenScope {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Infuse => "infuse",
            Self::Swiftfin => "swiftfin",
            Self::Symfonium => "symfonium",
            Self::ImmichMobile => "immich_mobile",
            Self::S3 => "s3",
            Self::Dav => "dav",
            Self::Custom(s) => s.as_str(),
        }
    }
}

/// Fine-grained capability granted to a device app token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TokenPermission {
    Read,
    Write,
    Upload,
    Stream,
    Sync,
    Admin,
}

/// Metadata for a minted, revocable per-device app token.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceAppToken {
    pub id: u64,
    pub principal: String,
    pub device_name: String,
    pub scope: AppTokenScope,
    pub permissions: Vec<TokenPermission>,
    /// Optional resource prefixes (e.g. S3 buckets `"media/"`, DAV collections `"/calendars/home"`).
    /// Empty means all resources within the scope.
    pub resource_prefixes: Vec<String>,
    pub token_prefix: String,
    pub token_hash: [u8; 32],
    #[serde(skip)]
    pub shibari_knot: Option<Knot>,
    pub issued_at: u64,
    pub expires_at: Option<u64>,
    pub last_used: u64,
    pub revoked: bool,
}

/// Verified claim returned when a device app token passes validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedDeviceToken {
    pub token_id: u64,
    pub principal: String,
    pub device_name: String,
    pub scope: AppTokenScope,
    pub permissions: Vec<TokenPermission>,
}

// ============================================================================
// Expiring Multipass Guest Pass Tokens
// ============================================================================

/// Shareable SexOS Server resource target for an expiring Multipass Guest Pass.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuestPassTarget {
    /// A shared Quil Cloud document.
    QuilCloudDoc { doc_id: String },
    /// A shared Gaze / Immich photo album.
    GazePhotoAlbum { album_id: String },
    /// A Brootlite synchronized watch party room.
    BrootliteWatchParty { room_id: String },
    /// A Matrix / Element Call video room.
    MatrixVideoRoom { room_id: String },
}

impl GuestPassTarget {
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::QuilCloudDoc { .. } => "quil_cloud_doc",
            Self::GazePhotoAlbum { .. } => "gaze_photo_album",
            Self::BrootliteWatchParty { .. } => "brootlite_watch_party",
            Self::MatrixVideoRoom { .. } => "matrix_video_room",
        }
    }
}

/// An expiring Multipass Guest Pass record (secret stored in Shibari).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuestPass {
    pub id: u64,
    pub issuer_principal: String,
    pub guest_label: String,
    pub target: GuestPassTarget,
    pub read_only: bool,
    pub max_uses: Option<u32>,
    pub uses: u32,
    pub issued_at: u64,
    pub expires_at: u64,
    pub revoked: bool,
    pub token_prefix: String,
    pub token_hash: [u8; 32],
    #[serde(skip)]
    pub shibari_knot: Option<Knot>,
}

/// Verified claim returned on successful guest pass redemption.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestPassClaim {
    pub pass_id: u64,
    pub issuer_principal: String,
    pub guest_label: String,
    pub target: GuestPassTarget,
    pub read_only: bool,
    pub remaining_uses: Option<u32>,
    pub expires_at: u64,
}

/// Audit log entry for Headscale & Multipass SSO token operations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEvent {
    pub timestamp: u64,
    pub actor: String,
    pub action: String,
    pub target: String,
}

// ============================================================================
// HeadscaleManager + Multipass->Shibari SSO Bridge
// ============================================================================

/// Leeloo-native Headscale admin + scoped device token + guest pass manager,
/// backed by a RAM-only [`shibari::Keeper`].
pub struct HeadscaleManager {
    pub base_domain: String,
    owner: Owner,
    keeper: Keeper,
    hash_salt: [u8; 32],
    next_id: u64,
    next_ip_offset: u32,
    users: BTreeMap<u64, TailnetUser>,
    nodes: BTreeMap<u64, TailnetNode>,
    preauth_keys: BTreeMap<u64, PreauthKeyRecord>,
    policy: AclPolicy,
    device_tokens: BTreeMap<u64, DeviceAppToken>,
    guest_passes: BTreeMap<u64, GuestPass>,
    pub audit: Vec<AuditEvent>,
}

impl HeadscaleManager {
    /// Create a new manager for `base_domain` (e.g. `"tailnet.internal"`).
    /// `hash_salt` should be derived from the server's Multipass key or CSPRNG.
    pub fn new(base_domain: impl Into<String>, owner: Owner, keeper: Keeper, hash_salt: [u8; 32]) -> Self {
        Self {
            base_domain: base_domain.into(),
            owner,
            keeper,
            hash_salt,
            next_id: 1,
            next_ip_offset: 1, // starts at 100.64.0.1
            users: BTreeMap::new(),
            nodes: BTreeMap::new(),
            preauth_keys: BTreeMap::new(),
            policy: AclPolicy::default(),
            device_tokens: BTreeMap::new(),
            guest_passes: BTreeMap::new(),
            audit: Vec::new(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn alloc_ipv4(&mut self) -> Result<[u8; 4]> {
        // 100.64.0.0/10 -> 100.64.0.1 .. 100.127.255.254
        if self.next_ip_offset >= (64 * 65536 - 2) {
            return Err(ApiError::new("ip_pool_exhausted", "tailnet IPv4 pool exhausted"));
        }
        let off = self.next_ip_offset;
        self.next_ip_offset += 1;
        let b1 = 64 + ((off >> 16) as u8 & 0x3f);
        let b2 = ((off >> 8) & 0xff) as u8;
        let b3 = (off & 0xff) as u8;
        Ok([100, b1, b2, b3])
    }

    fn record_audit(&mut self, timestamp: u64, actor: &str, action: &str, target: &str) {
        self.audit.push(AuditEvent {
            timestamp,
            actor: actor.into(),
            action: action.into(),
            target: target.into(),
        });
    }

    pub fn keeper_len(&self) -> usize {
        self.keeper.len()
    }

    // ---- Users ----

    pub fn create_user(
        &mut self,
        name: &str,
        multipass_principal: &str,
        now: u64,
    ) -> Result<TailnetUser> {
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')) {
            return Err(ApiError::new("invalid_user", "tailnet user name must be alphanumeric/.-_"));
        }
        if self.users.values().any(|u| u.name == name) {
            return Err(ApiError::new("user_exists", "tailnet user already exists"));
        }
        let id = self.alloc_id();
        let user = TailnetUser {
            id,
            name: name.into(),
            multipass_principal: multipass_principal.into(),
            created_at: now,
            disabled: false,
        };
        self.users.insert(id, user.clone());
        self.record_audit(now, multipass_principal, "headscale.user.create", name);
        Ok(user)
    }

    pub fn disable_user(&mut self, user_id: u64, actor: &str, now: u64) -> Result<()> {
        let user = self
            .users
            .get_mut(&user_id)
            .ok_or_else(|| ApiError::new("user_not_found", "unknown tailnet user"))?;
        user.disabled = true;
        let uname = user.name.clone();
        self.record_audit(now, actor, "headscale.user.disable", &uname);
        Ok(())
    }

    pub fn list_users(&self) -> Vec<&TailnetUser> {
        self.users.values().collect()
    }

    // ---- Preauth Keys ----

    pub fn mint_preauth_key(
        &mut self,
        user_id: u64,
        entropy: [u8; 32],
        reusable: bool,
        ephemeral: bool,
        ttl_secs: u64,
        acl_tags: Vec<String>,
        now: u64,
    ) -> Result<(PreauthKeyRecord, String)> {
        let user = self
            .users
            .get(&user_id)
            .ok_or_else(|| ApiError::new("user_not_found", "unknown tailnet user"))?;
        if user.disabled {
            return Err(ApiError::new("user_disabled", "tailnet user is disabled"));
        }
        if ttl_secs == 0 {
            return Err(ApiError::new("invalid_ttl", "preauth key TTL must be > 0"));
        }
        let principal = user.multipass_principal.clone();
        let raw = format!("hskey-auth-{}", hex_encode(&sha256_bytes(&entropy)[..24]));
        let key_prefix = raw[..19].to_string();
        let key_hash = token_digest(&self.hash_salt, &raw);
        let id = self.alloc_id();
        let knot = self
            .keeper
            .tie(self.owner, &format!("headscale:preauth:{id}"), raw.as_bytes())
            .map_err(|_| ApiError::new("shibari_full", "Shibari keeper is full"))?;
        let rec = PreauthKeyRecord {
            id,
            user_id,
            key_prefix,
            key_hash,
            shibari_knot: Some(knot),
            reusable,
            ephemeral,
            used_count: 0,
            expires_at: now.saturating_add(ttl_secs),
            revoked: false,
            acl_tags,
            created_at: now,
        };
        self.preauth_keys.insert(id, rec.clone());
        self.record_audit(now, &principal, "headscale.preauth.mint", &format!("key:{id}"));
        Ok((rec, raw))
    }

    pub fn revoke_preauth_key(&mut self, key_id: u64, actor: &str, now: u64) -> Result<()> {
        let rec = self
            .preauth_keys
            .get_mut(&key_id)
            .ok_or_else(|| ApiError::new("key_not_found", "unknown preauth key"))?;
        rec.revoked = true;
        if let Some(knot) = rec.shibari_knot.take() {
            let _ = self.keeper.untie(self.owner, knot);
        }
        self.record_audit(now, actor, "headscale.preauth.revoke", &format!("key:{key_id}"));
        Ok(())
    }

    // ---- Nodes, Routes & Exit Nodes ----

    pub fn register_node(
        &mut self,
        raw_preauth_key: &str,
        node_name: &str,
        node_key: &str,
        now: u64,
    ) -> Result<TailnetNode> {
        if node_name.is_empty() || node_key.is_empty() {
            return Err(ApiError::new("invalid_node", "node name and node key are required"));
        }
        let digest = token_digest(&self.hash_salt, raw_preauth_key);
        let key_id = self
            .preauth_keys
            .values()
            .find(|k| ct_eq(&k.key_hash, &digest))
            .map(|k| k.id)
            .ok_or_else(|| ApiError::new("invalid_preauth", "invalid preauth key"))?;

        let (user_id, tags) = {
            let k = self.preauth_keys.get_mut(&key_id).unwrap();
            if k.revoked {
                return Err(ApiError::new("preauth_revoked", "preauth key has been revoked"));
            }
            if now >= k.expires_at {
                return Err(ApiError::new("preauth_expired", "preauth key has expired"));
            }
            if !k.reusable && k.used_count > 0 {
                return Err(ApiError::new("preauth_used", "single-use preauth key already used"));
            }
            k.used_count += 1;
            (k.user_id, k.acl_tags.clone())
        };

        let user = self
            .users
            .get(&user_id)
            .ok_or_else(|| ApiError::new("user_not_found", "tailnet user missing"))?;
        if user.disabled {
            return Err(ApiError::new("user_disabled", "tailnet user is disabled"));
        }
        let principal = user.multipass_principal.clone();

        let ipv4 = self.alloc_ipv4()?;
        let id = self.alloc_id();
        let node = TailnetNode {
            id,
            user_id,
            name: node_name.into(),
            given_name: node_name.into(),
            node_key: node_key.into(),
            ipv4,
            tags,
            advertised_routes: Vec::new(),
            approved_routes: Vec::new(),
            advertises_exit_node: false,
            exit_node_approved: false,
            online: true,
            last_seen: now,
            created_at: now,
        };
        self.nodes.insert(id, node.clone());
        self.record_audit(now, &principal, "headscale.node.register", node_name);
        Ok(node)
    }

    pub fn advertise_routes(&mut self, node_id: u64, routes: Vec<String>, now: u64) -> Result<()> {
        let auto_routes = self.policy.auto_approvers_routes.clone();
        let (node_tags, user_name) = {
            let n = self
                .nodes
                .get(&node_id)
                .ok_or_else(|| ApiError::new("node_not_found", "unknown tailnet node"))?;
            let uname = self.users.get(&n.user_id).map(|u| u.name.clone()).unwrap_or_default();
            (n.tags.clone(), uname)
        };
        let n = self.nodes.get_mut(&node_id).unwrap();
        for r in routes {
            if !n.advertised_routes.contains(&r) {
                n.advertised_routes.push(r.clone());
            }
            if let Some(approvers) = auto_routes.get(&r) {
                let auto = approvers.iter().any(|a| a == &user_name || node_tags.contains(a));
                if auto && !n.approved_routes.contains(&r) {
                    n.approved_routes.push(r);
                }
            }
        }
        n.last_seen = now;
        Ok(())
    }

    pub fn approve_route(&mut self, node_id: u64, route: &str, actor: &str, now: u64) -> Result<()> {
        let n = self
            .nodes
            .get_mut(&node_id)
            .ok_or_else(|| ApiError::new("node_not_found", "unknown tailnet node"))?;
        if !n.advertised_routes.iter().any(|r| r == route) {
            return Err(ApiError::new("route_not_advertised", "node has not advertised that route"));
        }
        if !n.approved_routes.iter().any(|r| r == route) {
            n.approved_routes.push(route.into());
        }
        let target = format!("{}:{}", n.name, route);
        self.record_audit(now, actor, "headscale.route.approve", &target);
        Ok(())
    }

    pub fn set_exit_node(&mut self, node_id: u64, advertise: bool, now: u64) -> Result<()> {
        let (node_tags, user_name) = {
            let n = self
                .nodes
                .get(&node_id)
                .ok_or_else(|| ApiError::new("node_not_found", "unknown tailnet node"))?;
            let uname = self.users.get(&n.user_id).map(|u| u.name.clone()).unwrap_or_default();
            (n.tags.clone(), uname)
        };
        let auto = self
            .policy
            .auto_approvers_exit_node
            .iter()
            .any(|a| a == &user_name || node_tags.contains(a));
        let n = self.nodes.get_mut(&node_id).unwrap();
        n.advertises_exit_node = advertise;
        if advertise && auto {
            n.exit_node_approved = true;
        } else if !advertise {
            n.exit_node_approved = false;
        }
        n.last_seen = now;
        Ok(())
    }

    pub fn approve_exit_node(&mut self, node_id: u64, approved: bool, actor: &str, now: u64) -> Result<()> {
        let n = self
            .nodes
            .get_mut(&node_id)
            .ok_or_else(|| ApiError::new("node_not_found", "unknown tailnet node"))?;
        if approved && !n.advertises_exit_node {
            return Err(ApiError::new("exit_node_not_advertised", "node does not advertise as exit node"));
        }
        n.exit_node_approved = approved;
        let name = n.name.clone();
        self.record_audit(
            now,
            actor,
            if approved { "headscale.exit_node.approve" } else { "headscale.exit_node.revoke" },
            &name,
        );
        Ok(())
    }

    pub fn delete_node(&mut self, node_id: u64, actor: &str, now: u64) -> Result<()> {
        let n = self
            .nodes
            .remove(&node_id)
            .ok_or_else(|| ApiError::new("node_not_found", "unknown tailnet node"))?;
        self.record_audit(now, actor, "headscale.node.delete", &n.name);
        Ok(())
    }

    pub fn get_node(&self, node_id: u64) -> Option<&TailnetNode> {
        self.nodes.get(&node_id)
    }

    pub fn list_nodes(&self) -> Vec<&TailnetNode> {
        self.nodes.values().collect()
    }

    // ---- ACL Policy ----

    pub fn set_acl_policy(&mut self, policy: AclPolicy, actor: &str, now: u64) {
        self.policy = policy;
        self.record_audit(now, actor, "headscale.acl.update", &self.base_domain.clone());
    }

    pub fn acl_policy(&self) -> &AclPolicy {
        &self.policy
    }

    pub fn export_policy_json(&self) -> Result<String> {
        serde_json::to_string_pretty(&self.policy)
            .map_err(|_| ApiError::new("acl_encode_error", "failed to serialize ACL policy"))
    }

    pub fn import_policy_json(&mut self, json: &str, actor: &str, now: u64) -> Result<()> {
        let policy: AclPolicy = serde_json::from_str(json)
            .map_err(|_| ApiError::new("acl_decode_error", "invalid ACL policy JSON"))?;
        self.set_acl_policy(policy, actor, now);
        Ok(())
    }

    /// Evaluate whether `src_node_id` is permitted to reach `dst_selector` on `port`.
    pub fn evaluate_access(&self, src_node_id: u64, dst_selector: &str, port: u16) -> bool {
        let Some(node) = self.nodes.get(&src_node_id) else {
            return false;
        };
        let Some(user) = self.users.get(&node.user_id) else {
            return false;
        };
        if user.disabled {
            return false;
        }
        let port_str = format!("{port}");
        let mut allowed = false;
        for rule in &self.policy.rules {
            let src_match = rule.src.iter().any(|s| {
                s == "*"
                    || s == &user.name
                    || s == &node.name
                    || node.tags.contains(s)
                    || self
                        .policy
                        .groups
                        .get(s)
                        .is_some_and(|members| members.contains(&user.name))
            });
            if !src_match {
                continue;
            }
            let dst_match = rule.dst.iter().any(|d| {
                let Some((host, p)) = d.rsplit_once(':') else {
                    return false;
                };
                let host_ok = host == "*" || host == dst_selector;
                let port_ok = p == "*" || p == port_str;
                host_ok && port_ok
            });
            if dst_match {
                match rule.action {
                    AclAction::Accept => allowed = true,
                    AclAction::Deny => return false,
                }
            }
        }
        allowed
    }

    // ---- Scoped Revocable Per-Device App Tokens ----

    #[allow(clippy::too_many_arguments)]
    pub fn mint_device_token(
        &mut self,
        principal: &str,
        device_name: &str,
        scope: AppTokenScope,
        permissions: Vec<TokenPermission>,
        resource_prefixes: Vec<String>,
        entropy: [u8; 32],
        ttl_secs: Option<u64>,
        now: u64,
    ) -> Result<(DeviceAppToken, String)> {
        if principal.is_empty() || device_name.is_empty() {
            return Err(ApiError::new("invalid_token_request", "principal and device_name are required"));
        }
        if permissions.is_empty() {
            return Err(ApiError::new("invalid_permissions", "at least one permission is required"));
        }
        let id = self.alloc_id();
        let raw = format!(
            "mp_dev_{}_{}",
            scope.as_str(),
            hex_encode(&sha256_bytes(&entropy)[..24])
        );
        let token_prefix = raw[..raw.len().min(18)].to_string();
        let token_hash = token_digest(&self.hash_salt, &raw);
        let knot = self
            .keeper
            .tie(
                self.owner,
                &format!("device:{}:{}:{}", scope.as_str(), device_name, id),
                raw.as_bytes(),
            )
            .map_err(|_| ApiError::new("shibari_full", "Shibari keeper is full"))?;
        let expires_at = ttl_secs.map(|t| now.saturating_add(t));
        let rec = DeviceAppToken {
            id,
            principal: principal.into(),
            device_name: device_name.into(),
            scope: scope.clone(),
            permissions,
            resource_prefixes,
            token_prefix,
            token_hash,
            shibari_knot: Some(knot),
            issued_at: now,
            expires_at,
            last_used: 0,
            revoked: false,
        };
        self.device_tokens.insert(id, rec.clone());
        self.record_audit(
            now,
            principal,
            "multipass.device_token.mint",
            &format!("{}:{}", scope.as_str(), device_name),
        );
        Ok((rec, raw))
    }

    /// Verify a bearer device app token for a specific scope, permission, and optional resource path.
    pub fn verify_device_token(
        &mut self,
        raw_token: &str,
        required_scope: &AppTokenScope,
        required_perm: TokenPermission,
        resource: Option<&str>,
        now: u64,
    ) -> Result<VerifiedDeviceToken> {
        let digest = token_digest(&self.hash_salt, raw_token);
        let id = self
            .device_tokens
            .values()
            .find(|t| ct_eq(&t.token_hash, &digest))
            .map(|t| t.id)
            .ok_or_else(|| ApiError::new("invalid_token", "unrecognized device token"))?;
        let tok = self.device_tokens.get_mut(&id).unwrap();
        if tok.revoked {
            return Err(ApiError::new("token_revoked", "device token has been revoked"));
        }
        if let Some(exp) = tok.expires_at {
            if now >= exp {
                return Err(ApiError::new("token_expired", "device token has expired"));
            }
        }
        if &tok.scope != required_scope {
            return Err(ApiError::new("scope_mismatch", "device token is not valid for this service"));
        }
        if !tok.permissions.contains(&required_perm) && !tok.permissions.contains(&TokenPermission::Admin) {
            return Err(ApiError::new("permission_denied", "device token lacks required permission"));
        }
        if let Some(res) = resource {
            if !tok.resource_prefixes.is_empty()
                && !tok.resource_prefixes.iter().any(|p| res.starts_with(p.as_str()))
            {
                return Err(ApiError::new("resource_denied", "device token is not scoped to this resource"));
            }
        }
        tok.last_used = now;
        Ok(VerifiedDeviceToken {
            token_id: tok.id,
            principal: tok.principal.clone(),
            device_name: tok.device_name.clone(),
            scope: tok.scope.clone(),
            permissions: tok.permissions.clone(),
        })
    }

    pub fn revoke_device_token(&mut self, token_id: u64, actor: &str, now: u64) -> Result<()> {
        let tok = self
            .device_tokens
            .get_mut(&token_id)
            .ok_or_else(|| ApiError::new("token_not_found", "unknown device token"))?;
        tok.revoked = true;
        if let Some(knot) = tok.shibari_knot.take() {
            let _ = self.keeper.untie(self.owner, knot);
        }
        let target = format!("{}:{}", tok.scope.as_str(), tok.device_name);
        self.record_audit(now, actor, "multipass.device_token.revoke", &target);
        Ok(())
    }

    pub fn revoke_all_for_device(&mut self, device_name: &str, actor: &str, now: u64) -> usize {
        let mut count = 0;
        for tok in self.device_tokens.values_mut() {
            if tok.device_name == device_name && !tok.revoked {
                tok.revoked = true;
                if let Some(knot) = tok.shibari_knot.take() {
                    let _ = self.keeper.untie(self.owner, knot);
                }
                count += 1;
            }
        }
        if count > 0 {
            self.record_audit(now, actor, "multipass.device_token.revoke_device", device_name);
        }
        count
    }

    pub fn list_device_tokens(&self) -> Vec<&DeviceAppToken> {
        self.device_tokens.values().collect()
    }

    // ---- Expiring Multipass Guest Pass Tokens ----

    #[allow(clippy::too_many_arguments)]
    pub fn mint_guest_pass(
        &mut self,
        issuer_principal: &str,
        guest_label: &str,
        target: GuestPassTarget,
        read_only: bool,
        max_uses: Option<u32>,
        ttl_secs: u64,
        entropy: [u8; 32],
        now: u64,
    ) -> Result<(GuestPass, String)> {
        if issuer_principal.is_empty() || guest_label.is_empty() {
            return Err(ApiError::new("invalid_guest_pass", "issuer and guest_label are required"));
        }
        if ttl_secs == 0 {
            return Err(ApiError::new("invalid_ttl", "guest pass must have a non-zero TTL"));
        }
        if matches!(max_uses, Some(0)) {
            return Err(ApiError::new("invalid_max_uses", "max_uses cannot be 0"));
        }
        let id = self.alloc_id();
        let raw = format!(
            "mp_guest_{}_{}",
            target.kind_str(),
            hex_encode(&sha256_bytes(&entropy)[..20])
        );
        let token_prefix = raw[..raw.len().min(20)].to_string();
        let token_hash = token_digest(&self.hash_salt, &raw);
        let knot = self
            .keeper
            .tie(self.owner, &format!("guest:{}:{}", target.kind_str(), id), raw.as_bytes())
            .map_err(|_| ApiError::new("shibari_full", "Shibari keeper is full"))?;
        let pass = GuestPass {
            id,
            issuer_principal: issuer_principal.into(),
            guest_label: guest_label.into(),
            target: target.clone(),
            read_only,
            max_uses,
            uses: 0,
            issued_at: now,
            expires_at: now.saturating_add(ttl_secs),
            revoked: false,
            token_prefix,
            token_hash,
            shibari_knot: Some(knot),
        };
        self.guest_passes.insert(id, pass.clone());
        self.record_audit(
            now,
            issuer_principal,
            "multipass.guest_pass.mint",
            &format!("{}:{}", target.kind_str(), guest_label),
        );
        Ok((pass, raw))
    }

    /// Redeem an expiring Multipass Guest Pass for a specific resource target.
    pub fn redeem_guest_pass(
        &mut self,
        raw_token: &str,
        expected_target: &GuestPassTarget,
        now: u64,
    ) -> Result<GuestPassClaim> {
        let digest = token_digest(&self.hash_salt, raw_token);
        let id = self
            .guest_passes
            .values()
            .find(|p| ct_eq(&p.token_hash, &digest))
            .map(|p| p.id)
            .ok_or_else(|| ApiError::new("invalid_guest_pass", "unrecognized guest pass"))?;
        let pass = self.guest_passes.get_mut(&id).unwrap();
        if pass.revoked {
            return Err(ApiError::new("guest_pass_revoked", "guest pass has been revoked"));
        }
        if now >= pass.expires_at {
            return Err(ApiError::new("guest_pass_expired", "guest pass has expired"));
        }
        if &pass.target != expected_target {
            return Err(ApiError::new("target_mismatch", "guest pass is not valid for this resource"));
        }
        if let Some(max) = pass.max_uses {
            if pass.uses >= max {
                return Err(ApiError::new("guest_pass_exhausted", "guest pass usage limit reached"));
            }
        }
        pass.uses += 1;
        let remaining_uses = pass.max_uses.map(|m| m.saturating_sub(pass.uses));
        Ok(GuestPassClaim {
            pass_id: pass.id,
            issuer_principal: pass.issuer_principal.clone(),
            guest_label: pass.guest_label.clone(),
            target: pass.target.clone(),
            read_only: pass.read_only,
            remaining_uses,
            expires_at: pass.expires_at,
        })
    }

    pub fn revoke_guest_pass(&mut self, pass_id: u64, actor: &str, now: u64) -> Result<()> {
        let pass = self
            .guest_passes
            .get_mut(&pass_id)
            .ok_or_else(|| ApiError::new("guest_pass_not_found", "unknown guest pass"))?;
        pass.revoked = true;
        if let Some(knot) = pass.shibari_knot.take() {
            let _ = self.keeper.untie(self.owner, knot);
        }
        let target = format!("{}:{}", pass.target.kind_str(), pass.guest_label);
        self.record_audit(now, actor, "multipass.guest_pass.revoke", &target);
        Ok(())
    }

    /// Prune expired guest passes and untie their Shibari knots.
    pub fn prune_expired_guest_passes(&mut self, now: u64) -> usize {
        let expired: Vec<u64> = self
            .guest_passes
            .iter()
            .filter(|(_, p)| now >= p.expires_at)
            .map(|(&id, _)| id)
            .collect();
        for id in &expired {
            if let Some(mut p) = self.guest_passes.remove(id) {
                if let Some(knot) = p.shibari_knot.take() {
                    let _ = self.keeper.untie(self.owner, knot);
                }
            }
        }
        expired.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn make_mgr() -> HeadscaleManager {
        HeadscaleManager::new(
            "tailnet.internal",
            Owner(7),
            Keeper::new(0xC0FFEE, 128),
            [0x33u8; 32],
        )
    }

    #[test]
    fn headscale_user_preauth_node_routes_exit_node_and_acls() {
        let mut mgr = make_mgr();
        let now = 1_800_000_000;

        let u = mgr.create_user("andreas", "mp:andreas", now).unwrap();
        let mut policy = AclPolicy::default();
        policy.auto_approvers_routes.insert("192.168.1.0/24".into(), vec!["tag:gateway".into()]);
        policy.auto_approvers_exit_node.push("tag:gateway".into());
        policy.rules.push(AclRule {
            action: AclAction::Accept,
            src: vec!["andreas".into()],
            dst: vec!["tag:media:8096".into(), "tag:gateway:*".into()],
            note: "Owner access to media & gateway".into(),
        });
        mgr.set_acl_policy(policy, "mp:andreas", now);

        let (preauth, raw_key) = mgr
            .mint_preauth_key(u.id, [1u8; 32], false, false, 3600, vec!["tag:gateway".into()], now)
            .unwrap();
        assert!(raw_key.starts_with("hskey-auth-"));
        assert_eq!(mgr.keeper_len(), 1);

        let narwal = mgr.register_node(&raw_key, "narwal", "nodekey:narwal1", now + 10).unwrap();
        assert_eq!(narwal.ipv4, [100, 64, 0, 1]);
        assert_eq!(narwal.ipv4_string(), "100.64.0.1");

        // Single-use preauth key cannot be reused.
        assert_eq!(
            mgr.register_node(&raw_key, "zima", "nodekey:zima1", now + 20).unwrap_err().code,
            "preauth_used"
        );

        // Route & exit node auto-approved via tag:gateway.
        mgr.advertise_routes(narwal.id, vec!["192.168.1.0/24".into(), "10.0.0.0/24".into()], now + 30)
            .unwrap();
        mgr.set_exit_node(narwal.id, true, now + 35).unwrap();
        let n = mgr.get_node(narwal.id).unwrap();
        assert!(n.approved_routes.contains(&"192.168.1.0/24".to_string()));
        assert!(!n.approved_routes.contains(&"10.0.0.0/24".to_string()));
        assert!(n.is_active_exit_node());

        // Manual approval of non-auto-approved route.
        mgr.approve_route(narwal.id, "10.0.0.0/24", "mp:andreas", now + 40).unwrap();
        assert!(mgr.get_node(narwal.id).unwrap().approved_routes.contains(&"10.0.0.0/24".to_string()));

        // ACL evaluation.
        assert!(mgr.evaluate_access(narwal.id, "tag:media", 8096));
        assert!(!mgr.evaluate_access(narwal.id, "tag:media", 22));
        assert!(mgr.evaluate_access(narwal.id, "tag:gateway", 443));

        // JSON export/import round-trip.
        let json = mgr.export_policy_json().unwrap();
        mgr.import_policy_json(&json, "mp:andreas", now + 50).unwrap();

        // Revoking preauth key unties Shibari knot.
        mgr.revoke_preauth_key(preauth.id, "mp:andreas", now + 60).unwrap();
        assert_eq!(mgr.keeper_len(), 0);
    }

    #[test]
    fn scoped_revocable_device_app_tokens() {
        let mut mgr = make_mgr();
        let now = 1_800_000_000;

        let scopes = [
            (AppTokenScope::Infuse, "AppleTV-LivingRoom", vec![TokenPermission::Stream, TokenPermission::Read], vec![]),
            (AppTokenScope::Swiftfin, "iPad-Pro", vec![TokenPermission::Stream, TokenPermission::Write], vec![]),
            (AppTokenScope::Symfonium, "Pixel-9", vec![TokenPermission::Stream, TokenPermission::Sync], vec![]),
            (AppTokenScope::ImmichMobile, "iPhone-16", vec![TokenPermission::Upload, TokenPermission::Read], vec!["/albums/family".into()]),
            (AppTokenScope::S3, "rclone-backup", vec![TokenPermission::Read, TokenPermission::Write], vec!["backups/".into()]),
            (AppTokenScope::Dav, "macOS-Calendar", vec![TokenPermission::Sync, TokenPermission::Read, TokenPermission::Write], vec!["/calendars/".into()]),
        ];

        let mut minted = Vec::new();
        for (idx, (scope, dev, perms, prefixes)) in scopes.into_iter().enumerate() {
            let (rec, raw) = mgr
                .mint_device_token(
                    "mp:andreas",
                    dev,
                    scope.clone(),
                    perms,
                    prefixes,
                    [(idx + 10) as u8; 32],
                    Some(86_400),
                    now,
                )
                .unwrap();
            minted.push((rec, raw, scope));
        }
        assert_eq!(mgr.keeper_len(), 6);

        // Infuse token works for Infuse Stream, rejected for S3 or Write.
        let (infuse_rec, infuse_raw, _) = &minted[0];
        let v = mgr
            .verify_device_token(infuse_raw, &AppTokenScope::Infuse, TokenPermission::Stream, None, now + 100)
            .unwrap();
        assert_eq!(v.device_name, "AppleTV-LivingRoom");
        assert_eq!(
            mgr.verify_device_token(infuse_raw, &AppTokenScope::S3, TokenPermission::Read, None, now + 100)
                .unwrap_err()
                .code,
            "scope_mismatch"
        );
        assert_eq!(
            mgr.verify_device_token(infuse_raw, &AppTokenScope::Infuse, TokenPermission::Write, None, now + 100)
                .unwrap_err()
                .code,
            "permission_denied"
        );

        // S3 resource prefix enforcement.
        let (_, s3_raw, _) = &minted[4];
        assert!(mgr
            .verify_device_token(s3_raw, &AppTokenScope::S3, TokenPermission::Write, Some("backups/zima.tar"), now + 100)
            .is_ok());
        assert_eq!(
            mgr.verify_device_token(s3_raw, &AppTokenScope::S3, TokenPermission::Read, Some("secrets/key"), now + 100)
                .unwrap_err()
                .code,
            "resource_denied"
        );

        // Revocation unties Shibari knot immediately and rejects further use.
        mgr.revoke_device_token(infuse_rec.id, "mp:andreas", now + 200).unwrap();
        assert_eq!(mgr.keeper_len(), 5);
        assert_eq!(
            mgr.verify_device_token(infuse_raw, &AppTokenScope::Infuse, TokenPermission::Stream, None, now + 201)
                .unwrap_err()
                .code,
            "token_revoked"
        );

        // Expiry check.
        assert_eq!(
            mgr.verify_device_token(s3_raw, &AppTokenScope::S3, TokenPermission::Read, Some("backups/a"), now + 90_000)
                .unwrap_err()
                .code,
            "token_expired"
        );
    }

    #[test]
    fn expiring_multipass_guest_passes_for_all_four_targets() {
        let mut mgr = make_mgr();
        let now = 1_800_000_000;

        let targets = [
            GuestPassTarget::QuilCloudDoc { doc_id: "doc-roadmap-2026".into() },
            GuestPassTarget::GazePhotoAlbum { album_id: "album-iceland".into() },
            GuestPassTarget::BrootliteWatchParty { room_id: "party-dune".into() },
            GuestPassTarget::MatrixVideoRoom { room_id: "!call:sexos.local".into() },
        ];

        let mut tokens = Vec::new();
        for (i, target) in targets.iter().enumerate() {
            let (pass, raw) = mgr
                .mint_guest_pass(
                    "mp:andreas",
                    "guest-alice",
                    target.clone(),
                    true,
                    Some(2),
                    1800,
                    [(i + 50) as u8; 32],
                    now,
                )
                .unwrap();
            tokens.push((pass, raw, target.clone()));
        }
        assert_eq!(mgr.keeper_len(), 4);

        // Redeem Quil Cloud doc pass twice, third use exhausted.
        let (_, quil_raw, quil_target) = &tokens[0];
        let c1 = mgr.redeem_guest_pass(quil_raw, quil_target, now + 60).unwrap();
        assert_eq!(c1.remaining_uses, Some(1));
        let c2 = mgr.redeem_guest_pass(quil_raw, quil_target, now + 120).unwrap();
        assert_eq!(c2.remaining_uses, Some(0));
        assert_eq!(
            mgr.redeem_guest_pass(quil_raw, quil_target, now + 180).unwrap_err().code,
            "guest_pass_exhausted"
        );

        // Cross-target redemption is refused.
        let (_, gaze_raw, _) = &tokens[1];
        assert_eq!(
            mgr.redeem_guest_pass(gaze_raw, quil_target, now + 60).unwrap_err().code,
            "target_mismatch"
        );

        // Revoke Brootlite watch party pass.
        let (party_pass, party_raw, party_target) = &tokens[2];
        mgr.revoke_guest_pass(party_pass.id, "mp:andreas", now + 200).unwrap();
        assert_eq!(mgr.keeper_len(), 3);
        assert_eq!(
            mgr.redeem_guest_pass(party_raw, party_target, now + 201).unwrap_err().code,
            "guest_pass_revoked"
        );

        // Expiry & pruning unties remaining Shibari knots.
        let (_, matrix_raw, matrix_target) = &tokens[3];
        assert_eq!(
            mgr.redeem_guest_pass(matrix_raw, matrix_target, now + 1800).unwrap_err().code,
            "guest_pass_expired"
        );
        let pruned = mgr.prune_expired_guest_passes(now + 1800);
        assert_eq!(pruned, 4);
        assert_eq!(mgr.keeper_len(), 0);
    }
}
