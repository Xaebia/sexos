// SPDX-License-Identifier: GPL-3.0-only
//! Multi-Tailnet Coordinator (`Headscale` replacement) + STUN/TURN Server (`coturn` replacement).
//!
//! Consolidates `headscale`, `headscale-sexos`, `headplane` control-plane state, and `coturn`
//! into a single `#![no_std]` + `alloc` module (`#![forbid(unsafe_code)]`), reusing:
//! - `crates/sex-wg` (`sex_wg::public_key`) for WireGuard Curve25519 key derivation.
//! - `crates/sex-ice` (`sex_ice::stun`) for RFC 8489 STUN & RFC 8656 TURN wire framing,
//!   HMAC-SHA1 `MESSAGE-INTEGRITY`, `XOR-MAPPED-ADDRESS` / `XOR-RELAYED-ADDRESS`, and `ChannelData`.

use crate::util::normalize_domain;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::net::{IpAddr, Ipv4Addr, SocketAddr};
use sex_ice::stun::{
    self, attr, code, method, Class, Message as StunMessage,
};

/// Errors produced by [`TailnetCoordinator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoordError {
    EmptyTailnet,
    EmptyName,
    InvalidWireGuardKey,
    DuplicatePublicKey,
    NodeNotFound(u64),
    IpPoolExhausted,
}

/// IPv4 CIDR block (e.g. `10.0.0.0/24` or `100.64.0.0/10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CidrV4 {
    pub network: [u8; 4],
    pub prefix_len: u8,
}

impl CidrV4 {
    pub fn new(network: [u8; 4], prefix_len: u8) -> Self {
        Self {
            network,
            prefix_len: prefix_len.min(32),
        }
    }

    pub fn contains(&self, ip: [u8; 4]) -> bool {
        if self.prefix_len == 0 {
            return true;
        }
        let mask = u32::MAX.checked_shl(32 - self.prefix_len as u32).unwrap_or(0);
        (u32::from_be_bytes(self.network) & mask) == (u32::from_be_bytes(ip) & mask)
    }
}

/// Derives a WireGuard Curve25519 public key from a 32-byte private key via `crates/sex-wg`.
pub fn derive_wg_public_key(private_key: &[u8; 32]) -> [u8; 32] {
    sex_wg::public_key(private_key)
}

/// A single DERP relay server node inside a [`DerpRegion`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerpNode {
    pub name: String,
    pub hostname: String,
    pub ipv4: [u8; 4],
    pub stun_port: u16,
    pub derp_port: u16,
}

/// A DERP relay region (e.g., `900 / narwal-us`, `901 / zima-lan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerpRegion {
    pub region_id: u16,
    pub region_code: String,
    pub region_name: String,
    pub nodes: Vec<DerpNode>,
}

/// Complete DERP region map distributed to Tailnet nodes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DerpMap {
    pub regions: BTreeMap<u16, DerpRegion>,
}

impl DerpMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn upsert_region(&mut self, region: DerpRegion) {
        self.regions.insert(region.region_id, region);
    }

    pub fn remove_region(&mut self, region_id: u16) -> bool {
        self.regions.remove(&region_id).is_some()
    }
}

/// A registered WireGuard mesh node belonging to one isolated tailnet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TailnetNode {
    pub id: u64,
    pub tailnet: String,
    pub name: String,
    pub user: String,
    pub tags: Vec<String>,
    pub wg_public_key: [u8; 32],
    pub tailnet_ipv4: [u8; 4],
    pub tailnet_ipv6: Option<[u8; 16]>,
    pub endpoints: Vec<SocketAddr>,
    pub home_derp: u16,
    pub last_seen_ms: u64,
    pub online: bool,
    pub advertised_routes: Vec<CidrV4>,
    pub approved_routes: Vec<CidrV4>,
}

impl TailnetNode {
    /// MagicDNS FQDN for this node (`<name>.<tailnet>.ts.net`).
    pub fn magic_dns_name(&self) -> String {
        format!("{}.{}.ts.net", self.name, self.tailnet)
    }
}

/// Peer descriptor included in a node's [`NetMap`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerInfo {
    pub node_id: u64,
    pub name: String,
    pub fqdn: String,
    pub wg_public_key: [u8; 32],
    pub tailnet_ipv4: [u8; 4],
    pub endpoints: Vec<SocketAddr>,
    pub home_derp: u16,
    pub allowed_ips: Vec<CidrV4>,
    pub online: bool,
}

/// WireGuard peer & DERP map tailored for a specific node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetMap {
    pub self_node: TailnetNode,
    pub peers: Vec<PeerInfo>,
    pub derp_map: DerpMap,
    pub dns_suffix: String,
}

// ============================================================================
// Tailnet ACL Policy Evaluator
// ============================================================================

/// Transport protocol matched by an [`AclRule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AclProto {
    Any,
    Tcp,
    Udp,
    Icmp,
}

impl AclProto {
    fn matches(self, actual: AclProto) -> bool {
        self == AclProto::Any || actual == AclProto::Any || self == actual
    }
}

/// Destination port specification in an [`AclRule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortSpec {
    Any,
    Single(u16),
    Range(u16, u16),
}

impl PortSpec {
    pub fn matches(self, port: u16) -> bool {
        match self {
            Self::Any => true,
            Self::Single(p) => p == port,
            Self::Range(lo, hi) => port >= lo && port <= hi,
        }
    }
}

/// Source or destination principal selector in a Tailnet ACL rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Principal {
    /// `*` — any node in the same tailnet.
    Any,
    /// Exact user owner (e.g. `alice@narwallagram.com`).
    User(String),
    /// Node tag (e.g. `tag:server`, `tag:nas`).
    Tag(String),
    /// Named group expanded via `AclPolicy::groups` (e.g. `group:admins`).
    Group(String),
    /// Exact tailnet IPv4 address.
    Ip([u8; 4]),
    /// IPv4 CIDR range.
    Cidr(CidrV4),
}

/// One allow rule in a Tailnet [`AclPolicy`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AclRule {
    pub srcs: Vec<Principal>,
    pub dsts: Vec<(Principal, PortSpec)>,
    pub proto: AclProto,
}

/// Result of evaluating an ACL policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AclDecision {
    Allow,
    Deny,
}

/// Default-deny Tailnet ACL policy with group expansion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AclPolicy {
    pub groups: BTreeMap<String, Vec<String>>,
    pub rules: Vec<AclRule>,
}

impl AclPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a permissive allow-all policy (`* -> *:*`).
    pub fn allow_all() -> Self {
        Self {
            groups: BTreeMap::new(),
            rules: vec![AclRule {
                srcs: vec![Principal::Any],
                dsts: vec![(Principal::Any, PortSpec::Any)],
                proto: AclProto::Any,
            }],
        }
    }

    pub fn add_group(&mut self, group_name: impl Into<String>, members: Vec<String>) {
        self.groups.insert(group_name.into(), members);
    }

    pub fn add_rule(&mut self, rule: AclRule) {
        self.rules.push(rule);
    }

    /// Evaluates whether `src` may connect to `dst` on `(proto, port)`.
    /// Cross-tailnet traffic is always denied.
    pub fn evaluate(
        &self,
        src: &TailnetNode,
        dst: &TailnetNode,
        proto: AclProto,
        port: u16,
    ) -> AclDecision {
        if src.tailnet != dst.tailnet {
            return AclDecision::Deny;
        }
        for rule in &self.rules {
            if !rule.proto.matches(proto) {
                continue;
            }
            let src_ok = rule.srcs.iter().any(|p| self.matches_principal(p, src));
            if !src_ok {
                continue;
            }
            let dst_ok = rule
                .dsts
                .iter()
                .any(|(p, pspec)| pspec.matches(port) && self.matches_principal(p, dst));
            if dst_ok {
                return AclDecision::Allow;
            }
        }
        AclDecision::Deny
    }

    /// Returns `true` if `a` and `b` have any permitted rule in either direction (used for peer map visibility).
    pub fn peers_can_communicate(&self, a: &TailnetNode, b: &TailnetNode) -> bool {
        if a.tailnet != b.tailnet {
            return false;
        }
        self.any_rule_allows(a, b) || self.any_rule_allows(b, a)
    }

    fn any_rule_allows(&self, src: &TailnetNode, dst: &TailnetNode) -> bool {
        self.rules.iter().any(|rule| {
            rule.srcs.iter().any(|p| self.matches_principal(p, src))
                && rule
                    .dsts
                    .iter()
                    .any(|(p, _)| self.matches_principal(p, dst))
        })
    }

    fn matches_principal(&self, principal: &Principal, node: &TailnetNode) -> bool {
        match principal {
            Principal::Any => true,
            Principal::User(u) => node.user == *u,
            Principal::Tag(t) => node.tags.iter().any(|nt| nt == t),
            Principal::Group(g) => self
                .groups
                .get(g)
                .is_some_and(|members| members.iter().any(|m| m == &node.user)),
            Principal::Ip(ip) => node.tailnet_ipv4 == *ip,
            Principal::Cidr(cidr) => cidr.contains(node.tailnet_ipv4),
        }
    }
}

/// Pre-authentication key for automated Headscale node enrollment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreAuthKey {
    pub id: u64,
    pub key: String,
    pub tailnet: String,
    pub user: String,
    pub reusable: bool,
    pub ephemeral: bool,
    pub used: bool,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
}

/// Multi-tailnet coordinator replacing `headscale` + `headscale-sexos` + `headplane`.
#[derive(Clone, Debug)]
pub struct TailnetCoordinator {
    next_node_id: u64,
    next_preauth_id: u64,
    /// Per-tailnet next host offset in `100.64.0.0/10` (starting at `100.64.0.1`).
    ip_cursors: BTreeMap<String, u32>,
    nodes: BTreeMap<u64, TailnetNode>,
    policies: BTreeMap<String, AclPolicy>,
    preauth_keys: BTreeMap<u64, PreAuthKey>,
    pub derp_map: DerpMap,
}

impl Default for TailnetCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl TailnetCoordinator {
    pub fn new() -> Self {
        Self {
            next_node_id: 1,
            next_preauth_id: 1,
            ip_cursors: BTreeMap::new(),
            nodes: BTreeMap::new(),
            policies: BTreeMap::new(),
            preauth_keys: BTreeMap::new(),
            derp_map: DerpMap::new(),
        }
    }

    /// Sets the ACL policy for a specific tailnet (e.g. `"primary"` or `"sexos"`).
    pub fn set_policy(&mut self, tailnet: &str, policy: AclPolicy) {
        self.policies.insert(normalize_domain(tailnet), policy);
    }

    pub fn policy(&self, tailnet: &str) -> Option<&AclPolicy> {
        self.policies.get(&normalize_domain(tailnet))
    }

    /// Registers a new node in `tailnet`, validating its WireGuard public key and assigning
    /// a unique `100.64.x.y` tailnet IPv4 address.
    #[allow(clippy::too_many_arguments)]
    pub fn register_node(
        &mut self,
        tailnet: &str,
        name: &str,
        user: impl Into<String>,
        tags: Vec<String>,
        wg_public_key: [u8; 32],
        endpoints: Vec<SocketAddr>,
        home_derp: u16,
        now_ms: u64,
    ) -> Result<TailnetNode, CoordError> {
        let tailnet = normalize_domain(tailnet);
        let name = normalize_domain(name);
        if tailnet.is_empty() {
            return Err(CoordError::EmptyTailnet);
        }
        if name.is_empty() {
            return Err(CoordError::EmptyName);
        }
        if wg_public_key == [0u8; 32] {
            return Err(CoordError::InvalidWireGuardKey);
        }
        if self.nodes.values().any(|n| n.wg_public_key == wg_public_key) {
            return Err(CoordError::DuplicatePublicKey);
        }

        let ip = self.alloc_tailnet_ip(&tailnet)?;
        let id = self.next_node_id;
        self.next_node_id = self.next_node_id.saturating_add(1);

        let node = TailnetNode {
            id,
            tailnet,
            name,
            user: user.into(),
            tags,
            wg_public_key,
            tailnet_ipv4: ip,
            tailnet_ipv6: None,
            endpoints,
            home_derp,
            last_seen_ms: now_ms,
            online: true,
            advertised_routes: Vec::new(),
            approved_routes: Vec::new(),
        };
        self.nodes.insert(id, node.clone());
        Ok(node)
    }

    /// Updates a node's observed UDP endpoints, DERP region, and heartbeat timestamp.
    pub fn heartbeat(
        &mut self,
        node_id: u64,
        endpoints: Vec<SocketAddr>,
        home_derp: u16,
        now_ms: u64,
    ) -> Result<(), CoordError> {
        let node = self
            .nodes
            .get_mut(&node_id)
            .ok_or(CoordError::NodeNotFound(node_id))?;
        node.endpoints = endpoints;
        node.home_derp = home_derp;
        node.last_seen_ms = now_ms;
        node.online = true;
        Ok(())
    }

    /// Advertises and optionally approves subnet routes for a node.
    pub fn approve_routes(
        &mut self,
        node_id: u64,
        routes: Vec<CidrV4>,
    ) -> Result<(), CoordError> {
        let node = self
            .nodes
            .get_mut(&node_id)
            .ok_or(CoordError::NodeNotFound(node_id))?;
        for r in &routes {
            if !node.advertised_routes.contains(r) {
                node.advertised_routes.push(*r);
            }
            if !node.approved_routes.contains(r) {
                node.approved_routes.push(*r);
            }
        }
        Ok(())
    }

    /// Marks nodes offline if their `last_seen_ms` is older than `stale_after_ms`.
    pub fn sweep_offline(&mut self, now_ms: u64, stale_after_ms: u64) -> usize {
        let mut count = 0;
        for node in self.nodes.values_mut() {
            if node.online && now_ms.saturating_sub(node.last_seen_ms) >= stale_after_ms {
                node.online = false;
                count += 1;
            }
        }
        count
    }

    pub fn remove_node(&mut self, node_id: u64) -> Option<TailnetNode> {
        self.nodes.remove(&node_id)
    }

    pub fn node(&self, node_id: u64) -> Option<&TailnetNode> {
        self.nodes.get(&node_id)
    }

    /// Evaluates ACL policy between two nodes by ID.
    pub fn check_acl(
        &self,
        src_id: u64,
        dst_id: u64,
        proto: AclProto,
        port: u16,
    ) -> Result<AclDecision, CoordError> {
        let src = self.nodes.get(&src_id).ok_or(CoordError::NodeNotFound(src_id))?;
        let dst = self.nodes.get(&dst_id).ok_or(CoordError::NodeNotFound(dst_id))?;
        if src.tailnet != dst.tailnet {
            return Ok(AclDecision::Deny);
        }
        match self.policies.get(&src.tailnet) {
            Some(policy) => Ok(policy.evaluate(src, dst, proto, port)),
            None => Ok(AclDecision::Allow),
        }
    }

    /// Builds a [`NetMap`] for `node_id` containing only peers in the same tailnet
    /// permitted by the tailnet's ACL policy.
    pub fn build_netmap(&self, node_id: u64) -> Result<NetMap, CoordError> {
        let self_node = self
            .nodes
            .get(&node_id)
            .ok_or(CoordError::NodeNotFound(node_id))?
            .clone();
        let policy = self.policies.get(&self_node.tailnet);

        let mut peers = Vec::new();
        for other in self.nodes.values() {
            if other.id == self_node.id || other.tailnet != self_node.tailnet {
                continue;
            }
            let visible = match policy {
                Some(p) => p.peers_can_communicate(&self_node, other),
                None => true,
            };
            if !visible {
                continue;
            }
            let mut allowed_ips = vec![CidrV4::new(other.tailnet_ipv4, 32)];
            allowed_ips.extend_from_slice(&other.approved_routes);
            peers.push(PeerInfo {
                node_id: other.id,
                name: other.name.clone(),
                fqdn: other.magic_dns_name(),
                wg_public_key: other.wg_public_key,
                tailnet_ipv4: other.tailnet_ipv4,
                endpoints: other.endpoints.clone(),
                home_derp: other.home_derp,
                allowed_ips,
                online: other.online,
            });
        }

        Ok(NetMap {
            dns_suffix: format!("{}.ts.net", self_node.tailnet),
            self_node,
            peers,
            derp_map: self.derp_map.clone(),
        })
    }

    fn alloc_tailnet_ip(&mut self, tailnet: &str) -> Result<[u8; 4], CoordError> {
        let cursor = self.ip_cursors.entry(tailnet.to_string()).or_insert(1);
        // 100.64.0.0/10 has 2^22 - 2 usable host addresses.
        if *cursor >= (1 << 22) - 1 {
            return Err(CoordError::IpPoolExhausted);
        }
        let host = *cursor;
        *cursor += 1;
        let base = u32::from_be_bytes([100, 64, 0, 0]);
        Ok((base | host).to_be_bytes())
    }
}

// ============================================================================
// STUN/TURN Server (`coturn` Replacement over `crates/sex-ice::stun`)
// ============================================================================

/// Default TURN allocation lifetime (RFC 8656 §6.2: 600 seconds).
pub const DEFAULT_TURN_LIFETIME_SECS: u32 = 600;
/// Maximum TURN allocation lifetime (3600 seconds).
pub const MAX_TURN_LIFETIME_SECS: u32 = 3600;
/// TURN permission lifetime (RFC 8656 §9: 300 seconds).
pub const TURN_PERMISSION_LIFETIME_MS: u64 = 300_000;
/// TURN channel binding lifetime (RFC 8656 §12: 600 seconds).
pub const TURN_CHANNEL_LIFETIME_MS: u64 = 600_000;

/// Active TURN relay allocation for one client 5-tuple.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnAllocation {
    pub client: SocketAddr,
    pub relayed: SocketAddr,
    pub username: String,
    pub expires_at_ms: u64,
    /// Peer IP -> expiry timestamp (ms).
    pub permissions: BTreeMap<IpAddr, u64>,
    /// Channel number (`0x4000..=0x7FFF`) -> `(peer_addr, expires_at_ms)`.
    pub channels: BTreeMap<u16, (SocketAddr, u64)>,
}

impl TurnAllocation {
    pub fn has_permission(&self, peer_ip: IpAddr, now_ms: u64) -> bool {
        self.permissions
            .get(&peer_ip)
            .is_some_and(|&exp| exp > now_ms)
    }

    pub fn channel_for_peer(&self, peer: SocketAddr, now_ms: u64) -> Option<u16> {
        self.channels
            .iter()
            .find(|(_, (p, exp))| *p == peer && *exp > now_ms)
            .map(|(ch, _)| *ch)
    }
}

/// Output action emitted by [`TurnServer`] for the caller's UDP/TCP socket layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurnAction {
    /// Send a STUN/TURN wire response or Data/ChannelData frame back to `to_client`.
    SendToClient {
        to_client: SocketAddr,
        wire: Vec<u8>,
    },
    /// Relay an application datagram from the allocated `from_relayed` socket to `to_peer`.
    RelayToPeer {
        from_relayed: SocketAddr,
        to_peer: SocketAddr,
        payload: Vec<u8>,
    },
    /// Packet silently dropped (e.g. missing permission or malformed indication).
    Drop,
}

/// Pure `#![no_std]` STUN (RFC 8489) + TURN (RFC 8656) server engine replacing `coturn`.
#[derive(Clone, Debug)]
pub struct TurnServer {
    pub realm: String,
    pub nonce: String,
    pub relay_ip: IpAddr,
    relay_port_start: u16,
    relay_port_end: u16,
    next_relay_port: u16,
    /// Long-term credential table: `username -> MD5(user:realm:pass)`.
    credentials: BTreeMap<String, [u8; 16]>,
    /// Active allocations indexed by client `SocketAddr`.
    allocations: BTreeMap<SocketAddr, TurnAllocation>,
    /// Reverse index: `relayed_addr -> client_addr`.
    relayed_index: BTreeMap<SocketAddr, SocketAddr>,
}

impl TurnServer {
    pub fn new(
        realm: impl Into<String>,
        nonce: impl Into<String>,
        relay_ip: IpAddr,
        relay_port_start: u16,
        relay_port_end: u16,
    ) -> Self {
        let start = relay_port_start.max(1024);
        let end = relay_port_end.max(start);
        Self {
            realm: realm.into(),
            nonce: nonce.into(),
            relay_ip,
            relay_port_start: start,
            relay_port_end: end,
            next_relay_port: start,
            credentials: BTreeMap::new(),
            allocations: BTreeMap::new(),
            relayed_index: BTreeMap::new(),
        }
    }

    /// Registers a long-term TURN user credential (stores `MD5(user:realm:pass)` via `sex_ice::stun`).
    pub fn add_user(&mut self, username: &str, password: &str) {
        let key = stun::long_term_key(username, &self.realm, password);
        self.credentials.insert(username.to_string(), key);
    }

    pub fn allocation_count(&self) -> usize {
        self.allocations.len()
    }

    pub fn allocation(&self, client: SocketAddr) -> Option<&TurnAllocation> {
        self.allocations.get(&client)
    }

    /// Handles an incoming UDP datagram from `client` (either STUN/TURN message or `ChannelData`).
    pub fn handle_client_datagram(
        &mut self,
        client: SocketAddr,
        raw: &[u8],
        now_ms: u64,
    ) -> TurnAction {
        // 1. TURN ChannelData fast path (RFC 8656 §12.4).
        if let Some((channel, payload)) = stun::read_channel_data(raw) {
            return self.handle_channel_data(client, channel, payload, now_ms);
        }

        // 2. STUN/TURN message decode.
        let Ok(msg) = StunMessage::decode(raw) else {
            return TurnAction::Drop;
        };

        match (msg.class, msg.method) {
            (Class::Request, method::BINDING) => {
                let mut reply = msg.reply(true);
                reply.add_xor_address(attr::XOR_MAPPED_ADDRESS, client);
                TurnAction::SendToClient {
                    to_client: client,
                    wire: reply.encode(None, true),
                }
            }
            (Class::Request, method::ALLOCATE) => self.handle_allocate(client, &msg, raw, now_ms),
            (Class::Request, method::REFRESH) => self.handle_refresh(client, &msg, raw, now_ms),
            (Class::Request, method::CREATE_PERMISSION) => {
                self.handle_create_permission(client, &msg, raw, now_ms)
            }
            (Class::Request, method::CHANNEL_BIND) => {
                self.handle_channel_bind(client, &msg, raw, now_ms)
            }
            (Class::Indication, method::SEND) => self.handle_send_indication(client, &msg, now_ms),
            _ => TurnAction::Drop,
        }
    }

    /// Handles an incoming UDP datagram arriving from `peer` on `relayed_addr`.
    /// Verifies permission and emits either `ChannelData` (if channel bound) or a TURN `Data` indication.
    pub fn handle_peer_datagram(
        &self,
        relayed_addr: SocketAddr,
        peer: SocketAddr,
        payload: &[u8],
        now_ms: u64,
    ) -> TurnAction {
        let Some(&client) = self.relayed_index.get(&relayed_addr) else {
            return TurnAction::Drop;
        };
        let Some(alloc) = self.allocations.get(&client) else {
            return TurnAction::Drop;
        };
        if alloc.expires_at_ms <= now_ms || !alloc.has_permission(peer.ip(), now_ms) {
            return TurnAction::Drop;
        }

        if let Some(ch) = alloc.channel_for_peer(peer, now_ms) {
            return TurnAction::SendToClient {
                to_client: client,
                wire: stun::channel_data(ch, payload, false),
            };
        }

        let mut ind = StunMessage::new(Class::Indication, method::DATA, [0u8; 12]);
        ind.add_xor_address(attr::XOR_PEER_ADDRESS, peer);
        ind.add(attr::DATA, payload);
        TurnAction::SendToClient {
            to_client: client,
            wire: ind.encode(None, false),
        }
    }

    /// Reclaims expired allocations, permissions, and channel bindings.
    pub fn gc_expired(&mut self, now_ms: u64) -> usize {
        let expired_clients: Vec<SocketAddr> = self
            .allocations
            .iter()
            .filter(|(_, a)| a.expires_at_ms <= now_ms)
            .map(|(c, _)| *c)
            .collect();
        let removed = expired_clients.len();
        for client in expired_clients {
            if let Some(alloc) = self.allocations.remove(&client) {
                self.relayed_index.remove(&alloc.relayed);
            }
        }
        for alloc in self.allocations.values_mut() {
            alloc.permissions.retain(|_, exp| *exp > now_ms);
            alloc.channels.retain(|_, (_, exp)| *exp > now_ms);
        }
        removed
    }

    fn verify_auth(&self, msg: &StunMessage, raw: &[u8]) -> Result<(String, [u8; 16]), TurnAction> {
        let Some(username) = msg.get_str(attr::USERNAME) else {
            return Err(self.unauthorized_reply(msg));
        };
        let Some(realm) = msg.get_str(attr::REALM) else {
            return Err(self.unauthorized_reply(msg));
        };
        let Some(nonce) = msg.get_str(attr::NONCE) else {
            return Err(self.unauthorized_reply(msg));
        };
        if realm != self.realm || nonce != self.nonce {
            let mut err = msg.reply(false);
            err.add_error(code::STALE_NONCE, "Stale Nonce");
            err.add_str(attr::REALM, &self.realm);
            err.add_str(attr::NONCE, &self.nonce);
            return Err(TurnAction::SendToClient {
                to_client: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
                wire: err.encode(None, false),
            });
        }
        let Some(&key) = self.credentials.get(username) else {
            return Err(self.unauthorized_reply(msg));
        };
        if !stun::check_integrity(raw, &key) {
            return Err(self.unauthorized_reply(msg));
        }
        Ok((username.to_string(), key))
    }

    fn unauthorized_reply(&self, msg: &StunMessage) -> TurnAction {
        let mut err = msg.reply(false);
        err.add_error(code::UNAUTHORIZED, "Unauthorized");
        err.add_str(attr::REALM, &self.realm);
        err.add_str(attr::NONCE, &self.nonce);
        TurnAction::SendToClient {
            to_client: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
            wire: err.encode(None, false),
        }
    }

    fn patch_client(action: TurnAction, client: SocketAddr) -> TurnAction {
        match action {
            TurnAction::SendToClient { wire, .. } => TurnAction::SendToClient {
                to_client: client,
                wire,
            },
            other => other,
        }
    }

    fn handle_allocate(
        &mut self,
        client: SocketAddr,
        msg: &StunMessage,
        raw: &[u8],
        now_ms: u64,
    ) -> TurnAction {
        let (username, key) = match self.verify_auth(msg, raw) {
            Ok(v) => v,
            Err(act) => return Self::patch_client(act, client),
        };

        // Check REQUESTED-TRANSPORT = UDP (17 << 24) if present.
        if let Some(tr) = msg.get_u32(attr::REQUESTED_TRANSPORT) {
            if (tr >> 24) != 17 {
                let mut err = msg.reply(false);
                err.add_error(code::UNSUPPORTED_TRANSPORT, "Unsupported Transport Protocol");
                return TurnAction::SendToClient {
                    to_client: client,
                    wire: err.encode(Some(&key), false),
                };
            }
        }

        if self.allocations.contains_key(&client) {
            let mut err = msg.reply(false);
            err.add_error(code::ALLOCATION_MISMATCH, "Allocation Mismatch");
            return TurnAction::SendToClient {
                to_client: client,
                wire: err.encode(Some(&key), false),
            };
        }

        let Some(relayed) = self.alloc_relay_addr() else {
            let mut err = msg.reply(false);
            err.add_error(code::INSUFFICIENT_CAPACITY, "Insufficient Capacity");
            return TurnAction::SendToClient {
                to_client: client,
                wire: err.encode(Some(&key), false),
            };
        };

        let lifetime = msg
            .get_u32(attr::LIFETIME)
            .unwrap_or(DEFAULT_TURN_LIFETIME_SECS)
            .clamp(60, MAX_TURN_LIFETIME_SECS);
        let expires_at_ms = now_ms.saturating_add((lifetime as u64) * 1000);

        self.allocations.insert(
            client,
            TurnAllocation {
                client,
                relayed,
                username,
                expires_at_ms,
                permissions: BTreeMap::new(),
                channels: BTreeMap::new(),
            },
        );
        self.relayed_index.insert(relayed, client);

        let mut reply = msg.reply(true);
        reply.add_xor_address(attr::XOR_RELAYED_ADDRESS, relayed);
        reply.add_xor_address(attr::XOR_MAPPED_ADDRESS, client);
        reply.add_u32(attr::LIFETIME, lifetime);
        TurnAction::SendToClient {
            to_client: client,
            wire: reply.encode(Some(&key), false),
        }
    }

    fn handle_refresh(
        &mut self,
        client: SocketAddr,
        msg: &StunMessage,
        raw: &[u8],
        now_ms: u64,
    ) -> TurnAction {
        let (_username, key) = match self.verify_auth(msg, raw) {
            Ok(v) => v,
            Err(act) => return Self::patch_client(act, client),
        };
        let requested = msg
            .get_u32(attr::LIFETIME)
            .unwrap_or(DEFAULT_TURN_LIFETIME_SECS)
            .min(MAX_TURN_LIFETIME_SECS);

        if requested == 0 {
            if let Some(alloc) = self.allocations.remove(&client) {
                self.relayed_index.remove(&alloc.relayed);
            }
            let mut reply = msg.reply(true);
            reply.add_u32(attr::LIFETIME, 0);
            return TurnAction::SendToClient {
                to_client: client,
                wire: reply.encode(Some(&key), false),
            };
        }

        let Some(alloc) = self.allocations.get_mut(&client) else {
            let mut err = msg.reply(false);
            err.add_error(code::ALLOCATION_MISMATCH, "Allocation Mismatch");
            return TurnAction::SendToClient {
                to_client: client,
                wire: err.encode(Some(&key), false),
            };
        };
        alloc.expires_at_ms = now_ms.saturating_add((requested as u64) * 1000);
        let mut reply = msg.reply(true);
        reply.add_u32(attr::LIFETIME, requested);
        TurnAction::SendToClient {
            to_client: client,
            wire: reply.encode(Some(&key), false),
        }
    }

    fn handle_create_permission(
        &mut self,
        client: SocketAddr,
        msg: &StunMessage,
        raw: &[u8],
        now_ms: u64,
    ) -> TurnAction {
        let (_username, key) = match self.verify_auth(msg, raw) {
            Ok(v) => v,
            Err(act) => return Self::patch_client(act, client),
        };
        let Some(peer) = msg.xor_address(attr::XOR_PEER_ADDRESS) else {
            let mut err = msg.reply(false);
            err.add_error(code::BAD_REQUEST, "Missing XOR-PEER-ADDRESS");
            return TurnAction::SendToClient {
                to_client: client,
                wire: err.encode(Some(&key), false),
            };
        };
        let Some(alloc) = self.allocations.get_mut(&client) else {
            let mut err = msg.reply(false);
            err.add_error(code::ALLOCATION_MISMATCH, "Allocation Mismatch");
            return TurnAction::SendToClient {
                to_client: client,
                wire: err.encode(Some(&key), false),
            };
        };
        alloc.permissions.insert(
            peer.ip(),
            now_ms.saturating_add(TURN_PERMISSION_LIFETIME_MS),
        );
        let reply = msg.reply(true);
        TurnAction::SendToClient {
            to_client: client,
            wire: reply.encode(Some(&key), false),
        }
    }

    fn handle_channel_bind(
        &mut self,
        client: SocketAddr,
        msg: &StunMessage,
        raw: &[u8],
        now_ms: u64,
    ) -> TurnAction {
        let (_username, key) = match self.verify_auth(msg, raw) {
            Ok(v) => v,
            Err(act) => return Self::patch_client(act, client),
        };
        let Some(ch_raw) = msg.get_u32(attr::CHANNEL_NUMBER) else {
            let mut err = msg.reply(false);
            err.add_error(code::BAD_REQUEST, "Missing CHANNEL-NUMBER");
            return TurnAction::SendToClient {
                to_client: client,
                wire: err.encode(Some(&key), false),
            };
        };
        let channel = (ch_raw >> 16) as u16;
        if !(0x4000..=0x7FFF).contains(&channel) {
            let mut err = msg.reply(false);
            err.add_error(code::BAD_REQUEST, "Invalid Channel Number");
            return TurnAction::SendToClient {
                to_client: client,
                wire: err.encode(Some(&key), false),
            };
        }
        let Some(peer) = msg.xor_address(attr::XOR_PEER_ADDRESS) else {
            let mut err = msg.reply(false);
            err.add_error(code::BAD_REQUEST, "Missing XOR-PEER-ADDRESS");
            return TurnAction::SendToClient {
                to_client: client,
                wire: err.encode(Some(&key), false),
            };
        };
        let Some(alloc) = self.allocations.get_mut(&client) else {
            let mut err = msg.reply(false);
            err.add_error(code::ALLOCATION_MISMATCH, "Allocation Mismatch");
            return TurnAction::SendToClient {
                to_client: client,
                wire: err.encode(Some(&key), false),
            };
        };
        alloc.channels.insert(
            channel,
            (peer, now_ms.saturating_add(TURN_CHANNEL_LIFETIME_MS)),
        );
        // RFC 8656 §12.2: ChannelBind also installs/refreshes a permission for the peer IP.
        alloc.permissions.insert(
            peer.ip(),
            now_ms.saturating_add(TURN_PERMISSION_LIFETIME_MS),
        );
        let reply = msg.reply(true);
        TurnAction::SendToClient {
            to_client: client,
            wire: reply.encode(Some(&key), false),
        }
    }

    fn handle_send_indication(
        &self,
        client: SocketAddr,
        msg: &StunMessage,
        now_ms: u64,
    ) -> TurnAction {
        let Some(alloc) = self.allocations.get(&client) else {
            return TurnAction::Drop;
        };
        if alloc.expires_at_ms <= now_ms {
            return TurnAction::Drop;
        }
        let (Some(peer), Some(data)) = (msg.xor_address(attr::XOR_PEER_ADDRESS), msg.get(attr::DATA))
        else {
            return TurnAction::Drop;
        };
        if !alloc.has_permission(peer.ip(), now_ms) {
            return TurnAction::Drop;
        }
        TurnAction::RelayToPeer {
            from_relayed: alloc.relayed,
            to_peer: peer,
            payload: data.to_vec(),
        }
    }

    fn handle_channel_data(
        &self,
        client: SocketAddr,
        channel: u16,
        payload: &[u8],
        now_ms: u64,
    ) -> TurnAction {
        let Some(alloc) = self.allocations.get(&client) else {
            return TurnAction::Drop;
        };
        if alloc.expires_at_ms <= now_ms {
            return TurnAction::Drop;
        }
        let Some(&(peer, exp)) = alloc.channels.get(&channel) else {
            return TurnAction::Drop;
        };
        if exp <= now_ms {
            return TurnAction::Drop;
        }
        TurnAction::RelayToPeer {
            from_relayed: alloc.relayed,
            to_peer: peer,
            payload: payload.to_vec(),
        }
    }

    fn alloc_relay_addr(&mut self) -> Option<SocketAddr> {
        let total = (self.relay_port_end - self.relay_port_start) as usize + 1;
        for _ in 0..total {
            let port = self.next_relay_port;
            self.next_relay_port = if port >= self.relay_port_end {
                self.relay_port_start
            } else {
                port + 1
            };
            let cand = SocketAddr::new(self.relay_ip, port);
            if !self.relayed_index.contains_key(&cand) {
                return Some(cand);
            }
        }
        None
    }
}


// ============================================================================
// WireGuard / DERP Data-Plane Frame Relay (Tailscale DERP v2 Framing)
// ============================================================================

/// Maximum DERP frame payload length (64 KiB, matching Tailscale DERP spec).
pub const MAX_DERP_FRAME_LEN: usize = 64 * 1024;

/// DERP frame header size: 1-byte type + 4-byte big-endian payload length.
pub const DERP_FRAME_HEADER_LEN: usize = 5;

/// DERP wire frame type tags.
pub mod derp_frame_type {
    pub const SERVER_KEY: u8 = 0x01;
    pub const CLIENT_INFO: u8 = 0x02;
    pub const SERVER_INFO: u8 = 0x03;
    pub const SEND_PACKET: u8 = 0x04;
    pub const RECV_PACKET: u8 = 0x05;
    pub const KEEP_ALIVE: u8 = 0x06;
    pub const NOTE_PREFERRED: u8 = 0x07;
    pub const PEER_GONE: u8 = 0x08;
}

/// Reason codes carried by [`DerpFrame::PeerGone`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PeerGoneReason {
    Disconnected = 0,
    NotHere = 1,
}

impl PeerGoneReason {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::NotHere,
            _ => Self::Disconnected,
        }
    }
}

/// Errors produced when decoding or routing DERP frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerpError {
    Truncated,
    FrameTooLarge,
    UnknownFrameType(u8),
    InvalidPayload,
}

/// Decoded WireGuard/DERP data-plane control or relay frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DerpFrame {
    /// Server public key announcement (`0x01`).
    ServerKey { server_key: [u8; 32] },
    /// Client identity & encrypted metadata (`0x02`).
    ClientInfo {
        client_key: [u8; 32],
        info: Vec<u8>,
    },
    /// Server capabilities / protocol version payload (`0x03`).
    ServerInfo { info: Vec<u8> },
    /// Client -> DERP: forward encrypted WireGuard packet to `dst_key` (`0x04`).
    SendPacket {
        dst_key: [u8; 32],
        payload: Vec<u8>,
    },
    /// DERP -> Client: deliver encrypted WireGuard packet from `src_key` (`0x05`).
    RecvPacket {
        src_key: [u8; 32],
        payload: Vec<u8>,
    },
    /// Bidirectional liveness keepalive (`0x06`).
    KeepAlive,
    /// Client notifies server whether this DERP region is its home/preferred relay (`0x07`).
    NotePreferred { preferred: bool },
    /// Server notifies client that `peer_key` is disconnected or not present (`0x08`).
    PeerGone {
        peer_key: [u8; 32],
        reason: PeerGoneReason,
    },
}

impl DerpFrame {
    /// Encodes this frame into wire format: `[type: u8][len: u32 BE][payload...]`.
    pub fn encode(&self) -> Result<Vec<u8>, DerpError> {
        let (ft, payload): (u8, Vec<u8>) = match self {
            Self::ServerKey { server_key } => (derp_frame_type::SERVER_KEY, server_key.to_vec()),
            Self::ClientInfo { client_key, info } => {
                let mut buf = Vec::with_capacity(32 + info.len());
                buf.extend_from_slice(client_key);
                buf.extend_from_slice(info);
                (derp_frame_type::CLIENT_INFO, buf)
            }
            Self::ServerInfo { info } => (derp_frame_type::SERVER_INFO, info.clone()),
            Self::SendPacket { dst_key, payload } => {
                let mut buf = Vec::with_capacity(32 + payload.len());
                buf.extend_from_slice(dst_key);
                buf.extend_from_slice(payload);
                (derp_frame_type::SEND_PACKET, buf)
            }
            Self::RecvPacket { src_key, payload } => {
                let mut buf = Vec::with_capacity(32 + payload.len());
                buf.extend_from_slice(src_key);
                buf.extend_from_slice(payload);
                (derp_frame_type::RECV_PACKET, buf)
            }
            Self::KeepAlive => (derp_frame_type::KEEP_ALIVE, Vec::new()),
            Self::NotePreferred { preferred } => (
                derp_frame_type::NOTE_PREFERRED,
                vec![if *preferred { 1 } else { 0 }],
            ),
            Self::PeerGone { peer_key, reason } => {
                let mut buf = Vec::with_capacity(33);
                buf.extend_from_slice(peer_key);
                buf.push(*reason as u8);
                (derp_frame_type::PEER_GONE, buf)
            }
        };

        if payload.len() > MAX_DERP_FRAME_LEN {
            return Err(DerpError::FrameTooLarge);
        }

        let mut out = Vec::with_capacity(DERP_FRAME_HEADER_LEN + payload.len());
        out.push(ft);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decodes one DERP frame from `buf`, returning `(frame, bytes_consumed)`.
    pub fn decode(buf: &[u8]) -> Result<(Self, usize), DerpError> {
        if buf.len() < DERP_FRAME_HEADER_LEN {
            return Err(DerpError::Truncated);
        }
        let ft = buf[0];
        let len = u32::from_be_bytes([buf[1], buf[2], buf[3], buf[4]]) as usize;
        if len > MAX_DERP_FRAME_LEN {
            return Err(DerpError::FrameTooLarge);
        }
        let total = DERP_FRAME_HEADER_LEN + len;
        if buf.len() < total {
            return Err(DerpError::Truncated);
        }
        let payload = &buf[DERP_FRAME_HEADER_LEN..total];

        let frame = match ft {
            derp_frame_type::SERVER_KEY => {
                if payload.len() != 32 {
                    return Err(DerpError::InvalidPayload);
                }
                let mut server_key = [0u8; 32];
                server_key.copy_from_slice(payload);
                Self::ServerKey { server_key }
            }
            derp_frame_type::CLIENT_INFO => {
                if payload.len() < 32 {
                    return Err(DerpError::InvalidPayload);
                }
                let mut client_key = [0u8; 32];
                client_key.copy_from_slice(&payload[..32]);
                Self::ClientInfo {
                    client_key,
                    info: payload[32..].to_vec(),
                }
            }
            derp_frame_type::SERVER_INFO => Self::ServerInfo {
                info: payload.to_vec(),
            },
            derp_frame_type::SEND_PACKET => {
                if payload.len() < 32 {
                    return Err(DerpError::InvalidPayload);
                }
                let mut dst_key = [0u8; 32];
                dst_key.copy_from_slice(&payload[..32]);
                Self::SendPacket {
                    dst_key,
                    payload: payload[32..].to_vec(),
                }
            }
            derp_frame_type::RECV_PACKET => {
                if payload.len() < 32 {
                    return Err(DerpError::InvalidPayload);
                }
                let mut src_key = [0u8; 32];
                src_key.copy_from_slice(&payload[..32]);
                Self::RecvPacket {
                    src_key,
                    payload: payload[32..].to_vec(),
                }
            }
            derp_frame_type::KEEP_ALIVE => {
                if !payload.is_empty() {
                    return Err(DerpError::InvalidPayload);
                }
                Self::KeepAlive
            }
            derp_frame_type::NOTE_PREFERRED => {
                if payload.len() != 1 {
                    return Err(DerpError::InvalidPayload);
                }
                Self::NotePreferred {
                    preferred: payload[0] != 0,
                }
            }
            derp_frame_type::PEER_GONE => {
                if payload.len() != 33 {
                    return Err(DerpError::InvalidPayload);
                }
                let mut peer_key = [0u8; 32];
                peer_key.copy_from_slice(&payload[..32]);
                Self::PeerGone {
                    peer_key,
                    reason: PeerGoneReason::from_u8(payload[32]),
                }
            }
            other => return Err(DerpError::UnknownFrameType(other)),
        };

        Ok((frame, total))
    }
}

/// Connected client entry inside [`DerpRelay`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerpClientState {
    pub conn_id: u64,
    pub pubkey: [u8; 32],
    pub preferred: bool,
    pub last_seen_ms: u64,
    pub packets_sent: u64,
    pub packets_received: u64,
    pub bytes_relayed: u64,
}

/// Outgoing action emitted by [`DerpRelay`] for the TLS/TCP socket layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DerpAction {
    SendFrame { to_conn: u64, frame: DerpFrame },
    CloseConn(u64),
}

/// Pure `#![no_std]` WireGuard/DERP data-plane frame router.
#[derive(Clone, Debug)]
pub struct DerpRelay {
    pub server_key: [u8; 32],
    pub server_info_json: String,
    clients: BTreeMap<[u8; 32], DerpClientState>,
    conn_to_key: BTreeMap<u64, [u8; 32]>,
    pub total_packets_relayed: u64,
    pub total_bytes_relayed: u64,
}

impl DerpRelay {
    pub fn new(server_key: [u8; 32]) -> Self {
        Self {
            server_key,
            server_info_json: "{\"version\":2,\"server\":\"sex-edge-derp\"}".to_string(),
            clients: BTreeMap::new(),
            conn_to_key: BTreeMap::new(),
            total_packets_relayed: 0,
            total_bytes_relayed: 0,
        }
    }

    pub fn client_count(&self) -> usize {
        self.clients.len()
    }

    pub fn client(&self, pubkey: &[u8; 32]) -> Option<&DerpClientState> {
        self.clients.get(pubkey)
    }

    /// Registers an authenticated DERP client connection and emits `ServerKey` + `ServerInfo`.
    pub fn register_client(
        &mut self,
        conn_id: u64,
        pubkey: [u8; 32],
        now_ms: u64,
    ) -> Vec<DerpAction> {
        let mut actions = Vec::new();
        if let Some(old) = self.clients.remove(&pubkey) {
            self.conn_to_key.remove(&old.conn_id);
            if old.conn_id != conn_id {
                actions.push(DerpAction::CloseConn(old.conn_id));
            }
        }
        self.clients.insert(
            pubkey,
            DerpClientState {
                conn_id,
                pubkey,
                preferred: false,
                last_seen_ms: now_ms,
                packets_sent: 0,
                packets_received: 0,
                bytes_relayed: 0,
            },
        );
        self.conn_to_key.insert(conn_id, pubkey);

        actions.push(DerpAction::SendFrame {
            to_conn: conn_id,
            frame: DerpFrame::ServerKey {
                server_key: self.server_key,
            },
        });
        actions.push(DerpAction::SendFrame {
            to_conn: conn_id,
            frame: DerpFrame::ServerInfo {
                info: self.server_info_json.as_bytes().to_vec(),
            },
        });
        actions
    }

    /// Routes an incoming [`DerpFrame`] from `from_conn` at `now_ms`.
    pub fn handle_frame(
        &mut self,
        from_conn: u64,
        frame: DerpFrame,
        now_ms: u64,
    ) -> Vec<DerpAction> {
        let Some(&src_key) = self.conn_to_key.get(&from_conn) else {
            return Vec::new();
        };
        if let Some(st) = self.clients.get_mut(&src_key) {
            st.last_seen_ms = now_ms;
        }

        match frame {
            DerpFrame::SendPacket { dst_key, payload } => {
                let bytes = payload.len() as u64;
                if let Some(dst) = self.clients.get_mut(&dst_key) {
                    let dst_conn = dst.conn_id;
                    dst.packets_received = dst.packets_received.saturating_add(1);
                    if let Some(src) = self.clients.get_mut(&src_key) {
                        src.packets_sent = src.packets_sent.saturating_add(1);
                        src.bytes_relayed = src.bytes_relayed.saturating_add(bytes);
                    }
                    self.total_packets_relayed = self.total_packets_relayed.saturating_add(1);
                    self.total_bytes_relayed = self.total_bytes_relayed.saturating_add(bytes);
                    vec![DerpAction::SendFrame {
                        to_conn: dst_conn,
                        frame: DerpFrame::RecvPacket { src_key, payload },
                    }]
                } else {
                    vec![DerpAction::SendFrame {
                        to_conn: from_conn,
                        frame: DerpFrame::PeerGone {
                            peer_key: dst_key,
                            reason: PeerGoneReason::NotHere,
                        },
                    }]
                }
            }
            DerpFrame::KeepAlive => vec![DerpAction::SendFrame {
                to_conn: from_conn,
                frame: DerpFrame::KeepAlive,
            }],
            DerpFrame::NotePreferred { preferred } => {
                if let Some(st) = self.clients.get_mut(&src_key) {
                    st.preferred = preferred;
                }
                Vec::new()
            }
            DerpFrame::ClientInfo { .. }
            | DerpFrame::ServerInfo { .. }
            | DerpFrame::ServerKey { .. }
            | DerpFrame::RecvPacket { .. }
            | DerpFrame::PeerGone { .. } => Vec::new(),
        }
    }

    /// Removes a disconnected client connection from the relay table.
    pub fn disconnect_conn(&mut self, conn_id: u64) -> Option<[u8; 32]> {
        let key = self.conn_to_key.remove(&conn_id)?;
        self.clients.remove(&key);
        Some(key)
    }

    /// Sweeps clients whose `last_seen_ms` is older than `idle_timeout_ms`.
    pub fn sweep_idle(&mut self, now_ms: u64, idle_timeout_ms: u64) -> Vec<DerpAction> {
        let stale: Vec<([u8; 32], u64)> = self
            .clients
            .iter()
            .filter(|(_, c)| now_ms.saturating_sub(c.last_seen_ms) >= idle_timeout_ms)
            .map(|(k, c)| (*k, c.conn_id))
            .collect();
        let mut actions = Vec::with_capacity(stale.len());
        for (k, cid) in stale {
            self.clients.remove(&k);
            self.conn_to_key.remove(&cid);
            actions.push(DerpAction::CloseConn(cid));
        }
        actions
    }
}

// ============================================================================
// Headscale Admin REST JSON Router (`/api/v1/tailnet/*`)
// ============================================================================

/// HTTP JSON response returned by [`TailnetCoordinator::handle_admin_request`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdminApiResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub body: String,
}

impl AdminApiResponse {
    pub fn ok_json(body: String) -> Self {
        Self {
            status: 200,
            content_type: "application/json",
            body,
        }
    }

    pub fn created_json(body: String) -> Self {
        Self {
            status: 201,
            content_type: "application/json",
            body,
        }
    }

    pub fn err_json(status: u16, message: &str) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: format!("{{\"error\":\"{}\"}}", json_escape(message)),
        }
    }
}

impl TailnetCoordinator {
    /// Returns all registered nodes across all tailnets.
    pub fn nodes(&self) -> Vec<&TailnetNode> {
        self.nodes.values().collect()
    }

    /// Creates a new Headscale pre-authentication key for `tailnet` / `user`.
    pub fn create_preauth_key(
        &mut self,
        tailnet: &str,
        user: impl Into<String>,
        reusable: bool,
        ephemeral: bool,
        now_ms: u64,
        ttl_ms: u64,
    ) -> Result<PreAuthKey, CoordError> {
        let tailnet = normalize_domain(tailnet);
        if tailnet.is_empty() {
            return Err(CoordError::EmptyTailnet);
        }
        let user = user.into();
        let id = self.next_preauth_id;
        self.next_preauth_id = self.next_preauth_id.saturating_add(1);
        let seed = format!("preauth|{tailnet}|{user}|{id}|{now_ms}");
        let digest = sex_http::tls13_trust_hsts::sha256(seed.as_bytes());
        let mut hex = String::with_capacity(48);
        for b in &digest[..24] {
            hex.push_str(&format!("{b:02x}"));
        }
        let pak = PreAuthKey {
            id,
            key: format!("tskey-auth-{hex}"),
            tailnet,
            user,
            reusable,
            ephemeral,
            used: false,
            created_at_ms: now_ms,
            expires_at_ms: now_ms.saturating_add(ttl_ms),
        };
        self.preauth_keys.insert(id, pak.clone());
        Ok(pak)
    }

    pub fn list_preauth_keys(&self) -> Vec<&PreAuthKey> {
        self.preauth_keys.values().collect()
    }

    pub fn expire_preauth_key(&mut self, id: u64) -> bool {
        self.preauth_keys.remove(&id).is_some()
    }

    /// Validates and (if non-reusable) consumes a pre-auth key.
    pub fn consume_preauth_key(&mut self, key: &str, now_ms: u64) -> Option<PreAuthKey> {
        let found_id = self
            .preauth_keys
            .iter()
            .find(|(_, p)| p.key == key && p.expires_at_ms > now_ms && (!p.used || p.reusable))
            .map(|(id, _)| *id)?;
        let pak = self.preauth_keys.get_mut(&found_id)?;
        pak.used = true;
        Some(pak.clone())
    }

    /// Headscale Admin REST JSON router for Leeloo Multipass & `sex-ops`.
    ///
    /// Supported endpoints:
    /// - `GET /api/v1/tailnet/nodes` (optional `?tailnet=<name>`)
    /// - `POST /api/v1/tailnet/nodes`
    /// - `DELETE /api/v1/tailnet/nodes/<id>`
    /// - `GET /api/v1/tailnet/routes`
    /// - `POST /api/v1/tailnet/routes`
    /// - `GET /api/v1/tailnet/acls`
    /// - `PUT /api/v1/tailnet/acls` / `POST /api/v1/tailnet/acls`
    /// - `GET /api/v1/tailnet/preauth`
    /// - `POST /api/v1/tailnet/preauth`
    /// - `DELETE /api/v1/tailnet/preauth/<id>`
    /// - `GET /api/v1/tailnet/derp`
    /// - `POST /api/v1/tailnet/derp`
    /// - `DELETE /api/v1/tailnet/derp/<region_id>`
    pub fn handle_admin_request(
        &mut self,
        method: &str,
        raw_path: &str,
        body: &str,
        now_ms: u64,
    ) -> AdminApiResponse {
        let (path, query) = raw_path
            .split_once('?')
            .map(|(p, q)| (p, Some(q)))
            .unwrap_or((raw_path, None));
        let path = path.trim_end_matches('/');

        match (method, path) {
            ("GET", "/api/v1/tailnet/nodes") => {
                let filter_tailnet = query.and_then(|q| {
                    q.split('&')
                        .find_map(|kv| kv.strip_prefix("tailnet="))
                        .map(normalize_domain)
                });
                let items: Vec<String> = self
                    .nodes
                    .values()
                    .filter(|n| filter_tailnet.as_ref().is_none_or(|t| &n.tailnet == t))
                    .map(node_to_json)
                    .collect();
                AdminApiResponse::ok_json(format!("{{\"nodes\":[{}]}}", items.join(",")))
            }
            ("POST", "/api/v1/tailnet/nodes") => {
                let tailnet = json_str(body, "tailnet").unwrap_or_else(|| "primary".to_string());
                let name = match json_str(body, "name") {
                    Some(n) if !n.is_empty() => n,
                    _ => return AdminApiResponse::err_json(400, "missing node name"),
                };
                let user = json_str(body, "user").unwrap_or_else(|| "admin@sexos".to_string());
                let home_derp = json_u64(body, "home_derp").unwrap_or(900) as u16;
                let pubkey = match json_str(body, "wg_public_key") {
                    Some(hex) => match parse_hex_32(&hex) {
                        Some(k) => k,
                        None => return AdminApiResponse::err_json(400, "invalid wg_public_key hex"),
                    },
                    None => {
                        let seed = format!("wg|{tailnet}|{name}|{now_ms}");
                        sex_http::tls13_trust_hsts::sha256(seed.as_bytes())
                    }
                };
                match self.register_node(
                    &tailnet,
                    &name,
                    user,
                    Vec::new(),
                    pubkey,
                    Vec::new(),
                    home_derp,
                    now_ms,
                ) {
                    Ok(node) => AdminApiResponse::created_json(node_to_json(&node)),
                    Err(e) => AdminApiResponse::err_json(400, &format!("{e:?}")),
                }
            }
            ("DELETE", p) if p.starts_with("/api/v1/tailnet/nodes/") => {
                let id_str = &p["/api/v1/tailnet/nodes/".len()..];
                let Ok(id) = id_str.parse::<u64>() else {
                    return AdminApiResponse::err_json(400, "invalid node id");
                };
                if self.remove_node(id).is_some() {
                    AdminApiResponse::ok_json(format!("{{\"deleted\":true,\"id\":{id}}}"))
                } else {
                    AdminApiResponse::err_json(404, "node not found")
                }
            }
            ("GET", "/api/v1/tailnet/routes") => {
                let mut entries = Vec::new();
                for n in self.nodes.values() {
                    let adv: Vec<String> = n.advertised_routes.iter().map(cidr_to_json).collect();
                    let app: Vec<String> = n.approved_routes.iter().map(cidr_to_json).collect();
                    entries.push(format!(
                        "{{\"node_id\":{},\"name\":\"{}\",\"tailnet\":\"{}\",\"advertised\":[{}],\"approved\":[{}]}}",
                        n.id,
                        json_escape(&n.name),
                        json_escape(&n.tailnet),
                        adv.join(","),
                        app.join(",")
                    ));
                }
                AdminApiResponse::ok_json(format!("{{\"routes\":[{}]}}", entries.join(",")))
            }
            ("POST", "/api/v1/tailnet/routes") => {
                let Some(node_id) = json_u64(body, "node_id") else {
                    return AdminApiResponse::err_json(400, "missing node_id");
                };
                let Some(cidr_str) = json_str(body, "cidr") else {
                    return AdminApiResponse::err_json(400, "missing cidr");
                };
                let Some(cidr) = parse_cidr_v4(&cidr_str) else {
                    return AdminApiResponse::err_json(400, "invalid cidr");
                };
                match self.approve_routes(node_id, vec![cidr]) {
                    Ok(()) => AdminApiResponse::ok_json(format!(
                        "{{\"approved\":true,\"node_id\":{},\"cidr\":{}}}",
                        node_id,
                        cidr_to_json(&cidr)
                    )),
                    Err(CoordError::NodeNotFound(_)) => {
                        AdminApiResponse::err_json(404, "node not found")
                    }
                    Err(e) => AdminApiResponse::err_json(400, &format!("{e:?}")),
                }
            }
            ("GET", "/api/v1/tailnet/acls") => {
                let mut entries = Vec::new();
                for (tn, pol) in &self.policies {
                    entries.push(format!(
                        "{{\"tailnet\":\"{}\",\"groups\":{},\"rules\":{}}}",
                        json_escape(tn),
                        pol.groups.len(),
                        pol.rules.len()
                    ));
                }
                AdminApiResponse::ok_json(format!("{{\"acls\":[{}]}}", entries.join(",")))
            }
            ("PUT" | "POST", "/api/v1/tailnet/acls") => {
                let tailnet = json_str(body, "tailnet").unwrap_or_else(|| "primary".to_string());
                let mode = json_str(body, "mode").unwrap_or_else(|| "allow_all".to_string());
                let policy = if mode == "deny_all" {
                    AclPolicy::new()
                } else {
                    AclPolicy::allow_all()
                };
                self.set_policy(&tailnet, policy);
                AdminApiResponse::ok_json(format!(
                    "{{\"updated\":true,\"tailnet\":\"{}\",\"mode\":\"{}\"}}",
                    json_escape(&tailnet),
                    json_escape(&mode)
                ))
            }
            ("GET", "/api/v1/tailnet/preauth") => {
                let items: Vec<String> = self
                    .preauth_keys
                    .values()
                    .map(preauth_to_json)
                    .collect();
                AdminApiResponse::ok_json(format!("{{\"preauth_keys\":[{}]}}", items.join(",")))
            }
            ("POST", "/api/v1/tailnet/preauth") => {
                let tailnet = json_str(body, "tailnet").unwrap_or_else(|| "primary".to_string());
                let user = json_str(body, "user").unwrap_or_else(|| "admin@sexos".to_string());
                let reusable = json_bool(body, "reusable").unwrap_or(false);
                let ephemeral = json_bool(body, "ephemeral").unwrap_or(false);
                let ttl_secs = json_u64(body, "ttl_secs").unwrap_or(3600);
                match self.create_preauth_key(
                    &tailnet,
                    user,
                    reusable,
                    ephemeral,
                    now_ms,
                    ttl_secs.saturating_mul(1000),
                ) {
                    Ok(pak) => AdminApiResponse::created_json(preauth_to_json(&pak)),
                    Err(e) => AdminApiResponse::err_json(400, &format!("{e:?}")),
                }
            }
            ("DELETE", p) if p.starts_with("/api/v1/tailnet/preauth/") => {
                let id_str = &p["/api/v1/tailnet/preauth/".len()..];
                let Ok(id) = id_str.parse::<u64>() else {
                    return AdminApiResponse::err_json(400, "invalid preauth key id");
                };
                if self.expire_preauth_key(id) {
                    AdminApiResponse::ok_json(format!("{{\"expired\":true,\"id\":{id}}}"))
                } else {
                    AdminApiResponse::err_json(404, "preauth key not found")
                }
            }
            ("GET", "/api/v1/tailnet/derp") => {
                let mut regions = Vec::new();
                for r in self.derp_map.regions.values() {
                    let nodes: Vec<String> = r
                        .nodes
                        .iter()
                        .map(|n| {
                            format!(
                                "{{\"name\":\"{}\",\"hostname\":\"{}\",\"ipv4\":\"{}.{}.{}.{}\",\"stun_port\":{},\"derp_port\":{}}}",
                                json_escape(&n.name),
                                json_escape(&n.hostname),
                                n.ipv4[0], n.ipv4[1], n.ipv4[2], n.ipv4[3],
                                n.stun_port,
                                n.derp_port
                            )
                        })
                        .collect();
                    regions.push(format!(
                        "{{\"region_id\":{},\"region_code\":\"{}\",\"region_name\":\"{}\",\"nodes\":[{}]}}",
                        r.region_id,
                        json_escape(&r.region_code),
                        json_escape(&r.region_name),
                        nodes.join(",")
                    ));
                }
                AdminApiResponse::ok_json(format!("{{\"regions\":[{}]}}", regions.join(",")))
            }
            ("POST", "/api/v1/tailnet/derp") => {
                let Some(region_id) = json_u64(body, "region_id") else {
                    return AdminApiResponse::err_json(400, "missing region_id");
                };
                let region_code =
                    json_str(body, "region_code").unwrap_or_else(|| format!("r{region_id}"));
                let region_name =
                    json_str(body, "region_name").unwrap_or_else(|| region_code.clone());
                let hostname =
                    json_str(body, "hostname").unwrap_or_else(|| "derp.zima.lan".to_string());
                let ipv4 = json_str(body, "ipv4")
                    .and_then(|s| parse_ipv4(&s))
                    .unwrap_or([127, 0, 0, 1]);
                let stun_port = json_u64(body, "stun_port").unwrap_or(3478) as u16;
                let derp_port = json_u64(body, "derp_port").unwrap_or(443) as u16;

                let region = DerpRegion {
                    region_id: region_id as u16,
                    region_code: region_code.clone(),
                    region_name: region_name.clone(),
                    nodes: vec![DerpNode {
                        name: format!("{region_code}-1"),
                        hostname,
                        ipv4,
                        stun_port,
                        derp_port,
                    }],
                };
                self.derp_map.upsert_region(region);
                AdminApiResponse::created_json(format!(
                    "{{\"upserted\":true,\"region_id\":{},\"region_code\":\"{}\"}}",
                    region_id,
                    json_escape(&region_code)
                ))
            }
            ("DELETE", p) if p.starts_with("/api/v1/tailnet/derp/") => {
                let id_str = &p["/api/v1/tailnet/derp/".len()..];
                let Ok(rid) = id_str.parse::<u16>() else {
                    return AdminApiResponse::err_json(400, "invalid region_id");
                };
                if self.derp_map.remove_region(rid) {
                    AdminApiResponse::ok_json(format!("{{\"deleted\":true,\"region_id\":{rid}}}"))
                } else {
                    AdminApiResponse::err_json(404, "derp region not found")
                }
            }
            _ => AdminApiResponse::err_json(404, "unknown tailnet admin endpoint"),
        }
    }
}

fn node_to_json(n: &TailnetNode) -> String {
    let tags: Vec<String> = n
        .tags
        .iter()
        .map(|t| format!("\"{}\"", json_escape(t)))
        .collect();
    let approved: Vec<String> = n.approved_routes.iter().map(cidr_to_json).collect();
    format!(
        "{{\"id\":{},\"tailnet\":\"{}\",\"name\":\"{}\",\"fqdn\":\"{}\",\"user\":\"{}\",\"ipv4\":\"{}.{}.{}.{}\",\"home_derp\":{},\"online\":{},\"tags\":[{}],\"approved_routes\":[{}]}}",
        n.id,
        json_escape(&n.tailnet),
        json_escape(&n.name),
        json_escape(&n.magic_dns_name()),
        json_escape(&n.user),
        n.tailnet_ipv4[0], n.tailnet_ipv4[1], n.tailnet_ipv4[2], n.tailnet_ipv4[3],
        n.home_derp,
        n.online,
        tags.join(","),
        approved.join(",")
    )
}

fn preauth_to_json(p: &PreAuthKey) -> String {
    format!(
        "{{\"id\":{},\"key\":\"{}\",\"tailnet\":\"{}\",\"user\":\"{}\",\"reusable\":{},\"ephemeral\":{},\"used\":{},\"expires_at_ms\":{}}}",
        p.id,
        json_escape(&p.key),
        json_escape(&p.tailnet),
        json_escape(&p.user),
        p.reusable,
        p.ephemeral,
        p.used,
        p.expires_at_ms
    )
}

fn cidr_to_json(c: &CidrV4) -> String {
    format!(
        "\"{}.{}.{}.{}/{}\"",
        c.network[0], c.network[1], c.network[2], c.network[3], c.prefix_len
    )
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn find_json_field<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = body.find(&needle)?;
    let rest = body[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    Some(rest)
}

fn json_str(body: &str, key: &str) -> Option<String> {
    let rest = find_json_field(body, key)?;
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut escaped = false;
    for ch in rest.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn json_u64(body: &str, key: &str) -> Option<u64> {
    let rest = find_json_field(body, key)?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn json_bool(body: &str, key: &str) -> Option<bool> {
    let rest = find_json_field(body, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_ipv4(s: &str) -> Option<[u8; 4]> {
    let mut parts = s.trim().split('.');
    let a = parts.next()?.parse::<u8>().ok()?;
    let b = parts.next()?.parse::<u8>().ok()?;
    let c = parts.next()?.parse::<u8>().ok()?;
    let d = parts.next()?.parse::<u8>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some([a, b, c, d])
}

fn parse_cidr_v4(s: &str) -> Option<CidrV4> {
    let (ip_str, pfx_str) = s.trim().split_once('/')?;
    let ip = parse_ipv4(ip_str)?;
    let pfx: u8 = pfx_str.parse().ok()?;
    if pfx > 32 {
        return None;
    }
    Some(CidrV4::new(ip, pfx))
}

fn parse_hex_32(s: &str) -> Option<[u8; 32]> {
    let s = s.trim();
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
