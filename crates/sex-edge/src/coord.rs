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

/// Multi-tailnet coordinator replacing `headscale` + `headscale-sexos` + `headplane`.
#[derive(Clone, Debug)]
pub struct TailnetCoordinator {
    next_node_id: u64,
    /// Per-tailnet next host offset in `100.64.0.0/10` (starting at `100.64.0.1`).
    ip_cursors: BTreeMap<String, u32>,
    nodes: BTreeMap<u64, TailnetNode>,
    policies: BTreeMap<String, AclPolicy>,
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
            ip_cursors: BTreeMap::new(),
            nodes: BTreeMap::new(),
            policies: BTreeMap::new(),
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
