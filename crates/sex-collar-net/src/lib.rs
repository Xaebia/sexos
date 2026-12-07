// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Collar Per-App Default-Deny Firewall, Kill-Switch WireGuard Policy Engine,
//! and Keyholder Time-Bounded Capability Broker (L18/L19).
//!
//! Design invariants:
//! - `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crates, pure integer math.
//! - Default-deny for every unknown or unconfigured `AppId`.
//! - Fail-closed WireGuard kill-switch: when `kill_switch == true` and the tunnel is not
//!   `Established`, only the configured WireGuard handshake peer UDP endpoint is permitted;
//!   every other packet is dropped with `RouteDecision::DropKillSwitch` (zero plaintext leakage).
//! - Keyholder leases support monotonic attenuation (never escalating rights or extending expiry)
//!   and instant per-app generation-bumped revocation.
//! - Uses canonical SexOS lifecycle terminology (`graft`, `prune`, `hotswap`, `Reboot`).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::{BTreeMap, VecDeque};
use alloc::vec::Vec;

/// Canonical SexOS lifecycle operations supported by Collar network policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LifecycleVerb {
    Graft,
    Prune,
    Hotswap,
    Reboot,
}

impl LifecycleVerb {
    /// All canonical SexOS verbs in order.
    pub const ALL: [Self; 4] = [Self::Graft, Self::Prune, Self::Hotswap, Self::Reboot];

    /// Canonical string spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Graft => "graft",
            Self::Prune => "prune",
            Self::Hotswap => "hotswap",
            Self::Reboot => "Reboot",
        }
    }
}

/// Stable identifier for an application subject to Collar policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AppId(pub u64);

impl AppId {
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Pure-integer IPv4 address representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Ipv4Addr(pub [u8; 4]);

impl Ipv4Addr {
    pub const UNSPECIFIED: Self = Self([0, 0, 0, 0]);

    pub const fn new(a: u8, b: u8, c: u8, d: u8) -> Self {
        Self([a, b, c, d])
    }

    pub const fn to_u32(self) -> u32 {
        u32::from_be_bytes(self.0)
    }

    pub const fn from_u32(bits: u32) -> Self {
        Self(bits.to_be_bytes())
    }

    /// Returns `true` for RFC 1918 private networks (`10/8`, `172.16/12`, `192.168/16`).
    pub const fn is_private(self) -> bool {
        let [a, b, _, _] = self.0;
        a == 10 || (a == 172 && (b & 0xF0) == 16) || (a == 192 && b == 168)
    }

    /// Returns `true` for `127.0.0.0/8`.
    pub const fn is_loopback(self) -> bool {
        self.0[0] == 127
    }

    /// Returns `true` for RFC 3927 link-local `169.254.0.0/16`.
    pub const fn is_link_local(self) -> bool {
        self.0[0] == 169 && self.0[1] == 254
    }

    /// Returns `true` if the address is local to the LAN or host (private, link-local, or loopback).
    pub const fn is_lan(self) -> bool {
        self.is_private() || self.is_link_local() || self.is_loopback()
    }
}

/// IPv4 CIDR block (`addr/prefix_len`, with `0 <= prefix_len <= 32`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CidrV4 {
    pub addr: Ipv4Addr,
    pub prefix_len: u8,
}

impl CidrV4 {
    /// Creates a CIDR block, returning `None` if `prefix_len > 32`.
    pub const fn new(addr: Ipv4Addr, prefix_len: u8) -> Option<Self> {
        if prefix_len > 32 {
            None
        } else {
            Some(Self { addr, prefix_len })
        }
    }

    /// Matches all IPv4 addresses (`0.0.0.0/0`).
    pub const fn any() -> Self {
        Self {
            addr: Ipv4Addr::UNSPECIFIED,
            prefix_len: 0,
        }
    }

    /// Matches a single host (`/32`).
    pub const fn host(addr: Ipv4Addr) -> Self {
        Self {
            addr,
            prefix_len: 32,
        }
    }

    /// Computes the bitmask without shifting by 32.
    pub const fn mask_u32(self) -> u32 {
        if self.prefix_len == 0 {
            0
        } else if self.prefix_len >= 32 {
            u32::MAX
        } else {
            u32::MAX << (32 - self.prefix_len)
        }
    }

    /// Returns `true` if `ip` lies within this CIDR block.
    pub const fn contains(self, ip: Ipv4Addr) -> bool {
        let mask = self.mask_u32();
        (self.addr.to_u32() & mask) == (ip.to_u32() & mask)
    }
}

/// Inclusive transport port range (`start..=end`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortRange {
    pub start: u16,
    pub end: u16,
}

impl PortRange {
    /// Creates an inclusive port range, returning `None` if `start > end`.
    pub const fn new(start: u16, end: u16) -> Option<Self> {
        if start > end {
            None
        } else {
            Some(Self { start, end })
        }
    }

    /// Matches a single port.
    pub const fn single(port: u16) -> Self {
        Self {
            start: port,
            end: port,
        }
    }

    /// Matches all ports (`0..=65535`).
    pub const fn any() -> Self {
        Self {
            start: 0,
            end: u16::MAX,
        }
    }

    pub const fn contains(self, port: u16) -> bool {
        port >= self.start && port <= self.end
    }
}

/// IPv4 socket endpoint (`addr:port`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SocketEndpoint {
    pub addr: Ipv4Addr,
    pub port: u16,
}

impl SocketEndpoint {
    pub const fn new(addr: Ipv4Addr, port: u16) -> Self {
        Self { addr, port }
    }
}

/// Transport protocol matched by Collar firewall and WireGuard policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Protocol {
    Tcp,
    Udp,
    Icmp,
    Quic,
}

/// Metadata for a single outbound packet evaluated by Collar.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PacketMeta {
    pub app_id: AppId,
    pub dst_ip: Ipv4Addr,
    pub dst_port: u16,
    pub proto: Protocol,
}

impl PacketMeta {
    pub const fn new(app_id: AppId, dst_ip: Ipv4Addr, dst_port: u16, proto: Protocol) -> Self {
        Self {
            app_id,
            dst_ip,
            dst_port,
            proto,
        }
    }
}

// ============================================================================
// 1. Per-App Default-Deny Firewall (#1187)
// ============================================================================

/// Per-app network access switch (#1187).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NetAccess {
    /// All network traffic is blocked regardless of per-app rules.
    Blocked,
    /// Only LAN/link-local/loopback destinations may be evaluated against rules.
    LanOnly,
    /// Any destination may be evaluated against per-app rules (default-deny fallback).
    Full,
    /// Traffic is permitted only when the WireGuard tunnel is `Established`.
    WireGuardOnly,
}

/// Action taken when an ordered firewall rule matches.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuleAction {
    Allow,
    Deny,
}

/// Ordered per-app firewall rule matching CIDR, port range, and optional protocol.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FirewallRule {
    pub rule_id: u64,
    pub cidr: CidrV4,
    pub ports: PortRange,
    pub proto: Option<Protocol>,
    pub action: RuleAction,
}

impl FirewallRule {
    pub const fn new(
        rule_id: u64,
        cidr: CidrV4,
        ports: PortRange,
        proto: Option<Protocol>,
        action: RuleAction,
    ) -> Self {
        Self {
            rule_id,
            cidr,
            ports,
            proto,
            action,
        }
    }

    pub const fn matches(&self, pkt: &PacketMeta) -> bool {
        if !self.cidr.contains(pkt.dst_ip) || !self.ports.contains(pkt.dst_port) {
            return false;
        }
        match self.proto {
            Some(p) => matches!(
                (p, pkt.proto),
                (Protocol::Tcp, Protocol::Tcp)
                    | (Protocol::Udp, Protocol::Udp)
                    | (Protocol::Icmp, Protocol::Icmp)
                    | (Protocol::Quic, Protocol::Quic)
            ),
            None => true,
        }
    }
}

/// Outcome of evaluating a packet against `CollarFirewall`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FirewallVerdict {
    Allow { matched_rule: u64 },
    DenySwitchBlocked,
    DenyLanOnly,
    DenyWireGuardRequired,
    DenyRule { matched_rule: u64 },
    DenyDefault,
}

impl FirewallVerdict {
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::Allow { .. })
    }
}

/// Bounded audit log entry produced for each firewall decision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AuditDecision {
    pub timestamp_unix: u64,
    pub app_id: AppId,
    pub dst_ip: Ipv4Addr,
    pub dst_port: u16,
    pub proto: Protocol,
    pub verdict: FirewallVerdict,
}

/// Per-app default-deny firewall with `#1187` network switches and bounded audit log.
#[derive(Clone, Debug)]
pub struct CollarFirewall {
    switches: BTreeMap<AppId, NetAccess>,
    rules: BTreeMap<AppId, Vec<FirewallRule>>,
    audit: VecDeque<AuditDecision>,
    max_audit_entries: usize,
}

impl CollarFirewall {
    /// Creates a new default-deny firewall with a bounded audit ring capacity.
    pub fn new(max_audit_entries: usize) -> Self {
        Self {
            switches: BTreeMap::new(),
            rules: BTreeMap::new(),
            audit: VecDeque::with_capacity(max_audit_entries),
            max_audit_entries,
        }
    }

    /// Sets the `#1187` network access switch for `app_id`.
    pub fn set_net_access(&mut self, app_id: AppId, access: NetAccess) {
        self.switches.insert(app_id, access);
    }

    /// Returns the `#1187` network access switch for `app_id` (defaults to `NetAccess::Blocked`).
    pub fn net_access(&self, app_id: AppId) -> NetAccess {
        self.switches
            .get(&app_id)
            .copied()
            .unwrap_or(NetAccess::Blocked)
    }

    /// Appends (grafts) an ordered rule for `app_id`. Earlier rules take precedence.
    pub fn graft_rule(&mut self, app_id: AppId, rule: FirewallRule) {
        self.rules.entry(app_id).or_default().push(rule);
    }

    /// Removes (prunes) a rule by `rule_id` for `app_id`. Returns `true` if removed.
    pub fn prune_rule(&mut self, app_id: AppId, rule_id: u64) -> bool {
        if let Some(list) = self.rules.get_mut(&app_id) {
            let before = list.len();
            list.retain(|r| r.rule_id != rule_id);
            return list.len() != before;
        }
        false
    }

    /// Atomically replaces (hotswaps) the entire ordered rule list for `app_id`.
    pub fn hotswap_rules(&mut self, app_id: AppId, rules: Vec<FirewallRule>) {
        self.rules.insert(app_id, rules);
    }

    /// Prunes all switches and rules for `app_id`, reverting it to default-deny `Blocked`.
    pub fn prune_app(&mut self, app_id: AppId) {
        self.switches.remove(&app_id);
        self.rules.remove(&app_id);
    }

    /// Resets transient firewall state on `Reboot` (clears audit log; preserves or clears policy).
    pub fn on_reboot(&mut self) {
        self.audit.clear();
    }

    /// Returns the ordered rules currently attached to `app_id`.
    pub fn rules_for(&self, app_id: AppId) -> &[FirewallRule] {
        self.rules.get(&app_id).map_or(&[], Vec::as_slice)
    }

    /// Evaluates a packet against `app_id`'s switch and ordered rules, recording an `AuditDecision`.
    pub fn evaluate(
        &mut self,
        pkt: &PacketMeta,
        tunnel_established: bool,
        now_unix: u64,
    ) -> FirewallVerdict {
        let verdict = self.evaluate_pure(pkt, tunnel_established);
        self.push_audit(AuditDecision {
            timestamp_unix: now_unix,
            app_id: pkt.app_id,
            dst_ip: pkt.dst_ip,
            dst_port: pkt.dst_port,
            proto: pkt.proto,
            verdict,
        });
        verdict
    }

    fn evaluate_pure(&self, pkt: &PacketMeta, tunnel_established: bool) -> FirewallVerdict {
        match self.net_access(pkt.app_id) {
            NetAccess::Blocked => return FirewallVerdict::DenySwitchBlocked,
            NetAccess::LanOnly => {
                if !pkt.dst_ip.is_lan() {
                    return FirewallVerdict::DenyLanOnly;
                }
            }
            NetAccess::WireGuardOnly => {
                if !tunnel_established {
                    return FirewallVerdict::DenyWireGuardRequired;
                }
            }
            NetAccess::Full => {}
        }

        if let Some(app_rules) = self.rules.get(&pkt.app_id) {
            for rule in app_rules {
                if rule.matches(pkt) {
                    return match rule.action {
                        RuleAction::Allow => FirewallVerdict::Allow {
                            matched_rule: rule.rule_id,
                        },
                        RuleAction::Deny => FirewallVerdict::DenyRule {
                            matched_rule: rule.rule_id,
                        },
                    };
                }
            }
        }

        FirewallVerdict::DenyDefault
    }

    fn push_audit(&mut self, entry: AuditDecision) {
        if self.max_audit_entries == 0 {
            return;
        }
        if self.audit.len() >= self.max_audit_entries {
            let _ = self.audit.pop_front();
        }
        self.audit.push_back(entry);
    }

    pub fn audit_log(&self) -> &VecDeque<AuditDecision> {
        &self.audit
    }

    pub fn audit_capacity(&self) -> usize {
        self.max_audit_entries
    }

    pub fn clear_audit_log(&mut self) {
        self.audit.clear();
    }
}

// ============================================================================
// 2. Kill-Switch WireGuard Policy Engine
// ============================================================================

/// WireGuard tunnel lifecycle state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TunnelState {
    Down,
    Handshaking,
    Established {
        peer_endpoint: SocketEndpoint,
        handshake_unix: u64,
        rx_bytes: u64,
        tx_bytes: u64,
    },
}

/// Routing outcome produced by `WireGuardRouter`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouteDecision {
    /// Exact UDP packet to the configured WireGuard handshake peer endpoint.
    AllowHandshakeEndpoint,
    /// Packet encapsulated and routed through the established WireGuard tunnel.
    RouteViaWireGuard,
    /// Direct egress permitted only when `kill_switch == false` and tunnel is down.
    RouteDirect,
    /// Dropped by fail-closed kill-switch to guarantee zero plaintext leakage.
    DropKillSwitch,
    /// Dropped by `CollarFirewall` policy.
    DropFirewall(FirewallVerdict),
}

/// Fail-closed WireGuard tunnel and kill-switch policy router.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WireGuardRouter {
    peer_endpoint: SocketEndpoint,
    state: TunnelState,
    kill_switch: bool,
}

impl WireGuardRouter {
    /// Creates a router starting in `TunnelState::Down`.
    pub const fn new(peer_endpoint: SocketEndpoint, kill_switch: bool) -> Self {
        Self {
            peer_endpoint,
            state: TunnelState::Down,
            kill_switch,
        }
    }

    pub const fn state(&self) -> TunnelState {
        self.state
    }

    pub const fn is_established(&self) -> bool {
        matches!(self.state, TunnelState::Established { .. })
    }

    pub const fn kill_switch(&self) -> bool {
        self.kill_switch
    }

    pub fn set_kill_switch(&mut self, enabled: bool) {
        self.kill_switch = enabled;
    }

    pub const fn peer_endpoint(&self) -> SocketEndpoint {
        self.peer_endpoint
    }

    /// Transitions tunnel into `Handshaking`.
    pub fn begin_handshake(&mut self) {
        self.state = TunnelState::Handshaking;
    }

    /// Marks the tunnel `Established` at `handshake_unix`.
    pub fn mark_established(&mut self, handshake_unix: u64) {
        self.state = TunnelState::Established {
            peer_endpoint: self.peer_endpoint,
            handshake_unix,
            rx_bytes: 0,
            tx_bytes: 0,
        };
    }

    /// Marks the tunnel `Down` (e.g. peer timeout, link loss, or `Reboot`).
    pub fn mark_down(&mut self) {
        self.state = TunnelState::Down;
    }

    /// Hotswaps the peer endpoint and drops the tunnel back to `Down` so a fresh
    /// handshake is required before any app payload can traverse.
    pub fn hotswap_peer(&mut self, new_peer: SocketEndpoint) {
        self.peer_endpoint = new_peer;
        self.state = TunnelState::Down;
    }

    /// Accounts received tunnel bytes when `Established` (saturating integer math).
    pub fn record_rx(&mut self, bytes: u64) -> bool {
        if let TunnelState::Established { rx_bytes, .. } = &mut self.state {
            *rx_bytes = rx_bytes.saturating_add(bytes);
            true
        } else {
            false
        }
    }

    /// Accounts transmitted tunnel bytes when `Established` (saturating integer math).
    pub fn record_tx(&mut self, bytes: u64) -> bool {
        if let TunnelState::Established { tx_bytes, .. } = &mut self.state {
            *tx_bytes = tx_bytes.saturating_add(bytes);
            true
        } else {
            false
        }
    }

    /// Returns `true` iff `pkt` is a UDP packet addressed to the exact WireGuard peer endpoint.
    pub const fn is_handshake_endpoint_packet(&self, pkt: &PacketMeta) -> bool {
        matches!(pkt.proto, Protocol::Udp)
            && pkt.dst_ip.to_u32() == self.peer_endpoint.addr.to_u32()
            && pkt.dst_port == self.peer_endpoint.port
    }

    /// Evaluates WireGuard kill-switch and tunnel routing for `pkt`.
    ///
    /// Fail-closed invariant: when `kill_switch == true` and tunnel is not `Established`,
    /// only `is_handshake_endpoint_packet(pkt)` is permitted (`AllowHandshakeEndpoint`);
    /// every other packet is dropped with `RouteDecision::DropKillSwitch`.
    pub const fn route_packet(&self, pkt: &PacketMeta) -> RouteDecision {
        if self.is_handshake_endpoint_packet(pkt) {
            return RouteDecision::AllowHandshakeEndpoint;
        }
        match self.state {
            TunnelState::Established { .. } => RouteDecision::RouteViaWireGuard,
            TunnelState::Down | TunnelState::Handshaking => {
                if self.kill_switch {
                    RouteDecision::DropKillSwitch
                } else {
                    RouteDecision::RouteDirect
                }
            }
        }
    }

    /// Combined enforcement: kill-switch fail-closed gate followed by `CollarFirewall` evaluation.
    pub fn route_with_firewall(
        &self,
        fw: &mut CollarFirewall,
        pkt: &PacketMeta,
        now_unix: u64,
    ) -> RouteDecision {
        // 1. Handshake peer UDP is always permitted to allow tunnel bring-up/recovery.
        if self.is_handshake_endpoint_packet(pkt) {
            return RouteDecision::AllowHandshakeEndpoint;
        }

        let established = self.is_established();

        // 2. Fail-closed kill-switch blocks all non-handshake traffic while tunnel is not Established.
        if self.kill_switch && !established {
            return RouteDecision::DropKillSwitch;
        }

        // 3. Enforce per-app firewall switch and ordered rules.
        let verdict = fw.evaluate(pkt, established, now_unix);
        if !verdict.is_allowed() {
            return RouteDecision::DropFirewall(verdict);
        }

        // 4. Route through WireGuard when established, otherwise direct (only reachable if !kill_switch).
        if established {
            RouteDecision::RouteViaWireGuard
        } else {
            RouteDecision::RouteDirect
        }
    }
}

// ============================================================================
// 3. Keyholder Time-Bounded Capability Broker
// ============================================================================

/// Standard capability right bitmasks for Collar network leases.
pub mod rights {
    pub const NET_LAN: u64 = 1 << 0;
    pub const NET_FULL: u64 = 1 << 1;
    pub const NET_WIREGUARD: u64 = 1 << 2;
    pub const GRAFT_RULES: u64 = 1 << 3;
    pub const PRUNE_RULES: u64 = 1 << 4;
    pub const HOTSWAP_TUNNEL: u64 = 1 << 5;
    pub const REBOOT_POLICY: u64 = 1 << 6;
    pub const ALL_NET: u64 =
        NET_LAN | NET_FULL | NET_WIREGUARD | GRAFT_RULES | PRUNE_RULES | HOTSWAP_TUNNEL | REBOOT_POLICY;
}

/// Revocable, expiring capability lease issued by `KeyholderBroker`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KeyLease {
    pub lease_id: u64,
    pub app_id: AppId,
    pub right_mask: u64,
    pub expires_unix: u64,
    pub generation: u64,
}

/// Error returned by `KeyholderBroker` operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BrokerError {
    /// Requested right mask was zero.
    EmptyRights,
    /// Requested TTL or expiry was zero or not in the future.
    InvalidExpiry,
    /// Arithmetic overflow computing expiry timestamp.
    ExpiryOverflow,
    /// Lease does not exist or has been revoked (including via generation bump).
    Revoked,
    /// Lease has passed `expires_unix`.
    Expired,
    /// Lease lacks one or more bits in `required_mask`.
    InsufficientRights,
    /// Attenuation attempted to escalate rights beyond parent lease.
    RightsEscalation,
    /// Attenuation attempted to extend expiry beyond parent lease.
    ExpiryExtension,
}

/// Time-bounded capability broker with monotonic attenuation and instant per-app revocation.
#[derive(Clone, Debug)]
pub struct KeyholderBroker {
    next_lease_id: u64,
    app_generations: BTreeMap<AppId, u64>,
    leases: BTreeMap<u64, KeyLease>,
}

impl Default for KeyholderBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyholderBroker {
    pub fn new() -> Self {
        Self {
            next_lease_id: 1,
            app_generations: BTreeMap::new(),
            leases: BTreeMap::new(),
        }
    }

    /// Returns the current revocation generation for `app_id` (starts at 1).
    pub fn app_generation(&self, app_id: AppId) -> u64 {
        self.app_generations.get(&app_id).copied().unwrap_or(1)
    }

    /// Issues a fresh capability lease for `app_id` valid for `ttl_secs` from `now_unix`.
    pub fn issue_lease(
        &mut self,
        app_id: AppId,
        right_mask: u64,
        ttl_secs: u64,
        now_unix: u64,
    ) -> Result<KeyLease, BrokerError> {
        if right_mask == 0 {
            return Err(BrokerError::EmptyRights);
        }
        if ttl_secs == 0 {
            return Err(BrokerError::InvalidExpiry);
        }
        let expires_unix = now_unix
            .checked_add(ttl_secs)
            .ok_or(BrokerError::ExpiryOverflow)?;
        let generation = *self.app_generations.entry(app_id).or_insert(1);
        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);

        let lease = KeyLease {
            lease_id,
            app_id,
            right_mask,
            expires_unix,
            generation,
        };
        self.leases.insert(lease_id, lease);
        Ok(lease)
    }

    /// Derives a monotonically attenuated child lease from `parent_lease_id`.
    ///
    /// Invariants enforced:
    /// - Parent must be active, unrevoked, and unexpired at `now_unix`.
    /// - `new_right_mask` must be non-zero and a subset of `parent.right_mask`.
    /// - `new_expires_unix` must be strictly greater than `now_unix` and `<= parent.expires_unix`.
    pub fn attenuate(
        &mut self,
        parent_lease_id: u64,
        new_right_mask: u64,
        new_expires_unix: u64,
        now_unix: u64,
    ) -> Result<KeyLease, BrokerError> {
        let parent = *self.leases.get(&parent_lease_id).ok_or(BrokerError::Revoked)?;
        if parent.generation != self.app_generation(parent.app_id) {
            return Err(BrokerError::Revoked);
        }
        if now_unix >= parent.expires_unix {
            return Err(BrokerError::Expired);
        }
        if new_right_mask == 0 {
            return Err(BrokerError::EmptyRights);
        }
        if (new_right_mask & !parent.right_mask) != 0 {
            return Err(BrokerError::RightsEscalation);
        }
        if new_expires_unix <= now_unix {
            return Err(BrokerError::InvalidExpiry);
        }
        if new_expires_unix > parent.expires_unix {
            return Err(BrokerError::ExpiryExtension);
        }

        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        let child = KeyLease {
            lease_id,
            app_id: parent.app_id,
            right_mask: new_right_mask,
            expires_unix: new_expires_unix,
            generation: parent.generation,
        };
        self.leases.insert(lease_id, child);
        Ok(child)
    }

    /// Verifies that `lease` is authentic, unrevoked, unexpired at `now_unix`, and covers `required_mask`.
    pub fn verify_lease(
        &self,
        lease: &KeyLease,
        required_mask: u64,
        now_unix: u64,
    ) -> Result<(), BrokerError> {
        if lease.generation != self.app_generation(lease.app_id) {
            return Err(BrokerError::Revoked);
        }
        let stored = self.leases.get(&lease.lease_id).ok_or(BrokerError::Revoked)?;
        if stored != lease {
            return Err(BrokerError::Revoked);
        }
        if now_unix >= stored.expires_unix {
            return Err(BrokerError::Expired);
        }
        if (stored.right_mask & required_mask) != required_mask {
            return Err(BrokerError::InsufficientRights);
        }
        Ok(())
    }

    /// Revokes a single lease by `lease_id`. Returns `true` if it existed.
    pub fn revoke_lease(&mut self, lease_id: u64) -> bool {
        self.leases.remove(&lease_id).is_some()
    }

    /// Instantly revokes all leases for `app_id` by bumping its generation and pruning its leases.
    /// Returns the new generation for `app_id`.
    pub fn revoke_app(&mut self, app_id: AppId) -> u64 {
        let gen_entry = self.app_generations.entry(app_id).or_insert(1);
        *gen_entry = gen_entry.saturating_add(1);
        let new_gen = *gen_entry;
        self.leases.retain(|_, lease| lease.app_id != app_id);
        new_gen
    }

    /// Prunes all leases expired at or before `now_unix`. Returns number pruned.
    pub fn prune_expired(&mut self, now_unix: u64) -> usize {
        let before = self.leases.len();
        self.leases.retain(|_, lease| now_unix < lease.expires_unix);
        before - self.leases.len()
    }

    /// Number of currently tracked leases in the broker table.
    pub fn active_lease_count(&self) -> usize {
        self.leases.len()
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    const APP_BROWSER: AppId = AppId::new(101);
    const APP_SYNC: AppId = AppId::new(202);
    const APP_UNKNOWN: AppId = AppId::new(999);

    const LAN_NAS: Ipv4Addr = Ipv4Addr::new(192, 168, 1, 50);
    const LAN_TEN: Ipv4Addr = Ipv4Addr::new(10, 0, 42, 7);
    const LAN_172: Ipv4Addr = Ipv4Addr::new(172, 20, 5, 9);
    const LINK_LOCAL: Ipv4Addr = Ipv4Addr::new(169, 254, 10, 2);
    const LOOPBACK: Ipv4Addr = Ipv4Addr::new(127, 0, 0, 1);
    const PUBLIC_DNS: Ipv4Addr = Ipv4Addr::new(1, 1, 1, 1);
    const PUBLIC_WEB: Ipv4Addr = Ipv4Addr::new(93, 184, 216, 34);
    const WG_PEER_IP: Ipv4Addr = Ipv4Addr::new(198, 51, 100, 10);
    const WG_PEER_PORT: u16 = 51820;

    fn wg_peer() -> SocketEndpoint {
        SocketEndpoint::new(WG_PEER_IP, WG_PEER_PORT)
    }

    #[test]
    fn test_01_unknown_app_defaults_to_blocked() {
        let mut fw = CollarFirewall::new(16);
        assert_eq!(fw.net_access(APP_UNKNOWN), NetAccess::Blocked);

        let pkt = PacketMeta::new(APP_UNKNOWN, PUBLIC_WEB, 443, Protocol::Tcp);
        let verdict = fw.evaluate(&pkt, true, 1_700_000_000);
        assert_eq!(verdict, FirewallVerdict::DenySwitchBlocked);
        assert!(!verdict.is_allowed());
    }

    #[test]
    fn test_02_full_switch_strict_default_deny_without_rules() {
        let mut fw = CollarFirewall::new(16);
        fw.set_net_access(APP_BROWSER, NetAccess::Full);

        let pkt = PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Tcp);
        assert_eq!(
            fw.evaluate(&pkt, false, 1_700_000_001),
            FirewallVerdict::DenyDefault
        );
    }

    #[test]
    fn test_03_blocked_switch_overrides_allow_rules() {
        let mut fw = CollarFirewall::new(16);
        fw.set_net_access(APP_BROWSER, NetAccess::Blocked);
        fw.graft_rule(
            APP_BROWSER,
            FirewallRule::new(1, CidrV4::any(), PortRange::any(), None, RuleAction::Allow),
        );

        let pkt = PacketMeta::new(APP_BROWSER, LAN_NAS, 80, Protocol::Tcp);
        assert_eq!(
            fw.evaluate(&pkt, true, 1_700_000_002),
            FirewallVerdict::DenySwitchBlocked
        );
    }

    #[test]
    fn test_04_lan_only_switch_allows_lan_and_denies_public() {
        let mut fw = CollarFirewall::new(16);
        fw.set_net_access(APP_SYNC, NetAccess::LanOnly);
        fw.graft_rule(
            APP_SYNC,
            FirewallRule::new(10, CidrV4::any(), PortRange::any(), None, RuleAction::Allow),
        );

        for ip in [LAN_NAS, LAN_TEN, LAN_172, LINK_LOCAL, LOOPBACK] {
            let pkt = PacketMeta::new(APP_SYNC, ip, 445, Protocol::Tcp);
            assert_eq!(
                fw.evaluate(&pkt, false, 1_700_000_003),
                FirewallVerdict::Allow { matched_rule: 10 }
            );
        }

        // Public IPs (including 172.32.x.x outside 172.16/12) must be denied.
        for ip in [PUBLIC_DNS, PUBLIC_WEB, Ipv4Addr::new(172, 32, 0, 1)] {
            let pkt = PacketMeta::new(APP_SYNC, ip, 443, Protocol::Tcp);
            assert_eq!(
                fw.evaluate(&pkt, true, 1_700_000_004),
                FirewallVerdict::DenyLanOnly
            );
        }
    }

    #[test]
    fn test_05_wireguard_only_switch_requires_established_tunnel() {
        let mut fw = CollarFirewall::new(16);
        fw.set_net_access(APP_BROWSER, NetAccess::WireGuardOnly);
        fw.graft_rule(
            APP_BROWSER,
            FirewallRule::new(
                7,
                CidrV4::any(),
                PortRange::single(443),
                Some(Protocol::Quic),
                RuleAction::Allow,
            ),
        );

        let pkt = PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Quic);
        assert_eq!(
            fw.evaluate(&pkt, false, 1_700_000_005),
            FirewallVerdict::DenyWireGuardRequired
        );
        assert_eq!(
            fw.evaluate(&pkt, true, 1_700_000_006),
            FirewallVerdict::Allow { matched_rule: 7 }
        );
    }

    #[test]
    fn test_06_ordered_rules_first_match_wins_and_deny_precedes_allow() {
        let mut fw = CollarFirewall::new(16);
        fw.set_net_access(APP_BROWSER, NetAccess::Full);

        // Rule 1 denies 93.184.216.0/24 port 443 TCP; Rule 2 allows all TCP 443.
        let blocked_cidr = CidrV4::new(Ipv4Addr::new(93, 184, 216, 0), 24).unwrap();
        fw.graft_rule(
            APP_BROWSER,
            FirewallRule::new(
                1,
                blocked_cidr,
                PortRange::single(443),
                Some(Protocol::Tcp),
                RuleAction::Deny,
            ),
        );
        fw.graft_rule(
            APP_BROWSER,
            FirewallRule::new(
                2,
                CidrV4::any(),
                PortRange::single(443),
                Some(Protocol::Tcp),
                RuleAction::Allow,
            ),
        );

        let denied_pkt = PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Tcp);
        assert_eq!(
            fw.evaluate(&denied_pkt, false, 1_700_000_010),
            FirewallVerdict::DenyRule { matched_rule: 1 }
        );

        let allowed_pkt = PacketMeta::new(APP_BROWSER, PUBLIC_DNS, 443, Protocol::Tcp);
        assert_eq!(
            fw.evaluate(&allowed_pkt, false, 1_700_000_011),
            FirewallVerdict::Allow { matched_rule: 2 }
        );
    }

    #[test]
    fn test_07_cidr_prefix_boundaries_and_port_ranges() {
        assert!(CidrV4::new(PUBLIC_DNS, 33).is_none());
        assert!(PortRange::new(8000, 7999).is_none());

        let cidr_24 = CidrV4::new(Ipv4Addr::new(10, 20, 30, 0), 24).unwrap();
        assert!(cidr_24.contains(Ipv4Addr::new(10, 20, 30, 0)));
        assert!(cidr_24.contains(Ipv4Addr::new(10, 20, 30, 255)));
        assert!(!cidr_24.contains(Ipv4Addr::new(10, 20, 31, 0)));

        let cidr_0 = CidrV4::any();
        assert!(cidr_0.contains(PUBLIC_WEB));
        assert!(cidr_0.contains(Ipv4Addr::UNSPECIFIED));

        let cidr_32 = CidrV4::host(PUBLIC_DNS);
        assert!(cidr_32.contains(PUBLIC_DNS));
        assert!(!cidr_32.contains(Ipv4Addr::new(1, 1, 1, 2)));

        let range = PortRange::new(8000, 8080).unwrap();
        assert!(range.contains(8000));
        assert!(range.contains(8042));
        assert!(range.contains(8080));
        assert!(!range.contains(7999));
        assert!(!range.contains(8081));
    }

    #[test]
    fn test_08_protocol_matching_tcp_udp_icmp_quic() {
        let mut fw = CollarFirewall::new(16);
        fw.set_net_access(APP_BROWSER, NetAccess::Full);
        fw.graft_rule(
            APP_BROWSER,
            FirewallRule::new(
                100,
                CidrV4::any(),
                PortRange::any(),
                Some(Protocol::Icmp),
                RuleAction::Allow,
            ),
        );
        fw.graft_rule(
            APP_BROWSER,
            FirewallRule::new(
                101,
                CidrV4::any(),
                PortRange::single(443),
                Some(Protocol::Quic),
                RuleAction::Allow,
            ),
        );

        assert_eq!(
            fw.evaluate(
                &PacketMeta::new(APP_BROWSER, PUBLIC_DNS, 0, Protocol::Icmp),
                false,
                10
            ),
            FirewallVerdict::Allow { matched_rule: 100 }
        );
        assert_eq!(
            fw.evaluate(
                &PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Quic),
                false,
                11
            ),
            FirewallVerdict::Allow { matched_rule: 101 }
        );
        assert_eq!(
            fw.evaluate(
                &PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Udp),
                false,
                12
            ),
            FirewallVerdict::DenyDefault
        );
    }

    #[test]
    fn test_09_prune_and_hotswap_rules_and_bounded_audit_log() {
        let mut fw = CollarFirewall::new(3);
        fw.set_net_access(APP_BROWSER, NetAccess::Full);
        fw.graft_rule(
            APP_BROWSER,
            FirewallRule::new(1, CidrV4::any(), PortRange::single(80), Some(Protocol::Tcp), RuleAction::Allow),
        );
        assert!(fw.prune_rule(APP_BROWSER, 1));
        assert!(!fw.prune_rule(APP_BROWSER, 1));
        assert_eq!(fw.rules_for(APP_BROWSER).len(), 0);

        // Hotswap rule list atomically.
        fw.hotswap_rules(
            APP_BROWSER,
            vec![FirewallRule::new(
                9,
                CidrV4::host(PUBLIC_DNS),
                PortRange::single(53),
                Some(Protocol::Udp),
                RuleAction::Allow,
            )],
        );

        // Generate 5 decisions into a ring of capacity 3.
        for t in 1..=5 {
            let _ = fw.evaluate(
                &PacketMeta::new(APP_BROWSER, PUBLIC_DNS, 53, Protocol::Udp),
                false,
                t,
            );
        }
        assert_eq!(fw.audit_capacity(), 3);
        assert_eq!(fw.audit_log().len(), 3);
        assert_eq!(fw.audit_log().front().unwrap().timestamp_unix, 3);
        assert_eq!(fw.audit_log().back().unwrap().timestamp_unix, 5);

        // Prune app reverts to Blocked; Reboot clears audit log.
        fw.prune_app(APP_BROWSER);
        assert_eq!(fw.net_access(APP_BROWSER), NetAccess::Blocked);
        fw.on_reboot();
        assert!(fw.audit_log().is_empty());
    }

    #[test]
    fn test_10_wireguard_kill_switch_zero_plaintext_leakage_when_down() {
        let router = WireGuardRouter::new(wg_peer(), true);
        assert_eq!(router.state(), TunnelState::Down);
        assert!(router.kill_switch());

        // Only exact UDP packet to handshake peer endpoint is allowed.
        let handshake_pkt = PacketMeta::new(APP_SYNC, WG_PEER_IP, WG_PEER_PORT, Protocol::Udp);
        assert_eq!(
            router.route_packet(&handshake_pkt),
            RouteDecision::AllowHandshakeEndpoint
        );

        // Same peer IP/port over TCP -> MUST be dropped!
        let peer_tcp = PacketMeta::new(APP_SYNC, WG_PEER_IP, WG_PEER_PORT, Protocol::Tcp);
        assert_eq!(router.route_packet(&peer_tcp), RouteDecision::DropKillSwitch);

        // Same peer IP, different UDP port -> MUST be dropped!
        let peer_wrong_port = PacketMeta::new(APP_SYNC, WG_PEER_IP, 51821, Protocol::Udp);
        assert_eq!(
            router.route_packet(&peer_wrong_port),
            RouteDecision::DropKillSwitch
        );

        // Arbitrary public, DNS, QUIC, ICMP, and LAN packets -> ALL dropped!
        for pkt in [
            PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Tcp),
            PacketMeta::new(APP_BROWSER, PUBLIC_DNS, 53, Protocol::Udp),
            PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Quic),
            PacketMeta::new(APP_BROWSER, PUBLIC_DNS, 0, Protocol::Icmp),
            PacketMeta::new(APP_BROWSER, LAN_NAS, 80, Protocol::Tcp),
        ] {
            assert_eq!(router.route_packet(&pkt), RouteDecision::DropKillSwitch);
        }
    }

    #[test]
    fn test_11_wireguard_kill_switch_zero_plaintext_leakage_while_handshaking() {
        let mut router = WireGuardRouter::new(wg_peer(), true);
        router.begin_handshake();
        assert_eq!(router.state(), TunnelState::Handshaking);

        let handshake_pkt = PacketMeta::new(APP_SYNC, WG_PEER_IP, WG_PEER_PORT, Protocol::Udp);
        assert_eq!(
            router.route_packet(&handshake_pkt),
            RouteDecision::AllowHandshakeEndpoint
        );

        let app_pkt = PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Tcp);
        assert_eq!(router.route_packet(&app_pkt), RouteDecision::DropKillSwitch);
    }

    #[test]
    fn test_12_wireguard_tunnel_recovery_and_byte_accounting() {
        let mut router = WireGuardRouter::new(wg_peer(), true);
        let app_pkt = PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Tcp);

        // Down -> dropped.
        assert_eq!(router.route_packet(&app_pkt), RouteDecision::DropKillSwitch);
        assert!(!router.record_tx(100));

        // Handshaking -> still dropped.
        router.begin_handshake();
        assert_eq!(router.route_packet(&app_pkt), RouteDecision::DropKillSwitch);

        // Established -> routed via WireGuard and bytes accounted.
        router.mark_established(1_700_000_100);
        assert!(router.is_established());
        assert_eq!(
            router.route_packet(&app_pkt),
            RouteDecision::RouteViaWireGuard
        );
        assert!(router.record_tx(1420));
        assert!(router.record_rx(4096));
        assert_eq!(
            router.state(),
            TunnelState::Established {
                peer_endpoint: wg_peer(),
                handshake_unix: 1_700_000_100,
                rx_bytes: 4096,
                tx_bytes: 1420,
            }
        );

        // Link drops -> immediately fail-closed again!
        router.mark_down();
        assert!(!router.is_established());
        assert_eq!(router.route_packet(&app_pkt), RouteDecision::DropKillSwitch);

        // Recovery via new handshake -> traffic resumes.
        router.begin_handshake();
        router.mark_established(1_700_000_200);
        assert_eq!(
            router.route_packet(&app_pkt),
            RouteDecision::RouteViaWireGuard
        );
    }

    #[test]
    fn test_13_wireguard_hotswap_peer_forces_fail_closed_rehandshake() {
        let mut router = WireGuardRouter::new(wg_peer(), true);
        router.mark_established(1_700_000_100);

        let new_peer = SocketEndpoint::new(Ipv4Addr::new(203, 0, 113, 55), 51820);
        router.hotswap_peer(new_peer);
        assert_eq!(router.state(), TunnelState::Down);
        assert_eq!(router.peer_endpoint(), new_peer);

        // Old peer is now dropped; new peer UDP is allowed for handshake.
        let old_hs = PacketMeta::new(APP_SYNC, WG_PEER_IP, WG_PEER_PORT, Protocol::Udp);
        let new_hs = PacketMeta::new(APP_SYNC, new_peer.addr, new_peer.port, Protocol::Udp);
        assert_eq!(router.route_packet(&old_hs), RouteDecision::DropKillSwitch);
        assert_eq!(
            router.route_packet(&new_hs),
            RouteDecision::AllowHandshakeEndpoint
        );
    }

    #[test]
    fn test_14_combined_firewall_and_wireguard_routing() {
        let mut fw = CollarFirewall::new(16);
        fw.set_net_access(APP_BROWSER, NetAccess::Full);
        fw.graft_rule(
            APP_BROWSER,
            FirewallRule::new(
                42,
                CidrV4::any(),
                PortRange::single(443),
                Some(Protocol::Tcp),
                RuleAction::Allow,
            ),
        );

        let mut router = WireGuardRouter::new(wg_peer(), true);
        let web_pkt = PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 443, Protocol::Tcp);
        let ssh_pkt = PacketMeta::new(APP_BROWSER, PUBLIC_WEB, 22, Protocol::Tcp);
        let hs_pkt = PacketMeta::new(APP_UNKNOWN, WG_PEER_IP, WG_PEER_PORT, Protocol::Udp);

        // Tunnel down with kill-switch: handshake passes, web_pkt dropped by kill-switch.
        assert_eq!(
            router.route_with_firewall(&mut fw, &hs_pkt, 100),
            RouteDecision::AllowHandshakeEndpoint
        );
        assert_eq!(
            router.route_with_firewall(&mut fw, &web_pkt, 101),
            RouteDecision::DropKillSwitch
        );

        // Tunnel established: web_pkt allowed via WireGuard, ssh_pkt dropped by firewall default-deny.
        router.mark_established(102);
        assert_eq!(
            router.route_with_firewall(&mut fw, &web_pkt, 103),
            RouteDecision::RouteViaWireGuard
        );
        assert_eq!(
            router.route_with_firewall(&mut fw, &ssh_pkt, 104),
            RouteDecision::DropFirewall(FirewallVerdict::DenyDefault)
        );

        // Kill-switch disabled + tunnel down -> Full app routes direct, WireGuardOnly still denied.
        router.set_kill_switch(false);
        router.mark_down();
        assert_eq!(
            router.route_with_firewall(&mut fw, &web_pkt, 105),
            RouteDecision::RouteDirect
        );

        fw.set_net_access(APP_BROWSER, NetAccess::WireGuardOnly);
        assert_eq!(
            router.route_with_firewall(&mut fw, &web_pkt, 106),
            RouteDecision::DropFirewall(FirewallVerdict::DenyWireGuardRequired)
        );
    }

    #[test]
    fn test_15_keyholder_issue_verify_and_expiry() {
        let mut broker = KeyholderBroker::new();
        let lease = broker
            .issue_lease(APP_BROWSER, rights::NET_FULL | rights::GRAFT_RULES, 60, 1_000)
            .unwrap();

        assert_eq!(lease.app_id, APP_BROWSER);
        assert_eq!(lease.expires_unix, 1_060);
        assert_eq!(lease.generation, 1);

        // Valid before expiry.
        assert_eq!(broker.verify_lease(&lease, rights::NET_FULL, 1_059), Ok(()));
        // Missing right fails.
        assert_eq!(
            broker.verify_lease(&lease, rights::HOTSWAP_TUNNEL, 1_059),
            Err(BrokerError::InsufficientRights)
        );
        // Expired at exact boundary `now_unix == expires_unix`.
        assert_eq!(
            broker.verify_lease(&lease, rights::NET_FULL, 1_060),
            Err(BrokerError::Expired)
        );

        assert_eq!(broker.prune_expired(1_060), 1);
        assert_eq!(broker.active_lease_count(), 0);
    }

    #[test]
    fn test_16_keyholder_monotonic_attenuation() {
        let mut broker = KeyholderBroker::new();
        let parent = broker
            .issue_lease(
                APP_BROWSER,
                rights::NET_FULL | rights::NET_LAN | rights::GRAFT_RULES,
                120,
                2_000,
            )
            .unwrap();

        // Valid attenuation: strict subset of rights and earlier expiry.
        let child = broker
            .attenuate(parent.lease_id, rights::NET_LAN, 2_060, 2_010)
            .unwrap();
        assert_eq!(child.app_id, APP_BROWSER);
        assert_eq!(child.generation, parent.generation);
        assert_eq!(broker.verify_lease(&child, rights::NET_LAN, 2_050), Ok(()));
        assert_eq!(
            broker.verify_lease(&child, rights::NET_FULL, 2_050),
            Err(BrokerError::InsufficientRights)
        );

        // Reject rights escalation.
        assert_eq!(
            broker.attenuate(
                parent.lease_id,
                rights::NET_LAN | rights::REBOOT_POLICY,
                2_060,
                2_010
            ),
            Err(BrokerError::RightsEscalation)
        );

        // Reject expiry extension beyond parent.
        assert_eq!(
            broker.attenuate(parent.lease_id, rights::NET_LAN, 2_121, 2_010),
            Err(BrokerError::ExpiryExtension)
        );

        // Reject empty rights or non-future expiry.
        assert_eq!(
            broker.attenuate(parent.lease_id, 0, 2_060, 2_010),
            Err(BrokerError::EmptyRights)
        );
        assert_eq!(
            broker.attenuate(parent.lease_id, rights::NET_LAN, 2_010, 2_010),
            Err(BrokerError::InvalidExpiry)
        );
    }

    #[test]
    fn test_17_keyholder_instant_revoke_app_bumps_generation() {
        let mut broker = KeyholderBroker::new();
        let l1 = broker
            .issue_lease(APP_BROWSER, rights::NET_FULL, 300, 5_000)
            .unwrap();
        let l2 = broker
            .attenuate(l1.lease_id, rights::NET_FULL, 5_100, 5_010)
            .unwrap();
        let other = broker
            .issue_lease(APP_SYNC, rights::NET_LAN, 300, 5_000)
            .unwrap();

        let new_gen = broker.revoke_app(APP_BROWSER);
        assert_eq!(new_gen, 2);
        assert_eq!(broker.app_generation(APP_BROWSER), 2);

        // Both parent and attenuated child are instantly revoked.
        assert_eq!(
            broker.verify_lease(&l1, rights::NET_FULL, 5_020),
            Err(BrokerError::Revoked)
        );
        assert_eq!(
            broker.verify_lease(&l2, rights::NET_FULL, 5_020),
            Err(BrokerError::Revoked)
        );
        // Unrelated app lease remains valid.
        assert_eq!(broker.verify_lease(&other, rights::NET_LAN, 5_020), Ok(()));

        // Re-issued lease carries the new generation.
        let l3 = broker
            .issue_lease(APP_BROWSER, rights::NET_WIREGUARD, 60, 5_025)
            .unwrap();
        assert_eq!(l3.generation, 2);
        assert_eq!(
            broker.verify_lease(&l3, rights::NET_WIREGUARD, 5_030),
            Ok(())
        );
    }

    #[test]
    fn test_18_keyholder_single_lease_revocation_and_tamper_rejection() {
        let mut broker = KeyholderBroker::new();
        let lease = broker
            .issue_lease(APP_SYNC, rights::NET_LAN, 100, 9_000)
            .unwrap();

        // Forged/tampered right_mask must be rejected even with matching lease_id.
        let mut forged = lease;
        forged.right_mask |= rights::ALL_NET;
        assert_eq!(
            broker.verify_lease(&forged, rights::NET_LAN, 9_010),
            Err(BrokerError::Revoked)
        );

        assert!(broker.revoke_lease(lease.lease_id));
        assert!(!broker.revoke_lease(lease.lease_id));
        assert_eq!(
            broker.verify_lease(&lease, rights::NET_LAN, 9_010),
            Err(BrokerError::Revoked)
        );
    }

    #[test]
    fn test_19_canonical_sexos_terminology_audit() {
        let terms: [&str; 4] = [
            LifecycleVerb::Graft.as_str(),
            LifecycleVerb::Prune.as_str(),
            LifecycleVerb::Hotswap.as_str(),
            LifecycleVerb::Reboot.as_str(),
        ];
        assert_eq!(terms, ["graft", "prune", "hotswap", "Reboot"]);

        // Ensure canonical verbs never use forbidden legacy terms.
        for verb in LifecycleVerb::ALL {
            let s = verb.as_str();
            assert_ne!(s, "install");
            assert_ne!(s, "uninstall");
            assert_ne!(s, "upgrade");
            assert_ne!(s, "restart");
        }
    }
}
