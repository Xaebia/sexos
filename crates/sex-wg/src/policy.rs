// SPDX-License-Identifier: GPL-3.0-only
//! WireGuard M1/M3 security policy primitives (`no_std`):
//! - IPv4/IPv6 CIDR matching and inner packet header address extraction.
//! - Endpoint representation and roaming validation policy.
//! - Configurable rekey thresholds bounded by WireGuard protocol limits.
//! - Per-app AllowedIPs CIDR enforcement and longest-prefix cryptokey routing.

use alloc::{
    string::{String, ToString},
    vec::Vec,
};

use crate::{
    REJECT_AFTER_MESSAGES, REJECT_AFTER_TIME, REKEY_AFTER_MESSAGES, REKEY_AFTER_TIME,
};

/// `no_std` IPv4 or IPv6 address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IpAddr {
    V4([u8; 4]),
    V6([u8; 16]),
}

impl IpAddr {
    pub fn parse(s: &str) -> Result<Self, PolicyError> {
        if s.contains(':') {
            parse_ipv6(s).map(Self::V6)
        } else {
            parse_ipv4(s).map(Self::V4)
        }
    }
}

/// UDP transport endpoint for a WireGuard peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Endpoint {
    pub ip: IpAddr,
    pub port: u16,
}

impl Endpoint {
    pub const fn v4(ip: [u8; 4], port: u16) -> Self {
        Self {
            ip: IpAddr::V4(ip),
            port,
        }
    }

    pub const fn v6(ip: [u8; 16], port: u16) -> Self {
        Self {
            ip: IpAddr::V6(ip),
            port,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyError {
    InvalidIp,
    InvalidPrefix,
    MalformedPacket,
    InvalidAppId,
    AllowedIpDenied,
    PeerNotAuthorized,
}

/// Canonicalized IPv4 or IPv6 CIDR prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cidr {
    V4 { network: [u8; 4], prefix: u8 },
    V6 { network: [u8; 16], prefix: u8 },
}

impl Cidr {
    pub fn v4(addr: [u8; 4], prefix: u8) -> Result<Self, PolicyError> {
        if prefix > 32 {
            return Err(PolicyError::InvalidPrefix);
        }
        let mask = if prefix == 0 {
            0u32
        } else {
            u32::MAX << (32 - prefix)
        };
        let net = (u32::from_be_bytes(addr) & mask).to_be_bytes();
        Ok(Self::V4 {
            network: net,
            prefix,
        })
    }

    pub fn v6(addr: [u8; 16], prefix: u8) -> Result<Self, PolicyError> {
        if prefix > 128 {
            return Err(PolicyError::InvalidPrefix);
        }
        let mask = if prefix == 0 {
            0u128
        } else {
            u128::MAX << (128 - prefix)
        };
        let net = (u128::from_be_bytes(addr) & mask).to_be_bytes();
        Ok(Self::V6 {
            network: net,
            prefix,
        })
    }

    pub fn parse(s: &str) -> Result<Self, PolicyError> {
        let (ip_str, prefix_str) = s.split_once('/').ok_or(PolicyError::InvalidPrefix)?;
        if prefix_str.is_empty() || !prefix_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(PolicyError::InvalidPrefix);
        }
        let prefix: u8 = prefix_str.parse().map_err(|_| PolicyError::InvalidPrefix)?;
        match IpAddr::parse(ip_str)? {
            IpAddr::V4(addr) => Self::v4(addr, prefix),
            IpAddr::V6(addr) => Self::v6(addr, prefix),
        }
    }

    pub const fn prefix_len(&self) -> u8 {
        match *self {
            Self::V4 { prefix, .. } | Self::V6 { prefix, .. } => prefix,
        }
    }

    pub fn contains(&self, ip: IpAddr) -> bool {
        match (*self, ip) {
            (Self::V4 { network, prefix }, IpAddr::V4(addr)) => {
                let mask = if prefix == 0 {
                    0u32
                } else {
                    u32::MAX << (32 - prefix)
                };
                (u32::from_be_bytes(addr) & mask) == u32::from_be_bytes(network)
            }
            (Self::V6 { network, prefix }, IpAddr::V6(addr)) => {
                let mask = if prefix == 0 {
                    0u128
                } else {
                    u128::MAX << (128 - prefix)
                };
                (u128::from_be_bytes(addr) & mask) == u128::from_be_bytes(network)
            }
            _ => false,
        }
    }
}

/// Set of AllowedIPs CIDRs for cryptokey routing and source/destination filtering.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AllowedIps {
    cidrs: Vec<Cidr>,
}

impl AllowedIps {
    pub fn new() -> Self {
        Self { cidrs: Vec::new() }
    }

    pub fn from_cidrs(cidrs: Vec<Cidr>) -> Self {
        Self { cidrs }
    }

    pub fn add(&mut self, cidr: Cidr) {
        if !self.cidrs.contains(&cidr) {
            self.cidrs.push(cidr);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.cidrs.is_empty()
    }

    pub fn cidrs(&self) -> &[Cidr] {
        &self.cidrs
    }

    pub fn allows(&self, ip: IpAddr) -> bool {
        self.cidrs.iter().any(|c| c.contains(ip))
    }

    pub fn best_prefix_match(&self, ip: IpAddr) -> Option<u8> {
        self.cidrs
            .iter()
            .filter(|c| c.contains(ip))
            .map(Cidr::prefix_len)
            .max()
    }
}

/// Policy controlling whether a peer's outer UDP [`Endpoint`] may roam.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoamingPolicy {
    /// Standard WireGuard behavior: update endpoint only after full authentication.
    AllowAuthenticated,
    /// Pin peer to its configured (or first authenticated) endpoint; reject packets from others.
    Locked,
    /// Allow authenticated roaming only within the specified outer IP CIDRs.
    AllowWithinCidrs(AllowedIps),
}

impl Default for RoamingPolicy {
    fn default() -> Self {
        Self::AllowAuthenticated
    }
}

/// Configurable session key rotation thresholds, always clamped to WireGuard spec limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RekeyPolicy {
    pub rekey_after_time: u64,
    pub reject_after_time: u64,
    pub rekey_after_messages: u64,
    pub reject_after_messages: u64,
}

impl Default for RekeyPolicy {
    fn default() -> Self {
        Self {
            rekey_after_time: REKEY_AFTER_TIME,
            reject_after_time: REJECT_AFTER_TIME,
            rekey_after_messages: REKEY_AFTER_MESSAGES,
            reject_after_messages: REJECT_AFTER_MESSAGES,
        }
    }
}

impl RekeyPolicy {
    /// Creates a policy clamped so thresholds never exceed WireGuard protocol ceilings
    /// and `rekey <= reject`.
    pub fn new(
        rekey_after_time: u64,
        reject_after_time: u64,
        rekey_after_messages: u64,
        reject_after_messages: u64,
    ) -> Self {
        let reject_time = reject_after_time.clamp(1, REJECT_AFTER_TIME);
        let rekey_time = rekey_after_time.clamp(1, reject_time);
        let reject_msgs = reject_after_messages.clamp(1, REJECT_AFTER_MESSAGES);
        let rekey_msgs = rekey_after_messages.clamp(1, reject_msgs);
        Self {
            rekey_after_time: rekey_time,
            reject_after_time: reject_time,
            rekey_after_messages: rekey_msgs,
            reject_after_messages: reject_msgs,
        }
    }
}

/// Extracts `(source_ip, destination_ip)` from an inner IPv4 or IPv6 packet.
pub fn extract_ip_addrs(packet: &[u8]) -> Result<(IpAddr, IpAddr), PolicyError> {
    if packet.is_empty() {
        return Err(PolicyError::MalformedPacket);
    }
    match packet[0] >> 4 {
        4 => {
            if packet.len() < 20 {
                return Err(PolicyError::MalformedPacket);
            }
            let ihl = ((packet[0] & 0x0f) as usize) * 4;
            let total_len = u16::from_be_bytes([packet[2], packet[3]]) as usize;
            if ihl < 20 || total_len < ihl || total_len > packet.len() {
                return Err(PolicyError::MalformedPacket);
            }
            let src: [u8; 4] = packet[12..16].try_into().unwrap();
            let dst: [u8; 4] = packet[16..20].try_into().unwrap();
            Ok((IpAddr::V4(src), IpAddr::V4(dst)))
        }
        6 => {
            if packet.len() < 40 {
                return Err(PolicyError::MalformedPacket);
            }
            let payload_len = u16::from_be_bytes([packet[4], packet[5]]) as usize;
            if 40 + payload_len > packet.len() {
                return Err(PolicyError::MalformedPacket);
            }
            let src: [u8; 16] = packet[8..24].try_into().unwrap();
            let dst: [u8; 16] = packet[24..40].try_into().unwrap();
            Ok((IpAddr::V6(src), IpAddr::V6(dst)))
        }
        _ => Err(PolicyError::MalformedPacket),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AppPeerRule {
    app_id: String,
    peer: [u8; 32],
    allowed_ips: AllowedIps,
}

/// Per-app WireGuard AllowedIPs CIDR policy table with longest-prefix cryptokey routing.
#[derive(Clone, Debug, Default)]
pub struct AppPolicyTable {
    rules: Vec<AppPeerRule>,
}

impl AppPolicyTable {
    pub fn new() -> Self {
        Self { rules: Vec::new() }
    }

    /// Authorize `app_id` to communicate with `peer` for the given `allowed_ips`.
    /// Replaces any existing rule for the same `(app_id, peer)` pair.
    pub fn grant_peer(
        &mut self,
        app_id: &str,
        peer: [u8; 32],
        allowed_ips: AllowedIps,
    ) -> Result<(), PolicyError> {
        if !is_valid_app_id(app_id) {
            return Err(PolicyError::InvalidAppId);
        }
        if let Some(existing) = self
            .rules
            .iter_mut()
            .find(|r| r.app_id == app_id && r.peer == peer)
        {
            existing.allowed_ips = allowed_ips;
        } else {
            self.rules.push(AppPeerRule {
                app_id: app_id.to_string(),
                peer,
                allowed_ips,
            });
        }
        Ok(())
    }

    /// Remove all WireGuard peer authorizations for `app_id`.
    pub fn revoke_app(&mut self, app_id: &str) -> usize {
        let before = self.rules.len();
        self.rules.retain(|r| r.app_id != app_id);
        before - self.rules.len()
    }

    /// Remove a single `(app_id, peer)` authorization.
    pub fn revoke_peer(&mut self, app_id: &str, peer: &[u8; 32]) -> bool {
        let before = self.rules.len();
        self.rules
            .retain(|r| !(r.app_id == app_id && &r.peer == peer));
        self.rules.len() < before
    }

    /// Select the peer for an outbound destination IP using longest-prefix match
    /// scoped strictly to `app_id`.
    pub fn route_outbound(&self, app_id: &str, dst: IpAddr) -> Option<[u8; 32]> {
        let mut best: Option<(u8, [u8; 32])> = None;
        for rule in self.rules.iter().filter(|r| r.app_id == app_id) {
            if let Some(prefix) = rule.allowed_ips.best_prefix_match(dst) {
                if best.is_none_or(|(best_prefix, _)| prefix > best_prefix) {
                    best = Some((prefix, rule.peer));
                }
            }
        }
        best.map(|(_, peer)| peer)
    }

    /// Verify that `app_id` is authorized to send `packet` to `peer`, and that `peer`
    /// is the most specific (longest-prefix) route for the packet's destination IP.
    pub fn authorize_outbound(
        &self,
        app_id: &str,
        peer: &[u8; 32],
        packet: &[u8],
    ) -> Result<(), PolicyError> {
        let rule = self
            .rules
            .iter()
            .find(|r| r.app_id == app_id && &r.peer == peer)
            .ok_or(PolicyError::PeerNotAuthorized)?;
        let (_src, dst) = extract_ip_addrs(packet)?;
        if !rule.allowed_ips.allows(dst) {
            return Err(PolicyError::AllowedIpDenied);
        }
        match self.route_outbound(app_id, dst) {
            Some(routed_peer) if &routed_peer == peer => Ok(()),
            _ => Err(PolicyError::AllowedIpDenied),
        }
    }

    /// Verify that an inbound decrypted `packet` from `peer` is permitted for `app_id`
    /// by checking the packet's inner source IP against `peer`'s `AllowedIps`.
    pub fn authorize_inbound(
        &self,
        app_id: &str,
        peer: &[u8; 32],
        packet: &[u8],
    ) -> Result<(), PolicyError> {
        let rule = self
            .rules
            .iter()
            .find(|r| r.app_id == app_id && &r.peer == peer)
            .ok_or(PolicyError::PeerNotAuthorized)?;
        let (src, _dst) = extract_ip_addrs(packet)?;
        if !rule.allowed_ips.allows(src) {
            return Err(PolicyError::AllowedIpDenied);
        }
        Ok(())
    }
}

fn is_valid_app_id(s: &str) -> bool {
    !s.is_empty()
        && s.is_ascii()
        && !s
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || b == b'*')
}

fn parse_ipv4(s: &str) -> Result<[u8; 4], PolicyError> {
    let mut octets = [0u8; 4];
    let mut count = 0usize;
    for part in s.split('.') {
        if count >= 4 || part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(PolicyError::InvalidIp);
        }
        octets[count] = part.parse::<u8>().map_err(|_| PolicyError::InvalidIp)?;
        count += 1;
    }
    if count != 4 {
        return Err(PolicyError::InvalidIp);
    }
    Ok(octets)
}

fn parse_ipv6(s: &str) -> Result<[u8; 16], PolicyError> {
    if s.is_empty() {
        return Err(PolicyError::InvalidIp);
    }
    let (head_str, tail_str, compressed) = match s.split_once("::") {
        Some((h, t)) => {
            if t.contains("::") {
                return Err(PolicyError::InvalidIp);
            }
            (h, Some(t), true)
        }
        None => (s, None, false),
    };

    let parse_groups = |part: &str| -> Result<Vec<u16>, PolicyError> {
        if part.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for g in part.split(':') {
            if g.is_empty() || g.len() > 4 || !g.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(PolicyError::InvalidIp);
            }
            out.push(u16::from_str_radix(g, 16).map_err(|_| PolicyError::InvalidIp)?);
        }
        Ok(out)
    };

    let head = parse_groups(head_str)?;
    let tail = match tail_str {
        Some(t) => parse_groups(t)?,
        None => Vec::new(),
    };

    let mut groups = [0u16; 8];
    if compressed {
        if head.len() + tail.len() >= 8 {
            return Err(PolicyError::InvalidIp);
        }
        for (i, &g) in head.iter().enumerate() {
            groups[i] = g;
        }
        let tail_start = 8 - tail.len();
        for (i, &g) in tail.iter().enumerate() {
            groups[tail_start + i] = g;
        }
    } else {
        if head.len() != 8 {
            return Err(PolicyError::InvalidIp);
        }
        groups.copy_from_slice(&head);
    }

    let mut out = [0u8; 16];
    for (i, g) in groups.iter().enumerate() {
        out[i * 2..i * 2 + 2].copy_from_slice(&g.to_be_bytes());
    }
    Ok(out)
}
