// SPDX-License-Identifier: GPL-3.0-only
//! WireGuard M1/M3 security policy primitives (`no_std`):
//! - IPv4/IPv6 CIDR matching and inner packet header address extraction.
//! - Endpoint representation and roaming validation policy.
//! - Configurable rekey thresholds bounded by WireGuard protocol limits.
//! - Per-app AllowedIPs CIDR enforcement and longest-prefix cryptokey routing
//!   backed by flat-arena compressed binary radix tries (Patricia tries).

use alloc::{
    collections::BTreeMap,
    string::{String, ToString},
    vec::Vec,
};

use crate::{
    REJECT_AFTER_MESSAGES, REJECT_AFTER_TIME, REKEY_AFTER_MESSAGES, REKEY_AFTER_TIME,
};

const NONE: u32 = u32::MAX;

#[inline(always)]
const fn mask4(prefix: u8) -> u32 {
    if prefix == 0 {
        0
    } else {
        u32::MAX << (32 - prefix)
    }
}

#[inline(always)]
const fn mask6(prefix: u8) -> u128 {
    if prefix == 0 {
        0
    } else {
        u128::MAX << (128 - prefix)
    }
}

#[inline(always)]
const fn bit_at4(bits: u32, pos: u8) -> usize {
    ((bits >> (31 - pos)) & 1) as usize
}

#[inline(always)]
const fn bit_at6(bits: u128, pos: u8) -> usize {
    ((bits >> (127 - pos)) & 1) as usize
}

#[derive(Clone, Copy, Debug)]
struct Node4<V: Copy> {
    bits: u32,
    mask: u32,
    cidr: u8,
    val: Option<V>,
    child: [u32; 2],
}

#[derive(Clone, Debug)]
struct RadixTrie4<V: Copy> {
    nodes: Vec<Node4<V>>,
    root: u32,
}

impl<V: Copy> Default for RadixTrie4<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Copy> RadixTrie4<V> {
    const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: NONE,
        }
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.root = NONE;
    }

    #[inline]
    fn alloc_node(&mut self, bits: u32, mask: u32, cidr: u8, val: Option<V>) -> u32 {
        let idx = self.nodes.len() as u32;
        self.nodes.push(Node4 {
            bits,
            mask,
            cidr,
            val,
            child: [NONE, NONE],
        });
        idx
    }

    /// Inserts `(bits/cidr -> val)`. Returns `true` if the prefix was newly populated.
    fn insert(&mut self, bits: u32, cidr: u8, val: V, overwrite: bool) -> bool {
        let mask = mask4(cidr);
        let bits = bits & mask;
        if self.root == NONE {
            self.root = self.alloc_node(bits, mask, cidr, Some(val));
            return true;
        }
        let mut parent: Option<(u32, usize)> = None;
        let mut cur = self.root;
        loop {
            let node = self.nodes[cur as usize];
            let common = ((bits ^ node.bits).leading_zeros() as u8)
                .min(cidr)
                .min(node.cidr);
            if common == node.cidr {
                if cidr == node.cidr {
                    let is_new = node.val.is_none();
                    if is_new || overwrite {
                        self.nodes[cur as usize].val = Some(val);
                    }
                    return is_new;
                }
                let dir = bit_at4(bits, node.cidr);
                let next = node.child[dir];
                if next == NONE {
                    let leaf = self.alloc_node(bits, mask, cidr, Some(val));
                    self.nodes[cur as usize].child[dir] = leaf;
                    return true;
                }
                parent = Some((cur, dir));
                cur = next;
            } else if common == cidr {
                let cur_dir = bit_at4(node.bits, cidr);
                let new_idx = self.alloc_node(bits, mask, cidr, Some(val));
                self.nodes[new_idx as usize].child[cur_dir] = cur;
                match parent {
                    None => self.root = new_idx,
                    Some((p, d)) => self.nodes[p as usize].child[d] = new_idx,
                }
                return true;
            } else {
                let c_mask = mask4(common);
                let c_bits = bits & c_mask;
                let new_dir = bit_at4(bits, common);
                let cur_dir = 1 - new_dir;
                let leaf = self.alloc_node(bits, mask, cidr, Some(val));
                let branch = self.alloc_node(c_bits, c_mask, common, None);
                self.nodes[branch as usize].child[new_dir] = leaf;
                self.nodes[branch as usize].child[cur_dir] = cur;
                match parent {
                    None => self.root = branch,
                    Some((p, d)) => self.nodes[p as usize].child[d] = branch,
                }
                return true;
            }
        }
    }

    #[inline]
    fn contains(&self, key: u32) -> bool {
        let mut cur = self.root;
        while cur != NONE {
            let node = &self.nodes[cur as usize];
            if ((key ^ node.bits) & node.mask) != 0 {
                return false;
            }
            if node.val.is_some() {
                return true;
            }
            if node.cidr == 32 {
                return false;
            }
            cur = node.child[bit_at4(key, node.cidr)];
        }
        false
    }

    #[inline]
    fn best_match(&self, key: u32) -> Option<(u8, V)> {
        let mut cur = self.root;
        let mut best = None;
        while cur != NONE {
            let node = &self.nodes[cur as usize];
            if ((key ^ node.bits) & node.mask) != 0 {
                break;
            }
            if let Some(v) = node.val {
                best = Some((node.cidr, v));
            }
            if node.cidr == 32 {
                break;
            }
            cur = node.child[bit_at4(key, node.cidr)];
        }
        best
    }
}

#[derive(Clone, Copy, Debug)]
struct Node6<V: Copy> {
    bits: u128,
    mask: u128,
    cidr: u8,
    val: Option<V>,
    child: [u32; 2],
}

#[derive(Clone, Debug)]
struct RadixTrie6<V: Copy> {
    nodes: Vec<Node6<V>>,
    root: u32,
}

impl<V: Copy> Default for RadixTrie6<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Copy> RadixTrie6<V> {
    const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: NONE,
        }
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.root = NONE;
    }

    #[inline]
    fn alloc_node(&mut self, bits: u128, mask: u128, cidr: u8, val: Option<V>) -> u32 {
        let idx = self.nodes.len() as u32;
        self.nodes.push(Node6 {
            bits,
            mask,
            cidr,
            val,
            child: [NONE, NONE],
        });
        idx
    }

    fn insert(&mut self, bits: u128, cidr: u8, val: V, overwrite: bool) -> bool {
        let mask = mask6(cidr);
        let bits = bits & mask;
        if self.root == NONE {
            self.root = self.alloc_node(bits, mask, cidr, Some(val));
            return true;
        }
        let mut parent: Option<(u32, usize)> = None;
        let mut cur = self.root;
        loop {
            let node = self.nodes[cur as usize];
            let common = ((bits ^ node.bits).leading_zeros() as u8)
                .min(cidr)
                .min(node.cidr);
            if common == node.cidr {
                if cidr == node.cidr {
                    let is_new = node.val.is_none();
                    if is_new || overwrite {
                        self.nodes[cur as usize].val = Some(val);
                    }
                    return is_new;
                }
                let dir = bit_at6(bits, node.cidr);
                let next = node.child[dir];
                if next == NONE {
                    let leaf = self.alloc_node(bits, mask, cidr, Some(val));
                    self.nodes[cur as usize].child[dir] = leaf;
                    return true;
                }
                parent = Some((cur, dir));
                cur = next;
            } else if common == cidr {
                let cur_dir = bit_at6(node.bits, cidr);
                let new_idx = self.alloc_node(bits, mask, cidr, Some(val));
                self.nodes[new_idx as usize].child[cur_dir] = cur;
                match parent {
                    None => self.root = new_idx,
                    Some((p, d)) => self.nodes[p as usize].child[d] = new_idx,
                }
                return true;
            } else {
                let c_mask = mask6(common);
                let c_bits = bits & c_mask;
                let new_dir = bit_at6(bits, common);
                let cur_dir = 1 - new_dir;
                let leaf = self.alloc_node(bits, mask, cidr, Some(val));
                let branch = self.alloc_node(c_bits, c_mask, common, None);
                self.nodes[branch as usize].child[new_dir] = leaf;
                self.nodes[branch as usize].child[cur_dir] = cur;
                match parent {
                    None => self.root = branch,
                    Some((p, d)) => self.nodes[p as usize].child[d] = branch,
                }
                return true;
            }
        }
    }

    #[inline]
    fn contains(&self, key: u128) -> bool {
        let mut cur = self.root;
        while cur != NONE {
            let node = &self.nodes[cur as usize];
            if ((key ^ node.bits) & node.mask) != 0 {
                return false;
            }
            if node.val.is_some() {
                return true;
            }
            if node.cidr == 128 {
                return false;
            }
            cur = node.child[bit_at6(key, node.cidr)];
        }
        false
    }

    #[inline]
    fn best_match(&self, key: u128) -> Option<(u8, V)> {
        let mut cur = self.root;
        let mut best = None;
        while cur != NONE {
            let node = &self.nodes[cur as usize];
            if ((key ^ node.bits) & node.mask) != 0 {
                break;
            }
            if let Some(v) = node.val {
                best = Some((node.cidr, v));
            }
            if node.cidr == 128 {
                break;
            }
            cur = node.child[bit_at6(key, node.cidr)];
        }
        best
    }
}

/// `no_std` IPv4 or IPv6 address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IpAddr {
    V4([u8; 4]),
    V6([u8; 16]),
}

impl IpAddr {
    pub fn parse(s: &str) -> Result<Self, PolicyError> {
        if s.as_bytes().contains(&b':') {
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
        let net = (u32::from_be_bytes(addr) & mask4(prefix)).to_be_bytes();
        Ok(Self::V4 {
            network: net,
            prefix,
        })
    }

    pub fn v6(addr: [u8; 16], prefix: u8) -> Result<Self, PolicyError> {
        if prefix > 128 {
            return Err(PolicyError::InvalidPrefix);
        }
        let net = (u128::from_be_bytes(addr) & mask6(prefix)).to_be_bytes();
        Ok(Self::V6 {
            network: net,
            prefix,
        })
    }

    pub fn parse(s: &str) -> Result<Self, PolicyError> {
        let (ip_str, prefix_str) = s.split_once('/').ok_or(PolicyError::InvalidPrefix)?;
        let prefix = parse_u8_ascii(prefix_str).ok_or(PolicyError::InvalidPrefix)?;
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

    #[inline]
    pub fn contains(&self, ip: IpAddr) -> bool {
        match (*self, ip) {
            (Self::V4 { network, prefix }, IpAddr::V4(addr)) => {
                (u32::from_be_bytes(addr) & mask4(prefix)) == u32::from_be_bytes(network)
            }
            (Self::V6 { network, prefix }, IpAddr::V6(addr)) => {
                (u128::from_be_bytes(addr) & mask6(prefix)) == u128::from_be_bytes(network)
            }
            _ => false,
        }
    }
}

/// Set of AllowedIPs CIDRs for cryptokey routing and source/destination filtering.
#[derive(Clone, Debug, Default)]
pub struct AllowedIps {
    cidrs: Vec<Cidr>,
    v4: RadixTrie4<()>,
    v6: RadixTrie6<()>,
}

impl PartialEq for AllowedIps {
    fn eq(&self, other: &Self) -> bool {
        self.cidrs == other.cidrs
    }
}

impl Eq for AllowedIps {}

impl AllowedIps {
    pub fn new() -> Self {
        Self {
            cidrs: Vec::new(),
            v4: RadixTrie4::new(),
            v6: RadixTrie6::new(),
        }
    }

    pub fn from_cidrs(cidrs: Vec<Cidr>) -> Self {
        let mut v4 = RadixTrie4::new();
        let mut v6 = RadixTrie6::new();
        for &c in &cidrs {
            match c {
                Cidr::V4 { network, prefix } => {
                    v4.insert(u32::from_be_bytes(network), prefix, (), false);
                }
                Cidr::V6 { network, prefix } => {
                    v6.insert(u128::from_be_bytes(network), prefix, (), false);
                }
            }
        }
        Self { cidrs, v4, v6 }
    }

    pub fn add(&mut self, cidr: Cidr) {
        let inserted = match cidr {
            Cidr::V4 { network, prefix } => {
                self.v4.insert(u32::from_be_bytes(network), prefix, (), false)
            }
            Cidr::V6 { network, prefix } => {
                self.v6.insert(u128::from_be_bytes(network), prefix, (), false)
            }
        };
        if inserted {
            self.cidrs.push(cidr);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.cidrs.is_empty()
    }

    pub fn cidrs(&self) -> &[Cidr] {
        &self.cidrs
    }

    #[inline]
    pub fn allows(&self, ip: IpAddr) -> bool {
        match ip {
            IpAddr::V4(addr) => self.v4.contains(u32::from_be_bytes(addr)),
            IpAddr::V6(addr) => self.v6.contains(u128::from_be_bytes(addr)),
        }
    }

    #[inline]
    pub fn best_prefix_match(&self, ip: IpAddr) -> Option<u8> {
        match ip {
            IpAddr::V4(addr) => self.v4.best_match(u32::from_be_bytes(addr)).map(|(p, _)| p),
            IpAddr::V6(addr) => self.v6.best_match(u128::from_be_bytes(addr)).map(|(p, _)| p),
        }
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
#[inline]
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

#[derive(Clone, Debug, Default)]
struct AppEntry {
    peers: BTreeMap<[u8; 32], AllowedIps>,
    peer_order: Vec<[u8; 32]>,
    /// Compact radix tries storing `u32` indices into `peer_order` (24B/node vs 56B/node).
    v4_route: RadixTrie4<u32>,
    v6_route: RadixTrie6<u32>,
}

impl AppEntry {
    fn rebuild_routes(&mut self) {
        self.v4_route.clear();
        self.v6_route.clear();
        for (idx, &peer) in self.peer_order.iter().enumerate() {
            let peer_idx = idx as u32;
            if let Some(allowed) = self.peers.get(&peer) {
                for &cidr in allowed.cidrs() {
                    match cidr {
                        Cidr::V4 { network, prefix } => {
                            self.v4_route
                                .insert(u32::from_be_bytes(network), prefix, peer_idx, false);
                        }
                        Cidr::V6 { network, prefix } => {
                            self.v6_route
                                .insert(u128::from_be_bytes(network), prefix, peer_idx, false);
                        }
                    }
                }
            }
        }
    }

    fn insert_peer_routes(&mut self, peer_idx: u32, allowed: &AllowedIps) {
        for &cidr in allowed.cidrs() {
            match cidr {
                Cidr::V4 { network, prefix } => {
                    self.v4_route
                        .insert(u32::from_be_bytes(network), prefix, peer_idx, false);
                }
                Cidr::V6 { network, prefix } => {
                    self.v6_route
                        .insert(u128::from_be_bytes(network), prefix, peer_idx, false);
                }
            }
        }
    }

    #[inline]
    fn route_ref(&self, dst: IpAddr) -> Option<&[u8; 32]> {
        let idx = match dst {
            IpAddr::V4(addr) => self.v4_route.best_match(u32::from_be_bytes(addr))?.1,
            IpAddr::V6(addr) => self.v6_route.best_match(u128::from_be_bytes(addr))?.1,
        };
        self.peer_order.get(idx as usize)
    }

    #[inline]
    fn route(&self, dst: IpAddr) -> Option<[u8; 32]> {
        self.route_ref(dst).copied()
    }
}

/// Per-app WireGuard AllowedIPs CIDR policy table with indexed longest-prefix cryptokey routing.
#[derive(Clone, Debug, Default)]
pub struct AppPolicyTable {
    apps: BTreeMap<String, AppEntry>,
}

impl AppPolicyTable {
    pub fn new() -> Self {
        Self {
            apps: BTreeMap::new(),
        }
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
        let entry = match self.apps.get_mut(app_id) {
            Some(e) => e,
            None => {
                self.apps.insert(app_id.to_string(), AppEntry::default());
                self.apps.get_mut(app_id).unwrap()
            }
        };
        if entry.peers.contains_key(&peer) {
            entry.peers.insert(peer, allowed_ips);
            entry.rebuild_routes();
        } else {
            let peer_idx = entry.peer_order.len() as u32;
            entry.insert_peer_routes(peer_idx, &allowed_ips);
            entry.peer_order.push(peer);
            entry.peers.insert(peer, allowed_ips);
        }
        Ok(())
    }

    /// Remove all WireGuard peer authorizations for `app_id`.
    pub fn revoke_app(&mut self, app_id: &str) -> usize {
        self.apps.remove(app_id).map_or(0, |e| e.peers.len())
    }

    /// Remove a single `(app_id, peer)` authorization.
    pub fn revoke_peer(&mut self, app_id: &str, peer: &[u8; 32]) -> bool {
        let Some(entry) = self.apps.get_mut(app_id) else {
            return false;
        };
        if entry.peers.remove(peer).is_none() {
            return false;
        }
        entry.peer_order.retain(|p| p != peer);
        if entry.peers.is_empty() {
            self.apps.remove(app_id);
        } else {
            entry.rebuild_routes();
        }
        true
    }

    /// Select the peer for an outbound destination IP using longest-prefix match
    /// scoped strictly to `app_id`.
    #[inline]
    pub fn route_outbound(&self, app_id: &str, dst: IpAddr) -> Option<[u8; 32]> {
        self.apps.get(app_id)?.route(dst)
    }

    /// Verify that `app_id` is authorized to send `packet` to `peer`, and that `peer`
    /// is the most specific (longest-prefix) route for the packet's destination IP.
    #[inline]
    pub fn authorize_outbound(
        &self,
        app_id: &str,
        peer: &[u8; 32],
        packet: &[u8],
    ) -> Result<(), PolicyError> {
        let app = self.apps.get(app_id).ok_or(PolicyError::PeerNotAuthorized)?;
        // Fast path: if the longest-prefix route resolves directly to `peer`, then `peer`
        // is guaranteed to be authorized for `app_id` without a second BTreeMap lookup.
        if let Ok((_src, dst)) = extract_ip_addrs(packet) {
            if app.route_ref(dst) == Some(peer) {
                return Ok(());
            }
            if !app.peers.contains_key(peer) {
                return Err(PolicyError::PeerNotAuthorized);
            }
            return Err(PolicyError::AllowedIpDenied);
        }
        if !app.peers.contains_key(peer) {
            return Err(PolicyError::PeerNotAuthorized);
        }
        Err(PolicyError::MalformedPacket)
    }

    /// Verify that an inbound decrypted `packet` from `peer` is permitted for `app_id`
    /// by checking the packet's inner source IP against `peer`'s `AllowedIps`.
    #[inline]
    pub fn authorize_inbound(
        &self,
        app_id: &str,
        peer: &[u8; 32],
        packet: &[u8],
    ) -> Result<(), PolicyError> {
        let app = self.apps.get(app_id).ok_or(PolicyError::PeerNotAuthorized)?;
        let allowed = app.peers.get(peer).ok_or(PolicyError::PeerNotAuthorized)?;
        let (src, _dst) = extract_ip_addrs(packet)?;
        if !allowed.allows(src) {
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

#[inline]
fn parse_u8_ascii(s: &str) -> Option<u8> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 3 {
        return None;
    }
    let mut val = 0u16;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        val = val * 10 + d as u16;
    }
    if val > 255 {
        None
    } else {
        Some(val as u8)
    }
}

fn parse_ipv4(s: &str) -> Result<[u8; 4], PolicyError> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Err(PolicyError::InvalidIp);
    }
    let mut octets = [0u8; 4];
    let mut idx = 0usize;
    let mut pos = 0usize;
    while pos <= bytes.len() {
        if idx >= 4 {
            return Err(PolicyError::InvalidIp);
        }
        let start = pos;
        let mut val = 0u16;
        while pos < bytes.len() && bytes[pos] != b'.' {
            let d = bytes[pos].wrapping_sub(b'0');
            if d > 9 {
                return Err(PolicyError::InvalidIp);
            }
            val = val * 10 + d as u16;
            if val > 255 {
                return Err(PolicyError::InvalidIp);
            }
            pos += 1;
        }
        if pos == start {
            return Err(PolicyError::InvalidIp);
        }
        octets[idx] = val as u8;
        idx += 1;
        if pos == bytes.len() {
            break;
        }
        pos += 1; // skip '.'
        if pos == bytes.len() {
            return Err(PolicyError::InvalidIp);
        }
    }
    if idx != 4 {
        return Err(PolicyError::InvalidIp);
    }
    Ok(octets)
}

#[inline]
fn parse_hex_group(bytes: &[u8]) -> Option<u16> {
    if bytes.is_empty() || bytes.len() > 4 {
        return None;
    }
    let mut val = 0u16;
    for &b in bytes {
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u16,
            b'a'..=b'f' => (b - b'a' + 10) as u16,
            b'A'..=b'F' => (b - b'A' + 10) as u16,
            _ => return None,
        };
        val = (val << 4) | d;
    }
    Some(val)
}

fn parse_ipv6_groups(part: &str, out: &mut [u16; 8]) -> Result<usize, PolicyError> {
    if part.is_empty() {
        return Ok(0);
    }
    let bytes = part.as_bytes();
    let mut count = 0usize;
    let mut start = 0usize;
    loop {
        if count >= 8 {
            return Err(PolicyError::InvalidIp);
        }
        let mut end = start;
        while end < bytes.len() && bytes[end] != b':' {
            end += 1;
        }
        out[count] = parse_hex_group(&bytes[start..end]).ok_or(PolicyError::InvalidIp)?;
        count += 1;
        if end == bytes.len() {
            break;
        }
        start = end + 1;
        if start == bytes.len() {
            return Err(PolicyError::InvalidIp);
        }
    }
    Ok(count)
}

fn parse_ipv6(s: &str) -> Result<[u8; 16], PolicyError> {
    if s.is_empty() {
        return Err(PolicyError::InvalidIp);
    }
    let mut head = [0u16; 8];
    let mut tail = [0u16; 8];
    let (head_len, tail_len, compressed) = match s.split_once("::") {
        Some((h, t)) => {
            if t.contains("::") {
                return Err(PolicyError::InvalidIp);
            }
            (
                parse_ipv6_groups(h, &mut head)?,
                parse_ipv6_groups(t, &mut tail)?,
                true,
            )
        }
        None => (parse_ipv6_groups(s, &mut head)?, 0, false),
    };

    let mut groups = [0u16; 8];
    if compressed {
        if head_len + tail_len >= 8 {
            return Err(PolicyError::InvalidIp);
        }
        groups[..head_len].copy_from_slice(&head[..head_len]);
        let tail_start = 8 - tail_len;
        groups[tail_start..].copy_from_slice(&tail[..tail_len]);
    } else {
        if head_len != 8 {
            return Err(PolicyError::InvalidIp);
        }
        groups = head;
    }

    let mut out = [0u8; 16];
    for i in 0..8 {
        out[i * 2..i * 2 + 2].copy_from_slice(&groups[i].to_be_bytes());
    }
    Ok(out)
}
